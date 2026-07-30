"""
Unified RFT (Rejection Fine-Tuning) training.

Initialize from the base pretrained model and train on RFT data
retained from expert rollouts (Normal-Level + 5% Easy-Level).
"""

import os
import sys
import json
import argparse
from pathlib import Path
import yaml

import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from model import VisualPrimitiveVLM
from data.collators import ConversationCollator
from data.transforms import ImageTransform
from utils.logging import setup_logger
from utils.runtime import (
    configure_offline_environment,
    create_distributed_sampler,
    finish_runtime,
    initialize_runtime,
    move_tensors_to_device,
    validate_quantization,
    wrap_model,
)
from utils.training import (
    accumulation_sync_context,
    accumulation_window_size,
    optimizer_steps_per_epoch,
    save_pretrained_if_main,
    set_dataloader_epoch,
    should_step_optimizer,
    validate_nonempty_dataset,
)


class RFTDataset(Dataset):
    """Dataset from RFT generated JSONL."""

    def __init__(self, jsonl_path: str, min_reward: float = 0.5):
        self.samples = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line_number, line in enumerate(f, start=1):
                item = json.loads(line.strip())
                if item.get("avg_reward", 0) >= min_reward:
                    metadata = item.get("metadata", {})
                    question = item.get("question") or metadata.get("question")
                    image_path = item.get("image_path") or metadata.get(
                        "image_path"
                    )
                    if not question or not image_path:
                        raise ValueError(
                            f"RFT record {line_number} in {jsonl_path} lacks "
                            "question/image_path. Regenerate it with the current "
                            "unified/generate_rft_data.py."
                        )
                    resolved_image_path = Path(image_path)
                    if not resolved_image_path.is_absolute():
                        resolved_image_path = PROJECT_ROOT / resolved_image_path
                    if not resolved_image_path.is_file():
                        raise FileNotFoundError(
                            "Missing image for vision-language training: "
                            f"{resolved_image_path} (RFT record {line_number})."
                        )
                    item["question"] = question
                    item["image_path"] = str(resolved_image_path)
                    self.samples.append(item)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        return {
            "image_path": item["image_path"],
            "question": item["question"],
            "thinking": "",
            "answer": item["text"],
            "metadata": item.get("metadata", {}),
        }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/rft.yaml")
    parser.add_argument("--output_dir", type=str, default="outputs/rft")
    return parser.parse_args()


def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def build_model(cfg, device):
    quantized = cfg.get("load_in_4bit", False) or cfg.get("load_in_8bit", False)
    model = VisualPrimitiveVLM(
        model_name_or_path=cfg["base_model"],
        freeze_vision_tower=cfg.get("freeze_vision_tower", True),
        freeze_llm=cfg.get("freeze_llm", False),
        torch_dtype=getattr(torch, cfg.get("torch_dtype", "bfloat16")),
        load_in_4bit=cfg.get("load_in_4bit", False),
        load_in_8bit=cfg.get("load_in_8bit", False),
        device_map=str(device) if quantized else None,
        local_files_only=cfg.get("local_files_only", cfg.get("offline", False)),
        attn_implementation=cfg.get("attn_implementation"),
        gradient_checkpointing=cfg.get("gradient_checkpointing", True),
    )
    has_pretrained_lora = any(
        "lora" in name for name, _ in model.vlm.named_parameters()
    )
    if cfg.get("use_lora", False) and not has_pretrained_lora:
        lora_cfg = LoraConfig(
            r=cfg.get("lora_r", 64),
            lora_alpha=cfg.get("lora_alpha", 128),
            target_modules=cfg.get("lora_target_modules", ["q_proj", "v_proj", "o_proj"]),
            lora_dropout=cfg.get("lora_dropout", 0.05),
            bias="none",
            task_type="CAUSAL_LM",
        )
        model.vlm = get_peft_model(model.vlm, lora_cfg)
    return model


def main():
    args = parse_args()
    cfg = load_config(args.config)
    configure_offline_environment(cfg.get("offline", False))
    runtime = initialize_runtime(
        cfg.get("device", "auto"),
        seed=cfg.get("seed", 42),
    )
    device = runtime.device
    validate_quantization(
        device,
        cfg.get("load_in_4bit", False),
        cfg.get("load_in_8bit", False),
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(
        f"rft.rank{runtime.rank}",
        log_file=str(output_dir / "train.log") if runtime.is_main_process else None,
    )

    model = build_model(cfg, device)
    quantized = cfg.get("load_in_4bit", False) or cfg.get("load_in_8bit", False)
    if not quantized:
        model.to(device)
    tokenizer = model.tokenizer

    dataset = RFTDataset(cfg["rft_data_path"], min_reward=cfg.get("min_reward", 0.5))
    validate_nonempty_dataset(
        dataset,
        f"RFT dataset {cfg['rft_data_path']} after min_reward filtering",
    )
    collator = ConversationCollator(
        tokenizer=tokenizer,
        image_transform=ImageTransform(cfg.get("image_size", 448)),
        max_length=cfg.get("max_length", 4096),
        local_files_only=cfg.get("local_files_only", cfg.get("offline", False)),
        require_processor=True,
    )
    sampler = create_distributed_sampler(
        dataset,
        runtime,
        shuffle=True,
        seed=cfg.get("seed", 42),
    )
    dataloader = DataLoader(
        dataset,
        batch_size=cfg["batch_size"],
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=cfg.get("num_workers", 4),
        collate_fn=collator,
        pin_memory=cfg.get("pin_memory", device.type == "cuda"),
    )

    grad_accum = cfg.get("gradient_accumulation_steps", 1)
    steps_per_epoch = optimizer_steps_per_epoch(len(dataloader), grad_accum)
    total_steps = steps_per_epoch * cfg["epochs"]
    warmup_steps = int(total_steps * cfg.get("warmup_ratio", 0.03))
    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg["learning_rate"],
        weight_decay=cfg.get("weight_decay", 0.01),
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    model = wrap_model(
        model,
        runtime,
        find_unused_parameters=cfg.get("find_unused_parameters", False),
    )

    for epoch in range(cfg["epochs"]):
        set_dataloader_epoch(dataloader, epoch)
        model.train()
        total_loss = 0.0
        pbar = tqdm(
            dataloader,
            desc=f"Epoch {epoch}",
            disable=not runtime.is_main_process,
        )
        for step, batch in enumerate(pbar):
            synchronize_gradients = should_step_optimizer(
                step,
                len(dataloader),
                grad_accum,
            )
            loss_divisor = accumulation_window_size(
                step,
                len(dataloader),
                grad_accum,
            )
            batch = move_tensors_to_device(batch, device)
            model_inputs = {
                k: v for k, v in batch.items() if isinstance(v, torch.Tensor)
            }
            with accumulation_sync_context(model, synchronize_gradients):
                outputs = model(**model_inputs)
                raw_loss = outputs.loss
                (raw_loss / loss_divisor).backward()

            if synchronize_gradients:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            raw_loss_value = raw_loss.item()
            total_loss += raw_loss_value
            if runtime.is_main_process:
                pbar.set_postfix({"loss": raw_loss_value})

        avg_loss = total_loss / len(dataloader)
        if runtime.is_main_process:
            logger.info(f"Epoch {epoch} avg loss: {avg_loss:.4f}")

        if (epoch + 1) % cfg.get("save_every", 1) == 0:
            save_dir = output_dir / f"epoch_{epoch}"
            save_pretrained_if_main(model, save_dir, runtime)

    if save_pretrained_if_main(model, output_dir / "final", runtime):
        logger.info("RFT training complete.")
    finish_runtime(runtime)


if __name__ == "__main__":
    main()
