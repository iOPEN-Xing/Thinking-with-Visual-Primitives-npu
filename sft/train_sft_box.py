"""
Specialized SFT for Thinking with Grounding (FTwG).

Trains the model to output bounding boxes as visual primitives during reasoning.
Tasks: Counting, Spatial Reasoning, General VQA.
"""

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import sys
import argparse
from pathlib import Path
import yaml

import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from model import VisualPrimitiveVLM
from data.datasets_sft import JSONLSFTDataset, MixedSFTDataset
from data.collators import ConversationCollator
from data.transforms import ImageTransform
from utils.logging import setup_logger
from utils.checkpoint import load_checkpoint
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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/sft_box.yaml")
    parser.add_argument("--output_dir", type=str, default="outputs/sft_box")
    parser.add_argument("--resume", type=str, default=None)
    return parser.parse_args()


def load_config(config_path: str):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def build_model(cfg: dict, device, model_path=None):
    quantized = cfg.get("load_in_4bit", False) or cfg.get("load_in_8bit", False)
    model = VisualPrimitiveVLM(
        model_name_or_path=model_path or cfg["model_name_or_path"],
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
    has_pretrained_lora = any("lora" in n for n, _ in model.vlm.named_parameters())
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
        model.vlm.print_trainable_parameters()
    elif has_pretrained_lora:
        # The model already carries a pretrained LoRA (loaded from a PEFT
        # checkpoint).  With load_adapter(is_trainable=True) the existing
        # adapter is already trainable, so we skip adding a second LoRA and
        # fine-tune the pretrained one directly.
        trainable = sum(p.numel() for p in model.vlm.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.vlm.parameters())
        print(
            f"Pretrained LoRA detected – skipping new LoRA init. "
            f"Trainable params: {trainable:,} / {total:,} ({100*trainable/total:.4f}%)"
        )
    return model


def build_dataloader(cfg: dict, tokenizer, runtime):
    datasets = []
    weights = []

    for ds_cfg in cfg["datasets"]:
        ds = JSONLSFTDataset(
            jsonl_path=ds_cfg["path"],
            image_root=ds_cfg.get("image_root"),
            task_type=ds_cfg["task_type"],
        )
        validate_nonempty_dataset(ds, f"SFT dataset {ds_cfg['path']}")
        datasets.append(ds)
        weights.append(ds_cfg.get("weight", 1.0))

    if len(datasets) == 1:
        dataset = datasets[0]
    else:
        dataset = MixedSFTDataset(
            datasets=datasets,
            weights=weights,
            total_samples=cfg.get("total_samples", 10000),
        )

    transform = ImageTransform(image_size=cfg.get("image_size", 448))
    collator = ConversationCollator(
        tokenizer=tokenizer,
        image_transform=transform,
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

    loader = DataLoader(
        dataset,
        batch_size=cfg["batch_size"],
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=cfg.get("num_workers", 4),
        collate_fn=collator,
        pin_memory=cfg.get("pin_memory", runtime.device.type == "cuda"),
    )
    return loader


def train_one_epoch(
    model,
    dataloader,
    optimizer,
    scheduler,
    runtime,
    epoch,
    logger,
    grad_accum=1,
    output_dir=None,
    save_every_n_steps=1000,
):
    model.train()
    total_loss = 0.0
    num_batches = 0
    training_batch_count = len(dataloader)

    pbar = tqdm(
        dataloader,
        desc=f"Epoch {epoch}",
        disable=not runtime.is_main_process,
    )
    for step, batch in enumerate(pbar):
        synchronize_gradients = should_step_optimizer(
            step,
            training_batch_count,
            grad_accum,
        )
        loss_divisor = accumulation_window_size(
            step,
            training_batch_count,
            grad_accum,
        )
        batch = move_tensors_to_device(batch, runtime.device)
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
        num_batches += 1
        if runtime.is_main_process:
            pbar.set_postfix({
                "loss": raw_loss_value,
                "lr": scheduler.get_last_lr()[0],
            })

        # Save intermediate checkpoint every N steps to avoid losing progress on crash
        if output_dir and save_every_n_steps > 0 and (step + 1) % save_every_n_steps == 0:
            ckpt_dir = Path(output_dir) / f"epoch_{epoch}_step_{step + 1}"
            if save_pretrained_if_main(model, ckpt_dir, runtime):
                logger.info(f"Checkpoint saved to {ckpt_dir}")

    avg_loss = total_loss / max(num_batches, 1)
    if runtime.is_main_process:
        logger.info(f"Epoch {epoch} avg loss: {avg_loss:.4f}")
    return avg_loss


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
        f"sft_box.rank{runtime.rank}",
        log_file=str(output_dir / "train.log") if runtime.is_main_process else None,
    )
    if runtime.is_main_process:
        logger.info(f"Config: {cfg}")
        logger.info(
            f"Runtime: device={device}, backend={runtime.backend}, "
            f"world_size={runtime.world_size}"
        )

    resume_path = Path(args.resume) if args.resume else None
    adapter_resume = bool(
        resume_path
        and resume_path.is_dir()
        and (resume_path / "adapter_config.json").exists()
    )
    model = build_model(
        cfg,
        device,
        model_path=str(resume_path) if adapter_resume else None,
    )
    quantized = cfg.get("load_in_4bit", False) or cfg.get("load_in_8bit", False)
    if not quantized:
        model.to(device)
    tokenizer = model.tokenizer

    dataloader = build_dataloader(cfg, tokenizer, runtime)

    grad_accum = cfg.get("gradient_accumulation_steps", 1)
    steps_per_epoch = optimizer_steps_per_epoch(len(dataloader), grad_accum)
    total_steps = steps_per_epoch * cfg["epochs"]
    warmup_steps = int(total_steps * cfg.get("warmup_ratio", 0.03))
    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg["learning_rate"],
        betas=(0.9, 0.999),
        weight_decay=cfg.get("weight_decay", 0.01),
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    start_epoch = 0
    if resume_path:
        if adapter_resume:
            if resume_path.name.startswith("epoch_"):
                start_epoch = int(resume_path.name.split("_")[-1]) + 1
            logger.info(
                f"Resumed PEFT adapter from {resume_path}, "
                f"starting at epoch {start_epoch}"
            )
        else:
            start_epoch, _ = load_checkpoint(
                args.resume,
                model,
                optimizer,
                scheduler,
                device,
            )
            start_epoch += 1

    model = wrap_model(
        model,
        runtime,
        find_unused_parameters=cfg.get("find_unused_parameters", False),
    )

    for epoch in range(start_epoch, cfg["epochs"]):
        set_dataloader_epoch(dataloader, epoch)
        train_one_epoch(
            model,
            dataloader,
            optimizer,
            scheduler,
            runtime,
            epoch,
            logger,
            grad_accum,
        )
        if (epoch + 1) % cfg.get("save_every", 1) == 0:
            save_dir = output_dir / f"epoch_{epoch}"
            if save_pretrained_if_main(model, save_dir, runtime):
                logger.info(f"Model saved to {save_dir}")

    if save_pretrained_if_main(model, output_dir / "final", runtime):
        logger.info("SFT (box) complete.")
    finish_runtime(runtime)


if __name__ == "__main__":
    main()
