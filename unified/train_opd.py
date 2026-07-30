"""
On-Policy Distillation (OPD).

Distill expert models ETwG and ETwP into a single unified student model.
Uses forward KL divergence with temperature scaling for stable offline distillation.

Loss: L_OPD = Σ w_i * D_KL(π_Ei || π_θ) + ce_coeff * L_CE
"""

import os
import sys
import argparse
from pathlib import Path
import yaml

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import get_cosine_schedule_with_warmup
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from model import VisualPrimitiveVLM
from data.datasets_sft import JSONLSFTDataset, MixedSFTDataset
from data.collators import ConversationCollator
from data.transforms import ImageTransform
from utils.logging import setup_logger
from utils.runtime import (
    configure_offline_environment,
    create_distributed_sampler,
    empty_device_cache,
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
    parser.add_argument("--config", type=str, default="configs/opd.yaml")
    parser.add_argument("--output_dir", type=str, default="outputs/opd")
    return parser.parse_args()


def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def build_model(cfg, device):
    quantized = cfg.get("load_in_4bit", False) or cfg.get("load_in_8bit", False)
    model = VisualPrimitiveVLM(
        model_name_or_path=cfg["student_model"],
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
    return model


def build_teacher_models(cfg, device):
    teachers = []
    quantized = cfg.get("load_in_4bit", False) or cfg.get("load_in_8bit", False)
    for path in cfg["teacher_models"]:
        t = VisualPrimitiveVLM(
            model_name_or_path=path,
            torch_dtype=getattr(torch, cfg.get("torch_dtype", "bfloat16")),
            device_map=str(device) if quantized else None,
            load_in_4bit=cfg.get("load_in_4bit", False),
            load_in_8bit=cfg.get("load_in_8bit", False),
            local_files_only=cfg.get(
                "local_files_only",
                cfg.get("offline", False),
            ),
            attn_implementation=cfg.get("attn_implementation"),
            gradient_checkpointing=False,
        )
        if not quantized:
            t.to(device)
        t.eval()
        for p in t.parameters():
            p.requires_grad = False
        teachers.append(t)
    return teachers


def build_dataloader(cfg, tokenizer, runtime):
    datasets = []
    weights = []
    for ds_cfg in cfg["datasets"]:
        ds = JSONLSFTDataset(
            jsonl_path=ds_cfg["path"],
            image_root=ds_cfg.get("image_root"),
            task_type=ds_cfg["task_type"],
        )
        validate_nonempty_dataset(ds, f"OPD dataset {ds_cfg['path']}")
        datasets.append(ds)
        weights.append(ds_cfg.get("weight", 1.0))
    dataset = MixedSFTDataset(datasets, weights, total_samples=cfg.get("total_samples", 5000))
    collator = ConversationCollator(
        tokenizer=tokenizer,
        image_transform=ImageTransform(cfg.get("image_size", 448)),
        max_length=cfg.get("max_length", 2048),
        local_files_only=cfg.get("local_files_only", cfg.get("offline", False)),
        require_processor=True,
    )
    sampler = create_distributed_sampler(
        dataset,
        runtime,
        shuffle=True,
        seed=cfg.get("seed", 42),
    )
    return DataLoader(
        dataset,
        batch_size=cfg["batch_size"],
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=cfg.get("num_workers", 4),
        collate_fn=collator,
        pin_memory=cfg.get("pin_memory", runtime.device.type == "cuda"),
    )


TASK_TO_TEACHER = {
    "counting": 0,
    "spatial": 0,
    "grounding": 0,
    "maze": 1,
    "path": 1,
}


def compute_distill_loss(student_logits, teacher_logits, labels, temperature=2.0):
    """
    Forward KL: D_KL(teacher || student) with temperature scaling.
    Only computed on assistant tokens (where labels != -100).
    """
    s_logits = student_logits[:, :-1, :] / temperature
    t_logits = teacher_logits[:, :-1, :] / temperature

    teacher_probs = F.softmax(t_logits, dim=-1)
    student_log_probs = F.log_softmax(s_logits, dim=-1)

    per_token_loss = -(teacher_probs * student_log_probs).sum(dim=-1)

    labels_shifted = labels[:, 1:]
    mask = (labels_shifted != -100).float()
    loss = (per_token_loss * mask).sum() / mask.sum().clamp(min=1)

    return loss * (temperature ** 2)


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
        f"opd.rank{runtime.rank}",
        log_file=str(output_dir / "train.log") if runtime.is_main_process else None,
    )

    student = build_model(cfg, device)
    quantized = cfg.get("load_in_4bit", False) or cfg.get("load_in_8bit", False)
    if not quantized:
        student.to(device)
    teachers = build_teacher_models(cfg, device)
    teacher_weights = cfg.get("teacher_weights", [1.0 / len(teachers)] * len(teachers))
    temperature = cfg.get("temperature", 2.0)
    ce_coeff = cfg.get("ce_coeff", 0.3)
    grad_accum = cfg.get("gradient_accumulation_steps", 16)

    tokenizer = student.tokenizer
    dataloader = build_dataloader(cfg, tokenizer, runtime)

    steps_per_epoch = optimizer_steps_per_epoch(len(dataloader), grad_accum)
    total_steps = steps_per_epoch * cfg["epochs"]
    warmup_steps = int(total_steps * cfg.get("warmup_ratio", 0.03))
    optimizer = AdamW(
        [p for p in student.parameters() if p.requires_grad],
        lr=cfg["learning_rate"],
        weight_decay=cfg.get("weight_decay", 0.01),
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    student = wrap_model(
        student,
        runtime,
        find_unused_parameters=cfg.get("find_unused_parameters", False),
    )

    if runtime.is_main_process:
        logger.info(
            f"Config: temperature={temperature}, ce_coeff={ce_coeff}, "
            f"grad_accum={grad_accum}, lr={cfg['learning_rate']}, "
            f"total_steps={total_steps}, device={device}, "
            f"world_size={runtime.world_size}"
        )

    for epoch in range(cfg["epochs"]):
        set_dataloader_epoch(dataloader, epoch)
        student.train()
        total_loss = 0.0
        total_kl = 0.0
        total_ce = 0.0
        num_batches = 0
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

            with accumulation_sync_context(student, synchronize_gradients):
                # Student forward (with gradients)
                student_outputs = student(**model_inputs)
                student_logits = student_outputs.logits
                ce_loss = student_outputs.loss

                # Determine which teacher to use based on task type
                metadata_list = batch.get("metadata", [{}])
                task_type = metadata_list[0].get("task_type", "") if metadata_list else ""
                teacher_idx = TASK_TO_TEACHER.get(task_type, None)

                teacher_inputs = {k: v for k, v in model_inputs.items() if k != "labels"}
                if teacher_idx is not None and teacher_idx < len(teachers):
                    # Route to the expert teacher for this task
                    with torch.no_grad():
                        teacher_outputs = teachers[teacher_idx](**teacher_inputs)
                        teacher_logits = teacher_outputs.logits.detach()
                    kl_loss = compute_distill_loss(
                        student_logits, teacher_logits,
                        model_inputs["labels"], temperature
                    )
                    del teacher_outputs, teacher_logits
                else:
                    # Unknown task: average all teachers
                    kl_losses = []
                    for teacher in teachers:
                        with torch.no_grad():
                            teacher_outputs = teacher(**teacher_inputs)
                            t_logits = teacher_outputs.logits.detach()
                        kl = compute_distill_loss(
                            student_logits, t_logits,
                            model_inputs["labels"], temperature
                        )
                        kl_losses.append(kl)
                        del teacher_outputs, t_logits
                    kl_loss = sum(
                        weight * teacher_kl
                        for weight, teacher_kl in zip(
                            teacher_weights,
                            kl_losses,
                        )
                    )

                raw_loss = ce_coeff * ce_loss + kl_loss
                (raw_loss / loss_divisor).backward()

            if synchronize_gradients:
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                empty_device_cache(device)

            batch_loss = raw_loss.item()
            total_loss += batch_loss
            total_kl += kl_loss.item()
            total_ce += ce_loss.item()
            num_batches += 1
            if runtime.is_main_process:
                pbar.set_postfix({
                    "loss": f"{batch_loss:.3f}",
                    "kl": f"{kl_loss.item():.3f}",
                    "ce": f"{ce_loss.item():.3f}",
                })

            if runtime.is_main_process and (step + 1) % 50 == 0:
                avg_l = total_loss / num_batches
                avg_k = total_kl / num_batches
                avg_c = total_ce / num_batches
                logger.info(
                    f"Epoch {epoch} Step {step+1}/{len(dataloader)} | "
                    f"loss={batch_loss:.4f} | avg_loss={avg_l:.4f} | "
                    f"avg_kl={avg_k:.4f} | avg_ce={avg_c:.4f} | "
                    f"lr={scheduler.get_last_lr()[0]:.2e}"
                )

        avg_loss = total_loss / max(num_batches, 1)
        avg_kl = total_kl / max(num_batches, 1)
        avg_ce = total_ce / max(num_batches, 1)
        if runtime.is_main_process:
            logger.info(
                f"Epoch {epoch} avg loss: {avg_loss:.4f} "
                f"(kl={avg_kl:.4f}, ce={avg_ce:.4f})"
            )

        if (epoch + 1) % cfg.get("save_every", 1) == 0:
            save_dir = output_dir / f"epoch_{epoch}"
            save_pretrained_if_main(student, save_dir, runtime)

    if save_pretrained_if_main(student, output_dir / "final", runtime):
        logger.info("OPD training complete.")
    finish_runtime(runtime)


if __name__ == "__main__":
    main()
