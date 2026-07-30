"""
Pretraining script for visual primitive grounding.

This script trains the model to output bounding boxes and points
using next-token prediction on large-scale detection/grounding data.
"""

import os
import sys
import argparse
from pathlib import Path
import yaml

import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model, PeftModel
from tqdm import tqdm

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from model import VisualPrimitiveVLM
from data.datasets_pretrain import JSONLGroundingDataset, COCODetectionDataset
from data.collators import ConversationCollator
from data.transforms import ImageTransform
from utils.logging import setup_logger
from utils.checkpoint import load_checkpoint
from utils.runtime import (
    configure_offline_environment,
    create_distributed_sampler,
    distributed_any,
    empty_device_cache,
    finish_runtime,
    initialize_runtime,
    move_tensors_to_device,
    unwrap_model,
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


def diagnose_nan_in_model(model, model_inputs, logger):
    """
    When loss is NaN, run a diagnostic forward pass with hooks
    to locate which layer produces the first NaN/Inf.
    """
    logger.error("=" * 60)
    logger.error("NAN/INF DIAGNOSTIC — Locating source of numerical instability")
    logger.error("=" * 60)

    # 1. Print input tensor statistics
    logger.error("[Inputs]")
    for k, v in model_inputs.items():
        if isinstance(v, torch.Tensor):
            nan_count = v.isnan().sum().item()
            inf_count = v.isinf().sum().item()
            if torch.is_floating_point(v) or torch.is_complex(v):
                stats = (
                    f"min={v.min().item():.4f}, max={v.max().item():.4f}, "
                    f"mean={v.mean().item():.4f}, "
                )
            else:
                stats = "dtype=integer/bool (skipped mean), "
            logger.error(
                f"  {k}: shape={list(v.shape)}, dtype={v.dtype}, device={v.device}, "
                f"{stats}nan={nan_count}, inf={inf_count}"
            )

    # 2. Register forward hooks on all modules
    first_nan_layer = [None]
    hooks = []

    def make_hook(name):
        def hook(module, input, output):
            if first_nan_layer[0] is not None:
                return
            # Check output
            tensors_to_check = []
            if isinstance(output, torch.Tensor):
                tensors_to_check.append(("output", output))
            elif isinstance(output, (tuple, list)):
                for i, o in enumerate(output):
                    if isinstance(o, torch.Tensor):
                        tensors_to_check.append((f"output[{i}]", o))
            elif isinstance(output, dict):
                for k, v in output.items():
                    if isinstance(v, torch.Tensor):
                        tensors_to_check.append((f"output['{k}']", v))
            for tensor_name, tensor in tensors_to_check:
                if tensor.isnan().any() or tensor.isinf().any():
                    first_nan_layer[0] = (name, module.__class__.__name__, tensor_name)
                    nan_count = tensor.isnan().sum().item()
                    inf_count = tensor.isinf().sum().item()
                    logger.error(
                        f"[FIRST NAN] Layer: {name} ({module.__class__.__name__}) | {tensor_name} | "
                        f"shape={list(tensor.shape)}, nan={nan_count}, inf={inf_count}, "
                        f"min={tensor.min().item():.4f}, max={tensor.max().item():.4f}"
                    )
        return hook

    for name, module in model.named_modules():
        if len(list(module.children())) == 0:  # leaf modules only
            hooks.append(module.register_forward_hook(make_hook(name)))

    # 3. Re-run forward with no_grad (diagnostic only)
    with torch.no_grad():
        try:
            _ = model(**model_inputs)
        except Exception as e:
            logger.error(f"Diagnostic forward failed: {e}")

    # 4. Cleanup hooks
    for h in hooks:
        h.remove()

    if first_nan_layer[0] is None:
        logger.error("[Result] No NaN/Inf found in any layer's output during diagnostic forward.")
        logger.error("         NaN may originate from: loss computation, gradient, or backward pass.")
    else:
        logger.error(f"[Result] First NaN/Inf detected at: {first_nan_layer[0][0]} ({first_nan_layer[0][1]})")

    logger.error("=" * 60)
    raise RuntimeError(f"Training stopped for NaN diagnosis. See logs above. First NaN layer: {first_nan_layer[0]}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/pretrain.yaml")
    parser.add_argument("--output_dir", type=str, default="outputs/pretrain")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--use_wandb", action="store_true", help="Enable wandb logging")
    parser.add_argument("--wandb_project", type=str, default="visual-primitives")
    parser.add_argument("--wandb_run_name", type=str, default="pretrain")
    parser.add_argument(
        "--smoke_test",
        action="store_true",
        help="Run one training batch and save a checkpoint for server validation.",
    )
    return parser.parse_args()


def load_config(config_path: str):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def build_model(cfg: dict, device, skip_lora: bool = False):
    quantized = cfg.get("load_in_4bit", False) or cfg.get("load_in_8bit", False)
    model = VisualPrimitiveVLM(
        model_name_or_path=cfg["model_name_or_path"],
        use_spatial_compression=cfg.get("use_spatial_compression", False),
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

    if cfg.get("use_lora", False) and not skip_lora:
        lora_cfg = LoraConfig(
            r=cfg.get("lora_r", 64),
            lora_alpha=cfg.get("lora_alpha", 128),
            target_modules=cfg.get("lora_target_modules", ["q_proj", "v_proj"]),
            lora_dropout=cfg.get("lora_dropout", 0.05),
            bias="none",
            task_type="CAUSAL_LM",
        )
        model.vlm = get_peft_model(model.vlm, lora_cfg)
        model.vlm.print_trainable_parameters()

    return model


def build_dataloader(cfg: dict, tokenizer, runtime):
    ds_type = cfg["dataset_type"]
    if ds_type == "jsonl":
        dataset = JSONLGroundingDataset(
            jsonl_path=cfg["data_path"],
            image_root=cfg.get("image_root"),
        )
    elif ds_type == "coco":
        dataset = COCODetectionDataset(
            image_root=cfg["image_root"],
            annotation_path=cfg["annotation_path"],
        )
    else:
        raise ValueError(f"Unknown dataset_type: {ds_type}")
    validate_nonempty_dataset(dataset, f"{ds_type} pretraining dataset")

    transform = ImageTransform(image_size=cfg.get("image_size", 448))
    collator = ConversationCollator(
        tokenizer=tokenizer,
        image_transform=transform,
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
    log_every=50,
    wandb_run=None,
    max_grad_norm=1.0,
    max_batches=None,
):
    model.train()
    total_loss = 0.0
    num_batches = 0
    nan_streak = 0          # consecutive NaN losses
    training_batch_count = min(
        len(dataloader),
        max_batches if max_batches is not None else len(dataloader),
    )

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
        # Move all tensor items to device and pass to model
        batch = move_tensors_to_device(batch, runtime.device)
        model_inputs = {
            k: v for k, v in batch.items() if isinstance(v, torch.Tensor)
        }
        with accumulation_sync_context(model, synchronize_gradients):
            outputs = model(**model_inputs)
            raw_loss = outputs.loss
            local_nonfinite_loss = not bool(torch.isfinite(raw_loss).item())
            any_nonfinite_loss = distributed_any(
                local_nonfinite_loss,
                runtime,
            )

            # A rank that skips backward while its peers enter DDP backward can
            # deadlock HCCL. All ranks therefore make the same fail/continue
            # decision before backward.
            if any_nonfinite_loss:
                nan_streak += 1
                if local_nonfinite_loss:
                    logger.error(
                        f"Epoch {epoch} Step {step+1}: local loss is nan/inf "
                        f"(streak={nan_streak}, rank={runtime.rank})"
                    )
                else:
                    logger.error(
                        f"Epoch {epoch} Step {step+1}: another rank reported "
                        "a nan/inf loss"
                    )
                optimizer.zero_grad()
                if runtime.distributed:
                    raise RuntimeError(
                        "Distributed training stopped because at least one rank "
                        "produced a non-finite loss. Re-run the failing setup on "
                        "one NPU with ASCEND_LAUNCH_BLOCKING=1 for diagnosis."
                    )
                if nan_streak == 1 or nan_streak % 10 == 0:
                    try:
                        diagnose_nan_in_model(
                            unwrap_model(model),
                            model_inputs,
                            logger,
                        )
                    except Exception as diag_err:
                        logger.error(f"NaN diagnosis failed: {diag_err}")
                if nan_streak >= 50:
                    raise RuntimeError(
                        f"Training diverged: {nan_streak} consecutive NaN "
                        "losses. Stopping."
                    )
                if max_batches is not None:
                    raise RuntimeError(
                        "Smoke test produced non-finite loss; inspect train.log "
                        "and the NaN diagnostic above."
                    )
                if step + 1 == training_batch_count:
                    break
                continue

            nan_streak = 0
            loss = raw_loss / loss_divisor
            loss.float().backward()

        if synchronize_gradients:
            # Check for nan gradients before stepping
            local_nan_grad = False
            bad_param_name = None
            for name, p in model.named_parameters():
                if p.grad is not None and not torch.isfinite(p.grad).all():
                    local_nan_grad = True
                    bad_param_name = name
                    break
            any_nan_grad = distributed_any(local_nan_grad, runtime)

            if any_nan_grad:
                if local_nan_grad:
                    logger.error(
                        f"Epoch {epoch} Step {step+1}: NaN/Inf gradient in "
                        f"'{bad_param_name}' — skipping step and zeroing gradients"
                    )
                else:
                    logger.error(
                        f"Epoch {epoch} Step {step+1}: another rank reported "
                        "a NaN/Inf gradient — skipping the optimizer step"
                    )
                optimizer.zero_grad()
                if max_batches is not None:
                    raise RuntimeError(
                        "Smoke test produced non-finite gradients in "
                        f"'{bad_param_name or 'another rank'}'; inspect train.log."
                    )
            else:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_grad_norm,
                )
                if grad_norm > max_grad_norm * 0.9:
                    logger.warning(
                        f"Epoch {epoch} Step {step+1}: grad_norm={grad_norm:.2f} "
                        "is close to clip threshold"
                    )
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

        # Log intermediate loss
        if (step + 1) % log_every == 0:
            current_loss = total_loss / max(num_batches, 1)
            lr = scheduler.get_last_lr()[0]
            msg = f"Epoch {epoch} Step {step+1}/{training_batch_count} | loss={raw_loss_value:.4f} | avg_loss={current_loss:.4f} | lr={lr:.2e}"
            if runtime.is_main_process:
                logger.info(msg)
            if wandb_run is not None:
                wandb_run.log({
                    "train/loss": raw_loss_value,
                    "train/avg_loss": current_loss,
                    "train/lr": lr,
                    "train/step": step + 1,
                    "train/epoch": epoch,
                })
        if step + 1 == training_batch_count:
            break

    avg_loss = total_loss / max(num_batches, 1)
    if runtime.is_main_process:
        logger.info(f"Epoch {epoch} avg loss: {avg_loss:.4f}")
    if wandb_run is not None:
        wandb_run.log({"train/epoch_avg_loss": avg_loss, "train/epoch": epoch})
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
        f"pretrain.rank{runtime.rank}",
        log_file=str(output_dir / "train.log") if runtime.is_main_process else None,
    )
    if runtime.is_main_process:
        if args.smoke_test:
            logger.info("Smoke-test mode: running exactly one training batch.")
        logger.info(f"Config: {cfg}")
        logger.info(
            f"Runtime: device={device}, backend={runtime.backend}, "
            f"world_size={runtime.world_size}"
        )

    # Optional: wandb
    wandb_run = None
    if args.use_wandb and runtime.is_main_process:
        try:
            import wandb
            wandb_run = wandb.init(
                project=args.wandb_project,
                name=args.wandb_run_name,
                config=cfg,
            )
            logger.info("Wandb initialized.")
        except Exception as e:
            logger.warning(f"Wandb init failed: {e}")

    resume_path = Path(args.resume) if args.resume else None
    adapter_resume = bool(
        resume_path
        and resume_path.is_dir()
        and (resume_path / "adapter_config.json").exists()
    )

    model = build_model(cfg, device, skip_lora=adapter_resume)
    quantized = cfg.get("load_in_4bit", False) or cfg.get("load_in_8bit", False)
    if not quantized:
        model.to(device)
    if adapter_resume:
        model.vlm = PeftModel.from_pretrained(
            model.vlm,
            str(resume_path),
            is_trainable=True,
            local_files_only=cfg.get(
                "local_files_only",
                cfg.get("offline", False),
            ),
        )
        empty_device_cache(device)

    tokenizer = model.tokenizer

    dataloader = build_dataloader(cfg, tokenizer, runtime)

    # Optimizer & scheduler
    grad_accum = cfg.get("gradient_accumulation_steps", 1)
    max_batches = 1 if args.smoke_test else None
    batches_per_epoch = min(len(dataloader), max_batches or len(dataloader))
    steps_per_epoch = optimizer_steps_per_epoch(batches_per_epoch, grad_accum)
    run_epochs = 1 if args.smoke_test else cfg["epochs"]
    total_steps = steps_per_epoch * run_epochs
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
    global_step = 0
    if resume_path:
        if adapter_resume:
            if resume_path.name.startswith("epoch_"):
                start_epoch = int(resume_path.name.split("_")[-1]) + 1
            logger.info(f"Resumed PEFT adapter from {resume_path}, starting at epoch {start_epoch}")
        else:
            start_epoch, global_step = load_checkpoint(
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

    log_every = cfg.get("log_every", 50)
    max_grad_norm = cfg.get("max_grad_norm", 0.5)
    end_epoch = (
        min(cfg["epochs"], start_epoch + 1)
        if args.smoke_test
        else cfg["epochs"]
    )
    for epoch in range(start_epoch, end_epoch):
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
            log_every,
            wandb_run,
            max_grad_norm,
            max_batches=max_batches,
        )
        global_step += steps_per_epoch

        if (epoch + 1) % cfg.get("save_every", 1) == 0:
            save_dir = output_dir / f"epoch_{epoch}"
            if save_pretrained_if_main(model, save_dir, runtime):
                logger.info(f"Model saved to {save_dir}")

    if save_pretrained_if_main(model, output_dir / "final", runtime):
        logger.info("Pretraining complete.")

    if wandb_run is not None:
        wandb_run.finish()
    finish_runtime(runtime)


if __name__ == "__main__":
    main()
