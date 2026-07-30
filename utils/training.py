"""Small shared helpers for single-process and distributed training."""

import math

from .runtime import unwrap_model


def optimizer_steps_per_epoch(
    num_batches: int,
    gradient_accumulation_steps: int,
) -> int:
    """Count optimizer updates, including a final partial accumulation window."""
    if gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be at least 1")
    return math.ceil(num_batches / gradient_accumulation_steps)


def set_dataloader_epoch(dataloader, epoch: int) -> None:
    """Advance a DistributedSampler deterministically when one is attached."""
    set_epoch = getattr(getattr(dataloader, "sampler", None), "set_epoch", None)
    if set_epoch is not None:
        set_epoch(epoch)


def save_pretrained_if_main(model, save_directory, runtime) -> bool:
    """Save the underlying model only from rank zero."""
    if not runtime.is_main_process:
        return False
    unwrap_model(model).save_pretrained(str(save_directory))
    return True
