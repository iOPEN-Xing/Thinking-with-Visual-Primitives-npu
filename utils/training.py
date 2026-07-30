"""Small shared helpers for single-process and distributed training."""

from contextlib import nullcontext
import math

from .runtime import unwrap_model


def _validate_accumulation_arguments(
    num_batches: int,
    gradient_accumulation_steps: int,
) -> None:
    if num_batches < 1:
        raise ValueError("num_batches must be at least 1")
    if gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be at least 1")


def optimizer_steps_per_epoch(
    num_batches: int,
    gradient_accumulation_steps: int,
) -> int:
    """Count optimizer updates, including a final partial accumulation window."""
    _validate_accumulation_arguments(num_batches, gradient_accumulation_steps)
    return math.ceil(num_batches / gradient_accumulation_steps)


def accumulation_window_size(
    batch_index: int,
    num_batches: int,
    gradient_accumulation_steps: int,
) -> int:
    """Return the real size of this batch's accumulation window."""
    _validate_accumulation_arguments(num_batches, gradient_accumulation_steps)
    if batch_index < 0 or batch_index >= num_batches:
        raise ValueError(
            f"batch_index must be in [0, {num_batches}), got {batch_index}"
        )
    window_start = (batch_index // gradient_accumulation_steps) * (
        gradient_accumulation_steps
    )
    return min(gradient_accumulation_steps, num_batches - window_start)


def should_step_optimizer(
    batch_index: int,
    num_batches: int,
    gradient_accumulation_steps: int,
) -> bool:
    """Return whether this batch closes a full or final partial window."""
    accumulation_window_size(
        batch_index,
        num_batches,
        gradient_accumulation_steps,
    )
    return (
        (batch_index + 1) % gradient_accumulation_steps == 0
        or batch_index + 1 == num_batches
    )


def accumulation_sync_context(model, synchronize: bool):
    """Skip DDP gradient all-reduce for non-boundary accumulation batches."""
    no_sync = getattr(model, "no_sync", None)
    if not synchronize and callable(no_sync):
        return no_sync()
    return nullcontext()


def validate_nonempty_dataset(dataset, label: str = "training dataset"):
    """Fail before model training when a configured dataset has no samples."""
    if len(dataset) < 1:
        raise ValueError(
            f"{label} contains no samples. Check the JSONL/annotation path, "
            "filter settings, and data preparation output."
        )
    return dataset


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
