"""Shared model/processor loading for offline accelerator inference."""

import gc

from transformers import AutoProcessor

from model import VisualPrimitiveVLM
from .runtime import (
    empty_device_cache,
    synchronize_device,
    unwrap_model,
    validate_quantization,
)


def load_inference_model(
    model_path,
    device,
    load_in_4bit: bool = False,
    local_files_only: bool = True,
    freeze_vision_tower: bool = True,
):
    """Load locally, then move non-quantized weights to the selected device."""
    validate_quantization(device, load_in_4bit, False)
    model = VisualPrimitiveVLM.from_pretrained(
        model_path,
        device_map=str(device) if load_in_4bit else None,
        load_in_4bit=load_in_4bit,
        local_files_only=local_files_only,
        freeze_vision_tower=freeze_vision_tower,
        attn_implementation="eager" if device.type == "npu" else None,
        gradient_checkpointing=False,
    )
    if not load_in_4bit:
        model.to(device)
    model.eval()
    return model


def load_inference_processor(model, local_files_only=None):
    """Load the base-model processor used by an adapter checkpoint."""
    if local_files_only is None:
        local_files_only = model.local_files_only
    processor_path = getattr(
        model,
        "base_model_path",
        model.tokenizer.name_or_path,
    )
    try:
        return AutoProcessor.from_pretrained(
            processor_path,
            trust_remote_code=True,
            local_files_only=local_files_only,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Unable to load processor from '{processor_path}'. Copy the complete "
            "base-model snapshot to the offline server."
        ) from exc


def release_inference_model(model, device) -> None:
    """Move ordinary weights to CPU and reclaim backend allocator cache."""
    try:
        unwrap_model(model.vlm).to("cpu")
    except Exception:
        pass
    gc.collect()
    empty_device_cache(device)
    synchronize_device(device)
