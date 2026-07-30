"""Runtime-independent configuration helpers.

The torch/NPU-specific runtime is added in a separate increment.  The helpers in
this section intentionally do not import torch so environment validation and
unit tests can run even on a machine without the training stack installed.
"""

from dataclasses import dataclass
import os
from typing import Mapping, Optional


@dataclass(frozen=True)
class DistributedSettings:
    """Process coordinates supplied by torchrun."""

    rank: int
    local_rank: int
    world_size: int

    @property
    def distributed(self) -> bool:
        return self.world_size > 1


def distributed_settings(
    environ: Optional[Mapping[str, str]] = None,
) -> DistributedSettings:
    """Read torchrun process coordinates, defaulting to one local process."""
    env = os.environ if environ is None else environ
    try:
        rank = int(env.get("RANK", "0"))
        local_rank = int(env.get("LOCAL_RANK", "0"))
        world_size = int(env.get("WORLD_SIZE", "1"))
    except ValueError as exc:
        raise ValueError(
            "RANK, LOCAL_RANK and WORLD_SIZE must be integer values"
        ) from exc
    if rank < 0 or local_rank < 0 or world_size < 1 or rank >= world_size:
        raise ValueError(
            "Invalid distributed environment: "
            f"RANK={rank}, LOCAL_RANK={local_rank}, WORLD_SIZE={world_size}"
        )
    return DistributedSettings(rank, local_rank, world_size)


def _normalize_device_spec(requested: Optional[str]) -> str:
    spec = str(requested or "auto").strip().lower()
    if spec.startswith("ascend"):
        spec = "npu" + spec[len("ascend") :]
    return spec


def select_device_type(
    requested: Optional[str],
    availability: Mapping[str, bool],
) -> str:
    """Resolve a device spec without silently changing an explicit request."""
    spec = _normalize_device_spec(requested)
    if spec == "auto":
        for device_type in ("npu", "cuda", "mps"):
            if availability.get(device_type, False):
                return device_type
        return "cpu"

    device_type = spec.split(":", 1)[0]
    if device_type not in {"npu", "cuda", "mps", "cpu"}:
        raise ValueError(
            f"Unsupported device '{requested}'. Use auto, npu, cuda, mps or cpu."
        )
    if device_type != "cpu" and not availability.get(device_type, False):
        raise RuntimeError(
            f"The requested device '{requested}' is not available in this process. "
            "Run scripts/diagnose_npu.py and include its output in the feedback."
        )
    return spec


def configure_offline_environment(enabled: bool = True) -> None:
    """Configure Hugging Face and W&B to avoid outbound network access."""
    if not enabled:
        return
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ.setdefault("WANDB_MODE", "offline")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def validate_quantization(
    device,
    load_in_4bit: bool = False,
    load_in_8bit: bool = False,
) -> None:
    """Reject bitsandbytes modes on backends it cannot execute on."""
    if not (load_in_4bit or load_in_8bit):
        return
    device_type = str(device).split(":", 1)[0].lower()
    if device_type != "cuda":
        raise ValueError(
            "bitsandbytes 4-bit/8-bit quantization is CUDA-only and cannot run "
            f"on {device_type}. Disable load_in_4bit/load_in_8bit and use "
            "bfloat16 on Ascend NPU."
        )
