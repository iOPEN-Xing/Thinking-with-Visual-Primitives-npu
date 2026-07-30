"""Device, offline and distributed runtime helpers."""

from dataclasses import dataclass
import importlib
import os
import random
from typing import Any, Mapping, Optional


@dataclass(frozen=True)
class DistributedSettings:
    """Process coordinates supplied by torchrun."""

    rank: int
    local_rank: int
    world_size: int

    @property
    def distributed(self) -> bool:
        return self.world_size > 1


@dataclass(frozen=True)
class RuntimeContext:
    """Resolved execution context for one process."""

    device: Any
    settings: DistributedSettings
    backend: str

    @property
    def rank(self) -> int:
        return self.settings.rank

    @property
    def local_rank(self) -> int:
        return self.settings.local_rank

    @property
    def world_size(self) -> int:
        return self.settings.world_size

    @property
    def distributed(self) -> bool:
        return self.settings.distributed

    @property
    def is_main_process(self) -> bool:
        return self.rank == 0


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


def offline_enabled(
    explicit: Optional[bool] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> bool:
    """Resolve local-only mode from an explicit setting or standard env flags."""
    if explicit is not None:
        return bool(explicit)
    env = os.environ if environ is None else environ
    truthy = {"1", "true", "yes", "on"}
    return any(
        str(env.get(name, "")).strip().lower() in truthy
        for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    )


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


def _get_torch(torch_module=None):
    if torch_module is not None:
        return torch_module
    try:
        return importlib.import_module("torch")
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is not installed. Use the server's preinstalled "
            "torch 2.5.1 + torch-npu 2.5.1 environment."
        ) from exc


def _try_enable_npu(torch_module) -> None:
    try:
        # torch-npu performs backend/operator registration as an import side
        # effect. A pre-existing ``torch.npu`` namespace does not prove that
        # registration has completed.
        importlib.import_module("torch_npu")
    except ImportError:
        return


def _is_available(backend) -> bool:
    checker = getattr(backend, "is_available", None)
    if checker is None:
        return False
    try:
        return bool(checker())
    except Exception:
        return False


def device_availability(torch_module=None) -> dict:
    """Return accelerator availability after registering torch_npu if present."""
    torch_module = _get_torch(torch_module)
    _try_enable_npu(torch_module)
    mps_backend = getattr(getattr(torch_module, "backends", None), "mps", None)
    return {
        "npu": _is_available(getattr(torch_module, "npu", None)),
        "cuda": _is_available(getattr(torch_module, "cuda", None)),
        "mps": _is_available(mps_backend),
    }


def _backend_name(device_type: str) -> str:
    return {"npu": "hccl", "cuda": "nccl"}.get(device_type, "gloo")


def _accelerator_module(device, torch_module):
    if device.type == "npu":
        return getattr(torch_module, "npu", None)
    if device.type == "cuda":
        return getattr(torch_module, "cuda", None)
    return None


def seed_everything(seed: int, device, torch_module=None) -> None:
    """Seed Python, torch and the selected accelerator for one process."""
    torch_module = _get_torch(torch_module)
    random.seed(seed)
    torch_module.manual_seed(seed)
    accelerator = _accelerator_module(device, torch_module)
    manual_seed_all = getattr(accelerator, "manual_seed_all", None)
    if manual_seed_all is not None:
        manual_seed_all(seed)


def initialize_runtime(
    requested_device: Optional[str] = "auto",
    seed: int = 42,
    environ: Optional[Mapping[str, str]] = None,
    torch_module=None,
) -> RuntimeContext:
    """Resolve the local device and initialize HCCL/NCCL when run by torchrun."""
    torch_module = _get_torch(torch_module)
    settings = distributed_settings(environ)
    selected = select_device_type(
        requested_device,
        availability=device_availability(torch_module),
    )
    device_type = selected.split(":", 1)[0]
    if device_type in {"npu", "cuda"} and ":" not in selected:
        index = settings.local_rank if settings.distributed else 0
        selected = f"{device_type}:{index}"
    device = torch_module.device(selected)

    accelerator = _accelerator_module(device, torch_module)
    set_device = getattr(accelerator, "set_device", None)
    if set_device is not None:
        set_device(device)

    backend = _backend_name(device.type)
    if settings.distributed:
        dist = torch_module.distributed
        if not dist.is_available():
            raise RuntimeError("torch.distributed is unavailable in this PyTorch build")
        if not dist.is_initialized():
            dist.init_process_group(backend=backend, init_method="env://")

    seed_everything(seed + settings.rank, device, torch_module)
    return RuntimeContext(device=device, settings=settings, backend=backend)


def empty_device_cache(device, torch_module=None) -> None:
    """Release unused blocks from the selected accelerator allocator."""
    torch_module = _get_torch(torch_module)
    accelerator = _accelerator_module(device, torch_module)
    empty_cache = getattr(accelerator, "empty_cache", None)
    if empty_cache is not None:
        empty_cache()


def synchronize_device(device, torch_module=None) -> None:
    """Wait for queued work on CUDA/NPU; CPU and MPS are no-ops."""
    torch_module = _get_torch(torch_module)
    accelerator = _accelerator_module(device, torch_module)
    synchronize = getattr(accelerator, "synchronize", None)
    if synchronize is not None:
        synchronize()


def distributed_any(value: bool, runtime: RuntimeContext, torch_module=None) -> bool:
    """Return whether any rank reported a true flag."""
    if not runtime.distributed:
        return bool(value)
    torch_module = _get_torch(torch_module)
    flag = torch_module.tensor(
        1.0 if value else 0.0,
        dtype=torch_module.float32,
        device=runtime.device,
    )
    torch_module.distributed.all_reduce(
        flag,
        op=torch_module.distributed.ReduceOp.MAX,
    )
    return bool(flag.item())


def device_memory_allocated(device, torch_module=None) -> int:
    """Return bytes currently allocated by the selected accelerator."""
    torch_module = _get_torch(torch_module)
    accelerator = _accelerator_module(device, torch_module)
    memory_allocated = getattr(accelerator, "memory_allocated", None)
    if memory_allocated is None:
        return 0
    return int(memory_allocated(device))


def move_tensors_to_device(
    batch: Mapping[str, Any],
    device,
    non_blocking: bool = False,
    is_tensor=None,
) -> dict:
    """Move tensor values in a collator batch while preserving metadata."""
    if is_tensor is None:
        torch_module = _get_torch()
        is_tensor = torch_module.is_tensor
    return {
        key: (
            value.to(device, non_blocking=non_blocking)
            if is_tensor(value)
            else value
        )
        for key, value in batch.items()
    }


def unwrap_model(model):
    """Remove one or more DistributedDataParallel-style wrappers."""
    seen = set()
    while hasattr(model, "module") and id(model) not in seen:
        seen.add(id(model))
        model = model.module
    return model


def wrap_model(
    model,
    runtime: RuntimeContext,
    find_unused_parameters: bool = False,
    torch_module=None,
):
    """Wrap a model in DDP using the current CUDA/NPU device."""
    if not runtime.distributed:
        return model
    torch_module = _get_torch(torch_module)
    kwargs = {
        "broadcast_buffers": False,
        "find_unused_parameters": find_unused_parameters,
    }
    if runtime.device.type in {"npu", "cuda"}:
        kwargs["device_ids"] = [runtime.device.index]
        kwargs["output_device"] = runtime.device.index
    ddp_class = torch_module.nn.parallel.DistributedDataParallel
    return ddp_class(model, **kwargs)


def create_distributed_sampler(
    dataset,
    runtime: RuntimeContext,
    shuffle: bool = True,
    seed: int = 42,
    sampler_class=None,
):
    """Create a rank-aware sampler, or return ``None`` for one process."""
    if not runtime.distributed:
        return None
    if sampler_class is None:
        torch_module = _get_torch()
        sampler_class = torch_module.utils.data.DistributedSampler
    return sampler_class(
        dataset,
        num_replicas=runtime.world_size,
        rank=runtime.rank,
        shuffle=shuffle,
        seed=seed,
    )


def finish_runtime(runtime: RuntimeContext, torch_module=None) -> None:
    """Synchronize workers and release the process group."""
    if not runtime.distributed:
        return
    torch_module = _get_torch(torch_module)
    dist = torch_module.distributed
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
