#!/usr/bin/env python3
"""Offline Ascend environment and project-asset diagnostics."""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import traceback


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PACKAGE_NAMES = [
    "torch",
    "torch-npu",
    "transformers",
    "accelerate",
    "peft",
    "datasets",
    "huggingface-hub",
    "safetensors",
    "tokenizers",
    "sentencepiece",
    "protobuf",
    "PyYAML",
    "Pillow",
    "numpy",
    "scipy",
    "tqdm",
    "gradio",
]
REQUIRED_PACKAGES = {
    "torch",
    "torch-npu",
    "transformers",
    "accelerate",
    "peft",
    "PyYAML",
    "Pillow",
    "numpy",
    "tqdm",
}
PATH_KEYS = {
    "model_name_or_path",
    "student_model",
    "teacher_models",
    "base_model",
    "data_path",
    "rft_data_path",
    "path",
    "image_root",
    "annotation_path",
}
MODEL_PATH_KEYS = {
    "model_name_or_path",
    "student_model",
    "teacher_models",
    "base_model",
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Diagnose offline torch-npu, HCCL, model and dataset readiness"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Optional local base-model or adapter directory to validate",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional YAML training config whose local paths should be checked",
    )
    parser.add_argument(
        "--skip_compute",
        action="store_true",
        help="Inspect NPU registration without running the bfloat16 matmul smoke test",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="npu_diagnostic.json",
        help="JSON report path; use '-' to disable file output",
    )
    return parser.parse_args()


def add_issue(report, level, code, message):
    report["issues"].append(
        {"level": level, "code": code, "message": str(message)}
    )


def command_result(command):
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=20,
        )
        return {
            "command": command,
            "returncode": completed.returncode,
            "stdout": completed.stdout[-20000:],
            "stderr": completed.stderr[-10000:],
        }
    except Exception as exc:
        return {
            "command": command,
            "returncode": None,
            "stdout": "",
            "stderr": f"{exc.__class__.__name__}: {exc}",
        }


def collect_packages(report):
    packages = {}
    for name in PACKAGE_NAMES:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
            if name in REQUIRED_PACKAGES:
                if name in {"torch", "torch-npu"}:
                    message = (
                        f"Required package '{name}' is missing. Activate the "
                        "server's preconfigured torch 2.5.1 + torch-npu 2.5.1 "
                        "environment; do not install either package blindly."
                    )
                else:
                    message = (
                        f"Required package '{name}' is missing. Install it from "
                        "the offline wheelhouse without replacing torch/torch-npu."
                    )
                add_issue(
                    report,
                    "error",
                    "missing_package",
                    message,
                )
    report["packages"] = packages

    torch_version = packages.get("torch")
    torch_npu_version = packages.get("torch-npu")
    if torch_version and not torch_version.startswith("2.5.1"):
        add_issue(
            report,
            "warning",
            "unexpected_torch_version",
            f"Targeted torch version is 2.5.1, found {torch_version}.",
        )
    if torch_npu_version and not torch_npu_version.startswith("2.5.1"):
        add_issue(
            report,
            "warning",
            "unexpected_torch_npu_version",
            f"Targeted torch-npu version is 2.5.1, found {torch_npu_version}.",
        )


def collect_npu(report, skip_compute):
    npu = {
        "torch_imported": False,
        "torch_npu_imported": False,
        "available": False,
        "device_count": 0,
        "devices": [],
        "bfloat16_smoke_test": {"status": "skipped"},
    }
    report["npu"] = npu
    try:
        import torch

        npu["torch_imported"] = True
        npu["torch_version"] = torch.__version__
        try:
            import torch_npu

            npu["torch_npu_imported"] = True
            npu["torch_npu_module_version"] = getattr(
                torch_npu,
                "__version__",
                None,
            )
        except Exception as exc:
            add_issue(
                report,
                "error",
                "torch_npu_import_failed",
                f"{exc.__class__.__name__}: {exc}",
            )
            npu["import_traceback"] = traceback.format_exc()
            return

        npu["has_torch_npu_namespace"] = hasattr(torch, "npu")
        npu["available"] = bool(torch.npu.is_available())
        if not npu["available"]:
            add_issue(
                report,
                "error",
                "npu_unavailable",
                "torch.npu.is_available() returned False.",
            )
            return

        npu["device_count"] = int(torch.npu.device_count())
        for index in range(npu["device_count"]):
            device_info = {"index": index}
            try:
                device_info["name"] = torch.npu.get_device_name(index)
            except Exception as exc:
                device_info["name_error"] = f"{exc.__class__.__name__}: {exc}"
            npu["devices"].append(device_info)

        dist = getattr(torch, "distributed", None)
        npu["distributed_available"] = bool(
            dist is not None and dist.is_available()
        )
        hccl_check = getattr(dist, "is_hccl_available", None)
        npu["hccl_available"] = (
            bool(hccl_check()) if callable(hccl_check) else None
        )

        if skip_compute:
            return
        device = torch.device("npu:0")
        torch.npu.set_device(device)
        left = torch.randn((64, 64), dtype=torch.bfloat16, device=device)
        right = torch.randn((64, 64), dtype=torch.bfloat16, device=device)
        output = left @ right
        torch.npu.synchronize()
        finite = bool(torch.isfinite(output).all().cpu().item())
        checksum = float(output.float().mean().cpu().item())
        npu["bfloat16_smoke_test"] = {
            "status": "passed" if finite else "failed",
            "device": str(device),
            "shape": list(output.shape),
            "finite": finite,
            "mean": checksum,
        }
        if not finite:
            add_issue(
                report,
                "error",
                "npu_compute_nonfinite",
                "The bfloat16 NPU matrix multiplication produced NaN/Inf.",
            )
    except Exception as exc:
        npu["bfloat16_smoke_test"] = {
            "status": "failed",
            "error": f"{exc.__class__.__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
        add_issue(
            report,
            "error",
            "npu_compute_failed",
            f"{exc.__class__.__name__}: {exc}",
        )


def resolve_path(value):
    path = Path(os.path.expandvars(os.path.expanduser(str(value))))
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def validate_model_directory(path, report, label="model"):
    result = {
        "label": label,
        "path": str(path),
        "exists": path.is_dir(),
        "kind": None,
        "missing": [],
    }
    if not path.is_dir():
        add_issue(
            report,
            "error",
            "missing_model_directory",
            f"{label} directory does not exist: {path}",
        )
        return result

    adapter_config = path / "adapter_config.json"
    is_adapter = adapter_config.is_file()
    result["kind"] = "adapter" if is_adapter else "full_model"
    common_candidates = [
        "tokenizer_config.json",
        "tokenizer.json",
        "special_tokens_map.json",
    ]
    if not (path / "config.json").is_file() and not is_adapter:
        result["missing"].append("config.json")
    if not any((path / name).is_file() for name in common_candidates):
        result["missing"].append("tokenizer files")

    if is_adapter:
        if not any(
            (path / name).is_file()
            for name in ("adapter_model.safetensors", "adapter_model.bin")
        ):
            result["missing"].append("adapter weights")
        try:
            adapter = json.loads(adapter_config.read_text(encoding="utf-8"))
            result["base_model_name_or_path"] = adapter.get(
                "base_model_name_or_path"
            )
            base_model_path = result["base_model_name_or_path"]
            if (
                base_model_path
                and not os.environ.get("TVP_BASE_MODEL_PATH")
                and not resolve_path(base_model_path).is_dir()
            ):
                add_issue(
                    report,
                    "warning",
                    "adapter_base_requires_override",
                    "The adapter's recorded base model is not a local directory: "
                    f"{base_model_path}. Set TVP_BASE_MODEL_PATH to the complete "
                    "offline base-model snapshot before loading this adapter.",
                )
        except Exception as exc:
            result["adapter_config_error"] = (
                f"{exc.__class__.__name__}: {exc}"
            )
            result["missing"].append("readable adapter_config.json")
    else:
        weight_files = list(path.glob("*.safetensors"))
        weight_files += list(path.glob("pytorch_model*.bin"))
        if not weight_files:
            result["missing"].append("model weights")
        for index_name in (
            "model.safetensors.index.json",
            "pytorch_model.bin.index.json",
        ):
            index_path = path / index_name
            if not index_path.is_file():
                continue
            try:
                index_data = json.loads(index_path.read_text(encoding="utf-8"))
                shard_names = sorted(
                    set(index_data.get("weight_map", {}).values())
                )
                if not shard_names:
                    result["missing"].append(
                        f"weight shards listed by {index_name}"
                    )
                for shard_name in shard_names:
                    if not (path / shard_name).is_file():
                        result["missing"].append(shard_name)
            except Exception as exc:
                result["weight_index_error"] = (
                    f"{index_name}: {exc.__class__.__name__}: {exc}"
                )
                result["missing"].append(f"readable {index_name}")
        if not any(
            (path / name).is_file()
            for name in ("preprocessor_config.json", "processor_config.json")
        ):
            result["missing"].append("vision processor config")

    if result["missing"]:
        add_issue(
            report,
            "error",
            "incomplete_model_snapshot",
            f"{label} at {path} is missing: {', '.join(result['missing'])}",
        )
    return result


def collect_model_assets(report, model_path):
    report["model_assets"] = []
    if model_path:
        report["model_assets"].append(
            validate_model_directory(
                resolve_path(model_path),
                report,
                label="--model_path",
            )
        )
    base_override = os.environ.get("TVP_BASE_MODEL_PATH")
    if base_override:
        report["model_assets"].append(
            validate_model_directory(
                resolve_path(base_override),
                report,
                label="TVP_BASE_MODEL_PATH",
            )
        )


def walk_config_paths(value, prefix=""):
    if isinstance(value, dict):
        for key, child in value.items():
            child_prefix = f"{prefix}.{key}" if prefix else key
            if key in PATH_KEYS:
                if isinstance(child, list):
                    for index, item in enumerate(child):
                        yield f"{child_prefix}[{index}]", item
                else:
                    yield child_prefix, child
            yield from walk_config_paths(child, child_prefix)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from walk_config_paths(child, f"{prefix}[{index}]")


def inspect_jsonl(path, report, max_records=100):
    """Parse a bounded JSONL sample so empty/corrupt data fails before training."""
    result = {
        "sample_limit": max_records,
        "records_checked": 0,
        "nonempty_lines_seen": 0,
        "malformed_lines": [],
    }
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            result["nonempty_lines_seen"] += 1
            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError(
                        f"expected a JSON object, got {type(record).__name__}"
                    )
                result["records_checked"] += 1
            except Exception as exc:
                result["malformed_lines"].append(
                    {
                        "line": line_number,
                        "error": f"{exc.__class__.__name__}: {exc}",
                    }
                )
            if result["nonempty_lines_seen"] >= max_records:
                break

    if result["nonempty_lines_seen"] == 0:
        add_issue(
            report,
            "error",
            "empty_jsonl",
            f"JSONL file contains no records: {path}",
        )
    if result["malformed_lines"]:
        first = result["malformed_lines"][0]
        add_issue(
            report,
            "error",
            "malformed_jsonl",
            f"JSONL parse failed at {path}:{first['line']}: {first['error']}",
        )
    return result


def find_sample_image(path):
    """Return one image below a configured root without building a full file list."""
    for current_root, directory_names, file_names in os.walk(path):
        directory_names.sort()
        for file_name in sorted(file_names):
            candidate = Path(current_root) / file_name
            if candidate.suffix.lower() in IMAGE_SUFFIXES:
                return candidate
    return None


def collect_config_assets(report, config_path):
    report["config_assets"] = None
    if not config_path:
        return
    path = resolve_path(config_path)
    result = {"path": str(path), "exists": path.is_file(), "paths": []}
    report["config_assets"] = result
    if not path.is_file():
        add_issue(
            report,
            "error",
            "missing_config",
            f"Config file does not exist: {path}",
        )
        return
    try:
        import yaml

        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        for key, raw_value in walk_config_paths(config):
            if raw_value is None or not isinstance(raw_value, (str, Path)):
                continue
            resolved = resolve_path(raw_value)
            entry = {
                "key": key,
                "value": str(raw_value),
                "resolved": str(resolved),
                "exists": resolved.exists(),
            }
            result["paths"].append(entry)
            if not entry["exists"]:
                add_issue(
                    report,
                    "error",
                    "missing_config_asset",
                    f"{key} does not exist: {resolved}",
                )
                continue

            leaf_key = key.rsplit(".", 1)[-1].split("[", 1)[0]
            if resolved.is_file() and resolved.suffix.lower() == ".jsonl":
                entry["jsonl"] = inspect_jsonl(resolved, report)
            if leaf_key == "image_root" and resolved.is_dir():
                sample_image = find_sample_image(resolved)
                entry["sample_image"] = (
                    str(sample_image) if sample_image is not None else None
                )
                if sample_image is None:
                    add_issue(
                        report,
                        "error",
                        "empty_image_root",
                        f"{key} contains no supported image files: {resolved}",
                    )
            if leaf_key in MODEL_PATH_KEYS and resolved.is_dir():
                entry["model"] = validate_model_directory(
                    resolved,
                    report,
                    label=key,
                )
    except Exception as exc:
        result["error"] = f"{exc.__class__.__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
        add_issue(report, "error", "config_parse_failed", result["error"])


def print_summary(report):
    print("=" * 72)
    print("Thinking with Visual Primitives - Ascend offline diagnostic")
    print("=" * 72)
    print(
        f"Python: {report['system']['python']} | "
        f"Platform: {report['system']['platform']}"
    )
    packages = report.get("packages", {})
    print(
        "Versions: "
        f"torch={packages.get('torch')} "
        f"torch-npu={packages.get('torch-npu')} "
        f"transformers={packages.get('transformers')} "
        f"peft={packages.get('peft')} "
        f"accelerate={packages.get('accelerate')}"
    )
    npu = report.get("npu", {})
    print(
        f"NPU: available={npu.get('available')} "
        f"count={npu.get('device_count')} "
        f"bf16={npu.get('bfloat16_smoke_test', {}).get('status')}"
    )
    smi = report.get("npu_smi", {})
    print("\n--- npu-smi info ---")
    print(smi.get("stdout") or smi.get("stderr") or "no output")
    print("--- issues ---")
    if not report["issues"]:
        print("[OK] No blocking issue detected.")
    for issue in report["issues"]:
        print(
            f"[{issue['level'].upper()}] {issue['code']}: "
            f"{issue['message']}"
        )
    print("=" * 72)


def main():
    args = parse_args()
    report = {
        "system": {
            "python": sys.version,
            "executable": sys.executable,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "project_root": str(PROJECT_ROOT),
        },
        "environment": {
            name: os.environ.get(name)
            for name in (
                "ASCEND_HOME_PATH",
                "ASCEND_OPP_PATH",
                "ASCEND_RT_VISIBLE_DEVICES",
                "HCCL_CONNECT_TIMEOUT",
                "HF_HUB_OFFLINE",
                "TRANSFORMERS_OFFLINE",
                "TVP_BASE_MODEL_PATH",
                "LD_LIBRARY_PATH",
                "PYTHONPATH",
            )
        },
        "issues": [],
    }
    report["npu_smi"] = command_result(["npu-smi", "info"])
    if report["npu_smi"]["returncode"] != 0:
        add_issue(
            report,
            "error",
            "npu_smi_failed",
            report["npu_smi"]["stderr"] or "npu-smi returned non-zero",
        )

    collect_packages(report)
    collect_npu(report, args.skip_compute)
    collect_model_assets(report, args.model_path)
    collect_config_assets(report, args.config)

    print_summary(report)
    if args.output != "-":
        output_path = resolve_path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"JSON report: {output_path}")

    has_errors = any(
        issue["level"] == "error" for issue in report["issues"]
    )
    print(f"DIAGNOSTIC_RESULT={'FAIL' if has_errors else 'PASS'}")
    return 1 if has_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
