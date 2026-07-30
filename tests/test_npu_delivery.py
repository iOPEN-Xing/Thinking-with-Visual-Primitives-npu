import hashlib
from pathlib import Path
import unittest

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent
NPU_CONFIG_NAMES = [
    "pretrain_910b.yaml",
    "sft_box_910b.yaml",
    "sft_point_910b.yaml",
    "rft_910b.yaml",
    "rl_box_910b.yaml",
    "rl_point_910b.yaml",
    "opd_910b.yaml",
]


class NPUConfigurationTests(unittest.TestCase):
    def test_all_shipped_configs_use_portable_device_selection(self):
        for path in sorted((PROJECT_ROOT / "configs").glob("*.yaml")):
            config = yaml.safe_load(path.read_text(encoding="utf-8"))
            with self.subTest(path=path.name):
                self.assertNotEqual(config.get("device"), "cuda")

    def test_910b_configs_are_offline_bfloat16_without_bitsandbytes(self):
        config_dir = PROJECT_ROOT / "configs" / "npu"
        for name in NPU_CONFIG_NAMES:
            path = config_dir / name
            with self.subTest(path=name):
                self.assertTrue(path.is_file())
                config = yaml.safe_load(path.read_text(encoding="utf-8"))
                self.assertEqual(config["device"], "auto")
                self.assertTrue(config["offline"])
                self.assertTrue(config["local_files_only"])
                self.assertEqual(config["torch_dtype"], "bfloat16")
                self.assertFalse(config["load_in_4bit"])
                self.assertFalse(config["load_in_8bit"])
                self.assertFalse(config["pin_memory"])
                coco_roots = []
                if str(config.get("image_root", "")).startswith("data/coco"):
                    coco_roots.append(config["image_root"])
                for dataset in config.get("datasets", []):
                    if str(dataset.get("image_root", "")).startswith("data/coco"):
                        coco_roots.append(dataset["image_root"])
                self.assertTrue(
                    all(root == "data/coco/val" for root in coco_roots),
                    coco_roots,
                )


class OfflineDeliveryTests(unittest.TestCase):
    def test_bundled_missing_dependency_wheels_match_checksums(self):
        wheel_dir = PROJECT_ROOT / "offline_wheels"
        expected = {
            "accelerate-1.7.0-py3-none-any.whl":
                "cf57165cca28769c6cf2650812371c81b18e05743dfa3c748524b1bb4f2b272f",
            "peft-0.15.2-py3-none-any.whl":
                "0dfc942b03b7af4b7267cd4e30b15e3a4a1d277adc581ce6245fc13f1f93d0a0",
        }

        for name, expected_digest in expected.items():
            with self.subTest(wheel=name):
                digest = hashlib.sha256((wheel_dir / name).read_bytes()).hexdigest()
                self.assertEqual(digest, expected_digest)

    def test_data_preparation_uses_documented_coco_directory_layout(self):
        source = (
            PROJECT_ROOT / "scripts" / "prepare_all_data.py"
        ).read_text(encoding="utf-8")

        self.assertIn(
            "coco_img_dir, coco_ann_path, annotations = download_coco(\n"
            "        output_dir,",
            source,
        )
        self.assertNotIn(
            "download_coco(\n"
            "        output_dir / \"coco\" / args.coco_split,",
            source,
        )

    def test_npu_requirements_do_not_replace_preinstalled_torch_stack(self):
        requirements = (
            PROJECT_ROOT / "requirements-npu.txt"
        ).read_text(encoding="utf-8")
        package_lines = [
            line.strip().lower()
            for line in requirements.splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]

        self.assertFalse(any(line.startswith("torch") for line in package_lines))
        self.assertFalse(any("bitsandbytes" in line for line in package_lines))
        self.assertTrue(any(line.startswith("peft") for line in package_lines))
        self.assertTrue(any(line.startswith("accelerate") for line in package_lines))

    def test_launcher_forces_offline_hub_and_uses_torchrun(self):
        launcher = (
            PROJECT_ROOT / "scripts" / "launch_npu.sh"
        ).read_text(encoding="utf-8")

        self.assertIn("HF_HUB_OFFLINE=1", launcher)
        self.assertIn("TRANSFORMERS_OFFLINE=1", launcher)
        self.assertIn('PYTHONPATH="${PROJECT_ROOT}', launcher)
        self.assertIn("torch.distributed.run", launcher)
        self.assertIn("--master_port=", launcher)
        self.assertNotIn("--standalone", launcher)
        self.assertNotIn("pip install", launcher)

    def test_diagnostic_is_stdlib_first_and_supports_json_output(self):
        diagnostic = (
            PROJECT_ROOT / "scripts" / "diagnose_npu.py"
        ).read_text(encoding="utf-8")

        self.assertIn("--output", diagnostic)
        self.assertIn("npu-smi", diagnostic)
        self.assertIn("torch_npu", diagnostic)
        self.assertIn("bfloat16", diagnostic)
        self.assertIn("adapter_config.json", diagnostic)


if __name__ == "__main__":
    unittest.main()
