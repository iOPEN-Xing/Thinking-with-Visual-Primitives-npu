import os
import unittest
from unittest.mock import patch

from utils.runtime import (
    configure_offline_environment,
    distributed_settings,
    select_device_type,
    validate_quantization,
)


class DeviceSelectionTests(unittest.TestCase):
    def test_auto_prefers_npu_over_cuda(self):
        selected = select_device_type(
            "auto",
            availability={"npu": True, "cuda": True, "mps": False},
        )

        self.assertEqual(selected, "npu")

    def test_auto_falls_back_to_cpu(self):
        selected = select_device_type(
            None,
            availability={"npu": False, "cuda": False, "mps": False},
        )

        self.assertEqual(selected, "cpu")

    def test_ascend_alias_resolves_to_npu(self):
        selected = select_device_type(
            "ascend:3",
            availability={"npu": True, "cuda": False, "mps": False},
        )

        self.assertEqual(selected, "npu:3")

    def test_explicit_unavailable_device_raises_actionable_error(self):
        with self.assertRaisesRegex(RuntimeError, "requested device 'cuda'.*not available"):
            select_device_type(
                "cuda",
                availability={"npu": True, "cuda": False, "mps": False},
            )


class DistributedSettingsTests(unittest.TestCase):
    def test_torchrun_environment_is_parsed(self):
        env = {"RANK": "5", "LOCAL_RANK": "1", "WORLD_SIZE": "8"}

        settings = distributed_settings(env)

        self.assertEqual(settings.rank, 5)
        self.assertEqual(settings.local_rank, 1)
        self.assertEqual(settings.world_size, 8)
        self.assertTrue(settings.distributed)

    def test_single_process_defaults_are_safe(self):
        settings = distributed_settings({})

        self.assertEqual(settings.rank, 0)
        self.assertEqual(settings.local_rank, 0)
        self.assertEqual(settings.world_size, 1)
        self.assertFalse(settings.distributed)


class OfflineEnvironmentTests(unittest.TestCase):
    def test_offline_environment_disables_hub_network_access(self):
        keys = [
            "HF_HUB_OFFLINE",
            "TRANSFORMERS_OFFLINE",
            "HF_DATASETS_OFFLINE",
            "WANDB_MODE",
            "TOKENIZERS_PARALLELISM",
        ]
        with patch.dict(os.environ, {}, clear=True):
            configure_offline_environment(enabled=True)

            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            self.assertEqual(os.environ["TRANSFORMERS_OFFLINE"], "1")
            self.assertEqual(os.environ["HF_DATASETS_OFFLINE"], "1")
            self.assertEqual(os.environ["WANDB_MODE"], "offline")
            self.assertEqual(os.environ["TOKENIZERS_PARALLELISM"], "false")

        for key in keys:
            self.assertNotIn(key, os.environ)


class QuantizationValidationTests(unittest.TestCase):
    def test_bitsandbytes_quantization_is_rejected_on_npu(self):
        with self.assertRaisesRegex(ValueError, "bitsandbytes.*CUDA"):
            validate_quantization("npu:0", load_in_4bit=True, load_in_8bit=False)

    def test_unquantized_bfloat16_is_allowed_on_npu(self):
        validate_quantization("npu:0", load_in_4bit=False, load_in_8bit=False)


if __name__ == "__main__":
    unittest.main()
