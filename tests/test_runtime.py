import os
import unittest
from unittest.mock import patch

from utils.runtime import (
    _try_enable_npu,
    configure_offline_environment,
    create_distributed_sampler,
    device_memory_allocated,
    distributed_any,
    empty_device_cache,
    finish_runtime,
    initialize_runtime,
    distributed_settings,
    move_tensors_to_device,
    offline_enabled,
    select_device_type,
    synchronize_device,
    unwrap_model,
    validate_quantization,
    wrap_model,
)


class FakeDevice:
    def __init__(self, spec):
        self.type, separator, index = spec.partition(":")
        self.index = int(index) if separator else None

    def __str__(self):
        if self.index is None:
            return self.type
        return f"{self.type}:{self.index}"


class FakeBackend:
    def __init__(self, available):
        self.available = available
        self.set_device_calls = []
        self.empty_cache_calls = 0
        self.synchronize_calls = 0
        self.seed_calls = []
        self.allocated_bytes = 123456

    def is_available(self):
        return self.available

    def set_device(self, device):
        self.set_device_calls.append(str(device))

    def empty_cache(self):
        self.empty_cache_calls += 1

    def synchronize(self, device=None):
        self.synchronize_calls += 1

    def manual_seed_all(self, seed):
        self.seed_calls.append(seed)

    def memory_allocated(self, device=None):
        return self.allocated_bytes


class FakeDistributed:
    def __init__(self):
        self.init_calls = []
        self.barrier_calls = 0
        self.destroy_calls = 0
        self.all_reduce_calls = []
        self.force_any = False
        self.ReduceOp = type("ReduceOp", (), {"MAX": "max"})

    def is_available(self):
        return True

    def is_initialized(self):
        return bool(self.init_calls) and self.destroy_calls == 0

    def init_process_group(self, **kwargs):
        self.init_calls.append(kwargs)

    def barrier(self):
        self.barrier_calls += 1

    def all_reduce(self, tensor, op):
        self.all_reduce_calls.append((tensor, op))
        if self.force_any:
            tensor.value = 1.0

    def destroy_process_group(self):
        self.destroy_calls += 1


class FakeTorch:
    def __init__(self, npu=False, cuda=False, mps=False):
        self.npu = FakeBackend(npu)
        self.cuda = FakeBackend(cuda)
        self.backends = type(
            "Backends",
            (),
            {"mps": FakeBackend(mps)},
        )()
        self.distributed = FakeDistributed()
        self.float32 = "float32"
        self.manual_seed_calls = []
        self.nn = type(
            "NN",
            (),
            {
                "parallel": type(
                    "Parallel",
                    (),
                    {"DistributedDataParallel": FakeDistributedDataParallel},
                )()
            },
        )()

    @staticmethod
    def device(spec):
        return FakeDevice(spec)

    def manual_seed(self, seed):
        self.manual_seed_calls.append(seed)

    @staticmethod
    def tensor(value, dtype=None, device=None):
        return FakeScalarTensor(value, dtype=dtype, device=device)


class FakeScalarTensor:
    def __init__(self, value, dtype=None, device=None):
        self.value = float(value)
        self.dtype = dtype
        self.device = device

    def item(self):
        return self.value


class FakeTensor:
    def __init__(self, value):
        self.value = value
        self.moves = []

    def to(self, device, non_blocking=False):
        self.moves.append((str(device), non_blocking))
        return self


class FakeWrapper:
    def __init__(self, module):
        self.module = module


class FakeDistributedDataParallel(FakeWrapper):
    def __init__(self, module, **kwargs):
        super().__init__(module)
        self.kwargs = kwargs


class FakeDistributedSampler:
    def __init__(self, dataset, **kwargs):
        self.dataset = dataset
        self.kwargs = kwargs


class DeviceSelectionTests(unittest.TestCase):
    def test_torch_npu_registration_is_attempted_even_when_namespace_exists(self):
        fake_torch = FakeTorch(npu=True)

        with patch("utils.runtime.importlib.import_module") as import_module:
            _try_enable_npu(fake_torch)

        import_module.assert_called_once_with("torch_npu")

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

    def test_multi_npu_runtime_uses_local_rank_and_hccl(self):
        fake_torch = FakeTorch(npu=True, cuda=True)
        env = {"RANK": "5", "LOCAL_RANK": "1", "WORLD_SIZE": "8"}

        runtime = initialize_runtime(
            "auto",
            seed=123,
            environ=env,
            torch_module=fake_torch,
        )

        self.assertEqual(str(runtime.device), "npu:1")
        self.assertEqual(runtime.backend, "hccl")
        self.assertFalse(runtime.is_main_process)
        self.assertEqual(fake_torch.npu.set_device_calls, ["npu:1"])
        self.assertEqual(
            fake_torch.distributed.init_calls,
            [{"backend": "hccl", "init_method": "env://"}],
        )
        self.assertEqual(fake_torch.manual_seed_calls, [128])
        self.assertEqual(fake_torch.npu.seed_calls, [128])

    def test_single_cuda_runtime_does_not_initialize_process_group(self):
        fake_torch = FakeTorch(cuda=True)

        runtime = initialize_runtime(
            "auto",
            seed=7,
            environ={},
            torch_module=fake_torch,
        )

        self.assertEqual(str(runtime.device), "cuda:0")
        self.assertEqual(runtime.backend, "nccl")
        self.assertTrue(runtime.is_main_process)
        self.assertEqual(fake_torch.distributed.init_calls, [])

    def test_npu_model_is_wrapped_with_local_device_id(self):
        fake_torch = FakeTorch(npu=True)
        env = {"RANK": "2", "LOCAL_RANK": "2", "WORLD_SIZE": "8"}
        runtime = initialize_runtime(
            "auto",
            environ=env,
            torch_module=fake_torch,
        )
        model = object()

        wrapped = wrap_model(
            model,
            runtime,
            find_unused_parameters=True,
            torch_module=fake_torch,
        )

        self.assertIs(wrapped.module, model)
        self.assertEqual(wrapped.kwargs["device_ids"], [2])
        self.assertEqual(wrapped.kwargs["output_device"], 2)
        self.assertTrue(wrapped.kwargs["find_unused_parameters"])

    def test_distributed_sampler_receives_rank_and_world_size(self):
        fake_torch = FakeTorch(npu=True)
        env = {"RANK": "3", "LOCAL_RANK": "3", "WORLD_SIZE": "8"}
        runtime = initialize_runtime(
            "auto",
            environ=env,
            torch_module=fake_torch,
        )
        dataset = [1, 2, 3]

        sampler = create_distributed_sampler(
            dataset,
            runtime,
            shuffle=True,
            seed=99,
            sampler_class=FakeDistributedSampler,
        )

        self.assertIs(sampler.dataset, dataset)
        self.assertEqual(sampler.kwargs["num_replicas"], 8)
        self.assertEqual(sampler.kwargs["rank"], 3)
        self.assertEqual(sampler.kwargs["seed"], 99)

    def test_finish_runtime_barriers_before_destroying_group(self):
        fake_torch = FakeTorch(npu=True)
        env = {"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "2"}
        runtime = initialize_runtime(
            "auto",
            environ=env,
            torch_module=fake_torch,
        )

        finish_runtime(runtime, torch_module=fake_torch)

        self.assertEqual(fake_torch.distributed.barrier_calls, 1)
        self.assertEqual(fake_torch.distributed.destroy_calls, 1)

    def test_distributed_any_observes_true_flag_from_another_rank(self):
        fake_torch = FakeTorch(npu=True)
        runtime = initialize_runtime(
            "auto",
            environ={"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "2"},
            torch_module=fake_torch,
        )
        fake_torch.distributed.force_any = True

        result = distributed_any(False, runtime, torch_module=fake_torch)

        self.assertTrue(result)
        reduced, op = fake_torch.distributed.all_reduce_calls[0]
        self.assertEqual(reduced.dtype, "float32")
        self.assertEqual(str(reduced.device), "npu:0")
        self.assertEqual(op, "max")

    def test_distributed_any_is_local_without_a_process_group(self):
        fake_torch = FakeTorch()
        runtime = initialize_runtime(
            "cpu",
            environ={},
            torch_module=fake_torch,
        )

        self.assertTrue(distributed_any(True, runtime, torch_module=fake_torch))
        self.assertEqual(fake_torch.distributed.all_reduce_calls, [])


class DeviceOperationTests(unittest.TestCase):
    def test_cache_and_sync_are_dispatched_to_npu(self):
        fake_torch = FakeTorch(npu=True)
        device = FakeDevice("npu:0")

        empty_device_cache(device, torch_module=fake_torch)
        synchronize_device(device, torch_module=fake_torch)

        self.assertEqual(fake_torch.npu.empty_cache_calls, 1)
        self.assertEqual(fake_torch.npu.synchronize_calls, 1)

    def test_cpu_cache_and_sync_are_noops(self):
        fake_torch = FakeTorch()
        device = FakeDevice("cpu")

        empty_device_cache(device, torch_module=fake_torch)
        synchronize_device(device, torch_module=fake_torch)

        self.assertEqual(fake_torch.npu.empty_cache_calls, 0)
        self.assertEqual(fake_torch.cuda.empty_cache_calls, 0)

    def test_memory_query_is_dispatched_to_npu(self):
        fake_torch = FakeTorch(npu=True)

        allocated = device_memory_allocated(
            FakeDevice("npu:0"),
            torch_module=fake_torch,
        )

        self.assertEqual(allocated, 123456)

    def test_only_tensor_like_batch_values_move_to_device(self):
        tensor = FakeTensor("input")
        metadata = [{"task": "counting"}]
        batch = {"input_ids": tensor, "metadata": metadata}

        moved = move_tensors_to_device(
            batch,
            FakeDevice("npu:2"),
            non_blocking=True,
            is_tensor=lambda value: isinstance(value, FakeTensor),
        )

        self.assertIs(moved["input_ids"], tensor)
        self.assertIs(moved["metadata"], metadata)
        self.assertEqual(tensor.moves, [("npu:2", True)])

    def test_nested_ddp_wrappers_are_unwrapped_for_checkpoint_saving(self):
        base_model = object()

        result = unwrap_model(FakeWrapper(FakeWrapper(base_model)))

        self.assertIs(result, base_model)


class OfflineEnvironmentTests(unittest.TestCase):
    def test_offline_flag_is_inferred_from_environment(self):
        self.assertTrue(offline_enabled(None, {"HF_HUB_OFFLINE": "1"}))
        self.assertFalse(offline_enabled(None, {}))

    def test_explicit_offline_choice_wins_over_environment(self):
        self.assertFalse(offline_enabled(False, {"HF_HUB_OFFLINE": "1"}))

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
