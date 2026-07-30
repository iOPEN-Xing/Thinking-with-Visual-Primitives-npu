import unittest

from utils.training import (
    accumulation_sync_context,
    accumulation_window_size,
    optimizer_steps_per_epoch,
    save_pretrained_if_main,
    set_dataloader_epoch,
    should_step_optimizer,
    validate_nonempty_dataset,
)


class FakeModel:
    def __init__(self):
        self.saved_paths = []

    def save_pretrained(self, path):
        self.saved_paths.append(path)


class FakeWrapper:
    def __init__(self, module):
        self.module = module


class FakeSampler:
    def __init__(self):
        self.epochs = []

    def set_epoch(self, epoch):
        self.epochs.append(epoch)


class FakeNoSyncModel:
    def __init__(self):
        self.no_sync_calls = 0

    def no_sync(self):
        self.no_sync_calls += 1
        return FakeContext()


class FakeContext:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False


class TrainingScheduleTests(unittest.TestCase):
    def test_partial_accumulation_window_counts_as_optimizer_step(self):
        self.assertEqual(
            optimizer_steps_per_epoch(num_batches=10, gradient_accumulation_steps=4),
            3,
        )

    def test_invalid_gradient_accumulation_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "gradient_accumulation_steps"):
            optimizer_steps_per_epoch(10, 0)

    def test_empty_dataloader_is_rejected_before_scheduler_creation(self):
        with self.assertRaisesRegex(ValueError, "num_batches"):
            optimizer_steps_per_epoch(0, 2)

    def test_partial_final_window_uses_its_actual_batch_count(self):
        divisors = [
            accumulation_window_size(batch_index, num_batches=10, gradient_accumulation_steps=4)
            for batch_index in range(10)
        ]

        self.assertEqual(divisors, [4, 4, 4, 4, 4, 4, 4, 4, 2, 2])

    def test_optimizer_steps_on_full_and_partial_window_boundaries(self):
        boundaries = [
            should_step_optimizer(batch_index, num_batches=10, gradient_accumulation_steps=4)
            for batch_index in range(10)
        ]

        self.assertEqual(
            boundaries,
            [False, False, False, True, False, False, False, True, False, True],
        )

    def test_no_sync_is_used_only_for_accumulating_ddp_microbatches(self):
        model = FakeNoSyncModel()

        with accumulation_sync_context(model, synchronize=False):
            pass
        with accumulation_sync_context(model, synchronize=True):
            pass

        self.assertEqual(model.no_sync_calls, 1)

    def test_empty_dataset_has_actionable_error(self):
        with self.assertRaisesRegex(ValueError, "pretraining dataset.*no samples"):
            validate_nonempty_dataset([], "pretraining dataset")


class DistributedTrainingTests(unittest.TestCase):
    def test_only_main_process_saves_unwrapped_model(self):
        model = FakeModel()
        wrapped = FakeWrapper(model)
        main_runtime = type("Runtime", (), {"is_main_process": True})()
        worker_runtime = type("Runtime", (), {"is_main_process": False})()

        self.assertTrue(save_pretrained_if_main(wrapped, "main-save", main_runtime))
        self.assertFalse(save_pretrained_if_main(wrapped, "worker-save", worker_runtime))

        self.assertEqual(model.saved_paths, ["main-save"])

    def test_distributed_sampler_epoch_is_advanced(self):
        sampler = FakeSampler()
        dataloader = type("DataLoader", (), {"sampler": sampler})()

        set_dataloader_epoch(dataloader, 4)

        self.assertEqual(sampler.epochs, [4])


if __name__ == "__main__":
    unittest.main()
