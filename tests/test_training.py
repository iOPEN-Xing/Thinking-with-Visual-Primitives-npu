import unittest

from utils.training import (
    optimizer_steps_per_epoch,
    save_pretrained_if_main,
    set_dataloader_epoch,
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


class TrainingScheduleTests(unittest.TestCase):
    def test_partial_accumulation_window_counts_as_optimizer_step(self):
        self.assertEqual(
            optimizer_steps_per_epoch(num_batches=10, gradient_accumulation_steps=4),
            3,
        )

    def test_invalid_gradient_accumulation_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "gradient_accumulation_steps"):
            optimizer_steps_per_epoch(10, 0)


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
