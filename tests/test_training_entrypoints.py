from pathlib import Path
import unittest


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CORE_TRAINING_ENTRYPOINTS = [
    "pretraining/train_pretrain.py",
    "sft/train_sft_box.py",
    "sft/train_sft_point.py",
]


class CoreTrainingEntrypointContractTests(unittest.TestCase):
    def test_core_trainers_use_shared_distributed_runtime(self):
        for relative_path in CORE_TRAINING_ENTRYPOINTS:
            source = (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
            with self.subTest(path=relative_path):
                self.assertIn("initialize_runtime(", source)
                self.assertIn("create_distributed_sampler(", source)
                self.assertIn("wrap_model(", source)
                self.assertIn("save_pretrained_if_main(", source)
                self.assertIn("finish_runtime(", source)

    def test_core_trainers_have_no_direct_cuda_runtime_calls(self):
        for relative_path in CORE_TRAINING_ENTRYPOINTS:
            source = (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
            with self.subTest(path=relative_path):
                self.assertNotIn("torch.cuda.", source)

    def test_core_trainers_require_local_vision_processor(self):
        for relative_path in CORE_TRAINING_ENTRYPOINTS:
            source = (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
            with self.subTest(path=relative_path):
                self.assertIn("require_processor=True", source)
                self.assertIn("local_files_only=cfg.get(", source)


if __name__ == "__main__":
    unittest.main()
