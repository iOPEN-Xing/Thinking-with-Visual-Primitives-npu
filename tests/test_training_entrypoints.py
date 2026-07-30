from pathlib import Path
import unittest


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CORE_TRAINING_ENTRYPOINTS = [
    "pretraining/train_pretrain.py",
    "sft/train_sft_box.py",
    "sft/train_sft_point.py",
]
ADVANCED_TRAINING_ENTRYPOINTS = [
    "unified/train_rft.py",
    "unified/train_opd.py",
    "rl/train_rl_box.py",
    "rl/train_rl_point.py",
]


class CoreTrainingEntrypointContractTests(unittest.TestCase):
    def test_pretrain_has_one_batch_server_smoke_mode(self):
        source = (
            PROJECT_ROOT / "pretraining" / "train_pretrain.py"
        ).read_text(encoding="utf-8")

        self.assertIn('"--smoke_test"', source)
        self.assertIn("max_batches", source)
        self.assertIn("Smoke test produced non-finite loss", source)
        self.assertIn("Smoke test produced non-finite gradients", source)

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


class AdvancedTrainingEntrypointContractTests(unittest.TestCase):
    def test_advanced_trainers_use_shared_distributed_runtime(self):
        for relative_path in ADVANCED_TRAINING_ENTRYPOINTS:
            source = (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
            with self.subTest(path=relative_path):
                self.assertIn("initialize_runtime(", source)
                self.assertIn("create_distributed_sampler(", source)
                self.assertIn("wrap_model(", source)
                self.assertIn("save_pretrained_if_main(", source)
                self.assertIn("finish_runtime(", source)

    def test_advanced_trainers_have_no_direct_cuda_runtime_calls(self):
        for relative_path in ADVANCED_TRAINING_ENTRYPOINTS:
            source = (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
            with self.subTest(path=relative_path):
                self.assertNotIn("torch.cuda.", source)

    def test_advanced_trainers_require_local_vision_processor(self):
        for relative_path in ADVANCED_TRAINING_ENTRYPOINTS:
            source = (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
            with self.subTest(path=relative_path):
                self.assertIn("require_processor=True", source)
                self.assertIn("local_files_only=cfg.get(", source)

    def test_grpo_generation_unwraps_ddp_policy(self):
        source = (PROJECT_ROOT / "rl/grpo_trainer.py").read_text(encoding="utf-8")

        self.assertIn("unwrap_model(self.model).generate(", source)

    def test_grpo_default_device_is_derived_from_policy(self):
        source = (PROJECT_ROOT / "rl/grpo_trainer.py").read_text(encoding="utf-8")

        self.assertNotIn('device: str = "cuda"', source)
        self.assertIn("next(unwrap_model(model).parameters()).device", source)

    def test_visual_primitive_save_unwraps_inner_vlm(self):
        source = (PROJECT_ROOT / "model/vl_model.py").read_text(encoding="utf-8")

        self.assertIn("unwrap_model(self.vlm).save_pretrained(", source)


if __name__ == "__main__":
    unittest.main()
