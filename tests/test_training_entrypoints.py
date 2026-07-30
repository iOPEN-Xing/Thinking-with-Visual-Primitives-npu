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

    def test_visual_grpo_rejects_unsupported_batch_and_group_sizes(self):
        source = (PROJECT_ROOT / "rl/grpo_trainer.py").read_text(encoding="utf-8")

        self.assertIn("group_size must be at least 2", source)
        self.assertIn("visual GRPO currently requires batch_size=1", source)
        self.assertIn("reward_fns must not be empty", source)

    def test_grpo_backpropagates_each_rollout_before_next_ddp_forward(self):
        source = (PROJECT_ROOT / "rl/grpo_trainer.py").read_text(encoding="utf-8")

        self.assertIn("accumulation_sync_context(", source)
        self.assertIn("per_rollout_loss.backward()", source)
        self.assertNotIn("seq_log_probs_list = []", source)

    def test_visual_primitive_save_unwraps_inner_vlm(self):
        source = (PROJECT_ROOT / "model/vl_model.py").read_text(encoding="utf-8")

        self.assertIn("unwrap_model(self.vlm).save_pretrained(", source)

    def test_rft_generation_preserves_original_visual_prompt(self):
        generation_source = (
            PROJECT_ROOT / "unified" / "generate_rft_data.py"
        ).read_text(encoding="utf-8")
        training_source = (
            PROJECT_ROOT / "unified" / "train_rft.py"
        ).read_text(encoding="utf-8")

        self.assertIn('"image_path": meta.get("image_path")', generation_source)
        self.assertIn('"question": meta.get("question")', generation_source)
        self.assertIn('"--coco_image_root"', generation_source)
        self.assertIn('"--image_size"', generation_source)
        self.assertIn("ImageTransform(args.image_size)", generation_source)
        self.assertIn("extra_generation_inputs", generation_source)
        self.assertIn("validate_nonempty_dataset(", generation_source)
        self.assertIn('"image_path": item["image_path"]', training_source)
        self.assertIn('"question": item["question"]', training_source)
        self.assertIn('"answer": item["text"]', training_source)

    def test_visual_datasets_and_collator_fail_on_missing_images(self):
        sft_dataset = (
            PROJECT_ROOT / "data" / "datasets_sft.py"
        ).read_text(encoding="utf-8")
        pretrain_dataset = (
            PROJECT_ROOT / "data" / "datasets_pretrain.py"
        ).read_text(encoding="utf-8")
        collator = (
            PROJECT_ROOT / "data" / "collators.py"
        ).read_text(encoding="utf-8")

        for source in (sft_dataset, pretrain_dataset, collator):
            self.assertIn("Missing image for vision-language training", source)


if __name__ == "__main__":
    unittest.main()
