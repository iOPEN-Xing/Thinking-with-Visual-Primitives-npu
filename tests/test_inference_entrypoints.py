from pathlib import Path
import unittest


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CORE_INFERENCE_ENTRYPOINTS = [
    "scripts/inference_demo.py",
    "evaluation/run_eval.py",
    "unified/generate_rft_data.py",
    "app.py",
]


class InferenceEntrypointContractTests(unittest.TestCase):
    def test_core_inference_uses_auto_runtime_without_direct_cuda_calls(self):
        for relative_path in CORE_INFERENCE_ENTRYPOINTS:
            source = (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
            with self.subTest(path=relative_path):
                self.assertIn('default="auto"', source)
                self.assertIn("initialize_runtime(", source)
                self.assertNotIn("torch.cuda.", source)
                self.assertNotIn("model.vlm.device", source)

    def test_core_inference_supports_strict_offline_loading(self):
        for relative_path in CORE_INFERENCE_ENTRYPOINTS:
            source = (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
            with self.subTest(path=relative_path):
                self.assertIn("local_files_only=", source)

    def test_processors_are_local_only_capable(self):
        processor_entrypoints = [
            "scripts/inference_demo.py",
            "app.py",
        ]
        for relative_path in processor_entrypoints:
            source = (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
            with self.subTest(path=relative_path):
                self.assertIn(
                    "local_files_only=local_files_only",
                    source,
                )

    def test_visual_model_generation_unwraps_inner_ddp(self):
        source = (PROJECT_ROOT / "model/vl_model.py").read_text(encoding="utf-8")

        self.assertIn("unwrap_model(self.vlm).generate(", source)


if __name__ == "__main__":
    unittest.main()
