import ast
from pathlib import Path
import unittest


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def parse_file(relative_path):
    return ast.parse((PROJECT_ROOT / relative_path).read_text(encoding="utf-8"))


def class_init(tree, class_name):
    class_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    return next(
        node
        for node in class_node.body
        if isinstance(node, ast.FunctionDef) and node.name == "__init__"
    )


def argument_default(function_node, argument_name):
    args = function_node.args.args
    defaults = [None] * (len(args) - len(function_node.args.defaults))
    defaults.extend(function_node.args.defaults)
    return defaults[[arg.arg for arg in args].index(argument_name)]


class ModelOfflineLoadingContractTests(unittest.TestCase):
    def test_model_does_not_implicitly_dispatch_with_device_map_auto(self):
        init = class_init(parse_file("model/vl_model.py"), "VisualPrimitiveVLM")

        default = argument_default(init, "device_map")

        self.assertIsInstance(default, ast.Constant)
        self.assertIsNone(default.value)

    def test_model_exposes_local_only_loading(self):
        init = class_init(parse_file("model/vl_model.py"), "VisualPrimitiveVLM")
        argument_names = [arg.arg for arg in init.args.args]

        self.assertIn("local_files_only", argument_names)

    def test_tokenizer_receives_local_files_only(self):
        tree = parse_file("model/vl_model.py")
        tokenizer_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "from_pretrained"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "AutoTokenizer"
        ]

        self.assertEqual(len(tokenizer_calls), 1)
        self.assertIn(
            "local_files_only",
            [keyword.arg for keyword in tokenizer_calls[0].keywords],
        )

    def test_adapter_base_model_can_be_overridden_for_offline_server(self):
        source = (
            PROJECT_ROOT / "model" / "vl_model.py"
        ).read_text(encoding="utf-8")

        self.assertIn("TVP_BASE_MODEL_PATH", source)
        self.assertIn("base_model_path_override", source)


class ProcessorOfflineLoadingContractTests(unittest.TestCase):
    def test_collator_exposes_local_only_and_required_processor_flags(self):
        init = class_init(parse_file("data/collators.py"), "ConversationCollator")
        argument_names = [arg.arg for arg in init.args.args]

        self.assertIn("local_files_only", argument_names)
        self.assertIn("require_processor", argument_names)

    def test_processor_receives_local_files_only(self):
        tree = parse_file("data/collators.py")
        processor_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "from_pretrained"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "AutoProcessor"
        ]

        self.assertEqual(len(processor_calls), 1)
        self.assertIn(
            "local_files_only",
            [keyword.arg for keyword in processor_calls[0].keywords],
        )

    def test_collator_honors_configured_image_size(self):
        source = (
            PROJECT_ROOT / "data" / "collators.py"
        ).read_text(encoding="utf-8")

        self.assertIn(
            'self.image_size = getattr(image_transform, "image_size", 336)',
            source,
        )
        self.assertIn("img.resize(", source)
        self.assertIn("(self.image_size, self.image_size)", source)


if __name__ == "__main__":
    unittest.main()
