"""Security guard tests for tools/zig reference scripts: np.load allow_pickle=False and TF_TRUST_REMOTE_CODE opt-in."""

from __future__ import annotations

import ast
import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

TOOLS_ZIG = Path(__file__).resolve().parents[1] / "zig"
ZONOS_EDIT = TOOLS_ZIG / "zonos3_reference_edit.py"
TRUST_REMOTE_SCRIPTS = (
    "dots_mocr_images.py",
    "dots_mocr_reference.py",
    "ernie5_5_fixtures.py",
    "nemotron_parse_reference.py",
    "uocr_reference.py",
)
EXPECTED_MSG = "Set TF_TRUST_REMOTE_CODE=1 only for trusted checkpoints"


def _load_module(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class ZigReferenceSecurityGuardsTests(unittest.TestCase):
    def test_zonos3_reference_edit_disables_pickle_on_every_np_load(self) -> None:
        source = ZONOS_EDIT.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(ZONOS_EDIT))
        np_loads = []
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "load"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "np"
            ):
                np_loads.append(node)
        self.assertEqual(len(np_loads), 6)
        for call in np_loads:
            kw = {k.arg: k.value for k in call.keywords if k.arg is not None}
            self.assertIn("allow_pickle", kw, f"line {call.lineno}: missing allow_pickle=False")
            val = kw["allow_pickle"]
            self.assertIsInstance(val, ast.Constant, f"line {call.lineno}: allow_pickle must be False literal")
            self.assertIs(val.value, False, f"line {call.lineno}: allow_pickle must be False")

    def test_no_unconditional_trust_remote_code_true_in_reference_scripts(self) -> None:
        for script_name in TRUST_REMOTE_SCRIPTS:
            path = TOOLS_ZIG / script_name
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("trust_remote_code=True", text, script_name)
            self.assertIn("TF_TRUST_REMOTE_CODE", text, script_name)
            tree = ast.parse(text, filename=str(path))
            found_kw = 0
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    for kw in node.keywords:
                        if kw.arg == "trust_remote_code":
                            found_kw += 1
                            is_true_const = isinstance(kw.value, ast.Constant) and kw.value.value is True
                            self.assertFalse(is_true_const, f"{script_name}:{node.lineno} has literal True")
            self.assertGreaterEqual(found_kw, 1, f"{script_name} should pass guarded trust_remote_code")

    def test_reference_scripts_fail_closed_unless_tf_trust_remote_code_is_one(self) -> None:
        fake_np = types.ModuleType("numpy")
        patched_modules: dict[str, types.ModuleType] = {}
        if "numpy" not in sys.modules:
            patched_modules["numpy"] = fake_np
        saved_path = list(sys.path)
        sys.path.insert(0, str(TOOLS_ZIG))
        try:
            with mock.patch.dict(sys.modules, patched_modules):
                dots_ref = _load_module("dots_mocr_reference", TOOLS_ZIG / "dots_mocr_reference.py")
                dots_img = _load_module("dots_mocr_images", TOOLS_ZIG / "dots_mocr_images.py")
                ernie = _load_module("_test_ernie5_5_fixtures", TOOLS_ZIG / "ernie5_5_fixtures.py")
                nemotron = _load_module("_test_nemotron_parse_reference", TOOLS_ZIG / "nemotron_parse_reference.py")
                uocr = _load_module("_test_uocr_reference", TOOLS_ZIG / "uocr_reference.py")

                modules = (dots_ref, dots_img, ernie, nemotron, uocr)
                for bad_val in (None, "", "0", "true", "yes", "2"):
                    env = {k: v for k, v in os.environ.items() if k != "TF_TRUST_REMOTE_CODE"}
                    if bad_val is not None:
                        env["TF_TRUST_REMOTE_CODE"] = bad_val
                    with mock.patch.dict(os.environ, env, clear=True):
                        for mod in modules:
                            with self.assertRaises(RuntimeError) as ctx:
                                mod.require_trust_remote_code()
                            self.assertIn(EXPECTED_MSG, str(ctx.exception))

                # Guarded loader entrypoints must fail closed before touching transformers/torch.
                clean_env = {k: v for k, v in os.environ.items() if k != "TF_TRUST_REMOTE_CODE"}
                with mock.patch.dict(os.environ, clean_env, clear=True):
                    for fn, args in (
                        (dots_ref.tower_config, (Path("/nonexistent"), "sdpa")),
                        (dots_ref.load_model, (None, Path("/nonexistent"), None, "sdpa")),
                        (dots_ref.text, (None,)),
                        (dots_img.oracle, (None,)),
                        (ernie.load, (Path("/nonexistent"), b"{}", "/tmp")),
                        (nemotron.reference, (None,)),
                        (uocr._load, (Path("/nonexistent"), None)),
                    ):
                        with self.assertRaises(RuntimeError) as ctx:
                            fn(*args)
                        self.assertIn(EXPECTED_MSG, str(ctx.exception))

                with mock.patch.dict(os.environ, {"TF_TRUST_REMOTE_CODE": "1"}, clear=False):
                    for mod in modules:
                        self.assertIs(mod.require_trust_remote_code(), True)
        finally:
            sys.path[:] = saved_path
            for k in (
                "dots_mocr_reference",
                "dots_mocr_images",
                "_test_ernie5_5_fixtures",
                "_test_nemotron_parse_reference",
                "_test_uocr_reference",
            ):
                sys.modules.pop(k, None)


if __name__ == "__main__":
    unittest.main()
