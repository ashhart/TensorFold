"""Host tests for checked forced-path table generation."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import forced_path_switches as generator


class GeneratorTest(unittest.TestCase):
    def repo(self, directory: str, alternative: str = "1", expect: str = "equal", reason: str = "") -> Path:
        root = Path(directory)
        platform = root / "zig/src/platform"
        platform.mkdir(parents=True)
        (platform / "environment.zig").write_text("""pub const stock_rules = [_]Rule{
    .{ .name = "TF_A", .scope = .cuda, .kind = .flag },
    .{ .name = "TF_B", .scope = .cuda },
};""")
        (platform / "environment_safe_rules.zig").write_text("")
        (platform / "environment_dsv41_rules.zig").write_text("")
        (platform / "environment_valid_cases.zig").write_text(f"""pub const cases = [_]Case{{
    .{{ .name = "TF_A", .raw = "0", .n = 0 }},
    .{{ .name = "TF_A", .raw = "{alternative}", .n = 1 }},
}};""")
        source = root / "zig/src/families/qwen3_5/test.zig"
        source.parent.mkdir(parents=True)
        source.write_text('const a = "TF_A"; const b = "TF_B";')
        tools = root / "tools/zig"
        tools.mkdir(parents=True)
        qwen = {"family": "qwen35", "sources": ["zig/src/families/qwen3_5"], "switches": [{
            "name": "TF_A", "kind": "environment", "backends": ["cuda"], "default": "0",
            "host": "sampling", "selector": "test.zig:1", "alternatives": [{
                "value": alternative, "expect": expect, "reason": reason,
            }],
        }], "non_selectors": [{"name": "TF_B", "reason": "logging only"}]}
        (tools / "forced_path_qwen35.json").write_text(json.dumps(qwen))
        inkling_source = root / "zig/src/families/inkling2/test.zig"
        inkling_source.parent.mkdir(parents=True)
        inkling_source.write_text("")
        (tools / "forced_path_inkling2.json").write_text(json.dumps({
            "family": "inkling2", "sources": ["zig/src/families/inkling2"], "switches": [], "non_selectors": [],
        }))
        return root

    def test_complete_registry_inputs_generate_all_three_views(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = self.repo(directory)
            document = generator.merged(root)
            self.assertEqual(["0", "1"], sorted(generator.valid_cases(root)["TF_A"]))
            self.assertEqual("TF_A", document["switches"][0]["name"])
            rendered = generator.outputs(document)
            self.assertIn('.default = "0"', rendered[Path("zig/src/platform/forced_path_switches_qwen35.zig")])
            self.assertIn("logging only", rendered[Path("docs/forced-path-sweep.md")])
            self.assertEqual("TF_B", json.loads(rendered[Path("zig/tests/fixtures/forced-path-sweep.json")])["non_selectors"][0]["name"])

    def test_unclassified_reader_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = self.repo(directory)
            spec_path = root / "tools/zig/forced_path_qwen35.json"
            spec = json.loads(spec_path.read_text())
            spec["non_selectors"] = []
            spec_path.write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError, "unclassified registry readers.*TF_B"):
                generator.merged(root)

    def test_unregistered_alternative_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = self.repo(directory)
            spec_path = root / "tools/zig/forced_path_qwen35.json"
            spec = json.loads(spec_path.read_text())
            spec["switches"][0]["alternatives"][0]["value"] = "not-registered"
            spec_path.write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError, "outside the registry domain"):
                generator.merged(root)

    def test_token_difference_requires_reason(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = self.repo(directory, expect="different")
            with self.assertRaisesRegex(ValueError, "no reason"):
                generator.merged(root)

    def test_lenient_environment_reader_is_forced_not_misclassified_as_family(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = self.repo(directory)
            spec_path = root / "tools/zig/forced_path_qwen35.json"
            spec = json.loads(spec_path.read_text())
            spec["switches"].append({"name": "TF_RAW", "kind": "lenient", "backends": ["cuda"],
                "default": None, "host": "raw-reader", "selector": "raw.zig:1",
                "alternatives": [{"value": "narrow"}]})
            spec_path.write_text(json.dumps(spec))
            document = generator.merged(root)
            self.assertIn("TF_RAW", document["scrub_env"])
            self.assertIn(".kind = .lenient", generator.zig_family("qwen35", [row for row in document["switches"] if row["name"] == "TF_RAW"]))

    def test_family_selector_must_not_impersonate_a_registry_switch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = self.repo(directory)
            spec_path = root / "tools/zig/forced_path_qwen35.json"
            spec = json.loads(spec_path.read_text())
            spec["switches"][0]["kind"] = "family"
            spec_path.write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError, "kind does not match"):
                generator.merged(root)


if __name__ == "__main__":
    unittest.main()
