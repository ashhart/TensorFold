"""Keep the published token-map instructions consistent with the authoritative assets override."""
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]


class TokenMapRecipe(unittest.TestCase):
    def test_assets_override_is_authoritative(self):
        recipe = (ROOT / "docs/recipes/deepseek-v41-metal.md").read_text()
        lookup = recipe.split("## Engram tables", 1)[1].split("```sh", 1)[0]
        self.assertIn("authoritative", lookup)
        self.assertIn("no fallback", lookup)
        self.assertIn("$TF_DSV41_ASSETS/engram-token-map.bin", lookup)
        self.assertNotIn("then\n  `<MODEL_DIR>/engram-token-map.bin`", lookup)

    def test_unset_assets_fallback_is_limited_to_missing_checkpoint_map(self):
        recipe = (ROOT / "docs/recipes/deepseek-v41-metal.md").read_text()
        lookup = recipe.split("## Engram tables", 1)[1].split("```sh", 1)[0]
        self.assertIn("TF_DSV41_ASSETS` is unset", lookup)
        self.assertIn("FileNotFound", lookup)
        self.assertIn("<MODEL_DIR>/engram-token-map.bin", lookup)
        self.assertIn("<ENGRAM_DIR>/engram-token-map.bin", lookup)
        self.assertIn("Other read errors", lookup)


if __name__ == "__main__":
    unittest.main()
