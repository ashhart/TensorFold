"""Unit tests for tools/exl3_quant/budget.py target-BPW bit allocation."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tools.exl3_quant.budget import BitBudgetPlanner, LayerSpec, bit_histogram, effective_bpw


class TestBitBudgetPlanner(unittest.TestCase):
    def test_exact_target_bpw_not_under_allocated_at_large_bit_scale(self) -> None:
        layers = [LayerSpec(name=f"model.layers.{i}.mlp.down_proj.weight", k=4096, n=11008) for i in range(5)]
        plan = BitBudgetPlanner(target_bpw=2.3).plan(layers)
        self.assertEqual(bit_histogram(plan), {2.0: 2, 2.5: 3})
        self.assertAlmostEqual(effective_bpw(layers, plan), 2.3, places=12)

    def test_exact_target_bpw_ten_layers_large_scale(self) -> None:
        layers = [LayerSpec(name=f"model.layers.{i}.mlp.down_proj.weight", k=4096, n=11008) for i in range(10)]
        plan = BitBudgetPlanner(target_bpw=2.3).plan(layers)
        self.assertEqual(bit_histogram(plan), {2.0: 4, 2.5: 6})
        self.assertAlmostEqual(effective_bpw(layers, plan), 2.3, places=12)

    def test_strictly_below_exact_step_does_not_over_allocate(self) -> None:
        layers = [LayerSpec(name=f"model.layers.{i}.mlp.down_proj.weight", k=4096, n=11008) for i in range(5)]
        plan = BitBudgetPlanner(target_bpw=2.299999).plan(layers)
        self.assertEqual(bit_histogram(plan), {2.0: 3, 2.5: 2})
        self.assertAlmostEqual(effective_bpw(layers, plan), 2.2, places=12)


if __name__ == "__main__":
    unittest.main()
