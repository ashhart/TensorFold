"""kv_budget with fixture configs: layer mixes, byte math, page rounding and refusals."""
import argparse
import unittest

import kv_budget


def gemma3_style():
    """6 layers, every 6th global — the Gemma-3/4 sliding pattern shape."""
    return {
        "num_hidden_layers": 6, "num_attention_heads": 4,
        "num_key_value_heads": 2, "hidden_size": 1024, "head_dim": 256,
        "sliding_window": 1024, "sliding_window_pattern": 6,
    }


def gpt_oss_style():
    return {
        "num_hidden_layers": 4, "num_attention_heads": 8,
        "num_key_value_heads": 2, "head_dim": 64,
        "sliding_window": 128,
        "layer_types": ["sliding_attention", "full_attention",
                        "sliding_attention", "full_attention"],
    }


class Classes(unittest.TestCase):
    def test_layer_types_split_swa_and_global(self):
        classes, window = kv_budget._layer_classes(gpt_oss_style(), 4, argparse.ArgumentParser())
        self.assertEqual(classes, ["swa", "global", "swa", "global"])
        self.assertEqual(window, 128)

    def test_pattern_makes_every_nth_layer_global(self):
        classes, _ = kv_budget._layer_classes(gemma3_style(), 6, argparse.ArgumentParser())
        self.assertEqual(classes, ["swa", "swa", "swa", "swa", "swa", "global"])

    def test_bare_sliding_window_is_uniform_swa(self):
        cfg = {"sliding_window": 4096, "use_sliding_window": True}
        classes, _ = kv_budget._layer_classes(cfg, 3, argparse.ArgumentParser())
        self.assertEqual(classes, ["swa"] * 3)

    def test_use_sliding_window_false_stays_global(self):
        cfg = {"sliding_window": 4096, "use_sliding_window": False}
        classes, _ = kv_budget._layer_classes(cfg, 3, argparse.ArgumentParser())
        self.assertEqual(classes, ["global"] * 3)

    def test_no_sliding_fields_is_all_global(self):
        classes, window = kv_budget._layer_classes({}, 3, argparse.ArgumentParser())
        self.assertEqual(classes, ["global"] * 3)
        self.assertIsNone(window)


class Budget(unittest.TestCase):
    def report(self, cfg, **kw):
        args = {"context": 4096, "dtype": "bf16", "streams": 1, "page_tokens": 0}
        args.update(kw)
        return kv_budget.budget(cfg, args.pop("context"), args.pop("dtype"),
                                args.pop("streams"), args.pop("page_tokens"),
                                argparse.ArgumentParser())

    def test_hybrid_bytes_split_by_class(self):
        rep = self.report(gpt_oss_style(), context=4096)
        # swa layers keep min(4096, 128)=128; global keep 4096.
        # per layer bytes = 2 * kept * 2 kv_heads * 64 head_dim * 2 bytes
        self.assertEqual(rep["classes"]["swa"]["bytes"], 2 * (2 * 128 * 2 * 64 * 2))
        self.assertEqual(rep["classes"]["global"]["bytes"], 2 * (2 * 4096 * 2 * 64 * 2))
        self.assertEqual(rep["bytes_per_stream"],
                         rep["classes"]["swa"]["bytes"] + rep["classes"]["global"]["bytes"])
        self.assertGreater(rep["saved_vs_all_global"], 0)

    def test_context_under_window_makes_swa_cost_global(self):
        rep = self.report(gpt_oss_style(), context=64)
        self.assertEqual(rep["classes"]["swa"]["bytes"], rep["classes"]["global"]["bytes"])
        self.assertTrue(any("under the" in w for w in rep["warnings"]))
        self.assertEqual(rep["saved_vs_all_global"], 0)

    def test_page_tokens_round_kept_up(self):
        rep = self.report(gpt_oss_style(), context=300, page_tokens=16)
        # global: 300 -> 304 kept; swa: min(300,128)=128 already a page multiple
        self.assertEqual(rep["classes"]["global"]["bytes"], 2 * (2 * 304 * 2 * 64 * 2))
        self.assertEqual(rep["classes"]["swa"]["bytes"], 2 * (2 * 128 * 2 * 64 * 2))

    def test_dtype_scales_bytes(self):
        fp8 = self.report(gpt_oss_style(), dtype="fp8")
        bf16 = self.report(gpt_oss_style(), dtype="bf16")
        self.assertEqual(fp8["bytes_per_stream"], bf16["bytes_per_stream"] // 2)
        nvfp4 = self.report(gpt_oss_style(), dtype="nvfp4")
        self.assertEqual(nvfp4["bytes_per_stream"], bf16["bytes_per_stream"] // 4)

    def test_streams_scale_total(self):
        rep = self.report(gpt_oss_style(), streams=3)
        self.assertEqual(rep["bytes_total"], rep["bytes_per_stream"] * 3)

    def test_kv_heads_default_to_attention_heads(self):
        cfg = {"num_hidden_layers": 1, "num_attention_heads": 4, "hidden_size": 512}
        rep = self.report(cfg, context=8)
        self.assertEqual(rep["kv_heads"], 4)
        self.assertEqual(rep["head_dim"], 128)


class Refusals(unittest.TestCase):
    def test_unknown_layer_type_refused_by_name(self):
        cfg = dict(gpt_oss_style())
        cfg["layer_types"] = ["sliding_attention", "rotary_attention"]
        with self.assertRaises(SystemExit):
            kv_budget._layer_classes(cfg, 2, argparse.ArgumentParser())

    def test_missing_layer_count_refused(self):
        with self.assertRaises(SystemExit):
            kv_budget._head_shape({"num_key_value_heads": 2, "head_dim": 64},
                                  argparse.ArgumentParser())

    def test_underivable_head_dim_refused(self):
        with self.assertRaises(SystemExit):
            kv_budget._head_shape({"num_hidden_layers": 1, "num_attention_heads": 4},
                                  argparse.ArgumentParser())

    def test_sliding_layers_without_window_refused(self):
        cfg = dict(gpt_oss_style())
        del cfg["sliding_window"]
        with self.assertRaises(SystemExit):
            kv_budget._layer_classes(cfg, 4, argparse.ArgumentParser())


if __name__ == "__main__":
    unittest.main()
