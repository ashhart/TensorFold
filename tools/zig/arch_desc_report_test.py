"""Equal kernels are equal all the way down, an unused helper is unused everywhere, and the table holds."""
from dataclasses import replace
import json
from pathlib import Path
import re
import tempfile
import unittest

import arch_desc_report as report
import kernel_twins as twins

SUM = "inline float {name}(float {x}) {{ return {call}({x}) + {n}; }}\n"
HALF = "inline float half_of(float v) { return v * 0.5f; }\n"


class Kernels(unittest.TestCase):
    def tree(self, files):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for path, text in files.items():
            path = self.root / ("" if path.startswith("zig/") else "zig/kernels/metal") / path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        return twins.Tree(self.root, "metal")

    def pairs(self, first, second, loose=False):
        tree = self.tree({"glm_loop/a.metal": first, "nemochonk/b.metal": second})
        return {frozenset([keep.name] + [d.name for d in drop]) for keep, drop in twins.twins(tree, twins.classes(tree, loose))}


class TwinsTest(Kernels):
    def test_renamed_copies_are_twins(self):
        a, b = (HALF + SUM.format(name=n, x=x, call="half_of", n="1.0f") for n, x in (("one", "p"), ("two", "q")))
        self.assertIn({"one", "two"}, self.pairs(a, b))

    def test_another_number_needs_a_parameter(self):
        a, b = (HALF + SUM.format(name=n, x="p", call="half_of", n=v) for n, v in (("one", "1.0f"), ("two", "2.0f")))
        self.assertNotIn({"one", "two"}, self.pairs(a, b))
        self.assertIn({"one", "two"}, self.pairs(a, b, loose=True))

    def test_a_callee_that_differs_parts_its_callers(self):
        a = HALF + SUM.format(name="one", x="p", call="half_of", n="1.0f")
        b = HALF.replace("v * 0.5f", "v / 2.0f") + SUM.format(name="two", x="p", call="half_of", n="1.0f")
        self.assertEqual(set(), self.pairs(a, b))

    def test_order_fields_and_conditions_are_part_of_the_text(self):
        a = "inline float one(float4 v) { return (v.x + v.y) + v.z; }\n"
        for b in ("(v.x + v.z) + v.y", "v.x + (v.y + v.z)"):
            self.assertEqual(set(), self.pairs(a, "inline float two(float4 v) { return " + b + "; }\n"))
        same = "inline float two(float4 v) { return (v.x + v.y) + v.z; }\n"
        self.assertEqual({frozenset({"one", "two"})}, self.pairs(a, same))
        self.assertEqual(set(), self.pairs(a, "#if FAST\n" + same + "#endif\n"))

    def test_a_prototype_stands_for_nothing(self):
        a, b = ("float half_of(float);\n" + SUM.format(name=n, x="p", call="half_of", n="1.0f") for n in ("one", "two"))
        tree = self.tree({"glm_loop/a.metal": a, "glm_loop/c.metal": HALF, "nemochonk/b.metal": b,
                          "nemochonk/d.metal": HALF.replace("v * 0.5f", "v / 2.0f")})
        self.assertEqual([], twins.twins(tree, twins.classes(tree, False)))

    def test_a_builtin_the_family_also_defines_is_left_open(self):
        a, b = (SUM.format(name=n, x="p", call="exp", n="1.0f") for n in ("one", "two"))
        self.assertIn({"one", "two"}, self.pairs(a, b))
        tree = self.tree({"nemochonk/a.metal": '#include "c.h"\n' + a, "nemochonk/b.metal": b,
                          "nemochonk/c.h": HALF.replace("half_of", "exp")})
        self.assertEqual([], twins.twins(tree, twins.classes(tree, False)))


class UnusedTest(Kernels):
    LEAF = "inline float leaf(float v) { return v; }\ninline float stem(float v) { return leaf(v); }\n"
    KERNEL = "[[kernel]] void run(device float* x [[buffer(0)]]) { x[0] = stem(x[0]); }\n"

    def names(self, files):
        tree = self.tree(files)
        said = report.mentions(self.root, tree, {d.name for d in report.unused(tree, set())})
        return {d.name for d in report.unused(tree, said)}

    def test_a_helper_only_an_unused_helper_calls_is_unused(self):
        self.assertEqual({"leaf", "stem"}, self.names({"glm_loop/a.metal": self.LEAF}))
        self.assertEqual(set(), self.names({"glm_loop/a.metal": self.LEAF + self.KERNEL}))

    def test_host_text_or_a_borrowing_kernel_keeps_a_helper_and_what_it_calls(self):
        host = {"zig/src/families/glm_loop/cut.zig": 'const text = cut(source, "float stem(");\n'}
        self.assertEqual(set(), self.names({"glm_loop/a.metal": self.LEAF, **host}))
        self.assertEqual(set(), self.names({"glm_loop/a.metal": self.LEAF, "other/b.metal": self.KERNEL}))

    def test_another_files_own_copy_keeps_nothing(self):
        self.assertEqual({"leaf", "stem"}, self.names({"glm_loop/a.metal": self.LEAF, "other/b.metal": self.LEAF + self.KERNEL}))

    def test_the_copy_that_stays_is_one_that_is_used(self):
        tree = self.tree({"glm_loop/a.metal": self.LEAF, "nemochonk/b.metal": self.LEAF + self.KERNEL})
        pairs = twins.twins(tree, twins.classes(tree, False), set(report.unused(tree, set())))
        self.assertEqual({"nemochonk"}, {twins.owner(keep.file) for keep, _ in pairs})

    def test_an_exported_function_is_somebody_elses_to_call(self):
        self.assertEqual(set(), self.names({"glm_loop/a.metal": "int answer(int v) { return v; }\n"}))


class TableTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.known = report.table(twins.ROOT), report.families(twins.ROOT)

    def test_every_kernel_exists_and_every_step_has_one_or_a_reason(self):
        self.assertEqual([], report.problems(twins.ROOT, self.rows, self.known))

    def test_a_renamed_kernel_a_lost_row_and_a_second_row_are_reported(self):
        first = self.rows[0]
        for rows in ([replace(first, names=("gone",))] + self.rows[1:], self.rows[1:], self.rows + [first]):
            self.assertEqual(1, len(report.problems(twins.ROOT, rows, self.known)))

    def test_forms_are_spelled_out_so_equal_arithmetic_reads_equal(self):
        norms = {r.family: r.form for r in self.rows if (r.op, r.backend) == ("norm", "metal")}
        self.assertEqual(5, len(set(norms.values())))
        self.assertIn(".groups = .halves", norms["glm_loop"])
        self.assertFalse([r for r in self.rows if "forms." in r.form])


class SizesTest(unittest.TestCase):
    """The sizes in families.zig against the released configurations the engines already test with."""

    def setUp(self):
        self.known = report.families(twins.ROOT)

    def same(self, family, config, names):
        shape = self.known[family]["shape"]
        for ours, theirs in names.items():
            value = shape
            for part in ours.split("."):
                value = value[part]
            self.assertEqual(float(config[theirs]), value, f"{family}.{ours}")

    def config(self, path):
        d = json.loads((twins.ROOT / "zig/src/families" / path).read_text())
        return d["text_config"]

    COMMON = {"vocab": "vocab_size", "hidden": "hidden_size", "layers": "num_hidden_layers", "heads": "num_attention_heads",
              "kv_heads": "num_key_value_heads", "eps": "rms_norm_eps"}
    EXPERTS = {"experts.count": "n_routed_experts", "experts.picks": "num_experts_per_tok", "experts.width": "moe_intermediate_size",
               "experts.scale": "routed_scaling_factor"}
    INDEX = {"index.heads": "index_n_heads", "index.dim": "index_head_dim", "index.top": "index_topk"}

    def test_deepseek(self):
        c = self.config("deepseek_v41/fixtures/config.json")
        self.same("deepseek_v41", {**c, "pool": max(c["compress_ratios"])}, {
            **self.COMMON, **self.EXPERTS, **self.INDEX, "head_dim": "head_dim", "window": "sliding_window", "streams": "hc_mult",
            "index.pool": "pool", "index.block": "candidate_block_size", "index.block_top": "candidate_topk_blocks"})
        self.assertEqual("sqrtsoftplus", c["scoring_func"])

    def test_glm(self):
        c = self.config("glm/glm54_config_fixture.json")
        self.same("glm_loop", c, {**self.COMMON, **self.EXPERTS, **self.INDEX, "head_dim": "qk_head_dim", "window": "loop_swa_window"})
        self.assertEqual(self.known["glm_loop"]["shape"]["experts"]["score"], c["scoring_func"])

    def test_qwen4(self):
        c = self.config("flashnext/fixtures/qwen4_35b_8bit_config.json")
        c["keys"] = c["indexer_budget"] // c["indexer_compress_ratio"]
        self.same("qwen4_moe", c, {
            **self.COMMON, "head_dim": "head_dim", "streams": "hc_count", "index.heads": "indexer_n_heads", "index.dim": "indexer_head_dim",
            "index.top": "keys", "index.pool": "indexer_compress_ratio", "experts.count": "num_experts",
            "experts.picks": "num_experts_per_tok", "experts.width": "moe_intermediate_size", "delta.key_heads": "linear_num_key_heads",
            "delta.value_heads": "linear_num_value_heads", "delta.key_dim": "linear_key_head_dim", "delta.value_dim": "linear_value_head_dim"})

    def test_muse(self):
        text = (twins.ROOT / "zig/src/families/muse_glimmer/config.zig").read_text()
        c = dict(re.findall(r"^    (\w+): (?:u32|f32) = ([\d.e-]+),$", text, re.M))
        self.same("muse_glimmer", c, {"vocab": "vocab", "hidden": "hidden", "layers": "layers", "heads": "n_heads", "kv_heads": "n_kv",
                                      "head_dim": "head_dim", "eps": "rms_norm_eps", "window": "sliding_window"})

    def test_nemochonk(self):
        text = (twins.ROOT / "zig/src/families/nemochonk/config.zig").read_text()
        sample = text[text.index('test "parse NemoChonk-Nano-95B pattern"'):]
        c = json.loads("".join(re.findall(r"^\s*\\\\(.*)$", sample[:sample.index("    ;\n")], re.M)))
        flat = {**c, **{f"{k}.{n}": v for k in ("gdp", "moe", "dsa") for n, v in c[k].items()}}
        flat["streams"] = c["residual"]["wide_residual"]["num_residuals"]
        self.same("nemochonk", flat, {
            "vocab": "vocab_size", "hidden": "dim", "layers": "n_layers", "heads": "n_heads", "kv_heads": "n_kv_heads",
            "head_dim": "head_dim", "eps": "norm_eps", "streams": "streams", "index.heads": "dsa.n_heads", "index.dim": "dsa.head_dim",
            "index.top": "dsa.topk", "experts.count": "moe.num_experts", "experts.picks": "moe.num_experts_per_tok",
            "experts.width": "moe.expert_hidden_dim", "experts.latent": "moe.expert_latent_dim", "experts.scale": "moe.routed_scale",
            "delta.key_heads": "gdp.n_qk_heads", "delta.value_heads": "gdp.n_v_heads", "delta.key_dim": "gdp.qk_head_dim",
            "delta.value_dim": "gdp.v_head_dim", "delta.updates": "gdp.num_householder"})


if __name__ == "__main__":
    unittest.main()
