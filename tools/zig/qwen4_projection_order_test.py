#!/usr/bin/env python3
"""Check ordered expression trees from the projection sources, without evaluating floats."""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CUDA = ROOT / "zig/kernels/cuda"
METAL = ROOT / "zig/kernels/metal/core"


def body(text, name):
    start = text.index("{", text.index(name + "("))
    depth = 1
    end = start + 1
    while depth:
        depth += (text[end] == "{") - (text[end] == "}")
        end += 1
    return text[start + 1:end - 1]


def canonical(text):
    text = re.sub(r"//[^\n]*", "", text)
    text = text.replace("tf_wo_c_", "tf_wo_m_").replace("__fmaf_rn", "fma")
    text = re.sub(r"__shfl_xor_sync\(0xffffffffu, (\w+), ([^)]+)\)", r"simd_shuffle_xor(\1, ushort(\2))", text)
    text = re.sub(r"__shfl_sync\(0xffffffffu, (\w+), ([^)]+)\)", r"simd_shuffle(\1, ushort(\2))", text)
    text = text.replace("threadIdx.x", "lid").replace("blockIdx.", "group.").replace("blockDim.", "tg_size.")
    text = text.replace("TF_INDEX", "ulong").replace("unsigned short", "ushort").replace("unsigned char", "uchar")
    text = re.sub(r"\b(device|thread)\s+", "", text)
    text = text.replace("(ulong)", "").replace("ulong(", "(")
    text = re.sub(r"(?<![\w])\(([A-Za-z_]\w*(?:\.\w+)?)\)", r"\1", text)
    text = re.sub(r"(\d+)ull\b", r"\1ul", text)
    return re.findall(r"\w+|[^\s]", text)


def add(left, right, rounded):
    tree = ("add", left, right)
    return ("bf16", tree) if rounded else tree


def partial(lane, rounded):
    tree = ("fma", lane, "+0")
    if rounded:
        tree = ("bf16", tree)
    tree = ("fma", lane + 32, tree)
    return ("bf16", tree) if rounded else tree


def baseline(rounded):
    lanes = [partial(i, rounded) for i in range(32)]
    for offset in (16, 8, 4, 2, 1):
        lanes = [add(lanes[i], lanes[i ^ offset], rounded) for i in range(32)]
    return lanes[0]


class OrderedProjection(unittest.TestCase):
    def setUp(self):
        self.c = (CUDA / "qwen4_projection_fast_math.cuh").read_text()
        self.m = (METAL / "weight_only_fast_math.metal").read_text()

    def test_math_helpers_match_between_backends(self):
        for name in ("pair_fma", "add_group", "bf16_group4t", "gather8_add", "gather4_add", "reduce32", "reduce16_pair", "epilogue"):
            self.assertEqual(canonical(body(self.c, "tf_wo_c_" + name)), canonical(body(self.m, "tf_wo_m_" + name)), name)

    def test_quad_tree_matches_baseline_with_operand_order(self):
        for text, prefix in ((self.c, "c"), (self.m, "m")):
            pair = body(text, "tf_wo_" + prefix + "_pair_fma")
            calls = re.findall(r"(?:__fmaf_rn|fma)\(([^)]*)\)", pair)
            self.assertEqual(["a0,w0,0.0f", "a1,w1,s"], [re.sub(r"\s", "", call) for call in calls])
            source = body(text, "tf_wo_" + prefix + "_bf16_group4t")
            mapping = {}
            for target, arguments in re.findall(r"float p(\d) = tf_wo_[cm]_pair_fma<CONTROL>\((.*?)\);", source):
                operands = re.findall(r"tf_wo_bf_(lo|hi)\(([xw])([01])\.([xyzw])\)", arguments)
                self.assertEqual(4, len(operands))
                half, _, _, component = operands[0]
                self.assertEqual([(half, axis, index, component) for axis, index in (("x", "0"), ("w", "0"), ("x", "1"), ("w", "1"))], operands)
                mapping["p" + target] = 2 * "xyzw".index(component) + (half == "hi")
            self.assertEqual(8, len(mapping))
            source = " ".join(canonical(source))
            shuffles = re.findall(r"p(\d) \+ = simd_shuffle_xor \( p(\d) , ushort \( (\d+) \) \)", source)
            self.assertEqual(16, len(shuffles))
            for rounded in (False, True):
                lanes = [{key: partial(8 * t + j, rounded) for key, j in mapping.items()} for t in range(4)]
                for target, operand, offset in shuffles:
                    self.assertEqual(target, operand)
                    key = "p" + target
                    next_values = [add(lanes[t][key], lanes[t ^ int(offset)][key], rounded) for t in range(4)]
                    for lane, value in zip(lanes, next_values):
                        lane[key] = value
                values = lanes[0]
                for target, left, right in re.findall(r"float ([cde]\d) = ([pcd]\d) \+ ([pcd]\d)", source):
                    values[target] = add(values[left], values[right], rounded)
                self.assertEqual(baseline(rounded), values["e0"])

    def test_pair_tree_and_group_order(self):
        for text, prefix in ((self.c, "c"), (self.m, "m")):
            for rounded in (False, True):
                source = body(text, "tf_wo_" + prefix + "_reduce16_pair")
                first = int(re.search(r"int offset = (\d+)", source)[1])
                even = [partial(2 * i, rounded) for i in range(16)]
                odd = [partial(2 * i + 1, rounded) for i in range(16)]
                while first:
                    even = [add(even[i], even[i ^ first], rounded) for i in range(16)]
                    odd = [add(odd[i], odd[i ^ first], rounded) for i in range(16)]
                    first >>= 1
                self.assertEqual(baseline(rounded), add(even[0], odd[0], rounded))
            for groups in (4, 8):
                source = body(text, "tf_wo_" + prefix + "_gather" + str(groups) + "_add")
                order = re.findall(r"total, g(\d)\)", source)
                self.assertEqual(list(map(str, range(groups))), order)

    def test_all_projection_run_bodies_match_between_backends(self):
        c = (CUDA / "qwen4_projection_fast.cuh").read_text()
        m = (METAL / "weight_only_fast.metal").read_text()
        for name in ("bf16_k512_m1_n2_run", "bf16_k512_rows_run", "bf16_k256_rows_run", "spec_rows_run"):
            self.assertEqual(canonical(body(c, "tf_wo_c_" + name)), canonical(body(m, "tf_wo_m_" + name)), name)

    def test_wide_tree_and_group_order_match_main(self):
        header = (METAL / "weight_only_wide.h").read_text()
        wrapper = (METAL / "weight_only_wide.metal").read_text()
        sums = re.sub(r"\s+", "", body(header, "tf_wo_wide_sums"))
        self.assertIn("for(intkk=first+8*t;kk<end;kk+=32)", sums)
        self.assertIn("sums[j]=tf_wo_wide_round(TF_FMA(a,tf_wo_wide_weight(p,ws,j,scale,bias),sums[j]),control)", sums)
        self.assertIn("first+p.group<p.k?first+p.group:p.k", sums)
        offsets = list(map(int, re.findall(r"q\[j\] \+ simd_shuffle_xor\(q\[j\], ushort\((\d+)\)\)", wrapper)))
        self.assertEqual([2, 1], offsets)
        quad = re.sub(r"\s+", "", body(header, "tf_wo_wide_quad"))
        self.assertIn("c[j]=tf_wo_wide_round(q[j]+q[j+4],control)", quad)
        self.assertIn("d0=tf_wo_wide_round(c[0]+c[2],control)", quad)
        self.assertIn("d1=tf_wo_wide_round(c[1]+c[3],control)", quad)
        self.assertIn("returntf_wo_wide_round(d0+d1,control)", quad)
        compact = re.sub(r"\s+", "", wrapper)
        self.assertIn("for(intbase=0;base<groups;base+=8)", compact)
        self.assertIn("for(intg=0;g<8&&base+g<groups;++g)", compact)
        self.assertIn("total+=simd_shuffle(partial,ushort(4*g))", compact)
        main = body((METAL / "weight_only.metal").read_text(), "tf_wo_prod_body")
        self.assertEqual(6, main.count("for (int offset = 16; offset; offset >>= 1)"))
        self.assertEqual(6, main.count("partial[r][c] += simd_shuffle_xor(partial[r][c], offset)"))
        self.assertEqual(6, main.count("total[r][c] += partial[r][c]"))
        for terms in (8, 16, 24, 32, 64, 72, 128):
            for rounded in (False, True):
                lanes = []
                for lane in range(32):
                    value = "+0"
                    for k in range(lane, terms, 32):
                        value = ("fma", k, value)
                        if rounded:
                            value = ("bf16", value)
                    lanes.append(value)
                want = lanes[:]
                for offset in (16, 8, 4, 2, 1):
                    want = [add(want[i], want[i ^ offset], rounded) for i in range(32)]
                quads = [lanes[8 * t:8 * t + 8] for t in range(4)]
                for offset in offsets:
                    quads = [[add(quads[t][j], quads[t ^ offset][j], rounded) for j in range(8)] for t in range(4)]
                c = [add(quads[0][j], quads[0][j + 4], rounded) for j in range(4)]
                self.assertEqual(want[0], add(add(c[0], c[2], rounded), add(c[1], c[3], rounded), rounded))

    def test_wide_dispatch_uses_whole_projection_rows_before_chunk_tails(self):
        source = (ROOT / "zig/src/families/qwen4/metal_gpu.zig").read_text()
        project = body(source, "project")
        self.assertRegex(project, r"\.encode\(try g.encoder\(\), core.weight_only_wide.forRows\(g.projection_body, x.rows\), sp,")


if __name__ == "__main__":
    unittest.main()
