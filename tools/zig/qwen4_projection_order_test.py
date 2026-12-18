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


def compact(text):
    return re.sub(r"\s+", "", re.sub(r"//[^\n]*", "", text))


def number(pattern, text):
    found = re.search(pattern, text)
    if found is None:
        raise AssertionError("source pattern missing: " + pattern)
    return tuple(map(int, found.groups()))


class MultiRowVerify(unittest.TestCase):
    def setUp(self):
        self.fast = (CUDA / "qwen4_projection_fast.cuh").read_text()
        self.argmax = (CUDA / "qwen4_projection_argmax.cuh").read_text()

    def test_mlx8_rows_keep_every_lane_k_sequence_and_byte(self):
        src = compact(body(self.fast, "tf_wo_c_mlx8_rows_run"))
        chunk, = number(r"for\(intbase=first;base<end;base\+=(\d+)\)", src)
        stride, = number(r"constintat=base\+(\d+)\*lane;", src)
        rounds, = number(r"for\(intj=0;j<(\d+);\+\+j\)", src)
        words, quad = number(r"__shfl_sync\(0xffffffffu,word,(\d+)\*j\+\(lane>>(\d+)\)\)", src)
        step, = number(r"constintk=base\+(\d+)\*j\+lane;", src)
        bits, mask = number(r"held>>\((\d+)\*\(lane&(\d+)\)\)", src)
        for k_len in (64, 96, 128, 192, 1028, 4096):
            for group in (32, 64, 128, 256):
                memory = [(7 * i + 3) % 251 for i in range(k_len)]
                for first in range(0, k_len, group):
                    end = min(first + group, k_len)
                    seen = [[] for _ in range(32)]
                    for base in range(first, end, chunk):
                        held = [None] * 32
                        for lane in range(32):
                            at = base + stride * lane
                            if at < end:
                                held[lane] = sum(memory[at + i] << (8 * i) for i in range(4))
                        for j in range(rounds):
                            for lane in range(32):
                                k = base + step * j + lane
                                if k >= end:
                                    continue
                                word = held[words * j + (lane >> quad)]
                                self.assertIsNotNone(word)
                                seen[lane].append((k, (word >> (bits * (lane & mask))) & 0xFF))
                    for lane in range(32):
                        want = [(k, memory[k]) for k in range(first + lane, end, 32)]
                        self.assertEqual(want, seen[lane], (k_len, group, first, lane))

    def test_mlx8_rows_keep_the_scalar_arithmetic_and_fallback(self):
        mlx8 = compact(body(self.fast, "tf_wo_c_mlx8_rows_run"))
        spec = compact(body(self.fast, "tf_wo_c_spec_rows_run"))
        shared = (
            "constTF_INDEXgrp=(TF_INDEX)col*(TF_INDEX)(p.k/step_g)+(TF_INDEX)(first/step_g);",
            "constintend=first+step_g<p.k?first+step_g:p.k;",
            "constfloata=tf_wo_bf(x[(TF_INDEX)rr*(TF_INDEX)p.k+(TF_INDEX)k]);",
            "sum[r]=__fmaf_rn(a,weight,sum[r]);if(CONTROL==4)sum[r]=tf_wo_bf(tf_wo_round(sum[r]));",
            "constfloatpartial=tf_wo_c_reduce32<CONTROL>(sum[r]);if(lane==0)total[r]=tf_wo_c_add_group<CONTROL>(total[r],partial);",
            "out[(TF_INDEX)(row0+r)*(TF_INDEX)p.n+(TF_INDEX)col]=tf_wo_c_epilogue<CONTROL>(total[r],repetition);",
        )
        for line in shared:
            self.assertIn(line, mlx8)
            self.assertIn(line, spec)
        self.assertIn("sc=tf_wo_meta(s,grp,p.scale_kind);", spec)
        self.assertIn("constfloatsc=tf_wo_meta(s,grp,p.scale_kind);", mlx8)
        self.assertIn("constfloatbi=tf_wo_meta(b,grp,p.scale_kind);", mlx8)
        self.assertIn("if(k>=end||(CONTROL==3&&k==p.k-1))continue;", mlx8)
        self.assertIn("constfloatweight=TF_FMA(float((held>>(8*(lane&3)))&0xffu),sc,bi);", mlx8)
        header = compact((METAL / "weight_only.h").read_text())
        self.assertIn("returnTF_FMA(float(code),scale,bias);", header)
        self.assertIn("if((p.k&3)!=0||(p.group&31)!=0||(reinterpret_cast<unsignedlonglong>(w_col)&3ull)!=0){"
                      "tf_wo_c_spec_rows_run<2,RM,CONTROL>(x,w,s,b,out,p,repetition);return;}", mlx8)
        table = compact(self.fast[self.fast.index("#define TF_WO_CU_FAST_SET"):])
        self.assertIn("TF_WO_CU_MLX8(tf_qwen4_fast_mlx8_m4##SUFFIX,4,CONTROL)", table)
        self.assertIn("TF_WO_CU_SPEC(tf_qwen4_fast_mlx8_m1##SUFFIX,2,1,CONTROL)", table)
        self.assertEqual(1, table.count("TF_WO_CU_MLX8("))

    def pair_branch(self):
        run = body(self.argmax, "tf_wo_c_bf16_argmax_part_run")
        start = run.index("} else if (RM > 1 && RM <= 4 && meta.aligned16 != 0) {")
        end = run.index("} else if (meta.aligned16 != 0) {")
        self.assertLess(start, end)
        return compact(run[start:end]), compact(run[end:])

    def test_argmax_pairs_cover_every_column_once(self):
        pair, _ = self.pair_branch()
        lead, stride = number(r"for\(intcol0=col_lo\+sg\*(\d+);col0<col_hi;col0\+=(\d+)\)", pair)
        self.assertIn("__launch_bounds__(128)", self.argmax)
        for lo, hi in ((0, 1), (0, 7), (0, 8), (16, 31), (5, 1029), (1024, 2048)):
            hits = {}
            for sg in range(128 // 32):
                for col0 in range(lo + sg * lead, hi, stride):
                    for col in (col0, col0 + 1):
                        if col < hi:
                            hits[col] = hits.get(col, 0) + 1
            self.assertEqual({c: 1 for c in range(lo, hi)}, hits, (lo, hi))

    def test_argmax_pairs_keep_each_column_sum_and_candidate(self):
        pair, single = self.pair_branch()
        self.assertIn("total[r]=tf_wo_c_gather8_add<0>(total[r],tf_wo_c_bf16_group4t<0>(xv[idx0],xv[idx1],w0,w1),lane);", single)
        self.assertIn("constuint4x0=xv[idx0];constuint4x1=xv[idx1];", pair)
        for col in ("0", "1"):
            self.assertIn(f"t{col}[r]=tf_wo_c_gather8_add<0>(t{col}[r],tf_wo_c_bf16_group4t<0>(x0,x1,w0_{col},w1_{col}),lane);", pair)
            self.assertIn(f"constuint4w0_{col}=wv{col}[idx0];constuint4w1_{col}=wv{col}[idx1];", pair)
            self.assertIn(f"constfloatbw0{col}=tf_wo_bf(wu{col}[first+lane]);", pair)
            self.assertIn(f"constfloatbw1{col}=tf_wo_bf(wu{col}[first+32+lane]);", pair)
            self.assertIn(f"constfloatres{col}=tf_wo_c_reduce32<0>(tf_wo_c_pair_fma<0>(a0,bw0{col},a1,bw1{col}));", pair)
            self.assertIn(f"constfloatres{col}=tf_wo_c_reduce32<0>(tf_wo_bf16_tail_lane(xr,w_c{col},p.k,first,lane,0));", pair)
            self.assertIn(f"tf_max_bits(uint32_t(tf_wo_round(t{col}[r]))<<16,uint64_t(col{col}))", pair)
        self.assertIn("tf_wo_c_reduce32<0>(tf_wo_c_pair_fma<0>(tf_wo_bf(xr[first+lane]),bw0,tf_wo_bf(xr[first+32+lane]),bw1))", single)
        self.assertIn("constfloata0=tf_wo_bf(xr[first+lane]);constfloata1=tf_wo_bf(xr[first+32+lane]);", pair)
        self.assertIn("for(;first+512<=p.k;first+=512)", pair)
        self.assertIn("for(;first+64<=p.k;first+=64)", pair)
        self.assertIn("for(;first<p.k;first+=64)", pair)

    def test_argmax_pick_is_order_free(self):
        order = compact((CUDA / "torch_ops/argmax_order.h").read_text())
        self.assertIn("if(left_nan!=right_nan)returnleft_nan!=0;", order)
        self.assertIn("if(!left_nan&&left_key!=right_key)returnleft_key>right_key;", order)
        self.assertIn("returnleft_column<right_column;", order)

        def wins(left, right):
            if left[1] != right[1]:
                return left[1] != 0
            if not left[1] and left[0] != right[0]:
                return left[0] > right[0]
            return left[2] < right[2]

        import itertools
        import random
        rng = random.Random(8040)
        for _ in range(200):
            cands = [(rng.choice((1, 2, 3)), rng.choice((0, 0, 1)), col) for col in rng.sample(range(64), 6)]
            winners = set()
            for perm in itertools.islice(itertools.permutations(cands), 40):
                best = perm[0]
                for c in perm[1:]:
                    best = best if wins(best, c) else c
                winners.add(best)
            self.assertEqual(1, len(winners))


if __name__ == "__main__":
    unittest.main()
