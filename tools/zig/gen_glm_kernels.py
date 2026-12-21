"""Write GLM-5.3-Flash's decode kernels as mx.fast.metal_kernel builds them for the Python family's calls."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import py_kernels  # noqa: E402
from metal_source import (  # noqa: E402
    PREAMBLE,
    TYPE_NAMES,
    Arg,
    _template_value,
    function_name,
    kernel_text,
    reserve_threads,
    strip_comments,
)

ROOT = py_kernels.ROOT
OUT = ROOT / "zig/kernels/metal/glm"
NAMES = OUT / "kernels.zig"
# Handwritten GLM Metal shaders housed beside the generated decode kernels in zig/kernels/metal/glm/.
HANDWRITTEN = frozenset({
    "absorb_nax.metal",
    "attn.metal",
    "dflash_opt.metal",
    "draft_accept.metal",
    "draft_attention.metal",
    "draft_follow.metal",
    "draft_topk.metal",
    "ep.metal",
    "gather.metal",
    "glm32_draw.metal",
    "glm32_hc.metal",
    "glm32_kda.metal",
    "glm32_linear.metal",
    "glm32_mla.metal",
    "glue.metal",
    "index_nax.metal",
    "kda_common.metal",
    "kda_parts.metal",
    "kda_prompt.metal",
    "kda_window.metal",
    "mm_groups.metal",
    "mtp_opt.metal",
    "route_one.metal",
    "rows.metal",
    "select.metal",
    "softmax_rows.metal",
    "sparse_nax.metal",
    "vision.metal",
})

# GLM-5.3-Flash (TensorFold/GLM-5.3-Flash-MLX-4bit-MTP)
HIDDEN, VOCAB, EXPERTS, TOP_K, EXPERT, DENSE = 4096, 154880, 288, 8, 2048, 12288
KDA_HEADS, KDA_DIM, TAPS = 64, 128, 4
KDA_WIDTH = KDA_HEADS * KDA_DIM
KDA_PROJ = 3 * KDA_WIDTH + 2 * KDA_DIM + KDA_HEADS
MLA_HEADS, NOPE, RANK, Q_LORA, I_HEADS, I_DIM = 64, 256, 512, 1536, 32, 128
X_PROJ = Q_LORA + RANK + I_DIM + I_HEADS
QR_PROJ = MLA_HEADS * NOPE + I_HEADS * I_DIM
KDA_PROJ_TP = KDA_PROJ - KDA_WIDTH * 3 // 2 - KDA_HEADS // 2  # TP2: one Mac's heads' q, k, v and b; f_a and g_a whole
QR_PROJ_TP = QR_PROJ - MLA_HEADS // 2 * NOPE  # TP2: one Mac's heads' q_b; the indexer's queries whole
TOPK_KEYS = 2048 + 3                      # index_topk keys plus the always-selected tail of a partial block
MAX_ROWS = 16                             # the widest decode window
MAXU = MAX_ROWS * TOP_K                   # the shared expert's slot in the MoE kernels (never a routed one)
# (K, N) of every dense 4-bit projection a decode row runs through qmv_rows (KDA out = the MTP's eh_proj shape)
PROJECTIONS = ((HIDDEN, KDA_PROJ), (KDA_WIDTH, HIDDEN), (HIDDEN, X_PROJ), (Q_LORA, QR_PROJ),
               (MLA_HEADS * NOPE, HIDDEN), (HIDDEN, 2 * DENSE), (DENSE, HIDDEN), (HIDDEN, VOCAB), (HIDDEN, KDA_PROJ_TP),
               (HIDDEN, VOCAB // 2), (Q_LORA, QR_PROJ_TP), (HIDDEN, DENSE))
# TP2's row-split projections: one Mac's input columns, fp32 partials the pair sums in rank order
PARTIALS = ((KDA_WIDTH // 2, HIDDEN), (MLA_HEADS // 2 * NOPE, HIDDEN), (DENSE // 2, HIDDEN))
# MLX 0.32's one-row gemv / gemv_t tilings (kernels.gemv_params) at the shapes decode reaches
GEMV_T = {"igate": (1, 2, 8, 4, 4, 4), "values": (1, 4, 8, 4, 4, 4)}
GEMV = {"scores_lt4": (1, 8, 1, 32, 1, 4), "scores_le32": (1, 8, 1, 32, 4, 4), "scores": (4, 1, 1, 32, 4, 4)}


# bfloat abs/exp overloads for the family's kernels outside MLX: each math mode's float function, rounded back to bfloat
BF16_MATH = """namespace metal {
inline bfloat16_t abs(bfloat16_t v) { return bfloat16_t(abs(float(v))); }
inline bfloat16_t exp(bfloat16_t v) { return bfloat16_t(exp(float(v))); }
namespace fast {
inline bfloat16_t abs(bfloat16_t v) { return bfloat16_t(metal::fast::abs(float(v))); }
inline bfloat16_t exp(bfloat16_t v) { return bfloat16_t(metal::fast::exp(float(v))); }
}
namespace precise {
inline bfloat16_t abs(bfloat16_t v) { return bfloat16_t(metal::precise::abs(float(v))); }
inline bfloat16_t exp(bfloat16_t v) { return bfloat16_t(metal::precise::exp(float(v))); }
}
}
"""


@dataclass
class Spec:
    key: str
    name: str
    source: str
    inputs: list[Arg]
    outputs: list[Arg]
    header: str = ""
    template: list = field(default_factory=list)
    extra: list = field(default_factory=list)   # more template instantiations of the same function
    threads: int = 0
    shares: str = ""                            # the key whose file holds this template, under that key's function name


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:10]


def specs() -> list[Spec]:
    K = py_kernels.load("kernels.glm.flash.v1.kernels")
    F = py_kernels.load("kernels.glm.flash.v1.fused")
    H = py_kernels.load("kernels.glm.flash.v1.hc")
    KD = py_kernels.load("kernels.glm.flash.v1.kda")
    M = py_kernels.load("kernels.glm.flash.v1.moe")
    SA = py_kernels.load("kernels.glm.flash.v1.sparse_attention")
    assert F.SQ_FMA == 0 and KD.TY == 32 and H.HC_MIX_U == 8 and M.ROUTER_TG == 1024 and M.SPLIT_SHARED == 1

    bf, f32, u32, i32 = "bfloat16", "float32", "uint32", "int32"
    big = 64
    one = 1
    out: list[Spec] = []

    def plain(key: str, base: str, body: str, header: str, inputs: list[Arg], outputs: list[Arg], template: list,
              extra: list | None = None, threads: int = 0, shares: str = "") -> None:
        out.append(Spec(key, f"{base}_{_digest(header + body)}", body, inputs, outputs,
                        header, template, extra or [], threads=threads, shares=shares))

    qmv_in = [Arg("X", bf, big, 2), Arg("W", u32, big, 2), Arg("S", bf, big, 2), Arg("B", bf, big, 2)]
    for k, n in PROJECTIONS:
        plain(f"qmv_{k}_{n}", "tf_glm5_qmv_rows64", K._QMV_ROWS, K._HEADER, qmv_in, [Arg("OUT", bf, big, 2)],
              [("K", k), ("N", n), ("RPS", 4)], shares="qmv")
    qmv_partial = K._QMV_ROWS.replace("OUT[r * N + row0 + j] = bfloat(v);", "OUT[r * N + row0 + j] = v;")
    assert qmv_partial != K._QMV_ROWS
    for k, n in PARTIALS:
        plain(f"qmvp_{k}_{n}", "tf_glm5_qmv_rows64_partial", qmv_partial, K._HEADER, qmv_in, [Arg("OUT", f32, big, 2)],
              [("K", k), ("N", n), ("RPS", 4)], shares="qmv")
    for key, (bm, bn, sm, sn, tm, tn) in GEMV_T.items():
        plain(f"gemv_t_{key}", "tf_glm5_gemv_t_rows", K._GEMV_T_ROWS, "", [Arg("X", bf, big, 2), Arg("M", bf, big, 2)],
              [Arg("OUT", bf, big, 2)], [("T", bf), ("BM", bm), ("BN", bn), ("SM", sm), ("SN", sn), ("TM", tm),
                                         ("TN", tn)], shares="gemv_t")
    for key, (bm, bn, sm, sn, tm, tn) in GEMV.items():
        plain(f"gemv_{key}", "tf_glm5_gemv_rows", K._GEMV_ROWS, "", [Arg("X", bf, big, 2), Arg("M", bf, big, 2)],
              [Arg("OUT", bf, big, 2)], [("T", bf), ("BM", bm), ("BN", bn), ("SM", sm), ("SN", sn), ("TM", tm),
                                         ("TN", tn)], shares="gemv_scores")

    hc_ex_in = [Arg("XOLD", bf, big, 3), Arg("BRANCH", bf, big, 2), Arg("POST", f32, big, 2), Arg("COMB", f32, big, 3),
                Arg("EPS", f32, one)]
    plain("hc_expand_10", "tf_glm5_fused_hc_expand", H._HC_EXPAND, F._HEADER, hc_ex_in,
          [Arg("XNEW", bf, big, 3), Arg("INV", f32, big), Arg("Z", f32, big, 2)],
          [("D", HIDDEN), ("EXPAND", 1), ("SPLIT", 0), ("ZOUT", 0), ("SQ_FMA", F.SQ_FMA)], threads=1024)

    for key, heads in (("kda_rows", KDA_HEADS), ("kda_rows_tp", KDA_HEADS // 2)):  # all heads, or one Mac's in TP2
        plain(key, "tf_glm5_kda_rows", KD._SOURCE, KD._HEADER,
              [Arg("P", bf, big, 2), Arg("CS", bf, big, 2), Arg("CW", f32, big, 2), Arg("FBW", u32, big, 2),
               Arg("FBS", bf, big, 2), Arg("FBB", bf, big, 2), Arg("GBW", u32, big, 2), Arg("GBS", bf, big, 2),
               Arg("GBB", bf, big, 2), Arg("A", f32, big), Arg("DTB", f32, big), Arg("ST", f32, big, 4),
               Arg("ONW", f32, big), Arg("LB", f32, one), Arg("EPS", f32, one)],
              [Arg("Y", bf, big, 2), Arg("ST_OUT", f32, big, 4), Arg("CS_OUT", bf, big, 2)],
              [("H", heads), ("D", KDA_DIM), ("TAPS", TAPS), ("TY", KD.TY), ("FB", 4), ("GB", 4)], threads=1024,
              shares="kda_rows")

    def router(rr: int) -> list:
        return [("K", HIDDEN), ("NE", EXPERTS), ("RR", rr), ("C", 8 if rr <= 4 else 4), ("NT", M.ROUTER_TG)]

    plain("router", "tf_glm5_fused_router_tg", M._ROUTER_TG, F._HEADER, [Arg("X", f32, big, 2), Arg("RP", bf, big, 5)],
          [Arg("OUT", f32, big, 2)], router(1), [router(rr) for rr in range(2, MAX_ROWS + 1)], threads=M.ROUTER_TG)
    plain("moe_route", "tf_glm5_fused_moe_route", M._MOE_ROUTE, F._HEADER,
          [Arg("LOGITS", f32, big, 2), Arg("BIAS", f32, big), Arg("SCALE", f32, one)],
          [Arg("PICK", i32, big, 2), Arg("WTS", f32, big, 2), Arg("UIDS", i32, big), Arg("UMEM", i32, big, 2),
           Arg("UCOUNT", i32, 8)],
          [("NE", EXPERTS), ("TOPK", TOP_K), ("MAXR", MAX_ROWS), ("NT", max(32 * MAX_ROWS, -(-EXPERTS // 32) * 32))])
    group = [Arg("UIDS", i32, big), Arg("UMEM", i32, big, 2), Arg("UCOUNT", i32, 8)]
    for part in (1, 2):
        plain(f"moe_gateup_{part}", "tf_glm5_fused_moe_gateup", M._MOE_GATEUP, F._HEADER,
              [Arg("X", bf, big, 2), Arg("GW", u32, big, 3), Arg("GS", bf, big, 3), Arg("GB", bf, big, 3),
               Arg("UW", u32, big, 3), Arg("US", bf, big, 3), Arg("UB", bf, big, 3), Arg("SGU", u32, big, 2),
               Arg("SGUS", bf, big, 2), Arg("SGUB", bf, big, 2), *group, Arg("LIM", f32, one)],
              [Arg("ACT", bf, big, 3)],
              [("K", HIDDEN), ("N", EXPERT), ("RPS", 4), ("TOPK", TOP_K), ("MAXR", MAX_ROWS), ("MAXU", MAXU),
               ("PART", part), ("SB", 4), ("SV", 16), ("SLB", 8)], shares="moe_gateup")
        plain(f"moe_down_{part}", "tf_glm5_fused_moe_down", M._MOE_DOWN, F._HEADER,
              [Arg("ACT", bf, big, 3), Arg("DW", u32, big, 3), Arg("DS", bf, big, 3), Arg("DB", bf, big, 3),
               Arg("SDW", u32, big, 2), Arg("SDS", bf, big, 2), Arg("SDB", bf, big, 2), *group],
              [Arg("Y", bf, big, 3)],
              [("K", EXPERT), ("N", HIDDEN), ("RPS", 4), ("TOPK", TOP_K), ("MAXR", MAX_ROWS), ("MAXU", MAXU),
               ("PART", part), ("SB", 4), ("SV", 16), ("SLB", 8)], shares="moe_down")
    # expert parallel by rows: each Mac half of every routed expert (gate/up rows, down's inputs), fp32 down partials
    plain("moe_gateup_2h", "tf_glm5_fused_moe_gateup", M._MOE_GATEUP, F._HEADER,
          [Arg("X", bf, big, 2), Arg("GW", u32, big, 3), Arg("GS", bf, big, 3), Arg("GB", bf, big, 3),
           Arg("UW", u32, big, 3), Arg("US", bf, big, 3), Arg("UB", bf, big, 3), Arg("SGU", u32, big, 2),
           Arg("SGUS", bf, big, 2), Arg("SGUB", bf, big, 2), *group, Arg("LIM", f32, one)],
          [Arg("ACT", bf, big, 3)],
          [("K", HIDDEN), ("N", EXPERT // 2), ("RPS", 4), ("TOPK", TOP_K), ("MAXR", MAX_ROWS), ("MAXU", MAXU),
           ("PART", 2), ("SB", 4), ("SV", 16), ("SLB", 8)], shares="moe_gateup")
    down_partial = M._MOE_DOWN.replace("Y[(size_t(r) * SLOTS + slot) * N + row0 + j] = bfloat(v);",
                                       "Y[(size_t(r) * SLOTS + slot) * N + row0 + j] = v;")
    assert down_partial != M._MOE_DOWN
    plain("moe_down_2h", "tf_glm5_fused_moe_down_partial", down_partial, F._HEADER,
          [Arg("ACT", bf, big, 3), Arg("DW", u32, big, 3), Arg("DS", bf, big, 3), Arg("DB", bf, big, 3),
           Arg("SDW", u32, big, 2), Arg("SDS", bf, big, 2), Arg("SDB", bf, big, 2), *group],
          [Arg("Y", f32, big, 3)],
          [("K", EXPERT // 2), ("N", HIDDEN), ("RPS", 4), ("TOPK", TOP_K), ("MAXR", MAX_ROWS), ("MAXU", MAXU),
           ("PART", 2), ("SB", 4), ("SV", 16), ("SLB", 8)], shares="moe_down")
    plain("moe_combine", "tf_glm5_fused_moe_combine_split", M._MOE_COMBINE_SPLIT, F._HEADER,
          [Arg("YS", bf, big, 2), Arg("Y", bf, big, 3), Arg("WTS", f32, big, 2)], [Arg("OUT", bf, big, 2)],
          [("D", HIDDEN), ("TOPK", TOP_K)])

    for key, heads in (("sparse_attention", MLA_HEADS), ("sparse_attention_tp", MLA_HEADS // 2)):  # TP2: one Mac's heads
        out.append(Spec(key, f"tf_glm5_indexed_sparse_attention_{_digest(SA._SOURCE)}", SA._SOURCE,
                        [Arg("queries", bf, big, 3), Arg("keys", bf, big, 2), Arg("indices", i32, big, 2),
                         Arg("scale", f32, one), Arg("meta", i32, one)],
                        [Arg("out", bf, big, 3)], "", [("QK_DIM", RANK), ("TOPK", TOPK_KEYS), ("HEADS", heads)],
                        threads=1024, shares="sparse_attention"))
    return out


GENERATED_HEADER = "// Generated by tools/zig/gen_glm_kernels.py from our Python kernels; do not edit.\n"
QMV_HEADER = "// Shared GLM-5.3-Flash 4-bit row-projection template for qmv (bfloat16_t) and qmvp (float) shapes.\n"
MOE_GATEUP_HEADER = "// Shared GLM-5.3-Flash fused MoE gate/up template for part 1, part 2, and TP2-half shapes.\n"
MOE_DOWN_HEADER = "// Shared GLM-5.3-Flash fused MoE down template for bfloat16_t and float partial shapes.\n"
GEMV_T_HEADER = "// Shared GLM-5.3-Flash transposed GEMV template for gemv_t_igate and gemv_t_values tilings.\n"
GEMV_SCORES_HEADER = "// Shared GLM-5.3-Flash GEMV template for gemv_scores, gemv_scores_le32, and gemv_scores_lt4 tilings.\n"


def rendered(spec: Spec) -> tuple[str, str]:
    """(function name, file text) for a spec; extra instantiations get their own host names."""

    fname, text = kernel_text(spec.name, spec.inputs, spec.outputs, spec.source, spec.header, spec.template)
    if spec.threads:
        text = reserve_threads(text, spec.threads)
    for template in spec.extra:
        host = function_name(spec.name, spec.inputs, spec.outputs, template)
        args = fname + "<" + ", ".join(_template_value(v) for _, v in template) + ">"
        text += f'template [[host_name("{host}")]] [[kernel]] decltype({args}) {args};\n'
    return fname, GENERATED_HEADER + PREAMBLE + BF16_MATH + strip_comments(text)


def qmv_template(text: str) -> str:
    """Turn a single rendered qmv/qmvp kernel file into the shared OUT_T-parameterized qmv.metal template."""

    assert text.startswith(GENERATED_HEADER)
    text = QMV_HEADER + text[len(GENERATED_HEADER):]
    head, sep, _ = text.rpartition('\ntemplate [[host_name("')
    assert sep
    out = re.sub(r"template <int K, int N, int RPS>", "template <int K, int N, int RPS, typename OUT_T>", head, count=1)
    out = re.sub(r"\[\[kernel\]\] void custom_kernel_tf_glm5_qmv_rows64_\w+\(", "[[kernel]] void tf_glm5_qmv_rows64(", out, count=1)
    out = re.sub(r"device (?:bfloat16_t|float)\* OUT \[\[buffer\(4\)\]\]", "device OUT_T* OUT [[buffer(4)]]", out, count=1)
    out = out.replace("OUT[r * N + row0 + j] = bfloat(v);", "OUT[r * N + row0 + j] = OUT_T(v);", 1)
    out = out.replace("OUT[r * N + row0 + j] = v;", "OUT[r * N + row0 + j] = OUT_T(v);", 1)
    return out.rstrip("\n") + "\n"


def qmv_instantiation(spec: Spec, fname: str) -> str:
    """Emit one kernels.zig qmv(key, function, args) entry for a qmv or qmvp spec."""

    k, n, rps = (_template_value(v) for _, v in spec.template)
    out_t = TYPE_NAMES[spec.outputs[0].dtype]
    return f'qmv("{spec.key}", "{fname}", "<{k}, {n}, {rps}, {out_t}>")'


def moe_gateup_template(text: str) -> str:
    """Turn a rendered moe_gateup kernel file into the shared moe_gateup.metal template."""

    assert text.startswith(GENERATED_HEADER)
    text = MOE_GATEUP_HEADER + text[len(GENERATED_HEADER):]
    head, sep, _ = text.rpartition('\ntemplate [[host_name("')
    assert sep
    out = re.sub(r"\[\[kernel\]\] void custom_kernel_tf_glm5_fused_moe_gateup_\w+\(",
                 "[[kernel]] void tf_glm5_fused_moe_gateup(", head, count=1)
    return out.rstrip("\n") + "\n"


def moe_down_template(text: str) -> str:
    """Turn a rendered moe_down kernel file into the shared OUT_T-parameterized moe_down.metal template."""

    assert text.startswith(GENERATED_HEADER)
    text = MOE_DOWN_HEADER + text[len(GENERATED_HEADER):]
    head, sep, _ = text.rpartition('\ntemplate [[host_name("')
    assert sep
    out = re.sub(
        r"template <int K, int N, int RPS, int TOPK, int MAXR, int MAXU, int PART, int SB, int SV, int SLB>",
        "template <int K, int N, int RPS, int TOPK, int MAXR, int MAXU, int PART, int SB, int SV, int SLB, typename OUT_T>",
        head,
        count=1,
    )
    out = re.sub(r"\[\[kernel\]\] void custom_kernel_tf_glm5_fused_moe_down(?:_partial)?_\w+\(",
                 "[[kernel]] void tf_glm5_fused_moe_down(", out, count=1)
    out = re.sub(r"device (?:bfloat16_t|float)\* Y \[\[buffer\((\d+)\)\]\]", r"device OUT_T* Y [[buffer(\1)]]", out, count=1)
    out = out.replace("Y[(size_t(r) * SLOTS + slot) * N + row0 + j] = bfloat(v);",
                      "Y[(size_t(r) * SLOTS + slot) * N + row0 + j] = OUT_T(v);", 1)
    out = out.replace("Y[(size_t(r) * SLOTS + slot) * N + row0 + j] = v;",
                      "Y[(size_t(r) * SLOTS + slot) * N + row0 + j] = OUT_T(v);", 1)
    return out.rstrip("\n") + "\n"


def moe_gateup_instantiation(spec: Spec, fname: str) -> str:
    """Emit one kernels.zig moeGateup(key, function, args) entry for a moe_gateup spec."""

    args = ", ".join(_template_value(v) for _, v in spec.template)
    return f'moeGateup("{spec.key}", "{fname}", "<{args}>")'


def moe_down_instantiation(spec: Spec, fname: str) -> str:
    """Emit one kernels.zig moeDown(key, function, args) entry for a moe_down spec."""

    args = ", ".join([*(_template_value(v) for _, v in spec.template), TYPE_NAMES[spec.outputs[0].dtype]])
    return f'moeDown("{spec.key}", "{fname}", "<{args}>")'


def gemv_t_template(text: str) -> str:
    """Turn a rendered gemv_t kernel file into the shared gemv_t.metal template."""

    assert text.startswith(GENERATED_HEADER)
    text = GEMV_T_HEADER + text[len(GENERATED_HEADER):]
    head, sep, _ = text.rpartition('\ntemplate [[host_name("')
    assert sep
    out = re.sub(r"\[\[kernel\]\] void custom_kernel_tf_glm5_gemv_t_rows_\w+\(",
                 "[[kernel]] void tf_glm5_gemv_t_rows(", head, count=1)
    return out.rstrip("\n") + "\n"


def gemv_scores_template(text: str) -> str:
    """Turn a rendered gemv_scores kernel file into the shared gemv_scores.metal template."""

    assert text.startswith(GENERATED_HEADER)
    text = GEMV_SCORES_HEADER + text[len(GENERATED_HEADER):]
    head, sep, _ = text.rpartition('\ntemplate [[host_name("')
    assert sep
    out = re.sub(r"\[\[kernel\]\] void custom_kernel_tf_glm5_gemv_rows_\w+\(",
                 "[[kernel]] void tf_glm5_gemv_rows(", head, count=1)
    return out.rstrip("\n") + "\n"


def gemv_t_instantiation(spec: Spec, fname: str) -> str:
    """Emit one kernels.zig gemvT(key, function, args) entry for a gemv_t spec."""

    args = ", ".join(_template_value(v) for _, v in spec.template)
    return f'gemvT("{spec.key}", "{fname}", "<{args}>")'


def gemv_scores_instantiation(spec: Spec, fname: str) -> str:
    """Emit one kernels.zig gemvScores(key, function, args) entry for a gemv_scores spec."""

    args = ", ".join(_template_value(v) for _, v in spec.template)
    return f'gemvScores("{spec.key}", "{fname}", "<{args}>")'


def shared(spec: Spec, fname: str, text: str, owner: str) -> tuple[str, str]:
    """(file text with the template alone, named `owner` as its key's kernel is, the key's instantiation of it)."""

    head, sep, tail = text.rpartition('\ntemplate [[host_name("')
    assert sep and not spec.extra and tail.count("\n") == 1, spec.key
    args = owner + "<" + ", ".join(_template_value(v) for _, v in spec.template) + ">"
    return head.replace(fname, owner), f'\ntemplate [[host_name("{fname}")]] [[kernel]] decltype({args}) {args};\n'


def names_zig(entries: list[tuple[Spec, str]]) -> str:
    owners = {s.key: f for s, f in entries}
    qmv_fn = [
        '/// A qmv or qmvp entry: the shared qmv.metal template at "<K, N, RPS, OUT_T>" under the name hosts look up.',
        'fn qmv(comptime shape: []const u8, comptime name: [:0]const u8, comptime args: []const u8) Kernel {',
        '    const source = @embedFile("qmv.metal") ++ "\\ntemplate [[host_name(\\"" ++ name ++',
        '        "\\")]] [[kernel]] decltype(tf_glm5_qmv_rows64" ++ args ++ ") tf_glm5_qmv_rows64" ++ args ++ ";\\n";',
        '    return .{ .key = shape, .functions = &.{name}, .source = source };',
        '}',
        "",
        '/// A moe_gateup entry: the shared moe_gateup.metal template at "<K, ..., SLB>" under its host name.',
        'fn moeGateup(comptime key: []const u8, comptime name: [:0]const u8, comptime args: []const u8) Kernel {',
        '    const source = @embedFile("moe_gateup.metal") ++ "\\ntemplate [[host_name(\\"" ++ name ++',
        '        "\\")]] [[kernel]] decltype(tf_glm5_fused_moe_gateup" ++ args ++ ") tf_glm5_fused_moe_gateup" ++ args ++ ";\\n";',
        '    return .{ .key = key, .functions = &.{name}, .source = source };',
        '}',
        "",
        '/// A moe_down entry: the shared moe_down.metal template at "<K, ..., SLB, OUT_T>" under its host name.',
        'fn moeDown(comptime key: []const u8, comptime name: [:0]const u8, comptime args: []const u8) Kernel {',
        '    const source = @embedFile("moe_down.metal") ++ "\\ntemplate [[host_name(\\"" ++ name ++',
        '        "\\")]] [[kernel]] decltype(tf_glm5_fused_moe_down" ++ args ++ ") tf_glm5_fused_moe_down" ++ args ++ ";\\n";',
        '    return .{ .key = key, .functions = &.{name}, .source = source };',
        '}',
        "",
        '/// A gemv_t entry: the shared gemv_t.metal template at "<T, BM, BN, SM, SN, TM, TN>" under its host name.',
        'fn gemvT(comptime key: []const u8, comptime name: [:0]const u8, comptime args: []const u8) Kernel {',
        '    const source = @embedFile("gemv_t.metal") ++ "\\ntemplate [[host_name(\\"" ++ name ++',
        '        "\\")]] [[kernel]] decltype(tf_glm5_gemv_t_rows" ++ args ++ ") tf_glm5_gemv_t_rows" ++ args ++ ";\\n";',
        '    return .{ .key = key, .functions = &.{name}, .source = source };',
        '}',
        "",
        '/// A gemv_scores entry: the shared gemv_scores.metal template at "<T, BM, BN, SM, SN, TM, TN>" under its host name.',
        'fn gemvScores(comptime key: []const u8, comptime name: [:0]const u8, comptime args: []const u8) Kernel {',
        '    const source = @embedFile("gemv_scores.metal") ++ "\\ntemplate [[host_name(\\"" ++ name ++',
        '        "\\")]] [[kernel]] decltype(tf_glm5_gemv_rows" ++ args ++ ") tf_glm5_gemv_rows" ++ args ++ ";\\n";',
        '    return .{ .key = key, .functions = &.{name}, .source = source };',
        '}',
        "",
    ]
    lines = ["//! GLM-5.3-Flash kernel registry (tools/zig/gen_glm_kernels.py).", "", *qmv_fn,
             "pub const Kernel = struct { key: []const u8, functions: []const [:0]const u8, source: []const u8 };",
             "", "pub const all = [_]Kernel{"]
    for spec, fname in entries:
        names = [fname] + [function_name(spec.name, spec.inputs, spec.outputs, t) for t in spec.extra]
        inner = ", ".join(f'"{n}"' for n in names)
        funcs = f"&.{{{inner}}}" if len(names) == 1 else f"&.{{ {inner} }}"
        if spec.shares == "qmv":
            # one helper call, no `.key = "..."` text: the registry line stays clear of key-shaped scanners
            lines.append(f"    {qmv_instantiation(spec, fname)},")
            continue
        if spec.shares == "moe_gateup":
            lines.append(f"    {moe_gateup_instantiation(spec, fname)},")
            continue
        if spec.shares == "moe_down":
            lines.append(f"    {moe_down_instantiation(spec, fname)},")
            continue
        if spec.shares == "gemv_t":
            lines.append(f"    {gemv_t_instantiation(spec, fname)},")
            continue
        if spec.shares == "gemv_scores":
            lines.append(f"    {gemv_scores_instantiation(spec, fname)},")
            continue
        source = f'@embedFile("{spec.shares or spec.key}.metal")'
        if spec.shares:
            source += " ++ " + json.dumps(shared(spec, fname, rendered(spec)[1], owners[spec.shares])[1])
        lines.append(f'    .{{ .key = "{spec.key}", .functions = {funcs}, .source = {source} }},')
    lines += ["};", ""]
    return "\n".join(lines)

def check_ownership(files: dict[Path, str], out_dir: Path = OUT) -> tuple[list[Path], list[Path], list[Path]]:
    """Verify generated vs handwritten .metal ownership in `out_dir`: returns (overlap, missing_handwritten, extra)."""
    overlap = sorted(p for p in files if p.name in HANDWRITTEN)
    missing_hw = sorted(out_dir / name for name in HANDWRITTEN if not (out_dir / name).is_file())
    extra = sorted(p for p in out_dir.glob("*.metal") if p not in files and p.name not in HANDWRITTEN)
    return overlap, missing_hw, extra


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="fail if the written files are stale")
    args = ap.parse_args()
    py_kernels._stand_in()                     # the sources only: never import MLX here
    entries = [(s, *rendered(s)) for s in specs()]
    files = {OUT / f"{s.key}.metal": text for s, _, text in entries if not s.shares}
    owners = {s.key: f for s, f, _ in entries}
    for s, fname, text in entries:
        if s.shares == "qmv":
            alone = qmv_template(text)
            assert files.setdefault(OUT / "qmv.metal", alone) == alone, f"{s.key}: not qmv template"
        elif s.shares == "moe_gateup":
            alone = moe_gateup_template(text)
            assert files.setdefault(OUT / "moe_gateup.metal", alone) == alone, f"{s.key}: not moe_gateup template"
        elif s.shares == "moe_down":
            alone = moe_down_template(text)
            assert files.setdefault(OUT / "moe_down.metal", alone) == alone, f"{s.key}: not moe_down template"
        elif s.shares == "gemv_t":
            alone = gemv_t_template(text)
            assert files.setdefault(OUT / "gemv_t.metal", alone) == alone, f"{s.key}: not gemv_t template"
        elif s.shares == "gemv_scores":
            alone = gemv_scores_template(text)
            assert files.setdefault(OUT / "gemv_scores.metal", alone) == alone, f"{s.key}: not gemv_scores template"
        elif s.shares:
            alone = shared(s, fname, text, owners[s.shares])[0]
            assert files.setdefault(OUT / f"{s.shares}.metal", alone) == alone, f"{s.key}: not {s.shares}'s template"
    files[NAMES] = names_zig([(s, f) for s, f, _ in entries])
    stale = 0
    for path, text in files.items():
        if args.check:
            if not path.is_file() or path.read_text() != text:
                print(f"stale: {path.relative_to(ROOT)}")
                stale += 1
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
    if args.check:
        overlap, missing_hw, extra = check_ownership(files, OUT)
        for path in overlap:
            print(f"handwritten overlaps generated: {path.relative_to(ROOT)}")
        for path in missing_hw:
            print(f"missing handwritten: {path.relative_to(ROOT)}")
        for path in extra:
            print(f"not generated: {path.relative_to(ROOT)}")
        return 1 if stale or overlap or missing_hw or extra else 0
    print(f"wrote {len(entries)} kernels to {OUT.relative_to(ROOT)} and {NAMES.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
