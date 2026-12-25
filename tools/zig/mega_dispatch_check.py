"""Check that each CUDA engine launches the stops of its mega_dispatch round in the round's order, and print where."""
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
import re
import sys

from arch_desc_report import literal

ROOT = Path(__file__).resolve().parents[2]
PROGRAMS = "zig/src/cuda/mega_dispatch/programs.zig"
MUSE, NEMO, QWEN, FLASH, DEEP = (f"zig/src/families/{d}/" for d in ("muse_glimmer", "nemochonk/cuda", "qwen4", "flashnext", "deepseek_v41"))


@dataclass(frozen=True)
class Walk:
    """The calls some functions of an engine make, read in order: the stops each one runs, then its text."""
    family: str
    path: str
    functions: tuple
    blocks: tuple
    tail: tuple
    calls: tuple


def walk(family, where, blocks, tail, calls):
    path, functions = where.split(":")
    rows = tuple((tuple(line.split()[0].split("+")), line.split(None, 1)[1]) for line in calls.strip().splitlines())
    return Walk(family, path, tuple(functions.split()), tuple(blocks.split()), tuple(tail.split()), rows)


def part(family, name, where, calls):
    """A walk through one block's own stops, without the reads and writes around it."""
    return walk(family, where, name, "-", calls)


WALKS = (
    walk("muse_glimmer", MUSE + "cuda_q4_forward.zig:run emitLogitsTiled", "attention dense", "head greedy", """
        embed        q4_ops.launchEmbed(
        read         e.ops.launchCenteredRmsNorm(
        qkv          q4_ops.launchQkvgEx(
        positions    q4_ops.launchRopeKvWriteFast(
        attend       e.launchAttention(
        project_out  q4_ops.launchGemmRawSplitk(e.s, e.sc.attn_out
        write+read   q4_ops.launchPostNormResidualFusedEx(
        gate_up+act  q4_ops.launchGateUpSwiglu(
        down         q4_ops.launchGemmRawSplitk(e.s, e.sc.mlp_act
        write+read   q4_ops.launchPostNormResidualFusedEx(
        head         q4_ops.launchGemm(
        greedy       e.ops.launchArgmaxF32("""),
    walk("muse_glimmer", MUSE + "cuda_nvfp4_forward.zig:run", "attention dense", "head greedy", """
        embed        e.ops.launchEmbed(
        read         e.ops.launchCenteredRmsNorm(
        qkv          projMany(e, ops, &qkvg
        positions    e.ops.launchRopeKvWrite(
        attend       e.launchAttention(
        project_out  proj(e, ops, ly.o_proj
        write+read   e.ops.launchPostNormResidual(
        gate_up      projMany(e, ops, &gu
        act          e.ops.launchSwiglu(
        down         proj(e, ops, ly.mlp_down_proj
        write+read   e.ops.launchPostNormResidual(
        head         ops.linear().decodeF32(
        greedy       e.ops.launchArgmaxF32("""),
    walk("muse_glimmer", MUSE + "cuda_exl3_forward.zig:run", "attention dense", "head greedy", """
        embed        e.ops.launchEmbed(
        read         e.ops.launchCenteredRmsNorm(
        qkv          project(e, de, rows_u32, e.sc.normed, ly.q_proj
        qkv          project(e, de, rows_u32, e.sc.normed, ly.gate_proj
        positions    e.ops.launchRopeKvWrite(
        attend       e.launchAttention(
        project_out  project(e, de, rows_u32, e.sc.attn_out
        write+read   e.ops.launchPostNormResidual(
        gate_up      project(e, de, rows_u32, e.sc.normed, ly.mlp_gate_proj
        gate_up      project(e, de, rows_u32, e.sc.normed, ly.mlp_up_proj
        act          e.ops.launchSwiglu(
        down         project(e, de, rows_u32, e.sc.mlp_act
        write+read   e.ops.launchPostNormResidual(
        head         project(e, de, emit_u32, head_in
        greedy       e.ops.launchArgmaxF32("""),
    walk("nemochonk", NEMO + "forward.zig:encodeTarget", "delta dense", "head greedy", """
        embed                  k.embedWide(
        read                   k.wideReadNormFast(
        qkv+delta+project_out  layer.runGdp(
        write+read             k.wideWriteReadFast(s, sc.ref("streams"), sc.ref("m_out"), null, fn_w
        gate_up+act+down       layer.runDenseFfn(
        write+read             k.wideWriteReadFast(s, sc.ref("streams"), last_upd, last_extra, m.head.norm
        head+greedy            k.lmheadArgmaxR1("""),
    part("nemochonk", "delta", NEMO + "layer.zig:runGdp", """
        qkv          k.denseMat(s, sc.ref("x_mixer"), g.qkvg_fused
        delta        k.gdpDec(
        project_out  k.denseMat(s, sc.ref("gdp_y"), g.wo"""),
    part("nemochonk", "attention", NEMO + "layer.zig:runDsa", """
        qkv          k.denseMat(s, sc.ref("x_mixer"), d.qkv_fused
        positions    k.dsaKvIxWrite(
        attend       k.dsaMqaAttend(
        attend       k.dsaMqaMerge(
        project_out  k.denseMat(s, sc.ref("dsa_y"), d.wo"""),
    part("nemochonk", "indexed", NEMO + "layer.zig:runDsa", """
        qkv          k.denseMat(s, sc.ref("x_mixer"), d.qkv_fused
        positions    k.dsaKvIxWrite(
        index        k.layerNorm(
        index        k.denseMat(s, sc.ref("ix_qn"), ix.wq_b
        index        seq_ops.Ops.dsaIxSelect(
        attend       k.dsaMqaAttend(
        attend       k.dsaMqaMerge(
        project_out  k.denseMat(s, sc.ref("dsa_y"), d.wo"""),
    part("nemochonk", "dense", NEMO + "layer.zig:runDenseFfn", """
        gate_up+act  k.denseMat(s, sc.ref("x_ffn"), df.w1
        down         k.denseMat(s, sc.ref("dense_act"), df.w2"""),
    part("nemochonk", "experts", NEMO + "layer.zig:runMoeRouted runMoeShared", """
        router       k.gateDown(
        route        k.routeTopk(
        experts      k.xpW1R1(
        experts      k.xpW2R1(
        mix          k.xpCombineNormR1(
        project_out  k.denseMat(s, sc.ref("lat_norm"), m.up_proj
        gate_up+act  k.denseMat(s, sc.ref("x_ffn"), m.shared_w1
        down         k.denseMat(s, sc.ref("sh_act"), m.shared_w2"""),
    walk("qwen4_moe", FLASH + "forward_graph.zig:forward", "memory delta dense", "head", """
        embed                  o.embed(
        memory                 o.ple(
        read                   hyper(o, g, i, .attention
        qkv+delta+project_out  o.delta(
        write                  o.writeback(h, branch
        read                   hyper(o, g, i, .mlp
        gate_up+act+down       dense(o, g, i, mlp.mixed)
        write                  o.writeback(h, y
        read                   hyper(o, g, 0, .readout
        head                   o.head("""),
    part("qwen4_moe", "delta", QWEN + "gpu_ops.zig:deltaAt", """
        qkv          o.pack(x, &.{ w.qkv
        delta        o.gpu.delta(w, state
        project_out  o.project(w.out, out)"""),
    part("qwen4_moe", "indexed", QWEN + "gpu_ops.zig:indexedAt", """
        qkv                     o.pack(x, &.{ w.q,
        positions+index+attend  o.gpu.indexed(o.scratch, w, state
        project_out             o.project(w.out, out)"""),
    part("qwen4_moe", "dense", FLASH + "forward_graph.zig:dense", """
        gate_up  o.denseProject(layer, .gate
        gate_up  o.denseProject(layer, .value
        act      o.swiglu(
        down     o.denseProject(layer, .output"""),
    part("qwen4_moe", "experts", QWEN + "gpu_routed.zig:routed routedDense", """
        router             o.project(l.router
        router             o.project(l.shared_router
        gate_up            o.projectTwo(dense.gate, dense.up
        act                o.swiglu(
        down               o.project(dense.down
        route+experts+mix  o.gpu.expertsForward("""),
    walk("deepseek_v41", DEEP + "block.zig:windowWith", "memory attention experts", "head", """
        embed                                   e.glue("embed"
        memory                                  moe.engram(
        read                                    moe.mhc(e, L, "hc_attn", if (i == 0) entry else .site2)
        qkv+positions+attend+project_out        e.attention(L)
        write+read                              moe.mhc(e, L, "hc_ffn", .boundary)
        route+experts+gate_up+act+down+mix      moe.moe(
        write+read+head                         moe.finish("""),
    part("deepseek_v41", "attention", DEEP + "block_attn.zig:attention", """
        qkv          e.fused("x"
        positions    e.swaStore(L, kv, kvn)
        positions    e.fusedNorm("q"
        positions    e.rope(q,
        attend       e.ext("tf_dsv41_attn_cuda_v1.attn"
        project_out  e.fused("o"
        project_out  e.fused("wo_b\""""),
    part("deepseek_v41", "indexed", DEEP + "block_attn.zig:attention", """
        qkv          e.fused("x"
        index        e.triton("_index_k"
        index        e.index(L
        positions    e.fusedNorm("q"
        positions    e.rope(q,
        positions    e.swaStore(L, kv, kvn)
        attend       e.ext("tf_dsv41_attn_cuda_v1.attn"
        project_out  e.fused("o"
        project_out  e.fused("wo_b\""""),
    part("deepseek_v41", "experts", DEEP + "release_moe.zig:body", """
        route    e.ext("tf_dsv41_router_gemv_v2.route"
        route    e.ext(rd.ext ++ ".group"
        experts  e.ext(rd.ext ++ ".gateup"
        experts  e.ext(rd.ext ++ ".down"
        gate_up  rd.project(e, w1
        gate_up  rd.project(e, w3
        act      e.ext(rd.ext ++ ".swiglu"
        down     rd.project(e, w2
        mix      e.ext(rd.ext ++ ".combine\""""),
)


def programs(text):
    """Each family's stops by part, from the Zig literals; a stop is written out or named by a constant."""
    text = re.sub(r"&\(\w+ \+\+ \[_\]Op(\{[^}]*\})\)", r"&.\1", text)
    named = {n: literal(body)["role"] for n, body in re.findall(r"^const (\w+): Stop = (\.\{.*?\});$", text, re.M | re.S)}
    out = {}
    for name, body in re.findall(r"^pub const (\w+): Program = (\.\{.*?^\});$", text, re.M | re.S):
        out[name] = {k: [s["role"] if isinstance(s, dict) else named[s] for s in v] for k, v in literal(body).items()
                     if k in ("open", "memory", "attention", "indexed", "delta", "dense", "experts", "close")}
    return out


def wanted(program, w):
    """The stops a walk must meet: one part's own, or a round over its blocks and tail."""
    if w.tail == ("-",):
        return program[w.blocks[0]]
    out = list(program["open"])
    for b in w.blocks:
        out += program[b] if b == "memory" else ["read", *program[b], "write"]
    return out + ["read", *(r for r in program["close"] if r in w.tail)]


def function(text, name):
    """A function's lines without comments. zig fmt closes it on the first brace at its own indent."""
    m = re.search(rf"^( *)(?:pub )?fn {name}\(.*?^\1\}}$", text, re.M | re.S)
    return "" if m is None else "\n".join(line if line.split("//")[0].count('"') % 2 else line.split("//")[0] for line in m[0].splitlines())


def problems(root, program=None, sources=None):
    """What differs between the rounds and the engines; empty when every call is found where its round has it."""
    program = program or programs((root / PROGRAMS).read_text())
    out, seen = [], {(w.family, b) for w in WALKS for b in w.blocks}
    out += [f"{f}: no walk covers its {b} blocks" for f, p in program.items() for b in p if b not in ("open", "close") and (f, b) not in seen]
    for w in WALKS:
        where = f"{w.path}: {' and '.join(w.functions)}"
        roles = [r for r, _ in groupby(r for stops, _ in w.calls for r in stops)]
        if roles != wanted(program[w.family], w):
            out.append(f"{where}: {' '.join(w.blocks)} is {' '.join(wanted(program[w.family], w))} in the round, {' '.join(roles)} here")
        text = (sources or {}).get(w.path) or (root / w.path).read_text()
        bodies = [function(text, f) for f in w.functions]
        out += [f"{w.path}: no function {f}" for f, b in zip(w.functions, bodies) if not b]
        body, at = "\n".join(bodies), 0
        for stops, call in w.calls:
            found = body.find(call, at)
            if found < 0:
                out.append(f"{where}: {'+'.join(stops)} expects `{call}` next, and it is {'earlier' if call in body else 'gone'}")
                break
            at = found + len(call)
    return out


def main():
    found = problems(ROOT)
    for w in WALKS:
        print(f"{w.family} {' '.join(w.blocks)} ({w.path}, {' '.join(w.functions)})")
        for stops, call in w.calls:
            print(f"    {'+'.join(stops):36}{call}")
    print("\n".join(found) or f"{len(WALKS)} walks agree with the rounds")
    return bool(found)


if __name__ == "__main__":
    sys.exit(main())
