//! Five-gate Metal contract suite for 0-ULP GQA=16 multi-row KV-sharing Split-K tree & linear attention kernels.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const contract = @import("contract");
const rig_ = @import("rig.zig");

const c = contract.spec;
const g = contract.gates;
const ar = contract.attention_range;

const nq: usize = 32;
const nkv: usize = 2;
const grp: usize = nq / nkv;
const dh: usize = 128;
const kw: usize = nkv * dh;
const scale: f64 = 1.0 / @sqrt(@as(f64, dh));
const swa_window: usize = 1088;
const swa_ring: usize = 2048;
const stress_n: usize = 160;
const stress_step: f32 = 64.0;
const nan16: u16 = 0x7fc0;

const Kind = enum { tree, linear_r1, linear_r2 };
const Layer = enum { full, sliding };
const Control = enum { none, drop_anc, window_leak, drop_sm_scale, drop_epilogue, bad_lane_exp, bad_lane_exp_mixed };

const Variant = struct {
    name: []const u8,
    kind: Kind,
    layer: Layer,
    ctl: Control = .none,
};

const variants = [_]Variant{
    .{ .name = "muse_glimmer exl3 gqa16 tree full", .kind = .tree, .layer = .full },
    .{ .name = "muse_glimmer exl3 gqa16 tree sliding", .kind = .tree, .layer = .sliding },
    .{ .name = "muse_glimmer exl3 gqa16 linear_r1 full", .kind = .linear_r1, .layer = .full },
    .{ .name = "muse_glimmer exl3 gqa16 linear_r1 sliding", .kind = .linear_r1, .layer = .sliding },
    .{ .name = "muse_glimmer exl3 gqa16 linear_r2 full", .kind = .linear_r2, .layer = .full },
    .{ .name = "muse_glimmer exl3 gqa16 linear_r2 sliding", .kind = .linear_r2, .layer = .sliding },
    .{ .name = "muse_glimmer exl3 gqa16 control: tree drop anc_mask", .kind = .tree, .layer = .full, .ctl = .drop_anc },
    .{ .name = "muse_glimmer exl3 gqa16 control: sliding window leak", .kind = .linear_r1, .layer = .sliding, .ctl = .window_leak },
    .{ .name = "muse_glimmer exl3 gqa16 control: drop sm_scale", .kind = .linear_r2, .layer = .full, .ctl = .drop_sm_scale },
    .{ .name = "muse_glimmer exl3 gqa16 control: drop shared epilogue", .kind = .linear_r2, .layer = .full, .ctl = .drop_epilogue },
    .{ .name = "muse_glimmer exl3 gqa16 control: tree bad block8 lane shuffle", .kind = .tree, .layer = .full, .ctl = .bad_lane_exp },
    .{ .name = "muse_glimmer exl3 gqa16 control: tree bad block8 mixed shuffle", .kind = .tree, .layer = .full, .ctl = .bad_lane_exp_mixed },
    .{ .name = "muse_glimmer exl3 gqa16 control: linear_r1 bad block8 lane shuffle", .kind = .linear_r1, .layer = .full, .ctl = .bad_lane_exp },
    .{ .name = "muse_glimmer exl3 gqa16 control: linear_r2 bad block8 lane shuffle", .kind = .linear_r2, .layer = .full, .ctl = .bad_lane_exp },
    .{ .name = "muse_glimmer exl3 gqa16 control: linear_r2 bad block8 mixed shuffle", .kind = .linear_r2, .layer = .full, .ctl = .bad_lane_exp_mixed },
};

const RowMeta = extern struct { slot: u32, pos: u32 };
const TreeRowMeta = extern struct { slot: u32, rope_pos: u32, cache_pos: u32, anc_mask: u32 };
const AttnArgs = extern struct {
    rows: u32,
    n_heads: u32,
    n_kv: u32,
    head_dim: u32,
    kv_stride_slot: u32,
    ring_mask: u32,
    window: u32,
    splits: u32,
    sm_scale: f32,
};
const TreeAttnArgs = extern struct {
    rows: u32,
    n_heads: u32,
    n_kv: u32,
    head_dim: u32,
    kv_stride_slot: u32,
    ring_mask: u32,
    window: u32,
    splits: u32,
    sm_scale: f32,
    base_pos: u32,
};
const ReduceArgs = extern struct { rows: u32, n_heads: u32, splits: u32 };

// Exact NaN-propagating F32 Split-K reducer shared by candidate and replaced baseline runs.
const reduce_src =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\struct ReduceArgs { uint rows, n_heads, splits; };
    \\kernel void mg_gqa16_contract_reduce(
    \\    device const float* part_o [[buffer(0)]], device const float* part_m [[buffer(1)]],
    \\    device const float* part_l [[buffer(2)]], device float* out [[buffer(3)]],
    \\    constant ReduceArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]]) {
    \\  const uint h = tg.x, r = tg.y;
    \\  if (r >= a.rows || h >= a.n_heads) return;
    \\  const ulong base = (ulong(r) * a.n_heads + h) * a.splits;
    \\  float m_max = -INFINITY;
    \\  bool has_nan = false;
    \\  for (uint sp = 0u; sp < a.splits; ++sp) {
    \\    const float ms = part_m[base + sp], ls = part_l[base + sp];
    \\    if (isnan(ms) || isnan(ls)) has_nan = true;
    \\    else m_max = max(m_max, ms);
    \\  }
    \\  const uint d0 = lane * 4u;
    \\  float4 acc = float4(0.0f);
    \\  float l_tot = 0.0f;
    \\  if (has_nan) { acc = float4(NAN); l_tot = NAN; }
    \\  else {
    \\    for (uint sp = 0u; sp < a.splits; ++sp) {
    \\      const float ms = part_m[base + sp], ls = part_l[base + sp];
    \\      if (ls > 0.0f && ms > -INFINITY) {
    \\        const float w = precise::exp(ms - m_max);
    \\        device const float* po = part_o + (base + sp) * 128u + d0;
    \\        acc += float4(po[0], po[1], po[2], po[3]) * w;
    \\        l_tot += ls * w;
    \\      }
    \\    }
    \\  }
    \\  const float4 res = isnan(l_tot) ? float4(NAN) : ((l_tot > 0.0f) ? (acc / l_tot) : float4(0.0f));
    \\  *reinterpret_cast<device float4*>(out + (ulong(r) * a.n_heads + h) * 128u + d0) = res;
    \\}
;

fn fillRandom(rng: std.Random, out: []u16, r: f32) void {
    for (out) |*v| v.* = c.toBf16((rng.float(f32) * 2.0 - 1.0) * r);
}

fn depthOf(sh: c.Shape) usize {
    return @max(sh.k, dh);
}

fn form(n: usize) ar.Form {
    const blocks: f64 = @floatFromInt((n + 31) / 32);
    const nf: f64 = @floatFromInt(n);
    return .{
        .score = @as(f64, @floatFromInt(dh / 16)) * ar.mma_step,
        .score_round = 1.0,
        .fast_exp = false,
        .exp_ulps = .{ 2.0 + 2.0 * blocks, 0.5 },
        .chunk_exp = true,
        .p_rel = 0.0,
        .num = nf + 16.0,
        .den = nf + 16.0,
        .div = 2.0,
        .nan_max = true,
    };
}

// Dispatched shapes at and above runtime admission (full tree max_pos >= 4096, linear full & sliding ring wrap).
const full_tree_shapes = [_]c.Shape{
    .{ .rows = 1, .n = dh, .k = 4096 },
    .{ .rows = 3, .n = dh, .k = 4128 },
    .{ .rows = 16, .n = dh, .k = 4200 },
};
const slide_tree_shapes = [_]c.Shape{
    .{ .rows = 1, .n = dh, .k = 1100 },
    .{ .rows = 3, .n = dh, .k = 2044 },
    .{ .rows = 15, .n = dh, .k = 2100 },
};
const full_lin_r1_shapes = [_]c.Shape{
    .{ .rows = 1, .n = dh, .k = 1056 },
    .{ .rows = 3, .n = dh, .k = 1280 },
};
const slide_lin_r1_shapes = [_]c.Shape{
    .{ .rows = 1, .n = dh, .k = 1120 },
    .{ .rows = 3, .n = dh, .k = 2100 },
};
const full_lin_r2_shapes = [_]c.Shape{
    .{ .rows = 2, .n = dh, .k = 1056 },
    .{ .rows = 5, .n = dh, .k = 1280 },
    .{ .rows = 16, .n = dh, .k = 1536 },
};
const slide_lin_r2_shapes = [_]c.Shape{
    .{ .rows = 2, .n = dh, .k = 1120 },
    .{ .rows = 5, .n = dh, .k = 2044 },
    .{ .rows = 15, .n = dh, .k = 2100 },
};

fn specOf(v: Variant) c.Spec {
    const served: []const c.Shape = switch (v.kind) {
        .tree => if (v.layer == .full) &full_tree_shapes else &slide_tree_shapes,
        .linear_r1 => if (v.layer == .full) &full_lin_r1_shapes else &slide_lin_r1_shapes,
        .linear_r2 => if (v.layer == .full) &full_lin_r2_shapes else &slide_lin_r2_shapes,
    };
    const rep: []const u8 = switch (v.kind) {
        .tree => "mg_tree_attn_split_gqa4 (exact 0-ULP FP32 split outputs)",
        .linear_r1, .linear_r2 => "mg_attn_decode_split (exact 0-ULP FP32 split outputs)",
    };
    return .{
        .name = v.name,
        .accum = .f32,
        .depth = depthOf,
        .out = .f32,
        .replaces = rep,
        .tiles = .{ .{ .size = if (v.kind == .linear_r1) 1 else 2, .min = 1 }, .{}, .{ .size = 8, .min = 8 } },
        .served = served,
        .sums = .{ .f16 = 10, .bf16 = 10 },
    };
}

fn compilePipe(a: std.mem.Allocator, device: mtl.Device, v: Variant) !mtl.Pipeline {
    const fn_name: []const u8 = switch (v.kind) {
        .tree => "mg_tree_attn_split_gqa16",
        .linear_r1 => "mg_attn_decode_split_gqa16",
        .linear_r2 => "mg_attn_decode_split_gqa16_r2",
    };
    const opts = mtl.CompileOptions.mlx();
    if (v.ctl == .none) {
        const lib = try mtl.Library.fromSource(device, sources.muse_glimmer_attn_gqa16, opts);
        defer lib.deinit();
        return mtl.Pipeline.init(device, lib, fn_name, false);
    }
    const needle: []const u8 = switch (v.ctl) {
        .drop_anc => "if (((meta.anc_mask >> j) & 1u) != 0u)",
        .window_leak => "const uint k_min = (is_sliding && (meta.pos + 1u) > a.window) ? (meta.pos + 1u - a.window) : 0u;",
        .drop_sm_scale => "for (uint i = 0u; i < HPT; ++i) sc[i] = simd_sum(dot(qv[i], kv)) * sm_scale;",
        .drop_epilogue => "for (uint kp = sh_hi8; kp < p_hi; ++kp) {",
        .bad_lane_exp => "const float e = simd_shuffle(my_e, ushort(j * HPT + i));",
        .bad_lane_exp_mixed => "const float e = simd_shuffle(my_e, ushort(idx));",
        .none => unreachable,
    };
    const repl: []const u8 = switch (v.ctl) {
        .drop_anc => "if (true)",
        .window_leak => "const uint k_min = (is_sliding && meta.pos > a.window) ? (meta.pos - a.window) : 0u;",
        .drop_sm_scale => "for (uint i = 0u; i < HPT; ++i) sc[i] = simd_sum(dot(qv[i], kv));",
        .drop_epilogue => "for (uint kp = p_hi; kp < p_hi; ++kp) {",
        .bad_lane_exp => "const float e = simd_shuffle(my_e, 0u);",
        .bad_lane_exp_mixed => "const float e = simd_shuffle(my_e, 0u);",
        .none => unreachable,
    };
    if (std.mem.indexOf(u8, sources.muse_glimmer_attn_gqa16, needle) == null) return error.ControlNotPlanted;
    const mutated = try std.mem.replaceOwned(u8, a, sources.muse_glimmer_attn_gqa16, needle, repl);
    defer a.free(mutated);
    const lib = try mtl.Library.fromSource(device, mutated, opts);
    defer lib.deinit();
    return mtl.Pipeline.init(device, lib, fn_name, false);
}

fn buildTreeMeta(base_pos: u32, rows: usize, out: []TreeRowMeta) void {
    for (0..rows) |r| {
        if (r == 0) {
            out[0] = .{ .slot = 0, .rope_pos = base_pos, .cache_pos = base_pos, .anc_mask = 1 };
        } else {
            const par = (r - 1) / 2;
            const depth = out[par].rope_pos - base_pos + 1;
            out[r] = .{
                .slot = 0,
                .rope_pos = base_pos + depth,
                .cache_pos = base_pos + @as(u32, @intCast(r)),
                .anc_mask = out[par].anc_mask | (@as(u32, 1) << @intCast(r)),
            };
        }
    }
}

pub const Probe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    v: Variant,
    pipe: mtl.Pipeline,
    base_pipe: mtl.Pipeline,
    reduce_pipe: mtl.Pipeline,
    rows: usize = 0,
    base_pos: usize = 0,
    slots: usize = 0,
    splits: u32 = 16,
    fill: g.Fill = .random,
    q: []u16 = &.{},
    k: []u16 = &.{},
    val: []u16 = &.{},
    mrows: []RowMeta = &.{},
    tmeta: []TreeRowMeta = &.{},
    refs: [4]rig_.Ref = undefined,
    part_o: rig_.Ref = undefined,
    part_m: rig_.Ref = undefined,
    part_l: rig_.Ref = undefined,
    out: rig_.Ref = undefined,
    base_out: rig_.Ref = undefined,
    dummy_ao: rig_.Ref = undefined,
    dummy_g: rig_.Ref = undefined,

    fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, v: Variant, base_pipe: mtl.Pipeline, reduce_pipe: mtl.Pipeline) !Probe {
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .v = v, .pipe = try compilePipe(a, device, v), .base_pipe = base_pipe, .reduce_pipe = reduce_pipe };
    }

    fn free(p: *Probe) void {
        p.a.free(p.q);
        p.a.free(p.k);
        p.a.free(p.val);
        p.a.free(p.mrows);
        p.a.free(p.tmeta);
        p.q = &.{};
        p.k = &.{};
        p.val = &.{};
        p.mrows = &.{};
        p.tmeta = &.{};
    }

    pub fn deinit(p: *Probe) void {
        p.free();
        p.rig.deinit();
        p.pipe.deinit();
    }

    pub fn count(p: *const Probe) usize {
        return p.rows * nq * dh;
    }

    fn slot(p: *const Probe, pos: usize) usize {
        return if (p.v.layer == .sliding) (pos & (swa_ring - 1)) else pos;
    }

    fn stressStart(p: *const Probe) usize {
        return if (p.v.layer == .sliding) p.base_pos - stress_n else 0;
    }

    fn fillStress(p: *Probe, rng: std.Random) !void {
        // 160 active keys with canceling +/- magnitudes that overflow fp16 and lose bf16 precision.
        @memset(p.q, c.toBf16(2.5));
        @memset(p.k, c.toBf16(-2.5));
        @memset(p.val, c.toBf16(0.0));
        const half_n = stress_n / 2;
        const base = try p.a.alloc(f32, half_n * kw);
        defer p.a.free(base);
        for (base) |*x| x.* = stress_step * @as(f32, @floatFromInt(128 + rng.uintLessThan(u32, 128)));
        const s0 = p.stressStart();
        for (0..stress_n) |j| {
            const s = p.slot(s0 + j);
            @memset(p.k[s * kw ..][0..kw], c.toBf16(2.5));
            const dst = p.val[s * kw ..][0..kw];
            if (j < half_n) {
                for (dst, base[j * kw ..][0..kw]) |*d, v| d.* = c.toBf16(v);
            } else {
                const src = base[((j - half_n + 13) % half_n) * kw ..][0..kw];
                for (dst, src) |*d, v| d.* = c.toBf16(-v);
            }
        }
        const s_hi = p.slot(s0);
        for (p.val[s_hi * kw ..][0..kw]) |*d| d.* = c.toBf16(c.fromBf16(d.*) + stress_step);
    }

    pub fn prepare(p: *Probe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 16 or shape.k < 4 or shape.n != dh) return false;
        if (fill == .stress and shape.k < stress_n + shape.rows) return false;
        p.rig.reset();
        p.free();
        p.rows = shape.rows;
        p.base_pos = if (shape.k > shape.rows) (shape.k - shape.rows) else 1;
        p.slots = if (p.v.layer == .sliding) swa_ring else (p.base_pos + shape.rows);
        p.splits = if (p.v.layer == .full) 16 else 4;
        p.fill = fill;

        p.q = try p.a.alloc(u16, p.rows * nq * dh);
        p.k = try p.a.alloc(u16, p.slots * kw);
        p.val = try p.a.alloc(u16, p.slots * kw);
        p.mrows = try p.a.alloc(RowMeta, p.rows);
        p.tmeta = try p.a.alloc(TreeRowMeta, p.rows);

        if (p.v.kind == .tree) {
            buildTreeMeta(@intCast(p.base_pos), p.rows, p.tmeta);
        } else {
            for (0..p.rows) |r| p.mrows[r] = .{ .slot = 0, .pos = @intCast(p.base_pos + r) };
        }
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        if (fill == .stress) {
            try p.fillStress(rng);
        } else {
            fillRandom(rng, p.q, 0.5);
            fillRandom(rng, p.k, 0.5);
            fillRandom(rng, p.val, 0.7);
            if (fill == .nonfinite) {
                p.q[0] = nan16;
                p.q[dh] = 0x7f80;
                const pos0 = p.slot(if (p.v.layer == .sliding) (p.base_pos - 4) else 0);
                p.k[pos0 * kw + 1] = nan16;
                p.val[pos0 * kw + 2] = 0x7f80;
                p.val[pos0 * kw + 3] = 0xff80;
            }
        }
        p.refs[0] = try p.rig.input(std.mem.sliceAsBytes(p.q));
        p.refs[1] = try p.rig.input(std.mem.sliceAsBytes(p.k));
        p.refs[2] = try p.rig.input(std.mem.sliceAsBytes(p.val));
        p.refs[3] = try p.rig.input(if (p.v.kind == .tree) std.mem.sliceAsBytes(p.tmeta) else std.mem.sliceAsBytes(p.mrows));
        const pslots = p.rows * nq * p.splits;
        p.part_o = try p.rig.scratch(pslots * dh * 4);
        p.part_m = try p.rig.scratch(pslots * 4);
        p.part_l = try p.rig.scratch(pslots * 4);
        p.out = try p.rig.output(p.count() * 4);
        p.base_out = try p.rig.scratch(p.count() * 4);
        p.dummy_ao = try p.rig.scratch(p.count() * 2);
        p.dummy_g = try p.rig.scratch(p.count() * 2);
        return true;
    }

    fn encodeReduce(p: *Probe, enc: mtl.ComputeEncoder, dst: rig_.Ref) void {
        const ra = ReduceArgs{ .rows = @intCast(p.rows), .n_heads = nq, .splits = p.splits };
        enc.setPipeline(p.reduce_pipe);
        enc.setBuffer(p.part_o.buf, p.part_o.off, 0);
        enc.setBuffer(p.part_m.buf, p.part_m.off, 1);
        enc.setBuffer(p.part_l.buf, p.part_l.off, 2);
        enc.setBuffer(dst.buf, dst.off, 3);
        enc.setValue(ra, 4);
        enc.dispatchGroups(mtl.Size.of(nq, p.rows, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn run(p: *Probe) !void {
        const pass = p.rig.begin();
        const enc = pass.e;
        enc.setPipeline(p.pipe);
        for (p.refs, 0..) |r, i| enc.setBuffer(r.buf, r.off, i);
        enc.setBuffer(p.part_o.buf, p.part_o.off, 4);
        enc.setBuffer(p.part_m.buf, p.part_m.off, 5);
        enc.setBuffer(p.part_l.buf, p.part_l.off, 6);
        const rmask: u32 = if (p.v.layer == .sliding) (swa_ring - 1) else 0;
        const win: u32 = if (p.v.layer == .sliding) swa_window else 0;
        if (p.v.kind == .tree) {
            const ta = TreeAttnArgs{ .rows = @intCast(p.rows), .n_heads = nq, .n_kv = nkv, .head_dim = dh, .kv_stride_slot = @intCast(p.slots), .ring_mask = rmask, .window = win, .splits = p.splits, .sm_scale = @floatCast(scale), .base_pos = @intCast(p.base_pos) };
            enc.setValue(ta, 7);
            enc.dispatchGroups(mtl.Size.of(nkv, (p.rows + 1) / 2, p.splits), mtl.Size.of(256, 1, 1));
        } else {
            const aa = AttnArgs{ .rows = @intCast(p.rows), .n_heads = nq, .n_kv = nkv, .head_dim = dh, .kv_stride_slot = @intCast(p.slots), .ring_mask = rmask, .window = win, .splits = p.splits, .sm_scale = @floatCast(scale) };
            enc.setValue(aa, 7);
            const tg_y: usize = if (p.v.kind == .linear_r2) (p.rows + 1) / 2 else p.rows;
            const threads: usize = if (p.v.kind == .linear_r2) 256 else 128;
            enc.dispatchGroups(mtl.Size.of(nkv, tg_y, p.splits), mtl.Size.of(threads, 1, 1));
        }
        p.encodeReduce(enc, p.out);
        try p.rig.finish(pass);
    }

    pub fn replaced(p: *Probe) ![]const u8 {
        const pass = p.rig.begin();
        const enc = pass.e;
        const rmask: u32 = if (p.v.layer == .sliding) (swa_ring - 1) else 0;
        const win: u32 = if (p.v.layer == .sliding) swa_window else 0;
        enc.setPipeline(p.base_pipe);
        if (p.v.kind == .tree) {
            for (p.refs, 0..) |r, i| enc.setBuffer(r.buf, r.off, i);
            enc.setBuffer(p.part_o.buf, p.part_o.off, 4);
            enc.setBuffer(p.part_m.buf, p.part_m.off, 5);
            enc.setBuffer(p.part_l.buf, p.part_l.off, 6);
            const ta = TreeAttnArgs{ .rows = @intCast(p.rows), .n_heads = nq, .n_kv = nkv, .head_dim = dh, .kv_stride_slot = @intCast(p.slots), .ring_mask = rmask, .window = win, .splits = p.splits, .sm_scale = @floatCast(scale), .base_pos = @intCast(p.base_pos) };
            enc.setValue(ta, 7);
            enc.dispatchGroups(mtl.Size.of(nq / 4, p.rows, (p.splits + 3) / 4), mtl.Size.of(128, 1, 1));
        } else {
            for (p.refs, 0..) |r, i| enc.setBuffer(r.buf, r.off, i);
            enc.setBuffer(p.dummy_ao.buf, p.dummy_ao.off, 4);
            enc.setBuffer(p.part_o.buf, p.part_o.off, 5);
            enc.setBuffer(p.part_m.buf, p.part_m.off, 6);
            enc.setBuffer(p.part_l.buf, p.part_l.off, 7);
            enc.setBuffer(p.dummy_g.buf, p.dummy_g.off, 8);
            const aa = AttnArgs{ .rows = @intCast(p.rows), .n_heads = nq, .n_kv = nkv, .head_dim = dh, .kv_stride_slot = @intCast(p.slots), .ring_mask = rmask, .window = win, .splits = p.splits, .sm_scale = @floatCast(scale) };
            enc.setValue(aa, 9);
            enc.dispatchGroups(mtl.Size.of(nq / 4, p.rows, p.splits), mtl.Size.of(128, 1, 1));
        }
        p.encodeReduce(enc, p.base_out);
        try p.rig.finish(pass);
        return p.rig.bytes(p.base_out, p.count() * 4);
    }

    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        const max_keys = if (p.v.layer == .sliding) swa_window else (p.base_pos + p.rows);
        const ks = try p.a.alloc(f64, max_keys * dh);
        defer p.a.free(ks);
        const vs = try p.a.alloc(f64, max_keys * dh);
        defer p.a.free(vs);
        const w = try p.a.alloc(f64, max_keys);
        defer p.a.free(w);
        const tau = try p.a.alloc(f64, max_keys);
        defer p.a.free(tau);
        const qv = try p.a.alloc(f64, dh);
        defer p.a.free(qv);
        const pt = try p.a.alloc(f64, dh);
        defer p.a.free(pt);
        const hf = try p.a.alloc(f64, dh);
        defer p.a.free(hf);

        for (0..p.rows) |r| {
            const q_pos: usize = if (p.v.kind == .tree) p.tmeta[r].rope_pos else p.mrows[r].pos;
            const k_min: usize = if (p.v.layer == .sliding and (q_pos + 1) > swa_window) (q_pos + 1 - swa_window) else 0;
            for (0..nkv) |kv| {
                var n: usize = 0;
                const pre_end = if (p.v.kind == .tree) p.base_pos else (q_pos + 1);
                if (pre_end > k_min) {
                    for (k_min..pre_end) |kp| {
                        const s = p.slot(kp);
                        for (0..dh) |e| {
                            ks[n * dh + e] = c.fromBf16(p.k[s * kw + kv * dh + e]);
                            vs[n * dh + e] = c.fromBf16(p.val[s * kw + kv * dh + e]);
                        }
                        n += 1;
                    }
                }
                if (p.v.kind == .tree) {
                    for (0..p.rows) |j| {
                        if (((p.tmeta[r].anc_mask >> @intCast(j)) & 1) == 0) continue;
                        if (p.tmeta[j].rope_pos < k_min) continue;
                        const s = p.slot(p.tmeta[j].cache_pos);
                        for (0..dh) |e| {
                            ks[n * dh + e] = c.fromBf16(p.k[s * kw + kv * dh + e]);
                            vs[n * dh + e] = c.fromBf16(p.val[s * kw + kv * dh + e]);
                        }
                        n += 1;
                    }
                }
                for (kv * grp..(kv + 1) * grp) |hq| {
                    const o = (r * nq + hq) * dh;
                    for (qv, 0..) |*x, e| x.* = c.fromBf16(p.q[o + e]);
                    ar.head(qv, ks[0 .. n * dh], vs[0 .. n * dh], n, dh, scale, form(n), w, tau, pt, hf);
                    for (0..dh) |e| {
                        want[o + e] = pt[e];
                        mag[o + e] = hf[e];
                    }
                }
            }
        }
    }

    pub fn bounds(p: *Probe, want: []const f64, _: []const f64, allow: []f64) !void {
        const sp = specOf(p.v);
        for (allow, want) |*l, w| l.* = @max(@abs(w) * 1e-3, c.boundExact(sp, w)) + 0.05;
    }

    pub fn simulate(p: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        var terms: [stress_n]f64 = undefined;
        const s0 = p.stressStart();
        for (0..p.rows) |r| {
            for (0..nq) |hq| for (0..dh) |e| {
                const col = (hq / grp) * dh + e;
                for (&terms, 0..) |*x, j| x.* = c.fromBf16(p.val[p.slot(s0 + j) * kw + col]);
                out[(r * nq + hq) * dh + e] = contract.rows.sumIn(acc, order, &terms) / @as(f64, stress_n);
            };
        }
    }

    pub fn kernel(p: *Probe) g.Kernel {
        return .{ .spec = specOf(p.v), .ctx = p, .vt = &vt, .control = if (p.v.ctl == .none) null else .shapes };
    }

    const vt = g.hooks(Probe);
};

pub const Suite = struct {
    a: std.mem.Allocator,
    reduce_pipe: ?mtl.Pipeline = null,
    tree_base_pipe: ?mtl.Pipeline = null,
    lin_base_pipe: ?mtl.Pipeline = null,
    probes: std.ArrayList(*Probe) = .empty,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        var any = false;
        for (variants) |v| {
            if (only) |needle| if (std.mem.indexOf(u8, v.name, needle) == null) continue;
            any = true;
            break;
        }
        if (!any) return s;
        const opts = mtl.CompileOptions.mlx();
        const rlib = try mtl.Library.fromSource(device, reduce_src, opts);
        defer rlib.deinit();
        s.reduce_pipe = try mtl.Pipeline.init(device, rlib, "mg_gqa16_contract_reduce", false);
        const tlib = try mtl.Library.fromSource(device, sources.muse_glimmer_tree, opts);
        defer tlib.deinit();
        s.tree_base_pipe = try mtl.Pipeline.init(device, tlib, "mg_tree_attn_split_gqa4", false);
        const alib = try mtl.Library.fromSource(device, sources.muse_glimmer_attn, opts);
        defer alib.deinit();
        s.lin_base_pipe = try mtl.Pipeline.init(device, alib, "mg_attn_decode_split", false);

        for (variants) |v| {
            if (only) |needle| if (std.mem.indexOf(u8, v.name, needle) == null) continue;
            const bp = if (v.kind == .tree) s.tree_base_pipe.? else s.lin_base_pipe.?;
            const p = try a.create(Probe);
            errdefer a.destroy(p);
            p.* = try Probe.init(a, device, queue, v, bp, s.reduce_pipe.?);
            errdefer p.deinit();
            try contract.register(a, &s.probes, kernels, p, p.kernel());
        }
        return s;
    }

    pub fn destroy(s: *Suite) void {
        for (s.probes.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.probes.deinit(s.a);
        if (s.lin_base_pipe) |p| p.deinit();
        if (s.tree_base_pipe) |p| p.deinit();
        if (s.reduce_pipe) |p| p.deinit();
        s.a.destroy(s);
    }
};
