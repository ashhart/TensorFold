//! Five-gate Metal 4 contract suite for opt-in Muse Glimmer 1.5 NAX GQA=16 tree/linear Split-K attention.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const support = @import("metal_support.zig");

const c = contract.spec;
const g = contract.gates;
const ar = contract.attention_range;

const nq: usize = 32;
const nkv: usize = 2;
const grp: usize = nq / nkv;
const dh: usize = 128;
const kw: usize = nkv * dh;
const scale: f64 = 1.0 / @sqrt(@as(f64, dh));
const swa_window: usize = 1024;
const swa_ring: usize = 2048;
const stress_n: usize = 160;
const stress_step: f32 = 64.0;
const nan16: u16 = 0x7fc0;

const Mode = enum { tree, linear };
const Layer = enum { full, sliding };
const Control = enum { none, drop_anc, window_leak, drop_sm_scale, drop_p_mid_lo };

const Variant = struct {
    name: []const u8,
    mode: Mode,
    layer: Layer,
    ctl: Control = .none,
};

const variants = [_]Variant{
    .{ .name = "muse_glimmer exl3 tree_nax tree full", .mode = .tree, .layer = .full },
    .{ .name = "muse_glimmer exl3 tree_nax tree sliding", .mode = .tree, .layer = .sliding },
    .{ .name = "muse_glimmer exl3 tree_nax linear full", .mode = .linear, .layer = .full },
    .{ .name = "muse_glimmer exl3 tree_nax linear sliding", .mode = .linear, .layer = .sliding },
    .{ .name = "muse_glimmer exl3 tree_nax control: tree drop anc_mask", .mode = .tree, .layer = .full, .ctl = .drop_anc },
    .{ .name = "muse_glimmer exl3 tree_nax control: sliding window leak", .mode = .linear, .layer = .sliding, .ctl = .window_leak },
    .{ .name = "muse_glimmer exl3 tree_nax control: drop sm_scale", .mode = .linear, .layer = .full, .ctl = .drop_sm_scale },
    .{ .name = "muse_glimmer exl3 tree_nax control: drop p_mid_lo", .mode = .tree, .layer = .full, .ctl = .drop_p_mid_lo },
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

// Exact NaN-propagating F32 Split-K reducer used solely by this contract harness to inspect raw split outputs.
const reduce_src =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\struct ReduceArgs { uint rows, n_heads, splits; };
    \\kernel void mg_tan_contract_reduce(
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

fn depthOf(_: c.Shape) usize {
    return dh / 16 * ar.mma_step;
}

fn form(n: usize) ar.Form {
    const blocks: f64 = @floatFromInt(n / 32 + 4);
    return .{
        .score = @as(f64, @floatFromInt(dh / 16)) * ar.mma_step,
        .score_round = 1,
        .fast_exp = false,
        .exp_ulps = .{ 6 + 2 * blocks, 0.5 },
        .chunk_exp = true,
        .p_rel = 0x1p-12,
        .num = (32 / 16 * ar.mma_step + 2) * blocks + 16,
        .den = 3 * blocks + 16,
        .div = 2,
        .nan_max = true,
    };
}

fn specOf(v: Variant) c.Spec {
    // Served shapes match the production runtime admission envelope (tree >= 1024 with 16/32 splits; linear all k_len).
    const tree_full = &[_]c.Shape{ .{ .rows = 5, .n = dh, .k = 1024 }, .{ .rows = 16, .n = dh, .k = 4128 } };
    const tree_slide = &[_]c.Shape{ .{ .rows = 5, .n = dh, .k = 1024 }, .{ .rows = 16, .n = dh, .k = 2040 } };
    const lin_full = &[_]c.Shape{ .{ .rows = 1, .n = dh, .k = 33 }, .{ .rows = 3, .n = dh, .k = 1025 }, .{ .rows = 16, .n = dh, .k = 4128 } };
    const lin_slide = &[_]c.Shape{ .{ .rows = 1, .n = dh, .k = 33 }, .{ .rows = 3, .n = dh, .k = 1025 }, .{ .rows = 16, .n = dh, .k = 2040 } };
    return .{
        .name = v.name,
        .accum = .f32,
        .depth = depthOf,
        .out = .f32,
        .tiles = .{ .{ .size = 2, .min = 1 }, .{}, .{ .size = 32, .min = if (v.mode == .tree) 1024 else 1 } },
        .served = switch (v.mode) {
            .tree => if (v.layer == .full) tree_full else tree_slide,
            .linear => if (v.layer == .full) lin_full else lin_slide,
        },
        .sums = .{ .exact = true },
    };
}

fn compilePipe(a: std.mem.Allocator, device: mtl.Device, v: Variant) !mtl.Pipeline {
    const fn_name: []const u8 = if (v.mode == .tree) "mg_tree_attn_nax_split" else "mg_attn_nax_split";
    const src = sources.muse_glimmer_tree_attn_nax;
    const opts = mtl.CompileOptions.mlx();
    if (v.ctl == .none) {
        const lib = try mtl.Library.fromSource(device, src, opts);
        defer lib.deinit();
        return mtl.Pipeline.init(device, lib, fn_name, false);
    }
    const needle: []const u8 = switch (v.ctl) {
        .drop_anc => "uint valid_suf = tm[r].anc_mask;",
        .window_leak => "const uint k_min_r = (is_sliding && (q_pos + 1u) > window) ? (q_pos + 1u - window) : 0u;",
        .drop_sm_scale => "const float pv = precise::exp(S[i] * sm_scale - ((i & 4u) ? nm1 : nm0));",
        .drop_p_mid_lo => "opO.run(Pin_mid, tV, O);\n  opO.run(Pin_lo, tV, O);",
        .none => unreachable,
    };
    const repl: []const u8 = switch (v.ctl) {
        .drop_anc => "uint valid_suf = (1u << rows) - 1u;",
        .window_leak => "const uint k_min_r = (is_sliding && q_pos > window) ? (q_pos - window) : 0u;",
        .drop_sm_scale => "const float pv = precise::exp(S[i] - ((i & 4u) ? nm1 : nm0));",
        .drop_p_mid_lo => "",
        .none => unreachable,
    };
    if (std.mem.indexOf(u8, src, needle) == null) return error.ControlNotPlanted;
    const mutated = try std.mem.replaceOwned(u8, a, src, needle, repl);
    defer a.free(mutated);
    const lib = try mtl.Library.fromSource(device, mutated, opts);
    defer lib.deinit();
    return mtl.Pipeline.init(device, lib, fn_name, false);
}

fn buildTreeMeta(base_pos: u32, rows: usize, out: []TreeRowMeta) void {
    // Non-trivial branching tree: row 0 root, rows 1..rows-1 branch off parent = (r-1)/2.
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
    lo: []f64 = &.{},
    hi: []f64 = &.{},
    refs: [4]rig_.Ref = undefined,
    part_o: rig_.Ref = undefined,
    part_m: rig_.Ref = undefined,
    part_l: rig_.Ref = undefined,
    out: rig_.Ref = undefined,

    fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, v: Variant, reduce_pipe: mtl.Pipeline) !Probe {
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .v = v, .pipe = try compilePipe(a, device, v), .reduce_pipe = reduce_pipe };
    }

    fn free(p: *Probe) void {
        p.a.free(p.q);
        p.a.free(p.k);
        p.a.free(p.val);
        p.a.free(p.mrows);
        p.a.free(p.tmeta);
        p.a.free(p.lo);
        p.a.free(p.hi);
        p.q = &.{};
        p.k = &.{};
        p.val = &.{};
        p.mrows = &.{};
        p.tmeta = &.{};
        p.lo = &.{};
        p.hi = &.{};
    }

    fn deinit(p: *Probe) void {
        p.free();
        p.pipe.deinit();
        p.rig.deinit();
    }

    fn slot(p: *const Probe, pos: usize) usize {
        return if (p.v.layer == .sliding) pos & (swa_ring - 1) else pos;
    }

    fn firstKey(p: *const Probe, pos: usize) usize {
        return if (p.v.layer == .sliding) (pos + 1) -| swa_window else 0;
    }

    pub fn prepare(p: *Probe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 32 or shape.n != dh) return false;
        if (fill == .stress and shape.k < stress_n + 64) return false;
        p.rig.reset();
        p.free();
        p.rows = shape.rows;
        p.base_pos = shape.k;
        p.fill = fill;
        // Match production planner split counts directly.
        p.splits = if (p.v.mode == .tree)
            (if (p.base_pos > 4096 and p.rows <= 16) 32 else 16)
        else
            (if (p.v.layer == .full) 16 else 4);
        const end = p.base_pos + p.rows;
        p.slots = if (p.v.layer == .sliding) swa_ring else end;
        p.q = try p.a.alloc(u16, p.rows * nq * dh);
        p.k = try p.a.alloc(u16, p.slots * kw);
        p.val = try p.a.alloc(u16, p.slots * kw);
        p.lo = try p.a.alloc(f64, p.count());
        p.hi = try p.a.alloc(f64, p.count());
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        fillRandom(rng, p.q, 2.0);
        fillRandom(rng, p.k, 2.0);
        fillRandom(rng, p.val, 1.5);
        if (p.v.mode == .tree) {
            p.tmeta = try p.a.alloc(TreeRowMeta, p.rows);
            buildTreeMeta(@intCast(p.base_pos), p.rows, p.tmeta);
        } else {
            p.mrows = try p.a.alloc(RowMeta, p.rows);
            for (p.mrows, 0..) |*mr, r| mr.* = .{ .slot = 0, .pos = @intCast(p.base_pos + r) };
        }
        switch (fill) {
            .random => {},
            .nonfinite => {
                p.q[(0 * nq + 1) * dh + 3] = c.toBf16(std.math.inf(f32));
                p.k[p.slot(p.base_pos) * kw + 0 * dh + 3] = c.toBf16(1.0);
                const nan_row: usize = if (p.rows > 1) 1 else 0;
                p.q[(nan_row * nq + 17) * dh + 0] = nan16;
                p.val[p.slot(p.base_pos) * kw + 0 * dh + 5] = c.toBf16(std.math.inf(f32));
                p.val[p.slot(p.base_pos) * kw + 1 * dh + 6] = nan16;
            },
            .stress => try p.fillStress(rng),
        }
        p.refs[0] = try p.rig.input(std.mem.sliceAsBytes(p.q));
        p.refs[1] = try p.rig.input(std.mem.sliceAsBytes(p.k));
        p.refs[2] = try p.rig.input(std.mem.sliceAsBytes(p.val));
        p.refs[3] = try p.rig.input(if (p.v.mode == .tree) std.mem.sliceAsBytes(p.tmeta) else std.mem.sliceAsBytes(p.mrows));
        const pslots = p.rows * nq * p.splits;
        p.part_o = try p.rig.scratch(pslots * dh * 4);
        p.part_m = try p.rig.scratch(pslots * 4);
        p.part_l = try p.rig.scratch(pslots * 4);
        p.out = try p.rig.output(p.count() * 4);
        return true;
    }

    fn stressStart(p: *const Probe) usize {
        return if (p.v.layer == .sliding) p.base_pos - stress_n else 0;
    }

    fn fillStress(p: *Probe, rng: std.Random) !void {
        // 160 active keys in [s0, s0+160) with +/- canceling values that overflow fp16 and lose bf16 precision.
        @memset(p.q, c.toBf16(2.5));
        @memset(p.k, c.toBf16(-2.5));
        @memset(p.val, c.toBf16(0.0));
        const half_n = stress_n / 2;
        const base = try p.a.alloc(f32, half_n * kw);
        defer p.a.free(base);
        for (base) |*x| x.* = stress_step * @as(f32, @floatFromInt(128 + rng.uintLessThan(u32, 128)));
        const s0 = p.stressStart();
        for (0..stress_n) |j| {
            const sl = p.slot(s0 + j);
            @memset(p.k[sl * kw ..][0..kw], c.toBf16(2.5));
            for (0..kw) |e| {
                // Shift negative index by +13 mod half_n so interleaved/pairwise fp16 orders cannot cancel early.
                const vf = if (j < half_n)
                    base[j * kw + e]
                else
                    -base[((j - half_n + 13) % half_n) * kw + e] + stress_step * @as(f32, @floatFromInt(@intFromBool(j - half_n < 8)));
                p.val[sl * kw + e] = c.toBf16(vf);
            }
        }
    }

    pub fn run(p: *Probe) !void {
        const pass = p.rig.begin();
        const e = pass.e;
        e.setPipeline(p.pipe);
        for (0..4) |i| e.setBuffer(p.refs[i].buf, p.refs[i].off, i);
        e.setBuffer(p.part_o.buf, p.part_o.off, 4);
        e.setBuffer(p.part_m.buf, p.part_m.off, 5);
        e.setBuffer(p.part_l.buf, p.part_l.off, 6);
        const rmask: u32 = if (p.v.layer == .sliding) swa_ring - 1 else 0;
        const win: u32 = if (p.v.layer == .sliding) swa_window else 0;
        if (p.v.mode == .tree) {
            e.setValue(TreeAttnArgs{ .rows = @intCast(p.rows), .n_heads = nq, .n_kv = nkv, .head_dim = dh, .kv_stride_slot = @intCast(p.slots), .ring_mask = rmask, .window = win, .splits = p.splits, .sm_scale = @floatCast(scale), .base_pos = @intCast(p.base_pos) }, 7);
        } else {
            e.setValue(AttnArgs{ .rows = @intCast(p.rows), .n_heads = nq, .n_kv = nkv, .head_dim = dh, .kv_stride_slot = @intCast(p.slots), .ring_mask = rmask, .window = win, .splits = p.splits, .sm_scale = @floatCast(scale) }, 7);
        }
        e.dispatchGroups(mtl.Size.of(nkv, (p.rows + 1) / 2, p.splits), mtl.Size.of(64, 1, 1));
        e.barrier();
        e.setPipeline(p.reduce_pipe);
        e.setBuffer(p.part_o.buf, p.part_o.off, 0);
        e.setBuffer(p.part_m.buf, p.part_m.off, 1);
        e.setBuffer(p.part_l.buf, p.part_l.off, 2);
        e.setBuffer(p.out.buf, p.out.off, 3);
        e.setValue(ReduceArgs{ .rows = @intCast(p.rows), .n_heads = nq, .splits = p.splits }, 4);
        e.dispatchGroups(mtl.Size.of(nq, p.rows, 1), mtl.Size.of(32, 1, 1));
        try p.rig.finish(pass);
    }

    pub fn count(p: *const Probe) usize {
        return p.rows * nq * dh;
    }

    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        const most = p.base_pos + p.rows;
        const buf = try p.a.alloc(f64, 2 * most * dh + 2 * most + 3 * dh);
        defer p.a.free(buf);
        const ks = buf[0 .. most * dh];
        const vs = buf[most * dh .. 2 * most * dh];
        const w = buf[2 * most * dh ..][0..most];
        const tau = buf[2 * most * dh + most ..][0..most];
        const qv = buf[buf.len - 3 * dh ..][0..dh];
        const pt = buf[buf.len - 2 * dh ..][0..dh];
        const hf = buf[buf.len - dh ..];

        for (0..nkv) |kv| {
            for (0..p.rows) |r| {
                const q_pos: usize = if (p.v.mode == .tree) p.tmeta[r].rope_pos else p.mrows[r].pos;
                const k_min = p.firstKey(q_pos);
                var n: usize = 0;
                if (p.v.mode == .tree) {
                    var kp = k_min;
                    while (kp < p.base_pos) : (kp += 1) {
                        const s = p.slot(kp);
                        for (0..dh) |e| {
                            ks[n * dh + e] = c.fromBf16(p.k[s * kw + kv * dh + e]);
                            vs[n * dh + e] = c.fromBf16(p.val[s * kw + kv * dh + e]);
                        }
                        n += 1;
                    }
                    for (0..p.rows) |jj| {
                        if (((p.tmeta[r].anc_mask >> @intCast(jj)) & 1) == 0) continue;
                        if (p.v.layer == .sliding and p.tmeta[jj].rope_pos < k_min) continue;
                        const s = p.slot(p.base_pos + jj);
                        for (0..dh) |e| {
                            ks[n * dh + e] = c.fromBf16(p.k[s * kw + kv * dh + e]);
                            vs[n * dh + e] = c.fromBf16(p.val[s * kw + kv * dh + e]);
                        }
                        n += 1;
                    }
                } else {
                    var kp = k_min;
                    while (kp <= q_pos) : (kp += 1) {
                        const s = p.slot(kp);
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
                    const sp_cur = specOf(p.v);
                    for (0..dh) |e| {
                        want[o + e] = pt[e];
                        mag[o + e] = hf[e];
                        if (std.math.isFinite(pt[e]) and std.math.isFinite(hf[e])) {
                            const pad = hf[e] + c.boundExact(sp_cur, pt[e]) + 0x1p-149;
                            p.lo[o + e] = pt[e] - pad;
                            p.hi[o + e] = pt[e] + pad;
                        } else {
                            p.lo[o + e] = -std.math.floatMax(f64);
                            p.hi[o + e] = std.math.floatMax(f64);
                        }
                    }
                }
            }
        }
    }

    pub fn bounds(p: *Probe, want: []const f64, _: []const f64, allow: []f64) !void {
        const sp = specOf(p.v);
        for (allow, want, p.lo, p.hi) |*l, w, lo, hi| {
            if (p.fill == .stress) {
                l.* = @max(@abs(w) * 1e-3, c.boundExact(sp, w)) + 0.05;
            } else {
                const d = @max(@abs(hi - w), @abs(w - lo));
                l.* = @max(d, c.boundExact(sp, w)) + 0x1p-149;
            }
        }
    }

    pub fn intervals(p: *Probe, low: []f64, high: []f64) !void {
        for (low, high, p.lo, p.hi) |*l, *hi, lo, h| {
            if (p.fill == .stress) {
                l.* = -std.math.floatMax(f64);
                hi.* = std.math.floatMax(f64);
            } else {
                l.* = lo;
                hi.* = h;
            }
        }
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
    probes: std.ArrayList(*Probe) = .empty,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        if (!device.tensorUnits()) return s;
        var any = false;
        for (variants) |v| {
            if (only) |needle| if (std.mem.indexOf(u8, v.name, needle) == null) continue;
            if (!support.tensor(device.tensorUnits(), v.name)) continue;
            any = true;
            break;
        }
        if (!any) return s;
        const rlib = try mtl.Library.fromSource(device, reduce_src, mtl.CompileOptions.mlx());
        defer rlib.deinit();
        s.reduce_pipe = try mtl.Pipeline.init(device, rlib, "mg_tan_contract_reduce", false);
        for (variants) |v| {
            if (only) |needle| if (std.mem.indexOf(u8, v.name, needle) == null) continue;
            if (!support.tensor(device.tensorUnits(), v.name)) continue;
            const p = try a.create(Probe);
            errdefer a.destroy(p);
            p.* = try Probe.init(a, device, queue, v, s.reduce_pipe.?);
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
        if (s.reduce_pipe) |rp| rp.deinit();
        s.a.destroy(s);
    }
};
