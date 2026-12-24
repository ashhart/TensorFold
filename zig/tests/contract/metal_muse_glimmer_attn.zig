//! Five-gate Metal 4 contract suite for Muse Glimmer 1.5 direct-KV NAX prefill attention kernels.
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
const swa_window: usize = 512;
const swa_ring: usize = 1024;
const period: usize = 512;
const stress_step: f32 = 64.0;
const nan16: u16 = 0x7fc0;

const Layer = enum { full, sliding };
const Control = enum { none, causal_leak, window_leak };

const Variant = struct {
    name: []const u8,
    layer: Layer,
    ctl: Control = .none,
};

const variants = [_]Variant{
    .{ .name = "muse_glimmer attn nax full", .layer = .full },
    .{ .name = "muse_glimmer attn nax sliding", .layer = .sliding },
    .{ .name = "muse_glimmer attn nax control: full causal leak", .layer = .full, .ctl = .causal_leak },
    .{ .name = "muse_glimmer attn nax control: sliding window leak", .layer = .sliding, .ctl = .window_leak },
};

const RowMeta = extern struct { slot: u32, pos: u32 };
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

fn bf(v: f64) f64 {
    return c.fromBf16(c.toBf16(@floatCast(v)));
}

fn fillRandom(rng: std.Random, out: []u16, r: f32) void {
    for (out) |*v| v.* = c.toBf16((rng.float(f32) * 2.0 - 1.0) * r);
}

fn depthOf(_: c.Shape) usize {
    return dh / 16 * ar.mma_step;
}

fn form(n: usize) ar.Form {
    const blocks: f64 = @floatFromInt(n / 32 + 2);
    return .{
        .score = @as(f64, @floatFromInt(dh / 16)) * ar.mma_step,
        .score_round = 1,
        .fast_exp = false,
        .exp_ulps = .{ 2 + 2 * blocks, 0.5 },
        .chunk_exp = false,
        .p_rel = 0x1p-8,
        .num = (32 / 16 * ar.mma_step + 1) * blocks,
        .den = 3 * blocks + 5,
        .div = 2,
        .nan_max = true,
    };
}

fn sigRange(x: f64) [2]f64 {
    const e = @exp(-x);
    const ee = (4.0 + 0.5 * @abs(x)) * 0x1p-23;
    const lo = (1.0 + e * (1.0 - ee)) * (1.0 - 0x1p-24);
    const hi = (1.0 + e * (1.0 + ee)) * (1.0 + 0x1p-24);
    return .{ 1.0 / hi * (1.0 - 2.5 * 0x1p-23), 1.0 / lo * (1.0 + 2.5 * 0x1p-23) };
}

fn gated(o: [2]f64, s: [2]f64) [2]f64 {
    const p = [4]f64{ o[0] * s[0], o[0] * s[1], o[1] * s[0], o[1] * s[1] };
    const lo = @min(@min(p[0], p[1]), @min(p[2], p[3]));
    const hi = @max(@max(p[0], p[1]), @max(p[2], p[3]));
    return .{ bf(lo - 0x1p-149), bf(hi + 0x1p-149) };
}

fn specOf(v: Variant) c.Spec {
    const full_shapes = &[_]c.Shape{
        .{ .rows = 17, .n = dh, .k = 0 },
        .{ .rows = 33, .n = dh, .k = 0 },
        .{ .rows = 35, .n = dh, .k = 512 },
    };
    const slide_shapes = &[_]c.Shape{
        .{ .rows = 17, .n = dh, .k = 0 },
        .{ .rows = 33, .n = dh, .k = 1010 },
        .{ .rows = 35, .n = dh, .k = 1200 },
    };
    return .{
        .name = v.name,
        .accum = .f32,
        .depth = depthOf,
        .out = .bf16,
        .tiles = .{ .{ .size = 2, .min = 1 }, .{}, .{ .size = 32, .min = 0 } },
        .served = if (v.layer == .full) full_shapes else slide_shapes,
        .sums = .{ .exact = true },
    };
}

fn compilePipe(a: std.mem.Allocator, device: mtl.Device, v: Variant) !mtl.Pipeline {
    const fn_name: []const u8 = if (v.layer == .full) "mg_attn_prefill_nax_full" else "mg_attn_prefill_nax";
    const opts = mtl.CompileOptions.mlx();
    if (v.ctl == .none) {
        const lib = try mtl.Library.fromSource(device, sources.muse_glimmer_attn, opts);
        defer lib.deinit();
        return mtl.Pipeline.init(device, lib, fn_name, false);
    }
    const needle: []const u8 = switch (v.ctl) {
        .causal_leak => "k_pos <= q0_pos",
        .window_leak => "(q1_pos - k_pos) < a.window",
        .none => unreachable,
    };
    const repl: []const u8 = switch (v.ctl) {
        .causal_leak => "k_pos <= q0_pos + 1u",
        .window_leak => "(q1_pos - k_pos) <= a.window",
        .none => unreachable,
    };
    if (std.mem.count(u8, sources.muse_glimmer_attn, needle) != 1) return error.ControlNotPlanted;
    const mutated = try std.mem.replaceOwned(u8, a, sources.muse_glimmer_attn, needle, repl);
    defer a.free(mutated);
    const lib = try mtl.Library.fromSource(device, mutated, opts);
    defer lib.deinit();
    return mtl.Pipeline.init(device, lib, fn_name, false);
}

pub const Probe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    v: Variant,
    pipe: mtl.Pipeline,
    rows: usize = 0,
    p0: usize = 0,
    slots: usize = 0,
    fill: g.Fill = .random,
    q: []u16 = &.{},
    k: []u16 = &.{},
    val: []u16 = &.{},
    gate: []u16 = &.{},
    mrows: []RowMeta = &.{},
    lo: []f64 = &.{},
    hi: []f64 = &.{},
    refs: [5]rig_.Ref = undefined,
    out: rig_.Ref = undefined,

    fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, v: Variant) !Probe {
        return .{
            .a = a,
            .rig = .{ .a = a, .device = device, .queue = queue },
            .v = v,
            .pipe = try compilePipe(a, device, v),
        };
    }

    fn free(p: *Probe) void {
        p.a.free(p.q);
        p.a.free(p.k);
        p.a.free(p.val);
        p.a.free(p.gate);
        p.a.free(p.mrows);
        p.a.free(p.lo);
        p.a.free(p.hi);
        p.q = &.{};
        p.k = &.{};
        p.val = &.{};
        p.gate = &.{};
        p.mrows = &.{};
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
        if (shape.rows == 0 or shape.rows > 64 or shape.n != dh) return false;
        if (fill == .stress and shape.k < period) return false;
        p.rig.reset();
        p.free();
        p.rows = shape.rows;
        p.p0 = shape.k;
        p.fill = fill;
        const end = p.p0 + p.rows;
        p.slots = if (p.v.layer == .sliding) swa_ring else end;
        p.q = try p.a.alloc(u16, p.rows * nq * dh);
        p.k = try p.a.alloc(u16, p.slots * kw);
        p.val = try p.a.alloc(u16, p.slots * kw);
        p.gate = try p.a.alloc(u16, p.rows * nq * dh);
        p.mrows = try p.a.alloc(RowMeta, p.rows);
        p.lo = try p.a.alloc(f64, p.count());
        p.hi = try p.a.alloc(f64, p.count());
        for (p.mrows, 0..) |*mr, r| mr.* = .{ .slot = 0, .pos = @intCast(p.p0 + r) };
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        fillRandom(rng, p.q, 2.0);
        fillRandom(rng, p.k, 2.0);
        fillRandom(rng, p.val, 1.5);
        fillRandom(rng, p.gate, 1.5);
        switch (fill) {
            .random => {},
            .nonfinite => {
                p.q[(0 * nq + 1) * dh + 3] = c.toBf16(std.math.inf(f32));
                p.k[p.slot(p.p0) * kw + 0 * dh + 3] = c.toBf16(1.0);
                p.q[(1 * nq + 17) * dh + 0] = c.toBf16(std.math.inf(f32));
                p.k[p.slot(p.p0) * kw + 1 * dh + 0] = c.toBf16(1.0);
                p.q[(2 * nq + 2) * dh + 5] = c.toBf16(-std.math.inf(f32));
                p.k[p.slot(p.p0) * kw + 0 * dh + 5] = c.toBf16(-1.0);
                p.val[p.slot(p.p0) * kw + 0 * dh + 5] = c.toBf16(std.math.inf(f32));
                p.val[p.slot(p.p0) * kw + 0 * dh + 9] = c.toBf16(-std.math.inf(f32));
                p.val[p.slot(p.p0) * kw + 1 * dh + 6] = nan16;
                p.gate[(3 * nq + 3) * dh + 7] = nan16;
            },
            .stress => try p.fillStress(rng),
        }
        p.refs[0] = try p.rig.input(std.mem.sliceAsBytes(p.q));
        p.refs[1] = try p.rig.input(std.mem.sliceAsBytes(p.k));
        p.refs[2] = try p.rig.input(std.mem.sliceAsBytes(p.val));
        p.refs[3] = try p.rig.input(std.mem.sliceAsBytes(p.mrows));
        p.refs[4] = try p.rig.input(std.mem.sliceAsBytes(p.gate));
        p.out = try p.rig.output(p.count() * 2);
        return true;
    }

    fn fillStress(p: *Probe, rng: std.Random) !void {
        @memset(p.q, c.toBf16(3.0));
        @memset(p.gate, c.toBf16(0.0));
        const half_p = period / 2;
        const base = try p.a.alloc(f32, half_p * kw);
        defer p.a.free(base);
        for (base) |*x| x.* = stress_step * @as(f32, @floatFromInt(128 + rng.uintLessThan(u32, 128)));
        for (0..p.slots) |s| {
            const high = p.v.layer == .sliding or s < period;
            @memset(p.k[s * kw ..][0..kw], c.toBf16(if (high) 3.0 else -3.0));
            const j = s % period;
            for (0..kw) |e| {
                const val_f = if (j < half_p) base[j * kw + e] else -base[(j - half_p) * kw + e] + stress_step * @as(f32, @floatFromInt(@intFromBool(j - half_p < 8)));
                p.val[s * kw + e] = c.toBf16(val_f);
            }
        }
    }

    pub fn run(p: *Probe) !void {
        const pass = p.rig.begin();
        const e = pass.e;
        e.setPipeline(p.pipe);
        e.setBuffer(p.refs[0].buf, p.refs[0].off, 0);
        e.setBuffer(p.refs[1].buf, p.refs[1].off, 1);
        e.setBuffer(p.refs[2].buf, p.refs[2].off, 2);
        e.setBuffer(p.refs[3].buf, p.refs[3].off, 3);
        e.setBuffer(p.refs[4].buf, p.refs[4].off, 4);
        e.setBuffer(p.out.buf, p.out.off, 5);
        e.setValue(AttnArgs{
            .rows = @intCast(p.rows),
            .n_heads = nq,
            .n_kv = nkv,
            .head_dim = dh,
            .kv_stride_slot = @intCast(p.slots),
            .ring_mask = if (p.v.layer == .sliding) swa_ring - 1 else 0,
            .window = if (p.v.layer == .sliding) swa_window else 0,
            .splits = 1,
            .sm_scale = @floatCast(scale),
        }, 6);
        e.dispatchGroups(mtl.Size.of(nkv, (p.rows + 1) / 2, 1), mtl.Size.of(128, 1, 1));
        try p.rig.finish(pass);
    }

    pub fn count(p: *const Probe) usize {
        return p.rows * nq * dh;
    }

    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        const lo_k = p.firstKey(p.p0);
        const most = p.p0 + p.rows - lo_k;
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
            for (0..most) |j| for (0..dh) |e| {
                const at = p.slot(lo_k + j) * kw + kv * dh + e;
                ks[j * dh + e] = c.fromBf16(p.k[at]);
                vs[j * dh + e] = c.fromBf16(p.val[at]);
            };
            for (0..p.rows) |r| {
                const pos = p.p0 + r;
                const from = p.firstKey(pos) - lo_k;
                const n = pos + 1 - p.firstKey(pos);
                const kr = ks[from * dh ..][0 .. n * dh];
                const vr = vs[from * dh ..][0 .. n * dh];
                for (kv * grp..(kv + 1) * grp) |hq| {
                    const o = (r * nq + hq) * dh;
                    for (qv, 0..) |*x, e| x.* = c.fromBf16(p.q[o + e]);
                    ar.head(qv, kr, vr, n, dh, scale, form(n), w, tau, pt, hf);
                    for (0..dh) |e| {
                        const gv: f64 = c.fromBf16(p.gate[o + e]);
                        const sig: f64 = 1.0 / (1.0 + @exp(-gv));
                        const av: f64 = if (std.math.isFinite(pt[e])) bf(pt[e]) else pt[e];
                        want[o + e] = sig * av;
                        mag[o + e] = hf[e];
                        if (std.math.isFinite(pt[e]) and std.math.isFinite(hf[e]) and std.math.isFinite(gv)) {
                            const gr = gated(ar.ends(pt[e], hf[e], 0.0, 0.0), sigRange(gv));
                            p.lo[o + e] = gr[0];
                            p.hi[o + e] = gr[1];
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
                l.* = c.boundExact(sp, w);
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
        var terms: [period]f64 = undefined;
        for (0..p.rows) |r| for (0..nq) |hq| for (0..dh) |e| {
            const col = (hq / grp) * dh + e;
            const pos = p.p0 + r;
            const from = if (p.v.layer == .sliding) p.firstKey(pos) else 0;
            for (&terms, 0..) |*x, j| x.* = c.fromBf16(p.val[p.slot(from + j) * kw + col]);
            const mean = contract.rows.sumIn(acc, order, &terms) / @as(f64, period);
            out[(r * nq + hq) * dh + e] = bf(0.5 * bf(mean));
        };
    }

    pub fn kernel(p: *Probe) g.Kernel {
        return .{
            .spec = specOf(p.v),
            .ctx = p,
            .vt = &vt,
            .control = if (p.v.ctl == .none) null else .shapes,
        };
    }

    const vt = g.hooks(Probe);
};

pub const Suite = struct {
    a: std.mem.Allocator,
    probes: std.ArrayList(*Probe) = .empty,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        for (variants) |v| {
            if (only) |needle| if (std.mem.indexOf(u8, v.name, needle) == null) continue;
            if (!support.tensor(device.tensorUnits(), v.name)) continue;
            const p = try a.create(Probe);
            errdefer a.destroy(p);
            p.* = try Probe.init(a, device, queue, v);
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
        s.a.destroy(s);
    }
};
