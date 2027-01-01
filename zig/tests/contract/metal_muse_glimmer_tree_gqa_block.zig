//! Five-gate Metal contract suite for 0-ULP 1-pass GQA-4 HPT=4 lane-parallel exp sliding tree attention.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const tref = @import("metal_muse_glimmer_tree_ref.zig");

const c = contract.spec;
const g = contract.gates;
const TreeRowMeta = tref.TreeRowMeta;

const nq: usize = 32;
const nkv: usize = 2;
const grp: usize = nq / nkv;
const dh: usize = 128;
const kw: usize = nkv * dh;
const scale: f64 = 1.0 / @sqrt(@as(f64, dh));
const inv_sqrt128: f64 = 1.0 / @sqrt(@as(f64, 128.0));
const swa_window: usize = 1088;
const swa_ring: usize = 2048;
const nan16: u16 = 0x7fc0;
const sums_why = "fp32 4-partition tree softmax and 128-pt Sylvester Hadamard match fp64 reference";

const Control = enum { none, drop_anc, drop_sm_scale, drop_sigmoid, bad_lane_exp, bad_lane_exp_mixed };
const Variant = struct {
    name: []const u8,
    signs: bool = false,
    ctl: Control = .none,
};

const variants = [_]Variant{
    .{ .name = "muse_glimmer exl3 tree_gqa_block sliding f16", .signs = false },
    .{ .name = "muse_glimmer exl3 tree_gqa_block sliding signs", .signs = true },
    .{ .name = "muse_glimmer exl3 tree_gqa_block control: drop anc_mask", .ctl = .drop_anc },
    .{ .name = "muse_glimmer exl3 tree_gqa_block control: drop sm_scale", .ctl = .drop_sm_scale },
    .{ .name = "muse_glimmer exl3 tree_gqa_block control: drop sigmoid", .ctl = .drop_sigmoid },
    .{ .name = "muse_glimmer exl3 tree_gqa_block control: bad block8 lane shuffle", .ctl = .bad_lane_exp },
    .{ .name = "muse_glimmer exl3 tree_gqa_block control: bad block8 mixed shuffle", .ctl = .bad_lane_exp_mixed },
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

const served_shapes = [_]c.Shape{
    .{ .rows = 1, .n = dh, .k = 185 },
    .{ .rows = 3, .n = dh, .k = 1100 },
    .{ .rows = 15, .n = dh, .k = 2044 },
    .{ .rows = 16, .n = dh, .k = 2100 },
};

fn depthOf(sh: c.Shape) usize {
    return @max(sh.k, dh);
}

fn fillBf16(rng: std.Random, fill: g.Fill, dst: []u16, mag: f32) void {
    if (fill == .stress) {
        for (dst, 0..) |*x, i| x.* = c.toBf16(if ((i & 1) == 0) mag * 2.0 else -mag);
        return;
    }
    for (dst) |*x| x.* = c.toBf16((rng.float(f32) * 2.0 - 1.0) * mag);
}

fn sumSlice(vals: []const f64, acc: ?c.Accum, order: g.Order) f64 {
    if (acc) |a| return contract.rows.sumIn(a, order, vals);
    var s: f64 = 0.0;
    for (vals) |v| s += v;
    return s;
}

fn hadamard128(in_vals: []const f64, out_vals: []f64, acc: ?c.Accum, order: g.Order) void {
    var terms: [128]f64 = undefined;
    for (0..128) |i| {
        for (0..128) |j| {
            const sgn: f64 = if ((@popCount(i & j) & 1) == 1) -1.0 else 1.0;
            terms[j] = sgn * in_vals[j];
        }
        out_vals[i] = sumSlice(&terms, acc, order) * inv_sqrt128;
    }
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

fn specOf(v: Variant) c.Spec {
    return .{
        .name = v.name,
        .accum = .f32,
        .depth = depthOf,
        .ops = 20,
        .out = .f16,
        .nan = .propagate,
        .replaces = "mg_tree_attn_1pass_rot_in (exact 0-ULP FP16 rot_o output)",
        .tiles = .{ .{ .size = 1, .min = 1 }, .{}, .{ .size = 8, .min = 8 } },
        .served = &served_shapes,
        .sums = .{ .f16 = 0, .bf16 = 0, .exact = true, .why = sums_why },
    };
}

fn compilePipe(a: std.mem.Allocator, device: mtl.Device, v: Variant) !mtl.Pipeline {
    const opts = mtl.CompileOptions.mlx();
    const fn_name = "mg_tree_attn_1pass_gqa4_rot_in";
    if (v.ctl == .none) {
        const lib = try mtl.Library.fromSource(device, sources.muse_glimmer_tree_gqa_block, opts);
        defer lib.deinit();
        return mtl.Pipeline.init(device, lib, fn_name, false);
    }
    const needle: []const u8 = switch (v.ctl) {
        .drop_anc => "if (((meta.anc_mask >> j) & 1u) != 0u)",
        .drop_sm_scale => "for (uint i = 0u; i < 4u; ++i) sc[i] = simd_sum(dot(qv[i], kv)) * sm_scale;",
        .drop_sigmoid => "mg_sigmoid(gv.x) * av.x",
        .bad_lane_exp => "const float e = simd_shuffle(my_e, ushort(j * 4u + i));",
        .bad_lane_exp_mixed => "const float e = simd_shuffle(my_e, ushort(idx));",
        .none => unreachable,
    };
    const repl: []const u8 = switch (v.ctl) {
        .drop_anc => "if (true)",
        .drop_sm_scale => "for (uint i = 0u; i < 4u; ++i) sc[i] = simd_sum(dot(qv[i], kv));",
        .drop_sigmoid => "av.x",
        .bad_lane_exp => "const float e = simd_shuffle(my_e, 0u);",
        .bad_lane_exp_mixed => "const float e = simd_shuffle(my_e, 0u);",
        .none => unreachable,
    };
    if (std.mem.indexOf(u8, sources.muse_glimmer_tree_gqa_block, needle) == null) return error.ControlNotPlanted;
    const mutated = try std.mem.replaceOwned(u8, a, sources.muse_glimmer_tree_gqa_block, needle, repl);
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
    base_pipe: mtl.Pipeline,
    rows: usize = 0,
    base_pos: usize = 0,
    q: []u16 = &.{},
    k: []u16 = &.{},
    val: []u16 = &.{},
    gate: []u16 = &.{},
    su_f16: []f16 = &.{},
    su_bits: []u16 = &.{},
    tmeta: []TreeRowMeta = &.{},
    refs: [6]rig_.Ref = undefined,
    out: rig_.Ref = undefined,
    base_out: rig_.Ref = undefined,

    fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, v: Variant, base_pipe: mtl.Pipeline) !Probe {
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .v = v, .pipe = try compilePipe(a, device, v), .base_pipe = base_pipe };
    }

    fn free(p: *Probe) void {
        p.a.free(p.q);
        p.a.free(p.k);
        p.a.free(p.val);
        p.a.free(p.gate);
        p.a.free(p.su_f16);
        p.a.free(p.su_bits);
        p.a.free(p.tmeta);
        p.q = &.{};
        p.k = &.{};
        p.val = &.{};
        p.gate = &.{};
        p.su_f16 = &.{};
        p.su_bits = &.{};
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

    pub fn prepare(p: *Probe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 16 or shape.k < 4 or shape.n != dh) return false;
        p.rig.reset();
        p.free();
        p.rows = shape.rows;
        p.base_pos = if (shape.k > shape.rows) (shape.k - shape.rows) else 1;

        p.q = try p.a.alloc(u16, p.rows * nq * dh);
        p.k = try p.a.alloc(u16, swa_ring * kw);
        p.val = try p.a.alloc(u16, swa_ring * kw);
        p.gate = try p.a.alloc(u16, p.rows * nq * dh);
        p.su_f16 = try p.a.alloc(f16, nq * dh);
        p.su_bits = try p.a.alloc(u16, (nq * dh) / 16);
        p.tmeta = try p.a.alloc(TreeRowMeta, p.rows);

        buildTreeMeta(@intCast(p.base_pos), p.rows, p.tmeta);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        fillBf16(rng, fill, p.q, 0.35);
        fillBf16(rng, fill, p.k, 0.35);
        fillBf16(rng, fill, p.val, 0.45);
        fillBf16(rng, fill, p.gate, 0.5);
        for (p.su_f16) |*x| x.* = if (fill == .stress) @as(f16, 0.5) else @floatCast((rng.float(f32) * 2.0 - 1.0) * 0.5);
        for (p.su_bits) |*x| x.* = rng.int(u16);
        if (fill == .nonfinite) {
            p.q[0] = nan16;
            const pos0 = (if (p.base_pos >= 4) p.base_pos - 4 else 0) & (swa_ring - 1);
            p.k[pos0 * kw + 1] = nan16;
            p.val[pos0 * kw + 2] = 0x7f80;
            p.val[pos0 * kw + 3] = 0xff80;
        }
        p.refs[0] = try p.rig.input(std.mem.sliceAsBytes(p.q));
        p.refs[1] = try p.rig.input(std.mem.sliceAsBytes(p.k));
        p.refs[2] = try p.rig.input(std.mem.sliceAsBytes(p.val));
        p.refs[3] = try p.rig.input(std.mem.sliceAsBytes(p.tmeta));
        p.refs[4] = try p.rig.input(std.mem.sliceAsBytes(p.gate));
        p.refs[5] = try p.rig.input(if (p.v.signs) std.mem.sliceAsBytes(p.su_bits) else std.mem.sliceAsBytes(p.su_f16));
        p.out = try p.rig.output(p.count() * 2);
        p.base_out = try p.rig.scratch(p.count() * 2);
        return true;
    }

    fn makeArgs(p: *const Probe) TreeAttnArgs {
        return .{
            .rows = @intCast(p.rows),
            .n_heads = nq,
            .n_kv = nkv,
            .head_dim = dh,
            .kv_stride_slot = swa_ring,
            .ring_mask = swa_ring - 1,
            .window = swa_window,
            .splits = @intFromBool(p.v.signs),
            .sm_scale = @floatCast(scale),
            .base_pos = @intCast(p.base_pos),
        };
    }

    pub fn run(p: *Probe) !void {
        const pass = p.rig.begin();
        const enc = pass.e;
        enc.setPipeline(p.pipe);
        for (p.refs, 0..) |r, i| enc.setBuffer(r.buf, r.off, i);
        enc.setBuffer(p.out.buf, p.out.off, 6);
        enc.setValue(p.makeArgs(), 7);
        enc.dispatchGroups(mtl.Size.of(nq / 4, p.rows, 1), mtl.Size.of(128, 1, 1));
        try p.rig.finish(pass);
    }

    pub fn replaced(p: *Probe) ![]const u8 {
        const pass = p.rig.begin();
        const enc = pass.e;
        enc.setPipeline(p.base_pipe);
        for (p.refs, 0..) |r, i| enc.setBuffer(r.buf, r.off, i);
        enc.setBuffer(p.base_out.buf, p.base_out.off, 6);
        enc.setValue(p.makeArgs(), 7);
        enc.dispatchGroups(mtl.Size.of(nq / 2, p.rows, 1), mtl.Size.of(128, 1, 1));
        try p.rig.finish(pass);
        return p.rig.bytes(p.base_out, p.count() * 2);
    }

    fn suScale(p: *const Probe, idx: usize) f64 {
        if (!p.v.signs) return @as(f64, p.su_f16[idx]);
        const bit = (p.su_bits[idx >> 4] >> @intCast(idx & 15)) & 1;
        return if (bit != 0) -1.0 else 1.0;
    }

    fn eval(p: *Probe, acc: ?c.Accum, order: g.Order, want: []f64, mag: ?[]f64) !void {
        const scores = try p.a.alloc(f64, swa_window);
        defer p.a.free(scores);
        const kpos = try p.a.alloc(usize, swa_window);
        defer p.a.free(kpos);
        var terms: [dh]f64 = undefined;
        var h_in: [dh]f64 = undefined;
        var h_out: [dh]f64 = undefined;

        for (0..p.rows) |r| {
            const m = p.tmeta[r];
            var anc: [16]usize = undefined;
            var na: usize = 0;
            for (0..p.rows) |j| if (((m.anc_mask >> @intCast(j)) & 1) != 0) {
                anc[na] = j;
                na += 1;
            };
            const k_min: usize = if (m.rope_pos + 1 > swa_window) (m.rope_pos + 1 - swa_window) else 0;
            const k_len: usize = (m.rope_pos + 1) - k_min;
            for (0..k_len) |t| {
                const lp = k_min + t;
                const kp = if (lp < p.base_pos) lp else p.base_pos + anc[@min(lp - p.base_pos, na - 1)];
                kpos[t] = kp & (swa_ring - 1);
            }
            for (0..nq) |hq| {
                const kvh = hq / grp;
                const qb = (r * nq + hq) * dh;
                var m_max: f64 = -std.math.inf(f64);
                var has_nan = false;
                for (0..k_len) |t| {
                    const kb = kpos[t] * kw + kvh * dh;
                    for (0..dh) |d| terms[d] = tref.bfToF64(p.q[qb + d]) * tref.bfToF64(p.k[kb + d]);
                    const sc = sumSlice(&terms, acc, order) * scale;
                    scores[t] = sc;
                    if (std.math.isNan(sc)) has_nan = true else if (sc > m_max) m_max = sc;
                }
                var lsum: f64 = 0.0;
                var acc_v: [dh]f64 = @splat(0.0);
                var mag_v: [dh]f64 = @splat(0.0);
                if (has_nan) {
                    @memset(&acc_v, std.math.nan(f64));
                    lsum = std.math.nan(f64);
                } else {
                    for (0..k_len) |t| {
                        const w = @exp(scores[t] - m_max);
                        lsum += w;
                        const vb = kpos[t] * kw + kvh * dh;
                        for (0..dh) |d| {
                            const prod = w * tref.bfToF64(p.val[vb + d]);
                            acc_v[d] += prod;
                            mag_v[d] += @abs(prod);
                        }
                    }
                }
                var l1: f64 = 0.0;
                for (0..dh) |d| {
                    const av = if (std.math.isNan(lsum)) std.math.nan(f64) else tref.bfRound(acc_v[d] / lsum);
                    const gv = tref.bfToF64(p.gate[qb + d]);
                    const gbf = tref.bfRound((1.0 / (1.0 + @exp(-gv))) * av);
                    const su = p.suScale(hq * dh + d);
                    h_in[d] = gbf * su;
                    l1 += (@abs(h_in[d]) + (mag_v[d] / @max(lsum, 1e-12)) * @abs(su));
                }
                hadamard128(&h_in, &h_out, acc, order);
                for (0..dh) |d| {
                    want[qb + d] = h_out[d];
                    if (mag) |mb| mb[qb + d] = @abs(h_out[d]) + l1 * inv_sqrt128 + 1.0;
                }
            }
        }
    }

    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        try p.eval(null, .sequential, want, mag);
    }

    pub fn bounds(p: *Probe, want: []const f64, _: []const f64, allow: []f64) !void {
        const sp = specOf(p.v);
        for (allow, want) |*l, w| l.* = @max(@abs(w) * 1e-2, c.boundExact(sp, w)) + 0.1;
    }

    pub fn simulate(p: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        try p.eval(acc, order, out, null);
    }

    pub fn kernel(p: *Probe) g.Kernel {
        return .{ .spec = specOf(p.v), .ctx = p, .vt = &vt, .control = if (p.v.ctl == .none) null else .shapes };
    }

    const vt = g.hooks(Probe);
};

pub const Suite = struct {
    a: std.mem.Allocator,
    base_pipe: ?mtl.Pipeline = null,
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
        const tlib = try mtl.Library.fromSource(device, sources.muse_glimmer_tree, opts);
        defer tlib.deinit();
        s.base_pipe = try mtl.Pipeline.init(device, tlib, "mg_tree_attn_1pass_rot_in", false);
        for (variants) |v| {
            if (only) |needle| if (std.mem.indexOf(u8, v.name, needle) == null) continue;
            const p = try a.create(Probe);
            errdefer a.destroy(p);
            p.* = try Probe.init(a, device, queue, v, s.base_pipe.?);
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
        if (s.base_pipe) |p| p.deinit();
        s.a.destroy(s);
    }
};
