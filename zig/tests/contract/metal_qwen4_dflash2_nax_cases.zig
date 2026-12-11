//! Quant, BF16->FP16, and fused head+topk contract cases for Qwen4 Metal 4 DFlash2 OTF-Q8 / NAX Q6.
const std = @import("std");
const mtl = @import("metal");
const ct = @import("contract");
const family = @import("qwen4").family;
const rig = @import("rig.zig");

const g = ct.gates;
const spec = ct.spec;
const nax_mod = family.metal_dflash2_nax;

pub const QuantArgs = nax_mod.QuantArgs;
pub const QArgs = nax_mod.QArgs;
pub const HeadTopkArgs = nax_mod.HeadTopkArgs;
pub const TopkP2Args = nax_mod.TopkP2Args;

pub const HeadMode = enum { q8_head, q6_nax_head, p2_only };
pub const HeadControl = enum { production, bad_topk_nan, bad_tie, bad_nax_tie };

pub fn depthZero(_: spec.Shape) usize {
    return 0;
}

const quant_shapes = [_]spec.Shape{ .{ .rows = 1, .n = 16, .k = 256 }, .{ .rows = 1, .n = 64, .k = 512 } };
const q6_quant_shapes = [_]spec.Shape{ .{ .rows = 1, .n = 32, .k = 128 }, .{ .rows = 1, .n = 50, .k = 256 } };
const bf16_f16_shapes = [_]spec.Shape{ .{ .rows = 1, .n = 1, .k = 64 }, .{ .rows = 4, .n = 1, .k = 256 } };
const head_q8_shapes = [_]spec.Shape{ .{ .rows = 5, .n = 128, .k = 256 }, .{ .rows = 7, .n = 260, .k = 512 } };
const head_q6_shapes = [_]spec.Shape{ .{ .rows = 5, .n = 128, .k = 128 }, .{ .rows = 7, .n = 260, .k = 256 } };
const p2_shapes = [_]spec.Shape{ .{ .rows = 5, .n = 128, .k = 16 }, .{ .rows = 7, .n = 512, .k = 16 } };

pub fn replaceMust(a: std.mem.Allocator, text: []const u8, old: []const u8, new: []const u8) ![]u8 {
    if (std.mem.indexOf(u8, text, old) == null) return error.Qwen4ContractSourceChanged;
    return std.mem.replaceOwned(u8, a, text, old, new);
}

pub fn headSourceFor(a: std.mem.Allocator, mode: HeadMode, control: HeadControl) ![]u8 {
    const base = if (mode == .q6_nax_head) nax_mod.q6_nax_source else nax_mod.q8_source;
    return switch (control) {
        .production => a.dupe(u8, base),
        .bad_topk_nan => replaceMust(a, base, "if (isnan(v)) { has_nan = true; return; }", "if (isnan(v)) return;"),
        .bad_tie => replaceMust(a, base, "const uint si = simd_min(bv == sm ? bi : 0xffffffffu);", "const uint si = simd_max(bv == sm ? bi : 0u);"),
        .bad_nax_tie => replaceMust(a, base, "if (v > cur_min || (v == cur_min && j < cur_id)) {", "if (v > cur_min) {"),
    };
}

fn rintF32(x: f32) f32 {
    const f = @floor(x);
    const diff = x - f;
    if (diff > 0.5) return f + 1.0;
    if (diff < 0.5) return f;
    return if ((@as(i64, @intFromFloat(f)) & 1) != 0) f + 1.0 else f;
}

pub fn quantGroupQ8(w_row: []const u16, g_idx: usize, q_out: *[64]i8) f32 {
    var has_nan = false;
    var has_inf = false;
    var am: f32 = 0.0;
    for (0..64) |i| {
        const v = spec.fromBf16(w_row[g_idx * 64 + i]);
        if (std.math.isNan(v)) has_nan = true else if (std.math.isInf(v)) has_inf = true else am = @max(am, @abs(v));
    }
    if (has_nan) {
        @memset(q_out, 1);
        return std.math.nan(f32);
    }
    if (has_inf) {
        for (0..64) |i| {
            const v = spec.fromBf16(w_row[g_idx * 64 + i]);
            q_out[i] = if (std.math.isInf(v)) (if (v > 0.0) 127 else -127) else 0;
        }
        return std.math.inf(f32);
    }
    const sc: f32 = if (am > 0.0) am / 127.0 else 0.0;
    const inv: f32 = if (am > 0.0) 127.0 / am else 0.0;
    for (0..64) |i| q_out[i] = @intFromFloat(std.math.clamp(rintF32(spec.fromBf16(w_row[g_idx * 64 + i]) * inv), -127.0, 127.0));
    return sc;
}

pub fn dotRowQ8(x_row: []const u16, w_row: []const u16, k: usize, raw_bf16: bool) struct { sum: f64, mag: f64 } {
    var s: f64 = 0.0;
    var m: f64 = 0.0;
    if (raw_bf16) {
        for (0..k) |kk| {
            const term = @as(f64, spec.fromBf16(x_row[kk])) * @as(f64, spec.fromBf16(w_row[kk]));
            s += term;
            m += @abs(term);
        }
        return .{ .sum = s, .mag = m };
    }
    var g_idx: usize = 0;
    while (g_idx * 64 < k) : (g_idx += 1) {
        var qs: [64]i8 = undefined;
        const sc64: f64 = quantGroupQ8(w_row, g_idx, &qs);
        for (0..64) |i| {
            const xv: f64 = spec.fromBf16(x_row[g_idx * 64 + i]);
            const qv: f64 = @floatFromInt(qs[i]);
            const term = if (std.math.isInf(sc64) and qv == 0.0 and std.math.isFinite(xv)) 0.0 else (qv * xv) * sc64;
            s += term;
            m += @abs(term);
        }
    }
    return .{ .sum = s, .mag = m };
}

pub fn randNonZeroBf16(rng: std.Random) u16 {
    const mag = 0.125 + rng.float(f32) * 0.375;
    return spec.toBf16(if (rng.boolean()) mag else -mag);
}

pub fn encodeQuantQ8(e: mtl.ComputeEncoder, pipe: mtl.Pipeline, w_ref: rig.Ref, wq_ref: rig.Ref, sc_ref: rig.Ref, n: usize, k: usize) void {
    const qargs: QuantArgs = .{ .n = @intCast(n), .k = @intCast(k) };
    e.setPipeline(pipe);
    bindRefs(e, &.{ w_ref, wq_ref, sc_ref }, 0);
    e.setBytes(std.mem.asBytes(&qargs), 3);
    e.dispatchGroups(.{ .width = k / 64, .height = n, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
}

fn bindRefs(e: mtl.ComputeEncoder, refs: []const rig.Ref, base: usize) void {
    for (refs, 0..) |r, i| e.setBuffer(r.buf, r.off, base + i);
}

fn plantNonFiniteW(w: []u16, n: usize, k: usize) void {
    if (n < 5) return;
    w[1 * k] = spec.toBf16(std.math.nan(f32));
    w[2 * k] = spec.toBf16(std.math.inf(f32));
    w[3 * k] = spec.toBf16(-std.math.inf(f32));
    @memset(w[4 * k ..][0..64], 0);
}

pub const QuantQ8Case = struct {
    a: std.mem.Allocator,
    rig: rig.Rig,
    pipe: mtl.Pipeline,
    shape: spec.Shape = quant_shapes[0],
    w_host: std.ArrayList(u16) = .empty,
    w_ref: rig.Ref = undefined,
    wq_ref: rig.Ref = undefined,
    sc_ref: rig.Ref = undefined,

    pub fn deinit(c: *QuantQ8Case) void {
        c.w_host.deinit(c.a);
        c.rig.deinit();
        c.pipe.deinit();
    }
    pub fn prepare(c: *QuantQ8Case, s: spec.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.n == 0 or s.k == 0 or (s.k & 63) != 0) return false;
        c.rig.reset();
        c.shape = s;
        c.w_host.clearRetainingCapacity();
        try c.w_host.resize(c.a, s.n * s.k);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (c.w_host.items) |*v| v.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 2.0);
        if (fill == .nonfinite) plantNonFiniteW(c.w_host.items, s.n, s.k);
        c.w_ref = try c.rig.input(std.mem.sliceAsBytes(c.w_host.items));
        c.wq_ref = try c.rig.output(s.n * s.k);
        c.sc_ref = try c.rig.output(s.n * (s.k / 64) * 4);
        return true;
    }
    pub fn run(c: *QuantQ8Case) !void {
        const pass = c.rig.begin();
        encodeQuantQ8(pass.e, c.pipe, c.w_ref, c.wq_ref, c.sc_ref, c.shape.n, c.shape.k);
        try c.rig.finish(pass);
    }
    pub fn count(c: *QuantQ8Case) usize {
        return c.shape.n * (c.shape.k / 64);
    }
    pub fn reference(_: *QuantQ8Case, _: []f64, _: []f64) !void {}
    pub fn check(c: *QuantQ8Case, _: g.Gate) !?[]const u8 {
        const n = c.shape.n;
        const k = c.shape.k;
        const groups = k / 64;
        const wq_bytes = c.rig.bytes(c.wq_ref, n * k);
        const sc_bytes = c.rig.bytes(c.sc_ref, n * groups * 4);
        for (0..n) |row| for (0..groups) |gr| {
            var want_q: [64]i8 = undefined;
            const want_s = quantGroupQ8(c.w_host.items[row * k ..][0..k], gr, &want_q);
            const got_s: f32 = @bitCast(std.mem.readInt(u32, sc_bytes[(row * groups + gr) * 4 ..][0..4], .little));
            if (spec.classOf(got_s) != spec.classOf(want_s)) return "q8 quant scale nonfinite class mismatch";
            if (std.math.isFinite(want_s) and @abs(got_s - want_s) > @abs(want_s) * 1e-6 + 1e-30) return "q8 quant scale mismatch";
            for (0..64) |i| {
                const got_q: i8 = @bitCast(wq_bytes[row * k + gr * 64 + i]);
                if (!std.math.isFinite(want_s)) {
                    if (got_q != want_q[i]) return "q8 quant nonfinite code mismatch";
                } else if (@abs(@as(i32, got_q) - @as(i32, want_q[i])) > 1) return "q8 quant code mismatch";
            }
        };
        return null;
    }
    pub fn kernel(c: *QuantQ8Case, name: []const u8) g.Kernel {
        const vt = &struct {
            const v = g.hooks(QuantQ8Case);
        }.v;
        return .{ .spec = .{ .name = name, .accum = .none, .depth = depthZero, .out = .raw, .served = &quant_shapes }, .ctx = c, .vt = vt };
    }
};

pub const Bf16ToF16Case = struct {
    a: std.mem.Allocator,
    rig: rig.Rig,
    pipe: mtl.Pipeline,
    bad_ovf: bool,
    shape: spec.Shape = bf16_f16_shapes[0],
    x_host: std.ArrayList(u16) = .empty,
    x_ref: rig.Ref = undefined,
    y_ref: rig.Ref = undefined,

    pub fn deinit(c: *Bf16ToF16Case) void {
        c.x_host.deinit(c.a);
        c.rig.deinit();
        c.pipe.deinit();
    }
    pub fn prepare(c: *Bf16ToF16Case, s: spec.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.k == 0 or ((s.rows * s.k) & 3) != 0) return false;
        c.rig.reset();
        c.shape = s;
        c.x_host.clearRetainingCapacity();
        try c.x_host.resize(c.a, s.rows * s.k);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (c.x_host.items) |*v| v.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 100.0);
        // Plant finite |x| > 65504.0 values that must clamp to +-65504.0 rather than overflowing to +-Inf.
        c.x_host.items[0] = spec.toBf16(100000.0);
        c.x_host.items[1] = spec.toBf16(-200000.0);
        c.x_host.items[2] = spec.toBf16(1e20);
        c.x_host.items[3] = spec.toBf16(-1e20);
        if (fill == .nonfinite and c.x_host.items.len >= 8) {
            c.x_host.items[4] = spec.toBf16(std.math.nan(f32));
            c.x_host.items[5] = spec.toBf16(std.math.inf(f32));
            c.x_host.items[6] = spec.toBf16(-std.math.inf(f32));
        }
        c.x_ref = try c.rig.input(std.mem.sliceAsBytes(c.x_host.items));
        c.y_ref = try c.rig.output(c.x_host.items.len * 2);
        return true;
    }
    pub fn run(c: *Bf16ToF16Case) !void {
        const count4: u32 = @intCast(c.x_host.items.len / 4);
        const pass = c.rig.begin();
        pass.e.setPipeline(c.pipe);
        pass.e.setBuffer(c.x_ref.buf, c.x_ref.off, 0);
        pass.e.setBuffer(c.y_ref.buf, c.y_ref.off, 1);
        pass.e.setBytes(std.mem.asBytes(&count4), 2);
        pass.e.dispatchGroups(.{ .width = (count4 + 255) / 256, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        try c.rig.finish(pass);
    }
    pub fn count(c: *Bf16ToF16Case) usize {
        return c.x_host.items.len;
    }
    pub fn reference(_: *Bf16ToF16Case, _: []f64, _: []f64) !void {}
    pub fn check(c: *Bf16ToF16Case, _: g.Gate) !?[]const u8 {
        const out = c.rig.bytes(c.y_ref, c.x_host.items.len * 2);
        for (c.x_host.items, 0..) |xb, i| {
            const x = spec.fromBf16(xb);
            const want: f16 = if (std.math.isFinite(x) and @abs(x) > 65504.0) (if (x < 0) -65504.0 else 65504.0) else @floatCast(x);
            const got: f16 = @bitCast(std.mem.readInt(u16, out[i * 2 ..][0..2], .little));
            if (spec.classOf(@as(f32, got)) != spec.classOf(@as(f32, want))) return "bf16_to_f16 nonfinite/overflow class mismatch";
            if (std.math.isFinite(@as(f32, want)) and got != want) return "bf16_to_f16 value mismatch";
        }
        return null;
    }
    pub fn kernel(c: *Bf16ToF16Case, name: []const u8) g.Kernel {
        const vt = &struct {
            const v = g.hooks(Bf16ToF16Case);
        }.v;
        return .{ .spec = .{ .name = name, .accum = .none, .depth = depthZero, .out = .raw, .served = &bf16_f16_shapes }, .ctx = c, .vt = vt, .control = if (c.bad_ovf) .shapes else null };
    }
};

pub const QuantQ6Case = struct {
    a: std.mem.Allocator,
    rig: rig.Rig,
    pipe: mtl.Pipeline,
    shape: spec.Shape = q6_quant_shapes[0],
    w_host: std.ArrayList(u16) = .empty,
    w_ref: rig.Ref = undefined,
    wlo_ref: rig.Ref = undefined,
    whi_ref: rig.Ref = undefined,
    sc_ref: rig.Ref = undefined,

    pub fn deinit(c: *QuantQ6Case) void {
        c.w_host.deinit(c.a);
        c.rig.deinit();
        c.pipe.deinit();
    }
    pub fn prepare(c: *QuantQ6Case, s: spec.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.n == 0 or s.k == 0 or (s.k & 63) != 0) return false;
        c.rig.reset();
        c.shape = s;
        c.w_host.clearRetainingCapacity();
        try c.w_host.resize(c.a, s.n * s.k);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (c.w_host.items) |*v| v.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 2.0);
        if (fill == .nonfinite) plantNonFiniteW(c.w_host.items, s.n, s.k);
        const nt = (s.n + 31) / 32;
        const kg = s.k / 64;
        c.w_ref = try c.rig.input(std.mem.sliceAsBytes(c.w_host.items));
        c.wlo_ref = try c.rig.output(nt * kg * 64 * 16);
        c.whi_ref = try c.rig.output(nt * kg * 32 * 16);
        c.sc_ref = try c.rig.output(nt * kg * 8 * 8);
        return true;
    }
    pub fn run(c: *QuantQ6Case) !void {
        const nt = (c.shape.n + 31) / 32;
        const kg = c.shape.k / 64;
        const qargs: QuantArgs = .{ .n = @intCast(c.shape.n), .k = @intCast(c.shape.k) };
        const pass = c.rig.begin();
        pass.e.setPipeline(c.pipe);
        pass.e.setBuffer(c.w_ref.buf, c.w_ref.off, 0);
        pass.e.setBuffer(c.wlo_ref.buf, c.wlo_ref.off, 1);
        pass.e.setBuffer(c.whi_ref.buf, c.whi_ref.off, 2);
        pass.e.setBuffer(c.sc_ref.buf, c.sc_ref.off, 3);
        pass.e.setBytes(std.mem.asBytes(&qargs), 4);
        pass.e.dispatchGroups(.{ .width = kg, .height = nt, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        try c.rig.finish(pass);
    }
    pub fn count(c: *QuantQ6Case) usize {
        return c.shape.n * (c.shape.k / 64);
    }
    pub fn reference(_: *QuantQ6Case, _: []f64, _: []f64) !void {}
    pub fn check(c: *QuantQ6Case, _: g.Gate) !?[]const u8 {
        const nt = (c.shape.n + 31) / 32;
        const kg = c.shape.k / 64;
        const wlo = c.rig.bytes(c.wlo_ref, nt * kg * 64 * 16);
        const whi = c.rig.bytes(c.whi_ref, nt * kg * 32 * 16);
        const sc = c.rig.bytes(c.sc_ref, nt * kg * 8 * 8);
        for (0..nt) |t| for (0..kg) |gr| {
            const tb = t * kg + gr;
            for (0..32) |col| {
                const row = t * 32 + col;
                const sc_off = (tb * 8 + (col & 7)) * 8 + (col >> 3) * 2;
                const got_s: f16 = @bitCast(std.mem.readInt(u16, sc[sc_off..][0..2], .little));
                if (row >= c.shape.n) {
                    if (got_s != 0.0) return "q6 padding scale non-zero";
                    continue;
                }
                var has_nan = false;
                var has_inf = false;
                var am: f32 = 0.0;
                for (0..64) |ci| {
                    const v = spec.fromBf16(c.w_host.items[row * c.shape.k + gr * 64 + ci]);
                    if (std.math.isNan(v)) has_nan = true else if (std.math.isInf(v)) has_inf = true else am = @max(am, @abs(v));
                }
                const want_s: f16 = if (has_nan) std.math.nan(f16) else if (has_inf) std.math.inf(f16) else @floatCast(if (am > 0.0) am / 31.0 else 0.0);
                if (spec.classOf(@as(f32, got_s)) != spec.classOf(@as(f32, want_s))) return "q6 quant scale class mismatch";
                if (std.math.isFinite(@as(f32, want_s)) and got_s != want_s) return "q6 quant scale value mismatch";
                if ((col & 7) == 0) {
                    const g_idx = col >> 3;
                    const lo_word = std.mem.readInt(u32, wlo[tb * 64 * 16 + (g_idx >> 1) * 4 ..][0..4], .little) >> @intCast((g_idx & 1) * 16);
                    const hi_word = std.mem.readInt(u32, whi[tb * 32 * 16 ..][0..4], .little) >> @intCast(g_idx * 8);
                    const q0 = (lo_word & 15) | ((hi_word & 3) << 4);
                    const w0 = spec.fromBf16(c.w_host.items[row * c.shape.k + gr * 64]);
                    if (has_nan and q0 != 32) return "q6 nan code mismatch";
                    if (!has_nan and has_inf) {
                        const want_q: u32 = if (std.math.isInf(w0)) (if (w0 > 0) 62 else 0) else 31;
                        if (q0 != want_q) return "q6 inf code mismatch";
                    }
                }
            }
        };
        return null;
    }
    pub fn kernel(c: *QuantQ6Case, name: []const u8) g.Kernel {
        const vt = &struct {
            const v = g.hooks(QuantQ6Case);
        }.v;
        return .{ .spec = .{ .name = name, .accum = .none, .depth = depthZero, .out = .raw, .served = &q6_quant_shapes }, .ctx = c, .vt = vt };
    }
};

pub const HeadTopkCase = struct {
    a: std.mem.Allocator,
    rig: rig.Rig,
    mode: HeadMode,
    control: HeadControl,
    qpipe: ?mtl.Pipeline = null,
    bf16_pipe: ?mtl.Pipeline = null,
    head_pipe: ?mtl.Pipeline = null,
    p2_pipe: mtl.Pipeline,
    shape: spec.Shape = head_q8_shapes[0],
    fill: g.Fill = .random,
    top: u32 = 16,
    chunks: u32 = 1,
    x_host: std.ArrayList(u16) = .empty,
    w_host: std.ArrayList(u16) = .empty,
    vin_host: std.ArrayList(f32) = .empty,
    iin_host: std.ArrayList(u32) = .empty,
    in_r: [2]rig.Ref = undefined,
    scr_r: [6]rig.Ref = undefined,
    out_r: [2]rig.Ref = undefined,

    pub fn deinit(c: *HeadTopkCase) void {
        c.iin_host.deinit(c.a);
        c.vin_host.deinit(c.a);
        c.w_host.deinit(c.a);
        c.x_host.deinit(c.a);
        c.rig.deinit();
        if (c.qpipe) |p| p.deinit();
        if (c.bf16_pipe) |p| p.deinit();
        if (c.head_pipe) |p| p.deinit();
        c.p2_pipe.deinit();
    }
    pub fn prepare(c: *HeadTopkCase, s: spec.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.rows > 7 or s.n < 32) return false;
        if (c.mode == .p2_only) {
            if (s.k == 0 or s.k > 16 or s.n > nax_mod.max_p2_candidates) return false;
        } else {
            const align_k: usize = if (c.mode == .q6_nax_head) 64 else 256;
            if (s.k == 0 or (s.k & (align_k - 1)) != 0) return false;
        }
        c.rig.reset();
        c.shape = s;
        c.fill = fill;
        c.top = if (c.mode == .p2_only) @intCast(s.k) else 16;
        c.chunks = if (c.mode == .p2_only) 1 else nax_mod.headChunks(@intCast(s.n), c.mode == .q6_nax_head);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        if (c.mode == .p2_only) {
            c.vin_host.clearRetainingCapacity();
            c.iin_host.clearRetainingCapacity();
            try c.vin_host.resize(c.a, s.rows * s.n);
            try c.iin_host.resize(c.a, s.rows * s.n);
            for (0..s.rows) |r| for (0..s.n) |j| {
                c.vin_host.items[r * s.n + j] = if (r == 0 and j < 32) 5.0 else (rng.float(f32) * 2.0 - 1.0);
                c.iin_host.items[r * s.n + j] = @intCast(j);
            };
            if (fill == .nonfinite) {
                c.vin_host.items[s.n - 1] = std.math.nan(f32);
                if (s.rows > 1) c.vin_host.items[1 * s.n + 7] = std.math.inf(f32);
                if (s.rows > 2) c.vin_host.items[2 * s.n + 7] = -std.math.inf(f32);
            }
            c.in_r[0] = try c.rig.input(std.mem.sliceAsBytes(c.vin_host.items));
            c.in_r[1] = try c.rig.input(std.mem.sliceAsBytes(c.iin_host.items));
        } else {
            c.x_host.clearRetainingCapacity();
            c.w_host.clearRetainingCapacity();
            try c.x_host.resize(c.a, s.rows * s.k);
            try c.w_host.resize(c.a, s.n * s.k);
            for (c.x_host.items) |*v| v.* = randNonZeroBf16(rng);
            for (c.w_host.items) |*v| v.* = randNonZeroBf16(rng);
            if (fill == .random) {
                // Plant a 32-way exact tie on j in 0..31 (row 0) so lowest-index tie-breaking picks exact 0..15.
                @memset(c.x_host.items[0..s.k], 0);
                c.x_host.items[0] = spec.toBf16(4.0);
                for (0..32) |j| {
                    @memset(c.w_host.items[j * s.k ..][0..s.k], 0);
                    c.w_host.items[j * s.k] = spec.toBf16(2.0);
                }
            } else if (fill == .nonfinite) {
                // W[37,0]=+Inf: row0 X=0 -> single NaN logit; row1 X=+1 -> +Inf; row2 X=-1 -> -Inf.
                c.w_host.items[37 * s.k] = spec.toBf16(std.math.inf(f32));
                c.x_host.items[0 * s.k] = spec.toBf16(0.0);
                if (s.rows > 1) c.x_host.items[1 * s.k] = spec.toBf16(1.0);
                if (s.rows > 2) c.x_host.items[2 * s.k] = spec.toBf16(-1.0);
                if (s.rows > 3) c.x_host.items[3 * s.k] = spec.toBf16(std.math.nan(f32));
            }
            c.in_r[0] = try c.rig.input(std.mem.sliceAsBytes(c.x_host.items));
            c.in_r[1] = try c.rig.input(std.mem.sliceAsBytes(c.w_host.items));
            if (c.mode == .q6_nax_head) {
                const nt = (s.n + 31) / 32;
                const kg = s.k / 64;
                c.scr_r[0] = try c.rig.scratch(nt * kg * 64 * 16);
                c.scr_r[1] = try c.rig.scratch(nt * kg * 32 * 16);
                c.scr_r[2] = try c.rig.scratch(nt * kg * 8 * 8);
                c.scr_r[3] = try c.rig.scratch(s.rows * s.k * 2);
            } else {
                c.scr_r[0] = try c.rig.scratch(s.n * s.k);
                c.scr_r[1] = try c.rig.scratch(s.n * (s.k / 64) * 4);
            }
            const chunk_bytes = s.rows * c.chunks * c.top * 4;
            c.scr_r[4] = try c.rig.scratch(chunk_bytes);
            c.scr_r[5] = try c.rig.scratch(chunk_bytes);
        }
        c.out_r[0] = try c.rig.output(s.rows * c.top * 4);
        c.out_r[1] = try c.rig.output(s.rows * c.top * 4);
        return true;
    }
    pub fn run(c: *HeadTopkCase) !void {
        const pass = c.rig.begin();
        const e = pass.e;
        const s = c.shape;
        if (c.mode == .p2_only) {
            const p2: TopkP2Args = .{ .rows = @intCast(s.rows), .n = @intCast(s.n), .k = c.top };
            e.setPipeline(c.p2_pipe);
            bindRefs(e, &.{ c.in_r[0], c.in_r[1] }, 0);
            e.setBytes(std.mem.asBytes(&p2), 2);
            bindRefs(e, &.{ c.out_r[0], c.out_r[1] }, 3);
            e.dispatchGroups(.{ .width = s.rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        } else {
            const hargs: HeadTopkArgs = .{ .rows = @intCast(s.rows), .n = @intCast(s.n), .k = @intCast(s.k), .chunks = c.chunks, .top = c.top, .pad0 = 0 };
            if (c.mode == .q6_nax_head) {
                const nt = (s.n + 31) / 32;
                const kg = s.k / 64;
                const qargs: QuantArgs = .{ .n = @intCast(s.n), .k = @intCast(s.k) };
                e.setPipeline(c.qpipe.?);
                bindRefs(e, &.{ c.in_r[1], c.scr_r[0], c.scr_r[1], c.scr_r[2] }, 0);
                e.setBytes(std.mem.asBytes(&qargs), 4);
                e.dispatchGroups(.{ .width = kg, .height = nt, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                const count4: u32 = @intCast((s.rows * s.k) / 4);
                e.setPipeline(c.bf16_pipe.?);
                bindRefs(e, &.{ c.in_r[0], c.scr_r[3] }, 0);
                e.setBytes(std.mem.asBytes(&count4), 2);
                e.dispatchGroups(.{ .width = (count4 + 255) / 256, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                e.barrier();
                e.setPipeline(c.head_pipe.?);
                bindRefs(e, &.{ c.scr_r[3], c.scr_r[0], c.scr_r[1], c.scr_r[2], c.scr_r[4], c.scr_r[5] }, 0);
                e.setBytes(std.mem.asBytes(&hargs), 6);
                e.dispatchGroups(.{ .width = c.chunks, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            } else {
                encodeQuantQ8(e, c.qpipe.?, c.in_r[1], c.scr_r[0], c.scr_r[1], s.n, s.k);
                e.barrier();
                e.setPipeline(c.head_pipe.?);
                bindRefs(e, &.{ c.in_r[0], c.scr_r[0], c.scr_r[1], c.scr_r[4], c.scr_r[5] }, 0);
                e.setBytes(std.mem.asBytes(&hargs), 5);
                e.dispatchGroups(.{ .width = c.chunks, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            }
            e.barrier();
            const p2: TopkP2Args = .{ .rows = @intCast(s.rows), .n = c.chunks * c.top, .k = c.top };
            e.setPipeline(c.p2_pipe);
            bindRefs(e, &.{ c.scr_r[4], c.scr_r[5] }, 0);
            e.setBytes(std.mem.asBytes(&p2), 2);
            bindRefs(e, &.{ c.out_r[0], c.out_r[1] }, 3);
            e.dispatchGroups(.{ .width = s.rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        }
        try c.rig.finish(pass);
    }
    pub fn count(c: *HeadTopkCase) usize {
        return c.shape.rows * c.top;
    }
    pub fn reference(_: *HeadTopkCase, _: []f64, _: []f64) !void {}
    fn valAt(bytes: []const u8, i: usize) f32 {
        return @bitCast(std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little));
    }
    fn idAt(bytes: []const u8, i: usize) u32 {
        return std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little);
    }
    pub fn check(c: *HeadTopkCase, gate: g.Gate) !?[]const u8 {
        const total = c.shape.rows * c.top;
        const vb = c.rig.bytes(c.out_r[0], total * 4);
        const ib = c.rig.bytes(c.out_r[1], total * 4);
        if (gate == .nonfinite) {
            if (!std.math.isNan(valAt(vb, 0))) return "partial NaN logit was silently dropped instead of propagating";
            if (c.shape.rows > 1) {
                const want_inf_id: u32 = if (c.mode == .p2_only) 7 else 37;
                if (!std.math.isPositiveInf(valAt(vb, c.top)) or idAt(ib, c.top) != want_inf_id) return "+Inf logit failed to win top-0 cleanly";
                for (1..c.top) |m| if (!std.math.isFinite(valAt(vb, c.top + m))) return "+Inf row corrupted finite top-k entries";
            }
            if (c.shape.rows > 2) {
                for (0..c.top) |m| if (!std.math.isFinite(valAt(vb, 2 * c.top + m))) return "-Inf logit poisoned finite top-k row";
            }
            if (c.mode != .p2_only and c.shape.rows > 3 and !std.math.isNan(valAt(vb, 3 * c.top))) return "NaN input row failed to propagate";
            return null;
        }
        for (0..c.top) |m| {
            if (idAt(ib, m) != m) return "top-k tie-breaking did not pick lowest index";
            if (!std.math.isFinite(valAt(vb, m))) return "top-k finite row produced nonfinite value";
        }
        for (1..c.shape.rows) |r| for (0..c.top) |m| {
            const v = valAt(vb, r * c.top + m);
            const id = idAt(ib, r * c.top + m);
            if (!std.math.isFinite(v) or id >= c.shape.n) return "top-k output invalid";
            if (m > 0) {
                const pv = valAt(vb, r * c.top + m - 1);
                const pid = idAt(ib, r * c.top + m - 1);
                if (v > pv or (v == pv and id <= pid)) return "top-k output not sorted with deterministic tie-break";
            }
        };
        return null;
    }
    pub fn kernel(c: *HeadTopkCase, name: []const u8) g.Kernel {
        const vt = &struct {
            const v = g.hooks(HeadTopkCase);
        }.v;
        return .{
            .spec = .{
                .name = name,
                .accum = .none,
                .depth = depthZero,
                .out = .raw,
                .served = switch (c.mode) {
                    .q8_head => &head_q8_shapes,
                    .q6_nax_head => &head_q6_shapes,
                    .p2_only => &p2_shapes,
                },
            },
            .ctx = c,
            .vt = vt,
            .control = switch (c.control) {
                .production => null,
                .bad_topk_nan => .nonfinite,
                .bad_tie, .bad_nax_tie => .shapes,
            },
        };
    }
};
