//! Contract suite for Qwen4 Metal Q8 quantization and decode/verify projection kernels (Gates 1-4 + planted controls).
const std = @import("std");
const mtl = @import("metal");
const ct = @import("contract");
const family = @import("qwen4").family;
const rig = @import("rig.zig");

const g = ct.gates;
const spec = ct.spec;
const rows_mod = ct.rows;
const n_inj: usize = 4;

const QuantArgs = extern struct { n: u32, k: u32 };
const Args = extern struct { rows: u32, n: u32, k: u32, ldy: u32, col_off: u32, act_mode: u32 = 0, streams: u32 = 1, pad0: u32 = 0 };
const HcDownArgs = extern struct { rows: u32, n_down: u32, n_inj: u32, k: u32, ldy_down: u32, ldy_inj: u32, streams: u32, pad0: u32 = 0 };
const HcUpArgs = extern struct { rows: u32, hidden: u32, k: u32, streams: u32 };

const Variant = enum { gemv_r1, gemv_r8, gemv_r8_eq, ksplit_r1, ksplit_r8, ksplit_r8_eq, hc_down_r1, gu_swiglu_r1, hc_up_r1 };
const Control = enum { production, bad_nan, bad_inf, bad_repeat, bad_sums };

fn depthK(s: spec.Shape) usize {
    return s.k;
}
fn depthZero(_: spec.Shape) usize {
    return 0;
}

const quant_shapes = [_]spec.Shape{ .{ .rows = 1, .n = 16, .k = 256 }, .{ .rows = 1, .n = 64, .k = 1024 } };
const gemv_r1_shapes = [_]spec.Shape{ .{ .rows = 1, .n = 64, .k = 512 }, .{ .rows = 1, .n = 128, .k = 1024 } };
const gemv_r8_shapes = [_]spec.Shape{ .{ .rows = 8, .n = 64, .k = 512 }, .{ .rows = 5, .n = 128, .k = 1024 } };
const gemv_eq_shapes = [_]spec.Shape{ .{ .rows = 1, .n = 64, .k = 512 }, .{ .rows = 5, .n = 70, .k = 512 }, .{ .rows = 8, .n = 128, .k = 1024 }, .{ .rows = 12, .n = 64, .k = 512 } };
const ksplit_r1_shapes = [_]spec.Shape{ .{ .rows = 1, .n = 64, .k = 1024 }, .{ .rows = 1, .n = 128, .k = 1024 } };
const ksplit_r8_shapes = [_]spec.Shape{ .{ .rows = 8, .n = 64, .k = 1024 }, .{ .rows = 5, .n = 128, .k = 2048 } };
const ksplit_eq_shapes = [_]spec.Shape{ .{ .rows = 1, .n = 64, .k = 1024 }, .{ .rows = 5, .n = 64, .k = 1024 }, .{ .rows = 8, .n = 128, .k = 1024 }, .{ .rows = 12, .n = 64, .k = 1024 } };
const hc_down_shapes = [_]spec.Shape{ .{ .rows = 1, .n = 64, .k = 1024 }, .{ .rows = 1, .n = 256, .k = 1024 } };
const hc_up_shapes = [_]spec.Shape{ .{ .rows = 1, .n = 64, .k = 256 }, .{ .rows = 1, .n = 128, .k = 256 } };

fn replaceMust(a: std.mem.Allocator, text: []const u8, old: []const u8, new: []const u8) ![]u8 {
    if (std.mem.indexOf(u8, text, old) == null) return error.Qwen4ContractSourceChanged;
    return std.mem.replaceOwned(u8, a, text, old, new);
}

fn sourceFor(a: std.mem.Allocator, control: Control) ![]u8 {
    const base = family.metal_q8.source;
    return switch (control) {
        .production => a.dupe(u8, base),
        .bad_nan => replaceMust(
            a,
            base,
            "    const float sc = has_nan ? NAN : (has_inf ? INFINITY : (am > 0.0f ? (am / 127.0f) : 0.0f));\n" ++
                "    const float inv = (!has_nan && !has_inf && am > 0.0f) ? (127.0f / am) : 0.0f;\n" ++
                "    const int q0 = has_nan ? 1 : (has_inf ? (isinf(w0) ? (w0 > 0.0f ? 127 : -127) : 0) : int(clamp(rint(w0 * inv), -127.0f, 127.0f)));\n" ++
                "    const int q1 = has_nan ? 1 : (has_inf ? (isinf(w1) ? (w1 > 0.0f ? 127 : -127) : 0) : int(clamp(rint(w1 * inv), -127.0f, 127.0f)));",
            "    const float sc = am > 0.0f ? (am / 127.0f) : 0.0f;\n" ++
                "    const float inv = am > 0.0f ? (127.0f / am) : 0.0f;\n" ++
                "    const int q0 = int(clamp(rint(w0 * inv), -127.0f, 127.0f));\n" ++
                "    const int q1 = int(clamp(rint(w1 * inv), -127.0f, 127.0f));",
        ),
        .bad_inf => replaceMust(a, base, "return (isinf(s) && d == 0.0f && !any(w0 != 0.0f) && !any(w1 != 0.0f)) ? 0.0f : (d * s);", "return d * s;"),
        .bad_repeat => replaceMust(a, base, "Y[ulong(base + r) * a.ldy + a.col_off + j] = q4_q8_post(v, a.act_mode, a.streams);", "Y[ulong(base + r) * a.ldy + a.col_off + j] = q4_q8_post(v + float(a.pad0), a.act_mode, a.streams);"),
        .bad_sums => blk: {
            const s1 = try replaceMust(a, base, "acc[r] += q4_q8_scaled_dot8(wa0, wa1, sa, xv);", "acc[r] = float(bfloat(acc[r] + q4_q8_scaled_dot8(wa0, wa1, sa, xv)));");
            defer a.free(s1);
            break :blk try replaceMust(a, s1, "acc[r] += q4_q8_scaled_dot8(wb0, wb1, sb, xv);", "acc[r] = float(bfloat(acc[r] + q4_q8_scaled_dot8(wb0, wb1, sb, xv)));");
        },
    };
}

fn rintF32(x: f32) f32 {
    const f = @floor(x);
    const diff = x - f;
    if (diff > 0.5) return f + 1.0;
    if (diff < 0.5) return f;
    return if ((@as(i64, @intFromFloat(f)) & 1) != 0) f + 1.0 else f;
}

fn quantGroup(w_row: []const u16, g_idx: usize, q_out: *[64]i8) f32 {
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

fn dotRow(x_row: []const u16, w_row: []const u16, k: usize, raw_bf16: bool) struct { sum: f64, mag: f64 } {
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
        const sc64: f64 = quantGroup(w_row, g_idx, &qs);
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

fn bfRound(x: f64) f64 {
    return spec.fromBf16(spec.toBf16(@floatCast(x)));
}

fn postAct(x: f64, act_mode: u32, streams: u32) f64 {
    if (act_mode == 0) return x;
    const divided = bfRound(bfRound(x) / @as(f64, @floatFromInt(streams)));
    const e = @exp(-@abs(divided));
    if (act_mode == 2) return 2.0 * bfRound((if (divided < 0.0) e else 1.0) / (1.0 + e));
    return (if (divided < 0.0) divided * e else divided) / (1.0 + e);
}

fn randNonZeroBf16(rng: std.Random) u16 {
    const mag = 0.125 + rng.float(f32) * 0.375;
    return spec.toBf16(if (rng.boolean()) mag else -mag);
}

fn encodeQuant(e: mtl.ComputeEncoder, qpipe: mtl.Pipeline, w_ref: rig.Ref, wq_ref: rig.Ref, sc_ref: rig.Ref, n: usize, k: usize) void {
    const qargs: QuantArgs = .{ .n = @intCast(n), .k = @intCast(k) };
    e.setPipeline(qpipe);
    e.setBuffer(w_ref.buf, w_ref.off, 0);
    e.setBuffer(wq_ref.buf, wq_ref.off, 1);
    e.setBuffer(sc_ref.buf, sc_ref.off, 2);
    e.setBytes(std.mem.asBytes(&qargs), 3);
    e.dispatchGroups(.{ .width = k / 64, .height = n, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
}

fn encodeLinearR1(e: mtl.ComputeEncoder, pipe: mtl.Pipeline, x_ref: rig.Ref, wq_ref: rig.Ref, sc_ref: rig.Ref, y_ref: rig.Ref, s: spec.Shape, is_ks: bool, pad0: u32) void {
    e.setPipeline(pipe);
    for (0..s.rows) |r| {
        const args: Args = .{ .rows = 1, .n = @intCast(s.n), .k = @intCast(s.k), .ldy = @intCast(s.n), .col_off = 0, .pad0 = pad0 };
        e.setBuffer(x_ref.buf, x_ref.off + r * s.k * 2, 0);
        e.setBuffer(wq_ref.buf, wq_ref.off, 1);
        e.setBuffer(sc_ref.buf, sc_ref.off, 2);
        e.setBuffer(y_ref.buf, y_ref.off + r * s.n * 2, 3);
        e.setBytes(std.mem.asBytes(&args), 4);
        e.dispatchGroups(.{ .width = if (is_ks) s.n else (s.n + 7) / 8, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    }
}

const QuantCase = struct {
    a: std.mem.Allocator,
    rig: rig.Rig,
    pipe: mtl.Pipeline,
    shape: spec.Shape = quant_shapes[0],
    w_host: std.ArrayList(u16) = .empty,
    w_ref: rig.Ref = undefined,
    wq_ref: rig.Ref = undefined,
    sc_ref: rig.Ref = undefined,

    fn deinit(c: *QuantCase) void {
        c.w_host.deinit(c.a);
        c.rig.deinit();
        c.pipe.deinit();
    }

    pub fn prepare(c: *QuantCase, s: spec.Shape, fill: g.Fill, seed: u64) !bool {
        c.rig.reset();
        c.shape = s;
        c.w_host.clearRetainingCapacity();
        try c.w_host.resize(c.a, s.n * s.k);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (c.w_host.items) |*v| v.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 2.0);
        if (fill == .nonfinite) {
            c.w_host.items[1 * s.k] = spec.toBf16(std.math.nan(f32));
            c.w_host.items[2 * s.k] = spec.toBf16(std.math.inf(f32));
            c.w_host.items[3 * s.k] = spec.toBf16(-std.math.inf(f32));
            @memset(c.w_host.items[4 * s.k ..][0..64], 0);
        }
        c.w_ref = try c.rig.input(std.mem.sliceAsBytes(c.w_host.items));
        c.wq_ref = try c.rig.output(s.n * s.k);
        c.sc_ref = try c.rig.output(s.n * (s.k / 64) * 4);
        return true;
    }

    pub fn run(c: *QuantCase) !void {
        const pass = c.rig.begin();
        encodeQuant(pass.e, c.pipe, c.w_ref, c.wq_ref, c.sc_ref, c.shape.n, c.shape.k);
        try c.rig.finish(pass);
    }

    pub fn count(c: *QuantCase) usize {
        return c.shape.n * (c.shape.k / 64);
    }

    pub fn reference(_: *QuantCase, _: []f64, _: []f64) !void {}

    pub fn check(c: *QuantCase, _: g.Gate) !?[]const u8 {
        const n = c.shape.n;
        const k = c.shape.k;
        const groups = k / 64;
        const wq_bytes = c.rig.bytes(c.wq_ref, n * k);
        const sc_bytes = c.rig.bytes(c.sc_ref, n * groups * 4);
        for (0..n) |row| for (0..groups) |gr| {
            var want_q: [64]i8 = undefined;
            const want_s = quantGroup(c.w_host.items[row * k ..][0..k], gr, &want_q);
            const got_s: f32 = @bitCast(std.mem.readInt(u32, sc_bytes[(row * groups + gr) * 4 ..][0..4], .little));
            if (spec.classOf(got_s) != spec.classOf(want_s)) return "quant scale nonfinite class mismatch";
            if (std.math.isFinite(want_s) and @abs(got_s - want_s) > @abs(want_s) * 1e-6 + 1e-30) return "quant scale value mismatch";
            for (0..64) |i| {
                const got_q: i8 = @bitCast(wq_bytes[row * k + gr * 64 + i]);
                if (!std.math.isFinite(want_s)) {
                    if (got_q != want_q[i]) return "quant nonfinite code mismatch";
                } else if (@abs(@as(i32, got_q) - @as(i32, want_q[i])) > 1) return "quant int8 code mismatch";
            }
        };
        return null;
    }

    fn kernel(c: *QuantCase, name: []const u8) g.Kernel {
        const vt = &struct {
            const v = g.hooks(QuantCase);
        }.v;
        return .{ .spec = .{ .name = name, .accum = .none, .depth = depthZero, .out = .raw, .served = &quant_shapes }, .ctx = c, .vt = vt };
    }
};

const ProjCase = struct {
    a: std.mem.Allocator,
    rig: rig.Rig,
    qpipe: mtl.Pipeline,
    pipe: mtl.Pipeline,
    r1_pipe: ?mtl.Pipeline = null,
    variant: Variant,
    control: Control,
    shape: spec.Shape = gemv_r8_shapes[0],
    fill: g.Fill = .random,
    run_id: u32 = 0,
    x_host: std.ArrayList(u16) = .empty,
    w_host: std.ArrayList(u16) = .empty,
    w2_host: std.ArrayList(u16) = .empty,
    normed_host: std.ArrayList(u16) = .empty,
    in_r: [4]rig.Ref = undefined,
    scr_r: [5]rig.Ref = undefined,
    out_r: [2]rig.Ref = undefined,

    fn deinit(c: *ProjCase) void {
        inline for (.{ "normed_host", "w2_host", "w_host", "x_host" }) |f| @field(c, f).deinit(c.a);
        c.rig.deinit();
        if (c.r1_pipe) |p| p.deinit();
        c.pipe.deinit();
        c.qpipe.deinit();
    }

    pub fn prepare(c: *ProjCase, s: spec.Shape, fill: g.Fill, seed: u64) !bool {
        c.rig.reset();
        c.shape = s;
        c.fill = fill;
        c.run_id = 0;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        inline for (.{ "x_host", "w_host", "w2_host", "normed_host" }) |f| @field(c, f).clearRetainingCapacity();
        const w_rows = if (c.variant == .hc_up_r1) 4 * s.n else s.n;
        try c.x_host.resize(c.a, s.rows * s.k);
        try c.w_host.resize(c.a, w_rows * s.k);
        for (c.x_host.items) |*v| v.* = randNonZeroBf16(rng);
        for (c.w_host.items) |*v| v.* = randNonZeroBf16(rng);
        if (c.variant == .hc_down_r1 or c.variant == .gu_swiglu_r1) {
            try c.w2_host.resize(c.a, (if (c.variant == .hc_down_r1) n_inj else s.n) * s.k);
            for (c.w2_host.items) |*v| v.* = randNonZeroBf16(rng);
        }
        if (c.variant == .hc_up_r1) {
            try c.normed_host.resize(c.a, s.rows * 4 * s.n);
            for (c.normed_host.items) |*v| v.* = randNonZeroBf16(rng);
        }
        if (fill == .stress) {
            const half_k = s.k / 2;
            @memset(c.w_host.items, spec.toBf16(1.0));
            for (0..s.rows) |r| for (0..half_k) |i| {
                // Exact BF16: 32 terms of +1.0 plus cancelling +-512.0 halves -> exact 32.0 in f32, 0.0 in f16/bf16.
                c.x_host.items[r * s.k + i] = spec.toBf16(if (i < 32) 1.0 else 512.0);
                c.x_host.items[r * s.k + half_k + i] = spec.toBf16(if (i < 32) 0.0 else -512.0);
            };
        } else if (fill == .nonfinite) {
            const nan_b = spec.toBf16(std.math.nan(f32));
            const inf_b = spec.toBf16(std.math.inf(f32));
            const ninf_b = spec.toBf16(-std.math.inf(f32));
            // Row 0: NaN in X; rows 1..3: +1/-1/0 at X[r,0]; row 4: +Inf X. W[1,0]=NaN, W[2,0]=+Inf (Ash repros).
            c.x_host.items[0] = nan_b;
            if (s.rows > 1) c.x_host.items[1 * s.k] = spec.toBf16(1.0);
            if (s.rows > 2) c.x_host.items[2 * s.k] = spec.toBf16(-1.0);
            if (s.rows > 3) c.x_host.items[3 * s.k] = spec.toBf16(0.0);
            if (s.rows > 4) c.x_host.items[4 * s.k] = inf_b;
            c.w_host.items[1 * s.k] = nan_b;
            c.w_host.items[2 * s.k] = inf_b;
            if (c.variant == .hc_down_r1) {
                c.w2_host.items[1 * s.k] = nan_b;
                c.w2_host.items[2 * s.k] = inf_b;
            } else if (c.variant == .hc_up_r1) {
                if (s.rows > 1) c.normed_host.items[1 * 4 * s.n + 3] = inf_b;
                if (s.rows > 2) c.normed_host.items[2 * 4 * s.n + 3] = ninf_b;
            }
        }
        c.in_r[0] = try c.rig.input(std.mem.sliceAsBytes(c.x_host.items));
        c.in_r[1] = try c.rig.input(std.mem.sliceAsBytes(c.w_host.items));
        c.scr_r[0] = try c.rig.scratch(w_rows * s.k);
        c.scr_r[1] = try c.rig.scratch(w_rows * (s.k / 64) * 4);
        if (c.variant == .hc_down_r1 or c.variant == .gu_swiglu_r1) {
            const n2 = if (c.variant == .hc_down_r1) n_inj else s.n;
            c.in_r[2] = try c.rig.input(std.mem.sliceAsBytes(c.w2_host.items));
            c.scr_r[2] = try c.rig.scratch(n2 * s.k);
            c.scr_r[3] = try c.rig.scratch(n2 * (s.k / 64) * 4);
        }
        if (c.variant == .hc_up_r1) c.in_r[3] = try c.rig.input(std.mem.sliceAsBytes(c.normed_host.items));
        c.out_r[0] = try c.rig.output(s.rows * s.n * 2);
        if (c.variant == .hc_down_r1) c.out_r[1] = try c.rig.output(s.rows * n_inj * 2);
        if (c.variant == .gemv_r8_eq or c.variant == .ksplit_r8_eq) c.scr_r[4] = try c.rig.scratch(s.rows * s.n * 2);
        return true;
    }

    pub fn run(c: *ProjCase) !void {
        const pass = c.rig.begin();
        const e = pass.e;
        const s = c.shape;
        encodeQuant(e, c.qpipe, c.in_r[1], c.scr_r[0], c.scr_r[1], if (c.variant == .hc_up_r1) 4 * s.n else s.n, s.k);
        if (c.variant == .hc_down_r1 or c.variant == .gu_swiglu_r1) {
            encodeQuant(e, c.qpipe, c.in_r[2], c.scr_r[2], c.scr_r[3], if (c.variant == .hc_down_r1) n_inj else s.n, s.k);
        }
        e.barrier();
        const pad0 = if (c.control == .bad_repeat) c.run_id else 0;
        c.run_id +%= 1;
        switch (c.variant) {
            .gemv_r1, .ksplit_r1 => encodeLinearR1(e, c.pipe, c.in_r[0], c.scr_r[0], c.scr_r[1], c.out_r[0], s, c.variant == .ksplit_r1, pad0),
            .gemv_r8, .gemv_r8_eq, .ksplit_r8, .ksplit_r8_eq => {
                const is_ks = c.variant == .ksplit_r8 or c.variant == .ksplit_r8_eq;
                const args: Args = .{ .rows = @intCast(s.rows), .n = @intCast(s.n), .k = @intCast(s.k), .ldy = @intCast(s.n), .col_off = 0, .pad0 = pad0 };
                e.setPipeline(c.pipe);
                e.setBuffer(c.in_r[0].buf, c.in_r[0].off, 0);
                e.setBuffer(c.scr_r[0].buf, c.scr_r[0].off, 1);
                e.setBuffer(c.scr_r[1].buf, c.scr_r[1].off, 2);
                e.setBuffer(c.out_r[0].buf, c.out_r[0].off, 3);
                e.setBytes(std.mem.asBytes(&args), 4);
                e.dispatchGroups(.{ .width = if (is_ks) s.n else (s.n + 1) / 2, .height = 1, .depth = 1 }, .{ .width = if (is_ks) 128 else 64, .height = 1, .depth = 1 });
            },
            .hc_down_r1 => {
                e.setPipeline(c.pipe);
                for (0..s.rows) |r| {
                    const args: HcDownArgs = .{ .rows = 1, .n_down = @intCast(s.n), .n_inj = n_inj, .k = @intCast(s.k), .ldy_down = @intCast(s.n), .ldy_inj = n_inj, .streams = 4 };
                    e.setBuffer(c.in_r[0].buf, c.in_r[0].off + r * s.k * 2, 0);
                    for (0..4) |bi| e.setBuffer(c.scr_r[bi].buf, c.scr_r[bi].off, bi + 1);
                    e.setBuffer(c.out_r[0].buf, c.out_r[0].off + r * s.n * 2, 5);
                    e.setBuffer(c.out_r[1].buf, c.out_r[1].off + r * n_inj * 2, 6);
                    e.setBytes(std.mem.asBytes(&args), 7);
                    e.dispatchGroups(.{ .width = s.n + n_inj, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                }
            },
            .gu_swiglu_r1 => {
                e.setPipeline(c.pipe);
                for (0..s.rows) |r| {
                    const args: Args = .{ .rows = 1, .n = @intCast(s.n), .k = @intCast(s.k), .ldy = @intCast(s.n), .col_off = 0 };
                    e.setBuffer(c.in_r[0].buf, c.in_r[0].off + r * s.k * 2, 0);
                    for (0..4) |bi| e.setBuffer(c.scr_r[bi].buf, c.scr_r[bi].off, bi + 1);
                    e.setBuffer(c.out_r[0].buf, c.out_r[0].off + r * s.n * 2, 5);
                    e.setBytes(std.mem.asBytes(&args), 6);
                    e.dispatchGroups(.{ .width = s.n, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                }
            },
            .hc_up_r1 => {
                e.setPipeline(c.pipe);
                for (0..s.rows) |r| {
                    const args: HcUpArgs = .{ .rows = 1, .hidden = @intCast(s.n), .k = @intCast(s.k), .streams = 4 };
                    e.setBuffer(c.in_r[0].buf, c.in_r[0].off + r * s.k * 2, 0);
                    e.setBuffer(c.scr_r[0].buf, c.scr_r[0].off, 1);
                    e.setBuffer(c.scr_r[1].buf, c.scr_r[1].off, 2);
                    e.setBuffer(c.in_r[3].buf, c.in_r[3].off + r * 4 * s.n * 2, 3);
                    e.setBuffer(c.out_r[0].buf, c.out_r[0].off + r * s.n * 2, 4);
                    e.setBytes(std.mem.asBytes(&args), 5);
                    e.dispatchGroups(.{ .width = (s.n + 7) / 8, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                }
            },
        }
        try c.rig.finish(pass);
    }

    pub fn replaced(c: *ProjCase) ![]const u8 {
        const pass = c.rig.begin();
        encodeLinearR1(pass.e, c.r1_pipe.?, c.in_r[0], c.scr_r[0], c.scr_r[1], c.scr_r[4], c.shape, c.variant == .ksplit_r8_eq, 0);
        try c.rig.finish(pass);
        return c.rig.bytes(c.scr_r[4], c.shape.rows * c.shape.n * 2);
    }

    pub fn count(c: *ProjCase) usize {
        return c.shape.rows * (c.shape.n + if (c.variant == .hc_down_r1) n_inj else 0);
    }

    pub fn reference(c: *ProjCase, want: []f64, mag: []f64) !void {
        const rows = c.shape.rows;
        const n = c.shape.n;
        const k = c.shape.k;
        const raw = c.fill == .nonfinite;
        for (0..rows) |r| {
            const xr = c.x_host.items[r * k ..][0..k];
            switch (c.variant) {
                .hc_down_r1 => {
                    for (0..n) |j| {
                        const d = dotRow(xr, c.w_host.items[j * k ..][0..k], k, raw);
                        want[r * n + j] = postAct(d.sum, 1, 4);
                        mag[r * n + j] = @abs(want[r * n + j]) + d.mag;
                    }
                    for (0..n_inj) |j| {
                        const d = dotRow(xr, c.w2_host.items[j * k ..][0..k], k, raw);
                        want[rows * n + r * n_inj + j] = postAct(d.sum, 2, 4);
                        mag[rows * n + r * n_inj + j] = @abs(want[rows * n + r * n_inj + j]) + d.mag;
                    }
                },
                .gu_swiglu_r1 => for (0..n) |j| {
                    const dg = dotRow(xr, c.w_host.items[j * k ..][0..k], k, raw);
                    const du = dotRow(xr, c.w2_host.items[j * k ..][0..k], k, raw);
                    const g_bf = bfRound(dg.sum);
                    const e = @exp(-@abs(g_bf));
                    want[r * n + j] = bfRound((if (g_bf < 0.0) g_bf * e else g_bf) / (1.0 + e)) * bfRound(du.sum);
                    mag[r * n + j] = @abs(want[r * n + j]) + dg.mag + du.mag;
                },
                .hc_up_r1 => {
                    const nr = c.normed_host.items[r * 4 * n ..][0 .. 4 * n];
                    for (0..n) |d| {
                        var tot: f64 = 0.0;
                        var mg: f64 = 0.0;
                        for (0..4) |st| {
                            const u = dotRow(xr, c.w_host.items[(st * n + d) * k ..][0..k], k, raw);
                            const term = bfRound(bfRound(1.0 / (1.0 + @exp(-bfRound(u.sum)))) * @as(f64, spec.fromBf16(nr[st * n + d])));
                            tot += term;
                            mg += @abs(term);
                        }
                        want[r * n + d] = tot * 0.25;
                        mag[r * n + d] = mg * 0.25 + @abs(want[r * n + d]);
                    }
                },
                else => for (0..n) |j| {
                    const d = dotRow(xr, c.w_host.items[j * k ..][0..k], k, raw);
                    want[r * n + j] = d.sum;
                    mag[r * n + j] = d.mag;
                },
            }
        }
    }

    pub fn simulate(c: *ProjCase, acc: spec.Accum, order: rows_mod.Order, out: []f64) !void {
        const k = c.shape.k;
        const terms = try c.a.alloc(f64, k);
        defer c.a.free(terms);
        for (0..c.shape.rows) |r| for (0..c.shape.n) |j| {
            const xr = c.x_host.items[r * k ..][0..k];
            const wr = c.w_host.items[j * k ..][0..k];
            var g_idx: usize = 0;
            while (g_idx * 64 < k) : (g_idx += 1) {
                var qs: [64]i8 = undefined;
                const sc64: f64 = quantGroup(wr, g_idx, &qs);
                for (0..64) |i| terms[g_idx * 64 + i] = (@as(f64, @floatFromInt(qs[i])) * @as(f64, spec.fromBf16(xr[g_idx * 64 + i]))) * sc64;
            }
            out[r * c.shape.n + j] = rows_mod.sumIn(acc, order, terms);
        };
    }

    fn kernel(c: *ProjCase, name: []const u8) g.Kernel {
        const vt = &struct {
            const v = g.hooks(ProjCase);
        }.v;
        const has_sums = c.variant == .gemv_r1 or c.variant == .gemv_r8 or c.variant == .ksplit_r1 or c.variant == .ksplit_r8;
        const nl = c.variant == .hc_down_r1 or c.variant == .gu_swiglu_r1 or c.variant == .hc_up_r1;
        return .{
            .spec = .{
                .name = name,
                .accum = if (has_sums) .f32 else .none,
                .depth = depthK,
                .ops = if (nl) 8 else 1,
                .mids = if (c.variant == .hc_up_r1) 6 else if (nl) 4 else 0,
                .out = .bf16,
                .replaces = if (c.variant == .gemv_r8_eq) "qwen4_q8_gemv_r1" else if (c.variant == .ksplit_r8_eq) "qwen4_q8_ksplit_r1" else null,
                .served = switch (c.variant) {
                    .gemv_r1 => &gemv_r1_shapes,
                    .gemv_r8 => &gemv_r8_shapes,
                    .gemv_r8_eq => &gemv_eq_shapes,
                    .ksplit_r1, .gu_swiglu_r1 => &ksplit_r1_shapes,
                    .ksplit_r8 => &ksplit_r8_shapes,
                    .ksplit_r8_eq => &ksplit_eq_shapes,
                    .hc_down_r1 => &hc_down_shapes,
                    .hc_up_r1 => &hc_up_shapes,
                },
                .sums = .{ .f16 = 50, .bf16 = 50 },
            },
            .ctx = c,
            .vt = vt,
            .control = switch (c.control) {
                .production => null,
                .bad_nan, .bad_inf => .nonfinite,
                .bad_repeat => .repeat,
                .bad_sums => .sums,
            },
        };
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    quant: ?QuantCase = null,
    cases: [13]ProjCase = undefined,
    made: usize = 0,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, out: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        if (only == null or std.mem.indexOf(u8, "metal Qwen4 q8 quant production", only.?) != null) {
            const lib = try mtl.Library.fromSource(device, family.metal_q8.source, mtl.CompileOptions.mlx());
            defer lib.deinit();
            s.quant = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = try mtl.Pipeline.init(device, lib, "qwen4_q8_quant", false) };
            try out.append(a, s.quant.?.kernel("metal Qwen4 q8 quant production"));
        }
        const Entry = struct { label: []const u8, variant: Variant, control: Control, fn_name: []const u8, r1_name: ?[]const u8 = null };
        const entries = [_]Entry{
            .{ .label = "metal Qwen4 q8 gemv_r1 production", .variant = .gemv_r1, .control = .production, .fn_name = "qwen4_q8_gemv_r1" },
            .{ .label = "metal Qwen4 q8 gemv_r8 production", .variant = .gemv_r8, .control = .production, .fn_name = "qwen4_q8_gemv_r8" },
            .{ .label = "metal Qwen4 q8 gemv_r8 eq_r1", .variant = .gemv_r8_eq, .control = .production, .fn_name = "qwen4_q8_gemv_r8", .r1_name = "qwen4_q8_gemv_r1" },
            .{ .label = "metal Qwen4 q8 ksplit_r1 production", .variant = .ksplit_r1, .control = .production, .fn_name = "qwen4_q8_ksplit_r1" },
            .{ .label = "metal Qwen4 q8 ksplit_r8 production", .variant = .ksplit_r8, .control = .production, .fn_name = "qwen4_q8_ksplit_r8" },
            .{ .label = "metal Qwen4 q8 ksplit_r8 eq_r1", .variant = .ksplit_r8_eq, .control = .production, .fn_name = "qwen4_q8_ksplit_r8", .r1_name = "qwen4_q8_ksplit_r1" },
            .{ .label = "metal Qwen4 q8 hc_down_r1 production", .variant = .hc_down_r1, .control = .production, .fn_name = "qwen4_q8_hc_down_r1" },
            .{ .label = "metal Qwen4 q8 gu_swiglu_r1 production", .variant = .gu_swiglu_r1, .control = .production, .fn_name = "qwen4_q8_gu_swiglu_r1" },
            .{ .label = "metal Qwen4 q8 hc_up_r1 production", .variant = .hc_up_r1, .control = .production, .fn_name = "qwen4_q8_hc_up_r1" },
            .{ .label = "metal Qwen4 q8 gemv_r8 bad_nan", .variant = .gemv_r8, .control = .bad_nan, .fn_name = "qwen4_q8_gemv_r8" },
            .{ .label = "metal Qwen4 q8 gemv_r8 bad_inf", .variant = .gemv_r8, .control = .bad_inf, .fn_name = "qwen4_q8_gemv_r8" },
            .{ .label = "metal Qwen4 q8 gemv_r8 bad_repeat", .variant = .gemv_r8, .control = .bad_repeat, .fn_name = "qwen4_q8_gemv_r8" },
            .{ .label = "metal Qwen4 q8 gemv_r8 bad_sums", .variant = .gemv_r8, .control = .bad_sums, .fn_name = "qwen4_q8_gemv_r8" },
        };
        for (entries) |item| {
            if (only) |needle| if (std.mem.indexOf(u8, item.label, needle) == null) continue;
            const src = try sourceFor(a, item.control);
            defer a.free(src);
            const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
            defer lib.deinit();
            const qpipe = try mtl.Pipeline.init(device, lib, "qwen4_q8_quant", false);
            errdefer qpipe.deinit();
            const pipe = try mtl.Pipeline.init(device, lib, item.fn_name, false);
            errdefer pipe.deinit();
            const r1_pipe = if (item.r1_name) |rn| try mtl.Pipeline.init(device, lib, rn, false) else null;
            const c = &s.cases[s.made];
            c.* = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .qpipe = qpipe, .pipe = pipe, .r1_pipe = r1_pipe, .variant = item.variant, .control = item.control };
            s.made += 1;
            try out.append(a, c.kernel(item.label));
        }
        return s;
    }

    pub fn destroy(s: *Suite) void {
        if (s.quant) |*q| q.deinit();
        for (s.cases[0..s.made]) |*c| c.deinit();
        s.a.destroy(s);
    }
};
