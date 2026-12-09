//! Contract suite for MLX4 group-64 Metal decode/prefill, fused HC/SwiGLU, and NAX16 kernels + row-invariance checks.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const ct = @import("contract");
const rig = @import("rig.zig");
const wo = tf.weight_only;
const mwo = @import("metal_weight_only.zig");

const g = ct.gates;
const spec = ct.spec;
const rows_mod = ct.rows;

const Variant = enum { r1, fast, wide, hc_up_r1, hc_up_fast, gu_swiglu_wide, nax16, nax16_act };
const Control = enum { production, bad_r1_nibble, bad_hc_up_sig, bad_gu_swiglu_up, bad_nax16_bias, bad_nax16_act };

fn depthK(s: spec.Shape) usize {
    return s.k;
}

const r1_shapes = [_]spec.Shape{ .{ .rows = 1, .n = 128, .k = 256 }, .{ .rows = 1, .n = 64, .k = 512 } };
const fast_shapes = [_]spec.Shape{ .{ .rows = 4, .n = 128, .k = 256 }, .{ .rows = 3, .n = 68, .k = 256 } };
const wide_shapes = [_]spec.Shape{ .{ .rows = 1, .n = 64, .k = 256 }, .{ .rows = 3, .n = 48, .k = 256 } };
const hc_r1_shapes = [_]spec.Shape{ .{ .rows = 1, .n = 64, .k = 256 }, .{ .rows = 1, .n = 68, .k = 512 } };
const hc_fast_shapes = [_]spec.Shape{ .{ .rows = 4, .n = 64, .k = 256 }, .{ .rows = 3, .n = 68, .k = 512 } };
const gu_shapes = [_]spec.Shape{ .{ .rows = 1, .n = 64, .k = 256 }, .{ .rows = 4, .n = 48, .k = 512 } };
const nax_shapes = [_]spec.Shape{ .{ .rows = 32, .n = 128, .k = 256 }, .{ .rows = 20, .n = 136, .k = 512 } };
const nax_act_shapes = [_]spec.Shape{ .{ .rows = 32, .n = 128, .k = 256 }, .{ .rows = 20, .n = 64, .k = 512 } };

fn fillWeights(w: []u8, s: []u16, b: []u16, fill: g.Fill, salt: usize) void {
    if (fill == .stress) {
        @memset(w, 0x11);
        for (s) |*sv| sv.* = spec.toBf16(1.0);
        for (b) |*bv| bv.* = spec.toBf16(0.0);
    } else if (fill == .nonfinite) {
        @memset(w, 0x35);
        for (s) |*sv| sv.* = spec.toBf16(0.125);
        for (b) |*bv| bv.* = spec.toBf16(0.0625);
    } else {
        for (w, 0..) |*byte, bi| byte.* = @truncate((bi * (37 + salt * 6) + 13 + salt * 19) & 255);
        for (s, 0..) |*sv, gi| sv.* = spec.toBf16((@as(f32, @floatFromInt((gi + salt) % 7)) + 1.0) * 0.03125);
        for (b, 0..) |*bv, gi| bv.* = spec.toBf16((@as(f32, @floatFromInt((gi + salt * 3) % 9)) - 4.0) * 0.0625);
    }
}

fn dequantQ4(w: []const u8, s: []const u16, b: []const u16, k: usize, col: usize, kk: usize) f64 {
    const ng = k / 64;
    const byte = w[col * (k / 2) + (kk >> 1)];
    const q: f64 = @floatFromInt(if ((kk & 1) == 0) (byte & 15) else (byte >> 4));
    const gi = col * ng + (kk >> 6);
    return q * @as(f64, spec.fromBf16(s[gi])) + @as(f64, spec.fromBf16(b[gi]));
}

fn postRef(x: f64, act_mode: u32, streams: f64) f64 {
    const xb: f64 = spec.fromBf16(spec.toBf16(@floatCast(x)));
    const divided: f64 = spec.fromBf16(spec.toBf16(@floatCast(xb / streams)));
    const e = @exp(-@abs(divided));
    if (act_mode == 2) {
        const sig: f64 = spec.fromBf16(spec.toBf16(@floatCast((if (divided < 0) e else 1.0) / (1.0 + e))));
        return 2.0 * sig;
    }
    return (if (divided < 0) divided * e else divided) / (1.0 + e);
}

const Mlx4Case = struct {
    a: std.mem.Allocator,
    rig: rig.Rig,
    pipe: mtl.Pipeline,
    variant: Variant,
    control: Control,
    shape: spec.Shape = r1_shapes[0],
    x_bf: std.ArrayList(u16) = .empty,
    w_q4: std.ArrayList(u8) = .empty,
    s_bf: std.ArrayList(u16) = .empty,
    b_bf: std.ArrayList(u16) = .empty,
    aux_bf: std.ArrayList(u16) = .empty,
    w2_q4: std.ArrayList(u8) = .empty,
    s2_bf: std.ArrayList(u16) = .empty,
    b2_bf: std.ArrayList(u16) = .empty,
    x_r: rig.Ref = undefined,
    w_r: rig.Ref = undefined,
    s_r: rig.Ref = undefined,
    b_r: rig.Ref = undefined,
    aux_r: rig.Ref = undefined,
    w2_r: rig.Ref = undefined,
    s2_r: rig.Ref = undefined,
    b2_r: rig.Ref = undefined,
    o_r: rig.Ref = undefined,

    fn deinit(c: *Mlx4Case) void {
        c.b2_bf.deinit(c.a);
        c.s2_bf.deinit(c.a);
        c.w2_q4.deinit(c.a);
        c.aux_bf.deinit(c.a);
        c.b_bf.deinit(c.a);
        c.s_bf.deinit(c.a);
        c.w_q4.deinit(c.a);
        c.x_bf.deinit(c.a);
        c.rig.deinit();
        c.pipe.deinit();
    }

    fn isHcUp(v: Variant) bool {
        return v == .hc_up_r1 or v == .hc_up_fast;
    }

    fn actMode(c: *const Mlx4Case) u32 {
        return if (c.variant == .nax16_act) (if (c.shape.n == 128) @as(u32, 1) else 2) else 0;
    }

    pub fn prepare(c: *Mlx4Case, s: spec.Shape, fill: g.Fill, seed: u64) !bool {
        c.rig.reset();
        c.shape = s;
        const rows = s.rows;
        const n = s.n;
        const k = s.k;
        const ng = k / 64;
        const w_cols = if (isHcUp(c.variant)) n * 4 else n;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();

        c.w_q4.clearRetainingCapacity();
        try c.w_q4.resize(c.a, w_cols * (k / 2));
        c.s_bf.clearRetainingCapacity();
        try c.s_bf.resize(c.a, w_cols * ng);
        c.b_bf.clearRetainingCapacity();
        try c.b_bf.resize(c.a, w_cols * ng);
        fillWeights(c.w_q4.items, c.s_bf.items, c.b_bf.items, fill, 0);

        c.x_bf.clearRetainingCapacity();
        try c.x_bf.resize(c.a, rows * k);
        if (fill == .stress) {
            @memset(c.x_bf.items, spec.toBf16(0.0));
            for (0..rows) |r| {
                c.x_bf.items[r * k + 0] = spec.toBf16(65536.0);
                c.x_bf.items[r * k + 32] = spec.toBf16(0.5);
                c.x_bf.items[r * k + 64] = spec.toBf16(-65536.0);
            }
        } else {
            for (c.x_bf.items) |*xv| xv.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
            if (fill == .nonfinite) {
                c.x_bf.items[0] = 0x7fc0; // NaN
                if (!isHcUp(c.variant) and c.variant != .nax16_act) {
                    if (rows >= 2) c.x_bf.items[1 * k + 0] = 0x7f80; // +Inf
                    if (rows >= 3) c.x_bf.items[2 * k + 0] = 0xff80; // -Inf
                } else if (c.variant == .nax16_act and c.actMode() == 1 and rows >= 2) {
                    c.x_bf.items[1 * k + 0] = 0x7f80; // +Inf through SiLU
                }
            }
        }

        c.x_r = try c.rig.input(std.mem.sliceAsBytes(c.x_bf.items));
        c.w_r = try c.rig.input(c.w_q4.items);
        c.s_r = try c.rig.input(std.mem.sliceAsBytes(c.s_bf.items));
        c.b_r = try c.rig.input(std.mem.sliceAsBytes(c.b_bf.items));

        if (isHcUp(c.variant)) {
            c.aux_bf.clearRetainingCapacity();
            try c.aux_bf.resize(c.a, rows * w_cols);
            for (c.aux_bf.items) |*nv| nv.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
            if (fill == .nonfinite and rows >= 2) c.aux_bf.items[w_cols + 3] = 0x7f80;
            c.aux_r = try c.rig.input(std.mem.sliceAsBytes(c.aux_bf.items));
        } else if (c.variant == .gu_swiglu_wide) {
            c.w2_q4.clearRetainingCapacity();
            try c.w2_q4.resize(c.a, n * (k / 2));
            c.s2_bf.clearRetainingCapacity();
            try c.s2_bf.resize(c.a, n * ng);
            c.b2_bf.clearRetainingCapacity();
            try c.b2_bf.resize(c.a, n * ng);
            fillWeights(c.w2_q4.items, c.s2_bf.items, c.b2_bf.items, fill, 1);
            c.w2_r = try c.rig.input(c.w2_q4.items);
            c.s2_r = try c.rig.input(std.mem.sliceAsBytes(c.s2_bf.items));
            c.b2_r = try c.rig.input(std.mem.sliceAsBytes(c.b2_bf.items));
        }
        c.o_r = try c.rig.output(rows * n * 2);
        return true;
    }

    pub fn run(c: *Mlx4Case) !void {
        const pass = c.rig.begin();
        const e = pass.e;
        const n = c.shape.n;
        const rows = c.shape.rows;
        const w_cols = if (isHcUp(c.variant)) n * 4 else n;
        const p: wo.Params = .{
            .rows = @intCast(rows),
            .n = @intCast(w_cols),
            .k = @intCast(c.shape.k),
            .format = .mlx4,
            .group = 64,
            .scale_kind = .bf16,
        };
        e.setPipeline(c.pipe);
        e.setBuffer(c.x_r.buf, c.x_r.off, 0);
        e.setBuffer(c.w_r.buf, c.w_r.off, 1);
        e.setBuffer(c.s_r.buf, c.s_r.off, 2);
        e.setBuffer(c.b_r.buf, c.b_r.off, 3);
        if (isHcUp(c.variant)) {
            const cfg_v = [4]u32{ @intCast(n), 4, 0, 0 };
            e.setBuffer(c.aux_r.buf, c.aux_r.off, 4);
            e.setBuffer(c.o_r.buf, c.o_r.off, 5);
            e.setBytes(std.mem.asBytes(&p), 6);
            e.setBytes(std.mem.asBytes(&cfg_v), 7);
            if (c.variant == .hc_up_r1) {
                var p1 = p;
                p1.rows = 1;
                e.setBytes(std.mem.asBytes(&p1), 6);
                for (0..rows) |r| {
                    e.setBuffer(c.x_r.buf, c.x_r.off + r * c.shape.k * 2, 0);
                    e.setBuffer(c.aux_r.buf, c.aux_r.off + r * w_cols * 2, 4);
                    e.setBuffer(c.o_r.buf, c.o_r.off + r * n * 2, 5);
                    e.dispatchGroups(.{ .width = (n + 7) / 8, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                }
            } else {
                e.dispatchGroups(.{ .width = (n + 3) / 4, .height = (rows + 3) / 4, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            }
        } else if (c.variant == .gu_swiglu_wide) {
            e.setBuffer(c.w2_r.buf, c.w2_r.off, 4);
            e.setBuffer(c.s2_r.buf, c.s2_r.off, 5);
            e.setBuffer(c.b2_r.buf, c.b2_r.off, 6);
            e.setBuffer(c.o_r.buf, c.o_r.off, 7);
            e.setBytes(std.mem.asBytes(&p), 8);
            e.dispatchGroups(.{ .width = n, .height = (rows + 3) / 4, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        } else {
            const layout = [4]u32{ @intCast(n), 0, c.actMode(), if (c.variant == .nax16_act) 4 else 1 };
            e.setBuffer(c.o_r.buf, c.o_r.off, 4);
            e.setBytes(std.mem.asBytes(&p), 5);
            e.setBytes(std.mem.asBytes(&layout), 6);
            switch (c.variant) {
                .r1 => {
                    var p1 = p;
                    p1.rows = 1;
                    e.setBytes(std.mem.asBytes(&p1), 5);
                    for (0..rows) |r| {
                        e.setBuffer(c.x_r.buf, c.x_r.off + r * c.shape.k * 2, 0);
                        e.setBuffer(c.o_r.buf, c.o_r.off + r * n * 2, 4);
                        e.dispatchGroups(.{ .width = (n + 15) / 16, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                    }
                },
                .fast => e.dispatchGroups(.{ .width = (n + 3) / 4, .height = (rows + 3) / 4, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 }),
                .wide => e.dispatchGroups(.{ .width = n, .height = (rows + 3) / 4, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 }),
                .nax16, .nax16_act => e.dispatchGroups(.{ .width = (n + 63) / 64, .height = (rows + 15) / 16, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 }),
                else => unreachable,
            }
        }
        try c.rig.finish(pass);
    }

    pub fn count(c: *Mlx4Case) usize {
        return c.shape.rows * c.shape.n;
    }

    pub fn reference(c: *Mlx4Case, want: []f64, mag: []f64) !void {
        const rows = c.shape.rows;
        const n = c.shape.n;
        const k = c.shape.k;
        if (isHcUp(c.variant)) {
            for (0..rows) |r| for (0..n) |d| {
                var tot: f64 = 0;
                var mg: f64 = 0;
                for (0..4) |st| {
                    const col = st * n + d;
                    var u: f64 = 0;
                    for (0..k) |kk| {
                        const prod = @as(f64, spec.fromBf16(c.x_bf.items[r * k + kk])) * dequantQ4(c.w_q4.items, c.s_bf.items, c.b_bf.items, k, col, kk);
                        u += prod;
                        mg += @abs(prod);
                    }
                    const uf: f64 = spec.fromBf16(spec.toBf16(@floatCast(u)));
                    const e = @exp(-@abs(uf));
                    const sig: f64 = spec.fromBf16(spec.toBf16(@floatCast((if (uf < 0) e else 1.0) / (1.0 + e))));
                    const nv: f64 = spec.fromBf16(c.aux_bf.items[(r * 4 + st) * n + d]);
                    const term: f64 = spec.fromBf16(spec.toBf16(@floatCast(sig * nv)));
                    tot += term;
                    mg += @abs(term);
                }
                want[r * n + d] = tot * 0.25;
                mag[r * n + d] = @abs(want[r * n + d]) + mg;
            };
            return;
        }
        for (0..rows) |r| for (0..n) |col| {
            var sum: f64 = 0;
            var su: f64 = 0;
            var mg: f64 = 0;
            for (0..k) |kk| {
                const xv: f64 = spec.fromBf16(c.x_bf.items[r * k + kk]);
                const pg = xv * dequantQ4(c.w_q4.items, c.s_bf.items, c.b_bf.items, k, col, kk);
                sum += pg;
                mg += @abs(pg);
                if (c.variant == .gu_swiglu_wide) {
                    const pu = xv * dequantQ4(c.w2_q4.items, c.s2_bf.items, c.b2_bf.items, k, col, kk);
                    su += pu;
                    mg += @abs(pu);
                }
            }
            if (c.variant == .gu_swiglu_wide) {
                const gb: f64 = spec.fromBf16(spec.toBf16(@floatCast(sum)));
                const ub: f64 = spec.fromBf16(spec.toBf16(@floatCast(su)));
                const e = @exp(-@abs(gb));
                const silu: f64 = spec.fromBf16(spec.toBf16(@floatCast((if (gb < 0) gb * e else gb) / (1.0 + e))));
                want[r * n + col] = silu * ub;
                mag[r * n + col] = @abs(want[r * n + col]) + mg;
            } else if (c.variant == .nax16_act) {
                want[r * n + col] = postRef(sum, c.actMode(), 4.0);
                mag[r * n + col] = @abs(want[r * n + col]) + mg;
            } else {
                want[r * n + col] = sum;
                mag[r * n + col] = mg;
            }
        };
    }

    pub fn simulate(c: *Mlx4Case, acc: spec.Accum, order: rows_mod.Order, out: []f64) !void {
        const terms = try c.a.alloc(f64, c.shape.k);
        defer c.a.free(terms);
        for (0..c.shape.rows) |r| for (0..c.shape.n) |col| {
            for (0..c.shape.k) |kk| {
                terms[kk] = @as(f64, spec.fromBf16(c.x_bf.items[r * c.shape.k + kk])) * dequantQ4(c.w_q4.items, c.s_bf.items, c.b_bf.items, c.shape.k, col, kk);
            }
            out[r * c.shape.n + col] = rows_mod.sumIn(acc, order, terms);
        };
    }

    fn kernel(c: *Mlx4Case, name: []const u8) g.Kernel {
        const vt = &struct {
            const v = g.hooks(Mlx4Case);
        }.v;
        const linear = c.variant == .r1 or c.variant == .fast or c.variant == .wide or c.variant == .nax16;
        return .{
            .spec = .{
                .name = name,
                .accum = if (linear) .f32 else .none,
                .depth = depthK,
                .ops = if (linear) 4 else 8,
                .mids = if (linear) 0 else 4,
                .out = .bf16,
                .served = switch (c.variant) {
                    .r1 => &r1_shapes,
                    .fast => &fast_shapes,
                    .wide => &wide_shapes,
                    .hc_up_r1 => &hc_r1_shapes,
                    .hc_up_fast => &hc_fast_shapes,
                    .gu_swiglu_wide => &gu_shapes,
                    .nax16 => &nax_shapes,
                    .nax16_act => &nax_act_shapes,
                },
                .sums = .{ .f16 = 50, .bf16 = 50, .exact = linear },
            },
            .ctx = c,
            .vt = vt,
            .control = if (c.control == .production) null else .shapes,
        };
    }
};

fn dispatchInvPair(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, p_one: mtl.Pipeline, p_bat: mtl.Pipeline, v_one: Variant, v_bat: Variant, shape: spec.Shape, seed: u64) !void {
    var c1: Mlx4Case = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = p_one, .variant = v_one, .control = .production };
    var c2: Mlx4Case = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = p_bat, .variant = v_bat, .control = .production };
    defer {
        c1.b2_bf.deinit(a);
        c1.s2_bf.deinit(a);
        c1.w2_q4.deinit(a);
        c1.aux_bf.deinit(a);
        c1.b_bf.deinit(a);
        c1.s_bf.deinit(a);
        c1.w_q4.deinit(a);
        c1.x_bf.deinit(a);
        c1.rig.deinit();
        c2.b2_bf.deinit(a);
        c2.s2_bf.deinit(a);
        c2.w2_q4.deinit(a);
        c2.aux_bf.deinit(a);
        c2.b_bf.deinit(a);
        c2.s_bf.deinit(a);
        c2.w_q4.deinit(a);
        c2.x_bf.deinit(a);
        c2.rig.deinit();
    }
    _ = try c1.prepare(shape, .random, seed);
    _ = try c2.prepare(shape, .random, seed);
    if (v_one == .r1 or v_one == .hc_up_r1) {
        try c1.run();
    } else {
        var row_shape = shape;
        row_shape.rows = 1;
        const row_out = try a.alloc(u16, shape.rows * shape.n);
        defer a.free(row_out);
        const w_cols = if (Mlx4Case.isHcUp(v_one)) shape.n * 4 else shape.n;
        for (0..shape.rows) |r| {
            var cr: Mlx4Case = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = p_one, .variant = v_one, .control = .production };
            defer {
                cr.b2_bf.deinit(a);
                cr.s2_bf.deinit(a);
                cr.w2_q4.deinit(a);
                cr.aux_bf.deinit(a);
                cr.b_bf.deinit(a);
                cr.s_bf.deinit(a);
                cr.w_q4.deinit(a);
                cr.x_bf.deinit(a);
                cr.rig.deinit();
            }
            cr.shape = row_shape;
            cr.x_r = try cr.rig.input(std.mem.sliceAsBytes(c1.x_bf.items[r * shape.k ..][0..shape.k]));
            cr.w_r = try cr.rig.input(c1.w_q4.items);
            cr.s_r = try cr.rig.input(std.mem.sliceAsBytes(c1.s_bf.items));
            cr.b_r = try cr.rig.input(std.mem.sliceAsBytes(c1.b_bf.items));
            if (Mlx4Case.isHcUp(v_one)) cr.aux_r = try cr.rig.input(std.mem.sliceAsBytes(c1.aux_bf.items[r * w_cols ..][0..w_cols]));
            if (v_one == .gu_swiglu_wide) {
                cr.w2_r = try cr.rig.input(c1.w2_q4.items);
                cr.s2_r = try cr.rig.input(std.mem.sliceAsBytes(c1.s2_bf.items));
                cr.b2_r = try cr.rig.input(std.mem.sliceAsBytes(c1.b2_bf.items));
            }
            cr.o_r = try cr.rig.output(shape.n * 2);
            try cr.run();
            @memcpy(std.mem.sliceAsBytes(row_out[r * shape.n ..][0..shape.n]), try cr.rig.outputBytes());
        }
        try c2.run();
        if (!std.mem.eql(u8, std.mem.sliceAsBytes(row_out), try c2.rig.outputBytes())) return error.Mlx4RowInvarianceFailed;
        return;
    }
    try c2.run();
    if (!std.mem.eql(u8, try c1.rig.outputBytes(), try c2.rig.outputBytes())) return error.Mlx4RowInvarianceFailed;
}

pub const Suite = struct {
    a: std.mem.Allocator,
    cases: [14]Mlx4Case = undefined,
    made: usize = 0,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, out: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        const Entry = struct { label: []const u8, fn_name: []const u8, variant: Variant, control: Control, needs_nax: bool };
        const entries = [_]Entry{
            .{ .label = "metal weight-only mlx4 r1 production", .fn_name = "tf_weight_only_mlx4_g64_r1", .variant = .r1, .control = .production, .needs_nax = false },
            .{ .label = "metal weight-only mlx4 fast production", .fn_name = "tf_weight_only_mlx4_g64_fast", .variant = .fast, .control = .production, .needs_nax = false },
            .{ .label = "metal weight-only mlx4 wide production", .fn_name = "tf_weight_only_mlx4_g64_wide", .variant = .wide, .control = .production, .needs_nax = false },
            .{ .label = "metal weight-only mlx4 hc_up_mix_r1 production", .fn_name = "tf_weight_only_mlx4_g64_hc_up_mix_r1", .variant = .hc_up_r1, .control = .production, .needs_nax = false },
            .{ .label = "metal weight-only mlx4 hc_up_mix_fast production", .fn_name = "tf_weight_only_mlx4_g64_hc_up_mix_fast", .variant = .hc_up_fast, .control = .production, .needs_nax = false },
            .{ .label = "metal weight-only mlx4 gu_swiglu_wide production", .fn_name = "tf_weight_only_mlx4_g64_gu_swiglu_wide", .variant = .gu_swiglu_wide, .control = .production, .needs_nax = false },
            .{ .label = "metal weight-only mlx4 nax16 production", .fn_name = "tf_weight_only_mlx4_g64_nax16", .variant = .nax16, .control = .production, .needs_nax = true },
            .{ .label = "metal weight-only mlx4 nax16_act production", .fn_name = "tf_weight_only_mlx4_g64_nax16_act", .variant = .nax16_act, .control = .production, .needs_nax = true },
            .{ .label = "metal weight-only mlx4 r1 bad_r1_nibble", .fn_name = "tf_weight_only_mlx4_g64_r1", .variant = .r1, .control = .bad_r1_nibble, .needs_nax = false },
            .{ .label = "metal weight-only mlx4 hc_up_mix_r1 bad_hc_up_sig", .fn_name = "tf_weight_only_mlx4_g64_hc_up_mix_r1", .variant = .hc_up_r1, .control = .bad_hc_up_sig, .needs_nax = false },
            .{ .label = "metal weight-only mlx4 hc_up_mix_fast bad_hc_up_sig", .fn_name = "tf_weight_only_mlx4_g64_hc_up_mix_fast", .variant = .hc_up_fast, .control = .bad_hc_up_sig, .needs_nax = false },
            .{ .label = "metal weight-only mlx4 gu_swiglu_wide bad_gu_swiglu_up", .fn_name = "tf_weight_only_mlx4_g64_gu_swiglu_wide", .variant = .gu_swiglu_wide, .control = .bad_gu_swiglu_up, .needs_nax = false },
            .{ .label = "metal weight-only mlx4 nax16 bad_nax16_bias", .fn_name = "tf_weight_only_mlx4_g64_nax16", .variant = .nax16, .control = .bad_nax16_bias, .needs_nax = true },
            .{ .label = "metal weight-only mlx4 nax16_act bad_nax16_act", .fn_name = "tf_weight_only_mlx4_g64_nax16_act", .variant = .nax16_act, .control = .bad_nax16_act, .needs_nax = true },
        };
        const base = try mwo.text(a);
        defer a.free(base);
        for (entries) |item| {
            if (item.needs_nax and !device.tensorUnits()) continue;
            if (only) |needle| if (std.mem.indexOf(u8, item.label, needle) == null) continue;
            const src = switch (item.control) {
                .production => try a.dupe(u8, base),
                .bad_r1_nibble => try replaceOnce(a, base, "fma(x1, float((q >> 4) & 15u),", "fma(x1, 0.0f,"),
                .bad_hc_up_sig => try replaceOnce(a, base, "return tf_wo_bf(tf_wo_round((uf < 0.0f ? e : 1.0f) / (1.0f + e)));", "return 0.5f;"),
                .bad_gu_swiglu_up => try replaceOnce(a, base, "return tf_wo_round(tf_wo_bf(tf_wo_round((g < 0.0f ? g * e : g) / (1.0f + e))) * u);", "return tf_wo_round(tf_wo_bf(tf_wo_round((g < 0.0f ? g * e : g) / (1.0f + e))));"),
                .bad_nax16_bias => try replaceOnce(a, base, "acc[i] = fma(P[i], sc, fma(xsum_cur[lr], bi, acc[i]));", "acc[i] = fma(P[i], sc, acc[i]);"),
                .bad_nax16_act => try replaceOnce(a, base, "HAS_ACT ? tf_wo_post(acc[i], layout.z, layout.w) : tf_wo_round(acc[i])", "tf_wo_round(acc[i])"),
            };
            defer a.free(src);
            const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
            defer lib.deinit();
            const pipe = try mtl.Pipeline.init(device, lib, item.fn_name, false);
            const c = &s.cases[s.made];
            c.* = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = pipe, .variant = item.variant, .control = item.control };
            s.made += 1;
            try out.append(a, c.kernel(item.label));
        }
        return s;
    }

    /// Gate 3 row-invariance across r1==fast, hc_up_r1==hc_up_fast, wide, gu_swiglu_wide, encodeActOpt, and nax16.
    pub fn rowCountInvariant(s: *Suite, device: mtl.Device, queue: mtl.Queue) !void {
        const base = try mwo.text(s.a);
        defer s.a.free(base);
        const lib = try mtl.Library.fromSource(device, base, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const p_r1 = try mtl.Pipeline.init(device, lib, "tf_weight_only_mlx4_g64_r1", false);
        defer p_r1.deinit();
        const p_fast = try mtl.Pipeline.init(device, lib, "tf_weight_only_mlx4_g64_fast", false);
        defer p_fast.deinit();
        const p_wide = try mtl.Pipeline.init(device, lib, "tf_weight_only_mlx4_g64_wide", false);
        defer p_wide.deinit();
        const p_hc1 = try mtl.Pipeline.init(device, lib, "tf_weight_only_mlx4_g64_hc_up_mix_r1", false);
        defer p_hc1.deinit();
        const p_hcf = try mtl.Pipeline.init(device, lib, "tf_weight_only_mlx4_g64_hc_up_mix_fast", false);
        defer p_hcf.deinit();
        const p_gu = try mtl.Pipeline.init(device, lib, "tf_weight_only_mlx4_g64_gu_swiglu_wide", false);
        defer p_gu.deinit();

        for ([_]usize{ 1, 2, 4, 8, 16, 31 }) |rows| {
            try dispatchInvPair(s.a, device, queue, p_r1, p_fast, .r1, .fast, .{ .rows = rows, .n = 128, .k = 256 }, 0x4100 + rows);
            try dispatchInvPair(s.a, device, queue, p_hc1, p_hcf, .hc_up_r1, .hc_up_fast, .{ .rows = rows, .n = 64, .k = 256 }, 0x4200 + rows);
            try dispatchInvPair(s.a, device, queue, p_hc1, p_hcf, .hc_up_r1, .hc_up_fast, .{ .rows = rows, .n = 68, .k = 512 }, 0x4300 + rows);
        }
        for ([_]usize{ 4, 16, 33 }) |rows| {
            try dispatchInvPair(s.a, device, queue, p_wide, p_wide, .wide, .wide, .{ .rows = rows, .n = 64, .k = 1024 }, 0x4400 + rows);
            try dispatchInvPair(s.a, device, queue, p_gu, p_gu, .gu_swiglu_wide, .gu_swiglu_wide, .{ .rows = rows, .n = 64, .k = 512 }, 0x4500 + rows);
        }
        if (device.tensorUnits()) {
            const p_nax = try mtl.Pipeline.init(device, lib, "tf_weight_only_mlx4_g64_nax16", false);
            defer p_nax.deinit();
            const p_naxa = try mtl.Pipeline.init(device, lib, "tf_weight_only_mlx4_g64_nax16_act", false);
            defer p_naxa.deinit();
            for ([_]usize{ 4, 16, 17, 33 }) |rows| {
                try dispatchInvPair(s.a, device, queue, p_nax, p_nax, .nax16, .nax16, .{ .rows = rows, .n = 128, .k = 256 }, 0x4600 + rows);
                try dispatchInvPair(s.a, device, queue, p_naxa, p_naxa, .nax16_act, .nax16_act, .{ .rows = rows, .n = 128, .k = 256 }, 0x4700 + rows);
            }
        }
        // End-to-end encodeActOpt(allow_nax=false) stays bit-identical across decode/drafting/concurrent rows (1..33).
        var wk = try mwo.Kernels.load(device, base, false);
        defer wk.deinit();
        for ([_][2]usize{ .{ 768, 256 }, .{ 128, 1024 } }) |nk| {
            const n = nk[0];
            const k = nk[1];
            const ng = k / 64;
            const x_h = try s.a.alloc(u16, 33 * k);
            defer s.a.free(x_h);
            const w_h = try s.a.alloc(u8, n * (k / 2));
            defer s.a.free(w_h);
            const s_h = try s.a.alloc(u16, n * ng);
            defer s.a.free(s_h);
            const b_h = try s.a.alloc(u16, n * ng);
            defer s.a.free(b_h);
            var prng = std.Random.DefaultPrng.init(0x5500 + n);
            for (x_h) |*xv| xv.* = spec.toBf16((prng.random().float(f32) * 2.0 - 1.0) * 0.5);
            fillWeights(w_h, s_h, b_h, .random, 2);
            const x_buf = try device.buffer(x_h.len * 2, mtl.ResourceOptions.shared);
            defer x_buf.deinit();
            @memcpy(x_buf.slice(u8, x_h.len * 2), std.mem.sliceAsBytes(x_h));
            const w_buf = try device.buffer(w_h.len, mtl.ResourceOptions.shared);
            defer w_buf.deinit();
            @memcpy(w_buf.slice(u8, w_h.len), w_h);
            const s_buf = try device.buffer(s_h.len * 2, mtl.ResourceOptions.shared);
            defer s_buf.deinit();
            @memcpy(s_buf.slice(u8, s_h.len * 2), std.mem.sliceAsBytes(s_h));
            const b_buf = try device.buffer(b_h.len * 2, mtl.ResourceOptions.shared);
            defer b_buf.deinit();
            @memcpy(b_buf.slice(u8, b_h.len * 2), std.mem.sliceAsBytes(b_h));
            const y_ref = try device.buffer(33 * n * 2, mtl.ResourceOptions.shared);
            defer y_ref.deinit();
            const y_cur = try device.buffer(33 * n * 2, mtl.ResourceOptions.shared);
            defer y_cur.deinit();
            for ([_]usize{ 33, 1, 2, 4, 8, 16, 31 }) |rows| {
                const dst = if (rows == 33) y_ref else y_cur;
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                const cb = queue.commandBuffer();
                const e = cb.compute(.serial);
                const p: wo.Params = .{ .rows = @intCast(rows), .n = @intCast(n), .k = @intCast(k), .format = .mlx4, .group = 64, .scale_kind = .bf16 };
                try wk.encodeActOpt(e, p, .{ .buffer = x_buf, .len = rows * k * 2 }, .{ .buffer = w_buf, .len = w_h.len }, .{ .buffer = s_buf, .len = s_h.len * 2 }, .{ .buffer = b_buf, .len = b_h.len * 2 }, .{ .buffer = dst, .len = rows * n * 2 }, 0, 0, 0, 1, false, true);
                e.end();
                cb.commit();
                cb.wait();
                if (cb.failure()) |_| return error.Mlx4RowInvarianceGpuFailed;
                if (rows != 33 and !std.mem.eql(u16, y_ref.slice(u16, rows * n), y_cur.slice(u16, rows * n))) return error.Mlx4RowInvarianceFailed;
            }
        }
        std.debug.print("PASS row-invariance weight-only mlx4 (r1==fast, hc_up_r1==hc_up_fast, wide, gu_swiglu_wide, encodeActOpt 1..33{s})\n", .{if (device.tensorUnits()) ", nax16, nax16_act" else ""});
    }

    pub fn destroy(s: *Suite) void {
        for (s.cases[0..s.made]) |*c| c.deinit();
        s.a.destroy(s);
    }
};

fn replaceOnce(a: std.mem.Allocator, base: []const u8, needle: []const u8, replacement: []const u8) ![]u8 {
    if (std.mem.indexOf(u8, base, needle) == null) return error.WeightOnlyContractSourceChanged;
    return std.mem.replaceOwned(u8, a, base, needle, replacement);
}
