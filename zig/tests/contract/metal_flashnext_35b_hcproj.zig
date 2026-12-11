//! The 35B hyper-connection projections (row and MMA down/up at 8b/g64): the low-rank step and its mix.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const src = @import("metal_flashnext_35b_source.zig");
const P = @import("metal_flashnext_35b_probe.zig");
const er = @import("metal_flashnext_35b_err.zig");
const c = contract.spec;
const g = contract.gates;
const E = er.E;

const S = 4;
const D = 2048;
const W = S * D;
const NT = D / 256;
const LOW = 256;
const ND = LOW + S;
const KS = W / 1024;

fn depth64(_: c.Shape) usize {
    return 64;
}

const served = [_]c.Shape{ .{ .rows = 1, .n = ND, .k = W }, .{ .rows = 2, .n = ND, .k = W }, .{ .rows = 5, .n = ND, .k = W } };
const served_mma = [_]c.Shape{ .{ .rows = 3, .n = ND, .k = W }, .{ .rows = 5, .n = ND, .k = W }, .{ .rows = 9, .n = ND, .k = W } };
const up_served = [_]c.Shape{ .{ .rows = 1, .n = D + S, .k = LOW }, .{ .rows = 2, .n = D + S, .k = LOW }, .{ .rows = 5, .n = D + S, .k = LOW } };
const up_mma34 = [_]c.Shape{ .{ .rows = 3, .n = D + S, .k = LOW }, .{ .rows = 4, .n = D + S, .k = LOW } };
const up_mma516 = [_]c.Shape{ .{ .rows = 5, .n = D + S, .k = LOW }, .{ .rows = 9, .n = D + S, .k = LOW } };
const sums: c.Sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = "the inputs pass a norm and bf16 roundings: the sums stay inside the derived bound, margins are not proved" };

/// The inverse RMS of stream `s` of row `r` from its NT partial sums, as stream_rinv takes it.
fn rinv(m: er.Mode, ssp: []const f32, eps: f64, r: usize, s: usize) E {
    var t: [NT]E = undefined;
    var sc: [NT]f64 = undefined;
    for (&t, 0..) |*x, j| x.* = E.of(ssp[(r * NT + j) * S + s]);
    return er.sum(m, &t, NT, &sc).scale(1.0 / @as(f64, D)).add(E.of(eps)).r32(1).rsqrtFrom(eps);
}

/// 8-bit codes with bf16 scales and biases per group of 64 values: the dequantized weight at value `i` of row `o`.
const Table = struct {
    codes: []u8 = &.{},
    scales: []u16 = &.{},
    biases: []u16 = &.{},

    fn make(a: std.mem.Allocator, rng: std.Random, rows: usize, k: usize) !Table {
        const t: Table = .{ .codes = try a.alloc(u8, rows * k), .scales = try a.alloc(u16, rows * k / 64), .biases = try a.alloc(u16, rows * k / 64) };
        for (t.codes) |*q| q.* = rng.int(u8);
        for (t.scales) |*s| s.* = c.toBf16(rng.float(f32) * 0.02 + 0.001);
        for (t.biases) |*b| b.* = c.toBf16((rng.float(f32) - 0.66) * 0.15);
        return t;
    }

    fn free(t: *Table, a: std.mem.Allocator) void {
        a.free(t.codes);
        a.free(t.scales);
        a.free(t.biases);
        t.* = .{};
    }

    fn weight(t: Table, o: usize, i: usize, k: usize) f64 {
        const g64 = o * (k / 64) + i / 64;
        return c.fromBf16(t.scales[g64]) * @as(f64, @floatFromInt(t.codes[o * k + i])) + c.fromBf16(t.biases[g64]);
    }
};

pub const DownKind = enum { row, mma };

/// qa_hc_down_{row,mma} (ahc): per 1024-value tile, 260 outputs of normed streams against down weights.
pub fn Down(comptime kind: DownKind) type {
    const file = if (kind == .row) "qa_hc_down_row_c0844985c18debc0.metal" else "qa_hc_down_mma_8109b1736382e7e0.metal";
    const base = if (kind == .row) "metal flashnext 35b qa_hc_down_row ahc 8b/g64, 260 outputs" else "metal flashnext 35b qa_hc_down_mma ahc 8b/g64, 260 outputs";
    return struct {
        const Self = @This();
        pub const parts = [_]u8{0};
        pub const gate: g.Gate = .shapes;
        a: std.mem.Allocator,
        rig: P.Rig,
        pipe: mtl.Pipeline,
        rows: usize = 0,
        hn: []u16 = &.{},
        ssp: []f32 = &.{},
        nw: []f32 = &.{},
        tab: Table = .{},
        err: []f64 = &.{},
        eps: [1]f32 = .{1e-6},
        rows_arg: [1]i32 = .{0},
        refs: [9]P.Ref = undefined,

        pub fn spec(_: u8, control: bool) c.Spec {
            return .{ .name = if (control) "control: " ++ base ++ ", hidden width 1792" else base, .accum = .f32, .depth = depth64, .out = .f32, .served = if (kind == .row) &served else &served_mma, .sums = sums };
        }

        pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, _: u8, control: bool) !Self {
            const text = try src.role(a, file);
            defer a.free(text);
            const edit: ?P.Edit = if (control) .{ .from = "constexpr int D = 2048;", .to = "constexpr int D = 1792;" } else null;
            return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = try P.pipeline(a, device, text, try src.kernelName(text), edit) };
        }

        fn free(p: *Self) void {
            p.a.free(p.hn);
            p.a.free(p.ssp);
            p.a.free(p.nw);
            p.a.free(p.err);
            p.tab.free(p.a);
            p.hn = &.{};
            p.ssp = &.{};
            p.nw = &.{};
            p.err = &.{};
        }

        pub fn deinit(p: *Self) void {
            p.free();
            p.rig.deinit();
            p.pipe.deinit();
        }

        pub fn prepare(p: *Self, shape: c.Shape, fill: P.Fill, seed: u64) !bool {
            if (shape.rows == 0 or shape.rows > 16 or shape.n != ND) return false;
            p.rig.reset();
            p.free();
            p.rows = shape.rows;
            p.rows_arg[0] = @intCast(p.rows);
            var prng = P.rngOf(seed);
            const rng = prng.random();
            p.hn = try p.a.alloc(u16, p.rows * W);
            p.ssp = try p.a.alloc(f32, p.rows * NT * S);
            p.nw = try p.a.alloc(f32, W);
            p.err = try p.a.alloc(f64, p.count());
            p.tab = try Table.make(p.a, rng, ND, W);
            P.fillBf16(rng, p.hn, 4);
            for (p.ssp) |*x| x.* = 256 * (0.5 + 3 * rng.float(f32));
            for (p.nw) |*x| x.* = 0.5 + rng.float(f32);
            if (fill == .nonfinite) {
                // NaN rides the quantized dot (code 0 times Inf is NaN; Inf per element otherwise)
                p.hn[0 * W + 7] = P.nan16;
                p.hn[1 * W + 2 * D + 5] = P.nan16;
                p.ssp[2 * NT * S + S + 1] = std.math.nan(f32);
                p.ssp[3 * NT * S + 2] = std.math.inf(f32);
                p.nw[3 * D + 11] = std.math.nan(f32);
            }
            p.refs[0] = try p.rig.input(P.bytesOf(p.hn));
            p.refs[1] = try p.rig.input(P.bytesOf(p.ssp));
            p.refs[2] = try p.rig.input(P.bytesOf(p.nw));
            p.refs[3] = try p.rig.input(p.tab.codes);
            p.refs[4] = try p.rig.input(P.bytesOf(p.tab.scales));
            p.refs[5] = try p.rig.input(P.bytesOf(p.tab.biases));
            p.refs[8] = try p.rig.output(p.count() * 4);
            return true;
        }

        pub fn run(p: *Self) !void {
            const r = p.refs;
            const geo = src.grid(file, false, p.rows);
            try P.launch(&p.rig, p.pipe, &.{ P.buf(r[0]), P.buf(r[1]), P.buf(r[2]), P.buf(r[3]), P.buf(r[4]), P.buf(r[5]), P.val(&p.eps), P.val(&p.rows_arg), P.buf(r[8]) }, geo[0], geo[1]);
        }

        pub fn count(p: *const Self) usize {
            return KS * p.rows * ND;
        }

        fn compute(p: *const Self, m: er.Mode, out: []f64, errs: ?[]f64) void {
            var xs: [W]E = undefined;
            var terms: [1024]E = undefined;
            var sc: [1024]f64 = undefined;
            for (0..p.rows) |r| {
                for (&xs, 0..) |*x, e| x.* = er.at(p.hn, r * W + e).mul(rinv(m, p.ssp, p.eps[0], r, e / D)).r32(1).mul(E.of(p.nw[e])).r32(1).bf();
                for (0..KS) |k| for (0..ND) |o| {
                    for (&terms, 0..) |*t, i| t.* = xs[k * 1024 + i].mul(E.of(p.tab.weight(o, k * 1024 + i, W)));
                    const v = er.sum(m, &terms, 64, &sc);
                    out[(k * p.rows + r) * ND + o] = v.v;
                    if (errs) |e| e[(k * p.rows + r) * ND + o] = v.e;
                };
            }
        }

        pub fn reference(p: *Self, want: []f64, mag: []f64) !void {
            p.compute(.{}, want, p.err);
            @memset(mag, 0);
        }

        pub fn bounds(p: *Self, _: []const f64, _: []const f64, allow: []f64) !void {
            @memcpy(allow, p.err);
        }

        pub fn simulate(p: *Self, acc: c.Accum, order: g.Order, out: []f64) !void {
            p.compute(.{ .acc = acc, .order = order }, out, null);
        }
    };
}

pub const UpKind = enum { row, mma34, mma516 };

/// qa_hc_up_{row,mma} (ahc): partials summed, SiLU and inject gates, up weights, and streams' mean.
pub fn Up(comptime kind: UpKind) type {
    const file = switch (kind) {
        .row => "qa_hc_up_row_1e87f3c82e93adaa.metal",
        .mma34 => "qa_hc_up_mma_5dcbb2ccf20c6d91.metal",
        .mma516 => "qa_hc_up_mma_29397929facfdff7.metal",
    };
    const base = switch (kind) {
        .row => "metal flashnext 35b qa_hc_up_row ahc 8b/g64, mixed streams and inject gates",
        .mma34 => "metal flashnext 35b qa_hc_up_mma ahc 3-4 rows 8b/g64, mixed streams and inject gates",
        .mma516 => "metal flashnext 35b qa_hc_up_mma ahc 5-16 rows 8b/g64, mixed streams and inject gates",
    };
    return struct {
        const Self = @This();
        pub const parts = [_]u8{0};
        pub const gate: g.Gate = .shapes;
        a: std.mem.Allocator,
        rig: P.Rig,
        pipe: mtl.Pipeline,
        rows: usize = 0,
        hn: []u16 = &.{},
        ssp: []f32 = &.{},
        nw: []f32 = &.{},
        part: []f32 = &.{},
        tab: Table = .{},
        err: []f64 = &.{},
        eps: [1]f32 = .{1e-6},
        rows_arg: [1]i32 = .{0},
        refs: [11]P.Ref = undefined,

        pub fn spec(_: u8, control: bool) c.Spec {
            const s = switch (kind) {
                .row => &up_served,
                .mma34 => &up_mma34,
                .mma516 => &up_mma516,
            };
            return .{ .name = if (control) "control: " ++ base ++ ", hidden width 1792" else base, .accum = .f32, .depth = depth64, .out = .bf16, .served = s, .sums = sums };
        }

        pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, _: u8, control: bool) !Self {
            const text = try src.role(a, file);
            defer a.free(text);
            const edit: ?P.Edit = if (control) .{ .from = "constexpr int D = 2048;", .to = "constexpr int D = 1792;" } else null;
            return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = try P.pipeline(a, device, text, try src.kernelName(text), edit) };
        }

        fn free(p: *Self) void {
            p.a.free(p.hn);
            p.a.free(p.ssp);
            p.a.free(p.nw);
            p.a.free(p.part);
            p.a.free(p.err);
            p.tab.free(p.a);
            p.hn = &.{};
            p.ssp = &.{};
            p.nw = &.{};
            p.part = &.{};
            p.err = &.{};
        }

        pub fn deinit(p: *Self) void {
            p.free();
            p.rig.deinit();
            p.pipe.deinit();
        }

        pub fn prepare(p: *Self, shape: c.Shape, fill: P.Fill, seed: u64) !bool {
            if (shape.rows == 0 or shape.rows > 16 or shape.k != LOW) return false;
            p.rig.reset();
            p.free();
            p.rows = shape.rows;
            p.rows_arg[0] = @intCast(p.rows);
            var prng = P.rngOf(seed);
            const rng = prng.random();
            p.hn = try p.a.alloc(u16, p.rows * W);
            p.ssp = try p.a.alloc(f32, p.rows * NT * S);
            p.nw = try p.a.alloc(f32, W);
            p.part = try p.a.alloc(f32, KS * p.rows * ND);
            p.err = try p.a.alloc(f64, p.count());
            p.tab = try Table.make(p.a, rng, W, LOW);
            P.fillBf16(rng, p.hn, 4);
            for (p.ssp) |*x| x.* = 256 * (0.5 + 3 * rng.float(f32));
            for (p.nw) |*x| x.* = 0.5 + rng.float(f32);
            P.fillF32(rng, p.part, 3);
            if (fill == .nonfinite) {
                const r1: usize = @min(1, p.rows - 1);
                const r2: usize = @min(2, p.rows - 1);
                p.hn[0 * W + 9] = P.nan16;
                p.hn[r1 * W + D + 300] = P.inf16;
                p.part[(3 * p.rows + r2) * ND + 40] = std.math.nan(f32);
                p.nw[2 * D + 3] = std.math.inf(f32);
            }
            p.refs[0] = try p.rig.input(P.bytesOf(p.hn));
            p.refs[1] = try p.rig.input(P.bytesOf(p.ssp));
            p.refs[2] = try p.rig.input(P.bytesOf(p.nw));
            p.refs[3] = try p.rig.input(P.bytesOf(p.part));
            p.refs[4] = try p.rig.input(p.tab.codes);
            p.refs[5] = try p.rig.input(P.bytesOf(p.tab.scales));
            p.refs[6] = try p.rig.input(P.bytesOf(p.tab.biases));
            p.refs[9] = try p.rig.output(p.rows * D * 2);
            p.refs[10] = try p.rig.output(p.rows * S * 2);
            return true;
        }

        pub fn run(p: *Self) !void {
            const r = p.refs;
            const geo = switch (kind) {
                .row => src.grid(file, false, p.rows),
                .mma34 => [2][3]usize{ .{ D / 8 * 128, (p.rows + 7) / 8, 1 }, .{ 128, 1, 1 } },
                .mma516 => [2][3]usize{ .{ D / 16 * 128, (p.rows + 7) / 8, 1 }, .{ 128, 1, 1 } },
            };
            try P.launch(&p.rig, p.pipe, &.{ P.buf(r[0]), P.buf(r[1]), P.buf(r[2]), P.buf(r[3]), P.buf(r[4]), P.buf(r[5]), P.buf(r[6]), P.val(&p.eps), P.val(&p.rows_arg), P.buf(r[9]), P.buf(r[10]) }, geo[0], geo[1]);
        }

        pub fn count(p: *const Self) usize {
            return p.rows * (D + S);
        }

        fn compute(p: *const Self, m: er.Mode, out: []f64, errs: ?[]f64) void {
            var act: [LOW]E = undefined;
            var terms: [LOW]E = undefined;
            var sc: [LOW]f64 = undefined;
            for (0..p.rows) |r| {
                for (0..ND) |cc| {
                    var t: [KS]E = undefined;
                    var s8: [KS]f64 = undefined;
                    for (&t, 0..) |*x, k| x.* = E.of(p.part[(k * p.rows + r) * ND + cc]);
                    const v4 = er.sum(m, &t, KS, &s8).bf().scale(0.25).bf();
                    if (cc < LOW) {
                        act[cc] = v4.silu().bf();
                    } else {
                        const inj = v4.sig().bf().scale(2).bf();
                        out[p.rows * D + r * S + cc - LOW] = inj.v;
                        if (errs) |e| e[p.rows * D + r * S + cc - LOW] = inj.e;
                    }
                }
                for (0..D) |d| {
                    var prod: [S]E = undefined;
                    var ps: [S]f64 = undefined;
                    for (0..S) |s| {
                        const o = s * D + d;
                        for (&terms, 0..) |*x, i| x.* = act[i].mul(E.of(p.tab.weight(o, i, LOW)));
                        const acc = er.sum(m, &terms, 64, &sc).bf();
                        const normed = er.at(p.hn, r * W + o).mul(rinv(m, p.ssp, p.eps[0], r, s)).r32(1).mul(E.of(p.nw[o])).r32(1).bf();
                        prod[s] = acc.sig().bf().mul(normed).bf();
                    }
                    const mixed = er.sum(m, &prod, S, &ps).scale(0.25).bf();
                    out[r * D + d] = mixed.v;
                    if (errs) |e| e[r * D + d] = mixed.e;
                }
            }
        }

        pub fn reference(p: *Self, want: []f64, mag: []f64) !void {
            p.compute(.{}, want, p.err);
            @memset(mag, 0);
        }

        pub fn bounds(p: *Self, _: []const f64, _: []const f64, allow: []f64) !void {
            @memcpy(allow, p.err);
        }

        pub fn simulate(p: *Self, acc: c.Accum, order: g.Order, out: []f64) !void {
            p.compute(.{ .acc = acc, .order = order }, out, null);
        }
    };
}
