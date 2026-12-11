//! 35B hyper-connection norms (none, plain, grouped): updated streams and block squares.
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
const TOPK = 8;
const NL = 257;

pub const Variant = enum { none, plain, grouped };
const hn_part = 0;

fn depth13(_: c.Shape) usize {
    return 13;
}

fn none(_: c.Shape) usize {
    return 0;
}

const served = [_]c.Shape{ .{ .rows = 1, .n = W, .k = D }, .{ .rows = 4, .n = W, .k = D }, .{ .rows = 16, .n = W, .k = D } };

/// A norm's two outputs, apart: part 0 the streams (bf16), part 1 each block's partial sum of squares (fp32).
pub fn Norm(comptime variant: Variant) type {
    const file = switch (variant) {
        .none => "q4_hc_norm_none_4e0640a899baccfe.metal",
        .plain => "q4_hc_norm_plain_5c1ff86fb3418a23.metal",
        .grouped => "q4_hc_norm_grouped_07247b697e2950aa.metal",
    };
    return struct {
        const Self = @This();
        pub const parts = [_]u8{ 0, 1 };
        pub const gate: g.Gate = .shapes;
        a: std.mem.Allocator,
        rig: P.Rig,
        pipe: mtl.Pipeline,
        part: u8,
        control: bool,
        fill: P.Fill = .random,
        rows: usize = 0,
        h: []u16 = &.{},
        inj: []u16 = &.{},
        br: []u16 = &.{},
        y: []u16 = &.{},
        wts: []f32 = &.{},
        lg: []f32 = &.{},
        err: []f64 = &.{},
        refs: [8]P.Ref = undefined,

        const base = "metal flashnext 35b q4_hc_norm_" ++ @tagName(variant);
        const names = [_][]const u8{ base ++ ", the streams", base ++ ", the blocks' squares" };
        const control_names = [_][]const u8{ "control: " ++ base ++ ", the streams, hidden width 1792", "control: " ++ base ++ ", the blocks' squares, hidden width 1792" };

        pub fn spec(part: u8, control: bool) c.Spec {
            const sums = part == 1;
            return .{
                .name = if (control) control_names[part] else names[part],
                .accum = if (sums) .f32 else .none,
                .depth = if (sums) depth13 else none,
                .out = if (sums) .f32 else .bf16,
                .served = &served,
                .sums = .{},
            };
        }

        pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, part: u8, control: bool) !Self {
            const text = try src.role(a, file);
            defer a.free(text);
            const edit: ?P.Edit = if (control) .{ .from = "constexpr int D = 2048;", .to = "constexpr int D = 1792;" } else null;
            return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = try P.pipeline(a, device, text, try src.kernelName(text), edit), .part = part, .control = control };
        }

        fn free(p: *Self) void {
            for ([_]*[]u16{ &p.h, &p.inj, &p.br, &p.y }) |x| {
                p.a.free(x.*);
                x.* = &.{};
            }
            for ([_]*[]f32{ &p.wts, &p.lg }) |x| {
                p.a.free(x.*);
                x.* = &.{};
            }
            p.a.free(p.err);
            p.err = &.{};
        }

        pub fn deinit(p: *Self) void {
            p.free();
            p.rig.deinit();
            p.pipe.deinit();
        }

        /// Gate 4 rows: small integers, 1/8 weights, unit shared gate so sums are exact in fp32.
        fn stress(p: *Self, rng: std.Random) void {
            for (p.h) |*x| x.* = c.toBf16(@floatFromInt(@as(i32, @intCast(rng.uintLessThan(u32, 33))) - 16));
            for (p.inj) |*x| x.* = c.toBf16(@floatFromInt(1 + rng.uintLessThan(u32, 2)));
            for ([_][]u16{ p.br, p.y }) |s| for (s) |*x| {
                x.* = c.toBf16(@floatFromInt(@as(i32, @intCast(rng.uintLessThan(u32, 9))) - 4));
            };
            @memset(p.wts, 0.125);
            @memset(p.lg, 20);
        }

        pub fn prepare(p: *Self, shape: c.Shape, fill: P.Fill, seed: u64) !bool {
            if (shape.rows == 0 or shape.rows > 16 or shape.k != D) return false;
            p.rig.reset();
            p.free();
            p.fill = fill;
            p.rows = shape.rows;
            const r = p.rows;
            p.h = try p.a.alloc(u16, r * W);
            p.err = try p.a.alloc(f64, p.count());
            if (variant != .none) p.inj = try p.a.alloc(u16, r * S);
            if (variant == .plain) p.br = try p.a.alloc(u16, r * D);
            if (variant == .grouped) {
                p.y = try p.a.alloc(u16, r * (TOPK + 1) * D);
                p.wts = try p.a.alloc(f32, r * TOPK);
                p.lg = try p.a.alloc(f32, r * NL);
            }
            var prng = P.rngOf(seed);
            const rng = prng.random();
            P.fillBf16(rng, p.h, 4);
            P.fillBf16(rng, p.inj, 2);
            P.fillBf16(rng, p.br, 2);
            P.fillBf16(rng, p.y, 2);
            P.fillF32(rng, p.wts, 1);
            P.fillF32(rng, p.lg, 3);
            if (fill == .stress) p.stress(rng);
            if (fill == .nonfinite) p.plant();
            var n: usize = 0;
            const inputs = [_][]const u8{ P.bytesOf(p.h), P.bytesOf(p.inj), if (variant == .plain) P.bytesOf(p.br) else P.bytesOf(p.y), P.bytesOf(p.wts), P.bytesOf(p.lg) };
            for (inputs[0..switch (variant) {
                .none => 1,
                .plain => 3,
                .grouped => 5,
            }]) |bytes| {
                p.refs[n] = try p.rig.input(bytes);
                n += 1;
            }
            p.refs[n] = try P.outOrScratch(&p.rig, r * W * 2, p.part == hn_part);
            p.refs[n + 1] = try P.outOrScratch(&p.rig, r * NT * S * 4, p.part != hn_part);
            return true;
        }

        /// NaN and both infinities in the streams, a branch and (grouped) a gate logit, each in its own row.
        fn plant(p: *Self) void {
            p.h[0 * W + 5] = P.nan16;
            p.h[1 * W + D + 300] = P.inf16;
            p.h[2 * W + 3 * D + 700] = P.ninf16;
            if (variant == .plain) p.br[3 * D + 77] = P.nan16;
            if (variant == .grouped) {
                p.y[(3 * (TOPK + 1) + 2) * D + 77] = P.nan16;
                p.y[(4 * (TOPK + 1) + 8) * D + 9] = P.inf16;
            }
        }

        pub fn run(p: *Self) !void {
            const n: usize = switch (variant) {
                .none => 1,
                .plain => 3,
                .grouped => 5,
            };
            var args: [7]P.Arg = undefined;
            for (p.refs[0 .. n + 2], 0..) |ref, i| args[i] = P.buf(ref);
            const geo = src.grid(file, false, p.rows);
            try P.launch(&p.rig, p.pipe, args[0 .. n + 2], geo[0], geo[1]);
        }

        pub fn count(p: *const Self) usize {
            return if (p.part == hn_part) p.rows * W else p.rows * NT * S;
        }

        fn branch(p: *const Self, m: er.Mode, r: usize, d: usize) E {
            if (variant == .none) return E.of(0);
            if (variant == .plain) return er.at(p.br, r * D + d);
            var terms: [TOPK]E = undefined;
            var sc: [TOPK]f64 = undefined;
            for (&terms, 0..) |*t, k| t.* = er.at(p.y, (r * (TOPK + 1) + k) * D + d).mul(E.of(p.wts[r * TOPK + k]));
            const routed = er.sum(m, &terms, TOPK, &sc).bf();
            const gate_v = E.of(p.lg[r * NL + NL - 1]).bf().sig().bf();
            const shared = er.at(p.y, (r * (TOPK + 1) + TOPK) * D + d).mul(gate_v).bf();
            return routed.add(shared).bf();
        }

        fn compute(p: *const Self, m: er.Mode, out: []f64, errs: ?[]f64) void {
            var row: [W]E = undefined;
            var sq: [256]E = undefined;
            var sc: [256]f64 = undefined;
            for (0..p.rows) |r| {
                for (0..D) |d| {
                    const b = p.branch(m, r, d);
                    for (0..S) |s| {
                        const h = er.at(p.h, r * W + s * D + d);
                        row[s * D + d] = if (variant == .none) h else h.add(b.mul(er.at(p.inj, r * S + s)).bf()).bf();
                    }
                }
                if (p.part == hn_part) {
                    for (row, 0..) |v, i| {
                        out[r * W + i] = v.v;
                        if (errs) |e| e[r * W + i] = v.e;
                    }
                } else {
                    for (0..NT) |j| for (0..S) |s| {
                        for (&sq, 0..) |*t, i| t.* = row[s * D + j * 256 + i].mul(row[s * D + j * 256 + i]);
                        const total = er.sum(m, &sq, 13, &sc);
                        out[(r * NT + j) * S + s] = total.v;
                        if (errs) |e| e[(r * NT + j) * S + s] = total.e;
                    };
                }
            }
        }

        pub fn reference(p: *Self, want: []f64, mag: []f64) !void {
            p.compute(.{}, want, p.err);
            @memset(mag, 0);
        }

        pub fn bounds(p: *Self, want: []const f64, _: []const f64, allow: []f64) !void {
            const s = spec(p.part, p.control);
            for (allow, want, p.err) |*l, w, e| l.* = if (p.fill == .stress) c.boundExact(s, w) else e;
        }

        pub fn simulate(p: *Self, acc: c.Accum, order: g.Order, out: []f64) !void {
            p.compute(.{ .acc = acc, .order = order }, out, null);
        }
    };
}
