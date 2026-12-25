//! Clef-2 vision tower, against float64 interpolation, layer norm, rotary, dense attention and activations.
const std = @import("std");
const M = @import("metal");
const contract = @import("contract");
const g = contract.gates;
const c = contract.spec;
const rig_ = @import("rig.zig");
const f = @import("metal_clef_hc_fixture.zig");

extern "c" fn erf(x: f64) f64;

const Op = enum { embed, norm, qkv, attention, gelu, residual };
pub const ops = [_][]const u8{ "clef_vision_embed", "clef_vision_norm", "clef_vision_qkv", "clef_vision_attention", "clef_vision_gelu", "clef_vision_residual" };
const scale = 1 / @sqrt(@as(f32, 72));

fn shapes(comptime op: Op) []const c.Shape {
    if (op == .gelu) return &.{
        .{ .rows = 8, .n = 4304, .k = 1 },
        .{ .rows = 1, .n = 4608, .k = 1 },
        .{ .rows = 17, .n = 4608, .k = 1 },
    };
    const n = if (op == .qkv) 3456 else 1152;
    const k = switch (op) {
        .embed => 4,
        .norm => 1152,
        .attention => 72,
        else => 1,
    };
    return &.{
        .{ .rows = 8, .n = n, .k = k },
        .{ .rows = 16, .n = n, .k = k },
        .{ .rows = 68, .n = n, .k = k },
    };
}

fn depth(s: c.Shape) usize {
    return switch (s.k) {
        4 => 4,
        1152 => 2 * (5 + 5 + 8),
        72 => 72 + 4 * s.rows,
        else => 0,
    };
}

pub const Probe = struct {
    rig: rig_.Rig,
    pipe: M.Pipeline,
    op: Op,
    bad: bool,
    s: c.Shape = undefined,
    b: f.Buffers = .{},

    pub fn init(a: std.mem.Allocator, device: M.Device, queue: M.Queue, pipe: M.Pipeline, op: usize, bad: bool) Probe {
        return .{ .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = pipe, .op = @fromBackingInt(@intCast(op)), .bad = bad };
    }

    pub fn deinit(p: *Probe) void {
        p.rig.deinit();
    }

    const vt = g.hooks(Probe);

    pub fn kernel(p: *Probe) g.Kernel {
        const reduction = p.op == .embed or p.op == .norm or p.op == .attention;
        return .{ .ctx = p, .vt = &vt, .control = if (p.bad) .shapes else null, .spec = .{
            .name = ops[@backingInt(p.op)],
            .accum = if (reduction) .f32 else .none,
            .depth = depth,
            .ops = if (reduction) 10 else 0,
            .out = .bf16,
            .in_place = p.op == .gelu or p.op == .residual,
            .served = switch (p.op) {
                inline else => |op| shapes(op),
            },
            .tiles = .{ .{ .size = if (p.op == .gelu) 0 else 64, .step = 4, .min = 4 }, .{}, .{} },
        } };
    }

    pub fn count(p: *Probe) usize {
        return p.s.rows * p.s.n;
    }

    fn width(p: *Probe) u32 {
        return if (p.s.rows % 8 == 0) 4 else 2;
    }

    pub fn prepare(p: *Probe, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        p.rig.reset();
        p.s = s;
        p.b = .{};
        const b = &p.b;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const n = p.count();
        try b.input(&p.rig, u16, n, rng);
        const x = b.data(u16, 0);
        switch (p.op) {
            .embed => {
                try b.input(&p.rig, u16, 48 * 48 * 1152, rng);
                try b.input(&p.rig, u32, s.rows * 4, rng);
                try b.input(&p.rig, f32, s.rows * 4, rng);
                for (0..s.rows) |r| {
                    const start = (r * 31 % 47) * 48 + r * 19 % 47;
                    for ([_]usize{ 0, 1, 48, 49 }, [_]f32{ 0.375, 0.125, 0.375, 0.125 }, 0..) |off, w, t| {
                        b.data(u32, 2)[4 * r + t] = @intCast(start + off);
                        b.data(f32, 3)[4 * r + t] = if (fill == .stress) 0.25 else w;
                        if (fill == .stress) b.data(u16, 1)[(start + off) * 1152] = c.toBf16(f.cancellation[t]);
                    }
                    if (fill == .stress) x[r * 1152] = 0;
                }
                b.push(try p.rig.output(n * 2));
            },
            .norm => {
                try b.input(&p.rig, u16, 1152, rng);
                try b.input(&p.rig, u16, 1152, rng);
                if (fill == .stress) {
                    // Zero mean, variance 256.25, then subtract a near-unit normalized value.
                    for (x[0..n], 0..) |*v, i| {
                        const a: f32 = if (i % 576 == 0) 20 else 16;
                        v.* = c.toBf16(if (i % 1152 < 576) a else -a);
                    }
                    @memset(b.data(u16, 1)[0..1152], c.toBf16(1));
                    @memset(b.data(u16, 2)[0..1152], c.toBf16(-1));
                }
                b.push(try p.rig.output(n * 2));
            },
            .qkv => {
                for (0..3) |_| b.push(try p.rig.output(n / 3 * 2));
                try b.input(&p.rig, f32, 18, rng);
                for (0..18) |i| b.data(f32, 4)[i] = std.math.pow(f32, 10000, -@as(f32, @floatFromInt(i)) / 18);
            },
            .attention => {
                try b.input(&p.rig, u16, n, rng);
                try b.input(&p.rig, u16, n, rng);
                if (fill == .stress) {
                    @memset(x[0..n], 0);
                    for (0..n) |i| b.data(u16, 2)[i] = c.toBf16(f.cancellation[(i / 72) % 4]);
                }
                b.push(try p.rig.output(n * 2));
            },
            .gelu, .residual => {
                if (p.op == .residual) {
                    try b.input(&p.rig, u16, n, rng);
                } else {
                    for (x[0..n]) |*v| v.* = c.toBf16(c.fromBf16(v.*) * 6);
                }
                try b.inOut(&p.rig, 0, 2 * n);
            },
        }
        if (fill == .nonfinite) {
            const slot: usize = if (p.op == .attention) 2 else 0;
            const stride = if (p.op == .attention) 72 else s.n;
            for (f.exceptional) |v| b.data(u16, slot)[v.row * stride + v.col] = c.toBf16(v.value);
        }
        return true;
    }

    pub fn run(p: *Probe) !void {
        p.b.restore(&p.rig);
        const pass = p.rig.begin();
        const e = pass.e;
        e.setPipeline(p.pipe);
        p.b.bind(e);
        const rows: u32 = @intCast(p.s.rows);
        const group = M.Size.of(128, 1, 1);
        switch (p.op) {
            .embed => {
                // The control omits the last patch.
                e.dispatchThreads(M.Size.of(1152, rows - @as(u32, @intFromBool(p.bad)), 1), group);
            },
            .norm => {
                if (p.bad) e.setBuffer(p.b.slots[2].buf, p.b.slots[2].off, 1);
                e.dispatchGroups(M.Size.of(rows, 1, 1), M.Size.of(256, 1, 1));
            },
            .qkv => {
                e.setValue(if (p.bad) @as(u32, 2) else p.width(), 5);
                e.setValue(rows, 6);
                e.dispatchThreads(M.Size.of(72, 16, rows), M.Size.of(72, 1, 1));
            },
            .attention => {
                e.setValue(rows, 4);
                e.setValue(if (p.bad) @as(f32, 1) else scale, 5);
                e.dispatchGroups(M.Size.of((rows + 63) / 64, 16, 1), M.Size.of(64, 1, 1));
            },
            .gelu, .residual => {
                if (p.op == .gelu) {
                    e.setValue(@as(u32, @intFromBool((p.s.n == 4608) != p.bad)), 1);
                } else if (p.bad) {
                    const x = p.b.original.?;
                    e.setBuffer(x.buf, x.off, 1);
                }
                e.dispatchThreads(M.Size.of(p.count(), 1, 1), group);
            },
        }
        e.barrier();
        try p.rig.finish(pass);
    }

    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        p.evaluate(.{}, want, mag);
    }

    pub fn simulate(p: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        p.evaluate(.{ .acc = acc, .order = order }, out, null);
    }

    pub fn bounds(p: *Probe, _: []const f64, mag: []const f64, allow: []f64) !void {
        // Account for angle/trig and GELU inner error even where cancellation makes the result tiny.
        if (p.op == .qkv or p.op == .gelu) {
            for (allow, mag) |*a, m| a.* += 8 * c.unit(.f32) * m;
        }
    }

    fn evaluate(p: *Probe, sum: f.Sum, out: []f64, mag: ?[]f64) void {
        const b = &p.b;
        if (mag) |m| @memset(m, 0);
        switch (p.op) {
            .embed => for (out, 0..) |*y, i| {
                var terms: [4]f64 = undefined;
                for (&terms, 0..) |*v, t| {
                    const j = i / 1152 * 4 + t;
                    v.* = b.half(1, @as(usize, b.data(u32, 2)[j]) * 1152 + i % 1152) * b.float(3, j);
                    if (mag) |m| m[i] += @abs(v.*);
                }
                y.* = b.half(0, i) + f.bf(sum.of(&terms));
            },
            .norm => for (0..p.s.rows) |r| {
                var terms: [1152]f64 = undefined;
                const base = r * 1152;
                for (&terms, 0..) |*v, i| v.* = b.half(0, base + i);
                const mean = sum.of(&terms) / 1152;
                for (&terms) |*v| v.* = (v.* - mean) * (v.* - mean);
                const inv = 1 / @sqrt(sum.of(&terms) / 1152 + 1e-6);
                for (0..1152) |i| {
                    const z = (b.half(0, base + i) - mean) * inv * b.half(1, i);
                    out[base + i] = z + b.half(2, i);
                    if (mag) |m| m[base + i] = @abs(z) + @abs(b.half(2, i));
                }
            },
            .qkv => p.rotary(out, mag.?),
            .attention => p.attention(sum, out, mag),
            .gelu => for (out, 0..) |*y, i| {
                const x = b.half(0, i);
                const t = if (p.s.n == 4608) erf(x / std.math.sqrt2) else std.math.tanh(@sqrt(2.0 / std.math.pi) * (x + 0.044715 * x * x * x));
                y.* = 0.5 * x * (1 + t);
                mag.?[i] = @abs(x);
            },
            .residual => for (out, 0..) |*y, i| {
                y.* = b.half(0, i) + b.half(1, i);
            },
        }
    }

    fn rotary(p: *Probe, out: []f64, mag: []f64) void {
        const b = &p.b;
        const rows = p.s.rows;
        const plane = rows * 1152;
        const width_: usize = p.width();
        for (0..rows) |r| {
            const y = r / (2 * width_) * 2 + r / 2 % 2;
            const x = r / 4 * 2 % width_ + r % 2;
            for (0..16) |h| for (0..36) |d| {
                const angle = @as(f64, @floatFromInt(if (d < 18) y else x)) * b.float(4, d % 18);
                const src = r * 3456 + h * 72 + d;
                const dst = (h * rows + r) * 72 + d;
                for (0..2) |j| {
                    const a = b.half(0, src + j * 1152);
                    const v = b.half(0, src + j * 1152 + 36);
                    const i = dst + j * plane;
                    out[i] = a * @cos(angle) - v * @sin(angle);
                    out[i + 36] = a * @sin(angle) + v * @cos(angle);
                    mag[i] = (@abs(a) + @abs(v)) * (1 + @abs(angle));
                    mag[i + 36] = mag[i];
                    out[dst + 2 * plane + j * 36] = b.half(0, src + 2304 + j * 36);
                }
            };
        }
    }

    fn attention(p: *Probe, sum: f.Sum, out: []f64, mag: ?[]f64) void {
        const b = &p.b;
        const n = p.s.rows;
        var scores: [68]f64 = undefined;
        var terms: [72]f64 = undefined;
        for (0..16) |h| for (0..n) |r| {
            const base = h * n * 72;
            var top = -std.math.inf(f64);
            for (scores[0..n], 0..) |*s, j| {
                for (&terms, 0..) |*v, d| v.* = b.half(0, base + r * 72 + d) * scale * b.half(1, base + j * 72 + d);
                s.* = sum.of(&terms);
                top = @max(top, s.*);
            }
            for (scores[0..n]) |*s| s.* = @exp(s.* - top);
            const total = sum.of(scores[0..n]);
            for (0..72) |d| {
                const i = r * 1152 + h * 72 + d;
                for (terms[0..n], 0..) |*v, j| {
                    v.* = scores[j] * b.half(2, base + j * 72 + d);
                    if (mag) |m| m[i] += @abs(v.*) / total;
                }
                out[i] = sum.of(terms[0..n]) / total;
            }
        };
    }
};
