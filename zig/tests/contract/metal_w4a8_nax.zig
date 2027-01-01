// Additive W4A8/W8A8 operators in the full Metal runner; integer-valued BF16 inputs isolate GEMM correctness.
const std = @import("std");
const mtl = @import("metal");
const ct = @import("contract");
const c = ct.spec;
const g = ct.gates;
const q = @import("w4a8_nax");
const rig_ = @import("rig.zig");
const shapes = [_]c.Shape{ .{ .rows = 1, .n = 32, .k = 64 }, .{ .rows = 127, .n = 64, .k = 256 }, .{ .rows = 129, .n = 96, .k = 192 } };
fn depth(s: c.Shape) usize {
    return s.k / 64 * 3 + 64;
}
fn name(kind: usize, bad: bool) []const u8 {
    return ([_][2][]const u8{
        .{ "w4a8 signed NAX", "w4a8 signed NAX guard control" },
        .{ "w4a8 unsigned NAX", "w4a8 unsigned NAX guard control" },
        .{ "w8a8 signed NAX", "w8a8 signed NAX guard control" },
    })[kind][@intFromBool(bad)];
}
pub const Probe = struct {
    arena: std.heap.ArenaAllocator,
    rig: rig_.Rig,
    built: q.Built,
    kind: usize,
    bad: bool,
    shape: c.Shape = undefined,
    values: []u16 = &.{},
    weights: []i8 = &.{},
    x: rig_.Ref = undefined,
    xq: rig_.Ref = undefined,
    xs: rig_.Ref = undefined,
    sums: rig_.Ref = undefined,
    w: rig_.Ref = undefined,
    y: rig_.Ref = undefined,
    fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kind: usize, bad: bool) !Probe {
        return .{ .arena = .init(a), .rig = .{ .a = a, .device = device, .queue = queue }, .built = try q.initPipes(device, a), .kind = kind, .bad = bad };
    }
    fn deinit(p: *Probe) void {
        for (p.built.pipes) |pipe| pipe.deinit();
        p.built.lib.deinit();
        p.rig.deinit();
        p.arena.deinit();
    }
    fn spec(p: *Probe) c.Spec {
        return .{ .name = name(p.kind, p.bad), .accum = .f32, .depth = depth, .out = .bf16, .nan = .{ .stated = "Any nonfinite BF16 activation makes its entire quantization group NaN" }, .tiles = .{ .{ .size = 128 }, .{ .size = 32, .step = 32, .min = 32 }, .{ .size = 64, .step = 64, .min = 64 } }, .served = &shapes };
    }
    pub fn prepare(p: *Probe, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        const m = std.math.cast(u32, s.rows) orelse return false;
        const n = std.math.cast(u32, s.n) orelse return false;
        const k = std.math.cast(u32, s.k) orelse return false;
        const layout = q.contract.Layout.init(m, n, k, m) catch return false;
        p.rig.reset();
        _ = p.arena.reset(.retain_capacity);
        const a = p.arena.allocator();
        p.shape = s;
        p.values = try a.alloc(u16, s.rows * s.k);
        p.weights = try a.alloc(i8, s.n * s.k);
        var rng = std.Random.DefaultPrng.init(seed);
        for (p.values, 0..) |*v, i| v.* = c.toBf16(if (i % 64 == 63) 127 else @floatFromInt(rng.random().intRangeAtMost(i16, -7, 7)));
        if (fill == .stress) for (p.values) |*v| {
            v.* = c.toBf16(127);
        };
        if (fill == .nonfinite) for (0..s.rows) |row| {
            p.values[row * s.k] = c.toBf16(if (row % 2 == 0) std.math.nan(f32) else std.math.inf(f32));
        };
        const raw4 = try a.alloc(u8, s.n * s.k / 2);
        @memset(raw4, 0);
        for (p.weights, 0..) |*v, i| {
            const value: i8 = if (fill == .stress) (if (i % s.k < s.k / 2) @as(i8, 7) else -7) else rng.random().intRangeAtMost(i8, -7, 7);
            v.* = value;
            const code: u8 = @intCast(@as(i16, value) + 8);
            raw4[i / 2] |= code << @as(u3, @intCast((i % 2) * 4));
        }
        const sc = try a.alloc(u16, s.n * s.k / 64);
        @memset(sc, c.toBf16(1));
        const bi = try a.alloc(u16, sc.len);
        @memset(bi, c.toBf16(if (p.kind == 2) 0 else -8));
        const weight_bytes = try a.alloc(u8, if (p.kind == 2) layout.w8_bytes else layout.w4_bytes);
        if (p.kind == 2) try q.packI8Tiles(weight_bytes, p.weights, sc, bi, s.n, s.k) else try q.packQ4Tiles(weight_bytes, raw4, sc, bi, s.n, s.k, p.kind == 0);
        p.x = try p.rig.input(std.mem.sliceAsBytes(p.values));
        p.w = try p.rig.input(weight_bytes);
        p.xq = try p.rig.scratch(layout.xq_bytes);
        p.xs = try p.rig.scratch(layout.stats_bytes);
        p.sums = try p.rig.scratch(layout.stats_bytes);
        p.y = try p.rig.output(layout.y_bytes);
        return true;
    }
    pub fn run(p: *Probe) !void {
        const pass = p.rig.begin();
        const s = p.shape;
        var finishing = false;
        defer if (!finishing) {
            pass.e.end();
            pass.pool.pop();
        };
        try q.quantX(pass.e, p.built.pipes, p.x, p.xq, p.xs, p.sums, @intCast(s.rows), @intCast(s.k), @intCast(s.rows));
        switch (p.kind) {
            0 => try q.denseSignedI4(pass.e, p.built.pipes, p.xq, p.w, p.xs, p.sums, p.y, @intCast(s.rows), @intCast(s.n), @intCast(s.k), @intCast(s.rows)),
            1 => try q.denseUnsignedU4TgXor(pass.e, p.built.pipes, p.xq, p.w, p.xs, p.sums, p.y, @intCast(s.rows), @intCast(s.n), @intCast(s.k), @intCast(s.rows)),
            else => try q.denseSignedI8(pass.e, p.built.pipes, p.xq, p.w, p.xs, p.sums, p.y, @intCast(s.rows), @intCast(s.n), @intCast(s.k), @intCast(s.rows)),
        }
        finishing = true;
        try p.rig.finish(pass);
        if (p.bad) p.y.buf.contents()[p.y.off + p.count() * 2] = 0;
    }
    pub fn count(p: *Probe) usize {
        return p.shape.rows * p.shape.n;
    }
    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        const s = p.shape;
        for (0..s.rows) |row| for (0..s.n) |col| {
            var sum: f64 = 0;
            var magnitude: f64 = 0;
            for (0..s.k) |i| {
                const x = c.fromBf16(p.values[row * s.k + i]);
                const product = x * @as(f64, @floatFromInt(p.weights[col * s.k + i]));
                sum += product;
                magnitude += @abs(product);
            }
            want[row * s.n + col] = if (!std.math.isFinite(sum)) std.math.nan(f64) else sum;
            mag[row * s.n + col] = magnitude;
        };
    }
    pub fn simulate(p: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        const terms = try p.arena.allocator().alloc(f64, p.shape.k);
        for (0..p.shape.rows) |row| for (0..p.shape.n) |col| {
            for (terms, 0..) |*v, i| v.* = c.fromBf16(p.values[row * p.shape.k + i]) * @as(f64, @floatFromInt(p.weights[col * p.shape.k + i]));
            out[row * p.shape.n + col] = ct.rows.sumIn(acc, order, terms);
        };
    }
};
pub const Suite = struct {
    a: std.mem.Allocator,
    probes: [6]Probe = undefined,
    made: usize = 0,
    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        for (0..3) |kind| for ([_]bool{ false, true }) |bad| {
            if (only) |text| if (std.mem.indexOf(u8, name(kind, bad), text) == null) continue;
            s.probes[s.made] = try Probe.init(a, device, queue, kind, bad);
            s.made += 1;
            const p = &s.probes[s.made - 1];
            try kernels.append(a, .{ .spec = p.spec(), .ctx = p, .vt = comptime &g.hooks(Probe), .control = if (bad) .repeat else null });
        };
        return s;
    }
    pub fn destroy(s: *Suite) void {
        for (s.probes[0..s.made]) |*p| p.deinit();
        s.a.destroy(s);
    }
};
test {
    std.testing.refAllDecls(Probe);
}
