//! Prep, BF16 router and fused residual tail. Each output plane is independently guarded and referenced.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const ct = core.contract;
const c = ct.spec;
const g = ct.gates;
const cat = ct.gemma_moe;
const ref = cat.ref;
const bf = core.bf16_round;
const Rig = @import("contract_rig.zig").Rig;
pub const Port = enum { first, second, sums };
pub const Case = struct {
    rig: Rig,
    kind: cat.Kind,
    port: Port = .first,
    f: cuda.Function,
    fault: bool = false,
    fill: g.Fill = .random,
    arena: ?std.heap.ArenaAllocator = null,
    shape: c.Shape = undefined,
    host: [9][]f64 = @splat(&.{}),
    dev: [9]u64 = @splat(0),
    outs: [3]u64 = @splat(0),
    pub fn deinit(x: *Case) void {
        if (x.arena) |*a| a.deinit();
        x.rig.deinit();
    }
    pub fn kernel(x: *Case) g.Kernel {
        var s = cat.spec(x.kind);
        s.name = if (x.fault) cat.controlName(x.kind) else cat.portName(x.kind, @backingInt(x.port));
        if (x.port == .sums) {
            s.out = .f32;
            s.ops += 6;
        }
        if (x.kind != .router) s.sums.why = "normalization and checkpoint rounding can hide reduced sums; margins are printed for both accumulators";
        return .{ .spec = s, .ctx = x, .vt = &vt, .control = if (x.fault) .shapes else null };
    }
    const vt = g.hooks(Case);
    fn input(x: *Case, a: std.mem.Allocator, n: usize, rng: std.Random, stress: bool) !struct { []f64, u64 } {
        const h = try a.alloc(f64, n);
        const bits = try a.alloc(u16, n);
        for (h, bits) |*v, *b| {
            const val: f32 = @floatFromInt(1 + rng.uintLessThan(u32, if (stress) 127 else 15));
            b.* = bf.bits(val / (if (stress) @as(f32, 1) else 8));
            v.* = bf.value(b.*);
        }
        return .{ h, try x.rig.input(std.mem.sliceAsBytes(bits)) };
    }
    pub fn prepare(x: *Case, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or (x.kind != .router and (s.n != 2816 or s.k != 8)) or (x.kind == .router and (s.n != 128 or s.k != 2816))) return false;
        x.rig.reset();
        if (x.arena) |*a| a.deinit();
        x.arena = .init(x.rig.gpu.gpa);
        const a = x.arena.?.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        x.shape = s;
        x.fill = fill;
        const n = if (x.kind == .router) s.k else s.n;
        const lens: []const usize = switch (x.kind) {
            .prep => &.{ s.rows * n, n, n },
            .router => &.{ s.rows * n, s.n * n },
            else => &.{ s.rows * n, s.rows * 8 * n, s.rows * 8, s.rows * n, n, n, n, 1, n },
        };
        for (lens, 0..) |len, i| {
            const pair = try x.input(a, len, rng, fill == .stress);
            x.host[i] = pair[0];
            x.dev[i] = pair[1];
            if (x.kind == .combine and i == 2) {
                const weights = try a.alloc(f32, len);
                for (weights, x.host[i]) |*w, v| w.* = @floatCast(v / 8);
                for (x.host[i], weights) |*v, w| v.* = w;
                x.dev[i] = try x.rig.input(std.mem.sliceAsBytes(weights));
            }
        }
        if (x.kind == .router and fill == .stress) ref.routerStress(x.host[0], x.host[1], n, seed);
        if (fill == .nonfinite) {
            for ([_]f64{ std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64), std.math.inf(f64) }, 0..) |v, r| x.host[0][r * n] = v;
            x.host[0][3 * n + 1] = -std.math.inf(f64);
        }
        // Publish any stress/nonfinite changes without retaining a second input binding.
        for (lens, 0..) |_, i| {
            if (x.kind == .combine and i == 2) continue;
            const bits = try a.alloc(u16, x.host[i].len);
            for (bits, x.host[i]) |*b, v| b.* = bf.bits(@floatCast(v));
            const buffer: cuda.DeviceBuffer = .{ .d = x.rig.gpu.d, .ptr = x.dev[i], .len = bits.len * 2 };
            try buffer.upload(0, std.mem.sliceAsBytes(bits));
        }
        const lengths = [3]usize{ s.rows * s.n * 2, s.rows * s.n * 2, s.rows * s.n / 64 * 4 };
        const ports: usize = if (x.kind == .router) 1 else 3;
        for (0..ports) |i| x.outs[i] = if (i == @backingInt(x.port)) try x.rig.output(lengths[i]) else try x.rig.scratch(lengths[i]);
        return true;
    }
    pub fn run(x: *Case) !void {
        const s = x.shape;
        var a: cuda.Args = .{};
        switch (x.kind) {
            .prep => {
                for (x.dev[0..3]) |p| a.add(p);
                for ([_]u64{ x.outs[0], x.outs[2], x.outs[1] }) |p| a.add(p);
                a.add(@as(c_int, @intCast(s.n)));
                a.add(@as(f32, @floatCast(if (x.fault) 0 else bf.bf16(1.0 / @sqrt(2816.0)))));
                a.add(@as(f32, 1e-6));
            },
            .router => {
                a.add(x.dev[0]);
                a.add(x.dev[1]);
                a.add(x.outs[0]);
                for ([_]usize{ s.rows, s.k - @intFromBool(x.fault), s.n }) |v| a.add(@as(c_int, @intCast(v)));
            },
            .combine => {
                for (x.dev) |p| a.add(p);
                for (x.outs) |p| a.add(p);
                a.add(@as(c_int, @intCast(s.n)));
                a.add(@as(c_int, if (x.fault) 7 else 8));
                a.add(@as(f32, 1e-6));
            },
            else => unreachable,
        }
        try cuda.launch.launch(x.f, .{ .grid = .{ .x = @intCast(if (x.kind == .router) (s.n + 3) / 4 else s.rows), .y = @intCast(if (x.kind == .router) s.rows else 1) }, .block = .{ .x = cat.threads(x.kind) } }, x.rig.s, &a);
        try x.rig.s.synchronize();
    }
    pub fn count(x: *Case) usize {
        return x.shape.rows * x.shape.n / (if (x.port == .sums) @as(usize, 64) else 1);
    }
    fn evaluate(x: *Case, out: []f64, mag: ?[]f64, acc: ?c.Accum, order: g.Order) !void {
        const a = x.arena.?.allocator();
        const s = x.shape;
        const n = if (x.kind == .router) s.k else s.n;
        const first = try a.alloc(f64, s.n);
        const second = try a.alloc(f64, s.n);
        const terms = try a.alloc(f64, n);
        for (0..s.rows) |r| {
            const row = x.host[0][r * n ..][0..n];
            if (x.kind == .router) {
                for (0..s.n) |j| {
                    for (terms, row, x.host[1][j * n ..][0..n]) |*t, v, w| t.* = v * w;
                    const i = r * s.n + j;
                    out[i] = ref.sum(terms, acc, order);
                    if (mag) |m| {
                        m[i] = 0;
                        for (terms) |v| m[i] += @abs(v);
                    }
                }
                continue;
            }
            if (x.kind == .prep) {
                try ref.prep(a, row, x.host[1], x.host[2], bf.bf16(1.0 / @sqrt(2816.0)), first, second, acc, order);
            } else try ref.combine(a, row, x.host[1][r * 8 * n ..][0 .. 8 * n], x.host[2][r * 8 ..][0..8], x.host[3][r * n ..][0..n], .{ x.host[4], x.host[5], x.host[6], x.host[8] }, x.host[7][0], first, second, acc, order);
            const chosen = if (x.port == .second or (x.port == .sums and x.kind == .combine)) second else first;
            if (x.port != .sums) {
                @memcpy(out[r * n ..][0..n], chosen);
                if (mag) |m| for (m[r * n ..][0..n], chosen) |*v, y| {
                    v.* = @abs(y);
                };
            } else for (0..n / 64) |j| {
                const i = r * (n / 64) + j;
                out[i] = 0;
                var magnitude: f64 = 0;
                for (chosen[j * 64 ..][0..64]) |v| {
                    out[i] += v;
                    magnitude += @abs(v);
                }
                if (mag) |m| m[i] = magnitude;
            }
        }
    }
    pub fn reference(x: *Case, out: []f64, mag: []f64) !void {
        try x.evaluate(out, mag, null, .sequential);
    }
    pub fn bounds(x: *Case, want: []const f64, mag: []const f64, allow: []f64) !void {
        const s = cat.spec(x.kind);
        for (want, mag, allow) |w, m, *v| {
            v.* = if (x.kind == .router and x.fill == .stress) c.boundExact(s, w) else c.bound(s, x.shape, w, m);
            if (x.port == .sums) v.* = (8 * 0x1p-8 + c.gamma(64, 0x1p-24)) * m + 0x1p-126;
        }
    }
    pub fn simulate(x: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        try x.evaluate(out, null, acc, order);
    }
};
