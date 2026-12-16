//! Clef-2 hyper-connections and per-layer embeddings, including both branch formats and rolling PLE state.
const std = @import("std");
const M = @import("metal");
const contract = @import("contract");
const g = contract.gates;
const c = contract.spec;
const rig_ = @import("rig.zig");
const f = @import("metal_clef_hc_fixture.zig");

const Op = enum { expand, norm, combine, inject, gate, conv };
pub const ops = [_][]const u8{ "clef_expand", "clef_norm", "clef_combine", "clef_inject", "clef_ple_gate", "clef_ple_conv" };
const dim = 2048;
const hidden = 4 * dim;
const history = 9 * hidden;

fn shapes(comptime op: Op) []const c.Shape {
    const k = switch (op) {
        .norm, .gate => dim,
        .combine, .conv => 4,
        .expand, .inject => 1,
    };
    const n = if (op == .combine) dim else hidden;
    return &.{
        .{ .rows = 2, .n = n, .k = k },
        .{ .rows = 1, .n = n, .k = k },
        .{ .rows = 3, .n = n, .k = k },
        .{ .rows = 4, .n = n, .k = k },
        .{ .rows = 10, .n = n, .k = k },
        .{ .rows = 64, .n = n, .k = k },
    };
}

fn depth(s: c.Shape) usize {
    return switch (s.k) {
        dim => 16 + 3 + 5,
        4 => 4,
        else => 0,
    };
}

fn sigmoid(x: f64) f64 {
    return 1 / (1 + @exp(-x));
}

fn invRms(sum: f.Sum, x: *const [dim]f64) f64 {
    var squares: [dim]f64 = undefined;
    for (&squares, x) |*v, y| v.* = y * y;
    return 1 / @sqrt(sum.of(&squares) / dim + 1e-6);
}

pub const Probe = struct {
    rig: rig_.Rig,
    pipe: M.Pipeline,
    op: Op,
    bad: bool,
    s: c.Shape = undefined,
    b: f.Buffers = .{},
    wide: rig_.Ref = undefined,

    pub fn init(a: std.mem.Allocator, device: M.Device, queue: M.Queue, pipe: M.Pipeline, op: usize, bad: bool) Probe {
        return .{ .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = pipe, .op = @fromBackingInt(@intCast(op)), .bad = bad };
    }

    pub fn deinit(p: *Probe) void {
        p.rig.deinit();
    }

    const vt = g.hooks(Probe);

    pub fn kernel(p: *Probe) g.Kernel {
        const reduction = p.op != .expand and p.op != .inject;
        return .{ .ctx = p, .vt = &vt, .control = if (p.bad) .shapes else null, .spec = .{
            .name = ops[@backingInt(p.op)],
            .accum = if (reduction) .f32 else .none,
            .depth = depth,
            .ops = switch (p.op) {
                .norm => 6,
                .gate => 12,
                .inject, .conv => 2,
                else => 0,
            },
            .out = if (p.op == .combine) .bf16 else .f32,
            .in_place = p.op == .inject or p.op == .conv,
            .served = switch (p.op) {
                inline else => |op| shapes(op),
            },
            .tiles = .{ .{ .size = 9 }, .{}, .{} },
        } };
    }

    fn first(p: *Probe) bool {
        return p.s.rows % 2 != 0;
    }

    fn fpBranch(p: *Probe) bool {
        return p.s.rows & 2 != 0;
    }

    fn stride(p: *Probe) usize {
        return if (p.s.rows <= 10 and !p.first()) history else 0;
    }

    fn secondary(p: *Probe) usize {
        return switch (p.op) {
            .norm, .gate => p.s.rows * hidden,
            .conv => history + (p.s.rows - 1) * p.stride(),
            else => 0,
        };
    }

    pub fn count(p: *Probe) usize {
        return p.s.rows * p.s.n + p.secondary();
    }

    pub fn prepare(p: *Probe, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        p.rig.reset();
        p.s = s;
        p.b = .{};
        const b = &p.b;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const n = s.rows * hidden;
        switch (p.op) {
            .expand => {
                try b.input(&p.rig, u16, n, rng);
                b.push(try p.rig.output(n * 4));
            },
            .norm => {
                try b.input(&p.rig, f32, n, rng);
                try b.input(&p.rig, f32, hidden, rng);
                if (fill == .stress) {
                    for (0..n) |i| b.data(f32, 0)[i] = if (i % dim == 0) 32 else 16;
                }
                b.push(try p.rig.output(n * 4));
            },
            .combine => {
                try b.input(&p.rig, u16, n, rng);
                try b.input(&p.rig, f32, n, rng);
                if (fill == .stress) {
                    @memset(b.data(u16, 0)[0..n], 0);
                    for (0..n) |i| b.data(f32, 1)[i] = f.cancellation[i / dim % 4];
                }
                b.push(try p.rig.output(n / 4 * 2));
            },
            .inject => {
                try b.input(&p.rig, f32, n, rng);
                if (p.fpBranch()) {
                    try b.input(&p.rig, f32, n / 4, rng);
                    // Give the expert branch low bits that the first layer must discard.
                    for (b.data(f32, 1)[0 .. n / 4]) |*v| v.* += 0x1p-10;
                } else try b.input(&p.rig, u16, n / 4, rng);
                try b.input(&p.rig, u16, s.rows * 4, rng);
                try b.inOut(&p.rig, 0, n * 4);
            },
            .gate => {
                try b.input(&p.rig, u16, s.rows * 5 * dim, rng);
                try b.input(&p.rig, f32, n, rng);
                for (0..3) |_| try b.input(&p.rig, f32, hidden, rng);
                // Different RMS per stream and operand, with exactly representable squares.
                for (0..s.rows) |r| for (0..hidden) |i| {
                    const j = r * 5 * dim + i;
                    const k = r * hidden + i;
                    const key: f32 = if (i / dim % 2 == 0) 0.5 else 2;
                    const query: f32 = if (i / dim < 2) 4 else 1;
                    b.data(u16, 0)[j] = c.toBf16(if (b.half(0, j) >= 0) key else -key);
                    b.data(f32, 1)[k] = if (b.float(1, k) >= 0) query else -query;
                };
                if (fill == .stress) {
                    @memset(b.data(u16, 0)[0 .. s.rows * 5 * dim], c.toBf16(1));
                    @memset(b.data(f32, 1)[0..n], 1);
                    @memset(b.data(f32, 2)[0..hidden], 1);
                    // Cancel the surviving unit too, giving alpha = 1/2 and exact downstream squares in FP32.
                    for (0..hidden) |i| b.data(f32, 3)[i] = switch (i % dim) {
                        0...3 => f.cancellation[i % dim],
                        4 => -1,
                        else => 0,
                    };
                }
                b.push(try p.rig.output(n * 4));
            },
            .conv => {
                try b.input(&p.rig, u16, history, rng);
                try b.input(&p.rig, u16, n, rng);
                try b.input(&p.rig, f32, hidden * 4, rng);
                try b.input(&p.rig, f32, n, rng);
                try b.input(&p.rig, f32, n, rng);
                if (fill == .stress) {
                    @memset(b.data(u16, 0)[0..history], c.toBf16(1));
                    @memset(b.data(u16, 1)[0..n], c.toBf16(1));
                    for (0..hidden * 4) |i| b.data(f32, 2)[i] = f.cancellation[i % 4];
                }
                try b.inOut(&p.rig, 4, n * 4);
            },
        }
        if (fill == .nonfinite) {
            for (f.exceptional) |x| {
                const i = x.row * hidden + x.col;
                switch (p.op) {
                    .expand => b.data(u16, 0)[i] = c.toBf16(x.value),
                    .combine => b.data(f32, 1)[i] = x.value,
                    .norm, .inject => b.data(f32, 0)[i] = x.value,
                    .gate => b.data(u16, 0)[x.row * 5 * dim + hidden + x.col] = c.toBf16(x.value),
                    .conv => b.data(u16, 1)[i] = c.toBf16(x.value),
                }
            }
        }
        // The harness has one element type. Widen the second result losslessly after the dispatch.
        const extra = p.secondary();
        if (extra != 0) {
            const aux = try p.rig.scratch(extra * 2);
            @memset(p.rig.bytes(aux, extra * 2), 0xff);
            b.push(aux);
            p.wide = try p.rig.output(extra * 4);
        }
        return true;
    }

    pub fn run(p: *Probe) !void {
        const b = &p.b;
        b.restore(&p.rig);
        const pass = p.rig.begin();
        const e = pass.e;
        e.setPipeline(p.pipe);
        b.bind(e);
        const group = M.Size.of(128, 1, 1);
        const n = p.s.rows;
        const head: u32 = @intFromBool(p.first() != p.bad);
        switch (p.op) {
            .expand => e.dispatchThreads(M.Size.of(n * hidden - @as(usize, @intFromBool(p.bad)), 1, 1), group),
            .norm, .gate => {
                if (p.op == .norm) e.setValue(head, 4) else if (p.bad) e.setBuffer(b.slots[2].buf, b.slots[2].off, 4);
                e.dispatchGroups(M.Size.of(n * 4, 1, 1), M.Size.of(32, 1, 1));
            },
            .combine, .inject => {
                if (p.op == .combine) e.setValue(head, 3) else e.setValue([2]u32{ head, @intFromBool(p.fpBranch()) }, 3);
                e.dispatchThreads(M.Size.of(n * p.s.n, 1, 1), group);
            },
            .conv => {
                e.setValue(@as(u64, if (p.bad) 0 else p.stride()), 6);
                e.dispatchThreads(M.Size.of(hidden, n, 1), group);
            },
        }
        e.barrier();
        try p.rig.finish(pass);
        if (p.secondary() != 0) {
            const wide: [*]f32 = @ptrCast(@alignCast(p.wide.buf.contents() + p.wide.off));
            for (0..p.secondary()) |i| wide[i] = c.fromBf16(b.data(u16, b.len - 1)[i]);
        }
    }

    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        p.evaluate(.{}, want, mag);
    }

    pub fn simulate(p: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        p.evaluate(.{ .acc = acc, .order = order }, out, null);
    }

    pub fn bounds(p: *Probe, want: []const f64, _: []const f64, allow: []f64) !void {
        const n = p.s.rows * hidden;
        // Projected and first-layer normalized values have one final BF16 rounding.
        if (p.op == .norm or p.op == .gate) {
            const start: usize = if (p.op == .norm and p.first()) 0 else n;
            for (allow[start..], want[start..]) |*a, w| a.* += c.unit(.bf16) * (@abs(w) + a.*);
        }
        if (p.op == .conv) @memset(allow[n..], 0);
        if (p.op == .expand) @memset(allow, 0);
    }

    fn evaluate(p: *Probe, sum: f.Sum, out: []f64, mag: ?[]f64) void {
        const b = &p.b;
        const n = p.s.rows * hidden;
        if (mag) |m| @memset(m, 0);
        switch (p.op) {
            .expand => for (out, 0..) |*y, i| {
                y.* = b.half(0, i);
            },
            .norm => for (0..n / dim) |r| {
                var x: [dim]f64 = undefined;
                for (&x, 0..) |*v, j| v.* = b.float(0, r * dim + j);
                const inv = invRms(sum, &x);
                for (x, 0..) |v, j| {
                    const i = r * dim + j;
                    const y = v * inv * b.float(1, i % hidden);
                    out[i] = y;
                    out[i + n] = y;
                    if (mag) |m| {
                        m[i] = @abs(y);
                        m[i + n] = @abs(y);
                    }
                }
            },
            .combine => for (out, 0..) |*y, i| {
                var terms: [4]f64 = undefined;
                for (&terms, 0..) |*v, stream| {
                    const j = i / dim * hidden + stream * dim + i % dim;
                    const product = f.bf(sigmoid(b.half(0, j))) * b.float(1, j);
                    v.* = if (p.first()) f.bf(product) else product;
                    if (mag) |m| m[i] += @abs(v.*) / 4;
                }
                y.* = sum.of(&terms) / 4;
            },
            .inject => for (out, 0..) |*y, i| {
                const j = i / hidden * dim + i % dim;
                const branch = if (p.fpBranch()) b.float(1, j) else b.half(1, j);
                const product = (if (p.first()) f.bf(branch) else branch) * b.half(2, i / dim);
                const z = b.float(0, i) + (if (p.first() or !p.fpBranch()) f.bf(product) else product);
                y.* = if (p.first()) f.bf(z) else z;
            },
            .gate => p.evaluateGate(sum, out, mag),
            .conv => p.evaluateConv(sum, out, mag),
        }
    }

    fn evaluateGate(p: *Probe, sum: f.Sum, out: []f64, mag: ?[]f64) void {
        const b = &p.b;
        const n = p.s.rows * hidden;
        for (0..n / dim) |r| {
            const stream = r % 4 * dim;
            const kv = r / 4 * 5 * dim;
            var key: [dim]f64 = undefined;
            var query: [dim]f64 = undefined;
            var terms: [dim]f64 = undefined;
            for (0..dim) |j| {
                key[j] = b.half(0, kv + stream + j);
                query[j] = b.float(1, r * dim + j);
            }
            const ki = invRms(sum, &key);
            const qi = invRms(sum, &query);
            for (&terms, 0..) |*v, j| {
                const k = f.bf(key[j] * ki * b.float(2, stream + j));
                const q = f.bf(query[j] * qi * b.float(3, stream + j));
                v.* = f.bf(k * q);
            }
            const score = sum.of(&terms) / @sqrt(@as(f64, dim));
            const alpha = sigmoid(if (score == 0) 0 else std.math.copysign(@sqrt(@max(1e-6, @abs(score))), score));
            for (&terms, 0..) |*v, j| v.* = alpha * b.half(0, kv + hidden + j);
            const inv = invRms(sum, &terms);
            for (terms, 0..) |v, j| {
                const i = r * dim + j;
                out[i] = v;
                out[i + n] = v * inv * b.float(4, stream + j);
                if (mag) |m| {
                    m[i] = @abs(v);
                    m[i + n] = @abs(out[i + n]);
                }
            }
        }
    }

    fn state(p: *Probe, i: usize) f64 {
        return if (i < history) p.b.half(0, i) else p.b.half(1, i - history);
    }

    fn evaluateConv(p: *Probe, sum: f.Sum, out: []f64, mag: ?[]f64) void {
        const b = &p.b;
        const n = p.s.rows * hidden;
        for (0..n) |i| {
            var terms: [4]f64 = undefined;
            for (&terms, 0..) |*v, t| v.* = p.state(i + t * 3 * hidden) * b.float(2, i % hidden * 4 + t);
            const y = f.bf(sum.of(&terms));
            const act = f.bf(y * sigmoid(y));
            out[i] = b.float(4, i) + (b.float(3, i) + act);
            if (mag) |m| m[i] = @abs(b.float(4, i)) + @abs(b.float(3, i)) + @abs(act);
        }
        for (out[n..], 0..) |*v, i| {
            const end = if (p.stride() == 0) n else (i / history + 1) * hidden;
            v.* = p.state(end + i % history);
        }
    }
};
