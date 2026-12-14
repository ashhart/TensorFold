//! Fixed Qwen4 TP quarters: identical projection inputs and expert slot sums on two and four cards.
const std = @import("std");
const xpu = @import("xpu");
const core = @import("core");
const rig_ = @import("contract_rig.zig");

const c = core.spec;
const g = core.gates;
const hidden = 2048;
const topk = 8;

fn noSum(_: c.Shape) usize {
    return 0;
}

fn depth(_: c.Shape) usize {
    return topk / 2 + 1;
}

pub const Columns = struct {
    const vt = g.hooks(Columns);

    rig: rig_.Rig,
    k: xpu.Kernel,
    control: bool,
    src: ?*anyopaque = null,
    dst: ?*anyopaque = null,
    shape: c.Shape = undefined,
    expected: std.ArrayList(u16) = .empty,

    pub fn init(a: std.mem.Allocator, dev: *rig_.Dev, control: bool) !Columns {
        return .{ .rig = .{ .a = a, .dev = dev }, .k = try dev.kernelFor(.flashnext_fp8, "fn_split_columns", a), .control = control };
    }

    pub fn deinit(self: *Columns) void {
        self.k.deinit();
        self.rig.deinit();
        self.expected.deinit(self.rig.a);
    }

    const served = [_]c.Shape{
        .{ .rows = 2, .n = 128, .k = 1 },
        .{ .rows = 15, .n = 1024, .k = 1 },
        .{ .rows = 16, .n = 1024, .k = 1 },
        .{ .rows = 17, .n = 1024, .k = 1 },
        .{ .rows = 2048, .n = 1024, .k = 1 },
    };

    pub fn kernel(self: *Columns) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.control) "Qwen4 split columns with last work-group dropped" else "Qwen4 split columns",
                .accum = .none,
                .depth = noSum,
                .out = .bf16,
                .served = &served,
                .tiles = .{ .{ .size = 16 }, .{ .size = 256, .step = 32, .min = 128 }, .{} },
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn prepare(self: *Columns, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.a;
        const words = self.count();
        const input = try a.alloc(u16, words);
        defer a.free(input);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (input) |*word| word.* = c.toBf16(rng.float(f32) * 4 - 2);
        if (fill == .nonfinite) {
            input[0] = 0x7f80;
            input[1] = 0xff80;
            input[shape.n] = 0x7fc1;
        }
        try self.expected.resize(a, words);
        for (0..2) |part| for (0..shape.rows) |row| {
            const src = (row * 2 + part) * shape.n;
            const dst = (part * shape.rows + row) * shape.n;
            @memcpy(self.expected.items[dst..][0..shape.n], input[src..][0..shape.n]);
        };
        self.src = try self.rig.input(std.mem.sliceAsBytes(input));
        self.dst = try self.rig.output(words * 2);
        return true;
    }

    pub fn run(self: *Columns) !void {
        const tiles = (self.shape.n + 255) / 256;
        const groups: [3]u32 = .{ @intCast(if (self.control and tiles > 1) tiles - 1 else tiles), @intCast(self.shape.rows), 1 };
        try self.rig.launch(self.k, groups, .{ self.src, self.dst, @as(i32, @intCast(self.shape.n)) });
    }

    pub fn count(self: *Columns) usize {
        return self.shape.rows * self.shape.n * 2;
    }

    pub fn reference(self: *Columns, want: []f64, mag: []f64) !void {
        @memset(mag, 0);
        for (self.expected.items, want) |bits, *w| w.* = c.fromBf16(bits);
    }

    pub fn check(self: *Columns, _: g.Gate) !?[]const u8 {
        const bytes = try self.rig.outputBytes();
        return if (std.mem.eql(u8, bytes, std.mem.sliceAsBytes(self.expected.items))) null else "column bytes changed";
    }
};

pub const Combine = struct {
    const vt = g.hooks(Combine);

    rig: rig_.Rig,
    k: xpu.Kernel,
    control: bool,
    arena: std.heap.ArenaAllocator,
    shape: c.Shape = undefined,
    routed: []f32 = &.{},
    shared: [2][]f32 = .{ &.{}, &.{} },
    weights: []f32 = &.{},
    inputs: [6]?*anyopaque = @splat(null),
    outputs: [2]?*anyopaque = @splat(null),

    pub fn init(a: std.mem.Allocator, dev: *rig_.Dev, control: bool) !Combine {
        return .{
            .rig = .{ .a = a, .dev = dev },
            .k = try dev.kernelFor(.flashnext_fp8, "fn_moe_combine_pair", a),
            .control = control,
            .arena = .init(a),
        };
    }

    pub fn deinit(self: *Combine) void {
        self.k.deinit();
        self.rig.deinit();
        self.arena.deinit();
    }

    const served = [_]c.Shape{
        .{ .rows = 1, .n = hidden, .k = topk },
        .{ .rows = 16, .n = hidden, .k = topk },
        .{ .rows = 17, .n = hidden, .k = topk },
        .{ .rows = 64, .n = hidden, .k = topk },
        .{ .rows = 2048, .n = hidden, .k = topk },
    };

    pub fn kernel(self: *Combine) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.control) "Qwen4 paired MoE with exchanged quarters" else "Qwen4 paired MoE combine",
                .accum = .f32,
                .depth = depth,
                .out = .f32,
                .served = &served,
                .tiles = .{ .{ .size = 16 }, .{}, .{} },
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn prepare(self: *Combine, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        self.shape = shape;
        const a = self.arena.allocator();
        const rows = shape.rows;
        const values = rows * hidden;
        const active = try a.alloc(i32, rows * topk);
        const indices = try a.alloc(i32, rows * (topk + 1));
        self.routed = try a.alloc(f32, values * topk);
        self.weights = try a.alloc(f32, rows * (topk + 1));
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (0..rows) |row| {
            for (0..topk) |slot| {
                const pair = row * topk + slot;
                const expert = (slot % 2) * 64 + slot;
                active[pair] = @intCast((slot << 10) | expert);
                indices[row * (topk + 1) + slot] = @intCast(pair);
            }
            indices[row * (topk + 1) + topk] = -1;
        }
        for (self.routed, 0..) |*v, j| {
            const stress = [_]f32{ 1048576, 4096, -1048576, 4096 };
            v.* = if (fill == .stress) stress[(j / hidden % topk) / 2] else rng.float(f32) * 4 - 2;
        }
        for (self.weights) |*v| v.* = if (fill == .stress) 1 else rng.float(f32);
        if (fill == .nonfinite) {
            self.routed[0] = std.math.nan(f32);
            self.routed[hidden] = std.math.inf(f32);
            self.routed[hidden + 1] = -std.math.inf(f32);
        }
        for (&self.shared, 0..) |*part, i| {
            part.* = try a.alloc(f32, values);
            for (part.*) |*v| v.* = if (fill == .stress) 0 else rng.float(f32) * 2 - 1;
            self.outputs[i] = try self.rig.output(values * 4);
        }
        self.inputs = .{
            try self.rig.input(std.mem.sliceAsBytes(self.routed)),
            try self.rig.input(std.mem.sliceAsBytes(self.shared[0])),
            try self.rig.input(std.mem.sliceAsBytes(self.shared[1])),
            try self.rig.input(std.mem.sliceAsBytes(active)),
            try self.rig.input(std.mem.sliceAsBytes(indices)),
            try self.rig.input(std.mem.sliceAsBytes(self.weights)),
        };
        return true;
    }

    pub fn run(self: *Combine) !void {
        const x = self.inputs;
        const out = if (self.control) [2]?*anyopaque{ self.outputs[1], self.outputs[0] } else self.outputs;
        try self.rig.launch(self.k, .{ hidden / 256, @intCast(self.shape.rows), 1 }, .{
            x[0], x[1], x[2], x[3], x[4], x[5], out[0], out[1],
        });
    }

    pub fn count(self: *Combine) usize {
        return self.shape.rows * hidden * 2;
    }

    fn terms(self: *Combine, i: usize) [5]f64 {
        const values = self.shape.rows * hidden;
        const part = i / values;
        const row = (i % values) / hidden;
        const col = i % hidden;
        const weights = self.weights[row * (topk + 1) ..][0 .. topk + 1];
        var list: [5]f64 = undefined;
        for (0..topk / 2) |s| {
            const slot = s * 2 + part;
            const at = (row * topk + slot) * hidden + col;
            list[s] = @as(f64, self.routed[at]) * weights[slot];
        }
        list[4] = @as(f64, self.shared[part][row * hidden + col]) * weights[topk];
        return list;
    }

    pub fn reference(self: *Combine, want: []f64, mag: []f64) !void {
        for (want, mag, 0..) |*w, *m, i| {
            w.* = 0;
            m.* = 0;
            for (self.terms(i)) |v| {
                w.* += v;
                m.* += @abs(v);
            }
        }
    }

    pub fn simulate(self: *Combine, acc: c.Accum, order: g.Order, out: []f64) !void {
        for (out, 0..) |*v, i| v.* = core.rows.sumIn(acc, order, &self.terms(i));
    }
};
