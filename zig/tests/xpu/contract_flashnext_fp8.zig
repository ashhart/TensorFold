//! Scaled E4M3 routed-down DPAS, checked after one BF16 round at the weight tile.
const std = @import("std");
const xpu = @import("xpu");
const core = @import("core");
const rig_ = @import("contract_rig.zig");

const c = core.spec;
const g = core.gates;
const hidden = 2048;
const inner = 512;
const blocks = hidden * inner / (128 * 128);

pub const Variant = enum { one_row, tiled, scale_control };

fn depth(_: c.Shape) usize {
    return inner + 3;
}

fn e4m3(code: u8) f32 {
    const e = (code >> 3) & 15;
    const m: f32 = @floatFromInt(code & 7);
    const sign: f32 = if (code & 128 == 0) 1 else -1;
    if (code & 127 == 127) return std.math.nan(f32);
    if (e == 0) return sign * m / 512;
    return sign * std.math.ldexp(1 + m / 8, @as(i32, e) - 7);
}

const Matrix = struct { tiles: []u8, scales: [blocks]f32 };

fn weights(a: std.mem.Allocator, dense: core.dense.Dense, fill: g.Fill, seed: u64, stress_gate: bool) !Matrix {
    const n = dense.shape.n;
    const k = dense.shape.k;
    var matrix: Matrix = .{ .tiles = try a.alloc(u8, n * k), .scales = undefined };
    for (&matrix.scales, 0..) |*scale, i| {
        scale.* = if (fill == .stress) 1 else 0.125 + @as(f32, @floatFromInt(i % 29)) * 0.013;
    }
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (0..n) |col| for (0..k) |j| {
        const block = col / 128 * (k / 128) + j / 128;
        const code: u8 = switch (fill) {
            .random => rng.int(u8) % 127 | (rng.int(u8) & 128),
            .nonfinite => 0x38,
            .stress => blk: {
                if (stress_gate) break :blk if (j == 0) 0x30 else 0;
                const integers = [_]u8{ 0x38, 0x40, 0x44, 0x48, 0x4a, 0x4c, 0x4e };
                const pos = j % (k / 2);
                // The gate-only input must not disturb cancellation in the up projection.
                if (k == hidden and pos == 0) break :blk 0;
                const value = integers[(col * 2 + pos * 3 + pos / 11) % integers.len];
                break :blk if (j < k / 2) value else value | 128;
            },
        };
        const tile = (col / 16 * (k / 32) + j / 32) * 512;
        matrix.tiles[tile + (j % 32 / 4 * 16 + col % 16) * 4 + j % 4] = code;
        dense.w[col * k + j] = c.fromBf16(c.toBf16(e4m3(code) * matrix.scales[block]));
    };
    return matrix;
}

fn indicesFor(a: std.mem.Allocator, rows: usize, tiled: bool) ![]u32 {
    const indices = try a.alloc(u32, if (tiled) (rows + 31) / 32 else rows);
    for (indices, 0..) |*idx, i| {
        const row = i * 32;
        const length: usize = @min(32, rows -| row);
        idx.* = if (tiled) @intCast(row | (length << 16)) else 0;
    }
    return indices;
}

pub const Down = struct {
    const vt = g.hooks(Down);

    rig: rig_.Rig,
    k: xpu.Kernel,
    variant: Variant,
    arena: std.heap.ArenaAllocator,
    dense: core.dense.Dense = undefined,
    shape: c.Shape = undefined,
    xdev: ?*anyopaque = null,
    index: ?*anyopaque = null,
    counts: ?*anyopaque = null,
    wdev: ?*anyopaque = null,
    scale_dev: ?*anyopaque = null,
    out: ?*anyopaque = null,

    pub fn init(a: std.mem.Allocator, dev: *rig_.Dev, variant: Variant) !Down {
        const symbol = if (variant == .tiled) "fn_moe_down_dpas" else "fn_moe_down_1";
        return .{
            .rig = .{ .a = a, .dev = dev },
            .k = try dev.kernelFor(.flashnext_fp8, symbol, a),
            .variant = variant,
            .arena = .init(a),
        };
    }

    pub fn deinit(self: *Down) void {
        self.k.deinit();
        self.rig.deinit();
        self.arena.deinit();
    }

    const decode_shapes = [_]c.Shape{
        .{ .rows = 4, .n = hidden, .k = inner },
        .{ .rows = 1, .n = hidden, .k = inner },
        .{ .rows = 16, .n = hidden, .k = inner },
    };

    const tile_shapes = [_]c.Shape{
        .{ .rows = 17, .n = hidden, .k = inner },
        .{ .rows = 31, .n = hidden, .k = inner },
        .{ .rows = 32, .n = hidden, .k = inner },
        .{ .rows = 33, .n = hidden, .k = inner },
        .{ .rows = 64, .n = hidden, .k = inner },
    };

    pub fn kernel(self: *Down) g.Kernel {
        return .{
            .spec = .{
                .name = switch (self.variant) {
                    .one_row => "Qwen4 W8A16 routed down, decode",
                    .tiled => "Qwen4 W8A16 routed down, prompt",
                    .scale_control => "Qwen4 W8A16 routed down with swapped block scales",
                },
                .accum = .f32,
                .out = .f32,
                .depth = depth,
                .served = if (self.variant == .tiled) &tile_shapes else &decode_shapes,
                .sums = .{ .exact = true },
                .tiles = .{ .{ .size = if (self.variant == .tiled) 32 else 16 }, .{}, .{} },
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.variant == .scale_control) .shapes else null,
        };
    }

    pub fn prepare(self: *Down, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        self.shape = shape;
        self.dense = try core.dense.Dense.init(a, shape, 1);
        self.dense.fillX(fill, seed, 256);
        var matrix = try weights(a, self.dense, fill, seed, false);
        if (self.variant == .scale_control) std.mem.swap(f32, &matrix.scales[0], &matrix.scales[1]);
        const groups = (shape.rows + 31) / 32;
        const indices = try indicesFor(a, shape.rows, self.variant == .tiled);
        const counts = [2]u32{ @intCast(groups), @intCast(shape.rows) };
        self.xdev = try self.rig.input(std.mem.sliceAsBytes(self.dense.x));
        self.index = try self.rig.input(std.mem.sliceAsBytes(indices));
        self.counts = try self.rig.input(std.mem.asBytes(&counts));
        self.wdev = try self.rig.input(matrix.tiles);
        self.scale_dev = try self.rig.input(std.mem.asBytes(&matrix.scales));
        self.out = try self.rig.output(self.count() * 4);
        return true;
    }

    pub fn run(self: *Down) !void {
        const tiled = self.variant == .tiled;
        const groups: [3]u32 = .{ hidden / (if (tiled) @as(u32, 64) else 16), @intCast(if (tiled) (self.shape.rows + 31) / 32 else self.shape.rows), 1 };
        try self.rig.launch(self.k, groups, .{
            self.xdev, self.index, self.counts, self.wdev, self.scale_dev, @as(?*anyopaque, null), self.out,
        });
    }

    pub fn count(self: *Down) usize {
        return self.shape.rows * hidden;
    }

    pub fn reference(self: *Down, want: []f64, mag: []f64) !void {
        try self.dense.reference(want, mag);
    }

    pub fn simulate(self: *Down, acc: c.Accum, order: g.Order, out: []f64) !void {
        try self.dense.simulate(acc, order, out);
    }
};

pub const Up = struct {
    const vt = g.hooks(Up);

    rig: rig_.Rig,
    k: xpu.Kernel,
    variant: Variant,
    arena: std.heap.ArenaAllocator,
    gate: core.dense.Dense = undefined,
    up: core.dense.Dense = undefined,
    inputs: [8]?*anyopaque = @splat(null),
    out: ?*anyopaque = null,

    pub fn init(a: std.mem.Allocator, dev: *rig_.Dev, variant: Variant) !Up {
        const symbol = if (variant == .tiled) "fn_moe_up_dpas" else "fn_moe_up_1";
        return .{
            .rig = .{ .a = a, .dev = dev },
            .k = try dev.kernelFor(.flashnext_fp8, symbol, a),
            .variant = variant,
            .arena = .init(a),
        };
    }

    pub fn deinit(self: *Up) void {
        self.k.deinit();
        self.rig.deinit();
        self.arena.deinit();
    }

    const decode_shapes = [_]c.Shape{
        .{ .rows = 4, .n = inner, .k = hidden },
        .{ .rows = 1, .n = inner, .k = hidden },
        .{ .rows = 16, .n = inner, .k = hidden },
    };

    const tile_shapes = [_]c.Shape{
        .{ .rows = 17, .n = inner, .k = hidden },
        .{ .rows = 31, .n = inner, .k = hidden },
        .{ .rows = 32, .n = inner, .k = hidden },
        .{ .rows = 33, .n = inner, .k = hidden },
        .{ .rows = 64, .n = inner, .k = hidden },
    };

    fn upDepth(_: c.Shape) usize {
        return hidden + 3;
    }

    pub fn kernel(self: *Up) g.Kernel {
        return .{
            .spec = .{
                .name = switch (self.variant) {
                    .one_row => "Qwen4 W8A16 routed gate/up, decode",
                    .tiled => "Qwen4 W8A16 routed gate/up, prompt",
                    .scale_control => "Qwen4 W8A16 routed gate/up with swapped block scales",
                },
                .accum = .f32,
                .out = .bf16,
                .depth = upDepth,
                .ops = 5,
                .mids = 3,
                .served = if (self.variant == .tiled) &tile_shapes else &decode_shapes,
                .sums = .{ .exact = true },
                .tiles = .{ .{ .size = if (self.variant == .tiled) 32 else 16 }, .{}, .{} },
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.variant == .scale_control) .shapes else null,
        };
    }

    pub fn prepare(self: *Up, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        self.gate = try core.dense.Dense.init(a, shape, 1);
        self.up = try core.dense.Dense.init(a, shape, 1);
        self.up.fillX(fill, seed, 32);
        if (fill == .stress) for (0..shape.rows) |r| {
            self.up.x[r * hidden] = c.toBf16(2);
        };
        @memcpy(self.gate.x, self.up.x);
        var gate = try weights(a, self.gate, fill, seed, true);
        const proj = try weights(a, self.up, fill, seed +% 1, false);
        if (self.variant == .scale_control) std.mem.swap(f32, &gate.scales[0], &gate.scales[1]);
        const active = try a.alloc(u32, shape.rows);
        for (active, 0..) |*word, row| word.* = @intCast(row << 14);
        const indices = try indicesFor(a, shape.rows, true);
        const counts = [2]u32{ @intCast(indices.len), @intCast(shape.rows) };
        self.inputs = .{
            try self.rig.input(std.mem.sliceAsBytes(self.up.x)),
            try self.rig.input(std.mem.sliceAsBytes(active)),
            try self.rig.input(std.mem.sliceAsBytes(indices)),
            try self.rig.input(std.mem.asBytes(&counts)),
            try self.rig.input(gate.tiles),
            try self.rig.input(std.mem.asBytes(&gate.scales)),
            try self.rig.input(proj.tiles),
            try self.rig.input(std.mem.asBytes(&proj.scales)),
        };
        self.out = try self.rig.output(self.count() * 2);
        return true;
    }

    pub fn run(self: *Up) !void {
        const rows = self.up.shape.rows;
        const x, const active, const index, const counts, const gw, const gs, const uw, const us = self.inputs;
        const nil: ?*anyopaque = null;
        if (self.variant == .tiled) {
            try self.rig.launch(self.k, .{ inner / 64, @intCast((rows + 31) / 32), 1 }, .{
                x, active, index, counts, gw, gs, nil, uw, us, nil, self.out,
            });
        } else {
            try self.rig.launch(self.k, .{ inner / 16, @intCast(rows), 1 }, .{
                x, active, counts, gw, gs, nil, uw, us, nil, self.out,
            });
        }
    }

    pub fn count(self: *Up) usize {
        return self.up.shape.rows * inner;
    }

    fn rounded(value: f64) f64 {
        return c.fromBf16(c.toBf16(@floatCast(value)));
    }

    fn activate(gate: f64) f64 {
        const r = rounded(gate);
        return rounded(r / (1 + @exp(-r)));
    }

    fn activation(gate: f64, up: f64) f64 {
        return rounded(activate(gate) * rounded(up));
    }

    pub fn reference(self: *Up, want: []f64, mag: []f64) !void {
        const a = self.rig.a;
        const cols = try a.alloc(f64, 2 * want.len);
        defer a.free(cols);
        const gate = cols[0..want.len];
        const gate_mag = cols[want.len..];
        try self.gate.reference(gate, gate_mag);
        try self.up.reference(want, mag);
        for (want, mag, gate, gate_mag) |*up, *up_mag, gval, gmag| {
            const uval = up.*;
            up.* = activation(gval, uval);
            // The worst local SiLU slope is below 1.1; include the cross term for the rounded inputs.
            up_mag.* = @abs(activate(gval)) * up_mag.* + 1.1 * gmag * (@abs(uval) + up_mag.*);
        }
    }

    pub fn simulate(self: *Up, acc: c.Accum, order: g.Order, out: []f64) !void {
        const a = self.rig.a;
        const gate = try a.alloc(f64, out.len);
        defer a.free(gate);
        try self.gate.simulate(acc, order, gate);
        try self.up.simulate(acc, order, out);
        for (out, gate) |*u, v| u.* = activation(v, u.*);
    }
};
