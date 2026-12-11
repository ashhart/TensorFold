//! Real Ultra dense and hyperconnection dispatches with independently generated signed panel weights.
const std = @import("std");
const xpu = @import("xpu");
const core = @import("core");
const hw = @import("contract_rig.zig");
const spec = core.spec;
const gates = core.gates;
const A = std.mem.Allocator;
const wide = 8192;
const rank = 256;
const hidden = 2048;

pub const Op = enum { dense_bf16, dense_f32, hc_down, hc_upmix };

const dense_shapes = [_]spec.Shape{ .{ .rows = 1, .n = 257, .k = 2048 }, .{ .rows = 4, .n = 128, .k = 4096 }, .{ .rows = 17, .n = 64, .k = 256 } };
const down_shapes = [_]spec.Shape{ .{ .rows = 1, .n = rank, .k = wide }, .{ .rows = 4, .n = rank + 4, .k = wide }, .{ .rows = 17, .n = rank + 4, .k = wide } };
const up_shapes = [_]spec.Shape{ .{ .rows = 1, .n = hidden, .k = rank }, .{ .rows = 4, .n = hidden, .k = rank }, .{ .rows = 17, .n = hidden, .k = rank } };

fn depth(_: spec.Shape) usize {
    return 0;
}
fn rounded(x: f32) f32 {
    return spec.fromBf16(spec.toBf16(x));
}
fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}
fn sourceColumn(col: usize, k: usize) usize {
    return (col * 97 + 33) % k;
}

pub const Projection = struct {
    const vt = gates.hooks(Projection);
    rig: hw.Rig,
    image: xpu.Kernel,
    op: Op,
    control: bool,
    expected: std.ArrayList(f32) = .empty,
    shape: spec.Shape = undefined,
    x: ?*anyopaque = null,
    w: ?*anyopaque = null,
    norm: ?*anyopaque = null,
    out: ?*anyopaque = null,
    inj: ?*anyopaque = null,

    pub fn init(a: A, d: *hw.Dev, op: Op, control: bool) !Projection {
        const name: [:0]const u8 = switch (op) {
            .dense_f32, .dense_bf16 => "fn_ultra_dense",
            .hc_down => "fn_ultra_hc_down",
            .hc_upmix => "fn_ultra_hc_upmix",
        };
        return .{ .rig = .{ .a = a, .dev = d }, .image = try d.kernelFor(.flashnext_ultra, name, a), .op = op, .control = control };
    }
    pub fn deinit(self: *Projection) void {
        self.expected.deinit(self.rig.a);
        self.image.deinit();
        self.rig.deinit();
    }
    pub fn kernel(self: *Projection) gates.Kernel {
        const good = [_][]const u8{ "Ultra dense BF16 store", "Ultra dense FP32 store", "Ultra hyperconnection down and injection", "Ultra four-stream hyperconnection mix" };
        const bad = [_][]const u8{ "Ultra dense BF16 shifted weights", "Ultra dense FP32 shifted weights", "Ultra hyperconnection down shifted weights", "Ultra four-stream mix shifted weights" };
        return .{ .spec = .{ .name = (if (self.control) bad else good)[@backingInt(self.op)], .accum = .none, .depth = depth, .out = if (self.op == .dense_f32) .f32 else .bf16, .served = switch (self.op) {
            .dense_bf16, .dense_f32 => &dense_shapes,
            .hc_down => &down_shapes,
            .hc_upmix => &up_shapes,
        }, .tiles = .{ .{ .size = 4 }, .{}, .{} } }, .ctx = self, .vt = &vt, .control = if (self.control) .shapes else null };
    }
    pub fn prepare(self: *Projection, s: spec.Shape, fill: gates.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.rows > 65 or s.k == 0 or s.k % 64 != 0 or s.n == 0) return false;
        switch (self.op) {
            .hc_down => if (s.k != wide or (s.n != rank and s.n != rank + 4)) return false,
            .hc_upmix => if (s.k != rank or s.n != hidden) return false,
            else => {},
        }
        self.shape = s;
        self.rig.reset();
        const a = self.rig.a;
        const cols = if (self.op == .hc_upmix) wide else s.n;
        const weights = try a.alloc(u32, std.mem.alignForward(usize, cols, 16) * s.k / 2);
        defer a.free(weights);
        @memset(weights, 0);
        const input = try a.alloc(u16, s.rows * s.k);
        defer a.free(input);
        const norm = try a.alloc(u16, if (self.op == .hc_upmix) s.rows * wide else 0);
        defer a.free(norm);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (input, 0..) |*v, i| v.* = spec.toBf16(if (fill == .nonfinite and i < s.k) std.math.nan(f32) else @as(f32, @floatFromInt(rng.intRangeAtMost(i16, -32, 32))) * 0.125);
        for (norm) |*v| v.* = spec.toBf16(@as(f32, @floatFromInt(rng.intRangeAtMost(i16, -16, 16))) * 0.125);
        for (0..cols) |col| {
            const k = (sourceColumn(col, s.k) + @intFromBool(self.control)) % s.k;
            const word = (col / 16) * (s.k / 2) * 16 + (k / 2) * 16 + col % 16;
            weights[word] = @as(u32, spec.toBf16(if (col % 2 == 0) 1 else -1)) << @intCast((k % 2) * 16);
        }
        try self.expected.resize(a, s.rows * s.n);
        for (0..s.rows) |r| for (0..s.n) |c| {
            const inrow = input[r * s.k ..][0..s.k];
            const y = projected(inrow, c);
            const dest = if (self.op == .hc_down and c >= rank) s.rows * rank + r * 4 + c - rank else r * (if (self.op == .hc_down) rank else s.n) + c;
            self.expected.items[dest] = switch (self.op) {
                .dense_bf16, .dense_f32 => y,
                .hc_down => if (c < rank) rounded(y * 0.25 * sigmoid(y * 0.25)) else rounded(2 * rounded(sigmoid(y * 0.25))),
                .hc_upmix => blk: {
                    var total: f32 = 0;
                    for (0..4) |stream| {
                        const j = stream * hidden + c;
                        total += rounded(rounded(sigmoid(projected(inrow, j))) * spec.fromBf16(norm[r * wide + j]));
                    }
                    break :blk rounded(total * 0.25);
                },
            };
        };
        self.x = try self.rig.input(std.mem.sliceAsBytes(input));
        self.w = try self.rig.input(std.mem.sliceAsBytes(weights));
        if (norm.len > 0) self.norm = try self.rig.input(std.mem.sliceAsBytes(norm));
        const out_width = if (self.op == .hc_down) rank else s.n;
        self.out = try self.rig.output(s.rows * out_width * @as(usize, if (self.op == .dense_f32) 4 else 2));
        if (self.op == .hc_down) self.inj = if (s.n > rank) try self.rig.output(s.rows * 4 * 2) else try self.rig.scratch(s.rows * 4 * 2);
        return true;
    }
    fn projected(row: []const u16, col: usize) f32 {
        const v = spec.fromBf16(row[sourceColumn(col, row.len)]);
        const signed = if (col % 2 == 0) v else -v;
        return if (signed == 0) 0 else signed;
    }
    pub fn run(self: *Projection) !void {
        const s = self.shape;
        const groups = [3]u32{ @intCast((s.n + 63) / 64), @intCast(s.rows), 1 };
        switch (self.op) {
            .dense_bf16, .dense_f32 => try self.rig.launch(self.image, groups, .{ self.x, self.w, self.out, @as(u32, @intCast(s.k)), @as(u32, @intCast(s.n)), @as(u32, @intFromBool(self.op == .dense_f32)) }),
            .hc_down => try self.rig.launch(self.image, groups, .{ self.x, self.w, self.out, self.inj, @as(u32, @intCast(s.n)) }),
            .hc_upmix => try self.rig.launch(self.image, groups, .{ self.x, self.norm, self.w, self.out }),
        }
    }
    pub fn count(self: *Projection) usize {
        return self.expected.items.len;
    }
    pub fn reference(self: *Projection, want: []f64, mag: []f64) !void {
        for (self.expected.items, want, mag) |v, *x, *b| {
            x.* = v;
            b.* = 0;
        }
    }
    pub fn check(self: *Projection, _: gates.Gate) !?[]const u8 {
        const bytes = try self.rig.outputBytes();
        for (self.expected.items, 0..) |v, i| {
            const got = if (self.op == .dense_f32) @as(f32, @bitCast(std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little))) else spec.fromBf16(std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little));
            if (got != v and !(std.math.isNan(got) and std.math.isNan(v))) return "projected value differs from the signed-column oracle";
        }
        return null;
    }
};
