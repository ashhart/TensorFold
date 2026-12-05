//! BF16 prefill sharing over four rows and four query heads, retaining the fused pipeline's operation order.
const std = @import("std");
const dispatch = @import("dispatch.zig");
const Device = @import("device.zig").Device;
const Buffer = @import("memory.zig").Buffer;
const View = @import("tensor.zig").View;
const Commands = @import("commands.zig").Commands;
const Kind = @import("tensor.zig").Kind;

pub const Shaders = struct { scores: []align(4) const u8, softmax: []align(4) const u8, values: []align(4) const u8 };
const Args = extern struct { rows: u32, query_heads: u32 = 8, kv_heads: u32 = 2, total_keys: u32, capacity: u32, head_dim: u32 = 256, scale: f32 = 1.0 / 16.0, pad: u32 = 0 };

pub fn selects(kind: Kind, rows: u64) bool {
    return kind == .bf16 and rows >= 2 and rows <= 64;
}

pub const Pipelines = struct {
    scores: dispatch.Pipeline,
    softmax: dispatch.Pipeline,
    values: dispatch.Pipeline,
    weights: Buffer,
    stats: Buffer,
    capacity: u64,

    pub fn init(dev: *const Device, sh: Shaders, capacity: u64) dispatch.Error!Pipelines {
        if (capacity < 2 or capacity > 8192) return error.Invalid;
        var scores = try dispatch.Pipeline.init(dev, sh.scores, .{ .bindings = 3, .push_bytes = @sizeOf(Args), .writes = 1 << 2 });
        errdefer scores.deinit();
        var softmax = try dispatch.Pipeline.init(dev, sh.softmax, .{ .bindings = 2, .push_bytes = @sizeOf(Args), .writes = 3 });
        errdefer softmax.deinit();
        var values = try dispatch.Pipeline.init(dev, sh.values, .{ .bindings = 4, .push_bytes = @sizeOf(Args), .writes = 1 << 3 });
        errdefer values.deinit();
        const rows = @min(capacity, 64);
        var weights = try Buffer.init(dev, .device, rows * 8 * capacity * 4);
        errdefer weights.deinit();
        return .{ .scores = scores, .softmax = softmax, .values = values, .weights = weights, .stats = try Buffer.init(dev, .device, rows * 8 * 2 * 4), .capacity = capacity };
    }

    pub fn deinit(self: *Pipelines) void {
        self.stats.deinit();
        self.weights.deinit();
        self.values.deinit();
        self.softmax.deinit();
        self.scores.deinit();
    }

    pub fn run(self: *Pipelines, cmds: *Commands, y: View, q: View, k: View, v: View, rows: u32, keys: u32, capacity: u64, timeout: u64) dispatch.Error!void {
        if (!selects(q.kind, rows) or keys < rows or keys > capacity or capacity > self.capacity) return error.Invalid;
        const p: Args = .{ .rows = rows, .total_keys = keys, .capacity = @intCast(capacity) };
        const w: dispatch.Binding = .{ .buffer = &self.weights, .len = self.weights.len };
        const stats: dispatch.Binding = .{ .buffer = &self.stats, .len = self.stats.len };
        try self.scores.bind(&.{ q.bind(), k.bind(), w });
        try self.scores.run(cmds, std.mem.asBytes(&p), .{ (keys + 7) / 8, (rows + 3) / 4, 2 }, timeout);
        try self.softmax.bind(&.{ w, stats });
        try self.softmax.run(cmds, std.mem.asBytes(&p), .{ 8, rows, 1 }, timeout);
        try self.values.bind(&.{ w, stats, v.bind(), y.bind() });
        try self.values.run(cmds, std.mem.asBytes(&p), .{ 16, (rows + 3) / 4, 2 }, timeout);
    }
};

test "prefill replacement admits only BF16 chunks and keeps every FP32 chunk on the original route" {
    for ([_]u64{ 2, 17, 62, 64 }) |rows| {
        try std.testing.expect(selects(.bf16, rows));
        try std.testing.expect(!selects(.f32, rows));
    }
    for ([_]u64{ 0, 1, 65 }) |rows| try std.testing.expect(!selects(.bf16, rows));
}
