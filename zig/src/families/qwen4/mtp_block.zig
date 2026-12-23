//! CUDA block-FP8 MTP admission. Other backends keep the fused-stack walk.
const std = @import("std");
const Reader = @import("reader.zig").Reader;
const Config = @import("config.zig").Config;

pub fn splitFp8(c: *const Config, r: *const Reader) bool {
    if (c.quant.mode != .fp8_block or r.stats.routed != .fp8_block128) return false;
    const prefix = "mtp.layers.0.mlp.experts.";
    // Route partial and mixed splits through strict admission even if a fused pair is present.
    for (r.header.keys()) |key| {
        if (std.mem.startsWith(u8, key, prefix) and
            !std.mem.eql(u8, key, prefix ++ "gate_up_proj") and
            !std.mem.eql(u8, key, prefix ++ "down_proj")) return true;
    }
    return false;
}

/// CUDA charges exact bytes. Count the last hidden row and state once for each live slot.
pub fn checkBudget(remaining: u64, scratch: usize, slots: usize, state: usize, last: usize) !void {
    const per_slot = try std.math.add(u64, state, last);
    const total = try std.math.add(u64, scratch, try std.math.mul(u64, slots, per_slot));
    if (total > remaining) return error.Qwen4PathDoesNotFit;
}

test "Qwen4 MTP block-FP8 remaining budget includes all lanes and last hidden rows" {
    try checkBudget(152, 32, 3, 32, 8);
    try std.testing.expectError(error.Qwen4PathDoesNotFit, checkBudget(151, 32, 3, 32, 8));
    try std.testing.expectError(error.Overflow, checkBudget(0, 0, 3, std.math.maxInt(usize), 0));
}

test "Qwen4 MTP block-FP8 layout requires split keys on a matching target" {
    const t = std.testing;
    var c: Config = undefined;
    c.quant.mode = .fp8_block;
    var r: Reader = undefined;
    r.stats = .{ .routed = .fp8_block128 };
    r.header = .empty;
    defer r.header.deinit(t.allocator);
    const prefix = "mtp.layers.0.mlp.experts.";
    try t.expect(!splitFp8(&c, &r));
    try r.header.put(t.allocator, prefix ++ "0.gate_proj.weight", undefined);
    try t.expect(splitFp8(&c, &r));
    r.stats.routed = .nvfp4;
    try t.expect(!splitFp8(&c, &r));
    r.stats.routed = .fp8_block128;
    c.quant.mode = .exl3;
    try t.expect(!splitFp8(&c, &r));
    c.quant.mode = .fp8_block;
    try r.header.put(t.allocator, prefix ++ "down_proj", undefined);
    try r.header.put(t.allocator, prefix ++ "gate_up_proj", undefined);
    try t.expect(splitFp8(&c, &r));
    try t.expect(r.header.swapRemove(prefix ++ "0.gate_proj.weight"));
    try t.expect(!splitFp8(&c, &r));
}

/// Graph writeback consumes a full tensor but only the final hidden row survives.
pub fn routeLast(backend: anytype, ops: anytype, layer: anytype, x: anytype, y: @TypeOf(x)) !void {
    if (x.rows == 0 or x.rows != y.rows or x.width != y.width) return error.Qwen4RouterShape;
    const i = x.rows - 1;
    const last = try x.row(i);
    const out = try y.row(i);
    if (i != 0) try backend.zero(y.buffer, y.offset, out.offset - y.offset);
    try ops.routedMtp(layer, last, out);
}

test "Qwen4 MTP block-FP8 dispatch writes only the final row and clears only the prefix" {
    const t = std.testing;
    const Probe = struct {
        pub const Buffer = usize;
        const Tensor = @import("arena.zig").Arena(@This()).Tensor;
        cleared: ?usize = null,
        row: usize = 0,
        pub fn zero(p: *@This(), buffer: Buffer, offset: usize, n: usize) !void {
            try t.expectEqual(2, buffer);
            try t.expectEqual(64, offset);
            p.cleared = n;
        }
        pub fn routedMtp(p: *@This(), layer: usize, x: Tensor, y: Tensor) !void {
            try t.expectEqual(17, layer);
            try t.expectEqual(1, x.rows);
            try t.expectEqual(1, y.rows);
            try t.expectEqual(1, x.buffer);
            try t.expectEqual(2, y.buffer);
            try t.expectEqual(32 + 16 * p.row, x.offset);
            try t.expectEqual(64 + 16 * p.row, y.offset);
            try t.expectEqual(16, y.allocation_bytes);
        }
    };
    for ([_]usize{ 1, 8 }) |n| {
        var p: Probe = .{ .row = n - 1 };
        const x: Probe.Tensor = .{ .buffer = 1, .offset = 32, .allocation_bytes = 16 * n, .rows = n, .width = 8, .kind = .bf16 };
        var y = x;
        y.buffer = 2;
        y.offset = 64;
        try routeLast(&p, &p, 17, x, y);
        try t.expectEqual(if (n == 1) @as(?usize, null) else 112, p.cleared);
    }
}
