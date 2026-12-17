//! Standalone host safety tests for drafter_backlog geometry bounds and model_samples tapRowBf16.
const std = @import("std");
const backlog = @import("drafter_backlog.zig");
const model_mod = @import("model.zig");
const samples_mod = @import("model_samples.zig");

test "drafter samples safety: maxChunks guards zero geometry and preserves exact ceil parity" {
    try std.testing.expectEqual(@as(usize, 0), backlog.maxChunks(2048, 0));
    try std.testing.expectEqual(@as(usize, 0), backlog.maxChunks(0, 64));
    try std.testing.expectEqual(@as(usize, 0), backlog.maxChunks(0, 0));
    try std.testing.expectEqual(@as(usize, 32), backlog.maxChunks(2048, 64));
    try std.testing.expectEqual(@as(usize, 1), backlog.maxChunks(1, 64));
    try std.testing.expectEqual(@as(usize, 4), backlog.maxChunks(60, 19));
    try std.testing.expectEqual(@as(usize, std.math.maxInt(u32)), backlog.maxChunks(std.math.maxInt(u32), 1));
    try std.testing.expectEqual(@as(usize, 67_108_864), backlog.maxChunks(std.math.maxInt(u32), 64));
}

test "drafter samples safety: Plan respects capacity at tightest wrap split and appendAll ends before wait" {
    // Tight wrap case: window=60, max_rows=20 (capacity=4), slot=38, behind=59 yields 4 chunks.
    const tight = try backlog.Plan(60, 20).make(97, 0, 38);
    try std.testing.expectEqual(@as(usize, 4), tight.len);
    try std.testing.expectEqual(@as(usize, 4), backlog.Plan(60, 20).capacity);
    try std.testing.expectEqual(@as(u64, 97), tight.ctx_end);

    // Exhaustive sweep on odd window/max_rows confirms chunk count never exceeds capacity.
    const P = backlog.Plan(53, 17);
    for (0..180) |committed| {
        for (0..committed + 1) |end| {
            const p = try P.make(committed, 0, end);
            try std.testing.expect(p.len <= P.capacity);
        }
    }

    // Confirm appendAll unconditionally closes encoder and commits command buffer before waitIdle fails.
    const Mock = struct {
        const Self = @This();
        ended: bool = false,
        committed: bool = false,
        waited: bool = false,
        const Cb = struct {
            m: *Self,
            pub fn beginCompute(cb: *@This()) Enc {
                return .{ .m = cb.m };
            }
            pub fn commit(cb: *@This()) void {
                std.debug.assert(cb.m.ended);
                cb.m.committed = true;
            }
        };
        const Enc = struct {
            m: *Self,
            pub fn end(e: *@This()) void {
                e.m.ended = true;
            }
        };
        pub fn beginCommandBuffer(m: *Self) Cb {
            return .{ .m = m };
        }
        pub fn encodeChunk(m: *Self, enc: *Enc, c: backlog.Chunk) void {
            _ = c;
            std.debug.assert(enc.m == m);
        }
        pub fn waitIdle(m: *Self) !void {
            std.debug.assert(m.ended and m.committed);
            m.waited = true;
            return error.GpuTimeout;
        }
    };
    var mock = Mock{};
    try std.testing.expectError(error.GpuTimeout, backlog.appendAll(&mock, &mock, tight.chunks()));
    try std.testing.expect(mock.ended and mock.committed and mock.waited);
}

test "drafter samples safety: tapRowBf16 returns null on disabled or out-of-bounds taps and slices valid rows" {
    const a = std.testing.allocator;

    // Null taps_buf must return null instead of hitting unreachable.
    var m: model_mod.Model = undefined;
    m.taps_buf = null;
    m.taps_layer_stride = 256;
    m.c.hidden_size = 16;
    try std.testing.expect(m.tapRowBf16(0, 0) == null);

    // Back Model.taps_buf with aligned host storage (2 tap layers x 4 rows x 8 bf16 = 256 bytes/layer).
    const hidden: usize = 8;
    const layer_stride: usize = 64;
    const backing = try a.alignedAlloc(u8, .@"16", 2 * layer_stride);
    defer a.free(backing);
    @memset(backing, 0);
    const words: []u16 = @alignCast(std.mem.bytesAsSlice(u16, backing));
    for (words, 0..) |*w, i| w.* = @intCast(0x3C00 + i);

    m.taps_buf = .{ .id = @ptrCast(backing.ptr), .ptr = backing.ptr, .len = backing.len, .gpu_addr = 0 };
    m.taps_layer_stride = layer_stride;
    m.c.hidden_size = hidden;

    // Valid tap layer 1, row 2 -> byte offset 64 + 32 = 96 -> word offset 48.
    const row = m.tapRowBf16(1, 2) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(usize, hidden), row.len);
    for (row, 0..) |v, j| try std.testing.expectEqual(@as(u16, @intCast(0x3C00 + 48 + j)), v);

    // Out-of-bounds tap_idx, row crossing layer_stride, overflow, zero hidden, and misaligned slice refuse.
    try std.testing.expect(m.tapRowBf16(2, 0) == null);
    try std.testing.expect(m.tapRowBf16(0, 4) == null);
    try std.testing.expect(m.tapRowBf16(std.math.maxInt(usize), 0) == null);
    try std.testing.expect(m.tapRowBf16(0, std.math.maxInt(usize)) == null);
    try std.testing.expect(samples_mod.sliceTapRowBf16(null, layer_stride, hidden, 0, 0) == null);
    try std.testing.expect(samples_mod.sliceTapRowBf16(backing, layer_stride, 0, 0, 0) == null);
    try std.testing.expect(samples_mod.sliceTapRowBf16(backing[1..], layer_stride, hidden, 0, 0) == null);
}
