//! Shared staging memory for weights on their way into private buffers: loading holds two layers twice, not the model.
const std = @import("std");

/// `Device.buffer(len, options)` gives a `Buffer` with `slice` and `deinit`.
pub fn Stage(comptime Device: type, comptime Buffer: type, comptime options: usize) type {
    return struct {
        const Self = @This();
        pub const Part = struct { buf: Buffer, off: usize, bytes: []u8 };
        const Chunk = struct { buf: Buffer, len: usize, used: usize, turn: u64 };

        a: std.mem.Allocator,
        device: Device,
        chunk_bytes: usize = 256 << 20,
        chunks: std.ArrayList(Chunk) = .empty,
        turn: u64 = 0,

        /// `n` bytes that stay until the second `flushed` from now.
        pub fn take(s: *Self, n: usize) !Part {
            for (s.chunks.items) |*c| {
                if (c.used > 0 and c.turn != s.turn) continue;
                if (c.len - c.used >= n) return s.cut(c, n);
            }
            try s.chunks.ensureUnusedCapacity(s.a, 1);
            const len = @max(n, s.chunk_bytes);
            s.chunks.appendAssumeCapacity(.{ .buf = try s.device.buffer(len, options), .len = len, .used = 0, .turn = s.turn });
            return s.cut(&s.chunks.items[s.chunks.items.len - 1], n);
        }

        fn cut(s: *Self, c: *Chunk, n: usize) Part {
            const off = c.used;
            c.turn = s.turn;
            c.used = @min(c.len, std.mem.alignForward(usize, off + n, 16));
            return .{ .buf = c.buf, .off = off, .bytes = c.buf.slice(u8, c.len)[off..][0..n] };
        }

        /// The queued copies are done. A tensor read before them may be queued after them, so one more turn keeps it.
        pub fn flushed(s: *Self) void {
            for (s.chunks.items) |*c| if (c.turn < s.turn) {
                c.used = 0;
            };
            s.turn += 1;
        }

        pub fn deinit(s: *Self) void {
            for (s.chunks.items) |c| c.buf.deinit();
            s.chunks.deinit(s.a);
            s.chunks = .empty;
        }
    };
}

const TestBuffer = struct {
    bytes: []u8,
    fn slice(b: TestBuffer, comptime T: type, n: usize) []T {
        return @as([*]T, @ptrCast(@alignCast(b.bytes.ptr)))[0..n];
    }
    fn deinit(b: TestBuffer) void {
        std.testing.allocator.free(b.bytes);
    }
};
const TestDevice = struct {
    fn buffer(_: TestDevice, len: usize, _: usize) !TestBuffer {
        return .{ .bytes = try std.testing.allocator.alloc(u8, len) };
    }
};

test "staged bytes survive one flush, and the memory is reused after the second" {
    var s: Stage(TestDevice, TestBuffer, 0) = .{ .a = std.testing.allocator, .device = .{}, .chunk_bytes = 100 };
    defer s.deinit();
    for (0..20) |layer| {
        const early = try s.take(30);
        @memset(early.bytes, @intCast(layer));
        for (0..4) |_| @memset((try s.take(40)).bytes, 0xff);
        s.flushed();
        for (0..4) |_| @memset((try s.take(40)).bytes, 0xee);
        for (early.bytes) |x| try std.testing.expectEqual(@as(u8, @intCast(layer)), x);
        s.flushed();
    }
    try std.testing.expect(s.chunks.items.len <= 6);
    const big = try s.take(1000);
    try std.testing.expectEqual(1000, big.bytes.len);
    try std.testing.expectEqual(0, (try s.take(7)).off % 16);
}
