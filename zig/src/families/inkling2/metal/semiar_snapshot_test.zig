//! Semi-AR snapshots: the BF16 bytes saved at a frontier and the copies carrying live rows out and back.
const std = @import("std");
const t = std.testing;
const c = @import("../semiar_config.zig");
const snap = @import("semiar_snapshot.zig");
const storage = @import("semiar_storage.zig");

const Frontier = struct { end: u32, from: u32, tail: bool };

const frontiers = [_]Frontier{
    .{ .end = 0, .from = 0, .tail = false },           .{ .end = 0, .from = 0, .tail = true },
    .{ .end = 1, .from = 0, .tail = false },           .{ .end = 100, .from = 0, .tail = true },
    .{ .end = 2048, .from = 0, .tail = false },        .{ .end = 2049, .from = 1, .tail = false },
    .{ .end = 3000, .from = 1000, .tail = true },      .{ .end = 4096, .from = 2048, .tail = false },
    .{ .end = 5000, .from = 2952, .tail = true },      .{ .end = 5000, .from = 4000, .tail = false },
    .{ .end = 131072, .from = 129024, .tail = false }, .{ .end = 131073, .from = 131073, .tail = true },
};

test "Semi-AR snapshots: bytes are the live BF16 rows, then the final tap; the frontier lands after" {
    for (frontiers) |f| {
        const n: usize = @min(f.end - f.from, c.window_size);
        try t.expectEqual(n, snap.rows(f.end, f.from));
        const s = try snap.Snap.init(f.end, f.from, f.tail);
        const tap: usize = if (f.tail) storage.tap_bytes else 0;
        try t.expectEqual(storage.bf16ContextBytes(n), s.contextBytes());
        try t.expectEqual(s.contextBytes() + tap, s.bytes());
        try t.expectEqual(@as(usize, f.end) + @intFromBool(f.tail), s.frontier());
        try t.expectEqual(@as(?usize, if (f.tail) storage.bf16ContextBytes(n) else null), s.tailOffset());
    }
    // A window that reaches further than its 2,048 rows, or past its frontier, is not a stream's.
    try t.expectError(error.SemiARSnapshotWindow, snap.Snap.init(5000, 0, false));
    try t.expectError(error.SemiARSnapshotWindow, snap.Snap.init(2049, 0, false));
    try t.expectError(error.SemiARSnapshotWindow, snap.Snap.init(3, 4, false));
}

test "Semi-AR snapshots: the copies land each live row in its slot of all ten BF16 planes, and tile end to end" {
    const row_bytes = c.kv_width * 2;
    const plane_bytes = c.window_size * row_bytes;
    var spans: [snap.max_spans]snap.Span = undefined;
    for (frontiers) |f| {
        const s = try snap.Snap.init(f.end, f.from, f.tail);
        const list = s.spans(&spans);
        const n = snap.rows(f.end, f.from);
        const start = @as(usize, f.end) - n;
        const first = @min(n, c.window_size - start % c.window_size);
        const copies: usize = if (n == 0) 0 else if (first < n) 2 else 1;
        try t.expectEqual(c.layers_n * 2 * copies, list.len);
        var live: [c.layers_n * 2]std.StaticBitSet(c.window_size) = @splat(.empty);
        var at: usize = 0;
        for (list) |span| {
            const plane = span.context / plane_bytes;
            const slot = (span.context % plane_bytes) / row_bytes;
            try t.expectEqual(@as(usize, 0), span.context % row_bytes);
            try t.expectEqual(@as(usize, 0), span.bytes % row_bytes);
            try t.expectEqual(at, span.snapshot);
            try t.expect(span.context + span.bytes <= (plane + 1) * plane_bytes);
            for (0..span.bytes / row_bytes) |r| {
                const held = (slot + r) % c.window_size;
                try t.expect(!live[plane].isSet(held));
                live[plane].set(held);
            }
            at += span.bytes;
        }
        // Each plane keeps exactly the rows from `start` to `end`, wrapped at the window's end.
        for (live) |plane_live| {
            try t.expectEqual(n, plane_live.count());
            for (0..n) |r| try t.expect(plane_live.isSet((start + r) % c.window_size));
        }
        try t.expectEqual(s.contextBytes(), at);
    }
}

test "Semi-AR snapshots: saved rows restore into a fresh stream's own slots, and its other rows stay as they were" {
    const row_bytes = c.kv_width * 2;
    const context = try t.allocator.alloc(u8, storage.bf16ContextBytes(c.window_size));
    defer t.allocator.free(context);
    const mark = struct {
        fn of(at: usize) u8 {
            return @truncate(at *% 0x9e3779b1 >> 7);
        }
    }.of;
    var spans: [snap.max_spans]snap.Span = undefined;
    for ([_]Frontier{ frontiers[3], frontiers[6], frontiers[7], frontiers[10], frontiers[11] }) |f| {
        for (context, 0..) |*b, i| b.* = mark(i);
        const s = try snap.Snap.init(f.end, f.from, f.tail);
        const saved = try t.allocator.alloc(u8, s.bytes());
        defer t.allocator.free(saved);
        @memset(saved, 0xee);
        const list = s.spans(&spans);
        for (list) |span| @memcpy(saved[span.snapshot..][0..span.bytes], context[span.context..][0..span.bytes]);
        if (s.tailOffset()) |at| @memset(saved[at..][0..storage.tap_bytes], 0x5a);
        @memset(context, 0xaa);
        for (list) |span| @memcpy(context[span.context..][0..span.bytes], saved[span.snapshot..][0..span.bytes]);
        // A row is the stream's when it lies within `n` rows ahead of `start`, around the window.
        const n = snap.rows(f.end, f.from);
        const start = @as(usize, f.end) - n;
        for (0..c.layers_n * 2) |plane| for (0..c.window_size) |slot| {
            const ahead = (slot + c.window_size - start % c.window_size) % c.window_size;
            const at = plane * c.window_size * row_bytes + slot * row_bytes;
            const held = n > 0 and ahead < n;
            try t.expectEqual(@as(u8, if (held) mark(at) else 0xaa), context[at]);
            try t.expectEqual(@as(u8, if (held) mark(at + row_bytes - 1) else 0xaa), context[at + row_bytes - 1]);
        };
    }
}
