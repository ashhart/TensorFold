//! Shared private-buffer KV snapshot type, ring-span splitter, and blit copy helpers for Metal families.
const std = @import("std");
const objc = @import("objc.zig");
const types = @import("types.zig");
const device_mod = @import("device.zig");
const command_mod = @import("command.zig");
const residency_mod = @import("residency.zig");

const Device = device_mod.Device;
const Buffer = device_mod.Buffer;
const Queue = command_mod.Queue;
const BlitEncoder = command_mod.BlitEncoder;
const ResidencySet = residency_mod.ResidencySet;

/// One kept prompt state: its private GPU bytes, token count, and residency ownership.
pub const Snap = struct {
    buf: Buffer,
    at: u32,
    bytes: u64,
    freed: bool = false,
    follow: ?ResidencySet.Follow = null,

    pub fn free(self: *Snap) void {
        if (!self.freed) {
            if (self.follow) |f| f.leave(f.ctx, self.buf);
            self.buf.deinit();
        }
        self.freed = true;
    }
};

/// One contiguous byte span in a cache buffer.
pub const Piece = struct { off: usize, len: usize };

/// Up to two spans covering a wrapped ring interval `[lo, hi)`.
pub const RingSpans = struct {
    items: [2]Piece = undefined,
    len: usize = 0,

    pub fn slice(self: *const RingSpans) []const Piece {
        return self.items[0..self.len];
    }
};

/// Byte spans for positions `[lo, hi)` of a ring of `ring_len` slots (`width` bytes each) starting at `base`.
pub fn ringSpans(base: usize, ring_len: usize, width: usize, lo: usize, hi: usize) RingSpans {
    var out: RingSpans = .{};
    if (hi <= lo) return out;
    const first = lo % ring_len;
    const n = @min(hi - lo, ring_len - first);
    out.items[0] = .{ .off = base + first * width, .len = n * width };
    out.len = 1;
    if (n < hi - lo) {
        out.items[1] = .{ .off = base, .len = (hi - lo - n) * width };
        out.len = 2;
    }
    return out;
}

/// Allocate a private snapshot buffer of at least `min_bytes` using `options`.
pub fn allocPrivateOpts(device: Device, n: u64, min_bytes: u64, options: u64) !Buffer {
    return device.buffer(@intCast(@max(n, min_bytes)), options);
}

/// Allocate a private snapshot buffer of at least `min_bytes`.
pub fn allocPrivate(device: Device, n: u64, min_bytes: u64) !Buffer {
    return allocPrivateOpts(device, n, min_bytes, types.ResourceOptions.private);
}

/// Register `buf` with `follow` (if set) and return the completed `Snap`.
pub fn finishSave(buf: Buffer, at: usize, n: u64, follow: ?ResidencySet.Follow) Snap {
    if (follow) |f| f.join(f.ctx, buf);
    return .{ .buf = buf, .at = @intCast(at), .bytes = n, .follow = follow };
}

/// Run one synchronous blit command buffer on `queue`, calling `encode(ctx, blit)`.
pub fn blitWait(queue: Queue, comptime label: []const u8, ctx: anytype, comptime encode: fn (@TypeOf(ctx), BlitEncoder) void) !void {
    const pool = objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const e = cb.blit();
    encode(ctx, e);
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("{s} prompt state copy: {s}", .{ label, msg });
        return error.GpuFailed;
    }
}

/// Copy contiguous `pieces` between one cache buffer and a flat snapshot buffer in one waited blit pass.
pub fn blitPieces(queue: Queue, comptime label: []const u8, cache_buf: Buffer, snap_buf: Buffer, pieces: []const Piece, out: bool) !void {
    const Ctx = struct { cache_buf: Buffer, snap_buf: Buffer, pieces: []const Piece, out: bool };
    try blitWait(queue, label, Ctx{ .cache_buf = cache_buf, .snap_buf = snap_buf, .pieces = pieces, .out = out }, struct {
        fn run(c: Ctx, e: BlitEncoder) void {
            var at: usize = 0;
            for (c.pieces) |p| {
                if (p.len == 0) continue;
                if (c.out) e.copy(c.cache_buf, p.off, c.snap_buf, at, p.len) else e.copy(c.snap_buf, at, c.cache_buf, p.off, p.len);
                at += p.len;
            }
        }
    }.run);
}

test "kv_snapshot: ringSpans splits empty, linear, and wrapped intervals" {
    try std.testing.expectEqual(@as(usize, 0), ringSpans(64, 8, 16, 4, 4).slice().len);
    const linear = ringSpans(64, 8, 16, 2, 6);
    try std.testing.expectEqual(@as(usize, 1), linear.len);
    try std.testing.expectEqual(Piece{ .off = 64 + 2 * 16, .len = 4 * 16 }, linear.items[0]);
    const wrapped = ringSpans(64, 8, 16, 6, 11);
    try std.testing.expectEqual(@as(usize, 2), wrapped.len);
    try std.testing.expectEqual(Piece{ .off = 64 + 6 * 16, .len = 2 * 16 }, wrapped.items[0]);
    try std.testing.expectEqual(Piece{ .off = 64, .len = 3 * 16 }, wrapped.items[1]);
}
