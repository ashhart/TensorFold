//! Shared private-buffer KV snapshot type, ring-span splitter, and blit copy helpers for Metal families.
const std = @import("std");
const objc_mod = @import("objc.zig");
const types = @import("types.zig");
const device_mod = @import("device.zig");
const command_mod = @import("command.zig");
const residency_mod = @import("residency.zig");

pub const kv_copy = @import("kv_copy.zig");

const Root = @This();

const RealMetal = struct {
    pub const objc = objc_mod;
    pub const ResourceOptions = types.ResourceOptions;
    pub const Device = device_mod.Device;
    pub const Buffer = device_mod.Buffer;
    pub const Queue = command_mod.Queue;
    pub const BlitEncoder = command_mod.BlitEncoder;
    pub const ResidencySet = residency_mod.ResidencySet;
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

/// Parameterized KV snapshot helpers bound to Metal module `M` (real `metal` or recording stub).
pub fn For(comptime M: type) type {
    return struct {
        const Ns = @This();
        pub const Piece = Root.Piece;
        pub const RingSpans = Root.RingSpans;
        pub const ringSpans = Root.ringSpans;
        pub const kv_copy = Root.kv_copy;

        /// One kept prompt state: its private GPU bytes, token count, and residency ownership.
        pub const Snap = struct {
            buf: M.Buffer,
            at: u32,
            bytes: u64,
            freed: bool = false,
            follow: ?M.ResidencySet.Follow = null,

            pub fn free(self: *@This()) void {
                if (!self.freed) {
                    if (self.follow) |f| f.leave(f.ctx, self.buf);
                    self.buf.deinit();
                }
                self.freed = true;
            }
        };

        /// Allocate a private snapshot buffer of at least `min_bytes` using `options`.
        pub fn allocPrivateOpts(device: M.Device, n: u64, min_bytes: u64, options: u64) !M.Buffer {
            return device.buffer(@intCast(@max(n, min_bytes)), options);
        }

        /// Allocate a private snapshot buffer of at least `min_bytes`.
        pub fn allocPrivate(device: M.Device, n: u64, min_bytes: u64) !M.Buffer {
            return Ns.allocPrivateOpts(device, n, min_bytes, M.ResourceOptions.private);
        }

        /// Register `buf` with `follow` (if set) and return the completed `Snap`.
        pub fn finishSave(buf: M.Buffer, at: usize, n: u64, follow: ?M.ResidencySet.Follow) Ns.Snap {
            if (follow) |f| f.join(f.ctx, buf);
            return .{ .buf = buf, .at = @intCast(at), .bytes = n, .follow = follow };
        }

        /// Run one synchronous blit command buffer on `queue`, calling `encode(ctx, blit)`.
        pub fn blitWait(queue: M.Queue, comptime label: []const u8, ctx: anytype, comptime encode: fn (@TypeOf(ctx), M.BlitEncoder) void) !void {
            const pool = M.objc.Pool.push();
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
        pub fn blitPieces(queue: M.Queue, comptime label: []const u8, cache_buf: M.Buffer, snap_buf: M.Buffer, pieces: []const Root.Piece, out: bool) !void {
            const Ctx = struct { cache_buf: M.Buffer, snap_buf: M.Buffer, pieces: []const Root.Piece, out: bool };
            try Ns.blitWait(queue, label, Ctx{ .cache_buf = cache_buf, .snap_buf = snap_buf, .pieces = pieces, .out = out }, struct {
                fn run(c: Ctx, e: M.BlitEncoder) void {
                    var at: usize = 0;
                    for (c.pieces) |p| {
                        if (p.len == 0) continue;
                        if (c.out) e.copy(c.cache_buf, p.off, c.snap_buf, at, p.len) else e.copy(c.snap_buf, at, c.cache_buf, p.off, p.len);
                        at += p.len;
                    }
                }
            }.run);
        }
    };
}

const Default = For(RealMetal);
pub const Snap = Default.Snap;
pub const allocPrivateOpts = Default.allocPrivateOpts;
pub const allocPrivate = Default.allocPrivate;
pub const finishSave = Default.finishSave;
pub const blitWait = Default.blitWait;
pub const blitPieces = Default.blitPieces;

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
