//! A stream's prompt state kept for reuse on Metal: every layer's first `at` keys and values.
const std = @import("std");
const mtl = @import("metal");
const cfg = @import("config.zig");
const st = @import("state.zig");

/// One kept state: its bytes on the GPU (private) and the prompt tokens it holds.
pub const Snap = mtl.kv_snapshot.Snap;

/// Bytes a state after `at` prompt tokens takes: the keys and values of `at` positions in every layer each pass.
pub fn bytes(c: *const cfg.Config, at: usize) u64 {
    return @as(u64, c.slots()) * st.kvBytes(c) * at;
}

/// Copy `cache`'s state at its length into a new snapshot.
pub fn save(device: mtl.Device, queue: mtl.Queue, c: *const cfg.Config, cache: *const st.Cache) !Snap {
    const n = bytes(c, cache.len);
    const buf = try mtl.kv_snapshot.allocPrivate(device, n, 16);
    errdefer buf.deinit();
    try copy(queue, cache, buf, true);
    return mtl.kv_snapshot.finishSave(buf, cache.len, n, cache.follow);
}

/// Make `cache` (empty, any capacity past the state) hold `snap`'s state.
pub fn restore(queue: mtl.Queue, snap: *const Snap, cache: *st.Cache) !void {
    if (snap.freed or snap.at >= cache.capacity) return error.LlamaSnapshotGone;
    cache.len = snap.at;
    errdefer cache.len = 0;
    try copy(queue, cache, snap.buf, false);
}

/// The pieces between the cache and a snapshot buffer (a layer's keys, then its values), one blit pass, waited on.
fn copy(queue: mtl.Queue, cache: *const st.Cache, buf: mtl.Buffer, out: bool) !void {
    const Ctx = struct { cache: *const st.Cache, buf: mtl.Buffer, out: bool };
    try mtl.kv_snapshot.blitWait(queue, "llama", Ctx{ .cache = cache, .buf = buf, .out = out }, struct {
        fn run(ctx: Ctx, e: mtl.BlitEncoder) void {
            const row = ctx.cache.kv_width * 2;
            var at: usize = 0;
            for (0..ctx.cache.layers) |l| {
                for ([_]usize{ ctx.cache.keys(l), ctx.cache.values(l) }) |off| {
                    const len = ctx.cache.len * row;
                    if (len == 0) continue;
                    if (ctx.out) e.copy(ctx.cache.kv, off, ctx.buf, at, len) else e.copy(ctx.buf, at, ctx.cache.kv, off, len);
                    at += len;
                }
            }
        }
    }.run);
}

test "llama snapshot: a state's bytes are every layer's keys and values to its length" {
    const c = try cfg.parse(std.testing.allocator, @embedFile("fixtures/config.json"));
    try std.testing.expectEqual(@as(u64, 0), bytes(&c, 0));
    try std.testing.expectEqual(@as(u64, 52 * 4096 * 1000), bytes(&c, 1000));
    try std.testing.expectEqual(st.cacheBytes(&c, 4096) - c.vocab * 2, bytes(&c, 4096));
}
