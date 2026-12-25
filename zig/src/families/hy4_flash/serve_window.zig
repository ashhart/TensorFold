//! The sliding layers' keys: they look back 512, so a stream keeps their last rows, not its whole history
const mtl = @import("metal");
const layout = @import("serve_snapshot_layout.zig");
const serve = @import("serve_metal.zig");

/// Slots a sliding layer's buffer holds at most.
pub const slots: u32 = 16384;
/// Rows moved to the front when it fills: enough to rewind most of a reply, few enough that the copy never overlaps.
const kept: u32 = slots / 2 - 1024;

pub fn capacity(stream: u32) u32 {
    return @min(stream, slots);
}

/// Whether a stream cut back to `at` rows still holds what its next row attends.
pub fn reaches(c: *const serve.Cache, at: u32) bool {
    return layout.tailStart(at) >= c.base;
}

/// Room for `rows` more: a full buffer's last rows move to its front, a multiple of 512 so attention's tiles stay put.
pub fn makeRoom(self: *serve.Metal, c: *serve.Cache, rows: u32) !void {
    if (c.len + rows - c.base <= capacity(self.capacity)) return;
    const from = (c.len - kept) / 512 * 512;
    const row = serve.key_width * @sizeOf(u16);
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = self.queue.commandBuffer();
    const e = cb.blit();
    for (c.kv, self.sliding) |kv, slide| {
        if (slide) e.copy(kv, @as(usize, from - c.base) * row, kv, 0, @as(usize, c.len - from) * row);
    }
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.Hy4GpuFailed;
    c.base = from;
}
