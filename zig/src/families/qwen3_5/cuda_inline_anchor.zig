const std = @import("std");
const cuda = @import("cuda");
const E = @import("cuda_engine.zig");
const recurrent = @import("cuda_recurrent.zig");

pub fn enabled() bool {
    inline for (.{ "TF_QWEN35_CUDA_INLINE", "TF_QWEN35_CUDA_ANCHOR", "TF_QWEN_REQUEST_STARTS", "TF_QWEN35_CUDA_TAIL" }) |key| {
        const value = @import("core").profile.lookup(key) orelse return false;
        if (!std.mem.eql(u8, value, "1")) return false;
    }
    return true;
}

pub const Capture = struct {
    cache: *E.Cache,
    at: usize,
    prefix: usize,
    end: usize,
    state: cuda.DeviceBuffer,
    lease: recurrent.Lease,
    layers: usize = 0,

    pub fn finish(c: *Capture, e: *E.Engine) void {
        e.checkpoint = null;
        const pool = &e.rec_scratch;
        if (pool.issued != pool.completed) {
            cuda.completion.drain(e.d, e.stream, "Qwen inline checkpoint did not drain");
            recurrent.completed(e);
        }
        pool.release(@intFromPtr(e), c.lease) catch unreachable;
    }

    pub fn view(c: *const Capture, e: *const E.Engine) !E.Cache {
        if (c.cache.len != c.end or c.cache.pend != 0 or c.layers != e.g.deltas()) return error.IncompleteCheckpoint;
        var result = c.cache.*;
        result.len = c.at;
        result.written = c.at;
        result.state = c.state;
        return result;
    }
};

fn room(bytes: usize, lane: usize, cap: usize, resident: usize) bool {
    return bytes != 0 and bytes <= lane and bytes <= cap -| resident;
}

fn borrow(e: *E.Engine, cache: *E.Cache, at: usize, end: usize) !?Capture {
    const pool = &e.rec_scratch;
    if (cache.owner != pool) return null;
    const bytes = e.g.stateBytes();
    const domain = @intFromPtr(e);
    const provider = recurrent.Provider{ .e = e };
    if (!room(bytes, cache.scratch, pool.cap, pool.residentBytes())) {
        if (bytes > cache.scratch) return null;
        try pool.collect(domain, provider);
        if (!room(bytes, cache.scratch, pool.cap, pool.residentBytes())) return null;
    }
    const lease = try pool.acquire(domain, bytes, provider);
    errdefer pool.release(domain, lease) catch unreachable;
    var state = try pool.view(domain, lease);
    state.borrowed = true;
    try pool.markUsed(domain, lease);
    return .{ .cache = cache, .at = at, .prefix = at - cache.len, .end = end, .lease = lease, .state = state };
}

fn fits(start: usize, cut: usize, end: usize, cap: u32, chunks: []const u32, marks: []const u32) bool {
    if (cut <= start or cut >= end or cut - start < 1024 or start % E.grid_rows != 0) return false;
    if (end - start > E.grid_rows or (cap != 0 and end - start > cap)) return false;
    if (cut % 128 != 0 or end - cut < 64 or end - cut >= 192) return false;
    if (chunks.len == 0 or chunks[chunks.len - 1] != cut) return false;
    return std.mem.indexOfScalar(u32, marks, @intCast(cut)) != null;
}

pub fn prepare(self: anytype, cache: *E.Cache, s: anytype, f: anytype, cut: usize, end: usize, cap: u32) ?Capture {
    const e = self.e;
    if (!e.inline_anchor or e.checkpoint != null or cut != f.cold or s.reuse.hook == null) return null;
    if (s.cached != 0 or s.yield_check != null or f.kept != null or f.media != null) return null;
    if (!fits(f.at, cut, end, cap, s.chunks, s.reuse.marks)) return null;
    if (cache.len != f.at or cache.paged != null or cache.delta != 0 or cache.last != null) return null;
    if (!self.target.onDevice() or self.ring != null or e.g.whole != 0 or e.g.loop != null) return null;
    if (e.mo == null or e.kv8 or e.int8.on or e.learning != null or e.mlp != null or e.pockets.any()) return null;
    if (f.mtp_tap_from != null or f.mtp_prompt_taps or f.direct_mtp_norm or e.n_taps != 0) return null;
    if (end - f.at > @min(e.scratch_capacity, e.scratch_rows)) return null;

    if (e.held != null or !e.g.heads or s.reuse.remote or s.reuse.pulled or s.reuse_failed) return null;
    return borrow(e, cache, cut, end) catch null;
}

test "Qwen stepped prefill: checkpoints respect lane and resident workspace bounds" {
    try std.testing.expect(room(40, 40, 120, 80));
    try std.testing.expect(!room(40, 39, 120, 80));
    try std.testing.expect(!room(40, 40, 120, 81));
    try std.testing.expect(!room(40, 40, 120, 121));
    try std.testing.expect(!room(0, 40, 120, 80));
}

test "Qwen stepped prefill: single pass respects scheduler limits and real cuts" {
    const t = std.testing;
    const cuts = &[_]u32{1920};
    try t.expect(fits(0, 1920, 2048, 2048, cuts, cuts));
    try t.expect(fits(4096, 6016, 6144, 0, &.{ 4096, 6016 }, &.{6016}));
    try t.expect(!fits(0, 1920, 2048, 1920, cuts, cuts));
    try t.expect(!fits(0, 1920, 2048, 0, cuts, &.{}));
    try t.expect(!fits(0, 1920, 2048, 0, &.{ 1920, 2000 }, cuts));
    try t.expect(!fits(0, 1920, 2112, 0, cuts, cuts));
    try t.expect(!fits(0, 1920, 1983, 0, cuts, cuts));
    try t.expect(!fits(0, 4096, 4224, 0, &.{4096}, &.{4096}));
    try t.expect(!fits(256, 1920, 2048, 0, cuts, cuts));
}
