//! The safetensors Engram row reader's layer readers: a layer's shards, its preloaded scales and its budgets.
const std = @import("std");
const c = std.c;
const host = @import("dsv41");
const er = host.engram_rows;
const Pack = host.pack.Pack;
const st = @import("engram_safetensors.zig");

const OpenedShard = st.OpenedShard;
const empty_key = st.empty_key;

/// A layer's readers: its weight and scale shards, its preloaded scales (empty: read on demand), its row cache.
pub const LayerReader = struct {
    w_fd: std.posix.fd_t,
    s_fd: std.posix.fd_t,
    owns_s_fd: bool,
    w_start: u64,
    s_start: u64,
    num_rows: u64,
    cache_bits: u6,
    seen_bits: u6,
    seen_cur: u32 = 0,
    scales: []u8,
    keys: []i64,
    vals: []u16,
    /// The ids one `rows` call has met, by generation: a repeat within the call reads its first copy.
    seen: []st.SeenEntry,
};

/// One cached row: its key (8 bytes) and its values (two bytes each).
pub const slot_bytes: u64 = 8 + 2 * @as(u64, er.values);

/// A layer's cache slots: `requested` bounded by its rows and its `cache_bytes` (520 a slot); null: no cap asked.
pub fn slotsFor(requested: u32, num_rows: u64, cache_bytes: ?u64) u32 {
    const by_ram: u64 = if (cache_bytes) |b| b / slot_bytes else std.math.maxInt(u64);
    const by_rows: u64 = @max(num_rows, st.min_cache_slots);
    const wanted: u64 = @min(@as(u64, requested), @min(by_ram, by_rows));
    if (wanted < st.min_cache_slots) return st.min_cache_slots;
    const floor_pow2 = std.math.floorPowerOfTwo(u64, wanted);
    return @intCast(std.math.clamp(floor_pow2, st.min_cache_slots, st.max_cache_slots));
}

/// A layer's scale bytes the preload may hold: its budget share, else its whole table while the budget covers it.
pub fn scalePreload(num_rows: u64, budget: u64, layers_left: u64) ?u64 {
    const want = std.math.mul(u64, num_rows, 8) catch return null;
    if (budget == 0 or layers_left == 0) return null;
    if (want <= budget / layers_left) return want;
    if (want <= budget) return want;
    return null;
}

/// A layer's readers; `layers_left` counts them (the two RAM budgets are shared between them).
pub fn open(gpa: std.mem.Allocator, pack: *const Pack, lid: u32, requested_cache: u32, layers_left: u64, scale_budget: *u64, cache_budget: *?u64) !LayerReader {
    var wb: [128]u8 = undefined;
    var sb: [128]u8 = undefined;
    const wname = try std.fmt.bufPrint(&wb, "layers.{d}.engram.embed.weight", .{lid});
    const sname = try std.fmt.bufPrint(&sb, "layers.{d}.engram.embed.scale", .{lid});
    const wi = try pack.need(wname);
    const si = try pack.need(sname);
    if (wi.dtype != .f8_e4m3 or wi.rank != 2 or wi.shape[0] == 0 or wi.shape[1] != er.values) return error.BadEngramShape;
    if (si.dtype != .f8_e8m0 or si.rank != 2 or si.shape[0] != wi.shape[0] or si.shape[1] != 8) return error.BadEngramShape;
    const num_rows: u64 = wi.shape[0];
    const w_bytes = std.math.mul(u64, num_rows, er.values) catch return error.BadEngramShape;
    const s_bytes = std.math.mul(u64, num_rows, 8) catch return error.BadEngramShape;
    if (wi.nbytes != w_bytes or si.nbytes != s_bytes) return error.BadEngramShape;

    const w_shard = try st.openShard(pack, wi.file);
    errdefer _ = c.close(w_shard.fd);
    try st.validateTensorRange(wi.start, wi.nbytes, w_shard);

    const owns_s_fd = si.file != wi.file;
    const s_shard = if (owns_s_fd) try st.openShard(pack, si.file) else w_shard;
    errdefer if (owns_s_fd) {
        _ = c.close(s_shard.fd);
    };
    try st.validateTensorRange(si.start, si.nbytes, s_shard);

    var scales: []u8 = &.{};
    if (scalePreload(num_rows, scale_budget.*, layers_left)) |slen_u64| {
        const slen: usize = @intCast(slen_u64);
        const buf = try gpa.alloc(u8, slen);
        errdefer gpa.free(buf);
        if (!st.preadExact(s_shard.fd, buf, si.start)) return error.EngramReadFailed;
        scales = buf;
        scale_budget.* -= slen_u64;
    }
    errdefer if (scales.len > 0) gpa.free(scales);

    const share: ?u64 = if (cache_budget.*) |left| left / layers_left else null;
    const cache_bits = st.resolveCacheBits(slotsFor(requested_cache, num_rows, share), num_rows);
    const slots: usize = @as(usize, 1) << cache_bits;
    const keys = try gpa.alloc(i64, slots);
    errdefer gpa.free(keys);
    @memset(keys, empty_key);
    const vals = try gpa.alloc(u16, slots * er.values);
    errdefer gpa.free(vals);
    if (cache_budget.*) |left| cache_budget.* = left -| (@as(u64, 1) << cache_bits) * slot_bytes;
    const seen_cap = st.ringCap(num_rows);
    const seen = try gpa.alloc(st.SeenEntry, seen_cap);
    errdefer gpa.free(seen);
    @memset(seen, .{ .key = empty_key, .gen = 0, .first = 0 });

    return .{
        .w_fd = w_shard.fd,
        .s_fd = s_shard.fd,
        .owns_s_fd = owns_s_fd,
        .w_start = wi.start,
        .s_start = si.start,
        .num_rows = num_rows,
        .cache_bits = cache_bits,
        .seen_bits = @intCast(@ctz(seen_cap)),
        .scales = scales,
        .keys = keys,
        .vals = vals,
        .seen = seen,
    };
}

/// Closes a layer's shards and frees its preloaded scales and row cache.
pub fn close(gpa: std.mem.Allocator, lr: *LayerReader) void {
    _ = c.close(lr.w_fd);
    if (lr.owns_s_fd) _ = c.close(lr.s_fd);
    if (lr.scales.len > 0) gpa.free(lr.scales);
    gpa.free(lr.keys);
    gpa.free(lr.vals);
    gpa.free(lr.seen);
}
