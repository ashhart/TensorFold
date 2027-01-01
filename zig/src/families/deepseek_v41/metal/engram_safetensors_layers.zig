//! The safetensors Engram row reader's layer readers: a layer's shards, its preloaded scales and its budgets.
const std = @import("std");
const builtin = @import("builtin");
const c = std.c;
const posix = std.posix;
const host = @import("dsv41");
const er = host.engram_rows;
const Pack = host.pack.Pack;
const eio = @import("w12a_engram_io.zig");

const OpenedShard = eio.OpenedShard;
const empty_key = eio.empty_key;

/// A layer's readers: shards, scales (empty: read on demand), and its packed-FP8 row cache or pinned table.
pub const LayerReader = struct {
    w_fd: posix.fd_t,
    s_fd: posix.fd_t,
    owns_s_fd: bool,
    w_start: u64,
    s_start: u64,
    num_rows: u64,
    cache_bits: u6,
    seen_bits: u6,
    seen_cur: u32 = 0,
    issue_seen_cur: u32 = 0,
    /// prefetch calls made and `rows` calls finished: a prefetch job of a generation already read is skipped
    issue_gen: u32 = 0,
    done_gen: std.atomic.Value(u32) = .init(0),
    scales: []const u8,
    scales_owned: bool = false,
    /// the whole FP8 weight table mapped from its shard (empty: rows stream through the cache)
    pinned: []const u8 = &.{},
    pinned_map: ?[]align(std.heap.page_size_min) const u8 = null,
    keys: []i64,
    /// each cached row as read: its 256 FP8 codes then its 8 E8M0 scales
    packed_rows: []u8,
    /// The ids one `rows` call has met, by generation: a repeat within the call reads its first copy.
    seen: []eio.SeenEntry,
    /// The ids one `issue` call has met, by generation (`issue` may run beside `rows`).
    issue_seen: []eio.SeenEntry,
};

/// One cached row: its key (8 bytes) and its packed FP8 row (256 codes and 8 scales).
pub const slot_bytes: u64 = 8 + @as(u64, er.row_bytes);

/// A layer's cache slots: `requested` bounded by its rows and its `cache_bytes` (272 a slot); null: no cap asked.
pub fn slotsFor(requested: u32, num_rows: u64, cache_bytes: ?u64) u32 {
    const by_ram: u64 = if (cache_bytes) |b| b / slot_bytes else std.math.maxInt(u64);
    const by_rows: u64 = @max(num_rows, eio.min_cache_slots);
    const wanted: u64 = @min(@as(u64, requested), @min(by_ram, by_rows));
    if (wanted < eio.min_cache_slots) return eio.min_cache_slots;
    const floor_pow2 = std.math.floorPowerOfTwo(u64, wanted);
    return @intCast(std.math.clamp(floor_pow2, eio.min_cache_slots, eio.max_cache_slots));
}

/// A layer's scale bytes the preload may hold: its budget share, else its whole table while the budget covers it.
pub fn scalePreload(num_rows: u64, budget: u64, layers_left: u64) ?u64 {
    const want = std.math.mul(u64, num_rows, 8) catch return null;
    if (budget == 0 or layers_left == 0) return null;
    if (want <= budget / layers_left) return want;
    if (want <= budget) return want;
    return null;
}

/// Resolve a complete pair in one namespace, both during index discovery and when opening the shard.
pub const Names = struct {
    wb: [128]u8,
    sb: [128]u8,
    weight: []const u8,
    scale: []const u8,
    plural_scales: bool,

    pub fn resolve(n: *Names, pack: *const Pack, lid: u32, indexed: bool) bool {
        for ([_][]const u8{ "", "language_model." }) |prefix| {
            n.weight = std.fmt.bufPrint(&n.wb, "{s}layers.{d}.engram.embed.weight", .{ prefix, lid }) catch unreachable;
            if (!contains(pack, n.weight, indexed)) continue;
            const scales = std.fmt.bufPrint(&n.sb, "{s}layers.{d}.engram.embed.scales", .{ prefix, lid }) catch unreachable;
            n.plural_scales = contains(pack, scales, indexed);
            const singular = scales[0 .. scales.len - 1];
            if (n.plural_scales == contains(pack, singular, indexed)) return false;
            n.scale = if (n.plural_scales) scales else singular;
            return true;
        }
        return false;
    }

    fn contains(pack: *const Pack, name: []const u8, indexed: bool) bool {
        return if (indexed) pack.owner.contains(name) else pack.has(name);
    }
};

/// A layer's readers; `layers_left` counts them (the RAM budgets are shared between them).
pub fn open(gpa: std.mem.Allocator, pack: *const Pack, lid: u32, requested_cache: u32, layers_left: u64, scale_budget: *u64, cache_budget: *?u64, pin_budget: *u64) !LayerReader {
    var names: Names = undefined;
    if (!names.resolve(pack, lid, pack.owner.count() != 0)) return error.MissingTensor;
    const wi = try pack.need(names.weight);
    const si = try pack.need(names.scale);
    if (wi.dtype != .f8_e4m3 or wi.rank != 2 or wi.shape[0] == 0 or wi.shape[1] != er.values) return error.BadEngramShape;
    if (si.dtype != .f8_e8m0 or si.rank != 2 or si.shape[0] != wi.shape[0] or si.shape[1] != 8) return error.BadEngramShape;
    const num_rows: u64 = wi.shape[0];
    const w_bytes = std.math.mul(u64, num_rows, er.values) catch return error.BadEngramShape;
    const s_bytes = std.math.mul(u64, num_rows, 8) catch return error.BadEngramShape;
    if (wi.nbytes != w_bytes or si.nbytes != s_bytes) return error.BadEngramShape;

    const w_shard = try eio.openShard(pack, wi.file);
    errdefer _ = c.close(w_shard.fd);
    try eio.validateTensorRange(wi.start, wi.nbytes, w_shard);

    const owns_s_fd = si.file != wi.file;
    const s_shard = if (owns_s_fd) try eio.openShard(pack, si.file) else w_shard;
    errdefer if (owns_s_fd) {
        _ = c.close(s_shard.fd);
    };
    try eio.validateTensorRange(si.start, si.nbytes, s_shard);

    if (!names.plural_scales and w_bytes <= pin_budget.* and s_bytes <= scale_budget.*) {
        if (try pinned(gpa, wi.start, w_bytes, si.start, s_bytes, w_shard, s_shard, owns_s_fd)) |p| {
            pin_budget.* -= w_bytes;
            scale_budget.* -= s_bytes;
            return .{ .w_fd = w_shard.fd, .s_fd = s_shard.fd, .owns_s_fd = owns_s_fd, .w_start = wi.start, .s_start = si.start, .num_rows = num_rows, .cache_bits = 0, .seen_bits = 0, .scales = p.scales, .scales_owned = owns_s_fd, .pinned = p.table, .pinned_map = p.map, .keys = &.{}, .packed_rows = &.{}, .seen = &.{}, .issue_seen = &.{} };
        }
    }

    var scales: []u8 = &.{};
    if (scalePreload(num_rows, if (names.plural_scales) 0 else scale_budget.*, layers_left)) |slen_u64| {
        const slen: usize = @intCast(slen_u64);
        const buf = try gpa.alloc(u8, slen);
        errdefer gpa.free(buf);
        if (!eio.preadParallel(s_shard.fd, buf, si.start, 8)) return error.EngramReadFailed;
        scales = buf;
        scale_budget.* -= slen_u64;
    }
    errdefer if (scales.len > 0) gpa.free(scales);

    const share: ?u64 = if (cache_budget.*) |left| left / layers_left else null;
    const cache_bits = eio.resolveCacheBits(slotsFor(requested_cache, num_rows, share), num_rows);
    const slots: usize = @as(usize, 1) << cache_bits;
    const keys = try gpa.alloc(i64, slots);
    errdefer gpa.free(keys);
    @memset(keys, empty_key);
    const packed_rows = try gpa.alloc(u8, slots * er.row_bytes);
    errdefer gpa.free(packed_rows);
    if (cache_budget.*) |left| cache_budget.* = left -| (@as(u64, 1) << cache_bits) * slot_bytes;
    const seen_cap = eio.ringCap(num_rows, eio.urg_max_cap);
    const seen = try gpa.alloc(eio.SeenEntry, seen_cap);
    errdefer gpa.free(seen);
    @memset(seen, .{ .key = empty_key, .gen = 0, .first = 0 });
    const issue_seen = try gpa.alloc(eio.SeenEntry, seen_cap);
    errdefer gpa.free(issue_seen);
    @memset(issue_seen, .{ .key = empty_key, .gen = 0, .first = 0 });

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
        .scales_owned = scales.len > 0,
        .keys = keys,
        .packed_rows = packed_rows,
        .seen = seen,
        .issue_seen = issue_seen,
    };
}

const Pinned = struct { table: []const u8, scales: []const u8, map: []align(std.heap.page_size_min) const u8 };

/// The weight table mapped read-only and paged in (scales too); null when mapping or warming fails.
fn pinned(gpa: std.mem.Allocator, w_start: u64, w_bytes: u64, s_start: u64, s_bytes: u64, w_shard: OpenedShard, s_shard: OpenedShard, owns_s_fd: bool) !?Pinned {
    if (w_shard.file_size > std.math.maxInt(usize)) return null;
    if (builtin.os.tag == .macos) {
        _ = c.fcntl(w_shard.fd, 48, @as(i32, 0)); // F_NOCACHE off: the pinned shard stays in the page cache
        _ = c.fcntl(w_shard.fd, 45, @as(i32, 1)); // F_RDAHEAD on while it warms
    }
    restore: {
        const mapped = posix.mmap(null, @intCast(w_shard.file_size), .{ .READ = true }, .{ .TYPE = .SHARED }, w_shard.fd, 0) catch break :restore;
        if (!eio.preadWarm(w_shard.fd, w_start, w_bytes, 8) or (!owns_s_fd and !eio.preadWarm(w_shard.fd, s_start, s_bytes, 8))) {
            posix.munmap(mapped);
            break :restore;
        }
        const table = mapped[@intCast(w_start)..][0..@intCast(w_bytes)];
        eio.touchPages(table, 16);
        var scales: []const u8 = undefined;
        if (!owns_s_fd) {
            scales = mapped[@intCast(s_start)..][0..@intCast(s_bytes)];
            eio.touchPages(scales, 8);
        } else {
            const sbuf = gpa.alloc(u8, @intCast(s_bytes)) catch |e| {
                posix.munmap(mapped);
                return e;
            };
            if (!eio.preadParallel(s_shard.fd, sbuf, s_start, 8)) {
                gpa.free(sbuf);
                posix.munmap(mapped);
                return error.EngramReadFailed;
            }
            scales = sbuf;
        }
        if (builtin.os.tag == .macos or builtin.os.tag == .linux) _ = c.madvise(@ptrCast(@constCast(mapped.ptr)), mapped.len, c.MADV.RANDOM);
        return .{ .table = table, .scales = scales, .map = mapped };
    }
    if (builtin.os.tag == .macos) {
        _ = c.fcntl(w_shard.fd, 48, @as(i32, 1));
        _ = c.fcntl(w_shard.fd, 45, @as(i32, 0));
    }
    return null;
}

/// Closes a layer's shards and frees its preloaded scales, its row cache or its pinned table.
pub fn close(gpa: std.mem.Allocator, lr: *LayerReader) void {
    _ = c.close(lr.w_fd);
    if (lr.owns_s_fd) _ = c.close(lr.s_fd);
    if (lr.scales_owned and lr.scales.len > 0) gpa.free(lr.scales);
    if (lr.pinned_map) |m| posix.munmap(m);
    if (lr.keys.len > 0) gpa.free(lr.keys);
    if (lr.packed_rows.len > 0) gpa.free(lr.packed_rows);
    if (lr.seen.len > 0) gpa.free(lr.seen);
    if (lr.issue_seen.len > 0) gpa.free(lr.issue_seen);
}
