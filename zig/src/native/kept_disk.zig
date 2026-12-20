//! Shared backend-neutral helpers for kept-state disk adapters: range copies, checks, and rows.Options.
const std = @import("std");
const api = @import("engine_api");
const disk_spill = @import("disk_spill.zig");
const rows = api.prompt_cache.rows;

/// A GiB count's bytes (the flags allow 0 up to below 2^34).
pub fn gibBytes(g: f64) u64 {
    return @intFromFloat(g * (1 << 30));
}

/// Build `rows.Options` from CLI `api.Open` flags and a store's rules.
pub fn openOptions(o: api.Open, root: []const u8, identity: u64, rules: anytype, longest: u32) rows.Options {
    return .{
        .root = root,
        .identity = identity,
        .cap = gibBytes(o.learn_gib),
        .floor = gibBytes(o.learn_min_free_gib),
        .daily = gibBytes(o.learn_daily_gib),
        .max_age_s = o.learn_max_age_s,
        .reclaim_others = o.learn_reclaim_others,
        .lookahead = rules.lookahead,
        .planned = rules.planned,
        .grid = rules.grid,
        .spill = o.spill,
        .slots = disk_spill.slots(o),
        .longest = longest,
    };
}

/// Validate that every range lies within `total` and that their summed length matches `payload`.
pub fn checkRanges(total: u64, ranges: []const rows.image.Range, payload: usize, comptime err: anyerror) !void {
    var sum: u64 = 0;
    for (ranges) |r| {
        if (r.off > total or r.len > total - r.off) return err;
        sum = std.math.add(u64, sum, r.len) catch return err;
    }
    if (sum != payload) return err;
}

/// Gather `ranges` from a flat host-accessible buffer into `out`.
pub fn copyOut(buf: anytype, ranges: []const rows.image.Range, out: []u8) void {
    var o: usize = 0;
    for (ranges) |g| {
        const len: usize = @intCast(g.len);
        @memcpy(out[o..][0..len], buf[@intCast(g.off)..][0..len]);
        o += len;
    }
}

/// Scatter `in` across `ranges` into a flat host-accessible buffer.
pub fn copyIn(buf: anytype, ranges: []const rows.image.Range, in: []const u8) void {
    var o: usize = 0;
    for (ranges) |g| {
        const len: usize = @intCast(g.len);
        @memcpy(buf[@intCast(g.off)..][0..len], in[o..][0..len]);
        o += len;
    }
}

/// Gather `ranges` across a leading metadata `prefix` followed by `buf` into `out`.
pub fn copyPrefixedOut(prefix: []const u8, buf: anytype, ranges: []const rows.image.Range, out: []u8) void {
    var o: usize = 0;
    for (ranges) |g| {
        var off: usize = @intCast(g.off);
        var len: usize = @intCast(g.len);
        if (off < prefix.len) {
            const take = @min(len, prefix.len - off);
            @memcpy(out[o..][0..take], prefix[off..][0..take]);
            o += take;
            off += take;
            len -= take;
        }
        if (len > 0) {
            @memcpy(out[o..][0..len], buf[off - prefix.len ..][0..len]);
            o += len;
        }
    }
}

/// Scatter `in` across `ranges` into a leading metadata `prefix` followed by `buf`.
pub fn copyPrefixedIn(prefix: []u8, buf: anytype, ranges: []const rows.image.Range, in: []const u8) void {
    var o: usize = 0;
    for (ranges) |g| {
        var off: usize = @intCast(g.off);
        var len: usize = @intCast(g.len);
        if (off < prefix.len) {
            const take = @min(len, prefix.len - off);
            @memcpy(prefix[off..][0..take], in[o..][0..take]);
            o += take;
            off += take;
            len -= take;
        }
        if (len > 0) {
            @memcpy(buf[off - prefix.len ..][0..len], in[o..][0..len]);
            o += len;
        }
    }
}

test "kept disk: openOptions forwards all retention, grid, spill, slot and length fields" {
    const o: api.Open = .{
        .dir = "ckpt",
        .model_type = "glm5_next",
        .learn = "/tmp/states",
        .learn_conversations = true,
        .learn_gib = 12,
        .learn_min_free_gib = 4,
        .learn_daily_gib = 8,
        .learn_max_age_s = 3600,
        .learn_reclaim_others = true,
        .spill = .finish,
        .keep = 3,
    };
    const rules = .{ .lookahead = @as(u32, 2), .planned = true, .grid = @as(u32, 64) };
    const opts = openOptions(o, "/tmp/states", 0xabc, rules, 8192);
    try std.testing.expectEqualStrings("/tmp/states", opts.root);
    try std.testing.expectEqual(@as(u64, 0xabc), opts.identity);
    try std.testing.expectEqual(@as(u64, 12) << 30, opts.cap);
    try std.testing.expectEqual(@as(u64, 4) << 30, opts.floor);
    try std.testing.expectEqual(@as(u64, 8) << 30, opts.daily);
    try std.testing.expectEqual(@as(u64, 3600), opts.max_age_s);
    try std.testing.expect(opts.reclaim_others);
    try std.testing.expectEqual(@as(u32, 2), opts.lookahead);
    try std.testing.expect(opts.planned);
    try std.testing.expectEqual(@as(u32, 64), opts.grid);
    try std.testing.expectEqual(rows.Spill.finish, opts.spill);
    try std.testing.expectEqual(@as(?usize, 3), opts.slots);
    try std.testing.expectEqual(@as(u32, 8192), opts.longest);
}

test "kept disk: copyOut, copyIn, copyPrefixed and checkRanges round-trip disjoint and straddling ranges" {
    const ranges = [_]rows.image.Range{ .{ .off = 2, .len = 4 }, .{ .off = 7, .len = 3 } };
    try checkRanges(12, &ranges, 7, error.BadKeptRange);
    try std.testing.expectError(error.BadKeptRange, checkRanges(9, &ranges, 7, error.BadKeptRange));
    try std.testing.expectError(error.SnapshotSize, checkRanges(12, &ranges, 6, error.SnapshotSize));
    try std.testing.expectError(error.BadKeptRange, checkRanges(12, &.{.{ .off = std.math.maxInt(u64), .len = 1 }}, 1, error.BadKeptRange));

    var flat = [_]u8{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 };
    var packed_buf: [7]u8 = undefined;
    copyOut(&flat, &ranges, &packed_buf);
    try std.testing.expectEqualSlices(u8, &.{ 2, 3, 4, 5, 7, 8, 9 }, &packed_buf);
    var dst_flat: [12]u8 = @splat(0);
    copyIn(&dst_flat, &ranges, &packed_buf);
    try std.testing.expectEqualSlices(u8, &.{ 0, 0, 2, 3, 4, 5, 0, 7, 8, 9, 0, 0 }, &dst_flat);

    var prefix = [_]u8{ 10, 11, 12, 13 };
    var body = [_]u8{ 20, 21, 22, 23, 24, 25, 26, 27 };
    var pref_out: [7]u8 = undefined;
    copyPrefixedOut(&prefix, &body, &ranges, &pref_out);
    try std.testing.expectEqualSlices(u8, &.{ 12, 13, 20, 21, 23, 24, 25 }, &pref_out);
    var dst_prefix: [4]u8 = @splat(0);
    var dst_body: [8]u8 = @splat(0);
    copyPrefixedIn(&dst_prefix, &dst_body, &ranges, &pref_out);
    try std.testing.expectEqualSlices(u8, &.{ 0, 0, 12, 13 }, &dst_prefix);
    try std.testing.expectEqualSlices(u8, &.{ 20, 21, 0, 23, 24, 25, 0, 0 }, &dst_body);
}
