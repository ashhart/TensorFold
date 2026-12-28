//! Opt-in pruned BF16 draft-head policy and ID remapping for Qwen4 DFlash2.
const std = @import("std");
const policy = @import("qwen27_dflash").pruned_vocab;
pub const Plan = policy.Plan;

/// Selects a draft-only row plan (`0` keeps the full head; `98592` selects stock spans incl. special tokens).
pub fn selectPlan(vocab: u32, raw_cap: u32) ?Plan {
    if (raw_cap == 0) return null;
    if (raw_cap == policy.stock_width) return policy.select(vocab, 0);
    return policy.select(vocab, raw_cap);
}

/// Maps compact draft-head row indices back to full target vocabulary IDs in place.
pub fn remap(plan: Plan, ids: []u32) error{BadDraftToken}!void {
    for (ids) |*id| id.* = try plan.token(id.*);
}

/// Copies the selected BF16 head spans from `src` into a newly allocated contiguous matrix buffer.
pub fn buildWeight(backend: anytype, src: anytype, plan: Plan, hidden: u32, owned: anytype, gpa: std.mem.Allocator) !@TypeOf(src) {
    const row_bytes = @as(usize, hidden) * 2;
    const total_bytes = try std.math.mul(usize, plan.width, row_bytes);
    const buf = try backend.allocate(total_bytes);
    errdefer backend.release(buf);
    var dst_row: usize = 0;
    for (plan.spans) |span| {
        const cnt = span[1] - span[0];
        if (cnt == 0) continue;
        try backend.copy(buf, dst_row * row_bytes, src, @as(usize, span[0]) * row_bytes, @as(usize, cnt) * row_bytes);
        dst_row += cnt;
    }
    try owned.append(gpa, buf);
    return buf;
}

test "Qwen4 DFlash2 pruned head: buildWeight copies spans without row-offset shifts" {
    const t = std.testing;
    const hidden: u32 = 4;
    const row_bytes = @as(usize, hidden) * 2;
    const Backend = struct {
        copies: usize = 0,
        pub fn allocate(_: *@This(), n: usize) ![]u8 {
            const out = try t.allocator.alloc(u8, n);
            @memset(out, 0xaa);
            return out;
        }
        pub fn release(_: *@This(), buf: []u8) void {
            t.allocator.free(buf);
        }
        pub fn copy(b: *@This(), to: []u8, to_offset: usize, from: []u8, from_offset: usize, n: usize) !void {
            b.copies += 1;
            @memcpy(to[to_offset..][0..n], from[from_offset..][0..n]);
        }
    };
    var backend: Backend = .{};
    var source = try t.allocator.alloc(u8, 12 * row_bytes);
    defer t.allocator.free(source);
    for (0..12) |row| @memset(source[row * row_bytes ..][0..row_bytes], @intCast(row));
    const plan: Plan = .{ .spans = .{ .{ 2, 5 }, .{ 9, 11 } }, .width = 5 };
    var owned: std.ArrayList([]u8) = .empty;
    defer {
        for (owned.items) |buf| backend.release(buf);
        owned.deinit(t.allocator);
    }
    const got = try buildWeight(&backend, source, plan, hidden, &owned, t.allocator);
    try t.expectEqual(@as(usize, 1), owned.items.len);
    try t.expectEqual(@as(usize, 2), backend.copies);
    var want: [5 * 8]u8 = undefined;
    for ([_]usize{ 2, 3, 4, 9, 10 }, 0..) |row, out_row| @memset(want[out_row * row_bytes ..][0..row_bytes], @intCast(row));
    try t.expectEqualSlices(u8, &want, got);
}

test "Qwen4 DFlash2 pruned head: zero disables, stock width keeps special tokens, remap rejects overflow" {
    const t = std.testing;
    try t.expect(selectPlan(248320, 0) == null);
    const stock = selectPlan(248320, 98592).?;
    try t.expectEqual(@as(u32, 98592), stock.width);
    var ids = [_]u32{ 0, 98303, 98304, 98591 };
    try remap(stock, &ids);
    try t.expectEqualSlices(u32, &.{ 0, 98303, 248032, 248319 }, &ids);
    var bad = [_]u32{98592};
    try t.expectError(error.BadDraftToken, remap(stock, &bad));
    const p65 = selectPlan(248320, 65536).?;
    try t.expectEqual(@as(u32, 65536), p65.width);
    var prefix = [_]u32{ 42, 65535 };
    try remap(p65, &prefix);
    try t.expectEqualSlices(u32, &.{ 42, 65535 }, &prefix);
}
