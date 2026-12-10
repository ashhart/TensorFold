//! Fixed-capacity tree verify metadata shared by GDN, QSA, PLE and state commit.
const std = @import("std");

pub const max_nodes: usize = 16;

pub const TreeInfo = struct {
    rows: u32 = 0,
    parents: [max_nodes]i32 = @splat(-1),
    depths: [max_nodes]i32 = @splat(0),
    /// Per-row packed table matching fn_gdn.metal FZ_GDN_TREE: [parent, depth, ancestor_at_depth_0..15].
    gdn_table: [max_nodes * 18]i32 = @splat(0),
    /// Per-row bitmask of ancestor rows in the verify window (including self).
    masks: [max_nodes]u32 = @splat(0),

    pub fn isChain(parents: []const i32) bool {
        for (parents, 0..) |p, r| {
            if (p != @as(i32, @intCast(r)) - 1) return false;
        }
        return true;
    }

    pub fn fromParents(parents: []const i32) !TreeInfo {
        if (parents.len == 0 or parents.len > max_nodes) return error.Qwen4TreeShape;
        if (parents[0] != -1) return error.Qwen4TreeShape;
        var out: TreeInfo = .{ .rows = @intCast(parents.len) };
        for (parents, 0..) |p, r| {
            if (r == 0) {
                out.parents[0] = -1;
                out.depths[0] = 0;
                out.masks[0] = 1;
                out.gdn_table[0] = -1;
                out.gdn_table[1] = 0;
                out.gdn_table[2] = 0;
                continue;
            }
            if (p < 0 or p >= @as(i32, @intCast(r))) return error.Qwen4TreeShape;
            const pu: usize = @intCast(p);
            const depth = out.depths[pu] + 1;
            if (depth >= @as(i32, max_nodes)) return error.Qwen4TreeShape;
            out.parents[r] = p;
            out.depths[r] = depth;
            out.masks[r] = out.masks[pu] | (@as(u32, 1) << @intCast(r));
            const dst = out.gdn_table[r * 18 ..][0..18];
            const src = out.gdn_table[pu * 18 ..][0..18];
            dst[0] = p;
            dst[1] = depth;
            const du: usize = @intCast(depth);
            for (0..du) |d| dst[2 + d] = src[2 + d];
            dst[2 + du] = @intCast(r);
        }
        return out;
    }
};

test "tree_meta: branching tree depths, ancestor masks, and packed GDN table" {
    const parents = [_]i32{ -1, 0, 0, 1, 2 };
    try std.testing.expect(!TreeInfo.isChain(&parents));
    try std.testing.expect(TreeInfo.isChain(&.{ -1, 0, 1, 2 }));
    const info = try TreeInfo.fromParents(&parents);
    try std.testing.expectEqual(@as(u32, 5), info.rows);
    try std.testing.expectEqualSlices(i32, &.{ 0, 1, 1, 2, 2 }, info.depths[0..5]);
    // Row 3 has ancestors {0, 1, 3} -> bitmask 0b01011; row 4 has {0, 2, 4} -> bitmask 0b10101.
    try std.testing.expectEqual(@as(u32, 0b01011), info.masks[3]);
    try std.testing.expectEqual(@as(u32, 0b10101), info.masks[4]);
    try std.testing.expectEqualSlices(i32, &.{ 2, 2, 0, 2, 4 }, info.gdn_table[4 * 18 ..][0..5]);
    try std.testing.expectError(error.Qwen4TreeShape, TreeInfo.fromParents(&.{ 0, 0 }));
    try std.testing.expectError(error.Qwen4TreeShape, TreeInfo.fromParents(&.{ -1, 2 }));
}
