//! Preflight-first verifyTree execution shared by Model.verifyTree and host caller-boundary regressions.
const bounds = @import("verify_tree_bounds.zig");

/// Validates topology and compiles steps before touching any staging buffer or dispatching GPU work.
pub fn verifyTree(self: anytype, tokens: []const u32, parents: []const i32, is_tree: bool, t_start: f64) ![]const u32 {
    const meta = try bounds.build(parents, .{
        .token_count = tokens.len,
        .verify_rows = self.verify_rows,
        .pos = self.pos,
        .max_context = self.max_context,
        .is_tree = is_tree,
    });
    const rows = meta.rows;

    const tok_dst = self.tokens_buf.slice(u32, rows);
    const pos_dst = self.positions_buf.slice(u32, rows);
    const slot_dst = self.kv_slots_buf.slice(u32, rows);
    const seq_dst = self.seq_lens_buf.slice(u32, rows);
    const mask_dst = self.tree_masks_buf.slice([4]u32, rows);
    const win_dst = self.conv_windows_buf.slice([4]u32, rows);
    const step_dst = self.scan_steps_buf.slice(u32, rows);

    for (0..rows) |r| {
        tok_dst[r] = tokens[r];
        pos_dst[r] = meta.positions[r];
        slot_dst[r] = meta.slots[r];
        seq_dst[r] = meta.seq_lens[r];
        mask_dst[r] = meta.masks[r];
        win_dst[r] = meta.windows[r];
        step_dst[r] = meta.steps[r];
    }

    try self.executeForward(rows, true, false, true, true, is_tree, meta.slots_needed, t_start);
    return self.out_tok_buf.slice(u32, rows);
}

test "verifyTree refuses branching parents when is_tree is false without touching staging" {
    const std = @import("std");
    const SliceBuf = struct {
        raw: [256]u32 = @splat(0xDEAD_BEEF),

        fn slice(self: *@This(), comptime T: type, count: usize) []T {
            const bytes = std.mem.sliceAsBytes(&self.raw);
            return std.mem.bytesAsSlice(T, bytes[0 .. count * @sizeOf(T)]);
        }
    };
    const FakeModel = struct {
        verify_rows: usize = 8,
        pos: u32 = 4,
        max_context: u32 = 64,
        forward_calls: usize = 0,
        last_is_tree: bool = false,
        last_slots: u32 = 0,
        tokens_buf: SliceBuf = .{},
        positions_buf: SliceBuf = .{},
        kv_slots_buf: SliceBuf = .{},
        seq_lens_buf: SliceBuf = .{},
        tree_masks_buf: SliceBuf = .{},
        conv_windows_buf: SliceBuf = .{},
        scan_steps_buf: SliceBuf = .{},
        out_tok_buf: SliceBuf = .{},

        fn executeForward(
            self: *@This(),
            _: u32,
            _: bool,
            _: bool,
            _: bool,
            _: bool,
            is_tree_arg: bool,
            slots_arg: u32,
            _: f64,
        ) !void {
            self.forward_calls += 1;
            self.last_is_tree = is_tree_arg;
            self.last_slots = slots_arg;
        }
    };

    var m = FakeModel{};
    try std.testing.expectError(
        error.BadParent,
        verifyTree(&m, &.{ 10, 20, 30 }, &.{ -1, 0, 0 }, false, 0.0),
    );
    try std.testing.expectEqual(@as(usize, 0), m.forward_calls);
    try std.testing.expectEqual(@as(u32, 0xDEAD_BEEF), m.tokens_buf.raw[0]);

    try std.testing.expectError(
        error.BadParent,
        verifyTree(&m, &.{ 10, 20, 30, 40 }, &.{ -1, 0, 0, 1 }, false, 0.0),
    );
    try std.testing.expectEqual(@as(usize, 0), m.forward_calls);

    const lin_out = try verifyTree(&m, &.{ 10, 20, 30 }, &.{ -1, 0, 1 }, false, 0.0);
    try std.testing.expectEqual(@as(usize, 3), lin_out.len);
    try std.testing.expectEqual(@as(usize, 1), m.forward_calls);
    try std.testing.expect(!m.last_is_tree);
    try std.testing.expectEqual(@as(u32, 0), m.last_slots);

    const tree_out = try verifyTree(&m, &.{ 10, 20, 30 }, &.{ -1, 0, 0 }, true, 0.0);
    try std.testing.expectEqual(@as(usize, 3), tree_out.len);
    try std.testing.expectEqual(@as(usize, 2), m.forward_calls);
    try std.testing.expect(m.last_is_tree);
    try std.testing.expect(m.last_slots > 0);
}
