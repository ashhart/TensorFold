//! Preflight-first verifyTree execution shared by Model.verifyTree and host caller-boundary regressions.
const tree_steps = @import("tree_steps.zig");

/// Validates topology and compiles steps before touching any staging buffer or dispatching GPU work.
pub fn verifyTree(self: anytype, tokens: []const u32, parents: []const i32, is_tree: bool, t_start: f64) ![]const u32 {
    if (tokens.len == 0) return error.EmptyPrompt;
    if (tokens.len > self.verify_rows or parents.len != tokens.len) return error.BatchTooLarge;
    if (tokens.len > tree_steps.max_rows) return error.TreeTooLarge;
    const rows: u32 = @intCast(tokens.len);
    if (@as(usize, self.pos) + rows > self.max_context) return error.ContextLengthExceeded;

    var compiled_steps: [tree_steps.max_rows]u32 = undefined;
    const slots_needed: u32 = if (is_tree)
        try tree_steps.compileTreeSteps(parents, compiled_steps[0..rows])
    else blk: {
        // Linear verification runs without branch state slots and requires a strict parent chain.
        if (parents[0] != -1) return error.BadParent;
        for (1..rows) |r| {
            if (parents[r] != @as(i32, @intCast(r)) - 1) return error.BadParent;
        }
        for (0..rows) |r| compiled_steps[r] = @intCast(r);
        break :blk 0;
    };

    const tok_dst = self.tokens_buf.slice(u32, rows);
    const pos_dst = self.positions_buf.slice(u32, rows);
    const slot_dst = self.kv_slots_buf.slice(u32, rows);
    const seq_dst = self.seq_lens_buf.slice(u32, rows);
    const mask_dst = self.tree_masks_buf.slice([4]u32, rows);
    const win_dst = self.conv_windows_buf.slice([4]u32, rows);
    const step_dst = self.scan_steps_buf.slice(u32, rows);

    var depths: [tree_steps.max_rows]u32 = undefined;
    for (0..rows) |r| {
        const p = parents[r];
        depths[r] = if (p < 0) 0 else depths[@intCast(p)] + 1;
        tok_dst[r] = tokens[r];
        pos_dst[r] = self.pos + depths[r];
        slot_dst[r] = self.pos + @as(u32, @intCast(r));
        seq_dst[r] = self.pos + @as(u32, @intCast(r)) + 1;

        var mask: [4]u32 = .{ 0, 0, 0, 0 };
        var cur: i32 = @intCast(r);
        while (cur >= 0) {
            const uc: u32 = @intCast(cur);
            mask[uc >> 5] |= (@as(u32, 1) << @intCast(uc & 31));
            cur = parents[uc];
        }
        mask_dst[r] = mask;

        var w: [4]u32 = undefined;
        var node: i32 = @intCast(r);
        var back_from_root: u32 = 0;
        var tap_i: usize = 4;
        while (tap_i > 0) {
            tap_i -= 1;
            if (node >= 0) {
                w[tap_i] = 3 + @as(u32, @intCast(node));
                node = parents[@intCast(node)];
            } else {
                w[tap_i] = if (back_from_root < 3) 2 - back_from_root else 0;
                back_from_root += 1;
            }
        }
        win_dst[r] = w;
        step_dst[r] = compiled_steps[r];
    }

    try self.executeForward(rows, true, false, true, true, is_tree, slots_needed, t_start);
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
