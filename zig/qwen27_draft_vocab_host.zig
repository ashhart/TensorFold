//! Actual draft head construction and shared target verification at a host storage boundary.
const std = @import("std");
const mtl = @import("metal");
const head = @import("src/families/dflash/runtime_head.zig");
pub const dflash_projection = @import("src/core/dflash_projection.zig");
pub const row_projection = @import("src/core/row_projection.zig");
pub const lane_projection = @import("src/core/lane_projection.zig");
pub const safetensors = @import("src/core/safetensors.zig");
pub const checkpoint_file_cache = @import("src/core/checkpoint_file_cache.zig");
pub const entropy_weight_load = @import("src/core/entropy_weight_load.zig");
pub const checkpoint_metal = @import("src/core/checkpoint_metal.zig");
pub const tree_round = @import("src/core/tree_round.zig");
pub const bf16_topk = @import("src/core/bf16_topk.zig");
pub const draft_ops = @import("src/core/draft_ops.zig");
pub const gpu_profile = @import("src/core/gpu_profile.zig");
pub const dflash_checkpoint = @import("src/core/dflash_checkpoint.zig");
const a = std.testing.allocator;

fn exercise(cap: u32, raw: bool, fail: ?usize) !void {
    var r: mtl.Record = .{ .host_storage = true };
    const n: u32 = 248320;
    const k: u32 = 64;
    const words = try r.device().buffer(n * k / 2 + 16, 0);
    defer words.deinit();
    const scales = try r.device().buffer(n * 4 + 16, 0);
    defer scales.deinit();
    const biases = try r.device().buffer(n * 2 + 16, 0);
    defer biases.deinit();
    for (words.contents()[0..words.length()], 0..) |*v, i| v.* = @truncate(i *% 37);
    for (scales.contents()[0..scales.length()], 0..) |*v, i| v.* = @truncate(i *% 13);
    for (biases.contents()[0..biases.length()], 0..) |*v, i| v.* = @truncate(i *% 7);
    const hashes = [_]u64{ std.hash.Wyhash.hash(0, words.contents()[0..words.length()]), std.hash.Wyhash.hash(0, scales.contents()[0..scales.length()]), std.hash.Wyhash.hash(0, biases.contents()[0..biases.length()]) };
    const source: dflash_projection.Linear = .{ .words = .{ .buffer = words, .offset = 16 }, .pairs = .{ .buffer = scales, .offset = 16 }, .n = n, .k = k, .tile = 32, .slices = 8, .raw = if (raw) .{ .w = words, .w_off = 16, .scales = scales, .s_off = 16, .biases = biases, .b_off = 16, .n = n, .k = k, .bits = 4, .group = 64 } else null };
    const before = source;
    const live = r.live_bytes;
    r.buffer_attempts = 0;
    r.fail_buffer_at = fail;
    var selected = head.Head.initWithCap(a, r.device(), source, cap) catch |err| {
        try std.testing.expectEqual(error.OutOfMemory, err);
        try std.testing.expect(fail != null);
        try std.testing.expectEqual(live, r.live_bytes);
        return;
    };
    defer selected.deinit();
    try std.testing.expect(fail == null);
    const plan = head.policy.select(n, cap).?;
    try std.testing.expectEqual(plan.width, selected.linear.n);
    try std.testing.expect(std.meta.eql(before, source));
    const ids = selected.ids.?.slice(u32, plan.width);
    if (cap == 0) {
        try std.testing.expectEqual(@as(u32, 98592), selected.linear.n);
        const columns = [_]usize{ 0, 98303, 98304, 98591 };
        const tokens = [_]u32{ 0, 98303, 248032, 248319 };
        for (columns, tokens) |column, token| try std.testing.expectEqual(token, ids[column]);
    }
    try lattice(&r, &selected, plan);
    for (ids, 0..) |id, col| {
        try std.testing.expectEqual(try plan.token(@intCast(col)), id);
        try std.testing.expectEqualSlices(u8, words.contents()[16 + @as(usize, id) * k / 2 ..][0 .. k / 2], selected.linear.words.buffer.contents()[col * k / 2 ..][0 .. k / 2]);
        if (raw) {
            try std.testing.expectEqualSlices(u8, scales.contents()[16 + @as(usize, id) * 2 ..][0..2], selected.linear.raw.?.scales.contents()[col * 2 ..][0..2]);
            try std.testing.expectEqualSlices(u8, biases.contents()[16 + @as(usize, id) * 2 ..][0..2], selected.linear.raw.?.biases.contents()[col * 2 ..][0..2]);
        } else try std.testing.expectEqualSlices(u8, scales.contents()[16 + @as(usize, id) * 4 ..][0..4], selected.linear.pairs.buffer.contents()[col * 4 ..][0..4]);
    }
    for ([_]mtl.Buffer{ words, scales, biases }, hashes) |b, hash| try std.testing.expectEqual(hash, std.hash.Wyhash.hash(0, b.contents()[0..b.length()]));
}

fn lattice(r: *mtl.Record, selected: *head.Head, plan: head.policy.Plan) !void {
    const Frame = @import("src/families/dflash/runtime_frame.zig").Frame;
    var frame = Frame{ .allocator = a, .device = r.device(), .queue = undefined, .epoch = 1, .active = true, .completed = true };
    defer frame.entries.deinit(a);
    const buffer = try r.device().buffer(@sizeOf(bf16_topk.Row), 0);
    defer buffer.deinit();
    const row = &buffer.slice(bf16_topk.Row, 1)[0];
    row.* = .{ .count = 2 };
    row.entries[0] = .{ .token = plan.width - 1, .score = 2 };
    row.entries[1] = .{ .token = 0, .score = 1 };
    const topk = try frame.add(.{ .buf = buffer }, 1, @sizeOf(bf16_topk.Row), @sizeOf(bf16_topk.Row), .u8);
    const map = try frame.add(.{ .buf = selected.ids.? }, 1, plan.width, plan.width, .u32);
    var config = @import("src/families/dflash/fixtures.zig").toy_v1;
    config.vocab = 248320;
    const logits = @import("src/families/dflash/operators.zig").View{ .handle = 1, .rows = 1, .width = plan.width, .stride = plan.width, .dtype = .bf16 };
    var got = try @import("src/families/dflash/runtime_lattice.zig").read(a, &frame, topk, topk, config, .{ .logits = logits, .token_ids = map });
    defer got.deinit();
    try std.testing.expectEqualSlices(u32, &.{ try plan.token(plan.width - 1), 0 }, got.candidates);
}

test "draft vocab: actual raw/lane copies, ID recovery, immutable target and unchanged stock default" {
    for ([_]bool{ false, true }) |raw| for ([_]u32{ 0, 65536, 98304, 131072, 65567, 1, std.math.maxInt(u32) }) |cap| try exercise(cap, raw, null);
}

test "draft vocab: partial buffer acquisition unwinds completely" {
    for (0..4) |failure| try exercise(65536, true, failure);
}

test "draft vocab: unsupported widths borrow the exact legacy head" {
    var r: mtl.Record = .{};
    const buf = r.virtual();
    const source: dflash_projection.Linear = .{ .words = .{ .buffer = buf }, .pairs = .{ .buffer = buf }, .n = 151936, .k = 64, .tile = 0, .slices = 8 };
    var selected = try head.Head.initWithCap(a, r.device(), source, 65536);
    defer selected.deinit();
    try std.testing.expect(std.meta.eql(source, selected.linear));
    try std.testing.expect(selected.ids == null and selected.owned.items.len == 0);
}

test "draft vocab: reduced proposals cannot emit a token the unchanged target matcher did not select" {
    const p = head.policy.select(248320, 65536).?;
    for ([_]u32{ 7, 70000, 248319 }) |target| for ([_]u32{ 1, 3, 8 }) |budget| {
        const proposal = try p.token(7);
        const tokens = [_]u32{ 100000, proposal, proposal };
        const parents = [_]i32{ -1, 0, 1 };
        const picks = [_]tree_round.Pick{ .{ .token = target }, .{ .token = target }, .{ .token = target } };
        var result = try tree_round.oracle(.{ .rows = tokens.len, .vocab = 248320, .budget = budget }, &tokens, &parents, &picks, &.{});
        const got = try tree_round.decode(&result, .{ .rows = tokens.len, .vocab = 248320, .budget = budget });
        for (got.tokens) |id| try std.testing.expectEqual(target, id);
        try std.testing.expectEqual(@as(usize, if (proposal == target) @min(budget, 3) else 1), got.tokens.len);
    };
    // The gap is a valid target result even though the proposal head cannot name it.
    try std.testing.expect(p.column(70000) == null);
    try std.testing.expectError(error.BadDraftToken, p.token(p.width));
}

test {
    _ = head.policy;
}
