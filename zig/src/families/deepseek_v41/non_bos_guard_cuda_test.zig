const std = @import("std");
const t = std.testing;
const adapter = @import("cuda_non_bos_guard.zig");
const block = @import("block.zig");
const calls = @import("block_calls.zig");

fn widths(a: std.mem.Allocator) !block.Widths {
    var w: block.Widths = .{};
    try @import("widths_listing.zig").parseDense(a, &w, @embedFile("fixtures/dense-k2.txt"));
    try @import("widths_listing.zig").parseExperts(a, &w, @embedFile("fixtures/expert-k2.txt"));
    return w;
}

test "non-BOS CUDA: uploaded pair keeps every original byte and excludes drafts and image biases" {
    var source: [384]f32 align(16) = @splat(0.25);
    var out: [768]f32 align(16) = undefined;
    var key: [96]u8 = undefined;
    var n: @import("named.zig").Named = .{ .name = "L15.moe.bias", .kind = .f32, .shape = .{ 384, 1, 1, 1 }, .rank = 1, .bytes = std.mem.sliceAsBytes(&source) };
    const guarded = (try adapter.bias(n, &out, &key)).?;
    try t.expectEqualStrings("L15.moe.bias.non_bos", guarded.name);
    try t.expectEqualSlices(u8, n.bytes, guarded.bytes[0..n.bytes.len]);
    try t.expectEqual(@as(f32, -10000), out[384 + 355]);
    try t.expectEqual(@as(f32, 0.25), source[355]);
    for ([_][]const u8{ "L0.moe.bias", "L40.moe.bias", "L15.moe.bias_vl", "mtp.gate.bias" }) |name| {
        n.name = name;
        try t.expectEqual(@as(?@import("named.zig").Named, null), try adapter.bias(n, &out, &key));
    }
}

test "non-BOS CUDA: real decode calls retain the off ABI, guard reads live graph positions, draft stays off" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: @import("config.zig").Config = .{};
    var w = try widths(a);
    for ([_]i64{ 0, 7 }) |start| for ([_]bool{ false, true }) |enabled| {
        const cs = try block.emit(a, &cfg, &w, .{ .non_bos_guard = enabled }, &.{15}, 3, start, false);
        var found = false;
        for (cs) |c| if (std.mem.startsWith(u8, c.name, "tf_dsv41_router_gemv_v2.route")) {
            found = true;
            try t.expectEqualStrings(if (enabled) "tf_dsv41_router_gemv_v2.route_guard" else "tf_dsv41_router_gemv_v2.route", c.name);
            try t.expectEqualStrings(if (enabled) "L15.moe.bias.non_bos" else "L15.moe.bias", c.args[2].arg.t.role.weight);
            if (enabled) {
                try t.expectEqual(@as(usize, 23), c.args.len);
                try t.expectEqualStrings("w.pos64", c.args[22].arg.t.role.buf);
                const transformed = try @import("rowmode.zig").transform(a, &.{c}, 3, .{ .slots = 2, .rmax = 16, .pts = 8 });
                try t.expectEqualStrings("s.rows.tab", transformed[0].args[22].arg.t.role.buf);
                try t.expectEqual(@as(usize, @intCast(transformed[0].args[22].arg.t.offset)), @import("rowtab.zig").colOffset(.pos, 16));
            }
        };
        try t.expect(found);
    };
    var e: block.Emitter = .{ .a = a, .cfg = &cfg, .w = &w, .o = .{ .non_bos_guard = true }, .n = 3, .start = 0 };
    try e.ext("tf_dsv41_router_gemv_v2.route", &.{.{ .i = 40 }});
    try adapter.route(&e, 40, "w.pos64", 0);
    try t.expectEqualStrings("tf_dsv41_router_gemv_v2.route", e.out.items[0].name);
    try t.expectEqual(@as(usize, 1), e.out.items[0].args.len);
}

test "non-BOS CUDA: prompt chunks and compacted text have the correct position role and offset" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: @import("config.zig").Config = .{};
    const w: block.Widths = .{};
    for ([_][]const u8{ "w.pos64", "w.mpos64", "w.guard.text_pos" }) |role| {
        var e: block.Emitter = .{ .a = a, .cfg = &cfg, .w = &w, .o = .{ .non_bos_guard = true }, .n = 3000, .start = 0 };
        const x = try e.buf("w.out", .{}, .bf16, &.{ 952, cfg.hidden });
        const b = try e.weight("L15.moe.bias", .{}, .f32, &.{384});
        var args: [20]calls.Arg = @splat(.{ .i = 0 });
        args[0] = x;
        args[2] = b;
        try e.ext("tf_dsv41_router_gemv_v2.route", &args);
        try adapter.route(&e, 15, role, 2048);
        const pos = e.out.items[0].args[22].arg.t;
        try t.expectEqualStrings(role, pos.role.buf);
        try t.expectEqual(@as(i64, 2048 * 8), pos.offset);
        try t.expectEqual(@as(i64, 952), pos.shape[0]);
    }
}

fn uploadLifetime(a: std.mem.Allocator) !void {
    const mock = @import("load_mock.zig");
    var driver = mock.init();
    var source: [384]f32 align(16) = @splat(0.25);
    var b: @import("named.zig").Builder = .{ .gpa = a, .io = t.io, .pack = undefined };
    // Borrow a stack tensor here; the builder's owning deinit is not used.
    defer b.out.deinit(a);
    try b.out.append(a, .{ .name = "L15.moe.bias", .kind = .f32, .shape = .{ 384, 1, 1, 1 }, .rank = 1, .bytes = std.mem.sliceAsBytes(&source) });
    var w: @import("cuda_weights.zig").Weights = .{ .gpa = a, .non_bos_guard = true, .pair_stacks = false };
    defer {
        w.close() catch unreachable;
        t.expectEqual(mock.allocated, mock.freed) catch unreachable;
        t.expectEqual(@as(usize, 0), mock.double_free) catch unreachable;
        t.expectEqual(@as(usize, 0), mock.early_free) catch unreachable;
    }
    try w.upload(&driver, &b);
    try t.expect(w.get("L15.moe.bias") != null);
    try t.expect(w.get("L15.moe.bias.non_bos") != null);
    try t.expectEqual(@as(usize, 2), w.bufs.items.len);
    try t.expectEqual(@as(usize, 3 * 384 * 4), w.bytes);
}

test "non-BOS CUDA: bias buffers drain and free on every host allocation failure" {
    try t.checkAllAllocationFailures(t.allocator, uploadLifetime, .{});
}

test "non-BOS CUDA: image compaction keeps absolute text positions across prompt chunks" {
    const Fake = struct {
        gpa: std.mem.Allocator = t.allocator,
        ids: []const u32,
        slot: struct { pending: ?struct { start: u64 } },
        values: [4]i64 = @splat(-1),
        count: usize = 0,
        pub fn upload(f: *@This(), destination: u64, bytes: []const u8) !void {
            try t.expectEqual(@as(u64, 256), destination);
            f.count = bytes.len / 8;
            @memcpy(std.mem.sliceAsBytes(f.values[0..f.count]), bytes);
        }
    };
    const Runner = struct {
        pub fn addressOf(_: @This(), role: []const u8) ?u64 {
            return if (std.mem.eql(u8, role, "w.guard.text_pos")) 256 else null;
        }
    };
    const v = @import("image_opts.zig").VBASE;
    for ([_]u64{ 0, 17, 2048 }) |start| {
        const ids = [_]u32{ 5, v, v + 1, 6 };
        const before = ids;
        var f: Fake = .{ .ids = &ids, .slot = .{ .pending = .{ .start = start } } };
        try adapter.textPositions(&f, Runner{});
        try t.expectEqual(@as(usize, 2), f.count);
        try t.expectEqualSlices(i64, &.{ @intCast(start), @intCast(start + 3) }, f.values[0..f.count]);
        try t.expectEqualSlices(u32, &before, &ids);
    }
    var leading_image: Fake = .{ .ids = &.{ v, 5, 6 }, .slot = .{ .pending = .{ .start = 0 } } };
    try adapter.textPositions(&leading_image, Runner{});
    try t.expectEqualSlices(i64, &.{ 1, 2 }, leading_image.values[0..leading_image.count]);
}
