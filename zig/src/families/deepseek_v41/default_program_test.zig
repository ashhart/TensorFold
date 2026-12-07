//! Main 7eb0100eef194253149d2da2c7ddca8af8931d83 fingerprints: no-GLP decode/prefill launches and buffers.
const std = @import("std");
const t = std.testing;
const block = @import("block.zig");
const calls = @import("block_calls.zig");

fn program(a: std.mem.Allocator, world: u32, rank: u32, taps: bool, prefill: bool, rows: i64) ![]const calls.Call {
    var w: block.Widths = .{};
    try @import("widths_listing.zig").parseDense(a, &w, @embedFile("fixtures/dense-k2.txt"));
    try @import("widths_listing.zig").parseExperts(a, &w, @embedFile("fixtures/expert-k2.txt"));
    for (0..43) |layer| try w.gm.put(a, @intCast(layer), .{ (1 << 4) | (1 << 6) | (1 << 8), (1 << 4) | (1 << 10) });
    for (0..43) |layer| for (4..8) |group| {
        const first = try std.fmt.allocPrint(a, "L{d}.attn.wo_a.0", .{layer});
        try w.dense.put(a, try std.fmt.allocPrint(a, "L{d}.attn.wo_a.{d}", .{ layer, group }), try w.k2(first));
    };
    const cfg: @import("config.zig").Config = .{};
    var ls: [40]u32 = undefined;
    for (&ls, 0..) |*l, i| l.* = @intCast(i);
    const o: block.Options = .{ .world = world, .rank = rank, .limit = 8192, .rope_rows = 10240, .taps = taps };
    return if (prefill) @import("block_prefill.zig").emitPrefill(a, &cfg, &w, o, &ls, rows, 0, true) else block.emit(a, &cfg, &w, o, &ls, rows, 4032, true);
}
fn digest(a: std.mem.Allocator, cs: []const calls.Call) ![32]u8 {
    const text = try std.json.Stringify.valueAlloc(a, cs, .{});
    var hash: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(text, &hash, .{});
    return hash;
}
fn sizes(a: std.mem.Allocator, cs: []const calls.Call) ![32]u8 {
    var plan: @import("buffers.zig").Plan = .{ .a = a };
    try plan.add(cs);
    var hash: std.crypto.hash.sha2.Sha256 = .init(.{});
    for (plan.sizes.keys(), plan.sizes.values()) |role, size| {
        hash.update(role);
        var word: [8]u8 = undefined;
        std.mem.writeInt(u64, &word, size, .little);
        hash.update(&word);
    }
    var result: [32]u8 = undefined;
    hash.final(&result);
    return result;
}
test "default path: no-file decode and prefill operations and buffers equal approved main" {
    var lines = std.mem.tokenizeScalar(u8, @embedFile("fixtures/default-main.tsv"), '\n');
    var count: usize = 0;
    while (lines.next()) |line| {
        var arena: std.heap.ArenaAllocator = .init(t.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        var it = std.mem.tokenizeScalar(u8, line, ' ');
        try t.expectEqualStrings("DEFAULT", it.next().?);
        const world = try std.fmt.parseInt(u32, it.next().?, 10);
        const rank = try std.fmt.parseInt(u32, it.next().?, 10);
        const taps = try std.fmt.parseInt(u8, it.next().?, 10) != 0;
        const prefill = try std.fmt.parseInt(u8, it.next().?, 10) != 0;
        const rows = try std.fmt.parseInt(i64, it.next().?, 10);
        const calls_count = try std.fmt.parseInt(usize, it.next().?, 10);
        const expected = it.next().?;
        const expected_sizes = it.next().?;
        const cs = try program(a, world, rank, taps, prefill, rows);
        try t.expectEqual(calls_count, cs.len);
        const actual = std.fmt.bytesToHex(try digest(a, cs), .lower);
        const actual_sizes = std.fmt.bytesToHex(try sizes(a, cs), .lower);
        try t.expectEqualStrings(expected, &actual);
        try t.expectEqualStrings(expected_sizes, &actual_sizes);
        count += 1;
    }
    try t.expectEqual(@as(usize, 56), count);
}
test "default path: the main fingerprint rejects a changed launch and a changed buffer view" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cs = try program(a, 2, 0, false, false, 1);
    const changed = try a.dupe(calls.Call, cs);
    changed[0].grid[0] += 1;
    try t.expect(!std.mem.eql(u8, &(try digest(a, cs)), &(try digest(a, changed))));
    var plan: @import("buffers.zig").Plan = .{ .a = a };
    try plan.add(cs);
    var moved = false;
    outer: for (cs, 0..) |call, ci| for (call.args, 0..) |named, ai| {
        if (named.arg != .t or named.arg.t.role != .buf) continue;
        const tensor = named.arg.t;
        const limit = plan.sizes.get(tensor.role.buf) orelse continue;
        if (@import("buffers.zig").extent(tensor) != limit) continue;
        const args = try a.dupe(calls.Named, call.args);
        var shifted = tensor;
        shifted.offset += @intCast(@import("buffers.zig").dtSize(tensor.dt));
        args[ai].arg = .{ .t = shifted };
        changed[ci].args = args;
        moved = true;
        break :outer;
    };
    try t.expect(moved);
    try t.expect(!std.mem.eql(u8, &(try sizes(a, cs)), &(try sizes(a, changed))));
}
