//! A tree stopped anywhere and read back ends at the digest it would have had, and no damaged text is read.
const std = @import("std");
const lanes = @import("lanes");
const tree = @import("tree.zig");
const journal = @import("journal.zig");
const rc = @import("receipt.zig");
const Tree = tree.Tree;
const testing = std.testing;
const gpa = testing.allocator;
const expect = testing.expect;
const expectEqual = testing.expectEqual;
const expectError = testing.expectError;

const spec: rc.Spec = .{
    .model = @splat(0x11),
    .contract = @splat(0x22),
    .sampling = .{ .seed = 1234567, .temperature = 0.7, .top_k = 40, .top_p = 0.9, .min_p = 0.05 },
    .max_new = 3,
};
const limits: tree.Limits = .{ .width = 2, .pins = 0 };

/// What a caller does after `step` things have happened: starts, ends, answers, and one branch it gives up.
fn advance(t: *Tree) !bool {
    while (t.next()) |_| {}
    const id = for (t.nodes.items, 0..) |*n, i| {
        if (n.state == .running) break @as(tree.Id, @intCast(i));
    } else return false;
    const text = try t.text(gpa, id);
    defer gpa.free(text);
    const drawn = [_]u32{ lanes.fake.next(text, t.sampling(id), text.len), 9 };
    try t.ended(id, &drawn, if (drawn[0] % 2 == 0) .stop else .length);
    if (t.nodes.items[id].key.depth < 3) for (0..1 + drawn[0] % 2) |i| {
        const below = try t.branch(id, @intCast(i), &.{drawn[0]});
        if (drawn[0] % 5 == 1) t.prune(below);
    };
    if (drawn[0] % 7 == 3) t.prune(id);
    return true;
}

fn begin() !Tree {
    var t = try Tree.init(gpa, spec, limits, &.{ 5, 6, 7 });
    errdefer t.deinit();
    for ([_]u32{ 4, 0, 1, 9 }) |i| _ = try t.branch(tree.trunk, i, &.{ 40, i });
    return t;
}

test "a tree stopped after any step, and read back each time, ends at the same digest" {
    var whole = try begin();
    defer whole.deinit();
    var steps: usize = 0;
    while (try advance(&whole)) steps += 1;
    const want = try whole.head(gpa);
    try expect(steps > 8);
    var t = try begin();
    defer t.deinit();
    for (0..steps + 1) |step| {
        while (t.next()) |_| {} // some are in flight when the process stops
        const text = try journal.save(&t, gpa);
        defer gpa.free(text);
        var other = try journal.load(gpa, text, .{ .width = 1, .pins = 0 });
        other.limits = limits;
        t.deinit();
        t = other;
        const again = try journal.save(&t, gpa);
        defer gpa.free(again);
        try testing.expectEqualStrings(text, again);
        try expectEqual(step < steps, try advance(&t));
    }
    try expectEqual(want, try t.head(gpa));
}

/// The text of a tree with one of each kind of branch; its digests are worked out apart from this code.
const written = "{\"rollout_tree\":1,\"model\":\"1111111111111111111111111111111111111111111111111111111111111111\"" ++
    ",\"contract\":\"2222222222222222222222222222222222222222222222222222222222222222\"" ++
    ",\"settings\":\"0000000000000000000000000000000000000000000000000000000000000000\",\"max_new\":3" ++
    ",\"sampling\":{\"top_k\":40,\"seed\":\"000000000012d687\",\"temperature\":\"3fe6666666666666\"" ++
    ",\"top_p\":\"3feccccccccccccd\",\"min_p\":\"3fa999999999999a\"}" ++
    ",\"trunk\":[5,6,7],\"closed\":false,\"branches\":[" ++
    "{\"parent\":0,\"index\":0,\"finish\":\"stop\",\"drawn\":[1,2,3],\"given\":[70],\"closed\":true}" ++
    ",{\"parent\":0,\"index\":3,\"finish\":\"none\",\"drawn\":[],\"given\":[],\"closed\":false}" ++
    ",{\"parent\":1,\"index\":2,\"finish\":\"pruned\",\"drawn\":[],\"given\":[80,81],\"closed\":true}" ++
    ",{\"parent\":0,\"index\":1,\"finish\":\"length\",\"drawn\":[4,4294967295],\"given\":[],\"closed\":false}]" ++
    ",\"receipts\":\"039d4ec97a4b761f0e3f5897ca9aaf495761c044d2f0eb264d3a31e26f70a149\"" ++
    ",\"sha256\":\"e4dfcdd5b014613ee979aca25160d533dfc3c76c897230e8656bec4c847fdf8f\"}";

test "the text is JSON written one way, down to its digests" {
    var t = try Tree.init(gpa, spec, limits, &.{ 5, 6, 7 });
    defer t.deinit();
    const a = try t.branch(tree.trunk, 0, &.{70});
    _ = try t.branch(tree.trunk, 3, &.{});
    _ = t.next();
    try t.ended(a, &.{ 1, 2, 3 }, .stop);
    _ = try t.branch(a, 2, &.{ 80, 81 });
    t.prune(a);
    const b = try t.branch(tree.trunk, 1, &.{});
    _ = t.next();
    try t.ended(b, &.{ 4, 0xFFFFFFFF }, .length);
    const text = try journal.save(&t, gpa);
    defer gpa.free(text);
    try testing.expectEqualStrings(written, text);
    try expect(try std.json.validate(gpa, text));
}

/// `text` sealed again after a change, as somebody who knows the format could.
fn sealed(text: []const u8, from: []const u8, to: []const u8) ![]u8 {
    const body = text[0..std.mem.indexOf(u8, text, ",\"sha256\":").?];
    const at = std.mem.indexOf(u8, body, from).?;
    const changed = try std.fmt.allocPrint(gpa, "{s}{s}{s}", .{ body[0..at], to, body[at + from.len ..] });
    defer gpa.free(changed);
    var digest: rc.Digest = undefined;
    std.crypto.hash.sha2.Sha256.hash(changed, &digest, .{});
    return std.fmt.allocPrint(gpa, "{s},\"sha256\":\"{s}\"}}", .{ changed, std.fmt.bytesToHex(digest, .lower) });
}

test "a damaged or shortened text is refused, and so is one sealed again over a change" {
    for (0..written.len) |i| {
        if (i % 7 != 0 and i + 80 < written.len) continue;
        var bad: [written.len]u8 = written.*;
        bad[i] ^= 1;
        try expectError(error.Corrupt, journal.load(gpa, &bad, limits));
        try expectError(error.Corrupt, journal.load(gpa, written[0..i], limits));
    }
    const changes = [_][2][]const u8{
        .{ "[1,2,3]", "[1,2,4]" }, // another token: its receipt is not the one recorded
        .{ "[1,2,3]", "[1,2,3,4]" }, // more than one branch may draw
        .{ "[1,2,3]", "[1,2,4294967296]" },
        .{ "[1,2,3]", "[1,2,]" },
        .{ "[1,2,3]", "[1,2,03]" }, // the same tree, but not the text that is written for it
        .{ "[80,81]", "[80,82]" },
        .{ "\"stop\"", "\"length\"" },
        .{ "\"stop\"", "\"none\"" }, // then it has no branch 2
        .{ "\"stop\"", "\"other\"" },
        .{ "\"parent\":1", "\"parent\":3" }, // itself
        .{ "\"parent\":1", "\"parent\":2" }, // one that has not ended
        .{ "\"index\":3", "\"index\":0" }, // its brother's place
        .{ "\"trunk\":[5,6,7]", "\"trunk\":[]" },
        .{ "\"trunk\":[5,6,7]", "\"trunk\":[5,6,8]" },
        .{ "3fe6666666666666", "3fe6666666666667" },
        .{ "3fe6666666666666", "3FE6666666666666" },
        .{ "\"000000000012d687\"", "\"+00000000012d687\"" },
        .{ "1111", "111A" },
        .{ "\"rollout_tree\":1", "\"rollout_tree\":2" },
        .{ "\"closed\":false,\"branches\"", "\"closed\":0,\"branches\"" },
        .{ "\"receipts\":", " \"receipts\":" },
    };
    for (changes) |c| {
        const text = try sealed(written, c[0], c[1]);
        defer gpa.free(text);
        try expectError(error.Corrupt, journal.load(gpa, text, limits));
    }
    const same = try sealed(written, "[1,2,3]", "[1,2,3]");
    defer gpa.free(same);
    try testing.expectEqualStrings(written, same);
}

test "a closed branch stays closed, and what had not ended waits to run" {
    var t = try journal.load(gpa, written, limits);
    defer t.deinit();
    try expectError(error.Pruned, t.branch(1, 7, &.{}));
    try expectEqual(tree.State.pruned, t.state(3));
    try expectEqual(tree.Start{ .id = 2, .from = null }, t.next().?.run);
    try expectEqual(@as(?tree.Step, null), t.next());
    _ = try t.branch(4, 0, &.{1});
}

test "memory that runs out while a tree is saved or read leaves nothing behind" {
    var fail: usize = 0;
    var ended: usize = 0;
    while (ended < 2) : (fail += 1) {
        ended = 0;
        var t = try journal.load(gpa, written, limits);
        defer t.deinit();
        var saving = std.testing.FailingAllocator.init(gpa, .{ .fail_index = fail });
        if (journal.save(&t, saving.allocator())) |text| {
            defer saving.allocator().free(text);
            try testing.expectEqualStrings(written, text);
            ended += 1;
        } else |e| try expectEqual(error.OutOfMemory, e);
        var reading = std.testing.FailingAllocator.init(gpa, .{ .fail_index = fail });
        if (journal.load(reading.allocator(), written, limits)) |got| {
            var other = got;
            other.deinit();
            ended += 1;
        } else |e| try expectEqual(error.OutOfMemory, e);
        try expect(fail < 200);
    }
}
