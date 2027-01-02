//! The scheduler with no engine: what it starts and in what order, and that neither changes a token or a receipt.
const std = @import("std");
const lanes = @import("lanes");
const tree = @import("tree.zig");
const rc = @import("receipt.zig");
const merkle = @import("merkle.zig");
const Tree = tree.Tree;
const Id = tree.Id;
const Pin = tree.Pin;
const testing = std.testing;
const gpa = testing.allocator;
const expect = testing.expect;
const expectEqual = testing.expectEqual;
const expectError = testing.expectError;

const spec: rc.Spec = .{ .model = @splat(1), .contract = @splat(2), .sampling = .{ .seed = 99 }, .max_new = 4 };
const prompt = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6 };

fn open(limits: tree.Limits) !Tree {
    return Tree.init(gpa, spec, limits, &prompt);
}

fn started(t: *Tree) !tree.Start {
    return (t.next() orelse return error.NothingStarts).run;
}

/// What the model draws for this branch: a function of its text and its seed, and of nothing else.
fn draw(t: *const Tree, id: Id, out: *[4]u32) ![]const u32 {
    const text = try t.text(gpa, id);
    defer gpa.free(text);
    var history: std.ArrayList(u32) = .empty;
    defer history.deinit(gpa);
    try history.appendSlice(gpa, text);
    for (out, 0..) |*o, i| {
        o.* = lanes.fake.next(history.items, t.sampling(id), history.items.len);
        try history.append(gpa, o.*);
        if (o.* % 5 == 0) return out[0 .. i + 1];
    }
    return out;
}

fn finish(t: *Tree, id: Id) !void {
    var room: [4]u32 = undefined;
    const drawn = try draw(t, id, &room);
    try t.ended(id, drawn, if (drawn[drawn.len - 1] % 5 == 0) .stop else .length);
}

test "the trunk is filled once and first; its branches then start from its fork, in path order, up to the width" {
    var t = try open(.{ .width = 3, .pins = 4 });
    defer t.deinit();
    for ([_]u32{ 7, 2, 0, 5 }) |i| _ = try t.branch(tree.trunk, i, &.{i}); // ids 1 to 4, asked for in any order
    const fill = t.next().?.fill;
    try expectEqual(tree.Start{ .id = tree.trunk, .from = null }, fill);
    try expectEqual(@as(?tree.Step, null), t.next()); // every branch needs that fork
    t.filled(tree.trunk);
    const pin: Pin = .{ .node = tree.trunk, .fill = 1 };
    for ([_]Id{ 3, 2, 4 }) |id| try expectEqual(tree.Start{ .id = id, .from = pin }, try started(&t));
    try expectEqual(@as(?tree.Step, null), t.next());
    try finish(&t, 2);
    try expectEqual(@as(Id, 1), (try started(&t)).id);
    for ([_]Id{ 1, 3, 4 }) |id| try finish(&t, id);
    try expectEqual(@as(?tree.Step, null), t.next()); // the trunk's fork waits for more branches
    try expectEqual(@as(u32, 1), t.stats.fills);
    t.prune(tree.trunk);
    try expectEqual(tree.Step{ .drop = pin }, t.next().?);
    try expectEqual(@as(?tree.Step, null), t.next());
}

test "a node gets a fork of its own for two waiting branches, not for one, and lends its place when they are done" {
    var t = try open(.{ .width = 8, .pins = 2 });
    defer t.deinit();
    const a = try t.branch(tree.trunk, 0, &.{});
    const b = try t.branch(tree.trunk, 1, &.{});
    _ = t.next().?.fill;
    t.filled(tree.trunk);
    for (0..2) |_| try finish(&t, (try started(&t)).id);
    const lone = try t.branch(a, 0, &.{8});
    try expectEqual(tree.trunk, (try started(&t)).from.?.node); // a fill would prefill as much as it does
    for (0..3) |i| _ = try t.branch(b, @intCast(i), &.{});
    try expectEqual(tree.Start{ .id = b, .from = .{ .node = tree.trunk, .fill = 1 } }, t.next().?.fill);
    try expectEqual(@as(?tree.Step, null), t.next()); // the three wait for it
    const c = try t.branch(tree.trunk, 2, &.{});
    const other = try started(&t); // it need not
    try expectEqual(tree.Start{ .id = c, .from = .{ .node = tree.trunk, .fill = 1 } }, other);
    t.filled(b);
    var below: [3]Id = undefined;
    for (&below) |*id| {
        const s = try started(&t);
        try expectEqual(Pin{ .node = b, .fill = 1 }, s.from.?);
        id.* = s.id;
    }
    try finish(&t, lone);
    for (0..2) |i| _ = try t.branch(lone, @intCast(i), &.{});
    try expectEqual(tree.trunk, (try started(&t)).from.?.node); // both places are taken: slower, same tokens
    for (below) |id| try finish(&t, id);
    try expectEqual(tree.Step{ .drop = .{ .node = b, .fill = 1 } }, t.next().?);
}

test "a lost fork opens again under a new name, and a late report of the old one changes nothing" {
    var t = try open(.{ .width = 4, .pins = 1 });
    defer t.deinit();
    for (0..3) |i| _ = try t.branch(tree.trunk, @intCast(i), &.{});
    _ = t.next().?.fill;
    t.filled(tree.trunk);
    const first = try started(&t);
    const second = try started(&t);
    t.lost(first.from.?);
    t.failed(first.id);
    try expectEqual(tree.State.waiting, t.state(first.id));
    try expectEqual(tree.Step{ .drop = first.from.? }, t.next().?); // it still holds a place in the store
    try expectEqual(tree.trunk, t.next().?.fill.id);
    t.filled(tree.trunk);
    t.lost(second.from.?); // it failed for the same fork
    t.failed(second.id);
    for ([_]Id{ first.id, second.id }) |id| {
        try expectEqual(tree.Start{ .id = id, .from = .{ .node = tree.trunk, .fill = 2 } }, try started(&t));
    }
    try expectEqual(@as(u32, 2), t.stats.fills);
}

test "a refused fork leaves its branches the one above; without the trunk's nothing starts" {
    var t = try open(.{ .width = 4, .pins = 3 });
    defer t.deinit();
    const a = try t.branch(tree.trunk, 0, &.{});
    _ = t.next().?.fill;
    try expectError(error.TrunkUnpinned, t.unfilled(tree.trunk, false));
    try expectEqual(tree.trunk, t.next().?.fill.id); // asked again, it tries again
    try t.unfilled(tree.trunk, true);
    try expectEqual(tree.trunk, t.next().?.fill.id);
    t.filled(tree.trunk);
    try finish(&t, (try started(&t)).id);
    for (0..2) |i| _ = try t.branch(a, @intCast(i), &.{});
    try expectEqual(a, t.next().?.fill.id);
    try t.unfilled(a, true); // the trunk's fork was lost under it
    try expectEqual(a, t.next().?.fill.id);
    try t.unfilled(a, false);
    for (0..2) |_| try expectEqual(tree.trunk, (try started(&t)).from.?.node);
}

test "the trunk's fork takes the place of one further down, and waits for a running branch before it gives up" {
    var t = try open(.{ .width = 9, .pins = 3 });
    defer t.deinit();
    const a = try t.branch(tree.trunk, 0, &.{});
    _ = t.next().?.fill;
    t.filled(tree.trunk);
    try finish(&t, (try started(&t)).id);
    for (0..2) |i| _ = try t.branch(a, @intCast(i), &.{});
    _ = t.next().?.fill;
    t.filled(a);
    const below = [_]tree.Start{ try started(&t), try started(&t) };
    t.lost(.{ .node = tree.trunk, .fill = 1 });
    _ = try t.branch(tree.trunk, 1, &.{});
    try expectEqual(Pin{ .node = tree.trunk, .fill = 1 }, t.next().?.drop);
    try expectEqual(tree.trunk, t.next().?.fill.id);
    try t.unfilled(tree.trunk, false);
    try expectEqual(below[0].from.?, t.next().?.drop);
    try expectEqual(tree.trunk, t.next().?.fill.id);
    try t.unfilled(tree.trunk, false); // the two branches still hold the closed fork, and its place
    try expectEqual(@as(?tree.Step, null), t.next());
    try finish(&t, below[0].id);
    try expectEqual(tree.trunk, t.next().?.fill.id);
    t.filled(tree.trunk);
    try expectEqual(Pin{ .node = tree.trunk, .fill = 4 }, (try started(&t)).from.?);
}

test "a refused trunk is tried again when the last request in flight is a fill, however that fill ends" {
    for ([_]enum { failed, refused, unwanted }{ .failed, .refused, .unwanted }) |how| {
        var t = try open(.{ .width = 9, .pins = 3 });
        defer t.deinit();
        const a = try t.branch(tree.trunk, 0, &.{});
        _ = t.next().?.fill;
        t.filled(tree.trunk);
        try finish(&t, (try started(&t)).id);
        for (0..2) |i| _ = try t.branch(a, @intCast(i), &.{});
        try expectEqual(a, t.next().?.fill.id);
        _ = try t.branch(tree.trunk, 1, &.{});
        t.lost(.{ .node = tree.trunk, .fill = 1 });
        _ = t.next().?.drop;
        try expectEqual(tree.trunk, t.next().?.fill.id);
        try t.unfilled(tree.trunk, false); // the other fill still holds the closed fork, and its place
        try expectEqual(@as(?tree.Step, null), t.next());
        switch (how) {
            .failed => try t.unfilled(a, true),
            .refused => try t.unfilled(a, false),
            .unwanted => {
                t.prune(a);
                t.filled(a);
                try expectEqual(a, t.next().?.drop.node);
            },
        }
        try expectEqual(tree.trunk, t.next().?.fill.id);
    }
}

test "with no forks at all every branch starts alone" {
    var t = try open(.{ .width = 2, .pins = 0 });
    defer t.deinit();
    for (0..2) |i| _ = try t.branch(tree.trunk, @intCast(i), &.{});
    for (1..3) |id| try expectEqual(tree.Start{ .id = @intCast(id), .from = null }, try started(&t));
}

test "pruning ends what runs, drops what waits and keeps what ended" {
    var t = try open(.{ .width = 2, .pins = 1 });
    defer t.deinit();
    var ids: [3]Id = undefined;
    for (&ids, 0..) |*id, i| id.* = try t.branch(tree.trunk, @intCast(i), &.{});
    _ = t.next().?.fill;
    t.filled(tree.trunk);
    for (0..2) |_| _ = try started(&t);
    try finish(&t, ids[0]);
    const kept = try t.receipt(ids[0]);
    const below = try t.branch(ids[0], 4, &.{});
    t.prune(ids[1]);
    try expectEqual(tree.State.waiting, t.state(ids[2])); // its brothers go on
    try expectEqual(tree.Step{ .cancel = ids[1] }, t.next().?);
    try expectEqual(below, (try started(&t)).id); // the cancelled request has not ended: the width counts it
    try expectEqual(@as(?tree.Step, null), t.next());
    const gone = try t.receipt(ids[1]);
    try finish(&t, ids[1]); // it had already ended when the cancel came
    try expectEqual(gone, try t.receipt(ids[1]));
    try expectEqual(@as(u32, 0), (try t.record(ids[1])).output_len);
    try expectError(error.Pruned, t.branch(ids[1], 0, &.{}));
    try expectError(error.Unfinished, t.head(gpa));
    t.prune(tree.trunk);
    try expectEqual(tree.Step{ .cancel = below }, t.next().?);
    t.failed(below);
    try expectEqual(tree.trunk, t.next().?.drop.node);
    try expectEqual(@as(?tree.Step, null), t.next());
    try expectEqual(kept, try t.receipt(ids[0]));
    for ([_]Id{ below, ids[1], ids[2] }) |id| try expectEqual(rc.Finish.pruned, (try t.record(id)).finish);
    try expectError(error.Pruned, t.branch(ids[0], 5, &.{}));
    _ = try t.head(gpa);
}

test "what cannot be a branch is refused, and the tree stays as it was" {
    try expectError(error.EmptyTrunk, Tree.init(gpa, spec, .{ .width = 1, .pins = 0 }, &.{}));
    var t = try open(.{ .width = 1, .pins = 0 });
    defer t.deinit();
    const a = try t.branch(tree.trunk, 6, &.{});
    try expectError(error.Taken, t.branch(tree.trunk, 6, &.{1}));
    try expectError(error.Unfinished, t.branch(a, 0, &.{}));
    _ = try started(&t);
    try expectError(error.TooLong, t.ended(a, &.{ 1, 2, 3, 4, 5 }, .length));
    try expectError(error.Unfinished, t.record(a));
    try expectError(error.Unfinished, t.receipt(a));
    try t.ended(a, &.{ 1, 2, 3, 4 }, .length);
    try expectEqual(@as(usize, 2), t.nodes.items.len);
    try expectError(error.Unfinished, t.record(tree.trunk));
    try expectEqual(@as(u32, prompt.len + 4), t.nodes.items[a].text.n);
}

/// A caller that answers a branch by what it drew: up to three branches of its own, two levels down.
fn answer(t: *Tree, id: Id) !void {
    if (t.state(id) != .done or t.nodes.items[id].key.depth == 3) return;
    const drawn = t.nodes.items[id].drawn;
    for (0..drawn[0] % 4) |i| _ = try t.branch(id, @intCast(i * 2), &.{ 1000 + drawn[drawn.len - 1], @intCast(i) });
}

/// Runs one tree to its end with every choice of time drawn from `noise`: its digest.
fn grow(limits: tree.Limits, noise: ?u64) !rc.Digest {
    var t = try open(limits);
    defer t.deinit();
    var prng = std.Random.DefaultPrng.init(noise orelse 0);
    const r = prng.random();
    var first = [_]u32{ 0, 1, 2, 3, 4, 5 };
    if (noise != null) r.shuffle(u32, &first);
    for (first) |i| _ = try t.branch(tree.trunk, i, &.{ 500, i });
    var live: std.ArrayList(tree.Step) = .empty;
    defer live.deinit(gpa);
    var unanswered: std.ArrayList(Id) = .empty;
    defer unanswered.deinit(gpa);
    while (true) {
        while (t.next()) |step| if (step != .drop) try live.append(gpa, step);
        if (live.items.len == 0 and unanswered.items.len == 0) break;
        if (unanswered.items.len > 0 and (live.items.len == 0 or r.boolean())) {
            try answer(&t, unanswered.swapRemove(r.uintLessThan(usize, unanswered.items.len)));
            continue;
        }
        const step = live.swapRemove(if (noise == null) 0 else r.uintLessThan(usize, live.items.len));
        const bad = noise != null and r.uintLessThan(u32, 5) == 0;
        switch (step) {
            .fill => |s| if (!bad) t.filled(s.id) else try t.unfilled(s.id, s.id == tree.trunk or r.boolean()),
            .run => |s| if (bad) {
                if (s.from) |pin| if (r.boolean()) t.lost(pin);
                t.failed(s.id);
            } else {
                try finish(&t, s.id);
                try unanswered.append(gpa, s.id);
            },
            else => unreachable,
        }
        try expect(t.running <= limits.width);
        var held: u32 = 0;
        for (t.nodes.items) |*n| held += @intFromBool(n.pin == .open or n.pin == .filling);
        try expect(held <= limits.pins);
    }
    try expectEqual(@as(u32, 0), t.running);
    return t.head(gpa);
}

test "no width, number of forks, order of ends, late answer, failure or lost fork changes one receipt" {
    const alone = try grow(.{ .width = 1, .pins = 0 }, null);
    for ([_]u32{ 1, 2, 5, 32 }, 0..) |width, w| for ([_]u32{ 0, 1, 3 }, 0..) |pins, p| {
        try expectEqual(alone, try grow(.{ .width = width, .pins = pins }, 3 * w + p + 1));
    };
}

test "a branch's record is its solo run's, and its receipt is in the tree at its place" {
    var t = try open(.{ .width = 9, .pins = 0 });
    defer t.deinit();
    for (0..5) |i| _ = try t.branch(tree.trunk, @intCast(i), &.{@intCast(40 + i)});
    for (0..5) |_| try finish(&t, (try started(&t)).id);
    _ = try t.branch(2, 1, &.{77});
    try finish(&t, (try started(&t)).id);
    const list = try t.receipts(gpa);
    defer gpa.free(list);
    for (1..7) |i| {
        const id: Id = @intCast(i);
        const record = try t.record(id);
        const text = try t.text(gpa, id);
        defer gpa.free(text);
        try expectEqual(rc.Ids.of(text[0..record.prompt_len]), record.prompt);
        try expectEqual(rc.Ids.of(text[record.prompt_len..]), record.output);
        try expectEqual(t.sampling(id).?.seed, record.seed);
        var room: [merkle.longest]rc.Digest = undefined;
        const place = t.rank(id) - 1;
        const proof = merkle.prove(list, place, &room);
        try expect(merkle.holds(record.receipt(), place, list.len, proof, merkle.root(list)));
    }
    try expectEqual(rc.head(try t.receipt(tree.trunk), 6, merkle.root(list)), try t.head(gpa));
}

test "each allocation that fails leaves a tree that can go on to the same digest" {
    var fail: usize = 0;
    while (true) : (fail += 1) {
        var failing = std.testing.FailingAllocator.init(gpa, .{ .fail_index = fail });
        const refused = small(failing.allocator()) catch |e| switch (e) {
            error.OutOfMemory => true,
            else => return e,
        };
        if (!refused and !failing.has_induced_failure) return;
        try expect(fail < 100);
    }
}

/// Three branches, each call made again when memory runs out once; true when even the tree itself found none.
fn small(a: std.mem.Allocator) !bool {
    var t = Tree.init(a, spec, .{ .width = 2, .pins = 0 }, &prompt) catch return true;
    defer t.deinit();
    const x = t.branch(tree.trunk, 0, &.{ 1, 2 }) catch try t.branch(tree.trunk, 0, &.{ 1, 2 });
    const y = t.branch(tree.trunk, 1, &.{3}) catch try t.branch(tree.trunk, 1, &.{3});
    for (0..2) |_| _ = try started(&t);
    t.ended(x, &.{ 7, 8 }, .stop) catch try t.ended(x, &.{ 7, 8 }, .stop);
    t.ended(y, &.{9}, .stop) catch try t.ended(y, &.{9}, .stop);
    const z = t.branch(x, 0, &.{}) catch try t.branch(x, 0, &.{});
    _ = try started(&t);
    t.ended(z, &.{}, .stop) catch try t.ended(z, &.{}, .stop);
    const got = t.head(a) catch try t.head(a);
    var again = try Tree.init(gpa, spec, .{ .width = 1, .pins = 0 }, &prompt);
    defer again.deinit();
    for ([_][]const u32{ &.{ 1, 2 }, &.{3} }, 0..) |given, i| _ = try again.branch(tree.trunk, @intCast(i), given);
    for ([_][]const u32{ &.{ 7, 8 }, &.{9} }) |drawn| try again.ended((try started(&again)).id, drawn, .stop);
    _ = try again.branch(1, 0, &.{});
    try again.ended((try started(&again)).id, &.{}, .stop);
    try expectEqual(try again.head(gpa), got);
    return false;
}
