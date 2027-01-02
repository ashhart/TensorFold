//! Receipts against answers worked out apart from this code (hashlib, from the README's layout), and their proofs.
const std = @import("std");
const merkle = @import("merkle.zig");
const rc = @import("receipt.zig");
const keys = @import("keys.zig");
const testing = std.testing;
const expect = testing.expect;
const Digest = rc.Digest;

fn expectHex(want: *const [64]u8, got: Digest) !void {
    try testing.expectEqualStrings(want, &std.fmt.bytesToHex(got, .lower));
}

const spec: rc.Spec = .{
    .model = @splat(0x11),
    .contract = @splat(0x22),
    .sampling = .{ .seed = 1234567, .temperature = 0.7, .top_k = 40, .top_p = 0.9, .min_p = 0.05 },
    .max_new = 8,
};
const prompt = [_]u32{ 5, 6, 7, 8, 9 };

fn textOf(ids: []const u32) rc.Ids {
    var d: rc.Ids = .{};
    d.add(ids);
    return d;
}

fn record(parent: Digest, path: []const u32, text: []const u32, drawn: []const u32, finish: rc.Finish) rc.Branch {
    return .{
        .parent = parent,
        .index = path[path.len - 1],
        .seed = keys.at(1234567, path).seed,
        .prompt = rc.Ids.of(text),
        .prompt_len = @intCast(text.len),
        .output = rc.Ids.of(drawn),
        .output_len = @intCast(drawn.len),
        .finish = finish,
    };
}

test "a text's digest is the one an answer reports, however its tokens arrive" {
    const ids = [_]u32{ 1, 23, 456, 0xFFFFFFFF }; // server/tokens.zig checks its own digest on these
    try expectHex("59ce3a8d28d46b5fe396be42f190dd3dd26a64b88007ad56d7cd3609fd42bf8c", rc.Ids.of(&ids));
    var d: rc.Ids = .{};
    d.add(ids[0..1]);
    const early = d;
    d.add(&.{});
    d.add(ids[1..]);
    try testing.expectEqual(rc.Ids.of(&ids), d.digest());
    try testing.expectEqual(d.digest(), d.digest()); // reading it ends nothing
    try testing.expectEqual(rc.Ids.of(ids[0..1]), early.digest());
    try testing.expectEqual(@as(u32, 4), d.n);
}

test "the trunk's, the branches' and the tree's digests are the README's" {
    const t = rc.trunk(spec, textOf(&prompt));
    try expectHex("907e5aaccbd0b6e6190df94c3bc0b6f4752bf12fb2089134dd5f359d4aadd164", t);
    var greedy = spec;
    greedy.sampling = null;
    greedy.settings = @splat(0x33);
    const g = rc.trunk(greedy, textOf(&prompt));
    try expectHex("0a7834d5ff393d4f0f4be7f9a43a18de533ee6362ed3c8ec68c5344fb85f85ff", g);
    const a = record(t, &.{0}, &(prompt ++ .{70}), &.{ 1, 2, 3 }, .stop).receipt();
    try expectHex("1ddc6b3e14933b0b244a765b2200eade20ca223085ddfb5e82ef44aaf387c194", a);
    const below = record(a, &.{ 0, 2 }, &(prompt ++ .{ 70, 1, 2, 3, 80, 81 }), &.{}, .pruned).receipt();
    try expectHex("4ad3c24a7e6724c4601186943d56fec9f1db5fcf6d17bf541df0cca44549d3e9", below);
    const b = record(t, &.{3}, &prompt, &.{ 4, 5 }, .length).receipt();
    try expectHex("d7bbcfd1d13e075b6b5ad014a25fcee3c96845b7b7915da8c16440eafa35a88f", b);
    const all = rc.head(t, 3, merkle.root(&.{ a, below, b }));
    try expectHex("f40329bc5718a4b0b14663281690c887280833d41f97daa8e7484d73008ecec5", all);
    const none = rc.head(t, 0, merkle.root(&.{}));
    try expectHex("73adb7358158564587814a1d83138ee31979d70a5934c720a530551e00f4ae59", none);
}

test "a branch's receipt changes with every field of its record, and the trunk's with every setting" {
    const t = rc.trunk(spec, textOf(&prompt));
    const b = record(t, &.{3}, &prompt, &.{ 4, 5 }, .length);
    var seen: [9]Digest = undefined;
    seen[0] = b.receipt();
    for (1..9) |i| {
        var x = b;
        switch (i) {
            1 => x.parent[31] ^= 1,
            2 => x.index += 1,
            3 => x.seed += 1,
            4 => x.prompt[0] ^= 1,
            5 => x.prompt_len += 1,
            6 => x.output[0] ^= 1,
            7 => x.output_len += 1,
            else => x.finish = .stop,
        }
        seen[i] = x.receipt();
    }
    try expectDistinct(&seen);
    var of: [11]Digest = undefined;
    of[0] = t;
    for (1..11) |i| {
        var x = spec;
        switch (i) {
            1 => x.model[0] ^= 1,
            2 => x.contract[0] ^= 1,
            3 => x.settings[0] ^= 1,
            4 => x.sampling = null,
            5 => x.sampling.?.seed += 1,
            6 => x.sampling.?.temperature = std.math.nextAfter(f64, 0.7, 1),
            7 => x.sampling.?.top_k += 1,
            8 => x.sampling.?.top_p = std.math.nextAfter(f64, 0.9, 1),
            9 => x.sampling.?.min_p = std.math.nextAfter(f64, 0.05, 1),
            else => x.max_new += 1,
        }
        of[i] = rc.trunk(x, textOf(&prompt));
    }
    try expectDistinct(&of);
}

fn expectDistinct(list: []const Digest) !void {
    for (list, 0..) |a, i| for (list[0..i]) |b| try expect(!std.mem.eql(u8, &a, &b));
}

fn digests(comptime n: usize) [n]Digest {
    var out: [n]Digest = undefined;
    for (&out, 0..) |*d, i| std.crypto.hash.sha2.Sha256.hash(&.{@intCast(i)}, d, .{});
    return out;
}

test "roots of every shape are RFC 6962's" {
    const leaves = digests(33);
    const sizes = [_]usize{ 0, 1, 2, 3, 5, 8, 13, 33 };
    const roots = [_]*const [64]u8{
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "d9de27625445003d8a9739a851e3ff8d41c0683630b4d63a88327a6aaa37c409",
        "604d540f09268b91672ab011394d5266ccd7d4484d0d109411a55848126a1b2c",
        "d1f13800048f5909d4043fc0c152f6643280cba608b672715e56ce159a20629f",
        "6b313b611b40676b9e1dfd70c4503f2379f88f0f1c2740fb7e1cacc32c113465",
        "80e139b44c90f91edebec705cc7586c3d90f4bdadd49628d25c20d4b03419287",
        "8759c611964a1e257c11aab61dcd8206d01ae8c29799365f8f1b94045c0a9db2",
        "8c264d8a67fef7c11910252abbe9fc37ca6407938ffe88785aab55c4e76b5a7f",
    };
    for (sizes, roots) |n, want| try expectHex(want, merkle.root(leaves[0..n]));
}

test "each leaf's proof holds for its own place alone, and no altered, longer or shorter proof does" {
    const leaves = digests(13);
    for (1..leaves.len + 1) |n| {
        const root = merkle.root(leaves[0..n]);
        for (0..n) |i| {
            var room: [merkle.longest]Digest = undefined;
            const proof = merkle.prove(leaves[0..n], i, &room);
            try expect(merkle.holds(leaves[i], i, n, proof, root));
            for (0..n + 1) |other| if (other != i) try expect(!merkle.holds(leaves[i], other, n, proof, root));
            try expect(!merkle.holds(leaves[(i + 1) % leaves.len], i, n, proof, root));
            for (0..proof.len) |k| {
                room[k][7] ^= 1;
                try expect(!merkle.holds(leaves[i], i, n, proof, root));
                room[k][7] ^= 1;
            }
            if (proof.len > 0) try expect(!merkle.holds(leaves[i], i, n, proof[0 .. proof.len - 1], root));
            try expect(!merkle.holds(leaves[i], i, n, room[0 .. proof.len + 1], root));
        }
    }
}
