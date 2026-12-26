//! The five mixers down one path: sizes against main's, then freeze, thaw, fork and rollback against serial runs.
const std = @import("std");
const image = @import("../rows_image.zig");
const mixers = @import("token_mixers.zig");
const rig = @import("mixer_rig.zig");
const Group = mixers.Group;
const Spec = mixers.TokenMixerSpec;
const StateMap = mixers.state.StateMap;
const Rig = rig.Rig;
const gpa = std.testing.allocator;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectError = std.testing.expectError;

const prompt = [_]u32{ 5, 9, 2, 7, 1, 8, 3, 3, 6, 4, 0 };
const reply = [_]u32{ 12, 15, 11, 19, 14, 13 };
const other = [_]u32{ 21, 28, 24, 22, 27, 20 };

test "fluid mixers: six models' states come out at the bytes main gives them" {
    const latent: mixers.Mla = .{ .latent = 512, .rope = 64 };
    const full: Spec = .{ .dsa = .{ .base = .{ .mla = latent }, .topk = 2048, .index = .{ .dim = 128, .block = 64 } } };
    const reuses: Spec = .{ .dsa = .{ .base = .{ .mla = latent }, .topk = 2048, .index = null } };
    const qwen = [_]Group{
        .{ .spec = .{ .gdn = .{ .key_heads = 16, .value_heads = 48, .key_dim = 128, .value_dim = 128, .taps = 4 } }, .layers = 48 },
        .{ .spec = .{ .gqa = .{ .kv_heads = 4, .head_dim = 256 } }, .layers = 16 },
    };
    const k3 = [_]Group{
        .{ .spec = .{ .gdn = .{ .key_heads = 96, .value_heads = 96, .key_dim = 128, .value_dim = 128, .taps = 4 } }, .layers = 69 },
        .{ .spec = .{ .mla = latent }, .layers = 24 },
    };
    const ling = [_]Group{
        .{ .spec = .{ .gdn = .{ .key_heads = 16, .value_heads = 16, .key_dim = 128, .value_dim = 128, .taps = 4 } }, .layers = 18 },
        .{ .spec = .{ .mla = latent }, .layers = 6 },
    };
    const nemotron = [_]Group{
        .{ .spec = .{ .mamba = .{ .heads = 64, .head_dim = 64, .state_dim = 128, .groups = 8, .taps = 4 } }, .layers = 1 },
        .{ .spec = .{ .gqa = .{ .kv_heads = 2, .head_dim = 128 } }, .layers = 1 },
    };
    const glm = [_]Group{ .{ .spec = full, .layers = 21 }, .{ .spec = reuses, .layers = 57 } };
    const ernie = [_]Group{.{ .spec = full, .layers = 6 }};
    const cases = [_]struct { stack: []const Group, fixed: u64, token: u64 }{
        .{ .stack = &qwen, .fixed = 153_944_064, .token = 65_536 }, // 48 x (48 x 128 x 128 x 4 + 3 x 10240 x 2)
        .{ .stack = &k3, .fixed = 449_372_160, .token = 27_648 }, // cluster/model.zig: 69 linear, 24 MLA
        .{ .stack = &ling, .fixed = 19_537_920, .token = 6_912 }, // ling/metal_forward.zig: 18 linear, 6 MLA
        .{ .stack = &nemotron, .fixed = 2_134_016, .token = 1_024 }, // nemotron/snapshot.zig: a layer of each kind
        .{ .stack = &glm, .fixed = 0, .token = 95_232 }, // GLM-5.3: 1,152 a layer, 256 more in 21 of them
        .{ .stack = &ernie, .fixed = 0, .token = 8_448 }, // ERNIE 5.5: 6,912 of latents, 1,536 of keys
    };
    for (cases) |c| {
        const f = try mixers.footprint(c.stack);
        try expectEqual(c.fixed, f.fixed);
        try expectEqual(c.token, f.token);
        var m = try StateMap.init(gpa, c.stack, 256);
        defer m.deinit(gpa);
        const l = m.layout();
        try expectEqual(c.fixed, l.fixed_bytes);
        try expectEqual(c.fixed, l.snap_bytes);
        try expectEqual(c.token * 256, l.pageBytes());
        try expectEqual(@as(usize, 65), m.pages(16_385));
        try expectEqual(c.fixed + 16_385 * c.token, @as(u64, m.size(16_385)));
        try expectEqual(try f.at(16_385), @as(u64, m.size(16_385)));
    }
    var m = try StateMap.init(gpa, &qwen, 256);
    defer m.deinit(gpa);
    try expectEqual(@as(usize, 16 * 2 * 4), m.strips.len); // the 27B's disk image: a part a head, keys then values
    for (m.strips, 0..) |x, i| {
        try expectEqual(@as(u32, 512), x.row);
        try expectEqual(i * 512, x.before);
        try expectEqual(if (i % 8 < 4) mixers.Role.keys else mixers.Role.values, x.role);
    }
}

test "fluid mixers: a shape with a zero, a contradiction or too many bytes is refused by name" {
    const big = std.math.maxInt(u32);
    const rows: mixers.Dsa.Base = .{ .gqa = .{ .kv_heads = 1, .head_dim = 8 } };
    const bad = [_]Spec{
        .{ .gqa = .{ .kv_heads = 0, .head_dim = 8 } },
        .{ .mla = .{ .latent = 8, .rope = 0 } },
        .{ .gdn = .{ .key_heads = 16, .value_heads = 40, .key_dim = 8, .value_dim = 8, .taps = 4 } },
        .{ .gdn = .{ .key_heads = 1, .value_heads = 1, .key_dim = 8, .value_dim = 8, .taps = 1 } },
        .{ .mamba = .{ .heads = 64, .head_dim = 8, .state_dim = 8, .groups = 0, .taps = 4 } },
        .{ .mamba = .{ .heads = 64, .head_dim = 8, .state_dim = 8, .groups = 7, .taps = 4 } },
        .{ .mamba = .{ .heads = 0, .head_dim = 8, .state_dim = 8, .groups = 8, .taps = 4 } },
        .{ .mamba = .{ .heads = 64, .head_dim = 8, .state_dim = 8, .groups = 8, .taps = 1 } },
        .{ .dsa = .{ .base = rows, .topk = 0, .index = null } },
        .{ .dsa = .{ .base = rows, .topk = 4, .index = .{ .dim = 8, .block = 0 } } },
        .{ .dsa = .{ .base = rows, .topk = 4, .index = .{ .dim = 0, .block = 4 } } },
    };
    for (bad) |spec| try expectError(error.BadMixer, spec.planes());
    const large = [_]Spec{
        .{ .mamba = .{ .heads = big, .head_dim = big, .state_dim = big, .groups = 1, .taps = 4 } },
        .{ .gqa = .{ .kv_heads = 1, .head_dim = big } },
        .{ .mla = .{ .latent = big, .rope = 1 } },
        .{ .gdn = .{ .key_heads = big, .value_heads = big, .key_dim = big, .value_dim = big, .taps = 4 } },
    };
    for (large) |spec| try expectError(error.MixerTooLarge, spec.planes());
    const wide: Spec = .{ .gqa = .{ .kv_heads = 1 << 20, .head_dim = 1 << 20 } }; // fits one token, not a stream
    try expectError(error.MixerTooLarge, StateMap.init(gpa, &.{.{ .spec = wide, .layers = 1 }}, 256));
    try expectError(error.BadPages, StateMap.init(gpa, rig.indexed, 0));
}

test "fluid mixers: an image is the fixed block and then each strip's rows, and disk ranges reach every byte once" {
    const block = 3; // no multiple of a page's 4 rows, so a disk block crosses pages
    for (rig.stacks) |stack| {
        var r = try Rig.init(gpa, stack, 4);
        defer r.deinit();
        var s = try r.open(prompt.len);
        defer r.close(&s);
        try r.serial(&s, &prompt);
        var want: std.ArrayList(u8) = .empty;
        defer want.deinit(gpa);
        try want.appendSlice(gpa, s.fixed);
        for (0..r.m.strips.len) |i| {
            for (0..s.length) |at| try want.appendSlice(gpa, r.m.rowAt(r.mem(), &s, i, @intCast(at)));
        }
        const got = try r.kept(&s);
        defer gpa.free(got);
        try std.testing.expectEqualSlices(u8, want.items, got);
        try expectError(error.ImageSize, r.m.freeze(r.mem(), &s, got[1..]));

        var parts: std.ArrayList(image.Part) = .empty;
        defer parts.deinit(gpa);
        try r.m.parts(s.length, &parts, gpa);
        try expect(image.valid(parts.items, s.length, block));
        try expectEqual(@as(u64, got.len), image.imageBytes(parts.items));
        var ranges: std.ArrayList(image.Range) = .empty;
        defer ranges.deinit(gpa);
        for (0..s.length / block) |k| try image.blockRanges(parts.items, block, 0, @intCast(k), &ranges, gpa);
        try expectEqual(s.length / block * r.m.strips.len, ranges.items.len); // one run a strip in each block
        try image.ownRanges(parts.items, s.length, block, &ranges, gpa);
        const again = try gpa.alloc(u8, got.len);
        defer gpa.free(again);
        @memset(again, 0);
        var n: usize = 0;
        for (ranges.items) |g| {
            var w = r.m.walk(s.length, g);
            while (w.next()) |x| {
                @memcpy(again[x.image..][0..x.len], x.live(r.mem(), &s));
                n += x.len;
            }
        }
        try expectEqual(got.len, n);
        try std.testing.expectEqualSlices(u8, got, again);
    }
}

test "fluid mixers: a thawed stream is the frozen one and goes on as if it had never stopped" {
    for (rig.stacks) |stack| {
        var r = try Rig.init(gpa, stack, 4);
        defer r.deinit();
        var s = try r.open(20);
        defer r.close(&s);
        try r.serial(&s, &prompt);
        const kept = try r.kept(&s);
        defer gpa.free(kept);
        var q = try Rig.init(gpa, stack, 3); // an image is the same whatever page size it left or comes back to
        defer q.deinit();
        var t = try q.open(20);
        defer q.close(&t);
        try expectError(error.ImageSize, q.m.thaw(q.mem(), &t, s.length, kept[1..]));
        try q.m.thaw(q.mem(), &t, s.length, kept);
        const again = try q.kept(&t);
        defer gpa.free(again);
        try std.testing.expectEqualSlices(u8, kept, again);
        try q.serial(&t, &reply);
        try q.matches(&t, &.{ &prompt, &reply });
        if (q.m.strips.len > 0) try expectError(error.HoldsPages, q.m.thaw(q.mem(), &t, s.length, kept));
    }
}

test "fluid mixers: a fork shares whole pages, and neither side ever sees the other's rows" {
    for (rig.stacks) |stack| {
        var r = try Rig.init(gpa, stack, 4);
        defer r.deinit();
        var a = try r.open(20);
        defer r.close(&a);
        try r.serial(&a, &prompt);
        var b = try r.open(20);
        defer r.close(&b);
        try r.m.fork(r.mem(), &a, a.length, &b);
        try r.same(&a, &b);
        for (b.lease.ids.items, 0..) |id, i| try expectEqual(@as(u32, if (i < prompt.len / 4) 2 else 1), r.pool.holders(id));
        try r.serial(&b, &other);
        try r.serial(&a, &reply);
        try r.matches(&a, &.{ &prompt, &reply });
        try r.matches(&b, &.{ &prompt, &other });
        if (r.m.strips.len > 0) try expectError(error.HoldsPages, r.m.fork(r.mem(), &a, a.length, &b));
    }
}

test "fluid mixers: rows fork at any earlier length, a recurrence only where it stands" {
    for (rig.stacks) |stack| {
        var r = try Rig.init(gpa, stack, 4);
        defer r.deinit();
        var a = try r.open(20);
        defer r.close(&a);
        try r.serial(&a, &prompt);
        for ([_]u32{ 6, 8, 0 }) |at| {
            var b = try r.open(20);
            defer r.close(&b);
            const early = r.m.fork(r.mem(), &a, at, &b);
            if (r.m.fixed > 0) {
                try expectError(error.NeedsKeptState, early);
                continue;
            }
            try early;
            try r.serial(&b, &other);
            try r.matches(&b, &.{ prompt[0..at], &other });
        }
        var c = try r.open(0);
        defer r.close(&c);
        try expectError(error.NeedsKeptState, r.m.fork(r.mem(), &a, a.length + 1, &c));
        if (r.m.strips.len > 0) try expectError(error.PastReservation, r.m.fork(r.mem(), &a, a.length, &c));
        for (a.lease.ids.items) |id| try expectEqual(@as(u32, 1), r.pool.holders(id));
        try r.matches(&a, &.{&prompt});
    }
}

test "fluid mixers: a fork that runs out of memory leaves no holder behind" {
    var failing = std.testing.FailingAllocator.init(gpa, .{});
    var r = try Rig.init(failing.allocator(), rig.indexed, 4);
    defer r.deinit();
    var a = try r.open(20);
    defer r.close(&a);
    try r.serial(&a, &prompt);
    var b = try r.open(20);
    defer r.close(&b);
    failing.fail_index = failing.alloc_index;
    try expectError(error.OutOfMemory, r.m.fork(r.mem(), &a, a.length, &b));
    try expectEqual(@as(usize, 0), b.lease.ids.items.len);
    for (a.lease.ids.items) |id| try expectEqual(@as(u32, 1), r.pool.holders(id));
}

test "fluid mixers: a window keeps any prefix and leaves what a serial run holds" {
    for (rig.stacks) |stack| {
        for (0..6) |keep| {
            var r = try Rig.init(gpa, stack, 4);
            defer r.deinit();
            var s = try r.open(24);
            defer r.close(&s);
            try r.serial(&s, &prompt);
            var tokens: [5]u32 = undefined;
            var parents: [5]?u32 = undefined;
            var path: [5]u32 = undefined;
            for (0..5) |i| {
                tokens[i] = if (i < keep) reply[i] else 90; // the first `keep` drafts are right, the rest wrong
                parents[i] = if (i == 0) null else @intCast(i - 1);
                path[i] = @intCast(i);
            }
            const reserved = s.lease.promised + s.lease.ids.items.len;
            try r.verify(&s, &tokens, &parents, path[0..keep]);
            try expectEqual(r.m.pages(prompt.len + keep), s.lease.ids.items.len);
            try expectEqual(reserved, s.lease.promised + s.lease.ids.items.len); // cut pages are promised again
            try r.matches(&s, &.{ &prompt, reply[0..keep] });
            try r.serial(&s, &other);
            try r.matches(&s, &.{ &prompt, reply[0..keep], &other });
        }
    }
}

test "fluid mixers: a tree window keeps one branch, its rows closed up" {
    const tokens = [_]u32{ reply[0], 90, reply[1], 91, reply[2] };
    const parents = [_]?u32{ null, 0, 0, 1, 2 };
    for (rig.stacks) |stack| {
        var r = try Rig.init(gpa, stack, 4);
        defer r.deinit();
        var s = try r.open(24);
        defer r.close(&s);
        try r.serial(&s, &prompt);
        try r.verify(&s, &tokens, &parents, &.{ 0, 2, 4 });
        try r.matches(&s, &.{ &prompt, reply[0..3] });
        const log = r.log[0 .. 5 * r.m.inputs];
        try r.pool.cover(&s.lease, r.m.pages(s.length + 5), null);
        for ([_][]const u32{ &.{ 1, 1 }, &.{ 2, 0 }, &.{5} }) |path| {
            try expectError(error.BadWindow, r.m.rollback(r.mem(), &s, .{ .rows = 5, .log = log }, path));
        }
        if (log.len > 0) try expectError(error.BadWindow, r.m.rollback(r.mem(), &s, .{ .rows = 5, .log = log[1..] }, &.{}));
        try r.matches(&s, &.{ &prompt, reply[0..3] }); // a refusal changes nothing
    }
}
