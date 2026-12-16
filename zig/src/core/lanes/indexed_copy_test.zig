const std = @import("std");
const cfg = @import("config.zig");
const Engine = @import("engine.zig").Engine;
const Stream = @import("stream.zig").Stream;
const Suffix = @import("proposer.zig").SuffixLookup;
const fake = @import("fake.zig");
const be = @import("backend.zig");
const prepare = @import("root_copy.zig").prepare;
const a = std.testing.allocator;
const t = std.testing;
const key = [_]u32{ 11, 12, 13, 14, 15, 16, 17, 18, 19, 20 };
const cont = [_]u32{ 31, 32, 33, 34, 35, 36, 37, 38 };

test "indexed suffix: only a corroborated ten-token hit with six available rows bypasses the chain" {
    const Case = struct { n: usize = 10, continuation: usize = 8, twice: bool = true, cap: ?u32 = null, fast: bool };
    for ([_]Case{
        .{ .fast = true },
        .{ .continuation = 6, .fast = true },
        .{ .continuation = 5, .fast = false },
        .{ .n = 5, .fast = false },
        .{ .n = 4, .fast = false },
        .{ .n = 3, .fast = false },
        .{ .twice = false, .fast = false },
        .{ .cap = 5, .fast = false },
    }) |c| {
        const one = try std.mem.concat(a, u32, &.{ key[0..c.n], cont[0..c.continuation], &.{99} });
        defer a.free(one);
        const two = try std.mem.concat(a, u32, &.{ key[0..c.n], cont[0..c.continuation], &.{98} });
        defer a.free(two);
        const prompt = try std.mem.concat(a, u32, &.{ one, if (c.twice) two else &.{}, key[0 .. c.n - 1] });
        defer a.free(prompt);
        var conf = try cfg.Config.init(a, .{ .exact_width = 16, .root_copies = true }, 16, 15);
        defer conf.deinit(a);
        conf.copy_cap = if (c.cap) |cap| cap else null;
        var target: fake.Fake = .{ .gpa = a };
        defer target.deinit();
        var clock: fake.FixedClock = .{};
        var core = Engine.init(a, &conf, target.backend(), clock.clock());
        defer core.deinit();
        var suffix = try Suffix.init(a, .{ .indexed_suffix = true });
        defer suffix.deinit();
        var stream = try Stream.init(a, .{ .id = "copy", .prompt = prompt, .max_new = 64, .proposer = suffix.proposer() });
        defer stream.deinit(a);
        const request = [_]be.DraftRequest{.{ .stream = &stream, .follow = &.{}, .first = .{ .value = key[c.n - 1] }, .rows = null, .start = prompt.len, .position = prompt.len, .depth = 6 }};
        const got = try prepare(&core, &request);
        try t.expectEqual(@as(u32, if (c.fast) 0 else 6), got[0].depth);
        try t.expectEqual(prompt.len, suffix.suffix.?.indexed);
        if (c.fast) {
            try t.expect(got[0].lanes == null and !got[0].ranks);
            try t.expectEqualSlices(u32, cont[0..c.continuation], try suffix.proposeAfter(prompt, &.{key[c.n - 1]}, 8));
            stream.force.append(a, 91) catch unreachable;
            try t.expectEqual(@as(u32, 6), (try prepare(&core, &request))[0].depth);
        }
    }
}

const Target = struct {
    inner: fake.Fake = .{ .gpa = a, .probe_prompt = 120, .cycle_after = 0 },
    table: be.Backend.VTable = undefined,
    positive: usize = 0,
    absorbs: usize = 0,

    fn backend(x: *Target) be.Backend {
        x.table = x.inner.backend().vtable.*;
        x.table.draft = draft;
        return .{ .ptr = &x.inner, .vtable = &x.table, .first_before_draft = true };
    }

    fn draft(ptr: *anyopaque, requests: []const be.DraftRequest) !void {
        const inner: *fake.Fake = @ptrCast(@alignCast(ptr));
        const x: *Target = @fieldParentPtr("inner", inner);
        for (requests) |r| {
            x.positive += @intFromBool(r.depth > 0);
            x.absorbs += @intFromBool(r.depth == 0);
        }
        try inner.backend().draft(requests);
    }
};

test "indexed suffix: real target verification keeps plain tokens across solo shared and sampled execution" {
    var prompt: [120]u32 = undefined;
    for (&prompt, 0..) |*v, i| v.* = @intCast(11 + i % 3);
    for ([_]bool{ false, true }) |sampled| for ([_]usize{ 1, 2 }) |count| {
        var oracle: [2][64]u32 = undefined;
        for ([_]bool{ false, true }) |drafts| {
            var conf = try cfg.Config.init(a, .{ .exact_width = 16, .batch_rows = 32, .root_copies = true, .hidden_rows = true, .mtp = true, .speculate = true, .drafts = 6, .draft_streams = true, .shared_costs = &.{ .{ .width = 1, .ms = 1 }, .{ .width = 32, .ms = 32 } } }, 16, 15);
            defer conf.deinit(a);
            var target: Target = .{};
            defer target.inner.deinit();
            var clock: fake.FixedClock = .{};
            var core = Engine.init(a, &conf, target.backend(), clock.clock());
            defer core.deinit();
            var streams: [2]Stream = undefined;
            var suffixes: [2]Suffix = undefined;
            var made: usize = 0;
            defer for (streams[0..made], suffixes[0..made]) |*s, *p| {
                s.deinit(a);
                p.deinit();
            };
            for (streams[0..count], suffixes[0..count], 0..) |*s, *p, i| {
                p.* = try Suffix.init(a, .{ .indexed_suffix = true });
                s.* = try Stream.init(a, .{ .id = "copy", .prompt = &prompt, .max_new = 64, .drafts = drafts, .sampling = if (sampled) .{ .seed = 19 + i, .temperature = 0.7 } else null, .proposer = p.proposer() });
                made += 1;
                try core.addStream(s);
            }
            var rounds: usize = 0;
            while (core.live.items.len > 0) : (rounds += 1) {
                try t.expect(rounds < 200);
                try core.step();
            }
            for (streams[0..count], 0..) |*s, i| {
                if (!drafts) @memcpy(&oracle[i], s.emitted()) else try t.expectEqualSlices(u32, &oracle[i], s.emitted());
            }
            if (drafts and !sampled) {
                try t.expect(core.accepted > 0);
                try t.expect(target.absorbs > 0);
                try t.expect(rounds < 64);
            }
        }
    };
}

test "indexed suffix: a rejected copy resumes positive neural depths with exact target output" {
    var prompt: [120]u32 = undefined;
    for (&prompt, 0..) |*v, i| v.* = @intCast(11 + i % 3);
    var conf = try cfg.Config.init(a, .{ .exact_width = 16, .root_copies = true, .hidden_rows = true, .mtp = true, .speculate = true, .drafts = 6 }, 16, 15);
    defer conf.deinit(a);
    var target: Target = .{};
    defer target.inner.deinit();
    var clock: fake.FixedClock = .{};
    var core = Engine.init(a, &conf, target.backend(), clock.clock());
    defer core.deinit();
    var suffix = try Suffix.init(a, .{ .indexed_suffix = true });
    defer suffix.deinit();
    var stream = try Stream.init(a, .{ .id = "copy", .prompt = &prompt, .max_new = 80, .proposer = suffix.proposer() });
    defer stream.deinit(a);
    try core.addStream(&stream);
    try t.expectEqual(@as(usize, 0), target.positive);
    try core.step();
    try t.expect(core.accepted > 0);
    const before = stream.emitted().len;
    target.inner.pattern = &.{ 14, 15, 16 };
    try core.step();
    try t.expectEqual(before + 1, stream.emitted().len);
    try t.expect(suffix.suffix.?.cooldown > 0);
    try t.expect(target.positive > 0);
    while (!stream.finished) try core.step();
    for (stream.emitted()[before..], before..) |v, i| try t.expectEqual(@as(u32, @intCast(14 + i % 3)), v);
}

fn pipelineReply(drafts: bool, forced: bool) ![64]u32 {
    var prompt: [120]u32 = undefined;
    for (&prompt, 0..) |*v, i| v.* = @intCast(11 + i % 3);
    var response: [80]u32 = undefined;
    for (&response, 0..) |*v, i| v.* = @intCast(11 + i % 3);
    response[3] = 14;
    var conf = try cfg.Config.init(a, .{ .exact_width = 16, .gpu_tokens = true, .mtp = false, .root_copies = true }, 16, 15);
    defer conf.deinit(a);
    try t.expect(conf.pipelined and !conf.family_mtp);
    var target: fake.Fake = .{ .gpa = a, .probe_prompt = prompt.len, .cycle_after = 0, .ring_len = 64, .pattern = &response };
    defer target.deinit();
    var clock: fake.FixedClock = .{};
    var core = Engine.init(a, &conf, target.backend(), clock.clock());
    defer core.deinit();
    var suffix = try Suffix.init(a, .{ .indexed_suffix = true });
    defer suffix.deinit();
    var stream = try Stream.init(a, .{ .id = "pipeline", .prompt = &prompt, .max_new = 64, .drafts = drafts, .proposer = suffix.proposer() });
    defer stream.deinit(a);
    try core.addStream(&stream);
    if (drafts) {
        var opening_steps: usize = 0;
        while (core.drafted == 0) : (opening_steps += 1) {
            try t.expect(opening_steps < 8);
            try core.step();
        }
        try t.expect(core.drafted > 0 and core.accepted == 0);
        try t.expectEqual(@as(u32, 2), suffix.suffix.?.cooldown);
        try t.expectEqual(@as(usize, 4), stream.emitted().len);
        for (0..8) |_| {
            try t.expectEqual(@as(usize, 0), (try suffix.proposeAfter(stream.context.items, &.{}, 8)).len);
            try t.expectEqual(@as(u32, 2), suffix.suffix.?.cooldown);
        }
        if (forced) try stream.force.appendSlice(a, &.{ 42, 43 });
        const emitted = stream.emitted().len;
        try core.step();
        try t.expectEqual(emitted, stream.emitted().len);
        try t.expectEqual(@as(u32, 2), suffix.suffix.?.cooldown);
        if (forced) for ([_]u32{ 42, 43 }) |token| {
            try core.step();
            try t.expectEqual(token, stream.emitted()[stream.emitted().len - 1]);
            try t.expectEqual(@as(u32, 2), suffix.suffix.?.cooldown);
        };
        for ([_]u32{ 1, 0 }) |cooldown| {
            const before = stream.emitted().len;
            try core.step();
            try t.expectEqual(before + 1, stream.emitted().len);
            try t.expectEqual(cooldown, suffix.suffix.?.cooldown);
        }
        var steps: usize = 0;
        while (core.accepted == 0 and steps < 12) : (steps += 1) try core.step();
        try t.expect(core.accepted > 0);
        try t.expectEqual(@as(u8, 0), suffix.suffix.?.failures);
    } else {
        while (stream.emitted().len < 4) try core.step();
        if (forced) try stream.force.appendSlice(a, &.{ 42, 43 });
    }
    var steps: usize = 0;
    while (!stream.finished) : (steps += 1) {
        try t.expect(steps < 150);
        try core.step();
    }
    try t.expectEqual(@as(usize, 0), target.ringHeld());
    var reply: [64]u32 = undefined;
    @memcpy(&reply, stream.emitted());
    return reply;
}

test "indexed suffix: pipelined no-MTP rejection expires after two completed non-forced draws" {
    for ([_]bool{ false, true }) |forced| {
        const plain = try pipelineReply(false, forced);
        const copied = try pipelineReply(true, forced);
        try t.expectEqualSlices(u32, &plain, &copied);
    }
}
