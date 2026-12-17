//! Schema extraction and adversarial proposals through the same lane verifier used by serving.
const std = @import("std");
const json = @import("json");
const lanes = @import("lanes");
const mod = @import("tool_boilerplate_draft.zig");
const t = std.testing;
const a = t.allocator;
const schema = "[{\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"parameters\":{\"type\":\"object\",\"required\":[\"path\",\"offset\"],\"properties\":{\"path\":{\"type\":\"string\"},\"offset\":{\"type\":\"integer\"}}}}}]";

pub const Codec = struct {
    calls: usize = 0,
    fixed: ?[]const u32 = null,
    padded: bool = false,

    pub fn codec(s: *Codec) lanes.proposer.TextCodec {
        return .{ .ctx = s, .encode = encode, .decode = decode };
    }

    fn encode(ptr: *anyopaque, gpa: std.mem.Allocator, text: []const u8) ![]u32 {
        const s: *Codec = @ptrCast(@alignCast(ptr));
        s.calls += 1;
        if (s.fixed) |ids| return gpa.dupe(u32, ids);
        const ids = try gpa.alloc(u32, if (s.padded) mod.max_pattern_tokens else text.len);
        @memset(ids, 0);
        for (ids[0..text.len], text) |*id, byte| id.* = byte;
        return ids;
    }

    fn decode(_: *anyopaque, gpa: std.mem.Allocator, ids: []const u32) ![]u8 {
        const text = try gpa.alloc(u8, ids.len);
        for (text, ids) |*byte, id| byte.* = @intCast(id);
        return text;
    }
};

fn byteIds(text: []const u8) ![]u32 {
    var codec: Codec = .{};
    return Codec.encode(&codec, a, text);
}

test "tool-boilerplate: disabled and empty tools allocate and tokenize nothing" {
    var codec: Codec = .{};
    var buffer: [0]u8 = .{};
    var fail: std.heap.FixedBufferAllocator = .init(&buffer);
    for ([_]bool{ false, true }) |enabled| {
        var draft = try mod.Draft.init(fail.allocator(), &.{}, codec.codec(), .{ .enabled = enabled });
        defer draft.deinit();
        try t.expectEqual(@as(usize, 0), draft.count);
        try t.expectEqual(@as(usize, 0), draft.propose(&.{1}, &.{}, 10).len);
    }
    var draft = try mod.Draft.init(fail.allocator(), &.{.null}, codec.codec(), .{});
    defer draft.deinit();
    try t.expectEqual(@as(usize, 0), codec.calls);
}

test "tool-boilerplate: deterministic schema order, quoted names and required keys" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const tools = (try json.parse(arena.allocator(), schema)).ok.array;
    var codec: Codec = .{};
    var one = try mod.Draft.init(a, tools, codec.codec(), .{ .enabled = true });
    defer one.deinit();
    var two = try mod.Draft.init(a, tools, codec.codec(), .{ .enabled = true });
    defer two.deinit();
    try t.expect(one.count > 10);
    try t.expectEqual(one.count, two.count);
    for (one.patterns[0..one.count], two.patterns[0..two.count]) |x, y| try t.expectEqualSlices(u32, x, y);
    const expected = try byteIds("{\"name\":\"read_file\",\"arguments\":{\"path\":\"");
    defer a.free(expected);
    var found = false;
    for (one.patterns[0..one.count]) |pattern| found = found or std.mem.eql(u32, expected, pattern);
    try t.expect(found);
    const reordered = (try json.parse(arena.allocator(), "[{\"name\":\"z\"},{\"name\":\"a\\\"b\"}]")).ok.array;
    var forward = try mod.Draft.init(a, reordered, codec.codec(), .{ .enabled = true });
    defer forward.deinit();
    std.mem.reverse(json.Value, reordered);
    var reverse = try mod.Draft.init(a, reordered, codec.codec(), .{ .enabled = true });
    defer reverse.deinit();
    try t.expectEqual(forward.count, reverse.count);
    for (forward.patterns[0..forward.count], reverse.patterns[0..reverse.count]) |x, y| try t.expectEqualSlices(u32, x, y);
}

test "tool-boilerplate: exact longest suffix across JSON and XML, joined tails and deterministic ties" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const tools = (try json.parse(arena.allocator(), schema)).ok.array;
    var codec: Codec = .{};
    var draft = try mod.Draft.init(a, tools, codec.codec(), .{ .enabled = true });
    defer draft.deinit();
    for (draft.patterns[0..draft.count]) |pattern| {
        for (1..pattern.len) |end| {
            const history = try a.alloc(u32, end + 1);
            defer a.free(history);
            history[0] = 999;
            @memcpy(history[1..], pattern[0..end]);
            var longest: usize = 0;
            var want: []const u32 = &.{};
            for (draft.patterns[0..draft.count]) |candidate| for (1..candidate.len) |cut| {
                const n = @min(history.len, cut);
                var size = n;
                while (size >= draft.minimum) : (size -= 1) {
                    if (std.mem.eql(u32, history[history.len - size ..], candidate[cut - size .. cut])) {
                        if (size > longest) {
                            longest = size;
                            want = candidate[cut..][0..@min(7, candidate.len - cut)];
                        }
                        break;
                    }
                }
            };
            try t.expectEqualSlices(u32, want, draft.propose(history, &.{}, 7));
            try t.expectEqual(longest, draft.matched);
            const split = history.len / 2;
            try t.expectEqualSlices(u32, want, draft.propose(history[0..split], history[split..], 7));
        }
    }
    try t.expectEqual(@as(usize, 0), draft.propose(&.{ 1, 2, 3 }, &.{}, 20).len);
    try t.expectEqual(@as(usize, 0), draft.propose(&.{}, &.{}, 0).len);
}

test "tool-boilerplate: caps deduplicate and free every allocation including failure paths" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const tools = try arena.allocator().alloc(json.Value, mod.max_tools + 5);
    for (tools, 0..) |*tool, i| {
        const name = try std.fmt.allocPrint(arena.allocator(), "tool_{d}", .{i});
        const object = try json.newObject(arena.allocator());
        try object.put(arena.allocator(), "name", .{ .string = name });
        tool.* = .{ .object = object };
    }
    var codec: Codec = .{};
    var draft = try mod.Draft.init(a, tools, codec.codec(), .{ .enabled = true });
    defer draft.deinit();
    try t.expectEqual(@as(usize, mod.max_patterns), draft.count);
    try t.expect(draft.tokens <= mod.max_tokens);
    for (draft.patterns[0..draft.count]) |pattern| try t.expect(pattern.len <= mod.max_pattern_tokens);
    codec.padded = true;
    var total_cap = try mod.Draft.init(a, tools, codec.codec(), .{ .enabled = true });
    defer total_cap.deinit();
    try t.expectEqual(@as(usize, mod.max_tokens), total_cap.tokens);
    try t.expectEqual(@as(usize, mod.max_tokens / mod.max_pattern_tokens), total_cap.count);
    const Fail = struct {
        fn run(gpa: std.mem.Allocator, source: []const json.Value) !void {
            var c: Codec = .{};
            var d = try mod.Draft.init(gpa, source, c.codec(), .{ .enabled = true });
            defer d.deinit();
        }
    };
    try t.checkAllAllocationFailures(a, Fail.run, .{tools[0..2]});
    var large: [mod.max_pattern_tokens + 1]u32 = @splat(1);
    codec.fixed = &large;
    var capped = try mod.Draft.init(a, tools, codec.codec(), .{ .enabled = true });
    defer capped.deinit();
    try t.expectEqual(@as(usize, 0), capped.count);
}

fn verified(sampling: ?lanes.Sampling, enabled: bool, corrupt: ?usize, indexed: bool) !struct { tokens: []u32, accepted: u64, drafted: u64 } {
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    var prediction: [48]u32 = undefined;
    @memcpy(prediction[0..prompt.len], &prompt);
    for (prompt.len..prediction.len) |i| prediction[i] = lanes.fake.next(prediction[0..i], sampling, i);
    if (corrupt) |i| prediction[prompt.len + i] = (prediction[prompt.len + i] + 1) % lanes.fake.vocab;
    var codec: Codec = .{ .fixed = &prediction };
    var draft = try mod.Draft.init(a, &.{.null}, codec.codec(), .{ .enabled = enabled });
    defer draft.deinit();
    var base = try lanes.SuffixLookup.init(a, .{ .min_match = 6, .indexed_suffix = indexed });
    defer base.deinit();
    var pair = lanes.proposer.Pair.init(base.proposer(), draft.proposer());
    var config = try lanes.Config.init(a, .{ .exact_width = 16, .lone_copies = true, .max_streams = 2 }, 16, 15);
    defer config.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var engine = lanes.Engine.init(a, &config, target.backend(), clock.clock());
    defer engine.deinit();
    var stream = try lanes.Stream.init(a, .{ .id = "patterns", .prompt = &prompt, .max_new = 32, .sampling = sampling, .drafts = enabled, .proposer = pair.proposer() });
    defer stream.deinit(a);
    try engine.addStream(&stream);
    while (engine.activeCount() > 0) try engine.step();
    return .{ .tokens = try a.dupe(u32, stream.emitted()), .accepted = @intCast(stream.accepted), .drafted = @intCast(stream.drafted) };
}

test "tool-boilerplate: real greedy and sampled target verification rejects wrong candidates without token drift" {
    for ([_]?lanes.Sampling{ null, .{ .seed = 1729, .temperature = 0.8, .top_k = 20, .top_p = 0.9 } }) |sampling| {
        const plain = try verified(sampling, false, null, false);
        defer a.free(plain.tokens);
        for ([_]bool{ false, true }) |indexed| for ([_]?usize{ null, 0, 1, 7, 15 }) |corrupt| {
            const actual = try verified(sampling, true, corrupt, indexed);
            defer a.free(actual.tokens);
            try t.expectEqualSlices(u8, std.mem.sliceAsBytes(plain.tokens), std.mem.sliceAsBytes(actual.tokens));
            try t.expect(actual.drafted > 0);
            if (corrupt == null) try t.expect(actual.accepted > 0);
        };
    }
}
