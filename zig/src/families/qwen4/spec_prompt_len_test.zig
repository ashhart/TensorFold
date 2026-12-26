//! Drafts after prompts of 1 + K tokens on the Qwen4 GDN target: replies equal plain ones bit for bit.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const L = @import("core").lanes;
const lt = @import("dflash2_lanes_test.zig");
const n = @import("../../../tests/qwen4/numeric_gpu.zig");
const E = @import("engine.zig").Engine(n.G);
const D = @import("numeric_lanes_test.zig").D;
const A = @import("lanes_adapter.zig").Adapter(E, D, L);

/// Every draft right, none right, and two mixes: full keeps, keeps of the pending row alone and partial ones.
const patterns = [_]u32{ 0x7fffffff, 0, 0x55555555, 0x12345678 };
/// Copy depths K; the DFlash2 block of 8 holds K up to 7.
const depths = [_]u32{ 1, 2, 3, 4, 5, 7, 8 };
const max_new = 16;

/// `len` prompt tokens past the end token, varied by `seed` so streams differ.
fn promptOf(buf: []u32, len: usize, seed: u32) []const u32 {
    for (buf[0..len], 0..) |*x, i| x.* = 3 + (seed + 5 * @as(u32, @intCast(i))) % 29;
    return buf[0..len];
}

test "Qwen4 spec prompt lengths: DFlash2 after prompts of K, 1 + K and 2 + K tokens equals plain; taps agree" {
    var buf: [9]u32 = undefined;
    for ([_]usize{ 1, 2 }) |streams| {
        var f = try lt.Fx.open(streams);
        defer f.deinit();
        for (2..10) |len| {
            // two streams run only the 1 + K prompt of each depth: the shared verify beside its twin
            if (streams == 2 and len > 8) continue;
            const prompt = promptOf(&buf, len, 0);
            var none: lt.Taps = .{ .adapter = undefined };
            defer none.deinit();
            const plain = try lt.replies(&f, streams, .{ .prompt = prompt }, &none);
            defer lt.free(plain);
            try t.expect(plain[0].len > 1);
            const want = try std.mem.concat(a, u32, &.{ prompt, plain[0] });
            defer a.free(want);
            var rows: lt.Taps = .{ .adapter = undefined };
            defer rows.deinit();
            for (1..8) |depth| for (patterns, 0..) |pattern, i| {
                // one stream: depths whose 1 + K is this length or a neighbour; two: the 1 + K one, two patterns
                if (len + 1 < 1 + depth or len > 2 + depth) continue;
                if (streams == 2 and (len != 1 + depth or i % 2 == 1)) continue;
                const out = try lt.replies(&f, streams, .{ .depth = @intCast(depth), .pattern = pattern, .want = want, .prompt = prompt }, &rows);
                defer lt.free(out);
                for (out) |o| try t.expectEqualSlices(u32, plain[0], o);
                if (pattern == 0) try t.expectEqual(@as(u64, 0), rows.accepted);
                if (pattern == patterns[0]) try t.expect(rows.accepted > 0);
            };
            try t.expect(rows.compared > 0);
            // the drafter read each prompt row and the first reply row as the target's own (nonzero) rows
            for (0..streams) |s| for (0..len + 1) |pos| {
                const row = rows.rows.get(.{ s, pos }) orelse return error.TestPositionNotAbsorbed;
                try t.expect(!std.mem.allEqual(u8, row, 0));
            };
        }
    }
}

/// A priced copy proposer drafting `depth` tokens of the plain reply: right where `pattern` marks a position.
const Copy = struct {
    want: []const u32,
    pattern: u32,
    depth: usize,
    full: usize = 0, // proposals of the whole depth: verify windows of 1 + K rows
    buf: [16]u32 = undefined,
    fn give(p: *anyopaque, context: []const u32, max: i64) ![]const u32 {
        const c: *Copy = @ptrCast(@alignCast(p));
        const most = @min(@as(usize, @intCast(@max(max, 0))), c.depth);
        var k: usize = 0;
        while (k < most and context.len + k < c.want.len) : (k += 1) {
            const at = context.len + k;
            const marked = (c.pattern >> @intCast(at % 31)) & 1 == 1;
            c.buf[k] = if (marked) c.want[at] else (c.want[at] + 1) % 32;
        }
        if (k == c.depth) c.full += 1;
        return c.buf[0..k];
    }
    fn matched(_: *anyopaque) i64 {
        return 32;
    }
    fn proposer(c: *Copy) L.proposer.Proposer {
        return .{ .ptr = c, .vtable = &.{ .propose = give, .last_match = matched, .priced = true } };
    }
};

/// One stream: its prompt, its prompt cuts, and when it begins (`after` rounds of the streams already in).
const Spec = struct { prompt: []const u32, chunks: []const u32 = &.{}, after: usize = 0, pattern: u32 = 0, want: []const u32 = &.{} };

/// The specs decoded together with copies at `depth` (0: plain): the first added whole, others a chunk per round.
fn decode(f: *lt.Fx, depth: u32, specs: []const Spec) ![][]u32 {
    var drawer: D = .{};
    var adapter = try A.init(a, f.e, &drawer);
    defer adapter.deinitDrained();
    var config = try L.Config.init(a, adapter.facts(), 1 + @max(depth, 1), @max(depth, 1));
    defer config.deinit(a);
    config.timed = false;
    var clock: L.backend.WallClock = .{ .io = t.io };
    var core = L.Engine.init(a, &config, adapter.backend(), clock.clock());
    defer core.deinit();
    var copies: [3]Copy = undefined;
    var ss: [3]L.Stream = undefined;
    for (specs, 0..) |spec, i| {
        copies[i] = .{ .want = spec.want, .pattern = spec.pattern, .depth = depth };
        ss[i] = try L.Stream.init(a, .{ .id = "abc"[i..][0..1], .prompt = spec.prompt, .max_new = max_new, .drafts = depth > 0, .proposer = copies[i].proposer(), .chunks = spec.chunks });
    }
    defer for (ss[0..specs.len]) |*s| s.deinit(a);
    try core.addStream(&ss[0]);
    var state: [3]enum { waiting, filling, live } = .{ .live, .waiting, .waiting };
    var rounds: usize = 0;
    while (true) : (rounds += 1) {
        try t.expect(rounds < 400);
        var waiting = false;
        for (specs[1..], 1..) |spec, i| {
            if (state[i] == .live) continue;
            waiting = true;
            if (rounds < spec.after) continue;
            if (try core.fillStream(&ss[i], state[i] == .waiting)) state[i] = .live else state[i] = .filling;
        }
        if (core.activeCount() > 0) try core.step() else if (!waiting) break;
    }
    if (depth > 0) for (specs, 0..) |spec, i| {
        try t.expect(ss[i].drafted > 0 and copies[i].full > 0);
        if (spec.pattern == patterns[0]) try t.expect(ss[i].accepted > 0);
    };
    if (depth > 0 and specs.len > 1) try t.expect(core.shared_rounds > 0);
    const out = try a.alloc([]u32, specs.len);
    for (out, ss[0..specs.len]) |*o, *s| o.* = try a.dupe(u32, s.emitted());
    return out;
}

/// A prompt's reply decoded alone and plain, whole.
fn plainOf(f: *lt.Fx, prompt: []const u32) ![]u32 {
    const out = try decode(f, 0, &.{.{ .prompt = prompt }});
    defer a.free(out);
    try t.expect(out[0].len > 1);
    return out[0];
}

test "Qwen4 spec prompt lengths: copies at K 1-8 beside 1 + K prompt chunks between verify rounds equal plain" {
    var f = try lt.Fx.openWindow(3, 16);
    defer f.deinit();
    for (depths) |depth| {
        const k: u32 = 1 + depth;
        var first_buf: [9]u32 = undefined;
        var long_buf: [28]u32 = undefined;
        const first = promptOf(&first_buf, k, 1);
        const long = promptOf(&long_buf, 3 * k + 1, 3);
        const first_plain = try plainOf(&f, first);
        defer a.free(first_plain);
        const long_plain = try plainOf(&f, long);
        defer a.free(long_plain);
        const first_want = try std.mem.concat(a, u32, &.{ first, first_plain });
        defer a.free(first_want);
        const long_want = try std.mem.concat(a, u32, &.{ long, long_plain });
        defer a.free(long_want);
        const cuts = [_]u32{ k, 2 * k, 3 * k };
        // a short prompt whose length turns with the depth: the seven depths give lengths 2 and 4-9
        var short_buf: [9]u32 = undefined;
        const short = promptOf(&short_buf, 2 + (depth + 3) % 8, 7 + depth);
        const short_plain = try plainOf(&f, short);
        defer a.free(short_plain);
        const short_want = try std.mem.concat(a, u32, &.{ short, short_plain });
        defer a.free(short_want);
        // a lone 1 + K prompt, then the short prompt beside it and a long prompt cut in 1 + K chunks
        const lone = try decode(&f, depth, &.{.{ .prompt = first, .pattern = patterns[2], .want = first_want }});
        defer lt.free(lone);
        try t.expectEqualSlices(u32, first_plain, lone[0]);
        const out = try decode(&f, depth, &.{
            .{ .prompt = first, .pattern = patterns[2], .want = first_want },
            .{ .prompt = short, .after = 1, .pattern = patterns[0], .want = short_want },
            .{ .prompt = long, .chunks = &cuts, .after = 1, .pattern = patterns[3], .want = long_want },
        });
        defer lt.free(out);
        try t.expectEqualSlices(u32, first_plain, out[0]);
        try t.expectEqualSlices(u32, short_plain, out[1]);
        try t.expectEqualSlices(u32, long_plain, out[2]);
    }
}
