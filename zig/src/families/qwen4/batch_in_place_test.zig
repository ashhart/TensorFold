//! Batched one-row CUDA rounds ping-pong frames in place and leave the copying owner's exact bytes and history.
const std = @import("std");
const st = @import("state_test.zig");
const cfg = @import("config.zig");
const T = std.testing;
const State = @import("state.zig").State(st.Backend);
const Layout = @import("state_layout.zig").Layout;
const Range = @import("state_layout.zig").Range;
const Batch = @import("batch_state.zig").Batch(State);
const Round = struct { tokens: []const u32, keep: ?usize, last: bool = false, mode: Batch.CommitMode = .arbitrary_prefix };
fn step(s: *State, in_place: bool, r: Round) !void {
    var batch: Batch = .{ .items = &.{.{ .state = s, .tokens = r.tokens, .commit_mode = r.mode }}, .last_only = r.last, .in_place = in_place };
    try batch.begin();
    const cur = try s.current(.{ .bytes = s.layout.state_bytes });
    var value: u8 = cur.buffer[cur.offset];
    for (0..r.tokens.len) |i| {
        value = value *% 3 +% @as(u8, @truncate(r.tokens[i]));
        if (r.last and i + 1 < r.tokens.len) continue;
        const view = try s.row(if (r.last) 0 else i, .{ .bytes = s.layout.state_bytes });
        @memset(view.buffer[view.offset..][0..view.len], value);
    }
    try batch.captured(0);
    for (1..s.layers()) |layer| try s.captured(layer);
    try batch.advanced(r.tokens);
}
fn stepDirectVerify(s: *State, r: Round) !void {
    try s.beginVerifyMode(r.tokens.len, r.mode);
    const cur = try s.current(.{ .bytes = s.layout.state_bytes });
    var value: u8 = cur.buffer[cur.offset];
    for (0..r.tokens.len) |i| {
        value = value *% 3 +% @as(u8, @truncate(r.tokens[i]));
        if (r.last and i + 1 < r.tokens.len) continue;
        const view = try s.row(if (r.last) 0 else i, .{ .bytes = s.layout.state_bytes });
        @memset(view.buffer[view.offset..][0..view.len], value);
    }
    for (0..s.layers()) |layer| try s.captured(layer);
    try s.advanced(r.tokens);
}
fn bytes(s: *const State) ![]const u8 {
    const v = try s.current(.{ .bytes = s.layout.state_bytes });
    return v.buffer[v.offset..][0..v.len];
}
test "Qwen4 frames: batched one-row lanes copy no frame and keep, reject and abort the copying owner's bytes" {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(T.allocator, @embedFile("fixtures/tiny-dense.json"), &p);
    defer c.deinit();
    var b: st.Backend = .{};
    var fast = try State.open(T.allocator, &b, &c, 64, 4, std.math.maxInt(u64));
    defer fast.close() catch unreachable;
    var slow = try State.open(T.allocator, &b, &c, 64, 4, std.math.maxInt(u64));
    defer slow.close() catch unreachable;
    try fast.reset();
    try slow.reset();
    const plan = [_]Round{
        .{ .tokens = &.{5}, .keep = 1 },    .{ .tokens = &.{6}, .keep = 0 },                          .{ .tokens = &.{7}, .keep = 1 },
        .{ .tokens = &.{8}, .keep = null }, .{ .tokens = &.{12}, .keep = 1 },                         .{ .tokens = &.{ 9, 10, 11 }, .keep = 2 },
        .{ .tokens = &.{13}, .keep = 1 },   .{ .tokens = &.{ 14, 15 }, .keep = null },                .{ .tokens = &.{16}, .keep = 1, .last = true },
        .{ .tokens = &.{17}, .keep = 1 },   .{ .tokens = &.{ 18, 19, 20 }, .keep = 3, .last = true }, .{ .tokens = &.{21}, .keep = 1 },
    };
    var flips: usize = 0;
    for (plan) |r| {
        const before = b.copies;
        try step(&fast, true, r);
        if (r.keep) |k| try fast.keep(k) else try fast.abort();
        if (r.tokens.len == 1) try T.expectEqual(before, b.copies);
        if (r.tokens.len == 1 and r.keep == 1) flips += 1;
        try step(&slow, false, r);
        if (r.keep) |k| try slow.keep(k) else try slow.abort();
        try T.expectEqual(@as(u1, 0), slow.parityBit());
        try T.expectEqual(slow.pos, fast.pos);
        try T.expectEqualSlices(u32, slow.history(), fast.history());
        try T.expectEqualSlices(u8, try bytes(&slow), try bytes(&fast));
        try T.expect((try bytes(&fast))[0] != 0);
    }
    try T.expect(flips >= 6);
    try T.expectEqual(@as(u1, 1), fast.parityBit());
}

test "Qwen4 frames: multi-row beginVerify skips backup copy across keep(0/1/k), abort, and parity normalization" {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(T.allocator, @embedFile("fixtures/tiny-dense.json"), &p);
    defer c.deinit();
    var fast_b: st.Backend = .{};
    var slow_b: st.Backend = .{};
    var fast = try State.open(T.allocator, &fast_b, &c, 64, 8, std.math.maxInt(u64));
    defer fast.close() catch unreachable;
    var slow = try State.open(T.allocator, &slow_b, &c, 64, 8, std.math.maxInt(u64));
    defer slow.close() catch unreachable;
    try fast.reset();
    try slow.reset();

    // From parity=0: keep(0), abort(), keep(1) do 0 copies; keep(k>1) does 1 copy (vs 2 for copying owner).
    const cases = [_]struct { r: Round, want_copies: usize, want_parity: u1 }{
        .{ .r = .{ .tokens = &.{ 1, 2, 3 }, .keep = 0 }, .want_copies = 0, .want_parity = 0 },
        .{ .r = .{ .tokens = &.{ 4, 5, 6 }, .keep = null }, .want_copies = 0, .want_parity = 0 },
        .{ .r = .{ .tokens = &.{ 7, 8, 9, 10 }, .keep = 3 }, .want_copies = 1, .want_parity = 0 },
        .{ .r = .{ .tokens = &.{ 11, 12, 13 }, .keep = 1 }, .want_copies = 0, .want_parity = 1 },
        // From parity=1: beginVerify normalizes bank 2 -> bank 0 (1 copy); keep(1) flips parity=1 (0 copies).
        .{ .r = .{ .tokens = &.{ 14, 15 }, .keep = 1 }, .want_copies = 1, .want_parity = 1 },
        // From parity=1: beginVerify normalizes (1 copy); abort() does 0 copies and leaves parity=0.
        .{ .r = .{ .tokens = &.{ 16, 17, 18 }, .keep = null }, .want_copies = 1, .want_parity = 0 },
        // Single-row delegation via beginVerify(1) does 0 copies and flips parity.
        .{ .r = .{ .tokens = &.{19}, .keep = 1 }, .want_copies = 0, .want_parity = 1 },
    };
    for (cases) |tc| {
        const before_fast = fast_b.copies;
        const before_slow = slow_b.copies;
        try step(&fast, true, tc.r);
        if (tc.r.keep) |k| try fast.keep(k) else try fast.abort();
        try T.expectEqual(tc.want_copies, fast_b.copies - before_fast);
        try T.expectEqual(tc.want_parity, fast.parityBit());

        try step(&slow, false, tc.r);
        if (tc.r.keep) |k| try slow.keep(k) else try slow.abort();
        try T.expect(slow_b.copies - before_slow >= tc.want_copies);
        try T.expectEqual(slow.pos, fast.pos);
        try T.expectEqualSlices(u32, slow.history(), fast.history());
        try T.expectEqualSlices(u8, try bytes(&slow), try bytes(&fast));
    }
    // Verify copy failure during keep(count > 1) poisons state cleanly.
    try step(&fast, true, .{ .tokens = &.{ 20, 21, 22 }, .keep = 2 });
    fast_b.fail_copy = true;
    try T.expectError(error.PlantedCopy, fast.keep(2));
    try T.expectEqual(@as(usize, 6), fast.base_pos);
    try T.expectEqual(@as(usize, 9), fast.pos);
    try T.expectError(error.Qwen4StatePhase, fast.canBegin(1));
}

test "Qwen4 frames: default-off in-place full-or-zero keeps the single-copy commit path" {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(T.allocator, @embedFile("fixtures/tiny-dense.json"), &p);
    defer c.deinit();
    var fast_b: st.Backend = .{};
    var baseline_b: st.Backend = .{};
    var fast = try State.open(T.allocator, &fast_b, &c, 64, 8, std.math.maxInt(u64));
    defer fast.close() catch unreachable;
    var baseline = try State.open(T.allocator, &baseline_b, &c, 64, 8, std.math.maxInt(u64));
    defer baseline.close() catch unreachable;
    try fast.reset();
    try baseline.reset();
    try T.expect(!fast.hasFrameRotation());

    const cases = [_]struct { round: Round, want_copies: usize }{
        .{ .round = .{ .tokens = &.{ 6, 7, 8 }, .keep = 3, .mode = .full_or_zero }, .want_copies = 1 },
        .{ .round = .{ .tokens = &.{ 9, 10, 11 }, .keep = 0, .mode = .full_or_zero }, .want_copies = 0 },
    };
    for (cases) |tc| {
        const before_fast = fast_b.copies;
        const before_baseline = baseline_b.copies;
        try step(&fast, true, tc.round);
        try stepDirectVerify(&baseline, tc.round);
        try T.expectError(error.Qwen4StatePhase, fast.canKeep(1));
        try T.expectError(error.Qwen4StatePhase, baseline.canKeep(1));
        if (tc.round.keep) |count| try fast.keep(count) else try fast.abort();
        if (tc.round.keep) |count| try baseline.keep(count) else try baseline.abort();
        try T.expectEqual(tc.want_copies, fast_b.copies - before_fast);
        try T.expectEqual(fast_b.copies - before_fast, baseline_b.copies - before_baseline);
        try T.expectEqual(baseline.pos, fast.pos);
        try T.expectEqualSlices(u32, baseline.history(), fast.history());
        try T.expectEqualSlices(u8, try bytes(&baseline), try bytes(&fast));
    }
}

const RotatedRound = struct { tokens: []const u32, keep: ?usize };

fn recurrentView(s: *State, range: Range) !State.View {
    return if (s.hasFrameRotation()) s.recurrentCurrent(range) else s.current(range);
}

fn viewBytes(view: anytype) []const u8 {
    return view.buffer[view.offset..][0..view.len];
}

fn mutableViewBytes(view: anytype) []u8 {
    return view.buffer[view.offset..][0..view.len];
}

fn nextByte(value: u8, token: u32) u8 {
    return value *% 3 +% @as(u8, @truncate(token));
}

fn savePartialProjections(s: *State, rows: usize) !void {
    const per_row = try Layout.gdnProjectionRowBytes(s.c);
    for (s.layout.layers[0..s.layout.count], 0..) |layer, i| {
        if (layer.recurrent.bytes == 0) continue;
        const len = try std.math.mul(usize, per_row, rows);
        const projection = try T.allocator.alignedAlloc(u8, .@"16", len);
        defer T.allocator.free(projection);
        @memset(projection, @intCast(0x70 + i));
        try s.saveGdnProjection(i, rows, .{ .buffer = projection, .offset = 0, .len = len });
    }
}

fn stageRecurrent(s: *State, tokens: []const u32, rows: usize) !void {
    for (s.layout.layers[0..s.layout.count]) |layer| {
        if (layer.recurrent.bytes == 0) continue;
        const current = try recurrentView(s, layer.recurrent);
        var value = viewBytes(current)[0];
        for (tokens[0..rows]) |token| value = nextByte(value, token);
        const candidate = try s.recurrentSpare(layer.recurrent);
        @memset(mutableViewBytes(candidate), value);
    }
}

fn stepWithRotation(s: *State, round: RotatedRound) !void {
    const items = [_]Batch.Segment{.{ .state = s, .tokens = round.tokens }};
    var batch: Batch = .{ .items = &items, .in_place = true };
    try batch.begin();

    const current = try s.current(.{ .bytes = s.layout.state_bytes });
    var value: u8 = if (current.len == 0) 0 else viewBytes(current)[0];
    for (round.tokens, 0..) |token, row_index| {
        value = nextByte(value, token);
        const row = try s.row(row_index, .{ .bytes = s.layout.state_bytes });
        @memset(mutableViewBytes(row), value);
    }

    for (s.layout.layers[0..s.layout.count], 0..) |layer, layer_index| {
        if (layer.recurrent.bytes == 0) continue;
        const current_recurrent = try recurrentView(s, layer.recurrent);
        var recurrent_value = viewBytes(current_recurrent)[0];
        for (round.tokens, 0..) |token, row_index| {
            recurrent_value = nextByte(recurrent_value, token);
            const row = if (s.hasFrameRotation())
                try s.recurrentSpare(layer.recurrent)
            else
                try s.row(row_index, layer.recurrent);
            @memset(mutableViewBytes(row), recurrent_value);
        }
        _ = layer_index;
    }

    if (round.keep) |accepted| {
        if (s.hasFrameRotation() and accepted > 0 and accepted < round.tokens.len)
            try savePartialProjections(s, round.tokens.len);
    }
    for (0..s.layers()) |layer| try batch.captured(layer);
    try batch.advanced(round.tokens);

    if (round.keep) |accepted| {
        if (s.hasFrameRotation() and accepted > 0) {
            try stageRecurrent(s, round.tokens, accepted);
            try s.prepareRecurrentCommit(accepted);
        }
        try s.keep(accepted);
    } else {
        try s.abort();
    }
}

fn expectRangeEqual(left: *State, right: *State, left_range: Range, right_range: Range, recurrent: bool) !void {
    const left_view = if (recurrent) try recurrentView(left, left_range) else try left.current(left_range);
    const right_view = if (recurrent) try recurrentView(right, right_range) else try right.current(right_range);
    try T.expectEqualSlices(u8, viewBytes(left_view), viewBytes(right_view));
}

fn expectRotatedStateEqual(rotated: *State, resident: *State) !void {
    try T.expectEqual(rotated.pos, resident.pos);
    try T.expectEqualSlices(u32, resident.history(), rotated.history());
    try T.expectEqual(rotated.layout.count, resident.layout.count);
    for (rotated.layout.layers[0..rotated.layout.count], 0..) |rotated_layer, i| {
        const resident_layer = resident.layout.layers[i];
        try expectRangeEqual(rotated, resident, rotated_layer.conv, resident_layer.conv, false);
        try expectRangeEqual(rotated, resident, rotated_layer.recurrent, resident_layer.recurrent, true);
        try expectRangeEqual(rotated, resident, rotated_layer.ple, resident_layer.ple, false);
        for ([4]Range{ rotated_layer.key, rotated_layer.value, rotated_layer.index, rotated_layer.pooled }, [4]Range{ resident_layer.key, resident_layer.value, resident_layer.index, resident_layer.pooled }) |a_range, b_range| {
            const a = try rotated.kv(a_range);
            const b = try resident.kv(b_range);
            try T.expectEqualSlices(u8, viewBytes(a), viewBytes(b));
        }
    }
    const rotated_kv = try rotated.kv(.{ .bytes = rotated.layout.kv_bytes });
    const resident_kv = try resident.kv(.{ .bytes = resident.layout.kv_bytes });
    try T.expectEqualSlices(u8, viewBytes(rotated_kv), viewBytes(resident_kv));
}

test "Qwen4 frames: rotated splits preserve mixed in-place one-row and wider-window commits" {
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(T.allocator, @embedFile("fixtures/tiny-dense.json"), &problem);
    defer c.deinit();

    var rotated_backend: st.Backend = .{};
    const rotated_layout = try Layout.ofModeWindow(&c, 64, true, 4);
    var rotated = try State.openWithRotation(T.allocator, &rotated_backend, &c, rotated_layout, 4, 4, std.math.maxInt(u64), true);
    defer rotated.close() catch unreachable;

    var resident_backend: st.Backend = .{};
    const resident_layout = try Layout.of(&c, 64);
    var resident = try State.openWithLayout(T.allocator, &resident_backend, &c, resident_layout, 4, std.math.maxInt(u64), true);
    defer resident.close() catch unreachable;

    try rotated.reset();
    try resident.reset();
    const rounds = [_]RotatedRound{
        .{ .tokens = &.{15}, .keep = 0 },
        .{ .tokens = &.{16}, .keep = 1 },
        .{ .tokens = &.{17}, .keep = null },
        .{ .tokens = &.{ 18, 19, 20 }, .keep = 1 },
        .{ .tokens = &.{21}, .keep = 1 },
        .{ .tokens = &.{ 22, 23, 24, 25 }, .keep = 4 },
        .{ .tokens = &.{ 26, 27 }, .keep = 0 },
        .{ .tokens = &.{ 28, 29, 30 }, .keep = null },
        .{ .tokens = &.{31}, .keep = 1 },
    };
    for (rounds) |round| {
        try stepWithRotation(&rotated, round);
        try stepWithRotation(&resident, round);
        try expectRotatedStateEqual(&rotated, &resident);
    }
}
