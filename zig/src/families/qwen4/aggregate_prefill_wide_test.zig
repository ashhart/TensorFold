//! Host regressions for Qwen4 aggregate prefill at 32 and 64 lanes: admission width, solo parity, heap use.
const std = @import("std");
const L = @import("core").lanes;
const agg = @import("aggregate_prefill.zig");
const numeric = @import("numeric_engine_test.zig");
const n = @import("../../../tests/qwen4/numeric_gpu.zig");
const E = @import("engine.zig").Engine(n.G);
const D = @import("numeric_lanes_test.zig").D;
const A = @import("lanes_adapter.zig").Adapter(E, D, L);
const t = std.testing;
const a = t.allocator;

const capacity = 40;

/// An engine over the numeric fixture's weights with `lanes` serving lanes; `gpa` backs the engine and adapter.
fn openWide(f: *numeric.Fixture, gpa: std.mem.Allocator, lanes: usize) !*E {
    const path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{f.tmp.sub_path});
    defer a.free(path);
    var problem: @import("config.zig").Problem = .{};
    return E.open(gpa, t.io, path, f.b, .{ .capacity = capacity, .window = 8, .streams = lanes, .budget = std.math.maxInt(u64) }, &problem, n.Loader{});
}

/// Unequal prompts of 3 to 16 tokens, so passes pack mixed finishing and continuing segments.
fn prompts(comptime lanes: usize, vocab: usize, ids: *[lanes][16]u32) [lanes][]const u32 {
    var out: [lanes][]const u32 = undefined;
    for (ids, 0..) |*row, i| {
        for (row, 0..) |*id, k| id.* = @intCast((i * 11 + k * 7 + 3) % vocab);
        out[i] = row[0 .. 3 + (i * 5) % 14];
    }
    return out;
}

fn Out(comptime lanes: usize) type {
    return struct { hashes: [lanes][32]u8, firsts: [lanes]u32 };
}

fn digest(adapter: *A, s: *L.Stream) ![32]u8 {
    const lane = try adapter.find(s);
    const state = &lane.slot.?.state;
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update(state.buffer);
    h.update(lane.slot.?.last);
    h.update(std.mem.sliceAsBytes(state.history()));
    try t.expectEqual(s.prompt_len, state.pos);
    try t.expect(lane.slot.?.has_logits);
    return h.finalResult();
}

/// Every lane's prompt, in one aggregate call or one at a time; `tight` forces 16-row passes that wrap the cursor.
fn wideRun(comptime lanes: usize, together: bool, tight: bool) !Out(lanes) {
    var f = try numeric.Fixture.open();
    defer f.deinit();
    const e = try openWide(&f, a, lanes);
    defer e.close() catch unreachable;
    if (tight) e.plan.rows = 16;
    var drawer: D = .{};
    var adapter = try A.init(a, e, &drawer);
    defer adapter.deinitDrained();
    adapter.aggregate_prefill = true;
    var ids: [lanes][16]u32 = undefined;
    const ps = prompts(lanes, e.c.vocab, &ids);
    var streams: [lanes]L.Stream = undefined;
    var list: [lanes]*L.Stream = undefined;
    var made: usize = 0;
    defer for (streams[0..made]) |*s| s.deinit(a);
    for (&streams, &list, ps) |*s, *p, prompt| {
        s.* = try L.Stream.init(a, .{ .id = "wide", .prompt = prompt, .max_new = 4 });
        made += 1;
        p.* = s;
    }
    const b = adapter.backend();
    defer for (list) |s| b.release(s);
    if (together) {
        const many = b.vtable.prefill_many orelse return error.MissingAggregatePrefill;
        try t.expect(try many(b.ptr, &list));
    } else for (list) |s| try b.prefill(s);
    var out: Out(lanes) = undefined;
    for (list, 0..) |s, i| {
        out.hashes[i] = try digest(&adapter, s);
        out.firsts[i] = try b.read(try b.first(s, s.prompt_len));
    }
    return out;
}

fn expectParity(comptime lanes: usize) !void {
    const solo = try wideRun(lanes, false, false);
    const packed_out = try wideRun(lanes, true, false);
    const tight = try wideRun(lanes, true, true);
    try t.expectEqual(solo.hashes, packed_out.hashes);
    try t.expectEqual(solo.firsts, packed_out.firsts);
    try t.expectEqual(solo.hashes, tight.hashes);
    try t.expectEqual(solo.firsts, tight.firsts);
}

test "Qwen4 aggregate prefill: 32 and 64 lanes advertise their whole width; 65 lanes stop at 64" {
    var f = try numeric.Fixture.open();
    defer f.deinit();
    for ([_]usize{ 32, 64, 65 }) |lanes| {
        const e = try openWide(&f, a, lanes);
        defer e.close() catch unreachable;
        var drawer: D = .{};
        var adapter = try A.init(a, e, &drawer);
        defer adapter.deinitDrained();
        adapter.aggregate_prefill = true;
        const want: u32 = @intCast(@min(lanes, agg.max_streams));
        try t.expectEqual(want, adapter.backend().vtable.many_streams);
        try t.expectEqual(want, agg.manyStreams(&adapter));
    }
    try t.expectEqual(@as(usize, 64), agg.max_streams);
    try t.expect(agg.max_streams <= agg.drain_segment_cap);
}

test "Qwen4 aggregate prefill: 32 unequal prompts in one call match solo state, logits and first tokens" {
    try expectParity(32);
}

test "Qwen4 aggregate prefill: 64 unequal prompts in one call match solo state, logits and first tokens" {
    try expectParity(64);
}

test "Qwen4 aggregate prefill: 65 prompts are declined whole and leave every lane free" {
    var f = try numeric.Fixture.open();
    defer f.deinit();
    const e = try openWide(&f, a, 65);
    defer e.close() catch unreachable;
    var drawer: D = .{};
    var adapter = try A.init(a, e, &drawer);
    defer adapter.deinitDrained();
    adapter.aggregate_prefill = true;
    var ids: [65][16]u32 = undefined;
    const ps = prompts(65, e.c.vocab, &ids);
    var streams: [65]L.Stream = undefined;
    var list: [65]*L.Stream = undefined;
    var made: usize = 0;
    defer for (streams[0..made]) |*s| s.deinit(a);
    for (&streams, &list, ps) |*s, *p, prompt| {
        s.* = try L.Stream.init(a, .{ .id = "over", .prompt = prompt, .max_new = 4 });
        made += 1;
        p.* = s;
    }
    const b = adapter.backend();
    const many = b.vtable.prefill_many orelse return error.MissingAggregatePrefill;
    try t.expect(!try many(b.ptr, &list));
    for (adapter.lanes) |lane| try t.expect(lane.stream == null);
    for (list) |s| try t.expectEqual(@as(u32, 0), s.fill_at.load(.acquire));
    try t.expect(try many(b.ptr, list[0..64]));
    for (list[0..64]) |s| b.release(s);
}

test "Qwen4 aggregate prefill: a warm 64-lane call takes no heap allocation through the lanes adapter" {
    var f = try numeric.Fixture.open();
    defer f.deinit();
    const e = try openWide(&f, a, 64);
    defer e.close() catch unreachable;
    var counting = t.FailingAllocator.init(a, .{});
    var drawer: D = .{};
    var adapter = try A.init(counting.allocator(), e, &drawer);
    defer adapter.deinitDrained();
    adapter.aggregate_prefill = true;
    var ids: [64][16]u32 = undefined;
    const ps = prompts(64, e.c.vocab, &ids);
    var streams: [2][64]L.Stream = undefined;
    var list: [2][64]*L.Stream = undefined;
    var made: [2]usize = .{ 0, 0 };
    defer for (&streams, made) |*row, m| for (row[0..m]) |*s| s.deinit(a);
    for (&streams, &list, &made) |*row, *ptrs, *m| for (row, ptrs, ps) |*s, *p, prompt| {
        s.* = try L.Stream.init(a, .{ .id = "warm", .prompt = prompt, .max_new = 4 });
        m.* += 1;
        p.* = s;
    };
    const b = adapter.backend();
    const many = b.vtable.prefill_many orelse return error.MissingAggregatePrefill;
    try t.expect(try many(b.ptr, &list[0]));
    for (list[0]) |s| b.release(s);
    counting.fail_index = counting.alloc_index; // the warm call's first adapter allocation fails the call
    try t.expect(try many(b.ptr, &list[1]));
    try t.expectEqual(counting.alloc_index, counting.fail_index);
    for (list[1]) |s| b.release(s);
}
