//! Nonzero checkpoints exercise the real native engine and state owners with CPU numeric instruments, never a GPU.
const std = @import("std");
const n = @import("../../../tests/qwen4/numeric_gpu.zig");
const m = @import("../../../tests/qwen4/math.zig");
const cfg = @import("config.zig");
const E = @import("engine.zig").Engine(n.G);
const t = std.testing;
const a = t.allocator;
const Oracle = struct { schema: u32, oracle: []const u8, tokens: []const u32, logits: [][]f64, picks: []const u32, trace: std.json.Value };
const Capture = struct {
    out: []u16,
    pub fn encode(c: Capture, _: *n.G, logits: n.Tensor, _: []const E.Segment) !void {
        try t.expectEqual(c.out.len, n.bits(logits).len);
        @memcpy(c.out, n.bits(logits));
    }
};
pub const Fixture = struct {
    arena: std.heap.ArenaAllocator,
    tmp: std.testing.TmpDir,
    b: *n.B,
    e: *E,
    closed: bool = false,
    doc: std.json.Parsed(Oracle),
    pub fn open() !Fixture {
        return openModeAndRotation(.auto, .environment);
    }
    pub fn openMode(mode: @import("input_embedding.zig").Residency) !Fixture {
        return openModeAndRotation(mode, .environment);
    }
    pub fn openFrameRotation() !Fixture {
        return openModeAndRotation(.auto, .enabled);
    }
    fn openModeAndRotation(mode: @import("input_embedding.zig").Residency, rotation: @import("frame_rotation.zig").Policy) !Fixture {
        var arena: std.heap.ArenaAllocator = .init(a);
        errdefer arena.deinit();
        const mem = arena.allocator();
        const text = @embedFile("fixtures/native-dense.json");
        var p: cfg.Problem = .{};
        var c = try cfg.parse(a, text, &p);
        defer c.deinit();
        var tmp = std.testing.tmpDir(.{});
        errdefer tmp.cleanup();
        try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = text });
        try @import("reader_fixture.zig").writeNonzero(tmp, mem, &c);
        const path = try std.fmt.allocPrint(mem, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        const b = try mem.create(n.B);
        b.* = .{};
        const e = try E.open(a, std.testing.io, path, b, .{ .capacity = 32, .window = 16, .streams = 2, .budget = std.math.maxInt(u64), .embedding_residency = mode, .frame_rotation = rotation }, &p, n.Loader{});
        errdefer e.close() catch unreachable;
        const doc = try std.json.parseFromSlice(Oracle, mem, @import("device_fixture.zig").cuda_reference, .{});
        return .{ .arena = arena, .tmp = tmp, .b = b, .e = e, .doc = doc };
    }
    pub fn deinit(f: *Fixture) void {
        if (!f.closed) f.e.close() catch unreachable;
        t.expectEqual(@as(usize, 0), f.b.held) catch unreachable;
        f.tmp.cleanup();
        f.arena.deinit();
    }
    fn run(f: *Fixture, slot: *E.Slot, tokens: []const u32) ![]u16 {
        const out = try f.arena.allocator().alloc(u16, tokens.len * f.e.c.vocab);
        var p: cfg.Problem = .{};
        try f.e.forward(&.{.{ .state = &slot.state, .tokens = tokens }}, Capture{ .out = out }, &p);
        return out;
    }
};
test "Qwen4 native numeric: loaded nonzero weights and actual packed graph match independent f64 nodes" {
    var f = try Fixture.open();
    defer f.deinit();
    const slot = try f.e.lease();
    const out = try f.run(slot, f.doc.value.tokens);
    var different: usize = 0;
    for (f.doc.value.logits, 0..) |row, r| for (row, 0..) |expected, d| {
        if (m.bf(@floatCast(expected)) != out[r * f.e.c.vocab + d]) different += 1;
    };
    if (different != 0) std.debug.print("QWEN4_NATIVE_F64 different={d}/{d}\n", .{ different, out.len });
    try t.expectEqual(@as(usize, 0), different);
    try t.expect(f.e.scratch.peak <= f.e.plan.scratch);
    try t.expect(f.b.held <= f.e.plan.device);
}

test "Qwen4 native serving engine: CUDA rotation environment reaches the layout with default off" {
    const sys = @import("sys");
    const rotation_name = "TF_QWEN4_GDN_FRAME_ROTATION";
    const pages_name = "TF_QWEN4_KV_PAGES";
    const metrics_name = "TF_QWEN4_GDN_FRAME_ROTATION_METRICS";
    const old_metrics: ?[:0]u8 = if (std.c.getenv(metrics_name)) |v| try a.dupeSentinel(u8, std.mem.span(v), 0) else null;
    const old_rotation: ?[:0]u8 = if (std.c.getenv(rotation_name)) |v| try a.dupeSentinel(u8, std.mem.span(v), 0) else null;
    const old_pages: ?[:0]u8 = if (std.c.getenv(pages_name)) |v| try a.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer {
        if (old_metrics) |v| {
            _ = sys.env.setenv(metrics_name, v.ptr, 1);
            a.free(v);
        } else _ = sys.env.unsetenv(metrics_name);
        if (old_rotation) |v| {
            _ = sys.env.setenv(rotation_name, v.ptr, 1);
            a.free(v);
        } else _ = sys.env.unsetenv(rotation_name);
        if (old_pages) |v| {
            _ = sys.env.setenv(pages_name, v.ptr, 1);
            a.free(v);
        } else _ = sys.env.unsetenv(pages_name);
    }
    _ = sys.env.unsetenv(rotation_name);
    _ = sys.env.unsetenv(pages_name);
    _ = sys.env.unsetenv(metrics_name);
    {
        var baseline = try Fixture.open();
        defer baseline.deinit();
        try t.expect(!baseline.e.slots[0].state.hasFrameRotation());
        try t.expect(!baseline.e.slots[0].state.metricsEnabled());
    }
    _ = sys.env.setenv(metrics_name, "1", 1);
    {
        var resident = try Fixture.open();
        defer resident.deinit();
        try t.expect(!resident.e.slots[0].state.hasFrameRotation());
        try t.expect(resident.e.slots[0].state.metricsEnabled());
    }

    _ = sys.env.setenv(rotation_name, "1", 1);
    _ = sys.env.setenv(pages_name, "0", 1);
    var enabled = try Fixture.open();
    defer enabled.deinit();
    try t.expect(enabled.e.slots[0].state.hasFrameRotation());
    try t.expect(enabled.e.slots[0].state.metricsEnabled());
}

test "Qwen4 split replay failure: engine fails closed before publishing a partial candidate" {
    var f = try Fixture.openFrameRotation();
    defer f.deinit();
    const slot = try f.e.lease();
    try t.expect(slot.state.hasFrameRotation());
    const tokens = f.doc.value.tokens;
    _ = try f.run(slot, tokens);
    const owner_before = slot.state.frameRotation().?.recurrent_current_slot;
    f.e.gpu.fail_replay = true;
    try t.expectError(error.PlantedReplay, f.e.keep(slot, tokens.len / 2));
    try t.expect(!f.e.healthy());
    try t.expectEqual(owner_before, slot.state.frameRotation().?.recurrent_current_slot);
    try t.expectError(error.Qwen4EngineFailed, f.e.keep(slot, 0));
}

test "Qwen4 split commit failure: failed non-recurrent copy keeps the old owner and fails the engine closed" {
    var f = try Fixture.openFrameRotation();
    defer f.deinit();
    const slot = try f.e.lease();
    try t.expect(slot.state.hasFrameRotation());
    const tokens = f.doc.value.tokens;
    _ = try f.run(slot, tokens);
    const owner_before = slot.state.frameRotation().?.recurrent_current_slot;
    f.e.gpu.fail_commit = true;
    try t.expectError(error.PlantedCopy, f.e.keep(slot, tokens.len / 2));
    try t.expect(!f.e.healthy());
    try t.expectEqual(owner_before, slot.state.frameRotation().?.recurrent_current_slot);
    try t.expectError(error.Qwen4EngineFailed, f.e.keep(slot, 0));
}

test "Qwen4 split async drain failure: retain engine and rollback allocations until a successful drain" {
    var f = try Fixture.openFrameRotation();
    defer f.deinit();
    const slot = try f.e.lease();
    _ = try f.run(slot, f.doc.value.tokens[0..4]);
    try f.e.keep(slot, 2);
    const retained_bytes = f.b.held;
    try t.expect(retained_bytes > 0);
    f.b.fail_drain = true;
    try t.expectError(error.PlantedDrain, f.e.close());
    try t.expectEqual(retained_bytes, f.b.held);
    f.b.fail_drain = false;
    try f.e.close();
    f.closed = true;
    try t.expectEqual(@as(usize, 0), f.b.held);
}

test "Qwen4 input residency: default lookup and explicit mapped-host/device rows retain every stored word and logit" {
    var baseline: ?[]u16 = null;
    defer if (baseline) |bytes| a.free(bytes);
    for ([_]@import("input_embedding.zig").Residency{ .auto, .device, .host }) |mode| {
        var f = try Fixture.openMode(mode);
        defer f.deinit();
        const slot = try f.e.lease();
        const out = try f.run(slot, f.doc.value.tokens);
        if (baseline) |want| try t.expectEqualSlices(u16, want, out) else baseline = try a.dupe(u16, out);
        const table = try @import("input_embedding.zig").weight(&f.e.reader);
        const bytes = f.e.plan.embedding;
        try t.expectEqual(table.bytes.len, bytes.stored);
        try t.expectEqual(table.bytes.len, bytes.host_ram);
        try t.expectEqual(mode == .auto, f.e.weights.input.buffer == null);
        try t.expectEqual(@as(usize, if (mode == .host) 1 else 0), f.b.maps);
        try t.expectEqual(@as(u64, if (mode == .host) table.bytes.len else 0), bytes.pinned);
        try t.expectEqual(@as(u64, if (mode == .device) table.bytes.len else 0), bytes.device);
        if (f.e.weights.input.buffer) |buffer| try t.expectEqualSlices(u8, table.bytes, buffer);
        // A failed completion retains the mapped storage and its checkpoint owner until a successful retry.
        f.b.fail_drain = true;
        try t.expectError(error.PlantedDrain, f.e.close());
        try t.expectEqual(@as(usize, @intCast(bytes.pinned)), f.b.mapped_bytes);
        f.b.fail_drain = false;
    }
}
test "Qwen4 native numeric: every prompt cut, saved state, concurrent stream and partial rejection are exact" {
    var f = try Fixture.open();
    defer f.deinit();
    const e = f.e;
    const left = try e.lease();
    const right = try e.lease();
    const tokens = f.doc.value.tokens;
    const baseline = try f.run(left, tokens);
    try e.keep(left, tokens.len);
    for (1..tokens.len) |cut| {
        try left.state.reset();
        const first = try f.run(left, tokens[0..cut]);
        try e.keep(left, cut);
        var snap = try @import("snapshot.zig").Snapshot(n.B).open(a, &left.state, @splat(17), std.math.maxInt(u64));
        defer snap.close() catch unreachable;
        try snap.capture(&left.state, @splat(17));
        try right.state.reset();
        try snap.restore(&right.state, @splat(17));
        const last = try f.run(right, tokens[cut..]);
        try e.keep(right, tokens.len - cut);
        try t.expectEqualSlices(u16, baseline[0..first.len], first);
        try t.expectEqualSlices(u16, baseline[first.len..], last);
    }
    try left.state.reset();
    try right.state.reset();
    const other_pattern = [_]u32{ 19, 1, 4, 17, 9, 6, 12, 24, 8, 3, 5, 11 };
    const other = try f.arena.allocator().alloc(u32, tokens.len);
    for (other, 0..) |*token, i| token.* = other_pattern[i % other_pattern.len];
    const other_baseline = try f.run(right, other);
    try e.keep(right, other.len);
    try right.state.reset();
    var p: cfg.Problem = .{};
    for (0..tokens.len) |r| {
        const shared = try f.arena.allocator().alloc(u16, 2 * e.c.vocab);
        try e.forward(&.{ .{ .state = &left.state, .tokens = tokens[r..][0..1] }, .{ .state = &right.state, .tokens = other[r..][0..1] } }, Capture{ .out = shared }, &p);
        try t.expectEqualSlices(u16, baseline[r * e.c.vocab ..][0..e.c.vocab], shared[0..e.c.vocab]);
        try t.expectEqualSlices(u16, other_baseline[r * e.c.vocab ..][0..e.c.vocab], shared[e.c.vocab..]);
        try e.keep(left, 1);
        try e.keep(right, 1);
    }
    for (0..tokens.len) |accepted| {
        try left.state.reset();
        _ = try f.run(left, tokens);
        try e.keep(left, accepted);
        const retry = try f.run(left, tokens[accepted..]);
        try t.expectEqualSlices(u16, baseline[accepted * e.c.vocab ..], retry);
        try e.keep(left, tokens.len - accepted);
    }
    try left.state.reset();
    _ = try f.run(left, tokens[0..7]);
    try left.state.abort();
    const retry = try f.run(left, tokens);
    try t.expectEqualSlices(u16, baseline, retry);
}

test "Qwen4 native numeric: PLE stages one complete window per independent stream" {
    var f = try Fixture.open();
    defer f.deinit();
    const left = try f.e.lease();
    const right = try f.e.lease();
    var tokens: [16]u32 = undefined;
    for (&tokens, 0..) |*token, i| token.* = f.doc.value.tokens[i % f.doc.value.tokens.len];
    for ([_]usize{ 1, 2, 8, 12, 16 }) |count| {
        try left.state.reset();
        f.b.writes = 0;
        _ = try f.run(left, tokens[0..count]);
        // One write for every stream's embedding rows, one for each PLE layer's window.
        try t.expectEqual(1 + f.e.c.ple_count, f.b.writes);
        try f.e.keep(left, count);
    }
    try left.state.reset();
    const first = try f.run(left, tokens[0..3]);
    try f.e.keep(left, 3);
    const second = try f.run(right, tokens[3..8]);
    try f.e.keep(right, 5);
    try left.state.reset();
    try right.state.reset();
    const together = try f.arena.allocator().alloc(u16, 8 * f.e.c.vocab);
    var problem: cfg.Problem = .{};
    f.b.writes = 0;
    try f.e.forward(&.{
        .{ .state = &left.state, .tokens = tokens[0..3] },
        .{ .state = &right.state, .tokens = tokens[3..8] },
    }, Capture{ .out = together }, &problem);
    try t.expectEqual(1 + 2 * f.e.c.ple_count, f.b.writes);
    try t.expectEqualSlices(u16, first, together[0..first.len]);
    try t.expectEqualSlices(u16, second, together[first.len..]);
}

test "Qwen4 requested head rows: last and interior windows equal all-row logits word for word" {
    var f = try Fixture.open();
    defer f.deinit();
    const slot = try f.e.lease();
    const tokens = f.doc.value.tokens;
    const baseline = try f.run(slot, tokens);
    const vocab = f.e.c.vocab;
    var p: cfg.Problem = .{};
    for ([_]@import("arena.zig").HeadRows{ .last, .{ .window = .{ .start = 2, .count = 3 } }, .all }) |selection| {
        try slot.state.reset();
        const rows = try selection.range(tokens.len);
        const out = try f.arena.allocator().alloc(u16, rows.count * vocab);
        try f.e.forwardRows(&.{.{ .state = &slot.state, .tokens = tokens }}, selection, Capture{ .out = out }, &p);
        try t.expectEqualSlices(u16, baseline[rows.start * vocab ..][0..out.len], out);
        try t.expectEqual(rows.start + rows.count == tokens.len, slot.has_logits);
        if (slot.has_logits) try t.expectEqualSlices(u16, baseline[baseline.len - vocab ..], std.mem.bytesAsSlice(u16, slot.last));
    }
    try slot.state.reset();
    const used = f.e.scratch.used;
    try t.expectError(error.Qwen4HeadRows, f.e.forwardRows(&.{.{ .state = &slot.state, .tokens = tokens }}, .{ .window = .{ .start = tokens.len, .count = 1 } }, E.NoDraw{}, &p));
    try t.expectEqual(used, f.e.scratch.used);
    try t.expect(slot.state.phase != .poisoned);
}
test "Qwen4 frames: native numeric one-row CUDA lanes flip parity in place and equal copied windows word for word" {
    var f = try Fixture.open();
    defer f.deinit();
    const e = f.e;
    const left = try e.lease();
    const right = try e.lease();
    const tokens = f.doc.value.tokens;
    const v = e.c.vocab;
    const baseline = try f.run(left, tokens);
    try e.keep(left, tokens.len);
    try left.state.reset();
    try right.state.reset();
    for (0..3) |r| {
        try t.expectEqualSlices(u16, baseline[r * v ..][0..v], try f.run(left, tokens[r..][0..1]));
        try e.keep(left, 1);
        try t.expectEqual(@as(u1, @intCast((r + 1) % 2)), left.state.parityBit());
    }
    try t.expectEqualSlices(u16, baseline[3 * v ..][0 .. 2 * v], try f.run(left, tokens[3..5]));
    try e.keep(left, 1);
    try t.expectEqual(@as(u1, 0), left.state.parityBit());
    _ = try f.run(left, tokens[4..5]);
    try left.state.abort();
    try t.expectEqual(@as(u1, 0), left.state.parityBit());
    var p: cfg.Problem = .{};
    for (4..tokens.len) |r| {
        const shared = try f.arena.allocator().alloc(u16, 2 * v);
        try e.forward(&.{ .{ .state = &left.state, .tokens = tokens[r..][0..1] }, .{ .state = &right.state, .tokens = tokens[r - 4 ..][0..1] } }, Capture{ .out = shared }, &p);
        try t.expectEqualSlices(u16, baseline[r * v ..][0..v], shared[0..v]);
        try t.expectEqualSlices(u16, baseline[(r - 4) * v ..][0..v], shared[v..]);
        try e.keep(left, 1);
        try e.keep(right, 1);
    }
    try t.expectEqual(@as(u1, @intCast((tokens.len - 4) % 2)), right.state.parityBit());
}
