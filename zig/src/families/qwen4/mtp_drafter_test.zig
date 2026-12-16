//! The MTP drafter on the actual engine and adapter with recorded zero arithmetic: wiring, positions and refusals.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const L = @import("core").lanes;
const cfg = @import("config.zig");
const support = @import("engine_test.zig");
const lanes = @import("drafted_lanes_test.zig");
pub const E = @import("engine.zig").Engine(support.G);
/// Zero arithmetic makes every draft token 0; this target picks 0 at most positions, so deep chains are accepted.
pub const D = struct {
    rows: usize = 16,
    out: [256]u32 = @splat(0),
    pub const bytes = lanes.D.bytes;
    pub fn deinitDrained(_: *D) void {}
    pub fn draw(d: *D, x: E.Tensor, off: usize, positions: []const u64, _: ?L.Sampling, _: []const u32) !void {
        try t.expectEqual(x.rows, positions.len);
        for (positions, 0..) |position, r| d.out[off / 4 + r] = if (position % 7 == 3) 9 else 0;
    }
    pub fn read(d: *D, off: usize, out: []u32) !void {
        @memcpy(out, d.out[off / 4 ..][0..out.len]);
    }
};
pub const A = @import("lanes_adapter.zig").Adapter(E, D, L);
pub const M = @import("mtp_drafter.zig").Drafter(E, A, L);

pub const Pack = struct {
    tmp: t.TmpDir,
    mem: std.heap.ArenaAllocator,
    path: []const u8,
    pub fn open(fields: []const u8, mtp: bool) !Pack {
        return openWith(fields, mtp, &.{});
    }
    /// `swaps`: fixture key texts, each present once, replaced (the device's stream count and context).
    fn openWith(fields: []const u8, mtp: bool, swaps: []const [2][]const u8) !Pack {
        var mem: std.heap.ArenaAllocator = .init(a);
        errdefer mem.deinit();
        var tmp = t.tmpDir(.{});
        errdefer tmp.cleanup();
        var text = try @import("mtp_fixture.zig").native(mem.allocator(), fields);
        for (swaps) |w| {
            if (std.mem.count(u8, text, w[0]) != 1) return error.TestFixtureKey;
            text = try std.mem.replaceOwned(u8, mem.allocator(), text, w[0], w[1]);
        }
        var p: cfg.Problem = .{};
        var c = try cfg.parse(a, text, &p);
        defer c.deinit();
        try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = text });
        try @import("reader_fixture.zig").writeRouted(tmp.dir, t.io, mem.allocator(), &c, mtp);
        return .{ .tmp = tmp, .mem = mem, .path = try std.fmt.allocPrint(mem.allocator(), ".zig-cache/tmp/{s}", .{tmp.sub_path}) };
    }
    pub fn close(k: *Pack) void {
        k.tmp.cleanup();
        k.mem.deinit();
    }
};

fn reply(pack: *const Pack, depth: ?u32) ![]u32 {
    var p: cfg.Problem = .{};
    var b: support.B = .{};
    const e = try E.open(a, t.io, pack.path, &b, .{ .capacity = 64, .window = 8, .streams = 1, .budget = std.math.maxInt(u64) }, &p, support.Loader{});
    defer e.close() catch unreachable;
    var d: D = .{};
    var adapter = try A.init(a, e, &d);
    defer adapter.deinitDrained();
    var s = try L.Stream.init(a, .{ .id = "s", .prompt = &.{ 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 }, .max_new = 20, .drafts = depth != null });
    defer s.deinit(a);
    var clock: L.backend.WallClock = .{ .io = t.io };
    if (depth) |k| {
        const head = try M.load(a, e, &adapter, k, e.o.window, std.math.maxInt(u64), &p);
        defer head.deinitDrained();
        var wrap = try L.drafted.Drafted.init(a, adapter.backend(), head.drafter());
        defer wrap.deinit();
        var config = try L.Config.init(a, wrap.facts(adapter.facts()), 8, 7);
        defer config.deinit(a);
        config.timed = false;
        var core = L.Engine.init(a, &config, wrap.backend(), clock.clock());
        defer core.deinit();
        try core.addStream(&s);
        while (core.activeCount() > 0) try core.step();
        try t.expect(s.drafted > 0 and s.accepted > s.drafted / 2);
        // The head's cache ends at most one hold's chain past the rows it absorbed, never past the target's.
        try t.expect(head.lanes[0].state.pos <= s.cache_len + k);
    } else {
        var config = try L.Config.init(a, adapter.facts(), 8, 7);
        defer config.deinit(a);
        config.timed = false;
        var core = L.Engine.init(a, &config, adapter.backend(), clock.clock());
        defer core.deinit();
        try core.addStream(&s);
        while (core.activeCount() > 0) try core.step();
    }
    return a.dupe(u32, s.emitted());
}

test "Qwen4 MTP drafter: drafted replies equal plain ones at every depth on the actual engine" {
    var pack = try Pack.open("\"mtp_num_hidden_layers\": 1", true);
    defer pack.close();
    const plain = try reply(&pack, null);
    defer a.free(plain);
    try t.expectEqual(@as(usize, 20), plain.len);
    for ([_]u32{ 1, 2, 3, 5 }) |k| {
        const drafted = try reply(&pack, k);
        defer a.free(drafted);
        try t.expectEqualSlices(u32, plain, drafted);
    }
}

test "Qwen4 MTP drafter: a pack without the head, or with another head, names why and keeps serving plain" {
    for ([_]struct { fields: []const u8, mtp: bool, why: []const u8 }{
        .{ .fields = "\"mtp_num_hidden_layers\": 1", .mtp = false, .why = "mtp.fc_embedding.weight" },
        .{ .fields = "\"mtp_num_hidden_layers\": 0", .mtp = false, .why = "the checkpoint declares no MTP layer (mtp_num_hidden_layers is 0)" },
        .{ .fields = "\"mtp_num_hidden_layers\": 1, \"mtp\": {\"layer_types\": [\"linear_attention\"]}", .mtp = true, .why = "mtp.layer_types must be [full_attention]" },
    }) |case| {
        var pack = try Pack.open(case.fields, case.mtp);
        defer pack.close();
        var p: cfg.Problem = .{};
        var b: support.B = .{};
        const e = try E.open(a, t.io, pack.path, &b, .{ .capacity = 64, .window = 8, .streams = 1, .budget = std.math.maxInt(u64) }, &p, support.Loader{});
        defer e.close() catch unreachable;
        var d: D = .{};
        var adapter = try A.init(a, e, &d);
        defer adapter.deinitDrained();
        var why: cfg.Problem = .{};
        try t.expectError(error.UnsupportedQwen4, M.load(a, e, &adapter, 3, e.o.window, std.math.maxInt(u64), &why));
        try t.expectEqualStrings(case.why, why.name());
    }
}

fn cachedReply(cut: u32, stepped: bool, absorb_rows: usize) !void {
    var pack = try Pack.open("\"mtp_num_hidden_layers\": 1", true);
    defer pack.close();
    var p: cfg.Problem = .{};
    var b: support.B = .{};
    const e = try E.open(a, t.io, pack.path, &b, .{ .capacity = 64, .window = 8, .streams = 1, .budget = std.math.maxInt(u64) }, &p, support.Loader{});
    defer e.close() catch unreachable;
    var d: D = .{};
    var adapter = try A.init(a, e, &d);
    defer adapter.deinitDrained();
    const head = try M.load(a, e, &adapter, 3, absorb_rows, std.math.maxInt(u64), &p);
    defer head.deinitDrained();
    var wrap = try L.drafted.Drafted.init(a, adapter.backend(), head.drafter());
    defer wrap.deinit();
    var config = try L.Config.init(a, wrap.facts(adapter.facts()), 8, 7);
    defer config.deinit(a);
    config.timed = false;
    var clock: L.backend.WallClock = .{ .io = t.io };
    const backend = wrap.backend();
    var core = L.Engine.init(a, &config, backend, clock.clock());
    defer core.deinit();
    const Api = @import("core").api;
    var hooks: @import("lane_snapshots.zig").Hooks(A, Api.prompt_cache) = .{ .adapter = &adapter };
    defer hooks.reclaimDrained();
    const snapshots = hooks.snapshots();
    const prompt = [_]u32{ 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
    var cold = try L.Stream.init(a, .{ .id = "cold", .prompt = &prompt, .max_new = 20, .reuse = .{ .marks = &.{cut} } });
    defer cold.deinit(a);
    var saved: ?*anyopaque = null;
    defer if (saved) |snap| snapshots.vtable.drop(snapshots.ptr, snap);
    while (true) {
        const done = try backend.vtable.prefill_step.?(backend.ptr, &cold, 0);
        if (cold.fill_at.load(.acquire) == cut) saved = try snapshots.vtable.save(snapshots.ptr, &cold, cut);
        if (done) break;
    }
    try t.expect(saved != null);
    try core.opened(&cold);
    while (core.activeCount() > 0) try core.step();
    try t.expect(cold.drafted > 0 and cold.accepted > 0);
    try t.expect(std.mem.indexOfScalar(u32, cold.emitted(), 9) != null);
    const cold_head = try a.dupe(u32, head.lanes[0].state.history()); // a mark inside the prompt keeps these rows
    defer a.free(cold_head);
    for (0..2) |_| {
        var resumed = try L.Stream.init(a, .{ .id = "resumed", .prompt = &prompt, .max_new = 20, .reuse = .{ .saved = saved, .at = cut } });
        defer resumed.deinit(a);
        if (stepped) {
            var first = true;
            while (!try core.fillStream(&resumed, first)) first = false;
        } else try core.addStream(&resumed);
        while (core.activeCount() > 0) try core.step();
        try t.expectEqual(cut, resumed.cached);
        try t.expect(resumed.drafts);
        try t.expect(resumed.drafted > 0 and resumed.accepted > 0);
        try t.expectEqual(@as(u64, if (cut < prompt.len) 0 else cut), head.lanes[0].shift);
        if (cut < prompt.len) try t.expectEqualSlices(u32, cold_head, head.lanes[0].state.history()) else try t.expect(head.lanes[0].state.pos > 0 and head.lanes[0].state.pos <= resumed.cache_len - cut + 3);
        try t.expectEqualSlices(u32, cold.emitted(), resumed.emitted());
    }
    var invalid = try L.Stream.init(a, .{ .id = "invalid", .prompt = &prompt, .max_new = 20, .reuse = .{ .saved = saved, .at = cut - 1 } });
    defer invalid.deinit(a);
    var first = true;
    while (!try core.fillStream(&invalid, first)) first = false;
    while (core.activeCount() > 0) try core.step();
    try t.expect(invalid.reuse_failed and invalid.drafts and invalid.drafted > 0);
    try t.expectEqual(@as(u32, 0), invalid.cached);
    try t.expectEqualSlices(u32, cold.emitted(), invalid.emitted());
}

test "Qwen4 MTP cache resume: full native snapshot keeps position-keyed tokens" {
    for ([_]usize{ 8, long_rows }) |rows| for ([_]bool{ false, true }) |stepped| cachedReply(11, stepped, rows) catch |err| {
        std.debug.print("full snapshot stepped={} absorb_rows={d}: {s}\n", .{ stepped, rows, @errorName(err) });
        return err;
    };
}

test "Qwen4 MTP cache resume: partial native snapshot keeps position-keyed tokens" {
    for ([_]usize{ 8, long_rows }) |rows| for ([_]bool{ false, true }) |stepped| cachedReply(7, stepped, rows) catch |err| {
        std.debug.print("partial snapshot stepped={} absorb_rows={d}: {s}\n", .{ stepped, rows, @errorName(err) });
        return err;
    };
}

test "Qwen4 MTP cache resume: shifted-start absorb anchors shift and exact-hit hold returns depth 0" {
    var pack = try Pack.open("\"mtp_num_hidden_layers\": 1", true);
    defer pack.close();
    var p: cfg.Problem = .{};
    var b: support.B = .{};
    const e = try E.open(a, t.io, pack.path, &b, .{ .capacity = 64, .window = 8, .streams = 1, .budget = std.math.maxInt(u64) }, &p, support.Loader{});
    defer e.close() catch unreachable;
    var d: D = .{};
    var adapter = try A.init(a, e, &d);
    defer adapter.deinitDrained();
    const head = try M.load(a, e, &adapter, 3, e.o.window, std.math.maxInt(u64), &p);
    defer head.deinitDrained();
    const target = adapter.backend();
    const dv = head.drafter();
    try target.vtable.prepare_features.?(target.ptr, dv.vtable.taps(dv.ptr));
    const Api = @import("core").api;
    var hooks: @import("lane_snapshots.zig").Hooks(A, Api.prompt_cache) = .{ .adapter = &adapter };
    defer hooks.reclaimDrained();
    const snapshots = hooks.snapshots();
    const prompt = [_]u32{ 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
    // Build a full-prompt snapshot (cut = 11 == prompt.len) to exercise exact-hit hold() directly.
    var cold = try L.Stream.init(a, .{ .id = "cold", .prompt = &prompt, .max_new = 4, .reuse = .{ .marks = &.{11} } });
    defer cold.deinit(a);
    var saved: ?*anyopaque = null;
    defer if (saved) |snap| snapshots.vtable.drop(snapshots.ptr, snap);
    while (true) {
        const done = try target.vtable.prefill_step.?(target.ptr, &cold, 0);
        if (cold.fill_at.load(.acquire) == 11) saved = try snapshots.vtable.save(snapshots.ptr, &cold, 11);
        if (done) break;
    }
    target.release(&cold);
    try t.expect(saved != null);
    // 1. Exact-hit restore: cached == prompt_len and !absorbed -> hold() returns depth 0 without error.
    var exact = try L.Stream.init(a, .{ .id = "exact", .prompt = &prompt, .max_new = 4, .reuse = .{ .saved = saved, .at = 11 } });
    defer exact.deinit(a);
    try t.expect(try target.vtable.prefill_step.?(target.ptr, &exact, 0));
    try t.expectEqual(@as(u32, 11), exact.cached);
    try dv.vtable.open(dv.ptr, &exact);
    try dv.vtable.hold(dv.ptr, &.{.{ .stream = &exact, .pending = 0, .position = 11, .depth = 3 }});
    try t.expect(head.lanes[0].count == 0 and head.lanes[0].state.pos == 0);
    // 2. Shifted-start absorb() at row 11 anchors shift = 11 and enables subsequent drafting.
    var sampled = [_]u32{0};
    const w = [_]L.backend.Window{.{ .stream = &exact, .pending = 0, .held = 0, .tokens = &.{}, .parents = null, .positions = &.{12} }};
    var verified = [_]L.backend.Verified{.{ .sampled = &sampled, .drafts = &.{} }};
    try target.verify(&w, &verified);
    try target.keep(&w, &.{&.{0}});
    const feat = try target.features(&exact, dv.vtable.taps(dv.ptr), 11, 1);
    try dv.vtable.absorb(dv.ptr, &.{.{ .stream = &exact, .features = feat, .start = 11, .follow = &.{sampled[0]}, .prompt = false, .propose = true }});
    try t.expect(head.lanes[0].shift == 11 and head.lanes[0].state.pos == 1 and head.lanes[0].absorbed);
    try dv.vtable.hold(dv.ptr, &.{.{ .stream = &exact, .pending = sampled[0], .position = 12, .depth = 2 }});
    try t.expectEqual(@as(u32, 2), head.lanes[0].count);
    target.release(&exact);
    // 3. Non-exact-hit unabsorbed stream still refuses hold() with Qwen4NoDraftRow.
    var fresh = try L.Stream.init(a, .{ .id = "fresh", .prompt = &prompt, .max_new = 4 });
    defer fresh.deinit(a);
    while (!try target.vtable.prefill_step.?(target.ptr, &fresh, 0)) {}
    try t.expectEqual(@as(u32, 0), fresh.cached);
    try dv.vtable.open(dv.ptr, &fresh);
    try t.expectError(error.Qwen4NoDraftRow, dv.vtable.hold(dv.ptr, &.{.{ .stream = &fresh, .pending = 0, .position = 11, .depth = 1 }}));
    target.release(&fresh);
}

/// `streams` replies decoded together through the head at depth 4; `lone_only` is the default (no --mtp-drafts).
fn together(pack: *const Pack, streams: usize, lone_only: bool, shifted: *bool, drafted: *u64) ![][]u32 {
    var p: cfg.Problem = .{};
    var b: support.B = .{};
    const e = try E.open(a, t.io, pack.path, &b, .{ .capacity = 64, .window = 8, .streams = streams, .budget = std.math.maxInt(u64) }, &p, support.Loader{});
    defer e.close() catch unreachable;
    var d: D = .{};
    var adapter = try A.init(a, e, &d);
    defer adapter.deinitDrained();
    const head = try M.load(a, e, &adapter, 4, e.o.window, std.math.maxInt(u64), &p);
    defer head.deinitDrained();
    head.lone_only = lone_only;
    var wrap = try L.drafted.Drafted.init(a, adapter.backend(), head.drafter());
    defer wrap.deinit();
    var config = try L.Config.init(a, wrap.facts(adapter.facts()), 8, 7);
    defer config.deinit(a);
    config.timed = false;
    var clock: L.backend.WallClock = .{ .io = t.io };
    var core = L.Engine.init(a, &config, wrap.backend(), clock.clock());
    defer core.deinit();
    var ss: [4]L.Stream = undefined;
    for (ss[0..streams], 0..) |*s, i| s.* = try L.Stream.init(a, .{ .id = "abcd"[i..][0..1], .prompt = &.{ 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 }, .max_new = 20, .drafts = true });
    defer for (ss[0..streams]) |*s| s.deinit(a);
    for (ss[0..streams]) |*s| try core.addStream(s);
    while (core.activeCount() > 0) try core.step();
    shifted.* = false;
    for (head.lanes) |l| shifted.* = shifted.* or l.shift > 0;
    drafted.* = 0;
    for (ss[0..streams]) |s| drafted.* += s.drafted;
    const out = try a.alloc([]u32, streams);
    for (out, ss[0..streams]) |*o, *s| o.* = try a.dupe(u32, s.emitted());
    return out;
}

test "Qwen4 MTP drafter: by default a shared round runs no head pass and one stream drafts; replies unchanged" {
    var pack = try Pack.open("\"mtp_num_hidden_layers\": 1", true);
    defer pack.close();
    const plain = try reply(&pack, null);
    defer a.free(plain);
    for ([_]bool{ true, false }) |lone_only| for ([_]usize{ 1, 2, 4 }) |streams| {
        var shifted = false;
        var drafted: u64 = 0;
        const out = try together(&pack, streams, lone_only, &shifted, &drafted);
        defer {
            for (out) |o| a.free(o);
            a.free(out);
        }
        for (out) |o| try t.expectEqualSlices(u32, plain, o);
        if (!lone_only) try t.expect(!shifted); // an explicit depth absorbs every row
        if (lone_only and streams > 1) try t.expect(shifted); // the default leaves a shared round's rows out
        if (streams == 1 or !lone_only) try t.expect(drafted > 0);
    };
}

/// The default's prompt pass in these tests: three of the engine's 8-row windows (the ring then holds 32 rows).
const long_rows = 24;

/// `len` prompt tokens inside the fixture's vocabulary.
fn promptOf(buf: []u32, len: usize) []const u32 {
    for (buf[0..len], 0..) |*x, i| x.* = @intCast((i * 7 + 3) % 31 + 1);
    return buf[0..len];
}

/// Plain replies of `prompt` (12 new tokens) on the actual engine and adapter.
fn plainOf(pack: *const Pack, prompt: []const u32) ![]u32 {
    var p: cfg.Problem = .{};
    var b: support.B = .{};
    const e = try E.open(a, t.io, pack.path, &b, .{ .capacity = 64, .window = 8, .streams = 1, .budget = std.math.maxInt(u64) }, &p, support.Loader{});
    defer e.close() catch unreachable;
    var d: D = .{};
    var adapter = try A.init(a, e, &d);
    defer adapter.deinitDrained();
    var config = try L.Config.init(a, adapter.facts(), 8, 7);
    defer config.deinit(a);
    config.timed = false;
    var clock: L.backend.WallClock = .{ .io = t.io };
    var core = L.Engine.init(a, &config, adapter.backend(), clock.clock());
    defer core.deinit();
    var s = try L.Stream.init(a, .{ .id = "plain", .prompt = prompt, .max_new = 12 });
    defer s.deinit(a);
    var first = true;
    while (!try core.fillStream(&s, first)) first = false;
    while (core.activeCount() > 0) try core.step();
    return a.dupe(u32, s.emitted());
}

/// Drafted replies of `prompt` per stream; `late`: others fill between rounds; `whole`: the first opens without steps.
fn longReplies(pack: *const Pack, prompt: []const u32, streams: usize, absorb_rows: usize, late: bool, whole: bool, passes: *u64) ![][]u32 {
    var p: cfg.Problem = .{};
    var b: support.B = .{};
    const e = try E.open(a, t.io, pack.path, &b, .{ .capacity = 64, .window = 8, .streams = streams, .budget = std.math.maxInt(u64) }, &p, support.Loader{});
    defer e.close() catch unreachable;
    var d: D = .{};
    var adapter = try A.init(a, e, &d);
    defer adapter.deinitDrained();
    const head = try M.load(a, e, &adapter, 4, absorb_rows, std.math.maxInt(u64), &p);
    defer head.deinitDrained();
    head.lone_only = true;
    var wrap = try L.drafted.Drafted.init(a, adapter.backend(), head.drafter());
    defer wrap.deinit();
    var config = try L.Config.init(a, wrap.facts(adapter.facts()), 8, 7);
    defer config.deinit(a);
    config.timed = false;
    var clock: L.backend.WallClock = .{ .io = t.io };
    var core = L.Engine.init(a, &config, wrap.backend(), clock.clock());
    defer core.deinit();
    var ss: [4]L.Stream = undefined;
    for (ss[0..streams], 0..) |*s, i| s.* = try L.Stream.init(a, .{ .id = "abcd"[i..][0..1], .prompt = prompt, .max_new = 12, .drafts = true });
    defer for (ss[0..streams]) |*s| s.deinit(a);
    if (whole) {
        try core.addStream(&ss[0]);
    } else {
        const stepped = wrap.backend();
        while (!try stepped.vtable.prefill_step.?(stepped.ptr, &ss[0], 0)) {}
        try core.opened(&ss[0]);
    }
    passes.* = head.prompt_passes; // the first prompt's passes
    for (ss[1..streams]) |*s| {
        var first = true;
        while (!try core.fillStream(s, first)) {
            first = false;
            if (late and core.activeCount() > 0) try core.step();
        }
    }
    while (core.activeCount() > 0) try core.step();
    for (ss[0..streams]) |s| try t.expect(s.drafts);
    const out = try a.alloc([]u32, streams);
    for (out, ss[0..streams]) |*o, *s| o.* = try a.dupe(u32, s.emitted());
    return out;
}

fn freeAll(out: [][]u32) void {
    for (out) |o| a.free(o);
    a.free(out);
}

test "Qwen4 MTP drafter: by default a prompt goes through the head in at most ceil(rows / absorb_rows) passes" {
    var pack = try Pack.open("\"mtp_num_hidden_layers\": 1", true);
    defer pack.close();
    var buf: [64]u32 = undefined;
    // around one pass (23 to 26 tokens), and past the 32-row ring (41, 49)
    for ([_]usize{ 23, 24, 25, 26, 41, 49 }) |len| {
        const prompt = promptOf(&buf, len);
        const plain = try plainOf(&pack, prompt);
        defer a.free(plain);
        for ([_]bool{ false, true }) |whole| {
            if (whole and len > long_rows + 8) continue; // a whole prompt's features come from the ring at once
            var passes: u64 = 0;
            const out = try longReplies(&pack, prompt, 1, long_rows, false, whole, &passes);
            defer freeAll(out);
            const rows = len - 1; // the last prompt row goes alone in the first round, with the token after it
            errdefer std.debug.print("prompt {d}, whole {}: {d} head passes\n", .{ len, whole, passes });
            try t.expect(passes <= (rows + long_rows - 1) / long_rows + 1);
            try t.expectEqualSlices(u32, plain, out[0]);
        }
    }
}

test "Qwen4 MTP drafter: long prompt passes keep replies equal to plain at 1, 2 and 4 streams, joined late too" {
    var pack = try Pack.open("\"mtp_num_hidden_layers\": 1", true);
    defer pack.close();
    var buf: [64]u32 = undefined;
    for ([_]usize{ 23, 24, 25, 41 }) |len| {
        const prompt = promptOf(&buf, len);
        const plain = try plainOf(&pack, prompt);
        defer a.free(plain);
        for ([_]usize{ 1, 2, 4 }) |streams| for ([_]bool{ false, true }) |late| {
            var passes: u64 = 0;
            const out = try longReplies(&pack, prompt, streams, long_rows, late, false, &passes);
            defer freeAll(out);
            for (out) |o| t.expectEqualSlices(u32, plain, o) catch |err| {
                std.debug.print("prompt {d}, {d} streams, late {}\n", .{ len, streams, late });
                return err;
            };
        };
    }
}

test "Qwen4 MTP drafter: pending prompt rows the ring no longer holds fail by name, never read other rows" {
    var pack = try Pack.open("\"mtp_num_hidden_layers\": 1", true);
    defer pack.close();
    var p: cfg.Problem = .{};
    var b: support.B = .{};
    const e = try E.open(a, t.io, pack.path, &b, .{ .capacity = 64, .window = 8, .streams = 1, .budget = std.math.maxInt(u64) }, &p, support.Loader{});
    defer e.close() catch unreachable;
    var d: D = .{};
    var adapter = try A.init(a, e, &d);
    defer adapter.deinitDrained();
    const head = try M.load(a, e, &adapter, 4, long_rows, std.math.maxInt(u64), &p);
    defer head.deinitDrained();
    var wrap = try L.drafted.Drafted.init(a, adapter.backend(), head.drafter());
    defer wrap.deinit();
    try t.expectEqual(@as(usize, long_rows + 8), e.featureRows());
    var buf: [64]u32 = undefined;
    var s = try L.Stream.init(a, .{ .id = "s", .prompt = promptOf(&buf, 49), .max_new = 4, .drafts = true });
    defer s.deinit(a);
    const drafted = wrap.backend();
    try t.expect(!try drafted.vtable.prefill_step.?(drafted.ptr, &s, 0)); // rows 0..8 wait for a pass
    const target = adapter.backend();
    for (0..5) |_| _ = try target.vtable.prefill_step.?(target.ptr, &s, 0); // the target alone: rows to 48
    const holds = [_]L.drafter.Hold{.{ .stream = &s, .pending = 0, .position = 48, .depth = 1 }};
    const dv = head.drafter();
    try t.expectError(error.Qwen4FeatureRows, dv.vtable.hold(dv.ptr, &holds));
}

/// The device's shape: 4 streams (hc_count), room for 2048 prompt rows: a 128-row pass gives fc_hidden 512 rows.
const device = [_][2][]const u8{ .{ "\"hc_count\":2", "\"hc_count\":4" }, .{ "\"max_position_embeddings\":64", "\"max_position_embeddings\":4096" } };
const Served = struct { replies: [4]?[]u32 = @splat(null), most_rows: usize = 0, passes: u64 = 0 };

/// `prompts` in turn on one slot, drafted (default 128-row head) or plain; `fail`: the first one fails in a head pass.
fn served(pack: *const Pack, prompts: []const []const u32, drafts: bool, fail: bool) !Served {
    var p: cfg.Problem = .{};
    var b: support.B = .{};
    const e = try E.open(a, t.io, pack.path, &b, .{ .capacity = 2112, .window = 8, .streams = 1, .budget = std.math.maxInt(u64) }, &p, support.Loader{});
    defer e.close() catch unreachable;
    var d: D = .{};
    var adapter = try A.init(a, e, &d);
    defer adapter.deinitDrained();
    const head = if (drafts) try M.load(a, e, &adapter, 4, M.prompt_rows, std.math.maxInt(u64), &p) else null;
    defer if (head) |h| h.deinitDrained();
    var wrap = if (head) |h| try L.drafted.Drafted.init(a, adapter.backend(), h.drafter()) else null;
    defer if (wrap) |*w| w.deinit();
    const backend = if (wrap) |*w| w.backend() else adapter.backend();
    var config = try L.Config.init(a, if (wrap) |*w| w.facts(adapter.facts()) else adapter.facts(), 8, 7);
    defer config.deinit(a);
    config.timed = false;
    var clock: L.backend.WallClock = .{ .io = t.io };
    var core = L.Engine.init(a, &config, backend, clock.clock());
    defer core.deinit();
    var out: Served = .{};
    errdefer for (out.replies) |r| if (r) |x| a.free(x);
    if (fail) e.gpu.fail_rows = 9;
    for (prompts, 0..) |prompt, i| {
        var s = try L.Stream.init(a, .{ .id = "s", .prompt = prompt, .max_new = 12, .drafts = drafts });
        defer s.deinit(a);
        var first = true;
        var failed: ?anyerror = null;
        while (true) {
            const done = core.fillStream(&s, first) catch |err| {
                failed = err;
                break;
            };
            if (done) break;
            first = false;
        }
        if (failed) |err| {
            if (!fail or i != 0 or err != error.PlantedProjection) return err;
            backend.release(&s); // as the server's dropFailed: the slot goes back, the next request opens it
            continue;
        }
        while (core.activeCount() > 0) try core.step();
        out.replies[i] = try a.dupe(u32, s.emitted());
    }
    out.most_rows = e.gpu.project_rows;
    if (head) |h| out.passes = h.prompt_passes;
    return out;
}

fn freeServed(x: Served) void {
    for (x.replies) |r| if (r) |o| a.free(o);
}

fn expectPlain(pack: *const Pack, prompt: []const u32, got: ?[]u32) !void {
    const plain = try served(pack, &.{prompt}, false, false);
    defer freeServed(plain);
    try t.expectEqualSlices(u32, plain.replies[0].?, got orelse return error.TestRequestFailed);
}

test "Qwen4 MTP drafter: a fresh 2048-token prompt at 4 streams goes through 128-row head passes, replies equal plain" {
    var pack = try Pack.openWith("\"mtp_num_hidden_layers\": 1", true, &device);
    defer pack.close();
    var buf: [2048]u32 = undefined;
    const prompt = promptOf(&buf, 2048);
    const x = try served(&pack, &.{prompt}, true, false);
    defer freeServed(x);
    try expectPlain(&pack, prompt, x.replies[0]);
    try t.expectEqual(@as(usize, 128), x.most_rows); // fc_hidden's 512 rows went in 128-row slices
    try t.expect(x.passes <= (2047 + 127) / 128 + 1);
}

test "Qwen4 MTP drafter: one slot serves a short prompt after a long one, then both again; replies equal plain" {
    var pack = try Pack.openWith("\"mtp_num_hidden_layers\": 1", true, &device);
    defer pack.close();
    var long: [2048]u32 = undefined;
    var short: [42]u32 = undefined;
    const prompts = [_][]const u32{ promptOf(&long, 2048), promptOf(&short, 42), promptOf(&long, 2048), promptOf(&short, 42) };
    const x = try served(&pack, &prompts, true, false);
    defer freeServed(x);
    for (prompts, x.replies) |prompt, r| try expectPlain(&pack, prompt, r);
}

test "Qwen4 MTP drafter: after a request fails in a head pass, the next ones on its slot serve and equal plain" {
    var pack = try Pack.openWith("\"mtp_num_hidden_layers\": 1", true, &device);
    defer pack.close();
    var long: [2048]u32 = undefined;
    var short: [42]u32 = undefined;
    const prompts = [_][]const u32{ promptOf(&long, 2048), promptOf(&short, 42), promptOf(&long, 2048) };
    const x = try served(&pack, &prompts, true, true);
    defer freeServed(x);
    try t.expect(x.replies[0] == null);
    for (prompts[1..], x.replies[1..3]) |prompt, r| try expectPlain(&pack, prompt, r);
}

test "Qwen4 projection: rows past the kernel's 128 go in row slices; a shape no kernel takes is refused by name" {
    var pack = try Pack.open("\"mtp_num_hidden_layers\": 1", true);
    defer pack.close();
    var p: cfg.Problem = .{};
    var b: support.B = .{};
    const e = try E.open(a, t.io, pack.path, &b, .{ .capacity = 64, .window = 8, .streams = 1, .budget = std.math.maxInt(u64) }, &p, support.Loader{});
    defer e.close() catch unreachable;
    var sc: @import("arena.zig").Arena(support.B) = .{ .backend = &b, .buffer = try b.allocate(1 << 22), .capacity = 1 << 22 };
    defer b.release(sc.buffer);
    var o: @import("gpu_ops.zig").Ops(support.G) = .{ .gpu = &e.gpu, .model = &e.model, .scratch = &sc, .host = a, .problem = &p };
    const w = e.model.head;
    const x = try sc.take(300, @intCast(w.params.k), .bf16);
    e.gpu.project_rows = 0;
    const before = e.gpu.projects;
    const y = try o.project(w, x);
    try t.expectEqual(@as(usize, 300), y.rows);
    try t.expectEqual(@as(usize, 3), e.gpu.projects - before); // 128 + 128 + 44
    try t.expectEqual(@as(usize, 128), e.gpu.project_rows);
    var empty = x;
    empty.rows = 0;
    try t.expectError(error.Qwen4ProjectionShape, o.project(w, empty));
    try t.expect(std.mem.startsWith(u8, p.name(), "projection of 0 rows x "));
}
