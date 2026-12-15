//! Prompt states keep the MTP head's rows: byte-exact parts, the mark's own timing, refusals that start it empty.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const L = @import("core").lanes;
const Api = @import("core").api;
const cfg = @import("config.zig");
const support = @import("engine_test.zig");
const fx = @import("mtp_drafter_test.zig");
const E = fx.E;
const A = fx.A;
const M = fx.M;
const Part = A.Snap.Head;
const State = @import("state.zig").State(support.B);
const Hooks = @import("lane_snapshots.zig").Hooks(A, Api.prompt_cache);
const prompt = [_]u32{ 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };

/// The head's one indexed layer, as the drafter shapes it from the target's config.
fn headConfig(c: *const cfg.Config) cfg.Config {
    var h = c.*;
    h.layers = 1;
    h.kinds[0] = .indexed_attention;
    h.ple[0] = false;
    h.ple_count = 0;
    return h;
}

fn expectRows(c: *const cfg.Config, x: *const State, y: *const State, rows: usize) !void {
    for (x.layout.layers[0..x.layout.count], y.layout.layers[0..y.layout.count]) |l, r| {
        const kv = rows * c.kv_heads * c.head_dim * 2;
        try t.expectEqualSlices(u8, x.buffer[l.key.offset..][0..kv], y.buffer[r.key.offset..][0..kv]);
        try t.expectEqualSlices(u8, x.buffer[l.value.offset..][0..kv], y.buffer[r.value.offset..][0..kv]);
        try t.expectEqualSlices(u8, x.buffer[l.index.offset..][0 .. rows * c.index_dim * 2], y.buffer[r.index.offset..][0 .. rows * c.index_dim * 2]);
        const pooled = rows / c.index_ratio * c.index_dim * 2;
        try t.expectEqualSlices(u8, x.buffer[l.pooled.offset..][0..pooled], y.buffer[r.pooled.offset..][0..pooled]);
        // The row after the prefix (and an incomplete pooled block) is the destination's own.
        try t.expect(std.mem.allEqual(u8, y.buffer[r.key.offset + kv ..][0 .. c.kv_heads * c.head_dim * 2], 0));
    }
}

test "Qwen4 MTP resume: a head part keeps whole rows byte for byte and refuses another head's state" {
    var mem: std.heap.ArenaAllocator = .init(a);
    defer mem.deinit();
    const text = try @import("mtp_fixture.zig").native(mem.allocator(), "\"mtp_num_hidden_layers\": 1");
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, text, &p);
    defer c.deinit();
    const hc = headConfig(&c);
    var b: support.B = .{};
    var src = try State.open(a, &b, &hc, 64, 8, std.math.maxInt(u64));
    defer src.deinitDrained();
    try src.reset();
    for (src.buffer, 0..) |*x, i| x.* = @truncate(i *% 131 +% 7); // planted bytes: every copied byte is checked
    const rows = 2 * hc.index_ratio + 1;
    for (src.tokens[0..rows], 0..) |*v, i| v.* = @intCast(i + 3);
    src.pos = rows;
    var part = try Part.open(a, &src, 4);
    defer part.deinitDrained();
    try part.fill(&src);
    try t.expectEqual(try src.layout.savedBytes(&hc, rows), part.bytes);
    try t.expect(part.charged >= part.bytes + rows * 4);
    var dst = try State.open(a, &b, &hc, 64, 8, std.math.maxInt(u64));
    defer dst.deinitDrained();
    try dst.reset();
    @memset(dst.buffer, 0);
    try part.restore(&dst);
    try t.expectEqual(rows, dst.pos);
    try t.expectEqualSlices(u32, src.history(), dst.history());
    try expectRows(&hc, &src, &dst, rows);
    // Planted faults: a changed history, another head's config, another capacity, a working state, a target layout.
    src.tokens[0] += 1;
    try t.expectError(error.Qwen4MtpSnapshotPhase, part.fill(&src));
    var other = hc; // a copy of its own: a `const` copy may share the original's address
    _ = &other;
    var foreign = try State.open(a, &b, &other, 64, 8, std.math.maxInt(u64));
    defer foreign.deinitDrained();
    try foreign.reset();
    try t.expectError(error.Qwen4MtpSnapshotIdentity, part.restore(&foreign));
    var short = try State.open(a, &b, &hc, 32, 8, std.math.maxInt(u64));
    defer short.deinitDrained();
    try short.reset();
    try t.expectError(error.Qwen4MtpSnapshotIdentity, part.restore(&short));
    try dst.begin(1);
    try t.expectError(error.Qwen4MtpSnapshotPhase, part.restore(&dst));
    try t.expectError(error.Qwen4MtpSnapshotPhase, Part.open(a, &short, 0));
    var target = try State.open(a, &b, &c, 64, 8, std.math.maxInt(u64));
    defer target.deinitDrained();
    try target.reset();
    target.pos = 1;
    try t.expectError(error.Qwen4MtpSnapshotLayout, Part.open(a, &target, 0));
}

/// Saves at the mark from inside the target's prompt step, before the drafter absorbs that step: the host's own timing.
const Mark = struct {
    snapshots: Api.prompt_cache.Snapshots,
    saved: ?*anyopaque = null,
    err: ?anyerror = null,
    fail_head: ?*support.B = null, // the target's state is the save's first allocation, the head's part its second
    fail_pass_alloc: ?struct { head: *M, index: usize } = null,
    fail_pass_gpu: ?*E = null,
    fn at(ptr: *anyopaque, s: *L.Stream, n: u32) void {
        const m: *Mark = @ptrCast(@alignCast(ptr));
        if (m.fail_head) |b| b.fail_alloc = b.allocs + 2;
        defer if (m.fail_head) |b| {
            b.fail_alloc = 0;
        };
        var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = if (m.fail_pass_alloc) |f| f.index else std.math.maxInt(usize) });
        const prev_alloc: ?std.mem.Allocator = if (m.fail_pass_alloc) |f| blk: {
            const old = f.head.a;
            f.head.a = failing.allocator();
            break :blk old;
        } else null;
        defer if (prev_alloc) |old| {
            m.fail_pass_alloc.?.head.a = old;
        };
        if (m.fail_pass_gpu) |e| e.gpu.fail_rows = 1;
        defer if (m.fail_pass_gpu) |e| {
            e.gpu.fail_rows = 0;
        };
        m.saved = m.snapshots.vtable.save(m.snapshots.ptr, s, n) catch |err| {
            m.err = err;
            return;
        };
    }
    fn snap(m: *const Mark) *A.Snap {
        return @ptrCast(@alignCast(m.saved.?));
    }
};

const Rig = struct {
    pack: fx.Pack,
    b: support.B = .{},
    e: *E = undefined,
    d: fx.D = .{},
    adapter: A = undefined,
    head: *M = undefined,
    wrap: L.drafted.Drafted = undefined,
    config: L.Config = undefined,
    clock: L.backend.WallClock = .{ .io = t.io },
    core: L.Engine = undefined,
    hooks: Hooks = undefined,
    fn open(r: *Rig, absorb_rows: usize) !void {
        var p: cfg.Problem = .{};
        r.e = try E.open(a, t.io, r.pack.path, &r.b, .{ .capacity = 64, .window = 8, .streams = 1, .budget = std.math.maxInt(u64) }, &p, support.Loader{});
        r.adapter = try A.init(a, r.e, &r.d);
        r.head = try M.load(a, r.e, &r.adapter, 3, absorb_rows, std.math.maxInt(u64), &p);
        r.wrap = try L.drafted.Drafted.init(a, r.adapter.backend(), r.head.drafter());
        r.config = try L.Config.init(a, r.wrap.facts(r.adapter.facts()), 8, 7);
        r.config.timed = false;
        r.core = L.Engine.init(a, &r.config, r.wrap.backend(), r.clock.clock());
        r.hooks = .{ .adapter = &r.adapter };
    }
    fn close(r: *Rig) void {
        r.hooks.reclaimDrained();
        r.core.deinit();
        r.config.deinit(a);
        r.wrap.deinit();
        r.head.deinitDrained();
        r.adapter.deinitDrained();
        r.e.close() catch unreachable;
    }
    fn run(r: *Rig, s: *L.Stream, stepped: bool) !void {
        if (stepped) {
            var first = true;
            while (!try r.core.fillStream(s, first)) first = false;
        } else try r.core.addStream(s);
        while (r.core.activeCount() > 0) try r.core.step();
    }
};

fn markedResume(cut: u32, stepped: bool, absorb_rows: usize) !void {
    var r: Rig = .{ .pack = try fx.Pack.open("\"mtp_num_hidden_layers\": 1", true) };
    defer r.pack.close();
    try r.open(absorb_rows);
    defer r.close();
    const snapshots = r.hooks.snapshots();
    var mark: Mark = .{ .snapshots = snapshots };
    defer if (mark.saved) |s| snapshots.vtable.drop(snapshots.ptr, s);
    var cold = try L.Stream.init(a, .{ .id = "cold", .prompt = &prompt, .max_new = 20, .reuse = .{ .marks = &.{cut}, .hook = .{ .ptr = &mark, .at = Mark.at } } });
    defer cold.deinit(a);
    try r.run(&cold, stepped);
    try t.expect(mark.err == null and mark.saved != null);
    const kept = mark.snap().head orelse return error.TestExpectedHead;
    try t.expectEqual(@as(u64, 0), kept.shift);
    try t.expectEqualSlices(u32, prompt[1 .. cut + 1], kept.tokens);
    try t.expect(snapshots.vtable.bytes(snapshots.ptr, cut) >= mark.snap().charged);
    const cold_head = try a.dupe(u32, r.head.lanes[0].state.history());
    defer a.free(cold_head);
    try t.expect(cold.drafted > 0);
    var resumed = try L.Stream.init(a, .{ .id = "resumed", .prompt = &prompt, .max_new = 20, .reuse = .{ .saved = mark.saved, .at = cut } });
    defer resumed.deinit(a);
    try r.run(&resumed, stepped);
    try t.expectEqual(cut, resumed.cached);
    try t.expectEqual(@as(u64, 0), r.head.lanes[0].shift);
    try t.expectEqualSlices(u32, cold_head, r.head.lanes[0].state.history());
    try t.expectEqualSlices(u32, cold.emitted(), resumed.emitted());
    try t.expectEqual(cold.drafted, resumed.drafted);
    try t.expectEqual(cold.accepted, resumed.accepted);
    // Planted fault: the same kept prefix, another token after it; the head's last kept row read the other one.
    var other = prompt;
    other[cut] += 1;
    var fresh = try L.Stream.init(a, .{ .id = "fresh", .prompt = &other, .max_new = 20 });
    defer fresh.deinit(a);
    try r.run(&fresh, stepped);
    var forked = try L.Stream.init(a, .{ .id = "forked", .prompt = &other, .max_new = 20, .reuse = .{ .saved = mark.saved, .at = cut } });
    defer forked.deinit(a);
    try r.run(&forked, stepped);
    try t.expectEqual(cut, forked.cached);
    try t.expectEqual(@as(u64, cut), r.head.lanes[0].shift); // started empty and anchored at its first row
    try t.expectEqualSlices(u32, fresh.emitted(), forked.emitted());
}

test "Qwen4 MTP resume: a mark reached before the head absorbs keeps the cold head's rows and drafts" {
    for ([_]usize{ 8, 24 }) |rows| for ([_]bool{ false, true }) |stepped| for ([_]u32{ 3, 7, 9 }) |cut| markedResume(cut, stepped, rows) catch |err| {
        std.debug.print("marked resume cut={d} stepped={} absorb_rows={d}: {s}\n", .{ cut, stepped, rows, @errorName(err) });
        return err;
    };
}

test "Qwen4 MTP resume: a full prompt, an undrafted stream or a failed head allocation keeps the target state alone" {
    var r: Rig = .{ .pack = try fx.Pack.open("\"mtp_num_hidden_layers\": 1", true) };
    defer r.pack.close();
    try r.open(24);
    defer r.close();
    const snapshots = r.hooks.snapshots();
    for ([_]struct { cut: u32, drafts: bool, fail_head: bool }{
        .{ .cut = prompt.len, .drafts = true, .fail_head = false },
        .{ .cut = 7, .drafts = false, .fail_head = false },
        .{ .cut = 7, .drafts = true, .fail_head = true },
    }) |case| {
        var mark: Mark = .{ .snapshots = snapshots, .fail_head = if (case.fail_head) &r.b else null };
        defer if (mark.saved) |s| snapshots.vtable.drop(snapshots.ptr, s);
        var cold = try L.Stream.init(a, .{ .id = "cold", .prompt = &prompt, .max_new = 20, .drafts = case.drafts, .reuse = .{ .marks = &.{case.cut}, .hook = .{ .ptr = &mark, .at = Mark.at } } });
        defer cold.deinit(a);
        const held = r.b.held;
        try r.run(&cold, true);
        try t.expect(mark.err == null and mark.saved != null and mark.snap().head == null);
        try t.expect(r.e.healthy());
        try t.expectEqual(held + mark.snap().bytes, r.b.held); // the target's state alone: no part left behind
        var resumed = try L.Stream.init(a, .{ .id = "resumed", .prompt = &prompt, .max_new = 20, .reuse = .{ .saved = mark.saved, .at = case.cut } });
        defer resumed.deinit(a);
        try r.run(&resumed, true);
        try t.expectEqual(case.cut, resumed.cached);
        try t.expect(resumed.drafted > 0);
        try t.expectEqualSlices(u32, cold.emitted(), resumed.emitted());
    }
}

test "Qwen4 MTP resume: post-mutation catchUp failures propagate, retain snapshot, and fail the engine" {
    const Case = enum { host_alloc_first_chunk, gpu_project_pass, host_alloc_later_chunk };
    for ([_]Case{ .host_alloc_first_chunk, .gpu_project_pass, .host_alloc_later_chunk }) |kind| {
        var r: Rig = .{ .pack = try fx.Pack.open("\"mtp_num_hidden_layers\": 1", true) };
        defer r.pack.close();
        try r.open(24);
        defer r.close();
        const snapshots = r.hooks.snapshots();
        var mark: Mark = .{ .snapshots = snapshots };
        defer if (mark.saved) |s| snapshots.vtable.drop(snapshots.ptr, s);
        switch (kind) {
            .host_alloc_first_chunk => mark.fail_pass_alloc = .{ .head = r.head, .index = 0 },
            .gpu_project_pass => mark.fail_pass_gpu = r.e,
            .host_alloc_later_chunk => {
                r.head.absorb_rows = 3;
                mark.fail_pass_alloc = .{ .head = r.head, .index = 3 };
            },
        }
        const cut: u32 = 7;
        var cold = try L.Stream.init(a, .{ .id = "fault", .prompt = &prompt, .max_new = 4, .reuse = .{ .marks = &.{cut}, .hook = .{ .ptr = &mark, .at = Mark.at } } });
        defer cold.deinit(a);
        const run_res = r.run(&cold, true);
        if (run_res) |_| {} else |_| {}
        try t.expect(mark.err != null);
        if (kind != .gpu_project_pass) try t.expectEqual(error.OutOfMemory, mark.err.?);
        try t.expect(mark.saved == null);
        try t.expect(r.hooks.retained != null);
        try t.expect(!r.e.healthy());
        try t.expectEqual(@TypeOf(r.head.lanes[0].state.phase).poisoned, r.head.lanes[0].state.phase);
        if (kind == .host_alloc_later_chunk) {
            try t.expectEqual(@as(usize, 3), r.head.lanes[0].state.pos);
            try t.expectEqual(@as(u64, 1), r.head.prompt_skips);
        }
    }
}
