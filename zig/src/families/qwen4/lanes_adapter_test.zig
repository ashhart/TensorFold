//! Actual adapter and engine owners under memory recording; zero-weight draws do not qualify GPU arithmetic.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const L = @import("core").lanes;
const support = @import("engine_test.zig");
const E = @import("engine.zig").Engine(support.G);
const Tensor = E.Tensor;
pub const D = struct {
    rows: usize = 16,
    out: [256]u32 = @splat(0),
    calls: usize = 0,
    reads: usize = 0,
    pub fn bytes(vocab: usize, rows: usize, streams: usize) !usize {
        if (vocab == 0 or rows == 0 or streams == 0) return error.BadDrawShape;
        return rows * 8 + streams * 4;
    }
    pub fn deinitDrained(_: *D) void {}
    pub fn draw(d: *D, x: Tensor, off: usize, positions: []const u64, sampling: ?L.Sampling, bits: []const u32) !void {
        try @import("draw_inputs.zig").check(x.width, positions, sampling, bits);
        try t.expectEqual(x.rows, positions.len);
        try t.expect(off % 4 == 0 and off / 4 + positions.len <= d.out.len);
        @memset(d.out[off / 4 ..][0..positions.len], 0);
        d.calls += 1;
    }
    pub fn read(d: *D, off: usize, out: []u32) !void {
        @memcpy(out, d.out[off / 4 ..][0..out.len]);
        d.reads += 1;
    }
};
pub const A = @import("lanes_adapter.zig").Adapter(E, D, L);
pub const Fixture = struct {
    tmp: std.testing.TmpDir,
    mem: std.heap.ArenaAllocator,
    b: *support.B,
    e: *E,
    d: *D,
    adapter: *A,
    pub fn open() !Fixture {
        return openWindow(4);
    }
    fn openWindow(window: usize) !Fixture {
        return openWithWindowAndConfig(window, @embedFile("fixtures/native-dense.json"));
    }
    pub fn openWithConfig(text: []const u8) !Fixture {
        return openWithWindowAndConfig(4, text);
    }
    fn openWithWindowAndConfig(window: usize, text: []const u8) !Fixture {
        var mem: std.heap.ArenaAllocator = .init(a);
        errdefer mem.deinit();
        const m = mem.allocator();
        var tmp = std.testing.tmpDir(.{});
        errdefer tmp.cleanup();
        var p: @import("config.zig").Problem = .{};
        var c = try @import("config.zig").parse(a, text, &p);
        defer c.deinit();
        try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = text });
        try @import("reader_fixture.zig").write(tmp, m, &c, false);
        const path = try std.fmt.allocPrint(m, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        const b = try a.create(support.B);
        b.* = .{};
        errdefer a.destroy(b);
        const e = try E.open(a, std.testing.io, path, b, .{ .capacity = 64, .window = window, .streams = 4, .budget = std.math.maxInt(u64) }, &p, support.Loader{});
        errdefer e.close() catch unreachable;
        const d = try a.create(D);
        d.* = .{};
        errdefer a.destroy(d);
        const adapter = try a.create(A);
        errdefer a.destroy(adapter);
        adapter.* = try A.init(a, e, d);
        return .{ .tmp = tmp, .mem = mem, .b = b, .e = e, .d = d, .adapter = adapter };
    }
    pub fn close(f: *Fixture) void {
        for (f.adapter.lanes) |lane| if (lane.stream) |s| f.adapter.backend().release(s);
        f.b.drain() catch unreachable;
        f.adapter.deinitDrained();
        a.destroy(f.adapter);
        a.destroy(f.d);
        f.e.close() catch unreachable;
        t.expectEqual(@as(usize, 0), f.b.held) catch unreachable;
        a.destroy(f.b);
        f.tmp.cleanup();
        f.mem.deinit();
    }
};

const VisionProbe = struct {
    buf: support.B.Buffer,
    pos3: [30]i32 = @splat(0),
    fail_next: bool = false,
    releases: usize = 0,
    fn encode(ctx: *anyopaque, _: *L.Stream, _: usize, _: usize) anyerror!E.State.Vision {
        const p: *@This() = @ptrCast(@alignCast(ctx));
        if (p.fail_next) {
            p.fail_next = false;
            return error.PlantedVisionEncode;
        }
        return .{ .rows = p.buf, .spans = &.{}, .pos3 = &p.pos3, .frame_end = 0, .delta = 0 };
    }
    fn release(ctx: *anyopaque, _: usize) void {
        const p: *@This() = @ptrCast(@alignCast(ctx));
        p.releases += 1;
    }
};

test "Qwen4 lanes: failed image encode releases its slot once and later requests still run" {
    var f = try Fixture.open();
    defer f.close();
    var probe: VisionProbe = .{ .buf = try f.b.allocate(64), .fail_next = true };
    defer f.b.release(probe.buf);
    f.adapter.vision = .{ .ctx = &probe, .encode = VisionProbe.encode, .release = VisionProbe.release };
    const b = f.adapter.backend();
    const image = L.stream.Image{ .pixels = &.{}, .gh = 1, .gw = 1, .at = 2, .tokens = 1, .hash = 1 };
    var failed = try L.Stream.init(a, .{ .id = "bad-image", .prompt = &.{ 1, 2, 3, 4 }, .images = &.{image}, .max_new = 2 });
    defer failed.deinit(a);
    try t.expectError(error.PlantedVisionEncode, b.prefill(&failed));
    try t.expectEqual(@as(usize, 1), probe.releases);
    try t.expect(f.e.healthy());

    var healthy = try L.Stream.init(a, .{ .id = "after-image-error", .prompt = &.{ 1, 2, 3, 4 }, .max_new = 2 });
    defer healthy.deinit(a);
    try b.prefill(&healthy);
    try t.expect(f.e.healthy());
    try t.expectEqual(@as(usize, 4), (try f.adapter.find(&healthy)).slot.?.state.pos);
    b.release(&healthy);
}

test "Qwen4 lanes: image prefill honors an off-grid prompt checkpoint mark" {
    var f = try Fixture.open();
    defer f.close();
    var probe: VisionProbe = .{ .buf = try f.b.allocate(64) };
    defer f.b.release(probe.buf);
    f.adapter.vision = .{ .ctx = &probe, .encode = VisionProbe.encode, .release = VisionProbe.release };
    const Hook = struct {
        calls: usize = 0,
        at: u32 = 0,
        fn save(ctx: *anyopaque, _: *L.Stream, at: u32) void {
            const h: *@This() = @ptrCast(@alignCast(ctx));
            h.calls += 1;
            h.at = at;
        }
    };
    var hook: Hook = .{};
    const image = L.stream.Image{ .pixels = &.{}, .gh = 1, .gw = 1, .at = 5, .tokens = 2, .hash = 2 };
    var stream = try L.Stream.init(a, .{
        .id = "image-mark",
        .prompt = &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 },
        .images = &.{image},
        .max_new = 2,
        .reuse = .{ .marks = &.{3}, .hook = .{ .ptr = &hook, .at = Hook.save } },
    });
    defer stream.deinit(a);
    const b = f.adapter.backend();
    try b.prefill(&stream);
    try t.expectEqual(@as(usize, 1), hook.calls);
    try t.expectEqual(@as(u32, 3), hook.at);
    b.release(&stream);
}

test "Qwen4 lanes: shared verify, prefix rejection, stale handles and cold-cut prompt hooks use the actual native owner" {
    var f = try Fixture.open();
    defer f.close();
    const b = f.adapter.backend();
    var left = try L.Stream.init(a, .{ .id = "left", .prompt = &.{ 1, 2, 3, 4, 5, 6 }, .chunks = &.{3}, .max_new = 10 });
    defer left.deinit(a);
    var right = try L.Stream.init(a, .{ .id = "right", .prompt = &.{ 7, 8 }, .max_new = 10 });
    defer right.deinit(a);
    try t.expect(!try b.vtable.prefill_step.?(b.ptr, &left, 0));
    try t.expectEqual(@as(u32, 3), left.fill_at.load(.acquire));
    try t.expect(try b.vtable.prefill_step.?(b.ptr, &left, 0));
    try b.prefill(&right);
    try t.expectEqualSlices(u32, if (E.Gpu.kind == .metal) &.{ 3, 3 } else &.{}, left.prefill_widths.items);
    try t.expectEqualSlices(u32, if (E.Gpu.kind == .metal) &.{2} else &.{}, right.prefill_widths.items);
    const lh = try b.first(&left, 6);
    const rh = try b.first(&right, 2);
    try t.expect(lh != rh);
    try t.expectEqual(@as(u32, 0), try b.read(lh));
    try t.expectEqual(@as(u32, 0), try b.read(rh));
    const windows = [_]L.backend.Window{ .{ .stream = &left, .pending = 1, .held = 0, .tokens = &.{ 2, 3 }, .parents = null, .positions = &.{ 7, 8, 9 } }, .{ .stream = &right, .pending = 7, .held = 0, .tokens = &.{}, .parents = null, .positions = &.{3} } };
    var sample0: [3]u32 = undefined;
    var sample1: [1]u32 = undefined;
    var drafts0: [2]u32 = undefined;
    var drafts1: [0]u32 = .{};
    var verified = [_]L.backend.Verified{ .{ .sampled = &sample0, .drafts = &drafts0 }, .{ .sampled = &sample1, .drafts = &drafts1 } };
    const begins = f.e.gpu.begins;
    var bad = windows;
    bad[1].positions = &.{99};
    try t.expectError(error.Qwen4DrawPosition, b.verify(&bad, &verified));
    try t.expectEqual(begins, f.e.gpu.begins);
    try t.expect(!f.b.saw_verify_projection);
    try b.verify(&windows, &verified);
    try t.expectEqual(E.Gpu.kind == .cuda, f.b.saw_verify_projection);
    try t.expect(!f.b.verify_projection);
    try t.expectEqualSlices(u32, if (E.Gpu.kind == .metal) &.{ 3, 3 } else &.{}, left.prefill_widths.items);
    try t.expectEqualSlices(u32, if (E.Gpu.kind == .metal) &.{2} else &.{}, right.prefill_widths.items);
    try t.expectEqual(@as(usize, 4), f.e.gpu.project_rows);
    try t.expectEqualSlices(u32, &.{ 2, 3 }, &drafts0);
    try t.expectEqualSlices(u32, &.{ 0, 0, 0 }, &sample0);
    try t.expectError(error.Qwen4KeepPath, b.keep(&windows, &.{ &.{ 0, 2 }, &.{0} }));
    try b.keep(&windows, &.{ &.{ 0, 1 }, &.{0} });
    try t.expectEqual(@as(usize, 8), (try f.adapter.find(&left)).slot.?.state.pos);
    b.release(&left);
    try t.expectError(error.Qwen4StaleDrawHandle, b.read(lh));
    try t.expectEqual(@as(u32, 0), try b.read(rh));
    b.release(&right);
}
test "Qwen4 lanes: mixed verify uses the total row count and clears the scope on error" {
    const Case = struct { total: usize, fail: bool = false };
    for ([_]Case{ .{ .total = 8 }, .{ .total = 9 }, .{ .total = 16 }, .{ .total = 17 }, .{ .total = 9, .fail = true } }) |case| {
        const total = case.total;
        var f = try Fixture.openWindow(16);
        defer f.close();
        const b = f.adapter.backend();
        const prompt: [9]u32 = @splat(1);
        var left = try L.Stream.init(a, .{ .id = "left", .prompt = &prompt, .max_new = 20 });
        defer left.deinit(a);
        var right = try L.Stream.init(a, .{ .id = "right", .prompt = &prompt, .max_new = 20 });
        defer right.deinit(a);
        try b.prefill(&left);
        defer b.release(&left);
        try b.prefill(&right);
        defer b.release(&right);
        try t.expect(!f.b.saw_verify_projection);

        const n = @min(8, total - 1);
        const tokens: [8]u32 = @splat(2);
        const positions = [_]u64{ 10, 11, 12, 13, 14, 15, 16, 17, 18 };
        const windows = [_]L.backend.Window{
            .{ .stream = &left, .pending = 1, .held = 0, .tokens = tokens[0 .. n - 1], .parents = null, .positions = positions[0..n] },
            .{ .stream = &right, .pending = 1, .held = 0, .tokens = tokens[0 .. total - n - 1], .parents = null, .positions = positions[0 .. total - n] },
        };
        var sampled: [17]u32 = undefined;
        var drafts: [15]u32 = undefined;
        var verified = [_]L.backend.Verified{
            .{ .sampled = sampled[0..n], .drafts = drafts[0 .. n - 1] },
            .{ .sampled = sampled[n..total], .drafts = drafts[n - 1 .. total - 2] },
        };
        if (case.fail) {
            f.e.gpu.fail_rows = total;
            try t.expectError(error.PlantedProjection, b.verify(&windows, &verified));
        } else {
            try b.verify(&windows, &verified);
        }
        try t.expectEqual(E.Gpu.kind == .cuda and total <= 16, f.b.saw_verify_projection);
        try t.expect(!f.b.verify_projection);
    }
}
test "Qwen4 lanes: kept full-prompt logits resume without replay and cancelled fills keep only completed rows" {
    var f = try Fixture.open();
    defer f.close();
    const b = f.adapter.backend();
    var source = try L.Stream.init(a, .{ .id = "source", .prompt = &.{ 1, 2, 3, 4, 5 }, .max_new = 8 });
    defer source.deinit(a);
    try b.prefill(&source);
    const lane = try f.adapter.find(&source);
    var snap = try A.Snap.open(a, &lane.slot.?.state, f.adapter.key, std.math.maxInt(u64));
    defer snap.close() catch unreachable;
    try snap.captureWithLogits(&lane.slot.?.state, f.adapter.key, f.adapter.last(lane));
    b.release(&source);
    const begins = f.e.gpu.begins;
    var resumed = try L.Stream.init(a, .{ .id = "resume", .prompt = &.{ 1, 2, 3, 4, 5 }, .max_new = 8, .reuse = .{ .at = 5, .saved = &snap } });
    defer resumed.deinit(a);
    try b.prefill(&resumed);
    try t.expectEqual(@as(u32, 5), resumed.cached);
    try t.expectEqual(begins + 1, f.e.gpu.begins);
    try t.expectEqual(@as(u32, 0), try b.read(try b.first(&resumed, 5)));
    b.release(&resumed);
    const Hook = struct {
        at: u32 = 0,
        pub fn save(p: *anyopaque, _: *L.Stream, at: u32) void {
            const h: *@This() = @ptrCast(@alignCast(p));
            h.at = at;
        }
    };
    var hook: Hook = .{};
    var cancelled = try L.Stream.init(a, .{ .id = "cancelled", .prompt = &.{ 1, 2, 3, 4, 5, 6, 7, 8 }, .max_new = 8, .reuse = .{ .hook = .{ .ptr = &hook, .at = Hook.save } } });
    defer cancelled.deinit(a);
    try t.expect(!try b.vtable.prefill_step.?(b.ptr, &cancelled, 0));
    const submitted = f.e.gpu.submits;
    try b.vtable.cancel_prefill.?(b.ptr, &cancelled);
    try t.expectEqual(@as(u32, 4), hook.at);
    try t.expectEqual(submitted, f.e.gpu.submits);
    b.release(&cancelled);
}
test "Qwen4 lanes: shared lane core drives copied proposals and plain streams through one backend" {
    var f = try Fixture.open();
    defer f.close();
    const b = f.adapter.backend();
    var config = try L.Config.init(a, f.adapter.facts(), 4, 3);
    defer config.deinit(a);
    config.timed = false;
    var clock: L.backend.WallClock = .{ .io = std.testing.io };
    var core = L.Engine.init(a, &config, b, clock.clock());
    defer core.deinit();
    const Proposal = struct {
        fn give(_: *anyopaque, _: []const u32, max: i64) ![]const u32 {
            const ids = &[_]u32{ 0, 0, 0 };
            return ids[0..@intCast(@max(0, @min(max, ids.len)))];
        }
        fn matched(_: *anyopaque) i64 {
            return 32;
        }
    };
    var proposer_id: u8 = 0;
    const proposer: L.proposer.Proposer = .{ .ptr = &proposer_id, .vtable = &.{ .propose = Proposal.give, .last_match = Proposal.matched, .priced = true } };
    var drafted = try L.Stream.init(a, .{ .id = "drafted", .prompt = &.{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 }, .max_new = 8, .drafts = true, .proposer = proposer });
    defer drafted.deinit(a);
    var plain = try L.Stream.init(a, .{ .id = "plain", .prompt = &.{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 }, .max_new = 8, .drafts = false });
    defer plain.deinit(a);
    try core.addStream(&drafted);
    try core.addStream(&plain);
    var steps: usize = 0;
    while (core.activeCount() > 0) {
        try t.expect(steps < 16);
        try core.step();
        steps += 1;
    }
    try t.expectEqualSlices(u32, plain.emitted(), drafted.emitted());
    try t.expectEqual(@as(usize, 8), drafted.emitted().len);
    try t.expect(drafted.drafted > 0);
}

test "Qwen4 lanes: yielded warm fills stop before the next chunk and keep completed rows" {
    var f = try Fixture.open();
    defer f.close();
    const b = f.adapter.backend();
    const Yield = struct {
        checks: usize = 0,
        fn check(ptr: *anyopaque) bool {
            const y: *@This() = @ptrCast(@alignCast(ptr));
            y.checks += 1;
            return y.checks > 1;
        }
    };
    const Hook = struct {
        at: u32 = 0,
        pub fn save(p: *anyopaque, _: *L.Stream, at: u32) void {
            const h: *@This() = @ptrCast(@alignCast(p));
            h.at = at;
        }
    };
    var yield: Yield = .{};
    var hook: Hook = .{};
    var warm = try L.Stream.init(a, .{
        .id = "warm",
        .prompt = &.{ 1, 2, 3, 4, 5, 6, 7, 8 },
        .max_new = 0,
        .yield_check = .{ .ptr = &yield, .check = Yield.check },
        .reuse = .{ .hook = .{ .ptr = &hook, .at = Hook.save } },
    });
    defer warm.deinit(a);
    try t.expectError(error.Yielded, b.prefill(&warm));
    try t.expectEqual(@as(u32, 4), hook.at);
    try t.expectEqual(@as(usize, 1), f.e.gpu.submits);
    b.release(&warm);
    var fg = try L.Stream.init(a, .{ .id = "fg", .prompt = &.{ 1, 2, 3, 4 }, .max_new = 4 });
    defer fg.deinit(a);
    try b.prefill(&fg);
    b.release(&fg);
}

test "Qwen4 lanes: yielded or cancelled warm stream returns before acquire and snapshot restore" {
    const Api = @import("core").api;
    const Hooks = @import("lane_snapshots.zig").Hooks(A, Api.prompt_cache);
    var f = try Fixture.open();
    defer f.close();
    const b = f.adapter.backend();
    var seed = try L.Stream.init(a, .{ .id = "seed", .prompt = &.{ 1, 2, 3, 4 }, .max_new = 4 });
    defer seed.deinit(a);
    try b.prefill(&seed);
    var hooks: Hooks = .{ .adapter = f.adapter };
    defer hooks.reclaimDrained();
    const family = hooks.snapshots();
    const saved = try family.vtable.save(family.ptr, &seed, 4);
    defer family.vtable.drop(family.ptr, saved);
    b.release(&seed);

    const Always = struct {
        fn yes(_: *anyopaque) bool {
            return true;
        }
    };
    var dummy: u8 = 0;
    const submits_before = f.e.gpu.submits;
    const copies_before = f.b.copies;

    var yielded = try L.Stream.init(a, .{
        .id = "warm-yield-first",
        .prompt = &.{ 1, 2, 3, 4, 5, 6 },
        .max_new = 0,
        .yield_check = .{ .ptr = &dummy, .check = Always.yes },
        .reuse = .{ .saved = saved, .at = 4 },
    });
    defer yielded.deinit(a);
    try t.expectError(error.Yielded, b.prefill(&yielded));
    try t.expectError(error.Qwen4ForeignStream, f.adapter.find(&yielded));
    try t.expectEqual(submits_before, f.e.gpu.submits);
    try t.expectEqual(copies_before, f.b.copies);
    b.release(&yielded);

    var cancelled = try L.Stream.init(a, .{
        .id = "warm-cancel-first",
        .prompt = &.{ 1, 2, 3, 4, 5, 6 },
        .max_new = 0,
        .cancel_check = .{ .ptr = &dummy, .check = Always.yes },
        .reuse = .{ .saved = saved, .at = 4 },
    });
    defer cancelled.deinit(a);
    try t.expectError(error.Cancelled, b.prefill(&cancelled));
    try t.expectError(error.Qwen4ForeignStream, f.adapter.find(&cancelled));
    try t.expectEqual(submits_before, f.e.gpu.submits);
    try t.expectEqual(copies_before, f.b.copies);
    b.release(&cancelled);
}

const DecisionProbe = struct {
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    const info: L.readout.Info = .{ .max_rows = 64, .max_questions = 1, .max_options = 2 };
    const answer = [_]u16{ 0x3f80, 0xbf80 };
    opens: usize = 0,
    closes: usize = 0,
    finishes: usize = 0,
    deinits: usize = 0,
    widths: [prompt.len]usize = undefined,
    pieces: usize = 0,
    seen: usize = 0,
    fail_second: bool = false,
    borrowed_rows: ?Tensor = null,
    saves: usize = 0,

    fn spec(out: []u16) L.readout.Spec {
        return .{ .question_spans = &.{.{ 0, 2 }}, .question_types = &.{1}, .option_spans = &.{ .{ 2, 6 }, .{ 6, 9 } }, .option_question = &.{ 0, 0 }, .logits = out };
    }
    fn joint(p: *DecisionProbe) A.Joint {
        return .{ .ptr = p, .info = info, .open = open, .consume = consume, .finish = finish, .close = close, .deinit = deinit };
    }
    fn from(ptr: *anyopaque) *DecisionProbe {
        return @ptrCast(@alignCast(ptr));
    }
    fn open(ptr: *anyopaque, request: *const L.readout.Spec, ids: []const u32, vision: ?E.State.Vision, rows_out: *?*const Tensor) !*anyopaque {
        const p = from(ptr);
        try t.expect(vision == null);
        try request.validate(info, ids, 64);
        try t.expectEqualSlices(u32, &prompt, ids);
        try t.expectEqual(p.opens, p.closes);
        try t.expect(rows_out.* == null);
        if (p.borrowed_rows) |*rows| rows_out.* = rows;
        p.opens += 1;
        p.seen = 0;
        p.pieces = 0;
        return @ptrCast(&p.seen);
    }
    fn consume(ptr: *anyopaque, state: *anyopaque, rows: Tensor, start: usize, count: usize) !void {
        const p = from(ptr);
        try t.expectEqual(count, rows.rows);
        try t.expect(rows.kind == .bf16 and rows.width == 256);
        if (p.borrowed_rows) |full| {
            try t.expect(rows.buffer.ptr == full.buffer.ptr);
            try t.expectEqual(full.offset + start * 256 * 2, rows.offset);
            try t.expectEqual(count * 256 * 2, rows.allocation_bytes);
        }
        try t.expect(state == @as(*anyopaque, &p.seen));
        try t.expectEqual(p.seen, start);
        if (p.fail_second and p.pieces == 1) return error.PlantedConsume;
        p.widths[p.pieces] = count;
        p.pieces += 1;
        p.seen += count;
    }
    fn finish(ptr: *anyopaque, state: *anyopaque, out: []u16) !void {
        const p = from(ptr);
        try t.expect(state == @as(*anyopaque, &p.seen));
        try t.expectEqual(prompt.len, p.seen);
        @memcpy(out, &answer);
        p.finishes += 1;
    }
    fn close(ptr: *anyopaque, state: *anyopaque) void {
        const p = from(ptr);
        std.debug.assert(state == @as(*anyopaque, &p.seen));
        p.closes += 1;
    }
    fn deinit(ptr: *anyopaque) void {
        from(ptr).deinits += 1;
    }
    fn cancelled(_: *anyopaque) bool {
        return true;
    }
    fn save(ptr: *anyopaque, _: *L.Stream, _: u32) void {
        from(ptr).saves += 1;
    }
};

test "Qwen4 decisions: a saved generation prefix cannot skip hidden rows across chunk and span boundaries" {
    var probe: DecisionProbe = .{};
    {
        var f = try Fixture.open();
        defer f.close();
        const b = f.adapter.backend();
        var source = try L.Stream.init(a, .{ .id = "prefix", .prompt = DecisionProbe.prompt[0..4], .max_new = 1 });
        defer source.deinit(a);
        try b.prefill(&source);
        const lane = try f.adapter.find(&source);
        var snap = try A.Snap.open(a, &lane.slot.?.state, f.adapter.key, std.math.maxInt(u64));
        defer snap.close() catch unreachable;
        try snap.captureWithLogits(&lane.slot.?.state, f.adapter.key, f.adapter.last(lane));
        b.release(&source);

        f.adapter.joint = probe.joint();
        var out = [_]u16{ 0, 0 };
        const request = DecisionProbe.spec(&out);
        var s = try L.Stream.init(a, .{
            .id = "decision",
            .prompt = &DecisionProbe.prompt,
            .max_new = 0,
            .readout = &request,
            .chunks = &.{ 1, 8 },
            .reuse = .{ .at = 4, .saved = &snap },
        });
        defer s.deinit(a);
        try t.expect(!try b.vtable.prefill_step.?(b.ptr, &s, 0));
        try t.expectEqual(@as(u32, 0), s.cached);
        try t.expectEqual(@as(u32, 1), s.fill_at.load(.acquire));
        try t.expectError(error.IncompleteReadout, b.vtable.readout_finish.?(b.ptr, &s, &out));
        try b.prefill(&s);
        try t.expectEqualSlices(usize, &.{ 1, 4, 3, 1 }, probe.widths[0..probe.pieces]);
        try t.expectError(error.Qwen4FirstPosition, b.first(&s, DecisionProbe.prompt.len));
        try t.expectEqual(@as(usize, 0), f.d.calls);
        try b.vtable.readout_finish.?(b.ptr, &s, &out);
        try t.expectEqualSlices(u16, &DecisionProbe.answer, &out);
        try t.expectEqual(@as(usize, 0), probe.closes);
        b.release(&s);
        try t.expectEqual(@as(usize, 1), probe.closes);
    }
    try t.expectEqual(@as(usize, 1), probe.opens);
    try t.expectEqual(@as(usize, 1), probe.finishes);
    try t.expectEqual(@as(usize, 1), probe.deinits);
}

test "Qwen4 decisions: cancellation and consume failure release the readout once before lane reuse" {
    try exerciseReadoutRetry(false);
}

test "Qwen4 decisions: borrowed rows retain ordered slices, cancellation and release" {
    try exerciseReadoutRetry(true);
}

fn exerciseReadoutRetry(borrowed: bool) !void {
    var probe: DecisionProbe = .{};
    var f = try Fixture.open();
    defer f.close();
    f.adapter.joint = probe.joint();
    if (borrowed) {
        const rows = try f.e.scratch.take(DecisionProbe.prompt.len + 1, 256, .bf16);
        probe.borrowed_rows = try rows.subRows(1, DecisionProbe.prompt.len);
    }
    const b = f.adapter.backend();
    for (0..3) |i| {
        var out = [_]u16{ 0, 0 };
        const request = DecisionProbe.spec(&out);
        var s = try L.Stream.init(a, .{
            .id = "retry",
            .prompt = &DecisionProbe.prompt,
            .max_new = 0,
            .readout = &request,
            .reuse = .{ .marks = &.{ 2, 4 }, .hook = .{ .ptr = &probe, .at = DecisionProbe.save } },
        });
        defer s.deinit(a);
        probe.fail_second = i == 1;
        try t.expect(!try b.vtable.prefill_step.?(b.ptr, &s, 0));
        try t.expectEqual(@as(usize, 4), probe.seen);
        if (i == 0) s.cancel_check = .{ .ptr = &probe, .check = DecisionProbe.cancelled };
        if (i < 2) {
            try t.expectError(if (i == 0) error.Cancelled else error.PlantedConsume, b.prefill(&s));
            if (i == 0) try b.vtable.cancel_prefill.?(b.ptr, &s);
            try t.expectEqual(@as(u32, 4), s.fill_at.load(.acquire));
            try t.expectEqual(@as(usize, 0), probe.finishes);
            try t.expectEqualSlices(u16, &.{ 0, 0 }, &out);
        } else {
            try b.prefill(&s);
            try t.expectEqual(@as(u32, DecisionProbe.prompt.len), s.fill_at.load(.acquire));
            try b.vtable.readout_finish.?(b.ptr, &s, &out);
            try t.expectEqualSlices(usize, &.{ 4, 4, 1 }, probe.widths[0..probe.pieces]);
            try t.expectEqualSlices(u16, &DecisionProbe.answer, &out);
        }
        b.release(&s);
        try t.expectError(error.Qwen4ForeignStream, f.adapter.find(&s));
        try t.expectEqual(i + 1, probe.closes);
        try t.expect(f.e.healthy());
    }
    try t.expectEqual(@as(usize, 3), probe.opens);
    try t.expectEqual(@as(usize, 1), probe.finishes);
    try t.expectEqual(@as(usize, 0), probe.saves);
    if (borrowed) try t.expectEqual(@as(usize, 0), f.e.gpu.submits);
}
