//! The lane host under a family round planner: prompt pieces, failed piece runs, learning, refusal.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const LaneHost = @import("lane_host.zig").LaneHost;
const Memory = api.Memory;
const Reason = api.Reason;
const Id = api.Id;
const Event = api.Event;
const Request = api.Request;
const Engine = api.Engine;
const FakeLearner = @import("lane_host_test.zig").FakeLearner;
const LearnBox = @import("lane_host_test.zig").LearnBox;

test "more than sixteen planned pieces retain their job until its final" {
    const gpa = std.testing.allocator;
    var costs: [16]lanes.config.Cost = undefined;
    for (&costs, 1..) |*c, w| c.* = .{ .width = @intCast(w), .ms = 5.0 + 0.8 * @as(f64, @floatFromInt(w)) };
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 16, .gpu_tokens = true, .mtp = true, .speculate = true, .speculate_early = false, .drafts = 4, .window_costs = &costs, .mtp_step_ms = 0.5, .hidden_rows = true, .batch_rows = 32, .max_streams = 8, .draft_streams = true, .join_tail = true, .piece_runs = true }, 16, 15);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.runBackend(), clock.clock());
    defer core.deinit();
    // jobs on the page allocator: a freed job is unmapped, so reading one faults (the testing allocator hides it)
    var host = LaneHost.init(std.heap.page_allocator, std.testing.io, &core, .{ .lanes = 4 });
    // every admitted prompt's rows in one piece and its final in the same round (as for short prompts)
    const Plan = struct {
        const Seq = struct { key: usize, n: u64, done: bool = false };
        seqs: std.ArrayList(Seq) = .empty,
        fn self(ctx: *anyopaque) *@This() {
            return @ptrCast(@alignCast(ctx));
        }
        fn beginAdmit(_: *anyopaque) void {}
        fn admit(ctx: *anyopaque, ask: api.Rounds.Ask, _: *[]const u8) api.Rounds.Verdict {
            self(ctx).seqs.append(gpa, .{ .key = ask.key, .n = ask.prompt.len }) catch return .refuse;
            return .admit;
        }
        fn admitted(_: *anyopaque) anyerror!void {}
        fn arm(_: *anyopaque, _: usize) void {}
        fn began(_: *anyopaque, _: usize, _: bool) void {}
        fn plan(ctx: *anyopaque, pieces: *std.ArrayList(api.Rounds.Piece), finals: *std.ArrayList(usize)) anyerror!void {
            pieces.clearRetainingCapacity();
            finals.clearRetainingCapacity();
            for (self(ctx).seqs.items) |*x| if (!x.done) {
                // the host's lists: its allocator (it frees them)
                for (0..x.n - 1) |row| try pieces.append(std.heap.page_allocator, .{ .key = x.key, .start = row, .end = row + 1, .save = false });
                try finals.append(std.heap.page_allocator, x.key);
                x.done = true;
            };
        }
        fn left(ctx: *anyopaque, key: usize) void {
            const p = self(ctx);
            for (p.seqs.items, 0..) |x, i| if (x.key == key) {
                _ = p.seqs.orderedRemove(i);
                return;
            };
        }
        fn after(_: *anyopaque, _: f64, _: f64) void {}
    };
    var pl: Plan = .{};
    defer pl.seqs.deinit(gpa);
    host.rounds = .{ .ctx = &pl, .vtable = &.{ .begin_admit = Plan.beginAdmit, .admit = Plan.admit, .admitted = Plan.admitted, .arm = Plan.arm, .began = Plan.began, .plan = Plan.plan, .left = Plan.left, .after = Plan.after } };
    const Box = struct {
        mutex: std.Io.Mutex = .init,
        tokens: usize = 0,
        done: ?Reason = null,
        fn event(ctx: *anyopaque, _: Id, e: *const Event) void {
            const b: *@This() = @ptrCast(@alignCast(ctx));
            b.mutex.lockUncancelable(std.testing.io);
            defer b.mutex.unlock(std.testing.io);
            switch (e.*) {
                .tokens => |t| b.tokens += t.len,
                .finished => |f| b.done = f.reason,
                else => {},
            }
        }
        fn wait(b: *@This()) Reason {
            while (true) {
                b.mutex.lockUncancelable(std.testing.io);
                const d = b.done;
                b.mutex.unlock(std.testing.io);
                if (d) |r| return r;
                std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
            }
        }
    };
    const p1: [18]u32 = @splat(3);
    const p2 = [_]u32{ 2, 7, 1, 8, 2, 8 };
    var b1: Box = .{};
    var b2: Box = .{};
    var b3: Box = .{};
    const r1: Request = .{ .prompt = &p1, .max_tokens = 12 };
    const r2: Request = .{ .prompt = &p2, .max_tokens = 12 };
    const e = host.engine();
    // The first request alone needs seventeen pieces before its final.
    try e.submit(1, &r1, .{ .ctx = &b1, .event = Box.event });
    try e.submit(2, &r2, .{ .ctx = &b2, .event = Box.event });
    try host.start();
    defer host.stop();
    try std.testing.expectEqual(Reason.length, b1.wait());
    try std.testing.expectEqual(Reason.length, b2.wait());
    try std.testing.expectEqual(@as(usize, 2), target.joins);
    // the host serves the next request
    try e.submit(3, &r1, .{ .ctx = &b3, .event = Box.event });
    try std.testing.expectEqual(Reason.length, b3.wait());
    try std.testing.expectEqual(@as(usize, 12), b3.tokens);
    try std.testing.expectEqual(@as(usize, 4), target.runs);
}

test "halt transfers queued and admitted jobs when every subsequent allocation fails" {
    const log_level = std.testing.log_level;
    std.testing.log_level = .err;
    defer std.testing.log_level = log_level;
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.pieceBackend(), clock.clock());
    defer core.deinit();
    var failing = std.testing.FailingAllocator.init(gpa, .{});
    var host = LaneHost.init(failing.allocator(), std.testing.io, &core, .{ .lanes = 2 });
    defer host.stop();
    const Box = struct {
        finished: usize = 0,
        fn event(ctx: *anyopaque, _: Id, e: *const Event) void {
            const b: *@This() = @ptrCast(@alignCast(ctx));
            if (e.* == .finished and e.finished.reason == .failed) b.finished += 1;
        }
    };
    var box: Box = .{};
    const request: Request = .{ .prompt = &.{ 1, 2, 3 }, .max_tokens = 2 };
    const engine = host.engine();
    try engine.submit(1, &request, .{ .ctx = &box, .event = Box.event });
    try engine.submit(2, &request, .{ .ctx = &box, .event = Box.event });
    try host.admitted.append(host.gpa, host.queued.pop().?);
    failing.fail_index = failing.alloc_index;
    host.closing.store(true, .release);
    @import("lane_halt.zig").haltAll(&host, "drain deadline");
    try std.testing.expectEqual(@as(usize, 2), box.finished);
    try std.testing.expectEqual(@as(usize, 0), host.queued.items.len + host.admitted.items.len);
}

test "failed repeated pieces drop their job once and skip its remaining batches" {
    const gpa = std.testing.allocator;
    var costs: [16]lanes.config.Cost = undefined;
    for (&costs, 1..) |*c, w| c.* = .{ .width = @intCast(w), .ms = 5.0 + 0.8 * @as(f64, @floatFromInt(w)) };
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 16, .gpu_tokens = true, .mtp = true, .speculate = true, .speculate_early = false, .drafts = 4, .window_costs = &costs, .mtp_step_ms = 0.5, .hidden_rows = true, .batch_rows = 32, .max_streams = 8, .draft_streams = true, .join_tail = true, .piece_runs = true }, 16, 15);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa, .fail_runs = 1 };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.runBackend(), clock.clock());
    defer core.deinit();
    // jobs on the page allocator: a freed job is unmapped, so reading one faults (the testing allocator hides it)
    var host = LaneHost.init(std.heap.page_allocator, std.testing.io, &core, .{ .lanes = 4 });
    // every admitted prompt's rows in one piece and its final in the same round (as for short prompts)
    const Plan = struct {
        const Seq = struct { key: usize, n: u64, done: bool = false };
        seqs: std.ArrayList(Seq) = .empty,
        fn self(ctx: *anyopaque) *@This() {
            return @ptrCast(@alignCast(ctx));
        }
        fn beginAdmit(_: *anyopaque) void {}
        fn admit(ctx: *anyopaque, ask: api.Rounds.Ask, _: *[]const u8) api.Rounds.Verdict {
            self(ctx).seqs.append(gpa, .{ .key = ask.key, .n = ask.prompt.len }) catch return .refuse;
            return .admit;
        }
        fn admitted(_: *anyopaque) anyerror!void {}
        fn arm(_: *anyopaque, _: usize) void {}
        fn began(_: *anyopaque, _: usize, _: bool) void {}
        fn plan(ctx: *anyopaque, pieces: *std.ArrayList(api.Rounds.Piece), finals: *std.ArrayList(usize)) anyerror!void {
            pieces.clearRetainingCapacity();
            finals.clearRetainingCapacity();
            for (self(ctx).seqs.items) |*x| if (!x.done) {
                // the host's lists: its allocator (it frees them)
                for (0..x.n - 1) |row| try pieces.append(std.heap.page_allocator, .{ .key = x.key, .start = row, .end = row + 1, .save = false });
                try finals.append(std.heap.page_allocator, x.key);
                x.done = true;
            };
        }
        fn left(ctx: *anyopaque, key: usize) void {
            const p = self(ctx);
            for (p.seqs.items, 0..) |x, i| if (x.key == key) {
                _ = p.seqs.orderedRemove(i);
                return;
            };
        }
        fn after(_: *anyopaque, _: f64, _: f64) void {}
    };
    var pl: Plan = .{};
    defer pl.seqs.deinit(gpa);
    host.rounds = .{ .ctx = &pl, .vtable = &.{ .begin_admit = Plan.beginAdmit, .admit = Plan.admit, .admitted = Plan.admitted, .arm = Plan.arm, .began = Plan.began, .plan = Plan.plan, .left = Plan.left, .after = Plan.after } };
    const Box = struct {
        mutex: std.Io.Mutex = .init,
        tokens: usize = 0,
        done: ?Reason = null,
        fn event(ctx: *anyopaque, _: Id, e: *const Event) void {
            const b: *@This() = @ptrCast(@alignCast(ctx));
            b.mutex.lockUncancelable(std.testing.io);
            defer b.mutex.unlock(std.testing.io);
            switch (e.*) {
                .tokens => |t| b.tokens += t.len,
                .finished => |f| b.done = f.reason,
                else => {},
            }
        }
        fn wait(b: *@This()) Reason {
            while (true) {
                b.mutex.lockUncancelable(std.testing.io);
                const d = b.done;
                b.mutex.unlock(std.testing.io);
                if (d) |r| return r;
                std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
            }
        }
    };
    const p1: [18]u32 = @splat(3);
    const p2 = [_]u32{ 2, 7, 1, 8, 2, 8 };
    var b1: Box = .{};
    var b2: Box = .{};
    var b3: Box = .{};
    const r1: Request = .{ .prompt = &p1, .max_tokens = 12 };
    const r2: Request = .{ .prompt = &p2, .max_tokens = 12 };
    const e = host.engine();
    // The first request alone needs seventeen pieces before its final.
    try e.submit(1, &r1, .{ .ctx = &b1, .event = Box.event });
    try e.submit(2, &r2, .{ .ctx = &b2, .event = Box.event });
    try host.start();
    defer host.stop();
    try std.testing.expectEqual(Reason.failed, b1.wait());
    try std.testing.expectEqual(Reason.length, b2.wait());
    try std.testing.expectEqual(@as(usize, 1), target.joins);
    // the host serves the next request
    try e.submit(3, &r1, .{ .ctx = &b3, .event = Box.event });
    try std.testing.expectEqual(Reason.length, b3.wait());
    try std.testing.expectEqual(@as(usize, 12), b3.tokens);
    try std.testing.expectEqual(@as(usize, 3), target.runs);
}

const EarlyDeliverTag = enum { deliver_a, done_a, finish_call, deliver_b, done_b };

const EarlyDeliverHarness = struct {
    const Trace = struct {
        gpa: std.mem.Allocator,
        items: std.ArrayList(EarlyDeliverTag) = .empty,
        fn push(self: *@This(), tag: EarlyDeliverTag) void {
            self.items.append(self.gpa, tag) catch unreachable;
        }
    };
    const Wrap = struct {
        inner: lanes.backend.Backend,
        trace: *Trace,
        fn backend(w: *@This()) lanes.backend.Backend {
            var b = w.inner;
            b.ptr = w;
            b.vtable = &vtable;
            return b;
        }
        const vtable: lanes.backend.Backend.VTable = .{
            .prefill = prefill,
            .first = first,
            .queue = queue,
            .read = read,
            .verify = verify,
            .keep = keep,
            .draft = draft,
            .release = release,
            .begin = begin,
            .piece = piece,
            .finish = finish,
            .join = join,
            .pieces = pieces,
        };
        fn self_(ptr: *anyopaque) *@This() {
            return @ptrCast(@alignCast(ptr));
        }
        fn prefill(p_: *anyopaque, s: *lanes.Stream) anyerror!void {
            const w = self_(p_);
            return w.inner.vtable.prefill(w.inner.ptr, s);
        }
        fn first(p_: *anyopaque, s: *lanes.Stream, pos: u64) anyerror!u64 {
            const w = self_(p_);
            return w.inner.vtable.first(w.inner.ptr, s, pos);
        }
        fn queue(p_: *anyopaque, s: *lanes.Stream, f: lanes.backend.Feed, pos: u64) anyerror!u64 {
            const w = self_(p_);
            return w.inner.vtable.queue(w.inner.ptr, s, f, pos);
        }
        fn read(p_: *anyopaque, h_: u64) anyerror!u32 {
            const w = self_(p_);
            return w.inner.vtable.read(w.inner.ptr, h_);
        }
        fn verify(p_: *anyopaque, ws: []const lanes.backend.Window, out: []lanes.backend.Verified) anyerror!void {
            const w = self_(p_);
            return w.inner.vtable.verify(w.inner.ptr, ws, out);
        }
        fn keep(p_: *anyopaque, ws: []const lanes.backend.Window, ps: []const []const u32) anyerror!void {
            const w = self_(p_);
            return w.inner.vtable.keep(w.inner.ptr, ws, ps);
        }
        fn draft(p_: *anyopaque, rs: []const lanes.backend.DraftRequest) anyerror!void {
            const w = self_(p_);
            return w.inner.vtable.draft(w.inner.ptr, rs);
        }
        fn release(p_: *anyopaque, s: *lanes.Stream) void {
            const w = self_(p_);
            w.inner.vtable.release(w.inner.ptr, s);
        }
        fn begin(p_: *anyopaque, s: *lanes.Stream) anyerror!lanes.backend.Backend.Begun {
            const w = self_(p_);
            return w.inner.vtable.begin.?(w.inner.ptr, s);
        }
        fn piece(p_: *anyopaque, s: *lanes.Stream, a: u64, b: u64, sv: bool) anyerror!void {
            const w = self_(p_);
            return w.inner.vtable.piece.?(w.inner.ptr, s, a, b, sv);
        }
        fn join(p_: *anyopaque, s: *lanes.Stream) anyerror!bool {
            const w = self_(p_);
            return w.inner.vtable.join.?(w.inner.ptr, s);
        }
        fn pieces(p_: *anyopaque, list: []const lanes.backend.Backend.Piece) anyerror!void {
            const w = self_(p_);
            return w.inner.vtable.pieces.?(w.inner.ptr, list);
        }
        fn finish(p_: *anyopaque, s: *lanes.Stream) anyerror!void {
            const w = self_(p_);
            w.trace.push(.finish_call);
            return w.inner.vtable.finish.?(w.inner.ptr, s);
        }
    };
    const Plan = struct {
        const Seq = struct { key: usize, n: u64, done: bool = false };
        gpa: std.mem.Allocator,
        seqs: std.ArrayList(Seq) = .empty,
        left_count: usize = 0,
        fn self_(ctx: *anyopaque) *@This() {
            return @ptrCast(@alignCast(ctx));
        }
        fn beginAdmit(_: *anyopaque) void {}
        fn admit(ctx: *anyopaque, ask: api.Rounds.Ask, _: *[]const u8) api.Rounds.Verdict {
            const pl = self_(ctx);
            pl.seqs.append(pl.gpa, .{ .key = ask.key, .n = ask.prompt.len }) catch return .refuse;
            return .admit;
        }
        fn admitted(_: *anyopaque) anyerror!void {}
        fn arm(_: *anyopaque, _: usize) void {}
        fn began(_: *anyopaque, _: usize, _: bool) void {}
        fn plan(ctx: *anyopaque, pieces_: *std.ArrayList(api.Rounds.Piece), finals: *std.ArrayList(usize)) anyerror!void {
            pieces_.clearRetainingCapacity();
            finals.clearRetainingCapacity();
            for (self_(ctx).seqs.items) |*x| if (!x.done) {
                try pieces_.append(std.heap.page_allocator, .{ .key = x.key, .start = 0, .end = x.n - 1, .save = false });
                try finals.append(std.heap.page_allocator, x.key);
                x.done = true;
            };
        }
        fn left(ctx: *anyopaque, key: usize) void {
            const pl = self_(ctx);
            pl.left_count += 1;
            for (pl.seqs.items, 0..) |x, i| if (x.key == key) {
                _ = pl.seqs.orderedRemove(i);
                return;
            };
        }
        fn after(_: *anyopaque, _: f64, _: f64) void {}
        fn rounds(pl: *@This()) api.Rounds {
            return .{ .ctx = pl, .vtable = &.{ .begin_admit = beginAdmit, .admit = admit, .admitted = admitted, .arm = arm, .began = began, .plan = plan, .left = left, .after = after } };
        }
    };
    const Sink = struct {
        trace: *Trace,
        tok_tag: EarlyDeliverTag,
        done_tag: EarlyDeliverTag,
        tokens: usize = 0,
        done: ?Reason = null,
        fn event(ctx: *anyopaque, _: Id, e: *const Event) void {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            switch (e.*) {
                .tokens => |t| {
                    s.tokens += t.len;
                    s.trace.push(s.tok_tag);
                },
                .finished => |f| {
                    s.done = f.reason;
                    s.trace.push(s.done_tag);
                },
                else => {},
            }
        }
    };
};

test "round delivers active decode tokens before running non-join finals" {
    const gpa = std.testing.allocator;
    var costs: [16]lanes.config.Cost = undefined;
    for (&costs, 1..) |*c, w| c.* = .{ .width = @intCast(w), .ms = 5.0 + 0.8 * @as(f64, @floatFromInt(w)) };
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 16, .gpu_tokens = true, .mtp = true, .speculate = true, .speculate_early = false, .drafts = 4, .window_costs = &costs, .mtp_step_ms = 0.5, .hidden_rows = true, .batch_rows = 32, .max_streams = 8, .draft_streams = true, .join_tail = false }, 16, 15);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var trace: EarlyDeliverHarness.Trace = .{ .gpa = gpa };
    defer trace.items.deinit(gpa);
    var wrap: EarlyDeliverHarness.Wrap = .{ .inner = target.runBackend(), .trace = &trace };
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, wrap.backend(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(std.heap.page_allocator, std.testing.io, &core, .{ .lanes = 4 });
    var pl: EarlyDeliverHarness.Plan = .{ .gpa = gpa };
    defer pl.seqs.deinit(gpa);
    host.rounds = pl.rounds();
    defer api.Rounds.Test.close(&host);

    const p_a = [_]u32{ 1, 2, 3, 4 };
    const p_b = [_]u32{ 5, 6, 7, 8 };
    var sa: EarlyDeliverHarness.Sink = .{ .trace = &trace, .tok_tag = .deliver_a, .done_tag = .done_a };
    var sb: EarlyDeliverHarness.Sink = .{ .trace = &trace, .tok_tag = .deliver_b, .done_tag = .done_b };
    const ra: Request = .{ .prompt = &p_a, .max_tokens = 20 };
    const rb: Request = .{ .prompt = &p_b, .max_tokens = 4 };
    const e = host.engine();

    try e.submit(1, &ra, .{ .ctx = &sa, .event = EarlyDeliverHarness.Sink.event });
    try std.testing.expect(api.Rounds.Test.step(&host));
    try std.testing.expectEqual(@as(usize, 1), sa.tokens);

    trace.items.clearRetainingCapacity();
    try e.submit(2, &rb, .{ .ctx = &sb, .event = EarlyDeliverHarness.Sink.event });
    try std.testing.expect(api.Rounds.Test.step(&host));
    try std.testing.expectEqualSlices(EarlyDeliverTag, &.{ .deliver_a, .finish_call, .deliver_b }, trace.items.items);
    try std.testing.expectEqual(@as(usize, 1), sb.tokens);

    while (sa.done == null or sb.done == null) try std.testing.expect(api.Rounds.Test.step(&host));
    try std.testing.expectEqual(Reason.length, sa.done.?);
    try std.testing.expectEqual(Reason.length, sb.done.?);
    try std.testing.expectEqual(@as(usize, 20), sa.tokens);
    try std.testing.expectEqual(@as(usize, 4), sb.tokens);
    try std.testing.expectEqual(@as(usize, 2), pl.left_count);
}

test "finishing decode stream delivers and leaves before non-join final without disturbing finals" {
    const gpa = std.testing.allocator;
    var costs: [16]lanes.config.Cost = undefined;
    for (&costs, 1..) |*c, w| c.* = .{ .width = @intCast(w), .ms = 5.0 + 0.8 * @as(f64, @floatFromInt(w)) };
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 16, .gpu_tokens = true, .mtp = true, .speculate = true, .speculate_early = false, .drafts = 4, .window_costs = &costs, .mtp_step_ms = 0.5, .hidden_rows = true, .batch_rows = 32, .max_streams = 8, .draft_streams = true, .join_tail = false }, 16, 15);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var trace: EarlyDeliverHarness.Trace = .{ .gpa = gpa };
    defer trace.items.deinit(gpa);
    var wrap: EarlyDeliverHarness.Wrap = .{ .inner = target.runBackend(), .trace = &trace };
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, wrap.backend(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(std.heap.page_allocator, std.testing.io, &core, .{ .lanes = 4 });
    var pl: EarlyDeliverHarness.Plan = .{ .gpa = gpa };
    defer pl.seqs.deinit(gpa);
    host.rounds = pl.rounds();
    defer api.Rounds.Test.close(&host);

    const p_a = [_]u32{ 1, 2, 3, 4 };
    const p_b = [_]u32{ 5, 6, 7, 8 };
    var sa: EarlyDeliverHarness.Sink = .{ .trace = &trace, .tok_tag = .deliver_a, .done_tag = .done_a };
    var sb: EarlyDeliverHarness.Sink = .{ .trace = &trace, .tok_tag = .deliver_b, .done_tag = .done_b };
    const ra: Request = .{ .prompt = &p_a, .max_tokens = 2 };
    const rb: Request = .{ .prompt = &p_b, .max_tokens = 1 };
    const e = host.engine();

    try e.submit(1, &ra, .{ .ctx = &sa, .event = EarlyDeliverHarness.Sink.event });
    try std.testing.expect(api.Rounds.Test.step(&host));
    try std.testing.expectEqual(@as(usize, 1), sa.tokens);
    try std.testing.expectEqual(@as(?Reason, null), sa.done);

    trace.items.clearRetainingCapacity();
    try e.submit(2, &rb, .{ .ctx = &sb, .event = EarlyDeliverHarness.Sink.event });
    try std.testing.expect(api.Rounds.Test.step(&host));
    try std.testing.expectEqualSlices(EarlyDeliverTag, &.{ .deliver_a, .done_a, .finish_call, .deliver_b, .done_b }, trace.items.items);
    try std.testing.expectEqual(Reason.length, sa.done.?);
    try std.testing.expectEqual(Reason.length, sb.done.?);
    try std.testing.expectEqual(@as(usize, 2), sa.tokens);
    try std.testing.expectEqual(@as(usize, 1), sb.tokens);
    try std.testing.expectEqual(@as(usize, 2), pl.left_count);
}
