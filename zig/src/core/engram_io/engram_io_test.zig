const std = @import("std");
const t = std.testing;
const io = @import("engram_io.zig");
const s = io.scheduler;
const apst = io.apst_keepalive;

fn candidate(branch: u64, layer: u8, row: u64) s.Candidate {
    return .{ .branch_id = branch, .key = .{ .table_layer = layer, .row_id = row } };
}

test "Engram: sibling batches deduplicate with deterministic L1 through L14 completion barriers" {
    for ([_]bool{ false, true }) |reverse| {
        var planner = try s.Scheduler.init(t.allocator, .{ .max_inflight = 3 });
        defer planner.deinit();
        const gen = try planner.beginRound();
        for (0..14) |index| {
            const layer: u8 = @intCast(if (reverse) 14 - index else index + 1);
            try planner.plan(gen, &.{ candidate(2, layer, 9), candidate(1, layer, 9) });
            try planner.plan(gen, &.{ candidate(1, layer, 2), candidate(1, layer, 9) });
        }
        try t.expectEqual(@as(usize, 28), planner.rows.items.len);
        try t.expectEqual(@as(usize, 42), planner.refs.items.len);
        try t.expectError(error.UnsealedRound, planner.nextRead(gen));
        try planner.seal(gen);
        for (1..15) |layer| {
            const first = (try planner.nextRead(gen)).?;
            const second = (try planner.nextRead(gen)).?;
            try t.expectEqual(@as(u8, @intCast(layer)), first.key.table_layer);
            try t.expectEqual(first.key.table_layer, second.key.table_layer);
            try t.expectEqual(@as(u64, 2), first.key.row_id);
            try t.expectEqual(@as(u64, 9), second.key.row_id);
            try t.expectEqual(@as(?s.Ticket, null), try planner.nextRead(gen));
            try t.expectEqual(s.Completion.ready, planner.complete(second, true));
            try t.expectEqual(@as(?s.Ticket, null), try planner.nextRead(gen));
            try t.expectEqual(s.Completion.ready, planner.complete(first, true));
            try t.expect(planner.ready(gen, 1, first.key));
            try t.expect(planner.ready(gen, 2, second.key));
            try t.expect(!planner.ready(gen, 2, first.key));
        }
        try t.expectEqual(@as(?s.Ticket, null), try planner.nextRead(gen));
    }
}

test "Engram: parallel and adjacent-layer pipelining have distinct bounded dispatch windows" {
    for ([_]s.Policy{ .parallel, .pipelined }) |policy| {
        var planner = try s.Scheduler.init(t.allocator, .{ .policy = policy, .max_inflight = 4 });
        defer planner.deinit();
        const gen = try planner.beginRound();
        try planner.plan(gen, &.{ candidate(0, 3, 0), candidate(0, 1, 0), candidate(0, 2, 0) });
        try planner.seal(gen);
        const first = (try planner.nextRead(gen)).?;
        const second = (try planner.nextRead(gen)).?;
        try t.expectEqual(@as(u8, 1), first.key.table_layer);
        try t.expectEqual(@as(u8, 2), second.key.table_layer);
        if (policy == .pipelined) {
            try t.expectEqual(@as(?s.Ticket, null), try planner.nextRead(gen));
            try t.expectEqual(s.Completion.ready, planner.complete(first, true));
        }
        const third = (try planner.nextRead(gen)).?;
        try t.expectEqual(@as(u8, 3), third.key.table_layer);
        if (policy == .parallel) try t.expectEqual(s.Completion.ready, planner.complete(first, true));
        try t.expectEqual(s.Completion.ready, planner.complete(second, true));
        try t.expectEqual(s.Completion.ready, planner.complete(third, true));
    }
}

test "Engram: backpressure and read errors retain every committed target row until consumption" {
    var planner = try s.Scheduler.init(t.allocator, .{ .max_inflight = 2 });
    defer planner.deinit();
    const gen = try planner.beginRound();
    var rows: [37]s.Candidate = undefined;
    for (&rows, 0..) |*row, index| {
        row.* = candidate(7, 1, @intCast(index));
        row.committed = true;
    }
    try planner.plan(gen, &rows);
    try planner.seal(gen);
    const a = (try planner.nextRead(gen)).?;
    const b = (try planner.nextRead(gen)).?;
    for (0..10) |_| try t.expectEqual(@as(?s.Ticket, null), try planner.nextRead(gen));
    try t.expectError(error.CommittedRowsPending, planner.beginRound());
    try t.expectError(error.CommittedBranch, planner.rejectBranch(gen, 7));
    try t.expectEqual(s.Completion.retry, planner.complete(a, false));
    const retry = (try planner.nextRead(gen)).?;
    try t.expect(retry.request_id > b.request_id);
    try t.expectEqualDeep(a.key, retry.key);
    try t.expectEqual(s.Completion.stale, planner.complete(a, true));
    try t.expect(!planner.ready(gen, 7, a.key));
    try t.expectEqual(s.Completion.ready, planner.complete(retry, true));
    try t.expectEqual(s.Completion.ready, planner.complete(b, true));
    try planner.consume(gen, 7, a.key);
    try planner.consume(gen, 7, b.key);
    var completed: usize = 2;
    while (try planner.nextRead(gen)) |ticket| {
        try t.expect(planner.inflight() <= 2);
        try t.expectEqual(s.Completion.ready, planner.complete(ticket, true));
        try planner.consume(gen, 7, ticket.key);
        completed += 1;
    }
    try t.expectEqual(rows.len, completed);
    try t.expectEqual(@as(usize, 0), planner.rows.items.len);
    try t.expectEqual(@as(usize, 0), planner.refs.items.len);
    try t.expectEqual(gen + 1, try planner.beginRound());
}

test "Engram: rollback rejects stale generations and counts retired reads against the physical queue" {
    var planner = try s.Scheduler.init(t.allocator, .{ .max_inflight = 1 });
    defer planner.deinit();
    const old = try planner.beginRound();
    const row = candidate(8, 1, 99);
    try planner.plan(old, &.{row});
    try planner.seal(old);
    const stale = (try planner.nextRead(old)).?;
    const gen = try planner.beginRound();
    try t.expect(gen > old);
    try t.expectError(error.StaleRound, planner.plan(old, &.{row}));
    try t.expectError(error.StaleRound, planner.seal(old));
    try t.expectError(error.StaleRound, planner.rejectBranch(old, 8));
    try t.expectError(error.StaleRound, planner.acceptBranch(old, 8));
    try t.expectError(error.StaleRound, planner.consume(old, 8, row.key));
    try t.expectError(error.StaleRound, planner.nextRead(gen + 1));
    try planner.plan(gen, &.{row});
    try planner.seal(gen);
    try t.expectEqual(@as(?s.Ticket, null), try planner.nextRead(gen));
    try t.expectEqual(s.Completion.discarded, planner.complete(stale, true));
    try t.expect(!planner.ready(gen, 8, row.key));
    const current = (try planner.nextRead(gen)).?;
    try t.expectEqual(s.Completion.stale, planner.complete(stale, true));
    var forged = current;
    forged.key.table_layer = 2;
    try t.expectEqual(s.Completion.stale, planner.complete(forged, true));
    try t.expectEqual(@as(usize, 1), planner.inflight());
    try t.expectEqual(s.Completion.ready, planner.complete(current, true));
    try t.expect(!planner.ready(old, 8, row.key));
    try t.expect(planner.ready(gen, 8, row.key));
}

test "Engram: branch rejection removes private rows and preserves shared accepted and committed rows" {
    var planner = try s.Scheduler.init(t.allocator, .{ .max_inflight = 4 });
    defer planner.deinit();
    const gen = try planner.beginRound();
    var target = candidate(0, 1, 0);
    target.committed = true;
    try planner.plan(gen, &.{ target, candidate(1, 1, 1), candidate(2, 1, 1), candidate(2, 1, 2) });
    try planner.plan(gen, &.{ candidate(2, 2, 3), candidate(2, 3, 4) });
    try planner.seal(gen);
    const committed = (try planner.nextRead(gen)).?;
    const shared = (try planner.nextRead(gen)).?;
    const rejected = (try planner.nextRead(gen)).?;
    try t.expectEqual(s.Completion.ready, planner.complete(shared, true));
    try planner.acceptBranch(gen, 1);
    try t.expect(!planner.ready(gen, 2, shared.key));
    try t.expect(planner.ready(gen, 1, shared.key));
    try t.expectEqual(s.Completion.discarded, planner.complete(rejected, true));
    try t.expectEqual(s.Completion.ready, planner.complete(committed, true));
    try t.expectEqual(@as(usize, 2), planner.rows.items.len);
    try t.expectEqual(@as(usize, 2), planner.refs.items.len);
    try t.expectError(error.CommittedBranch, planner.rejectBranch(gen, 1));
    try t.expectError(error.CommittedRowsPending, planner.beginRound());
    try planner.consume(gen, 0, committed.key);
    try planner.consume(gen, 1, shared.key);
    _ = try planner.beginRound();
}

test "Engram: explicit rejection preserves shared in-flight reads and prunes rejected ready rows" {
    var planner = try s.Scheduler.init(t.allocator, .{ .max_inflight = 3 });
    defer planner.deinit();
    const gen = try planner.beginRound();
    try planner.plan(gen, &.{ candidate(1, 1, 0), candidate(2, 1, 0), candidate(2, 1, 1) });
    try planner.seal(gen);
    const shared = (try planner.nextRead(gen)).?;
    const private = (try planner.nextRead(gen)).?;
    try t.expectEqual(s.Completion.ready, planner.complete(private, true));
    try planner.rejectBranch(gen, 2);
    try t.expectEqual(@as(usize, 1), planner.rows.items.len);
    try t.expectEqual(s.Completion.ready, planner.complete(shared, true));
    try t.expect(!planner.ready(gen, 2, shared.key));
    try t.expect(planner.ready(gen, 1, shared.key));
    try planner.rejectBranch(gen, 1);
    try t.expectEqual(@as(usize, 0), planner.rows.items.len);
}

test "Engram: duplicate target promotion retains a shared row until each consumer releases it" {
    var planner = try s.Scheduler.init(t.allocator, .{});
    defer planner.deinit();
    const gen = try planner.beginRound();
    const shared = candidate(1, 1, 9);
    var target = shared;
    target.committed = true;
    try planner.plan(gen, &.{ shared, candidate(2, 1, 9), target, shared });
    try t.expectEqual(@as(usize, 1), planner.rows.items.len);
    try t.expectEqual(@as(usize, 2), planner.refs.items.len);
    try planner.seal(gen);
    const ticket = (try planner.nextRead(gen)).?;
    try t.expectError(error.CommittedBranch, planner.rejectBranch(gen, 1));
    try t.expectEqual(s.Completion.ready, planner.complete(ticket, true));
    try planner.consume(gen, 1, shared.key);
    try t.expect(!planner.ready(gen, 1, shared.key));
    try t.expect(planner.ready(gen, 2, shared.key));
    try t.expectEqual(@as(?s.Ticket, null), try planner.nextRead(gen));
    try planner.consume(gen, 2, shared.key);
    try t.expectEqual(@as(usize, 0), planner.rows.items.len);
    try t.expectEqual(s.Completion.stale, planner.complete(ticket, true));
}

test "Engram: invalid batches and exhausted identifiers cannot change accepted work" {
    try t.expectError(error.InvalidQueueDepth, s.Scheduler.init(t.allocator, .{ .max_inflight = 0 }));
    var planner = try s.Scheduler.init(t.allocator, .{});
    defer planner.deinit();
    try t.expectError(error.StaleRound, planner.plan(0, &.{}));
    const gen = try planner.beginRound();
    try planner.plan(gen, &.{candidate(1, 1, 1)});
    try t.expectError(error.InvalidLayer, planner.plan(gen, &.{ candidate(1, 1, 2), candidate(1, 15, 3) }));
    try t.expectError(error.InvalidLayer, planner.plan(gen, &.{candidate(1, 0, 2)}));
    try t.expectEqual(@as(usize, 1), planner.rows.items.len);
    try t.expectError(error.UnknownBranch, planner.acceptBranch(gen, 55));
    try t.expectError(error.RowNotReady, planner.consume(gen, 1, candidate(1, 1, 1).key));
    try planner.seal(gen);
    try t.expectError(error.RoundSealed, planner.plan(gen, &.{candidate(1, 1, 2)}));
    planner.next_request_id = std.math.maxInt(u64);
    try t.expectError(error.RequestIdExhausted, planner.nextRead(gen));
    try t.expectEqual(@as(usize, 0), planner.inflight());
    planner.round_gen_id = std.math.maxInt(u64);
    try t.expectError(error.GenerationExhausted, planner.beginRound());
    try t.expectEqual(@as(usize, 1), planner.refs.items.len);
}

fn allocationScenario(allocator: std.mem.Allocator) !void {
    var planner = try s.Scheduler.init(allocator, .{});
    defer planner.deinit();
    const gen = try planner.beginRound();
    try planner.plan(gen, &.{candidate(1, 1, 0)});
    var rows: [64]s.Candidate = undefined;
    for (&rows, 0..) |*row, i| row.* = candidate(2, @intCast(i % 14 + 1), @intCast(i));
    rows[0] = candidate(1, 1, 0);
    rows[0].committed = true;
    planner.plan(gen, &rows) catch |err| {
        try t.expectEqual(@as(usize, 1), planner.rows.items.len);
        try t.expectEqual(@as(usize, 1), planner.refs.items.len);
        try t.expectEqualDeep(candidate(1, 1, 0).key, planner.rows.items[0].key);
        try t.expect(!planner.refs.items[0].committed);
        return err;
    };
    try planner.acceptBranch(gen, 2);
    try planner.seal(gen);
    while (try planner.nextRead(gen)) |ticket| {
        try t.expectEqual(s.Completion.ready, planner.complete(ticket, true));
        try planner.consume(gen, if (ticket.key.row_id == 0) 1 else 2, ticket.key);
    }
    _ = try planner.beginRound();
}

test "Engram: every allocation and refused resize is transactional and leak free" {
    var growth = t.FailingAllocator.init(t.allocator, .{ .resize_fail_index = 0 });
    try t.checkAllAllocationFailures(growth.allocator(), allocationScenario, .{});
    try t.expectEqual(growth.allocated_bytes, growth.freed_bytes);
    for (0..4) |fail_index| {
        var failure = t.FailingAllocator.init(t.allocator, .{ .fail_index = fail_index, .resize_fail_index = 0 });
        try t.expectError(error.OutOfMemory, allocationScenario(failure.allocator()));
        try t.expect(failure.has_induced_failure);
        try t.expectEqual(failure.allocated_bytes, failure.freed_bytes);
    }
}

const Mock = struct {
    attempts: usize = 0,
    polls: usize = 0,
    active: ?apst.Probe = null,
    submit_error: ?apst.SubmitError = null,
    result: apst.Poll = .pending,
    shape_ok: bool = true,

    fn backend(self: *Mock) apst.ProbeBackend {
        return .{ .context = self, .vtable = &.{ .submit = submit, .poll = poll } };
    }

    fn submit(context: *anyopaque, probe: apst.Probe) apst.SubmitError!void {
        const self: *Mock = @ptrCast(@alignCast(context));
        self.attempts += 1;
        self.shape_ok = self.shape_ok and self.active == null and probe.id != 0 and
            probe.descriptor == 17 and probe.offset % 4096 == 0 and @intFromPtr(probe.buffer) % 4096 == 0;
        if (self.submit_error) |err| return err;
        self.active = probe;
        @memset(probe.buffer, 0x5a);
    }

    fn poll(context: *anyopaque, id: u64) apst.Poll {
        const self: *Mock = @ptrCast(@alignCast(context));
        self.polls += 1;
        self.shape_ok = self.shape_ok and self.active != null and self.active.?.id == id;
        if (self.result != .pending) self.active = null;
        return self.result;
    }
};

test "APST: 25ms idle deadline fires one bounded aligned asynchronous read and rearms after success" {
    var mock: Mock = .{};
    var governor = try apst.Governor.init(.{}, mock.backend(), 17, 8192, 100);
    try t.expectEqual(apst.Event.waiting, governor.tick(124, false));
    try t.expectEqual(apst.Event.submitted, governor.tick(125, false));
    try t.expectEqual(@as(usize, 1), mock.attempts);
    try t.expectEqual(@as(usize, 0), mock.polls);
    try t.expectEqual(@as(u64, 0), mock.active.?.offset);
    try t.expectEqual(@as(usize, 4096), mock.active.?.buffer.len);
    for (126..150) |ms| try t.expectEqual(apst.Event.pending, governor.tick(@intCast(ms), false));
    try t.expectEqual(@as(usize, 1), mock.attempts);
    mock.result = .{ .read = 4096 };
    try t.expectEqual(apst.Event.completed, governor.tick(150, false));
    try t.expect(governor.quiescent());
    try t.expectEqual(apst.Event.waiting, governor.tick(174, false));
    try t.expectEqual(apst.Event.submitted, governor.tick(175, false));
    try t.expectEqual(@as(u64, 2), mock.active.?.id);
    try t.expect(mock.shape_ok);
    governor.requestStop();
    try t.expectEqual(apst.Event.completed, governor.tick(176, false));
    try t.expectEqual(apst.Event.disabled, governor.tick(1000, false));
}

test "APST: serving activity, real reads and zero threshold suppress probes" {
    var mock: Mock = .{};
    var governor = try apst.Governor.init(.{}, mock.backend(), 17, 4096, 0);
    try t.expectEqual(apst.Event.suppressed, governor.tick(25, true));
    try t.expectEqual(apst.Event.waiting, governor.tick(49, false));
    governor.noteIo(49);
    try t.expectEqual(apst.Event.waiting, governor.tick(73, false));
    try t.expectEqual(@as(usize, 0), mock.attempts);
    try t.expectEqual(apst.Event.submitted, governor.tick(74, false));
    governor.requestStop();
    mock.result = .{ .read = 4096 };
    _ = governor.tick(75, true);
    var disabled = try apst.Governor.init(.{ .idle_threshold_ms = 0 }, mock.backend(), 17, 4096, 0);
    for ([_]u64{ 0, 25, 1000, std.math.maxInt(u64) }) |now|
        try t.expectEqual(apst.Event.disabled, disabled.tick(now, false));
    try t.expectEqual(@as(usize, 1), mock.attempts);
}

test "APST: submit errors exponentially back off to a cap and real I/O restores the normal deadline" {
    var mock: Mock = .{ .submit_error = error.Io };
    var governor = try apst.Governor.init(.{ .max_backoff_ms = 100 }, mock.backend(), 17, 4096, 0);
    for ([_]u64{ 25, 50, 100, 200, 300 }) |deadline| {
        try t.expectEqual(apst.Event.backoff, governor.tick(deadline, false));
        const attempts = mock.attempts;
        try t.expectEqual(apst.Event.backoff, governor.tick(governor.retry_at_ms - 1, false));
        try t.expectEqual(attempts, mock.attempts);
    }
    try t.expectEqual(@as(usize, 5), mock.attempts);
    try t.expectEqual(@as(u64, 100), governor.backoff_ms);
    governor.noteIo(400);
    try t.expectEqual(@as(u64, 0), governor.backoff_ms);
    mock.submit_error = null;
    try t.expectEqual(apst.Event.waiting, governor.tick(424, false));
    try t.expectEqual(apst.Event.submitted, governor.tick(425, false));
    mock.result = .{ .read = 4096 };
    try t.expectEqual(apst.Event.completed, governor.tick(426, false));
}

test "APST: short reads and asynchronous errors back off without looping or retaining a completed buffer" {
    for ([_]apst.Poll{ .failed, .{ .read = 0 }, .{ .read = 4095 }, .{ .read = 8192 } }) |failure| {
        var mock: Mock = .{ .result = failure };
        var governor = try apst.Governor.init(.{}, mock.backend(), 17, 4096, 0);
        try t.expectEqual(apst.Event.submitted, governor.tick(25, false));
        try t.expectEqual(apst.Event.backoff, governor.tick(26, false));
        try t.expect(governor.quiescent());
        try t.expect(mock.active == null);
        try t.expectEqual(@as(usize, 1), mock.polls);
        try t.expectEqual(apst.Event.backoff, governor.tick(50, false));
        try t.expectEqual(@as(usize, 1), mock.attempts);
        try t.expectEqual(apst.Event.submitted, governor.tick(51, false));
        mock.result = .{ .read = 4096 };
        try t.expectEqual(apst.Event.completed, governor.tick(52, false));
        try t.expectEqual(@as(u64, 0), governor.backoff_ms);
        try t.expect(mock.shape_ok);
    }
}

test "APST: busy submission retries later and stopping drains a stable outstanding buffer" {
    var mock: Mock = .{ .submit_error = error.WouldBlock };
    var governor = try apst.Governor.init(.{ .probe_offset = 4096 }, mock.backend(), 17, 8192, 0);
    try t.expectEqual(apst.Event.busy, governor.tick(25, false));
    try t.expect(governor.quiescent());
    try t.expectEqual(apst.Event.backoff, governor.tick(49, false));
    try t.expectEqual(@as(u64, 0), governor.backoff_ms);
    mock.submit_error = null;
    try t.expectEqual(apst.Event.submitted, governor.tick(50, false));
    const address = @intFromPtr(mock.active.?.buffer);
    const id = mock.active.?.id;
    governor.requestStop();
    try t.expect(!governor.quiescent());
    try t.expectEqual(apst.Event.pending, governor.tick(1000, true));
    try t.expectEqual(address, @intFromPtr(mock.active.?.buffer));
    try t.expectEqual(id, mock.active.?.id);
    mock.result = .{ .read = 4096 };
    try t.expectEqual(apst.Event.completed, governor.tick(1001, false));
    try t.expect(governor.quiescent());
    try t.expectEqual(apst.Event.disabled, governor.tick(2000, false));
    try t.expectEqual(@as(usize, 2), mock.attempts);
    try t.expectEqual(@as(u64, 4096), governor.config.probe_offset);
    try t.expect(mock.shape_ok);
}

test "APST: invalid regions refuse early and backward clocks or exhausted counters cannot flood probes" {
    var mock: Mock = .{};
    try t.expectError(error.InvalidProbeRegion, apst.Governor.init(.{}, mock.backend(), 17, 4095, 0));
    try t.expectError(error.InvalidProbeRegion, apst.Governor.init(.{ .probe_offset = 1 }, mock.backend(), 17, 8192, 0));
    const last_aligned = std.math.maxInt(u64) - 4095;
    try t.expectError(error.InvalidProbeRegion, apst.Governor.init(.{ .probe_offset = last_aligned }, mock.backend(), 17, std.math.maxInt(u64), 0));
    try t.expectError(error.InvalidBackoff, apst.Governor.init(.{ .max_backoff_ms = 24 }, mock.backend(), 17, 4096, 0));
    var governor = try apst.Governor.init(.{}, mock.backend(), 17, 4096, 100);
    try t.expectEqual(apst.Event.waiting, governor.tick(0, false));
    governor.noteIo(90);
    try t.expectEqual(apst.Event.waiting, governor.tick(124, false));
    governor.probe_id = std.math.maxInt(u64);
    try t.expectEqual(apst.Event.disabled, governor.tick(125, false));
    try t.expectEqual(@as(usize, 0), mock.attempts);
}

test "APST: near clock exhaustion error deadlines saturate without integer overflow" {
    var mock: Mock = .{ .submit_error = error.Io };
    const end = std.math.maxInt(u64);
    var governor = try apst.Governor.init(.{}, mock.backend(), 17, 4096, end - 30);
    try t.expectEqual(apst.Event.backoff, governor.tick(end - 5, false));
    try t.expectEqual(end, governor.retry_at_ms);
    try t.expectEqual(apst.Event.backoff, governor.tick(end - 1, false));
    try t.expectEqual(@as(usize, 1), mock.attempts);
    governor.requestStop();
    try t.expectEqual(apst.Event.disabled, governor.tick(end, false));
}
