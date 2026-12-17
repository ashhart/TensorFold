const std = @import("std");
const t = std.testing;
const scheduling = @import("scheduler.zig");
const Scheduler = scheduling.Scheduler;
const Slot = scheduling.Slot;
const Progress = @import("preemption.zig").Progress;
const Telemetry = @import("telemetry.zig").Telemetry;

fn finish(s: *Scheduler, id: u64) !void {
    try s.recordDone(id, s.snapshot(id).?.progress.prompt_tokens);
    try s.complete(id);
}

test "prefill scheduler: eight short turns precede a 300K prompt" {
    var slots: [9]Slot = undefined;
    var s = try Scheduler.init(&slots, .{ .hard_cap = 2, .max_running = 1 });
    try s.enqueue(100, 300_000, 0, 16);
    for (0..8) |i| try s.enqueue(i, 2_000, 0, 16);
    for (0..8) |i| {
        const admitted = s.admit().?;
        try t.expectEqual(i, admitted.id);
        try t.expectEqual(2_000, admitted.remaining_tokens);
        try finish(&s, admitted.id);
    }
    try t.expectEqual(100, s.admit().?.id);
    try t.expectEqual(8, s.telemetry.spf_reorders);
    try t.expectEqual(0, s.telemetry.aging_promotions);
    try finish(&s, 100);
    try t.expect(s.admit() == null);
}

test "prefill scheduler: priority uses remaining uncached tokens and stable arrival ties" {
    var slots: [4]Slot = undefined;
    var s = try Scheduler.init(&slots, .{ .hard_cap = 1, .max_running = 1 });
    try s.enqueue(9, 2_048, 0, 16);
    try s.enqueue(8, 100_000, 99_968, 16);
    try s.enqueue(7, 32, 0, 16);
    const first = s.admit().?;
    try t.expectEqual(8, first.id);
    try t.expectEqual(99_968, first.next_token);
    try t.expectEqual(32, first.remaining_tokens);
    try finish(&s, 8);
    try s.enqueue(6, 32, 0, 16);
    for ([_]u64{ 7, 6, 9 }) |id| {
        try t.expectEqual(id, s.admit().?.id);
        try finish(&s, id);
    }
}

test "prefill scheduler: aging admits a long prompt under continuous short arrivals" {
    var slots: [2]Slot = undefined;
    var s = try Scheduler.init(&slots, .{ .hard_cap = 1, .max_running = 1, .aging_ticks = 4 });
    try s.enqueue(0, 300_000, 0, 16);
    for (1..4) |id| {
        try s.enqueue(id, 1, 0, 16);
        try t.expectEqual(id, s.admit().?.id);
        try finish(&s, id);
    }
    try s.enqueue(4, 1, 0, 16);
    try t.expectEqual(0, s.admit().?.id);
    try t.expectEqual(3, s.telemetry.spf_reorders);
    try t.expectEqual(1, s.telemetry.aging_promotions);
    try finish(&s, 0);
    try t.expectEqual(4, s.admit().?.id);
}

test "prefill scheduler: aged requests use arrival order and saturating monotonic wait ticks" {
    var slots: [3]Slot = undefined;
    var s = try Scheduler.init(&slots, .{ .hard_cap = 1, .max_running = 1, .aging_ticks = 10 });
    try s.enqueue(8, 2_000, 0, 16);
    try s.enqueue(3, 1_000, 0, 16);
    s.tick(std.math.maxInt(u64));
    s.tick(7);
    try t.expectEqual(std.math.maxInt(u64), s.snapshot(8).?.wait_ticks);
    try s.enqueue(1, 1, 0, 16);
    for ([_]u64{ 8, 3, 1 }) |id| {
        try t.expectEqual(id, s.admit().?.id);
        try finish(&s, id);
    }
    try t.expectEqual(2, s.telemetry.aging_promotions);
}

test "prefill scheduler: raising and lowering concurrency preserves all running streams" {
    var slots: [6]Slot = undefined;
    var s = try Scheduler.init(&slots, .{ .hard_cap = 4, .max_running = 1 });
    for (0..6) |id| try s.enqueue(id, 64, 0, 16);
    try t.expectEqual(0, s.admit().?.id);
    try t.expect(s.admit() == null);
    try s.setMaxParallel(4);
    for (1..4) |id| try t.expectEqual(id, s.admit().?.id);
    try s.recordDone(2, 37);
    const before = s.snapshot(2).?;
    try s.setMaxParallel(1);
    try t.expectEqualDeep(before, s.snapshot(2).?);
    try t.expectEqual(4, s.running_count);
    for (0..4) |id| {
        try t.expect(s.admit() == null);
        try finish(&s, id);
    }
    try t.expectEqual(4, s.admit().?.id);
    try t.expect(s.admit() == null);
    try s.cancel(4);
    try t.expectEqual(5, s.admit().?.id);
    try finish(&s, 5);
    try t.expectEqual(0, s.running_count);
}

test "prefill scheduler: invalid concurrency limits are atomic" {
    var slots: [3]Slot = undefined;
    var s = try Scheduler.init(&slots, .{ .hard_cap = 2, .max_running = 2 });
    try s.enqueue(1, 64, 0, 16);
    _ = s.admit().?;
    const before = s.snapshot(1).?;
    try t.expectError(error.InvalidParallel, s.setMaxParallel(0));
    try t.expectError(error.InvalidParallel, s.setMaxParallel(3));
    try t.expectError(error.InvalidParallel, s.setMaxParallel(std.math.maxInt(usize)));
    try t.expectEqual(2, s.max_running);
    try t.expectEqual(1, s.running_count);
    try t.expectEqualDeep(before, s.snapshot(1).?);
}

test "prefill scheduler: invalid initialization does not clear caller storage" {
    var slots = [_]Slot{.{ .id = 91 }};
    try t.expectError(error.InvalidCapacity, Scheduler.init(&slots, .{ .hard_cap = 0, .max_running = 1 }));
    try t.expectError(error.InvalidCapacity, Scheduler.init(&slots, .{ .hard_cap = 2, .max_running = 1 }));
    try t.expectError(error.InvalidParallel, Scheduler.init(&slots, .{ .hard_cap = 1, .max_running = 0 }));
    try t.expectError(error.InvalidParallel, Scheduler.init(&slots, .{ .hard_cap = 1, .max_running = 2 }));
    try t.expectError(error.InvalidAging, Scheduler.init(&slots, .{
        .hard_cap = 1,
        .max_running = 1,
        .aging_ticks = 0,
    }));
    try t.expectEqual(91, slots[0].id);
    var empty: [0]Slot = .{};
    try t.expectError(error.InvalidCapacity, Scheduler.init(&empty, .{ .hard_cap = 1, .max_running = 1 }));
}

test "prefill scheduler: invalid operations preserve queue, progress and telemetry" {
    var slots: [1]Slot = undefined;
    var s = try Scheduler.init(&slots, .{ .hard_cap = 1, .max_running = 1 });
    try t.expectError(error.InvalidCachedTokens, s.enqueue(9, 64, 1, 16));
    try t.expectError(error.InvalidBlockSize, s.enqueue(9, 64, 0, 0));
    try t.expectEqual(0, s.next_arrival);
    try s.enqueue(9, 64, 0, 16);
    const waiting = s.snapshot(9).?;
    try t.expectError(error.DuplicateRequest, s.enqueue(9, 64, 0, 16));
    try t.expectError(error.QueueFull, s.enqueue(8, 64, 0, 16));
    try t.expectError(error.NotRunning, s.recordDone(9, 16));
    try t.expectError(error.NotRunning, s.preempt(9));
    try t.expectError(error.NotRunning, s.complete(9));
    try t.expectError(error.UnknownRequest, s.recordDone(8, 16));
    try t.expectError(error.UnknownRequest, s.preempt(8));
    try t.expectError(error.UnknownRequest, s.complete(8));
    try t.expectError(error.UnknownRequest, s.cancel(8));
    try t.expectEqualDeep(waiting, s.snapshot(9).?);
    _ = s.admit().?;
    try t.expectError(error.PrefillIncomplete, s.complete(9));
    try t.expectError(error.DuplicateRequest, s.enqueue(9, 64, 0, 16));
    try s.recordDone(9, 33);
    const running = s.snapshot(9).?;
    try t.expectError(error.InvalidProgress, s.recordDone(9, 32));
    try t.expectError(error.InvalidProgress, s.recordDone(9, 65));
    try t.expectEqualDeep(running, s.snapshot(9).?);
    try t.expectEqualDeep(Telemetry{}, s.telemetry);
    try s.cancel(9);
    try t.expect(s.snapshot(9) == null);
    try t.expectEqual(0, s.running_count);
    try s.enqueue(9, 0, 0, 1);
    _ = s.admit().?;
    try s.complete(9);
}

test "prefill scheduler: sequence exhaustion refuses enqueue without wrapping FIFO order" {
    var slots: [2]Slot = undefined;
    var s = try Scheduler.init(&slots, .{ .hard_cap = 1, .max_running = 1 });
    s.next_arrival = std.math.maxInt(u64) - 1;
    try s.enqueue(1, 0, 0, 1);
    try t.expectError(error.SequenceExhausted, s.enqueue(2, 0, 0, 1));
    try t.expectEqual(1, s.waitingCount());
    try t.expectEqual(1, s.admit().?.id);
    _ = try s.preempt(1);
    try t.expectEqual(1, s.admit().?.id);
    try s.complete(1);
}

test "prefill preemption: block boundaries discard only partial scratch" {
    for ([_]u64{ 1, 3, 16, 64, 512 }) |block| {
        for ([_]u64{ 0, 1, 15, 16, 17, 63, 64, 65, 511, 512, 513, 1_025 }) |done| {
            var p = try Progress.init(1_025, 0, block);
            try p.recordDone(done);
            var telemetry: Telemetry = .{};
            const retained = p.preempt(&telemetry);
            const aligned = done / block * block;
            try t.expectEqual(aligned, retained.next_token);
            try t.expectEqual(1_025 - aligned, retained.remaining_tokens);
            try t.expectEqual(aligned, p.done_tokens);
            try t.expectEqual(aligned, p.committed_tokens);
            try t.expectEqual(1, telemetry.preemptions);
            try t.expectEqual(aligned, telemetry.committed_tokens_preserved);
            try t.expectEqual(done - aligned, telemetry.uncommitted_tokens_discarded);
        }
    }
}

test "prefill preemption: invalid geometry and progress cannot alter the retained prefix" {
    try t.expectError(error.InvalidBlockSize, Progress.init(64, 0, 0));
    try t.expectError(error.InvalidCachedTokens, Progress.init(64, 65, 1));
    try t.expectError(error.InvalidCachedTokens, Progress.init(64, 17, 16));
    var p = try Progress.init(100, 32, 16);
    try p.recordDone(51);
    const before = p;
    try t.expectError(error.InvalidProgress, p.recordDone(31));
    try t.expectError(error.InvalidProgress, p.recordDone(50));
    try t.expectError(error.InvalidProgress, p.recordDone(101));
    try t.expectEqualDeep(before, p);
    var telemetry: Telemetry = .{};
    try t.expectEqual(48, p.preempt(&telemetry).next_token);
    try p.recordDone(64);
    try t.expectEqual(64, p.preempt(&telemetry).next_token);
    try t.expectEqual(112, telemetry.committed_tokens_preserved);
    try t.expectEqual(3, telemetry.uncommitted_tokens_discarded);
    try t.expectEqual(2, telemetry.preemptions);
}

test "prefill preemption: full-width token counts and counters never overflow" {
    const limit = std.math.maxInt(u64);
    var p = try Progress.init(limit, 0, 16);
    try p.recordDone(limit);
    var telemetry = Telemetry{
        .preemptions = limit,
        .committed_tokens_preserved = limit - 1,
        .uncommitted_tokens_discarded = limit - 1,
    };
    const retained = p.preempt(&telemetry);
    try t.expectEqual(limit - 15, retained.next_token);
    try t.expectEqual(15, retained.remaining_tokens);
    try t.expectEqual(limit, telemetry.preemptions);
    try t.expectEqual(limit, telemetry.committed_tokens_preserved);
    try t.expectEqual(limit, telemetry.uncommitted_tokens_discarded);
    var huge_block = try Progress.init(limit, 0, limit);
    try huge_block.recordDone(limit);
    try t.expectEqual(limit, huge_block.preempt(&telemetry).next_token);
}

test "prefill scheduler: preemption requeues by retained work and resumes the same request" {
    var slots: [3]Slot = undefined;
    var s = try Scheduler.init(&slots, .{ .hard_cap = 2, .max_running = 1 });
    try s.enqueue(1, 100, 32, 16);
    try t.expectEqual(32, s.admit().?.next_token);
    try s.recordDone(1, 83);
    try s.enqueue(2, 30, 0, 16);
    const retained = try s.preempt(1);
    try t.expectEqual(80, retained.next_token);
    try t.expectEqual(20, retained.remaining_tokens);
    try t.expectEqual(0, s.running_count);
    try t.expectEqual(2, s.waitingCount());
    const admitted = s.admit().?;
    try t.expectEqual(1, admitted.id);
    try t.expectEqual(80, admitted.next_token);
    try t.expectEqual(20, admitted.remaining_tokens);
    try finish(&s, 1);
    try t.expectEqual(2, s.admit().?.id);
    try t.expectEqual(1, s.telemetry.preemptions);
    try t.expectEqual(80, s.telemetry.committed_tokens_preserved);
    try t.expectEqual(3, s.telemetry.uncommitted_tokens_discarded);
}

test "prefill scheduler: cancellation frees waiting and running slots without preemption telemetry" {
    var slots: [2]Slot = undefined;
    var s = try Scheduler.init(&slots, .{ .hard_cap = 2, .max_running = 2 });
    try s.enqueue(1, 1, 0, 1);
    try s.enqueue(2, 2, 0, 1);
    try s.cancel(2);
    _ = s.admit().?;
    s.tick(100);
    try t.expectEqual(0, s.snapshot(1).?.wait_ticks);
    try s.cancel(1);
    try t.expectEqual(0, s.running_count);
    try t.expectEqual(0, s.waitingCount());
    try t.expectEqualDeep(Telemetry{}, s.telemetry);
    try s.enqueue(2, 16, 16, 16);
    const cached = s.admit().?;
    try t.expectEqual(16, cached.next_token);
    try t.expectEqual(0, cached.remaining_tokens);
    try s.complete(2);
}

fn fillKv(kv: []u32, visits: []u8, start: usize, end: usize) void {
    for (start..end) |i| {
        const prior: u32 = if (i == 0) 0x1234abcd else kv[i - 1];
        kv[i] = std.math.rotl(u32, prior, 7) *% 0x9e3779b9 +% @as(u32, @intCast(i));
        visits[i] += 1;
    }
}

test "prefill preemption: resumed synthetic KV is bit exact with zero committed-token replay" {
    var reference: [95]u32 = undefined;
    var reference_visits: [95]u8 = @splat(0);
    fillKv(&reference, &reference_visits, 0, 95);
    var resumed: [95]u32 = @splat(0);
    var visits: [95]u8 = @splat(0);
    var slots: [1]Slot = undefined;
    var s = try Scheduler.init(&slots, .{ .hard_cap = 1, .max_running = 1 });
    try s.enqueue(0, 95, 0, 16);
    _ = s.admit().?;
    var start: usize = 0;
    for ([_]usize{ 43, 71 }) |cut| {
        fillKv(&resumed, &visits, start, cut);
        try s.recordDone(0, cut);
        const retained = try s.preempt(0);
        start = @intCast(retained.next_token);
        const retained_visits = visits;
        try t.expectEqualSlices(u32, reference[0..start], resumed[0..start]);
        @memset(resumed[start..], 0xdeadbeef);
        const admitted = s.admit().?;
        try t.expectEqual(start, admitted.next_token);
        const next_cut: usize = if (cut == 43) 71 else 95;
        fillKv(&resumed, &visits, start, next_cut);
        try t.expectEqualSlices(u8, retained_visits[0..start], visits[0..start]);
        start = next_cut;
    }
    try s.recordDone(0, 95);
    try s.complete(0);
    try t.expectEqualSlices(u8, std.mem.asBytes(&reference), std.mem.asBytes(&resumed));
    try t.expectEqual(2, s.telemetry.preemptions);
    try t.expectEqual(96, s.telemetry.committed_tokens_preserved);
    try t.expectEqual(18, s.telemetry.uncommitted_tokens_discarded);
    for (0..95) |i| {
        const repeated = (i >= 32 and i < 43) or (i >= 64 and i < 71);
        try t.expectEqual(@as(u8, if (repeated) 2 else 1), visits[i]);
    }
}

test "prefill scheduler: preempting above a lowered ceiling holds admission until streams drain" {
    var slots: [4]Slot = undefined;
    var s = try Scheduler.init(&slots, .{ .hard_cap = 3, .max_running = 3 });
    for (0..4) |id| try s.enqueue(id, 100, 0, 16);
    for (0..3) |_| _ = s.admit().?;
    try s.setMaxParallel(1);
    try s.recordDone(1, 50);
    _ = try s.preempt(1);
    try t.expectEqual(2, s.running_count);
    try t.expect(s.admit() == null);
    try s.cancel(0);
    try t.expect(s.admit() == null);
    try finish(&s, 2);
    try t.expectEqual(1, s.admit().?.id);
    try t.expectEqual(48, s.snapshot(1).?.progress.done_tokens);
    try finish(&s, 1);
    try t.expectEqual(3, s.admit().?.id);
}

test "prefill scheduler: deterministic lifecycle stress preserves counts, bounds and progress" {
    var slots: [8]Slot = undefined;
    var s = try Scheduler.init(&slots, .{ .hard_cap = 4, .max_running = 2, .aging_ticks = 7 });
    var next_id: u64 = 1;
    for (0..2_000) |step| {
        if (step % 3 == 0) {
            s.enqueue(next_id, 100 + next_id % 128, 0, 16) catch |err| {
                try t.expectEqual(error.QueueFull, err);
            };
            next_id += 1;
        }
        try s.setMaxParallel(step % 4 + 1);
        if (s.admit()) |admitted| {
            try t.expectEqual(s.snapshot(admitted.id).?.progress.done_tokens, admitted.next_token);
            try t.expect(s.running_count <= s.max_running);
        }
        for (&slots) |slot| {
            if (slot.state != .running) continue;
            if ((step + slot.id) % 5 == 0) {
                try s.cancel(slot.id);
            } else if ((step + slot.id) % 3 == 0) {
                const p = slot.progress;
                try s.recordDone(slot.id, @min(p.done_tokens + 19, p.prompt_tokens));
                _ = try s.preempt(slot.id);
            } else if (step % 2 == 0) {
                try finish(&s, slot.id);
            }
        }
        var running: usize = 0;
        var waiting: usize = 0;
        for (slots, 0..) |slot, i| {
            if (slot.state == .free) continue;
            if (slot.state == .running) running += 1 else waiting += 1;
            try t.expect(slot.progress.done_tokens <= slot.progress.prompt_tokens);
            try t.expect(slot.progress.committed_tokens <= slot.progress.done_tokens);
            try t.expectEqual(0, slot.progress.committed_tokens % slot.progress.block_tokens);
            if (slot.state == .waiting) try t.expectEqual(slot.progress.committed_tokens, slot.progress.done_tokens);
            for (slots[i + 1 ..]) |other| {
                if (other.state != .free) try t.expect(slot.id != other.id);
            }
        }
        try t.expectEqual(running, s.running_count);
        try t.expectEqual(waiting, s.waitingCount());
        try t.expect(running <= s.hard_cap);
    }
    for (slots) |slot| {
        if (slot.state != .free) try s.cancel(slot.id);
    }
    try t.expectEqual(0, s.running_count);
    try t.expectEqual(0, s.waitingCount());
}
