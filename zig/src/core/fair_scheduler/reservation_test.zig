//! Host tests for hard P0 interactive slot floor (--reserve-interactive-slots) and idle auto-loan.
const std = @import("std");
const testing = std.testing;
const fs = @import("root.zig");

test "CLI parser validates --reserve-interactive-slots forms and config rejects reserve > max_running" {
    try testing.expectEqual(@as(usize, 0), try fs.parseReserveInteractiveSlots("0"));
    try testing.expectEqual(@as(usize, 3), try fs.parseReserveInteractiveSlots("3"));
    try testing.expectError(error.InvalidInteractiveReserve, fs.parseReserveInteractiveSlots(""));
    try testing.expectError(error.InvalidInteractiveReserve, fs.parseReserveInteractiveSlots("-1"));
    try testing.expectError(error.InvalidInteractiveReserve, fs.parseReserveInteractiveSlots("abc"));

    try testing.expectEqual(
        @as(?usize, 2),
        try fs.parseReserveInteractiveSlotsArg("--reserve-interactive-slots=2"),
    );
    try testing.expectEqual(@as(?usize, null), try fs.parseReserveInteractiveSlotsArg("--parallel=8"));

    try testing.expectError(
        error.InvalidInteractiveReserve,
        fs.FairScheduler.init(testing.allocator, .{ .max_running = 4, .reserve_interactive_slots = 5 }),
    );
}

test "hard P0 interactive floor blocks P1/P2 floods even past starvation age and guarantees instant P0 admit" {
    var sched = try fs.FairScheduler.init(testing.allocator, .{
        .max_running = 4,
        .reserve_interactive_slots = 2,
        .interactive_idle_loan_ticks = 0,
        .step_token_budget = 65536,
    });
    defer sched.deinit();

    // Enqueue 4 batch/agent requests; only 2 may run because 2 slots stay hard-reserved for P0.
    try sched.enqueue(.{ .id = 1, .class = .agent_turn, .prompt_tokens = 256 });
    try sched.enqueue(.{ .id = 2, .class = .batch_prefill, .prompt_tokens = 256 });
    try sched.enqueue(.{ .id = 3, .class = .agent_turn, .prompt_tokens = 256 });
    try sched.enqueue(.{ .id = 4, .class = .batch_prefill, .prompt_tokens = 256 });

    try testing.expect((try sched.admit()) != null);
    try testing.expect((try sched.admit()) != null);
    try testing.expectEqual(@as(usize, 2), sched.runningCount());

    // Advance well past starvation age; hard floor must still hold both P0 slots.
    try sched.tick(100);
    try testing.expectEqual(@as(?fs.Admission, null), try sched.admit());
    try testing.expectEqual(@as(u64, 1), sched.telemetry.interactive_floor_blocks);

    // Arriving P0 interactive requests immediately claim both reserved slots.
    try sched.enqueue(.{ .id = 10, .class = .interactive, .prompt_tokens = 128 });
    try sched.enqueue(.{ .id = 11, .class = .interactive, .prompt_tokens = 128 });
    const p0_a = (try sched.admit()).?;
    const p0_b = (try sched.admit()).?;
    try testing.expectEqual(fs.PriorityClass.interactive, p0_a.class);
    try testing.expectEqual(fs.PriorityClass.interactive, p0_b.class);
    try testing.expectEqual(@as(usize, 4), sched.runningCount());
}

test "P0 floor auto-loans idle slots to P1/P2 after idle window and reclaims when P0 returns" {
    var sched = try fs.FairScheduler.init(testing.allocator, .{
        .max_running = 4,
        .reserve_interactive_slots = 2,
        .interactive_idle_loan_ticks = 30,
        .step_token_budget = 65536,
    });
    defer sched.deinit();

    try sched.enqueue(.{ .id = 1, .class = .batch_prefill, .prompt_tokens = 256 });
    try sched.enqueue(.{ .id = 2, .class = .batch_prefill, .prompt_tokens = 256 });
    try sched.enqueue(.{ .id = 3, .class = .agent_turn, .prompt_tokens = 256 });
    try sched.enqueue(.{ .id = 4, .class = .agent_turn, .prompt_tokens = 256 });

    // Before idle window elapses, floor stays held at 2 slots.
    try testing.expect((try sched.admit()) != null);
    try testing.expect((try sched.admit()) != null);
    try sched.tick(29);
    try testing.expect(!sched.isInteractiveFloorLoaned());
    try testing.expectEqual(@as(?fs.Admission, null), try sched.admit());

    // At tick 30 with zero P0 activity, reserved slots auto-loan to waiting P1/P2 work.
    try sched.tick(1);
    try testing.expect(sched.isInteractiveFloorLoaned());
    const loan1 = (try sched.admit()).?;
    const loan2 = (try sched.admit()).?;
    try testing.expect(loan1.class != .interactive);
    try testing.expect(loan2.class != .interactive);
    try testing.expectEqual(@as(usize, 4), sched.runningCount());
    try testing.expectEqual(@as(u64, 2), sched.telemetry.interactive_floor_loans);

    // Record partial progress (40 tokens -> 32 committed at block_tokens=16) on both loaned slots.
    _ = try sched.recordProgress(loan1.id, 40);
    _ = try sched.recordProgress(loan2.id, 40);

    // P0 arrives while all 4 slots are occupied (no caller cancel): admit preempts/requeues a loan!
    try sched.enqueue(.{ .id = 20, .class = .interactive, .prompt_tokens = 128 });
    try testing.expect(!sched.isInteractiveFloorLoaned());
    const p0_a = (try sched.admit()).?;
    try testing.expectEqual(@as(u64, 20), p0_a.id);
    try testing.expect(p0_a.reclaimed_loan_id != null);
    try testing.expectEqual(@as(usize, 4), sched.runningCount());
    try testing.expectEqual(@as(u64, 1), sched.telemetry.interactive_floor_reclaims);

    // Reclaimed loaned slot is cleanly requeued at its 32-token committed block boundary.
    const requeued = sched.snapshot(p0_a.reclaimed_loan_id.?).?;
    try testing.expectEqual(fs.State.waiting, requeued.state);
    try testing.expectEqual(@as(u64, 32), requeued.progress.committed_tokens);
    try testing.expectEqual(@as(u64, 32), requeued.progress.done_tokens);
    try testing.expect(!requeued.loaned_from_p0_floor);

    // Second P0 reclaims the second occupied loan; third P0 never preempts non-loaned slots.
    try sched.enqueue(.{ .id = 21, .class = .interactive, .prompt_tokens = 128 });
    const p0_b = (try sched.admit()).?;
    try testing.expectEqual(@as(u64, 21), p0_b.id);
    try testing.expect(p0_b.reclaimed_loan_id != null);
    try testing.expectEqual(@as(u64, 2), sched.telemetry.interactive_floor_reclaims);

    try sched.enqueue(.{ .id = 22, .class = .interactive, .prompt_tokens = 128 });
    try testing.expectEqual(@as(?fs.Admission, null), try sched.admit());
}
