const std = @import("std");
const t = std.testing;
const sc = @import("root.zig");
const h = @import("test_helpers.zig");

test {
    _ = @import("overflow_test.zig");
    _ = @import("controllers_test.zig");
    _ = @import("property_test.zig");
}

test "policy rejects every invalid boundary before allocation" {
    const cases = .{
        .{ "max_slots", 0, error.InvalidSlotCount },
        .{ "max_slots", 257, error.InvalidSlotCount },
        .{ "reserved_decode_slots", 7, error.InvalidDecodeReservation },
        .{ "max_step_tokens", 0, error.InvalidStepBudget },
        .{ "decode_token_cost_per_slot", 0, error.InvalidDecodeCost },
        .{ "prefill_chunk_cap_tokens", 0, error.InvalidPrefillCap },
        .{ "kv_page_capacity", 0, error.InvalidPageCapacity },
        .{ "min_free_kv_pages_for_prefill", 101, error.InvalidPageReserve },
    };
    inline for (cases) |case| {
        var p = h.policy();
        @field(p, case[0]) = case[1];
        try t.expectError(case[2], sc.SlotTable.init(t.failing_allocator, p));
    }
    var p = h.policy();
    p.max_slots = 1;
    p.reserved_decode_slots = 1;
    p.max_step_tokens = 1;
    p.decode_token_cost_per_slot = 1;
    p.prefill_chunk_cap_tokens = 1;
    p.kv_page_capacity = 1;
    p.min_free_kv_pages_for_prefill = 1;
    try p.validate();
    p.max_slots = 256;
    p.reserved_decode_slots = 0;
    try p.validate();
}

test "prefill flood leaves decode reservations usable and plans all decodes first" {
    var table = try sc.SlotTable.init(t.allocator, h.policy());
    defer table.deinit();
    for (1..5) |id| _ = try table.admit(h.request(id, .prefill));
    const before = h.Snapshot.take(&table);
    try t.expectError(error.DecodeReserved, table.admit(h.request(5, .prefill)));
    try t.expectEqualDeep(before, h.Snapshot.take(&table));
    _ = try table.admit(h.request(90, .decode));
    _ = try table.admit(h.request(91, .decode));
    var actions: [6]sc.StepAction = undefined;
    const plan = try table.planStep(&actions);
    try t.expectEqual(@as(u16, 2), plan.decode_count);
    try t.expectEqual(@as(u16, 2), plan.prefill_count);
    try t.expectEqual(@as(u32, 12), plan.token_cost);
    for (actions[0..2]) |action| {
        try t.expectEqual(sc.Phase.decode, action.phase);
        try t.expectEqual(@as(u32, 1), action.token_count);
        try t.expectEqual(@as(u32, 2), action.budget_cost);
    }
    for (actions[2..plan.action_count], 1..) |action, id| {
        try t.expectEqual(@as(u64, id), action.request_id);
        try t.expectEqual(@as(u32, 4), action.token_count);
    }
    try t.expectEqual(@as(u64, 0), table.get(1).?.committed_tokens);
    try t.expectError(error.SlotsFull, table.admit(h.request(92, .decode)));
}

test "decode occupants consume the reservation without reducing prefill allowance" {
    var table = try sc.SlotTable.init(t.allocator, h.policy());
    defer table.deinit();
    _ = try table.admit(h.request(90, .decode));
    _ = try table.admit(h.request(91, .decode));
    for (1..5) |id| _ = try table.admit(h.request(id, .prefill));
    try t.expectEqual(@as(u16, 6), table.active_count);
}

test "duplicate request and memory reserve refusals have no partial mutation" {
    var table = try sc.SlotTable.init(t.allocator, h.policy());
    defer table.deinit();
    var req = h.request(1, .prefill);
    req.kv_pages_held = 90;
    _ = try table.admit(req);
    const before = h.Snapshot.take(&table);
    try t.expectError(error.DuplicateRequest, table.admit(req));
    req.request_id = 2;
    req.kv_pages_held = 1;
    try t.expectError(error.PrefillPageReserve, table.admit(req));
    req.kv_pages_held = 11;
    try t.expectError(error.InsufficientPages, table.admit(req));
    try t.expectEqualDeep(before, h.Snapshot.take(&table));
    req = h.request(2, .decode);
    req.kv_pages_held = 10;
    _ = try table.admit(req);
    try t.expectEqual(@as(u32, 100), table.pages_held);
}

test "six admission permutations produce the same decode and prefill request order" {
    const orders = [_][3]usize{
        .{ 0, 1, 2 }, .{ 0, 2, 1 }, .{ 1, 0, 2 }, .{ 1, 2, 0 }, .{ 2, 0, 1 }, .{ 2, 1, 0 },
    };
    var reqs = [_]sc.AdmitReq{ h.request(30, .prefill), h.request(10, .prefill), h.request(20, .prefill) };
    for (&reqs) |*req| {
        req.priority_rank = 2;
        req.admitted_tick = 7;
    }
    for (orders) |order| {
        var table = try sc.SlotTable.init(t.allocator, h.policy());
        defer table.deinit();
        for (order) |index| _ = try table.admit(reqs[index]);
        _ = try table.admit(h.request(99, .decode));
        var actions: [6]sc.StepAction = undefined;
        const plan = try table.planStep(&actions);
        try t.expectEqual(@as(u16, 4), plan.action_count);
        for (actions[0..4], [_]u64{ 99, 10, 20, 30 }, [_]u32{ 1, 4, 4, 2 }) |action, id, tokens| {
            try t.expectEqual(id, action.request_id);
            try t.expectEqual(tokens, action.token_count);
        }
    }
}

test "prefill ordering uses priority then tick before request id" {
    var table = try sc.SlotTable.init(t.allocator, h.policy());
    defer table.deinit();
    var a = h.request(1, .prefill);
    var b = h.request(2, .prefill);
    var c = h.request(3, .prefill);
    a.priority_rank = 5;
    b.priority_rank = 1;
    c.priority_rank = 1;
    b.admitted_tick = 8;
    c.admitted_tick = 7;
    for ([_]sc.AdmitReq{ a, b, c }) |req| _ = try table.admit(req);
    var actions: [6]sc.StepAction = undefined;
    _ = try table.planStep(&actions);
    for (actions[0..3], [_]u64{ 3, 2, 1 }) |action, id| try t.expectEqual(id, action.request_id);
}

test "completed prefills are skipped and partial chunks never overrun prompt or budget" {
    var table = try sc.SlotTable.init(t.allocator, h.policy());
    defer table.deinit();
    var req = h.request(1, .prefill);
    req.committed_tokens = 10;
    _ = try table.admit(req);
    req = h.request(2, .prefill);
    req.committed_tokens = 9;
    _ = try table.admit(req);
    var actions: [6]sc.StepAction = undefined;
    const plan = try table.planStep(&actions);
    try t.expectEqual(@as(u16, 1), plan.action_count);
    try t.expectEqual(@as(u32, 1), actions[0].token_count);
    try t.expectEqual(@as(u64, 9), table.get(2).?.committed_tokens);
}

test "admission and transition refuse decode budget overcommit atomically" {
    var p = h.policy();
    p.max_step_tokens = 2;
    var table = try sc.SlotTable.init(t.allocator, p);
    defer table.deinit();
    _ = try table.admit(h.request(1, .decode));
    var req = h.request(2, .prefill);
    req.committed_tokens = 10;
    _ = try table.admit(req);
    const before = h.Snapshot.take(&table);
    try t.expectError(error.DecodeBudgetExceeded, table.admit(h.request(3, .decode)));
    try t.expectError(error.DecodeBudgetExceeded, table.transitionToDecode(2));
    try t.expectEqualDeep(before, h.Snapshot.take(&table));
    var actions: [6]sc.StepAction = undefined;
    const plan = try table.planStep(&actions);
    try t.expectEqual(@as(u16, 1), plan.action_count);
    try t.expectEqual(sc.Phase.decode, actions[0].phase);
}

test "memory pressure receipts preserve every committed token and seal through readmission" {
    var table = try sc.SlotTable.init(t.allocator, h.policy());
    defer table.deinit();
    var reqs = [_]sc.AdmitReq{ h.request(1, .decode), h.request(2, .prefill), h.request(3, .prefill) };
    reqs[1].committed_tokens = 7;
    reqs[2].pinned = true;
    for (reqs) |req| _ = try table.admit(req);
    var receipts: [6]sc.PreemptReceipt = undefined;
    const summary = try table.preemptForMemory(10, &receipts);
    try t.expectEqual(@as(u16, 2), summary.victim_count);
    try t.expectEqual(@as(u64, 18), summary.preserved_committed_tokens);
    try t.expectEqual(@as(u32, 10), summary.released_kv_pages);
    try t.expectEqual(@as(u64, 2), receipts[0].request_id);
    try t.expectEqual(@as(u64, 1), receipts[1].request_id);
    for (receipts[0..summary.victim_count]) |receipt| {
        const original = reqs[@intCast(receipt.request_id - 1)];
        try t.expectEqual(original.committed_tokens, receipt.preserved_committed_tokens);
        try t.expectEqualDeep(original.exactness_seal, receipt.exactness_seal);
        try t.expect(table.get(receipt.request_id) == null);
        var restored = original;
        restored.committed_tokens = receipt.preserved_committed_tokens;
        restored.exactness_seal = receipt.exactness_seal;
        _ = try table.admit(restored);
        try t.expectEqualDeep(original.exactness_seal, table.get(original.request_id).?.exactness_seal);
    }
    try t.expect(table.get(3).?.pinned);
}

test "preemption ranks uncommitted prefills then priority and newest with deterministic ties" {
    var table = try sc.SlotTable.init(t.allocator, h.policy());
    defer table.deinit();
    var reqs = [_]sc.AdmitReq{
        h.request(1, .prefill), h.request(2, .prefill), h.request(3, .prefill), h.request(4, .decode),
    };
    reqs[0].committed_tokens = 1;
    reqs[1].priority_rank = 4;
    reqs[1].admitted_tick = 8;
    reqs[2].priority_rank = 4;
    reqs[2].admitted_tick = 8;
    var receipts: [6]sc.PreemptReceipt = undefined;
    for (reqs) |req| _ = try table.admit(req);
    const summary = try table.preemptForMemory(20, &receipts);
    try t.expectEqual(@as(u16, 4), summary.victim_count);
    for (receipts[0..4], [_]u64{ 3, 2, 1, 4 }) |receipt, id| try t.expectEqual(id, receipt.request_id);
}

test "preemption avoids oversized victims when a fitting victim exists and stops at target" {
    var table = try sc.SlotTable.init(t.allocator, h.policy());
    defer table.deinit();
    var big = h.request(3, .prefill);
    big.kv_pages_held = 9;
    var small = h.request(2, .prefill);
    small.kv_pages_held = 3;
    _ = try table.admit(big);
    _ = try table.admit(small);
    var receipts: [6]sc.PreemptReceipt = undefined;
    const first = try table.preemptForMemory(3, &receipts);
    try t.expectEqual(@as(u32, 3), first.released_kv_pages);
    try t.expectEqual(@as(u16, 1), first.victim_count);
    try t.expectEqual(@as(u64, 2), receipts[0].request_id);
    const last = try table.preemptForMemory(1, &receipts);
    try t.expectEqual(@as(u16, 1), last.victim_count);
    try t.expectEqual(@as(u32, 9), last.released_kv_pages);
}

test "insufficient preemptible memory and short output leave all state and output intact" {
    var table = try sc.SlotTable.init(t.allocator, h.policy());
    defer table.deinit();
    var req = h.request(1, .decode);
    req.pinned = true;
    _ = try table.admit(req);
    _ = try table.admit(h.request(2, .prefill));
    const before = h.Snapshot.take(&table);
    var receipts: [1]sc.PreemptReceipt = @splat(.{
        .request_id = 99,
        .slot_id = 99,
        .preserved_committed_tokens = 99,
        .released_kv_pages = 99,
        .exactness_seal = @splat(99),
    });
    const output_before = receipts;
    try t.expectError(error.InsufficientPreemptiblePages, table.preemptForMemory(6, &receipts));
    try t.expectError(error.OutputTooSmall, table.preemptForMemory(5, receipts[0..0]));
    try t.expectEqualDeep(before, h.Snapshot.take(&table));
    try t.expectEqualDeep(output_before, receipts);
    const zero = try table.preemptForMemory(0, receipts[0..0]);
    try t.expectEqual(@as(u16, 0), zero.victim_count);
    try t.expectEqualDeep(before, h.Snapshot.take(&table));
}

test "dense compaction preserves complete slot records and is idempotent" {
    var table = try sc.SlotTable.init(t.allocator, h.policy());
    defer table.deinit();
    for (1..5) |id| _ = try table.admit(h.request(id, if (id == 4) .decode else .prefill));
    try table.finish(1);
    try table.finish(3);
    const before = h.Snapshot.take(&table);
    var moves: [6]sc.SlotMove = undefined;
    try t.expectError(error.OutputTooSmall, table.compactDense(moves[0..1]));
    try t.expectEqualDeep(before, h.Snapshot.take(&table));
    const result = try table.compactDense(&moves);
    try t.expectEqual(@as(u16, 2), result.active_count);
    try t.expectEqual(@as(u16, 2), result.move_count);
    for ([_]u64{ 2, 4 }, 0..) |id, index| {
        var expected = before.slots[@intCast(id - 1)].?;
        expected.slot_id = @intCast(index);
        try t.expectEqualDeep(expected, table.slots[index].?);
        try t.expectEqual(id, moves[index].request_id);
        try t.expectEqual(@as(u16, @intCast(id - 1)), moves[index].from);
        try t.expectEqual(@as(u16, @intCast(index)), moves[index].to);
    }
    for (table.slots[2..]) |slot| try t.expect(slot == null);
    const dense = h.Snapshot.take(&table);
    try t.expectEqual(@as(u16, 0), (try table.compactDense(moves[0..0])).move_count);
    try t.expectEqualDeep(dense, h.Snapshot.take(&table));
    try table.commitTokens(4, 1, @splat(88));
    try t.expectEqual(@as(u64, 12), table.get(4).?.committed_tokens);
    try table.finish(4);
    try t.expectEqual(@as(u32, 5), table.pages_held);
}

test "lifecycle commits update seals and transition only after complete prompt" {
    var table = try sc.SlotTable.init(t.allocator, h.policy());
    defer table.deinit();
    _ = try table.admit(h.request(1, .prefill));
    const before = h.Snapshot.take(&table);
    try t.expectError(error.PromptIncomplete, table.transitionToDecode(1));
    try t.expectError(error.UnknownRequest, table.finish(9));
    try t.expectError(error.UnknownRequest, table.transitionToDecode(9));
    try t.expectError(error.UnknownRequest, table.commitTokens(9, 1, @splat(0)));
    try t.expectError(error.InvalidProgress, table.commitTokens(1, 11, @splat(0)));
    try t.expectEqualDeep(before, h.Snapshot.take(&table));
    try table.commitTokens(1, 10, @splat(7));
    try table.transitionToDecode(1);
    try t.expectError(error.AlreadyDecoding, table.transitionToDecode(1));
    try table.commitTokens(1, 2, @splat(8));
    try t.expectEqualDeep(@as([32]u8, @splat(8)), table.get(1).?.exactness_seal);
    try table.finish(1);
    try t.expectEqual(@as(u64, 12), table.counters.finished_tokens);
    try t.expectEqual(@as(u64, 12), table.counters.committed_tokens);
    try t.expectEqual(@as(u16, 0), table.active_count);
    try t.expectEqual(@as(u32, 0), table.pages_held);
}

fn allocationScenario(allocator: std.mem.Allocator) !void {
    var table = try sc.SlotTable.init(allocator, h.policy());
    defer table.deinit();
    _ = try table.admit(h.request(1, .prefill));
    _ = try table.admit(h.request(2, .decode));
    var actions: [6]sc.StepAction = undefined;
    _ = try table.planStep(&actions);
    try table.commitTokens(1, 10, @splat(11));
    try table.transitionToDecode(1);
    var receipts: [6]sc.PreemptReceipt = undefined;
    _ = try table.preemptForMemory(5, &receipts);
    var moves: [6]sc.SlotMove = undefined;
    _ = try table.compactDense(&moves);
    for (table.slots) |entry| {
        if (entry) |slot| try table.finish(slot.request_id);
    }
}

test "all allocation failures are leak free across the complete lifecycle" {
    try std.testing.checkAllAllocationFailures(t.allocator, allocationScenario, .{});
}

test "hot paths make zero allocations after init" {
    var failing = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = 1 });
    try allocationScenario(failing.allocator());
    try t.expectEqual(@as(usize, 1), failing.alloc_index);
    try t.expect(!failing.has_induced_failure);
}

test "all 256 slots support decode planning with an exactly sized output" {
    var p = h.policy();
    p.max_slots = 256;
    p.reserved_decode_slots = 256;
    p.max_step_tokens = 512;
    p.kv_page_capacity = 1280;
    var table = try sc.SlotTable.init(t.allocator, p);
    defer table.deinit();
    for (0..256) |id| _ = try table.admit(h.request(id, .decode));
    var actions: [256]sc.StepAction = undefined;
    const plan = try table.planStep(&actions);
    try t.expectEqual(@as(u16, 256), plan.decode_count);
    try t.expectEqual(@as(u32, 512), plan.token_cost);
    for (actions, 0..) |action, id| try t.expectEqual(@as(u64, id), action.request_id);
}

test "prefill victims protect decode even when a decode page count fits exactly" {
    var table = try sc.SlotTable.init(t.allocator, h.policy());
    defer table.deinit();
    var req = h.request(1, .prefill);
    req.kv_pages_held = 6;
    _ = try table.admit(req);
    req = h.request(2, .decode);
    req.kv_pages_held = 4;
    _ = try table.admit(req);
    var receipts: [6]sc.PreemptReceipt = undefined;
    const summary = try table.preemptForMemory(4, &receipts);
    try t.expectEqual(@as(u16, 1), summary.victim_count);
    try t.expectEqual(@as(u64, 1), receipts[0].request_id);
    try t.expect(table.get(2) != null);
}

test "preemption order is invariant across all six physical admission permutations" {
    const orders = [_][3]usize{
        .{ 0, 1, 2 }, .{ 0, 2, 1 }, .{ 1, 0, 2 }, .{ 1, 2, 0 }, .{ 2, 0, 1 }, .{ 2, 1, 0 },
    };
    var reqs = [_]sc.AdmitReq{ h.request(1, .prefill), h.request(2, .prefill), h.request(3, .decode) };
    reqs[0].priority_rank = 2;
    reqs[0].admitted_tick = 8;
    reqs[1].priority_rank = 2;
    reqs[1].admitted_tick = 9;
    for (orders) |order| {
        var table = try sc.SlotTable.init(t.allocator, h.policy());
        defer table.deinit();
        for (order) |index| _ = try table.admit(reqs[index]);
        var receipts: [6]sc.PreemptReceipt = undefined;
        const summary = try table.preemptForMemory(15, &receipts);
        try t.expectEqual(@as(u16, 3), summary.victim_count);
        for (receipts[0..3], [_]u64{ 2, 1, 3 }) |receipt, id| {
            try t.expectEqual(id, receipt.request_id);
            try t.expectEqualDeep(reqs[@intCast(id - 1)].exactness_seal, receipt.exactness_seal);
        }
    }
}

test "empty operations zero page victims and all pinned tables refuse without mutation" {
    var table = try sc.SlotTable.init(t.allocator, h.policy());
    defer table.deinit();
    var actions: [0]sc.StepAction = .{};
    try t.expectEqual(@as(u16, 0), (try table.planStep(&actions)).action_count);
    var moves: [0]sc.SlotMove = .{};
    try t.expectEqual(@as(u16, 0), (try table.compactDense(&moves)).move_count);
    var receipts: [6]sc.PreemptReceipt = undefined;
    try t.expectError(error.InsufficientPreemptiblePages, table.preemptForMemory(1, &receipts));
    var req = h.request(1, .prefill);
    req.kv_pages_held = 0;
    _ = try table.admit(req);
    req = h.request(2, .decode);
    req.pinned = true;
    _ = try table.admit(req);
    const before = h.Snapshot.take(&table);
    try t.expectError(error.InsufficientPreemptiblePages, table.preemptForMemory(1, &receipts));
    try t.expectEqualDeep(before, h.Snapshot.take(&table));
}

test "a complete 128K prefill schedules every active decode before each bounded prompt chunk" {
    var p = h.policy();
    p.max_step_tokens = 1028;
    p.prefill_chunk_cap_tokens = 1024;
    var table = try sc.SlotTable.init(t.allocator, p);
    defer table.deinit();
    var req = h.request(1, .prefill);
    req.total_prompt_tokens = 131072;
    _ = try table.admit(req);
    _ = try table.admit(h.request(2, .decode));
    _ = try table.admit(h.request(3, .decode));
    var actions: [6]sc.StepAction = undefined;
    for (0..128) |tick| {
        const plan = try table.planStep(&actions);
        try t.expectEqual(@as(u16, 3), plan.action_count);
        try t.expectEqual(@as(u16, 2), plan.decode_count);
        try t.expectEqual(@as(u32, 1028), plan.token_cost);
        try t.expectEqual(sc.Phase.decode, actions[0].phase);
        try t.expectEqual(sc.Phase.decode, actions[1].phase);
        try t.expectEqual(@as(u64, 1), actions[2].request_id);
        for (actions[0..plan.action_count]) |action|
            try table.commitTokens(action.request_id, action.token_count, @splat(@truncate(tick)));
    }
    try t.expectEqual(@as(u64, 131072), table.get(1).?.committed_tokens);
    try t.expectEqual(@as(u64, 139), table.get(2).?.committed_tokens);
    try t.expectEqual(@as(u64, 139), table.get(3).?.committed_tokens);
    try table.transitionToDecode(1);
    try t.expectEqual(@as(u16, 3), (try table.planStep(&actions)).decode_count);
}

test "oversized final victims prune redundant earlier victims before output capacity checks" {
    var table = try sc.SlotTable.init(t.allocator, h.policy());
    defer table.deinit();
    var req = h.request(1, .prefill);
    req.kv_pages_held = 5;
    req.priority_rank = 9;
    _ = try table.admit(req);
    req = h.request(2, .prefill);
    req.kv_pages_held = 6;
    _ = try table.admit(req);
    var receipts: [1]sc.PreemptReceipt = undefined;
    const summary = try table.preemptForMemory(6, &receipts);
    try t.expectEqual(@as(u16, 1), summary.victim_count);
    try t.expectEqual(@as(u32, 6), summary.released_kv_pages);
    try t.expectEqual(@as(u64, 2), receipts[0].request_id);
    try t.expect(table.get(1) != null);
    try t.expectEqual(@as(u64, 1), table.counters.preempted);
}

test "victim selection uses lowest priority then newest and earliest partial progress" {
    var table = try sc.SlotTable.init(t.allocator, h.policy());
    defer table.deinit();
    var reqs = [_]sc.AdmitReq{ h.request(1, .prefill), h.request(2, .prefill), h.request(3, .prefill) };
    for (&reqs) |*req| {
        req.priority_rank = 4;
        req.admitted_tick = 9;
        req.committed_tokens = 5;
    }
    reqs[0].priority_rank = 3;
    reqs[1].committed_tokens = 4;
    for (reqs) |req| _ = try table.admit(req);
    var receipts: [3]sc.PreemptReceipt = undefined;
    _ = try table.preemptForMemory(15, &receipts);
    for (receipts, [_]u64{ 2, 3, 1 }) |receipt, id| try t.expectEqual(id, receipt.request_id);
}
