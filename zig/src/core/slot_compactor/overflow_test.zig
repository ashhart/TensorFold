const std = @import("std");
const t = std.testing;
const sc = @import("root.zig");
const h = @import("test_helpers.zig");
const max = std.math.maxInt(u64);

test "admit overflow and invalid progress leave the entire table unchanged" {
    var table = try sc.SlotTable.init(t.allocator, h.policy());
    defer table.deinit();
    table.counters.admitted = max;
    const before = h.Snapshot.take(&table);
    try t.expectError(error.Overflow, table.admit(h.request(1, .prefill)));
    try t.expectEqualDeep(before, h.Snapshot.take(&table));
    var req = h.request(1, .prefill);
    req.committed_tokens = 11;
    try t.expectError(error.InvalidProgress, table.admit(req));
    req.phase = .decode;
    req.committed_tokens = 9;
    try t.expectError(error.PromptIncomplete, table.admit(req));
    try t.expectEqualDeep(before, h.Snapshot.take(&table));
}

test "finish and transition preflight every lifetime counter" {
    inline for (.{ "finished", "finished_tokens", "transitioned" }) |field| {
        var table = try sc.SlotTable.init(t.allocator, h.policy());
        defer table.deinit();
        var req = h.request(1, .prefill);
        req.committed_tokens = 10;
        _ = try table.admit(req);
        @field(table.counters, field) = max;
        const before = h.Snapshot.take(&table);
        if (comptime std.mem.eql(u8, field, "transitioned")) {
            try t.expectError(error.Overflow, table.transitionToDecode(1));
        } else try t.expectError(error.Overflow, table.finish(1));
        try t.expectEqualDeep(before, h.Snapshot.take(&table));
    }
}

test "plan counter overflow and short output preserve output sentinels and state" {
    inline for (.{ "planned_steps", "planned_token_cost" }) |field| {
        var table = try sc.SlotTable.init(t.allocator, h.policy());
        defer table.deinit();
        _ = try table.admit(h.request(1, .decode));
        @field(table.counters, field) = max;
        const before = h.Snapshot.take(&table);
        var actions: [6]sc.StepAction = @splat(.{
            .request_id = 99,
            .slot_id = 99,
            .phase = .prefill,
            .token_count = 99,
            .budget_cost = 99,
        });
        const output = actions;
        try t.expectError(error.OutputTooSmall, table.planStep(actions[0..0]));
        try t.expectError(error.Overflow, table.planStep(&actions));
        try t.expectEqualDeep(before, h.Snapshot.take(&table));
        try t.expectEqualDeep(output, actions);
    }
}

test "preemption preflights every lifetime total before exposing receipts or freeing slots" {
    inline for (.{ "preempted", "preserved_tokens", "released_pages" }) |field| {
        var table = try sc.SlotTable.init(t.allocator, h.policy());
        defer table.deinit();
        _ = try table.admit(h.request(1, .decode));
        @field(table.counters, field) = max;
        const before = h.Snapshot.take(&table);
        var receipts: [6]sc.PreemptReceipt = @splat(.{
            .request_id = 99,
            .slot_id = 99,
            .preserved_committed_tokens = 99,
            .released_kv_pages = 99,
            .exactness_seal = @splat(99),
        });
        const output = receipts;
        try t.expectError(error.Overflow, table.preemptForMemory(1, &receipts));
        try t.expectEqualDeep(before, h.Snapshot.take(&table));
        try t.expectEqualDeep(output, receipts);
    }
}

test "preempt summary token overflow is atomic even when individual slots are valid" {
    var table = try sc.SlotTable.init(t.allocator, h.policy());
    defer table.deinit();
    var req = h.request(1, .decode);
    req.committed_tokens = max;
    _ = try table.admit(req);
    req.request_id = 2;
    _ = try table.admit(req);
    const before = h.Snapshot.take(&table);
    var receipts: [6]sc.PreemptReceipt = undefined;
    try t.expectError(error.Overflow, table.preemptForMemory(10, &receipts));
    try t.expectEqualDeep(before, h.Snapshot.take(&table));
}

test "compaction preflights both lifetime counters before producing moves" {
    inline for (.{ "compactions", "moved_slots" }) |field| {
        var table = try sc.SlotTable.init(t.allocator, h.policy());
        defer table.deinit();
        _ = try table.admit(h.request(1, .prefill));
        _ = try table.admit(h.request(2, .decode));
        try table.finish(1);
        @field(table.counters, field) = max;
        const before = h.Snapshot.take(&table);
        var moves: [6]sc.SlotMove = @splat(.{ .request_id = 99, .from = 99, .to = 99 });
        const output = moves;
        try t.expectError(error.Overflow, table.compactDense(&moves));
        try t.expectEqualDeep(before, h.Snapshot.take(&table));
        try t.expectEqualDeep(output, moves);
    }
}

test "committed token overflow refuses both per-slot and lifetime additions before seal update" {
    for ([_]bool{ false, true }) |lifetime| {
        var table = try sc.SlotTable.init(t.allocator, h.policy());
        defer table.deinit();
        var req = h.request(1, .decode);
        if (!lifetime) req.committed_tokens = max;
        _ = try table.admit(req);
        if (lifetime) table.counters.committed_tokens = max;
        const before = h.Snapshot.take(&table);
        try t.expectError(error.Overflow, table.commitTokens(1, 1, @splat(99)));
        try t.expectEqualDeep(before, h.Snapshot.take(&table));
    }
}

test "page accounting overflow and decode cost multiplication overflow are fail closed" {
    var p = h.policy();
    p.kv_page_capacity = std.math.maxInt(u32);
    p.decode_token_cost_per_slot = std.math.maxInt(u32);
    p.max_step_tokens = std.math.maxInt(u32);
    var table = try sc.SlotTable.init(t.allocator, p);
    defer table.deinit();
    var req = h.request(1, .decode);
    req.kv_pages_held = std.math.maxInt(u32);
    _ = try table.admit(req);
    const before = h.Snapshot.take(&table);
    try t.expectError(error.Overflow, table.admit(h.request(2, .decode)));
    req = h.request(2, .prefill);
    try t.expectError(error.Overflow, table.admit(req));
    try t.expectEqualDeep(before, h.Snapshot.take(&table));
}
