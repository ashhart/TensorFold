const std = @import("std");
const t = std.testing;
const sc = @import("root.zig");
const h = @import("test_helpers.zig");

test "property: randomized multi-tenant workload never violates decode ITL SLA or accounting" {
    var prng = std.Random.DefaultPrng.init(0x5107_c0a9_0001);
    const rng = prng.random();
    var tp = h.policy();
    tp.max_slots = 16;
    tp.reserved_decode_slots = 4;
    tp.max_step_tokens = 4_096;
    tp.decode_token_cost_per_slot = 2;
    tp.prefill_chunk_cap_tokens = 1_024;
    tp.kv_page_capacity = 512;
    tp.min_free_kv_pages_for_prefill = 32;
    var table = try sc.SlotTable.init(t.allocator, tp);
    defer table.deinit();
    const sp: sc.SlaPolicy = .{
        .max_tenants = 4,
        .base_step_us = 1_000,
        .per_decode_token_us = 600,
        .per_prefill_token_us = 12,
        .default_itl_budget_us = 30_000,
        .max_prefill_tokens_per_step = 2_048,
    };
    var guard = try sc.SlaGuard.init(t.allocator, sp);
    defer guard.deinit();
    const itls = [_]u32{ 8_000, 14_000, 22_000, 30_000 };
    for (itls, 1..) |itl, tid| {
        try guard.registerTenant(.{
            .tenant_id = tid,
            .max_slots = 8,
            .max_kv_pages = 256,
            .max_decode_itl_us = itl,
            .guaranteed_decode_slots = if (tid <= 2) 1 else 0,
            .weight = @intCast(tid),
        });
    }
    var next_req: u64 = 1;
    var actions: [16]sc.StepAction = undefined;
    var victims: [16]sc.PreemptReceipt = undefined;
    for (0..200) |step_idx| {
        const op = rng.intRangeAtMost(u8, 0, 9);
        if (op <= 3) {
            const tid = rng.intRangeAtMost(u64, 1, 4);
            const is_decode = rng.boolean();
            const prompt: u64 = if (!is_decode and rng.intRangeAtMost(u8, 0, 3) == 0) 131_072 else rng.intRangeAtMost(u64, 16, 4_096);
            const req: sc.AdmitReq = .{
                .request_id = next_req,
                .phase = if (is_decode) .decode else .prefill,
                .committed_tokens = if (is_decode) prompt else 0,
                .total_prompt_tokens = prompt,
                .kv_pages_held = rng.intRangeAtMost(u32, 4, 32),
                .priority_rank = rng.intRangeAtMost(u32, 0, 7),
                .admitted_tick = step_idx,
                .exactness_seal = @splat(@truncate(next_req)),
            };
            next_req += 1;
            _ = guard.admitChecked(&table, tid, req) catch {};
        } else if (op == 4 and table.pages_held > 0) {
            const need = rng.intRangeAtMost(u32, 1, 24);
            _ = guard.preemptChecked(&table, need, &victims) catch {};
        } else if (op == 5 and table.active_count > 0) {
            for (table.slots) |entry| {
                if (entry) |slot| {
                    try guard.finishChecked(&table, slot.request_id);
                    break;
                }
            }
        }
        const res = try guard.planSlaGuardedStep(&table, &actions);
        try t.expect(res.estimated_step_us <= res.budget.effective_itl_budget_us);
        try t.expectEqual(table.decode_count, res.plan.decode_count);
        for (actions[0..res.plan.action_count]) |act| {
            const seal: [32]u8 = @splat(@truncate(act.request_id ^ step_idx));
            try table.commitTokens(act.request_id, act.token_count, seal);
            const slot = table.get(act.request_id).?;
            if (slot.phase == .prefill and slot.committed_tokens == slot.total_prompt_tokens) {
                guard.transitionToDecodeChecked(&table, act.request_id) catch {};
            }
        }
        var sum_slots: u16 = 0;
        var sum_decodes: u16 = 0;
        var sum_pages: u32 = 0;
        for (1..5) |tid| {
            const u = guard.tenantUsage(tid).?;
            sum_slots += u.active_slots;
            sum_decodes += u.decode_slots;
            sum_pages += u.kv_pages_held;
        }
        try t.expectEqual(table.active_count, sum_slots);
        try t.expectEqual(table.decode_count, sum_decodes);
        try t.expectEqual(table.pages_held, sum_pages);
    }
}

test "property: multi-cycle preempt and resume preserves 100 percent of committed tokens" {
    var prng = std.Random.DefaultPrng.init(0x5107_c0a9_0002);
    const rng = prng.random();
    var tp = h.policy();
    tp.max_slots = 12;
    tp.reserved_decode_slots = 2;
    tp.max_step_tokens = 2_048;
    tp.prefill_chunk_cap_tokens = 512;
    tp.kv_page_capacity = 256;
    tp.min_free_kv_pages_for_prefill = 8;
    var table = try sc.SlotTable.init(t.allocator, tp);
    defer table.deinit();
    var ledger = try sc.ResumeLedger.init(t.allocator, 64);
    defer ledger.deinit();
    const stride: u32 = 64;
    var high_water: [64]u64 = @splat(0);
    var parked_ids: [64]u64 = @splat(0);
    var parked_len: usize = 0;
    var next_id: u64 = 1;
    var actions: [12]sc.StepAction = undefined;
    var victims: [12]sc.PreemptReceipt = undefined;
    for (0..120) |tick| {
        if (parked_len > 0 and rng.boolean()) {
            const pick = rng.uintLessThan(usize, parked_len);
            const rid = parked_ids[pick];
            const ckpt = ledger.get(rid).?;
            if (ledger.resumeIntoTable(&table, rid, ckpt.kv_span.committed_pages, ckpt.exactness_seal, ckpt.generation, tick)) |res| {
                try t.expectEqual(high_water[@intCast(rid)], table.slots[res.slot_id].?.committed_tokens);
                parked_ids[pick] = parked_ids[parked_len - 1];
                parked_len -= 1;
            } else |_| {}
        } else if (next_id < 64) {
            const prompt: u64 = rng.intRangeAtMost(u64, 256, 4_096);
            const pages = try sc.KvPageSpan.requiredPages(prompt, stride);
            const req: sc.AdmitReq = .{
                .request_id = next_id,
                .phase = .prefill,
                .committed_tokens = 0,
                .total_prompt_tokens = prompt,
                .kv_pages_held = pages,
                .priority_rank = rng.intRangeAtMost(u32, 0, 5),
                .admitted_tick = tick,
                .exactness_seal = @splat(@truncate(next_id)),
            };
            if (table.admit(req)) |_| {
                next_id += 1;
            } else |_| {}
        }
        const plan = try table.planStep(&actions);
        for (actions[0..plan.action_count]) |act| {
            const seal: [32]u8 = @splat(@truncate(act.request_id +% tick));
            try table.commitTokens(act.request_id, act.token_count, seal);
            const slot = table.get(act.request_id).?;
            try t.expect(slot.committed_tokens >= high_water[@intCast(act.request_id)]);
            high_water[@intCast(act.request_id)] = slot.committed_tokens;
            if (ledger.get(act.request_id) != null) try ledger.verifySlotLineage(slot);
            if (slot.phase == .prefill and slot.committed_tokens == slot.total_prompt_tokens) {
                try table.finish(act.request_id);
                if (ledger.get(act.request_id) != null) try ledger.completeRequest(act.request_id);
            }
        }
        if (table.active_count > 1 and rng.intRangeAtMost(u8, 0, 2) == 0) {
            const need = rng.intRangeAtMost(u32, 1, 32);
            if (ledger.preemptAndCheckpoint(&table, need, 16, stride, &victims)) |sum| {
                for (victims[0..sum.victim_count]) |v| {
                    try t.expectEqual(high_water[@intCast(v.request_id)], v.preserved_committed_tokens);
                    parked_ids[parked_len] = v.request_id;
                    parked_len += 1;
                }
            } else |_| {}
        }
    }
    try t.expectEqual(parked_len, ledger.parked_count);
}

test "property: randomized dense and decode-first relocations are bijective idempotent and rollback safe" {
    var prng = std.Random.DefaultPrng.init(0x5107_c0a9_0003);
    const rng = prng.random();
    for (0..120) |trial| {
        const cap: u16 = rng.intRangeAtMost(u16, 4, 24);
        var tp = h.policy();
        tp.max_slots = cap;
        tp.reserved_decode_slots = 0;
        tp.max_step_tokens = 256;
        tp.kv_page_capacity = 1_024;
        tp.min_free_kv_pages_for_prefill = 0;
        var table = try sc.SlotTable.init(t.allocator, tp);
        defer table.deinit();
        var next_id: u64 = 1;
        const fills = rng.intRangeAtMost(u16, 1, cap);
        for (0..fills) |i| {
            const phase: sc.Phase = if (rng.boolean()) .decode else .prefill;
            var req = h.request(next_id, phase);
            req.priority_rank = rng.intRangeAtMost(u32, 0, 5);
            req.admitted_tick = rng.intRangeAtMost(u64, 0, 8);
            req.committed_tokens = if (phase == .decode) 10 + i else rng.intRangeAtMost(u64, 0, 9);
            _ = try table.admit(req);
            next_id += 1;
        }
        for (1..next_id) |rid| {
            if (rng.intRangeAtMost(u8, 0, 2) == 0) table.finish(rid) catch {};
        }
        var before_slots: [24]?sc.Slot = @splat(null);
        @memcpy(before_slots[0..cap], table.slots);
        if (trial % 2 == 0) {
            var moves: [24]sc.SlotMove = undefined;
            const summary = try table.compactDense(&moves);
            try sc.verifyDenseMoves(before_slots[0..cap], table.slots, moves[0..summary.move_count]);
            const second = try table.compactDense(&moves);
            try t.expectEqual(@as(u16, 0), second.move_count);
        } else {
            var plan = try sc.planBatchRelocation(t.allocator, &table, .decode_first_dense);
            defer plan.deinit();
            if (plan.ops.len > 0) {
                const fail_at = rng.uintLessThan(usize, plan.ops.len);
                const Hook = struct {
                    fail: usize,
                    seen: usize = 0,
                    undone: usize = 0,
                    fn onOp(self: *@This(), _: sc.RelocationOp) !void {
                        if (self.seen == self.fail) return error.OutOfMemory;
                        self.seen += 1;
                    }
                    fn onUndo(self: *@This(), _: sc.RelocationOp) void {
                        self.undone += 1;
                    }
                };
                const snap = h.Snapshot.take(&table);
                var hook: Hook = .{ .fail = fail_at };
                try t.expectError(error.OutOfMemory, sc.applyWithRollback(&plan, &table, &hook, Hook.onOp, Hook.onUndo));
                try t.expectEqual(fail_at, hook.undone);
                try t.expectEqualDeep(snap, h.Snapshot.take(&table));
            }
            try sc.applyToTable(&plan, &table);
            try sc.verifyRelocationBijection(before_slots[0..cap], table.slots, plan.ops, true, true);
            var second = try sc.planBatchRelocation(t.allocator, &table, .decode_first_dense);
            defer second.deinit();
            try t.expectEqual(@as(usize, 0), second.ops.len);
        }
    }
}

test "sla guard and resume ledger make zero allocations after init and preflight overflows" {
    const max = std.math.maxInt(u64);
    var fa = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = 3 });
    var table = try sc.SlotTable.init(fa.allocator(), h.policy());
    defer table.deinit();
    var guard = try sc.SlaGuard.init(fa.allocator(), .{
        .max_tenants = 4,
        .base_step_us = 1_000,
        .per_decode_token_us = 500,
        .per_prefill_token_us = 10,
        .default_itl_budget_us = 20_000,
        .max_prefill_tokens_per_step = 1_024,
    });
    defer guard.deinit();
    var ledger = try sc.ResumeLedger.init(fa.allocator(), 6);
    defer ledger.deinit();
    try guard.registerTenant(.{
        .tenant_id = 1,
        .max_slots = 4,
        .max_kv_pages = 80,
        .max_decode_itl_us = 10_000,
        .guaranteed_decode_slots = 1,
    });
    _ = try guard.admitChecked(&table, 1, h.request(1, .prefill));
    _ = try guard.admitChecked(&table, 1, h.request(2, .decode));
    var actions: [6]sc.StepAction = undefined;
    _ = try guard.planSlaGuardedStep(&table, &actions);
    var victims: [6]sc.PreemptReceipt = undefined;
    _ = try ledger.preemptAndCheckpoint(&table, 5, 0, 16, &victims);
    try t.expectEqual(@as(usize, 3), fa.alloc_index);
    try t.expect(!fa.has_induced_failure);
    guard.counters.guarded_steps = max;
    const snap = h.Snapshot.take(&table);
    try t.expectError(error.Overflow, guard.planSlaGuardedStep(&table, &actions));
    try t.expectEqualDeep(snap, h.Snapshot.take(&table));
    ledger.counters.evictions_discarded = max;
    try t.expectError(error.Overflow, ledger.discardParked(1));
    try t.expect(ledger.get(1) != null);
}
