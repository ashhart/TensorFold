const std = @import("std");
const p = @import("planner.zig");
const m = @import("exact_merge.zig");
const expect = std.testing.expect;
const equal = std.testing.expectEqual;
const fails = std.testing.expectError;

fn config() p.Config {
    return .{
        .enabled = true,
        .pcie_bytes_per_second = 1_000_000_000,
        .gpu_bytes_per_second = 1_000_000_000,
        .cpu_bytes_per_second = 2_000_000_000,
        .cpu_setup_ns = 10,
        .gpu_tail_ns = 100,
        .max_cpu_experts_per_step = 64,
        .cpu_budget_ns = 10_000,
    };
}

fn slot(residency: p.Residency) p.Slot {
    return .{ .expert_id = 7, .weight = 1, .residency = residency, .expert_bytes = 100 };
}

test "default disabled validates inputs but bypasses timing and returns only gpu_only" {
    const c: p.Config = .{
        .pcie_bytes_per_second = std.math.floatMin(f64),
        .gpu_bytes_per_second = std.math.floatMin(f64),
        .cpu_bytes_per_second = std.math.floatMin(f64),
    };
    const result = try p.plan(&.{ slot(.gpu_resident), slot(.host_ram), slot(.nvme_cold) }, c);
    try equal(@as(usize, 3), result.top_k);
    for (result.dispatch) |dispatch| try equal(p.Dispatch.gpu_only, dispatch);
    try equal(@as(usize, 0), result.cpu_experts);
    try equal(@as(u64, 0), result.cpu_completion_ns);
    try equal(@as(u64, 0), result.gpu_completion_ns);
    try equal(@as(u64, 0), result.gpu_only_completion_ns);
}

test "residency partition only permits host RAM coexecution" {
    const result = try p.plan(&.{ slot(.gpu_resident), slot(.host_ram), slot(.nvme_cold) }, config());
    try equal(p.Dispatch.gpu_resident, result.dispatch[0]);
    try equal(p.Dispatch.cpu_coexec, result.dispatch[1]);
    try equal(p.Dispatch.gpu_streamed_h2d, result.dispatch[2]);
    try equal(@as(u64, 60), result.cpu_completion_ns);
    try equal(@as(u64, 400), result.gpu_completion_ns);
    try equal(@as(u64, 600), result.gpu_only_completion_ns);
}

test "roofline strict boundary rejects ties and slower CPU" {
    var c = config();
    c.cpu_bytes_per_second = 1_000_000_000;
    for ([_]u64{ 99, 100, 101 }) |setup| {
        c.cpu_setup_ns = setup;
        const result = try p.plan(&.{ slot(.host_ram), slot(.gpu_resident) }, c);
        try equal(if (setup == 99) p.Dispatch.cpu_coexec else .gpu_streamed_h2d, result.dispatch[0]);
    }
}

test "CPU cannot extend the remaining GPU critical path" {
    var c = config();
    c.gpu_tail_ns = 10;
    const result = try p.plan(&.{slot(.host_ram)}, c);
    try equal(p.Dispatch.gpu_streamed_h2d, result.dispatch[0]);
    c.gpu_tail_ns = 60;
    const boundary = try p.plan(&.{slot(.host_ram)}, c);
    try equal(p.Dispatch.cpu_coexec, boundary.dispatch[0]);
    try equal(boundary.cpu_completion_ns, boundary.gpu_completion_ns);
}

test "serial CPU queue respects strict wait for cumulative completion" {
    var c = config();
    c.cpu_setup_ns = 0;
    c.cpu_bytes_per_second = 1_000_000_000;
    const result = try p.plan(&.{ slot(.host_ram), slot(.host_ram), slot(.gpu_resident) }, c);
    try equal(p.Dispatch.cpu_coexec, result.dispatch[0]);
    try equal(p.Dispatch.gpu_streamed_h2d, result.dispatch[1]);
    try equal(@as(u64, 100), result.cpu_completion_ns);
}

test "count and nanosecond budgets are inclusive and zero caps forbid CPU" {
    const slots = [_]p.Slot{ slot(.host_ram), slot(.host_ram), slot(.host_ram) };
    var c = config();
    c.gpu_tail_ns = 1000;
    c.max_cpu_experts_per_step = 1;
    try equal(@as(usize, 1), (try p.plan(&slots, c)).cpu_experts);
    c.max_cpu_experts_per_step = 64;
    c.cpu_budget_ns = 119;
    try equal(@as(usize, 1), (try p.plan(&slots, c)).cpu_experts);
    c.cpu_budget_ns = 120;
    try equal(@as(usize, 2), (try p.plan(&slots, c)).cpu_experts);
    c.cpu_budget_ns = 0;
    try equal(@as(usize, 0), (try p.plan(&slots, c)).cpu_experts);
    c.cpu_budget_ns = 1000;
    c.max_cpu_experts_per_step = 0;
    try equal(@as(usize, 0), (try p.plan(&slots, c)).cpu_experts);
}

test "routing priority can skip an expensive expert and accept a later one" {
    var slots = [_]p.Slot{ slot(.host_ram), slot(.host_ram) };
    slots[0].expert_bytes = 1000;
    var c = config();
    c.cpu_budget_ns = 60;
    const result = try p.plan(&slots, c);
    try equal(p.Dispatch.gpu_streamed_h2d, result.dispatch[0]);
    try equal(p.Dispatch.cpu_coexec, result.dispatch[1]);
}

test "rates round upward exactly for fractional and extreme binary values" {
    var c = config();
    c.cpu_setup_ns = 0;
    c.cpu_bytes_per_second = 3_000_000_000;
    var s = slot(.host_ram);
    s.expert_bytes = 4;
    try equal(@as(u64, 2), (try p.plan(&.{s}, c)).cpu_completion_ns);
    c.cpu_bytes_per_second = std.math.floatMax(f64);
    try equal(@as(u64, 1), (try p.plan(&.{s}, c)).cpu_completion_ns);
    c.cpu_bytes_per_second = @bitCast(@as(u64, 1));
    try fails(error.Overflow, p.plan(&.{s}, c));
    c.cpu_bytes_per_second = @bitCast(@as(u64, 0x3ff0_0000_0000_0001));
    s.expert_bytes = 1;
    c.gpu_tail_ns = 2_000_000_000;
    c.cpu_budget_ns = 2_000_000_000;
    try equal(@as(u64, 1_000_000_000), (try p.plan(&.{s}, c)).cpu_completion_ns);
}

test "planner rejects empty and oversized top k, invalid sizes and CPU limits" {
    try fails(error.EmptyRouting, p.plan(&.{}, config()));
    const too_many: [65]p.Slot = @splat(slot(.host_ram));
    try fails(error.TooManySlots, p.plan(&too_many, config()));
    var s = slot(.host_ram);
    s.expert_bytes = 0;
    try fails(error.InvalidExpertSize, p.plan(&.{s}, config()));
    var c = config();
    c.max_cpu_experts_per_step = 65;
    try fails(error.InvalidCpuLimit, p.plan(&.{slot(.host_ram)}, c));
}

test "planner rejects every nonfinite or nonpositive bandwidth even when disabled" {
    for ([_]f64{ 0, -0.0, -1, std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64) }) |rate| {
        for (0..3) |field| {
            var c = config();
            if (field == 0) c.pcie_bytes_per_second = rate;
            if (field == 1) c.gpu_bytes_per_second = rate;
            if (field == 2) c.cpu_bytes_per_second = rate;
            try fails(error.InvalidBandwidth, p.plan(&.{slot(.host_ram)}, c));
            c.enabled = false;
            try fails(error.InvalidBandwidth, p.plan(&.{slot(.host_ram)}, c));
        }
    }
}

test "planner rejects nonfinite and negative weights and accepts zero" {
    var s = slot(.host_ram);
    for ([_]f32{ -1, std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |weight| {
        s.weight = weight;
        try fails(error.InvalidWeight, p.plan(&.{s}, config()));
    }
    s.weight = 0;
    _ = try p.plan(&.{s}, config());
}

test "planner checked arithmetic rejects duration, setup, wait and aggregate overflow" {
    var c = config();
    var s = slot(.host_ram);
    s.expert_bytes = std.math.maxInt(u64);
    c.pcie_bytes_per_second = 1;
    try fails(error.Overflow, p.plan(&.{s}, c));
    s = slot(.host_ram);
    c = config();
    c.cpu_setup_ns = std.math.maxInt(u64);
    try fails(error.Overflow, p.plan(&.{s}, c));
    c = config();
    c.gpu_tail_ns = std.math.maxInt(u64);
    try fails(error.Overflow, p.plan(&.{s}, c));
    c = config();
    s.expert_bytes = std.math.maxInt(u64) / 3;
    try fails(error.Overflow, p.plan(&.{ s, s }, c));
}

test "largest representable GPU timeline is accepted without rounding or wrapping" {
    var c = config();
    c.gpu_tail_ns = 0;
    var s = slot(.gpu_resident);
    s.expert_bytes = std.math.maxInt(u64);
    try equal(std.math.maxInt(u64), (try p.plan(&.{s}, c)).gpu_completion_ns);
    c.gpu_tail_ns = 1;
    try fails(error.Overflow, p.plan(&.{s}, c));
}

fn sameBytes(a: []const f32, b: []const f32) !void {
    try expect(std.mem.eql(u8, std.mem.sliceAsBytes(a), std.mem.sliceAsBytes(b)));
}

test "merge fail closed rejection preserves bitmap, stored rows and output" {
    var storage: [4]f32 = @splat(77);
    var merge = try m.Merge.init(&.{ 2, 1 }, &.{ 1, 1 }, 2, &storage, .routing_slot);
    var out: [2]f32 = @splat(99);
    try fails(error.IncompleteSlots, merge.finalize(&out));
    try fails(error.SlotOutOfBounds, merge.submit(2, &.{ 1, 2 }));
    try fails(error.SlotOutOfBounds, merge.submit(std.math.maxInt(usize), &.{ 1, 2 }));
    try fails(error.DimMismatch, merge.submit(0, &.{1}));
    for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |bad| {
        try fails(error.NonFiniteOutput, merge.submit(0, &.{ 1, bad }));
    }
    try fails(error.AliasedStorage, merge.submit(0, storage[0..2]));
    try equal(@as(u64, 0), merge.completed);
    try sameBytes(&storage, &.{ 77, 77, 77, 77 });
    try merge.submit(1, &.{ 3, 4 });
    try fails(error.DuplicateSlot, merge.submit(1, &.{ 100, 200 }));
    try fails(error.IncompleteSlots, merge.finalize(&out));
    try sameBytes(&out, &.{ 99, 99 });
    try merge.submit(0, &.{ 1, 2 });
    try fails(error.DimMismatch, merge.finalize(out[0..1]));
    try fails(error.AliasedStorage, merge.finalize(storage[0..2]));
    try merge.finalize(&out);
    try sameBytes(&out, &.{ 4, 6 });
    try merge.finalize(&out);
    try sameBytes(&out, &.{ 4, 6 });
}

test "finalize rejects output overlapping copied weights without changing state" {
    var storage: [4]f32 = @splat(77);
    var merge = try m.Merge.init(&.{ 2, 1 }, &.{ 1, 1 }, 2, &storage, .routing_slot);
    @memset(merge.weights[2..], 0);
    @memset(merge.canonical_slots[2..], 0);
    try merge.submit(0, &.{ 1, 2 });
    try merge.submit(1, &.{ 3, 4 });
    const before = merge;
    const storage_before = storage;
    const output_before: [2]f32 = merge.weights[0..2].*;
    try fails(error.AliasedStorage, merge.finalize(merge.weights[0..2]));
    try sameBytes(merge.weights[0..2], &output_before);
    try sameBytes(&merge.weights, &before.weights);
    try std.testing.expectEqualDeep(before, merge);
    try sameBytes(&storage, &storage_before);
    var out: [2]f32 = @splat(99);
    try merge.finalize(&out);
    try sameBytes(&out, &.{ 4, 6 });
}

test "submit rejects rows overlapping copied weights without changing state" {
    var storage: [4]f32 = @splat(77);
    var merge = try m.Merge.init(&.{ 2, 1 }, &.{ 1, 1 }, 2, &storage, .routing_slot);
    @memset(merge.weights[2..], 0);
    @memset(merge.canonical_slots[2..], 0);
    const before = merge;
    const storage_before = storage;
    try fails(error.AliasedStorage, merge.submit(0, merge.weights[0..2]));
    try sameBytes(&merge.weights, &before.weights);
    try std.testing.expectEqualDeep(before, merge);
    try sameBytes(&storage, &storage_before);
    try merge.submit(0, &.{ 1, 2 });
    try merge.submit(1, &.{ 3, 4 });
    var out: [2]f32 = @splat(99);
    try merge.finalize(&out);
    try sameBytes(&out, &.{ 4, 6 });
}

test "merge validates top k, dimensions, weights and both element and byte overflow" {
    var storage: [2]f32 = undefined;
    try fails(error.InvalidTopK, m.Merge.init(&.{}, &.{}, 1, &storage, .routing_slot));
    const ids: [65]u32 = @splat(1);
    const weights: [65]f32 = @splat(1);
    try fails(error.InvalidTopK, m.Merge.init(&ids, &weights, 1, &storage, .routing_slot));
    try fails(error.DimMismatch, m.Merge.init(&.{1}, &.{}, 1, &storage, .routing_slot));
    try fails(error.DimMismatch, m.Merge.init(&.{1}, &.{1}, 0, &storage, .routing_slot));
    try fails(error.DimMismatch, m.Merge.init(&.{1}, &.{1}, 3, &storage, .routing_slot));
    try fails(error.Overflow, m.Merge.init(&.{ 1, 2 }, &.{ 1, 1 }, std.math.maxInt(usize), &storage, .routing_slot));
    try fails(error.Overflow, m.Merge.init(&.{1}, &.{1}, std.math.maxInt(usize) / 4 + 1, &storage, .routing_slot));
    for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |bad| {
        try fails(error.NonFiniteWeight, m.Merge.init(&.{1}, &.{bad}, 1, &storage, .routing_slot));
    }
    try fails(error.InvalidWeight, m.Merge.init(&.{1}, &.{-1}, 1, &storage, .routing_slot));
}

test "64 slots include bit 63 and reset requires every slot again" {
    const ids: [64]u32 = @splat(1);
    const weights: [64]f32 = @splat(1);
    var storage: [64]f32 = undefined;
    var out: [1]f32 = undefined;
    var merge = try m.Merge.init(&ids, &weights, 1, &storage, .expert_id);
    for (0..64) |i| try merge.submit(63 - i, &.{1});
    try equal(std.math.maxInt(u64), merge.completed);
    try merge.finalize(&out);
    try sameBytes(&out, &.{64});
    merge.reset();
    try fails(error.IncompleteSlots, merge.finalize(&out));
    for (0..63) |i| try merge.submit(i, &.{2});
    try fails(error.IncompleteSlots, merge.finalize(&out));
    try merge.submit(63, &.{2});
    try merge.finalize(&out);
    try sameBytes(&out, &.{128});
}

test "merge owns copies of weights and completed rows and preserves storage guards" {
    var guarded: [4]f32 = .{ 77, 0, 0, 88 };
    var weights = [_]f32{2};
    var row = [_]f32{ 3, 4 };
    var merge = try m.Merge.init(&.{1}, &weights, 2, guarded[1..3], .routing_slot);
    weights[0] = 9;
    try merge.submit(0, &row);
    row = .{ 100, 200 };
    var out: [2]f32 = undefined;
    try merge.finalize(&out);
    try sameBytes(&out, &.{ 6, 8 });
    try equal(@as(f32, 77), guarded[0]);
    try equal(@as(f32, 88), guarded[3]);
}

test "order selection changes cancellation result and stable expert ties retain slots" {
    var storage: [3]f32 = undefined;
    var routing = try m.Merge.init(&.{ 2, 3, 1 }, &.{ 1, 1, 1 }, 1, &storage, .routing_slot);
    try routing.submit(2, &.{-16_777_216});
    try routing.submit(1, &.{1});
    try routing.submit(0, &.{16_777_216});
    var out: [1]f32 = undefined;
    try routing.finalize(&out);
    try sameBytes(&out, &.{0});
    var canonical = try m.Merge.init(&.{ 2, 3, 1 }, &.{ 1, 1, 1 }, 1, &storage, .expert_id);
    try canonical.submit(0, &.{16_777_216});
    try canonical.submit(1, &.{1});
    try canonical.submit(2, &.{-16_777_216});
    try canonical.finalize(&out);
    try sameBytes(&out, &.{1});
    const ties = try m.Merge.init(&.{ 2, 1, 2 }, &.{ 1, 1, 1 }, 1, &storage, .expert_id);
    try expect(std.mem.eql(u8, ties.canonical_slots[0..3], &.{ 1, 0, 2 }));
}

test "FP32 multiply rounds before add rather than contracting to FMA" {
    const weight: f32 = @bitCast(@as(u32, 0x3f80_0001));
    const value: f32 = @bitCast(@as(u32, 0x3f7f_fffe));
    var storage: [2]f32 = undefined;
    var merge = try m.Merge.init(&.{ 1, 2 }, &.{ 1, weight }, 1, &storage, .routing_slot);
    try merge.submit(0, &.{-1});
    try merge.submit(1, &.{value});
    var out: [1]f32 = undefined;
    try merge.finalize(&out);
    try sameBytes(&out, &.{0});
    try expect(@mulAdd(f32, weight, value, -1) != out[0]);
}

fn nextPermutation(order: []u8) bool {
    var i = order.len - 1;
    while (i > 0 and order[i - 1] >= order[i]) : (i -= 1) {}
    if (i == 0) return false;
    var j = order.len - 1;
    while (order[j] <= order[i - 1]) : (j -= 1) {}
    std.mem.swap(u8, &order[i - 1], &order[j]);
    std.mem.reverse(u8, order[i..]);
    return true;
}

// Independent monolithic scalar reference, with known canonical orders supplied by the fixture.
fn reference(rows: []const [5]f32, weights: []const f32, order: []const u8) [5]f32 {
    @setFloatMode(.strict);
    var out: [5]f32 = @splat(0);
    for (order) |i| {
        for (0..5) |column| {
            const product: f32 = weights[i] * rows[i][column];
            out[column] = out[column] + product;
        }
    }
    return out;
}

test "all 720 arrivals times 64 planner splits times two orders match GPU-only bytes at 0 ULP" {
    const ids = [_]u32{ 9, 2, 9, 1, 5, 2 };
    const weights = [_]f32{ 1, 1, 1, 0.25, 0, @bitCast(@as(u32, 0x3f80_0001)) };
    const tiny: f32 = @bitCast(@as(u32, 1));
    const gpu_rows = [_][5]f32{
        .{ 16_777_216, tiny, -0.0, -1, 1 },
        .{ 1, tiny, 0, 1, -1 },
        .{ -16_777_216, -tiny, -0.0, -1, 0.5 },
        .{ 3, tiny * 4, 0, 4, -2 },
        .{ -7, -tiny, -0.0, -9, 1 },
        .{ 0.5, tiny, -0.0, @bitCast(@as(u32, 0x3f7f_fffe)), -0.5 },
    };
    const cpu_rows = gpu_rows;
    var cases: usize = 0;
    for ([_]m.MergeOrder{ .routing_slot, .expert_id }) |merge_order| {
        const canonical: []const u8 = if (merge_order == .routing_slot) &.{ 0, 1, 2, 3, 4, 5 } else &.{ 3, 1, 5, 4, 0, 2 };
        const expected = reference(&gpu_rows, &weights, canonical);
        for (0..64) |split| {
            var slots: [6]p.Slot = undefined;
            for (&slots, 0..) |*s, i| {
                s.* = slot(if (split & (@as(usize, 1) << @intCast(i)) != 0) .host_ram else .gpu_resident);
                s.expert_id = ids[i];
                s.weight = weights[i];
            }
            var c = config();
            c.gpu_tail_ns = 10_000;
            const mixed = try p.plan(&slots, c);
            c.enabled = false;
            const baseline = try p.plan(&slots, c);
            for (0..6) |i| {
                try equal(p.Dispatch.gpu_only, baseline.dispatch[i]);
                try equal(if (slots[i].residency == .host_ram) p.Dispatch.cpu_coexec else .gpu_resident, mixed.dispatch[i]);
            }
            var arrival = [_]u8{ 0, 1, 2, 3, 4, 5 };
            while (true) {
                var storage: [30]f32 = undefined;
                var merge = try m.Merge.init(&ids, &weights, 5, &storage, merge_order);
                for (arrival, 0..) |i, completed| {
                    const row = if (mixed.dispatch[i] == .cpu_coexec) &cpu_rows[i] else &gpu_rows[i];
                    try merge.submit(i, row);
                    if (completed < 5) {
                        var unfinished: [5]f32 = @splat(77);
                        try fails(error.IncompleteSlots, merge.finalize(&unfinished));
                        try sameBytes(&unfinished, &.{ 77, 77, 77, 77, 77 });
                    }
                }
                var actual: [5]f32 = undefined;
                try merge.finalize(&actual);
                try sameBytes(&expected, &actual);
                cases += 1;
                if (!nextPermutation(&arrival)) break;
            }
        }
    }
    try equal(@as(usize, 92_160), cases);
}

test "steady state merge resets and finalizes with an exhausted caller allocator" {
    var bytes: [8]u8 align(@alignOf(f32)) = undefined;
    var fixed = std.heap.FixedBufferAllocator.init(&bytes);
    const storage = try fixed.allocator().alloc(f32, 2);
    try fails(error.OutOfMemory, fixed.allocator().alloc(u8, 1));
    const used = fixed.end_index;
    var merge = try m.Merge.init(&.{ 1, 2 }, &.{ 0.5, 0.5 }, 1, storage, .routing_slot);
    for (0..1000) |_| {
        merge.reset();
        try merge.submit(1, &.{4});
        try merge.submit(0, &.{2});
        var out: [1]f32 = undefined;
        try merge.finalize(&out);
        try sameBytes(&out, &.{3});
    }
    try equal(used, fixed.end_index);
}

test "warm L3 residency uses L3 bandwidth to co-execute on fast PCIe links where cold DRAM loses" {
    var c: p.Config = .{
        .enabled = true,
        .pcie_bytes_per_second = 52_000_000_000,
        .gpu_bytes_per_second = 1_000_000_000_000,
        .cpu_bytes_per_second = 80_000_000_000,
        .cpu_l3_bytes_per_second = 500_000_000_000,
        .cpu_setup_ns = 2_000,
        .gpu_tail_ns = 5_000,
        .max_cpu_experts_per_step = 4,
        .cpu_budget_ns = 20_000,
    };
    const expert_bytes: u64 = 2 * 1024 * 1024;
    const warm_slot: p.Slot = .{ .expert_id = 1, .weight = 1, .residency = .cpu_l3_warm, .expert_bytes = expert_bytes };
    const cold_slot: p.Slot = .{ .expert_id = 2, .weight = 1, .residency = .host_ram, .expert_bytes = expert_bytes };
    // Under a 20 us budget, L3-warm completes inside budget while cold DRAM stays on GPU H2D.
    const res = try p.plan(&.{ warm_slot, cold_slot, cold_slot }, c);
    try equal(p.Dispatch.cpu_coexec, res.dispatch[0]);
    try equal(p.Dispatch.gpu_streamed_h2d, res.dispatch[1]);
    try equal(p.Dispatch.gpu_streamed_h2d, res.dispatch[2]);
    try equal(@as(usize, 1), res.cpu_experts);
    try expect(res.cpu_completion_ns < 10_000);

    // Omitting cpu_l3_bytes_per_second (0) falls back to cpu_bytes_per_second cleanly.
    c.cpu_l3_bytes_per_second = 0;
    const fallback = try p.plan(&.{ warm_slot, cold_slot, cold_slot }, c);
    try equal(p.Dispatch.gpu_streamed_h2d, fallback.dispatch[0]);
    try equal(@as(usize, 0), fallback.cpu_experts);
}

test "parseSysfsSize handles binary units, whitespace, malformed inputs, and saturating overflow" {
    try equal(@as(u64, 98_304 * 1024), p.parseSysfsSize("98304K\n"));
    try equal(@as(u64, 98_304 * 1024), p.parseSysfsSize("98304k"));
    try equal(@as(u64, 96 * 1024 * 1024), p.parseSysfsSize("96M"));
    try equal(@as(u64, 96 * 1024 * 1024), p.parseSysfsSize("96m\r\n"));
    try equal(@as(u64, 1024 * 1024 * 1024), p.parseSysfsSize("1G"));
    try equal(@as(u64, 1024 * 1024 * 1024), p.parseSysfsSize("1g\n"));
    try equal(@as(u64, 4096), p.parseSysfsSize("4096\n"));
    try equal(@as(u64, 0), p.parseSysfsSize("0K"));
    try equal(@as(u64, 0), p.parseSysfsSize("0"));
    try equal(@as(u64, 0), p.parseSysfsSize(""));
    try equal(@as(u64, 0), p.parseSysfsSize(" 96M"));
    try equal(@as(u64, 0), p.parseSysfsSize("\t98304K\n"));
    try equal(@as(u64, 0), p.parseSysfsSize("\n1G"));
    try equal(@as(u64, 0), p.parseSysfsSize("96T"));
    try equal(@as(u64, 0), p.parseSysfsSize("96KB"));
    try equal(std.math.maxInt(u64), p.parseSysfsSize("99999999999999999999999999"));
    try equal(std.math.maxInt(u64), p.parseSysfsSize("18014398509481984K"));
    try equal(std.math.maxInt(u64), p.parseSysfsSize("18446744073709551615K"));
    try equal(std.math.maxInt(u64), p.parseSysfsSize("17179869184G"));
}

test "planner rejects invalid optional L3 bandwidth and computes warm L3 slot budgets" {
    for ([_]f64{ -0.0, -1, std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64) }) |bad| {
        var c = config();
        c.cpu_l3_bytes_per_second = bad;
        try fails(error.InvalidBandwidth, p.plan(&.{slot(.cpu_l3_warm)}, c));
        c.enabled = false;
        try fails(error.InvalidBandwidth, p.plan(&.{slot(.cpu_l3_warm)}, c));
    }
    try equal(@as(u64, 36), p.warmL3Slots(96 << 20, 2 << 20, 75));
    try equal(@as(u64, 0), p.warmL3Slots(0, 2 << 20, 75));
    try equal(@as(u64, 0), p.warmL3Slots(96 << 20, 0, 75));
    try equal(p.warmL3Slots(96 << 20, 2 << 20, 95), p.warmL3Slots(96 << 20, 2 << 20, 100));
    _ = p.detectL3CacheBytes();
}
