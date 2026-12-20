const std = @import("std");

const shapes = @import("cuda_shape.zig");
const telemetry = @import("cuda_prefill_telemetry.zig");
const Pass = struct { rows: usize, busy: bool = false, yield_limited: bool = false };

pub const Counters = struct {
    prefill_passes: u64 = 0,
    prefill_rows_total: u64 = 0,
    prefill_solo_rows_total: u64 = 0,
    prefill_busy_rows_total: u64 = 0,
    prefill_rows_max: u64 = 0,
    prefill_rows_budget_max: u64 = 0,
    prefill_solo_passes: u64 = 0,
    prefill_busy_passes: u64 = 0,
    prefill_checkpoint_cut_passes: u64 = 0,
    prefill_yield_limited_passes: u64 = 0,
    prefill_prompt_tail_limited_passes: u64 = 0,
    prefill_solo_effective_widths: [telemetry.width_bucket_count]u64 = @splat(0),
    prefill_busy_effective_widths: [telemetry.width_bucket_count]u64 = @splat(0),
};

/// Opt-in counters for successfully submitted prompt passes. Disabled profiles do no atomic work.
pub const Profile = struct {
    enabled: bool = false,
    loaded_expert_tables: []const u8 = "unknown",
    passes: std.atomic.Value(u64) = .init(0),
    rows_total: std.atomic.Value(u64) = .init(0),
    solo_rows_total: std.atomic.Value(u64) = .init(0),
    busy_rows_total: std.atomic.Value(u64) = .init(0),
    rows_max: std.atomic.Value(u64) = .init(0),
    rows_budget_max: std.atomic.Value(u64) = .init(0),
    solo_passes: std.atomic.Value(u64) = .init(0),
    busy_passes: std.atomic.Value(u64) = .init(0),
    checkpoint_cut_passes: std.atomic.Value(u64) = .init(0),
    yield_limited_passes: std.atomic.Value(u64) = .init(0),
    prompt_tail_limited_passes: std.atomic.Value(u64) = .init(0),
    solo_effective_widths: [telemetry.width_bucket_count]std.atomic.Value(u64) = @splat(.init(0)),
    busy_effective_widths: [telemetry.width_bucket_count]std.atomic.Value(u64) = @splat(.init(0)),

    /// Use the same lane decision for both scheduling and reporting, including equal-width and warm passes.
    pub fn plan(p: *const Profile, comptime shape: shapes.Shape, lanes: anytype, own: anytype, solo: usize, busy: usize, warm: bool) Pass {
        const limit = if (warm) busy else solo;
        const rows = @import("cuda_chunk.zig").NS(shape).passRows(lanes, own, limit, busy);
        if (!p.enabled) return .{ .rows = rows };
        const decoding = if (limit != busy) rows == busy else @import("lanes").solo_chunk.othersDecode(lanes, own, "filled");
        return .{ .rows = rows, .busy = decoding, .yield_limited = warm and !decoding and busy < solo };
    }

    pub fn record(p: *Profile, pass: Pass, rows: usize, remaining: usize) void {
        if (!p.enabled) return;
        _ = p.passes.fetchAdd(1, .monotonic);
        _ = p.rows_total.fetchAdd(@intCast(rows), .monotonic);
        _ = p.rows_max.fetchMax(@intCast(rows), .monotonic);
        _ = p.rows_budget_max.fetchMax(@intCast(pass.rows), .monotonic);
        _ = (if (pass.busy) &p.busy_passes else &p.solo_passes).fetchAdd(1, .monotonic);
        if (pass.busy) {
            _ = p.busy_rows_total.fetchAdd(@intCast(rows), .monotonic);
        } else {
            _ = p.solo_rows_total.fetchAdd(@intCast(rows), .monotonic);
        }
        if (telemetry.Telemetry.widthBucket(rows)) |bucket| {
            _ = (if (pass.busy) &p.busy_effective_widths[bucket] else &p.solo_effective_widths[bucket]).fetchAdd(1, .monotonic);
        }
        if (rows < @min(pass.rows, remaining)) _ = p.checkpoint_cut_passes.fetchAdd(1, .monotonic);
        if (pass.yield_limited) _ = p.yield_limited_passes.fetchAdd(1, .monotonic);
        if (remaining < pass.rows) _ = p.prompt_tail_limited_passes.fetchAdd(1, .monotonic);
    }

    pub fn snapshot(p: *const Profile) Counters {
        var result: Counters = .{
            .prefill_passes = p.passes.load(.monotonic),
            .prefill_rows_total = p.rows_total.load(.monotonic),
            .prefill_solo_rows_total = p.solo_rows_total.load(.monotonic),
            .prefill_busy_rows_total = p.busy_rows_total.load(.monotonic),
            .prefill_rows_max = p.rows_max.load(.monotonic),
            .prefill_rows_budget_max = p.rows_budget_max.load(.monotonic),
            .prefill_solo_passes = p.solo_passes.load(.monotonic),
            .prefill_busy_passes = p.busy_passes.load(.monotonic),
            .prefill_checkpoint_cut_passes = p.checkpoint_cut_passes.load(.monotonic),
            .prefill_yield_limited_passes = p.yield_limited_passes.load(.monotonic),
            .prefill_prompt_tail_limited_passes = p.prompt_tail_limited_passes.load(.monotonic),
        };
        for (0..telemetry.width_bucket_count) |i| {
            result.prefill_solo_effective_widths[i] = p.solo_effective_widths[i].load(.monotonic);
            result.prefill_busy_effective_widths[i] = p.busy_effective_widths[i].load(.monotonic);
        }
        return result;
    }

    pub fn report(p: *const Profile, current_rows: usize) void {
        const c = p.snapshot();
        std.log.info("flashnext: Qwen4 prefill profile backend=flashnext_cuda scope=lifetime_since_engine_load loaded_expert_tables={s} final_scratch_rows={d} passes={d} rows_total={d} solo_rows_total={d} busy_rows_total={d} rows_max={d} pass_budget_max={d}", .{
            p.loaded_expert_tables, current_rows, c.prefill_passes, c.prefill_rows_total, c.prefill_solo_rows_total, c.prefill_busy_rows_total, c.prefill_rows_max, c.prefill_rows_budget_max,
        });
        std.log.info("flashnext: Qwen4 prefill passes solo={d} busy={d} checkpoint_cut={d} yield_budget_reduced={d} prompt_tail_limited={d}", .{
            c.prefill_solo_passes, c.prefill_busy_passes, c.prefill_checkpoint_cut_passes, c.prefill_yield_limited_passes, c.prefill_prompt_tail_limited_passes,
        });
        for (0..telemetry.width_bucket_count) |i| {
            if (c.prefill_solo_effective_widths[i] != 0 or c.prefill_busy_effective_widths[i] != 0) {
                const lo = i * telemetry.width_bucket_rows + 1;
                const hi = (i + 1) * telemetry.width_bucket_rows;
                std.log.info("flashnext: Qwen4 prefill effective-width rows={d}-{d} solo={d} busy={d}", .{ lo, hi, c.prefill_solo_effective_widths[i], c.prefill_busy_effective_widths[i] });
            }
        }
    }
};

// Explicit Qwen4 instances belong only in the geometry-specific host suite.
pub const Tests = struct {
    test "prefill profile counts actual rows and only attributes a reduced solo budget to yielding" {
        var p: Profile = .{ .enabled = true };
        var lanes: std.AutoHashMapUnmanaged(u32, struct { filled: ?usize }) = .empty;
        defer lanes.deinit(std.testing.allocator);
        try lanes.put(std.testing.allocator, 1, .{ .filled = 0 });
        const shape = shapes.qwen4_moe;
        const normal = p.plan(shape, &lanes, 0, 1024, 512, false);
        try std.testing.expectEqual(Pass{ .rows = 1024 }, normal);
        p.record(normal, 700, 700);
        const warm = p.plan(shape, &lanes, 0, 1024, 512, true);
        try std.testing.expectEqual(Pass{ .rows = 512, .yield_limited = true }, warm);
        p.record(warm, 257, 900);
        lanes.getPtr(1).?.filled = null;
        for ([_]bool{ false, true }) |yielding| {
            const busy = p.plan(shape, &lanes, 0, 1024, 512, yielding);
            try std.testing.expectEqual(Pass{ .rows = 512, .busy = true }, busy);
            p.record(busy, 512, 512);
        }
        try std.testing.expectEqual(Pass{ .rows = 512, .busy = true }, p.plan(shape, &lanes, 0, 512, 512, true));
        var expected: Counters = .{
            .prefill_passes = 4,
            .prefill_rows_total = 1981,
            .prefill_solo_rows_total = 957,
            .prefill_busy_rows_total = 1024,
            .prefill_rows_max = 700,
            .prefill_rows_budget_max = 1024,
            .prefill_solo_passes = 2,
            .prefill_busy_passes = 2,
            .prefill_checkpoint_cut_passes = 1,
            .prefill_yield_limited_passes = 1,
            .prefill_prompt_tail_limited_passes = 1,
        };
        expected.prefill_solo_effective_widths[2] = 1;
        expected.prefill_solo_effective_widths[5] = 1;
        expected.prefill_busy_effective_widths[3] = 2;
        try std.testing.expectEqual(expected, p.snapshot());
    }

    test "profile-enabled and disabled plans preserve passRows for equal and unequal budgets" {
        const Scenario = struct { solo: usize, busy: usize, warm: bool, decoding: bool };
        inline for (shapes.supported) |shape| {
            const chunk = @import("cuda_chunk.zig").NS(shape);
            var off: Profile = .{};
            var on: Profile = .{ .enabled = true };
            var lanes: std.AutoHashMapUnmanaged(u32, struct { filled: ?usize }) = .empty;
            defer lanes.deinit(std.testing.allocator);
            try lanes.put(std.testing.allocator, 0, .{ .filled = null }); // The stream being planned is ignored.
            try lanes.put(std.testing.allocator, 1, .{ .filled = 0 });
            try lanes.put(std.testing.allocator, 2, .{ .filled = 768 });

            for ([_]Scenario{
                .{ .solo = 512, .busy = 512, .warm = false, .decoding = false },
                .{ .solo = 1024, .busy = 512, .warm = false, .decoding = false },
                .{ .solo = 1024, .busy = 512, .warm = true, .decoding = false },
            }) |case| {
                const expected = chunk.passRows(&lanes, 0, if (case.warm) case.busy else case.solo, case.busy);
                try std.testing.expectEqual(expected, off.plan(shape, &lanes, 0, case.solo, case.busy, case.warm).rows);
                const observed = on.plan(shape, &lanes, 0, case.solo, case.busy, case.warm);
                try std.testing.expectEqual(expected, observed.rows);
                try std.testing.expectEqual(case.decoding, observed.busy);
                try std.testing.expectEqual(case.warm and case.solo > case.busy, observed.yield_limited);
            }
            lanes.getPtr(2).?.filled = null;
            for ([_]Scenario{
                .{ .solo = 1024, .busy = 512, .warm = false, .decoding = true },
                .{ .solo = 1024, .busy = 512, .warm = true, .decoding = true },
                .{ .solo = 512, .busy = 512, .warm = false, .decoding = true },
            }) |case| {
                const expected = chunk.passRows(&lanes, 0, if (case.warm) case.busy else case.solo, case.busy);
                try std.testing.expectEqual(expected, off.plan(shape, &lanes, 0, case.solo, case.busy, case.warm).rows);
                const observed = on.plan(shape, &lanes, 0, case.solo, case.busy, case.warm);
                try std.testing.expectEqual(expected, observed.rows);
                try std.testing.expectEqual(case.decoding, observed.busy);
                try std.testing.expect(!observed.yield_limited);
            }
        }
    }

    test "disabled prefill profile remains empty" {
        var p: Profile = .{};
        p.record(.{ .rows = 8192 }, 8192, 8192);
        try std.testing.expectEqual(Counters{}, p.snapshot());
    }
};
