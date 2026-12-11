//! Whole-path residency prices computed before device buffers or checkpoint payloads are loaded.
const std = @import("std");
pub const plan = @import("../../core/fsr/plan.zig");
const memory = @import("flashnext_memory");
const prompt = memory.prompt;
pub const Plan = struct { pool: ?plan.Pool = null, ple: ?u64 = null, raw: u64, extra: u64 = 0, forecast: u64 = 0 };

pub fn of(inventory: anytype, settings: anytype) !Plan {
    return ofForShape(memory.shape.flashnext_125b, true, inventory, settings);
}

pub fn ofForShape(s: memory.shape.Shape, has_mtp: bool, inventory: anytype, settings: anytype) !Plan {
    var p: Plan = .{ .raw = inventory.raw, .extra = if (settings.ssd_experts != null or settings.ple_on_ssd or settings.fsr_trace != null) 1024 * 1024 else 0 };
    if (settings.ssd_experts) |bytes| {
        // One full layer's union fits at every admitted prompt and concurrent window width.
        p.pool = try plan.pool(bytes, inventory.expert_parts, s.totalExpertLayers(has_mtp) * s.experts, s.experts);
        // Bounded demand IDs, forecast logits/routes and metadata for the source descriptor owner.
        p.extra = 1024 * 1024;
        p.forecast = try plan.forecastJobs(9, p.pool.?.slots); // a subset of the prepaid owner allowance
        if (p.forecast > p.extra) return error.ExpertMetadataTooLarge;
    }
    if (settings.ple_on_ssd) {
        p.ple = try std.math.add(u64, try plan.pleRows(prompt.PMAX * s.ngramTotalHeads(), s.ngramRowDim(), 8, 32), s.ngram_shards * 3 * 32);
    }
    p.raw = try plan.resident(inventory.raw, inventory.routed, inventory.ple, p.pool, p.ple);
    return p;
}

/// Only a refused maximum shrinks; every admitted setting and every impossible fit keeps its original policy.
pub fn fit(inventory: anytype, settings: anytype, context: anytype) !@TypeOf(settings) {
    return fitForShape(memory.shape.flashnext_125b, true, inventory, settings, context);
}

pub fn fitForShape(s: memory.shape.Shape, has_mtp: bool, inventory: anytype, settings: anytype, context: anytype) !@TypeOf(settings) {
    if (context.paired or settings.ssd_experts == null) return settings;
    const current = try ofForShape(s, has_mtp, inventory, settings);
    if ((try budget(s, has_mtp, inventory, settings, context)).forPhase(context.needs_build) <= context.limit) return settings;
    const pool = current.pool.?;
    var next = settings;
    next.ssd_experts = try std.math.mul(u64, s.experts, pool.stride);
    var growth: u64 = if (@hasField(@TypeOf(context), "rotary_growth")) context.rotary_growth else 0;
    if (!try fits(s, has_mtp, inventory, next, context, growth)) {
        if (!try fits(s, has_mtp, inventory, next, context, 0)) return settings;
        growth = 0; // the complete-demand minimum still admits when the optional cache cannot fit
    }
    var lo: usize = s.experts;
    var hi = pool.slots;
    while (lo < hi) {
        const mid = lo + (hi - lo + 1) / 2;
        next.ssd_experts = try std.math.mul(u64, mid, pool.stride);
        if (try fits(s, has_mtp, inventory, next, context, growth))
            lo = mid
        else
            hi = mid - 1;
    }
    next.ssd_experts = try std.math.mul(u64, lo, pool.stride);
    return next;
}

fn budget(s: memory.shape.Shape, has_mtp: bool, inventory: anytype, settings: anytype, context: anytype) !memory.Budget {
    const p = try ofForShape(s, has_mtp, inventory, settings);
    var resident = inventory;
    resident.raw = p.raw;
    const extra = try std.math.add(u64, context.extra, try std.math.add(u64, context.existing, p.extra));
    return memory.budgetLiveForShape(s, has_mtp, 0, settings.capacity, resident, extra, context.existing, settings.sibling(context.paired));
}

fn fits(s: memory.shape.Shape, has_mtp: bool, inventory: anytype, settings: anytype, context: anytype, growth: u64) !bool {
    var b = try budget(s, has_mtp, inventory, settings, context);
    b.steady = try std.math.add(u64, b.steady, growth);
    return b.forPhase(context.needs_build) <= context.limit;
}

const TestSettings = struct {
    capacity: usize = 65568,
    ssd_experts: ?u64 = null,
    ple_on_ssd: bool = false,
    fsr_trace: ?u8 = null,
};

test "FSR layout: expert pool and PLE staging follow the shape while 125B stays identical" {
    const stride: u64 = 9 * 256 * 1024;
    const parts: [9]u64 = @splat(256 * 1024);
    const inventory = .{ .raw = 110 << 30, .routed = 80 << 30, .ple = 24 << 30, .expert_parts = parts };
    const settings: TestSettings = .{ .ssd_experts = 100 << 30, .ple_on_ssd = true };
    const small = memory.shape.qwen4_35b;
    const flash = memory.shape.flashnext_125b;

    // Every admitted slot is a distinct key, so the cap is layers times experts for each shape.
    const p35 = try ofForShape(small, false, inventory, settings);
    try std.testing.expectEqual(@as(usize, 40 * 256), p35.pool.?.slots);
    const rows35 = try plan.pleRows(prompt.PMAX * small.ngramTotalHeads(), 128, 8, 32);
    try std.testing.expectEqual(rows35 + small.ngram_shards * 3 * 32, p35.ple.?);
    const with_mtp = try ofForShape(small, true, inventory, settings);
    try std.testing.expectEqual(@as(usize, 41 * 256), with_mtp.pool.?.slots);

    // One complete layer union is 256 experts on 35B, so 255 slots refuse and 256 admit.
    var tight = settings;
    tight.ssd_experts = 255 * stride;
    try std.testing.expectError(error.ExpertPoolTooSmall, ofForShape(small, false, inventory, tight));
    tight.ssd_experts = 256 * stride;
    try std.testing.expectEqual(@as(usize, 256), (try ofForShape(small, false, inventory, tight)).pool.?.slots);
    try std.testing.expectError(error.ExpertPoolTooSmall, ofForShape(flash, true, inventory, tight));

    const old = try of(inventory, settings);
    const same = try ofForShape(flash, true, inventory, settings);
    try std.testing.expectEqual(@as(usize, 49 * 512), same.pool.?.slots);
    try std.testing.expectEqual(old.ple, same.ple);
    try std.testing.expectEqual(old.raw, same.raw);
    try std.testing.expectEqual(old.pool.?.slots, same.pool.?.slots);
    try std.testing.expectEqual(old.pool.?.stride, same.pool.?.stride);
    try std.testing.expectEqual(old.extra, same.extra);
}
