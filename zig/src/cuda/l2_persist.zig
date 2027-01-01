//! Best-effort Blackwell (sm_120) and GB10 (sm_121) L2 persistence (CU_ACCESS_PROPERTY_PERSISTING), 0-ULP exact.
const std = @import("std");
const builtin = @import("builtin");
const abi = @import("abi.zig");
const driver = @import("driver.zig");
const stream_mod = @import("stream.zig");

const MiB: usize = 1024 * 1024;

/// Discrete large-L2 tier (e.g., RTX PRO 6000 sm_120 96-128 MiB L2): allow pinning up to 75% of L2.
pub const large_l2_min_bytes: usize = 64 * MiB;
/// Compact unified/edge L2 tier (e.g., DGX Spark GB10 sm_121 24 MiB L2): allow pinning only compact states <= 12 MiB.
pub const small_l2_min_bytes: usize = 20 * MiB;
pub const small_l2_max_target_bytes: usize = 12 * MiB;

pub const attr_l2_cache_size: c_int = 38;
pub const attr_max_persisting_l2: c_int = 108;
pub const attr_max_window: c_int = 109;
pub const limit_persisting_l2: c_int = 6;
pub const stream_attr_access_policy_window: c_int = 1;
pub const access_prop_normal: c_int = 0;
pub const access_prop_persisting: c_int = 2;

/// CUDA CUaccessPolicyWindow (CUDA 11.0+ / 12.x / 13.x driver ABI).
pub const AccessPolicyWindow = extern struct {
    base_ptr: ?*anyopaque = null,
    num_bytes: usize = 0,
    hit_ratio: f32 = 0.0,
    hit_prop: c_int = access_prop_normal,
    miss_prop: c_int = access_prop_normal,
};

/// CUDA CUstreamAttrValue (64-byte 8-byte-aligned union matching CUlaunchAttributeValue).
pub const StreamAttrValue = extern union {
    pad: [64]u8,
    align8: ?*anyopaque,
    access_policy_window: AccessPolicyWindow,
};

comptime {
    std.debug.assert(@sizeOf(AccessPolicyWindow) == 32);
    std.debug.assert(@offsetOf(AccessPolicyWindow, "base_ptr") == 0);
    std.debug.assert(@offsetOf(AccessPolicyWindow, "num_bytes") == 8);
    std.debug.assert(@offsetOf(AccessPolicyWindow, "hit_ratio") == 16);
    std.debug.assert(@offsetOf(AccessPolicyWindow, "hit_prop") == 20);
    std.debug.assert(@offsetOf(AccessPolicyWindow, "miss_prop") == 24);
    std.debug.assert(@sizeOf(StreamAttrValue) == 64);
    std.debug.assert(@alignOf(StreamAttrValue) == 8);
}

/// Contiguous device range for a model's hot recurrent state (SSM, GDN, KDA, or short-conv slabs).
pub const Span = struct {
    ptr: u64 = 0,
    bytes: usize = 0,
};

/// Compute a safe contiguous device span [base_ptr, end_ptr), returning an empty span on invalid bounds.
pub fn contiguousSpan(base_ptr: u64, end_ptr: u64) Span {
    if (base_ptr == 0 or end_ptr <= base_ptr) return .{};
    const diff = end_ptr - base_ptr;
    const len = std.math.cast(usize, diff) orelse return .{};
    return .{ .ptr = base_ptr, .bytes = len };
}

/// Compute a multi-slot contiguous device span without integer overflow.
pub fn slotSpan(base_ptr: u64, per_slot_bytes: usize, active_slots: usize) Span {
    if (base_ptr == 0 or per_slot_bytes == 0 or active_slots == 0) return .{};
    const bytes = std.math.mul(usize, per_slot_bytes, active_slots) catch return .{};
    return .{ .ptr = base_ptr, .bytes = bytes };
}

pub const Tier = enum { unsupported, small_l2, large_l2 };

pub const Caps = struct {
    l2_bytes: usize,
    max_persisting: usize,
    max_window: usize,

    pub fn tier(c: Caps) Tier {
        if (c.l2_bytes >= large_l2_min_bytes) return .large_l2;
        if (c.l2_bytes >= small_l2_min_bytes) return .small_l2;
        return .unsupported;
    }

    /// Conservative persisting L2 budget leaving headroom for activations, KV reads, and weight tiles.
    pub fn persistBudget(c: Caps) usize {
        return switch (c.tier()) {
            .large_l2 => @min(c.max_persisting, (c.l2_bytes / 4) * 3),
            .small_l2 => @min(c.max_persisting, @min(c.l2_bytes / 2, small_l2_max_target_bytes)),
            .unsupported => 0,
        };
    }
};

pub const Plan = struct {
    tier: Tier,
    base_ptr: u64,
    window_bytes: usize,
    persist_bytes: usize,
    hit_ratio: f32,
};

pub const Outcome = enum {
    applied,
    skipped_empty,
    skipped_small_l2,
    skipped_oversized_for_small_l2,
    unavailable,
    declined,
};

pub const Result = struct {
    outcome: Outcome,
    plan: ?Plan = null,
    l2_bytes: usize = 0,
};

/// Classify and compute an L2 persistence plan for `sm_120` (large L2) and `sm_121` (compact 24 MiB L2).
pub fn classify(caps: Caps, base_ptr: u64, target_bytes: usize) Result {
    if (base_ptr == 0 or target_bytes == 0) return .{ .outcome = .skipped_empty, .l2_bytes = caps.l2_bytes };
    const t = caps.tier();
    if (t == .unsupported or caps.max_persisting == 0 or caps.max_window == 0) {
        return .{ .outcome = .skipped_small_l2, .l2_bytes = caps.l2_bytes };
    }
    const budget = caps.persistBudget();
    if (budget == 0) return .{ .outcome = .skipped_small_l2, .l2_bytes = caps.l2_bytes };
    if (t == .small_l2 and target_bytes > budget) {
        return .{ .outcome = .skipped_oversized_for_small_l2, .l2_bytes = caps.l2_bytes };
    }
    const window_bytes = @min(target_bytes, caps.max_window);
    const persist_bytes = @min(window_bytes, budget);
    const hit_ratio: f32 = if (persist_bytes >= window_bytes)
        1.0
    else
        @as(f32, @floatFromInt(persist_bytes)) / @as(f32, @floatFromInt(window_bytes));
    return .{
        .outcome = .applied,
        .plan = .{
            .tier = t,
            .base_ptr = base_ptr,
            .window_bytes = window_bytes,
            .persist_bytes = persist_bytes,
            .hit_ratio = hit_ratio,
        },
        .l2_bytes = caps.l2_bytes,
    };
}

/// Convenience helper returning just the computed Plan when eligible for L2 persistence.
pub fn computePlan(caps: Caps, base_ptr: u64, target_bytes: usize) ?Plan {
    const r = classify(caps, base_ptr, target_bytes);
    return if (r.outcome == .applied) r.plan else null;
}

pub const FnDeviceGetAttr = *const fn (*c_int, c_int, abi.Device) callconv(.c) abi.Result;
pub const FnCtxSetLimit = *const fn (c_int, usize) callconv(.c) abi.Result;
pub const FnStreamSetAttr = *const fn (abi.Stream, c_int, *const StreamAttrValue) callconv(.c) abi.Result;

pub fn applyWithOps(ops: anytype, stream: abi.Stream, base_ptr: u64, target_bytes: usize) Result {
    if (base_ptr == 0 or target_bytes == 0) return .{ .outcome = .skipped_empty };
    var dev: abi.Device = 0;
    if (ops.ctxGetDevice(&dev) != abi.success) return .{ .outcome = .declined };
    var l2_raw: c_int = 0;
    if (ops.deviceGetAttr(&l2_raw, attr_l2_cache_size, dev) != abi.success or l2_raw <= 0) {
        return .{ .outcome = .declined };
    }
    const l2_bytes: usize = @intCast(l2_raw);
    if (l2_bytes < small_l2_min_bytes) return .{ .outcome = .skipped_small_l2, .l2_bytes = l2_bytes };

    var max_p_raw: c_int = 0;
    var max_w_raw: c_int = 0;
    if (ops.deviceGetAttr(&max_p_raw, attr_max_persisting_l2, dev) != abi.success or max_p_raw <= 0) {
        return .{ .outcome = .declined, .l2_bytes = l2_bytes };
    }
    if (ops.deviceGetAttr(&max_w_raw, attr_max_window, dev) != abi.success or max_w_raw <= 0) {
        return .{ .outcome = .declined, .l2_bytes = l2_bytes };
    }
    const dec = classify(.{
        .l2_bytes = l2_bytes,
        .max_persisting = @intCast(max_p_raw),
        .max_window = @intCast(max_w_raw),
    }, base_ptr, target_bytes);
    const p = dec.plan orelse return dec;

    if (ops.ctxSetLimit(limit_persisting_l2, p.persist_bytes) != abi.success) {
        return .{ .outcome = .declined, .plan = p, .l2_bytes = l2_bytes };
    }
    var val: StreamAttrValue = .{ .pad = @splat(0) };
    val.access_policy_window = .{
        .base_ptr = @ptrFromInt(@as(usize, @intCast(p.base_ptr))),
        .num_bytes = p.window_bytes,
        .hit_ratio = p.hit_ratio,
        .hit_prop = access_prop_persisting,
        .miss_prop = access_prop_normal,
    };
    if (ops.streamSetAttr(stream, stream_attr_access_policy_window, &val) != abi.success) {
        return .{ .outcome = .declined, .plan = p, .l2_bytes = l2_bytes };
    }
    return .{ .outcome = .applied, .plan = p, .l2_bytes = l2_bytes };
}

/// Reset a stream's L2 access-policy window back to normal eviction.
pub fn resetWithOps(ops: anytype, stream: abi.Stream) bool {
    var val: StreamAttrValue = .{ .pad = @splat(0) };
    val.access_policy_window = .{
        .base_ptr = null,
        .num_bytes = 0,
        .hit_ratio = 0.0,
        .hit_prop = access_prop_normal,
        .miss_prop = access_prop_normal,
    };
    return ops.streamSetAttr(stream, stream_attr_access_policy_window, &val) == abi.success;
}

/// Best-effort L2 persistence configuration against a live CUDA driver; never fails engine boot.
pub fn apply(d: *const driver.Driver, stream: stream_mod.Stream, base_ptr: u64, target_bytes: usize) Result {
    if (builtin.is_test) return .{ .outcome = .unavailable };
    if (base_ptr == 0 or target_bytes == 0) return .{ .outcome = .skipped_empty };
    var lib = d.lib;
    const get_attr = lib.lookup(FnDeviceGetAttr, "cuDeviceGetAttribute") orelse return .{ .outcome = .unavailable };
    const set_limit = lib.lookup(FnCtxSetLimit, "cuCtxSetLimit") orelse return .{ .outcome = .unavailable };
    const set_attr = lib.lookup(FnStreamSetAttr, "cuStreamSetAttribute") orelse return .{ .outcome = .unavailable };
    const LiveOps = struct {
        ctx_get_device: @FieldType(abi.Api, "cuCtxGetDevice"),
        get_attr: FnDeviceGetAttr,
        set_limit: FnCtxSetLimit,
        set_attr: FnStreamSetAttr,

        pub fn ctxGetDevice(o: @This(), dev: *abi.Device) abi.Result {
            return o.ctx_get_device(dev);
        }
        pub fn deviceGetAttr(o: @This(), out: *c_int, attr: c_int, dev: abi.Device) abi.Result {
            return o.get_attr(out, attr, dev);
        }
        pub fn ctxSetLimit(o: @This(), limit: c_int, val: usize) abi.Result {
            return o.set_limit(limit, val);
        }
        pub fn streamSetAttr(o: @This(), s: abi.Stream, attr: c_int, val: *const StreamAttrValue) abi.Result {
            return o.set_attr(s, attr, val);
        }
    };
    return applyWithOps(LiveOps{
        .ctx_get_device = d.api.cuCtxGetDevice,
        .get_attr = get_attr,
        .set_limit = set_limit,
        .set_attr = set_attr,
    }, stream.handle, base_ptr, target_bytes);
}

/// Best-effort L2 persistence configuration for a precomputed recurrent Span.
pub fn applySpan(d: *const driver.Driver, stream: stream_mod.Stream, span: Span) Result {
    return apply(d, stream, span.ptr, span.bytes);
}

/// Best-effort reset of a stream's L2 persistence window against a live CUDA driver.
pub fn resetStream(d: *const driver.Driver, stream: stream_mod.Stream) bool {
    if (builtin.is_test) return false;
    var lib = d.lib;
    const set_attr = lib.lookup(FnStreamSetAttr, "cuStreamSetAttribute") orelse return false;
    const ResetOps = struct {
        set_attr: FnStreamSetAttr,
        pub fn streamSetAttr(o: @This(), s: abi.Stream, attr: c_int, val: *const StreamAttrValue) abi.Result {
            return o.set_attr(s, attr, val);
        }
    };
    return resetWithOps(ResetOps{ .set_attr = set_attr }, stream.handle);
}

const FakeOps = struct {
    l2: c_int,
    max_p: c_int,
    max_w: c_int,
    dev_rc: abi.Result = abi.success,
    limit_rc: abi.Result = abi.success,
    attr_rc: abi.Result = abi.success,
    limit_calls: usize = 0,
    attr_calls: usize = 0,
    last_limit_id: c_int = -1,
    last_limit_val: usize = 0,
    last_attr_id: c_int = -1,
    last_win: AccessPolicyWindow = .{},

    pub fn ctxGetDevice(o: *@This(), dev: *abi.Device) abi.Result {
        dev.* = 0;
        return o.dev_rc;
    }
    pub fn deviceGetAttr(o: *@This(), out: *c_int, attr: c_int, _: abi.Device) abi.Result {
        out.* = switch (attr) {
            attr_l2_cache_size => o.l2,
            attr_max_persisting_l2 => o.max_p,
            attr_max_window => o.max_w,
            else => return 1,
        };
        return abi.success;
    }
    pub fn ctxSetLimit(o: *@This(), limit: c_int, val: usize) abi.Result {
        o.limit_calls += 1;
        o.last_limit_id = limit;
        o.last_limit_val = val;
        return o.limit_rc;
    }
    pub fn streamSetAttr(o: *@This(), _: abi.Stream, attr: c_int, val: *const StreamAttrValue) abi.Result {
        o.attr_calls += 1;
        o.last_attr_id = attr;
        o.last_win = val.access_policy_window;
        return o.attr_rc;
    }
};

test "l2_persist: Blackwell sm_120 (96-128 MiB L2) pins full state, enforces 75% headroom, and scales hit_ratio" {
    const t = std.testing;
    const base_ptr: u64 = 0x0000_7f00_1000_0000;
    const fake_stream: abi.Stream = @ptrFromInt(0x1000);

    // 1. RTX PRO 6000 (96 MiB L2, 64 MiB max_p, 128 MiB max_w): 60 MiB Qwen3.5-35B GDN state fits 100%.
    var rtx96 = FakeOps{ .l2 = @intCast(96 * MiB), .max_p = @intCast(64 * MiB), .max_w = @intCast(128 * MiB) };
    const r1 = applyWithOps(&rtx96, fake_stream, base_ptr, 60 * MiB);
    try t.expectEqual(Outcome.applied, r1.outcome);
    try t.expectEqual(Tier.large_l2, r1.plan.?.tier);
    try t.expectEqual(@as(usize, 1), rtx96.limit_calls);
    try t.expectEqual(limit_persisting_l2, rtx96.last_limit_id);
    try t.expectEqual(60 * MiB, rtx96.last_limit_val);
    try t.expectEqual(@as(usize, 1), rtx96.attr_calls);
    try t.expectEqual(stream_attr_access_policy_window, rtx96.last_attr_id);
    try t.expectEqual(@as(?*anyopaque, @ptrFromInt(base_ptr)), rtx96.last_win.base_ptr);
    try t.expectEqual(60 * MiB, rtx96.last_win.num_bytes);
    try t.expectEqual(@as(f32, 1.0), rtx96.last_win.hit_ratio);
    try t.expectEqual(access_prop_persisting, rtx96.last_win.hit_prop);
    try t.expectEqual(access_prop_normal, rtx96.last_win.miss_prop);

    // 2. RTX PRO 6000 (128 MiB L2, 112 MiB max_p): 75% headroom caps persist budget to 96 MiB (0.75 ratio).
    var rtx128 = FakeOps{ .l2 = @intCast(128 * MiB), .max_p = @intCast(112 * MiB), .max_w = @intCast(128 * MiB) };
    const r2 = applyWithOps(&rtx128, fake_stream, base_ptr, 128 * MiB);
    try t.expectEqual(Outcome.applied, r2.outcome);
    try t.expectEqual(96 * MiB, rtx128.last_limit_val);
    try t.expectEqual(128 * MiB, rtx128.last_win.num_bytes);
    try t.expectEqual(@as(f32, 0.75), rtx128.last_win.hit_ratio);

    // 3. Target exceeds max_window: window clamps cleanly to max_window.
    var clamped = FakeOps{ .l2 = @intCast(96 * MiB), .max_p = @intCast(64 * MiB), .max_w = @intCast(32 * MiB) };
    const r3 = applyWithOps(&clamped, fake_stream, base_ptr, 50 * MiB);
    try t.expectEqual(Outcome.applied, r3.outcome);
    try t.expectEqual(32 * MiB, clamped.last_limit_val);
    try t.expectEqual(32 * MiB, clamped.last_win.num_bytes);
    try t.expectEqual(@as(f32, 1.0), clamped.last_win.hit_ratio);
}

test "l2_persist: Grace-Blackwell GB10 sm_121 (24 MiB L2) pins <= 12 MiB states and skips oversized states" {
    const t = std.testing;
    const base_ptr: u64 = 0x0000_7f00_2000_0000;
    const fake_stream: abi.Stream = @ptrFromInt(0x2000);

    // 1. Compact state (<= 12 MiB, e.g. LFM3 C=32 = 9.75 MiB): pins cleanly with 50% L2 left for activations.
    var spark_ok = FakeOps{ .l2 = @intCast(24 * MiB), .max_p = @intCast(18 * MiB), .max_w = @intCast(64 * MiB) };
    const compact = 9 * MiB + 768 * 1024;
    const r1 = applyWithOps(&spark_ok, fake_stream, base_ptr, compact);
    try t.expectEqual(Outcome.applied, r1.outcome);
    try t.expectEqual(Tier.small_l2, r1.plan.?.tier);
    try t.expectEqual(compact, spark_ok.last_limit_val);
    try t.expectEqual(compact, spark_ok.last_win.num_bytes);
    try t.expectEqual(@as(f32, 1.0), spark_ok.last_win.hit_ratio);

    // 2. Oversized state (> 12 MiB, e.g. 28 MiB or 60 MiB) skips with ZERO driver mutations on GB10.
    var spark_skip = FakeOps{ .l2 = @intCast(24 * MiB), .max_p = @intCast(18 * MiB), .max_w = @intCast(64 * MiB) };
    const r2 = applyWithOps(&spark_skip, fake_stream, base_ptr, 28 * MiB);
    try t.expectEqual(Outcome.skipped_oversized_for_small_l2, r2.outcome);
    try t.expectEqual(@as(usize, 0), spark_skip.limit_calls);
    try t.expectEqual(@as(usize, 0), spark_skip.attr_calls);

    // 3. Smaller L2 (< 20 MiB, e.g. 6 MiB legacy GPU) skips cleanly.
    var legacy = FakeOps{ .l2 = @intCast(6 * MiB), .max_p = @intCast(3 * MiB), .max_w = @intCast(16 * MiB) };
    const r3 = applyWithOps(&legacy, fake_stream, base_ptr, 2 * MiB);
    try t.expectEqual(Outcome.skipped_small_l2, r3.outcome);
    try t.expectEqual(@as(usize, 0), legacy.limit_calls);
}

test "l2_persist: multi-slot spans, contiguous spans, stream reset, and driver refusals degrade cleanly" {
    const t = std.testing;
    const base_ptr: u64 = 0x1000_0000;
    const fake_stream: abi.Stream = @ptrFromInt(0x3000);

    try t.expectEqual(Span{ .ptr = base_ptr, .bytes = 8 * 312 * 1024 }, slotSpan(base_ptr, 312 * 1024, 8));
    try t.expectEqual(Span{}, slotSpan(0, 4096, 4));
    try t.expectEqual(Span{}, slotSpan(base_ptr, std.math.maxInt(usize), 2));
    try t.expectEqual(Span{ .ptr = base_ptr, .bytes = 4096 }, contiguousSpan(base_ptr, base_ptr + 4096));
    try t.expectEqual(Span{}, contiguousSpan(base_ptr, base_ptr));
    try t.expectEqual(Span{}, contiguousSpan(0, 4096));

    // Empty spans and driver errors never fail fatally.
    var rtx = FakeOps{ .l2 = @intCast(96 * MiB), .max_p = @intCast(64 * MiB), .max_w = @intCast(128 * MiB) };
    try t.expectEqual(Outcome.skipped_empty, applyWithOps(&rtx, fake_stream, 0, 1024).outcome);
    try t.expectEqual(Outcome.skipped_empty, applyWithOps(&rtx, fake_stream, base_ptr, 0).outcome);

    var ref_dev = FakeOps{ .l2 = @intCast(96 * MiB), .max_p = @intCast(64 * MiB), .max_w = @intCast(128 * MiB), .dev_rc = 201 };
    try t.expectEqual(Outcome.declined, applyWithOps(&ref_dev, fake_stream, base_ptr, 4 * MiB).outcome);

    var ref_lim = FakeOps{ .l2 = @intCast(96 * MiB), .max_p = @intCast(64 * MiB), .max_w = @intCast(128 * MiB), .limit_rc = 801 };
    try t.expectEqual(Outcome.declined, applyWithOps(&ref_lim, fake_stream, base_ptr, 4 * MiB).outcome);
    try t.expectEqual(@as(usize, 0), ref_lim.attr_calls);

    var ref_attr = FakeOps{ .l2 = @intCast(96 * MiB), .max_p = @intCast(64 * MiB), .max_w = @intCast(128 * MiB), .attr_rc = 801 };
    try t.expectEqual(Outcome.declined, applyWithOps(&ref_attr, fake_stream, base_ptr, 4 * MiB).outcome);

    // Stream reset clears window back to normal eviction.
    try t.expect(resetWithOps(&rtx, fake_stream));
    try t.expectEqual(@as(?*anyopaque, null), rtx.last_win.base_ptr);
    try t.expectEqual(@as(usize, 0), rtx.last_win.num_bytes);
    try t.expectEqual(@as(f32, 0.0), rtx.last_win.hit_ratio);
    try t.expectEqual(access_prop_normal, rtx.last_win.hit_prop);
    try t.expectEqual(access_prop_normal, rtx.last_win.miss_prop);
    try t.expect(!resetWithOps(&ref_attr, fake_stream));
}
