//! Best-effort Blackwell L2 persistence window (CU_ACCESS_PROPERTY_PERSISTING) for hot GDP recurrent state.
const std = @import("std");
const cuda = @import("cuda");

const abi = cuda.abi;

/// Only engage L2 pinning on GPUs with >= 64 MiB L2 (RTX PRO 6000 sm_120); skip smaller caches (GB10 24 MiB).
pub const min_l2_bytes: usize = 64 * 1024 * 1024;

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

pub const Caps = struct {
    l2_bytes: usize,
    max_persisting: usize,
    max_window: usize,
};

pub const Plan = struct {
    base_ptr: u64,
    window_bytes: usize,
    persist_bytes: usize,
    hit_ratio: f32,
};

pub const Outcome = enum { applied, skipped_empty, skipped_small_l2, unavailable, declined };

pub const Result = struct {
    outcome: Outcome,
    plan: ?Plan = null,
    l2_bytes: usize = 0,
};

/// Compute an L2 persistence plan bounded by device L2, persisting-set cap, and access-policy window cap.
pub fn computePlan(caps: Caps, base_ptr: u64, target_bytes: usize) ?Plan {
    if (base_ptr == 0 or target_bytes == 0) return null;
    if (caps.l2_bytes < min_l2_bytes or caps.max_persisting == 0 or caps.max_window == 0) return null;
    const window_bytes = @min(target_bytes, caps.max_window);
    const persist_bytes = @min(window_bytes, caps.max_persisting);
    const hit_ratio: f32 = if (persist_bytes >= window_bytes)
        1.0
    else
        @as(f32, @floatFromInt(persist_bytes)) / @as(f32, @floatFromInt(window_bytes));
    return .{
        .base_ptr = base_ptr,
        .window_bytes = window_bytes,
        .persist_bytes = persist_bytes,
        .hit_ratio = hit_ratio,
    };
}

pub const FnDeviceGetAttr = *const fn (*c_int, c_int, abi.Device) callconv(.c) abi.Result;
pub const FnCtxSetLimit = *const fn (c_int, usize) callconv(.c) abi.Result;
pub const FnStreamSetAttr = *const fn (abi.Stream, c_int, *const StreamAttrValue) callconv(.c) abi.Result;

pub fn applyWithOps(ops: anytype, stream: abi.Stream, base_ptr: u64, target_bytes: usize) Result {
    if (base_ptr == 0 or target_bytes == 0) return .{ .outcome = .skipped_empty };
    var dev: abi.Device = 0;
    if (ops.ctxGetDevice(&dev) != abi.success) return .{ .outcome = .declined };
    var l2_raw: c_int = 0;
    if (ops.deviceGetAttr(&l2_raw, attr_l2_cache_size, dev) != abi.success or l2_raw <= 0) return .{ .outcome = .declined };
    const l2_bytes: usize = @intCast(l2_raw);
    if (l2_bytes < min_l2_bytes) return .{ .outcome = .skipped_small_l2, .l2_bytes = l2_bytes };

    var max_p_raw: c_int = 0;
    var max_w_raw: c_int = 0;
    if (ops.deviceGetAttr(&max_p_raw, attr_max_persisting_l2, dev) != abi.success or max_p_raw <= 0) {
        return .{ .outcome = .declined, .l2_bytes = l2_bytes };
    }
    if (ops.deviceGetAttr(&max_w_raw, attr_max_window, dev) != abi.success or max_w_raw <= 0) {
        return .{ .outcome = .declined, .l2_bytes = l2_bytes };
    }
    const p = computePlan(.{
        .l2_bytes = l2_bytes,
        .max_persisting = @intCast(max_p_raw),
        .max_window = @intCast(max_w_raw),
    }, base_ptr, target_bytes) orelse return .{ .outcome = .skipped_small_l2, .l2_bytes = l2_bytes };

    if (ops.ctxSetLimit(limit_persisting_l2, p.persist_bytes) != abi.success) {
        return .{ .outcome = .declined, .plan = p, .l2_bytes = l2_bytes };
    }
    var val: StreamAttrValue = .{ .pad = @splat(0) };
    val.access_policy_window = .{
        .base_ptr = @ptrFromInt(p.base_ptr),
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

/// Best-effort L2 persistence configuration against a live CUDA driver; never fails engine boot.
pub fn apply(d: *const cuda.Driver, stream: cuda.Stream, base_ptr: u64, target_bytes: usize) Result {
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

test "l2_persist: pins hot GDP state on RTX PRO 6000 (96-128 MiB L2) and clamps to window/persist caps" {
    const t = std.testing;
    const FakeOps = struct {
        l2: c_int,
        max_p: c_int,
        max_w: c_int,
        limit_rc: abi.Result = abi.success,
        attr_rc: abi.Result = abi.success,
        limit_calls: usize = 0,
        attr_calls: usize = 0,
        last_limit_id: c_int = -1,
        last_limit_val: usize = 0,
        last_attr_id: c_int = -1,
        last_win: AccessPolicyWindow = .{},

        pub fn ctxGetDevice(_: *@This(), dev: *abi.Device) abi.Result {
            dev.* = 0;
            return abi.success;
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

    const MiB: usize = 1024 * 1024;
    const fake_stream: abi.Stream = @ptrFromInt(0x4001);
    const gdp_ptr: u64 = 0x1_0000_0000;

    // 1. RTX PRO 6000 (96 MiB L2, 64 MiB persist, 128 MiB window): 50.3 MiB GDP state pins at hit_ratio = 1.0.
    var rtx = FakeOps{ .l2 = @intCast(96 * MiB), .max_p = @intCast(64 * MiB), .max_w = @intCast(128 * MiB) };
    const r1 = applyWithOps(&rtx, fake_stream, gdp_ptr, 50 * MiB + 300 * 1024);
    try t.expectEqual(Outcome.applied, r1.outcome);
    try t.expectEqual(@as(usize, 1), rtx.limit_calls);
    try t.expectEqual(limit_persisting_l2, rtx.last_limit_id);
    try t.expectEqual(50 * MiB + 300 * 1024, rtx.last_limit_val);
    try t.expectEqual(@as(usize, 1), rtx.attr_calls);
    try t.expectEqual(stream_attr_access_policy_window, rtx.last_attr_id);
    try t.expectEqual(@as(?*anyopaque, @ptrFromInt(gdp_ptr)), rtx.last_win.base_ptr);
    try t.expectEqual(50 * MiB + 300 * 1024, rtx.last_win.num_bytes);
    try t.expectEqual(@as(f32, 1.0), rtx.last_win.hit_ratio);
    try t.expectEqual(access_prop_persisting, rtx.last_win.hit_prop);
    try t.expectEqual(access_prop_normal, rtx.last_win.miss_prop);

    // 2. Window exceeds max_persisting: hit_ratio scales cleanly as persist / window.
    var multi = FakeOps{ .l2 = @intCast(128 * MiB), .max_p = @intCast(64 * MiB), .max_w = @intCast(128 * MiB) };
    const r2 = applyWithOps(&multi, fake_stream, gdp_ptr, 128 * MiB);
    try t.expectEqual(Outcome.applied, r2.outcome);
    try t.expectEqual(64 * MiB, multi.last_limit_val);
    try t.expectEqual(128 * MiB, multi.last_win.num_bytes);
    try t.expectEqual(@as(f32, 0.5), multi.last_win.hit_ratio);

    // 3. Target exceeds max_window: window clamps to max_window.
    var clamped = FakeOps{ .l2 = @intCast(96 * MiB), .max_p = @intCast(64 * MiB), .max_w = @intCast(32 * MiB) };
    const r3 = applyWithOps(&clamped, fake_stream, gdp_ptr, 50 * MiB);
    try t.expectEqual(Outcome.applied, r3.outcome);
    try t.expectEqual(32 * MiB, clamped.last_limit_val);
    try t.expectEqual(32 * MiB, clamped.last_win.num_bytes);
    try t.expectEqual(@as(f32, 1.0), clamped.last_win.hit_ratio);

    // 4. DGX Spark GB10 (24 MiB L2 < 64 MiB threshold): gracefully skipped with zero driver mutations.
    var spark = FakeOps{ .l2 = @intCast(24 * MiB), .max_p = @intCast(12 * MiB), .max_w = @intCast(64 * MiB) };
    const r4 = applyWithOps(&spark, fake_stream, gdp_ptr, 28 * MiB);
    try t.expectEqual(Outcome.skipped_small_l2, r4.outcome);
    try t.expectEqual(@as(usize, 0), spark.limit_calls);
    try t.expectEqual(@as(usize, 0), spark.attr_calls);

    // 5. Empty range and driver refusal both degrade cleanly without error.
    try t.expectEqual(Outcome.skipped_empty, applyWithOps(&rtx, fake_stream, 0, 50 * MiB).outcome);
    try t.expectEqual(Outcome.skipped_empty, applyWithOps(&rtx, fake_stream, gdp_ptr, 0).outcome);
    var ref_lim = FakeOps{ .l2 = @intCast(96 * MiB), .max_p = @intCast(64 * MiB), .max_w = @intCast(128 * MiB), .limit_rc = 801 };
    try t.expectEqual(Outcome.declined, applyWithOps(&ref_lim, fake_stream, gdp_ptr, 28 * MiB).outcome);
    try t.expectEqual(@as(usize, 0), ref_lim.attr_calls);
    var ref_attr = FakeOps{ .l2 = @intCast(96 * MiB), .max_p = @intCast(64 * MiB), .max_w = @intCast(128 * MiB), .attr_rc = 801 };
    try t.expectEqual(Outcome.declined, applyWithOps(&ref_attr, fake_stream, gdp_ptr, 28 * MiB).outcome);
}
