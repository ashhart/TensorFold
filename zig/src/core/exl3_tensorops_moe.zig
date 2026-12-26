//! Opt-in Metal 4 grouped EXL3 MoE: a GPU plan over disk-native descriptors, six buckets, act_quant and combine.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const x3 = @import("exl3_projection.zig");
pub const Mode = @import("exl3_tensorops.zig").Mode;

/// Rows one launch carries at most.
pub const max_rows = @import("exl3_moe_scratch.zig").max_rows;
/// Router slots one plan orders.
pub const max_slots = @import("exl3_moe_scratch.zig").max_slots;
/// Experts a plan numbers.
pub const max_experts: u32 = 512;
/// The most 16-, 32-, or 64-row tiles 24,576 slots over 512 experts can need.
pub const max_tiles: u32 = 1264;
/// The widest gate/up K and down N the lane holds.
pub const max_k: u32 = 5120;
/// Picks a combine sorts.
pub const max_picks: u32 = 8;
/// Rotated fp16 rows of the widest plan, [tile * 32 + row][K].
pub const x_rot_bytes: usize = @as(usize, max_tiles) * 32 * max_k * 2;
/// The plan struct and its aligned headroom.
pub const plan_bytes: usize = 1024 * 1024;

/// MoE launches through the tensor path, process-wide.
pub var dispatches_moe_tensorops = std.atomic.Value(u64).init(0);
/// MoE calls left on the exact kernels, process-wide.
pub var dispatches_moe_fallback = std.atomic.Value(u64).init(0);

var loads = std.atomic.Value(u64).init(0);

pub const Stats = struct { tensorops: u64 = 0, fallback: u64 = 0 };

pub fn stats() Stats {
    return .{ .tensorops = dispatches_moe_tensorops.load(.monotonic), .fallback = dispatches_moe_fallback.load(.monotonic) };
}

pub fn resetStats() void {
    dispatches_moe_tensorops.store(0, .monotonic);
    dispatches_moe_fallback.store(0, .monotonic);
}

pub fn loaded() bool {
    return loads.load(.monotonic) != 0;
}

pub const Tile = extern struct {
    expert_id: u32,
    slot_start: u32,
    tile_rows: u32,
    x_rot_tile_idx: u32,
};

/// The GPU plan: slot order, three height sections, eighteen bucket lists and twenty-one indirect blocks.
pub const Plan = extern struct {
    offsets: [max_experts + 1]u32,
    order: [max_slots]u32,
    flat: [3][max_tiles]Tile,
    buckets: [18][max_tiles]Tile,
    ind: [21][4]u32,
    total_tiles: u32,
    flat_counts: [3]u32,
    bucket_tiles: [18]u32,
};

pub const PlanArgs = extern struct { slots: u32, experts: u32, k: u32, n: u32, tile_m: u32 };
pub const RotArgs = extern struct { slots: u32, picks: u32, per_slot_x: u32, k: u32, x_stride: u64, tile_m: u32, pad: u32 };
pub const GemmArgs = extern struct { k: u32, n: u32, y_stride: u32, x_rot_rows: u32 };
pub const SwigluArgs = extern struct { rows: u32, width: u32, weighted: u32, has_y: u32, limit: f32 };
pub const CombineArgs = extern struct { rows: u32, n: u32, picks: u32, experts: u32, has_shared: u32 };

comptime {
    if (@sizeOf(Tile) != 16) @compileError("TfExl3ToMoeTile ABI moved");
    if (@sizeOf(Plan) != 525484) @compileError("TfExl3ToMoePlan ABI moved");
    if (@sizeOf(PlanArgs) != 20 or @sizeOf(RotArgs) != 32) @compileError("MoE scalar ABI moved");
    if (@sizeOf(GemmArgs) != 16 or @sizeOf(SwigluArgs) != 20 or @sizeOf(CombineArgs) != 20) @compileError("MoE epilogue ABI moved");
}

const order_off = @offsetOf(Plan, "order");
const flat_off = @offsetOf(Plan, "flat");
const buckets_off = @offsetOf(Plan, "buckets");
const ind_off = @offsetOf(Plan, "ind");
const bucket_bytes = max_tiles * @sizeOf(Tile);
/// Bucket index order; h5 is last because the even widths came first.
const halves_list = [6]u32{ 4, 6, 8, 10, 12, 5 };

pub fn bucketIndOffset(height: usize, bucket: usize) usize {
    return ind_off + (height * 6 + bucket) * 4 * 4;
}

fn rotIndOffset(height: usize) usize {
    return ind_off + (18 + height) * 4 * 4;
}

fn bucketOffset(height: usize, bucket: usize) usize {
    return buckets_off + (height * 6 + bucket) * bucket_bytes;
}

fn bucketOf(halves: u32) u32 {
    return switch (halves) {
        4 => 0,
        6 => 1,
        8 => 2,
        10 => 3,
        12 => 4,
        5 => 5,
        else => 6,
    };
}

fn halvesSupported(halves: u32) bool {
    return bucketOf(halves) < 6;
}

fn descriptorsHalvesSupported(list: []const x3.ExpertDescriptor) bool {
    for (list) |d| if (!halvesSupported(d.halves)) return false;
    return true;
}

/// Byte capacities supplied by the owner of the two scratch suballocations.
pub const Scratch = @import("exl3_moe_scratch.zig").Capacity;

/// The routed shape, scratch bounds and SwiGLU clamp.
pub const Call = struct {
    scratch: Scratch,
    rows: u32,
    experts: u32,
    picks: u32,
    hidden: u32,
    width: u32,
    limit: f32,
    has_shared: bool = false,
};

/// True for shapes the lane's plan and six width buckets can carry; descriptors must hold h4/h5/h6/h8/h10/h12.
pub fn supports(c: Call) bool {
    if (c.rows < 16 or c.experts == 0 or c.experts > max_experts) return false;
    if (c.picks == 0 or c.picks > max_picks) return false;
    if (c.hidden == 0 or c.hidden > max_k or c.hidden % 128 != 0) return false;
    if (c.width == 0 or c.width > max_k or c.width % 128 != 0) return false;
    return true;
}

/// True when all `count` descriptors fit the six width buckets; short or odd views are refused.
pub fn descriptorsSupported(desc: x3.View, count: u32) bool {
    if (count == 0 or count > max_experts) return false;
    const bytes = @as(usize, count) * @sizeOf(x3.ExpertDescriptor);
    const len = desc.buffer.length();
    if (desc.offset % @alignOf(x3.ExpertDescriptor) != 0 or desc.offset > len or bytes > len - desc.offset) return false;
    const list: [*]const x3.ExpertDescriptor = @ptrCast(@alignCast(desc.buffer.contents() + desc.offset));
    return descriptorsHalvesSupported(list[0..count]);
}

/// The greedy 64/32/16 tile above 12,288 slots; otherwise the 32-row or 16-row tile.
pub fn chooseTileM(slots: u32, experts: u32) u32 {
    if (slots > 12288) return 64;
    return if (slots >= experts * 16) 32 else 16;
}

fn heightClass(height: u32) usize {
    return if (height == 16) 0 else if (height == 32) 1 else 2;
}

/// The m_half bucket order: h6, h8, h5; other widths have no m_half kernel.
fn mhalfIndex(bucket: usize) ?usize {
    return switch (bucket) {
        1 => 0,
        2 => 1,
        5 => 2,
        else => null,
    };
}

/// True when `a` and `b` hold the same per-expert halves, so a gate plan's buckets and ind fit `up` too.
pub fn sameHalves(a: x3.View, b: x3.View, count: u32) bool {
    const bytes = @as(usize, count) * @sizeOf(x3.ExpertDescriptor);
    const la_len = a.buffer.length();
    const lb_len = b.buffer.length();
    if (a.offset % @alignOf(x3.ExpertDescriptor) != 0 or b.offset % @alignOf(x3.ExpertDescriptor) != 0) return false;
    if (a.offset > la_len or b.offset > lb_len or bytes > la_len - a.offset or bytes > lb_len - b.offset) return false;
    const la: [*]const x3.ExpertDescriptor = @ptrCast(@alignCast(a.buffer.contents() + a.offset));
    const lb: [*]const x3.ExpertDescriptor = @ptrCast(@alignCast(b.buffer.contents() + b.offset));
    for (0..count) |i| if (la[i].halves != lb[i].halves) return false;
    return true;
}

pub const Pipelines = struct {
    mode: Mode,
    lib: mtl.Library,
    plan: mtl.Pipeline,
    rot_in: mtl.Pipeline,
    gemm: [6][2]mtl.Pipeline,
    gemm_mhalf: [3][2]mtl.Pipeline,
    swiglu_actq: mtl.Pipeline,
    combine: mtl.Pipeline,
    x_rot: mtl.Buffer,
    plan_buf: mtl.Buffer,

    /// Loads the optional lane only on a tensor-unit device; no buffer exists when it is null.
    pub fn load(device: mtl.Device) !Pipelines {
        return loadSourceWith(device, sources.core_exl3_tensorops_moe, .turbo);
    }
    pub fn loadWith(device: mtl.Device, mode: Mode) !Pipelines {
        if (!device.tensorUnits()) return error.TensorUnitsRequired;
        return loadSourceWith(device, sources.core_exl3_tensorops_moe, mode);
    }
    /// The same kernels from other source: the contract's planted control edits the mul1 multiplier.
    pub fn loadSource(device: mtl.Device, src: []const u8) !Pipelines {
        return loadSourceWith(device, src, .turbo);
    }
    pub fn loadSourceWith(device: mtl.Device, src: []const u8, mode: Mode) !Pipelines {
        if (mode == .off) return error.UnsupportedExl3Mode;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
        errdefer lib.deinit();
        const plan = try mtl.Pipeline.init(device, lib, "tf_exl3_to_moe_plan", false);
        errdefer plan.deinit();
        const rot_in = try mtl.Pipeline.init(device, lib, "tf_exl3_to_moe_rot_in", false);
        errdefer rot_in.deinit();
        var gemm: [6][2]mtl.Pipeline = undefined;
        var made: usize = 0;
        errdefer for (0..made) |i| if (mode == .turbo) gemm[i / 2][i % 2].deinit() else gemm[i][0].deinit();
        var gemm_mhalf: [3][2]mtl.Pipeline = undefined;
        var made_m: usize = 0;
        errdefer for (0..made_m) |i| gemm_mhalf[i / 2][i % 2].deinit();
        if (mode == .turbo) {
            const names: [6][2][:0]const u8 = .{
                .{ "tf_exl3_to_moe_h4_bm16", "tf_exl3_to_moe_h4_bm32" },
                .{ "tf_exl3_to_moe_h6_bm16", "tf_exl3_to_moe_h6_bm32" },
                .{ "tf_exl3_to_moe_h8_bm16", "tf_exl3_to_moe_h8_bm32" },
                .{ "tf_exl3_to_moe_h10_bm16", "tf_exl3_to_moe_h10_bm32" },
                .{ "tf_exl3_to_moe_h12_bm16", "tf_exl3_to_moe_h12_bm32" },
                .{ "tf_exl3_to_moe_h5_bm16", "tf_exl3_to_moe_h5_bm32" },
            };
            for (names, 0..) |pair, bi| {
                for (pair, 0..) |kernel, mi| {
                    gemm[bi][mi] = try mtl.Pipeline.init(device, lib, kernel, false);
                    made += 1;
                    if (gemm[bi][mi].simdWidth() != 32 or gemm[bi][mi].maxThreads() < 128) return error.UnsupportedExl3Simd;
                }
            }
            const mhalf_names: [3][2][:0]const u8 = .{
                .{ "tf_exl3_to_moe_h6_bm32m", "tf_exl3_to_moe_h6_bm64m" },
                .{ "tf_exl3_to_moe_h8_bm32m", "tf_exl3_to_moe_h8_bm64m" },
                .{ "tf_exl3_to_moe_h5_bm32m", "tf_exl3_to_moe_h5_bm64m" },
            };
            for (mhalf_names, 0..) |pair, bi| {
                for (pair, 0..) |kernel, mi| {
                    gemm_mhalf[bi][mi] = try mtl.Pipeline.init(device, lib, kernel, false);
                    made_m += 1;
                    if (gemm_mhalf[bi][mi].simdWidth() != 32 or gemm_mhalf[bi][mi].maxThreads() < 128) return error.UnsupportedExl3Simd;
                }
            }
        } else {
            var name: [64]u8 = undefined;
            for (halves_list, 0..) |halves, b| {
                const kernel = try std.fmt.bufPrint(&name, "tf_exl3_to_moe_h{d}_bm32t", .{halves});
                gemm[b][0] = try mtl.Pipeline.init(device, lib, kernel, false);
                made += 1;
                if (gemm[b][0].simdWidth() != 32 or gemm[b][0].maxThreads() < 128) return error.UnsupportedExl3Simd;
            }
        }
        const swiglu_actq = try mtl.Pipeline.init(device, lib, "tf_exl3_to_swiglu_actq", false);
        errdefer swiglu_actq.deinit();
        const combine = try mtl.Pipeline.init(device, lib, "tf_exl3_to_moe_combine", false);
        errdefer combine.deinit();
        for ([_]mtl.Pipeline{ plan, rot_in, swiglu_actq, combine }) |q| {
            if (q.simdWidth() != 32 or q.maxThreads() < 128) return error.UnsupportedExl3Simd;
        }
        const x_rot = try device.buffer(x_rot_bytes, mtl.ResourceOptions.shared);
        errdefer x_rot.deinit();
        const plan_buf = try device.buffer(plan_bytes, mtl.ResourceOptions.shared);
        errdefer plan_buf.deinit();
        @memset(x_rot.contents()[0..x_rot_bytes], 0);
        @memset(plan_buf.contents()[0..plan_bytes], 0);
        _ = loads.fetchAdd(1, .monotonic);
        return .{ .mode = mode, .lib = lib, .plan = plan, .rot_in = rot_in, .gemm = gemm, .gemm_mhalf = gemm_mhalf, .swiglu_actq = swiglu_actq, .combine = combine, .x_rot = x_rot, .plan_buf = plan_buf };
    }

    pub fn deinit(p: *Pipelines) void {
        if (p.mode == .turbo) {
            for (0..6) |bi| for (0..2) |mi| p.gemm[bi][mi].deinit();
            for (0..3) |bi| for (0..2) |mi| p.gemm_mhalf[bi][mi].deinit();
        } else {
            for (0..6) |bi| p.gemm[bi][0].deinit();
        }
        p.plan.deinit();
        p.rot_in.deinit();
        p.swiglu_actq.deinit();
        p.combine.deinit();
        p.x_rot.deinit();
        p.plan_buf.deinit();
        p.lib.deinit();
        _ = loads.fetchSub(1, .monotonic);
        p.* = undefined;
    }
};

fn view(buf: mtl.Buffer, offset: usize) x3.View {
    return .{ .buffer = buf, .offset = offset };
}

fn planView(p: *const Pipelines, offset: usize) x3.View {
    return view(p.plan_buf, offset);
}

fn flatView(p: *const Pipelines, height: usize) x3.View {
    return planView(p, flat_off + height * bucket_bytes);
}

pub fn orderView(p: *const Pipelines) x3.View {
    return planView(p, order_off);
}

pub fn bucketView(p: *const Pipelines, height: usize, bucket: usize) x3.View {
    return planView(p, bucketOffset(height, bucket));
}

pub fn encodePlan(p: *const Pipelines, e: mtl.ComputeEncoder, descriptors: x3.View, picks: x3.View, slots: u32, experts: u32, k: u32, n: u32, tile_m: u32) void {
    e.setPipeline(p.plan);
    e.setBuffer(picks.buffer, picks.offset, 0);
    e.setBuffer(descriptors.buffer, descriptors.offset, 1);
    e.setBuffer(p.plan_buf, 0, 2);
    e.setValue(PlanArgs{ .slots = slots, .experts = experts, .k = k, .n = n, .tile_m = tile_m }, 3);
    e.dispatchGroups(.{ .width = 1 }, .{ .width = 512 });
    e.barrier();
}

pub fn encodeRot(p: *const Pipelines, e: mtl.ComputeEncoder, x: x3.View, descriptors: x3.View, picks: u32, k: u32, x_stride: u64, per_slot_x: u32, height: u32) void {
    const h = heightClass(height);
    e.setPipeline(p.rot_in);
    e.setBuffer(x.buffer, x.offset, 0);
    e.setBuffer(descriptors.buffer, descriptors.offset, 1);
    const flat = flatView(p, h);
    e.setBuffer(flat.buffer, flat.offset, 2);
    const order = orderView(p);
    e.setBuffer(order.buffer, order.offset, 3);
    e.setBuffer(p.x_rot, 0, 4);
    e.setValue(RotArgs{ .slots = 0, .picks = picks, .per_slot_x = per_slot_x, .k = k, .x_stride = x_stride, .tile_m = height, .pad = 0 }, 5);
    e.dispatchIndirect(p.plan_buf, rotIndOffset(h), .{ .width = 128 });
}

fn encodeGemms(p: *const Pipelines, e: mtl.ComputeEncoder, descriptors: x3.View, y: x3.View, k: u32, n: u32, x_rot_rows: u32) void {
    const h_lo: usize = if (p.mode == .twosum) 1 else 0;
    for (h_lo..(if (p.mode == .twosum) 2 else 3)) |h| {
        for (0..6) |b| {
            var pipe = if (p.mode == .twosum) p.gemm[b][0] else p.gemm[b][if (h == 0) 0 else 1];
            if (p.mode != .twosum and h == 1) {
                if (mhalfIndex(b)) |idx| pipe = p.gemm_mhalf[idx][0] else pipe = p.gemm[b][1];
            } else if (p.mode != .twosum and h == 2) {
                if (mhalfIndex(b)) |idx| pipe = p.gemm_mhalf[idx][1] else pipe = p.gemm[b][1];
            }
            e.setPipeline(pipe);
            e.setBuffer(descriptors.buffer, descriptors.offset, 0);
            const tiles = bucketView(p, h, b);
            e.setBuffer(tiles.buffer, tiles.offset, 1);
            const order = orderView(p);
            e.setBuffer(order.buffer, order.offset, 2);
            e.setBuffer(p.x_rot, 0, 3);
            e.setBuffer(y.buffer, y.offset, 4);
            e.setValue(GemmArgs{ .k = k, .n = n, .y_stride = n, .x_rot_rows = x_rot_rows }, 5);
            e.dispatchIndirect(p.plan_buf, bucketIndOffset(h, b), .{ .width = 128 });
        }
    }
    e.barrier();
}

fn encodeSwiglu(p: *const Pipelines, e: mtl.ComputeEncoder, gate: x3.View, up: x3.View, weights: x3.View, y: x3.View, yq: x3.View, rows: u32, width: u32, weighted: bool, has_y: bool, limit: f32) void {
    e.setPipeline(p.swiglu_actq);
    e.setBuffer(gate.buffer, gate.offset, 0);
    e.setBuffer(up.buffer, up.offset, 1);
    e.setBuffer(weights.buffer, weights.offset, 2);
    e.setBuffer(y.buffer, y.offset, 3);
    e.setBuffer(yq.buffer, yq.offset, 4);
    e.setValue(SwigluArgs{ .rows = rows, .width = width, .weighted = @intFromBool(weighted), .has_y = @intFromBool(has_y), .limit = limit }, 5);
    e.dispatchGroups(.{ .width = width / 128, .height = rows }, .{ .width = 128 });
    e.barrier();
}

fn encodeCombine(p: *const Pipelines, e: mtl.ComputeEncoder, eout: x3.View, shared_down: x3.View, picks: x3.View, out: x3.View, rows: u32, hidden: u32, picks_n: u32, experts: u32, has_shared: bool) void {
    e.setPipeline(p.combine);
    e.setBuffer(eout.buffer, eout.offset, 0);
    e.setBuffer(shared_down.buffer, shared_down.offset, 1);
    e.setBuffer(picks.buffer, picks.offset, 2);
    e.setBuffer(out.buffer, out.offset, 3);
    e.setValue(CombineArgs{ .rows = rows, .n = hidden, .picks = picks_n, .experts = experts, .has_shared = @intFromBool(has_shared) }, 4);
    e.dispatchGroups(.{ .width = hidden / 128, .height = rows }, .{ .width = 256 });
    e.barrier();
}

/// The shared gate/up's clamped SwiGLU and act_quant, in place when gate and up share y and yq.
pub fn encodeSwigluActq(p: *const Pipelines, e: mtl.ComputeEncoder, gate: x3.View, up: x3.View, y: x3.View, yq: x3.View, rows: u32, width: u32, limit: f32) void {
    encodeSwiglu(p, e, gate, up, yq, y, yq, rows, width, false, true, limit);
}

/// Count a call the tensor path cannot take, for the prompt profile.
pub fn noteFallback() void {
    _ = dispatches_moe_fallback.fetchAdd(1, .monotonic);
}

/// One projection with an optional plan already built by an earlier call whose buckets match.
pub fn encodeProjectionWithPlan(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    descriptors: x3.View,
    picks: x3.View,
    x: x3.View,
    y: x3.View,
    rows: u32,
    experts_n: u32,
    picks_n: u32,
    k: u32,
    n: u32,
    x_stride: u64,
    per_slot_x: u32,
    tile_m: u32,
    plan_ready: bool,
) void {
    const slots = rows * picks_n;
    if (!plan_ready) encodePlan(p, e, descriptors, picks, slots, experts_n, k, n, tile_m);
    if (p.mode != .twosum) encodeRot(p, e, x, descriptors, picks_n, k, x_stride, per_slot_x, 16);
    encodeRot(p, e, x, descriptors, picks_n, k, x_stride, per_slot_x, 32);
    if (p.mode != .twosum) encodeRot(p, e, x, descriptors, picks_n, k, x_stride, per_slot_x, 64);
    e.barrier(); // each height rotates its own tiles
    encodeGemms(p, e, descriptors, y, k, n, max_tiles * 32);
}

fn tileM(p: *const Pipelines, slots: u32, experts: u32) u32 {
    return if (p.mode == .twosum) 32 else chooseTileM(slots, experts);
}

/// One indirect projection: plan the current descriptors, rotate its rows, and run its six GEMM buckets.
pub fn encodeProjection(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    descriptors: x3.View,
    picks: x3.View,
    x: x3.View,
    y: x3.View,
    rows: u32,
    experts_n: u32,
    picks_n: u32,
    k: u32,
    n: u32,
    x_stride: u64,
    per_slot_x: u32,
) void {
    const slots = rows * picks_n;
    const tile_m = tileM(p, slots, experts_n);
    encodeProjectionWithPlan(p, e, descriptors, picks, x, y, rows, experts_n, picks_n, k, n, x_stride, per_slot_x, tile_m, false);
}

/// Validate a launch against plan limits and its owner's scratch bounds before binding any GPU resources.
pub fn checkLaunch(c: Call) !void {
    return checkLaunchWith(c, .turbo);
}
fn checkLaunchWith(c: Call, mode: Mode) !void {
    if (c.rows == 0 or c.rows > max_rows or c.picks == 0 or c.picks > max_picks) return error.InvalidMoeRows;
    const slots = c.rows * c.picks;
    if (slots > max_slots) return error.InvalidMoeSlots;
    if (c.hidden > max_k or c.width > max_k or c.hidden % 128 != 0 or c.width % 128 != 0) return error.InvalidMoeShape;
    const tile_m = if (mode == .twosum) 32 else chooseTileM(slots, c.experts);
    if (tile_m == 16 and slots > 12288) return error.InvalidMoeSlots;
    try c.scratch.check(c);
}

/// One launch of at most max_rows rows; the caller guarantees its slot count fits the plan.
pub fn encodeLaunch(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    gate_desc: x3.View,
    up_desc: x3.View,
    down_desc: x3.View,
    picks: x3.View,
    wts: x3.View,
    shared_down: x3.View,
    x: x3.View,
    act: x3.View,
    eout: x3.View,
    out: x3.View,
    c: Call,
) !void {
    try checkLaunchWith(c, p.mode);
    const slots = c.rows * c.picks;
    const tile_m = tileM(p, slots, c.experts);
    const up_off = @as(usize, slots) * c.width * 2;
    const act_bytes = try std.math.mul(usize, slots, @as(usize, c.width) * 2);
    const eout_bytes = try std.math.mul(usize, slots, @max(@as(usize, c.width) * 2, @as(usize, c.hidden)) * 2);
    try x3.check(act, act_bytes, 2);
    try x3.check(eout, eout_bytes, 2);
    encodeProjectionWithPlan(p, e, gate_desc, picks, x, eout, c.rows, c.experts, c.picks, c.hidden, c.width, c.hidden, 0, tile_m, false);
    const reuse = sameHalves(gate_desc, up_desc, c.experts);
    encodeProjectionWithPlan(p, e, up_desc, picks, x, view(eout.buffer, eout.offset + up_off), c.rows, c.experts, c.picks, c.hidden, c.width, c.hidden, 0, tile_m, reuse);
    encodeSwiglu(p, e, eout, view(eout.buffer, eout.offset + up_off), wts, act, act, slots, c.width, true, false, c.limit);
    encodeProjectionWithPlan(p, e, down_desc, picks, act, eout, c.rows, c.experts, c.picks, c.width, c.hidden, c.width, 1, tile_m, false);
    encodeCombine(p, e, eout, shared_down, picks, out, c.rows, c.hidden, c.picks, c.experts, c.has_shared);
    _ = dispatches_moe_tensorops.fetchAdd(1, .monotonic);
}

/// Routed MoE over `c.rows`, chunked by max_rows or the act/eout headroom; false leaves the exact kernels.
pub fn encodeMoE(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    gate_desc: x3.View,
    up_desc: x3.View,
    down_desc: x3.View,
    picks: x3.View,
    wts: x3.View,
    shared_down: x3.View,
    x: x3.View,
    act: x3.View,
    eout: x3.View,
    out: x3.View,
    c: Call,
) !bool {
    if (!supports(c) or !descriptorsSupported(gate_desc, c.experts) or !descriptorsSupported(up_desc, c.experts) or
        !descriptorsSupported(down_desc, c.experts))
    {
        _ = dispatches_moe_fallback.fetchAdd(1, .monotonic);
        return false;
    }
    const step = c.scratch.step(c);
    if (step == 0) return error.InvalidMoeSlots;
    var row: u32 = 0;
    while (row < c.rows) : (row += step) {
        const rows = @min(step, c.rows - row);
        var part = c;
        part.rows = rows;
        try encodeLaunch(p, e, gate_desc, up_desc, down_desc, .{ .buffer = picks.buffer, .offset = picks.offset + @as(usize, row) * c.picks * 4 }, .{ .buffer = wts.buffer, .offset = wts.offset + @as(usize, row) * c.picks * 4 }, .{ .buffer = shared_down.buffer, .offset = shared_down.offset + @as(usize, row) * c.hidden * 2 }, .{ .buffer = x.buffer, .offset = x.offset + @as(usize, row) * c.hidden * 2 }, act, eout, .{ .buffer = out.buffer, .offset = out.offset + @as(usize, row) * c.hidden * 2 }, part);
    }
    return true;
}

test "the MoE plan reserves three heights and six buckets and dispatches h5 at bucket 5" {
    try std.testing.expectEqual(@as(usize, 525484), @sizeOf(Plan));
    try std.testing.expect(@sizeOf(Plan) <= plan_bytes);
    for (halves_list, 0..) |halves, bucket| try std.testing.expectEqual(@as(u32, @intCast(bucket)), bucketOf(halves));
    try std.testing.expectEqual(@as(u32, 6), bucketOf(7));
    try std.testing.expectEqual(@as(u32, 6), bucketOf(9));
    try std.testing.expect(halvesSupported(5));
    try std.testing.expect(!halvesSupported(7));
    try std.testing.expect(!halvesSupported(9));
    const blank = x3.ExpertDescriptor{
        .trellis = 0,
        .suh = 0,
        .svh = 0,
        .bias = 0,
        .tile_k_stride = 0,
        .tile_n_stride = 0,
        .halves = 5,
        .codebook = 2,
        .suh_signs = 0,
        .svh_signs = 0,
        .has_bias = 0,
    };
    var desc = [2]x3.ExpertDescriptor{ blank, blank };
    try std.testing.expect(descriptorsHalvesSupported(desc[0..1]));
    desc[1].halves = 7;
    try std.testing.expect(!descriptorsHalvesSupported(&desc));
    desc[1].halves = 9;
    try std.testing.expect(!descriptorsHalvesSupported(&desc));
    try std.testing.expectEqual(@as(usize, 525412), @offsetOf(Plan, "bucket_tiles"));
    try std.testing.expectEqual(ind_off + 11 * 16, bucketIndOffset(1, 5));
    try std.testing.expectEqual(ind_off + 18 * 16, rotIndOffset(0));
    try std.testing.expectEqual(buckets_off + 11 * bucket_bytes, bucketOffset(1, 5));
}

test "the greedy 64/32/16 plan fits the tile and x_rot capacities" {
    // 512 experts with a 33-row remainder: 1,024 remainder tiles plus 7,680/64 = 120 full tiles.
    try std.testing.expect(@as(u32, 1144) <= max_tiles);
    try std.testing.expect(@as(usize, 32256) <= @as(usize, max_tiles) * 32);
}

test "the MoE tensor path takes the served shapes and refuses what the plan cannot hold" {
    const base = Call{ .scratch = .{ .act_bytes = 0, .eout_bytes = 0 }, .rows = 16, .experts = 384, .picks = 6, .hidden = 5120, .width = 2304, .limit = 10.0 };
    try std.testing.expect(supports(base));
    var c = base;
    c.rows = 15;
    try std.testing.expect(!supports(c));
    c = base;
    c.experts = 513;
    try std.testing.expect(!supports(c));
    c = base;
    c.picks = 9;
    try std.testing.expect(!supports(c));
    c = base;
    c.width = 100;
    try std.testing.expect(!supports(c));
    try std.testing.expect(x_rot_bytes == 1264 * 32 * 5120 * 2);
    try std.testing.expectEqual(@as(u32, 64), chooseTileM(24576, 384));
    try std.testing.expectEqual(@as(u32, 32), chooseTileM(12288, 384));
    try std.testing.expectEqual(@as(u32, 16), chooseTileM(3072, 384));
}
