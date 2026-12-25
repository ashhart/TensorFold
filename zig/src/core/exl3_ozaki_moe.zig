//! M5 Ozaki-II pure-integer B2 radix-2048 routed MoE with zero-sync GPU int96 fixup and exact small-row fallback.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const x3 = @import("exl3_projection.zig");
pub const small = @import("exl3_ozaki_moe_small.zig");

pub const max_rows: u32 = 4096;
pub const max_slots: u32 = 24576;
pub const max_experts: u32 = 384;
pub const tile_m: u32 = 64;
pub const max_tiles: u32 = 1536;
pub const rot_rows_cap: u32 = 30720;
pub const max_k: u32 = 5120;
pub const max_width: u32 = 5120;
pub const max_expert_width: u32 = 2304;
const rot_rows: usize = rot_rows_cap;
const ex_bytes: usize = rot_rows * 4;
pub const plan_bytes: usize = 160 * 1024;
const a_b2_bytes: usize = 3 * rot_rows * @as(usize, max_k) * 2;
const row_sum_bytes: usize = rot_rows * @sizeOf(i64);
const sums_bytes: usize = @max(2 * @as(usize, max_expert_width), @as(usize, max_width)) * @as(usize, max_slots) * 4;

/// Cumulative Ozaki MoE dispatch counters for TF_DSV41_PROMPT_PROF.
pub const Stats = struct { hits: u64 = 0, small_hits: u64 = 0, fallbacks: u64 = 0 };
var stats_state: Stats = .{};
pub fn stats() Stats {
    return stats_state;
}
pub fn noteHit() void {
    stats_state.hits +%= 1;
}
pub fn noteSmallHit() void {
    stats_state.small_hits +%= 1;
}
pub fn noteFallback() void {
    stats_state.fallbacks +%= 1;
}

pub const Tile = extern struct { expert_id: u32, slot_start: u32, tile_rows: u32, x_rot_tile_idx: u32 };
pub const Plan = extern struct {
    offsets: [max_experts + 1]u32,
    order: [max_slots]u32,
    flat: [max_tiles]Tile,
    tile_of_block: [rot_rows_cap / 16]u32,
    counts: [3]u32,
    total_tiles: u32,
    total_rows: u32,
    ind_rot: [4]u32,
};
const Dispatch = extern struct {
    ind_fast: [3][4]u32,
    ind_high: [3][4]u32,
    fast_list: [3 * max_tiles]u32,
    high_list: [3 * max_tiles]u32,
};
const PlanArgs = extern struct { slots: u32, experts: u32, tile_m: u32 };
const RotArgs = extern struct { k: u32, x_stride: u32, picks: u32, per_slot_x: u32, tile_m: u32, rot_rows: u32, save_xr: u32, pad: u32 = 0 };
const GemmArgs = extern struct { k: u32, n: u32, xrot_rows: u32, tile_m: u32, pairs: u32, row_offset: u32, bx: i32, bw: i32 };
const EncArgs = extern struct { rows: u32, k: u32, n: u32, tiles: u32, bx: i32, bw: i32, limit6: f32, limit7: f32, epoch: u32, pad: u32 = 0 };
const TileNeedArgs = extern struct { n64: u32, k: u32, xrot_rows: u32 };
const FuseArgs = extern struct { pairs: u32, n: u32, experts: u32, limit: f32 };
const RotCombineArgs = extern struct { n: u32, pairs: u32, topk: u32, experts: u32, per_group: u32 };
const FixArgs = extern struct { k: u32, n: u32, x_stride: u32, picks: u32, per_slot_x: u32, row_offset: u32, use_xr_save: u32, tile_stride: u32, epoch: u32, pad: u32 = 0 };

comptime {
    if (@sizeOf(Tile) != 16 or @sizeOf(PlanArgs) != 12 or @sizeOf(RotArgs) != 32 or @sizeOf(GemmArgs) != 32 or
        @sizeOf(EncArgs) != 40 or @sizeOf(TileNeedArgs) != 12 or @sizeOf(FuseArgs) != 16 or
        @sizeOf(RotCombineArgs) != 20 or @sizeOf(FixArgs) != 40 or @sizeOf(Plan) > plan_bytes)
        @compileError("ozaki moe host ABI");
}

/// All descriptors are mul1 h5/h6 aligned2; descriptors are immutable and passed directly per layer.
pub fn descriptorsOk(desc: x3.View, count: u32) bool {
    const w = small.descriptorsWidth(desc, count);
    if (w == .h5 or w == .h6) return true;
    if (w != .mixed) return false;
    const list: [*]const x3.ExpertDescriptor = @ptrCast(@alignCast(desc.buffer.contents() + desc.offset));
    for (list[0..count]) |d| if (d.halves != 5 and d.halves != 6) return false;
    return true;
}

/// The routed call the B2 radix-2048 path carries: at most 4096 rows, 24,576 slots and 1536 tiles.
pub fn supports(rows: u32, picks: u32, experts: u32, hidden: u32, width: u32, gate: x3.View, up: x3.View, down: x3.View) bool {
    if (rows == 0 or rows > max_rows or picks == 0 or picks > 8) return false;
    if (experts == 0 or experts > max_experts) return false;
    if (hidden == 0 or hidden > max_k or width == 0 or width > max_expert_width or hidden % 128 != 0 or width % 128 != 0) return false;
    const slots = @as(usize, rows) * picks;
    if (slots + 15 * @as(usize, experts) > rot_rows_cap) return false;
    if (3 * @as(usize, experts) + slots / 64 > max_tiles) return false;
    return descriptorsOk(gate, experts) and descriptorsOk(up, experts) and descriptorsOk(down, experts);
}

const State = struct {
    plan_buf: ?mtl.Buffer = null,
    dispatch_buf: ?mtl.Buffer = null,
    ex_buf: ?mtl.Buffer = null,
    need_buf: ?mtl.Buffer = null,
    tile_need_buf: ?mtl.Buffer = null,
    sums_buf: ?mtl.Buffer = null,
    a_b2_buf: ?mtl.Buffer = null,
    row_sum_buf: ?mtl.Buffer = null,
    lossy: ?mtl.Buffer = null,
    epoch: u32 = 0,
    last_epoch: u32 = 0,
};

pub const Pipelines = struct {
    lib: mtl.Library,
    device: mtl.Device,
    plan: mtl.Pipeline,
    rot_enc: mtl.Pipeline,
    act_rot_enc: mtl.Pipeline,
    rot_combine: mtl.Pipeline,
    tile_need: mtl.Pipeline,
    fixup_b2: mtl.Pipeline,
    gemm_b2: [2][2]mtl.Pipeline,
    gemm_b2_high: [2][2]mtl.Pipeline,
    small_pipes: small.Pipelines,
    b2_s: mtl.Buffer,
    b2_e: mtl.Buffer,
    mul1_w_int: mtl.Buffer,
    state: *State,

    pub fn load(device: mtl.Device) !Pipelines {
        const moe_src = sources.core_exl3_rows ++ sources.core_exl3_tensorops_dense ++
            sources.ozaki_int8 ++ sources.ozaki_moe ++ sources.ozaki_moe_b2;
        return loadSources(device, moe_src, sources.ozaki_int8 ++ sources.ozaki_moe_small);
    }

    pub fn loadSource(device: mtl.Device, src: []const u8) !Pipelines {
        return loadSources(device, src, sources.ozaki_int8 ++ sources.ozaki_moe_small);
    }

    pub fn loadSources(device: mtl.Device, moe_src: []const u8, small_src: []const u8) !Pipelines {
        if (!device.tensorUnits()) return error.TensorUnitsRequired;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const lib = try mtl.Library.fromSource(device, moe_src, mtl.CompileOptions.mlx());
        errdefer lib.deinit();
        var p: Pipelines = undefined;
        p.device = device;
        const Spec = struct { dst: *mtl.Pipeline, name: []const u8 };
        const specs = [_]Spec{
            .{ .dst = &p.plan, .name = "tf_ozaki_moe_plan" },
            .{ .dst = &p.rot_enc, .name = "tf_ozaki_moe_rot_enc_x_5120" },
            .{ .dst = &p.act_rot_enc, .name = "tf_ozaki_moe_act_rot_enc_2304" },
            .{ .dst = &p.rot_combine, .name = "tf_ozaki_moe_rot_combine" },
            .{ .dst = &p.tile_need, .name = "tf_ozaki_moe_tile_need" },
            .{ .dst = &p.fixup_b2, .name = "tf_ozaki_moe_fixup_b2" },
            .{ .dst = &p.gemm_b2[0][0], .name = "tf_ozaki_moe_gemm_h5_bm32_b2" },
            .{ .dst = &p.gemm_b2[0][1], .name = "tf_ozaki_moe_gemm_h5_bm16_b2" },
            .{ .dst = &p.gemm_b2[1][0], .name = "tf_ozaki_moe_gemm_h6_bm32_b2" },
            .{ .dst = &p.gemm_b2[1][1], .name = "tf_ozaki_moe_gemm_h6_bm16_b2" },
            .{ .dst = &p.gemm_b2_high[0][0], .name = "tf_ozaki_moe_gemm_h5_bm32_b2_high" },
            .{ .dst = &p.gemm_b2_high[0][1], .name = "tf_ozaki_moe_gemm_h5_bm16_b2_high" },
            .{ .dst = &p.gemm_b2_high[1][0], .name = "tf_ozaki_moe_gemm_h6_bm32_b2_high" },
            .{ .dst = &p.gemm_b2_high[1][1], .name = "tf_ozaki_moe_gemm_h6_bm16_b2_high" },
        };
        var loaded: usize = 0;
        errdefer for (specs[0..loaded]) |s| s.dst.deinit();
        for (specs) |s| {
            s.dst.* = try mtl.Pipeline.init(device, lib, s.name, false);
            loaded += 1;
            if (s.dst.simdWidth() != 32 or s.dst.maxThreads() < 32) return error.UnsupportedExl3Simd;
        }
        var sp = try small.Pipelines.loadSource(device, small_src);
        errdefer sp.deinit();
        p.small_pipes = sp;
        var b2s: [1024]f16 = @splat(0.0);
        var b2e: [1024]f16 = @splat(0.0);
        var w_int: [1024]i32 = undefined;
        x3.format.buildMul1WeightInt(&w_int);
        for (0..1021) |sum| {
            const sv: i32 = @as(i32, @intCast(sum)) - 510;
            const err = w_int[sum] - (887 * sv - 238);
            b2s[sum] = @floatFromInt(sv);
            b2e[sum] = @floatFromInt(err);
        }
        p.b2_s = try device.buffer(1024 * 2, mtl.ResourceOptions.shared);
        errdefer p.b2_s.deinit();
        @memcpy(p.b2_s.contents()[0 .. 1024 * 2], std.mem.sliceAsBytes(b2s[0..]));
        p.b2_e = try device.buffer(1024 * 2, mtl.ResourceOptions.shared);
        errdefer p.b2_e.deinit();
        @memcpy(p.b2_e.contents()[0 .. 1024 * 2], std.mem.sliceAsBytes(b2e[0..]));
        p.mul1_w_int = try device.buffer(1024 * 4, mtl.ResourceOptions.shared);
        errdefer p.mul1_w_int.deinit();
        @memcpy(p.mul1_w_int.contents()[0 .. 1024 * 4], std.mem.sliceAsBytes(w_int[0..]));
        p.state = try std.heap.page_allocator.create(State);
        p.state.* = .{};
        errdefer std.heap.page_allocator.destroy(p.state);
        p.state.lossy = try device.buffer(8, mtl.ResourceOptions.shared);
        @memset(p.state.lossy.?.contents()[0..8], 0);
        p.lib = lib;
        return p;
    }

    pub fn nextEpoch(p: *const Pipelines) u32 {
        const next = if (p.state.epoch >= std.math.maxInt(u32) - 1) 1 else p.state.epoch + 1;
        p.state.epoch = next;
        p.state.last_epoch = next;
        return next;
    }

    /// Cumulative B2 MoE rows fixed on GPU by exact int96/non-finite fixup (diagnostic only; zero sync).
    pub fn lossyRows(p: *const Pipelines) u32 {
        const b = p.state.lossy orelse return 0;
        return std.mem.readInt(u32, b.contents()[4..8], .little);
    }

    pub fn deinit(p: *Pipelines) void {
        if (p.state.lossy) |b| b.deinit();
        if (p.state.row_sum_buf) |b| b.deinit();
        if (p.state.a_b2_buf) |b| b.deinit();
        if (p.state.sums_buf) |b| b.deinit();
        if (p.state.tile_need_buf) |b| b.deinit();
        if (p.state.need_buf) |b| b.deinit();
        if (p.state.ex_buf) |b| b.deinit();
        if (p.state.dispatch_buf) |b| b.deinit();
        if (p.state.plan_buf) |b| b.deinit();
        std.heap.page_allocator.destroy(p.state);
        p.mul1_w_int.deinit();
        p.b2_e.deinit();
        p.b2_s.deinit();
        p.small_pipes.deinit();
        for (0..2) |h| for (0..2) |b| p.gemm_b2_high[h][b].deinit();
        for (0..2) |h| for (0..2) |b| p.gemm_b2[h][b].deinit();
        for ([_]*mtl.Pipeline{ &p.fixup_b2, &p.tile_need, &p.rot_combine, &p.act_rot_enc, &p.rot_enc, &p.plan }) |q| q.deinit();
        p.lib.deinit();
        p.* = undefined;
    }
};

pub fn sumsView(p: *const Pipelines) x3.View {
    return .{ .buffer = p.state.sums_buf.?, .offset = 0 };
}

pub fn planTotal(p: *const Pipelines) u32 {
    return std.mem.readInt(u32, p.state.plan_buf.?.contents()[@offsetOf(Plan, "total_tiles")..][0..4], .little);
}

pub fn planTotalRows(p: *const Pipelines) u32 {
    return std.mem.readInt(u32, p.state.plan_buf.?.contents()[@offsetOf(Plan, "total_rows")..][0..4], .little);
}

pub fn exView(p: *const Pipelines) x3.View {
    return .{ .buffer = p.state.ex_buf.?, .offset = 0 };
}

pub fn tileNeedView(p: *const Pipelines) x3.View {
    return .{ .buffer = p.state.tile_need_buf.?, .offset = 0 };
}

pub fn needView(p: *const Pipelines) x3.View {
    return .{ .buffer = p.state.need_buf.?, .offset = 0 };
}

/// Test hook: number of lazy scratch buffers to grant before simulating a Metal refusal.
pub var scratch_allocs_before_failure: usize = std.math.maxInt(usize);

fn takeScratchBudget() bool {
    if (scratch_allocs_before_failure == 0) return false;
    scratch_allocs_before_failure -|= 1;
    return true;
}

fn certLimits(k: u32) struct { l6: f32, l7: f32 } {
    const wb = @sqrt(@as(f64, @floatFromInt(k))) * 452608.0;
    const t6 = (246767740327680.0 / 2.0 - 1.0) / wb;
    const t7 = (58977489938315520.0 / 2.0 - 1.0) / wb;
    return .{ .l6 = @floatCast(t6 * t6 / 1.01), .l7 = @floatCast(t7 * t7 / 1.01) };
}

fn allocScratch(p: *const Pipelines) !void {
    if (!takeScratchBudget()) return error.NoBuffer;
    const plan = try p.device.buffer(plan_bytes, mtl.ResourceOptions.shared);
    errdefer plan.deinit();
    if (!takeScratchBudget()) return error.NoBuffer;
    const disp = try p.device.buffer(@sizeOf(Dispatch), mtl.ResourceOptions.shared);
    errdefer disp.deinit();
    if (!takeScratchBudget()) return error.NoBuffer;
    const ex = try p.device.buffer(ex_bytes, mtl.ResourceOptions.shared);
    errdefer ex.deinit();
    if (!takeScratchBudget()) return error.NoBuffer;
    const need = try p.device.buffer(rot_rows, mtl.ResourceOptions.shared);
    errdefer need.deinit();
    if (!takeScratchBudget()) return error.NoBuffer;
    const tile_need = try p.device.buffer(max_tiles, mtl.ResourceOptions.shared);
    errdefer tile_need.deinit();
    if (!takeScratchBudget()) return error.NoBuffer;
    const sums = try p.device.buffer(sums_bytes, mtl.ResourceOptions.shared);
    errdefer sums.deinit();
    if (!takeScratchBudget()) return error.NoBuffer;
    const a_b2 = try p.device.buffer(a_b2_bytes, mtl.ResourceOptions.shared);
    errdefer a_b2.deinit();
    if (!takeScratchBudget()) return error.NoBuffer;
    const row_sum = try p.device.buffer(row_sum_bytes, mtl.ResourceOptions.shared);
    errdefer row_sum.deinit();
    p.state.plan_buf = plan;
    p.state.dispatch_buf = disp;
    p.state.ex_buf = ex;
    p.state.need_buf = need;
    p.state.tile_need_buf = tile_need;
    p.state.sums_buf = sums;
    p.state.a_b2_buf = a_b2;
    p.state.row_sum_buf = row_sum;
}

pub fn ensureScratch(p: *const Pipelines) !bool {
    if (p.state.plan_buf != null) return true;
    allocScratch(p) catch |err| switch (err) {
        error.NoBuffer => return false,
        else => return err,
    };
    return true;
}

pub fn encodePlan(p: *const Pipelines, e: mtl.ComputeEncoder, picks: x3.View, rows: u32, picks_n: u32, experts: u32) !bool {
    const slots: u32 = rows * picks_n;
    if (slots > max_slots or experts == 0 or experts > max_experts) return error.InvalidMoeRows;
    if (picks.offset % 4 != 0 or @as(usize, slots) * 4 > picks.buffer.length() -| picks.offset) return error.InvalidMoeRows;
    if (!try ensureScratch(p)) return false;
    e.setPipeline(p.plan);
    e.setBuffer(picks.buffer, picks.offset, 0);
    e.setBuffer(p.state.plan_buf.?, 0, 1);
    e.setValue(PlanArgs{ .slots = slots, .experts = experts, .tile_m = tile_m }, 2);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(512, 1, 1));
    e.barrier();
    return true;
}

pub fn encodeRotEnc(p: *const Pipelines, e: mtl.ComputeEncoder, x: x3.View, desc: x3.View, per_slot_x: u32, picks_n: u32, k: u32, x_stride: u32) !bool {
    if (k == 0 or k > max_k or k % 128 != 0 or x_stride < k or picks_n == 0) return error.InvalidMoeShape;
    try x3.check(x, @as(usize, k) * 2, 2);
    try x3.check(desc, @sizeOf(x3.ExpertDescriptor), @alignOf(x3.ExpertDescriptor));
    if (!try ensureScratch(p)) return false;
    const lim = certLimits(k);
    const ep = p.nextEpoch();
    e.setPipeline(p.rot_enc);
    e.setBuffer(x.buffer, x.offset, 0);
    e.setBuffer(desc.buffer, desc.offset, 1);
    e.setBuffer(p.state.plan_buf.?, 0, 2);
    e.setBuffer(p.state.ex_buf.?, 0, 3);
    e.setBuffer(p.state.need_buf.?, 0, 4);
    e.setBuffer(p.state.a_b2_buf.?, 0, 5);
    e.setBuffer(p.state.row_sum_buf.?, 0, 6);
    e.setValue(RotArgs{ .k = k, .x_stride = x_stride, .picks = picks_n, .per_slot_x = per_slot_x, .tile_m = tile_m, .rot_rows = @intCast(rot_rows), .save_xr = 0 }, 7);
    e.setValue(EncArgs{ .rows = @intCast(rot_rows), .k = k, .n = 0, .tiles = 8, .bx = 30, .bw = 19, .limit6 = lim.l6, .limit7 = lim.l7, .epoch = ep }, 8);
    e.setBuffer(p.state.lossy.?, 0, 9);
    e.dispatchIndirect(p.state.plan_buf.?, @offsetOf(Plan, "ind_rot"), mtl.Size.of(128, 1, 1));
    e.barrier();
    return true;
}

pub fn encodeActRotEnc(p: *const Pipelines, e: mtl.ComputeEncoder, gate: x3.View, up: x3.View, down: x3.View, ids: x3.View, wts: x3.View, pairs: u32, width: u32, experts: u32, limit: f32) !bool {
    if (width == 0 or width > max_expert_width or width % 128 != 0 or pairs == 0 or pairs > max_slots) return error.InvalidMoeShape;
    if (experts == 0 or experts > max_experts) return error.InvalidMoeShape;
    const db = @as(usize, experts) * @sizeOf(x3.ExpertDescriptor);
    try x3.check(gate, db, @alignOf(x3.ExpertDescriptor));
    try x3.check(up, db, @alignOf(x3.ExpertDescriptor));
    try x3.check(down, db, @alignOf(x3.ExpertDescriptor));
    try x3.check(ids, @as(usize, pairs) * 4, 4);
    try x3.check(wts, @as(usize, pairs) * 4, 4);
    if (!try ensureScratch(p)) return false;
    const lim = certLimits(width);
    const ep = p.nextEpoch();
    e.setPipeline(p.act_rot_enc);
    e.setBuffer(p.state.sums_buf.?, 0, 0);
    e.setBuffer(gate.buffer, gate.offset, 1);
    e.setBuffer(up.buffer, up.offset, 2);
    e.setBuffer(ids.buffer, ids.offset, 3);
    e.setBuffer(wts.buffer, wts.offset, 4);
    e.setBuffer(p.state.plan_buf.?, 0, 5);
    e.setBuffer(down.buffer, down.offset, 6);
    e.setBuffer(p.state.ex_buf.?, 0, 7);
    e.setBuffer(p.state.need_buf.?, 0, 8);
    e.setBuffer(p.state.a_b2_buf.?, 0, 9);
    e.setBuffer(p.state.row_sum_buf.?, 0, 10);
    e.setValue(RotArgs{ .k = width, .x_stride = width, .picks = 1, .per_slot_x = 1, .tile_m = tile_m, .rot_rows = @intCast(rot_rows), .save_xr = 1 }, 11);
    e.setValue(EncArgs{ .rows = @intCast(rot_rows), .k = width, .n = 0, .tiles = 8, .bx = 30, .bw = 19, .limit6 = lim.l6, .limit7 = lim.l7, .epoch = ep }, 12);
    e.setValue(FuseArgs{ .pairs = pairs, .n = width, .experts = experts, .limit = limit }, 13);
    e.setBuffer(p.state.lossy.?, 0, 14);
    e.dispatchIndirect(p.state.plan_buf.?, @offsetOf(Plan, "ind_rot"), mtl.Size.of(128, 1, 1));
    e.barrier();
    return true;
}

pub fn encodeRotCombine(p: *const Pipelines, e: mtl.ComputeEncoder, down: x3.View, ids: x3.View, wts: x3.View, where: x3.View, y: x3.View, rows: u32, hidden: u32, topk: u32, experts: u32) !bool {
    if (rows == 0 or rows > max_rows or hidden == 0 or hidden > max_width or hidden % 128 != 0 or topk == 0 or topk > 8) return error.InvalidMoeShape;
    if (experts == 0 or experts > max_experts) return error.InvalidMoeShape;
    const pairs: u32 = rows * topk;
    try x3.check(down, @as(usize, experts) * @sizeOf(x3.ExpertDescriptor), @alignOf(x3.ExpertDescriptor));
    try x3.check(ids, @as(usize, pairs) * 4, 4);
    try x3.check(wts, @as(usize, pairs) * 4, 4);
    try x3.check(where, @as(usize, pairs) * 4, 4);
    try x3.check(y, @as(usize, rows) * hidden * 4, 4);
    if (!try ensureScratch(p)) return false;
    const per_group: u32 = @max((experts + 7) / 8, 1);
    e.setPipeline(p.rot_combine);
    e.setBuffer(p.state.sums_buf.?, 0, 0);
    e.setBuffer(down.buffer, down.offset, 1);
    e.setBuffer(ids.buffer, ids.offset, 2);
    e.setBuffer(wts.buffer, wts.offset, 3);
    e.setBuffer(where.buffer, where.offset, 4);
    e.setBuffer(y.buffer, y.offset, 5);
    e.setValue(RotCombineArgs{ .n = hidden, .pairs = pairs, .topk = topk, .experts = experts, .per_group = per_group }, 6);
    e.dispatchGroups(mtl.Size.of(hidden / 128, rows, 1), mtl.Size.of(32, 1, 1));
    e.barrier();
    return true;
}

/// B2 radix-2048 indirect GEMMs + zero-sync per-row GPU int96/non-finite fixup.
pub fn encodeGemms(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    x_opt: ?x3.View,
    desc: x3.View,
    experts: u32,
    pairs: u32,
    k: u32,
    n: u32,
    picks_n: u32,
    per_slot_x: u32,
    row_offset: u32,
    total_rows: u32,
) !bool {
    if (k == 0 or k > max_k or k % 128 != 0 or n == 0 or n > max_width or n % 128 != 0) return error.InvalidMoeShape;
    if (experts == 0 or experts > max_experts or pairs == 0 or row_offset + pairs > total_rows) return error.InvalidMoeShape;
    if (@as(usize, total_rows) * n * 4 > sums_bytes) return error.InvalidMoeShape;
    try x3.check(desc, @as(usize, experts) * @sizeOf(x3.ExpertDescriptor), @alignOf(x3.ExpertDescriptor));
    if (x_opt) |xv| try x3.check(xv, @as(usize, k) * 2, 2);
    if (!descriptorsOk(desc, experts)) return error.InvalidMoeShape;
    if (!try ensureScratch(p)) return false;
    const list: [*]const x3.ExpertDescriptor = @ptrCast(@alignCast(desc.buffer.contents() + desc.offset));
    var has5 = false;
    var has6 = false;
    for (list[0..experts]) |d| {
        if (d.halves == 5) has5 = true;
        if (d.halves == 6) has6 = true;
    }
    if (!has5 and !has6) return error.InvalidMoeShape;
    const args = GemmArgs{ .k = k, .n = n, .xrot_rows = @intCast(rot_rows), .tile_m = tile_m, .pairs = pairs, .row_offset = row_offset, .bx = 30, .bw = 19 };
    e.setPipeline(p.tile_need);
    e.setBuffer(p.state.plan_buf.?, 0, 0);
    e.setBuffer(p.state.need_buf.?, 0, 1);
    e.setBuffer(p.state.tile_need_buf.?, 0, 2);
    e.setBuffer(p.state.dispatch_buf.?, 0, 3);
    e.setBuffer(p.state.a_b2_buf.?, 0, 4);
    e.setValue(TileNeedArgs{ .n64 = n / 64, .k = k, .xrot_rows = @intCast(rot_rows) }, 5);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
    e.barrier();
    const hi_width = [_]u32{ 5, 6 };
    for (0..2) |h| {
        if ((hi_width[h] == 5 and !has5) or (hi_width[h] == 6 and !has6)) continue;
        for (0..2) |b| {
            inline for ([_]struct { pipe: mtl.Pipeline, ind_slot: usize }{
                .{ .pipe = p.gemm_b2[h][b], .ind_slot = b + 1 },
                .{ .pipe = p.gemm_b2_high[h][b], .ind_slot = 4 + b },
            }) |pass| {
                e.setPipeline(pass.pipe);
                e.setBuffer(desc.buffer, desc.offset, 0);
                e.setBuffer(p.state.plan_buf.?, 0, 1);
                e.setBuffer(p.state.a_b2_buf.?, 0, 2);
                e.setBuffer(p.state.ex_buf.?, 0, 3);
                e.setBuffer(p.state.sums_buf.?, 0, 4);
                e.setValue(args, 5);
                e.setBuffer(p.b2_s, 0, 6);
                e.setBuffer(p.b2_e, 0, 7);
                e.setBuffer(p.state.tile_need_buf.?, 0, 8);
                e.setBuffer(p.state.row_sum_buf.?, 0, 9);
                e.setBuffer(p.state.dispatch_buf.?, 0, 10);
                e.dispatchIndirect(p.state.dispatch_buf.?, pass.ind_slot * 16, mtl.Size.of(128, 1, 1));
            }
        }
    }
    e.barrier();
    const use_xr_save: u32 = @intFromBool(x_opt == null);
    const xv = x_opt orelse x3.View{ .buffer = p.state.a_b2_buf.?, .offset = 0 };
    const fgy: u32 = 8;
    e.setPipeline(p.fixup_b2);
    e.setBuffer(xv.buffer, xv.offset, 0);
    e.setBuffer(desc.buffer, desc.offset, 1);
    e.setBuffer(p.state.plan_buf.?, 0, 2);
    e.setBuffer(p.state.ex_buf.?, 0, 3);
    e.setBuffer(p.state.a_b2_buf.?, 0, 4);
    e.setBuffer(p.state.sums_buf.?, 0, 5);
    e.setBuffer(p.state.lossy.?, 0, 6);
    e.setBuffer(p.mul1_w_int, 0, 7);
    e.setValue(FixArgs{
        .k = k,
        .n = n,
        .x_stride = k,
        .picks = picks_n,
        .per_slot_x = per_slot_x,
        .row_offset = row_offset,
        .use_xr_save = use_xr_save,
        .tile_stride = fgy,
        .epoch = p.state.last_epoch,
    }, 8);
    e.setValue(args, 9);
    e.dispatchGroups(mtl.Size.of(n / 128, fgy, 1), mtl.Size.of(128, 1, 1));
    e.barrier();
    return true;
}

test "ozaki moe: the plan fits its 1536-tile scratch for 4K rows of six picks" {
    try std.testing.expect(@sizeOf(Plan) <= plan_bytes);
    try std.testing.expectEqual(@as(usize, 16 * 1536), @sizeOf(Tile) * 1536);
    try std.testing.expect(3 * @as(usize, 384) + (@as(usize, 4096) * 6) / 64 <= max_tiles);
    try std.testing.expect(@as(usize, 4096) * 6 + 15 * @as(usize, 384) <= rot_rows_cap);
    try std.testing.expect(@sizeOf(GemmArgs) == 32);
}
