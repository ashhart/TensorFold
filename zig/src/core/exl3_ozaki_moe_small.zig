//! Pure Metal 3.2 exact int64/int96 small-row & decode routed MoE (h5/h6 mul1) with inline zero-sync fixup.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const x3 = @import("exl3_projection.zig");

pub const View = x3.View;
pub const max_slots_per_batch: u32 = 128;
pub const plan_bytes: usize = 6224;

pub const HcPost = struct {
    res: View,
    post: View,
    comb: View,
    out: View,
};

pub const WidthKind = enum { h6, h5, mixed, unsupported };

const SmallArgs = extern struct {
    k: u32,
    n: u32,
    rows: u32,
    topk: u32,
    experts: u32,
    fused_gu: u32,
    direct: u32,
    pad: u32 = 0,
    x_stride: u64,
};

const SwigluArgs = extern struct {
    k_in: u32,
    n_mid: u32,
    slots: u32,
    experts: u32,
    limit: f32,
    pad: u32 = 0,
};

const CombineArgs = extern struct {
    k_mid: u32,
    n_out: u32,
    rows: u32,
    topk: u32,
    experts: u32,
    per_group: u32,
    write_bf16: u32,
    has_shared: u32,
    y_stride: u64,
    shared_stride: u64,
};

comptime {
    if (@sizeOf(SmallArgs) != 40 or @sizeOf(SwigluArgs) != 24 or @sizeOf(CombineArgs) != 48)
        @compileError("ozaki moe small host ABI");
}

pub fn align16(v: usize) usize {
    return (v + 15) & ~@as(usize, 15);
}

pub fn descriptorsWidth(desc: View, count: u32) WidthKind {
    if (count == 0 or count > 1024) return .unsupported;
    const bytes = @as(usize, count) * @sizeOf(x3.ExpertDescriptor);
    const len = desc.buffer.length();
    if (desc.offset % @alignOf(x3.ExpertDescriptor) != 0 or desc.offset > len or bytes > len - desc.offset) return .unsupported;
    const list: [*]const x3.ExpertDescriptor = @ptrCast(@alignCast(desc.buffer.contents() + desc.offset));
    var has5 = false;
    var has6 = false;
    for (list[0..count]) |d| {
        if (d.halves == 5) has5 = true else if (d.halves == 6) has6 = true else return .unsupported;
        if (d.codebook != 2 or d.suh_signs > 1 or d.svh_signs > 1) return .unsupported;
        if (d.tile_k_stride % 2 != 0 or d.tile_n_stride % 2 != 0) return .unsupported;
        if ((d.trellis & 1) != 0 or (d.suh & 1) != 0 or (d.svh & 1) != 0) return .unsupported;
        if (d.has_bias != 0 and (d.bias & 1) != 0) return .unsupported;
    }
    if (has5 and has6) return .mixed;
    return if (has6) .h6 else .h5;
}

pub fn eligible(gate: View, up: View, down: View, experts: u32, hidden: u32, expert_width: u32, topk: u32) bool {
    if (experts == 0 or topk == 0 or topk > 8) return false;
    if (hidden == 0 or hidden > 5120 or hidden % 128 != 0) return false;
    if (expert_width == 0 or expert_width > 5120 or expert_width % 128 != 0) return false;
    const wg = descriptorsWidth(gate, experts);
    const wu = descriptorsWidth(up, experts);
    const wd = descriptorsWidth(down, experts);
    return wg != .unsupported and wu != .unsupported and wd != .unsupported;
}

fn combineWidth(a: WidthKind, b: WidthKind) WidthKind {
    if (a == .unsupported or b == .unsupported) return .unsupported;
    if (a == b) return a;
    return .mixed;
}

pub const ScratchLayout = struct {
    gu_slot_off: usize,
    gu_ex_off: usize,
    gu_sums_off: usize,
    dn_slot_off: usize,
    dn_ex_off: usize,
    dn_sums_off: usize,
    gu_plan_off: usize,
    dn_plan_off: usize,
    total: usize,
};

pub fn scratchLayout(rows: u32, hidden: u32, expert_width: u32, topk: u32) ScratchLayout {
    const slots: usize = @as(usize, rows) * topk;
    const gu_slots: usize = 2 * slots;
    const gu_slot_off: usize = 0;
    const gu_ex_off = align16(gu_slot_off + gu_slots * hidden * 4);
    const gu_sums_off = align16(gu_ex_off + gu_slots * 4);
    const dn_slot_off = align16(gu_sums_off + gu_slots * expert_width * 4);
    const dn_ex_off = align16(dn_slot_off + slots * expert_width * 4);
    const dn_sums_off = align16(dn_ex_off + slots * 4);
    const gu_plan_off = align16(dn_sums_off + slots * hidden * 4);
    const dn_plan_off = align16(gu_plan_off + plan_bytes);
    const total = align16(dn_plan_off + plan_bytes);
    return .{
        .gu_slot_off = gu_slot_off,
        .gu_ex_off = gu_ex_off,
        .gu_sums_off = gu_sums_off,
        .dn_slot_off = dn_slot_off,
        .dn_ex_off = dn_ex_off,
        .dn_sums_off = dn_sums_off,
        .gu_plan_off = gu_plan_off,
        .dn_plan_off = dn_plan_off,
        .total = total,
    };
}

pub const Pipelines = struct {
    lib: mtl.Library,
    plan: mtl.Pipeline,
    rot_enc: mtl.Pipeline,
    r1_h6: mtl.Pipeline,
    r1_h5: mtl.Pipeline,
    multi_h6: mtl.Pipeline,
    multi_h5: mtl.Pipeline,
    swiglu_enc: mtl.Pipeline,
    combine: mtl.Pipeline,
    combpost: mtl.Pipeline,
    mul1_w_int: mtl.Buffer,
    mul1_f16: mtl.Buffer,
    cum_fixup: mtl.Buffer,

    pub fn load(device: mtl.Device) !Pipelines {
        return loadSource(device, sources.ozaki_int8 ++ sources.ozaki_moe_small);
    }

    pub fn loadSource(device: mtl.Device, src: []const u8) !Pipelines {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
        errdefer lib.deinit();
        var p: Pipelines = undefined;
        const Spec = struct { dst: *mtl.Pipeline, name: []const u8, need: usize };
        const specs = [_]Spec{
            .{ .dst = &p.plan, .name = "tf_oz_moe_s_plan", .need = 32 },
            .{ .dst = &p.rot_enc, .name = "tf_oz_moe_s_rot_enc", .need = 640 },
            .{ .dst = &p.r1_h6, .name = "tf_oz_moe_s_r1_h6", .need = 256 },
            .{ .dst = &p.r1_h5, .name = "tf_oz_moe_s_r1_h5", .need = 256 },
            .{ .dst = &p.multi_h6, .name = "tf_oz_moe_s_multi_h6", .need = 256 },
            .{ .dst = &p.multi_h5, .name = "tf_oz_moe_s_multi_h5", .need = 256 },
            .{ .dst = &p.swiglu_enc, .name = "tf_oz_moe_s_swiglu_enc", .need = 576 },
            .{ .dst = &p.combine, .name = "tf_oz_moe_s_combine", .need = 256 },
            .{ .dst = &p.combpost, .name = "tf_oz_moe_s_combpost", .need = 256 },
        };
        var loaded: usize = 0;
        errdefer for (specs[0..loaded]) |s| s.dst.deinit();
        for (specs) |s| {
            s.dst.* = try mtl.Pipeline.init(device, lib, s.name, false);
            loaded += 1;
            if (s.dst.simdWidth() != 32 or s.dst.maxThreads() < s.need) return error.UnsupportedExl3Simd;
        }
        var w_int: [1024]i32 = undefined;
        x3.format.buildMul1WeightInt(&w_int);
        p.mul1_w_int = try device.buffer(1024 * 4, mtl.ResourceOptions.shared);
        errdefer p.mul1_w_int.deinit();
        @memcpy(p.mul1_w_int.contents()[0 .. 1024 * 4], std.mem.sliceAsBytes(w_int[0..]));
        p.mul1_f16 = try device.buffer(65536 * 2, mtl.ResourceOptions.shared);
        errdefer p.mul1_f16.deinit();
        const f16_dst = std.mem.bytesAsSlice(f16, @as([]align(2) u8, @alignCast(p.mul1_f16.contents()[0 .. 65536 * 2])));
        for (0..65536) |st| f16_dst[st] = x3.format.mul1WeightF16(x3.format.mul1Sum(@intCast(st)));
        p.cum_fixup = try device.buffer(4, mtl.ResourceOptions.shared);
        errdefer p.cum_fixup.deinit();
        @memset(p.cum_fixup.contents()[0..4], 0);
        p.lib = lib;
        return p;
    }

    pub fn fixupSlots(p: *const Pipelines) u32 {
        return std.mem.readInt(u32, p.cum_fixup.contents()[0..4], .little);
    }

    pub fn deinit(p: *Pipelines) void {
        p.cum_fixup.deinit();
        p.mul1_f16.deinit();
        p.mul1_w_int.deinit();
        for ([_]*mtl.Pipeline{
            &p.combpost, &p.combine, &p.swiglu_enc, &p.multi_h5, &p.multi_h6,
            &p.r1_h5,    &p.r1_h6,   &p.rot_enc,    &p.plan,
        }) |q| q.deinit();
        p.lib.deinit();
        p.* = undefined;
    }
};

fn bind(e: anytype, v: View, idx: usize) void {
    e.setBuffer(v.buffer, v.offset, idx);
}

fn at(v: View, off: usize) View {
    return .{ .buffer = v.buffer, .offset = v.offset + off };
}

fn encodePass(
    p: *const Pipelines,
    e: anytype,
    slot_buf: View,
    ex_buf: View,
    picks: View,
    desc0: View,
    desc1: View,
    plan_v: View,
    sums: View,
    args: SmallArgs,
    wk: WidthKind,
    total_slots: u32,
) void {
    if (args.direct != 0) {
        e.setPipeline(if (wk == .h6) p.r1_h6 else p.r1_h5);
        bind(e, slot_buf, 0);
        bind(e, ex_buf, 1);
        bind(e, picks, 2);
        bind(e, desc0, 3);
        bind(e, desc1, 4);
        bind(e, plan_v, 5);
        bind(e, sums, 6);
        e.setValue(args, 7);
        e.dispatchGroups(.{ .width = args.n / 32, .height = total_slots }, .{ .width = 256 });
        return;
    }
    if (wk == .h6 or wk == .mixed) {
        e.setPipeline(p.r1_h6);
        bind(e, slot_buf, 0);
        bind(e, ex_buf, 1);
        bind(e, picks, 2);
        bind(e, desc0, 3);
        bind(e, desc1, 4);
        bind(e, plan_v, 5);
        bind(e, sums, 6);
        e.setValue(args, 7);
        e.dispatchIndirect(plan_v.buffer, plan_v.offset + 0, .{ .width = 256 });
        e.setPipeline(p.multi_h6);
        bind(e, slot_buf, 0);
        bind(e, ex_buf, 1);
        bind(e, desc0, 2);
        bind(e, desc1, 3);
        bind(e, plan_v, 4);
        e.setBuffer(p.mul1_f16, 0, 5);
        bind(e, sums, 6);
        e.setValue(args, 7);
        e.dispatchIndirect(plan_v.buffer, plan_v.offset + 32, .{ .width = 256 });
    }
    if (wk == .h5 or wk == .mixed) {
        e.setPipeline(p.r1_h5);
        bind(e, slot_buf, 0);
        bind(e, ex_buf, 1);
        bind(e, picks, 2);
        bind(e, desc0, 3);
        bind(e, desc1, 4);
        bind(e, plan_v, 5);
        bind(e, sums, 6);
        e.setValue(args, 7);
        e.dispatchIndirect(plan_v.buffer, plan_v.offset + 16, .{ .width = 256 });
        e.setPipeline(p.multi_h5);
        bind(e, slot_buf, 0);
        bind(e, ex_buf, 1);
        bind(e, desc0, 2);
        bind(e, desc1, 3);
        bind(e, plan_v, 4);
        e.setBuffer(p.mul1_f16, 0, 5);
        bind(e, sums, 6);
        e.setValue(args, 7);
        e.dispatchIndirect(plan_v.buffer, plan_v.offset + 48, .{ .width = 256 });
    }
}

/// Encode stage 1 of a chunk (<= 128 slots): gate/up rot_enc + optional gu/dn planners. Caller barriers after.
pub fn encodeStagePrep(
    p: *const Pipelines,
    e: anytype,
    in: View,
    picks: View,
    gate: View,
    up: View,
    down: View,
    scratch: View,
    rows: u32,
    hidden: u32,
    expert_width: u32,
    topk: u32,
    experts: u32,
    gu_wk: WidthKind,
    dn_wk: WidthKind,
) void {
    const lay = scratchLayout(rows, hidden, expert_width, topk);
    const slots = rows * topk;
    const gu_slots = 2 * slots;
    const direct_gu: u32 = @intFromBool(rows == 1 and gu_wk != .mixed);
    const direct_dn: u32 = @intFromBool(rows == 1 and dn_wk != .mixed);
    const a_gu: SmallArgs = .{
        .k = hidden,
        .n = expert_width,
        .rows = rows,
        .topk = topk,
        .experts = experts,
        .fused_gu = 1,
        .direct = direct_gu,
        .x_stride = hidden,
    };
    const a_dn: SmallArgs = .{
        .k = expert_width,
        .n = hidden,
        .rows = rows,
        .topk = topk,
        .experts = experts,
        .fused_gu = 0,
        .direct = direct_dn,
        .x_stride = expert_width,
    };
    if (direct_gu == 0) {
        e.setPipeline(p.plan);
        bind(e, picks, 0);
        bind(e, gate, 1);
        bind(e, up, 2);
        bind(e, at(scratch, lay.gu_plan_off), 3);
        e.setValue(a_gu, 4);
        e.dispatchGroups(.{ .width = 1 }, .{ .width = 32 });
    }
    if (direct_dn == 0) {
        e.setPipeline(p.plan);
        bind(e, picks, 0);
        bind(e, down, 1);
        bind(e, down, 2);
        bind(e, at(scratch, lay.dn_plan_off), 3);
        e.setValue(a_dn, 4);
        e.dispatchGroups(.{ .width = 1 }, .{ .width = 32 });
    }
    e.setPipeline(p.rot_enc);
    bind(e, in, 0);
    bind(e, picks, 1);
    bind(e, gate, 2);
    bind(e, up, 3);
    bind(e, at(scratch, lay.gu_slot_off), 4);
    bind(e, at(scratch, lay.gu_ex_off), 5);
    e.setBuffer(p.cum_fixup, 0, 6);
    e.setValue(a_gu, 7);
    e.dispatchGroups(.{ .width = gu_slots }, .{ .width = 640 });
}

pub fn encodeStageGateUp(
    p: *const Pipelines,
    e: anytype,
    picks: View,
    gate: View,
    up: View,
    scratch: View,
    rows: u32,
    hidden: u32,
    expert_width: u32,
    topk: u32,
    experts: u32,
    gu_wk: WidthKind,
) void {
    const lay = scratchLayout(rows, hidden, expert_width, topk);
    const gu_slots = 2 * rows * topk;
    const a_gu: SmallArgs = .{
        .k = hidden,
        .n = expert_width,
        .rows = rows,
        .topk = topk,
        .experts = experts,
        .fused_gu = 1,
        .direct = @intFromBool(rows == 1 and gu_wk != .mixed),
        .x_stride = hidden,
    };
    encodePass(p, e, at(scratch, lay.gu_slot_off), at(scratch, lay.gu_ex_off), picks, gate, up, at(scratch, lay.gu_plan_off), at(scratch, lay.gu_sums_off), a_gu, gu_wk, gu_slots);
}

pub fn encodeStageSwigluEnc(
    p: *const Pipelines,
    e: anytype,
    picks: View,
    wts: View,
    gate: View,
    up: View,
    down: View,
    scratch: View,
    rows: u32,
    hidden: u32,
    expert_width: u32,
    topk: u32,
    experts: u32,
    limit: f32,
) void {
    const lay = scratchLayout(rows, hidden, expert_width, topk);
    const slots = rows * topk;
    e.setPipeline(p.swiglu_enc);
    bind(e, at(scratch, lay.gu_sums_off), 0);
    bind(e, at(scratch, lay.gu_slot_off), 1);
    bind(e, at(scratch, lay.gu_ex_off), 2);
    bind(e, picks, 3);
    bind(e, wts, 4);
    bind(e, gate, 5);
    bind(e, up, 6);
    bind(e, down, 7);
    e.setBuffer(p.mul1_w_int, 0, 8);
    bind(e, at(scratch, lay.dn_slot_off), 9);
    bind(e, at(scratch, lay.dn_ex_off), 10);
    e.setBuffer(p.cum_fixup, 0, 11);
    e.setValue(SwigluArgs{ .k_in = hidden, .n_mid = expert_width, .slots = slots, .experts = experts, .limit = limit }, 12);
    e.dispatchGroups(.{ .width = slots }, .{ .width = 576 });
}

pub fn encodeStageDown(
    p: *const Pipelines,
    e: anytype,
    picks: View,
    down: View,
    scratch: View,
    rows: u32,
    hidden: u32,
    expert_width: u32,
    topk: u32,
    experts: u32,
    dn_wk: WidthKind,
) void {
    const lay = scratchLayout(rows, hidden, expert_width, topk);
    const slots = rows * topk;
    const a_dn: SmallArgs = .{
        .k = expert_width,
        .n = hidden,
        .rows = rows,
        .topk = topk,
        .experts = experts,
        .fused_gu = 0,
        .direct = @intFromBool(rows == 1 and dn_wk != .mixed),
        .x_stride = expert_width,
    };
    encodePass(p, e, at(scratch, lay.dn_slot_off), at(scratch, lay.dn_ex_off), picks, down, down, at(scratch, lay.dn_plan_off), at(scratch, lay.dn_sums_off), a_dn, dn_wk, slots);
}

pub fn encodeStageCombine(
    p: *const Pipelines,
    e: anytype,
    picks: View,
    down: View,
    shared_down: ?View,
    out: View,
    scratch: View,
    rows: u32,
    hidden: u32,
    expert_width: u32,
    topk: u32,
    experts: u32,
    write_bf16: bool,
    hc: ?HcPost,
) void {
    const lay = scratchLayout(rows, hidden, expert_width, topk);
    const per_group: u32 = @max((experts + 7) / 8, 1);
    const sh_v = shared_down orelse out;
    const ca: CombineArgs = .{
        .k_mid = expert_width,
        .n_out = hidden,
        .rows = rows,
        .topk = topk,
        .experts = experts,
        .per_group = per_group,
        .write_bf16 = @intFromBool(write_bf16 or hc != null),
        .has_shared = @intFromBool(shared_down != null),
        .y_stride = hidden,
        .shared_stride = hidden,
    };
    if (hc) |h| {
        e.setPipeline(p.combpost);
        bind(e, at(scratch, lay.dn_sums_off), 0);
        bind(e, at(scratch, lay.dn_slot_off), 1);
        bind(e, at(scratch, lay.dn_ex_off), 2);
        bind(e, sh_v, 3);
        bind(e, picks, 4);
        bind(e, down, 5);
        e.setBuffer(p.mul1_w_int, 0, 6);
        bind(e, out, 7);
        e.setValue(ca, 8);
        bind(e, h.res, 9);
        bind(e, h.post, 10);
        bind(e, h.comb, 11);
        bind(e, h.out, 12);
        e.dispatchGroups(.{ .width = hidden / 128, .height = rows }, .{ .width = 256 });
    } else {
        e.setPipeline(p.combine);
        bind(e, at(scratch, lay.dn_sums_off), 0);
        bind(e, at(scratch, lay.dn_slot_off), 1);
        bind(e, at(scratch, lay.dn_ex_off), 2);
        bind(e, sh_v, 3);
        bind(e, picks, 4);
        bind(e, down, 5);
        e.setBuffer(p.mul1_w_int, 0, 6);
        bind(e, out, 7);
        e.setValue(ca, 8);
        e.dispatchGroups(.{ .width = hidden / 128, .height = rows }, .{ .width = 256 });
    }
}

/// Full exact routed MoE for ANY rows >= 1, tiled in scratch-sized batches (<= 128 slots/batch).
pub fn encodeRouted(
    p: *const Pipelines,
    e: anytype,
    in: View,
    picks: View,
    wts: View,
    gate: View,
    up: View,
    down: View,
    shared_down: ?View,
    out: View,
    scratch: View,
    rows: u32,
    hidden: u32,
    expert_width: u32,
    topk: u32,
    experts: u32,
    limit: f32,
    write_bf16: bool,
    hc: ?HcPost,
) !void {
    if (rows == 0) return;
    if (!eligible(gate, up, down, experts, hidden, expert_width, topk)) return error.UnsupportedExl3OzakiMoeSmall;
    const gu_wk = combineWidth(descriptorsWidth(gate, experts), descriptorsWidth(up, experts));
    const dn_wk = descriptorsWidth(down, experts);
    const ob: usize = if (write_bf16 or hc != null) 2 else 4;
    const in_b = @as(usize, rows) * hidden * 2;
    const out_b = @as(usize, rows) * hidden * ob;
    try x3.check(in, in_b, 2);
    try x3.check(picks, @as(usize, rows) * topk * 4, 4);
    try x3.check(wts, @as(usize, rows) * topk * 4, 4);
    try x3.check(out, out_b, ob);
    try x3.disjoint(in, in_b, out, out_b);
    if (shared_down) |sh| try x3.check(sh, in_b, 2);
    if (hc) |h| {
        const hb = @as(usize, rows) * 4 * hidden * 2;
        try x3.check(h.res, hb, 2);
        try x3.check(h.post, @as(usize, rows) * 16, 4);
        try x3.check(h.comb, @as(usize, rows) * 64, 4);
        try x3.check(h.out, hb, 2);
    }
    const avail = scratch.buffer.length() -| scratch.offset;
    const max_by_slots: u32 = @max(@as(u32, 1), max_slots_per_batch / topk);
    var chunk_rows: u32 = @min(rows, max_by_slots);
    while (chunk_rows > 1 and scratchLayout(chunk_rows, hidden, expert_width, topk).total > avail) chunk_rows /= 2;
    const need_sc = scratchLayout(chunk_rows, hidden, expert_width, topk).total;
    if (need_sc > avail) return error.ScratchTooSmall;
    try x3.disjoint(in, in_b, scratch, need_sc);
    try x3.disjoint(out, out_b, scratch, need_sc);
    var r0: u32 = 0;
    while (r0 < rows) : (r0 += chunk_rows) {
        const n = @min(chunk_rows, rows - r0);
        const in_c = at(in, @as(usize, r0) * hidden * 2);
        const pk_c = at(picks, @as(usize, r0) * topk * 4);
        const wt_c = at(wts, @as(usize, r0) * topk * 4);
        const sh_c: ?View = if (shared_down) |sh| at(sh, @as(usize, r0) * hidden * 2) else null;
        const out_c = at(out, @as(usize, r0) * hidden * ob);
        const hc_c: ?HcPost = if (hc) |h| .{
            .res = at(h.res, @as(usize, r0) * 4 * hidden * 2),
            .post = at(h.post, @as(usize, r0) * 4 * 4),
            .comb = at(h.comb, @as(usize, r0) * 16 * 4),
            .out = at(h.out, @as(usize, r0) * 4 * hidden * 2),
        } else null;
        encodeStagePrep(p, e, in_c, pk_c, gate, up, down, scratch, n, hidden, expert_width, topk, experts, gu_wk, dn_wk);
        e.barrier();
        encodeStageGateUp(p, e, pk_c, gate, up, scratch, n, hidden, expert_width, topk, experts, gu_wk);
        e.barrier();
        encodeStageSwigluEnc(p, e, pk_c, wt_c, gate, up, down, scratch, n, hidden, expert_width, topk, experts, limit);
        e.barrier();
        encodeStageDown(p, e, pk_c, down, scratch, n, hidden, expert_width, topk, experts, dn_wk);
        e.barrier();
        encodeStageCombine(p, e, pk_c, down, sh_c, out_c, scratch, n, hidden, expert_width, topk, experts, write_bf16, hc_c);
        e.barrier();
    }
}
