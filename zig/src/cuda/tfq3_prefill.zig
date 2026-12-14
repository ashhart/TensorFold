//! Opt-in TFQ3 prefill (TF_GLM_TFQ3_GROUPED_MOE=1) on the tfq3_grouped image; fallbacks keep the shipped launches.
const std = @import("std");
const tfq3 = @import("tfq3.zig");
const grouped = @import("grouped.zig");
const launch_ = @import("launch.zig");
const kernels = @import("kernels.zig");
const module = @import("module.zig");
const Driver = @import("driver.zig").Driver;
const Module = module.Module;
const Function = module.Function;
const DeviceBuffer = @import("memory.zig").DeviceBuffer;
const Kernels = tfq3.Kernels;
const DenseWeight = tfq3.DenseWeight;
const DenseOut = tfq3.DenseOut;
const MoeLayer = tfq3.MoeLayer;
const Stream = @import("stream.zig").Stream;
const GroupedScratch = tfq3.GroupedScratch;
const grouped_tile = tfq3.grouped_tile;
const grouped_min_rows = tfq3.grouped_min_rows;
const bitIndex = Kernels.bitIndex;
const planBytes = tfq3.planBytes;
const carvePlan = tfq3.carvePlan;
const canFuseSwiglu = tfq3.canFuseSwiglu;
/// The tfq3_grouped image and an experts module for its own plans; the shipped tfq3 and tfq3_moe images are untouched.
pub const Opt = struct {
    mod: Module,
    mod_experts: Module,
    router: grouped.Router,
    pdl: bool = false,
    fwht_x: Function,
    fwht_y: Function,
    wmma_sk8: [3]Function,
    wmma_fused: [3]Function,
    wmma_prefill64: [3]Function,
    wmma_prefill64_swiglu: [3]Function,
    moe_gu: Function,
    moe_down: Function,
    moe_grouped_gateup: [3]Function,
    moe_grouped_down: [3]Function,
    plan_buf: ?DeviceBuffer = null,
    plan_pairs: usize = 0,
    plan_experts: usize = 0,

    pub fn load(d: *const Driver, pdl: bool) !Opt {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var mod = try Module.load(d, kernels.tfq3_grouped);
        errdefer mod.unload();
        var mod_experts = try Module.load(d, kernels.experts);
        errdefer mod_experts.unload();
        var o: Opt = .{
            .mod = mod,
            .mod_experts = mod_experts,
            .router = try grouped.Router.resolve(mod_experts),
            .pdl = pdl,
            .fwht_x = try mod.function("tf_tfq3_pdl_fwht_x"),
            .fwht_y = try mod.function("tf_tfq3_pdl_fwht_y"),
            .wmma_sk8 = undefined,
            .wmma_fused = undefined,
            .wmma_prefill64 = undefined,
            .wmma_prefill64_swiglu = undefined,
            .moe_gu = try mod.function("tf_tfq3_pdl_moe_gu_swiglu"),
            .moe_down = try mod.function("tf_tfq3_pdl_moe_down"),
            .moe_grouped_gateup = undefined,
            .moe_grouped_down = undefined,
        };
        inline for ([_]u8{ 3, 4, 5 }, 0..) |b, i| {
            const sb = std.fmt.comptimePrint("{d}b", .{b});
            o.wmma_sk8[i] = try mod.function("tf_tfq3_pdl_wmma_sk8_" ++ sb);
            o.wmma_fused[i] = try mod.function("tf_tfq3_pdl_wmma_fused_" ++ sb);
            o.wmma_prefill64[i] = try mod.function("tf_tfq3_pdl_wmma_prefill64_" ++ sb);
            o.wmma_prefill64_swiglu[i] = try mod.function("tf_tfq3_wmma_prefill64_swiglu_" ++ sb);
            o.moe_grouped_gateup[i] = try mod.function("tf_tfq3_moe_grouped_gateup_" ++ sb);
            o.moe_grouped_down[i] = try mod.function("tf_tfq3_moe_grouped_down_" ++ sb);
        }
        return o;
    }

    pub fn unload(o: *Opt) void {
        if (o.plan_buf) |*b| b.free();
        o.mod_experts.unload();
        o.mod.unload();
        o.* = undefined;
    }
};

/// Loads the opt-in image once; with `pdl` its launches are programmatic dependents, and each of its kernels waits.
pub fn loadOpt(k: *Kernels, pdl: bool) !void {
    if (k.opt == null) k.opt = try Opt.load(k.d, pdl);
}

fn optOf(k: *const Kernels) !*const Opt {
    return if (k.opt) |*o| o else error.Tfq3OptNotLoaded;
}

fn launchFwhtX(o: *const Opt, stream: Stream, x_off: u64, xrot_ptr: u64, cols: u32, ldx: usize, take: usize) !void {
    var a: launch_.Args = .{};
    a.add(x_off);
    a.add(xrot_ptr);
    a.add(cols);
    a.add(@as(u32, @intCast(ldx)));
    try launch_.launch(o.fwht_x, .{ .grid = .{ .x = cols >> 7, .y = @intCast(take) }, .block = .{ .x = 32 }, .pdl = o.pdl }, stream, &a);
}

pub fn reservePlan(k: *Kernels, max_pairs: usize, max_experts: usize) !void {
    const o = if (k.opt) |*o| o else return error.Tfq3OptNotLoaded;
    if (max_pairs == 0 or max_experts == 0 or max_experts > grouped.max_experts) return error.Tfq3Shape;
    const need = planBytes(max_pairs, max_experts);
    const held = if (o.plan_buf) |b| b.len else 0;
    if (max_pairs > o.plan_pairs or max_experts > o.plan_experts or need > held) {
        const next = try DeviceBuffer.alloc(k.d, need);
        if (o.plan_buf) |*b| b.free();
        o.plan_buf = next;
        o.plan_pairs = max_pairs;
        o.plan_experts = max_experts;
    }
}

fn denseManyMode(k: *const Kernels, stream: Stream, outs: []const DenseOut, x: u64, ldx: usize, rows: usize, prompt: bool) !void {
    const o_img = try optOf(k);
    if (outs.len == 0) return;
    for (outs) |o| if (o.w.k_sign_off != 0 or o.w.bc_lead != 0) {
        for (outs) |p| try k.dense(stream, p.w, x, ldx, p.out, p.ldo, rows, p.out_f32);
        return;
    };
    const k_dim = outs[0].w.k;
    if (rows == 0 or k_dim == 0 or k_dim % 128 != 0 or ldx < k_dim) return error.Tfq3Shape;
    const xrot = k.xrot orelse return error.Tfq3ScratchNotReserved;
    const cap_x: usize = k.xrot_elems / k_dim;
    var cap_rows: usize = @min(@as(usize, 512), cap_x);
    for (outs) |o| {
        if (o.w.n == 0 or o.w.n % 128 != 0 or o.w.k != k_dim or o.ldo < o.w.n) return error.Tfq3Shape;
        _ = try bitIndex(o.w.bits);
        const yr_rows: usize = if (k.yr != null) k.yr_elems / (@as(usize, o.w.n) * 8) else 0;
        const use_sk8 = !prompt and (try k.densePlan(o.w)).split;
        if (use_sk8) cap_rows = @min(cap_rows, @min(yr_rows, @as(usize, 64)));
    }
    if (cap_rows == 0) return error.Tfq3ScratchNotReserved;

    var done: usize = 0;
    while (done < rows) {
        const take: usize = @min(rows - done, cap_rows);
        try launchFwhtX(o_img, stream, x + done * ldx * 2, xrot.ptr, k_dim, ldx, take);
        for (outs) |o| {
            const bi = try bitIndex(o.w.bits);
            const out_elem: usize = if (o.out_f32) 4 else 2;
            const f32_flag: u32 = @intFromBool(o.out_f32);
            const y_off = o.out + done * o.ldo * out_elem;
            const use_sk8 = !prompt and (try k.densePlan(o.w)).split;
            if (use_sk8) {
                const yr = k.yr.?.ptr;
                var a: launch_.Args = .{};
                a.add(o.w.words);
                a.add(o.w.scales);
                a.add(o.w.tables);
                a.add(xrot.ptr);
                a.add(yr);
                a.add(@as(u32, @intCast(take)));
                a.add(o.w.n);
                a.add(k_dim);
                try launch_.launch(o_img.wmma_sk8[bi], .{ .grid = .{ .x = o.w.n / 64, .y = 8, .z = @intCast((take + 15) / 16) }, .block = .{ .x = 128 }, .pdl = o_img.pdl }, stream, &a);

                var b: launch_.Args = .{};
                b.add(yr);
                b.add(y_off);
                b.add(@as(u32, @intCast(take)));
                b.add(o.w.n);
                b.add(@as(u32, @intCast(o.ldo)));
                b.add(o.w.sr_split);
                b.add(o.w.row_off);
                b.add(@as(u32, 8));
                b.add(f32_flag);
                try launch_.launch(o_img.fwht_y, .{ .grid = .{ .x = o.w.n / 128, .y = @intCast(take) }, .block = .{ .x = 32 }, .pdl = o_img.pdl }, stream, &b);
            } else {
                var a: launch_.Args = .{};
                a.add(o.w.words);
                a.add(o.w.scales);
                a.add(o.w.tables);
                a.add(xrot.ptr);
                a.add(y_off);
                a.add(@as(u32, @intCast(take)));
                a.add(k_dim);
                a.add(@as(u32, @intCast(o.ldo)));
                a.add(o.w.sr_split);
                a.add(o.w.row_off);
                a.add(f32_flag);
                if (if (prompt) take > 16 else take >= 48) {
                    try launch_.launch(o_img.wmma_prefill64[bi], .{ .grid = .{ .x = o.w.n / 128, .y = @intCast((take + 63) / 64) }, .block = .{ .x = 256 }, .pdl = o_img.pdl }, stream, &a);
                } else {
                    try launch_.launch(o_img.wmma_fused[bi], .{ .grid = .{ .x = o.w.n / 128, .y = @intCast((take + 15) / 16) }, .block = .{ .x = 256 }, .pdl = o_img.pdl }, stream, &a);
                }
            }
        }
        done += take;
    }
}

pub fn denseSwiglu(
    k: *const Kernels,
    stream: Stream,
    gate: DenseWeight,
    up: DenseWeight,
    x: u64,
    ldx: usize,
    out: u64,
    ldo: usize,
    rows: usize,
    lim: f32,
    act_mode: u32,
    out_f32: bool,
) !void {
    const o = try optOf(k);
    if (rows == 0 or gate.n == 0 or gate.k == 0 or gate.n % 128 != 0 or gate.k % 128 != 0) return error.Tfq3Shape;
    if (!@import("tfq3.zig").canFuseSwiglu(gate, up, rows)) return error.Tfq3Shape;
    if (ldx < gate.k or ldo < gate.n) return error.Tfq3Shape;
    const xrot = k.xrot orelse return error.Tfq3ScratchNotReserved;
    const bi = try bitIndex(gate.bits);
    const cap_rows: usize = @min(@as(usize, 512), k.xrot_elems / gate.k);
    if (cap_rows == 0) return error.Tfq3ScratchNotReserved;
    const out_elem: usize = if (out_f32) 4 else 2;
    const f32_flag: u32 = @intFromBool(out_f32);

    var done: usize = 0;
    while (done < rows) {
        const take: usize = @min(rows - done, cap_rows);
        try launchFwhtX(o, stream, x + done * ldx * 2, xrot.ptr, gate.k, ldx, take);
        var a: launch_.Args = .{};
        a.add(gate.words);
        a.add(gate.scales);
        a.add(up.words);
        a.add(up.scales);
        a.add(gate.tables);
        a.add(xrot.ptr);
        a.add(out + done * ldo * out_elem);
        a.add(@as(u32, @intCast(take)));
        a.add(gate.k);
        a.add(@as(u32, @intCast(ldo)));
        a.add(gate.sr_split);
        a.add(gate.row_off);
        a.add(up.sr_split);
        a.add(up.row_off);
        a.add(lim);
        a.add(act_mode);
        a.add(f32_flag);
        try launch_.launch(o.wmma_prefill64_swiglu[bi], .{ .grid = .{ .x = gate.n / 128, .y = @intCast((take + 63) / 64) }, .block = .{ .x = 256 }, .pdl = o.pdl }, stream, &a);
        done += take;
    }
}

pub fn moeGrouped(
    k: *const Kernels,
    stream: Stream,
    l: MoeLayer,
    x: u64,
    x_stride: usize,
    picks: u64,
    pick_stride: u32,
    ey: u64,
    out_slot_stride: u32,
    rows: usize,
    top_k: u32,
    lim: f32,
    act_mode: u32,
    out_f32: bool,
    ext: ?GroupedScratch,
) !void {
    const o = try optOf(k);
    if (l.has_tfq4 or l.expert_first != 0) {
        if (ext) |e| if (e.wts != 0) return error.Tfq3Shape;
        return k.moe(stream, l, x, x_stride, picks, pick_stride, ey, out_slot_stride, rows, top_k, lim, act_mode, out_f32);
    }
    if (rows == 0 or top_k == 0 or pick_stride < top_k or l.dims % 128 != 0 or l.inter % 128 != 0) return error.Tfq3Shape;
    const xrot = k.xrot orelse return error.Tfq3ScratchNotReserved;
    const act_ptr: u64 = if (ext) |e| e.act_rot else (k.act_rot orelse return error.Tfq3ScratchNotReserved).ptr;
    const act_elems: usize = if (ext) |e| e.act_rot_elems else k.act_rot_elems;
    const wts_ptr: u64 = if (ext) |e| e.wts else 0;
    const route_experts: usize = if (ext) |e| e.route_experts else if (pick_stride == top_k) l.experts else @as(usize, l.experts) + 1;
    const can_group_internal = (pick_stride == top_k or pick_stride == top_k + 1) and o.plan_buf != null and o.plan_experts >= route_experts and o.plan_pairs >= pick_stride;
    const use_grouped = (rows >= grouped_min_rows or wts_ptr != 0) and route_experts <= grouped.max_experts and (ext != null or can_group_internal);
    if (wts_ptr != 0 and !use_grouped) return error.Tfq3Shape;

    const cap_x: usize = k.xrot_elems / l.dims;
    const slot_elems: usize = @as(usize, if (use_grouped) pick_stride else top_k) * l.inter;
    const cap_a: usize = act_elems / slot_elems;
    var cap_rows: usize = @min(cap_x, cap_a);
    if (use_grouped and ext == null) cap_rows = @min(cap_rows, o.plan_pairs / pick_stride);
    if (cap_rows == 0) return error.Tfq3ScratchNotReserved;
    const ey_elem: usize = if (out_f32) 4 else 2;
    const f32_flag: u32 = @intFromBool(out_f32);

    var done: usize = 0;
    while (done < rows) {
        const take: usize = @min(rows - done, cap_rows);
        const x_off = x + done * x_stride * 2;
        const p_off = picks + done * @as(usize, pick_stride) * 4;
        const ey_off = ey + done * @as(usize, out_slot_stride) * l.dims * ey_elem;
        try launchFwhtX(o, stream, x_off, xrot.ptr, l.dims, x_stride, take);

        if (use_grouped and (take >= grouped_min_rows or wts_ptr != 0)) {
            const pairs = take * pick_stride;
            const router: *const grouped.Router = if (ext) |e| e.router else &o.router;
            const plan: grouped.Plan = if (ext) |e| e.plan else carvePlan(o.plan_buf.?.ptr, pairs, route_experts);
            const wts_off: u64 = if (wts_ptr != 0) wts_ptr + done * @as(usize, pick_stride) * 4 else 0;
            const max_items = grouped.maxItems(pairs, route_experts, grouped_tile);
            try router.route(stream, p_off, pairs, route_experts, grouped_tile, plan);
            const mask: u8 = if (l.bits_mask != 0) l.bits_mask else 0b111;
            for (0..3) |bi| {
                if ((mask & (@as(u8, 1) << @intCast(bi))) == 0) continue;
                var g: launch_.Args = .{};
                g.add(l.weights);
                g.add(l.scales);
                g.add(l.metas);
                g.add(l.tables);
                g.add(xrot.ptr);
                g.add(plan.items);
                g.add(plan.counts);
                g.add(plan.members);
                g.add(act_ptr);
                g.add(l.dims);
                g.add(l.inter);
                g.add(l.experts);
                g.add(pick_stride);
                g.add(lim);
                g.add(act_mode);
                try launch_.launch(o.moe_grouped_gateup[bi], .{ .grid = .{ .x = l.inter / 128, .y = @intCast(max_items) }, .block = .{ .x = 256 }, .pdl = o.pdl }, stream, &g);

                var d_args: launch_.Args = .{};
                d_args.add(l.weights);
                d_args.add(l.scales);
                d_args.add(l.metas);
                d_args.add(l.tables);
                d_args.add(act_ptr);
                d_args.add(plan.items);
                d_args.add(plan.counts);
                d_args.add(plan.members);
                d_args.add(wts_off);
                d_args.add(ey_off);
                d_args.add(l.dims);
                d_args.add(l.inter);
                d_args.add(l.experts);
                d_args.add(pick_stride);
                d_args.add(out_slot_stride);
                d_args.add(f32_flag);
                try launch_.launch(o.moe_grouped_down[bi], .{ .grid = .{ .x = l.dims / 128, .y = @intCast(max_items) }, .block = .{ .x = 256 }, .pdl = o.pdl }, stream, &d_args);
            }
        } else {
            var a: launch_.Args = .{};
            a.add(l.weights);
            a.add(l.scales);
            a.add(l.metas);
            a.add(l.tables);
            a.add(xrot.ptr);
            a.add(p_off);
            a.add(act_ptr);
            a.add(l.dims);
            a.add(l.inter);
            a.add(l.experts);
            a.add(top_k);
            a.add(pick_stride);
            a.add(lim);
            a.add(act_mode);
            try launch_.launch(o.moe_gu, .{ .grid = .{ .x = l.inter / 128, .y = @intCast(take * top_k) }, .block = .{ .x = 256 }, .pdl = o.pdl }, stream, &a);

            var b: launch_.Args = .{};
            b.add(l.weights);
            b.add(l.scales);
            b.add(l.metas);
            b.add(l.tables);
            b.add(act_ptr);
            b.add(p_off);
            b.add(ey_off);
            b.add(l.dims);
            b.add(l.inter);
            b.add(l.experts);
            b.add(top_k);
            b.add(pick_stride);
            b.add(out_slot_stride);
            b.add(f32_flag);
            try launch_.launch(o.moe_down, .{ .grid = .{ .x = l.dims / 128, .y = @intCast(take * top_k) }, .block = .{ .x = 256 }, .pdl = o.pdl }, stream, &b);
        }
        done += take;
    }
}

pub fn denseMany(k: *const Kernels, stream: Stream, outs: []const DenseOut, x: u64, ldx: usize, rows: usize) !void {
    return denseManyMode(k, stream, outs, x, ldx, rows, false);
}
pub fn densePromptMany(k: *const Kernels, stream: Stream, outs: []const DenseOut, x: u64, ldx: usize, rows: usize) !void {
    return denseManyMode(k, stream, outs, x, ldx, rows, true);
}
