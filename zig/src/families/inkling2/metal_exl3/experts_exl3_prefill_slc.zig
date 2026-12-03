//! Hybrid SLC-resident hot-expert batched NAX + overlapped cold-expert M=128 EXL3 prefill (0-ULP).
const std = @import("std");
const mtl = @import("metal");
const exl3 = @import("../../../core/exl3_projection.zig");
const stage_prof = @import("stage_prof.zig");
const prefill_2d_mod = @import("experts_exl3_prefill_2d.zig");

pub const batch_count: u32 = 12;
pub const max_experts: u32 = 128;
pub const max_b_exp: u32 = 6;
pub const max_work: u32 = 160;
pub const cold_max_work: u32 = 1016;
pub const min_rows: u32 = 1024;
pub const max_rows_supported: u32 = 4096;
pub const fixed_hidden: u32 = 2304;
pub const fixed_inter: u32 = 1152;
pub const max_halves: usize = 16;

const ind_gath_word: u32 = 0;
const ind_deq_gu_word: u32 = ind_gath_word + batch_count * 4;
const ind_deq_dn_word: u32 = ind_deq_gu_word + batch_count * 4;
const ind_gu_word: u32 = ind_deq_dn_word + batch_count * 4;
const ind_dn_word: u32 = ind_gu_word + batch_count * 4;
const ind_cold_gu_word: u32 = ind_dn_word + batch_count * 4;
const ind_cold_sw_word: u32 = ind_cold_gu_word + 4;
const ind_cold_dn_word: u32 = ind_cold_sw_word + 4;
const ind_cold_bf_word: u32 = ind_cold_dn_word + 4;
const b_exps_word: u32 = ind_cold_bf_word + 4;
const b_eoff_word: u32 = b_exps_word + batch_count * max_b_exp;
const b_info_word: u32 = b_eoff_word + batch_count * max_b_exp;
const b_work_word: u32 = b_info_word + batch_count * 4;
const cold_work_word: u32 = b_work_word + batch_count * max_work;
const meta_words: usize = cold_work_word + cold_max_work + max_experts;

const PlanArgs = extern struct {
    experts: u32,
    inter: u32,
    hidden: u32,
    hot_thresh: u32,
    max_b_pairs: u32,
};

const SlcArgs = extern struct {
    k: u32,
    n: u32,
    steps: u32,
    cap: u32,
    topk: u32,
    batch: u32,
    gate_cap: f32,
    up_cap: f32,
};

const UnitsArgs = extern struct { k: u32, n: u32, cap: u32, experts: u32 };
const SwigluArgs = extern struct { pairs: u32, inter: u32, gate_cap: f32, up_cap: f32 };
const CombineArgs = extern struct { rows: u32, topk: u32, hidden: u32, experts: u32 };

comptime {
    std.debug.assert(@sizeOf(PlanArgs) == 20);
    std.debug.assert(@sizeOf(SlcArgs) == 32);
    std.debug.assert(@sizeOf(UnitsArgs) == 16);
    std.debug.assert(@sizeOf(SwigluArgs) == 16);
    std.debug.assert(@sizeOf(CombineArgs) == 16);
}

pub fn hotThresh(rows: u32) u32 {
    return if (rows <= 2560) 320 else 256;
}

pub fn planArgsWords(experts: u32, inter: u32, hidden: u32, rows: u32) [5]u32 {
    return .{ experts, inter, hidden, hotThresh(rows), rows * 2 };
}

pub fn supportsGeometry(hidden: u32, inter: u32, experts: u32, topk: u32, max_rows: u32) bool {
    return hidden == fixed_hidden and inter == fixed_inter and
        experts > 0 and experts <= max_experts and
        topk >= 6 and topk <= 8 and max_rows >= min_rows;
}

fn align256(n: usize) usize {
    return (n + 255) & ~@as(usize, 255);
}

pub fn canRun(hidden: u32, inter: u32, experts: u32, topk: u32, rows: u32, planes0_to_3_bytes: usize) bool {
    if (hidden != fixed_hidden or inter != fixed_inter) return false;
    if (experts == 0 or experts > max_experts or topk < 6 or topk > 8) return false;
    if (rows < min_rows or rows > max_rows_supported) return false;
    const max_b_pairs: usize = @as(usize, rows) * 2;
    const pairs: usize = @as(usize, rows) * topk;
    const bx_bytes = align256(max_b_pairs * @as(usize, hidden) * 2);
    const bi_bytes = align256(max_b_pairs * @as(usize, inter) * 2);
    const cold_dx_bytes = align256(pairs * @as(usize, inter) * 2);
    return 2 * bx_bytes + 2 * bi_bytes + cold_dx_bytes <= planes0_to_3_bytes;
}

pub fn slcSource(gpa: std.mem.Allocator, halves: u8, source: []const u8) ![]u8 {
    var hbuf: [48]u8 = undefined;
    const hdef = if (halves != 0) try std.fmt.bufPrint(&hbuf, "#define TF_INK_UNITS_HALVES {d}u\n", .{halves}) else "";
    return std.fmt.allocPrint(
        gpa,
        "#define TF_INK_EXL3_PREFILL_2D 1\n#define TF_INK_EXL3_PREFILL_EPI_VEC4 1\n#define TF_INK_EXL3_FUSE_SWIGLU_ROT 1\n{s}{s}",
        .{ hdef, source },
    );
}

pub fn loadDeqHalves(d: mtl.Device, source: []const u8) !mtl.Pipeline {
    const lib = try mtl.Library.fromSource(d, source, mtl.CompileOptions.mlx());
    defer lib.deinit();
    const p = try mtl.Pipeline.init(d, lib, "tf_exl3_slc_deq_rm", false);
    errdefer p.deinit();
    if (p.maxThreads() < 256) return error.ExpertLaunchLimit;
    return p;
}

pub const PrefillSlc = struct {
    plan: mtl.Pipeline,
    gather: mtl.Pipeline,
    deq_gen: mtl.Pipeline,
    deq_halves: [max_halves + 1]?mtl.Pipeline = @splat(null),
    gate: mtl.Pipeline,
    up_swiglu: mtl.Pipeline,
    down_bf16: mtl.Pipeline,
    cold_down_bf16: mtl.Pipeline,
    combine_bf16: mtl.Pipeline,
    bw: [2]mtl.Buffer,
    meta: mtl.Buffer,

    pub fn load(d: mtl.Device, source: []const u8) !PrefillSlc {
        const lib = try mtl.Library.fromSource(d, source, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const plan = try mtl.Pipeline.init(d, lib, "tf_exl3_slc_plan_batches", false);
        errdefer plan.deinit();
        const gather = try mtl.Pipeline.init(d, lib, "tf_exl3_slc_gather_batch", false);
        errdefer gather.deinit();
        const deq_gen = try mtl.Pipeline.init(d, lib, "tf_exl3_slc_deq_rm", false);
        errdefer deq_gen.deinit();
        const gate = try mtl.Pipeline.init(d, lib, "tf_exl3_slc_gate_m64", false);
        errdefer gate.deinit();
        const up_swiglu = try mtl.Pipeline.init(d, lib, "tf_exl3_slc_up_swiglu_m64", false);
        errdefer up_swiglu.deinit();
        const down_bf16 = try mtl.Pipeline.init(d, lib, "tf_exl3_slc_down_bf16_m64", false);
        errdefer down_bf16.deinit();
        const cold_down_bf16 = try mtl.Pipeline.init(d, lib, "tf_exl3_slc_cold_down_bf16", false);
        errdefer cold_down_bf16.deinit();
        const combine_bf16 = try mtl.Pipeline.init(d, lib, "tf_exl3_slc_combine_bf16", false);
        errdefer combine_bf16.deinit();
        if (plan.maxThreads() < 128 or gather.maxThreads() < 256 or deq_gen.maxThreads() < 256 or
            gate.maxThreads() < 256 or up_swiglu.maxThreads() < 256 or down_bf16.maxThreads() < 256 or
            cold_down_bf16.maxThreads() < 256 or combine_bf16.maxThreads() < 128)
        {
            return error.ExpertLaunchLimit;
        }
        const priv = mtl.ResourceOptions.private;
        const w_bytes: usize = @as(usize, max_b_exp) * fixed_hidden * fixed_inter * 2;
        const bw0 = try d.buffer(w_bytes, priv);
        errdefer bw0.deinit();
        const bw1 = try d.buffer(w_bytes, priv);
        errdefer bw1.deinit();
        const meta = try d.buffer(meta_words * @sizeOf(u32), priv);
        errdefer meta.deinit();
        return .{
            .plan = plan,
            .gather = gather,
            .deq_gen = deq_gen,
            .gate = gate,
            .up_swiglu = up_swiglu,
            .down_bf16 = down_bf16,
            .cold_down_bf16 = cold_down_bf16,
            .combine_bf16 = combine_bf16,
            .bw = .{ bw0, bw1 },
            .meta = meta,
        };
    }

    pub fn deinit(self: *PrefillSlc) void {
        self.meta.deinit();
        self.bw[1].deinit();
        self.bw[0].deinit();
        for (self.deq_halves) |p| if (p) |v| v.deinit();
        self.combine_bf16.deinit();
        self.cold_down_bf16.deinit();
        self.down_bf16.deinit();
        self.up_swiglu.deinit();
        self.gate.deinit();
        self.deq_gen.deinit();
        self.gather.deinit();
        self.plan.deinit();
    }

    pub fn deqPipeline(self: *const PrefillSlc, halves: u8) mtl.Pipeline {
        if (halves <= max_halves) {
            if (self.deq_halves[halves]) |p| return p;
        }
        return self.deq_gen;
    }
};

pub const EncodeCtx = struct {
    scratch: mtl.Buffer,
    planes0: usize,
    planes3: usize,
    planes4: usize,
    rot_g: exl3.View,
    rot_u: exl3.View,
    lut: mtl.Buffer,
    desc_g: exl3.View,
    desc_u: exl3.View,
    desc_d: exl3.View,
    halves_g: u8,
    halves_u: u8,
    halves_d: u8,
    cold_gate: mtl.Pipeline,
    cold_up: mtl.Pipeline,
    cold_swiglu: mtl.Pipeline,
    cold_down: mtl.Pipeline,
    counts: exl3.View,
    members: exl3.View,
    meta_2d: mtl.Buffer,
    inv_pos: mtl.Buffer,
    ids: exl3.View,
    weights: exl3.View,
    out: exl3.View,
    rows: u32,
    cap: u32,
    topk: u32,
    experts: u32,
    hidden: u32,
    inter: u32,
    gate_cap: f32,
    up_cap: f32,
    weight_bufs: []const mtl.Buffer,
    plan_done: bool = false,
};

fn indOff(base_word: u32, idx: u32) usize {
    return @as(usize, base_word + idx * 4) * @sizeOf(u32);
}

fn dispatchGather(slc: *const PrefillSlc, e: mtl.ComputeEncoder, rot_x: exl3.View, ctx: *const EncodeCtx, bx_off: usize, b: u32) void {
    const a = SlcArgs{ .k = ctx.hidden, .n = ctx.inter, .steps = ctx.hidden / 128, .cap = ctx.cap, .topk = ctx.topk, .batch = b, .gate_cap = ctx.gate_cap, .up_cap = ctx.up_cap };
    e.setPipeline(slc.gather);
    e.setBuffer(rot_x.buffer, rot_x.offset, 0);
    e.setBuffer(ctx.members.buffer, ctx.members.offset, 1);
    e.setBuffer(slc.meta, 0, 2);
    e.setBuffer(ctx.scratch, bx_off, 3);
    e.setValue(a, 4);
    e.dispatchIndirect(slc.meta, indOff(ind_gath_word, b), mtl.Size.of(256, 1, 1));
}

fn dispatchDeq(slc: *const PrefillSlc, e: mtl.ComputeEncoder, pipe: mtl.Pipeline, desc: exl3.View, lut: mtl.Buffer, w_buf: mtl.Buffer, ctx: *const EncodeCtx, b: u32, is_dn: bool) void {
    const k = if (is_dn) ctx.inter else ctx.hidden;
    const n = if (is_dn) ctx.hidden else ctx.inter;
    const a = SlcArgs{ .k = k, .n = n, .steps = k / 128, .cap = ctx.cap, .topk = ctx.topk, .batch = b, .gate_cap = ctx.gate_cap, .up_cap = ctx.up_cap };
    e.setPipeline(pipe);
    e.setBuffer(desc.buffer, desc.offset, 0);
    e.setBuffer(lut, 0, 1);
    e.setBuffer(slc.meta, 0, 2);
    e.setBuffer(w_buf, 0, 3);
    e.setValue(a, 4);
    e.dispatchIndirect(slc.meta, indOff(if (is_dn) ind_deq_dn_word else ind_deq_gu_word, b), mtl.Size.of(256, 1, 1));
}

fn dispatchColdGu(slc: *const PrefillSlc, e: mtl.ComputeEncoder, pipe: mtl.Pipeline, rot_x: exl3.View, desc: exl3.View, sums_off: usize, ctx: *const EncodeCtx, work_byte: usize, args: UnitsArgs) void {
    e.setPipeline(pipe);
    e.setBuffer(rot_x.buffer, rot_x.offset, 0);
    e.setBuffer(ctx.lut, 0, 1);
    e.setBuffer(desc.buffer, desc.offset, 2);
    e.setBuffer(ctx.counts.buffer, ctx.counts.offset, 3);
    e.setBuffer(ctx.members.buffer, ctx.members.offset, 4);
    e.setBuffer(slc.meta, work_byte, 5);
    e.setBuffer(ctx.scratch, sums_off, 6);
    e.setValue(args, 7);
    e.dispatchIndirect(slc.meta, indOff(ind_cold_gu_word, 0), mtl.Size.of(prefill_2d_mod.gu_kernel_threads, 1, 1));
}

fn dispatchColdSwiglu(slc: *const PrefillSlc, e: mtl.ComputeEncoder, sums_g_off: usize, sums_u_off: usize, cold_dx_off: usize, pairs: u32, ctx: *const EncodeCtx, work_byte: usize) void {
    e.setPipeline(ctx.cold_swiglu);
    e.setBuffer(ctx.scratch, sums_g_off, 0);
    e.setBuffer(ctx.scratch, sums_u_off, 1);
    e.setBuffer(ctx.desc_g.buffer, ctx.desc_g.offset, 2);
    e.setBuffer(ctx.desc_u.buffer, ctx.desc_u.offset, 3);
    e.setBuffer(ctx.desc_d.buffer, ctx.desc_d.offset, 4);
    e.setBuffer(ctx.counts.buffer, ctx.counts.offset, 5);
    e.setBuffer(slc.meta, work_byte, 6);
    e.setBuffer(ctx.scratch, cold_dx_off, 7);
    e.setValue(SwigluArgs{ .pairs = pairs, .inter = ctx.inter, .gate_cap = ctx.gate_cap, .up_cap = ctx.up_cap }, 8);
    e.dispatchIndirect(slc.meta, indOff(ind_cold_sw_word, 0), mtl.Size.of(prefill_2d_mod.swiglu_threads, 1, 1));
}

fn dispatchColdDown(slc: *const PrefillSlc, e: mtl.ComputeEncoder, cold_dx_off: usize, sums_g_off: usize, ctx: *const EncodeCtx, work_byte: usize, args: UnitsArgs) void {
    e.setPipeline(ctx.cold_down);
    e.setBuffer(ctx.scratch, cold_dx_off, 0);
    e.setBuffer(ctx.lut, 0, 1);
    e.setBuffer(ctx.desc_d.buffer, ctx.desc_d.offset, 2);
    e.setBuffer(ctx.counts.buffer, ctx.counts.offset, 3);
    e.setBuffer(ctx.members.buffer, ctx.members.offset, 4);
    e.setBuffer(slc.meta, work_byte, 5);
    e.setBuffer(ctx.scratch, sums_g_off, 6);
    e.setValue(args, 7);
    e.dispatchIndirect(slc.meta, indOff(ind_cold_dn_word, 0), mtl.Size.of(prefill_2d_mod.down_kernel_threads, 1, 1));
}

fn dispatchColdBf16(slc: *const PrefillSlc, e: mtl.ComputeEncoder, sums_g_off: usize, down_bf_off: usize, ctx: *const EncodeCtx, work_byte: usize, args: UnitsArgs) void {
    e.setPipeline(slc.cold_down_bf16);
    e.setBuffer(ctx.scratch, sums_g_off, 0);
    e.setBuffer(ctx.desc_d.buffer, ctx.desc_d.offset, 1);
    e.setBuffer(ctx.counts.buffer, ctx.counts.offset, 2);
    e.setBuffer(slc.meta, work_byte, 3);
    e.setBuffer(ctx.scratch, down_bf_off, 4);
    e.setValue(args, 5);
    e.dispatchIndirect(slc.meta, indOff(ind_cold_bf_word, 0), mtl.Size.of(256, 1, 1));
}

pub fn encode(slc: *const PrefillSlc, st: *stage_prof.Stages, ctx: *const EncodeCtx) !void {
    var e = st.enc();
    const pairs: u32 = ctx.rows * ctx.topk;
    const max_b_pairs: usize = @as(usize, ctx.rows) * 2;
    const bx_bytes = align256(max_b_pairs * @as(usize, ctx.hidden) * 2);
    const bi_bytes = align256(max_b_pairs * @as(usize, ctx.inter) * 2);
    const bx_off = [2]usize{ ctx.planes0, ctx.planes0 + bx_bytes };
    const brg_off = ctx.planes0 + 2 * bx_bytes;
    const bdx_off = brg_off + bi_bytes;
    const cold_dx_off = bdx_off + bi_bytes;
    const down_bf_off = ctx.planes3;
    const sums_g_off = ctx.planes4 + ((@as(usize, pairs) * ctx.hidden * 2 + 15) & ~@as(usize, 15));
    const sums_u_off = sums_g_off + @as(usize, pairs) * ctx.inter * 4;
    const geoff_byte: usize = @as(usize, prefill_2d_mod.offsets_word) * @sizeOf(u32);
    const cold_work_byte: usize = @as(usize, cold_work_word) * @sizeOf(u32);

    if (!ctx.plan_done) {
        e.setPipeline(slc.plan);
        e.setBuffer(ctx.counts.buffer, ctx.counts.offset, 0);
        e.setBuffer(ctx.meta_2d, geoff_byte, 1);
        e.setBuffer(slc.meta, 0, 2);
        e.setValue(PlanArgs{
            .experts = ctx.experts,
            .inter = ctx.inter,
            .hidden = ctx.hidden,
            .hot_thresh = hotThresh(ctx.rows),
            .max_b_pairs = @intCast(max_b_pairs),
        }, 3);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(128, 1, 1));
        e.barrier();
        e = try st.boundary(.x_gate);
        if (st.split) {
            for (ctx.weight_bufs) |wb| e.useResource(wb, mtl.ResourceUsage.read);
        }
    }

    const deq_g = slc.deqPipeline(ctx.halves_g);
    const deq_u = slc.deqPipeline(ctx.halves_u);
    const deq_d = slc.deqPipeline(ctx.halves_d);
    const cold_gu_args = UnitsArgs{ .k = ctx.hidden, .n = ctx.inter, .cap = ctx.cap, .experts = ctx.experts | (ctx.topk << 16) };
    const cold_dn_args = UnitsArgs{ .k = ctx.inter, .n = ctx.hidden, .cap = ctx.cap, .experts = ctx.experts | (prefill_2d_mod.x_sorted_div << 16) };

    var cur: usize = 0;
    dispatchGather(slc, e, ctx.rot_g, ctx, bx_off[cur], 0);
    dispatchDeq(slc, e, deq_g, ctx.desc_g, ctx.lut, slc.bw[cur], ctx, 0, false);
    dispatchColdGu(slc, e, ctx.cold_gate, ctx.rot_g, ctx.desc_g, sums_g_off, ctx, cold_work_byte, cold_gu_args);
    dispatchColdGu(slc, e, ctx.cold_up, ctx.rot_u, ctx.desc_u, sums_u_off, ctx, cold_work_byte, cold_gu_args);
    e.barrier();

    for (0..batch_count) |bi| {
        const b: u32 = @intCast(bi);
        const nxt: usize = cur ^ 1;
        const a_gu = SlcArgs{ .k = ctx.hidden, .n = ctx.inter, .steps = ctx.hidden / 128, .cap = ctx.cap, .topk = ctx.topk, .batch = b, .gate_cap = ctx.gate_cap, .up_cap = ctx.up_cap };
        const a_dn = SlcArgs{ .k = ctx.inter, .n = ctx.hidden, .steps = ctx.inter / 128, .cap = ctx.cap, .topk = ctx.topk, .batch = b, .gate_cap = ctx.gate_cap, .up_cap = ctx.up_cap };

        e.setPipeline(slc.gate);
        e.setBuffer(ctx.scratch, bx_off[cur], 0);
        e.setBuffer(ctx.desc_g.buffer, ctx.desc_g.offset, 1);
        e.setBuffer(slc.bw[cur], 0, 2);
        e.setBuffer(ctx.counts.buffer, ctx.counts.offset, 3);
        e.setBuffer(slc.meta, 0, 4);
        e.setBuffer(ctx.meta_2d, geoff_byte, 5);
        e.setBuffer(ctx.scratch, brg_off, 6);
        e.setValue(a_gu, 7);
        e.dispatchIndirect(slc.meta, indOff(ind_gu_word, b), mtl.Size.of(256, 1, 1));
        dispatchGather(slc, e, ctx.rot_u, ctx, bx_off[nxt], b);
        dispatchDeq(slc, e, deq_u, ctx.desc_u, ctx.lut, slc.bw[nxt], ctx, b, false);
        if (b == 0) dispatchColdSwiglu(slc, e, sums_g_off, sums_u_off, cold_dx_off, pairs, ctx, cold_work_byte);
        e.barrier();

        e.setPipeline(slc.up_swiglu);
        e.setBuffer(ctx.scratch, bx_off[nxt], 0);
        e.setBuffer(ctx.desc_u.buffer, ctx.desc_u.offset, 1);
        e.setBuffer(ctx.desc_d.buffer, ctx.desc_d.offset, 2);
        e.setBuffer(slc.bw[nxt], 0, 3);
        e.setBuffer(ctx.counts.buffer, ctx.counts.offset, 4);
        e.setBuffer(slc.meta, 0, 5);
        e.setBuffer(ctx.meta_2d, geoff_byte, 6);
        e.setBuffer(ctx.scratch, brg_off, 7);
        e.setBuffer(ctx.scratch, bdx_off, 8);
        e.setValue(a_gu, 9);
        e.dispatchIndirect(slc.meta, indOff(ind_gu_word, b), mtl.Size.of(256, 1, 1));
        dispatchDeq(slc, e, deq_d, ctx.desc_d, ctx.lut, slc.bw[cur], ctx, b, true);
        if (b == 0) dispatchColdDown(slc, e, cold_dx_off, sums_g_off, ctx, cold_work_byte, cold_dn_args);
        e.barrier();

        e.setPipeline(slc.down_bf16);
        e.setBuffer(ctx.scratch, bdx_off, 0);
        e.setBuffer(ctx.desc_d.buffer, ctx.desc_d.offset, 1);
        e.setBuffer(slc.bw[cur], 0, 2);
        e.setBuffer(ctx.counts.buffer, ctx.counts.offset, 3);
        e.setBuffer(slc.meta, 0, 4);
        e.setBuffer(ctx.meta_2d, geoff_byte, 5);
        e.setBuffer(ctx.scratch, down_bf_off, 6);
        e.setValue(a_dn, 7);
        e.dispatchIndirect(slc.meta, indOff(ind_dn_word, b), mtl.Size.of(256, 1, 1));
        if (b == 0) dispatchColdBf16(slc, e, sums_g_off, down_bf_off, ctx, cold_work_byte, cold_dn_args);
        if (b + 1 < batch_count) {
            dispatchGather(slc, e, ctx.rot_g, ctx, bx_off[nxt], b + 1);
            dispatchDeq(slc, e, deq_g, ctx.desc_g, ctx.lut, slc.bw[nxt], ctx, b + 1, false);
            e.barrier();
            cur = nxt;
        }
    }
    e.barrier();
    e = try st.boundary(.x_down);

    e.setPipeline(slc.combine_bf16);
    e.setBuffer(ctx.scratch, down_bf_off, 0);
    e.setBuffer(ctx.ids.buffer, ctx.ids.offset, 1);
    e.setBuffer(ctx.weights.buffer, ctx.weights.offset, 2);
    e.setBuffer(ctx.out.buffer, ctx.out.offset, 3);
    e.setValue(CombineArgs{ .rows = ctx.rows, .topk = ctx.topk, .hidden = ctx.hidden, .experts = ctx.experts }, 4);
    e.setBuffer(ctx.inv_pos, 0, 5);
    e.dispatchGroups(mtl.Size.of(ctx.hidden / 128, (ctx.rows + 3) / 4, 1), mtl.Size.of(128, 1, 1));
    _ = try st.boundary(.x_combine);
}
