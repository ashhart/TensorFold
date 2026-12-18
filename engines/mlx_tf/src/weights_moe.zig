//! SwiGLU MoE layers: routed experts packed to QK tiles on worker threads, shared experts and the router.
const weights = @import("weights.zig");
const copyRawAsBf16 = weights.copyRawAsBf16;
const dispatch_apply_f = weights.dispatch_apply_f;
const dispatch_get_global_queue = weights.dispatch_get_global_queue;
const mtl = @import("metal4.zig");
const pack_validate = @import("pack_validate.zig");
const st = @import("safetensors.zig");
const std = @import("std");
const tfq3_mod = @import("tfq3.zig");
const ModelConfig = weights.ModelConfig;
const ModelWeights = weights.ModelWeights;
const QkMatrix = weights.QkMatrix;
const RawQuant = weights.RawQuant;
const SbDType = weights.SbDType;
const SwigluMoeWeights = weights.SwigluMoeWeights;
const align64 = weights.align64;
const allocTracked = weights.allocTracked;
const copyAsF32 = weights.copyAsF32;
const copyInto = weights.copyInto;
const copyTensorAsBf16Into = weights.copyTensorAsBf16Into;
const getLayer = weights.getLayer;
const getLayerOpt = weights.getLayerOpt;
const getQuantLayer = weights.getQuantLayer;
const measureLinear = weights.measureLinear;
const packLinearInto = weights.packLinearInto;
const packQkConcat = weights.packQkConcat;
const qk_block_bytes = weights.qk_block_bytes;
const qk_codes_per_block = weights.qk_codes_per_block;
const qk_gs = weights.qk_gs;
const qk_nt = weights.qk_nt;
const quantGroup64Bf16 = weights.quantGroup64Bf16;

pub const ExpertPackJob = struct {
    dst: [*]u8,
    w_bytes: [*]const u8,
    s_u16: ?[*]align(1) const u16,
    b_u16: ?[*]align(1) const u16,
    n: usize,
    tiles: usize,
    groups: usize,
    row_code_bytes: usize,
    expert_stride: usize,
};

pub fn packExpertTileWorker(raw_ctx: ?*anyopaque, task_idx: usize) callconv(.c) void {
    const job: *const ExpertPackJob = @ptrCast(@alignCast(raw_ctx.?));
    const e = task_idx / job.tiles;
    const tile_idx = task_idx % job.tiles;
    const g_count = job.groups;
    const k_cols = g_count * qk_gs;
    const expert_dst = job.dst + e * job.expert_stride;
    const tile_dst = expert_dst + tile_idx * g_count * qk_block_bytes;
    const base_row = e * job.n + tile_idx * qk_nt;

    for (0..qk_nt) |c| {
        const flat_row = base_row + c;
        if (job.s_u16 != null and job.b_u16 != null) {
            const w_row = job.w_bytes + flat_row * job.row_code_bytes;
            const s_row = job.s_u16.? + flat_row * g_count;
            const b_row = job.b_u16.? + flat_row * g_count;
            for (0..g_count) |g| {
                const blk = tile_dst + g * qk_block_bytes;
                @memcpy(blk[c * 32 ..][0..32], w_row[g * 32 ..][0..32]);
                const sb: u32 = @as(u32, s_row[g]) | (@as(u32, b_row[g]) << 16);
                std.mem.writeInt(u32, blk[qk_codes_per_block + c * 4 ..][0..4], sb, .little);
            }
        } else {
            const bf_ptr: [*]align(1) const u16 = @ptrCast(job.w_bytes);
            const bf_row = bf_ptr + flat_row * k_cols;
            for (0..g_count) |g| {
                const blk = tile_dst + g * qk_block_bytes;
                const sb_pair = quantGroup64Bf16(bf_row + g * qk_gs, blk + c * 32);
                const sb: u32 = @as(u32, sb_pair.s) | (@as(u32, sb_pair.b) << 16);
                std.mem.writeInt(u32, blk[qk_codes_per_block + c * 4 ..][0..4], sb, .little);
            }
        }
    }
    if (tile_idx + 1 == job.tiles) {
        @memset(expert_dst[job.tiles * g_count * qk_block_bytes ..][0..qk_block_bytes], 0);
    }
}

/// Pack E stacked experts (E*n rows of one source) after checking the source covers every row the worker reads.
pub fn packQkExperts(dst: [*]u8, w_t: st.Tensor, s_opt: ?st.Tensor, b_opt: ?st.Tensor, n_experts: usize, n: usize, k: usize, expert_stride: usize) !void {
    const tiles = n / qk_nt;
    const groups = k / qk_gs;
    const rows = std.math.mul(usize, n_experts, n) catch return error.InvalidCheckpoint;
    try pack_validate.validate(&.{.{ .w = w_t, .s = s_opt, .b = b_opt, .n = rows }}, rows, groups, k);
    const has_sb = s_opt != null and b_opt != null;
    var job = ExpertPackJob{
        .dst = dst,
        .w_bytes = w_t.bytes.ptr,
        .s_u16 = if (has_sb) s_opt.?.asSlice(u16).ptr else null,
        .b_u16 = if (has_sb) b_opt.?.asSlice(u16).ptr else null,
        .n = n,
        .tiles = tiles,
        .groups = groups,
        .row_code_bytes = k / 2,
        .expert_stride = expert_stride,
    };
    const q = dispatch_get_global_queue(0, 0);
    dispatch_apply_f(n_experts * tiles, q, &job, packExpertTileWorker);
}

fn requireElems(t: st.Tensor, want: usize) !void {
    if ((t.checkedElemCount() catch return error.InvalidCheckpoint) != want) return error.InvalidCheckpoint;
}

/// Raw and fused experts fill fixed E*I*H slots, affine experts copy at expert 0's strides: refuse misfits early.
fn checkRoutedSources(ckpt: *const st.Checkpoint, prefix: []const u8, li: usize, moe_pfx: []const u8, E: usize, I: usize, H: usize) !void {
    var nb: [160]u8 = undefined;
    var b1: [160]u8 = undefined;
    const ih = std.math.mul(usize, I, H) catch return error.InvalidCheckpoint;
    const e_ih = std.math.mul(usize, E, ih) catch return error.InvalidCheckpoint;
    const sw_key = std.fmt.bufPrint(&b1, "{s}switch_mlp.gate_proj.weight", .{moe_pfx}) catch return error.NameTooLong;
    if (getLayerOpt(ckpt, &nb, prefix, li, sw_key) != null) {
        const projs = [_][]const u8{ "gate_proj", "up_proj", "down_proj" };
        var quant = true;
        for (projs) |p| for ([_][]const u8{ "scales", "biases" }) |kind| {
            const key = std.fmt.bufPrint(&b1, "{s}switch_mlp.{s}.{s}", .{ moe_pfx, p, kind }) catch return error.NameTooLong;
            if (getLayerOpt(ckpt, &nb, prefix, li, key) == null) quant = false;
        };
        if (quant) return;
        for (projs) |p| {
            const key = std.fmt.bufPrint(&b1, "{s}switch_mlp.{s}.weight", .{ moe_pfx, p }) catch return error.NameTooLong;
            try requireElems(try getLayer(ckpt, &nb, prefix, li, key), e_ih);
        }
        return;
    }
    if (getLayerOpt(ckpt, &nb, prefix, li, "mlp.experts.gate_up_proj")) |gu| {
        const dn = try getLayer(ckpt, &nb, prefix, li, "mlp.experts.down_proj");
        if (dn.dtype != gu.dtype or (gu.dtype != .bf16 and gu.dtype != .f16 and gu.dtype != .f32)) return error.InvalidCheckpoint;
        try requireElems(gu, std.math.mul(usize, 2, e_ih) catch return error.InvalidCheckpoint);
        return requireElems(dn, e_ih);
    }
    const mixtral = (getLayerOpt(ckpt, &nb, prefix, li, "block_sparse_moe.experts.0.w1.weight") != null) or
        (getLayerOpt(ckpt, &nb, prefix, li, "feed_forward.experts.0.w1.weight") != null);
    const names: [3][]const u8 = if (mixtral) .{ "w1", "w3", "w2" } else .{ "gate_proj", "up_proj", "down_proj" };
    var e0: [2][3]?st.Tensor = undefined;
    for ([_]usize{ 0, 2 }, 0..) |j, r| for ([_][]const u8{ "weight", "scales", "biases" }, 0..) |kind, x| {
        const key = std.fmt.bufPrint(&b1, "{s}experts.0.{s}.{s}", .{ moe_pfx, names[j], kind }) catch return error.NameTooLong;
        e0[r][x] = getLayerOpt(ckpt, &nb, prefix, li, key);
    };
    const affine = e0[0][1] != null and e0[0][2] != null and e0[1][1] != null;
    for (0..E) |e| for (names, 0..) |name, j| for ([_][]const u8{ "weight", "scales", "biases" }, 0..) |kind, x| {
        const key = std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.{s}", .{ moe_pfx, e, name, kind }) catch return error.NameTooLong;
        if (!affine) {
            if (x == 0) try requireElems(try getLayer(ckpt, &nb, prefix, li, key), ih);
            continue;
        }
        const t = (if (x == 0) try getLayer(ckpt, &nb, prefix, li, key) else getLayerOpt(ckpt, &nb, prefix, li, key)) orelse continue;
        const want = e0[j / 2][@min(x, 1)] orelse return error.InvalidCheckpoint;
        if (t.bytes.len != want.bytes.len) return error.InvalidCheckpoint;
    };
}

pub fn loadSwigluMoeLayer(
    w: *ModelWeights,
    ctx: *mtl.Context,
    c: ModelConfig,
    ckpt: *const st.Checkpoint,
    ts_ptr: ?*const tfq3_mod.Store,
    prefix: []const u8,
    li: usize,
    keep_bf16: bool,
) !SwigluMoeWeights {
    var nb: [160]u8 = undefined;
    var b1: [160]u8 = undefined;
    var b2: [160]u8 = undefined;
    const E = c.n_routed_experts;
    const H = c.hidden_size;
    const I = c.moe_intermediate_size;

    const moe_pfx: []const u8 = if (getLayerOpt(ckpt, &nb, prefix, li, "block_sparse_moe.gate.weight") != null)
        "block_sparse_moe."
    else if (getLayerOpt(ckpt, &nb, prefix, li, "feed_forward.gate.weight") != null)
        "feed_forward."
    else
        "mlp.";
    try checkRoutedSources(ckpt, prefix, li, moe_pfx, E, I, H);

    // 1. Router weights (+ optional e_score_correction_bias / expert_bias + optional shared_expert_gate)
    const gate_t = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}gate.weight", .{moe_pfx}) catch return error.NameTooLong);
    const bias_t = getLayerOpt(ckpt, &nb, prefix, li, "mlp.gate.e_score_correction_bias") orelse
        getLayerOpt(ckpt, &nb, prefix, li, "feed_forward.expert_bias");
    const sh_gate_t = getLayerOpt(ckpt, &nb, prefix, li, "mlp.shared_expert_gate.weight");

    var meta_bytes: usize = align64(gate_t.elemCount() * 2);
    if (bias_t) |bt| meta_bytes += align64(bt.elemCount() * 4);
    if (sh_gate_t) |sgt| meta_bytes += align64(sgt.elemCount() * 2);

    // Optional shared expert (Qwen3.5 MoE / DeepSeek-V3 / GLM)
    const sh_mod: ?[]const u8 = if (getLayerOpt(ckpt, &nb, prefix, li, "mlp.shared_expert.gate_proj.weight") != null)
        "mlp.shared_expert"
    else if (getLayerOpt(ckpt, &nb, prefix, li, "mlp.shared_experts.gate_proj.weight") != null)
        "mlp.shared_experts"
    else
        null;

    var sh_gu_srcs: [2]RawQuant = undefined;
    var sh_dn_srcs: [1]RawQuant = undefined;
    var sh_gu_bytes: usize = 0;
    var sh_dn_bytes: usize = 0;
    var sh_inter: usize = c.moe_shared_intermediate_size;
    if (sh_mod) |sm| {
        const g_sub = std.fmt.bufPrint(&b1, "{s}.gate_proj", .{sm}) catch return error.NameTooLong;
        const u_sub = std.fmt.bufPrint(&b2, "{s}.up_proj", .{sm}) catch return error.NameTooLong;
        var b3: [160]u8 = undefined;
        const g_t_peek = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b3, "{s}.gate_proj.weight", .{sm}) catch return error.NameTooLong);
        if (sh_inter == 0) sh_inter = g_t_peek.shape[0];
        sh_gu_srcs[0] = try getQuantLayer(ckpt, ts_ptr, &nb, prefix, li, g_sub, sh_inter, H);
        sh_gu_srcs[1] = try getQuantLayer(ckpt, ts_ptr, &nb, prefix, li, u_sub, sh_inter, H);
        const d_sub = std.fmt.bufPrint(&b1, "{s}.down_proj", .{sm}) catch return error.NameTooLong;
        sh_dn_srcs[0] = try getQuantLayer(ckpt, ts_ptr, &nb, prefix, li, d_sub, H, sh_inter);
        sh_gu_bytes = try measureLinear(&sh_gu_srcs, 2 * sh_inter, H, keep_bf16);
        sh_dn_bytes = try measureLinear(&sh_dn_srcs, H, sh_inter, keep_bf16);
    }

    const meta_buf = try allocTracked(w, ctx, meta_bytes + sh_gu_bytes + sh_dn_bytes);
    var moff: usize = 0;
    var out = SwigluMoeWeights{
        .gate_weight = try copyTensorAsBf16Into(meta_buf, &moff, gate_t),
        .gate_bias = if (bias_t) |bt| try copyAsF32(meta_buf, &moff, bt) else null,
        .gate_codes = meta_buf.view(0),
        .gate_scales = meta_buf.view(0),
        .gate_biases = meta_buf.view(0),
        .up_codes = meta_buf.view(0),
        .up_scales = meta_buf.view(0),
        .up_biases = meta_buf.view(0),
        .down_codes = meta_buf.view(0),
        .down_scales = meta_buf.view(0),
        .down_biases = meta_buf.view(0),
        .has_shared = (sh_mod != null),
        .shared_gate_vec = if (sh_gate_t) |sgt| try copyTensorAsBf16Into(meta_buf, &moff, sgt) else null,
    };
    if (sh_mod != null) {
        out.shared_gate_up = try packLinearInto(meta_buf, &moff, &sh_gu_srcs, 2 * sh_inter, H, keep_bf16);
        out.shared_down = try packLinearInto(meta_buf, &moff, &sh_dn_srcs, H, sh_inter, keep_bf16);
    }

    // 2. Routed experts — detect Layout A (3D switch_mlp), Layout B (3D fused gate_up_proj), or Layout C (per-expert)
    const sw_g_key = std.fmt.bufPrint(&nb, "{s}switch_mlp.gate_proj.weight", .{moe_pfx}) catch return error.NameTooLong;
    if (getLayerOpt(ckpt, &b1, prefix, li, sw_g_key)) |sw_gw| {
        const sw_uw = try getLayer(ckpt, &b1, prefix, li, std.fmt.bufPrint(&nb, "{s}switch_mlp.up_proj.weight", .{moe_pfx}) catch return error.NameTooLong);
        const sw_dw = try getLayer(ckpt, &b1, prefix, li, std.fmt.bufPrint(&nb, "{s}switch_mlp.down_proj.weight", .{moe_pfx}) catch return error.NameTooLong);
        const sw_gs = getLayerOpt(ckpt, &b1, prefix, li, std.fmt.bufPrint(&nb, "{s}switch_mlp.gate_proj.scales", .{moe_pfx}) catch return error.NameTooLong);
        const sw_gb = getLayerOpt(ckpt, &b1, prefix, li, std.fmt.bufPrint(&nb, "{s}switch_mlp.gate_proj.biases", .{moe_pfx}) catch return error.NameTooLong);
        const sw_us = getLayerOpt(ckpt, &b1, prefix, li, std.fmt.bufPrint(&nb, "{s}switch_mlp.up_proj.scales", .{moe_pfx}) catch return error.NameTooLong);
        const sw_ub = getLayerOpt(ckpt, &b1, prefix, li, std.fmt.bufPrint(&nb, "{s}switch_mlp.up_proj.biases", .{moe_pfx}) catch return error.NameTooLong);
        const sw_ds = getLayerOpt(ckpt, &b1, prefix, li, std.fmt.bufPrint(&nb, "{s}switch_mlp.down_proj.scales", .{moe_pfx}) catch return error.NameTooLong);
        const sw_db = getLayerOpt(ckpt, &b1, prefix, li, std.fmt.bufPrint(&nb, "{s}switch_mlp.down_proj.biases", .{moe_pfx}) catch return error.NameTooLong);

        if (sw_gs != null and sw_gb != null and sw_us != null and sw_ub != null and sw_ds != null and sw_db != null) {
            const gs_t = sw_gs.?;
            const groups = gs_t.shape[gs_t.rank - 1];
            const gs_u16: u16 = @intCast(H / groups);
            const words_per_row = sw_gw.bytes.len / (E * I * 4);
            const bits_u8: u8 = @intCast((words_per_row * 32) / H);
            const sbd = SbDType.fromSt(gs_t.dtype);

            if (bits_u8 == 4 and gs_u16 == 64 and sbd == .bf16 and I % qk_nt == 0 and H % qk_gs == 0 and H % qk_nt == 0 and I % qk_gs == 0) {
                const gu_stride = align64(QkMatrix.byteSize(I, H));
                const dn_stride = align64(QkMatrix.byteSize(H, I));
                const ebuf = try allocTracked(w, ctx, E * gu_stride * 2 + E * dn_stride);
                var eoff: usize = 0;
                out.storage = .qk4;
                out.gu_code_stride = gu_stride;
                out.dn_code_stride = dn_stride;
                out.gate_codes = ebuf.view(eoff);
                try packQkExperts(ebuf.ptr + eoff, sw_gw, sw_gs, sw_gb, E, I, H, gu_stride);
                eoff += E * gu_stride;
                out.up_codes = ebuf.view(eoff);
                try packQkExperts(ebuf.ptr + eoff, sw_uw, sw_us, sw_ub, E, I, H, gu_stride);
                eoff += E * gu_stride;
                out.down_codes = ebuf.view(eoff);
                try packQkExperts(ebuf.ptr + eoff, sw_dw, sw_ds, sw_db, E, H, I, dn_stride);
            } else {
                const total = align64(sw_gw.bytes.len) + align64(sw_gs.?.bytes.len) + align64(sw_gb.?.bytes.len) +
                    align64(sw_uw.bytes.len) + align64(sw_us.?.bytes.len) + align64(sw_ub.?.bytes.len) +
                    align64(sw_dw.bytes.len) + align64(sw_ds.?.bytes.len) + align64(sw_db.?.bytes.len);
                const ebuf = try allocTracked(w, ctx, total);
                var eoff: usize = 0;
                out.storage = .affine;
                out.bits = bits_u8;
                out.gs = gs_u16;
                out.sb_dtype = sbd;
                out.gu_code_stride = sw_gw.bytes.len / E;
                out.gu_sb_stride = sw_gs.?.bytes.len / E;
                out.dn_code_stride = sw_dw.bytes.len / E;
                out.dn_sb_stride = sw_ds.?.bytes.len / E;
                out.gate_codes = copyInto(ebuf, &eoff, sw_gw.bytes);
                out.gate_scales = copyInto(ebuf, &eoff, sw_gs.?.bytes);
                out.gate_biases = copyInto(ebuf, &eoff, sw_gb.?.bytes);
                out.up_codes = copyInto(ebuf, &eoff, sw_uw.bytes);
                out.up_scales = copyInto(ebuf, &eoff, sw_us.?.bytes);
                out.up_biases = copyInto(ebuf, &eoff, sw_ub.?.bytes);
                out.down_codes = copyInto(ebuf, &eoff, sw_dw.bytes);
                out.down_scales = copyInto(ebuf, &eoff, sw_ds.?.bytes);
                out.down_biases = copyInto(ebuf, &eoff, sw_db.?.bytes);
            }
            return out;
        } else {
            // Raw BF16/F16/F32 3D switch_mlp
            if (!keep_bf16 and sw_gw.dtype == .bf16 and I % qk_nt == 0 and H % qk_gs == 0 and H % qk_nt == 0 and I % qk_gs == 0) {
                const gu_stride = align64(QkMatrix.byteSize(I, H));
                const dn_stride = align64(QkMatrix.byteSize(H, I));
                const ebuf = try allocTracked(w, ctx, E * gu_stride * 2 + E * dn_stride);
                var eoff: usize = 0;
                out.storage = .qk4;
                out.gu_code_stride = gu_stride;
                out.dn_code_stride = dn_stride;
                out.gate_codes = ebuf.view(eoff);
                try packQkExperts(ebuf.ptr + eoff, sw_gw, null, null, E, I, H, gu_stride);
                eoff += E * gu_stride;
                out.up_codes = ebuf.view(eoff);
                try packQkExperts(ebuf.ptr + eoff, sw_uw, null, null, E, I, H, gu_stride);
                eoff += E * gu_stride;
                out.down_codes = ebuf.view(eoff);
                try packQkExperts(ebuf.ptr + eoff, sw_dw, null, null, E, H, I, dn_stride);
            } else {
                const gu_bytes = E * I * H * 2;
                const dn_bytes = E * H * I * 2;
                const ebuf = try allocTracked(w, ctx, align64(gu_bytes) * 2 + align64(dn_bytes));
                var eoff: usize = 0;
                out.storage = .bf16;
                out.gu_code_stride = I * H * 2;
                out.dn_code_stride = H * I * 2;
                out.gate_codes = try copyTensorAsBf16Into(ebuf, &eoff, sw_gw);
                out.up_codes = try copyTensorAsBf16Into(ebuf, &eoff, sw_uw);
                out.down_codes = try copyTensorAsBf16Into(ebuf, &eoff, sw_dw);
            }
            return out;
        }
    }

    // Layout B: HF Qwen3.5 MoE fused 3D `mlp.experts.gate_up_proj` [E, 2*I, H] + `mlp.experts.down_proj` [E, H, I]
    if (getLayerOpt(ckpt, &nb, prefix, li, "mlp.experts.gate_up_proj")) |gu_3d| {
        const dn_3d = try getLayer(ckpt, &b1, prefix, li, "mlp.experts.down_proj");
        const elem_b: usize = if (gu_3d.dtype == .f32) 4 else 2;
        const single_gu_src = I * H * elem_b;
        const single_dn_src = H * I * elem_b;
        const gu_bytes = E * I * H * 2;
        const dn_bytes = E * H * I * 2;
        const ebuf = try allocTracked(w, ctx, align64(gu_bytes) * 2 + align64(dn_bytes));
        const g_off: usize = 0;
        const u_off: usize = align64(gu_bytes);
        const d_off: usize = u_off + align64(gu_bytes);
        for (0..E) |e| {
            var gt = gu_3d;
            gt.bytes = gu_3d.bytes[e * 2 * single_gu_src ..][0..single_gu_src];
            gt.shape = .{ I, H, 0, 0, 0, 0 };
            gt.rank = 2;
            try copyRawAsBf16(ebuf.ptr + g_off + e * I * H * 2, gt);

            var ut = gu_3d;
            ut.bytes = gu_3d.bytes[(e * 2 + 1) * single_gu_src ..][0..single_gu_src];
            ut.shape = .{ I, H, 0, 0, 0, 0 };
            ut.rank = 2;
            try copyRawAsBf16(ebuf.ptr + u_off + e * I * H * 2, ut);

            var dt = dn_3d;
            dt.bytes = dn_3d.bytes[e * single_dn_src ..][0..single_dn_src];
            dt.shape = .{ H, I, 0, 0, 0, 0 };
            dt.rank = 2;
            try copyRawAsBf16(ebuf.ptr + d_off + e * H * I * 2, dt);
        }
        out.storage = .bf16;
        out.gu_code_stride = I * H * 2;
        out.dn_code_stride = H * I * 2;
        out.gate_codes = ebuf.view(g_off);
        out.up_codes = ebuf.view(u_off);
        out.down_codes = ebuf.view(d_off);
        return out;
    }

    // Layout C: Per-expert tensors (`mlp.experts.{e}.{gate_proj,up_proj,down_proj}` or Mixtral/LFM2 `*.experts.{e}.{w1,w3,w2}`)
    const is_mixtral_names = (getLayerOpt(ckpt, &nb, prefix, li, "block_sparse_moe.experts.0.w1.weight") != null) or
        (getLayerOpt(ckpt, &nb, prefix, li, "feed_forward.experts.0.w1.weight") != null);
    const g_name: []const u8 = if (is_mixtral_names) "w1" else "gate_proj";
    const u_name: []const u8 = if (is_mixtral_names) "w3" else "up_proj";
    const d_name: []const u8 = if (is_mixtral_names) "w2" else "down_proj";

    const e0_g_w = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.0.{s}.weight", .{ moe_pfx, g_name }) catch return error.NameTooLong);
    const e0_g_s = getLayerOpt(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.0.{s}.scales", .{ moe_pfx, g_name }) catch return error.NameTooLong);
    const e0_g_b = getLayerOpt(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.0.{s}.biases", .{ moe_pfx, g_name }) catch return error.NameTooLong);
    const e0_d_w = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.0.{s}.weight", .{ moe_pfx, d_name }) catch return error.NameTooLong);
    const e0_d_s = getLayerOpt(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.0.{s}.scales", .{ moe_pfx, d_name }) catch return error.NameTooLong);

    if (e0_g_s != null and e0_g_b != null and e0_d_s != null) {
        const gs_t = e0_g_s.?;
        const groups = gs_t.shape[gs_t.rank - 1];
        const gs_u16: u16 = @intCast(H / groups);
        const words_per_row = e0_g_w.bytes.len / (I * 4);
        const bits_u8: u8 = @intCast((words_per_row * 32) / H);
        const sbd = SbDType.fromSt(gs_t.dtype);

        if (bits_u8 == 4 and gs_u16 == 64 and sbd == .bf16 and I % qk_nt == 0 and H % qk_gs == 0 and H % qk_nt == 0 and I % qk_gs == 0) {
            const gu_stride = align64(QkMatrix.byteSize(I, H));
            const dn_stride = align64(QkMatrix.byteSize(H, I));
            const ebuf = try allocTracked(w, ctx, E * gu_stride * 2 + E * dn_stride);
            const g_base: usize = 0;
            const u_base: usize = E * gu_stride;
            const d_base: usize = u_base + E * gu_stride;
            for (0..E) |e| {
                const gw = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.weight", .{ moe_pfx, e, g_name }) catch return error.NameTooLong);
                const gs = getLayerOpt(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.scales", .{ moe_pfx, e, g_name }) catch return error.NameTooLong);
                const gb = getLayerOpt(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.biases", .{ moe_pfx, e, g_name }) catch return error.NameTooLong);
                try packQkConcat(ebuf.ptr + g_base + e * gu_stride, &.{.{ .w = gw, .s = gs, .b = gb, .n = I }}, I, H);

                const uw = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.weight", .{ moe_pfx, e, u_name }) catch return error.NameTooLong);
                const us = getLayerOpt(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.scales", .{ moe_pfx, e, u_name }) catch return error.NameTooLong);
                const ub = getLayerOpt(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.biases", .{ moe_pfx, e, u_name }) catch return error.NameTooLong);
                try packQkConcat(ebuf.ptr + u_base + e * gu_stride, &.{.{ .w = uw, .s = us, .b = ub, .n = I }}, I, H);

                const dw = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.weight", .{ moe_pfx, e, d_name }) catch return error.NameTooLong);
                const ds = getLayerOpt(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.scales", .{ moe_pfx, e, d_name }) catch return error.NameTooLong);
                const db = getLayerOpt(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.biases", .{ moe_pfx, e, d_name }) catch return error.NameTooLong);
                try packQkConcat(ebuf.ptr + d_base + e * dn_stride, &.{.{ .w = dw, .s = ds, .b = db, .n = H }}, H, I);
            }
            out.storage = .qk4;
            out.gu_code_stride = gu_stride;
            out.dn_code_stride = dn_stride;
            out.gate_codes = ebuf.view(g_base);
            out.up_codes = ebuf.view(u_base);
            out.down_codes = ebuf.view(d_base);
        } else {
            const gu_cs = e0_g_w.bytes.len;
            const gu_ss = e0_g_s.?.bytes.len;
            const dn_cs = e0_d_w.bytes.len;
            const dn_ss = e0_d_s.?.bytes.len;
            const total = align64(E * gu_cs) * 2 + align64(E * gu_ss) * 4 + align64(E * dn_cs) + align64(E * dn_ss) * 2;
            const ebuf = try allocTracked(w, ctx, total);
            var eoff: usize = 0;
            const gc_off = eoff;
            eoff += align64(E * gu_cs);
            const gs_off = eoff;
            eoff += align64(E * gu_ss);
            const gb_off = eoff;
            eoff += align64(E * gu_ss);
            const uc_off = eoff;
            eoff += align64(E * gu_cs);
            const us_off = eoff;
            eoff += align64(E * gu_ss);
            const ub_off = eoff;
            eoff += align64(E * gu_ss);
            const dc_off = eoff;
            eoff += align64(E * dn_cs);
            const ds_off = eoff;
            eoff += align64(E * dn_ss);
            const db_off = eoff;

            for (0..E) |e| {
                const gw = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.weight", .{ moe_pfx, e, g_name }) catch return error.NameTooLong);
                const gs = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.scales", .{ moe_pfx, e, g_name }) catch return error.NameTooLong);
                const gb = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.biases", .{ moe_pfx, e, g_name }) catch return error.NameTooLong);
                @memcpy(ebuf.ptr[gc_off + e * gu_cs ..][0..gu_cs], gw.bytes);
                @memcpy(ebuf.ptr[gs_off + e * gu_ss ..][0..gu_ss], gs.bytes);
                @memcpy(ebuf.ptr[gb_off + e * gu_ss ..][0..gu_ss], gb.bytes);

                const uw = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.weight", .{ moe_pfx, e, u_name }) catch return error.NameTooLong);
                const us = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.scales", .{ moe_pfx, e, u_name }) catch return error.NameTooLong);
                const ub = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.biases", .{ moe_pfx, e, u_name }) catch return error.NameTooLong);
                @memcpy(ebuf.ptr[uc_off + e * gu_cs ..][0..gu_cs], uw.bytes);
                @memcpy(ebuf.ptr[us_off + e * gu_ss ..][0..gu_ss], us.bytes);
                @memcpy(ebuf.ptr[ub_off + e * gu_ss ..][0..gu_ss], ub.bytes);

                const dw = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.weight", .{ moe_pfx, e, d_name }) catch return error.NameTooLong);
                const ds = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.scales", .{ moe_pfx, e, d_name }) catch return error.NameTooLong);
                const db = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.biases", .{ moe_pfx, e, d_name }) catch return error.NameTooLong);
                @memcpy(ebuf.ptr[dc_off + e * dn_cs ..][0..dn_cs], dw.bytes);
                @memcpy(ebuf.ptr[ds_off + e * dn_ss ..][0..dn_ss], ds.bytes);
                @memcpy(ebuf.ptr[db_off + e * dn_ss ..][0..dn_ss], db.bytes);
            }
            out.storage = .affine;
            out.bits = bits_u8;
            out.gs = gs_u16;
            out.sb_dtype = sbd;
            out.gu_code_stride = gu_cs;
            out.gu_sb_stride = gu_ss;
            out.dn_code_stride = dn_cs;
            out.dn_sb_stride = dn_ss;
            out.gate_codes = ebuf.view(gc_off);
            out.gate_scales = ebuf.view(gs_off);
            out.gate_biases = ebuf.view(gb_off);
            out.up_codes = ebuf.view(uc_off);
            out.up_scales = ebuf.view(us_off);
            out.up_biases = ebuf.view(ub_off);
            out.down_codes = ebuf.view(dc_off);
            out.down_scales = ebuf.view(ds_off);
            out.down_biases = ebuf.view(db_off);
        }
        return out;
    }

    // Raw BF16/F16/F32 per-expert weights
    if (!keep_bf16 and e0_g_w.dtype == .bf16 and I % qk_nt == 0 and H % qk_gs == 0 and H % qk_nt == 0 and I % qk_gs == 0) {
        const gu_stride = align64(QkMatrix.byteSize(I, H));
        const dn_stride = align64(QkMatrix.byteSize(H, I));
        const ebuf = try allocTracked(w, ctx, E * gu_stride * 2 + E * dn_stride);
        const g_base: usize = 0;
        const u_base: usize = E * gu_stride;
        const d_base: usize = u_base + E * gu_stride;
        for (0..E) |e| {
            const gw = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.weight", .{ moe_pfx, e, g_name }) catch return error.NameTooLong);
            try packQkConcat(ebuf.ptr + g_base + e * gu_stride, &.{.{ .w = gw, .s = null, .b = null, .n = I }}, I, H);
            const uw = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.weight", .{ moe_pfx, e, u_name }) catch return error.NameTooLong);
            try packQkConcat(ebuf.ptr + u_base + e * gu_stride, &.{.{ .w = uw, .s = null, .b = null, .n = I }}, I, H);
            const dw = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.weight", .{ moe_pfx, e, d_name }) catch return error.NameTooLong);
            try packQkConcat(ebuf.ptr + d_base + e * dn_stride, &.{.{ .w = dw, .s = null, .b = null, .n = H }}, H, I);
        }
        out.storage = .qk4;
        out.gu_code_stride = gu_stride;
        out.dn_code_stride = dn_stride;
        out.gate_codes = ebuf.view(g_base);
        out.up_codes = ebuf.view(u_base);
        out.down_codes = ebuf.view(d_base);
    } else {
        const gu_s = I * H * 2;
        const dn_s = H * I * 2;
        const ebuf = try allocTracked(w, ctx, align64(E * gu_s) * 2 + align64(E * dn_s));
        const g_base: usize = 0;
        const u_base: usize = align64(E * gu_s);
        const d_base: usize = u_base + align64(E * gu_s);
        for (0..E) |e| {
            const gw = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.weight", .{ moe_pfx, e, g_name }) catch return error.NameTooLong);
            try copyRawAsBf16(ebuf.ptr + g_base + e * gu_s, gw);
            const uw = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.weight", .{ moe_pfx, e, u_name }) catch return error.NameTooLong);
            try copyRawAsBf16(ebuf.ptr + u_base + e * gu_s, uw);
            const dw = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.weight", .{ moe_pfx, e, d_name }) catch return error.NameTooLong);
            try copyRawAsBf16(ebuf.ptr + d_base + e * dn_s, dw);
        }
        out.storage = .bf16;
        out.gu_code_stride = gu_s;
        out.dn_code_stride = dn_s;
        out.gate_codes = ebuf.view(g_base);
        out.up_codes = ebuf.view(u_base);
        out.down_codes = ebuf.view(d_base);
    }
    return out;
}

const test_raw: [512]u8 = @splat(0);

fn putTest(ck: *st.Checkpoint, key: []const u8, dt: st.DType, shape: []const usize) !void {
    var t: st.Tensor = .{ .bytes = undefined, .dtype = dt, .rank = shape.len };
    var n: usize = dt.byteSize();
    for (shape, 0..) |d, i| {
        t.shape[i] = d;
        n *= d;
    }
    t.bytes = test_raw[0..n];
    try ck.tensors.put(ck.a, key, t);
}

/// Router plus one valid E=2, I=4, H=8 layout: 0 stacked 3D, 1 fused 3D, 2 per-expert raw, 3 per-expert affine.
fn putTestLayout(ck: *st.Checkpoint, layout: u8) !void {
    ck.tensors.clearRetainingCapacity();
    try putTest(ck, "m.layers.0.mlp.gate.weight", .bf16, &.{ 2, 8 });
    if (layout == 0) inline for (.{ "gate_proj", "up_proj", "down_proj" }, .{ 4, 4, 8 }) |p, n| try putTest(ck, "m.layers.0.mlp.switch_mlp." ++ p ++ ".weight", .bf16, &.{ 2, n, 12 - n });
    if (layout == 1) inline for (.{ "gate_up_proj", "down_proj" }, .{ 8, 4 }) |p, k| try putTest(ck, "m.layers.0.mlp.experts." ++ p, .bf16, &.{ 2, 8, k });
    if (layout >= 2) inline for (.{ "0.", "1." }) |e| inline for (.{ "gate_proj", "up_proj", "down_proj" }) |p| {
        const key = "m.layers.0.mlp.experts." ++ e ++ p;
        const rows: usize = if (comptime std.mem.eql(u8, p, "down_proj")) 8 else 4;
        if (layout == 2) try putTest(ck, key ++ ".weight", .bf16, &.{ rows, 12 - rows });
        if (layout == 3) inline for (.{ ".weight", ".scales", ".biases" }, .{ .u32, .bf16, .bf16 }) |kind, dt| try putTest(ck, key ++ kind, dt, &.{ rows, 1 });
    };
}

test "loadSwigluMoeLayer refuses routed expert sources that do not fill their slots before it allocates" {
    var ck: st.Checkpoint = .{ .a = std.testing.allocator };
    defer ck.tensors.deinit(ck.a);
    const c: ModelConfig = .{ .hidden_size = 8, .intermediate_size = 4, .num_layers = 1, .vocab_size = 8, .num_heads = 1, .num_kv_heads = 1, .head_dim = 8, .rms_eps = 1e-6, .rope_dims = 8, .rope_theta = 1e4, .n_routed_experts = 2, .moe_intermediate_size = 4 };
    const Bad = struct { layout: u8, key: []const u8, dt: st.DType = .bf16, shape: []const usize };
    const bad = [_]Bad{
        .{ .layout = 0, .key = "m.layers.0.mlp.switch_mlp.up_proj.weight", .shape = &.{ 2, 5, 8 } },
        .{ .layout = 0, .key = "m.layers.0.mlp.switch_mlp.down_proj.weight", .shape = &.{ 2, 8, 3 } },
        .{ .layout = 1, .key = "m.layers.0.mlp.experts.gate_up_proj", .shape = &.{ 2, 6, 8 } },
        .{ .layout = 1, .key = "m.layers.0.mlp.experts.down_proj", .dt = .f32, .shape = &.{ 2, 8, 4 } },
        .{ .layout = 1, .key = "m.layers.0.mlp.experts.gate_up_proj", .dt = .u32, .shape = &.{ 2, 8, 8 } },
        .{ .layout = 2, .key = "m.layers.0.mlp.experts.1.up_proj.weight", .shape = &.{ 4, 9 } },
        .{ .layout = 2, .key = "m.layers.0.mlp.experts.1.down_proj.weight", .dt = .f32, .shape = &.{ 8, 5 } },
        .{ .layout = 3, .key = "m.layers.0.mlp.experts.1.gate_proj.weight", .dt = .u32, .shape = &.{ 4, 2 } },
        .{ .layout = 3, .key = "m.layers.0.mlp.experts.1.down_proj.biases", .shape = &.{ 8, 2 } },
    };
    for (bad) |b| {
        try putTestLayout(&ck, b.layout);
        try putTest(&ck, b.key, b.dt, b.shape);
        try std.testing.expectError(error.InvalidCheckpoint, loadSwigluMoeLayer(undefined, undefined, c, &ck, null, "m.", 0, true));
    }
}

test "checkRoutedSources accepts every valid routed expert layout" {
    var ck: st.Checkpoint = .{ .a = std.testing.allocator };
    defer ck.tensors.deinit(ck.a);
    for (0..4) |layout| {
        try putTestLayout(&ck, @intCast(layout));
        try checkRoutedSources(&ck, "m.", 0, "mlp.", 2, 4, 8);
    }
}
