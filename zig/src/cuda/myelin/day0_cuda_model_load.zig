//! Per-layer GPU weight loaders for Day-0 CUDA: attention, GatedDeltaNet, dense MLP, and MoE expert banks.
const std = @import("std");
const Driver = @import("../driver.zig").Driver;
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;
const admit = @import("day0_cuda_admit.zig");
const st = @import("day0_cuda_safetensors.zig");
const dm = @import("day0_cuda_model.zig");
const Allocator = std.mem.Allocator;

pub fn findAny(shards: *const st.ShardSet, name: []const u8) ?*const st.TensorInfo {
    if (shards.find(name)) |t| return t;
    const want = admit.canonicalName(name);
    for (shards.tensors.items) |*t| {
        if (std.mem.eql(u8, admit.canonicalName(t.name), want)) return t;
    }
    return null;
}

pub fn uploadSlice(d: *const Driver, bytes: []const u8, total: *u64) !DeviceBuffer {
    var buf = try DeviceBuffer.alloc(d, @max(bytes.len, 16));
    errdefer buf.free();
    if (bytes.len > 0) try buf.upload(0, bytes);
    total.* += bytes.len;
    return buf;
}

pub fn loadBf16Buf(gpa: Allocator, io: std.Io, d: *const Driver, shards: *const st.ShardSet, info: *const st.TensorInfo, rows: u64, cols: u64, total: *u64) !DeviceBuffer {
    const h = try shards.loadBf16Rows(gpa, io, info, 0, rows, cols);
    defer gpa.free(h);
    return uploadSlice(d, std.mem.sliceAsBytes(h), total);
}

pub fn loadLinear(gpa: Allocator, io: std.Io, d: *const Driver, shards: *const st.ShardSet, prefix: []const u8, out_dim: u32, in_dim: u32, total: *u64) !dm.LinearWeight {
    return loadLinearSlice(gpa, io, d, shards, prefix, 0, out_dim, in_dim, total);
}

pub fn loadLinearSlice(gpa: Allocator, io: std.Io, d: *const Driver, shards: *const st.ShardSet, prefix: []const u8, row_start: u32, out_dim: u32, in_dim: u32, total: *u64) !dm.LinearWeight {
    var nb: [160]u8 = undefined;
    const w_name = try std.fmt.bufPrint(&nb, "{s}.weight", .{prefix});
    const w_info = findAny(shards, w_name) orelse return error.MissingWeight;
    var bias_buf: ?DeviceBuffer = null;
    errdefer if (bias_buf) |*b| b.free();
    var bb: [160]u8 = undefined;
    if (findAny(shards, try std.fmt.bufPrint(&bb, "{s}.bias", .{prefix}))) |b_info| {
        const bh = try shards.loadBf16Rows(gpa, io, b_info, row_start, out_dim, 1);
        defer gpa.free(bh);
        bias_buf = try uploadSlice(d, std.mem.sliceAsBytes(bh), total);
    }
    if (w_info.dtype == .u32) {
        var sb: [160]u8 = undefined;
        var zb: [160]u8 = undefined;
        const s_info = findAny(shards, try std.fmt.bufPrint(&sb, "{s}.scales", .{prefix})) orelse return error.MissingWeight;
        const z_info = findAny(shards, try std.fmt.bufPrint(&zb, "{s}.biases", .{prefix})) orelse return error.MissingWeight;
        const ng: u32 = @intCast(s_info.shape[1]);
        const group: u16 = @intCast(in_dim / @max(ng, 1));
        const nw: u32 = @intCast(w_info.shape[1]);
        const bits: u8 = @intCast((@as(u64, nw) * 32) / in_dim);
        const raw_w = try gpa.alloc(u8, @as(usize, out_dim) * nw * 4);
        defer gpa.free(raw_w);
        try shards.readRange(io, w_info, @as(u64, row_start) * nw * 4, raw_w);
        var w_dev = try uploadSlice(d, raw_w, total);
        errdefer w_dev.free();
        const sh = try shards.loadBf16Rows(gpa, io, s_info, row_start, out_dim, ng);
        defer gpa.free(sh);
        var s_dev = try uploadSlice(d, std.mem.sliceAsBytes(sh), total);
        errdefer s_dev.free();
        const zh = try shards.loadBf16Rows(gpa, io, z_info, row_start, out_dim, ng);
        defer gpa.free(zh);
        const z_dev = try uploadSlice(d, std.mem.sliceAsBytes(zh), total);
        return .{ .w = w_dev, .scales = s_dev, .biases = z_dev, .bias = bias_buf, .out_dim = out_dim, .in_dim = in_dim, .bits = bits, .group = group };
    }
    const wh = try shards.loadBf16Rows(gpa, io, w_info, row_start, out_dim, in_dim);
    defer gpa.free(wh);
    const w_dev = try uploadSlice(d, std.mem.sliceAsBytes(wh), total);
    return .{ .w = w_dev, .bias = bias_buf, .out_dim = out_dim, .in_dim = in_dim };
}

pub fn loadLayer(gpa: Allocator, io: std.Io, d: *const Driver, shards: *const st.ShardSet, cfg: admit.Config, li: usize, attn_cnt: *u32, lin_cnt: *u32, total: *u64) !dm.LayerWeights {
    var pb: [160]u8 = undefined;
    var lw: dm.LayerWeights = .{};
    errdefer lw.deinit();
    if (findAny(shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.input_layernorm.weight", .{li}))) |in_w| {
        lw.in_norm = try loadBf16Buf(gpa, io, d, shards, in_w, 1, cfg.hidden, total);
    }
    if (findAny(shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.input_layernorm.bias", .{li}))) |bi| lw.in_norm_b = try loadBf16Buf(gpa, io, d, shards, bi, 1, cfg.hidden, total);
    if (findAny(shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.post_attention_layernorm.weight", .{li}))) |wi| lw.post_attn_norm = try loadBf16Buf(gpa, io, d, shards, wi, 1, cfg.hidden, total);
    if (findAny(shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.post_attention_layernorm.bias", .{li}))) |bi| lw.post_attn_norm_b = try loadBf16Buf(gpa, io, d, shards, bi, 1, cfg.hidden, total);
    if (findAny(shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.pre_feedforward_layernorm.weight", .{li}))) |wi| lw.pre_ff_norm = try loadBf16Buf(gpa, io, d, shards, wi, 1, cfg.hidden, total);
    if (findAny(shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.pre_feedforward_layernorm.bias", .{li}))) |bi| lw.pre_ff_norm_b = try loadBf16Buf(gpa, io, d, shards, bi, 1, cfg.hidden, total);
    if (findAny(shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.post_feedforward_layernorm.weight", .{li}))) |wi| lw.post_ff_norm = try loadBf16Buf(gpa, io, d, shards, wi, 1, cfg.hidden, total);
    if (findAny(shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.post_feedforward_layernorm.bias", .{li}))) |bi| lw.post_ff_norm_b = try loadBf16Buf(gpa, io, d, shards, bi, 1, cfg.hidden, total);

    if (cfg.layerKind(li) == .linear_attention) {
        lw.linear_idx = lin_cnt.*;
        lin_cnt.* += 1;
        lw.deltanet = try loadDeltaNet(gpa, io, d, shards, cfg, li, total);
    } else {
        lw.attn_idx = attn_cnt.*;
        attn_cnt.* += 1;
        lw.attn = try loadAttn(gpa, io, d, shards, cfg, li, total);
    }
    if (cfg.isMoeLayer(li)) {
        lw.moe = try loadMoe(gpa, io, d, shards, cfg, li, total);
    } else {
        lw.dense_mlp = try loadDenseMlp(gpa, io, d, shards, cfg, li, total);
    }
    return lw;
}

fn loadAttn(gpa: Allocator, io: std.Io, d: *const Driver, shards: *const st.ShardSet, cfg: admit.Config, li: usize, total: *u64) !dm.AttnWeights {
    var pb: [160]u8 = undefined;
    const q_dim = cfg.heads * cfg.head_dim;
    const kv_dim = cfg.kv_heads * cfg.head_dim;
    const q_out: u32 = if (cfg.attn_output_gate) 2 * q_dim else q_dim;
    const fused_qkv = findAny(shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.self_attn.qkv_proj.weight", .{li})) != null;
    var q_proj = if (fused_qkv)
        try loadLinearSlice(gpa, io, d, shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.self_attn.qkv_proj", .{li}), 0, q_out, cfg.hidden, total)
    else
        try loadLinear(gpa, io, d, shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.self_attn.q_proj", .{li}), q_out, cfg.hidden, total);
    errdefer q_proj.deinit();
    var k_proj = if (fused_qkv)
        try loadLinearSlice(gpa, io, d, shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.self_attn.qkv_proj", .{li}), q_out, kv_dim, cfg.hidden, total)
    else
        try loadLinear(gpa, io, d, shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.self_attn.k_proj", .{li}), kv_dim, cfg.hidden, total);
    errdefer k_proj.deinit();
    var v_proj = if (fused_qkv)
        try loadLinearSlice(gpa, io, d, shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.self_attn.qkv_proj", .{li}), q_out + kv_dim, kv_dim, cfg.hidden, total)
    else
        try loadLinear(gpa, io, d, shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.self_attn.v_proj", .{li}), kv_dim, cfg.hidden, total);
    errdefer v_proj.deinit();
    var o_proj = try loadLinear(gpa, io, d, shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.self_attn.o_proj", .{li}), cfg.hidden, q_dim, total);
    errdefer o_proj.deinit();

    var gate_proj: ?dm.LinearWeight = null;
    var gate_mode: u32 = 0;
    if (findAny(shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.self_attn.gate_proj.weight", .{li}))) |gi| {
        const g_out: u32 = @intCast(gi.shape[0]);
        gate_mode = if (g_out == q_dim) 1 else 2;
        gate_proj = try loadLinear(gpa, io, d, shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.self_attn.gate_proj", .{li}), g_out, cfg.hidden, total);
    }
    errdefer if (gate_proj) |*g| g.deinit();

    var q_norm: ?DeviceBuffer = null;
    var k_norm: ?DeviceBuffer = null;
    var full_qk = false;
    if (findAttnNormWeight(shards, li, true)) |qn| {
        full_qk = qn.shape[0] == q_dim;
        q_norm = try loadBf16Buf(gpa, io, d, shards, qn, 1, qn.shape[0], total);
    }
    errdefer if (q_norm) |*b| b.free();
    if (findAttnNormWeight(shards, li, false)) |kn| {
        k_norm = try loadBf16Buf(gpa, io, d, shards, kn, 1, kn.shape[0], total);
    }
    return .{ .q_proj = q_proj, .k_proj = k_proj, .v_proj = v_proj, .o_proj = o_proj, .gate_proj = gate_proj, .gate_mode = gate_mode, .q_norm = q_norm, .k_norm = k_norm, .qk_norm_full = full_qk };
}

/// Finds `self_attn.{q,k}_norm.weight` or `self_attn.{q,k}_layernorm.weight` for layer `li`.
pub fn findAttnNormWeight(shards: *const st.ShardSet, li: usize, is_q: bool) ?*const st.TensorInfo {
    var pb: [160]u8 = undefined;
    const p1 = if (is_q) "q_norm" else "k_norm";
    const p2 = if (is_q) "q_layernorm" else "k_layernorm";
    if (findAny(shards, std.fmt.bufPrint(&pb, "model.layers.{d}.self_attn.{s}.weight", .{ li, p1 }) catch return null)) |t| return t;
    return findAny(shards, std.fmt.bufPrint(&pb, "model.layers.{d}.self_attn.{s}.weight", .{ li, p2 }) catch return null);
}

fn loadDeltaNet(gpa: Allocator, io: std.Io, d: *const Driver, shards: *const st.ShardSet, cfg: admit.Config, li: usize, total: *u64) !dm.DeltaNetWeights {
    const la = cfg.linear_attn orelse return error.MissingConfig;
    const conv_dim = 2 * la.key_heads * la.key_dim + la.val_heads * la.val_dim;
    const val_dim = la.val_heads * la.val_dim;
    var pb: [160]u8 = undefined;
    var qkv = try loadLinear(gpa, io, d, shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.linear_attn.in_proj_qkv", .{li}), conv_dim, cfg.hidden, total);
    errdefer qkv.deinit();
    var z = try loadLinear(gpa, io, d, shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.linear_attn.in_proj_z", .{li}), val_dim, cfg.hidden, total);
    errdefer z.deinit();
    const fused_ba = findAny(shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.linear_attn.in_proj_ba.weight", .{li})) != null;
    var a_p = if (fused_ba)
        try loadLinearSlice(gpa, io, d, shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.linear_attn.in_proj_ba", .{li}), la.val_heads, la.val_heads, cfg.hidden, total)
    else
        try loadLinear(gpa, io, d, shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.linear_attn.in_proj_a", .{li}), la.val_heads, cfg.hidden, total);
    errdefer a_p.deinit();
    var b_p = if (fused_ba)
        try loadLinearSlice(gpa, io, d, shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.linear_attn.in_proj_ba", .{li}), 0, la.val_heads, cfg.hidden, total)
    else
        try loadLinear(gpa, io, d, shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.linear_attn.in_proj_b", .{li}), la.val_heads, cfg.hidden, total);
    errdefer b_p.deinit();
    const cw_info = findAny(shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.linear_attn.conv1d.weight", .{li})) orelse return error.MissingWeight;
    var conv_w = try loadBf16Buf(gpa, io, d, shards, cw_info, conv_dim, la.conv_kernel, total);
    errdefer conv_w.free();
    var conv_b: ?DeviceBuffer = if (findAny(shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.linear_attn.conv1d.bias", .{li}))) |cb|
        try loadBf16Buf(gpa, io, d, shards, cb, 1, conv_dim, total)
    else
        null;
    errdefer if (conv_b) |*b| b.free();
    const al_h = try shards.loadF32(gpa, io, findAny(shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.linear_attn.A_log", .{li})) orelse return error.MissingWeight);
    defer gpa.free(al_h);
    var a_log = try uploadSlice(d, std.mem.sliceAsBytes(al_h), total);
    errdefer a_log.free();
    const dt_h = try shards.loadF32(gpa, io, findAny(shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.linear_attn.dt_bias", .{li})) orelse return error.MissingWeight);
    defer gpa.free(dt_h);
    var dt_bias = try uploadSlice(d, std.mem.sliceAsBytes(dt_h), total);
    errdefer dt_bias.free();
    const nw_info = findAny(shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.linear_attn.norm.weight", .{li})) orelse return error.MissingWeight;
    var norm_w = try loadBf16Buf(gpa, io, d, shards, nw_info, 1, la.val_dim, total);
    errdefer norm_w.free();
    const out_p = try loadLinear(gpa, io, d, shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.linear_attn.out_proj", .{li}), cfg.hidden, val_dim, total);
    return .{ .in_proj_qkv = qkv, .in_proj_z = z, .in_proj_a = a_p, .in_proj_b = b_p, .conv_w = conv_w, .conv_b = conv_b, .a_log = a_log, .dt_bias = dt_bias, .norm_w = norm_w, .out_proj = out_p };
}

fn loadDenseMlp(gpa: Allocator, io: std.Io, d: *const Driver, shards: *const st.ShardSet, cfg: admit.Config, li: usize, total: *u64) !dm.DenseMlpWeights {
    var pb: [160]u8 = undefined;
    const fused = findAny(shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.mlp.gate_up_proj.weight", .{li})) != null;
    var gate = if (fused)
        try loadLinearSlice(gpa, io, d, shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.mlp.gate_up_proj", .{li}), 0, cfg.intermediate, cfg.hidden, total)
    else
        try loadLinear(gpa, io, d, shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.mlp.gate_proj", .{li}), cfg.intermediate, cfg.hidden, total);
    errdefer gate.deinit();
    var up = if (fused)
        try loadLinearSlice(gpa, io, d, shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.mlp.gate_up_proj", .{li}), cfg.intermediate, cfg.intermediate, cfg.hidden, total)
    else
        try loadLinear(gpa, io, d, shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.mlp.up_proj", .{li}), cfg.intermediate, cfg.hidden, total);
    errdefer up.deinit();
    const down = try loadLinear(gpa, io, d, shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.mlp.down_proj", .{li}), cfg.hidden, cfg.intermediate, total);
    return .{ .gate = gate, .up = up, .down = down };
}

pub const MoeNaming = struct {
    router_prefix: []const u8,
    experts_prefix: []const u8,
    gate_name: []const u8,
    up_name: []const u8,
    down_name: []const u8,
    shared_prefix: ?[]const u8,
};

/// Resolves HF MoE (`mlp.*`) vs Mixtral (`block_sparse_moe.*`) and singular/plural shared-expert prefixes.
pub fn resolveMoeNaming(shards: *const st.ShardSet, li: usize) MoeNaming {
    var pb: [160]u8 = undefined;
    const is_mixtral = findAny(shards, std.fmt.bufPrint(&pb, "model.layers.{d}.mlp.gate.weight", .{li}) catch "") == null and
        findAny(shards, std.fmt.bufPrint(&pb, "model.layers.{d}.block_sparse_moe.gate.weight", .{li}) catch "") != null;
    const has_singular = findAny(shards, std.fmt.bufPrint(&pb, "model.layers.{d}.mlp.shared_expert.gate_proj.weight", .{li}) catch "") != null;
    const has_plural = !has_singular and findAny(shards, std.fmt.bufPrint(&pb, "model.layers.{d}.mlp.shared_experts.gate_proj.weight", .{li}) catch "") != null;
    return .{
        .router_prefix = if (is_mixtral) "block_sparse_moe.gate" else "mlp.gate",
        .experts_prefix = if (is_mixtral) "block_sparse_moe.experts" else "mlp.experts",
        .gate_name = if (is_mixtral) "w1" else "gate_proj",
        .up_name = if (is_mixtral) "w3" else "up_proj",
        .down_name = if (is_mixtral) "w2" else "down_proj",
        .shared_prefix = if (has_singular) "mlp.shared_expert" else if (has_plural) "mlp.shared_experts" else null,
    };
}

fn loadMoe(gpa: Allocator, io: std.Io, d: *const Driver, shards: *const st.ShardSet, cfg: admit.Config, li: usize, total: *u64) !dm.MoeWeights {
    const m = cfg.moe orelse return error.MissingConfig;
    const nm = resolveMoeNaming(shards, li);
    var pb: [160]u8 = undefined;
    var router = try loadLinear(gpa, io, d, shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.{s}", .{ li, nm.router_prefix }), m.experts, cfg.hidden, total);
    errdefer router.deinit();
    var gate = try loadExpertBank(gpa, io, d, shards, li, nm.experts_prefix, "gate_proj", nm.gate_name, m.experts, m.width, cfg.hidden, total);
    errdefer gate.deinit();
    var up = try loadExpertBank(gpa, io, d, shards, li, nm.experts_prefix, "up_proj", nm.up_name, m.experts, m.width, cfg.hidden, total);
    errdefer up.deinit();
    var down = try loadExpertBank(gpa, io, d, shards, li, nm.experts_prefix, "down_proj", nm.down_name, m.experts, cfg.hidden, m.width, total);
    errdefer down.deinit();

    var sg: ?dm.LinearWeight = null;
    var su: ?dm.LinearWeight = null;
    var sd: ?dm.LinearWeight = null;
    var seg: ?DeviceBuffer = null;
    if (m.shared_width > 0) if (nm.shared_prefix) |sp| {
        sg = try loadLinear(gpa, io, d, shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.{s}.gate_proj", .{ li, sp }), m.shared_width, cfg.hidden, total);
        errdefer if (sg) |*x| x.deinit();
        su = try loadLinear(gpa, io, d, shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.{s}.up_proj", .{ li, sp }), m.shared_width, cfg.hidden, total);
        errdefer if (su) |*x| x.deinit();
        sd = try loadLinear(gpa, io, d, shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.{s}.down_proj", .{ li, sp }), cfg.hidden, m.shared_width, total);
        errdefer if (sd) |*x| x.deinit();
        if (findAny(shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.mlp.shared_expert_gate.weight", .{li}))) |gi| {
            seg = try loadBf16Buf(gpa, io, d, shards, gi, 1, cfg.hidden, total);
        }
    };
    return .{ .router = router, .gate = gate, .up = up, .down = down, .shared_gate = sg, .shared_up = su, .shared_down = sd, .shared_expert_gate = seg };
}

fn loadExpertBank(gpa: Allocator, io: std.Io, d: *const Driver, shards: *const st.ShardSet, li: usize, exp_prefix: []const u8, sw_proj: []const u8, proj: []const u8, experts: u32, out_dim: u32, in_dim: u32, total: *u64) !dm.ExpertBank {
    var pb: [160]u8 = undefined;
    if (findAny(shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.mlp.switch_mlp.{s}.weight", .{ li, sw_proj }))) |sw| {
        if (sw.dtype == .u32) {
            const s_info = findAny(shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.mlp.switch_mlp.{s}.scales", .{ li, sw_proj })) orelse return error.MissingWeight;
            const z_info = findAny(shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.mlp.switch_mlp.{s}.biases", .{ li, sw_proj })) orelse return error.MissingWeight;
            const nw: u64 = sw.shape[2];
            const ng: u64 = s_info.shape[2];
            const bits: u8 = @intCast((nw * 32) / in_dim);
            const group: u16 = @intCast(in_dim / @max(ng, 1));
            const rw = try gpa.alloc(u8, @intCast(sw.nbytes));
            defer gpa.free(rw);
            try shards.readRange(io, sw, 0, rw);
            var w_dev = try uploadSlice(d, rw, total);
            errdefer w_dev.free();
            const sh = try shards.loadBf16Rows(gpa, io, s_info, 0, @as(u64, experts) * out_dim, ng);
            defer gpa.free(sh);
            var s_dev = try uploadSlice(d, std.mem.sliceAsBytes(sh), total);
            errdefer s_dev.free();
            const zh = try shards.loadBf16Rows(gpa, io, z_info, 0, @as(u64, experts) * out_dim, ng);
            defer gpa.free(zh);
            const z_dev = try uploadSlice(d, std.mem.sliceAsBytes(zh), total);
            return .{ .w = w_dev, .scales = s_dev, .biases = z_dev, .out_dim = out_dim, .in_dim = in_dim, .bits = bits, .group = group, .w_stride_elems = @as(u64, out_dim) * nw, .sb_stride_elems = @as(u64, out_dim) * ng };
        }
        const wh = try shards.loadBf16Rows(gpa, io, sw, 0, @as(u64, experts) * out_dim, in_dim);
        defer gpa.free(wh);
        const w_dev = try uploadSlice(d, std.mem.sliceAsBytes(wh), total);
        return .{ .w = w_dev, .out_dim = out_dim, .in_dim = in_dim, .w_stride_elems = @as(u64, out_dim) * in_dim, .sb_stride_elems = 0 };
    }
    const e0 = findAny(shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.{s}.0.{s}.weight", .{ li, exp_prefix, proj })) orelse return error.MissingExpert;
    if (e0.dtype == .u32) {
        const s0 = findAny(shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.{s}.0.{s}.scales", .{ li, exp_prefix, proj })) orelse return error.MissingWeight;
        const nw: u64 = e0.shape[1];
        const ng: u64 = s0.shape[1];
        const bits: u8 = @intCast((nw * 32) / in_dim);
        const group: u16 = @intCast(in_dim / @max(ng, 1));
        const w_stride = @as(u64, out_dim) * nw;
        const sb_stride = @as(u64, out_dim) * ng;
        var w_dev = try DeviceBuffer.alloc(d, @intCast(@as(u64, experts) * w_stride * 4));
        errdefer w_dev.free();
        var s_dev = try DeviceBuffer.alloc(d, @intCast(@as(u64, experts) * sb_stride * 2));
        errdefer s_dev.free();
        var z_dev = try DeviceBuffer.alloc(d, @intCast(@as(u64, experts) * sb_stride * 2));
        errdefer z_dev.free();
        const tmp_w = try gpa.alloc(u8, @intCast(w_stride * 4));
        defer gpa.free(tmp_w);
        for (0..experts) |ei| {
            const wi = findAny(shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.{s}.{d}.{s}.weight", .{ li, exp_prefix, ei, proj })) orelse return error.MissingExpert;
            const si = findAny(shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.{s}.{d}.{s}.scales", .{ li, exp_prefix, ei, proj })) orelse return error.MissingWeight;
            const zi = findAny(shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.{s}.{d}.{s}.biases", .{ li, exp_prefix, ei, proj })) orelse return error.MissingWeight;
            try shards.readRange(io, wi, 0, tmp_w);
            try w_dev.upload(@intCast(@as(u64, ei) * w_stride * 4), tmp_w);
            const sh = try shards.loadBf16Rows(gpa, io, si, 0, out_dim, ng);
            defer gpa.free(sh);
            try s_dev.upload(@intCast(@as(u64, ei) * sb_stride * 2), std.mem.sliceAsBytes(sh));
            const zh = try shards.loadBf16Rows(gpa, io, zi, 0, out_dim, ng);
            defer gpa.free(zh);
            try z_dev.upload(@intCast(@as(u64, ei) * sb_stride * 2), std.mem.sliceAsBytes(zh));
        }
        total.* += @as(u64, experts) * (w_stride * 4 + sb_stride * 4);
        return .{ .w = w_dev, .scales = s_dev, .biases = z_dev, .out_dim = out_dim, .in_dim = in_dim, .bits = bits, .group = group, .w_stride_elems = w_stride, .sb_stride_elems = sb_stride };
    }
    const w_stride = @as(u64, out_dim) * in_dim;
    var w_dev = try DeviceBuffer.alloc(d, @intCast(@as(u64, experts) * w_stride * 2));
    errdefer w_dev.free();
    for (0..experts) |ei| {
        const wi = findAny(shards, try std.fmt.bufPrint(&pb, "model.layers.{d}.{s}.{d}.{s}.weight", .{ li, exp_prefix, ei, proj })) orelse return error.MissingExpert;
        const wh = try shards.loadBf16Rows(gpa, io, wi, 0, out_dim, in_dim);
        defer gpa.free(wh);
        try w_dev.upload(@intCast(@as(u64, ei) * w_stride * 2), std.mem.sliceAsBytes(wh));
    }
    total.* += @as(u64, experts) * w_stride * 2;
    return .{ .w = w_dev, .out_dim = out_dim, .in_dim = in_dim, .w_stride_elems = w_stride, .sb_stride_elems = 0 };
}
