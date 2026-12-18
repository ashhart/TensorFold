//! Day-0 Universal Checkpoint Loader: BF16/F16/F32, MLX 2/3/4/6/8-bit, QK-Norm, DeltaNet, MoE.
const std = @import("std");
const mtl = @import("metal");
const st = @import("../safetensors.zig");
const bg = @import("block_graph.zig");
const dk = @import("day0_kernels.zig");
const dpk = @import("day0_prefill_kernels.zig");
const ddk = @import("day0_deltanet_kernels.zig");
const admit = @import("day0_admit.zig");
const dqk = @import("day0_quant_kernels.zig");
const ty = @import("day0_model_types.zig");
const h = @import("day0_model_helpers.zig");
const Allocator = std.mem.Allocator;

pub const Ref = ty.Ref;
pub const NormLayout = ty.NormLayout;
pub const QuantWeight = ty.QuantWeight;
pub const LinearWeight = ty.LinearWeight;
pub const MoeBank = ty.MoeBank;
pub const LinearAttnWeights = ty.LinearAttnWeights;
pub const LayerWeights = ty.LayerWeights;
pub const Day0Config = ty.Day0Config;

const TensorInfo = ty.TensorInfo;
const ExpertKind = ty.ExpertKind;
const LayerExpertPack = ty.LayerExpertPack;
const config = ty.config;
const wantsF32 = h.wantsF32;
const convertedBytes = h.convertedBytes;
const copyTensorData = h.copyTensorData;
const parsePerExpert = h.parsePerExpert;
const finalizeExpertSlot = h.finalizeExpertSlot;
const sliceLinearRows = h.sliceLinearRows;
const knownStandardNormModel = h.knownStandardNormModel;
const sampleLayerNormMean = h.sampleLayerNormMean;
const detectZeroCenteredNorm = h.detectZeroCenteredNorm;
const buildRopeBuffers = h.buildRopeBuffers;
const resolveLinear = h.resolveLinear;
const getLayerLinear = h.getLayerLinear;
const getInfo = h.getInfo;
const getRef = h.getRef;
const makeBankStrides = h.makeBankStrides;
const collectShards = h.collectShards;

pub const Day0Model = struct {
    gpa: Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    cfg: Day0Config,
    graph: bg.BlockGraph,
    kernels: dk.Kernels,
    quant_kernels: dqk.QuantKernels,
    prefill_kernels: ?dpk.PrefillKernels = null,
    deltanet_kernels: ?ddk.DeltaNetKernels = null,
    weight_bufs: std.ArrayList(mtl.Buffer) = .empty,
    rope_inv_freq: mtl.Buffer,
    rope_local_inv_freq: ?mtl.Buffer = null,
    embed: LinearWeight,
    final_norm: Ref,
    final_norm_b: ?Ref = null,
    lm_head: LinearWeight,
    zero_bias: mtl.Buffer,
    layers: []LayerWeights,
    weight_bytes: u64 = 0,

    pub fn deinit(m: *Day0Model) void {
        if (m.deltanet_kernels) |*dk_n| dk_n.deinit();
        if (m.prefill_kernels) |*pk| pk.deinit();
        m.quant_kernels.deinit();
        m.kernels.deinit();
        m.zero_bias.deinit();
        for (m.weight_bufs.items) |b| b.deinit();
        m.weight_bufs.deinit(m.gpa);
        m.gpa.free(m.layers);
        m.queue.deinit();
        m.device.deinit();
        m.gpa.destroy(m);
    }

    /// The config Day-0 admits for `dir`, or null with `why` naming what it does not implement (day0_admit.zig).
    pub fn admitted(a: Allocator, io: std.Io, dir: []const u8, why: *[]const u8) !?admit.Config {
        const path = try std.fmt.allocPrint(a, "{s}/config.json", .{dir});
        const raw = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(2 * 1024 * 1024)) catch {
            why.* = "Day-0 cannot read config.json";
            return null;
        };
        return admit.config(a, raw, why);
    }

    /// Loads `admitted`'s checkpoint, converts F16/F32->BF16, packs MoE banks, and builds RoPE tables.
    pub fn load(gpa: Allocator, io: std.Io, dir: []const u8, ac: admit.Config, why: *[]const u8, a: Allocator) !*Day0Model {
        const graph = try bg.buildFromCheckpoint(gpa, io, dir);
        var cfg = config(ac);
        const device = try mtl.Device.init();
        errdefer device.deinit();
        const queue = try device.queue();
        errdefer queue.deinit();
        var kernels = try dk.Kernels.init(device);
        errdefer kernels.deinit();
        var quant_kernels = try dqk.QuantKernels.init(device);
        errdefer quant_kernels.deinit();
        // Batched prefill runs on ALL Apple Silicon Macs (M1-M4 simdgroup_float8x8, M5+ Metal 4 matmul2d).
        var prefill_kernels: ?dpk.PrefillKernels = dpk.PrefillKernels.init(device) catch null;
        errdefer if (prefill_kernels) |*pk| pk.deinit();
        var deltanet_kernels: ?ddk.DeltaNetKernels = if (cfg.linear_layers > 0) try ddk.DeltaNetKernels.init(device) else null;
        errdefer if (deltanet_kernels) |*dn| dn.deinit();

        const shard_paths = try collectShards(gpa, io, dir);
        defer {
            for (shard_paths) |p| gpa.free(p);
            gpa.free(shard_paths);
        }
        if (shard_paths.len == 0) return error.NoSafetensors;

        var bufs: std.ArrayList(mtl.Buffer) = .empty;
        errdefer {
            for (bufs.items) |b| b.deinit();
            bufs.deinit(gpa);
        }
        var refs: std.StringHashMapUnmanaged(TensorInfo) = .empty;
        defer {
            var it = refs.keyIterator();
            while (it.next()) |k| gpa.free(k.*);
            refs.deinit(gpa);
        }

        const layer_packs: []LayerExpertPack = if (cfg.experts > 0) blk: {
            const lp = try gpa.alloc(LayerExpertPack, cfg.layers);
            @memset(lp, .{});
            break :blk lp;
        } else &.{};
        defer if (layer_packs.len > 0) gpa.free(layer_packs);

        var total_bytes: u64 = 0;
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const moe_inter = if (cfg.moe_intermediate > 0) cfg.moe_intermediate else cfg.intermediate;

        for (shard_paths) |sp| {
            var sf = try st.File.open(gpa, io, sp);
            defer sf.close(io);
            var shard_bytes: usize = 0;
            var it = sf.names.iterator();
            while (it.next()) |e| {
                const raw_name = e.key_ptr.*;
                if (try admit.tensor(a, ac, raw_name, admit.dtypeOf(e.value_ptr.dtype), e.value_ptr.shape[0..e.value_ptr.rank])) |no| {
                    why.* = no;
                    return error.UnsupportedDay0Model;
                }
                if (admit.isIgnoredTensor(raw_name)) continue;
                const canon = admit.canonicalName(raw_name);
                if (cfg.experts > 0 and parsePerExpert(canon) != null) continue; // copied into MoeBank
                shard_bytes = std.mem.alignForward(usize, shard_bytes, 64);
                shard_bytes += convertedBytes(canon, e.value_ptr.*);
            }

            var shard_buf: ?mtl.Buffer = null;
            if (shard_bytes > 0) {
                const b = try device.buffer(shard_bytes, opts);
                errdefer b.deinit();
                try bufs.append(gpa, b);
                total_bytes += shard_bytes;
                shard_buf = b;
            }

            var cursor: usize = 0;
            var it2 = sf.names.iterator();
            while (it2.next()) |e| {
                const raw_name = e.key_ptr.*;
                if (admit.isIgnoredTensor(raw_name)) continue;
                const entry = e.value_ptr.*;
                const canon = admit.canonicalName(raw_name);
                const src = sf.map.memory[sf.data + entry.begin .. sf.data + entry.end];
                const dst_len = convertedBytes(canon, entry);

                // Direct copy for per-expert MoE tensors from mmap into contiguous MoeBank.
                if (cfg.experts > 0) {
                    if (parsePerExpert(canon)) |pe| {
                        if (pe.layer >= cfg.layers or pe.expert >= cfg.experts) return error.UnsupportedDay0Model;
                        const pack = &layer_packs[pe.layer].slots[@backingInt(pe.kind)];
                        const k_dim: u32 = if (pe.kind == .down) moe_inter else cfg.hidden;
                        switch (pe.part) {
                            .weight => {
                                if (pack.w_buf == null) {
                                    const b = try device.buffer(dst_len * cfg.experts, opts);
                                    errdefer b.deinit();
                                    try bufs.append(gpa, b);
                                    total_bytes += dst_len * cfg.experts;
                                    pack.w_buf = b;
                                    pack.w_step = dst_len;
                                }
                                if (dst_len != pack.w_step) return error.UnsupportedDay0Model;
                                copyTensorData(pack.w_buf.?.contents()[pe.expert * pack.w_step ..][0..dst_len], src, entry.dtype, false);
                                if (entry.dtype == .u32) {
                                    pack.is_quant = true;
                                    const w_cols = if (entry.rank >= 2) entry.shape[entry.rank - 1] else 0;
                                    if (k_dim > 0 and w_cols > 0) pack.bits = @intCast((w_cols * 32) / k_dim) else pack.bits = cfg.quant_bits;
                                }
                                pack.seen_w += 1;
                            },
                            .scales => {
                                if (pack.s_buf == null) {
                                    const b = try device.buffer(dst_len * cfg.experts, opts);
                                    errdefer b.deinit();
                                    try bufs.append(gpa, b);
                                    total_bytes += dst_len * cfg.experts;
                                    pack.s_buf = b;
                                    pack.sb_step = dst_len;
                                }
                                if (dst_len != pack.sb_step) return error.UnsupportedDay0Model;
                                copyTensorData(pack.s_buf.?.contents()[pe.expert * pack.sb_step ..][0..dst_len], src, entry.dtype, false);
                                const s_cols = if (entry.rank >= 2) entry.shape[entry.rank - 1] else 0;
                                if (k_dim > 0 and s_cols > 0) pack.group = @intCast(k_dim / s_cols) else pack.group = cfg.quant_group;
                            },
                            .biases => {
                                if (pack.b_buf == null) {
                                    const b = try device.buffer(dst_len * cfg.experts, opts);
                                    errdefer b.deinit();
                                    try bufs.append(gpa, b);
                                    total_bytes += dst_len * cfg.experts;
                                    pack.b_buf = b;
                                    if (pack.sb_step == 0) pack.sb_step = dst_len;
                                }
                                if (dst_len != pack.sb_step) return error.UnsupportedDay0Model;
                                copyTensorData(pack.b_buf.?.contents()[pe.expert * pack.sb_step ..][0..dst_len], src, entry.dtype, false);
                            },
                        }
                        continue;
                    }
                }

                const sbuf = shard_buf orelse continue;
                cursor = std.mem.alignForward(usize, cursor, 64);
                const keep_f32 = wantsF32(canon);
                copyTensorData(sbuf.contents()[cursor..][0..dst_len], src, entry.dtype, keep_f32);
                const kcopy = try gpa.dupe(u8, canon);
                errdefer gpa.free(kcopy);
                try refs.put(gpa, kcopy, .{
                    .ref = .{ .buf = sbuf, .off = cursor },
                    .dtype = if (entry.dtype == .u32) .u32 else if (keep_f32) .f32 else .bf16,
                    .rank = entry.rank,
                    .shape = entry.shape,
                    .bytes = dst_len,
                });
                cursor += dst_len;
            }
        }

        const embed = resolveLinear(&refs, "embed_tokens", cfg.hidden, cfg.quant_bits, cfg.quant_group) orelse return error.MissingDay0Weight;
        const final_norm = (refs.get("norm.weight") orelse return error.MissingDay0Weight).ref;
        const final_norm_b: ?Ref = if (refs.get("norm.bias")) |ti| ti.ref else null;
        const lm_head = resolveLinear(&refs, "lm_head", cfg.hidden, cfg.quant_bits, cfg.quant_group) orelse
            (if (cfg.tie_embeddings) embed else return error.MissingDay0Weight);

        const layers = try gpa.alloc(LayerWeights, cfg.layers);
        errdefer gpa.free(layers);

        var has_bias = false;
        var has_qk_norm = false;
        var q_norm_full = false;
        var kbuf: [160]u8 = undefined;
        const q_dim = cfg.heads * cfg.head_dim;
        const kv_dim = cfg.kv_heads * cfg.head_dim;

        // Detect norm layout & LayerNorm presence from layer 0.
        const l0_in = getRef(&refs, &kbuf, 0, "input_layernorm.weight");
        const l0_in_b = getRef(&refs, &kbuf, 0, "input_layernorm.bias");
        const l0_post_b = getRef(&refs, &kbuf, 0, "post_attention_layernorm.bias");
        const l0_pre_ffn = getRef(&refs, &kbuf, 0, "pre_feedforward_layernorm.weight");
        const l0_post_ffn = getRef(&refs, &kbuf, 0, "post_feedforward_layernorm.weight");
        if (l0_pre_ffn != null and l0_post_ffn != null) {
            cfg.norm_layout = .sandwich;
        } else if (l0_in == null and l0_post_ffn != null) {
            cfg.norm_layout = .post_only;
        } else {
            cfg.norm_layout = .pre_norm;
        }
        if (l0_in_b != null or l0_post_b != null or final_norm_b != null) cfg.is_layernorm = true;

        var kv_idx: u32 = 0;
        var lin_idx: u32 = 0;

        for (0..cfg.layers) |i| {
            const lkind = ac.layerKind(i);
            const in_norm = getRef(&refs, &kbuf, i, "input_layernorm.weight");
            const in_norm_b = getRef(&refs, &kbuf, i, "input_layernorm.bias");
            const post_norm = getRef(&refs, &kbuf, i, "post_attention_layernorm.weight") orelse return error.MissingDay0Weight;
            const post_norm_b = getRef(&refs, &kbuf, i, "post_attention_layernorm.bias");
            const pre_ffn = getRef(&refs, &kbuf, i, "pre_feedforward_layernorm.weight");
            const pre_ffn_b = getRef(&refs, &kbuf, i, "pre_feedforward_layernorm.bias");
            const post_ffn = getRef(&refs, &kbuf, i, "post_feedforward_layernorm.weight");
            const post_ffn_b = getRef(&refs, &kbuf, i, "post_feedforward_layernorm.bias");
            if (cfg.norm_layout != .post_only and in_norm == null) return error.MissingDay0Weight;

            var lw: LayerWeights = .{
                .kind = lkind,
                .no_rope = ac.isNoRope(i),
                .in_norm = in_norm,
                .in_norm_b = in_norm_b,
                .post_norm = post_norm,
                .post_norm_b = post_norm_b,
                .pre_ffn_norm = pre_ffn,
                .pre_ffn_norm_b = pre_ffn_b,
                .post_ffn_norm = post_ffn,
                .post_ffn_norm_b = post_ffn_b,
            };

            // Mixer weights: GatedDeltaNet linear_attention OR GQA self_attn.
            if (lkind == .linear_attention) {
                const la = ac.linear_attn orelse return error.UnsupportedDay0Model;
                const dv_tot = la.val_heads * la.val_dim;
                lw.linear_slot = lin_idx;
                lin_idx += 1;
                const qkv = getLayerLinear(&refs, &kbuf, i, "linear_attn.in_proj_qkv", cfg.hidden, cfg.quant_bits, cfg.quant_group) orelse return error.MissingDay0Weight;
                const z = getLayerLinear(&refs, &kbuf, i, "linear_attn.in_proj_z", cfg.hidden, cfg.quant_bits, cfg.quant_group) orelse return error.MissingDay0Weight;
                var proj_a = getLayerLinear(&refs, &kbuf, i, "linear_attn.in_proj_a", cfg.hidden, cfg.quant_bits, cfg.quant_group);
                var proj_b = getLayerLinear(&refs, &kbuf, i, "linear_attn.in_proj_b", cfg.hidden, cfg.quant_bits, cfg.quant_group);
                if (proj_a == null or proj_b == null) {
                    const ba = getLayerLinear(&refs, &kbuf, i, "linear_attn.in_proj_ba", cfg.hidden, cfg.quant_bits, cfg.quant_group) orelse return error.MissingDay0Weight;
                    proj_b = sliceLinearRows(ba, cfg.hidden, 0);
                    proj_a = sliceLinearRows(ba, cfg.hidden, la.val_heads);
                }
                const out_p = getLayerLinear(&refs, &kbuf, i, "linear_attn.out_proj", dv_tot, cfg.quant_bits, cfg.quant_group) orelse return error.MissingDay0Weight;
                lw.linear_attn = .{
                    .in_proj_qkv = qkv,
                    .in_proj_z = z,
                    .in_proj_a = proj_a.?,
                    .in_proj_b = proj_b.?,
                    .out_proj = out_p,
                    .conv_w = getRef(&refs, &kbuf, i, "linear_attn.conv1d.weight") orelse return error.MissingDay0Weight,
                    .conv_b = getRef(&refs, &kbuf, i, "linear_attn.conv1d.bias"),
                    .a_log = getRef(&refs, &kbuf, i, "linear_attn.A_log") orelse return error.MissingDay0Weight,
                    .dt_bias = getRef(&refs, &kbuf, i, "linear_attn.dt_bias") orelse return error.MissingDay0Weight,
                    .norm_w = getRef(&refs, &kbuf, i, "linear_attn.norm.weight") orelse return error.MissingDay0Weight,
                };
            } else {
                lw.kv_slot = kv_idx;
                kv_idx += 1;

                // Resolve separate q/k/v or fused qkv_proj (zero extra copy via row slicing!).
                if (getLayerLinear(&refs, &kbuf, i, "self_attn.q_proj", cfg.hidden, cfg.quant_bits, cfg.quant_group)) |qw| {
                    // Auto-infer attn_output_gate from q_proj output width == 2 * q_dim.
                    if (getInfo(&refs, &kbuf, i, "self_attn.q_proj.weight")) |qi| {
                        if (qi.rank >= 2 and qi.shape[0] == 2 * q_dim) cfg.attn_output_gate = true;
                    }
                    lw.q_w = qw;
                    lw.k_w = getLayerLinear(&refs, &kbuf, i, "self_attn.k_proj", cfg.hidden, cfg.quant_bits, cfg.quant_group) orelse return error.MissingDay0Weight;
                    lw.v_w = getLayerLinear(&refs, &kbuf, i, "self_attn.v_proj", cfg.hidden, cfg.quant_bits, cfg.quant_group) orelse return error.MissingDay0Weight;
                    lw.q_b = getRef(&refs, &kbuf, i, "self_attn.q_proj.bias");
                    lw.k_b = getRef(&refs, &kbuf, i, "self_attn.k_proj.bias");
                    lw.v_b = getRef(&refs, &kbuf, i, "self_attn.v_proj.bias");
                } else if (getLayerLinear(&refs, &kbuf, i, "self_attn.qkv_proj", cfg.hidden, cfg.quant_bits, cfg.quant_group)) |qkv| {
                    var q_out: usize = q_dim;
                    if (getInfo(&refs, &kbuf, i, "self_attn.qkv_proj.weight")) |qi| {
                        if (qi.rank >= 2 and qi.shape[0] == 2 * q_dim + 2 * kv_dim) {
                            cfg.attn_output_gate = true;
                            q_out = 2 * q_dim;
                        }
                    }
                    lw.q_w = sliceLinearRows(qkv, cfg.hidden, 0);
                    lw.k_w = sliceLinearRows(qkv, cfg.hidden, q_out);
                    lw.v_w = sliceLinearRows(qkv, cfg.hidden, q_out + kv_dim);
                    if (getRef(&refs, &kbuf, i, "self_attn.qkv_proj.bias")) |qb| {
                        lw.q_b = .{ .buf = qb.buf, .off = qb.off };
                        lw.k_b = .{ .buf = qb.buf, .off = qb.off + q_out * 2 };
                        lw.v_b = .{ .buf = qb.buf, .off = qb.off + (q_out + kv_dim) * 2 };
                    }
                } else return error.MissingDay0Weight;

                lw.o_w = getLayerLinear(&refs, &kbuf, i, "self_attn.o_proj", q_dim, cfg.quant_bits, cfg.quant_group) orelse return error.MissingDay0Weight;
                lw.o_b = getRef(&refs, &kbuf, i, "self_attn.o_proj.bias");
                if (lw.q_b != null or lw.k_b != null or lw.v_b != null) has_bias = true;

                const qn_info = getInfo(&refs, &kbuf, i, "self_attn.q_norm.weight") orelse getInfo(&refs, &kbuf, i, "self_attn.q_layernorm.weight");
                const kn_info = getInfo(&refs, &kbuf, i, "self_attn.k_norm.weight") orelse getInfo(&refs, &kbuf, i, "self_attn.k_layernorm.weight");
                if (qn_info != null and kn_info != null) {
                    lw.q_norm = qn_info.?.ref;
                    lw.k_norm = kn_info.?.ref;
                    has_qk_norm = true;
                    if (qn_info.?.shape[0] == q_dim and q_dim != cfg.head_dim) q_norm_full = true;
                }
            }

            // FFN weights: MoE layer (with optional shared expert) OR Dense layer (split or fused gate_up_proj).
            if (ac.isMoeLayer(i)) {
                lw.moe_router = getLayerLinear(&refs, &kbuf, i, "mlp.gate", cfg.hidden, cfg.quant_bits, cfg.quant_group) orelse
                    getLayerLinear(&refs, &kbuf, i, "block_sparse_moe.gate", cfg.hidden, cfg.quant_bits, cfg.quant_group) orelse {
                    why.* = "Day-0 needs a router in every MoE layer";
                    return error.UnsupportedDay0Model;
                };
                lw.moe_router_b = getRef(&refs, &kbuf, i, "mlp.gate.bias") orelse getRef(&refs, &kbuf, i, "block_sparse_moe.gate.bias");

                if (getLayerLinear(&refs, &kbuf, i, "mlp.switch_mlp.gate_proj", cfg.hidden, cfg.quant_bits, cfg.quant_group)) |gw| {
                    const uw = getLayerLinear(&refs, &kbuf, i, "mlp.switch_mlp.up_proj", cfg.hidden, cfg.quant_bits, cfg.quant_group) orelse return error.MissingDay0Weight;
                    const dw = getLayerLinear(&refs, &kbuf, i, "mlp.switch_mlp.down_proj", moe_inter, cfg.quant_bits, cfg.quant_group) orelse return error.MissingDay0Weight;
                    lw.moe = makeBankStrides(gw, uw, dw, cfg.hidden, moe_inter);
                } else {
                    const gw = try finalizeExpertSlot(&layer_packs[i].slots[@backingInt(ExpertKind.gate)], cfg.experts);
                    const uw = try finalizeExpertSlot(&layer_packs[i].slots[@backingInt(ExpertKind.up)], cfg.experts);
                    const dw = try finalizeExpertSlot(&layer_packs[i].slots[@backingInt(ExpertKind.down)], cfg.experts);
                    lw.moe = makeBankStrides(gw, uw, dw, cfg.hidden, moe_inter);
                }

                if (cfg.shared_intermediate > 0) {
                    lw.shared_gate_w = getLayerLinear(&refs, &kbuf, i, "mlp.shared_expert.gate_proj", cfg.hidden, cfg.quant_bits, cfg.quant_group) orelse
                        getLayerLinear(&refs, &kbuf, i, "mlp.shared_experts.gate_proj", cfg.hidden, cfg.quant_bits, cfg.quant_group);
                    lw.shared_up_w = getLayerLinear(&refs, &kbuf, i, "mlp.shared_expert.up_proj", cfg.hidden, cfg.quant_bits, cfg.quant_group) orelse
                        getLayerLinear(&refs, &kbuf, i, "mlp.shared_experts.up_proj", cfg.hidden, cfg.quant_bits, cfg.quant_group);
                    lw.shared_down_w = getLayerLinear(&refs, &kbuf, i, "mlp.shared_expert.down_proj", cfg.shared_intermediate, cfg.quant_bits, cfg.quant_group) orelse
                        getLayerLinear(&refs, &kbuf, i, "mlp.shared_experts.down_proj", cfg.shared_intermediate, cfg.quant_bits, cfg.quant_group);
                    lw.shared_expert_gate = getRef(&refs, &kbuf, i, "mlp.shared_expert_gate.weight");
                }
            } else {
                if (getLayerLinear(&refs, &kbuf, i, "mlp.gate_proj", cfg.hidden, cfg.quant_bits, cfg.quant_group)) |gw| {
                    lw.gate_w = gw;
                    lw.up_w = getLayerLinear(&refs, &kbuf, i, "mlp.up_proj", cfg.hidden, cfg.quant_bits, cfg.quant_group) orelse return error.MissingDay0Weight;
                    lw.gate_b = getRef(&refs, &kbuf, i, "mlp.gate_proj.bias");
                    lw.up_b = getRef(&refs, &kbuf, i, "mlp.up_proj.bias");
                } else if (getLayerLinear(&refs, &kbuf, i, "mlp.gate_up_proj", cfg.hidden, cfg.quant_bits, cfg.quant_group)) |gu| {
                    lw.gate_w = sliceLinearRows(gu, cfg.hidden, 0);
                    lw.up_w = sliceLinearRows(gu, cfg.hidden, cfg.intermediate);
                    if (getRef(&refs, &kbuf, i, "mlp.gate_up_proj.bias")) |gb| {
                        lw.gate_b = .{ .buf = gb.buf, .off = gb.off };
                        lw.up_b = .{ .buf = gb.buf, .off = gb.off + @as(usize, cfg.intermediate) * 2 };
                    }
                } else return error.MissingDay0Weight;
                lw.down_w = getLayerLinear(&refs, &kbuf, i, "mlp.down_proj", cfg.intermediate, cfg.quant_bits, cfg.quant_group) orelse return error.MissingDay0Weight;
                lw.down_b = getRef(&refs, &kbuf, i, "mlp.down_proj.bias");
            }

            layers[i] = lw;
        }

        // Detect +1-centered vs MLX pre-shifted RMSNorm weights (Gemma stays +1; shifted Qwen3.5 disables it).
        if (!cfg.is_layernorm) {
            const norm_mean = sampleLayerNormMean(layers, final_norm, cfg.hidden);
            if (cfg.norm_add_one) {
                if (!std.mem.startsWith(u8, ac.model_type, "gemma") and norm_mean > 0.72) {
                    cfg.norm_add_one = false;
                    std.log.info("myelin day0: detected pre-shifted RMSNorm weights (mean={d:.3}); using standard w*norm(x)", .{norm_mean});
                }
            } else if (!knownStandardNormModel(ac.model_type)) {
                if (detectZeroCenteredNorm(layers, final_norm, cfg.hidden)) cfg.norm_add_one = true;
            }
        }

        cfg.has_qkv_bias = has_bias;
        cfg.has_qk_norm = has_qk_norm;
        cfg.q_norm_full = q_norm_full;

        // Precompute FP32 RoPE inv_freq tables and append to `bufs` so residency keeps them wired.
        const rope_tables = try buildRopeBuffers(device, ac, cfg);
        {
            var owns_main = true;
            var owns_local = rope_tables.local != null;
            errdefer if (owns_main) rope_tables.main.deinit();
            errdefer if (owns_local) if (rope_tables.local) |lb| lb.deinit();
            try bufs.append(gpa, rope_tables.main);
            owns_main = false;
            if (rope_tables.local) |lb| {
                try bufs.append(gpa, lb);
                owns_local = false;
            }
        }
        cfg.rope_mscale = rope_tables.mscale;
        cfg.has_local_rope = rope_tables.local != null;

        const zb = try device.buffer(64, opts);
        errdefer zb.deinit();
        @memset(zb.contents()[0..64], 0);

        const m = try gpa.create(Day0Model);
        m.* = .{
            .gpa = gpa,
            .device = device,
            .queue = queue,
            .cfg = cfg,
            .graph = graph,
            .kernels = kernels,
            .quant_kernels = quant_kernels,
            .prefill_kernels = prefill_kernels,
            .deltanet_kernels = deltanet_kernels,
            .weight_bufs = bufs,
            .rope_inv_freq = rope_tables.main,
            .rope_local_inv_freq = rope_tables.local,
            .embed = embed,
            .final_norm = final_norm,
            .final_norm_b = final_norm_b,
            .lm_head = lm_head,
            .zero_bias = zb,
            .layers = layers,
            .weight_bytes = total_bytes,
        };
        return m;
    }
};
