//! Fast multi-threaded parallel safetensors -> GPU weights loader with on-GPU MXFP8 packing,
//! MTP drafter weights, and 100% Lossless Draft-Only MXFP4 LM-Head builder.
const std = @import("std");
const cuda = @import("cuda");
const abi = cuda.abi;
const config = @import("config.zig");
const st = @import("safetensors.zig");
const km = @import("kernels.zig");
const emap = @import("expert_map.zig");
const LinearWeight = km.LinearWeight;
const Mxfp4Weight = km.Mxfp4Weight;
const Allocator = std.mem.Allocator;

pub const QuantMode = enum {
    bf16,
    lossless,
    mxfp8_full,
    h2,
    h3,
};

pub const WideConnWeights = struct {
    read_logit: abi.DevicePtr = 0,
    write_logit: abi.DevicePtr = 0,
    retention_logit: abi.DevicePtr = 0,
};

pub const GdpWeights = struct {
    wq: LinearWeight = .{},
    wk: LinearWeight = .{},
    wv: LinearWeight = .{},
    wo_gate: LinearWeight = .{},
    wo: LinearWeight = .{},
    w_decay: LinearWeight = .{},
    w_beta: LinearWeight = .{},
    q_conv1d: abi.DevicePtr = 0,
    k_conv1d: abi.DevicePtr = 0,
    v_conv1d: abi.DevicePtr = 0,
    a_log: abi.DevicePtr = 0,
    dt_bias: abi.DevicePtr = 0,
    o_norm: abi.DevicePtr = 0,
};

pub const DsaWeights = struct {
    wq: LinearWeight = .{},
    wk: LinearWeight = .{},
    wv: LinearWeight = .{},
    wo: LinearWeight = .{},
    idx_q_norm_w: abi.DevicePtr = 0,
    idx_q_norm_b: abi.DevicePtr = 0,
    idx_k_norm_w: abi.DevicePtr = 0,
    idx_k_norm_b: abi.DevicePtr = 0,
    idx_wq_b: LinearWeight = .{},
    idx_wk: LinearWeight = .{},
    idx_weights_proj: LinearWeight = .{},
};

pub const DenseFfnWeights = struct {
    w1: LinearWeight = .{},
    w2: LinearWeight = .{},
};

pub const MoeWeights = struct {
    shortcut_read_logit: abi.DevicePtr = 0,
    shortcut_pre_norm: abi.DevicePtr = 0,
    gate: LinearWeight = .{},
    router_biases: abi.DevicePtr = 0,
    down_proj: LinearWeight = .{},
    routed_norm: abi.DevicePtr = 0,
    up_proj: LinearWeight = .{},
    shared_w1: LinearWeight = .{},
    shared_w2: LinearWeight = .{},
    w1_codes: abi.DevicePtr = 0,
    w1_scales: abi.DevicePtr = 0,
    w2_codes: abi.DevicePtr = 0,
    w2_scales: abi.DevicePtr = 0,
    stride_w1_codes: usize = 0,
    stride_w1_scales: usize = 0,
    stride_w2_codes: usize = 0,
    stride_w2_scales: usize = 0,
    num_experts: usize = 512,
};

pub const BlockWeights = struct {
    attn_conn: WideConnWeights = .{},
    attn_norm: abi.DevicePtr = 0,
    gdp: GdpWeights = .{},
    dsa: DsaWeights = .{},
    ffn_conn: WideConnWeights = .{},
    ffn_norm: abi.DevicePtr = 0,
    dense_ffn: DenseFfnWeights = .{},
    moe: MoeWeights = .{},
};

pub const MtpWeights = struct {
    loaded: bool = false,
    norm_e: abi.DevicePtr = 0,
    norm_h: abi.DevicePtr = 0,
    linear: LinearWeight = .{},
    final_norm: abi.DevicePtr = 0,
    attn_norm: abi.DevicePtr = 0,
    dsa: DsaWeights = .{},
    ffn_norm: abi.DevicePtr = 0,
    moe: MoeWeights = .{},
    // 100% Lossless Draft-Only MXFP4 copy of output.weight (428 MB -> ~2.0 ms/draft!)
    draft_lm_head: Mxfp4Weight = .{},
};

const CompactRowJob = struct {
    info: st.TensorInfo,
    dst_offset: usize,
    row_bytes: usize,
    keep_ids: []const u16,
};

const CopyJob = struct {
    info: st.TensorInfo,
    dst_buf_idx: u8, // 0 = trunk_buf, 1 = experts_buf
    dst_offset: usize,
};

const ExpertH2Job = struct {
    w_info: st.TensorInfo,
    s_info: st.TensorInfo,
    dst_codes_off: usize,
    dst_scales_off: usize,
    rows: usize,
    cols: usize,
};

const QuantJob = struct {
    w_info: st.TensorInfo,
    qscale_info: ?st.TensorInfo,
    dst_q_offset: usize,
    dst_s_offset: usize,
    num_elements: usize,
};

pub const ModelWeights = struct {
    gpa: Allocator,
    trunk_buf: cuda.DeviceBuffer,
    mxfp8_buf: ?cuda.DeviceBuffer,
    experts_buf: ?cuda.DeviceBuffer,
    draft_lm_buf: ?cuda.DeviceBuffer,

    tok_embeddings: abi.DevicePtr = 0,
    wide_readout_logit: abi.DevicePtr = 0,
    final_norm: abi.DevicePtr = 0,
    lm_head: LinearWeight = .{},
    blocks: []BlockWeights,
    mtp: MtpWeights = .{},

    experts_h2: bool = false,
    experts_h3: bool = false,
    total_bytes: usize = 0,
    load_ms: f64 = 0,

    pub fn deinit(self: *ModelWeights) void {
        self.trunk_buf.free();
        if (self.mxfp8_buf) |*mb| mb.free();
        if (self.experts_buf) |*eb| eb.free();
        if (self.draft_lm_buf) |*db| db.free();
        self.gpa.free(self.blocks);
        self.* = undefined;
    }

    pub fn load(
        gpa: Allocator,
        driver: *const cuda.Driver,
        ctx_handle: abi.Context,
        kernels: *const km.Kernels,
        cfg: *const config.ModelConfig,
        index: *const st.SafetensorsIndex,
        quant_mode: QuantMode,
        load_experts_resident: bool,
        load_mtp: bool,
        num_threads: usize,
        expert_map: ?*const emap.ExpertKeepMap,
    ) !ModelWeights {
        var timer_ts0: std.c.timespec = undefined;
        _ = std.c.clock_gettime(.MONOTONIC, &timer_ts0);

        const blocks = try gpa.alloc(BlockWeights, cfg.blocks.len);
        errdefer gpa.free(blocks);
        for (blocks) |*b| b.* = .{};

        var copy_jobs: std.ArrayListUnmanaged(CopyJob) = .empty;
        defer copy_jobs.deinit(gpa);
        var quant_jobs: std.ArrayListUnmanaged(QuantJob) = .empty;
        defer quant_jobs.deinit(gpa);
        var expert_h2_jobs: std.ArrayListUnmanaged(ExpertH2Job) = .empty;
        defer expert_h2_jobs.deinit(gpa);
        var compact_jobs: std.ArrayListUnmanaged(CompactRowJob) = .empty;
        defer compact_jobs.deinit(gpa);

        var trunk_cursor: usize = 0;
        var mxfp8_cursor: usize = 0;
        var exp_cursor: usize = 0;

        const Planner = struct {
            index: *const st.SafetensorsIndex,
            copy_jobs: *std.ArrayListUnmanaged(CopyJob),
            quant_jobs: *std.ArrayListUnmanaged(QuantJob),
            expert_h2_jobs: *std.ArrayListUnmanaged(ExpertH2Job),
            compact_jobs: *std.ArrayListUnmanaged(CompactRowJob),
            gpa: Allocator,
            quant_mode: QuantMode,
            trunk_cursor: *usize,
            mxfp8_cursor: *usize,
            exp_cursor: *usize,

            fn planRaw(self: *@This(), name: []const u8) !usize {
                const info = self.index.get(name) orelse {
                    std.debug.print("MISSING TENSOR: {s}\n", .{name});
                    return error.MissingTensor;
                };
                const aligned = std.mem.alignForward(usize, self.trunk_cursor.*, 256);
                self.trunk_cursor.* = aligned + @as(usize, @intCast(info.nbytes));
                try self.copy_jobs.append(self.gpa, .{ .info = info, .dst_buf_idx = 0, .dst_offset = aligned });
                return aligned;
            }

            fn planCompactedRows(self: *@This(), name: []const u8, total_rows: usize, keep_ids: []const u16) !usize {
                const info = self.index.get(name) orelse {
                    std.debug.print("MISSING TENSOR: {s}\n", .{name});
                    return error.MissingTensor;
                };
                const total_bytes: usize = @intCast(info.nbytes);
                const row_bytes = total_bytes / total_rows;
                const aligned = std.mem.alignForward(usize, self.trunk_cursor.*, 256);
                self.trunk_cursor.* = aligned + keep_ids.len * row_bytes;
                try self.compact_jobs.append(self.gpa, .{
                    .info = info,
                    .dst_offset = aligned,
                    .row_bytes = row_bytes,
                    .keep_ids = keep_ids,
                });
                return aligned;
            }

            fn planRawFmt(self: *@This(), comptime fmt: []const u8, args: anytype) !usize {
                var buf: [256]u8 = undefined;
                return self.planRaw(try std.fmt.bufPrint(&buf, fmt, args));
            }

            fn planLinear(self: *@This(), base_prefix: []const u8, allow_full_mxfp8: bool) !LinearWeight {
                var wname_buf: [256]u8 = undefined;
                var sname_buf: [256]u8 = undefined;
                const wname = try std.fmt.bufPrint(&wname_buf, "{s}.weight", .{base_prefix});
                const sname = try std.fmt.bufPrint(&sname_buf, "{s}.qscale_weight", .{base_prefix});
                const w_info = self.index.get(wname) orelse {
                    std.debug.print("MISSING LINEAR: {s}\n", .{wname});
                    return error.MissingTensor;
                };
                const qscale_opt = self.index.get(sname);

                const do_quant = switch (self.quant_mode) {
                    .bf16 => false,
                    .lossless => qscale_opt != null,
                    .mxfp8_full, .h2, .h3 => (qscale_opt != null) or allow_full_mxfp8,
                };

                if (!do_quant) {
                    const off = try self.planRaw(wname);
                    return .{ .data = off, .scale = 0 };
                }

                const num_elements: usize = @intCast(w_info.nbytes / 2);
                const q_off = std.mem.alignForward(usize, self.mxfp8_cursor.*, 256);
                self.mxfp8_cursor.* = q_off + num_elements;
                const s_off = std.mem.alignForward(usize, self.mxfp8_cursor.*, 256);
                self.mxfp8_cursor.* = s_off + (num_elements / 32);

                try self.quant_jobs.append(self.gpa, .{
                    .w_info = w_info,
                    .qscale_info = qscale_opt,
                    .dst_q_offset = q_off,
                    .dst_s_offset = s_off,
                    .num_elements = num_elements,
                });
                return .{ .data = q_off, .scale = s_off + 1 };
            }

            fn planLinearFmt(self: *@This(), comptime fmt: []const u8, args: anytype, allow_full_mxfp8: bool) !LinearWeight {
                var buf: [256]u8 = undefined;
                return self.planLinear(try std.fmt.bufPrint(&buf, fmt, args), allow_full_mxfp8);
            }

            fn planExpertH2Pair(
                self: *@This(),
                prefix: []const u8,
                num_experts: usize,
                keep_ids: ?[]const u16,
                comptime mat: []const u8,
                rows: usize,
                cols: usize,
                codes_off_out: *abi.DevicePtr,
                stride_codes_out: *usize,
                scales_off_out: *abi.DevicePtr,
                stride_scales_out: *usize,
            ) !void {
                const eff_n = if (keep_ids) |kids| kids.len else num_experts;
                const c_stride = if (self.quant_mode == .h3) rows * ((cols / 32) * 12) else rows * (cols / 4);
                const s_stride = rows * 2;
                const c_base = std.mem.alignForward(usize, self.exp_cursor.*, 256);
                self.exp_cursor.* = c_base + eff_n * c_stride;
                const s_base = std.mem.alignForward(usize, self.exp_cursor.*, 256);
                self.exp_cursor.* = s_base + eff_n * s_stride;
                for (0..eff_n) |ci| {
                    const orig_e: usize = if (keep_ids) |kids| kids[ci] else ci;
                    var wb: [256]u8 = undefined;
                    var sb: [256]u8 = undefined;
                    const wn = try std.fmt.bufPrint(&wb, "{s}.experts.{d}.{s}.weight", .{ prefix, orig_e, mat });
                    const sn = try std.fmt.bufPrint(&sb, "{s}.experts.{d}.{s}.weight_scale", .{ prefix, orig_e, mat });
                    const w_info = self.index.get(wn) orelse return error.MissingTensor;
                    const s_info = self.index.get(sn) orelse return error.MissingTensor;
                    try self.expert_h2_jobs.append(self.gpa, .{
                        .w_info = w_info,
                        .s_info = s_info,
                        .dst_codes_off = c_base + ci * c_stride,
                        .dst_scales_off = s_base + ci * s_stride,
                        .rows = rows,
                        .cols = cols,
                    });
                }
                codes_off_out.* = c_base;
                stride_codes_out.* = c_stride;
                scales_off_out.* = s_base;
                stride_scales_out.* = s_stride;
            }

            fn planExpertArrayPrefix(
                self: *@This(),
                prefix: []const u8,
                num_experts: usize,
                keep_ids: ?[]const u16,
                comptime suffix: []const u8,
                stride_out: *usize,
            ) !usize {
                const eff_n = if (keep_ids) |kids| kids.len else num_experts;
                const base = std.mem.alignForward(usize, self.exp_cursor.*, 256);
                var cursor = base;
                var stride: usize = 0;
                for (0..eff_n) |ci| {
                    const orig_e: usize = if (keep_ids) |kids| kids[ci] else ci;
                    var buf: [256]u8 = undefined;
                    const name = try std.fmt.bufPrint(&buf, "{s}.experts.{d}.{s}", .{ prefix, orig_e, suffix });
                    const info = self.index.get(name) orelse return error.MissingTensor;
                    const nb: usize = @intCast(info.nbytes);
                    if (ci == 0) stride = nb else if (nb != stride) return error.ExpertStrideMismatch;
                    try self.copy_jobs.append(self.gpa, .{ .info = info, .dst_buf_idx = 1, .dst_offset = cursor });
                    cursor += nb;
                }
                self.exp_cursor.* = cursor;
                stride_out.* = stride;
                return base;
            }
        };

        var p = Planner{
            .index = index,
            .copy_jobs = &copy_jobs,
            .quant_jobs = &quant_jobs,
            .expert_h2_jobs = &expert_h2_jobs,
            .compact_jobs = &compact_jobs,
            .gpa = gpa,
            .quant_mode = quant_mode,
            .trunk_cursor = &trunk_cursor,
            .mxfp8_cursor = &mxfp8_cursor,
            .exp_cursor = &exp_cursor,
        };

        const off_emb = try p.planRaw("tok_embeddings.weight");
        const off_wr = try p.planRaw("wide_residual_readout.read_logit");
        const off_norm = try p.planRaw("norm.weight");
        var lm_head = try p.planLinear("output", true);

        for (cfg.blocks, 0..) |spec, bi| {
            const sub = spec.mixer_sub_idx;
            var bw = &blocks[bi];

            bw.attn_conn.read_logit = try p.planRawFmt("layers.{d}.attention_connection.reader.read_logit", .{sub});
            bw.attn_conn.write_logit = try p.planRawFmt("layers.{d}.attention_connection.writer.write_logit", .{sub});
            bw.attn_conn.retention_logit = try p.planRawFmt("layers.{d}.attention_connection.writer.discount.retention_logit", .{sub});
            bw.attn_norm = try p.planRawFmt("layers.{d}.attention_norm.weight", .{sub});

            switch (spec.mixer) {
                .gdp => {
                    bw.gdp.wq = try p.planLinearFmt("layers.{d}.attention.wq", .{sub}, true);
                    bw.gdp.wk = try p.planLinearFmt("layers.{d}.attention.wk", .{sub}, true);
                    bw.gdp.wv = try p.planLinearFmt("layers.{d}.attention.wv", .{sub}, true);
                    bw.gdp.wo_gate = try p.planLinearFmt("layers.{d}.attention.wo_gate", .{sub}, true);
                    bw.gdp.wo = try p.planLinearFmt("layers.{d}.attention.wo", .{sub}, true);
                    bw.gdp.w_decay = try p.planLinearFmt("layers.{d}.attention.w_decay", .{sub}, false);
                    bw.gdp.w_beta = try p.planLinearFmt("layers.{d}.attention.w_beta", .{sub}, false);
                    bw.gdp.q_conv1d = try p.planRawFmt("layers.{d}.attention.q_conv1d.weight", .{sub});
                    bw.gdp.k_conv1d = try p.planRawFmt("layers.{d}.attention.k_conv1d.weight", .{sub});
                    bw.gdp.v_conv1d = try p.planRawFmt("layers.{d}.attention.v_conv1d.weight", .{sub});
                    bw.gdp.a_log = try p.planRawFmt("layers.{d}.attention.decay.A_log", .{sub});
                    bw.gdp.dt_bias = try p.planRawFmt("layers.{d}.attention.decay.dt_bias", .{sub});
                    bw.gdp.o_norm = try p.planRawFmt("layers.{d}.attention.o_norm.weight", .{sub});
                },
                .dsa => {
                    bw.dsa.wq = try p.planLinearFmt("layers.{d}.attention.wq", .{sub}, true);
                    bw.dsa.wk = try p.planLinearFmt("layers.{d}.attention.wk", .{sub}, true);
                    bw.dsa.wv = try p.planLinearFmt("layers.{d}.attention.wv", .{sub}, true);
                    bw.dsa.wo = try p.planLinearFmt("layers.{d}.attention.wo", .{sub}, true);
                    bw.dsa.idx_q_norm_w = try p.planRawFmt("layers.{d}.attention.indexer.q_input_norm.weight", .{sub});
                    bw.dsa.idx_q_norm_b = try p.planRawFmt("layers.{d}.attention.indexer.q_input_norm.bias", .{sub});
                    bw.dsa.idx_k_norm_w = try p.planRawFmt("layers.{d}.attention.indexer.k_norm.weight", .{sub});
                    bw.dsa.idx_k_norm_b = try p.planRawFmt("layers.{d}.attention.indexer.k_norm.bias", .{sub});
                    bw.dsa.idx_wq_b = try p.planLinearFmt("layers.{d}.attention.indexer.wq_b", .{sub}, false);
                    bw.dsa.idx_wk = try p.planLinearFmt("layers.{d}.attention.indexer.wk", .{sub}, false);
                    bw.dsa.idx_weights_proj = try p.planLinearFmt("layers.{d}.attention.indexer.weights_proj", .{sub}, false);
                },
            }

            const fsub = spec.ffn_sub_idx;
            switch (spec.ffn) {
                .none => {},
                .dense => {
                    bw.ffn_conn.read_logit = try p.planRawFmt("layers.{d}.ffn_connection.reader.read_logit", .{fsub});
                    bw.ffn_conn.write_logit = try p.planRawFmt("layers.{d}.ffn_connection.writer.write_logit", .{fsub});
                    bw.ffn_conn.retention_logit = try p.planRawFmt("layers.{d}.ffn_connection.writer.discount.retention_logit", .{fsub});
                    bw.ffn_norm = try p.planRawFmt("layers.{d}.ffn_norm.weight", .{fsub});
                    bw.dense_ffn.w1 = try p.planLinearFmt("layers.{d}.ffn.ffn.w1", .{fsub}, true);
                    bw.dense_ffn.w2 = try p.planLinearFmt("layers.{d}.ffn.ffn.w2", .{fsub}, true);
                },
                .moe => {
                    bw.ffn_conn.read_logit = try p.planRawFmt("layers.{d}.ffn_connection.reader.read_logit", .{fsub});
                    bw.ffn_conn.write_logit = try p.planRawFmt("layers.{d}.ffn_connection.writer.write_logit", .{fsub});
                    bw.ffn_conn.retention_logit = try p.planRawFmt("layers.{d}.ffn_connection.writer.discount.retention_logit", .{fsub});
                    bw.ffn_norm = try p.planRawFmt("layers.{d}.ffn_norm.weight", .{fsub});

                    bw.moe.shortcut_read_logit = try p.planRawFmt("layers.{d}.shortcut_moe_reader.read_logit", .{fsub});
                    bw.moe.shortcut_pre_norm = try p.planRawFmt("layers.{d}.shortcut_moe_pre_norm.weight", .{fsub});
                    const keep_ids: ?[]const u16 = if (expert_map) |em| em.get(@intCast(fsub)) else null;
                    bw.moe.num_experts = if (keep_ids) |kids| kids.len else cfg.moe_num_experts;
                    if (keep_ids) |kids| {
                        var gbuf: [128]u8 = undefined;
                        const gname = try std.fmt.bufPrint(&gbuf, "layers.{d}.gate.weight", .{fsub});
                        bw.moe.gate = .{ .data = try p.planCompactedRows(gname, cfg.moe_num_experts, kids), .scale = 0 };
                        const bname = try std.fmt.bufPrint(&gbuf, "layers.{d}.router_biases", .{fsub});
                        bw.moe.router_biases = try p.planCompactedRows(bname, cfg.moe_num_experts, kids);
                    } else {
                        bw.moe.gate = try p.planLinearFmt("layers.{d}.gate", .{fsub}, false);
                        bw.moe.router_biases = try p.planRawFmt("layers.{d}.router_biases", .{fsub});
                    }
                    bw.moe.down_proj = try p.planLinearFmt("layers.{d}.routed_expert_down_proj", .{fsub}, true);
                    bw.moe.routed_norm = try p.planRawFmt("layers.{d}.routed_expert_norm.weight", .{fsub});
                    bw.moe.up_proj = try p.planLinearFmt("layers.{d}.routed_expert_up_proj", .{fsub}, true);
                    bw.moe.shared_w1 = try p.planLinearFmt("layers.{d}.shared_experts.w1", .{fsub}, true);
                    bw.moe.shared_w2 = try p.planLinearFmt("layers.{d}.shared_experts.w2", .{fsub}, true);

                    if (load_experts_resident) {
                        var pbuf: [64]u8 = undefined;
                        const pref = try std.fmt.bufPrint(&pbuf, "layers.{d}", .{fsub});
                        if (quant_mode == .h2 or quant_mode == .h3) {
                            try p.planExpertH2Pair(pref, cfg.moe_num_experts, keep_ids, "w1", cfg.moe_expert_hidden_dim, cfg.moe_latent_dim, &bw.moe.w1_codes, &bw.moe.stride_w1_codes, &bw.moe.w1_scales, &bw.moe.stride_w1_scales);
                            try p.planExpertH2Pair(pref, cfg.moe_num_experts, keep_ids, "w2", cfg.moe_latent_dim, cfg.moe_expert_hidden_dim, &bw.moe.w2_codes, &bw.moe.stride_w2_codes, &bw.moe.w2_scales, &bw.moe.stride_w2_scales);
                        } else {
                            bw.moe.w1_codes = try p.planExpertArrayPrefix(pref, cfg.moe_num_experts, keep_ids, "w1.weight", &bw.moe.stride_w1_codes);
                            bw.moe.w1_scales = try p.planExpertArrayPrefix(pref, cfg.moe_num_experts, keep_ids, "w1.weight_scale", &bw.moe.stride_w1_scales);
                            bw.moe.w2_codes = try p.planExpertArrayPrefix(pref, cfg.moe_num_experts, keep_ids, "w2.weight", &bw.moe.stride_w2_codes);
                            bw.moe.w2_scales = try p.planExpertArrayPrefix(pref, cfg.moe_num_experts, keep_ids, "w2.weight_scale", &bw.moe.stride_w2_scales);
                        }
                    }
                },
            }
        }

        // Plan MTP drafter weights (1 DSA+MoE layer, always resident when enabled!)
        var mtp: MtpWeights = .{};
        if (load_mtp and cfg.has_mtp) {
            mtp.loaded = true;
            mtp.norm_e = try p.planRaw("mtp_norm_e.weight");
            mtp.norm_h = try p.planRaw("mtp_norm_h.weight");
            mtp.linear = try p.planLinear("mtp_linear", true);
            mtp.final_norm = try p.planRaw("mtp_norm.weight");
            mtp.attn_norm = try p.planRaw("mtp_layers.0.attention_norm.weight");
            mtp.dsa.wq = try p.planLinear("mtp_layers.0.attention.wq", true);
            mtp.dsa.wk = try p.planLinear("mtp_layers.0.attention.wk", true);
            mtp.dsa.wv = try p.planLinear("mtp_layers.0.attention.wv", true);
            mtp.dsa.wo = try p.planLinear("mtp_layers.0.attention.wo", true);
            mtp.ffn_norm = try p.planRaw("mtp_layers.0.ffn_norm.weight");
            if (cfg.mtp_shortcut_moe) {
                mtp.moe.shortcut_pre_norm = try p.planRaw("mtp_layers.0.shortcut_moe_pre_norm.weight");
            }
            const mtp_keep: ?[]const u16 = if (expert_map) |em| em.get(-1) else null;
            mtp.moe.num_experts = if (mtp_keep) |kids| kids.len else cfg.moe_num_experts;
            if (mtp_keep) |kids| {
                mtp.moe.gate = .{ .data = try p.planCompactedRows("mtp_layers.0.gate.weight", cfg.moe_num_experts, kids), .scale = 0 };
                mtp.moe.router_biases = try p.planCompactedRows("mtp_layers.0.router_biases", cfg.moe_num_experts, kids);
            } else {
                mtp.moe.gate = try p.planLinear("mtp_layers.0.gate", false);
                mtp.moe.router_biases = try p.planRaw("mtp_layers.0.router_biases");
            }
            mtp.moe.down_proj = try p.planLinear("mtp_layers.0.routed_expert_down_proj", true);
            mtp.moe.routed_norm = try p.planRaw("mtp_layers.0.routed_expert_norm.weight");
            mtp.moe.up_proj = try p.planLinear("mtp_layers.0.routed_expert_up_proj", true);
            mtp.moe.shared_w1 = try p.planLinear("mtp_layers.0.shared_experts.w1", true);
            mtp.moe.shared_w2 = try p.planLinear("mtp_layers.0.shared_experts.w2", true);
            if (quant_mode == .h2 or quant_mode == .h3) {
                try p.planExpertH2Pair("mtp_layers.0", cfg.moe_num_experts, mtp_keep, "w1", cfg.moe_expert_hidden_dim, cfg.moe_latent_dim, &mtp.moe.w1_codes, &mtp.moe.stride_w1_codes, &mtp.moe.w1_scales, &mtp.moe.stride_w1_scales);
                try p.planExpertH2Pair("mtp_layers.0", cfg.moe_num_experts, mtp_keep, "w2", cfg.moe_latent_dim, cfg.moe_expert_hidden_dim, &mtp.moe.w2_codes, &mtp.moe.stride_w2_codes, &mtp.moe.w2_scales, &mtp.moe.stride_w2_scales);
            } else {
                mtp.moe.w1_codes = try p.planExpertArrayPrefix("mtp_layers.0", cfg.moe_num_experts, mtp_keep, "w1.weight", &mtp.moe.stride_w1_codes);
                mtp.moe.w1_scales = try p.planExpertArrayPrefix("mtp_layers.0", cfg.moe_num_experts, mtp_keep, "w1.weight_scale", &mtp.moe.stride_w1_scales);
                mtp.moe.w2_codes = try p.planExpertArrayPrefix("mtp_layers.0", cfg.moe_num_experts, mtp_keep, "w2.weight", &mtp.moe.stride_w2_codes);
                mtp.moe.w2_scales = try p.planExpertArrayPrefix("mtp_layers.0", cfg.moe_num_experts, mtp_keep, "w2.weight_scale", &mtp.moe.stride_w2_scales);
            }
        }

        // Allocate compact GPU buffers
        const trunk_buf = try cuda.DeviceBuffer.alloc(driver, @max(trunk_cursor, 256));
        errdefer {
            var tb = trunk_buf;
            tb.free();
        }
        var mxfp8_buf: ?cuda.DeviceBuffer = null;
        if (mxfp8_cursor > 0) mxfp8_buf = try cuda.DeviceBuffer.alloc(driver, mxfp8_cursor);
        errdefer if (mxfp8_buf) |*mb| mb.free();

        var experts_buf: ?cuda.DeviceBuffer = null;
        if (exp_cursor > 0) experts_buf = try cuda.DeviceBuffer.alloc(driver, exp_cursor);
        errdefer if (experts_buf) |*eb| eb.free();

        var draft_lm_buf: ?cuda.DeviceBuffer = null;
        const lm_elems = cfg.vocab_size * cfg.dim;
        const draft_codes_bytes = lm_elems / 2;
        const draft_scales_bytes = lm_elems / 32;
        const draft_scales_off = std.mem.alignForward(usize, draft_codes_bytes, 256);
        const draft_lm_total = draft_scales_off + draft_scales_bytes;
        if (mtp.loaded) {
            draft_lm_buf = try cuda.DeviceBuffer.alloc(driver, draft_lm_total);
            mtp.draft_lm_head = .{
                .codes = draft_lm_buf.?.ptr,
                .scales = draft_lm_buf.?.ptr + draft_scales_off,
            };
        }
        errdefer if (draft_lm_buf) |*db| db.free();

        const tb_base = trunk_buf.ptr;
        const mb_base = if (mxfp8_buf) |mb| mb.ptr else 0;
        const eb_base = if (experts_buf) |eb| eb.ptr else 0;

        const fixLin = struct {
            fn f(lw: *LinearWeight, tb: abi.DevicePtr, mb: abi.DevicePtr) void {
                if (lw.scale == 0) {
                    lw.data += tb;
                } else {
                    lw.data += mb;
                    lw.scale = (lw.scale - 1) + mb;
                }
            }
        }.f;

        fixLin(&lm_head, tb_base, mb_base);
        for (blocks, 0..) |*bw, bi| {
            const spec = cfg.blocks[bi];
            bw.attn_conn.read_logit += tb_base;
            bw.attn_conn.write_logit += tb_base;
            bw.attn_conn.retention_logit += tb_base;
            bw.attn_norm += tb_base;
            switch (spec.mixer) {
                .gdp => {
                    fixLin(&bw.gdp.wq, tb_base, mb_base);
                    fixLin(&bw.gdp.wk, tb_base, mb_base);
                    fixLin(&bw.gdp.wv, tb_base, mb_base);
                    fixLin(&bw.gdp.wo_gate, tb_base, mb_base);
                    fixLin(&bw.gdp.wo, tb_base, mb_base);
                    fixLin(&bw.gdp.w_decay, tb_base, mb_base);
                    fixLin(&bw.gdp.w_beta, tb_base, mb_base);
                    bw.gdp.q_conv1d += tb_base;
                    bw.gdp.k_conv1d += tb_base;
                    bw.gdp.v_conv1d += tb_base;
                    bw.gdp.a_log += tb_base;
                    bw.gdp.dt_bias += tb_base;
                    bw.gdp.o_norm += tb_base;
                },
                .dsa => {
                    fixLin(&bw.dsa.wq, tb_base, mb_base);
                    fixLin(&bw.dsa.wk, tb_base, mb_base);
                    fixLin(&bw.dsa.wv, tb_base, mb_base);
                    fixLin(&bw.dsa.wo, tb_base, mb_base);
                    bw.dsa.idx_q_norm_w += tb_base;
                    bw.dsa.idx_q_norm_b += tb_base;
                    bw.dsa.idx_k_norm_w += tb_base;
                    bw.dsa.idx_k_norm_b += tb_base;
                    fixLin(&bw.dsa.idx_wq_b, tb_base, mb_base);
                    fixLin(&bw.dsa.idx_wk, tb_base, mb_base);
                    fixLin(&bw.dsa.idx_weights_proj, tb_base, mb_base);
                },
            }
            switch (spec.ffn) {
                .none => {},
                .dense => {
                    bw.ffn_conn.read_logit += tb_base;
                    bw.ffn_conn.write_logit += tb_base;
                    bw.ffn_conn.retention_logit += tb_base;
                    bw.ffn_norm += tb_base;
                    fixLin(&bw.dense_ffn.w1, tb_base, mb_base);
                    fixLin(&bw.dense_ffn.w2, tb_base, mb_base);
                },
                .moe => {
                    bw.ffn_conn.read_logit += tb_base;
                    bw.ffn_conn.write_logit += tb_base;
                    bw.ffn_conn.retention_logit += tb_base;
                    bw.ffn_norm += tb_base;
                    bw.moe.shortcut_read_logit += tb_base;
                    bw.moe.shortcut_pre_norm += tb_base;
                    fixLin(&bw.moe.gate, tb_base, mb_base);
                    bw.moe.router_biases += tb_base;
                    fixLin(&bw.moe.down_proj, tb_base, mb_base);
                    bw.moe.routed_norm += tb_base;
                    fixLin(&bw.moe.up_proj, tb_base, mb_base);
                    fixLin(&bw.moe.shared_w1, tb_base, mb_base);
                    fixLin(&bw.moe.shared_w2, tb_base, mb_base);
                    if (load_experts_resident) {
                        bw.moe.w1_codes += eb_base;
                        bw.moe.w1_scales += eb_base;
                        bw.moe.w2_codes += eb_base;
                        bw.moe.w2_scales += eb_base;
                    }
                },
            }
        }
        if (mtp.loaded) {
            mtp.norm_e += tb_base;
            mtp.norm_h += tb_base;
            fixLin(&mtp.linear, tb_base, mb_base);
            mtp.final_norm += tb_base;
            mtp.attn_norm += tb_base;
            fixLin(&mtp.dsa.wq, tb_base, mb_base);
            fixLin(&mtp.dsa.wk, tb_base, mb_base);
            fixLin(&mtp.dsa.wv, tb_base, mb_base);
            fixLin(&mtp.dsa.wo, tb_base, mb_base);
            mtp.ffn_norm += tb_base;
            if (cfg.mtp_shortcut_moe) mtp.moe.shortcut_pre_norm += tb_base;
            fixLin(&mtp.moe.gate, tb_base, mb_base);
            mtp.moe.router_biases += tb_base;
            fixLin(&mtp.moe.down_proj, tb_base, mb_base);
            mtp.moe.routed_norm += tb_base;
            fixLin(&mtp.moe.up_proj, tb_base, mb_base);
            fixLin(&mtp.moe.shared_w1, tb_base, mb_base);
            fixLin(&mtp.moe.shared_w2, tb_base, mb_base);
            mtp.moe.w1_codes += eb_base;
            mtp.moe.w1_scales += eb_base;
            mtp.moe.w2_codes += eb_base;
            mtp.moe.w2_scales += eb_base;
        }

        // 1. Parallel copy of all direct BF16 & MXFP4 expert weights
        std.mem.sort(CopyJob, copy_jobs.items, {}, struct {
            fn lessThan(_: void, a: CopyJob, b: CopyJob) bool {
                if (a.info.shard_idx != b.info.shard_idx) return a.info.shard_idx < b.info.shard_idx;
                return a.info.data_offset < b.info.data_offset;
            }
        }.lessThan);

        const n_workers = @max(@as(usize, 1), @min(num_threads, 16));
        var next_idx = std.atomic.Value(usize).init(0);
        var failed = std.atomic.Value(bool).init(false);

        const WorkerCtx = struct {
            driver: *const cuda.Driver,
            ctx_handle: abi.Context,
            index: *const st.SafetensorsIndex,
            jobs: []const CopyJob,
            tb_base: abi.DevicePtr,
            eb_base: abi.DevicePtr,
            next_idx: *std.atomic.Value(usize),
            failed: *std.atomic.Value(bool),

            fn run(wctx: *@This()) void {
                if (wctx.driver.api.cuCtxSetCurrent(wctx.ctx_handle) != abi.success) {
                    wctx.failed.store(true, .release);
                    return;
                }
                const chunk_size: usize = 16 * 1024 * 1024;
                var hbuf = cuda.HostBuffer.alloc(wctx.driver, chunk_size) catch {
                    wctx.failed.store(true, .release);
                    return;
                };
                defer hbuf.free();
                const stage = hbuf.slice(u8);

                while (!wctx.failed.load(.acquire)) {
                    const start = wctx.next_idx.fetchAdd(16, .monotonic);
                    if (start >= wctx.jobs.len) break;
                    const end = if (start + 16 < wctx.jobs.len) start + 16 else wctx.jobs.len;
                    for (wctx.jobs[start..end]) |job| {
                        const fd = wctx.index.shards[job.info.shard_idx].fd;
                        const total: usize = @intCast(job.info.nbytes);
                        const dst_base = (if (job.dst_buf_idx == 0) wctx.tb_base else wctx.eb_base) + job.dst_offset;
                        var off: usize = 0;
                        while (off < total) {
                            const rem_b = total - off;
                            const take = if (rem_b < chunk_size) rem_b else chunk_size;
                            var got: usize = 0;
                            while (got < take) {
                                const n = std.c.pread(fd, stage.ptr + got, take - got, @intCast(job.info.data_offset + off + got));
                                if (n <= 0) {
                                    wctx.failed.store(true, .release);
                                    return;
                                }
                                got += @intCast(n);
                            }
                            if (wctx.driver.api.cuMemcpyHtoD_v2(dst_base + off, stage.ptr, take) != abi.success) {
                                wctx.failed.store(true, .release);
                                return;
                            }
                            off += take;
                        }
                        if (job.dst_buf_idx == 1) {
                            _ = std.os.linux.fadvise(fd, @intCast(job.info.data_offset), @intCast(total), 4);
                        }
                    }
                }
            }
        };

        var wctx = WorkerCtx{
            .driver = driver,
            .ctx_handle = ctx_handle,
            .index = index,
            .jobs = copy_jobs.items,
            .tb_base = tb_base,
            .eb_base = eb_base,
            .next_idx = &next_idx,
            .failed = &failed,
        };
        var threads: [16]std.Thread = undefined;
        for (0..n_workers) |wi| threads[wi] = try std.Thread.spawn(.{}, WorkerCtx.run, .{&wctx});
        for (0..n_workers) |wi| threads[wi].join();
        if (failed.load(.acquire)) return error.WeightLoadFailed;


        // 1b. Copy compacted router gate/bias rows for --expert-map
        if (compact_jobs.items.len > 0) {
            for (compact_jobs.items) |cj| {
                const full_nb: usize = @intCast(cj.info.nbytes);
                const full_buf = try gpa.alloc(u8, full_nb);
                defer gpa.free(full_buf);
                const fd = index.shards[cj.info.shard_idx].fd;
                var got: usize = 0;
                while (got < full_nb) {
                    const n = std.c.pread(fd, full_buf.ptr + got, full_nb - got, @intCast(cj.info.data_offset + got));
                    if (n <= 0) return error.WeightLoadFailed;
                    got += @intCast(n);
                }
                const out_nb = cj.keep_ids.len * cj.row_bytes;
                const out_buf = try gpa.alloc(u8, out_nb);
                defer gpa.free(out_buf);
                for (cj.keep_ids, 0..) |orig_id, ci| {
                    const src_off = @as(usize, orig_id) * cj.row_bytes;
                    @memcpy(out_buf[ci * cj.row_bytes .. (ci + 1) * cj.row_bytes], full_buf[src_off .. src_off + cj.row_bytes]);
                }
                if (driver.api.cuMemcpyHtoD_v2(tb_base + cj.dst_offset, out_buf.ptr, out_nb) != abi.success) {
                    return error.WeightLoadFailed;
                }
            }
        }

        // 2. Stream & quantize MXFP8 weights on GPU + build Draft-Only MXFP4 LM-Head!
        var q_stream = try cuda.Stream.init(driver, true);
        defer q_stream.deinit();

        const max_chunk_elems: usize = 8 * 1024 * 1024; // 8M bf16 = 16 MiB
        if (quant_jobs.items.len > 0 or (mtp.loaded and lm_head.scale != 0)) {
            var d_w_stage = try cuda.DeviceBuffer.alloc(driver, max_chunk_elems * 2);
            defer d_w_stage.free();
            var d_s_stage = try cuda.DeviceBuffer.alloc(driver, (max_chunk_elems / 32) * 4);
            defer d_s_stage.free();
            const hw = try gpa.alloc(u8, max_chunk_elems * 2);
            defer gpa.free(hw);
            const hs = try gpa.alloc(u8, (max_chunk_elems / 32) * 4);
            defer gpa.free(hs);

            for (quant_jobs.items) |qj| {
                var elem_off: usize = 0;
                while (elem_off < qj.num_elements) {
                    const rem: usize = qj.num_elements - elem_off;
                    const take_elems: usize = if (rem < max_chunk_elems) rem else max_chunk_elems;
                    const w_bytes: usize = take_elems * 2;
                    const fd_w = index.shards[qj.w_info.shard_idx].fd;
                    var got: usize = 0;
                    while (got < w_bytes) {
                        const n = std.c.pread(fd_w, hw.ptr + got, w_bytes - got, @intCast(qj.w_info.data_offset + elem_off * 2 + got));
                        if (n <= 0) return error.PreadFailed;
                        got += @intCast(n);
                    }
                    try d_w_stage.upload(0, hw[0..w_bytes]);

                    var s_dev: abi.DevicePtr = 0;
                    if (qj.qscale_info) |si| {
                        const s_bytes: usize = (take_elems / 32) * 4;
                        const fd_s = index.shards[si.shard_idx].fd;
                        var sgot: usize = 0;
                        while (sgot < s_bytes) {
                            const n = std.c.pread(fd_s, hs.ptr + sgot, s_bytes - sgot, @intCast(si.data_offset + (elem_off / 32) * 4 + sgot));
                            if (n <= 0) return error.PreadFailed;
                            sgot += @intCast(n);
                        }
                        try driver.check(driver.api.cuMemcpyHtoD_v2(d_s_stage.ptr, hs.ptr, s_bytes), "cuMemcpyHtoD_s");
                        s_dev = d_s_stage.ptr;
                    }

                    try kernels.quantBf16ToMxfp8(
                        d_w_stage.ptr,
                        s_dev,
                        mb_base + qj.dst_q_offset + elem_off,
                        mb_base + qj.dst_s_offset + (elem_off / 32),
                        take_elems,
                        q_stream,
                    );
                    try q_stream.synchronize();
                    elem_off += take_elems;
                }
            }

            // If MTP is enabled AND target lm_head was quantized to MXFP8, stream output.weight from disk directly into Draft-MXFP4!
            if (mtp.loaded and lm_head.scale != 0) {
                const out_info = index.get("output.weight").?;
                const fd_o = index.shards[out_info.shard_idx].fd;
                var elem_off: usize = 0;
                while (elem_off < lm_elems) {
                    const rem: usize = lm_elems - elem_off;
                    const take_elems: usize = if (rem < max_chunk_elems) rem else max_chunk_elems;
                    const w_bytes: usize = take_elems * 2;
                    var got: usize = 0;
                    while (got < w_bytes) {
                        const n = std.c.pread(fd_o, hw.ptr + got, w_bytes - got, @intCast(out_info.data_offset + elem_off * 2 + got));
                        if (n <= 0) return error.PreadFailed;
                        got += @intCast(n);
                    }
                    try d_w_stage.upload(0, hw[0..w_bytes]);
                    try kernels.quantBf16ToMxfp4(
                        d_w_stage.ptr,
                        mtp.draft_lm_head.codes + (elem_off / 2),
                        mtp.draft_lm_head.scales + (elem_off / 32),
                        take_elems,
                        q_stream,
                    );
                    try q_stream.synchronize();
                    elem_off += take_elems;
                }
            }
        }

        // If MTP is enabled AND target lm_head is resident BF16, quantize directly on GPU in ~15 ms!
        if (mtp.loaded and lm_head.scale == 0) {
            try kernels.quantBf16ToMxfp4(lm_head.data, mtp.draft_lm_head.codes, mtp.draft_lm_head.scales, lm_elems, q_stream);
            try q_stream.synchronize();
        }


        // 3. 8-thread parallel stream & GPU-quantize MXFP4 -> H2/H3 experts (0 extra disk space, page-cache-evicted!)
        if (expert_h2_jobs.items.len > 0) {
            std.mem.sort(ExpertH2Job, expert_h2_jobs.items, {}, struct {
                fn lessThan(_: void, a: ExpertH2Job, b: ExpertH2Job) bool {
                    if (a.w_info.shard_idx != b.w_info.shard_idx) return a.w_info.shard_idx < b.w_info.shard_idx;
                    return a.w_info.data_offset < b.w_info.data_offset;
                }
            }.lessThan);

            const n_q_workers: usize = 8;
            const max_w_bytes: usize = 8 * 1024 * 1024;
            const max_s_bytes: usize = 1 * 1024 * 1024;

            var d_ew_arr: [n_q_workers]cuda.DeviceBuffer = undefined;
            var d_es_arr: [n_q_workers]cuda.DeviceBuffer = undefined;
            var q_streams: [n_q_workers]cuda.Stream = undefined;
            var hw_arr: [n_q_workers][]u8 = undefined;
            var hs_arr: [n_q_workers][]u8 = undefined;
            for (0..n_q_workers) |wi| {
                d_ew_arr[wi] = try cuda.DeviceBuffer.alloc(driver, max_w_bytes);
                d_es_arr[wi] = try cuda.DeviceBuffer.alloc(driver, max_s_bytes);
                q_streams[wi] = try cuda.Stream.init(driver, true);
                hw_arr[wi] = try gpa.alloc(u8, max_w_bytes);
                hs_arr[wi] = try gpa.alloc(u8, max_s_bytes);
            }
            defer {
                for (0..n_q_workers) |wi| {
                    d_ew_arr[wi].free();
                    d_es_arr[wi].free();
                    q_streams[wi].deinit();
                    gpa.free(hw_arr[wi]);
                    gpa.free(hs_arr[wi]);
                }
            }

            var q_next = std.atomic.Value(usize).init(0);
            var q_failed = std.atomic.Value(bool).init(false);

            const QuantWorkerCtx = struct {
                driver: *const cuda.Driver,
                ctx_handle: abi.Context,
                kernels: *const km.Kernels,
                index: *const st.SafetensorsIndex,
                jobs: []const ExpertH2Job,
                eb_base: abi.DevicePtr,
                quant_mode: QuantMode,
                d_ew: []const cuda.DeviceBuffer,
                d_es: []const cuda.DeviceBuffer,
                streams: []const cuda.Stream,
                hw: []const []u8,
                hs: []const []u8,
                next_idx: *std.atomic.Value(usize),
                failed: *std.atomic.Value(bool),

                fn run(ctx: *const @This(), wi: usize) void {
                    if (ctx.driver.api.cuCtxSetCurrent(ctx.ctx_handle) != abi.success) {
                        ctx.failed.store(true, .release);
                        return;
                    }
                    const d_ew_ptr = ctx.d_ew[wi].ptr;
                    const d_es_ptr = ctx.d_es[wi].ptr;
                    const stream = ctx.streams[wi];
                    const hw_e = ctx.hw[wi];
                    const hs_e = ctx.hs[wi];
                    while (true) {
                        if (ctx.failed.load(.acquire)) return;
                        const ji = ctx.next_idx.fetchAdd(1, .monotonic);
                        if (ji >= ctx.jobs.len) break;
                        const ej = ctx.jobs[ji];
                        const wnb: usize = @intCast(ej.w_info.nbytes);
                        const snb: usize = @intCast(ej.s_info.nbytes);
                        const fd_w = ctx.index.shards[ej.w_info.shard_idx].fd;
                        const fd_s = ctx.index.shards[ej.s_info.shard_idx].fd;
                        var got: usize = 0;
                        while (got < wnb) {
                            const n = std.c.pread(fd_w, hw_e.ptr + got, wnb - got, @intCast(ej.w_info.data_offset + got));
                            if (n <= 0) { ctx.failed.store(true, .release); return; }
                            got += @intCast(n);
                        }
                        got = 0;
                        while (got < snb) {
                            const n = std.c.pread(fd_s, hs_e.ptr + got, snb - got, @intCast(ej.s_info.data_offset + got));
                            if (n <= 0) { ctx.failed.store(true, .release); return; }
                            got += @intCast(n);
                        }
                        if (ctx.driver.api.cuMemcpyHtoDAsync_v2(d_ew_ptr, hw_e.ptr, wnb, stream.handle) != abi.success) {
                            ctx.failed.store(true, .release); return;
                        }
                        if (ctx.driver.api.cuMemcpyHtoDAsync_v2(d_es_ptr, hs_e.ptr, snb, stream.handle) != abi.success) {
                            ctx.failed.store(true, .release); return;
                        }
                        const q_res = if (ctx.quant_mode == .h3)
                            ctx.kernels.quantMxfp4ToH3(d_ew_ptr, d_es_ptr, ctx.eb_base + ej.dst_codes_off, ctx.eb_base + ej.dst_scales_off, ej.rows, ej.cols, stream)
                        else
                            ctx.kernels.quantMxfp4ToH2(d_ew_ptr, d_es_ptr, ctx.eb_base + ej.dst_codes_off, ctx.eb_base + ej.dst_scales_off, ej.rows, ej.cols, stream);
                        q_res catch { ctx.failed.store(true, .release); return; };
                        stream.synchronize() catch { ctx.failed.store(true, .release); return; };
                        // Evict raw shard pages immediately so 206 GiB Flash never fills OS page cache!
                        _ = std.os.linux.fadvise(fd_w, @intCast(ej.w_info.data_offset), @intCast(wnb), 4);
                        _ = std.os.linux.fadvise(fd_s, @intCast(ej.s_info.data_offset), @intCast(snb), 4);
                    }
                }
            };

            const qwctx = QuantWorkerCtx{
                .driver = driver,
                .ctx_handle = ctx_handle,
                .kernels = kernels,
                .index = index,
                .jobs = expert_h2_jobs.items,
                .eb_base = eb_base,
                .quant_mode = quant_mode,
                .d_ew = &d_ew_arr,
                .d_es = &d_es_arr,
                .streams = &q_streams,
                .hw = &hw_arr,
                .hs = &hs_arr,
                .next_idx = &q_next,
                .failed = &q_failed,
            };
            var q_threads: [n_q_workers]std.Thread = undefined;
            for (0..n_q_workers) |wi| q_threads[wi] = try std.Thread.spawn(.{}, QuantWorkerCtx.run, .{ &qwctx, wi });
            for (0..n_q_workers) |wi| q_threads[wi].join();
            if (q_failed.load(.acquire)) return error.WeightLoadFailed;
        }

        var timer_ts1: std.c.timespec = undefined;
        _ = std.c.clock_gettime(.MONOTONIC, &timer_ts1);
        const dt_ns: i128 = (@as(i128, timer_ts1.sec) - @as(i128, timer_ts0.sec)) * 1_000_000_000 +
            (@as(i128, timer_ts1.nsec) - @as(i128, timer_ts0.nsec));

        return .{
            .gpa = gpa,
            .trunk_buf = trunk_buf,
            .mxfp8_buf = mxfp8_buf,
            .experts_buf = experts_buf,
            .draft_lm_buf = draft_lm_buf,
            .tok_embeddings = tb_base + off_emb,
            .wide_readout_logit = tb_base + off_wr,
            .final_norm = tb_base + off_norm,
            .lm_head = lm_head,
            .blocks = blocks,
            .mtp = mtp,
            .experts_h2 = (quant_mode == .h2),
            .experts_h3 = (quant_mode == .h3),
            .total_bytes = trunk_cursor + mxfp8_cursor + exp_cursor + (if (mtp.loaded) draft_lm_total else 0),
            .load_ms = @as(f64, @floatFromInt(dt_ns)) / 1e6,
        };
    }
};
