//! Mistral 5 NemoChonk CUDA Inference Engine (Nano 95B resident + Flash 422B --ssd-experts).
//! Features:
//! - Full-model M=1 & M=4 verify CUDA Graphs + 4 MTP sync graphs (T=1..4)
//! - Exact GDP Householder-3 & Conv1D snapshot rollback for bit-exact MTP=3 parity
//! - Singleton-split grouped MXFP4 MoE (M=2..4) + Expert-grouped prefill MoE (T>4)
//! - Shortcut-MoE async O_DIRECT NVMe overlap via residency.SSDExpertCache (--ssd-experts)
//! - Chunked prefill + streaming token callbacks for OpenAI SSE server
const std = @import("std");
const cuda = @import("cuda");
const abi = cuda.abi;
const config = @import("config.zig");
const kernels_mod = @import("kernels.zig");
const weights_mod = @import("weights.zig");
const residency_mod = @import("residency.zig");
const Allocator = std.mem.Allocator;

pub const ParityCapture = struct {
    capture_embed: bool = false,
    after_embed: ?[]f32 = null,
    after_layer0: ?[]f32 = null,
    after_layer1: ?[]f32 = null,
    after_layer2: ?[]f32 = null,
    moe0_router_logits: ?[]f32 = null,
    after_layer3: ?[]f32 = null,
    after_norm: ?[]f32 = null,

    pub fn deinit(self: *ParityCapture, gpa: Allocator) void {
        if (self.after_embed) |b| gpa.free(b);
        if (self.after_layer0) |b| gpa.free(b);
        if (self.after_layer1) |b| gpa.free(b);
        if (self.after_layer2) |b| gpa.free(b);
        if (self.moe0_router_logits) |b| gpa.free(b);
        if (self.after_layer3) |b| gpa.free(b);
        if (self.after_norm) |b| gpa.free(b);
    }
};

pub const MtpStats = struct {
    verify_cycles: usize = 0,
    total_accepted: usize = 0,
    draft_accepted: usize = 0,

    pub fn avgAccept(self: MtpStats) f64 {
        if (self.verify_cycles == 0) return 1.0;
        return @as(f64, @floatFromInt(self.total_accepted)) / @as(f64, @floatFromInt(self.verify_cycles));
    }
};

pub const TokenCallback = *const fn (ctx: *anyopaque, tok_id: u32) void;

pub const Engine = struct {
    route_saliency: ?[][512]f64 = null,
    route_counts: ?[][512]u64 = null,
    gpa: Allocator,
    driver: *const cuda.Driver,
    cfg: *const config.ModelConfig,
    k: *const kernels_mod.Kernels,
    w: *const weights_mod.ModelWeights,
    stream: cuda.Stream,
    use_graphs: bool,
    max_seq: usize,
    max_batch: usize,
    seq_pos: usize = 0,
    prefill_d1: u32 = 0,
    prefill_last_h_idx: usize = 0,
    prefill_prompt_len: usize = 0,

    // Optional Flash 422B --ssd-experts residency manager
    ssd_cache: ?*residency_mod.SSDExpertCache = null,

    // Captured CUDA Graphs
    m1_graph_exec: ?cuda.graph.Exec = null,
    verify_graphs: [8]?cuda.graph.Exec = .{ null, null, null, null, null, null, null, null },
    mtp_graphs: [8]?cuda.graph.Exec = .{ null, null, null, null, null, null, null, null },

    // Pinned host transfer buffers
    h_tok_pin: cuda.HostBuffer,
    h_pos_pin: cuda.HostBuffer,
    h_arg_pin: cuda.HostBuffer,
    h_topk_pin: cuda.HostBuffer,
    h_ptrs_pin: cuda.HostBuffer,

    // Recurrent GDP & DSA KV caches
    gdp_states: cuda.DeviceBuffer,
    gdp_conv_q: cuda.DeviceBuffer,
    gdp_conv_k: cuda.DeviceBuffer,
    gdp_conv_v: cuda.DeviceBuffer,
    dsa_kv: cuda.DeviceBuffer,

    // MTP rollback snapshots (4 slots per GDP layer)
    gdp_states_snap: cuda.DeviceBuffer,
    gdp_conv_q_snap: cuda.DeviceBuffer,
    gdp_conv_k_snap: cuda.DeviceBuffer,
    gdp_conv_v_snap: cuda.DeviceBuffer,

    // MTP 1-layer KV cache & scratch
    mtp_kv: cuda.DeviceBuffer,
    d_mtp_pos: cuda.DeviceBuffer,
    d_mtp_tok: cuda.DeviceBuffer,
    d_mtp_h_in: cuda.DeviceBuffer,
    d_mtp_concat: cuda.DeviceBuffer,
    d_mtp_x: cuda.DeviceBuffer,
    d_mtp_res: cuda.DeviceBuffer,
    d_mtp_h_out: cuda.DeviceBuffer,

    // Target scratch activation buffers
    d_tok_ids: cuda.DeviceBuffer,
    d_seq_pos: cuda.DeviceBuffer,
    d_streams: cuda.DeviceBuffer,
    d_normed: cuda.DeviceBuffer,
    d_shortcut: cuda.DeviceBuffer,
    d_mixer_out: cuda.DeviceBuffer,
    d_shared_out: cuda.DeviceBuffer,
    d_routed_out: cuda.DeviceBuffer,
    d_q: cuda.DeviceBuffer,
    d_k: cuda.DeviceBuffer,
    d_v: cuda.DeviceBuffer,
    d_gate: cuda.DeviceBuffer,
    d_decay: cuda.DeviceBuffer,
    d_beta: cuda.DeviceBuffer,
    d_attn_out: cuda.DeviceBuffer,
    d_onorm_out: cuda.DeviceBuffer,
    d_ffn_mid: cuda.DeviceBuffer,
    d_router_logits: cuda.DeviceBuffer,
    d_topk_ids: cuda.DeviceBuffer,
    d_topk_weights: cuda.DeviceBuffer,
    d_w1_ptrs: cuda.DeviceBuffer,
    d_s1_ptrs: cuda.DeviceBuffer,
    d_w2_ptrs: cuda.DeviceBuffer,
    d_s2_ptrs: cuda.DeviceBuffer,
    d_u_count: cuda.DeviceBuffer,
    d_u_mask: cuda.DeviceBuffer,
    d_u_slots: cuda.DeviceBuffer,
    d_pf_counts: cuda.DeviceBuffer,
    d_pf_offsets: cuda.DeviceBuffer,
    d_pf_active: cuda.DeviceBuffer,
    d_pf_act_cnt: cuda.DeviceBuffer,
    d_pf_sorted: cuda.DeviceBuffer,
    d_latent_in: cuda.DeviceBuffer,
    d_moe_mid: cuda.DeviceBuffer,
    d_moe_part: cuda.DeviceBuffer,
    d_latent_norm: cuda.DeviceBuffer,

    // Logits & 2-stage argmax (sized for 4 rows in M=4 verify)
    d_logits: cuda.DeviceBuffer,
    d_arg_vals: cuda.DeviceBuffer,
    d_arg_idxs: cuda.DeviceBuffer,
    d_argmax: cuda.DeviceBuffer,
    d_f32_tmp: cuda.DeviceBuffer,

    pub fn init(
        gpa: Allocator,
        driver: *const cuda.Driver,
        cfg: *const config.ModelConfig,
        k: *const kernels_mod.Kernels,
        w: *const weights_mod.ModelWeights,
        max_seq: usize,
        max_batch: usize,
        use_graphs: bool,
    ) !Engine {
        const stream = try cuda.Stream.init(driver, true);
        const D = cfg.dim;
        const gdp_q_dim = cfg.gdp_n_qk_heads * cfg.gdp_qk_head_dim;
        const gdp_k_dim = gdp_q_dim * cfg.gdp_num_householder;
        const gdp_v_out = cfg.gdp_n_v_heads * cfg.gdp_v_head_dim;
        const gdp_v_dim = gdp_v_out * cfg.gdp_num_householder;
        const dsa_q_dim = cfg.n_heads * cfg.head_dim;
        const max_q = @max(gdp_q_dim, dsa_q_dim);
        const max_attn_out = @max(gdp_v_out, dsa_q_dim);

        const gdp_state_per_layer = cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim * @sizeOf(f32);
        const conv_q_per_layer = 3 * gdp_q_dim * 2;
        const conv_k_per_layer = 3 * gdp_k_dim * 2;
        const conv_v_per_layer = 3 * gdp_v_dim * 2;
        const snap_slots: usize = 8;
        const ptr_slots = @max(max_batch * cfg.moe_topk, 128);

        var eng = Engine{
            .gpa = gpa,
            .driver = driver,
            .cfg = cfg,
            .k = k,
            .w = w,
            .stream = stream,
            .use_graphs = use_graphs,
            .max_seq = max_seq,
            .max_batch = max_batch,
            .h_tok_pin = try cuda.HostBuffer.alloc(driver, 256),
            .h_pos_pin = try cuda.HostBuffer.alloc(driver, 64),
            .h_arg_pin = try cuda.HostBuffer.alloc(driver, 256),
            .h_topk_pin = try cuda.HostBuffer.alloc(driver, 256 * @sizeOf(i32)),
            .h_ptrs_pin = try cuda.HostBuffer.alloc(driver, 4 * 256 * @sizeOf(u64)),
            .gdp_states = try cuda.DeviceBuffer.alloc(driver, cfg.num_gdp_layers * gdp_state_per_layer),
            .gdp_conv_q = try cuda.DeviceBuffer.alloc(driver, cfg.num_gdp_layers * conv_q_per_layer),
            .gdp_conv_k = try cuda.DeviceBuffer.alloc(driver, cfg.num_gdp_layers * conv_k_per_layer),
            .gdp_conv_v = try cuda.DeviceBuffer.alloc(driver, cfg.num_gdp_layers * conv_v_per_layer),
            .dsa_kv = try cuda.DeviceBuffer.alloc(driver, cfg.num_dsa_layers * max_seq * 528),
            .gdp_states_snap = try cuda.DeviceBuffer.alloc(driver, cfg.num_gdp_layers * snap_slots * gdp_state_per_layer),
            .gdp_conv_q_snap = try cuda.DeviceBuffer.alloc(driver, cfg.num_gdp_layers * snap_slots * conv_q_per_layer),
            .gdp_conv_k_snap = try cuda.DeviceBuffer.alloc(driver, cfg.num_gdp_layers * snap_slots * conv_k_per_layer),
            .gdp_conv_v_snap = try cuda.DeviceBuffer.alloc(driver, cfg.num_gdp_layers * snap_slots * conv_v_per_layer),
            .mtp_kv = try cuda.DeviceBuffer.alloc(driver, max_seq * 528),
            .d_mtp_pos = try cuda.DeviceBuffer.alloc(driver, @sizeOf(i32)),
            .d_mtp_tok = try cuda.DeviceBuffer.alloc(driver, max_batch * @sizeOf(i32)),
            .d_mtp_h_in = try cuda.DeviceBuffer.alloc(driver, max_batch * D * 2),
            .d_mtp_concat = try cuda.DeviceBuffer.alloc(driver, max_batch * 2 * D * 2),
            .d_mtp_x = try cuda.DeviceBuffer.alloc(driver, max_batch * D * 2),
            .d_mtp_res = try cuda.DeviceBuffer.alloc(driver, max_batch * D * 2),
            .d_mtp_h_out = try cuda.DeviceBuffer.alloc(driver, max_batch * D * 2),
            .d_tok_ids = try cuda.DeviceBuffer.alloc(driver, max_batch * @sizeOf(i32)),
            .d_seq_pos = try cuda.DeviceBuffer.alloc(driver, @sizeOf(i32)),
            .d_streams = try cuda.DeviceBuffer.alloc(driver, max_batch * cfg.num_residuals * D * 2),
            .d_normed = try cuda.DeviceBuffer.alloc(driver, max_batch * D * 2),
            .d_shortcut = try cuda.DeviceBuffer.alloc(driver, max_batch * D * 2),
            .d_mixer_out = try cuda.DeviceBuffer.alloc(driver, max_batch * D * 2),
            .d_shared_out = try cuda.DeviceBuffer.alloc(driver, max_batch * D * 2),
            .d_routed_out = try cuda.DeviceBuffer.alloc(driver, max_batch * D * 2),
            .d_q = try cuda.DeviceBuffer.alloc(driver, max_batch * max_q * 2),
            .d_k = try cuda.DeviceBuffer.alloc(driver, max_batch * gdp_k_dim * 2),
            .d_v = try cuda.DeviceBuffer.alloc(driver, max_batch * gdp_v_dim * 2),
            .d_gate = try cuda.DeviceBuffer.alloc(driver, max_batch * gdp_v_out * 2),
            .d_decay = try cuda.DeviceBuffer.alloc(driver, max_batch * cfg.gdp_n_v_heads * 2),
            .d_beta = try cuda.DeviceBuffer.alloc(driver, max_batch * cfg.gdp_n_v_heads * cfg.gdp_num_householder * 2),
            .d_attn_out = try cuda.DeviceBuffer.alloc(driver, max_batch * max_attn_out * 2),
            .d_onorm_out = try cuda.DeviceBuffer.alloc(driver, max_batch * gdp_v_out * 2),
            .d_ffn_mid = try cuda.DeviceBuffer.alloc(driver, max_batch * cfg.hidden_dim * 2),
            .d_router_logits = try cuda.DeviceBuffer.alloc(driver, max_batch * cfg.moe_num_experts * @sizeOf(f32)),
            .d_topk_ids = try cuda.DeviceBuffer.alloc(driver, max_batch * cfg.moe_topk * @sizeOf(i32)),
            .d_topk_weights = try cuda.DeviceBuffer.alloc(driver, max_batch * cfg.moe_topk * @sizeOf(f32)),
            .d_w1_ptrs = try cuda.DeviceBuffer.alloc(driver, ptr_slots * @sizeOf(u64)),
            .d_s1_ptrs = try cuda.DeviceBuffer.alloc(driver, ptr_slots * @sizeOf(u64)),
            .d_w2_ptrs = try cuda.DeviceBuffer.alloc(driver, ptr_slots * @sizeOf(u64)),
            .d_s2_ptrs = try cuda.DeviceBuffer.alloc(driver, ptr_slots * @sizeOf(u64)),
            .d_u_count = try cuda.DeviceBuffer.alloc(driver, 2 * @sizeOf(i32)),
            .d_u_mask = try cuda.DeviceBuffer.alloc(driver, 128 * @sizeOf(i32)),
            .d_u_slots = try cuda.DeviceBuffer.alloc(driver, 128 * 8 * @sizeOf(i32)),
            .d_pf_counts = try cuda.DeviceBuffer.alloc(driver, 512 * @sizeOf(i32)),
            .d_pf_offsets = try cuda.DeviceBuffer.alloc(driver, 513 * @sizeOf(i32)),
            .d_pf_active = try cuda.DeviceBuffer.alloc(driver, 512 * @sizeOf(i32)),
            .d_pf_act_cnt = try cuda.DeviceBuffer.alloc(driver, @sizeOf(i32)),
            .d_pf_sorted = try cuda.DeviceBuffer.alloc(driver, max_batch * cfg.moe_topk * @sizeOf(i32)),
            .d_latent_in = try cuda.DeviceBuffer.alloc(driver, max_batch * cfg.moe_latent_dim * 2),
            .d_moe_mid = try cuda.DeviceBuffer.alloc(driver, max_batch * cfg.moe_topk * cfg.moe_expert_hidden_dim * 2),
            .d_moe_part = try cuda.DeviceBuffer.alloc(driver, max_batch * cfg.moe_topk * cfg.moe_latent_dim * @sizeOf(f32)),
            .d_latent_norm = try cuda.DeviceBuffer.alloc(driver, max_batch * cfg.moe_latent_dim * 2),
            .d_logits = try cuda.DeviceBuffer.alloc(driver, 8 * cfg.vocab_size * @sizeOf(f32)),
            .d_arg_vals = try cuda.DeviceBuffer.alloc(driver, 64 * @sizeOf(f32)),
            .d_arg_idxs = try cuda.DeviceBuffer.alloc(driver, 64 * @sizeOf(i32)),
            .d_argmax = try cuda.DeviceBuffer.alloc(driver, 8 * @sizeOf(i32)),
            .d_f32_tmp = try cuda.DeviceBuffer.alloc(driver, max_batch * cfg.num_residuals * D * @sizeOf(f32)),
        };
        try eng.reset();
        return eng;
    }

    pub fn deinit(self: *Engine) void {
        if (self.m1_graph_exec) |*ge| ge.deinit();
        for (&self.verify_graphs) |*vg| if (vg.*) |*ge| ge.deinit();
        for (&self.mtp_graphs) |*mg| if (mg.*) |*ge| ge.deinit();
        self.h_tok_pin.free();
        self.h_pos_pin.free();
        self.h_arg_pin.free();
        self.h_topk_pin.free();
        self.h_ptrs_pin.free();
        self.gdp_states.free();
        self.gdp_conv_q.free();
        self.gdp_conv_k.free();
        self.gdp_conv_v.free();
        self.dsa_kv.free();
        self.gdp_states_snap.free();
        self.gdp_conv_q_snap.free();
        self.gdp_conv_k_snap.free();
        self.gdp_conv_v_snap.free();
        self.mtp_kv.free();
        self.d_mtp_pos.free();
        self.d_mtp_tok.free();
        self.d_mtp_h_in.free();
        self.d_mtp_concat.free();
        self.d_mtp_x.free();
        self.d_mtp_res.free();
        self.d_mtp_h_out.free();
        self.d_tok_ids.free();
        self.d_seq_pos.free();
        self.d_streams.free();
        self.d_normed.free();
        self.d_shortcut.free();
        self.d_mixer_out.free();
        self.d_shared_out.free();
        self.d_routed_out.free();
        self.d_q.free();
        self.d_k.free();
        self.d_v.free();
        self.d_gate.free();
        self.d_decay.free();
        self.d_beta.free();
        self.d_attn_out.free();
        self.d_onorm_out.free();
        self.d_ffn_mid.free();
        self.d_router_logits.free();
        self.d_topk_ids.free();
        self.d_topk_weights.free();
        self.d_w1_ptrs.free();
        self.d_s1_ptrs.free();
        self.d_w2_ptrs.free();
        self.d_s2_ptrs.free();
        self.d_u_count.free();
        self.d_u_mask.free();
        self.d_u_slots.free();
        self.d_pf_counts.free();
        self.d_pf_offsets.free();
        self.d_pf_active.free();
        self.d_pf_act_cnt.free();
        self.d_pf_sorted.free();
        self.d_latent_in.free();
        self.d_moe_mid.free();
        self.d_moe_part.free();
        self.d_latent_norm.free();
        self.d_logits.free();
        self.d_arg_vals.free();
        self.d_arg_idxs.free();
        self.d_argmax.free();
        self.d_f32_tmp.free();
        self.stream.deinit();
    }

    pub fn reset(self: *Engine) !void {
        self.seq_pos = 0;
        self.prefill_prompt_len = 0;
        try self.driver.check(self.driver.api.cuMemsetD8Async(self.gdp_states.ptr, 0, self.gdp_states.len, self.stream.handle), "zero_gdp_st");
        try self.driver.check(self.driver.api.cuMemsetD8Async(self.gdp_conv_q.ptr, 0, self.gdp_conv_q.len, self.stream.handle), "zero_cq");
        try self.driver.check(self.driver.api.cuMemsetD8Async(self.gdp_conv_k.ptr, 0, self.gdp_conv_k.len, self.stream.handle), "zero_ck");
        try self.driver.check(self.driver.api.cuMemsetD8Async(self.gdp_conv_v.ptr, 0, self.gdp_conv_v.len, self.stream.handle), "zero_cv");
        try self.stream.synchronize();
    }

    fn dumpBf16AsF32(self: *Engine, dev_bf16: abi.DevicePtr, n: usize) ![]f32 {
        try self.k.bf16ToF32(dev_bf16, self.d_f32_tmp.ptr, n, self.stream);
        try self.stream.synchronize();
        const out = try self.gpa.alloc(f32, n);
        try self.d_f32_tmp.download(0, std.mem.sliceAsBytes(out));
        return out;
    }

    fn dumpF32(self: *Engine, dev_f32: abi.DevicePtr, n: usize) ![]f32 {
        try self.stream.synchronize();
        const out = try self.gpa.alloc(f32, n);
        try cuda.memory.download(self.driver, dev_f32, std.mem.sliceAsBytes(out));
        return out;
    }

    fn enqueueForward(self: *Engine, T: usize, verify_all_logits: bool, parity: ?*ParityCapture) !void {
        const cfg = self.cfg;
        const k = self.k;
        const D = cfg.dim;
        const gdp_q_dim = cfg.gdp_n_qk_heads * cfg.gdp_qk_head_dim;
        const gdp_k_dim = gdp_q_dim * cfg.gdp_num_householder;
        const gdp_v_out = cfg.gdp_n_v_heads * cfg.gdp_v_head_dim;
        const gdp_v_dim = gdp_v_out * cfg.gdp_num_householder;
        const dsa_q_dim = cfg.n_heads * cfg.head_dim;
        const dsa_kv_dim = cfg.n_kv_heads * cfg.head_dim;

        const want_embed = (parity != null and parity.?.capture_embed);
        try k.embedWideInit(self.d_tok_ids.ptr, self.w.tok_embeddings, self.d_streams.ptr, if (want_embed) self.d_normed.ptr else 0, T, D, cfg.num_residuals, self.stream);
        if (want_embed) parity.?.after_embed = try self.dumpBf16AsF32(self.d_normed.ptr, T * D);

        var first_moe_captured = false;
        var moe_idx: usize = 0;

        for (cfg.blocks, 0..) |spec, bi| {
            const bw = &self.w.blocks[bi];

            var ssd_ptrs_buf: [64]residency_mod.ExpertPtrs = undefined;
            var ssd_prefetched = false;
            if (spec.ffn == .moe and cfg.moe_shortcut_pos1) {
                try k.wideReadRms(self.d_streams.ptr, bw.moe.shortcut_read_logit, bw.moe.shortcut_pre_norm, self.d_shortcut.ptr, T, D, cfg.num_residuals, cfg.norm_eps, self.stream);
                if (self.ssd_cache) |cache| {
                    // SHORTCUT-MoE ASYNC NVMe OVERLAP: route NOW and kick off 8 O_DIRECT NVMe workers
                    // BEFORE GDP/DSA + Shared Expert execute on GPU!
                    const m_pre = bw.moe;
                    try k.linear(self.d_shortcut.ptr, m_pre.gate, self.d_router_logits.ptr, T, cfg.moe_num_experts, D, true, self.stream);
                    try k.moeRoute(self.d_router_logits.ptr, m_pre.router_biases, self.d_topk_ids.ptr, self.d_topk_weights.ptr, T, cfg.moe_num_experts, cfg.moe_topk, cfg.moe_routed_scale, cfg.moe_bias_space == .logit, self.stream);
                    const n_slots = T * cfg.moe_topk;
                    const h_topk = self.h_topk_pin.slice(i32);
                    try self.d_topk_ids.downloadAsync(0, std.mem.sliceAsBytes(h_topk[0..n_slots]), self.stream.handle);
                    try self.stream.synchronize();
                    if (self.route_saliency) |rs| {
                        if (self.route_counts) |rc| {
                            var h_wts_pf: [256 * 10]f32 = undefined;
                            if (n_slots <= h_wts_pf.len) {
                                try self.d_topk_weights.download(0, std.mem.sliceAsBytes(h_wts_pf[0..n_slots]));
                                for (0..n_slots) |si| {
                                    const peid: usize = @intCast(h_topk[si]);
                                    if (peid < 512) {
                                        rs[moe_idx][peid] += @as(f64, h_wts_pf[si]);
                                        rc[moe_idx][peid] += 1;
                                    }
                                }
                            }
                        }
                    }
                    cache.beginLayerPrefetch(moe_idx, h_topk[0..n_slots], ssd_ptrs_buf[0..n_slots]);
                    ssd_prefetched = true;
                }
            }

            try k.wideReadRms(self.d_streams.ptr, bw.attn_conn.read_logit, bw.attn_norm, self.d_normed.ptr, T, D, cfg.num_residuals, cfg.norm_eps, self.stream);

            switch (spec.mixer) {
                .gdp => {
                    const g = bw.gdp;
                    if (T == 4 and (D & 15) == 0) {
                        if (g.wq.scale == 0 and g.wk.scale == 0 and g.wv.scale == 0 and g.wo_gate.scale == 0 and g.w_decay.scale == 0 and g.w_beta.scale == 0) {
                            try k.linearBf16Fused6M4(
                                self.d_normed.ptr,
                                g.wq.data, self.d_q.ptr, gdp_q_dim,
                                g.wk.data, self.d_k.ptr, gdp_k_dim,
                                g.wv.data, self.d_v.ptr, gdp_v_dim,
                                g.wo_gate.data, self.d_gate.ptr, gdp_v_out,
                                g.w_decay.data, self.d_decay.ptr, cfg.gdp_n_v_heads,
                                g.w_beta.data, self.d_beta.ptr, cfg.gdp_n_v_heads * cfg.gdp_num_householder,
                                D, self.stream,
                            );
                        } else if (g.wq.scale != 0 and g.wk.scale != 0 and g.wv.scale != 0 and g.wo_gate.scale != 0 and g.w_decay.scale == 0 and g.w_beta.scale == 0) {
                            try k.linearMxfp8Fused4M4(
                                self.d_normed.ptr,
                                g.wq, self.d_q.ptr, gdp_q_dim,
                                g.wk, self.d_k.ptr, gdp_k_dim,
                                g.wv, self.d_v.ptr, gdp_v_dim,
                                g.wo_gate, self.d_gate.ptr, gdp_v_out,
                                D, self.stream,
                            );
                            try k.linearBf16Fused6M4(
                                self.d_normed.ptr,
                                g.w_decay.data, self.d_decay.ptr, cfg.gdp_n_v_heads,
                                g.w_beta.data, self.d_beta.ptr, cfg.gdp_n_v_heads * cfg.gdp_num_householder,
                                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                D, self.stream,
                            );
                        } else {
                            try k.linear(self.d_normed.ptr, g.wq, self.d_q.ptr, T, gdp_q_dim, D, false, self.stream);
                            try k.linear(self.d_normed.ptr, g.wk, self.d_k.ptr, T, gdp_k_dim, D, false, self.stream);
                            try k.linear(self.d_normed.ptr, g.wv, self.d_v.ptr, T, gdp_v_dim, D, false, self.stream);
                            try k.linear(self.d_normed.ptr, g.wo_gate, self.d_gate.ptr, T, gdp_v_out, D, false, self.stream);
                            try k.linear(self.d_normed.ptr, g.w_decay, self.d_decay.ptr, T, cfg.gdp_n_v_heads, D, false, self.stream);
                            try k.linear(self.d_normed.ptr, g.w_beta, self.d_beta.ptr, T, cfg.gdp_n_v_heads * cfg.gdp_num_householder, D, false, self.stream);
                        }
                    } else {
                        try k.linear(self.d_normed.ptr, g.wq, self.d_q.ptr, T, gdp_q_dim, D, false, self.stream);
                        try k.linear(self.d_normed.ptr, g.wk, self.d_k.ptr, T, gdp_k_dim, D, false, self.stream);
                        try k.linear(self.d_normed.ptr, g.wv, self.d_v.ptr, T, gdp_v_dim, D, false, self.stream);
                        try k.linear(self.d_normed.ptr, g.wo_gate, self.d_gate.ptr, T, gdp_v_out, D, false, self.stream);
                        try k.linear(self.d_normed.ptr, g.w_decay, self.d_decay.ptr, T, cfg.gdp_n_v_heads, D, false, self.stream);
                        try k.linear(self.d_normed.ptr, g.w_beta, self.d_beta.ptr, T, cfg.gdp_n_v_heads * cfg.gdp_num_householder, D, false, self.stream);
                    }

                    const cq_stride = 3 * gdp_q_dim * 2;
                    const ck_stride = 3 * gdp_k_dim * 2;
                    const cv_stride = 3 * gdp_v_dim * 2;
                    const cq_ptr = self.gdp_conv_q.ptr + spec.gdp_idx * cq_stride;
                    const ck_ptr = self.gdp_conv_k.ptr + spec.gdp_idx * ck_stride;
                    const cv_ptr = self.gdp_conv_v.ptr + spec.gdp_idx * cv_stride;
                    const cq_snap: abi.DevicePtr = if (verify_all_logits) (self.gdp_conv_q_snap.ptr + spec.gdp_idx * 8 * cq_stride) else 0;
                    const ck_snap: abi.DevicePtr = if (verify_all_logits) (self.gdp_conv_k_snap.ptr + spec.gdp_idx * 8 * ck_stride) else 0;
                    const cv_snap: abi.DevicePtr = if (verify_all_logits) (self.gdp_conv_v_snap.ptr + spec.gdp_idx * 8 * cv_stride) else 0;

                    try k.gdpConvSilu(self.d_q.ptr, cq_ptr, cq_snap, g.q_conv1d, T, gdp_q_dim, self.stream);
                    try k.gdpConvSilu(self.d_k.ptr, ck_ptr, ck_snap, g.k_conv1d, T, gdp_k_dim, self.stream);
                    try k.gdpConvSilu(self.d_v.ptr, cv_ptr, cv_snap, g.v_conv1d, T, gdp_v_dim, self.stream);

                    const st_stride = cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim * @sizeOf(f32);
                    const st_ptr = self.gdp_states.ptr + spec.gdp_idx * st_stride;
                    const st_snap: abi.DevicePtr = if (verify_all_logits) (self.gdp_states_snap.ptr + spec.gdp_idx * 8 * st_stride) else 0;
                    try k.gdpHouseholder3(self.d_q.ptr, self.d_k.ptr, self.d_v.ptr, self.d_decay.ptr, self.d_beta.ptr, g.a_log, g.dt_bias, st_ptr, st_snap, self.d_attn_out.ptr, T, cfg.gdp_n_v_heads, cfg.gdp_num_householder, cfg.gdp_has_decay_lb, cfg.gdp_decay_lb, self.stream);
                    try k.gdpONorm(self.d_attn_out.ptr, self.d_gate.ptr, g.o_norm, self.d_onorm_out.ptr, T, cfg.gdp_n_v_heads, cfg.gdp_v_head_dim, cfg.norm_eps, self.stream);
                    try k.linear(self.d_onorm_out.ptr, g.wo, self.d_mixer_out.ptr, T, D, gdp_v_out, false, self.stream);
                },
                .dsa => {
                    const d = bw.dsa;
                    if (T == 4 and (D & 15) == 0 and d.wq.scale == 0 and d.wk.scale == 0 and d.wv.scale == 0) {
                        try k.linearBf16Fused6M4(
                            self.d_normed.ptr,
                            d.wq.data, self.d_q.ptr, dsa_q_dim,
                            d.wk.data, self.d_k.ptr, dsa_kv_dim,
                            d.wv.data, self.d_v.ptr, dsa_kv_dim,
                            0, 0, 0, 0, 0, 0, 0, 0, 0,
                            D, self.stream,
                        );
                    } else if (T == 4 and (D & 15) == 0 and d.wq.scale != 0 and d.wk.scale != 0 and d.wv.scale != 0) {
                        try k.linearMxfp8Fused4M4(
                            self.d_normed.ptr,
                            d.wq, self.d_q.ptr, dsa_q_dim,
                            d.wk, self.d_k.ptr, dsa_kv_dim,
                            d.wv, self.d_v.ptr, dsa_kv_dim,
                            .{}, 0, 0,
                            D, self.stream,
                        );
                    } else {
                        try k.linear(self.d_normed.ptr, d.wq, self.d_q.ptr, T, dsa_q_dim, D, false, self.stream);
                        try k.linear(self.d_normed.ptr, d.wk, self.d_k.ptr, T, dsa_kv_dim, D, false, self.stream);
                        try k.linear(self.d_normed.ptr, d.wv, self.d_v.ptr, T, dsa_kv_dim, D, false, self.stream);
                    }

                    const kv_ptr = self.dsa_kv.ptr + spec.dsa_idx * self.max_seq * 528;
                    try k.dsaKvWriteFp8(self.d_k.ptr, self.d_v.ptr, kv_ptr, self.d_seq_pos.ptr, T, self.stream);
                    try k.dsaAttnFp8(self.d_q.ptr, kv_ptr, 0, self.d_attn_out.ptr, T, cfg.n_heads, self.d_seq_pos.ptr, cfg.dsa_topk, self.stream);
                    try k.linear(self.d_attn_out.ptr, d.wo, self.d_mixer_out.ptr, T, D, dsa_q_dim, false, self.stream);
                },
            }

            try k.wideWrite(self.d_streams.ptr, self.d_mixer_out.ptr, 0, bw.attn_conn.write_logit, bw.attn_conn.retention_logit, T, D, cfg.num_residuals, cfg.max_forget, self.stream);

            switch (spec.ffn) {
                .none => {},
                .dense => {
                    try k.wideReadRms(self.d_streams.ptr, bw.ffn_conn.read_logit, bw.ffn_norm, self.d_normed.ptr, T, D, cfg.num_residuals, cfg.norm_eps, self.stream);
                    try k.linear(self.d_normed.ptr, bw.dense_ffn.w1, self.d_ffn_mid.ptr, T, cfg.hidden_dim, D, false, self.stream);
                    try k.clampedRelu2(self.d_ffn_mid.ptr, self.d_ffn_mid.ptr, T * cfg.hidden_dim, cfg.clamp_scale, self.stream);
                    try k.linear(self.d_ffn_mid.ptr, bw.dense_ffn.w2, self.d_shared_out.ptr, T, D, cfg.hidden_dim, false, self.stream);
                    try k.wideWrite(self.d_streams.ptr, self.d_shared_out.ptr, 0, bw.ffn_conn.write_logit, bw.ffn_conn.retention_logit, T, D, cfg.num_residuals, cfg.max_forget, self.stream);
                },
                .moe => {
                    const m = bw.moe;
                    try k.wideReadRms(self.d_streams.ptr, bw.ffn_conn.read_logit, bw.ffn_norm, self.d_normed.ptr, T, D, cfg.num_residuals, cfg.norm_eps, self.stream);
                    const router_in = if (cfg.moe_shortcut_pos1) self.d_shortcut.ptr else self.d_normed.ptr;
                    const shared_h = cfg.moe_expert_hidden_dim * cfg.moe_num_shared;

                    if (self.ssd_cache) |cache| {
                        // Maximize NVMe overlap: run Shared Expert + down_proj BEFORE joining NVMe!
                        try k.linear(self.d_normed.ptr, m.shared_w1, self.d_ffn_mid.ptr, T, shared_h, D, false, self.stream);
                        try k.clampedRelu2(self.d_ffn_mid.ptr, self.d_ffn_mid.ptr, T * shared_h, cfg.clamp_scale, self.stream);
                        try k.linear(self.d_ffn_mid.ptr, m.shared_w2, self.d_shared_out.ptr, T, D, shared_h, false, self.stream);
                        try k.linear(router_in, m.down_proj, self.d_latent_in.ptr, T, cfg.moe_latent_dim, D, false, self.stream);

                        const n_slots = T * cfg.moe_topk;
                        if (!ssd_prefetched) {
                            try k.linear(router_in, m.gate, self.d_router_logits.ptr, T, m.num_experts, D, true, self.stream);
                            try k.moeRoute(self.d_router_logits.ptr, m.router_biases, self.d_topk_ids.ptr, self.d_topk_weights.ptr, T, m.num_experts, cfg.moe_topk, cfg.moe_routed_scale, cfg.moe_bias_space == .logit, self.stream);
                        if (self.route_saliency) |rs| {
                            if (self.route_counts) |rc| {
                                try self.stream.synchronize();
                                var h_ids: [256 * 10]i32 = undefined;
                                var h_wts: [256 * 10]f32 = undefined;
                                const n_sl = T * cfg.moe_topk;
                                if (n_sl <= h_ids.len) {
                                    try self.d_topk_ids.download(0, std.mem.sliceAsBytes(h_ids[0..n_sl]));
                                    try self.d_topk_weights.download(0, std.mem.sliceAsBytes(h_wts[0..n_sl]));
                                    for (0..n_sl) |si| {
                                        const eid: usize = @intCast(h_ids[si]);
                                        if (eid < 512) {
                                            rs[moe_idx][eid] += @as(f64, h_wts[si]);
                                            rc[moe_idx][eid] += 1;
                                        }
                                    }
                                }
                            }
                        }
                            const h_topk = self.h_topk_pin.slice(i32);
                            try self.d_topk_ids.downloadAsync(0, std.mem.sliceAsBytes(h_topk[0..n_slots]), self.stream.handle);
                            try self.stream.synchronize();
                            cache.beginLayerPrefetch(moe_idx, h_topk[0..n_slots], ssd_ptrs_buf[0..n_slots]);
                        }
                        try cache.finishLayerPrefetch(self.stream);

                        const h_ptrs = self.h_ptrs_pin.slice(u64);
                        for (0..n_slots) |si| {
                            h_ptrs[0 * 256 + si] = ssd_ptrs_buf[si].w1;
                            h_ptrs[1 * 256 + si] = ssd_ptrs_buf[si].s1;
                            h_ptrs[2 * 256 + si] = ssd_ptrs_buf[si].w2;
                            h_ptrs[3 * 256 + si] = ssd_ptrs_buf[si].s2;
                        }
                        try self.d_w1_ptrs.uploadAsync(0, std.mem.sliceAsBytes(h_ptrs[0 * 256 .. 0 * 256 + n_slots]), self.stream.handle);
                        try self.d_s1_ptrs.uploadAsync(0, std.mem.sliceAsBytes(h_ptrs[1 * 256 .. 1 * 256 + n_slots]), self.stream.handle);
                        try self.d_w2_ptrs.uploadAsync(0, std.mem.sliceAsBytes(h_ptrs[2 * 256 .. 2 * 256 + n_slots]), self.stream.handle);
                        try self.d_s2_ptrs.uploadAsync(0, std.mem.sliceAsBytes(h_ptrs[3 * 256 .. 3 * 256 + n_slots]), self.stream.handle);

                        try k.moeMxfp4Fc1Act(self.d_latent_in.ptr, self.d_w1_ptrs.ptr, self.d_s1_ptrs.ptr, self.d_moe_mid.ptr, n_slots, cfg.moe_topk, cfg.moe_expert_hidden_dim, cfg.moe_latent_dim, cfg.clamp_scale, self.stream);
                        try k.moeMxfp4Fc2Part(self.d_moe_mid.ptr, self.d_w2_ptrs.ptr, self.d_s2_ptrs.ptr, self.d_topk_weights.ptr, self.d_moe_part.ptr, n_slots, cfg.moe_latent_dim, cfg.moe_expert_hidden_dim, self.stream);
                        try k.moeReduceRms(self.d_moe_part.ptr, m.routed_norm, self.d_latent_norm.ptr, T, cfg.moe_topk, cfg.moe_latent_dim, cfg.norm_eps, self.stream);
                        try k.linear(self.d_latent_norm.ptr, m.up_proj, self.d_routed_out.ptr, T, D, cfg.moe_latent_dim, false, self.stream);
                        try k.wideWrite(self.d_streams.ptr, self.d_shared_out.ptr, self.d_routed_out.ptr, bw.ffn_conn.write_logit, bw.ffn_conn.retention_logit, T, D, cfg.num_residuals, cfg.max_forget, self.stream);
                    } else {
                        try k.linear(router_in, m.gate, self.d_router_logits.ptr, T, m.num_experts, D, true, self.stream);
                        if (parity != null and !first_moe_captured) {
                            first_moe_captured = true;
                            parity.?.moe0_router_logits = try self.dumpF32(self.d_router_logits.ptr, T * cfg.moe_num_experts);
                        }
                        try k.moeRoute(self.d_router_logits.ptr, m.router_biases, self.d_topk_ids.ptr, self.d_topk_weights.ptr, T, m.num_experts, cfg.moe_topk, cfg.moe_routed_scale, cfg.moe_bias_space == .logit, self.stream);
                        if (self.route_saliency) |rs| {
                            if (self.route_counts) |rc| {
                                try self.stream.synchronize();
                                var h_ids: [256 * 10]i32 = undefined;
                                var h_wts: [256 * 10]f32 = undefined;
                                const n_sl = T * cfg.moe_topk;
                                if (n_sl <= h_ids.len) {
                                    try self.d_topk_ids.download(0, std.mem.sliceAsBytes(h_ids[0..n_sl]));
                                    try self.d_topk_weights.download(0, std.mem.sliceAsBytes(h_wts[0..n_sl]));
                                    for (0..n_sl) |si| {
                                        const eid: usize = @intCast(h_ids[si]);
                                        if (eid < 512) {
                                            rs[moe_idx][eid] += @as(f64, h_wts[si]);
                                            rc[moe_idx][eid] += 1;
                                        }
                                    }
                                }
                            }
                        }
                        try k.linear(router_in, m.down_proj, self.d_latent_in.ptr, T, cfg.moe_latent_dim, D, false, self.stream);
                        if (self.w.experts_h2 or self.w.experts_h3) {
                            const is_h3 = self.w.experts_h3;
                            try k.signedFwht256Bf16(self.d_latent_in.ptr, T, cfg.moe_latent_dim, self.stream);
                            if (T >= 2 and T <= 8) {
                                try k.moeGroupUniqueResident(self.d_topk_ids.ptr, m.w1_codes, m.stride_w1_codes, m.w1_scales, m.stride_w1_scales, m.w2_codes, m.stride_w2_codes, m.w2_scales, m.stride_w2_scales, self.d_u_count.ptr, self.d_u_mask.ptr, self.d_u_slots.ptr, self.d_w1_ptrs.ptr, self.d_s1_ptrs.ptr, self.d_w2_ptrs.ptr, self.d_s2_ptrs.ptr, T, cfg.moe_topk, self.stream);
                                if (is_h3) {
                                    try k.moeH3Fc1Grouped(self.d_latent_in.ptr, self.d_u_count.ptr, self.d_u_mask.ptr, self.d_u_slots.ptr, self.d_w1_ptrs.ptr, self.d_s1_ptrs.ptr, self.d_moe_mid.ptr, T * cfg.moe_topk, cfg.moe_expert_hidden_dim, cfg.moe_latent_dim, cfg.clamp_scale, self.stream);
                                    try k.signedFwht256Bf16(self.d_moe_mid.ptr, T * cfg.moe_topk, cfg.moe_expert_hidden_dim, self.stream);
                                    try k.moeH3Fc2Grouped(self.d_moe_mid.ptr, self.d_u_count.ptr, self.d_u_mask.ptr, self.d_u_slots.ptr, self.d_w2_ptrs.ptr, self.d_s2_ptrs.ptr, self.d_topk_weights.ptr, self.d_moe_part.ptr, T * cfg.moe_topk, cfg.moe_latent_dim, cfg.moe_expert_hidden_dim, self.stream);
                                } else {
                                    try k.moeH2Fc1Grouped(self.d_latent_in.ptr, self.d_u_count.ptr, self.d_u_mask.ptr, self.d_u_slots.ptr, self.d_w1_ptrs.ptr, self.d_s1_ptrs.ptr, self.d_moe_mid.ptr, T * cfg.moe_topk, cfg.moe_expert_hidden_dim, cfg.moe_latent_dim, cfg.clamp_scale, self.stream);
                                    try k.signedFwht256Bf16(self.d_moe_mid.ptr, T * cfg.moe_topk, cfg.moe_expert_hidden_dim, self.stream);
                                    try k.moeH2Fc2Grouped(self.d_moe_mid.ptr, self.d_u_count.ptr, self.d_u_mask.ptr, self.d_u_slots.ptr, self.d_w2_ptrs.ptr, self.d_s2_ptrs.ptr, self.d_topk_weights.ptr, self.d_moe_part.ptr, T * cfg.moe_topk, cfg.moe_latent_dim, cfg.moe_expert_hidden_dim, self.stream);
                                }
                            } else if (T > 8) {
                                try k.moePrefillBucket(self.d_topk_ids.ptr, self.d_pf_counts.ptr, self.d_pf_offsets.ptr, self.d_pf_active.ptr, self.d_pf_act_cnt.ptr, self.d_pf_sorted.ptr, T * cfg.moe_topk, self.stream);
                                if (is_h3) {
                                    try k.moeH3Fc1Prefill(self.d_latent_in.ptr, self.d_pf_active.ptr, self.d_pf_act_cnt.ptr, self.d_pf_offsets.ptr, self.d_pf_sorted.ptr, m.w1_codes, m.stride_w1_codes, m.w1_scales, m.stride_w1_scales, self.d_moe_mid.ptr, cfg.moe_expert_hidden_dim, cfg.moe_latent_dim, cfg.moe_topk, cfg.clamp_scale, self.stream);
                                    try k.signedFwht256Bf16(self.d_moe_mid.ptr, T * cfg.moe_topk, cfg.moe_expert_hidden_dim, self.stream);
                                    try k.moeH3Fc2Prefill(self.d_moe_mid.ptr, self.d_pf_active.ptr, self.d_pf_act_cnt.ptr, self.d_pf_offsets.ptr, self.d_pf_sorted.ptr, m.w2_codes, m.stride_w2_codes, m.w2_scales, m.stride_w2_scales, self.d_topk_weights.ptr, self.d_moe_part.ptr, cfg.moe_latent_dim, cfg.moe_expert_hidden_dim, self.stream);
                                } else {
                                    try k.moeH2Fc1Prefill(self.d_latent_in.ptr, self.d_pf_active.ptr, self.d_pf_act_cnt.ptr, self.d_pf_offsets.ptr, self.d_pf_sorted.ptr, m.w1_codes, m.stride_w1_codes, m.w1_scales, m.stride_w1_scales, self.d_moe_mid.ptr, cfg.moe_expert_hidden_dim, cfg.moe_latent_dim, cfg.moe_topk, cfg.clamp_scale, self.stream);
                                    try k.signedFwht256Bf16(self.d_moe_mid.ptr, T * cfg.moe_topk, cfg.moe_expert_hidden_dim, self.stream);
                                    try k.moeH2Fc2Prefill(self.d_moe_mid.ptr, self.d_pf_active.ptr, self.d_pf_act_cnt.ptr, self.d_pf_offsets.ptr, self.d_pf_sorted.ptr, m.w2_codes, m.stride_w2_codes, m.w2_scales, m.stride_w2_scales, self.d_topk_weights.ptr, self.d_moe_part.ptr, cfg.moe_latent_dim, cfg.moe_expert_hidden_dim, self.stream);
                                }
                            } else {
                                try k.moeFillResidentPtrs(self.d_topk_ids.ptr, m.w1_codes, m.stride_w1_codes, m.w1_scales, m.stride_w1_scales, m.w2_codes, m.stride_w2_codes, m.w2_scales, m.stride_w2_scales, self.d_w1_ptrs.ptr, self.d_s1_ptrs.ptr, self.d_w2_ptrs.ptr, self.d_s2_ptrs.ptr, T * cfg.moe_topk, self.stream);
                                if (is_h3) {
                                    try k.moeH3Fc1Act(self.d_latent_in.ptr, self.d_w1_ptrs.ptr, self.d_s1_ptrs.ptr, self.d_moe_mid.ptr, T * cfg.moe_topk, cfg.moe_topk, cfg.moe_expert_hidden_dim, cfg.moe_latent_dim, cfg.clamp_scale, self.stream);
                                    try k.signedFwht256Bf16(self.d_moe_mid.ptr, T * cfg.moe_topk, cfg.moe_expert_hidden_dim, self.stream);
                                    try k.moeH3Fc2Part(self.d_moe_mid.ptr, self.d_w2_ptrs.ptr, self.d_s2_ptrs.ptr, self.d_topk_weights.ptr, self.d_moe_part.ptr, T * cfg.moe_topk, cfg.moe_latent_dim, cfg.moe_expert_hidden_dim, self.stream);
                                } else {
                                    try k.moeH2Fc1Act(self.d_latent_in.ptr, self.d_w1_ptrs.ptr, self.d_s1_ptrs.ptr, self.d_moe_mid.ptr, T * cfg.moe_topk, cfg.moe_topk, cfg.moe_expert_hidden_dim, cfg.moe_latent_dim, cfg.clamp_scale, self.stream);
                                    try k.signedFwht256Bf16(self.d_moe_mid.ptr, T * cfg.moe_topk, cfg.moe_expert_hidden_dim, self.stream);
                                    try k.moeH2Fc2Part(self.d_moe_mid.ptr, self.d_w2_ptrs.ptr, self.d_s2_ptrs.ptr, self.d_topk_weights.ptr, self.d_moe_part.ptr, T * cfg.moe_topk, cfg.moe_latent_dim, cfg.moe_expert_hidden_dim, self.stream);
                                }
                            }
                        } else if (T >= 2 and T <= 8) {
                            try k.moeGroupUniqueResident(self.d_topk_ids.ptr, m.w1_codes, m.stride_w1_codes, m.w1_scales, m.stride_w1_scales, m.w2_codes, m.stride_w2_codes, m.w2_scales, m.stride_w2_scales, self.d_u_count.ptr, self.d_u_mask.ptr, self.d_u_slots.ptr, self.d_w1_ptrs.ptr, self.d_s1_ptrs.ptr, self.d_w2_ptrs.ptr, self.d_s2_ptrs.ptr, T, cfg.moe_topk, self.stream);
                            try k.moeMxfp4Fc1Grouped(self.d_latent_in.ptr, self.d_u_count.ptr, self.d_u_mask.ptr, self.d_u_slots.ptr, self.d_w1_ptrs.ptr, self.d_s1_ptrs.ptr, self.d_moe_mid.ptr, T * cfg.moe_topk, cfg.moe_expert_hidden_dim, cfg.moe_latent_dim, cfg.clamp_scale, self.stream);
                            try k.moeMxfp4Fc2Grouped(self.d_moe_mid.ptr, self.d_u_count.ptr, self.d_u_mask.ptr, self.d_u_slots.ptr, self.d_w2_ptrs.ptr, self.d_s2_ptrs.ptr, self.d_topk_weights.ptr, self.d_moe_part.ptr, T * cfg.moe_topk, cfg.moe_latent_dim, cfg.moe_expert_hidden_dim, self.stream);
                        } else if (T > 8) {
                            try k.moePrefillBucket(self.d_topk_ids.ptr, self.d_pf_counts.ptr, self.d_pf_offsets.ptr, self.d_pf_active.ptr, self.d_pf_act_cnt.ptr, self.d_pf_sorted.ptr, T * cfg.moe_topk, self.stream);
                            try k.moeMxfp4Fc1Prefill(self.d_latent_in.ptr, self.d_pf_active.ptr, self.d_pf_act_cnt.ptr, self.d_pf_offsets.ptr, self.d_pf_sorted.ptr, m.w1_codes, m.stride_w1_codes, m.w1_scales, m.stride_w1_scales, self.d_moe_mid.ptr, cfg.moe_expert_hidden_dim, cfg.moe_latent_dim, cfg.moe_topk, cfg.clamp_scale, self.stream);
                            try k.moeMxfp4Fc2Prefill(self.d_moe_mid.ptr, self.d_pf_active.ptr, self.d_pf_act_cnt.ptr, self.d_pf_offsets.ptr, self.d_pf_sorted.ptr, m.w2_codes, m.stride_w2_codes, m.w2_scales, m.stride_w2_scales, self.d_topk_weights.ptr, self.d_moe_part.ptr, cfg.moe_latent_dim, cfg.moe_expert_hidden_dim, self.stream);
                        } else {
                            try k.moeFillResidentPtrs(self.d_topk_ids.ptr, m.w1_codes, m.stride_w1_codes, m.w1_scales, m.stride_w1_scales, m.w2_codes, m.stride_w2_codes, m.w2_scales, m.stride_w2_scales, self.d_w1_ptrs.ptr, self.d_s1_ptrs.ptr, self.d_w2_ptrs.ptr, self.d_s2_ptrs.ptr, T * cfg.moe_topk, self.stream);
                            try k.moeMxfp4Fc1Act(self.d_latent_in.ptr, self.d_w1_ptrs.ptr, self.d_s1_ptrs.ptr, self.d_moe_mid.ptr, T * cfg.moe_topk, cfg.moe_topk, cfg.moe_expert_hidden_dim, cfg.moe_latent_dim, cfg.clamp_scale, self.stream);
                            try k.moeMxfp4Fc2Part(self.d_moe_mid.ptr, self.d_w2_ptrs.ptr, self.d_s2_ptrs.ptr, self.d_topk_weights.ptr, self.d_moe_part.ptr, T * cfg.moe_topk, cfg.moe_latent_dim, cfg.moe_expert_hidden_dim, self.stream);
                        }
                        try k.moeReduceRms(self.d_moe_part.ptr, m.routed_norm, self.d_latent_norm.ptr, T, cfg.moe_topk, cfg.moe_latent_dim, cfg.norm_eps, self.stream);
                        try k.linear(self.d_latent_norm.ptr, m.up_proj, self.d_routed_out.ptr, T, D, cfg.moe_latent_dim, false, self.stream);

                        try k.linear(self.d_normed.ptr, m.shared_w1, self.d_ffn_mid.ptr, T, shared_h, D, false, self.stream);
                        try k.clampedRelu2(self.d_ffn_mid.ptr, self.d_ffn_mid.ptr, T * shared_h, cfg.clamp_scale, self.stream);
                        try k.linear(self.d_ffn_mid.ptr, m.shared_w2, self.d_shared_out.ptr, T, D, shared_h, false, self.stream);

                        try k.wideWrite(self.d_streams.ptr, self.d_shared_out.ptr, self.d_routed_out.ptr, bw.ffn_conn.write_logit, bw.ffn_conn.retention_logit, T, D, cfg.num_residuals, cfg.max_forget, self.stream);
                    }
                    moe_idx += 1;
                },
            }

            if (parity) |pc| {
                if (bi == 0) pc.after_layer0 = try self.dumpBf16AsF32(self.d_streams.ptr, T * cfg.num_residuals * D);
                if (bi == 1) pc.after_layer1 = try self.dumpBf16AsF32(self.d_streams.ptr, T * cfg.num_residuals * D);
                if (bi == 2) pc.after_layer2 = try self.dumpBf16AsF32(self.d_streams.ptr, T * cfg.num_residuals * D);
                if (bi == 3) pc.after_layer3 = try self.dumpBf16AsF32(self.d_streams.ptr, T * cfg.num_residuals * D);
            }
        }

        try k.wideReadRms(self.d_streams.ptr, self.w.wide_readout_logit, self.w.final_norm, self.d_normed.ptr, T, D, cfg.num_residuals, cfg.norm_eps, self.stream);
        if (parity) |pc| pc.after_norm = try self.dumpBf16AsF32(self.d_normed.ptr, T * D);

        if (verify_all_logits) {
            try k.linear(self.d_normed.ptr, self.w.lm_head, self.d_logits.ptr, T, cfg.vocab_size, D, true, self.stream);
            for (0..T) |ti| {
                const l_ptr = self.d_logits.ptr + ti * cfg.vocab_size * @sizeOf(f32);
                const a_ptr = self.d_argmax.ptr + ti * @sizeOf(i32);
                try k.argmaxF32(l_ptr, self.d_arg_vals.ptr, self.d_arg_idxs.ptr, a_ptr, cfg.vocab_size, self.stream);
            }
        } else {
            const last_hidden = self.d_normed.ptr + (T - 1) * D * 2;
            try k.linear(last_hidden, self.w.lm_head, self.d_logits.ptr, 1, cfg.vocab_size, D, true, self.stream);
            try k.argmaxF32(self.d_logits.ptr, self.d_arg_vals.ptr, self.d_arg_idxs.ptr, self.d_argmax.ptr, cfg.vocab_size, self.stream);
        }
    }

    fn enqueueMtp(self: *Engine, T: usize) !void {
        const cfg = self.cfg;
        const k = self.k;
        const mtp = self.w.mtp;
        const D = cfg.dim;
        const dsa_q_dim = cfg.n_heads * cfg.head_dim;
        const dsa_kv_dim = cfg.n_kv_heads * cfg.head_dim;

        try k.mtpEmbedConcatNorm(self.d_mtp_tok.ptr, self.w.tok_embeddings, self.d_mtp_h_in.ptr, mtp.norm_e, mtp.norm_h, self.d_mtp_concat.ptr, T, D, cfg.norm_eps, self.stream);
        try k.linear(self.d_mtp_concat.ptr, mtp.linear, self.d_mtp_x.ptr, T, D, 2 * D, false, self.stream);
        try k.rmsNorm(self.d_mtp_x.ptr, mtp.attn_norm, self.d_normed.ptr, T, D, cfg.norm_eps, self.stream);

        if (cfg.mtp_shortcut_moe) {
            try k.rmsNorm(self.d_mtp_x.ptr, mtp.moe.shortcut_pre_norm, self.d_shortcut.ptr, T, D, cfg.norm_eps, self.stream);
        }

        try k.linear(self.d_normed.ptr, mtp.dsa.wq, self.d_q.ptr, T, dsa_q_dim, D, false, self.stream);
        try k.linear(self.d_normed.ptr, mtp.dsa.wk, self.d_k.ptr, T, dsa_kv_dim, D, false, self.stream);
        try k.linear(self.d_normed.ptr, mtp.dsa.wv, self.d_v.ptr, T, dsa_kv_dim, D, false, self.stream);
        try k.dsaKvWriteFp8(self.d_k.ptr, self.d_v.ptr, self.mtp_kv.ptr, self.d_mtp_pos.ptr, T, self.stream);
        try k.dsaAttnFp8(self.d_q.ptr, self.mtp_kv.ptr, 0, self.d_attn_out.ptr, T, cfg.n_heads, self.d_mtp_pos.ptr, cfg.dsa_topk, self.stream);
        try k.linear(self.d_attn_out.ptr, mtp.dsa.wo, self.d_mixer_out.ptr, T, D, dsa_q_dim, false, self.stream);

        try k.addRmsNorm(self.d_mtp_x.ptr, self.d_mixer_out.ptr, 0, mtp.ffn_norm, self.d_mtp_res.ptr, self.d_normed.ptr, T, D, cfg.norm_eps, self.stream);

        const m = mtp.moe;
        const router_in = if (cfg.mtp_shortcut_moe) self.d_shortcut.ptr else self.d_normed.ptr;
        try k.linear(router_in, m.gate, self.d_router_logits.ptr, T, m.num_experts, D, true, self.stream);
        try k.moeRoute(self.d_router_logits.ptr, m.router_biases, self.d_topk_ids.ptr, self.d_topk_weights.ptr, T, m.num_experts, cfg.moe_topk, cfg.moe_routed_scale, cfg.moe_bias_space == .logit, self.stream);
                        if (self.route_saliency) |rs| {
                            if (self.route_counts) |rc| {
                                try self.stream.synchronize();
                                var h_ids: [256 * 10]i32 = undefined;
                                var h_wts: [256 * 10]f32 = undefined;
                                const n_sl = T * cfg.moe_topk;
                                if (n_sl <= h_ids.len) {
                                    try self.d_topk_ids.download(0, std.mem.sliceAsBytes(h_ids[0..n_sl]));
                                    try self.d_topk_weights.download(0, std.mem.sliceAsBytes(h_wts[0..n_sl]));
                                    for (0..n_sl) |si| {
                                        const eid: usize = @intCast(h_ids[si]);
                                        if (eid < 512) {
                                            rs[rs.len - 1][eid] += @as(f64, h_wts[si]);
                                            rc[rc.len - 1][eid] += 1;
                                        }
                                    }
                                }
                            }
                        }
        try k.linear(router_in, m.down_proj, self.d_latent_in.ptr, T, cfg.moe_latent_dim, D, false, self.stream);
        try k.moeFillResidentPtrs(self.d_topk_ids.ptr, m.w1_codes, m.stride_w1_codes, m.w1_scales, m.stride_w1_scales, m.w2_codes, m.stride_w2_codes, m.w2_scales, m.stride_w2_scales, self.d_w1_ptrs.ptr, self.d_s1_ptrs.ptr, self.d_w2_ptrs.ptr, self.d_s2_ptrs.ptr, T * cfg.moe_topk, self.stream);
        if (self.w.experts_h2 or self.w.experts_h3) {
            try k.signedFwht256Bf16(self.d_latent_in.ptr, T, cfg.moe_latent_dim, self.stream);
            if (self.w.experts_h3) {
                try k.moeH3Fc1Act(self.d_latent_in.ptr, self.d_w1_ptrs.ptr, self.d_s1_ptrs.ptr, self.d_moe_mid.ptr, T * cfg.moe_topk, cfg.moe_topk, cfg.moe_expert_hidden_dim, cfg.moe_latent_dim, cfg.clamp_scale, self.stream);
                try k.signedFwht256Bf16(self.d_moe_mid.ptr, T * cfg.moe_topk, cfg.moe_expert_hidden_dim, self.stream);
                try k.moeH3Fc2Part(self.d_moe_mid.ptr, self.d_w2_ptrs.ptr, self.d_s2_ptrs.ptr, self.d_topk_weights.ptr, self.d_moe_part.ptr, T * cfg.moe_topk, cfg.moe_latent_dim, cfg.moe_expert_hidden_dim, self.stream);
            } else {
                try k.moeH2Fc1Act(self.d_latent_in.ptr, self.d_w1_ptrs.ptr, self.d_s1_ptrs.ptr, self.d_moe_mid.ptr, T * cfg.moe_topk, cfg.moe_topk, cfg.moe_expert_hidden_dim, cfg.moe_latent_dim, cfg.clamp_scale, self.stream);
                try k.signedFwht256Bf16(self.d_moe_mid.ptr, T * cfg.moe_topk, cfg.moe_expert_hidden_dim, self.stream);
                try k.moeH2Fc2Part(self.d_moe_mid.ptr, self.d_w2_ptrs.ptr, self.d_s2_ptrs.ptr, self.d_topk_weights.ptr, self.d_moe_part.ptr, T * cfg.moe_topk, cfg.moe_latent_dim, cfg.moe_expert_hidden_dim, self.stream);
            }
        } else {
            try k.moeMxfp4Fc1Act(self.d_latent_in.ptr, self.d_w1_ptrs.ptr, self.d_s1_ptrs.ptr, self.d_moe_mid.ptr, T * cfg.moe_topk, cfg.moe_topk, cfg.moe_expert_hidden_dim, cfg.moe_latent_dim, cfg.clamp_scale, self.stream);
            try k.moeMxfp4Fc2Part(self.d_moe_mid.ptr, self.d_w2_ptrs.ptr, self.d_s2_ptrs.ptr, self.d_topk_weights.ptr, self.d_moe_part.ptr, T * cfg.moe_topk, cfg.moe_latent_dim, cfg.moe_expert_hidden_dim, self.stream);
        }
        try k.moeReduceRms(self.d_moe_part.ptr, m.routed_norm, self.d_latent_norm.ptr, T, cfg.moe_topk, cfg.moe_latent_dim, cfg.norm_eps, self.stream);
        try k.linear(self.d_latent_norm.ptr, m.up_proj, self.d_routed_out.ptr, T, D, cfg.moe_latent_dim, false, self.stream);

        const shared_h = cfg.moe_expert_hidden_dim * cfg.moe_num_shared;
        try k.linear(self.d_normed.ptr, m.shared_w1, self.d_ffn_mid.ptr, T, shared_h, D, false, self.stream);
        try k.clampedRelu2(self.d_ffn_mid.ptr, self.d_ffn_mid.ptr, T * shared_h, cfg.clamp_scale, self.stream);
        try k.linear(self.d_ffn_mid.ptr, m.shared_w2, self.d_shared_out.ptr, T, D, shared_h, false, self.stream);

        try k.addRmsNorm(self.d_mtp_res.ptr, self.d_routed_out.ptr, self.d_shared_out.ptr, mtp.final_norm, 0, self.d_mtp_h_out.ptr, T, D, cfg.norm_eps, self.stream);

        const last_h = self.d_mtp_h_out.ptr + (T - 1) * D * 2;
        try k.mxfp4GemvF32(last_h, mtp.draft_lm_head, self.d_logits.ptr, cfg.vocab_size, D, self.stream);
        try k.argmaxF32(self.d_logits.ptr, self.d_arg_vals.ptr, self.d_arg_idxs.ptr, self.d_argmax.ptr, cfg.vocab_size, self.stream);
    }

    fn rollbackGdpToSlot(self: *Engine, slot: usize) !void {
        const cfg = self.cfg;
        const k = self.k;
        const gdp_q_dim = cfg.gdp_n_qk_heads * cfg.gdp_qk_head_dim;
        const gdp_k_dim = gdp_q_dim * cfg.gdp_num_householder;
        const gdp_v_dim = cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_num_householder;
        const st_elems = cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim;

        try k.copyF32Strided(self.gdp_states_snap.ptr, self.gdp_states.ptr, slot, 8, st_elems, cfg.num_gdp_layers, self.stream);
        try k.copyU16Strided(self.gdp_conv_q_snap.ptr, self.gdp_conv_q.ptr, slot, 8, 3 * gdp_q_dim, cfg.num_gdp_layers, self.stream);
        try k.copyU16Strided(self.gdp_conv_k_snap.ptr, self.gdp_conv_k.ptr, slot, 8, 3 * gdp_k_dim, cfg.num_gdp_layers, self.stream);
        try k.copyU16Strided(self.gdp_conv_v_snap.ptr, self.gdp_conv_v.ptr, slot, 8, 3 * gdp_v_dim, cfg.num_gdp_layers, self.stream);
    }

    fn captureGraph(self: *Engine, comptime kind: enum { m1, m4_verify, mtp_t }, mtp_t: usize) !cuda.graph.Exec {
        try cuda.graph.beginCapture(self.stream, .thread_local);
        errdefer {
            if (cuda.graph.endCapture(self.stream)) |gv| {
                var g = gv;
                g.deinit();
            } else |_| {}
        }
        switch (kind) {
            .m1 => try self.enqueueForward(1, false, null),
            .m4_verify => try self.enqueueForward(mtp_t, true, null),
            .mtp_t => try self.enqueueMtp(mtp_t),
        }
        var g = try cuda.graph.endCapture(self.stream);
        defer g.deinit();
        const exec = try g.instantiate();
        try exec.upload(self.stream);
        try self.stream.synchronize();
        return exec;
    }

    fn runMtpStep(self: *Engine, tok_ids: []const u32, h_dev_src: abi.DevicePtr, mtp_pos: usize) !u32 {
        const T = tok_ids.len;
        const D = self.cfg.dim;
        const h_tok = self.h_tok_pin.slice(i32);
        const h_pos = self.h_pos_pin.slice(i32);
        const h_arg = self.h_arg_pin.slice(i32);

        for (tok_ids, 0..) |id, i| h_tok[i] = @intCast(id);
        h_pos[0] = @intCast(mtp_pos);

        if (T >= 1 and T <= 8 and self.use_graphs) {
            if (self.mtp_graphs[T - 1] == null) {
                self.mtp_graphs[T - 1] = try self.captureGraph(.mtp_t, T);
            }
            try self.d_mtp_tok.uploadAsync(0, std.mem.sliceAsBytes(h_tok[0..T]), self.stream.handle);
            try self.d_mtp_pos.uploadAsync(0, std.mem.asBytes(&h_pos[0]), self.stream.handle);
            if (h_dev_src != self.d_mtp_h_in.ptr) {
                try self.d_mtp_h_in.copyFrom(0, h_dev_src, T * D * 2, self.stream.handle);
            }
            try self.mtp_graphs[T - 1].?.launchOn(self.stream);
            try self.d_argmax.downloadAsync(0, std.mem.asBytes(&h_arg[0]), self.stream.handle);
            try self.stream.synchronize();
            return @intCast(h_arg[0]);
        }

        var ids_i32 = try self.gpa.alloc(i32, T);
        defer self.gpa.free(ids_i32);
        for (tok_ids, 0..) |id, i| ids_i32[i] = @intCast(id);
        try self.d_mtp_tok.uploadAsync(0, std.mem.sliceAsBytes(ids_i32), self.stream.handle);
        try self.d_mtp_pos.uploadAsync(0, std.mem.asBytes(&h_pos[0]), self.stream.handle);
        if (h_dev_src != self.d_mtp_h_in.ptr) {
            try self.d_mtp_h_in.copyFrom(0, h_dev_src, T * D * 2, self.stream.handle);
        }
        try self.enqueueMtp(T);
        try self.d_argmax.downloadAsync(0, std.mem.asBytes(&h_arg[0]), self.stream.handle);
        try self.stream.synchronize();
        return @intCast(h_arg[0]);
    }

    fn runVerifyK(self: *Engine, toks: []const u32, pos: usize, out_preds: []u32) !void {
        const T = toks.len;
        const h_tok = self.h_tok_pin.slice(i32);
        const h_pos = self.h_pos_pin.slice(i32);
        const h_arg = self.h_arg_pin.slice(i32);
        for (0..T) |i| h_tok[i] = @intCast(toks[i]);
        h_pos[0] = @intCast(pos);

        if (self.use_graphs and T >= 1 and T <= 8) {
            if (self.verify_graphs[T - 1] == null) {
                self.verify_graphs[T - 1] = try self.captureGraph(.m4_verify, T);
            }
            try self.d_tok_ids.uploadAsync(0, std.mem.sliceAsBytes(h_tok[0..T]), self.stream.handle);
            try self.d_seq_pos.uploadAsync(0, std.mem.asBytes(&h_pos[0]), self.stream.handle);
            try self.verify_graphs[T - 1].?.launchOn(self.stream);
            try self.d_argmax.downloadAsync(0, std.mem.sliceAsBytes(h_arg[0..T]), self.stream.handle);
            try self.stream.synchronize();
        } else {
            try self.d_tok_ids.uploadAsync(0, std.mem.sliceAsBytes(h_tok[0..T]), self.stream.handle);
            try self.d_seq_pos.uploadAsync(0, std.mem.asBytes(&h_pos[0]), self.stream.handle);
            try self.enqueueForward(T, true, null);
            try self.d_argmax.downloadAsync(0, std.mem.sliceAsBytes(h_arg[0..T]), self.stream.handle);
            try self.stream.synchronize();
        }
        for (0..T) |i| out_preds[i] = @intCast(h_arg[i]);
    }

    pub fn forwardStep(self: *Engine, tokens: []const u32, parity: ?*ParityCapture) !u32 {
        const T = tokens.len;
        if (T == 0 or T > self.max_batch) return error.InvalidBatchSize;
        if (self.seq_pos + T > self.max_seq) return error.ContextOverflow;

        if (T == 1 and parity == null and self.use_graphs and self.ssd_cache == null) {
            if (self.m1_graph_exec == null) {
                self.m1_graph_exec = try self.captureGraph(.m1, 1);
            }
            const h_tok = self.h_tok_pin.slice(i32);
            const h_pos = self.h_pos_pin.slice(i32);
            const h_arg = self.h_arg_pin.slice(i32);
            h_tok[0] = @intCast(tokens[0]);
            h_pos[0] = @intCast(self.seq_pos);
            try self.d_tok_ids.uploadAsync(0, std.mem.asBytes(&h_tok[0]), self.stream.handle);
            try self.d_seq_pos.uploadAsync(0, std.mem.asBytes(&h_pos[0]), self.stream.handle);
            try self.m1_graph_exec.?.launchOn(self.stream);
            try self.d_argmax.downloadAsync(0, std.mem.asBytes(&h_arg[0]), self.stream.handle);
            try self.stream.synchronize();
            self.seq_pos += 1;
            return @intCast(h_arg[0]);
        }

        var ids_i32 = try self.gpa.alloc(i32, T);
        defer self.gpa.free(ids_i32);
        for (tokens, 0..) |id, i| ids_i32[i] = @intCast(id);
        const pos_i32: i32 = @intCast(self.seq_pos);
        try self.d_tok_ids.uploadAsync(0, std.mem.sliceAsBytes(ids_i32), self.stream.handle);
        try self.d_seq_pos.uploadAsync(0, std.mem.asBytes(&pos_i32), self.stream.handle);

        try self.enqueueForward(T, false, parity);
        try self.stream.synchronize();

        var next_id: i32 = 0;
        try self.d_argmax.download(0, std.mem.asBytes(&next_id));
        self.seq_pos += T;
        return @intCast(next_id);
    }

    /// Chunked prefill supporting arbitrarily long prompts up to max_seq (e.g. 4k-16k tokens!).
    pub fn prefillPrompt(self: *Engine, prompt_ids: []const u32, populate_mtp: bool) !u32 {
        const L = prompt_ids.len;
        if (L == 0 or L >= self.max_seq) return error.ContextOverflow;
        const D = self.cfg.dim;
        const chunk_cap: usize = if (self.ssd_cache != null) 4 else self.max_batch;

        var mtp_toks = try self.gpa.alloc(u32, chunk_cap);
        defer self.gpa.free(mtp_toks);

        var first_tok: u32 = 0;
        var off: usize = 0;
        while (off < L) {
            const rem = L - off;
            const take: usize = if (rem < chunk_cap) rem else chunk_cap;
            first_tok = try self.forwardStep(prompt_ids[off .. off + take], null);

            if (populate_mtp and self.w.mtp.loaded) {
                for (0..take - 1) |i| mtp_toks[i] = prompt_ids[off + i + 1];
                mtp_toks[take - 1] = if (off + take < L) prompt_ids[off + take] else first_tok;

                try self.d_mtp_h_in.copyFrom(0, self.d_normed.ptr, take * D * 2, self.stream.handle);
                self.prefill_d1 = try self.runMtpStep(mtp_toks[0..take], self.d_mtp_h_in.ptr, off);
                self.prefill_last_h_idx = take - 1;
            }
            off += take;
        }
        self.prefill_prompt_len = L;
        return first_tok;
    }

    pub fn decodeMtpKStreaming(
        self: *Engine,
        mtp_k_raw: usize,
        prompt_ids: []const u32,
        first_tok: u32,
        eos_id: u32,
        out_buf: []u32,
        stats: *MtpStats,
        cb_ctx: ?*anyopaque,
        cb_fn: ?TokenCallback,
    ) !usize {
        if (!self.w.mtp.loaded) return error.MtpNotLoaded;
        const K: usize = @min(@max(mtp_k_raw, 1), 7);
        const V: usize = K + 1;
        const D = self.cfg.dim;
        const max_tokens = out_buf.len;
        if (max_tokens == 0) return 0;

        out_buf[0] = first_tok;
        if (cb_fn) |f| {
            if (first_tok != eos_id) f(cb_ctx.?, first_tok);
        }
        var count: usize = 1;
        if (count >= max_tokens or first_tok == eos_id) return count;

        const L = prompt_ids.len;
        var drafts: [7]u32 = undefined;
        var last_mtp_h: abi.DevicePtr = undefined;
        if (self.prefill_prompt_len == L) {
            drafts[0] = self.prefill_d1;
            last_mtp_h = self.d_mtp_h_out.ptr + self.prefill_last_h_idx * D * 2;
            self.prefill_prompt_len = 0;
        } else {
            var init_mtp_toks = try self.gpa.alloc(u32, L);
            defer self.gpa.free(init_mtp_toks);
            for (0..L - 1) |i| init_mtp_toks[i] = prompt_ids[i + 1];
            init_mtp_toks[L - 1] = first_tok;
            try self.d_mtp_h_in.copyFrom(0, self.d_normed.ptr, L * D * 2, self.stream.handle);
            drafts[0] = try self.runMtpStep(init_mtp_toks, self.d_mtp_h_in.ptr, 0);
            last_mtp_h = self.d_mtp_h_out.ptr + (L - 1) * D * 2;
        }
        for (1..K) |j| {
            const h_in = if (j == 1) last_mtp_h else self.d_mtp_h_out.ptr;
            drafts[j] = try self.runMtpStep(&[_]u32{drafts[j - 1]}, h_in, L + j - 1);
        }

        var last_tok = first_tok;

        while (count < max_tokens and last_tok != eos_id) {
            if (self.seq_pos + V > self.max_seq) break;

            const verify_pos = self.seq_pos;
            var vin: [8]u32 = undefined;
            var preds: [8]u32 = undefined;
            vin[0] = last_tok;
            for (0..K) |j| vin[j + 1] = drafts[j];
            try self.runVerifyK(vin[0..V], verify_pos, preds[0..V]);

            var k_match: usize = 0;
            while (k_match < K and preds[k_match] == drafts[k_match]) : (k_match += 1) {}

            const n_accept = k_match + 1;
            var accepted: [8]u32 = undefined;
            for (0..k_match) |i| accepted[i] = drafts[i];
            accepted[k_match] = preds[k_match];

            stats.verify_cycles += 1;
            stats.total_accepted += n_accept;
            stats.draft_accepted += k_match;

            var hit_eos = false;
            for (0..n_accept) |i| {
                if (count >= max_tokens) break;
                const tok = accepted[i];
                out_buf[count] = tok;
                count += 1;
                if (tok == eos_id) {
                    hit_eos = true;
                    break;
                }
                if (cb_fn) |f| f(cb_ctx.?, tok);
            }
            if (count >= max_tokens or hit_eos) break;

            if (k_match < K) {
                try self.rollbackGdpToSlot(k_match);
            }
            self.seq_pos = verify_pos + n_accept;
            last_tok = accepted[k_match];

            try self.d_mtp_h_in.copyFrom(0, self.d_normed.ptr, n_accept * D * 2, self.stream.handle);

            drafts[0] = try self.runMtpStep(accepted[0..n_accept], self.d_mtp_h_in.ptr, verify_pos);
            const mtp_last_h = self.d_mtp_h_out.ptr + (n_accept - 1) * D * 2;
            for (1..K) |j| {
                const h_in = if (j == 1) mtp_last_h else self.d_mtp_h_out.ptr;
                drafts[j] = try self.runMtpStep(&[_]u32{drafts[j - 1]}, h_in, verify_pos + n_accept + j - 1);
            }
        }
        return count;
    }

    pub fn decodeMtp3Streaming(
        self: *Engine,
        prompt_ids: []const u32,
        first_tok: u32,
        eos_id: u32,
        out_buf: []u32,
        stats: *MtpStats,
        cb_ctx: ?*anyopaque,
        cb_fn: ?TokenCallback,
    ) !usize {
        return self.decodeMtpKStreaming(3, prompt_ids, first_tok, eos_id, out_buf, stats, cb_ctx, cb_fn);
    }

    pub fn decodeMtpK(
        self: *Engine,
        mtp_k: usize,
        prompt_ids: []const u32,
        first_tok: u32,
        eos_id: u32,
        out_buf: []u32,
        stats: *MtpStats,
    ) !usize {
        return self.decodeMtpKStreaming(mtp_k, prompt_ids, first_tok, eos_id, out_buf, stats, null, null);
    }

    pub fn decodeMtp3(
        self: *Engine,
        prompt_ids: []const u32,
        first_tok: u32,
        eos_id: u32,
        out_buf: []u32,
        stats: *MtpStats,
    ) !usize {
        return self.decodeMtpKStreaming(3, prompt_ids, first_tok, eos_id, out_buf, stats, null, null);
    }
};
