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

pub const MAX_PREFIX_ENTRIES: usize = 8;

const PrefixEntry = struct {
    used: bool = false,
    lru_tick: u64 = 0,
    tokens: []u32 = &.{},
    len: usize = 0,
    gdp_states: ?cuda.DeviceBuffer = null,
    gdp_conv_q: ?cuda.DeviceBuffer = null,
    gdp_conv_k: ?cuda.DeviceBuffer = null,
    gdp_conv_v: ?cuda.DeviceBuffer = null,
    dsa_kv: ?cuda.DeviceBuffer = null,
    mtp_kv: ?cuda.DeviceBuffer = null,
    has_mtp: bool = false,
    mtp_next_tok: u32 = 0,
    is_full_prompt: bool = false,
    first_tok: u32 = 0,
    d1: u32 = 0,
    mtp_h_last: ?cuda.DeviceBuffer = null,

    fn clear(self: *PrefixEntry, gpa: Allocator) void {
        if (self.tokens.len > 0) gpa.free(self.tokens);
        if (self.gdp_states) |*b| b.free();
        if (self.gdp_conv_q) |*b| b.free();
        if (self.gdp_conv_k) |*b| b.free();
        if (self.gdp_conv_v) |*b| b.free();
        if (self.dsa_kv) |*b| b.free();
        if (self.mtp_kv) |*b| b.free();
        if (self.mtp_h_last) |*b| b.free();
        self.* = .{};
    }
};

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
    max_slots: usize = 1,
    seq_pos: usize = 0,
    prefill_d1: u32 = 0,
    probe_has_top2: bool = false,
    probe_top2: u32 = 0,
    probe_m0: f32 = 0.0,
    prefill_last_h_idx: usize = 0,
    prefill_prompt_len: usize = 0,
    prefix_cache: [MAX_PREFIX_ENTRIES]PrefixEntry = @splat(PrefixEntry{}),
    prefix_lru_clock: u64 = 0,
    prefix_hits: u64 = 0,
    prefix_saved_tokens: u64 = 0,

    // Optional Flash 422B --ssd-experts residency manager
    ssd_cache: ?*residency_mod.SSDExpertCache = null,

    // Captured CUDA Graphs
    m1_graph_exec: ?cuda.graph.Exec = null,
    verify_graphs: [8]?cuda.graph.Exec = .{ null, null, null, null, null, null, null, null },
    mtp_graphs: [8]?cuda.graph.Exec = .{ null, null, null, null, null, null, null, null },
    batch_direct_graphs: [8]?cuda.graph.Exec = .{ null, null, null, null, null, null, null, null },
    batch_mtp1_graphs: [8]?cuda.graph.Exec = .{ null, null, null, null, null, null, null, null },
    batch_mtp_draft_graphs: [4][5]?cuda.graph.Exec = .{ .{ null, null, null, null, null }, .{ null, null, null, null, null }, .{ null, null, null, null, null }, .{ null, null, null, null, null } },

    // Pinned host transfer buffers
    h_tok_pin: cuda.HostBuffer,
    h_pos_pin: cuda.HostBuffer,
    h_arg_pin: cuda.HostBuffer,
    h_margin_pin: cuda.HostBuffer,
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
    d_mtp_pos_last: cuda.DeviceBuffer,
    d_mtp_tok: cuda.DeviceBuffer,
    d_mtp_h_in: cuda.DeviceBuffer,
    d_mtp_concat: cuda.DeviceBuffer,
    d_mtp_x: cuda.DeviceBuffer,
    d_mtp_res: cuda.DeviceBuffer,
    d_mtp_h_out: cuda.DeviceBuffer,
    d_draft_out: cuda.DeviceBuffer,
    d_draft_margin_out: cuda.DeviceBuffer,
    d_batch_slots: cuda.DeviceBuffer,
    d_batch_row_slots: cuda.DeviceBuffer,
    d_batch_row_pos: cuda.DeviceBuffer,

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
    d_arg_vals2: cuda.DeviceBuffer,
    d_arg_margin: cuda.DeviceBuffer,
    d_arg_idxs: cuda.DeviceBuffer,
    d_argmax: cuda.DeviceBuffer,
    d_lm_xnorms: cuda.DeviceBuffer,
    d_lm_lb: cuda.DeviceBuffer,
    d_lm_cand_cnt: cuda.DeviceBuffer,
    d_lm_cand_ids: cuda.DeviceBuffer,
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
        return initWithSlots(gpa, driver, cfg, k, w, max_seq, max_batch, use_graphs, 1);
    }

    pub fn initWithSlots(
        gpa: Allocator,
        driver: *const cuda.Driver,
        cfg: *const config.ModelConfig,
        k: *const kernels_mod.Kernels,
        w: *const weights_mod.ModelWeights,
        max_seq: usize,
        max_batch: usize,
        use_graphs: bool,
        max_slots_raw: usize,
    ) !Engine {
        const max_slots: usize = @min(@max(max_slots_raw, 1), 8);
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
        const ptr_slots = @max(max_batch * cfg.moe_topk, 256);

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
            .max_slots = max_slots,
            .h_tok_pin = try cuda.HostBuffer.alloc(driver, 256),
            .h_pos_pin = try cuda.HostBuffer.alloc(driver, 256),
            .h_arg_pin = try cuda.HostBuffer.alloc(driver, 256),
            .h_margin_pin = try cuda.HostBuffer.alloc(driver, 64),
            .h_topk_pin = try cuda.HostBuffer.alloc(driver, 256 * @sizeOf(i32)),
            .h_ptrs_pin = try cuda.HostBuffer.alloc(driver, 4 * 256 * @sizeOf(u64)),
            .gdp_states = try cuda.DeviceBuffer.alloc(driver, cfg.num_gdp_layers * max_slots * gdp_state_per_layer),
            .gdp_conv_q = try cuda.DeviceBuffer.alloc(driver, cfg.num_gdp_layers * max_slots * conv_q_per_layer),
            .gdp_conv_k = try cuda.DeviceBuffer.alloc(driver, cfg.num_gdp_layers * max_slots * conv_k_per_layer),
            .gdp_conv_v = try cuda.DeviceBuffer.alloc(driver, cfg.num_gdp_layers * max_slots * conv_v_per_layer),
            .dsa_kv = try cuda.DeviceBuffer.alloc(driver, cfg.num_dsa_layers * max_slots * max_seq * 528),
            .gdp_states_snap = try cuda.DeviceBuffer.alloc(driver, cfg.num_gdp_layers * snap_slots * gdp_state_per_layer),
            .gdp_conv_q_snap = try cuda.DeviceBuffer.alloc(driver, cfg.num_gdp_layers * snap_slots * conv_q_per_layer),
            .gdp_conv_k_snap = try cuda.DeviceBuffer.alloc(driver, cfg.num_gdp_layers * snap_slots * conv_k_per_layer),
            .gdp_conv_v_snap = try cuda.DeviceBuffer.alloc(driver, cfg.num_gdp_layers * snap_slots * conv_v_per_layer),
            .mtp_kv = try cuda.DeviceBuffer.alloc(driver, max_slots * max_seq * 528),
            .d_mtp_pos = try cuda.DeviceBuffer.alloc(driver, @sizeOf(i32)),
            .d_mtp_pos_last = try cuda.DeviceBuffer.alloc(driver, @sizeOf(i32)),
            .d_mtp_tok = try cuda.DeviceBuffer.alloc(driver, max_batch * @sizeOf(i32)),
            .d_mtp_h_in = try cuda.DeviceBuffer.alloc(driver, max_batch * D * 2),
            .d_mtp_concat = try cuda.DeviceBuffer.alloc(driver, max_batch * 2 * D * 2),
            .d_mtp_x = try cuda.DeviceBuffer.alloc(driver, max_batch * D * 2),
            .d_mtp_res = try cuda.DeviceBuffer.alloc(driver, max_batch * D * 2),
            .d_mtp_h_out = try cuda.DeviceBuffer.alloc(driver, max_batch * D * 2),
            .d_draft_out = try cuda.DeviceBuffer.alloc(driver, 16 * @sizeOf(i32)),
            .d_draft_margin_out = try cuda.DeviceBuffer.alloc(driver, 16 * @sizeOf(f32)),
            .d_batch_slots = try cuda.DeviceBuffer.alloc(driver, 16 * @sizeOf(i32)),
            .d_batch_row_slots = try cuda.DeviceBuffer.alloc(driver, 16 * @sizeOf(i32)),
            .d_batch_row_pos = try cuda.DeviceBuffer.alloc(driver, 16 * @sizeOf(i32)),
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
            .d_u_mask = try cuda.DeviceBuffer.alloc(driver, 256 * @sizeOf(i32)),
            .d_u_slots = try cuda.DeviceBuffer.alloc(driver, 256 * 16 * @sizeOf(i32)),
            .d_pf_counts = try cuda.DeviceBuffer.alloc(driver, 512 * @sizeOf(i32)),
            .d_pf_offsets = try cuda.DeviceBuffer.alloc(driver, 513 * @sizeOf(i32)),
            .d_pf_active = try cuda.DeviceBuffer.alloc(driver, 512 * @sizeOf(i32)),
            .d_pf_act_cnt = try cuda.DeviceBuffer.alloc(driver, @sizeOf(i32)),
            .d_pf_sorted = try cuda.DeviceBuffer.alloc(driver, max_batch * cfg.moe_topk * @sizeOf(i32)),
            .d_latent_in = try cuda.DeviceBuffer.alloc(driver, max_batch * cfg.moe_latent_dim * 2),
            .d_moe_mid = try cuda.DeviceBuffer.alloc(driver, max_batch * cfg.moe_topk * cfg.moe_expert_hidden_dim * 2),
            .d_moe_part = try cuda.DeviceBuffer.alloc(driver, max_batch * cfg.moe_topk * cfg.moe_latent_dim * @sizeOf(f32)),
            .d_latent_norm = try cuda.DeviceBuffer.alloc(driver, max_batch * cfg.moe_latent_dim * 2),
            .d_logits = try cuda.DeviceBuffer.alloc(driver, 16 * cfg.vocab_size * @sizeOf(f32)),
            .d_arg_vals = try cuda.DeviceBuffer.alloc(driver, 64 * @sizeOf(f32)),
            .d_arg_vals2 = try cuda.DeviceBuffer.alloc(driver, 64 * @sizeOf(f32)),
            .d_arg_margin = try cuda.DeviceBuffer.alloc(driver, @sizeOf(f32)),
            .d_arg_idxs = try cuda.DeviceBuffer.alloc(driver, 128 * @sizeOf(i32)),
            .d_argmax = try cuda.DeviceBuffer.alloc(driver, 16 * @sizeOf(i32)),
            .d_lm_xnorms = try cuda.DeviceBuffer.alloc(driver, 16 * @sizeOf(f32)),
            .d_lm_lb = try cuda.DeviceBuffer.alloc(driver, 8192),
            .d_lm_cand_cnt = try cuda.DeviceBuffer.alloc(driver, 16 * @sizeOf(u32)),
            .d_lm_cand_ids = try cuda.DeviceBuffer.alloc(driver, 16 * cfg.vocab_size * @sizeOf(u32)),
            .d_f32_tmp = try cuda.DeviceBuffer.alloc(driver, max_batch * cfg.num_residuals * D * @sizeOf(f32)),
        };
        try eng.reset();
        return eng;
    }

    pub fn deinit(self: *Engine) void {
        for (&self.prefix_cache) |*pe| pe.clear(self.gpa);
        if (self.m1_graph_exec) |*ge| ge.deinit();
        for (&self.verify_graphs) |*vg| if (vg.*) |*ge| ge.deinit();
        for (&self.mtp_graphs) |*mg| if (mg.*) |*ge| ge.deinit();
        for (&self.batch_direct_graphs) |*bg| if (bg.*) |*ge| ge.deinit();
        for (&self.batch_mtp1_graphs) |*bg| if (bg.*) |*ge| ge.deinit();
        for (&self.batch_mtp_draft_graphs) |*row| for (row) |*bg| if (bg.*) |*ge| ge.deinit();
        self.h_tok_pin.free();
        self.h_pos_pin.free();
        self.h_arg_pin.free();
        self.h_margin_pin.free();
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
        self.d_mtp_pos_last.free();
        self.d_mtp_tok.free();
        self.d_mtp_h_in.free();
        self.d_mtp_concat.free();
        self.d_mtp_x.free();
        self.d_mtp_res.free();
        self.d_mtp_h_out.free();
        self.d_draft_out.free();
        self.d_draft_margin_out.free();
        self.d_batch_slots.free();
        self.d_batch_row_slots.free();
        self.d_batch_row_pos.free();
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
        self.d_arg_vals2.free();
        self.d_arg_margin.free();
        self.d_arg_idxs.free();
        self.d_argmax.free();
        self.d_lm_xnorms.free();
        self.d_lm_lb.free();
        self.d_lm_cand_cnt.free();
        self.d_lm_cand_ids.free();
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
        return self.enqueueForwardSlot(0, T, verify_all_logits, true, parity);
    }

    fn enqueueForwardEx(self: *Engine, T: usize, verify_all_logits: bool, compute_logits: bool, parity: ?*ParityCapture) !void {
        return self.enqueueForwardSlot(0, T, verify_all_logits, compute_logits, parity);
    }

    fn enqueueForwardSlot(self: *Engine, slot: usize, T: usize, verify_all_logits: bool, compute_logits: bool, parity: ?*ParityCapture) !void {
        return self.enqueueForwardCore(slot, 0, 1, T, verify_all_logits, compute_logits, parity);
    }

    /// Unified forward core:
    ///   - batch_B == 0: single-stream on `slot` (T tokens sequentially)
    ///   - batch_B > 0 : multi-stream shared-round across `batch_B` independent slots, `batch_TPS` (1 or 2) tokens/stream (`T = batch_B * batch_TPS`)!
    fn enqueueForwardCore(self: *Engine, slot: usize, batch_B: usize, batch_TPS: usize, T: usize, verify_all_logits: bool, compute_logits: bool, parity: ?*ParityCapture) !void {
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

        var pre_normed = false;
        var final_normed = false;
        for (cfg.blocks, 0..) |spec, bi| {
            const bw = &self.w.blocks[bi];

            var ssd_ptrs_buf: [64]residency_mod.ExpertPtrs = undefined;
            var ssd_prefetched = false;
            if (spec.ffn == .moe and cfg.moe_shortcut_pos1) {
                if (!pre_normed) {
                    try k.wideReadRms(self.d_streams.ptr, bw.moe.shortcut_read_logit, bw.moe.shortcut_pre_norm, self.d_shortcut.ptr, T, D, cfg.num_residuals, cfg.norm_eps, self.stream);
                }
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

            if (!pre_normed) {
                try k.wideReadRms(self.d_streams.ptr, bw.attn_conn.read_logit, bw.attn_norm, self.d_normed.ptr, T, D, cfg.num_residuals, cfg.norm_eps, self.stream);
            }
            pre_normed = false;

            switch (spec.mixer) {
                .gdp => {
                    const g = bw.gdp;
                    if (T >= 2 and T <= 8 and (D & 15) == 0) {
                        if (g.wq.bf12_ec != 0 and g.wk.bf12_ec != 0 and g.wv.bf12_ec != 0 and g.wo_gate.bf12_ec != 0 and g.w_decay.bf12_ec != 0 and g.w_beta.bf12_ec != 0) {
                            try k.linearBf12Fused6Mc(
                                T, self.d_normed.ptr,
                                g.wq, self.d_q.ptr, gdp_q_dim,
                                g.wk, self.d_k.ptr, gdp_k_dim,
                                g.wv, self.d_v.ptr, gdp_v_dim,
                                g.wo_gate, self.d_gate.ptr, gdp_v_out,
                                g.w_decay, self.d_decay.ptr, cfg.gdp_n_v_heads,
                                g.w_beta, self.d_beta.ptr, cfg.gdp_n_v_heads * cfg.gdp_num_householder,
                                D, self.stream,
                            );
                        } else if (T == 4 and g.wq.bf12_ec == 0 and g.wq.scale == 0 and g.wk.scale == 0 and g.wv.scale == 0 and g.wo_gate.scale == 0 and g.w_decay.scale == 0 and g.w_beta.scale == 0) {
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
                        } else if ((T == 4 or T == 8) and g.wq.scale != 0 and g.wk.scale != 0 and g.wv.scale != 0 and g.wo_gate.scale != 0 and g.w_decay.scale == 0 and g.w_beta.scale == 0) {
                            if (T == 8) {
                                try k.linearMxfp8Fused4M8(
                                    self.d_normed.ptr,
                                    g.wq, self.d_q.ptr, gdp_q_dim,
                                    g.wk, self.d_k.ptr, gdp_k_dim,
                                    g.wv, self.d_v.ptr, gdp_v_dim,
                                    g.wo_gate, self.d_gate.ptr, gdp_v_out,
                                    D, self.stream,
                                );
                                try k.linear(self.d_normed.ptr, g.w_decay, self.d_decay.ptr, T, cfg.gdp_n_v_heads, D, false, self.stream);
                                try k.linear(self.d_normed.ptr, g.w_beta, self.d_beta.ptr, T, cfg.gdp_n_v_heads * cfg.gdp_num_householder, D, false, self.stream);
                            } else {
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
                            }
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
                    const st_elems = cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim;
                    const st_stride = st_elems * @sizeOf(f32);
                    if (batch_B > 0) {
                        const cq_base = self.gdp_conv_q.ptr + spec.gdp_idx * self.max_slots * cq_stride;
                        const ck_base = self.gdp_conv_k.ptr + spec.gdp_idx * self.max_slots * ck_stride;
                        const cv_base = self.gdp_conv_v.ptr + spec.gdp_idx * self.max_slots * cv_stride;
                        const use_bsnap = (batch_TPS == 2);
                        const cq_snap_b: abi.DevicePtr = if (use_bsnap) (self.gdp_conv_q_snap.ptr + spec.gdp_idx * 8 * cq_stride) else 0;
                        const ck_snap_b: abi.DevicePtr = if (use_bsnap) (self.gdp_conv_k_snap.ptr + spec.gdp_idx * 8 * ck_stride) else 0;
                        const cv_snap_b: abi.DevicePtr = if (use_bsnap) (self.gdp_conv_v_snap.ptr + spec.gdp_idx * 8 * cv_stride) else 0;
                        try k.gdpConvSiluBatched(self.d_q.ptr, cq_base, cq_snap_b, 3 * gdp_q_dim, self.d_batch_slots.ptr, g.q_conv1d, batch_B, batch_TPS, gdp_q_dim, self.stream);
                        try k.gdpConvSiluBatched(self.d_k.ptr, ck_base, ck_snap_b, 3 * gdp_k_dim, self.d_batch_slots.ptr, g.k_conv1d, batch_B, batch_TPS, gdp_k_dim, self.stream);
                        try k.gdpConvSiluBatched(self.d_v.ptr, cv_base, cv_snap_b, 3 * gdp_v_dim, self.d_batch_slots.ptr, g.v_conv1d, batch_B, batch_TPS, gdp_v_dim, self.stream);
                        const st_base = self.gdp_states.ptr + spec.gdp_idx * self.max_slots * st_stride;
                        const st_snap_b: abi.DevicePtr = if (use_bsnap) (self.gdp_states_snap.ptr + spec.gdp_idx * 8 * st_stride) else 0;
                        try k.gdpHouseholder3Batched(self.d_q.ptr, self.d_k.ptr, self.d_v.ptr, self.d_decay.ptr, self.d_beta.ptr, g.a_log, g.dt_bias, st_base, st_snap_b, st_elems, self.d_batch_slots.ptr, self.d_attn_out.ptr, batch_B, batch_TPS, cfg.gdp_n_v_heads, cfg.gdp_num_householder, cfg.gdp_has_decay_lb, cfg.gdp_decay_lb, self.stream);
                    } else {
                        const cq_ptr = self.gdp_conv_q.ptr + (spec.gdp_idx * self.max_slots + slot) * cq_stride;
                        const ck_ptr = self.gdp_conv_k.ptr + (spec.gdp_idx * self.max_slots + slot) * ck_stride;
                        const cv_ptr = self.gdp_conv_v.ptr + (spec.gdp_idx * self.max_slots + slot) * cv_stride;
                        const cq_snap: abi.DevicePtr = if (verify_all_logits) (self.gdp_conv_q_snap.ptr + spec.gdp_idx * 8 * cq_stride) else 0;
                        const ck_snap: abi.DevicePtr = if (verify_all_logits) (self.gdp_conv_k_snap.ptr + spec.gdp_idx * 8 * ck_stride) else 0;
                        const cv_snap: abi.DevicePtr = if (verify_all_logits) (self.gdp_conv_v_snap.ptr + spec.gdp_idx * 8 * cv_stride) else 0;

                        try k.gdpConvSiluQkvSnap(
                            self.d_q.ptr, cq_ptr, cq_snap, g.q_conv1d, gdp_q_dim,
                            self.d_k.ptr, ck_ptr, ck_snap, g.k_conv1d, gdp_k_dim,
                            self.d_v.ptr, cv_ptr, cv_snap, g.v_conv1d, gdp_v_dim,
                            T, self.stream,
                        );

                        const st_ptr = self.gdp_states.ptr + (spec.gdp_idx * self.max_slots + slot) * st_stride;
                        const st_snap: abi.DevicePtr = if (verify_all_logits) (self.gdp_states_snap.ptr + spec.gdp_idx * 8 * st_stride) else 0;
                        try k.gdpHouseholder3(self.d_q.ptr, self.d_k.ptr, self.d_v.ptr, self.d_decay.ptr, self.d_beta.ptr, g.a_log, g.dt_bias, st_ptr, st_snap, self.d_attn_out.ptr, T, cfg.gdp_n_v_heads, cfg.gdp_num_householder, cfg.gdp_has_decay_lb, cfg.gdp_decay_lb, self.stream);
                    }
                    try k.gdpONorm(self.d_attn_out.ptr, self.d_gate.ptr, g.o_norm, self.d_onorm_out.ptr, T, cfg.gdp_n_v_heads, cfg.gdp_v_head_dim, cfg.norm_eps, self.stream);
                    try k.linear(self.d_onorm_out.ptr, g.wo, self.d_mixer_out.ptr, T, D, gdp_v_out, false, self.stream);
                },
                .dsa => {
                    const d = bw.dsa;
                    if (T >= 2 and T <= 8 and (D & 15) == 0 and d.wq.bf12_ec != 0 and d.wk.bf12_ec != 0 and d.wv.bf12_ec != 0) {
                        try k.linearBf12Fused6Mc(
                            T, self.d_normed.ptr,
                            d.wq, self.d_q.ptr, dsa_q_dim,
                            d.wk, self.d_k.ptr, dsa_kv_dim,
                            d.wv, self.d_v.ptr, dsa_kv_dim,
                            .{}, 0, 0, .{}, 0, 0, .{}, 0, 0,
                            D, self.stream,
                        );
                    } else if (T == 4 and (D & 15) == 0 and d.wq.bf12_ec == 0 and d.wq.scale == 0 and d.wk.scale == 0 and d.wv.scale == 0) {
                        try k.linearBf16Fused6M4(
                            self.d_normed.ptr,
                            d.wq.data, self.d_q.ptr, dsa_q_dim,
                            d.wk.data, self.d_k.ptr, dsa_kv_dim,
                            d.wv.data, self.d_v.ptr, dsa_kv_dim,
                            0, 0, 0, 0, 0, 0, 0, 0, 0,
                            D, self.stream,
                        );
                    } else if ((T == 4 or T == 8) and (D & 15) == 0 and d.wq.scale != 0 and d.wk.scale != 0 and d.wv.scale != 0) {
                        if (T == 8) {
                            try k.linearMxfp8Fused4M8(
                                self.d_normed.ptr,
                                d.wq, self.d_q.ptr, dsa_q_dim,
                                d.wk, self.d_k.ptr, dsa_kv_dim,
                                d.wv, self.d_v.ptr, dsa_kv_dim,
                                .{}, 0, 0,
                                D, self.stream,
                            );
                        } else {
                            try k.linearMxfp8Fused4M4(
                                self.d_normed.ptr,
                                d.wq, self.d_q.ptr, dsa_q_dim,
                                d.wk, self.d_k.ptr, dsa_kv_dim,
                                d.wv, self.d_v.ptr, dsa_kv_dim,
                                .{}, 0, 0,
                                D, self.stream,
                            );
                        }
                    } else {
                        try k.linear(self.d_normed.ptr, d.wq, self.d_q.ptr, T, dsa_q_dim, D, false, self.stream);
                        try k.linear(self.d_normed.ptr, d.wk, self.d_k.ptr, T, dsa_kv_dim, D, false, self.stream);
                        try k.linear(self.d_normed.ptr, d.wv, self.d_v.ptr, T, dsa_kv_dim, D, false, self.stream);
                    }

                    const slot_kv_bytes = self.max_seq * 528;
                    if (batch_B > 0) {
                        const kv_base = self.dsa_kv.ptr + spec.dsa_idx * self.max_slots * slot_kv_bytes;
                        try k.dsaKvWriteFp8Batched(self.d_k.ptr, self.d_v.ptr, kv_base, slot_kv_bytes, self.d_batch_row_slots.ptr, self.d_batch_row_pos.ptr, T, self.stream);
                        try k.dsaAttnFp8Batched(self.d_q.ptr, kv_base, slot_kv_bytes, self.d_batch_row_slots.ptr, self.d_batch_row_pos.ptr, self.d_attn_out.ptr, T, cfg.n_heads, self.stream);
                    } else {
                        const kv_ptr = self.dsa_kv.ptr + (spec.dsa_idx * self.max_slots + slot) * slot_kv_bytes;
                        try k.dsaKvWriteFp8(self.d_k.ptr, self.d_v.ptr, kv_ptr, self.d_seq_pos.ptr, T, self.stream);
                        try k.dsaAttnFp8(self.d_q.ptr, kv_ptr, 0, self.d_attn_out.ptr, T, cfg.n_heads, self.d_seq_pos.ptr, cfg.dsa_topk, self.stream);
                    }
                    try k.linear(self.d_attn_out.ptr, d.wo, self.d_mixer_out.ptr, T, D, dsa_q_dim, false, self.stream);
                },
            }

            if (spec.ffn == .none) {
                try k.wideWrite(self.d_streams.ptr, self.d_mixer_out.ptr, 0, bw.attn_conn.write_logit, bw.attn_conn.retention_logit, T, D, cfg.num_residuals, cfg.max_forget, self.stream);
            } else {
                try k.wideWriteReadRms(self.d_streams.ptr, self.d_mixer_out.ptr, 0, bw.attn_conn.write_logit, bw.attn_conn.retention_logit, bw.ffn_conn.read_logit, bw.ffn_norm, self.d_normed.ptr, T, D, cfg.num_residuals, cfg.max_forget, cfg.norm_eps, self.stream);
            }

            switch (spec.ffn) {
                .none => {},
                .dense => {
                    try k.linear(self.d_normed.ptr, bw.dense_ffn.w1, self.d_ffn_mid.ptr, T, cfg.hidden_dim, D, false, self.stream);
                    try k.clampedRelu2(self.d_ffn_mid.ptr, self.d_ffn_mid.ptr, T * cfg.hidden_dim, cfg.clamp_scale, self.stream);
                    try k.linear(self.d_ffn_mid.ptr, bw.dense_ffn.w2, self.d_shared_out.ptr, T, D, cfg.hidden_dim, false, self.stream);
                    if (self.ssd_cache == null and bi + 1 < cfg.blocks.len) {
                        const nspec = cfg.blocks[bi + 1];
                        const nbw = &self.w.blocks[bi + 1];
                        if (nspec.ffn == .moe and cfg.moe_shortcut_pos1) {
                            try k.wideWriteReadRmsDual(self.d_streams.ptr, self.d_shared_out.ptr, 0, bw.ffn_conn.write_logit, bw.ffn_conn.retention_logit, nbw.moe.shortcut_read_logit, nbw.moe.shortcut_pre_norm, self.d_shortcut.ptr, nbw.attn_conn.read_logit, nbw.attn_norm, self.d_normed.ptr, T, D, cfg.num_residuals, cfg.max_forget, cfg.norm_eps, self.stream);
                        } else {
                            try k.wideWriteReadRms(self.d_streams.ptr, self.d_shared_out.ptr, 0, bw.ffn_conn.write_logit, bw.ffn_conn.retention_logit, nbw.attn_conn.read_logit, nbw.attn_norm, self.d_normed.ptr, T, D, cfg.num_residuals, cfg.max_forget, cfg.norm_eps, self.stream);
                        }
                        pre_normed = true;
                    } else if (self.ssd_cache == null and bi + 1 == cfg.blocks.len) {
                        try k.wideWriteReadRms(self.d_streams.ptr, self.d_shared_out.ptr, 0, bw.ffn_conn.write_logit, bw.ffn_conn.retention_logit, self.w.wide_readout_logit, self.w.final_norm, self.d_normed.ptr, T, D, cfg.num_residuals, cfg.max_forget, cfg.norm_eps, self.stream);
                        final_normed = true;
                    } else {
                        try k.wideWrite(self.d_streams.ptr, self.d_shared_out.ptr, 0, bw.ffn_conn.write_logit, bw.ffn_conn.retention_logit, T, D, cfg.num_residuals, cfg.max_forget, self.stream);
                    }
                },
                .moe => {
                    const m = bw.moe;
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
                            if (T >= 2 and T <= 16) {
                                try k.moeGroupUniqueResident(self.d_topk_ids.ptr, m.w1_codes, m.stride_w1_codes, m.w1_scales, m.stride_w1_scales, m.w2_codes, m.stride_w2_codes, m.w2_scales, m.stride_w2_scales, 0, 0, 0, 0, self.d_u_count.ptr, self.d_u_mask.ptr, self.d_u_slots.ptr, self.d_w1_ptrs.ptr, self.d_s1_ptrs.ptr, self.d_w2_ptrs.ptr, self.d_s2_ptrs.ptr, T, cfg.moe_topk, self.stream);
                                if (is_h3) {
                                    try k.moeH3Fc1Grouped(self.d_latent_in.ptr, self.d_u_count.ptr, self.d_u_mask.ptr, self.d_u_slots.ptr, self.d_w1_ptrs.ptr, self.d_s1_ptrs.ptr, self.d_moe_mid.ptr, T * cfg.moe_topk, cfg.moe_expert_hidden_dim, cfg.moe_latent_dim, cfg.clamp_scale, self.stream);
                                    try k.signedFwht256Bf16(self.d_moe_mid.ptr, T * cfg.moe_topk, cfg.moe_expert_hidden_dim, self.stream);
                                    try k.moeH3Fc2Grouped(self.d_moe_mid.ptr, self.d_u_count.ptr, self.d_u_mask.ptr, self.d_u_slots.ptr, self.d_w2_ptrs.ptr, self.d_s2_ptrs.ptr, self.d_topk_weights.ptr, self.d_moe_part.ptr, T * cfg.moe_topk, cfg.moe_latent_dim, cfg.moe_expert_hidden_dim, self.stream);
                                } else {
                                    try k.moeH2Fc1Grouped(self.d_latent_in.ptr, self.d_u_count.ptr, self.d_u_mask.ptr, self.d_u_slots.ptr, self.d_w1_ptrs.ptr, self.d_s1_ptrs.ptr, self.d_moe_mid.ptr, T * cfg.moe_topk, cfg.moe_expert_hidden_dim, cfg.moe_latent_dim, cfg.clamp_scale, self.stream);
                                    try k.signedFwht256Bf16(self.d_moe_mid.ptr, T * cfg.moe_topk, cfg.moe_expert_hidden_dim, self.stream);
                                    try k.moeH2Fc2Grouped(self.d_moe_mid.ptr, self.d_u_count.ptr, self.d_u_mask.ptr, self.d_u_slots.ptr, self.d_w2_ptrs.ptr, self.d_s2_ptrs.ptr, self.d_topk_weights.ptr, self.d_moe_part.ptr, T * cfg.moe_topk, cfg.moe_latent_dim, cfg.moe_expert_hidden_dim, self.stream);
                                }
                            } else if (T > 16) {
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
                        } else if (T >= 2 and T <= 16) {
                            const use_sp = (m.w2_col_codes != 0);
                            try k.moeGroupUniqueResident(self.d_topk_ids.ptr, m.w1_codes, m.stride_w1_codes, m.w1_scales, m.stride_w1_scales, m.w2_codes, m.stride_w2_codes, m.w2_scales, m.stride_w2_scales, m.w2_col_codes, m.stride_w2_col_codes, m.w2_col_scales, m.stride_w2_col_scales, self.d_u_count.ptr, self.d_u_mask.ptr, self.d_u_slots.ptr, self.d_w1_ptrs.ptr, self.d_s1_ptrs.ptr, self.d_w2_ptrs.ptr, self.d_s2_ptrs.ptr, T, cfg.moe_topk, self.stream);
                            try k.moeMxfp4Fc1Grouped(self.d_latent_in.ptr, self.d_u_count.ptr, self.d_u_mask.ptr, self.d_u_slots.ptr, self.d_w1_ptrs.ptr, self.d_s1_ptrs.ptr, self.d_moe_mid.ptr, T * cfg.moe_topk, cfg.moe_expert_hidden_dim, cfg.moe_latent_dim, cfg.clamp_scale, self.stream);
                            if (use_sp) {
                                try k.moeMxfp4Fc2SparseGrouped(self.d_moe_mid.ptr, self.d_u_count.ptr, self.d_u_mask.ptr, self.d_u_slots.ptr, self.d_w2_ptrs.ptr, self.d_s2_ptrs.ptr, self.d_topk_weights.ptr, self.d_moe_part.ptr, T * cfg.moe_topk, cfg.moe_latent_dim, cfg.moe_expert_hidden_dim, self.stream);
                            } else {
                                try k.moeMxfp4Fc2Grouped(self.d_moe_mid.ptr, self.d_u_count.ptr, self.d_u_mask.ptr, self.d_u_slots.ptr, self.d_w2_ptrs.ptr, self.d_s2_ptrs.ptr, self.d_topk_weights.ptr, self.d_moe_part.ptr, T * cfg.moe_topk, cfg.moe_latent_dim, cfg.moe_expert_hidden_dim, self.stream);
                            }
                        } else if (T > 16) {
                            try k.moePrefillBucket(self.d_topk_ids.ptr, self.d_pf_counts.ptr, self.d_pf_offsets.ptr, self.d_pf_active.ptr, self.d_pf_act_cnt.ptr, self.d_pf_sorted.ptr, T * cfg.moe_topk, self.stream);
                            try k.moeMxfp4Fc1Prefill(self.d_latent_in.ptr, self.d_pf_active.ptr, self.d_pf_act_cnt.ptr, self.d_pf_offsets.ptr, self.d_pf_sorted.ptr, m.w1_codes, m.stride_w1_codes, m.w1_scales, m.stride_w1_scales, self.d_moe_mid.ptr, cfg.moe_expert_hidden_dim, cfg.moe_latent_dim, cfg.moe_topk, cfg.clamp_scale, self.stream);
                            if (m.w2_col_codes != 0) {
                                try k.moeMxfp4Fc2ColPrefill(self.d_moe_mid.ptr, self.d_pf_active.ptr, self.d_pf_act_cnt.ptr, self.d_pf_offsets.ptr, self.d_pf_sorted.ptr, m.w2_col_codes, m.stride_w2_col_codes, m.w2_col_scales, m.stride_w2_col_scales, self.d_topk_weights.ptr, self.d_moe_part.ptr, cfg.moe_latent_dim, cfg.moe_expert_hidden_dim, self.stream);
                            } else {
                                try k.moeMxfp4Fc2Prefill(self.d_moe_mid.ptr, self.d_pf_active.ptr, self.d_pf_act_cnt.ptr, self.d_pf_offsets.ptr, self.d_pf_sorted.ptr, m.w2_codes, m.stride_w2_codes, m.w2_scales, m.stride_w2_scales, self.d_topk_weights.ptr, self.d_moe_part.ptr, cfg.moe_latent_dim, cfg.moe_expert_hidden_dim, self.stream);
                            }
                        } else {
                            const use_sp = (m.w2_col_codes != 0);
                            const w2_c = if (use_sp) m.w2_col_codes else m.w2_codes;
                            const sw2_c = if (use_sp) m.stride_w2_col_codes else m.stride_w2_codes;
                            const w2_s = if (use_sp) m.w2_col_scales else m.w2_scales;
                            const sw2_s = if (use_sp) m.stride_w2_col_scales else m.stride_w2_scales;
                            try k.moeFillResidentPtrs(self.d_topk_ids.ptr, m.w1_codes, m.stride_w1_codes, m.w1_scales, m.stride_w1_scales, w2_c, sw2_c, w2_s, sw2_s, self.d_w1_ptrs.ptr, self.d_s1_ptrs.ptr, self.d_w2_ptrs.ptr, self.d_s2_ptrs.ptr, T * cfg.moe_topk, self.stream);
                            try k.moeMxfp4Fc1Act(self.d_latent_in.ptr, self.d_w1_ptrs.ptr, self.d_s1_ptrs.ptr, self.d_moe_mid.ptr, T * cfg.moe_topk, cfg.moe_topk, cfg.moe_expert_hidden_dim, cfg.moe_latent_dim, cfg.clamp_scale, self.stream);
                            if (use_sp) {
                                try k.moeMxfp4Fc2SparsePart(self.d_moe_mid.ptr, self.d_w2_ptrs.ptr, self.d_s2_ptrs.ptr, self.d_topk_weights.ptr, self.d_moe_part.ptr, T * cfg.moe_topk, cfg.moe_latent_dim, cfg.moe_expert_hidden_dim, self.stream);
                            } else {
                                try k.moeMxfp4Fc2Part(self.d_moe_mid.ptr, self.d_w2_ptrs.ptr, self.d_s2_ptrs.ptr, self.d_topk_weights.ptr, self.d_moe_part.ptr, T * cfg.moe_topk, cfg.moe_latent_dim, cfg.moe_expert_hidden_dim, self.stream);
                            }
                        }
                        try k.moeReduceRms(self.d_moe_part.ptr, m.routed_norm, self.d_latent_norm.ptr, T, cfg.moe_topk, cfg.moe_latent_dim, cfg.norm_eps, self.stream);
                        try k.linear(self.d_latent_norm.ptr, m.up_proj, self.d_routed_out.ptr, T, D, cfg.moe_latent_dim, false, self.stream);

                        try k.linear(self.d_normed.ptr, m.shared_w1, self.d_ffn_mid.ptr, T, shared_h, D, false, self.stream);
                        try k.clampedRelu2(self.d_ffn_mid.ptr, self.d_ffn_mid.ptr, T * shared_h, cfg.clamp_scale, self.stream);
                        try k.linear(self.d_ffn_mid.ptr, m.shared_w2, self.d_shared_out.ptr, T, D, shared_h, false, self.stream);

                        if (bi + 1 < cfg.blocks.len) {
                            const nspec = cfg.blocks[bi + 1];
                            const nbw = &self.w.blocks[bi + 1];
                            if (nspec.ffn == .moe and cfg.moe_shortcut_pos1) {
                                try k.wideWriteReadRmsDual(self.d_streams.ptr, self.d_shared_out.ptr, self.d_routed_out.ptr, bw.ffn_conn.write_logit, bw.ffn_conn.retention_logit, nbw.moe.shortcut_read_logit, nbw.moe.shortcut_pre_norm, self.d_shortcut.ptr, nbw.attn_conn.read_logit, nbw.attn_norm, self.d_normed.ptr, T, D, cfg.num_residuals, cfg.max_forget, cfg.norm_eps, self.stream);
                            } else {
                                try k.wideWriteReadRms(self.d_streams.ptr, self.d_shared_out.ptr, self.d_routed_out.ptr, bw.ffn_conn.write_logit, bw.ffn_conn.retention_logit, nbw.attn_conn.read_logit, nbw.attn_norm, self.d_normed.ptr, T, D, cfg.num_residuals, cfg.max_forget, cfg.norm_eps, self.stream);
                            }
                            pre_normed = true;
                        } else {
                            try k.wideWriteReadRms(self.d_streams.ptr, self.d_shared_out.ptr, self.d_routed_out.ptr, bw.ffn_conn.write_logit, bw.ffn_conn.retention_logit, self.w.wide_readout_logit, self.w.final_norm, self.d_normed.ptr, T, D, cfg.num_residuals, cfg.max_forget, cfg.norm_eps, self.stream);
                            final_normed = true;
                        }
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

        if (!final_normed) {
            try k.wideReadRms(self.d_streams.ptr, self.w.wide_readout_logit, self.w.final_norm, self.d_normed.ptr, T, D, cfg.num_residuals, cfg.norm_eps, self.stream);
        }
        if (parity) |pc| pc.after_norm = try self.dumpBf16AsF32(self.d_normed.ptr, T * D);

        if (!compute_logits) return;
        const use_exact_int5 = (self.w.lm_int5.qlo != 0 and self.w.lm_head.bf12_ec != 0 and parity == null);
        if (verify_all_logits) {
            if (use_exact_int5 and T <= 16) {
                try k.exactArgmaxLmHeadInt5Bf12(
                    self.d_normed.ptr, self.w.lm_int5, self.w.lm_head,
                    self.d_lm_xnorms.ptr, self.d_lm_lb.ptr, self.d_lm_cand_cnt.ptr, self.d_lm_cand_ids.ptr,
                    self.d_logits.ptr, self.d_argmax.ptr,
                    T, cfg.vocab_size, D, self.stream,
                );
            } else {
                try k.linear(self.d_normed.ptr, self.w.lm_head, self.d_logits.ptr, T, cfg.vocab_size, D, true, self.stream);
                for (0..T) |ti| {
                    const l_ptr = self.d_logits.ptr + ti * cfg.vocab_size * @sizeOf(f32);
                    const a_ptr = self.d_argmax.ptr + ti * @sizeOf(i32);
                    try k.argmaxF32(l_ptr, self.d_arg_vals.ptr, self.d_arg_idxs.ptr, a_ptr, cfg.vocab_size, self.stream);
                }
            }
        } else {
            const last_hidden = self.d_normed.ptr + (T - 1) * D * 2;
            if (use_exact_int5) {
                try k.exactArgmaxLmHeadInt5Bf12(
                    last_hidden, self.w.lm_int5, self.w.lm_head,
                    self.d_lm_xnorms.ptr, self.d_lm_lb.ptr, self.d_lm_cand_cnt.ptr, self.d_lm_cand_ids.ptr,
                    self.d_logits.ptr, self.d_argmax.ptr,
                    1, cfg.vocab_size, D, self.stream,
                );
            } else {
                try k.linear(last_hidden, self.w.lm_head, self.d_logits.ptr, 1, cfg.vocab_size, D, true, self.stream);
                try k.argmaxF32(self.d_logits.ptr, self.d_arg_vals.ptr, self.d_arg_idxs.ptr, self.d_argmax.ptr, cfg.vocab_size, self.stream);
            }
        }
    }

    fn enqueueMtp(self: *Engine, T: usize) !void {
        return self.enqueueMtpSlot(0, T, false);
    }

    fn enqueueMtpEx(self: *Engine, T: usize, kv_only_all: bool) !void {
        return self.enqueueMtpSlot(0, T, kv_only_all);
    }

    fn enqueueMtpSlot(self: *Engine, slot: usize, T: usize, kv_only_all: bool) !void {
        const cfg = self.cfg;
        const k = self.k;
        const mtp = self.w.mtp;
        const D = cfg.dim;
        const dsa_q_dim = cfg.n_heads * cfg.head_dim;
        const dsa_kv_dim = cfg.n_kv_heads * cfg.head_dim;

        try k.mtpEmbedConcatNorm(self.d_mtp_tok.ptr, self.w.tok_embeddings, self.d_mtp_h_in.ptr, mtp.norm_e, mtp.norm_h, self.d_mtp_concat.ptr, T, D, cfg.norm_eps, self.stream);
        try k.linear(self.d_mtp_concat.ptr, mtp.linear, self.d_mtp_x.ptr, T, D, 2 * D, false, self.stream);
        try k.rmsNorm(self.d_mtp_x.ptr, mtp.attn_norm, self.d_normed.ptr, T, D, cfg.norm_eps, self.stream);

        try k.linear(self.d_normed.ptr, mtp.dsa.wk, self.d_k.ptr, T, dsa_kv_dim, D, false, self.stream);
        try k.linear(self.d_normed.ptr, mtp.dsa.wv, self.d_v.ptr, T, dsa_kv_dim, D, false, self.stream);
        const mtp_kv_ptr = self.mtp_kv.ptr + slot * self.max_seq * 528;
        try k.dsaKvWriteFp8(self.d_k.ptr, self.d_v.ptr, mtp_kv_ptr, self.d_mtp_pos.ptr, T, self.stream);
        if (kv_only_all and self.route_saliency == null) return;

        const last_only = (self.route_saliency == null and T > 1);
        const T_act: usize = if (last_only) 1 else T;
        const x_act = if (last_only) (self.d_mtp_x.ptr + (T - 1) * D * 2) else self.d_mtp_x.ptr;
        const n_act = if (last_only) (self.d_normed.ptr + (T - 1) * D * 2) else self.d_normed.ptr;
        const pos_act = if (last_only) self.d_mtp_pos_last.ptr else self.d_mtp_pos.ptr;

        if (cfg.mtp_shortcut_moe) {
            try k.rmsNorm(x_act, mtp.moe.shortcut_pre_norm, self.d_shortcut.ptr, T_act, D, cfg.norm_eps, self.stream);
        }

        try k.linear(n_act, mtp.dsa.wq, self.d_q.ptr, T_act, dsa_q_dim, D, false, self.stream);
        try k.dsaAttnFp8(self.d_q.ptr, mtp_kv_ptr, 0, self.d_attn_out.ptr, T_act, cfg.n_heads, pos_act, cfg.dsa_topk, self.stream);
        try k.linear(self.d_attn_out.ptr, mtp.dsa.wo, self.d_mixer_out.ptr, T_act, D, dsa_q_dim, false, self.stream);

        try k.addRmsNorm(x_act, self.d_mixer_out.ptr, 0, mtp.ffn_norm, self.d_mtp_res.ptr, self.d_normed.ptr, T_act, D, cfg.norm_eps, self.stream);

        const m = mtp.moe;
        const router_in = if (cfg.mtp_shortcut_moe) self.d_shortcut.ptr else self.d_normed.ptr;
        try k.linear(router_in, m.gate, self.d_router_logits.ptr, T_act, m.num_experts, D, true, self.stream);
        try k.moeRoute(self.d_router_logits.ptr, m.router_biases, self.d_topk_ids.ptr, self.d_topk_weights.ptr, T_act, m.num_experts, cfg.moe_topk, cfg.moe_routed_scale, cfg.moe_bias_space == .logit, self.stream);
        if (self.route_saliency) |rs| {
            if (self.route_counts) |rc| {
                try self.stream.synchronize();
                var h_ids: [256 * 10]i32 = undefined;
                var h_wts: [256 * 10]f32 = undefined;
                const n_sl = T_act * cfg.moe_topk;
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
        try k.linear(router_in, m.down_proj, self.d_latent_in.ptr, T_act, cfg.moe_latent_dim, D, false, self.stream);
        const mtp_use_sp = (m.w2_col_codes != 0 and !self.w.experts_h2 and !self.w.experts_h3);
        const mtp_w2_c = if (mtp_use_sp) m.w2_col_codes else m.w2_codes;
        const mtp_sw2_c = if (mtp_use_sp) m.stride_w2_col_codes else m.stride_w2_codes;
        const mtp_w2_s = if (mtp_use_sp) m.w2_col_scales else m.w2_scales;
        const mtp_sw2_s = if (mtp_use_sp) m.stride_w2_col_scales else m.stride_w2_scales;
        try k.moeFillResidentPtrs(self.d_topk_ids.ptr, m.w1_codes, m.stride_w1_codes, m.w1_scales, m.stride_w1_scales, mtp_w2_c, mtp_sw2_c, mtp_w2_s, mtp_sw2_s, self.d_w1_ptrs.ptr, self.d_s1_ptrs.ptr, self.d_w2_ptrs.ptr, self.d_s2_ptrs.ptr, T_act * cfg.moe_topk, self.stream);
        if (self.w.experts_h2 or self.w.experts_h3) {
            try k.signedFwht256Bf16(self.d_latent_in.ptr, T_act, cfg.moe_latent_dim, self.stream);
            if (self.w.experts_h3) {
                try k.moeH3Fc1Act(self.d_latent_in.ptr, self.d_w1_ptrs.ptr, self.d_s1_ptrs.ptr, self.d_moe_mid.ptr, T_act * cfg.moe_topk, cfg.moe_topk, cfg.moe_expert_hidden_dim, cfg.moe_latent_dim, cfg.clamp_scale, self.stream);
                try k.signedFwht256Bf16(self.d_moe_mid.ptr, T_act * cfg.moe_topk, cfg.moe_expert_hidden_dim, self.stream);
                try k.moeH3Fc2Part(self.d_moe_mid.ptr, self.d_w2_ptrs.ptr, self.d_s2_ptrs.ptr, self.d_topk_weights.ptr, self.d_moe_part.ptr, T_act * cfg.moe_topk, cfg.moe_latent_dim, cfg.moe_expert_hidden_dim, self.stream);
            } else {
                try k.moeH2Fc1Act(self.d_latent_in.ptr, self.d_w1_ptrs.ptr, self.d_s1_ptrs.ptr, self.d_moe_mid.ptr, T_act * cfg.moe_topk, cfg.moe_topk, cfg.moe_expert_hidden_dim, cfg.moe_latent_dim, cfg.clamp_scale, self.stream);
                try k.signedFwht256Bf16(self.d_moe_mid.ptr, T_act * cfg.moe_topk, cfg.moe_expert_hidden_dim, self.stream);
                try k.moeH2Fc2Part(self.d_moe_mid.ptr, self.d_w2_ptrs.ptr, self.d_s2_ptrs.ptr, self.d_topk_weights.ptr, self.d_moe_part.ptr, T_act * cfg.moe_topk, cfg.moe_latent_dim, cfg.moe_expert_hidden_dim, self.stream);
            }
        } else {
            try k.moeMxfp4Fc1Act(self.d_latent_in.ptr, self.d_w1_ptrs.ptr, self.d_s1_ptrs.ptr, self.d_moe_mid.ptr, T_act * cfg.moe_topk, cfg.moe_topk, cfg.moe_expert_hidden_dim, cfg.moe_latent_dim, cfg.clamp_scale, self.stream);
            if (mtp_use_sp) {
                try k.moeMxfp4Fc2SparsePart(self.d_moe_mid.ptr, self.d_w2_ptrs.ptr, self.d_s2_ptrs.ptr, self.d_topk_weights.ptr, self.d_moe_part.ptr, T_act * cfg.moe_topk, cfg.moe_latent_dim, cfg.moe_expert_hidden_dim, self.stream);
            } else {
                try k.moeMxfp4Fc2Part(self.d_moe_mid.ptr, self.d_w2_ptrs.ptr, self.d_s2_ptrs.ptr, self.d_topk_weights.ptr, self.d_moe_part.ptr, T_act * cfg.moe_topk, cfg.moe_latent_dim, cfg.moe_expert_hidden_dim, self.stream);
            }
        }
        try k.moeReduceRms(self.d_moe_part.ptr, m.routed_norm, self.d_latent_norm.ptr, T_act, cfg.moe_topk, cfg.moe_latent_dim, cfg.norm_eps, self.stream);
        try k.linear(self.d_latent_norm.ptr, m.up_proj, self.d_routed_out.ptr, T_act, D, cfg.moe_latent_dim, false, self.stream);

        const shared_h = cfg.moe_expert_hidden_dim * cfg.moe_num_shared;
        try k.linear(self.d_normed.ptr, m.shared_w1, self.d_ffn_mid.ptr, T_act, shared_h, D, false, self.stream);
        try k.clampedRelu2(self.d_ffn_mid.ptr, self.d_ffn_mid.ptr, T_act * shared_h, cfg.clamp_scale, self.stream);
        try k.linear(self.d_ffn_mid.ptr, m.shared_w2, self.d_shared_out.ptr, T_act, D, shared_h, false, self.stream);

        try k.addRmsNorm(self.d_mtp_res.ptr, self.d_routed_out.ptr, self.d_shared_out.ptr, mtp.final_norm, 0, self.d_mtp_h_out.ptr, T_act, D, cfg.norm_eps, self.stream);

        const last_h = self.d_mtp_h_out.ptr + (T_act - 1) * D * 2;
        const d_vocab = if (mtp.draft_vocab_size > 0) mtp.draft_vocab_size else cfg.vocab_size;
        if (mtp.draft_lm_u2_q != 0) {
            try k.draftUint2G64RerankBf12(
                last_h, mtp.draft_lm_u2_q, mtp.draft_lm_u2_ms,
                self.w.lm_head, mtp.draft_vocab_ids_dev,
                self.d_logits.ptr, self.d_arg_idxs.ptr,
                self.d_argmax.ptr, self.d_arg_margin.ptr,
                d_vocab, D, self.stream,
            );
        } else {
            try k.mxfp4GemvF32(last_h, mtp.draft_lm_head, self.d_logits.ptr, d_vocab, D, self.stream);
            try k.argmaxTop2F32(self.d_logits.ptr, self.d_arg_vals.ptr, self.d_arg_vals2.ptr, self.d_arg_idxs.ptr, self.d_argmax.ptr, self.d_arg_margin.ptr, d_vocab, self.stream);
            if (mtp.draft_vocab_ids_dev != 0) {
                try k.mapVocabIdsN(self.d_argmax.ptr, mtp.draft_vocab_ids_dev, 2, self.stream);
            }
        }
    }

    pub fn rollbackGdpToSlot(self: *Engine, slot: usize) !void {
        const cfg = self.cfg;
        const k = self.k;
        const gdp_q_dim = cfg.gdp_n_qk_heads * cfg.gdp_qk_head_dim;
        const gdp_k_dim = gdp_q_dim * cfg.gdp_num_householder;
        const gdp_v_dim = cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_num_householder;
        const st_elems = cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim;

        try k.copySlotSnapF32(self.gdp_states_snap.ptr, self.gdp_states.ptr, slot, 8, 0, self.max_slots, st_elems, cfg.num_gdp_layers, self.stream);
        try k.copySlotSnapU16(self.gdp_conv_q_snap.ptr, self.gdp_conv_q.ptr, slot, 8, 0, self.max_slots, 3 * gdp_q_dim, cfg.num_gdp_layers, self.stream);
        try k.copySlotSnapU16(self.gdp_conv_k_snap.ptr, self.gdp_conv_k.ptr, slot, 8, 0, self.max_slots, 3 * gdp_k_dim, cfg.num_gdp_layers, self.stream);
        try k.copySlotSnapU16(self.gdp_conv_v_snap.ptr, self.gdp_conv_v.ptr, slot, 8, 0, self.max_slots, 3 * gdp_v_dim, cfg.num_gdp_layers, self.stream);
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

    pub fn runMtpStep(self: *Engine, tok_ids: []const u32, h_dev_src: abi.DevicePtr, mtp_pos: usize) !u32 {
        const T = tok_ids.len;
        const D = self.cfg.dim;
        const h_tok = self.h_tok_pin.slice(i32);
        const h_pos = self.h_pos_pin.slice(i32);
        const h_arg = self.h_arg_pin.slice(i32);

        for (tok_ids, 0..) |id, i| h_tok[i] = @intCast(id);
        h_pos[0] = @intCast(mtp_pos);
        h_pos[1] = @intCast(mtp_pos + T - 1);

        if (T >= 1 and T <= 8 and self.use_graphs) {
            if (self.mtp_graphs[T - 1] == null) {
                self.mtp_graphs[T - 1] = try self.captureGraph(.mtp_t, T);
            }
            try self.d_mtp_tok.uploadAsync(0, std.mem.sliceAsBytes(h_tok[0..T]), self.stream.handle);
            try self.d_mtp_pos.uploadAsync(0, std.mem.asBytes(&h_pos[0]), self.stream.handle);
            try self.d_mtp_pos_last.uploadAsync(0, std.mem.asBytes(&h_pos[1]), self.stream.handle);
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
        try self.d_mtp_pos_last.uploadAsync(0, std.mem.asBytes(&h_pos[1]), self.stream.handle);
        if (h_dev_src != self.d_mtp_h_in.ptr) {
            try self.d_mtp_h_in.copyFrom(0, h_dev_src, T * D * 2, self.stream.handle);
        }
        try self.enqueueMtp(T);
        try self.d_argmax.downloadAsync(0, std.mem.asBytes(&h_arg[0]), self.stream.handle);
        try self.stream.synchronize();
        return @intCast(h_arg[0]);
    }

    pub fn runVerifyK(self: *Engine, toks: []const u32, pos: usize, out_preds: []u32) !void {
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

        var ids_i32_pf = try self.gpa.alloc(i32, chunk_cap);
        defer self.gpa.free(ids_i32_pf);
        var first_tok: u32 = 0;
        var off: usize = 0;
        while (off < L) {
            const rem = L - off;
            const take: usize = if (rem < chunk_cap) rem else chunk_cap;
            const is_last = (off + take == L);
            if (is_last) {
                first_tok = try self.forwardStep(prompt_ids[off .. off + take], null);
            } else {
                for (0..take) |i| ids_i32_pf[i] = @intCast(prompt_ids[off + i]);
                const pos_i32: i32 = @intCast(self.seq_pos);
                try self.d_tok_ids.uploadAsync(0, std.mem.sliceAsBytes(ids_i32_pf[0..take]), self.stream.handle);
                try self.d_seq_pos.uploadAsync(0, std.mem.asBytes(&pos_i32), self.stream.handle);
                try self.enqueueForwardEx(take, false, false, null);
                self.seq_pos += take;
            }

            if (populate_mtp and self.w.mtp.loaded) {
                for (0..take - 1) |i| mtp_toks[i] = prompt_ids[off + i + 1];
                mtp_toks[take - 1] = if (!is_last) prompt_ids[off + take] else first_tok;

                try self.d_mtp_h_in.copyFrom(0, self.d_normed.ptr, take * D * 2, self.stream.handle);
                if (!is_last and self.route_saliency == null) {
                    for (0..take) |i| ids_i32_pf[i] = @intCast(mtp_toks[i]);
                    const mpos_i32: i32 = @intCast(off);
                    try self.d_mtp_tok.uploadAsync(0, std.mem.sliceAsBytes(ids_i32_pf[0..take]), self.stream.handle);
                    try self.d_mtp_pos.uploadAsync(0, std.mem.asBytes(&mpos_i32), self.stream.handle);
                    try self.enqueueMtpEx(take, true);
                } else {
                    self.prefill_d1 = try self.runMtpStep(mtp_toks[0..take], self.d_mtp_h_in.ptr, off);
                    self.prefill_last_h_idx = if (self.route_saliency == null) 0 else (take - 1);
                }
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
            last_mtp_h = if (self.route_saliency == null) self.d_mtp_h_out.ptr else (self.d_mtp_h_out.ptr + (L - 1) * D * 2);
        }
        for (1..K) |j| {
            const h_in = if (j == 1) last_mtp_h else self.d_mtp_h_out.ptr;
            drafts[j] = try self.runMtpStep(&[_]u32{drafts[j - 1]}, h_in, L + j - 1);
        }

        var hist: std.ArrayListUnmanaged(u32) = .empty;
        defer hist.deinit(self.gpa);
        try hist.ensureTotalCapacity(self.gpa, L + max_tokens + 8);
        try hist.appendSlice(self.gpa, prompt_ids);
        try hist.append(self.gpa, first_tok);

        var cur_K: usize = K;
        var last_tok = first_tok;

        while (count < max_tokens and last_tok != eos_id) {
            if (self.seq_pos >= self.max_seq) break;
            const V_cur: usize = @min(cur_K + 1, self.max_seq - self.seq_pos);
            const K_cur: usize = V_cur - 1;

            const verify_pos = self.seq_pos;
            var vin: [8]u32 = undefined;
            var preds: [8]u32 = undefined;
            vin[0] = last_tok;
            for (0..K_cur) |j| vin[j + 1] = drafts[j];
            try self.runVerifyK(vin[0..V_cur], verify_pos, preds[0..V_cur]);

            var k_match: usize = 0;
            while (k_match < K_cur and preds[k_match] == drafts[k_match]) : (k_match += 1) {}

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
                try hist.append(self.gpa, tok);
                count += 1;
                if (tok == eos_id) {
                    hit_eos = true;
                    break;
                }
                if (cb_fn) |f| f(cb_ctx.?, tok);
            }
            if (count >= max_tokens or hit_eos) break;

            if (k_match < K_cur) {
                try self.rollbackGdpToSlot(k_match);
            }
            self.seq_pos = verify_pos + n_accept;
            last_tok = accepted[k_match];

            try self.planAdaptiveDrafts(hist.items, L, accepted[0..n_accept], self.d_normed.ptr, verify_pos, K, &drafts, &cur_K);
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

    // ==================== Wave 3D: Zero-Sync Draft Chain + Suffix-Copy Proposer ====================

    pub const SuffixCopyMatch = struct { count: usize = 0, match_len: usize = 0, from_prompt: bool = false };

    pub fn findSuffixCopy(hist: []const u32, prompt_len: usize, out_copy: []u32) SuffixCopyMatch {
        const n = hist.len;
        if (n < 7 or out_copy.len == 0) return .{};
        // Search longest matching suffix length L in {6, 5, 4, 3} (skip noisy 2-grams!), preferring most recent match!
        const lens = [_]usize{ 6, 5, 4, 3 };
        for (lens) |L| {
            if (n <= L + 2) continue;
            const tail = hist[n - L .. n];
            var pos: usize = n - L - 1;
            while (true) {
                if (std.mem.eql(u32, hist[pos .. pos + L], tail)) {
                    const avail = (n - L) - pos;
                    if (avail >= 2) {
                        const take = @min(avail, out_copy.len);
                        @memcpy(out_copy[0..take], hist[pos + L .. pos + L + take]);
                        return .{ .count = take, .match_len = L, .from_prompt = (pos + L < prompt_len) };
                    }
                }
                if (pos == 0) break;
                pos -= 1;
            }
        }
        return .{};
    }

    /// Zero-sync GPU draft chain: executes Step 0 (n_accept rows) + Steps 1..K-1 (T=1) on GPU with ONLY 1 host sync!
    pub fn runMtpDraftChain(self: *Engine, accepted: []const u32, h_dev_src: abi.DevicePtr, start_pos: usize, K: usize, out_drafts: []u32) !void {
        const T0 = accepted.len;
        const D = self.cfg.dim;
        const h_tok = self.h_tok_pin.slice(i32);
        const h_pos = self.h_pos_pin.slice(i32);
        const h_arg = self.h_arg_pin.slice(i32);

        for (accepted, 0..) |id, i| h_tok[i] = @intCast(id);
        h_pos[0] = @intCast(start_pos);
        h_pos[1] = @intCast(start_pos + T0 - 1);

        if (self.use_graphs and T0 >= 1 and T0 <= 8 and self.route_saliency == null) {
            if (self.mtp_graphs[T0 - 1] == null) self.mtp_graphs[T0 - 1] = try self.captureGraph(.mtp_t, T0);
            if (K > 1 and self.mtp_graphs[0] == null) self.mtp_graphs[0] = try self.captureGraph(.mtp_t, 1);

            try self.d_mtp_tok.uploadAsync(0, std.mem.sliceAsBytes(h_tok[0..T0]), self.stream.handle);
            try self.d_mtp_pos.uploadAsync(0, std.mem.asBytes(&h_pos[0]), self.stream.handle);
            try self.d_mtp_pos_last.uploadAsync(0, std.mem.asBytes(&h_pos[1]), self.stream.handle);
            if (h_dev_src != self.d_mtp_h_in.ptr) {
                try self.d_mtp_h_in.copyFrom(0, h_dev_src, T0 * D * 2, self.stream.handle);
            }
            // Step 0
            try self.mtp_graphs[T0 - 1].?.launchOn(self.stream);
            try self.k.mtpChainAdvance(
                self.d_argmax.ptr, self.d_arg_margin.ptr, self.d_mtp_tok.ptr, self.d_mtp_pos.ptr, self.d_mtp_pos_last.ptr,
                self.d_draft_out.ptr, self.d_draft_margin_out.ptr, self.d_mtp_h_out.ptr, self.d_mtp_h_in.ptr,
                0, D, T0, self.stream,
            );
            // Steps 1..K-1 — ZERO CPU SYNC BETWEEN DRAFTS!
            for (1..K) |j| {
                try self.mtp_graphs[0].?.launchOn(self.stream);
                try self.k.mtpChainAdvance(
                    self.d_argmax.ptr, self.d_arg_margin.ptr, self.d_mtp_tok.ptr, self.d_mtp_pos.ptr, self.d_mtp_pos_last.ptr,
                    self.d_draft_out.ptr, self.d_draft_margin_out.ptr, self.d_mtp_h_out.ptr, self.d_mtp_h_in.ptr,
                    j, D, 1, self.stream,
                );
            }
            try self.d_draft_out.downloadAsync(0, std.mem.sliceAsBytes(h_arg[0..K]), self.stream.handle);
            try self.stream.synchronize();
            for (0..K) |j| out_drafts[j] = @intCast(h_arg[j]);
            return;
        }
        // Fallback path
        out_drafts[0] = try self.runMtpStep(accepted, h_dev_src, start_pos);
        const last_h = if (self.route_saliency == null) self.d_mtp_h_out.ptr else (self.d_mtp_h_out.ptr + (T0 - 1) * D * 2);
        for (1..K) |j| {
            const h_in = if (j == 1) last_h else self.d_mtp_h_out.ptr;
            out_drafts[j] = try self.runMtpStep(&[_]u32{out_drafts[j - 1]}, h_in, start_pos + T0 + j - 1);
        }
    }

    // ==================== Wave 3E: Multi-Slot Shared-Round Continuous Batching ====================

    pub fn runMtpStepMargin(self: *Engine, tok_ids: []const u32, h_dev_src: abi.DevicePtr, mtp_pos: usize, out_margin: *f32) !u32 {
        const tok = try self.runMtpStep(tok_ids, h_dev_src, mtp_pos);
        const h_m = self.h_margin_pin.slice(f32);
        try self.d_arg_margin.downloadAsync(0, std.mem.asBytes(&h_m[0]), self.stream.handle);
        try self.stream.synchronize();
        out_margin.* = h_m[0];
        return tok;
    }

    pub fn runMtpStepTop2Margin(self: *Engine, tok_ids: []const u32, h_dev_src: abi.DevicePtr, mtp_pos: usize, out_top2: *u32, out_margin: *f32) !u32 {
        const tok = try self.runMtpStep(tok_ids, h_dev_src, mtp_pos);
        const h_arg = self.h_arg_pin.slice(i32);
        const h_m = self.h_margin_pin.slice(f32);
        try self.d_argmax.downloadAsync(0, std.mem.sliceAsBytes(h_arg[0..2]), self.stream.handle);
        try self.d_arg_margin.downloadAsync(0, std.mem.asBytes(&h_m[0]), self.stream.handle);
        try self.stream.synchronize();
        out_top2.* = @intCast(h_arg[1]);
        out_margin.* = h_m[0];
        return tok;
    }

    pub fn runMtpDraftChainMargins(self: *Engine, accepted: []const u32, h_dev_src: abi.DevicePtr, start_pos: usize, K: usize, out_drafts: []u32, out_margins: []f32) !void {
        try self.runMtpDraftChain(accepted, h_dev_src, start_pos, K, out_drafts);
        const h_m = self.h_margin_pin.slice(f32);
        try self.d_draft_margin_out.downloadAsync(0, std.mem.sliceAsBytes(h_m[0..K]), self.stream.handle);
        try self.stream.synchronize();
        for (0..K) |j| out_margins[j] = h_m[j];
    }

    fn parseEnvF32(name: [*:0]const u8, default_val: f32) f32 {
        const ptr = std.c.getenv(name) orelse return default_val;
        const sl = std.mem.span(ptr);
        return std.fmt.parseFloat(f32, sl) catch default_val;
    }

    fn parseEnvUsize(name: [*:0]const u8, default_val: usize) usize {
        const ptr = std.c.getenv(name) orelse return default_val;
        const sl = std.mem.span(ptr);
        return std.fmt.parseInt(usize, sl, 10) catch default_val;
    }

    /// Confidence-Gated Dynamic K (K_base=2 zero-extra-sync!) + Prompt/Reply Suffix-Copy (100% lossless bit-exact!)
    pub fn planAdaptiveDrafts(
        self: *Engine,
        hist: []const u32,
        prompt_len: usize,
        accepted: []const u32,
        h_dev_src: abi.DevicePtr,
        verify_pos: usize,
        K_cfg: usize,
        out_drafts: *[7]u32,
        out_cur_K: *usize,
    ) !void {
        const n_accept = accepted.len;
        const dyn_on = (parseEnvUsize("TF_DYNAMIC_K", 0) != 0) and (K_cfg >= 2) and (self.route_saliency == null);

        var copy_buf: [7]u32 = undefined;
        const copy_m = if (self.route_saliency == null) findSuffixCopy(hist, prompt_len, &copy_buf) else SuffixCopyMatch{};
        const n_copy = copy_m.count;

        if (!dyn_on) {
            if (std.c.getenv("TF_TREE_PROBE") != null) {
                var p_t2: u32 = 0;
                var p_m0: f32 = 0.0;
                const d0_p = try self.runMtpStepTop2Margin(accepted, h_dev_src, verify_pos, &p_t2, &p_m0);
                self.probe_has_top2 = true;
                self.probe_top2 = p_t2;
                self.probe_m0 = p_m0;
                out_drafts[0] = d0_p;
                if (K_cfg > 1) {
                    try self.runMtpDraftChain(&[_]u32{d0_p}, self.d_mtp_h_out.ptr, verify_pos + n_accept, K_cfg - 1, out_drafts[1..K_cfg]);
                }
                out_cur_K.* = K_cfg;
                return;
            }
            // Zero-extra-sync MTP + N-Gram Consensus (100% bit-exact lossless!):
            // Always run ONE single GPU draft chain (never 2 syncs on false positives!).
            // Trigger verbatim copy up to K=7 when:
            //   (a) >=4-token exact suffix match AND MTP d0 agrees (high-precision RAG/code/needle quote!), OR
            //   (b)  3-token exact suffix match AND MTP d0+d1 both agree (consensus filter against prose false positives!).
            try self.runMtpDraftChain(accepted, h_dev_src, verify_pos, K_cfg, out_drafts[0..K_cfg]);
            if (n_copy > K_cfg and out_drafts[0] == copy_buf[0]) {
                var all_agree = true;
                for (0..K_cfg) |j| {
                    if (out_drafts[j] != copy_buf[j]) {
                        all_agree = false;
                        break;
                    }
                }
                if ((copy_m.from_prompt and copy_m.match_len >= 4) or (copy_m.match_len >= 3 and all_agree)) {
                    const take_k = @min(n_copy, 7);
                    @memcpy(out_drafts[0..take_k], copy_buf[0..take_k]);
                    out_cur_K.* = take_k;
                    return;
                }
            }
            out_cur_K.* = K_cfg;
            return;
        }

        const t_drop2 = parseEnvF32("TF_MTP_T2", 0.35);
        const t_ext   = parseEnvF32("TF_MTP_TEX", 2.00);
        const t_ext2  = parseEnvF32("TF_MTP_TEX2", 1.80);
        const t_ext3  = parseEnvF32("TF_MTP_TEX3", 1.80);
        const max_k   = @min(@max(parseEnvUsize("TF_MTP_MAXK", 4), K_cfg), 6);

        // K_base = min(K_cfg, 3): ONE single zero-sync GPU draft chain (0 extra syncs vs fixed K=3!)
        const k_base: usize = @min(K_cfg, 3);
        var m_base: [3]f32 = .{ 0, 0, 0 };
        try self.runMtpDraftChainMargins(accepted, h_dev_src, verify_pos, k_base, out_drafts[0..k_base], m_base[0..k_base]);
        if (n_copy >= 2 and out_drafts[0] == copy_buf[0]) {
            const take_k = @min(n_copy, 7);
            @memcpy(out_drafts[0..take_k], copy_buf[0..take_k]);
            out_cur_K.* = take_k;
            return;
        }
        if (k_base >= 3 and m_base[0] < t_drop2) {
            out_cur_K.* = 2;
            return;
        }
        if (max_k <= k_base or m_base[0] < t_ext or m_base[1] < t_ext2 or (k_base >= 3 and m_base[2] < t_ext3)) {
            out_cur_K.* = k_base;
            return;
        }

        // High-confidence streak (all 3 exact BF12 margins strong!): extend zero-sync to K=4..max_k!
        const extra_k = max_k - k_base;
        var m_ex: [4]f32 = .{ 0, 0, 0, 0 };
        try self.runMtpDraftChainMargins(&[_]u32{out_drafts[k_base - 1]}, self.d_mtp_h_out.ptr, verify_pos + n_accept + (k_base - 1), extra_k, out_drafts[k_base..max_k], m_ex[0..extra_k]);
        var chosen_k: usize = k_base + 1;
        if (extra_k >= 2 and m_ex[0] >= t_ext3) {
            chosen_k = k_base + 2;
            if (extra_k >= 3 and m_ex[1] >= t_ext3) chosen_k = k_base + 3;
        }
        out_cur_K.* = chosen_k;
    }

    pub fn resetSlot(self: *Engine, slot: usize) !void {
        const cfg = self.cfg;
        const gdp_q_dim = cfg.gdp_n_qk_heads * cfg.gdp_qk_head_dim;
        const gdp_k_dim = gdp_q_dim * cfg.gdp_num_householder;
        const gdp_v_out = cfg.gdp_n_v_heads * cfg.gdp_v_head_dim;
        const gdp_v_dim = gdp_v_out * cfg.gdp_num_householder;
        const st_stride = cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim * @sizeOf(f32);
        const cq_stride = 3 * gdp_q_dim * 2;
        const ck_stride = 3 * gdp_k_dim * 2;
        const cv_stride = 3 * gdp_v_dim * 2;
        for (0..cfg.num_gdp_layers) |gi| {
            try self.driver.check(self.driver.api.cuMemsetD8Async(self.gdp_states.ptr + (gi * self.max_slots + slot) * st_stride, 0, st_stride, self.stream.handle), "zero_slot_st");
            try self.driver.check(self.driver.api.cuMemsetD8Async(self.gdp_conv_q.ptr + (gi * self.max_slots + slot) * cq_stride, 0, cq_stride, self.stream.handle), "zero_slot_cq");
            try self.driver.check(self.driver.api.cuMemsetD8Async(self.gdp_conv_k.ptr + (gi * self.max_slots + slot) * ck_stride, 0, ck_stride, self.stream.handle), "zero_slot_ck");
            try self.driver.check(self.driver.api.cuMemsetD8Async(self.gdp_conv_v.ptr + (gi * self.max_slots + slot) * cv_stride, 0, cv_stride, self.stream.handle), "zero_slot_cv");
        }
        try self.stream.synchronize();
    }

    pub fn rollbackSlotFromSnap(self: *Engine, slot: usize) !void {
        const cfg = self.cfg;
        const k = self.k;
        const gdp_q_dim = cfg.gdp_n_qk_heads * cfg.gdp_qk_head_dim;
        const gdp_k_dim = gdp_q_dim * cfg.gdp_num_householder;
        const gdp_v_dim = cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_num_householder;
        const st_elems = cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim;
        try k.copySlotSnapF32(self.gdp_states_snap.ptr, self.gdp_states.ptr, slot, 8, slot, self.max_slots, st_elems, cfg.num_gdp_layers, self.stream);
        try k.copySlotSnapU16(self.gdp_conv_q_snap.ptr, self.gdp_conv_q.ptr, slot, 8, slot, self.max_slots, 3 * gdp_q_dim, cfg.num_gdp_layers, self.stream);
        try k.copySlotSnapU16(self.gdp_conv_k_snap.ptr, self.gdp_conv_k.ptr, slot, 8, slot, self.max_slots, 3 * gdp_k_dim, cfg.num_gdp_layers, self.stream);
        try k.copySlotSnapU16(self.gdp_conv_v_snap.ptr, self.gdp_conv_v.ptr, slot, 8, slot, self.max_slots, 3 * gdp_v_dim, cfg.num_gdp_layers, self.stream);
    }

    pub fn savePrefixSnapshot(
        self: *Engine,
        slot: usize,
        tokens: []const u32,
        has_mtp: bool,
        mtp_next_tok: u32,
        is_full_prompt: bool,
        first_tok: u32,
        d1: u32,
        save_mtp_h: bool,
    ) !void {
        if (std.c.getenv("TF_NO_PREFIX_CACHE") != null) return;
        const P = tokens.len;
        if (P < 64 or P > self.max_seq) return;

        // Avoid duplicate entry for the exact same token sequence (upgrade in-place if needed)
        var target_idx: usize = 0;
        var found_free = false;
        var oldest_tick: u64 = std.math.maxInt(u64);
        for (&self.prefix_cache, 0..) |*pe, idx| {
            if (pe.used and pe.len == P and std.mem.eql(u32, pe.tokens, tokens)) {
                // Keep existing entry if it's already as complete or more complete
                if ((pe.is_full_prompt or !is_full_prompt) and (pe.has_mtp or !has_mtp)) {
                    self.prefix_lru_clock += 1;
                    pe.lru_tick = self.prefix_lru_clock;
                    return;
                }
                target_idx = idx;
                break;
            }
            if (!pe.used and !found_free) {
                target_idx = idx;
                found_free = true;
            } else if (pe.used and !found_free and pe.lru_tick < oldest_tick) {
                oldest_tick = pe.lru_tick;
                target_idx = idx;
            }
        }

        const cfg = self.cfg;
        const gdp_q_dim = cfg.gdp_n_qk_heads * cfg.gdp_qk_head_dim;
        const gdp_k_dim = gdp_q_dim * cfg.gdp_num_householder;
        const gdp_v_dim = cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_num_householder;
        const st_stride = cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim * @sizeOf(f32);
        const cq_stride = 3 * gdp_q_dim * 2;
        const ck_stride = 3 * gdp_k_dim * 2;
        const cv_stride = 3 * gdp_v_dim * 2;
        const slot_kv_bytes = self.max_seq * 528;
        const kv_copy_bytes = P * 528;
        const D = cfg.dim;

        var pe = &self.prefix_cache[target_idx];
        pe.clear(self.gpa);

        pe.tokens = try self.gpa.dupe(u32, tokens);
        errdefer pe.clear(self.gpa);
        pe.len = P;
        pe.gdp_states = try cuda.DeviceBuffer.alloc(self.driver, cfg.num_gdp_layers * st_stride);
        pe.gdp_conv_q = try cuda.DeviceBuffer.alloc(self.driver, cfg.num_gdp_layers * cq_stride);
        pe.gdp_conv_k = try cuda.DeviceBuffer.alloc(self.driver, cfg.num_gdp_layers * ck_stride);
        pe.gdp_conv_v = try cuda.DeviceBuffer.alloc(self.driver, cfg.num_gdp_layers * cv_stride);
        pe.dsa_kv = try cuda.DeviceBuffer.alloc(self.driver, cfg.num_dsa_layers * kv_copy_bytes);
        if (has_mtp) {
            pe.mtp_kv = try cuda.DeviceBuffer.alloc(self.driver, kv_copy_bytes);
            if (save_mtp_h) {
                pe.mtp_h_last = try cuda.DeviceBuffer.alloc(self.driver, D * 2);
            }
        }

        for (0..cfg.num_gdp_layers) |gi| {
            try self.driver.check(self.driver.api.cuMemcpyDtoDAsync_v2(
                pe.gdp_states.?.ptr + gi * st_stride,
                self.gdp_states.ptr + (gi * self.max_slots + slot) * st_stride,
                st_stride, self.stream.handle,
            ), "pfx_save_st");
            try self.driver.check(self.driver.api.cuMemcpyDtoDAsync_v2(
                pe.gdp_conv_q.?.ptr + gi * cq_stride,
                self.gdp_conv_q.ptr + (gi * self.max_slots + slot) * cq_stride,
                cq_stride, self.stream.handle,
            ), "pfx_save_cq");
            try self.driver.check(self.driver.api.cuMemcpyDtoDAsync_v2(
                pe.gdp_conv_k.?.ptr + gi * ck_stride,
                self.gdp_conv_k.ptr + (gi * self.max_slots + slot) * ck_stride,
                ck_stride, self.stream.handle,
            ), "pfx_save_ck");
            try self.driver.check(self.driver.api.cuMemcpyDtoDAsync_v2(
                pe.gdp_conv_v.?.ptr + gi * cv_stride,
                self.gdp_conv_v.ptr + (gi * self.max_slots + slot) * cv_stride,
                cv_stride, self.stream.handle,
            ), "pfx_save_cv");
        }
        for (0..cfg.num_dsa_layers) |di| {
            try self.driver.check(self.driver.api.cuMemcpyDtoDAsync_v2(
                pe.dsa_kv.?.ptr + di * kv_copy_bytes,
                self.dsa_kv.ptr + (di * self.max_slots + slot) * slot_kv_bytes,
                kv_copy_bytes, self.stream.handle,
            ), "pfx_save_dsa");
        }
        if (has_mtp) {
            try self.driver.check(self.driver.api.cuMemcpyDtoDAsync_v2(
                pe.mtp_kv.?.ptr,
                self.mtp_kv.ptr + slot * slot_kv_bytes,
                kv_copy_bytes, self.stream.handle,
            ), "pfx_save_mtp");
            if (save_mtp_h) {
                try self.driver.check(self.driver.api.cuMemcpyDtoDAsync_v2(
                    pe.mtp_h_last.?.ptr,
                    self.d_mtp_h_out.ptr,
                    D * 2, self.stream.handle,
                ), "pfx_save_mtph");
            }
        }
        self.prefix_lru_clock += 1;
        pe.lru_tick = self.prefix_lru_clock;
        pe.has_mtp = has_mtp;
        pe.mtp_next_tok = mtp_next_tok;
        pe.is_full_prompt = is_full_prompt;
        pe.first_tok = first_tok;
        pe.d1 = d1;
        pe.used = true;
    }

    pub fn saveMultiTurnPrefix(self: *Engine, slot: usize, full_hist: []const u32, verify_pos: usize, accepted_slice: []const u32) !void {
        if (std.c.getenv("TF_NO_PREFIX_CACHE") != null) return;
        const n_acc = accepted_slice.len;
        const end_len = verify_pos + n_acc;
        if (n_acc == 0 or end_len < 64 or end_len > full_hist.len or end_len > self.max_seq) return;
        const D = self.cfg.dim;
        const has_mtp = self.w.mtp.loaded;
        if (has_mtp) {
            var ids_i32: [8]i32 = undefined;
            for (0..n_acc) |i| ids_i32[i] = @intCast(accepted_slice[i]);
            try self.d_mtp_h_in.copyFrom(0, self.d_normed.ptr, n_acc * D * 2, self.stream.handle);
            const mpos_i32: i32 = @intCast(verify_pos);
            const mpos_last_i32: i32 = @intCast(verify_pos + n_acc - 1);
            try self.d_mtp_tok.uploadAsync(0, std.mem.sliceAsBytes(ids_i32[0..n_acc]), self.stream.handle);
            try self.d_mtp_pos.uploadAsync(0, std.mem.asBytes(&mpos_i32), self.stream.handle);
            try self.d_mtp_pos_last.uploadAsync(0, std.mem.asBytes(&mpos_last_i32), self.stream.handle);
            try self.enqueueMtpSlot(slot, n_acc, true);
        }
        try self.savePrefixSnapshot(slot, full_hist[0..end_len], has_mtp, accepted_slice[n_acc - 1], false, 0, 0, false);
    }

    fn restorePrefixSnapshot(self: *Engine, slot: usize, pe: *PrefixEntry, need_mtp: bool) !void {
        const cfg = self.cfg;
        const gdp_q_dim = cfg.gdp_n_qk_heads * cfg.gdp_qk_head_dim;
        const gdp_k_dim = gdp_q_dim * cfg.gdp_num_householder;
        const gdp_v_dim = cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_num_householder;
        const st_stride = cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim * @sizeOf(f32);
        const cq_stride = 3 * gdp_q_dim * 2;
        const ck_stride = 3 * gdp_k_dim * 2;
        const cv_stride = 3 * gdp_v_dim * 2;
        const slot_kv_bytes = self.max_seq * 528;
        const kv_copy_bytes = pe.len * 528;
        const D = cfg.dim;

        for (0..cfg.num_gdp_layers) |gi| {
            try self.driver.check(self.driver.api.cuMemcpyDtoDAsync_v2(
                self.gdp_states.ptr + (gi * self.max_slots + slot) * st_stride,
                pe.gdp_states.?.ptr + gi * st_stride,
                st_stride, self.stream.handle,
            ), "pfx_rest_st");
            try self.driver.check(self.driver.api.cuMemcpyDtoDAsync_v2(
                self.gdp_conv_q.ptr + (gi * self.max_slots + slot) * cq_stride,
                pe.gdp_conv_q.?.ptr + gi * cq_stride,
                cq_stride, self.stream.handle,
            ), "pfx_rest_cq");
            try self.driver.check(self.driver.api.cuMemcpyDtoDAsync_v2(
                self.gdp_conv_k.ptr + (gi * self.max_slots + slot) * ck_stride,
                pe.gdp_conv_k.?.ptr + gi * ck_stride,
                ck_stride, self.stream.handle,
            ), "pfx_rest_ck");
            try self.driver.check(self.driver.api.cuMemcpyDtoDAsync_v2(
                self.gdp_conv_v.ptr + (gi * self.max_slots + slot) * cv_stride,
                pe.gdp_conv_v.?.ptr + gi * cv_stride,
                cv_stride, self.stream.handle,
            ), "pfx_rest_cv");
        }
        for (0..cfg.num_dsa_layers) |di| {
            try self.driver.check(self.driver.api.cuMemcpyDtoDAsync_v2(
                self.dsa_kv.ptr + (di * self.max_slots + slot) * slot_kv_bytes,
                pe.dsa_kv.?.ptr + di * kv_copy_bytes,
                kv_copy_bytes, self.stream.handle,
            ), "pfx_rest_dsa");
        }
        if (need_mtp and pe.has_mtp) {
            try self.driver.check(self.driver.api.cuMemcpyDtoDAsync_v2(
                self.mtp_kv.ptr + slot * slot_kv_bytes,
                pe.mtp_kv.?.ptr,
                kv_copy_bytes, self.stream.handle,
            ), "pfx_rest_mtp");
            if (pe.is_full_prompt and pe.mtp_h_last != null) {
                try self.driver.check(self.driver.api.cuMemcpyDtoDAsync_v2(
                    self.d_mtp_h_out.ptr,
                    pe.mtp_h_last.?.ptr,
                    D * 2, self.stream.handle,
                ), "pfx_rest_mtph");
            }
        }
        self.prefix_lru_clock += 1;
        pe.lru_tick = self.prefix_lru_clock;
    }

    pub fn prefillPromptSlot(self: *Engine, slot: usize, prompt_ids: []const u32, populate_mtp: bool, out_d1: *u32) !u32 {
        const L = prompt_ids.len;
        if (L == 0 or L >= self.max_seq) return error.ContextOverflow;
        const D = self.cfg.dim;
        const chunk_cap: usize = if (self.ssd_cache != null) 4 else self.max_batch;
        const need_mtp = populate_mtp and self.w.mtp.loaded;

        // 1. Check Bit-Exact GPU Prefix Cache (longest matching prefix <= L)
        var restored_len: usize = 0;
        if (std.c.getenv("TF_NO_PREFIX_CACHE") == null and L >= 64) {
            var best_idx: ?usize = null;
            var best_len: usize = 0;
            for (&self.prefix_cache, 0..) |*pe, idx| {
                if (!pe.used) continue;
                if (need_mtp and !pe.has_mtp) continue;
                if (pe.len > L) continue;
                if (pe.len == L) {
                    if (!pe.is_full_prompt) continue;
                    if (need_mtp and pe.mtp_h_last == null) continue;
                } else {
                    // Partial prefix restore ONLY at exact chunk_cap boundaries -> 0-ULP identical cublasLt GEMM tiles!
                    if ((pe.len % chunk_cap) != 0) continue;
                }
                if (pe.len > best_len and std.mem.eql(u32, pe.tokens, prompt_ids[0..pe.len])) {
                    best_len = pe.len;
                    best_idx = idx;
                }
            }
            if (best_idx) |bidx| {
                const pe = &self.prefix_cache[bidx];
                try self.restorePrefixSnapshot(slot, pe, need_mtp);
                self.prefix_hits += 1;
                self.prefix_saved_tokens += pe.len;
                if (pe.len == L and pe.is_full_prompt) {
                    try self.stream.synchronize();
                    out_d1.* = pe.d1;
                    return pe.first_tok;
                }
                restored_len = pe.len;
            }
        }

        var ids_i32 = try self.gpa.alloc(i32, chunk_cap);
        defer self.gpa.free(ids_i32);
        var mtp_toks = try self.gpa.alloc(u32, chunk_cap);
        defer self.gpa.free(mtp_toks);

        // Save one chunk-aligned checkpoint near the end of long prompts for shared system/doc prefix hits!
        const last_aligned: usize = if (L > chunk_cap) ((L - 1) / chunk_cap) * chunk_cap else 0;
        var first_tok: u32 = 0;
        var off: usize = restored_len;
        while (off < L) {
            const rem = L - off;
            // Align first suffix chunk to chunk_cap boundary if we're crossing last_aligned
            var take: usize = if (rem < chunk_cap) rem else chunk_cap;
            if (last_aligned > off and off + take > last_aligned) {
                take = last_aligned - off;
            }
            const is_last = (off + take == L);
            for (0..take) |i| ids_i32[i] = @intCast(prompt_ids[off + i]);
            const pos_i32: i32 = @intCast(off);
            try self.d_tok_ids.uploadAsync(0, std.mem.sliceAsBytes(ids_i32[0..take]), self.stream.handle);
            try self.d_seq_pos.uploadAsync(0, std.mem.asBytes(&pos_i32), self.stream.handle);
            try self.enqueueForwardSlot(slot, take, false, is_last, null);
            if (is_last) {
                try self.stream.synchronize();
                var next_id: i32 = 0;
                try self.d_argmax.download(0, std.mem.asBytes(&next_id));
                first_tok = @intCast(next_id);
            }
            if (need_mtp) {
                for (0..take - 1) |i| mtp_toks[i] = prompt_ids[off + i + 1];
                mtp_toks[take - 1] = if (!is_last) prompt_ids[off + take] else first_tok;
                try self.d_mtp_h_in.copyFrom(0, self.d_normed.ptr, take * D * 2, self.stream.handle);
                for (0..take) |i| ids_i32[i] = @intCast(mtp_toks[i]);
                const mpos_i32: i32 = @intCast(off);
                const mpos_last_i32: i32 = @intCast(off + take - 1);
                try self.d_mtp_tok.uploadAsync(0, std.mem.sliceAsBytes(ids_i32[0..take]), self.stream.handle);
                try self.d_mtp_pos.uploadAsync(0, std.mem.asBytes(&mpos_i32), self.stream.handle);
                try self.d_mtp_pos_last.uploadAsync(0, std.mem.asBytes(&mpos_last_i32), self.stream.handle);
                try self.enqueueMtpSlot(slot, take, !is_last);
                if (is_last) {
                    try self.stream.synchronize();
                    var d1_i32: i32 = 0;
                    try self.d_argmax.download(0, std.mem.asBytes(&d1_i32));
                    out_d1.* = @intCast(d1_i32);
                }
            }
            off += take;
            // Save chunk-aligned checkpoint for shared document / system prompt prefixes!
            if (!is_last and last_aligned >= chunk_cap and off == last_aligned and off > restored_len) {
                self.savePrefixSnapshot(slot, prompt_ids[0..off], need_mtp, prompt_ids[off], false, 0, 0, false) catch {};
            }
        }
        // Save full-prompt checkpoint (and multi-turn base) when L >= 64
        if (L >= 64 and L > restored_len) {
            self.savePrefixSnapshot(slot, prompt_ids[0..L], need_mtp, first_tok, true, first_tok, out_d1.*, need_mtp) catch {};
        }
        return first_tok;
    }

    fn captureBatchGraph(self: *Engine, B: usize, TPS: usize) !cuda.graph.Exec {
        try cuda.graph.beginCapture(self.stream, .thread_local);
        errdefer {
            if (cuda.graph.endCapture(self.stream)) |gv| {
                var g = gv;
                g.deinit();
            } else |_| {}
        }
        try self.enqueueForwardCore(0, B, TPS, B * TPS, true, true, null);
        var g = try cuda.graph.endCapture(self.stream);
        defer g.deinit();
        const exec = try g.instantiate();
        try exec.upload(self.stream);
        try self.stream.synchronize();
        return exec;
    }

    /// Shared-Round Direct Batched Step: B independent sequences (1 token/seq) in ONE shared forward pass!
    pub fn stepBatchDirect(self: *Engine, slots: []const usize, toks: []const u32, seq_pos: []const usize, out_next: []u32) !void {
        const B = slots.len;
        const h_tok = self.h_tok_pin.slice(i32);
        const h_pos = self.h_pos_pin.slice(i32);
        const h_arg = self.h_arg_pin.slice(i32);
        for (0..B) |b| {
            h_tok[b] = @intCast(toks[b]);
            h_pos[b] = @intCast(slots[b]);
            h_pos[16 + b] = @intCast(seq_pos[b]);
        }
        try self.d_tok_ids.uploadAsync(0, std.mem.sliceAsBytes(h_tok[0..B]), self.stream.handle);
        try self.d_batch_slots.uploadAsync(0, std.mem.sliceAsBytes(h_pos[0..B]), self.stream.handle);
        try self.d_batch_row_slots.uploadAsync(0, std.mem.sliceAsBytes(h_pos[0..B]), self.stream.handle);
        try self.d_batch_row_pos.uploadAsync(0, std.mem.sliceAsBytes(h_pos[16 .. 16 + B]), self.stream.handle);

        if (self.use_graphs and B >= 1 and B <= 8 and self.ssd_cache == null) {
            if (self.batch_direct_graphs[B - 1] == null) {
                self.batch_direct_graphs[B - 1] = try self.captureBatchGraph(B, 1);
            }
            try self.batch_direct_graphs[B - 1].?.launchOn(self.stream);
        } else {
            try self.enqueueForwardCore(0, B, 1, B, true, true, null);
        }
        try self.d_argmax.downloadAsync(0, std.mem.sliceAsBytes(h_arg[0..B]), self.stream.handle);
        try self.stream.synchronize();
        for (0..B) |b| out_next[b] = @intCast(h_arg[b]);
    }

    /// Shared-Round Batched K=1 Speculative Verify: B <= 4 streams x 2 tokens (T = 2*B <= 8) in ONE shared M=2*B pass!
    pub fn stepBatchMtp1(self: *Engine, slots: []const usize, last_toks: []const u32, draft1: []const u32, seq_pos: []const usize, out_preds: []u32) !void {
        const B = slots.len;
        const T = B * 2;
        const h_tok = self.h_tok_pin.slice(i32);
        const h_pos = self.h_pos_pin.slice(i32);
        const h_arg = self.h_arg_pin.slice(i32);
        for (0..B) |b| {
            h_tok[2 * b + 0] = @intCast(last_toks[b]);
            h_tok[2 * b + 1] = @intCast(draft1[b]);
            h_pos[b] = @intCast(slots[b]);
            h_pos[16 + 2 * b + 0] = @intCast(slots[b]);
            h_pos[16 + 2 * b + 1] = @intCast(slots[b]);
            h_pos[32 + 2 * b + 0] = @intCast(seq_pos[b]);
            h_pos[32 + 2 * b + 1] = @intCast(seq_pos[b] + 1);
        }
        try self.d_tok_ids.uploadAsync(0, std.mem.sliceAsBytes(h_tok[0..T]), self.stream.handle);
        try self.d_batch_slots.uploadAsync(0, std.mem.sliceAsBytes(h_pos[0..B]), self.stream.handle);
        try self.d_batch_row_slots.uploadAsync(0, std.mem.sliceAsBytes(h_pos[16 .. 16 + T]), self.stream.handle);
        try self.d_batch_row_pos.uploadAsync(0, std.mem.sliceAsBytes(h_pos[32 .. 32 + T]), self.stream.handle);

        if (self.use_graphs and B >= 1 and B <= 8 and self.ssd_cache == null) {
            if (self.batch_mtp1_graphs[B - 1] == null) {
                self.batch_mtp1_graphs[B - 1] = try self.captureBatchGraph(B, 2);
            }
            try self.batch_mtp1_graphs[B - 1].?.launchOn(self.stream);
        } else {
            try self.enqueueForwardCore(0, B, 2, T, true, true, null);
        }
        try self.d_argmax.downloadAsync(0, std.mem.sliceAsBytes(h_arg[0..T]), self.stream.handle);
        try self.stream.synchronize();
        for (0..T) |i| out_preds[i] = @intCast(h_arg[i]);
    }

    fn enqueueBatchMtpDraftCore(self: *Engine, B: usize, T_kv: usize) !void {
        const cfg = self.cfg;
        const k = self.k;
        const mtp = self.w.mtp;
        const D = cfg.dim;
        const dsa_q_dim = cfg.n_heads * cfg.head_dim;
        const dsa_kv_dim = cfg.n_kv_heads * cfg.head_dim;

        // 0. Gather T_kv target hidden rows from d_normed -> d_mtp_h_in inside graph!
        try k.gatherRowsBf16(self.d_normed.ptr, self.d_mtp_h_in.ptr, self.d_batch_slots.ptr, T_kv, D, self.stream);

        // 1. KV write for all T_kv rows (causal pos for row b is prev_pos+1, extra row is prev_pos -> both written before attn!)
        try k.mtpEmbedConcatNorm(self.d_mtp_tok.ptr, self.w.tok_embeddings, self.d_mtp_h_in.ptr, mtp.norm_e, mtp.norm_h, self.d_mtp_concat.ptr, T_kv, D, cfg.norm_eps, self.stream);
        try k.linear(self.d_mtp_concat.ptr, mtp.linear, self.d_mtp_x.ptr, T_kv, D, 2 * D, false, self.stream);
        try k.rmsNorm(self.d_mtp_x.ptr, mtp.attn_norm, self.d_normed.ptr, T_kv, D, cfg.norm_eps, self.stream);
        try k.linear(self.d_normed.ptr, mtp.dsa.wk, self.d_k.ptr, T_kv, dsa_kv_dim, D, false, self.stream);
        try k.linear(self.d_normed.ptr, mtp.dsa.wv, self.d_v.ptr, T_kv, dsa_kv_dim, D, false, self.stream);
        try k.dsaKvWriteFp8Batched(self.d_k.ptr, self.d_v.ptr, self.mtp_kv.ptr, self.max_seq * 528, self.d_batch_row_slots.ptr, self.d_batch_row_pos.ptr, T_kv, self.stream);

        // 2. Attention + MoE + Shared + Batched Draft-Head ONLY on rows [0..B-1]!
        if (cfg.mtp_shortcut_moe) {
            try k.rmsNorm(self.d_mtp_x.ptr, mtp.moe.shortcut_pre_norm, self.d_shortcut.ptr, B, D, cfg.norm_eps, self.stream);
        }
        try k.linear(self.d_normed.ptr, mtp.dsa.wq, self.d_q.ptr, B, dsa_q_dim, D, false, self.stream);
        try k.dsaAttnFp8Batched(self.d_q.ptr, self.mtp_kv.ptr, self.max_seq * 528, self.d_batch_row_slots.ptr, self.d_batch_row_pos.ptr, self.d_attn_out.ptr, B, cfg.n_heads, self.stream);
        try k.linear(self.d_attn_out.ptr, mtp.dsa.wo, self.d_mixer_out.ptr, B, D, dsa_q_dim, false, self.stream);
        try k.addRmsNorm(self.d_mtp_x.ptr, self.d_mixer_out.ptr, 0, mtp.ffn_norm, self.d_mtp_res.ptr, self.d_normed.ptr, B, D, cfg.norm_eps, self.stream);

        const m = mtp.moe;
        const router_in = if (cfg.mtp_shortcut_moe) self.d_shortcut.ptr else self.d_normed.ptr;
        try k.linear(router_in, m.gate, self.d_router_logits.ptr, B, m.num_experts, D, true, self.stream);
        try k.moeRoute(self.d_router_logits.ptr, m.router_biases, self.d_topk_ids.ptr, self.d_topk_weights.ptr, B, m.num_experts, cfg.moe_topk, cfg.moe_routed_scale, cfg.moe_bias_space == .logit, self.stream);
        try k.linear(router_in, m.down_proj, self.d_latent_in.ptr, B, cfg.moe_latent_dim, D, false, self.stream);
        const b_use_sp = (m.w2_col_codes != 0 and !self.w.experts_h2 and !self.w.experts_h3);
        const bw2_c = if (b_use_sp) m.w2_col_codes else m.w2_codes;
        const bsw2_c = if (b_use_sp) m.stride_w2_col_codes else m.stride_w2_codes;
        const bw2_s = if (b_use_sp) m.w2_col_scales else m.w2_scales;
        const bsw2_s = if (b_use_sp) m.stride_w2_col_scales else m.stride_w2_scales;
        if (B >= 2 and !self.w.experts_h2 and !self.w.experts_h3) {
            try k.moeGroupUniqueResident(self.d_topk_ids.ptr, m.w1_codes, m.stride_w1_codes, m.w1_scales, m.stride_w1_scales, m.w2_codes, m.stride_w2_codes, m.w2_scales, m.stride_w2_scales, m.w2_col_codes, m.stride_w2_col_codes, m.w2_col_scales, m.stride_w2_col_scales, self.d_u_count.ptr, self.d_u_mask.ptr, self.d_u_slots.ptr, self.d_w1_ptrs.ptr, self.d_s1_ptrs.ptr, self.d_w2_ptrs.ptr, self.d_s2_ptrs.ptr, B, cfg.moe_topk, self.stream);
            try k.moeMxfp4Fc1Grouped(self.d_latent_in.ptr, self.d_u_count.ptr, self.d_u_mask.ptr, self.d_u_slots.ptr, self.d_w1_ptrs.ptr, self.d_s1_ptrs.ptr, self.d_moe_mid.ptr, B * cfg.moe_topk, cfg.moe_expert_hidden_dim, cfg.moe_latent_dim, cfg.clamp_scale, self.stream);
            if (b_use_sp) {
                try k.moeMxfp4Fc2SparseGrouped(self.d_moe_mid.ptr, self.d_u_count.ptr, self.d_u_mask.ptr, self.d_u_slots.ptr, self.d_w2_ptrs.ptr, self.d_s2_ptrs.ptr, self.d_topk_weights.ptr, self.d_moe_part.ptr, B * cfg.moe_topk, cfg.moe_latent_dim, cfg.moe_expert_hidden_dim, self.stream);
            } else {
                try k.moeMxfp4Fc2Grouped(self.d_moe_mid.ptr, self.d_u_count.ptr, self.d_u_mask.ptr, self.d_u_slots.ptr, self.d_w2_ptrs.ptr, self.d_s2_ptrs.ptr, self.d_topk_weights.ptr, self.d_moe_part.ptr, B * cfg.moe_topk, cfg.moe_latent_dim, cfg.moe_expert_hidden_dim, self.stream);
            }
        } else if (self.w.experts_h2 or self.w.experts_h3) {
            try k.moeFillResidentPtrs(self.d_topk_ids.ptr, m.w1_codes, m.stride_w1_codes, m.w1_scales, m.stride_w1_scales, bw2_c, bsw2_c, bw2_s, bsw2_s, self.d_w1_ptrs.ptr, self.d_s1_ptrs.ptr, self.d_w2_ptrs.ptr, self.d_s2_ptrs.ptr, B * cfg.moe_topk, self.stream);
            try k.signedFwht256Bf16(self.d_latent_in.ptr, B, cfg.moe_latent_dim, self.stream);
            if (self.w.experts_h3) {
                try k.moeH3Fc1Act(self.d_latent_in.ptr, self.d_w1_ptrs.ptr, self.d_s1_ptrs.ptr, self.d_moe_mid.ptr, B * cfg.moe_topk, cfg.moe_topk, cfg.moe_expert_hidden_dim, cfg.moe_latent_dim, cfg.clamp_scale, self.stream);
                try k.signedFwht256Bf16(self.d_moe_mid.ptr, B * cfg.moe_topk, cfg.moe_expert_hidden_dim, self.stream);
                try k.moeH3Fc2Part(self.d_moe_mid.ptr, self.d_w2_ptrs.ptr, self.d_s2_ptrs.ptr, self.d_topk_weights.ptr, self.d_moe_part.ptr, B * cfg.moe_topk, cfg.moe_latent_dim, cfg.moe_expert_hidden_dim, self.stream);
            } else {
                try k.moeH2Fc1Act(self.d_latent_in.ptr, self.d_w1_ptrs.ptr, self.d_s1_ptrs.ptr, self.d_moe_mid.ptr, B * cfg.moe_topk, cfg.moe_topk, cfg.moe_expert_hidden_dim, cfg.moe_latent_dim, cfg.clamp_scale, self.stream);
                try k.signedFwht256Bf16(self.d_moe_mid.ptr, B * cfg.moe_topk, cfg.moe_expert_hidden_dim, self.stream);
                try k.moeH2Fc2Part(self.d_moe_mid.ptr, self.d_w2_ptrs.ptr, self.d_s2_ptrs.ptr, self.d_topk_weights.ptr, self.d_moe_part.ptr, B * cfg.moe_topk, cfg.moe_latent_dim, cfg.moe_expert_hidden_dim, self.stream);
            }
        } else {
            try k.moeFillResidentPtrs(self.d_topk_ids.ptr, m.w1_codes, m.stride_w1_codes, m.w1_scales, m.stride_w1_scales, bw2_c, bsw2_c, bw2_s, bsw2_s, self.d_w1_ptrs.ptr, self.d_s1_ptrs.ptr, self.d_w2_ptrs.ptr, self.d_s2_ptrs.ptr, B * cfg.moe_topk, self.stream);
            try k.moeMxfp4Fc1Act(self.d_latent_in.ptr, self.d_w1_ptrs.ptr, self.d_s1_ptrs.ptr, self.d_moe_mid.ptr, B * cfg.moe_topk, cfg.moe_topk, cfg.moe_expert_hidden_dim, cfg.moe_latent_dim, cfg.clamp_scale, self.stream);
            if (b_use_sp) {
                try k.moeMxfp4Fc2SparsePart(self.d_moe_mid.ptr, self.d_w2_ptrs.ptr, self.d_s2_ptrs.ptr, self.d_topk_weights.ptr, self.d_moe_part.ptr, B * cfg.moe_topk, cfg.moe_latent_dim, cfg.moe_expert_hidden_dim, self.stream);
            } else {
                try k.moeMxfp4Fc2Part(self.d_moe_mid.ptr, self.d_w2_ptrs.ptr, self.d_s2_ptrs.ptr, self.d_topk_weights.ptr, self.d_moe_part.ptr, B * cfg.moe_topk, cfg.moe_latent_dim, cfg.moe_expert_hidden_dim, self.stream);
            }
        }
        try k.moeReduceRms(self.d_moe_part.ptr, m.routed_norm, self.d_latent_norm.ptr, B, cfg.moe_topk, cfg.moe_latent_dim, cfg.norm_eps, self.stream);
        try k.linear(self.d_latent_norm.ptr, m.up_proj, self.d_routed_out.ptr, B, D, cfg.moe_latent_dim, false, self.stream);

        const shared_h = cfg.moe_expert_hidden_dim * cfg.moe_num_shared;
        try k.linear(self.d_normed.ptr, m.shared_w1, self.d_ffn_mid.ptr, B, shared_h, D, false, self.stream);
        try k.clampedRelu2(self.d_ffn_mid.ptr, self.d_ffn_mid.ptr, B * shared_h, cfg.clamp_scale, self.stream);
        try k.linear(self.d_ffn_mid.ptr, m.shared_w2, self.d_shared_out.ptr, B, D, shared_h, false, self.stream);

        try k.addRmsNorm(self.d_mtp_res.ptr, self.d_routed_out.ptr, self.d_shared_out.ptr, mtp.final_norm, 0, self.d_mtp_h_out.ptr, B, D, cfg.norm_eps, self.stream);

        const d_vocab = if (mtp.draft_vocab_size > 0) mtp.draft_vocab_size else cfg.vocab_size;
        if (mtp.draft_lm_u2_q != 0) {
            try k.draftUint2G64RerankBf12Batched(
                self.d_mtp_h_out.ptr, mtp.draft_lm_u2_q, mtp.draft_lm_u2_ms,
                self.w.lm_head, mtp.draft_vocab_ids_dev,
                self.d_logits.ptr, self.d_arg_idxs.ptr,
                self.d_argmax.ptr,
                B, d_vocab, D, self.stream,
            );
        } else {
            try k.mxfp4GemvF32Batched(self.d_mtp_h_out.ptr, mtp.draft_lm_head, self.d_logits.ptr, B, d_vocab, D, self.stream);
            for (0..B) |b| {
                const l_ptr = self.d_logits.ptr + b * d_vocab * @sizeOf(f32);
                const a_ptr = self.d_argmax.ptr + b * @sizeOf(i32);
                try k.argmaxF32(l_ptr, self.d_arg_vals.ptr, self.d_arg_idxs.ptr, a_ptr, d_vocab, self.stream);
            }
            if (mtp.draft_vocab_ids_dev != 0) {
                try k.mapVocabIdsN(self.d_argmax.ptr, mtp.draft_vocab_ids_dev, B, self.stream);
            }
        }
    }

    fn captureBatchMtpDraftGraph(self: *Engine, B: usize, T_kv: usize) !cuda.graph.Exec {
        try self.stream.synchronize();
        try cuda.graph.beginCapture(self.stream, .thread_local);
        errdefer {
            if (cuda.graph.endCapture(self.stream)) |g_err| {
                var gg = g_err;
                gg.deinit();
            } else |_| {}
        }
        try self.enqueueBatchMtpDraftCore(B, T_kv);
        var g = try cuda.graph.endCapture(self.stream);
        defer g.deinit();
        const exec = try g.instantiate();
        try exec.upload(self.stream);
        try self.stream.synchronize();
        return exec;
    }

    /// Batched MTP-1 Draft step for B <= 4 streams right after stepBatchMtp1 (CUDA-Graphed by (B, T_kv)!)
    pub fn stepBatchMtpDraft(
        self: *Engine,
        slots: []const usize,
        orig_b_idx: []const usize,
        accepted_2: []const bool,
        tok_r0: []const u32,
        tok_r1: []const u32,
        prev_pos: []const usize,
        out_drafts: []u32,
    ) !void {
        const B = slots.len;
        const h_tok = self.h_tok_pin.slice(i32);
        const h_pos = self.h_pos_pin.slice(i32);
        const h_arg = self.h_arg_pin.slice(i32);

        var T_kv: usize = B;
        for (0..B) |b| {
            const ob = orig_b_idx[b];
            const h_row_last: usize = if (accepted_2[b]) (2 * ob + 1) else (2 * ob + 0);
            h_tok[b] = @intCast(if (accepted_2[b]) tok_r1[b] else tok_r0[b]);
            h_pos[b] = @intCast(slots[b]);
            h_pos[16 + b] = @intCast(if (accepted_2[b]) (prev_pos[b] + 1) else prev_pos[b]);
            h_pos[32 + b] = @intCast(h_row_last);
        }
        for (0..B) |b| {
            if (accepted_2[b]) {
                const ob2 = orig_b_idx[b];
                h_tok[T_kv] = @intCast(tok_r0[b]);
                h_pos[T_kv] = @intCast(slots[b]);
                h_pos[16 + T_kv] = @intCast(prev_pos[b]);
                h_pos[32 + T_kv] = @intCast(2 * ob2 + 0);
                T_kv += 1;
            }
        }
        try self.d_mtp_tok.uploadAsync(0, std.mem.sliceAsBytes(h_tok[0..T_kv]), self.stream.handle);
        try self.d_batch_row_slots.uploadAsync(0, std.mem.sliceAsBytes(h_pos[0..T_kv]), self.stream.handle);
        try self.d_batch_row_pos.uploadAsync(0, std.mem.sliceAsBytes(h_pos[16 .. 16 + T_kv]), self.stream.handle);
        try self.d_batch_slots.uploadAsync(0, std.mem.sliceAsBytes(h_pos[32 .. 32 + T_kv]), self.stream.handle);

        if (self.use_graphs and B >= 1 and B <= 4 and T_kv >= B and T_kv <= 2 * B and self.ssd_cache == null) {
            const extra = T_kv - B;
            if (self.batch_mtp_draft_graphs[B - 1][extra] == null) {
                self.batch_mtp_draft_graphs[B - 1][extra] = try self.captureBatchMtpDraftGraph(B, T_kv);
            }
            try self.batch_mtp_draft_graphs[B - 1][extra].?.launchOn(self.stream);
        } else {
            try self.enqueueBatchMtpDraftCore(B, T_kv);
        }
        try self.d_argmax.downloadAsync(0, std.mem.sliceAsBytes(h_arg[0..B]), self.stream.handle);
        try self.stream.synchronize();
        for (0..B) |b| out_drafts[b] = @intCast(h_arg[b]);
    }
};
