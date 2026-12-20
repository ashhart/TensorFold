//! Mistral 5 HIP gfx1201 TP1/TP2 + EP2 inference engine: 500K NVMe KV, EXL3/MXFP4, GDP-3, MTP3, Pixtral vision.
const std = @import("std");
const config_mod = @import("config.zig");
const weights_mod = @import("weights.zig");
const hip_api = @import("hip_api.zig");
const tp_plan = @import("tp_plan.zig");
const kv_nvme = @import("kv_nvme.zig");
const types = @import("hip_types.zig");
const loader = @import("hip_loader.zig");
const steps = @import("hip_steps.zig");
const hip_prefill = @import("hip_prefill.zig");
const hip_mtp = @import("hip_mtp.zig");
const hip_batch = @import("hip_batch.zig");
const hip_graph = @import("hip_graph.zig");
const hip_dag = @import("hip_dag.zig");
const sampling = @import("hip_sampling.zig");
const comm = @import("hip_comm.zig");
const comm_p2p = @import("hip_comm_p2p.zig");
const kv_tiered = @import("hip_kv_tiered.zig");
const pinned = @import("hip_pinned.zig");
const ops_w15 = @import("hip_ops_w15.zig");
const ops_w16 = @import("hip_ops_w16.zig");
const Allocator = std.mem.Allocator;
const Hip = hip_api.Hip;
const HipStream = hip_api.HipStream;

pub const prefill_chunk_max: usize = 8192;
pub const mxfp4_prefill_chunk_max: usize = 4096;
pub const idx_score_tile_rows: usize = 64;
pub const max_decode_batch: usize = 16;
pub const ReduceBuf = comm.ReduceBuf;

pub const RankState = struct {
    a: Allocator,
    device_id: hip_api.HipDevice,
    dims: tp_plan.RankDims,
    stream: HipStream,
    comm_stream: HipStream = null,
    aux_stream: HipStream = null,
    dag_fork_ev: hip_api.HipEvent = null, dag_join_ev: hip_api.HipEvent = null,
    p2p_ev_ready: hip_api.HipEvent = null, p2p_ev_done: hip_api.HipEvent = null,
    p2p_ev_ready_b: hip_api.HipEvent = null, p2p_ev_done_b: hip_api.HipEvent = null,
    p2p_ev_ready_c: hip_api.HipEvent = null, p2p_ev_done_c: hip_api.HipEvent = null,
    k: types.HipKernels,

    tok_embeddings: u64 = 0,
    tok_embed_qweight: u64 = 0,
    tok_embed_scale: u64 = 0,
    tok_embed_i8w32: u64 = 0,
    tok_embed_i8w32_scales: u64 = 0,
    readout_logit: u64 = 0,
    final_norm: u64 = 0,
    lm_head: types.LinearWeight = .{},
    draft_lm_head: types.LinearWeight = .{},
    host_draft_lut: []const u32 = &.{},
    d_draft_lut: u64 = 0,
    d_draft_ids: u64 = 0,
    d_draft_conf: u64 = 0,
    d_actual_rows: u64 = 0,
    d_draft_mvals: u64 = 0,
    d_draft_mids: u64 = 0,
    draft_stage_w: []u8 = &.{},
    draft_stage_sc: []u8 = &.{},
    draft_stage_cols: usize = 0,
    mtp_q2_stage: ops_w16.MtpQ2Stage = .{},
    mtp: types.MtpWeights = .{},

    layers: []types.LayerWeights,
    slots: []types.RankSlot,
    allocs: std.ArrayList(u64) = .empty,

    d_step_meta: u64 = 0,
    d_gdp_cur_slot: u64 = 0,
    vision_override: u64 = 0,
    prefill_token_ids: u64 = 0,
    prefill_vis_map: u64 = 0,
    prefill_vis_embeds: u64 = 0,
    streams: u64 = 0,
    norm_buf: u64 = 0,
    shortcut_buf: u64 = 0,
    mixer_out: u64 = 0,
    ffn_in: u64 = 0,
    ffn_out: u64 = 0,
    shared_out: u64 = 0,
    routed_out: u64 = 0,
    comm_scratch: u64 = 0,
    dense_inter: u64 = 0,
    gdp_q: u64 = 0,
    gdp_k: u64 = 0,
    gdp_v: u64 = 0,
    gdp_q_c: u64 = 0,
    gdp_k_c: u64 = 0,
    gdp_v_c: u64 = 0,
    gdp_gate: u64 = 0,
    gdp_decay_logit: u64 = 0,
    gdp_beta_logit: u64 = 0,
    gdp_g: u64 = 0,
    gdp_out: u64 = 0,
    gdp_norm_out: u64 = 0,
    mqa_q: u64 = 0,
    mqa_k: u64 = 0,
    mqa_v: u64 = 0,
    mqa_out: u64 = 0,
    idx_q_norm: u64 = 0,
    idx_q: u64 = 0,
    idx_weights: u64 = 0,
    idx_k_raw: u64 = 0,
    idx_k: u64 = 0,
    idx_scores: u64 = 0,
    topk_indices_buf: u64 = 0,
    router_logits: u64 = 0,
    top_ids: u64 = 0,
    top_weights: u64 = 0,
    latent_in: u64 = 0,
    exl3_dense_xh: u64 = 0,
    exl3_multi_xh: [4]u64 = @splat(0),
    exl3_w_scratch: u64 = 0,
    exl3_w_scratch_bytes: usize = 0,
    exl3_dense_xq: u64 = 0,
    exl3_dense_xsc: u64 = 0,
    exl3_dense_xsum: u64 = 0,
    exl3_rot_in: u64 = 0,
    moe_inter: u64 = 0,
    phase_arena_bytes: usize = 0,
    exl3_inter_rot: u64 = 0,
    latent_out: u64 = 0,
    latent_norm: u64 = 0,
    mtp_embed_buf: u64 = 0,
    mtp_hidden_buf: u64 = 0,
    mtp_concat_buf: u64 = 0,
    mtp_norm_snaps: u64 = 0,
    split_partial_f32: u64 = 0, moe_split_partial_f32: u64 = 0, moe_sk_done_cnt: u64 = 0,
    moe_xq: u64 = 0,
    moe_xsc: u64 = 0,
    moe_xsum: u64 = 0,
    moe_ecounts: u64 = 0,
    moe_eoffsets: u64 = 0,
    moe_spairs: u64 = 0,
    moe_active: u64 = 0,
    moe_nactive: u64 = 0,
    argmax_pvals: u64 = 0,
    argmax_pids: u64 = 0,
    logits_f32_buf: u64 = 0,
    argmax_val_buf: u64 = 0,
    argmax_buf: u64 = 0,
    topk_vals_buf: u64 = 0,
    topk_ids_buf: u64 = 0,
    topk_pvals: u64 = 0,
    topk_pids: u64 = 0,
    batch_ptrs: u64 = 0,
    batch_gdp_ptrs: u64 = 0,
    batch_mqa_ptrs: u64 = 0,
    batch_pos: u64 = 0,
    batch_mtp_aux: u64 = 0,
    batch_meta_host: hip_api.CoherentBuf = .{},
    sk_done_cnt: u64 = 0,
    wy_scratch: u64 = 0,
    fp8_ar_send: u64 = 0,
    fp8_ar_recv: u64 = 0,
    p2p_fp8_ring: u64 = 0,
    p2p_in_buf: u64 = 0,
    p2p_in_flag: u64 = 0,
    p2p_seq: u64 = 0,
    p2p_draft_vals: u64 = 0,
    p2p_draft_ids: u64 = 0,
    p2p_draft_flag: u64 = 0,
    p2p_draft_seq: u64 = 0,
    batch_draft: types.BatchDraftBufs = .{},
    shm_data_dev: u64 = 0,
    shm_flags_dev: u64 = 0,
    slab_ptr: u64 = 0,
    slab_off: usize = 0,
    slab_cap: usize = 0,
    total_vram_bytes: usize = 0,
    dense_q_src: u64 = 0,
    dense_q_mode: i32 = 0,
    dense_q_rows: i32 = 0,
    dense_q_cols: i32 = 0,

    pub fn setDenseQuant(self: *RankState, src: u64, mode: i32, rows: i32, cols: i32) void {
        self.dense_q_src = src; self.dense_q_mode = mode; self.dense_q_rows = rows; self.dense_q_cols = cols;
    }
    pub fn clearDenseQuant(self: *RankState) void { self.dense_q_src = 0; self.dense_q_mode = 0; }
    pub fn hasDenseQuant(self: *const RankState, src: u64, mode: i32, rows: i32, cols: i32) bool {
        return mode != 0 and self.dense_q_src == src and self.dense_q_mode == mode and self.dense_q_rows == rows and self.dense_q_cols == cols;
    }

    pub fn trackAlloc(self: *RankState, h: *const Hip, bytes: usize) !u64 {
        const aligned = std.mem.alignForward(usize, @max(bytes, 1), 256);
        const slab_size: usize = 256 * 1024 * 1024;
        if (aligned <= 32 * 1024 * 1024) {
            if (self.slab_ptr == 0 or self.slab_off + aligned > self.slab_cap) {
                const cap = @max(slab_size, aligned);
                const ptr = try h.alloc(cap);
                errdefer h.free(ptr);
                try self.allocs.append(self.a, ptr);
                self.slab_ptr = ptr;
                self.slab_off = 0;
                self.slab_cap = cap;
                self.total_vram_bytes += cap;
            }
            const out = self.slab_ptr + self.slab_off;
            self.slab_off += aligned;
            return out;
        }
        const ptr = try h.alloc(aligned);
        errdefer h.free(ptr);
        try self.allocs.append(self.a, ptr);
        self.total_vram_bytes += aligned;
        return ptr;
    }
};

pub const LoadOptions = struct {
    model_dir: []const u8,
    kernels_dir: []const u8,
    max_seq: u32 = 512_000,
    num_slots: u32 = 4,
    tp_size: usize = 2,
    devices: [tp_plan.max_ranks]hip_api.HipDevice = .{ 0, 1 },
    policy: types.HipPolicy = .{},
    draft_vocab_ids: []const u32 = &.{},
};

pub const HipEngine = struct {
    a: Allocator,
    hip: Hip,
    rccl: ?hip_api.Rccl = null,
    rccl_comms: [tp_plan.max_ranks]hip_api.RcclComm = @splat(null),
    p2p_enabled: bool = false,
    shm_data: hip_api.CoherentBuf = .{},
    shm_flags: hip_api.CoherentBuf = .{},
    shm_slot_elems: usize = 0,
    shm_slot_bytes: usize = 0,
    shm_seq: u32 = 0,
    p2p_ar_slot_elems: usize = 0,
    p2p_ar_slot_bytes: usize = 0,
    p2p_ar_seq: u32 = 0,
    exact_rows_active: bool = false,
    p2p_fp8_slot_bytes: usize = 0,
    p2p_fp8_seq: u32 = 0,
    cfg: config_mod.Config,
    policy: types.HipPolicy,
    expert_format: weights_mod.ExpertFormat = .mxfp4,
    prefill_chunk_cap: usize = prefill_chunk_max,
    max_seq: u32,
    kv_hot_tokens: u32 = 0,
    kv_n_mqa_all: usize = 0,
    kv_flushed_tokens: []u32 = &.{},
    num_slots: u32,
    world: usize,
    mtp_enabled: bool = false,
    capturing_graph: bool = false,
    capture_skip_flag: bool = false,
    capture_exact_rows: bool = false,
    capture_skip_dsa_indexer: bool = false,
    draft_vocab_ids: []u32 = &.{},
    batch_graphs: hip_graph.BatchGraphCache = .{},
    last_batch_sig: u64 = 0,
    last_batch_mtp_sig: u64 = 0,
    batch_ping: u32 = 0,
    ranks: []RankState,
    kv_stores: []kv_nvme.TieredKvStore = &.{},
    host_topk_buf: []i32 = &.{},
    host_gather_k: []u8 = &.{},
    host_gather_ks: []f32 = &.{},
    host_gather_v: []u8 = &.{},
    host_gather_vs: []f32 = &.{},
    tiered_pinned: hip_api.CoherentBuf = .{},
    tiered_idx_pinned: hip_api.CoherentBuf = .{},
    tiered_pinned_dev: [tp_plan.max_ranks]u64 = @splat(0), tiered_idx_pinned_dev: [tp_plan.max_ranks]u64 = @splat(0),
    dedup_map: []i32 = &.{}, dedup_uniq_buf: []i32 = &.{},
    dedup_epoch: []u32 = &.{},
    dedup_cur_epoch: u32 = 0,
    last_gathered_count: usize = 0,
    host_reduce_a: []u16 = &.{},
    host_reduce_b: []u16 = &.{},

    pub fn load(io: std.Io, a: Allocator, opts: LoadOptions) !HipEngine {
        var owned_by_self = false;
        var cfg = try config_mod.Config.load(io, a, opts.model_dir);
        errdefer if (!owned_by_self) cfg.deinit(a);

        var idx = try weights_mod.Index.load(io, a, opts.model_dir);
        defer idx.deinit();
        const expert_fmt = idx.detectExpertFormat(&cfg);
        const mtp_enabled = opts.policy.mtp and cfg.mtp != null and idx.hasMtpWeights();

        var hip = try Hip.open();
        errdefer if (!owned_by_self) hip.deinit();
        const avail = try hip.deviceCount();
        if (opts.tp_size == 0 or opts.tp_size > tp_plan.max_ranks or opts.tp_size > avail) {
            return error.InsufficientHipDevices;
        }

        const ranks = try a.alloc(RankState, opts.tp_size);
        errdefer if (!owned_by_self) a.free(ranks);

        var n_gdp: usize = 0;
        var n_mqa: usize = 0;
        for (cfg.layers) |spec| {
            if (spec.mixer == .gdp) n_gdp += 1 else if (spec.mixer == .sparse_mqa) n_mqa += 1;
        }

        for (ranks, 0..) |*rk, ri| {
            const dev = opts.devices[ri];
            try hip.setDevice(dev);
            const dims = try tp_plan.RankDims.compute(&cfg, ri, opts.tp_size);
            const stream = try hip.createStream();
            const comm_stream = try hip.createStream();
            const ev_ready = try hip.createEvent();
            const ev_done = try hip.createEvent();
            const ev_ready_b = try hip.createEvent();
            const ev_done_b = try hip.createEvent();
            const ev_ready_c = try hip.createEvent();
            const ev_done_c = try hip.createEvent();
            const kernels = try types.HipKernels.loadFromDir(io, a, &hip, opts.kernels_dir);

            const layers = try a.alloc(types.LayerWeights, cfg.layers.len);
            var gi: usize = 0;
            var mi: usize = 0;
            for (cfg.layers, 0..) |spec, li| {
                layers[li] = .{ .spec = spec };
                if (spec.mixer == .gdp) {
                    layers[li].gdp_state_idx = gi;
                    gi += 1;
                } else if (spec.mixer == .sparse_mqa) {
                    layers[li].mqa_state_idx = mi;
                    mi += 1;
                }
            }

            const slots = try a.alloc(types.RankSlot, opts.num_slots);
            for (slots) |*sl| {
                sl.* = .{
                    .gdp_states = try a.alloc(types.GdpState, n_gdp),
                    .mqa_caches = try a.alloc(types.MqaCache, n_mqa),
                };
            }

            rk.* = .{
                .a = a,
                .device_id = dev,
                .dims = dims,
                .stream = stream,
                .comm_stream = comm_stream,
                .p2p_ev_ready = ev_ready,
                .p2p_ev_done = ev_done,
                .p2p_ev_ready_b = ev_ready_b,
                .p2p_ev_done_b = ev_done_b,
                .p2p_ev_ready_c = ev_ready_c,
                .p2p_ev_done_c = ev_done_c,
                .k = kernels,
                .mtp = .{ .enabled = mtp_enabled },
                .layers = layers,
                .slots = slots,
            };
            try hip_dag.initRankDag(&hip, rk);
        }

        var self = HipEngine{
            .a = a,
            .hip = hip,
            .cfg = cfg,
            .policy = opts.policy,
            .expert_format = expert_fmt,
            .prefill_chunk_cap = if (expert_fmt == .mxfp4) mxfp4_prefill_chunk_max else prefill_chunk_max,
            .max_seq = opts.max_seq,
            .num_slots = opts.num_slots,
            .world = opts.tp_size,
            .mtp_enabled = mtp_enabled,
            .draft_vocab_ids = if (opts.draft_vocab_ids.len > 0) try a.dupe(u32, opts.draft_vocab_ids) else &.{},
            .ranks = ranks,
        };
        owned_by_self = true;
        errdefer self.deinit();

        if (opts.tp_size > 1) {
            comm.initCollectives(&self, opts.devices[0..opts.tp_size], self.prefill_chunk_cap);
            self.host_reduce_a = try a.alloc(u16, self.prefill_chunk_cap * cfg.dim);
            self.host_reduce_b = try a.alloc(u16, self.prefill_chunk_cap * cfg.dim);
        }

        try loader.allocExpertStorage(&self);
        try loader.loadShards(&self, io, opts.model_dir);
        try loader.allocRuntimeBuffers(&self);
        try hip_dag.allocRankDagBufs(&self);
        try comm_p2p.initP2pArBufs(&self, self.prefill_chunk_cap);
        try self.resetState();
        const comm_name: []const u8 = if (self.world == 2 and self.p2p_enabled and self.policy.shm_ar and self.ranks[0].p2p_in_buf != 0)
            "P2P-VRAM"
        else if (self.policy.shm_ar and self.shm_data.host.len > 0)
            "SHM-coherent"
        else if (self.rccl != null)
            "RCCL"
        else if (self.p2p_enabled)
            "P2P"
        else
            "host";
        for (self.ranks) |rk| {
            std.debug.print("  rank {d} (dev {d}): {d:.2} GiB VRAM ({d} hipMallocs, comm={s})\n", .{
                rk.dims.rank,
                rk.device_id,
                @as(f64, @floatFromInt(rk.total_vram_bytes)) / (1024.0 * 1024.0 * 1024.0),
                rk.allocs.items.len,
                comm_name,
            });
        }
        return self;
    }

    pub fn deinit(self: *HipEngine) void {
        if (self.rccl) |*r| {
            for (0..self.world) |ri| {
                if (self.rccl_comms[ri] != null) _ = r.ncclCommDestroy(self.rccl_comms[ri]);
            }
            r.deinit();
        }
        if (self.shm_flags.host.len > 0) self.hip.hostFree(self.shm_flags.host);
        if (self.shm_data.host.len > 0) self.hip.hostFree(self.shm_data.host);
        kv_tiered.deinitTieredRuntime(self);
        if (self.host_reduce_a.len > 0) self.a.free(self.host_reduce_a);
        if (self.host_reduce_b.len > 0) self.a.free(self.host_reduce_b);
        if (self.draft_vocab_ids.len > 0) self.a.free(self.draft_vocab_ids);
        self.batch_graphs.deinit(&self.hip, self.ranks);

        for (self.ranks) |*rk| {
            self.hip.setDevice(rk.device_id) catch {};
            for (rk.layers) |l| { freeMoeHost(self.a, &l.moe); ops_w15.freeMxfp4MoeHost(self.a, &self.hip, &l.moe); }
            freeMoeHost(self.a, &rk.mtp.moe);
            ops_w15.freeMxfp4MoeHost(self.a, &self.hip, &rk.mtp.moe);
            if (rk.draft_stage_w.len > 0) self.a.free(rk.draft_stage_w);
            if (rk.draft_stage_sc.len > 0) self.a.free(rk.draft_stage_sc);
            rk.mtp_q2_stage.deinit(self.a);
            for (rk.slots) |sl| {
                for (sl.decode_graphs) |g| if (g != null) { _ = self.hip.hipGraphExecDestroy(g); };
                for (sl.verify_graphs) |row_g| for (row_g) |g| if (g != null) { _ = self.hip.hipGraphExecDestroy(g); };
                for (sl.mtp_draft_graphs) |g| if (g != null) { _ = self.hip.hipGraphExecDestroy(g); };
                for (sl.mtp_chain_graphs) |row_g| for (row_g) |g| if (g != null) { _ = self.hip.hipGraphExecDestroy(g); };
                for (sl.mtp_chain_tail_graphs) |row_g| for (row_g) |g| if (g != null) { _ = self.hip.hipGraphExecDestroy(g); };
                for (sl.mtp_chain_tail_verify_graphs) |row_g| for (row_g) |g| if (g != null) { _ = self.hip.hipGraphExecDestroy(g); };
                for (sl.prefill_graphs) |g| if (g != null) { _ = self.hip.hipGraphExecDestroy(g); };
                self.a.free(sl.gdp_states);
                self.a.free(sl.mqa_caches);
            }
            self.a.free(rk.slots);
            hip_dag.deinitRankDag(&self.hip, rk);
            self.hip.destroyEvent(rk.p2p_ev_ready); self.hip.destroyEvent(rk.p2p_ev_done);
            self.hip.destroyEvent(rk.p2p_ev_ready_b); self.hip.destroyEvent(rk.p2p_ev_done_b);
            self.hip.destroyEvent(rk.p2p_ev_ready_c); self.hip.destroyEvent(rk.p2p_ev_done_c);
            if (rk.batch_meta_host.host.len > 0) self.hip.hostFree(rk.batch_meta_host.host);
            self.hip.destroyStream(rk.comm_stream);
            self.hip.destroyStream(rk.stream);
            for (rk.allocs.items) |ptr| self.hip.free(ptr);
            rk.allocs.deinit(self.a);
            rk.k.unload(&self.hip);
            self.a.free(rk.layers);
        }
        self.a.free(self.ranks);
        self.cfg.deinit(self.a);
        self.hip.deinit();
        self.* = undefined;
    }

    pub fn resetState(self: *HipEngine) !void {
        for (0..self.num_slots) |s| try self.resetSlot(s);
    }

    pub fn resetSlot(self: *HipEngine, slot: usize) !void {
        if (slot < self.kv_stores.len) self.kv_stores[slot].reset();
        if (self.kv_flushed_tokens.len > 0 and self.kv_n_mqa_all > 0) {
            const base = slot * self.kv_n_mqa_all;
            @memset(self.kv_flushed_tokens[base .. base + self.kv_n_mqa_all], 0);
        }
        for (self.ranks) |*rk| {
            try self.hip.setDevice(rk.device_id);
            const sl = &rk.slots[slot];
            sl.gdp_cur_slot = 0;
            if (rk.d_gdp_cur_slot != 0) try self.hip.zeroAsync(rk.d_gdp_cur_slot + slot * 4, 4, rk.stream);
            const nl = sl.gdp_states.len;
            if (nl == 0) continue;
            const gdp_h: usize = rk.dims.gdp_heads;
            var qe: i32 = @intCast(gdp_h * self.cfg.gdp.qk_head_dim * 3);
            var ke: i32 = @intCast(@as(usize, @intCast(qe)) * self.cfg.gdp.num_householder);
            var ve: i32 = @intCast(gdp_h * self.cfg.gdp.v_head_dim * self.cfg.gdp.num_householder * 3);
            var se: i32 = @intCast(gdp_h * self.cfg.gdp.qk_head_dim * self.cfg.gdp.v_head_dim);
            if (sl.gdp_reset_ptrs == 0) {
                sl.gdp_reset_ptrs = try rk.trackAlloc(&self.hip, nl * 4 * 8);
                var tbl = try self.a.alloc(u64, nl * 4);
                defer self.a.free(tbl);
                for (sl.gdp_states, 0..) |st, gi| {
                    tbl[gi * 4 + 0] = st.s_mat; tbl[gi * 4 + 1] = st.q_conv;
                    tbl[gi * 4 + 2] = st.k_conv; tbl[gi * 4 + 3] = st.v_conv;
                }
                try self.hip.htod(sl.gdp_reset_ptrs, std.mem.sliceAsBytes(tbl));
            }
            const max_b: usize = @max(@max(@as(usize, @intCast(se)) * 4, @as(usize, @intCast(ke)) * 2), @max(@as(usize, @intCast(qe)) * 2, @as(usize, @intCast(ve)) * 2));
            const gx: u32 = @intCast(((max_b + 15) / 16 + 255) / 256);
            var ptbl = sl.gdp_reset_ptrs; var pnl: i32 = @intCast(nl);
            var args = [_]?*anyopaque{ &ptbl, &pnl, &se, &qe, &ke, &ve };
            try self.hip.launchOn(rk.stream, rk.k.w14.reset_gdp_slot, .{ gx, @intCast(nl), 1 }, .{ 256, 1, 1 }, 0, &args);
        }
    }

    pub fn resolveTarget(self: *const HipEngine, rk: *RankState, name: []const u8) ?types.Target {
        if (std.mem.eql(u8, name, "tok_embeddings.weight")) return .{ .alloc_into = &rk.tok_embeddings };
        if (std.mem.eql(u8, name, "tok_embeddings.qweight")) return .{ .alloc_into = &rk.tok_embed_qweight };
        if (std.mem.eql(u8, name, "tok_embeddings.scale")) return .{ .alloc_into = &rk.tok_embed_scale };
        if (std.mem.eql(u8, name, "tok_embeddings.int8_w32")) return .{ .alloc_into = &rk.tok_embed_i8w32 };
        if (std.mem.eql(u8, name, "tok_embeddings.int8_w32_scales")) return .{ .alloc_into = &rk.tok_embed_i8w32_scales };
        if (std.mem.eql(u8, name, "wide_residual_readout.read_logit")) return .{ .alloc_into = &rk.readout_logit };
        if (std.mem.eql(u8, name, "norm.weight")) return .{ .alloc_into = &rk.final_norm };
        if (types.matchLinear(&rk.lm_head, name, "output", .column_split)) |t| return t;
        if (rk.mtp.enabled and std.mem.startsWith(u8, name, "mtp_")) {
            return types.resolveMtpTarget(&self.cfg, self.expert_format, &rk.mtp, name);
        }
        if (!std.mem.startsWith(u8, name, "layers.")) return null;
        const rest = name["layers.".len..];
        const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
        const ckpt_idx = std.fmt.parseInt(usize, rest[0..dot], 10) catch return null;
        for (rk.layers) |*l| {
            if (l.spec.ckpt_index == ckpt_idx) {
                return types.resolveLayerTarget(&self.cfg, self.expert_format, l, rest[dot + 1 ..]);
            }
        }
        return null;
    }

    pub fn flushHotKvToStore(self: *HipEngine, slot: usize, mqa_layer_idx: usize, mc: *const types.MqaCache, token_count: u32) !void { return comm.flushHotKvToStore(self, slot, mqa_layer_idx, mc, token_count); }
    pub fn allReduceBf16(self: *HipEngine, count: i32, which: ReduceBuf) !void { return comm.allReduceBf16(self, count, which); }
    pub fn allReduceBf16Pair(self: *HipEngine, count_a: i32, which_a: ReduceBuf, count_b: i32, which_b: ReduceBuf) !void { return comm.allReduceBf16Pair(self, count_a, which_a, count_b, which_b); }
    pub fn readDistributedArgmax(self: *const HipEngine) !u32 { var out: [1]u32 = .{0}; try pinned.readArgmaxRows(self, 1, false, &out); return out[0]; }
    pub fn readDistributedTopKDist(self: *const HipEngine, row: usize, temperature: f32, top_k: u32, top_p: f32, min_p: f32) !sampling.TopKDist { return pinned.readSingleTopKDist(self, row, false, temperature, top_k, top_p, min_p); }

    /// Normalizes a slot's ring-buffered GDP `S` back to slot 0 before non-ring M=1/legacy paths.
    pub fn normalizeGdpSlotToZero(self: *HipEngine, slot: usize) !void {
        if (slot >= self.ranks[0].slots.len or self.ranks[0].slots[slot].gdp_cur_slot == 0) return;
        for (self.ranks) |*rk| {
            const sl = &rk.slots[slot]; const cur = sl.gdp_cur_slot;
            if (cur == 0) continue;
            try self.hip.setDevice(rk.device_id);
            const s_b: u64 = @as(u64, rk.dims.gdp_heads) * self.cfg.gdp.qk_head_dim * self.cfg.gdp.v_head_dim * 4;
            for (sl.gdp_states) |st| try self.hip.dtodAsync(st.s_mat, st.s_mat + @as(u64, cur) * s_b, s_b, rk.stream);
            if (rk.d_gdp_cur_slot != 0) try self.hip.zeroAsync(rk.d_gdp_cur_slot + slot * 4, 4, rk.stream);
            sl.gdp_cur_slot = 0;
        }
    }

    pub fn forwardTokenSlot(self: *HipEngine, slot: usize, token_id: u32, pos: u32, vision_bf16_row: ?[]const u8, compute_logits: bool, temperature: f32, top_k: u32, top_p: f32, min_p: f32, rng: ?*std.Random.DefaultPrng) !u32 {
        try self.normalizeGdpSlotToZero(slot);
        const flags: i32 = if (vision_bf16_row != null) 1 else 0;
        const meta = [4]i32{ @intCast(token_id), @intCast(pos), @intCast(pos + 1), flags };
        for (self.ranks) |*rk| {
            try self.hip.setDevice(rk.device_id);
            if (vision_bf16_row) |vrow| try self.hip.htodAsync(rk.vision_override, vrow, rk.stream);
            try pinned.stageStepMeta(self, rk, &meta);
        }
        const need_topk = compute_logits and temperature > 0.0 and rng != null;
        const is_tiered = (self.policy.kv_mode != .device);
        const slot_hot = self.ranks[0].slots[slot].slot_hot_tokens;
        const use_graph = self.policy.graphs and self.policy.shm_ar and compute_logits and vision_bf16_row == null and (!is_tiered or pos < slot_hot);
        if (use_graph) {
            try hip_graph.runDecodeGraph(self, slot, need_topk, @as(usize, pos) + 1 <= self.cfg.dsa.topk);
        } else {
            try steps.runStep(self, slot, pos, compute_logits, need_topk);
        }
        if (!compute_logits) return 0;
        if (!need_topk) return self.readDistributedArgmax();
        const dist = try self.readDistributedTopKDist(0, temperature, top_k, top_p, min_p);
        return dist.sample(rng.?);
    }

    pub fn forwardPrefillChunk(self: *HipEngine, slot: usize, token_ids: []const u32, start_pos: u32, vision_bf16_rows: ?[]const u8, vision_row_map: ?[]const i32, mtp_next_ids: ?[]const u32, compute_logits: bool, temperature: f32, top_k: u32, top_p: f32, min_p: f32, rng: ?*std.Random.DefaultPrng) !u32 {
        return hip_prefill.forwardPrefillChunk(self, slot, token_ids, start_pos, vision_bf16_rows, vision_row_map, mtp_next_ids, compute_logits, temperature, top_k, top_p, min_p, rng);
    }
    pub fn forwardMtpDraft(self: *HipEngine, slot: usize, next_token_id: u32, pos: u32, temperature: f32, top_k: u32, top_p: f32, min_p: f32, rng: ?*std.Random.DefaultPrng) !hip_mtp.DraftSample {
        return hip_mtp.forwardMtpDraft(self, slot, next_token_id, pos, temperature, top_k, top_p, min_p, rng);
    }
    pub fn verifyMtpDrafts(self: *HipEngine, slot: usize, committed_token: u32, drafts: []const u32, draft_dists: ?[]const sampling.TopKDist, start_pos: u32, temperature: f32, top_k: u32, top_p: f32, min_p: f32, rng: ?*std.Random.DefaultPrng) !hip_mtp.MtpVerifyResult {
        return hip_mtp.verifyMtpDrafts(self, slot, committed_token, drafts, draft_dists, start_pos, temperature, top_k, top_p, min_p, rng);
    }
    pub fn refreshMtpCacheFromSnaps(self: *HipEngine, slot: usize, start_pos: u32, accepted_ids: []const u32) !void {
        return hip_mtp.refreshMtpCacheFromSnaps(self, slot, start_pos, accepted_ids);
    }
    pub fn runSingleMtpRound(self: *HipEngine, slot: usize, committed_token: u32, pos: u32, mtp_pos: u32, depth: usize, temperature: f32, top_k: u32, top_p: f32, min_p: f32, rng: ?*std.Random.DefaultPrng) !hip_mtp.MtpVerifyResult {
        return hip_mtp.runSingleMtpRound(self, slot, committed_token, pos, mtp_pos, depth, temperature, top_k, top_p, min_p, rng);
    }
    pub fn forwardBatchDecode(self: *HipEngine, items: []const hip_batch.BatchItem, out_tokens: []u32) !void {
        return hip_batch.forwardBatchDecode(self, items, out_tokens);
    }
};

fn freeMoeHost(a: Allocator, moe: *const types.MoeWeights) void {
    inline for (.{ moe.exl3.host_w1_ptrs, moe.exl3.host_w1_k2, moe.exl3.host_w2_ptrs, moe.exl3.host_w2_k2, moe.exl3.global_w1_k2, moe.exl3.global_w2_k2, moe.host_router_biases }) |s| {
        if (s.len > 0) a.free(s);
    }
}
