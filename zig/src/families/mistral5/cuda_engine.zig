//! High-performance Mistral 5 (NemoChonk) CUDA inference engine for GB10 (sm_121):
//!   - Load-time FP8 E4M3 row-wise quantization of all dense/attention/shared/latent/lm_head linears
//!   - Native packed MXFP4 (OCP E2M1 + E8M0) 512-expert Shortcut Latent MoE
//!   - Full 44-layer CUDA Graph capture (prefill-step & decode-step graphs)
const std = @import("std");
const config_mod = @import("config.zig");
const cuda_api = @import("cuda_api.zig");
const Allocator = std.mem.Allocator;
const Cuda = cuda_api.Cuda;
const CUdeviceptr = cuda_api.CUdeviceptr;
const CUfunction = cuda_api.CUfunction;
const CUstream = cuda_api.CUstream;

pub const Fp8Linear = struct {
    w: CUdeviceptr = 0, // [N, K] fp8_e4m3 (u8)
    scale: CUdeviceptr = 0, // [N] f32
};

pub const Kernels = struct {
    mod: cuda_api.CUmodule,
    embed_init_indirect: CUfunction,
    wide_read_rms_norm: CUfunction,
    wide_write: CUfunction,
    rms_norm: CUfunction,
    layer_norm: CUfunction,
    clamped_relu2: CUfunction,
    gdp_conv1d_silu: CUfunction,
    gdp_log_decay: CUfunction,
    gdp_decode: CUfunction,
    gdp_gated_rms_norm: CUfunction,
    quantize_bf16_to_fp8: CUfunction,
    fp8_gemv: CUfunction,
    bf16_gemv: CUfunction,
    bf16_gemv_f32out: CUfunction,
    router_topk: CUfunction,
    mxfp4_moe_w1_relu2: CUfunction,
    mxfp4_moe_w2_accum: CUfunction,
    kv_write_indirect: CUfunction,
    sparse_mqa_decode_indirect: CUfunction,
    add_bf16: CUfunction,
    argmax_bf16: CUfunction,

    pub fn load(c: *const Cuda, cubin: []const u8) !Kernels {
        const mod = try c.loadModule(cubin);
        return .{
            .mod = mod,
            .embed_init_indirect = try c.getFn(mod, "tf_ml5_embed_init_indirect"),
            .wide_read_rms_norm = try c.getFn(mod, "tf_ml5_wide_read_rms_norm"),
            .wide_write = try c.getFn(mod, "tf_ml5_wide_write"),
            .rms_norm = try c.getFn(mod, "tf_ml5_rms_norm"),
            .layer_norm = try c.getFn(mod, "tf_ml5_layer_norm"),
            .clamped_relu2 = try c.getFn(mod, "tf_ml5_clamped_relu2"),
            .gdp_conv1d_silu = try c.getFn(mod, "tf_ml5_gdp_conv1d_silu"),
            .gdp_log_decay = try c.getFn(mod, "tf_ml5_gdp_log_decay"),
            .gdp_decode = try c.getFn(mod, "tf_ml5_gdp_decode"),
            .gdp_gated_rms_norm = try c.getFn(mod, "tf_ml5_gdp_gated_rms_norm"),
            .quantize_bf16_to_fp8 = try c.getFn(mod, "tf_ml5_quantize_bf16_to_fp8"),
            .fp8_gemv = try c.getFn(mod, "tf_ml5_fp8_gemv"),
            .bf16_gemv = try c.getFn(mod, "tf_ml5_bf16_gemv"),
            .bf16_gemv_f32out = try c.getFn(mod, "tf_ml5_bf16_gemv_f32out"),
            .router_topk = try c.getFn(mod, "tf_ml5_router_topk"),
            .mxfp4_moe_w1_relu2 = try c.getFn(mod, "tf_ml5_mxfp4_moe_w1_relu2"),
            .mxfp4_moe_w2_accum = try c.getFn(mod, "tf_ml5_mxfp4_moe_w2_accum"),
            .kv_write_indirect = try c.getFn(mod, "tf_ml5_kv_write_indirect"),
            .sparse_mqa_decode_indirect = try c.getFn(mod, "tf_ml5_sparse_mqa_decode_indirect"),
            .add_bf16 = try c.getFn(mod, "tf_ml5_add_bf16"),
            .argmax_bf16 = try c.getFn(mod, "tf_ml5_argmax_bf16"),
        };
    }
};

pub const WideConnWeights = struct {
    read_logit: CUdeviceptr = 0,
    write_logit: CUdeviceptr = 0,
    retention_logit: CUdeviceptr = 0,
};

pub const GdpWeights = struct {
    wq: Fp8Linear = .{},
    wk: Fp8Linear = .{},
    wv: Fp8Linear = .{},
    wo_gate: Fp8Linear = .{},
    wo: Fp8Linear = .{},
    w_decay: CUdeviceptr = 0,
    w_beta: CUdeviceptr = 0,
    q_conv1d: CUdeviceptr = 0,
    k_conv1d: CUdeviceptr = 0,
    v_conv1d: CUdeviceptr = 0,
    a_log: CUdeviceptr = 0,
    dt_bias: CUdeviceptr = 0,
    o_norm: CUdeviceptr = 0,
};

pub const SparseMqaWeights = struct {
    wq: Fp8Linear = .{},
    wk: Fp8Linear = .{},
    wv: Fp8Linear = .{},
    wo: Fp8Linear = .{},
    idx_q_norm_w: CUdeviceptr = 0,
    idx_q_norm_b: CUdeviceptr = 0,
    idx_wq_b: Fp8Linear = .{},
    idx_wk: CUdeviceptr = 0,
    idx_k_norm_w: CUdeviceptr = 0,
    idx_k_norm_b: CUdeviceptr = 0,
    idx_weights_proj: CUdeviceptr = 0,
};

pub const DenseFfnWeights = struct {
    w1: Fp8Linear = .{},
    w2: Fp8Linear = .{},
};

pub const MoeWeights = struct {
    shortcut_read_logit: CUdeviceptr = 0,
    shortcut_pre_norm: CUdeviceptr = 0,
    gate: CUdeviceptr = 0,
    router_biases: CUdeviceptr = 0,
    down_proj: Fp8Linear = .{},
    expert_norm: CUdeviceptr = 0,
    up_proj: Fp8Linear = .{},
    shared_w1: Fp8Linear = .{},
    shared_w2: Fp8Linear = .{},
    w1_codes: CUdeviceptr = 0,
    w1_scales: CUdeviceptr = 0,
    w2_codes: CUdeviceptr = 0,
    w2_scales: CUdeviceptr = 0,
};

pub const LayerWeights = struct {
    spec: config_mod.LayerSpec,
    attn_norm: CUdeviceptr = 0,
    attn_conn: WideConnWeights = .{},
    gdp: GdpWeights = .{},
    mqa: SparseMqaWeights = .{},
    ffn_norm: CUdeviceptr = 0,
    ffn_conn: WideConnWeights = .{},
    dense_ffn: DenseFfnWeights = .{},
    moe: MoeWeights = .{},
    gdp_state_idx: usize = 0,
    mqa_state_idx: usize = 0,
};

pub const GdpState = struct {
    s_mat: CUdeviceptr = 0,
    q_conv: CUdeviceptr = 0,
    k_conv: CUdeviceptr = 0,
    v_conv: CUdeviceptr = 0,
};

pub const MqaCache = struct {
    k_cache: CUdeviceptr = 0,
    v_cache: CUdeviceptr = 0,
    k_idx_cache: CUdeviceptr = 0,
};

pub const Engine = struct {
    a: Allocator,
    cuda: Cuda,
    stream: CUstream,
    k: Kernels,
    cfg: config_mod.Config,
    max_seq: u32,

    // CUDA Graphs for zero-overhead single-submission forward steps
    decode_graph: ?cuda_api.CUgraphExec = null,
    prefill_graph: ?cuda_api.CUgraphExec = null,

    // Global weights
    tok_embeddings: CUdeviceptr = 0,
    readout_logit: CUdeviceptr = 0,
    final_norm: CUdeviceptr = 0,
    lm_head: Fp8Linear = .{},

    layers: []LayerWeights,
    gdp_states: []GdpState,
    mqa_caches: []MqaCache,
    allocs: std.ArrayList(CUdeviceptr) = .empty,

    // Step metadata [token_id, pos] in GPU memory for CUDA Graphs
    d_step_meta: CUdeviceptr = 0,

    // Scratch buffers
    streams: CUdeviceptr = 0,
    norm_buf: CUdeviceptr = 0,
    shortcut_buf: CUdeviceptr = 0,
    mixer_out: CUdeviceptr = 0,
    ffn_in: CUdeviceptr = 0,
    ffn_out: CUdeviceptr = 0,
    shared_out: CUdeviceptr = 0,
    routed_out: CUdeviceptr = 0,
    dense_inter: CUdeviceptr = 0,
    gdp_q: CUdeviceptr = 0,
    gdp_k: CUdeviceptr = 0,
    gdp_v: CUdeviceptr = 0,
    gdp_q_c: CUdeviceptr = 0,
    gdp_k_c: CUdeviceptr = 0,
    gdp_v_c: CUdeviceptr = 0,
    gdp_gate: CUdeviceptr = 0,
    gdp_decay_logit: CUdeviceptr = 0,
    gdp_beta_logit: CUdeviceptr = 0,
    gdp_g: CUdeviceptr = 0,
    gdp_out: CUdeviceptr = 0,
    gdp_norm_out: CUdeviceptr = 0,
    mqa_q: CUdeviceptr = 0,
    mqa_k: CUdeviceptr = 0,
    mqa_v: CUdeviceptr = 0,
    mqa_out: CUdeviceptr = 0,
    idx_k_raw: CUdeviceptr = 0,
    idx_k: CUdeviceptr = 0,
    router_logits: CUdeviceptr = 0,
    top_ids: CUdeviceptr = 0,
    top_weights: CUdeviceptr = 0,
    latent_in: CUdeviceptr = 0,
    moe_inter: CUdeviceptr = 0,
    latent_out: CUdeviceptr = 0,
    latent_norm: CUdeviceptr = 0,
    logits_buf: CUdeviceptr = 0,
    argmax_buf: CUdeviceptr = 0,

    fn trackAlloc(self: *Engine, bytes: usize) !CUdeviceptr {
        const ptr = try self.cuda.alloc(bytes);
        errdefer self.cuda.free(ptr);
        try self.allocs.append(self.a, ptr);
        return ptr;
    }

    pub fn load(io: std.Io, a: Allocator, dir: []const u8, cubin_path: []const u8, max_seq: u32) !Engine {
        var cfg = try config_mod.Config.load(io, a, dir);
        errdefer cfg.deinit(a);

        var cuda = try Cuda.init(0);
        errdefer cuda.deinit();
        const stream = try cuda.createStream();

        const cubin = try std.Io.Dir.cwd().readFileAlloc(io, cubin_path, a, .limited(16 << 20));
        defer a.free(cubin);
        const kernels = try Kernels.load(&cuda, cubin);

        const layers = try a.alloc(LayerWeights, cfg.layers.len);
        errdefer a.free(layers);
        var n_gdp: usize = 0;
        var n_mqa: usize = 0;
        for (cfg.layers, 0..) |spec, i| {
            layers[i] = .{ .spec = spec };
            if (spec.mixer == .gdp) {
                layers[i].gdp_state_idx = n_gdp;
                n_gdp += 1;
            } else if (spec.mixer == .sparse_mqa) {
                layers[i].mqa_state_idx = n_mqa;
                n_mqa += 1;
            }
        }

        const gdp_states = try a.alloc(GdpState, n_gdp);
        errdefer a.free(gdp_states);
        const mqa_caches = try a.alloc(MqaCache, n_mqa);
        errdefer a.free(mqa_caches);

        var self = Engine{
            .a = a,
            .cuda = cuda,
            .stream = stream,
            .k = kernels,
            .cfg = cfg,
            .max_seq = max_seq,
            .layers = layers,
            .gdp_states = gdp_states,
            .mqa_caches = mqa_caches,
        };
        errdefer self.deinit();

        const E: usize = cfg.moe.num_experts;
        const hidden_e: usize = cfg.moe.expert_hidden_dim;
        const latent: usize = cfg.moe.expert_latent_dim;
        for (self.layers) |*l| {
            if (l.spec.ffn == .moe) {
                l.moe.w1_codes = try self.trackAlloc(E * hidden_e * (latent / 2));
                l.moe.w1_scales = try self.trackAlloc(E * hidden_e * (latent / 32));
                l.moe.w2_codes = try self.trackAlloc(E * latent * (hidden_e / 2));
                l.moe.w2_scales = try self.trackAlloc(E * latent * (hidden_e / 32));
            }
        }

        try self.loadShards(io, dir);

        const q_dim: usize = cfg.gdp.n_qk_heads * cfg.gdp.qk_head_dim;
        const k_dim: usize = q_dim * cfg.gdp.num_householder;
        const v_dim: usize = cfg.gdp.n_v_heads * cfg.gdp.v_head_dim * cfg.gdp.num_householder;
        for (self.gdp_states) |*st| {
            st.s_mat = try self.trackAlloc(@as(usize, cfg.gdp.n_qk_heads) * cfg.gdp.qk_head_dim * cfg.gdp.v_head_dim * 4);
            st.q_conv = try self.trackAlloc(q_dim * 3 * 2);
            st.k_conv = try self.trackAlloc(k_dim * 3 * 2);
            st.v_conv = try self.trackAlloc(v_dim * 3 * 2);
        }
        for (self.mqa_caches) |*mc| {
            mc.k_cache = try self.trackAlloc(@as(usize, max_seq) * cfg.head_dim * 2);
            mc.v_cache = try self.trackAlloc(@as(usize, max_seq) * cfg.head_dim * 2);
            mc.k_idx_cache = try self.trackAlloc(@as(usize, max_seq) * cfg.dsa.head_dim * 2);
        }

        const dim: usize = cfg.dim;
        self.d_step_meta = try self.trackAlloc(8);
        self.streams = try self.trackAlloc(cfg.wide_residual.num_residuals * dim * 4);
        self.norm_buf = try self.trackAlloc(dim * 2);
        self.shortcut_buf = try self.trackAlloc(dim * 2);
        self.mixer_out = try self.trackAlloc(dim * 2);
        self.ffn_in = try self.trackAlloc(dim * 2);
        self.ffn_out = try self.trackAlloc(dim * 2);
        self.shared_out = try self.trackAlloc(dim * 2);
        self.routed_out = try self.trackAlloc(dim * 2);
        self.dense_inter = try self.trackAlloc(@as(usize, cfg.hidden_dim) * 2);

        self.gdp_q = try self.trackAlloc(q_dim * 2);
        self.gdp_k = try self.trackAlloc(k_dim * 2);
        self.gdp_v = try self.trackAlloc(v_dim * 2);
        self.gdp_q_c = try self.trackAlloc(q_dim * 2);
        self.gdp_k_c = try self.trackAlloc(k_dim * 2);
        self.gdp_v_c = try self.trackAlloc(v_dim * 2);
        const o_dim: usize = cfg.gdp.n_v_heads * cfg.gdp.v_head_dim;
        self.gdp_gate = try self.trackAlloc(o_dim * 2);
        self.gdp_decay_logit = try self.trackAlloc(cfg.gdp.n_v_heads * 2);
        self.gdp_beta_logit = try self.trackAlloc(cfg.gdp.n_v_heads * cfg.gdp.num_householder * 2);
        self.gdp_g = try self.trackAlloc(cfg.gdp.n_v_heads * 4);
        self.gdp_out = try self.trackAlloc(o_dim * 2);
        self.gdp_norm_out = try self.trackAlloc(o_dim * 2);

        self.mqa_q = try self.trackAlloc(@as(usize, cfg.n_heads) * cfg.head_dim * 2);
        self.mqa_k = try self.trackAlloc(@as(usize, cfg.head_dim) * 2);
        self.mqa_v = try self.trackAlloc(@as(usize, cfg.head_dim) * 2);
        self.mqa_out = try self.trackAlloc(@as(usize, cfg.n_heads) * cfg.head_dim * 2);
        self.idx_k_raw = try self.trackAlloc(@as(usize, cfg.dsa.head_dim) * 2);
        self.idx_k = try self.trackAlloc(@as(usize, cfg.dsa.head_dim) * 2);

        self.router_logits = try self.trackAlloc(E * 4);
        self.top_ids = try self.trackAlloc(16 * 4);
        self.top_weights = try self.trackAlloc(16 * 4);
        self.latent_in = try self.trackAlloc(latent * 2);
        self.moe_inter = try self.trackAlloc(@as(usize, cfg.moe.num_experts_per_tok) * hidden_e * 2);
        self.latent_out = try self.trackAlloc(latent * 2);
        self.latent_norm = try self.trackAlloc(latent * 2);

        self.logits_buf = try self.trackAlloc(@as(usize, cfg.vocab_size) * 2);
        self.argmax_buf = try self.trackAlloc(4);

        try self.resetState();
        try self.captureGraphs();
        return self;
    }

    pub fn deinit(self: *Engine) void {
        if (self.decode_graph) |g| _ = self.cuda.cuGraphExecDestroy(g);
        if (self.prefill_graph) |g| _ = self.cuda.cuGraphExecDestroy(g);
        if (self.stream != null) _ = self.cuda.cuStreamDestroy_v2(self.stream);
        for (self.allocs.items) |ptr| self.cuda.free(ptr);
        self.allocs.deinit(self.a);
        self.a.free(self.layers);
        self.a.free(self.gdp_states);
        self.a.free(self.mqa_caches);
        self.cfg.deinit(self.a);
        self.cuda.deinit();
        self.* = undefined;
    }

    pub fn resetState(self: *Engine) !void {
        const q_dim: usize = self.cfg.gdp.n_qk_heads * self.cfg.gdp.qk_head_dim;
        const k_dim: usize = q_dim * self.cfg.gdp.num_householder;
        const v_dim: usize = self.cfg.gdp.n_v_heads * self.cfg.gdp.v_head_dim * self.cfg.gdp.num_householder;
        for (self.gdp_states) |st| {
            try self.cuda.zero(st.s_mat, @as(usize, self.cfg.gdp.n_qk_heads) * self.cfg.gdp.qk_head_dim * self.cfg.gdp.v_head_dim * 4);
            try self.cuda.zero(st.q_conv, q_dim * 3 * 2);
            try self.cuda.zero(st.k_conv, k_dim * 3 * 2);
            try self.cuda.zero(st.v_conv, v_dim * 3 * 2);
        }
    }

    fn captureGraphs(self: *Engine) !void {
        // Capture prefill-step graph (no LM head) and decode-step graph (with LM head + argmax)
        for ([_]bool{ false, true }) |with_logits| {
            try cuda_api.check(self.cuda.cuStreamBeginCapture_v2(self.stream, 0));
            try self.recordStep(with_logits);
            var graph: cuda_api.CUgraph = undefined;
            try cuda_api.check(self.cuda.cuStreamEndCapture(self.stream, &graph));
            defer _ = self.cuda.cuGraphDestroy(graph);
            var exec: cuda_api.CUgraphExec = undefined;
            try cuda_api.check(self.cuda.cuGraphInstantiateWithFlags(&exec, graph, 0));
            if (with_logits) {
                self.decode_graph = exec;
            } else {
                self.prefill_graph = exec;
            }
        }
    }

    fn findLayerByCkpt(self: *Engine, ckpt_idx: usize) ?*LayerWeights {
        for (self.layers) |*l| {
            if (l.spec.ckpt_index == ckpt_idx) return l;
        }
        return null;
    }

    fn loadShards(self: *Engine, io: std.Io, dir: []const u8) !void {
        const idx_path = try std.fs.path.join(self.a, &.{ dir, "consolidated.safetensors.index.json" });
        defer self.a.free(idx_path);
        const idx_text = try std.Io.Dir.cwd().readFileAlloc(io, idx_path, self.a, .limited(64 << 20));
        defer self.a.free(idx_text);

        const parsed = try std.json.parseFromSlice(std.json.Value, self.a, idx_text, .{});
        defer parsed.deinit();
        const wm = parsed.value.object.get("weight_map").?.object;

        var shard_set: std.StringHashMapUnmanaged(void) = .empty;
        defer shard_set.deinit(self.a);
        var it = wm.iterator();
        while (it.next()) |e| {
            if (e.value_ptr.* == .string) try shard_set.put(self.a, e.value_ptr.string, {});
        }

        var stage: []u8 = &.{};
        defer if (stage.len > 0) self.a.free(stage);
        // Reusable GPU BF16 staging buffer for load-time FP8 quantization
        var gpu_stage: CUdeviceptr = 0;
        var gpu_stage_cap: usize = 0;
        defer if (gpu_stage != 0) self.cuda.free(gpu_stage);

        var loaded_tensors: usize = 0;
        var total_gpu_bytes: usize = 0;

        var sit = shard_set.keyIterator();
        while (sit.next()) |shard_name_ptr| {
            const shard_name = shard_name_ptr.*;
            const spath = try std.fs.path.join(self.a, &.{ dir, shard_name });
            defer self.a.free(spath);

            const file = try std.Io.Dir.cwd().openFile(io, spath, .{});
            defer file.close(io);

            var hdr_len_bytes: [8]u8 = undefined;
            if (try file.readPositionalAll(io, &hdr_len_bytes, 0) != 8) return error.BadSafetensors;
            const hdr_len: usize = @intCast(std.mem.readInt(u64, &hdr_len_bytes, .little));
            const hdr_buf = try self.a.alloc(u8, hdr_len);
            defer self.a.free(hdr_buf);
            if (try file.readPositionalAll(io, hdr_buf, 8) != hdr_len) return error.BadSafetensors;

            const data_base: u64 = 8 + hdr_len;
            const hdr_parsed = try std.json.parseFromSlice(std.json.Value, self.a, hdr_buf, .{});
            defer hdr_parsed.deinit();

            var hit = hdr_parsed.value.object.iterator();
            while (hit.next()) |entry| {
                const name = entry.key_ptr.*;
                if (std.mem.eql(u8, name, "__metadata__")) continue;
                const dest = self.resolveTarget(name) orelse continue;

                const obj = entry.value_ptr.object;
                const offs = obj.get("data_offsets").?.array.items;
                const off0: u64 = @intCast(offs[0].integer);
                const off1: u64 = @intCast(offs[1].integer);
                const nbytes: usize = @intCast(off1 - off0);

                if (stage.len < nbytes) {
                    if (stage.len > 0) self.a.free(stage);
                    stage = try self.a.alloc(u8, nbytes);
                }
                if (try file.readPositionalAll(io, stage[0..nbytes], data_base + off0) != nbytes) {
                    return error.ShortRead;
                }

                switch (dest) {
                    .alloc_into => |slot_ptr| {
                        const gpu = try self.trackAlloc(nbytes);
                        try self.cuda.htod(gpu, stage[0..nbytes]);
                        slot_ptr.* = gpu;
                        total_gpu_bytes += nbytes;
                    },
                    .copy_at => |dst_ptr| {
                        try self.cuda.htod(dst_ptr, stage[0..nbytes]);
                        total_gpu_bytes += nbytes;
                    },
                    .quant_fp8 => |lin_ptr| {
                        const shape = obj.get("shape").?.array.items;
                        const N: i32 = @intCast(shape[0].integer);
                        const K: i32 = @intCast(shape[1].integer);
                        if (gpu_stage_cap < nbytes) {
                            if (gpu_stage != 0) self.cuda.free(gpu_stage);
                            gpu_stage = try self.cuda.alloc(nbytes);
                            gpu_stage_cap = nbytes;
                        }
                        try self.cuda.htod(gpu_stage, stage[0..nbytes]);
                        const fp8_bytes: usize = @as(usize, @intCast(N)) * @as(usize, @intCast(K));
                        const scale_bytes: usize = @as(usize, @intCast(N)) * 4;
                        lin_ptr.w = try self.trackAlloc(fp8_bytes);
                        lin_ptr.scale = try self.trackAlloc(scale_bytes);
                        var p_src = gpu_stage;
                        var p_dst = lin_ptr.w;
                        var p_sc = lin_ptr.scale;
                        var pn = N;
                        var pk = K;
                        var args = [_]?*anyopaque{ &p_src, &p_dst, &p_sc, &pn, &pk };
                        try self.cuda.launch(self.k.quantize_bf16_to_fp8, .{ @intCast(N), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
                        try self.cuda.sync();
                        total_gpu_bytes += fp8_bytes + scale_bytes;
                    },
                }
                loaded_tensors += 1;
            }
            std.debug.print("Loaded shard {s} ({d} tensors, {d:.2} GiB GPU so far)\n", .{
                shard_name,
                loaded_tensors,
                @as(f64, @floatFromInt(total_gpu_bytes)) / (1024.0 * 1024.0 * 1024.0),
            });
        }
    }

    const Target = union(enum) {
        alloc_into: *CUdeviceptr,
        copy_at: CUdeviceptr,
        quant_fp8: *Fp8Linear,
    };

    fn resolveTarget(self: *Engine, name: []const u8) ?Target {
        if (std.mem.eql(u8, name, "tok_embeddings.weight")) return .{ .alloc_into = &self.tok_embeddings };
        if (std.mem.eql(u8, name, "wide_residual_readout.read_logit")) return .{ .alloc_into = &self.readout_logit };
        if (std.mem.eql(u8, name, "norm.weight")) return .{ .alloc_into = &self.final_norm };
        if (std.mem.eql(u8, name, "output.weight")) return .{ .quant_fp8 = &self.lm_head };

        if (!std.mem.startsWith(u8, name, "layers.")) return null;
        const rest = name["layers.".len..];
        const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
        const ckpt_idx = std.fmt.parseInt(usize, rest[0..dot], 10) catch return null;
        const sub = rest[dot + 1 ..];
        const l = self.findLayerByCkpt(ckpt_idx) orelse return null;

        if (std.mem.endsWith(u8, sub, ".qscale_weight")) return null;

        if (std.mem.startsWith(u8, sub, "experts.")) {
            const erest = sub["experts.".len..];
            const edot = std.mem.indexOfScalar(u8, erest, '.') orelse return null;
            const e = std.fmt.parseInt(usize, erest[0..edot], 10) catch return null;
            const esub = erest[edot + 1 ..];
            const hidden_e: usize = self.cfg.moe.expert_hidden_dim;
            const latent: usize = self.cfg.moe.expert_latent_dim;
            if (std.mem.eql(u8, esub, "w1.weight")) return .{ .copy_at = l.moe.w1_codes + e * hidden_e * (latent / 2) };
            if (std.mem.eql(u8, esub, "w1.weight_scale")) return .{ .copy_at = l.moe.w1_scales + e * hidden_e * (latent / 32) };
            if (std.mem.eql(u8, esub, "w2.weight")) return .{ .copy_at = l.moe.w2_codes + e * latent * (hidden_e / 2) };
            if (std.mem.eql(u8, esub, "w2.weight_scale")) return .{ .copy_at = l.moe.w2_scales + e * latent * (hidden_e / 32) };
            return null;
        }

        if (std.mem.eql(u8, sub, "attention_norm.weight")) return .{ .alloc_into = &l.attn_norm };
        if (std.mem.eql(u8, sub, "attention_connection.reader.read_logit")) return .{ .alloc_into = &l.attn_conn.read_logit };
        if (std.mem.eql(u8, sub, "attention_connection.writer.write_logit")) return .{ .alloc_into = &l.attn_conn.write_logit };
        if (std.mem.eql(u8, sub, "attention_connection.writer.discount.retention_logit")) return .{ .alloc_into = &l.attn_conn.retention_logit };

        if (l.spec.mixer == .gdp) {
            if (std.mem.eql(u8, sub, "attention.wq.weight")) return .{ .quant_fp8 = &l.gdp.wq };
            if (std.mem.eql(u8, sub, "attention.wk.weight")) return .{ .quant_fp8 = &l.gdp.wk };
            if (std.mem.eql(u8, sub, "attention.wv.weight")) return .{ .quant_fp8 = &l.gdp.wv };
            if (std.mem.eql(u8, sub, "attention.wo_gate.weight")) return .{ .quant_fp8 = &l.gdp.wo_gate };
            if (std.mem.eql(u8, sub, "attention.wo.weight")) return .{ .quant_fp8 = &l.gdp.wo };
            if (std.mem.eql(u8, sub, "attention.w_decay.weight")) return .{ .alloc_into = &l.gdp.w_decay };
            if (std.mem.eql(u8, sub, "attention.w_beta.weight")) return .{ .alloc_into = &l.gdp.w_beta };
            if (std.mem.eql(u8, sub, "attention.q_conv1d.weight")) return .{ .alloc_into = &l.gdp.q_conv1d };
            if (std.mem.eql(u8, sub, "attention.k_conv1d.weight")) return .{ .alloc_into = &l.gdp.k_conv1d };
            if (std.mem.eql(u8, sub, "attention.v_conv1d.weight")) return .{ .alloc_into = &l.gdp.v_conv1d };
            if (std.mem.eql(u8, sub, "attention.decay.A_log")) return .{ .alloc_into = &l.gdp.a_log };
            if (std.mem.eql(u8, sub, "attention.decay.dt_bias")) return .{ .alloc_into = &l.gdp.dt_bias };
            if (std.mem.eql(u8, sub, "attention.o_norm.weight")) return .{ .alloc_into = &l.gdp.o_norm };
        } else if (l.spec.mixer == .sparse_mqa) {
            if (std.mem.eql(u8, sub, "attention.wq.weight")) return .{ .quant_fp8 = &l.mqa.wq };
            if (std.mem.eql(u8, sub, "attention.wk.weight")) return .{ .quant_fp8 = &l.mqa.wk };
            if (std.mem.eql(u8, sub, "attention.wv.weight")) return .{ .quant_fp8 = &l.mqa.wv };
            if (std.mem.eql(u8, sub, "attention.wo.weight")) return .{ .quant_fp8 = &l.mqa.wo };
            if (std.mem.eql(u8, sub, "attention.indexer.q_input_norm.weight")) return .{ .alloc_into = &l.mqa.idx_q_norm_w };
            if (std.mem.eql(u8, sub, "attention.indexer.q_input_norm.bias")) return .{ .alloc_into = &l.mqa.idx_q_norm_b };
            if (std.mem.eql(u8, sub, "attention.indexer.wq_b.weight")) return .{ .quant_fp8 = &l.mqa.idx_wq_b };
            if (std.mem.eql(u8, sub, "attention.indexer.wk.weight")) return .{ .alloc_into = &l.mqa.idx_wk };
            if (std.mem.eql(u8, sub, "attention.indexer.k_norm.weight")) return .{ .alloc_into = &l.mqa.idx_k_norm_w };
            if (std.mem.eql(u8, sub, "attention.indexer.k_norm.bias")) return .{ .alloc_into = &l.mqa.idx_k_norm_b };
            if (std.mem.eql(u8, sub, "attention.indexer.weights_proj.weight")) return .{ .alloc_into = &l.mqa.idx_weights_proj };
        }

        if (std.mem.eql(u8, sub, "ffn_norm.weight")) return .{ .alloc_into = &l.ffn_norm };
        if (std.mem.eql(u8, sub, "ffn_connection.reader.read_logit")) return .{ .alloc_into = &l.ffn_conn.read_logit };
        if (std.mem.eql(u8, sub, "ffn_connection.writer.write_logit")) return .{ .alloc_into = &l.ffn_conn.write_logit };
        if (std.mem.eql(u8, sub, "ffn_connection.writer.discount.retention_logit")) return .{ .alloc_into = &l.ffn_conn.retention_logit };

        if (l.spec.ffn == .dense_ffn) {
            if (std.mem.eql(u8, sub, "ffn.ffn.w1.weight")) return .{ .quant_fp8 = &l.dense_ffn.w1 };
            if (std.mem.eql(u8, sub, "ffn.ffn.w2.weight")) return .{ .quant_fp8 = &l.dense_ffn.w2 };
        } else if (l.spec.ffn == .moe) {
            if (std.mem.eql(u8, sub, "shortcut_moe_reader.read_logit")) return .{ .alloc_into = &l.moe.shortcut_read_logit };
            if (std.mem.eql(u8, sub, "shortcut_moe_pre_norm.weight")) return .{ .alloc_into = &l.moe.shortcut_pre_norm };
            if (std.mem.eql(u8, sub, "gate.weight")) return .{ .alloc_into = &l.moe.gate };
            if (std.mem.eql(u8, sub, "router_biases")) return .{ .alloc_into = &l.moe.router_biases };
            if (std.mem.eql(u8, sub, "routed_expert_down_proj.weight")) return .{ .quant_fp8 = &l.moe.down_proj };
            if (std.mem.eql(u8, sub, "routed_expert_norm.weight")) return .{ .alloc_into = &l.moe.expert_norm };
            if (std.mem.eql(u8, sub, "routed_expert_up_proj.weight")) return .{ .quant_fp8 = &l.moe.up_proj };
            if (std.mem.eql(u8, sub, "shared_experts.w1.weight")) return .{ .quant_fp8 = &l.moe.shared_w1 };
            if (std.mem.eql(u8, sub, "shared_experts.w2.weight")) return .{ .quant_fp8 = &l.moe.shared_w2 };
        }
        return null;
    }

    // --- Stream-bound kernel launch helpers (for CUDA Graph capture) ---

    fn gemvFp8(self: *const Engine, lin: Fp8Linear, x: CUdeviceptr, y: CUdeviceptr, N: i32, K: i32) !void {
        var pw = lin.w;
        var psc = lin.scale;
        var px = x;
        var py = y;
        var pn = N;
        var pk = K;
        var args = [_]?*anyopaque{ &pw, &psc, &px, &py, &pn, &pk };
        const grid_x: u32 = @intCast(@divTrunc(N + 3, 4));
        try self.cuda.launchOn(self.stream, self.k.fp8_gemv, .{ grid_x, 1, 1 }, .{ 128, 1, 1 }, 0, &args);
    }

    fn gemvBf16(self: *const Engine, w: CUdeviceptr, x: CUdeviceptr, y: CUdeviceptr, N: i32, K: i32) !void {
        var pw = w;
        var px = x;
        var py = y;
        var pn = N;
        var pk = K;
        var args = [_]?*anyopaque{ &pw, &px, &py, &pn, &pk };
        const grid_x: u32 = @intCast(@divTrunc(N + 3, 4));
        try self.cuda.launchOn(self.stream, self.k.bf16_gemv, .{ grid_x, 1, 1 }, .{ 128, 1, 1 }, 0, &args);
    }

    fn gemvF32(self: *const Engine, w: CUdeviceptr, x: CUdeviceptr, y: CUdeviceptr, N: i32, K: i32) !void {
        var pw = w;
        var px = x;
        var py = y;
        var pn = N;
        var pk = K;
        var args = [_]?*anyopaque{ &pw, &px, &py, &pn, &pk };
        const grid_x: u32 = @intCast(@divTrunc(N + 3, 4));
        try self.cuda.launchOn(self.stream, self.k.bf16_gemv_f32out, .{ grid_x, 1, 1 }, .{ 128, 1, 1 }, 0, &args);
    }

    fn wideReadNorm(self: *const Engine, read_logit: CUdeviceptr, norm_w: CUdeviceptr, out: CUdeviceptr) !void {
        var p_st = self.streams;
        var p_rl = read_logit;
        var p_nw = norm_w;
        var p_out = out;
        var rows: i32 = 1;
        var num_res: i32 = @intCast(self.cfg.wide_residual.num_residuals);
        var dim: i32 = @intCast(self.cfg.dim);
        var eps: f32 = self.cfg.norm_eps;
        var args = [_]?*anyopaque{ &p_st, &p_rl, &p_nw, &p_out, &rows, &num_res, &dim, &eps };
        const smem: u32 = (self.cfg.dim + 256) * 4;
        try self.cuda.launchOn(self.stream, self.k.wide_read_rms_norm, .{ 1, 1, 1 }, .{ 256, 1, 1 }, smem, &args);
    }

    fn wideWrite(self: *const Engine, update: CUdeviceptr, conn: WideConnWeights) !void {
        var p_st = self.streams;
        var p_up = update;
        var p_wl = conn.write_logit;
        var p_rl = conn.retention_logit;
        var rows: i32 = 1;
        var num_res: i32 = @intCast(self.cfg.wide_residual.num_residuals);
        var dim: i32 = @intCast(self.cfg.dim);
        var mf: f32 = self.cfg.wide_residual.max_forget;
        var args = [_]?*anyopaque{ &p_st, &p_up, &p_wl, &p_rl, &rows, &num_res, &dim, &mf };
        const grid_x: u32 = (self.cfg.dim + 255) / 256;
        try self.cuda.launchOn(self.stream, self.k.wide_write, .{ grid_x, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }

    fn conv1dSilu(self: *const Engine, x: CUdeviceptr, state: CUdeviceptr, w: CUdeviceptr, out: CUdeviceptr, C: i32) !void {
        var px = x;
        var ps = state;
        var pw = w;
        var po = out;
        var pc = C;
        var args = [_]?*anyopaque{ &px, &ps, &pw, &po, &pc };
        const grid_x: u32 = @intCast(@divTrunc(C + 255, 256));
        try self.cuda.launchOn(self.stream, self.k.gdp_conv1d_silu, .{ grid_x, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }

    fn clampedRelu2(self: *const Engine, x: CUdeviceptr, out: CUdeviceptr, n: i64) !void {
        var px = x;
        var po = out;
        var pn = n;
        var sc: f32 = self.cfg.squared_relu_tanh_clamp_scale;
        var inv: f32 = 1.0 / sc;
        var args = [_]?*anyopaque{ &px, &po, &pn, &sc, &inv };
        const grid_x: u32 = @intCast(@divTrunc(n + 255, 256));
        try self.cuda.launchOn(self.stream, self.k.clamped_relu2, .{ grid_x, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }

    fn recordStep(self: *Engine, compute_logits: bool) !void {
        const dim: i32 = @intCast(self.cfg.dim);

        {
            var p_emb = self.tok_embeddings;
            var p_st = self.streams;
            var p_meta = self.d_step_meta;
            var nres: i32 = @intCast(self.cfg.wide_residual.num_residuals);
            var d = dim;
            var args = [_]?*anyopaque{ &p_emb, &p_st, &p_meta, &nres, &d };
            try self.cuda.launchOn(self.stream, self.k.embed_init_indirect, .{ (self.cfg.dim + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        }

        for (self.layers) |*l| {
            if (l.spec.ffn == .moe) {
                try self.wideReadNorm(l.moe.shortcut_read_logit, l.moe.shortcut_pre_norm, self.shortcut_buf);
            }

            if (l.spec.mixer) |mixer| {
                try self.wideReadNorm(l.attn_conn.read_logit, l.attn_norm, self.norm_buf);
                switch (mixer) {
                    .gdp => {
                        const g = &l.gdp;
                        const st = &self.gdp_states[l.gdp_state_idx];
                        const q_dim: i32 = @intCast(self.cfg.gdp.n_qk_heads * self.cfg.gdp.qk_head_dim);
                        const k_dim: i32 = q_dim * @as(i32, @intCast(self.cfg.gdp.num_householder));
                        const v_dim: i32 = @intCast(self.cfg.gdp.n_v_heads * self.cfg.gdp.v_head_dim * self.cfg.gdp.num_householder);
                        const o_dim: i32 = @intCast(self.cfg.gdp.n_v_heads * self.cfg.gdp.v_head_dim);
                        const nh: i32 = @intCast(self.cfg.gdp.n_v_heads);
                        const nb: i32 = nh * @as(i32, @intCast(self.cfg.gdp.num_householder));

                        try self.gemvFp8(g.wq, self.norm_buf, self.gdp_q, q_dim, dim);
                        try self.gemvFp8(g.wk, self.norm_buf, self.gdp_k, k_dim, dim);
                        try self.gemvFp8(g.wv, self.norm_buf, self.gdp_v, v_dim, dim);
                        try self.gemvFp8(g.wo_gate, self.norm_buf, self.gdp_gate, o_dim, dim);
                        try self.gemvBf16(g.w_decay, self.norm_buf, self.gdp_decay_logit, nh, dim);
                        try self.gemvBf16(g.w_beta, self.norm_buf, self.gdp_beta_logit, nb, dim);

                        try self.conv1dSilu(self.gdp_q, st.q_conv, g.q_conv1d, self.gdp_q_c, q_dim);
                        try self.conv1dSilu(self.gdp_k, st.k_conv, g.k_conv1d, self.gdp_k_c, k_dim);
                        try self.conv1dSilu(self.gdp_v, st.v_conv, g.v_conv1d, self.gdp_v_c, v_dim);

                        {
                            var pd = self.gdp_decay_logit;
                            var pa = g.a_log;
                            var pb = g.dt_bias;
                            var pg = self.gdp_g;
                            var pnh = nh;
                            var args = [_]?*anyopaque{ &pd, &pa, &pb, &pg, &pnh };
                            try self.cuda.launchOn(self.stream, self.k.gdp_log_decay, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, &args);
                        }
                        {
                            var ps = st.s_mat;
                            var pq = self.gdp_q_c;
                            var pk = self.gdp_k_c;
                            var pv = self.gdp_v_c;
                            var pg = self.gdp_g;
                            var pbl = self.gdp_beta_logit;
                            var po = self.gdp_out;
                            var pnh: i32 = @intCast(self.cfg.gdp.n_qk_heads);
                            var pqk: i32 = @intCast(self.cfg.gdp.qk_head_dim);
                            var pvd: i32 = @intCast(self.cfg.gdp.v_head_dim);
                            var phh: i32 = @intCast(self.cfg.gdp.num_householder);
                            var args = [_]?*anyopaque{ &ps, &pq, &pk, &pv, &pg, &pbl, &po, &pnh, &pqk, &pvd, &phh };
                            const smem: u32 = ((1 + self.cfg.gdp.num_householder) * self.cfg.gdp.qk_head_dim + self.cfg.gdp.v_head_dim) * 4;
                            try self.cuda.launchOn(self.stream, self.k.gdp_decode, .{ self.cfg.gdp.n_qk_heads, 1, 1 }, .{ self.cfg.gdp.v_head_dim, 1, 1 }, smem, &args);
                        }
                        {
                            var px = self.gdp_out;
                            var pgate = self.gdp_gate;
                            var pw = g.o_norm;
                            var po = self.gdp_norm_out;
                            var png: i32 = @intCast(self.cfg.gdp.n_v_heads);
                            var pgs: i32 = @intCast(self.cfg.gdp.v_head_dim);
                            var peps: f32 = self.cfg.norm_eps;
                            var args = [_]?*anyopaque{ &px, &pgate, &pw, &po, &png, &pgs, &peps };
                            const smem: u32 = 2 * self.cfg.gdp.v_head_dim * 4;
                            try self.cuda.launchOn(self.stream, self.k.gdp_gated_rms_norm, .{ self.cfg.gdp.n_v_heads, 1, 1 }, .{ self.cfg.gdp.v_head_dim, 1, 1 }, smem, &args);
                        }
                        try self.gemvFp8(g.wo, self.gdp_norm_out, self.mixer_out, dim, o_dim);
                    },
                    .sparse_mqa => {
                        const m = &l.mqa;
                        const mc = &self.mqa_caches[l.mqa_state_idx];
                        const q_total: i32 = @intCast(self.cfg.n_heads * self.cfg.head_dim);
                        const hd: i32 = @intCast(self.cfg.head_dim);
                        const idx_d: i32 = @intCast(self.cfg.dsa.head_dim);

                        try self.gemvFp8(m.wq, self.norm_buf, self.mqa_q, q_total, dim);
                        try self.gemvFp8(m.wk, self.norm_buf, self.mqa_k, hd, dim);
                        try self.gemvFp8(m.wv, self.norm_buf, self.mqa_v, hd, dim);

                        try self.gemvBf16(m.idx_wk, self.norm_buf, self.idx_k_raw, idx_d, dim);
                        {
                            var px = self.idx_k_raw;
                            var pw = m.idx_k_norm_w;
                            var pb = m.idx_k_norm_b;
                            var po = self.idx_k;
                            var rows: i32 = 1;
                            var pd = idx_d;
                            var peps: f32 = self.cfg.dsa.norm_eps;
                            var args = [_]?*anyopaque{ &px, &pw, &pb, &po, &rows, &pd, &peps };
                            try self.cuda.launchOn(self.stream, self.k.layer_norm, .{ 1, 1, 1 }, .{ 128, 1, 1 }, 2 * 128 * 4, &args);
                        }
                        {
                            var pk = self.mqa_k;
                            var pv = self.mqa_v;
                            var pki = self.idx_k;
                            var pkc = mc.k_cache;
                            var pvc = mc.v_cache;
                            var pkic = mc.k_idx_cache;
                            var pmeta = self.d_step_meta;
                            var phd = hd;
                            var pid = idx_d;
                            var args = [_]?*anyopaque{ &pk, &pv, &pki, &pkc, &pvc, &pkic, &pmeta, &phd, &pid };
                            try self.cuda.launchOn(self.stream, self.k.kv_write_indirect, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
                        }
                        {
                            var pq = self.mqa_q;
                            var pkc = mc.k_cache;
                            var pvc = mc.v_cache;
                            var po = self.mqa_out;
                            var pmeta = self.d_step_meta;
                            var pnh: i32 = @intCast(self.cfg.n_heads);
                            var phd = hd;
                            var pscale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.cfg.head_dim)));
                            var args = [_]?*anyopaque{ &pq, &pkc, &pvc, &po, &pmeta, &pnh, &phd, &pscale };
                            try self.cuda.launchOn(self.stream, self.k.sparse_mqa_decode_indirect, .{ self.cfg.n_heads, 1, 1 }, .{ self.cfg.head_dim, 1, 1 }, self.cfg.head_dim * 4, &args);
                        }
                        try self.gemvFp8(m.wo, self.mqa_out, self.mixer_out, dim, q_total);
                    },
                    else => {},
                }
                try self.wideWrite(self.mixer_out, l.attn_conn);
            }

            if (l.spec.ffn) |ffn| {
                try self.wideReadNorm(l.ffn_conn.read_logit, l.ffn_norm, self.ffn_in);
                switch (ffn) {
                    .dense_ffn => {
                        const inter: i32 = @intCast(self.cfg.hidden_dim);
                        try self.gemvFp8(l.dense_ffn.w1, self.ffn_in, self.dense_inter, inter, dim);
                        try self.clampedRelu2(self.dense_inter, self.dense_inter, inter);
                        try self.gemvFp8(l.dense_ffn.w2, self.dense_inter, self.ffn_out, dim, inter);
                    },
                    .moe => {
                        const m = &l.moe;
                        const E: i32 = @intCast(self.cfg.moe.num_experts);
                        const topk: i32 = @intCast(self.cfg.moe.num_experts_per_tok);
                        const hidden_e: i32 = @intCast(self.cfg.moe.expert_hidden_dim);
                        const latent: i32 = @intCast(self.cfg.moe.expert_latent_dim);

                        try self.gemvFp8(m.shared_w1, self.ffn_in, self.dense_inter, hidden_e, dim);
                        try self.clampedRelu2(self.dense_inter, self.dense_inter, hidden_e);
                        try self.gemvFp8(m.shared_w2, self.dense_inter, self.shared_out, dim, hidden_e);

                        try self.gemvF32(m.gate, self.shortcut_buf, self.router_logits, E, dim);
                        {
                            var pl = self.router_logits;
                            var pb = m.router_biases;
                            var pids = self.top_ids;
                            var pwts = self.top_weights;
                            var rows: i32 = 1;
                            var pe = E;
                            var pk = topk;
                            var psc: f32 = self.cfg.moe.routed_scale;
                            var args = [_]?*anyopaque{ &pl, &pb, &pids, &pwts, &rows, &pe, &pk, &psc };
                            try self.cuda.launchOn(self.stream, self.k.router_topk, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, &args);
                        }

                        try self.gemvFp8(m.down_proj, self.shortcut_buf, self.latent_in, latent, dim);

                        {
                            var px = self.latent_in;
                            var pc = m.w1_codes;
                            var ps = m.w1_scales;
                            var pids = self.top_ids;
                            var po = self.moe_inter;
                            var pn = hidden_e;
                            var pk = latent;
                            var psc: f32 = self.cfg.squared_relu_tanh_clamp_scale;
                            var pinv: f32 = 1.0 / psc;
                            var args = [_]?*anyopaque{ &px, &pc, &ps, &pids, &po, &pn, &pk, &psc, &pinv };
                            const gx: u32 = @intCast(@divTrunc(hidden_e + 3, 4));
                            try self.cuda.launchOn(self.stream, self.k.mxfp4_moe_w1_relu2, .{ gx, @intCast(topk), 1 }, .{ 128, 1, 1 }, 0, &args);
                        }
                        {
                            var px = self.moe_inter;
                            var pc = m.w2_codes;
                            var ps = m.w2_scales;
                            var pids = self.top_ids;
                            var pwts = self.top_weights;
                            var po = self.latent_out;
                            var pn = latent;
                            var pk = hidden_e;
                            var ptk = topk;
                            var args = [_]?*anyopaque{ &px, &pc, &ps, &pids, &pwts, &po, &pn, &pk, &ptk };
                            const gx: u32 = @intCast(@divTrunc(latent + 3, 4));
                            try self.cuda.launchOn(self.stream, self.k.mxfp4_moe_w2_accum, .{ gx, 1, 1 }, .{ 128, 1, 1 }, 0, &args);
                        }
                        {
                            var px = self.latent_out;
                            var pw = m.expert_norm;
                            var po = self.latent_norm;
                            var rows: i32 = 1;
                            var pd = latent;
                            var peps: f32 = self.cfg.norm_eps;
                            var args = [_]?*anyopaque{ &px, &pw, &po, &rows, &pd, &peps };
                            try self.cuda.launchOn(self.stream, self.k.rms_norm, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 256 * 4, &args);
                        }
                        try self.gemvFp8(m.up_proj, self.latent_norm, self.routed_out, dim, latent);
                        {
                            var pa = self.shared_out;
                            var pb = self.routed_out;
                            var po = self.ffn_out;
                            var pn: i64 = dim;
                            var args = [_]?*anyopaque{ &pa, &pb, &po, &pn };
                            try self.cuda.launchOn(self.stream, self.k.add_bf16, .{ (self.cfg.dim + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
                        }
                    },
                    else => {},
                }
                try self.wideWrite(self.ffn_out, l.ffn_conn);
            }
        }

        if (!compute_logits) return;

        try self.wideReadNorm(self.readout_logit, self.final_norm, self.norm_buf);
        const vocab: i32 = @intCast(self.cfg.vocab_size);
        try self.gemvFp8(self.lm_head, self.norm_buf, self.logits_buf, vocab, dim);
        {
            var pl = self.logits_buf;
            var po = self.argmax_buf;
            var pv = vocab;
            var args = [_]?*anyopaque{ &pl, &po, &pv };
            try self.cuda.launchOn(self.stream, self.k.argmax_bf16, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        }
    }

    /// Executes one full 44-layer step via a single CUDA Graph launch!
    pub fn forwardToken(self: *Engine, token_id: u32, pos: u32, compute_logits: bool) !u32 {
        return self.forwardTokenSample(token_id, pos, compute_logits, 0.0, 1.0, null);
    }

    pub fn forwardTokenSample(
        self: *Engine,
        token_id: u32,
        pos: u32,
        compute_logits: bool,
        temperature: f32,
        top_p: f32,
        rng: ?*std.Random.DefaultPrng,
    ) !u32 {
        const meta = [2]i32{ @intCast(token_id), @intCast(pos) };
        try self.cuda.htodAsync(self.d_step_meta, std.mem.asBytes(&meta), self.stream);
        const exec = if (compute_logits) self.decode_graph.? else self.prefill_graph.?;
        try cuda_api.check(self.cuda.cuGraphLaunch(exec, self.stream));
        if (!compute_logits) return 0;

        if (temperature <= 0.0 or rng == null) {
            var next_id: i32 = 0;
            try self.cuda.dtohAsync(std.mem.asBytes(&next_id), self.argmax_buf, self.stream);
            try self.cuda.syncStream(self.stream);
            return @intCast(next_id);
        }

        // Copy BF16 logits [vocab_size] to host for top-k/top-p sampling
        const vocab: usize = self.cfg.vocab_size;
        const raw = try self.a.alloc(u16, vocab);
        defer self.a.free(raw);
        try self.cuda.dtohAsync(std.mem.sliceAsBytes(raw), self.logits_buf, self.stream);
        try self.cuda.syncStream(self.stream);

        return sampleBf16Logits(raw, temperature, top_p, rng.?);
    }
};

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn sampleBf16Logits(raw: []const u16, temperature: f32, top_p: f32, rng: *std.Random.DefaultPrng) u32 {
    // Fast top-64 candidate selection + softmax + nucleus (top-p) sampling
    const K = 64;
    var vals: [K]f32 = @splat(-1e30);
    var ids: [K]u32 = @splat(0);
    for (raw, 0..) |b, i| {
        const v = bf16ToF32(b);
        if (v > vals[K - 1]) {
            var p: usize = K - 1;
            while (p > 0 and v > vals[p - 1]) : (p -= 1) {
                vals[p] = vals[p - 1];
                ids[p] = ids[p - 1];
            }
            vals[p] = v;
            ids[p] = @intCast(i);
        }
    }
    const max_v = vals[0];
    const inv_t = 1.0 / @max(temperature, 1e-5);
    var probs: [K]f32 = undefined;
    var sum: f32 = 0.0;
    for (0..K) |i| {
        const p = @exp((vals[i] - max_v) * inv_t);
        probs[i] = p;
        sum += p;
    }
    if (sum <= 0.0) return ids[0];
    for (0..K) |i| probs[i] /= sum;

    // Apply top_p cutoff
    const clamped_p = std.math.clamp(top_p, 0.01, 1.0);
    var cum: f32 = 0.0;
    var cutoff: usize = K;
    for (0..K) |i| {
        cum += probs[i];
        if (cum >= clamped_p) {
            cutoff = i + 1;
            break;
        }
    }
    var sub_sum: f32 = 0.0;
    for (0..cutoff) |i| sub_sum += probs[i];
    const r = rng.random().float(f32) * sub_sum;
    var acc: f32 = 0.0;
    for (0..cutoff) |i| {
        acc += probs[i];
        if (r <= acc) return ids[i];
    }
    return ids[cutoff - 1];
}
