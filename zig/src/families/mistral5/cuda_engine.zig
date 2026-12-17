//! Mistral 5 CUDA inference engine with FP8 linear quantization, MXFP4 MoE, FP8 KV cache, and CUDA Graphs.
const std = @import("std");
const config_mod = @import("config.zig");
const cuda_api = @import("cuda_api.zig");
const types = @import("cuda_types.zig");
const Allocator = std.mem.Allocator;
const Cuda = cuda_api.Cuda;
const CUdeviceptr = cuda_api.CUdeviceptr;
const CUstream = cuda_api.CUstream;

pub const Fp8Linear = types.Fp8Linear;
pub const Kernels = types.Kernels;
pub const WideConnWeights = types.WideConnWeights;
pub const LayerWeights = types.LayerWeights;
pub const GdpState = types.GdpState;
pub const MqaCache = types.MqaCache;
pub const Slot = types.Slot;

pub const Engine = struct {
    a: Allocator,
    cuda: Cuda,
    stream: CUstream,
    k: Kernels,
    cfg: config_mod.Config,
    max_seq: u32,
    num_slots: u32,

    tok_embeddings: CUdeviceptr = 0,
    readout_logit: CUdeviceptr = 0,
    final_norm: CUdeviceptr = 0,
    lm_head: Fp8Linear = .{},

    layers: []LayerWeights,
    slots: []Slot,
    allocs: std.ArrayList(CUdeviceptr) = .empty,

    d_step_meta: CUdeviceptr = 0,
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

    pub fn trackAlloc(self: *Engine, bytes: usize) !CUdeviceptr {
        const ptr = try self.cuda.alloc(bytes);
        errdefer self.cuda.free(ptr);
        try self.allocs.append(self.a, ptr);
        return ptr;
    }

    pub fn load(io: std.Io, a: Allocator, dir: []const u8, cubin_path: []const u8, max_seq: u32) !Engine {
        return loadWithSlots(io, a, dir, cubin_path, max_seq, 1);
    }

    pub fn loadWithSlots(io: std.Io, a: Allocator, dir: []const u8, cubin_path: []const u8, max_seq: u32, num_slots: u32) !Engine {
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

        const slots = try a.alloc(Slot, num_slots);
        errdefer a.free(slots);
        for (slots) |*sl| {
            sl.* = .{
                .gdp_states = try a.alloc(GdpState, n_gdp),
                .mqa_caches = try a.alloc(MqaCache, n_mqa),
            };
        }

        var self = Engine{
            .a = a,
            .cuda = cuda,
            .stream = stream,
            .k = kernels,
            .cfg = cfg,
            .max_seq = max_seq,
            .num_slots = num_slots,
            .layers = layers,
            .slots = slots,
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

        try types.loadShards(&self, io, dir);
        try types.allocRuntimeBuffers(&self);
        try self.resetState();
        try self.captureGraphs();
        return self;
    }

    pub fn deinit(self: *Engine) void {
        for (self.slots) |sl| {
            if (sl.decode_graph) |g| _ = self.cuda.cuGraphExecDestroy(g);
            if (sl.prefill_graph) |g| _ = self.cuda.cuGraphExecDestroy(g);
            self.a.free(sl.gdp_states);
            self.a.free(sl.mqa_caches);
        }
        self.a.free(self.slots);
        if (self.stream != null) _ = self.cuda.cuStreamDestroy_v2(self.stream);
        for (self.allocs.items) |ptr| self.cuda.free(ptr);
        self.allocs.deinit(self.a);
        self.a.free(self.layers);
        self.cfg.deinit(self.a);
        self.cuda.deinit();
        self.* = undefined;
    }

    pub fn resetState(self: *Engine) !void {
        for (0..self.slots.len) |s| try self.resetSlot(s);
    }

    pub fn resetSlot(self: *Engine, slot: usize) !void {
        const q_dim: usize = self.cfg.gdp.n_qk_heads * self.cfg.gdp.qk_head_dim;
        const k_dim: usize = q_dim * self.cfg.gdp.num_householder;
        const v_dim: usize = self.cfg.gdp.n_v_heads * self.cfg.gdp.v_head_dim * self.cfg.gdp.num_householder;
        for (self.slots[slot].gdp_states) |st| {
            try self.cuda.zero(st.s_mat, @as(usize, self.cfg.gdp.n_qk_heads) * self.cfg.gdp.qk_head_dim * self.cfg.gdp.v_head_dim * 4);
            try self.cuda.zero(st.q_conv, q_dim * 3 * 2);
            try self.cuda.zero(st.k_conv, k_dim * 3 * 2);
            try self.cuda.zero(st.v_conv, v_dim * 3 * 2);
        }
    }

    fn captureGraphs(self: *Engine) !void {
        for (0..self.slots.len) |s| {
            for ([_]bool{ false, true }) |with_logits| {
                try cuda_api.check(self.cuda.cuStreamBeginCapture_v2(self.stream, 0));
                try self.recordStep(s, with_logits);
                var graph: cuda_api.CUgraph = undefined;
                try cuda_api.check(self.cuda.cuStreamEndCapture(self.stream, &graph));
                defer _ = self.cuda.cuGraphDestroy(graph);
                var exec: cuda_api.CUgraphExec = undefined;
                try cuda_api.check(self.cuda.cuGraphInstantiateWithFlags(&exec, graph, 0));
                if (with_logits) {
                    self.slots[s].decode_graph = exec;
                } else {
                    self.slots[s].prefill_graph = exec;
                }
            }
        }
    }

    fn findLayerByCkpt(self: *Engine, ckpt_idx: usize) ?*LayerWeights {
        for (self.layers) |*l| {
            if (l.spec.ckpt_index == ckpt_idx) return l;
        }
        return null;
    }

    pub fn resolveTarget(self: *Engine, name: []const u8) ?types.Target {
        if (std.mem.eql(u8, name, "tok_embeddings.weight")) return .{ .alloc_into = &self.tok_embeddings };
        if (std.mem.eql(u8, name, "wide_residual_readout.read_logit")) return .{ .alloc_into = &self.readout_logit };
        if (std.mem.eql(u8, name, "norm.weight")) return .{ .alloc_into = &self.final_norm };
        if (std.mem.eql(u8, name, "output.weight")) return .{ .quant_fp8 = &self.lm_head };

        if (!std.mem.startsWith(u8, name, "layers.")) return null;
        const rest = name["layers.".len..];
        const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
        const ckpt_idx = std.fmt.parseInt(usize, rest[0..dot], 10) catch return null;
        const l = self.findLayerByCkpt(ckpt_idx) orelse return null;
        return types.resolveLayerTarget(&self.cfg, l, rest[dot + 1 ..]);
    }

    fn gemvFp8(self: *const Engine, lin: Fp8Linear, x: CUdeviceptr, y: CUdeviceptr, N: i32, K: i32) !void {
        var pw = lin.w;
        var psc = lin.scale;
        var px = x;
        var py = y;
        var pn = N;
        var pk = K;
        var args = [_]?*anyopaque{ &pw, &psc, &px, &py, &pn, &pk };
        try self.cuda.launchOn(self.stream, self.k.fp8_gemv, .{ @intCast(@divTrunc(N + 3, 4)), 1, 1 }, .{ 128, 1, 1 }, 0, &args);
    }

    fn gemvBf16(self: *const Engine, w: CUdeviceptr, x: CUdeviceptr, y: CUdeviceptr, N: i32, K: i32) !void {
        var pw = w;
        var px = x;
        var py = y;
        var pn = N;
        var pk = K;
        var args = [_]?*anyopaque{ &pw, &px, &py, &pn, &pk };
        try self.cuda.launchOn(self.stream, self.k.bf16_gemv, .{ @intCast(@divTrunc(N + 3, 4)), 1, 1 }, .{ 128, 1, 1 }, 0, &args);
    }

    fn gemvF32(self: *const Engine, w: CUdeviceptr, x: CUdeviceptr, y: CUdeviceptr, N: i32, K: i32) !void {
        var pw = w;
        var px = x;
        var py = y;
        var pn = N;
        var pk = K;
        var args = [_]?*anyopaque{ &pw, &px, &py, &pn, &pk };
        try self.cuda.launchOn(self.stream, self.k.bf16_gemv_f32out, .{ @intCast(@divTrunc(N + 3, 4)), 1, 1 }, .{ 128, 1, 1 }, 0, &args);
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
        try self.cuda.launchOn(self.stream, self.k.wide_read_rms_norm, .{ 1, 1, 1 }, .{ 256, 1, 1 }, (self.cfg.dim + 256) * 4, &args);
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
        try self.cuda.launchOn(self.stream, self.k.wide_write, .{ (self.cfg.dim + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }

    fn conv1dSilu(self: *const Engine, x: CUdeviceptr, state: CUdeviceptr, w: CUdeviceptr, out: CUdeviceptr, C: i32) !void {
        var px = x;
        var ps = state;
        var pw = w;
        var po = out;
        var pc = C;
        var args = [_]?*anyopaque{ &px, &ps, &pw, &po, &pc };
        try self.cuda.launchOn(self.stream, self.k.gdp_conv1d_silu, .{ @intCast(@divTrunc(C + 255, 256)), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }

    fn clampedRelu2(self: *const Engine, x: CUdeviceptr, out: CUdeviceptr, n: i64) !void {
        var px = x;
        var po = out;
        var pn = n;
        var sc: f32 = self.cfg.squared_relu_tanh_clamp_scale;
        var inv: f32 = 1.0 / sc;
        var args = [_]?*anyopaque{ &px, &po, &pn, &sc, &inv };
        try self.cuda.launchOn(self.stream, self.k.clamped_relu2, .{ @intCast(@divTrunc(n + 255, 256)), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }

    fn recordStep(self: *Engine, slot: usize, compute_logits: bool) !void {
        const dim: i32 = @intCast(self.cfg.dim);
        const sl = &self.slots[slot];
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
                    .gdp => try self.recordGdp(l, sl, dim),
                    .sparse_mqa => try self.recordSparseMqa(l, sl, dim),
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
                    .moe => try self.recordMoe(l, dim),
                    else => {},
                }
                try self.wideWrite(self.ffn_out, l.ffn_conn);
            }
        }

        if (!compute_logits) return;
        try self.wideReadNorm(self.readout_logit, self.final_norm, self.norm_buf);
        const vocab: i32 = @intCast(self.cfg.vocab_size);
        try self.gemvFp8(self.lm_head, self.norm_buf, self.logits_buf, vocab, dim);
        var pl = self.logits_buf;
        var po = self.argmax_buf;
        var pv = vocab;
        var args = [_]?*anyopaque{ &pl, &po, &pv };
        try self.cuda.launchOn(self.stream, self.k.argmax_bf16, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }

    fn recordGdp(self: *Engine, l: *const LayerWeights, sl: *const Slot, dim: i32) !void {
        const g = &l.gdp;
        const st = &sl.gdp_states[l.gdp_state_idx];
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
            try self.cuda.launchOn(self.stream, self.k.gdp_gated_rms_norm, .{ self.cfg.gdp.n_v_heads, 1, 1 }, .{ self.cfg.gdp.v_head_dim, 1, 1 }, 2 * self.cfg.gdp.v_head_dim * 4, &args);
        }
        try self.gemvFp8(g.wo, self.gdp_norm_out, self.mixer_out, dim, o_dim);
    }

    fn recordSparseMqa(self: *Engine, l: *const LayerWeights, sl: *const Slot, dim: i32) !void {
        const m = &l.mqa;
        const mc = &sl.mqa_caches[l.mqa_state_idx];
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
            var pks = mc.k_scale;
            var pvc = mc.v_cache;
            var pvs = mc.v_scale;
            var pkic = mc.k_idx_cache;
            var pkis = mc.k_idx_scale;
            var pmeta = self.d_step_meta;
            var phd = hd;
            var pid = idx_d;
            var args = [_]?*anyopaque{ &pk, &pv, &pki, &pkc, &pks, &pvc, &pvs, &pkic, &pkis, &pmeta, &phd, &pid };
            try self.cuda.launchOn(self.stream, self.k.kv_write_fp8_indirect, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        }
        {
            var pq = self.mqa_q;
            var pkc = mc.k_cache;
            var pks = mc.k_scale;
            var pvc = mc.v_cache;
            var pvs = mc.v_scale;
            var ptopk: CUdeviceptr = 0;
            var po = self.mqa_out;
            var pmeta = self.d_step_meta;
            var pnh: i32 = @intCast(self.cfg.n_heads);
            var phd = hd;
            var ptk: i32 = @intCast(self.cfg.dsa.topk);
            var pscale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.cfg.head_dim)));
            var args = [_]?*anyopaque{ &pq, &pkc, &pks, &pvc, &pvs, &ptopk, &po, &pmeta, &pnh, &phd, &ptk, &pscale };
            try self.cuda.launchOn(self.stream, self.k.sparse_mqa_decode_fp8_indirect, .{ self.cfg.n_heads, 1, 1 }, .{ self.cfg.head_dim, 1, 1 }, self.cfg.head_dim * 4, &args);
        }
        try self.gemvFp8(m.wo, self.mqa_out, self.mixer_out, dim, q_total);
    }

    fn recordMoe(self: *Engine, l: *const LayerWeights, dim: i32) !void {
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
            try self.cuda.launchOn(self.stream, self.k.mxfp4_moe_w1_relu2, .{ @intCast(@divTrunc(hidden_e + 3, 4)), @intCast(topk), 1 }, .{ 128, 1, 1 }, 0, &args);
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
            try self.cuda.launchOn(self.stream, self.k.mxfp4_moe_w2_accum, .{ @intCast(@divTrunc(latent + 3, 4)), 1, 1 }, .{ 128, 1, 1 }, 0, &args);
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
        var pa = self.shared_out;
        var pb = self.routed_out;
        var po = self.ffn_out;
        var pn: i64 = dim;
        var args = [_]?*anyopaque{ &pa, &pb, &po, &pn };
        try self.cuda.launchOn(self.stream, self.k.add_bf16, .{ (self.cfg.dim + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }

    pub fn forwardToken(self: *Engine, token_id: u32, pos: u32, compute_logits: bool) !u32 {
        return self.forwardTokenSlot(0, token_id, pos, compute_logits, 0.0, 1.0, null);
    }

    pub fn forwardTokenSlot(
        self: *Engine,
        slot: usize,
        token_id: u32,
        pos: u32,
        compute_logits: bool,
        temperature: f32,
        top_p: f32,
        rng: ?*std.Random.DefaultPrng,
    ) !u32 {
        const meta = [2]i32{ @intCast(token_id), @intCast(pos) };
        try self.cuda.htodAsync(self.d_step_meta, std.mem.asBytes(&meta), self.stream);
        const exec = if (compute_logits) self.slots[slot].decode_graph.? else self.slots[slot].prefill_graph.?;
        try cuda_api.check(self.cuda.cuGraphLaunch(exec, self.stream));
        if (!compute_logits) return 0;

        if (temperature <= 0.0 or rng == null) {
            var next_id: i32 = 0;
            try self.cuda.dtohAsync(std.mem.asBytes(&next_id), self.argmax_buf, self.stream);
            try self.cuda.syncStream(self.stream);
            return @intCast(next_id);
        }

        const raw = try self.a.alloc(u16, self.cfg.vocab_size);
        defer self.a.free(raw);
        try self.cuda.dtohAsync(std.mem.sliceAsBytes(raw), self.logits_buf, self.stream);
        try self.cuda.syncStream(self.stream);
        return types.sampleBf16Logits(raw, temperature, top_p, rng.?);
    }
};
