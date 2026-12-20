//! Mistral 5 Flash 92L / Nano 72L CUDA inference engine: 450K FP8 MQA, GDP-3, EXL3/MXFP4 MoE, MTP3, vision.
const std = @import("std");
const config_mod = @import("config.zig");
const weights_mod = @import("weights.zig");
const cuda_api = @import("cuda_api.zig");
const types = @import("cuda_types.zig");
const loader = @import("cuda_loader.zig");
const steps = @import("cuda_steps.zig");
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
    expert_format: weights_mod.ExpertFormat = .mxfp4,
    max_seq: u32,
    num_slots: u32,

    tok_embeddings: CUdeviceptr = 0,
    tok_embed_qweight: CUdeviceptr = 0,
    tok_embed_scale: CUdeviceptr = 0,
    readout_logit: CUdeviceptr = 0,
    final_norm: CUdeviceptr = 0,
    lm_head: Fp8Linear = .{},
    mtp: types.MtpWeights = .{},

    layers: []LayerWeights,
    slots: []Slot,
    allocs: std.ArrayList(CUdeviceptr) = .empty,

    d_step_meta: CUdeviceptr = 0,
    vision_override: CUdeviceptr = 0,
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
    idx_q_norm: CUdeviceptr = 0,
    idx_q: CUdeviceptr = 0,
    idx_weights: CUdeviceptr = 0,
    idx_k_raw: CUdeviceptr = 0,
    idx_k: CUdeviceptr = 0,
    idx_scores: CUdeviceptr = 0,
    topk_indices_buf: CUdeviceptr = 0,
    router_logits: CUdeviceptr = 0,
    top_ids: CUdeviceptr = 0,
    top_weights: CUdeviceptr = 0,
    latent_in: CUdeviceptr = 0,
    exl3_dense_xh: CUdeviceptr = 0,
    exl3_dense_counters: CUdeviceptr = 0,
    exl3_rot_in: CUdeviceptr = 0,
    moe_inter: CUdeviceptr = 0,
    exl3_inter_rot: CUdeviceptr = 0,
    latent_out: CUdeviceptr = 0,
    latent_norm: CUdeviceptr = 0,
    mtp_embed_buf: CUdeviceptr = 0,
    mtp_hidden_buf: CUdeviceptr = 0,
    mtp_concat_buf: CUdeviceptr = 0,
    logits_f32_buf: CUdeviceptr = 0,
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

        var idx = try weights_mod.Index.load(io, a, dir);
        defer idx.deinit();
        const expert_fmt = idx.detectExpertFormat(&cfg);
        const mtp_enabled = cfg.mtp != null and idx.hasMtpWeights();

        var cuda = try Cuda.init(0);
        errdefer cuda.deinit();
        const stream = try cuda.createStream();

        const cubin = try std.Io.Dir.cwd().readFileAlloc(io, cubin_path, a, .limited(32 << 20));
        defer a.free(cubin);
        var kernels = try Kernels.load(&cuda, cubin);
        if (std.fs.path.dirname(cubin_path)) |cubin_dir| {
            loadOptionalCubin(io, a, &cuda, &kernels, cubin_dir, "mistral5_exl3_experts.cubin", .exl3_experts);
            loadOptionalCubin(io, a, &cuda, &kernels, cubin_dir, "exl3_linear.cubin", .exl3_dense);
            loadOptionalCubin(io, a, &cuda, &kernels, cubin_dir, "mistral5_gdp.cubin", .gdp_overrides);
        }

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
            .expert_format = expert_fmt,
            .max_seq = max_seq,
            .num_slots = num_slots,
            .mtp = .{ .enabled = mtp_enabled },
            .layers = layers,
            .slots = slots,
        };
        errdefer self.deinit();

        try loader.allocExpertStorage(&self);
        try loader.loadShards(&self, io, dir);
        try loader.allocRuntimeBuffers(&self);
        try self.resetState();
        try self.captureGraphs();
        return self;
    }

    pub fn deinit(self: *Engine) void {
        for (self.layers) |l| {
            if (l.moe.exl3.host_w1_ptrs.len > 0) self.a.free(l.moe.exl3.host_w1_ptrs);
            if (l.moe.exl3.host_w1_k2.len > 0) self.a.free(l.moe.exl3.host_w1_k2);
            if (l.moe.exl3.host_w2_ptrs.len > 0) self.a.free(l.moe.exl3.host_w2_ptrs);
            if (l.moe.exl3.host_w2_k2.len > 0) self.a.free(l.moe.exl3.host_w2_k2);
            if (l.moe.host_router_biases.len > 0) self.a.free(l.moe.host_router_biases);
        }
        if (self.mtp.moe.exl3.host_w1_ptrs.len > 0) self.a.free(self.mtp.moe.exl3.host_w1_ptrs);
        if (self.mtp.moe.exl3.host_w1_k2.len > 0) self.a.free(self.mtp.moe.exl3.host_w1_k2);
        if (self.mtp.moe.exl3.host_w2_ptrs.len > 0) self.a.free(self.mtp.moe.exl3.host_w2_ptrs);
        if (self.mtp.moe.exl3.host_w2_k2.len > 0) self.a.free(self.mtp.moe.exl3.host_w2_k2);
        if (self.mtp.moe.host_router_biases.len > 0) self.a.free(self.mtp.moe.host_router_biases);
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
                try steps.recordStep(self, s, with_logits);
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
        if (std.mem.eql(u8, name, "tok_embeddings.qweight")) return .{ .alloc_into = &self.tok_embed_qweight };
        if (std.mem.eql(u8, name, "tok_embeddings.scale")) return .{ .alloc_into = &self.tok_embed_scale };
        if (std.mem.eql(u8, name, "wide_residual_readout.read_logit")) return .{ .alloc_into = &self.readout_logit };
        if (std.mem.eql(u8, name, "norm.weight")) return .{ .alloc_into = &self.final_norm };
        if (types.matchLinear(&self.lm_head, name, "output")) |t| return t;
        if (self.mtp.enabled and std.mem.startsWith(u8, name, "mtp_")) {
            return types.resolveMtpTarget(&self.cfg, self.expert_format, &self.mtp, name);
        }
        if (!std.mem.startsWith(u8, name, "layers.")) return null;
        const rest = name["layers.".len..];
        const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
        const ckpt_idx = std.fmt.parseInt(usize, rest[0..dot], 10) catch return null;
        const l = self.findLayerByCkpt(ckpt_idx) orelse return null;
        return types.resolveLayerTarget(&self.cfg, self.expert_format, l, rest[dot + 1 ..]);
    }

    fn gemvExl3Dense(self: *const Engine, lin: Fp8Linear, x: CUdeviceptr, y: CUdeviceptr, N: i32, K: i32, y_dtype: i32) !void {
        const rot_fn = self.k.exl3_rot_in orelse return error.MissingExl3DenseKernel;
        const k2_u: usize = lin.exl3_k2;
        if (k2_u >= self.k.exl3_linear_fns.len) return error.UnsupportedExl3K2;
        const lin_fn = self.k.exl3_linear_fns[k2_u] orelse return error.MissingExl3DenseKernel;
        var r_args = types.Exl3RotInArgs{
            .x = x,
            .suh = lin.exl3_suh,
            .xh = self.exl3_dense_xh,
            .x_dtype = 1,
            .m = 1,
            .k = K,
        };
        var rot_ptrs = [_]?*anyopaque{&r_args};
        try self.cuda.launchOn(self.stream, rot_fn, .{ @intCast(@divTrunc(K + 511, 512)), 1, 1 }, .{ 128, 1, 1 }, 0, &rot_ptrs);

        const tw: i64 = 4 * @as(i64, @intCast(k2_u));
        var l_args = types.Exl3LinearArgs{
            .xh = self.exl3_dense_xh,
            .t = lin.exl3_trellis,
            .stride_k = @divTrunc(@as(i64, N), 16) * tw,
            .stride_nb = 8 * tw,
            .svh = lin.exl3_svh,
            .bias = 0,
            .y = y,
            .z = 0,
            .counters = self.exl3_dense_counters,
            .y_dtype = y_dtype,
            .n = N,
            .sk = 1,
            .m = 1,
            .k = K,
        };
        var lin_ptrs = [_]?*anyopaque{&l_args};
        const smem: u32 = 4 * 128 * 4;
        try self.cuda.launchOn(self.stream, lin_fn, .{ @intCast(@divTrunc(N, 128)), 1, 1 }, .{ 128, 1, 1 }, smem, &lin_ptrs);
    }

    pub fn gemvFp8(self: *const Engine, lin: Fp8Linear, x: CUdeviceptr, y: CUdeviceptr, N: i32, K: i32) !void {
        if (lin.exl3_k2 != 0) return self.gemvExl3Dense(lin, x, y, N, K, 1);
        var pw = lin.w;
        var psc = lin.scale;
        var px = x;
        var py = y;
        var rows: i32 = 1;
        var pn = N;
        var pk = K;
        var args = [_]?*anyopaque{ &pw, &psc, &px, &py, &rows, &pn, &pk };
        try self.cuda.launchOn(self.stream, self.k.fp8_gemv, .{ @intCast(@divTrunc(N + 3, 4)), 1, 1 }, .{ 128, 1, 1 }, 0, &args);
    }

    pub fn gemvFp8F32(self: *const Engine, lin: Fp8Linear, x: CUdeviceptr, y: CUdeviceptr, N: i32, K: i32) !void {
        if (lin.exl3_k2 != 0) return self.gemvExl3Dense(lin, x, y, N, K, 2);
        var pw = lin.w;
        var psc = lin.scale;
        var px = x;
        var py = y;
        var rows: i32 = 1;
        var pn = N;
        var pk = K;
        var args = [_]?*anyopaque{ &pw, &psc, &px, &py, &rows, &pn, &pk };
        try self.cuda.launchOn(self.stream, self.k.fp8_gemv_f32out, .{ @intCast(@divTrunc(N + 3, 4)), 1, 1 }, .{ 128, 1, 1 }, 0, &args);
    }

    pub fn gemvBf16(self: *const Engine, w: CUdeviceptr, x: CUdeviceptr, y: CUdeviceptr, N: i32, K: i32) !void {
        var pw = w;
        var px = x;
        var py = y;
        var rows: i32 = 1;
        var pn = N;
        var pk = K;
        var args = [_]?*anyopaque{ &pw, &px, &py, &rows, &pn, &pk };
        try self.cuda.launchOn(self.stream, self.k.bf16_gemv, .{ @intCast(@divTrunc(N + 3, 4)), 1, 1 }, .{ 128, 1, 1 }, 0, &args);
    }

    pub fn gemvF32(self: *const Engine, w: CUdeviceptr, x: CUdeviceptr, y: CUdeviceptr, N: i32, K: i32) !void {
        var pw = w;
        var px = x;
        var py = y;
        var rows: i32 = 1;
        var pn = N;
        var pk = K;
        var args = [_]?*anyopaque{ &pw, &px, &py, &rows, &pn, &pk };
        try self.cuda.launchOn(self.stream, self.k.bf16_gemv_f32out, .{ @intCast(@divTrunc(N + 3, 4)), 1, 1 }, .{ 128, 1, 1 }, 0, &args);
    }

    pub fn wideReadNorm(self: *const Engine, read_logit: CUdeviceptr, norm_w: CUdeviceptr, out: CUdeviceptr) !void {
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

    pub fn wideWrite(self: *const Engine, update: CUdeviceptr, conn: WideConnWeights) !void {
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

    pub fn rmsNorm(self: *const Engine, x: CUdeviceptr, w: CUdeviceptr, out: CUdeviceptr, dim: i32) !void {
        var px = x;
        var pw = w;
        var po = out;
        var rows: i32 = 1;
        var pd = dim;
        var peps: f32 = self.cfg.norm_eps;
        var args = [_]?*anyopaque{ &px, &pw, &po, &rows, &pd, &peps };
        try self.cuda.launchOn(self.stream, self.k.rms_norm, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 256 * 4, &args);
    }

    pub fn conv1dSilu(self: *const Engine, x: CUdeviceptr, state: CUdeviceptr, w: CUdeviceptr, out: CUdeviceptr, C: i32) !void {
        var px = x;
        var ps = state;
        var pw = w;
        var po = out;
        var pc = C;
        var args = [_]?*anyopaque{ &px, &ps, &pw, &po, &pc };
        try self.cuda.launchOn(self.stream, self.k.gdp_conv1d_silu, .{ @intCast(@divTrunc(C + 255, 256)), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }

    pub fn clampedRelu2(self: *const Engine, x: CUdeviceptr, out: CUdeviceptr, n: i64) !void {
        var px = x;
        var po = out;
        var pn = n;
        var sc: f32 = self.cfg.squared_relu_tanh_clamp_scale;
        var inv: f32 = 1.0 / sc;
        var args = [_]?*anyopaque{ &px, &po, &pn, &sc, &inv };
        try self.cuda.launchOn(self.stream, self.k.clamped_relu2, .{ @intCast(@divTrunc(n + 255, 256)), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }

    pub fn forwardToken(self: *Engine, token_id: u32, pos: u32, compute_logits: bool) !u32 {
        return self.forwardTokenSlot(0, token_id, pos, null, compute_logits, 0.0, 1.0, 0.0, null);
    }

    pub fn forwardTokenSlot(
        self: *Engine,
        slot: usize,
        token_id: u32,
        pos: u32,
        vision_bf16_row: ?[]const u8,
        compute_logits: bool,
        temperature: f32,
        top_p: f32,
        min_p: f32,
        rng: ?*std.Random.DefaultPrng,
    ) !u32 {
        var flags: i32 = 0;
        if (vision_bf16_row) |vrow| {
            try self.cuda.htodAsync(self.vision_override, vrow, self.stream);
            flags = 1;
        }
        const meta = [4]i32{ @intCast(token_id), @intCast(pos), @intCast(pos + 1), flags };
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

        const raw = try self.a.alloc(f32, self.cfg.vocab_size);
        defer self.a.free(raw);
        try self.cuda.dtohAsync(std.mem.sliceAsBytes(raw), self.logits_f32_buf, self.stream);
        try self.cuda.syncStream(self.stream);
        return types.sampleF32Logits(raw, temperature, top_p, min_p, rng.?);
    }

    pub fn forwardMtpDraft(self: *Engine, slot: usize, next_token_id: u32, pos: u32) !u32 {
        return steps.forwardMtpDraft(self, slot, next_token_id, pos);
    }

    pub fn verifyMtpDrafts(self: *Engine, slot: usize, committed_token: u32, drafts: []const u32, start_pos: u32) !steps.MtpVerifyResult {
        return steps.verifyMtpDrafts(self, slot, committed_token, drafts, start_pos);
    }
};

const CompanionKind = enum { exl3_experts, exl3_dense, gdp_overrides };

fn loadOptionalCubin(
    io: std.Io,
    a: Allocator,
    cuda: *const Cuda,
    k: *Kernels,
    dir: []const u8,
    file: []const u8,
    kind: CompanionKind,
) void {
    const full = std.fs.path.join(a, &.{ dir, file }) catch return;
    defer a.free(full);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, full, a, .limited(64 << 20)) catch return;
    defer a.free(bytes);
    switch (kind) {
        .exl3_experts => k.loadExl3Experts(cuda, bytes) catch {},
        .exl3_dense => k.loadExl3Dense(cuda, bytes) catch {},
        .gdp_overrides => k.loadGdpOverrides(cuda, bytes) catch {},
    }
}
