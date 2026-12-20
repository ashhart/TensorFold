//! Day-0 CUDA forward engine: exact BF16/FP16 KV cache, decode + chunked M>1 prefill, GPU argmax, live tuner.
const std = @import("std");
const Driver = @import("../driver.zig").Driver;
const Stream = @import("../stream.zig").Stream;
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;
const nvrtc = @import("nvrtc.zig");
const admit = @import("day0_cuda_admit.zig");
const frontier = @import("day0_cuda_frontier.zig");
const dp = @import("day0_cuda_prefill_kernels.zig");
const st = @import("day0_cuda_safetensors.zig");
const dm = @import("day0_cuda_model.zig");
const ops = @import("day0_cuda_ops.zig");
const ver = @import("day0_cuda_verify.zig");
const tuner_mod = @import("day0_cuda_tuner.zig");
const Allocator = std.mem.Allocator;

pub const max_streams = frontier.max_streams;
pub const max_verify_rows = frontier.max_verify_rows;

/// Per-stream exact BF16/FP16 KV cache + GatedDeltaNet state + logit/argmax output buffers.
pub const StreamCache = struct {
    k_buf: DeviceBuffer,
    v_buf: DeviceBuffer,
    conv_states: ?DeviceBuffer = null,
    delta_states: ?DeviceBuffer = null,
    logits: DeviceBuffer,
    argmax_out: DeviceBuffer,
    capacity: u32,
    len: u32 = 0,
    layer_stride_bytes: usize,
    conv_stride_bytes: usize = 0,
    delta_stride_bytes: usize = 0,
    paged_slot: u32 = 0,
    has_paged_slot: bool = false,
    hidden_tap: ?frontier.HiddenTap = null,
    conv_snap: ?[]u8 = null,
    delta_snap: ?[]u8 = null,
    has_recurrent_snap: bool = false,

    pub fn init(d: *const Driver, m: *const dm.Day0CudaModel, capacity: u32) !StreamCache {
        const c = m.cfg;
        const layer_bytes: usize = @as(usize, c.kv_heads) * capacity * c.head_dim * 2;
        const total_kv: usize = @max(@as(usize, 64), layer_bytes * m.attn_layers);
        var kb = try DeviceBuffer.alloc(d, total_kv);
        errdefer kb.free();
        var vb = try DeviceBuffer.alloc(d, total_kv);
        errdefer vb.free();
        var lb = try DeviceBuffer.alloc(d, @as(usize, c.vocab) * 2);
        errdefer lb.free();
        var ao = try DeviceBuffer.alloc(d, 16);
        errdefer ao.free();
        try ao.fill8(0, null);

        var conv_b: ?DeviceBuffer = null;
        var delta_b: ?DeviceBuffer = null;
        var conv_stride: usize = 0;
        var delta_stride: usize = 0;
        if (m.linear_layers > 0) {
            const la = c.linear_attn.?;
            const conv_dim: usize = 2 * @as(usize, la.key_heads) * la.key_dim + @as(usize, la.val_heads) * la.val_dim;
            conv_stride = @as(usize, la.conv_kernel - 1) * conv_dim * 2;
            delta_stride = @as(usize, la.val_heads) * la.val_dim * la.key_dim * 4;
            var cb = try DeviceBuffer.alloc(d, conv_stride * m.linear_layers);
            errdefer cb.free();
            try cb.fill8(0, null);
            var db = try DeviceBuffer.alloc(d, delta_stride * m.linear_layers);
            errdefer db.free();
            try db.fill8(0, null);
            conv_b = cb;
            delta_b = db;
        }
        return .{
            .k_buf = kb,
            .v_buf = vb,
            .conv_states = conv_b,
            .delta_states = delta_b,
            .logits = lb,
            .argmax_out = ao,
            .capacity = capacity,
            .layer_stride_bytes = layer_bytes,
            .conv_stride_bytes = conv_stride,
            .delta_stride_bytes = delta_stride,
        };
    }

    pub fn reset(self: *StreamCache) !void {
        self.len = 0;
        self.has_recurrent_snap = false;
        if (self.hidden_tap) |*tap| tap.reset(0);
        if (self.conv_states) |b| try b.fill8(0, null);
        if (self.delta_states) |b| try b.fill8(0, null);
    }

    pub fn deinitHost(self: *StreamCache, gpa: Allocator) void {
        if (self.delta_snap) |s| {
            gpa.free(s);
            self.delta_snap = null;
        }
        if (self.conv_snap) |s| {
            gpa.free(s);
            self.conv_snap = null;
        }
        if (self.hidden_tap) |*tap| {
            tap.deinit(gpa);
            self.hidden_tap = null;
        }
    }

    pub fn deinit(self: *StreamCache) void {
        if (self.delta_states) |*b| b.free();
        if (self.conv_states) |*b| b.free();
        self.argmax_out.free();
        self.logits.free();
        self.v_buf.free();
        self.k_buf.free();
    }
};

const Scratch = struct {
    tok_ids: DeviceBuffer,
    hidden: DeviceBuffer,
    residual: DeviceBuffer,
    norm_out: DeviceBuffer,
    q_buf: DeviceBuffer,
    q_gate_buf: ?DeviceBuffer = null,
    k_buf: DeviceBuffer,
    v_buf: DeviceBuffer,
    attn_out: DeviceBuffer,
    mlp_gate: DeviceBuffer,
    mlp_up: DeviceBuffer,
    mlp_act: DeviceBuffer,
    moe_logits: DeviceBuffer,
    moe_ids: DeviceBuffer,
    moe_weights: DeviceBuffer,
    moe_exp_out: DeviceBuffer,
    argmax_vals: DeviceBuffer,
    argmax_ids: DeviceBuffer,
    gdn_qkv: ?DeviceBuffer = null,
    gdn_qkv_act: ?DeviceBuffer = null,
    gdn_z: ?DeviceBuffer = null,
    gdn_a: ?DeviceBuffer = null,
    gdn_b: ?DeviceBuffer = null,
    gdn_y: ?DeviceBuffer = null,
    gdn_out: ?DeviceBuffer = null,

    fn init(d: *const Driver, m: *const dm.Day0CudaModel, max_rows: u32) !Scratch {
        const c = m.cfg;
        const mr: usize = max_rows;
        const h_b = mr * c.hidden * 2;
        const q_b = mr * c.heads * c.head_dim * 2;
        const kv_b = mr * c.kv_heads * c.head_dim * 2;
        const moe_w: u32 = if (c.moe) |mo| @max(mo.width, mo.shared_width) else 0;
        const m_dim: usize = @max(c.intermediate, moe_w);
        const m_b = mr * m_dim * 2;
        const e_b: usize = @as(usize, if (c.moe) |mo| @max(mo.experts, 16) else 16) * 2;

        var has_gate = c.attn_output_gate;
        for (m.layers) |l| if (l.attn) |a| if (a.gate_proj != null) {
            has_gate = true;
            break;
        };

        var sc: Scratch = .{
            .tok_ids = try DeviceBuffer.alloc(d, @max(mr * 4, 16)),
            .hidden = try DeviceBuffer.alloc(d, h_b),
            .residual = try DeviceBuffer.alloc(d, h_b),
            .norm_out = try DeviceBuffer.alloc(d, h_b),
            .q_buf = try DeviceBuffer.alloc(d, q_b),
            .q_gate_buf = if (has_gate) try DeviceBuffer.alloc(d, 2 * q_b) else null,
            .k_buf = try DeviceBuffer.alloc(d, kv_b),
            .v_buf = try DeviceBuffer.alloc(d, kv_b),
            .attn_out = try DeviceBuffer.alloc(d, q_b),
            .mlp_gate = try DeviceBuffer.alloc(d, m_b),
            .mlp_up = try DeviceBuffer.alloc(d, m_b),
            .mlp_act = try DeviceBuffer.alloc(d, m_b),
            .moe_logits = try DeviceBuffer.alloc(d, e_b),
            .moe_ids = try DeviceBuffer.alloc(d, 64),
            .moe_weights = try DeviceBuffer.alloc(d, 64),
            .moe_exp_out = try DeviceBuffer.alloc(d, h_b),
            .argmax_vals = try DeviceBuffer.alloc(d, ops.argmax_blocks * 4),
            .argmax_ids = try DeviceBuffer.alloc(d, ops.argmax_blocks * 4),
        };
        errdefer sc.deinit();
        if (m.linear_layers > 0) {
            const la = c.linear_attn.?;
            const conv_dim: usize = 2 * @as(usize, la.key_heads) * la.key_dim + @as(usize, la.val_heads) * la.val_dim;
            const val_dim: usize = @as(usize, la.val_heads) * la.val_dim;
            sc.gdn_qkv = try DeviceBuffer.alloc(d, mr * conv_dim * 2);
            sc.gdn_qkv_act = try DeviceBuffer.alloc(d, mr * conv_dim * 2);
            sc.gdn_z = try DeviceBuffer.alloc(d, mr * val_dim * 2);
            sc.gdn_a = try DeviceBuffer.alloc(d, mr * la.val_heads * 2);
            sc.gdn_b = try DeviceBuffer.alloc(d, mr * la.val_heads * 2);
            sc.gdn_y = try DeviceBuffer.alloc(d, mr * val_dim * 2);
            sc.gdn_out = try DeviceBuffer.alloc(d, mr * val_dim * 2);
        }
        return sc;
    }

    fn deinit(sc: *Scratch) void {
        if (sc.gdn_out) |*b| b.free();
        if (sc.gdn_y) |*b| b.free();
        if (sc.gdn_b) |*b| b.free();
        if (sc.gdn_a) |*b| b.free();
        if (sc.gdn_z) |*b| b.free();
        if (sc.gdn_qkv_act) |*b| b.free();
        if (sc.gdn_qkv) |*b| b.free();
        if (sc.q_gate_buf) |*b| b.free();
        sc.argmax_ids.free();
        sc.argmax_vals.free();
        sc.moe_exp_out.free();
        sc.moe_weights.free();
        sc.moe_ids.free();
        sc.moe_logits.free();
        sc.mlp_act.free();
        sc.mlp_up.free();
        sc.mlp_gate.free();
        sc.attn_out.free();
        sc.v_buf.free();
        sc.k_buf.free();
        sc.q_buf.free();
        sc.norm_out.free();
        sc.residual.free();
        sc.hidden.free();
        sc.tok_ids.free();
    }
};

/// Pure CUDA Day-0 inference engine with live 0-ULP NVRTC self-tuning.
pub const Day0CudaEngine = struct {
    gpa: Allocator,
    driver: *const Driver,
    nv: *const nvrtc.Nvrtc,
    model: *dm.Day0CudaModel,
    tuner: *tuner_mod.Day0CudaTuner,
    stream: Stream,
    scratch: Scratch,
    prefill_scratch: ?Scratch = null,
    paged_kv: frontier.CudaPagedSlotTable,
    logit_bf16: []u16,
    hidden_bf16: []u16,

    pub fn init(gpa: Allocator, d: *const Driver, nv: *const nvrtc.Nvrtc, model: *dm.Day0CudaModel, tuner: *tuner_mod.Day0CudaTuner) !*Day0CudaEngine {
        var s = try Stream.init(d, true);
        errdefer s.deinit();
        var sc = try Scratch.init(d, model, 1);
        errdefer sc.deinit();
        var paged = try frontier.CudaPagedSlotTable.init(gpa, 256);
        errdefer paged.deinit();
        const lb = try gpa.alloc(u16, model.cfg.vocab);
        errdefer gpa.free(lb);
        const hb = try gpa.alloc(u16, model.cfg.hidden);
        errdefer gpa.free(hb);
        const eng = try gpa.create(Day0CudaEngine);
        eng.* = .{ .gpa = gpa, .driver = d, .nv = nv, .model = model, .tuner = tuner, .stream = s, .scratch = sc, .paged_kv = paged, .logit_bf16 = lb, .hidden_bf16 = hb };
        return eng;
    }

    pub fn deinit(self: *Day0CudaEngine) void {
        self.stream.synchronize() catch {};
        if (self.prefill_scratch) |*ps| ps.deinit();
        self.scratch.deinit();
        self.paged_kv.deinit();
        self.stream.deinit();
        self.gpa.free(self.hidden_bf16);
        self.gpa.free(self.logit_bf16);
        self.gpa.destroy(self);
    }

    pub fn baselines(self: *const Day0CudaEngine) ver.BaselineSet {
        return .{
            .qmv = self.model.quant_mod.qmv_affine,
            .qmm = self.model.quant_mod.qmm_affine,
            .gemv = self.model.core_mod.gemv_bf16,
            .gemm = self.model.prefill_mod.gemm_bf16,
            .add_norm = self.model.core_mod.fused_add_norm,
            .attn = self.model.core_mod.gqa_attn,
            .prefill = self.model.prefill_mod.gqa_prefill,
            .deltanet = if (self.model.deltanet_mod) |dm_m| dm_m.gdn_step else null,
        };
    }

    /// Runs one bounded idle evolution step if serving has been quiet long enough.
    pub fn maybeStepTuner(self: *Day0CudaEngine, now_ns: i64) !?tuner_mod.StepOutcome {
        if (!self.tuner.shouldStep(now_ns)) return null;
        return self.tuner.stepOne(self.driver, self.nv, self.stream, self.baselines(), 4, now_ns);
    }

    /// Runs one decode token at `pos`, optionally writing logits and GPU argmax into `cache`.
    pub fn forwardToken(self: *Day0CudaEngine, cache: *StreamCache, token_id: u32, pos: u32, compute_logits: bool, now_ns: i64) !void {
        self.tuner.noteInfer(now_ns);
        const tok_arr = [1]u32{token_id};
        if (self.model.embed.isQuant()) try self.scratch.tok_ids.upload(0, std.mem.sliceAsBytes(&tok_arr));
        try ops.embedToken(self.model, self.stream, token_id, self.scratch.tok_ids.ptr, self.scratch.hidden.ptr);
        if (self.model.cfg.scale_embeddings != 1.0) {
            try ops.scaleBf16(self.model, self.stream, self.scratch.hidden.ptr, self.model.cfg.hidden, self.model.cfg.scale_embeddings);
        }
        try self.runLayers(cache, &self.scratch, pos, 1);
        try self.finishLogits(cache, &self.scratch, 1, compute_logits);
        cache.len = pos + 1;
    }

    /// Runs batched prefill chunks (`M <= 128`) over `tokens` starting at `start_pos`.
    pub fn forwardPrefill(self: *Day0CudaEngine, cache: *StreamCache, tokens: []const u32, start_pos: u32, compute_last_logits: bool, now_ns: i64) !void {
        self.tuner.noteInfer(now_ns);
        if (tokens.len == 0) return;
        if (tokens.len == 1) return self.forwardToken(cache, tokens[0], start_pos, compute_last_logits, now_ns);
        if (self.prefill_scratch == null) self.prefill_scratch = try Scratch.init(self.driver, self.model, dp.max_prefill_chunk);
        const ps = &self.prefill_scratch.?;
        var done: usize = 0;
        while (done < tokens.len) {
            const chunk: u32 = @intCast(@min(tokens.len - done, dp.max_prefill_chunk));
            const pos = start_pos + @as(u32, @intCast(done));
            const is_last = (done + chunk == tokens.len);
            try ps.tok_ids.upload(0, std.mem.sliceAsBytes(tokens[done .. done + chunk]));
            try ops.embedRows(self.model, self.stream, ps.tok_ids.ptr, chunk, ps.hidden.ptr);
            if (self.model.cfg.scale_embeddings != 1.0) {
                try ops.scaleBf16(self.model, self.stream, ps.hidden.ptr, chunk * self.model.cfg.hidden, self.model.cfg.scale_embeddings);
            }
            try self.runLayers(cache, ps, pos, chunk);
            try self.finishLogits(cache, ps, chunk, compute_last_logits and is_last);
            cache.len = pos + chunk;
            done += chunk;
        }
    }

    /// Verifies a speculative window (`1 <= tokens.len <= 16`), exporting BF16 hidden taps and argmax ids.
    pub fn forwardVerifyWindow(
        self: *Day0CudaEngine,
        cache: *StreamCache,
        tokens: []const u32,
        out_sampled: []u32,
        now_ns: i64,
    ) !void {
        const n_rows = try frontier.SpecVerifyPlan.validateRows(tokens.len);
        if (out_sampled.len < n_rows) return error.InvalidVerifyWindow;
        if (cache.len + n_rows > cache.capacity) return error.ContextFull;
        if (cache.has_paged_slot) try self.paged_kv.growStream(cache.paged_slot, cache.len + n_rows);
        if (cache.hidden_tap == null) cache.hidden_tap = try frontier.HiddenTap.init(self.gpa, self.model.cfg.hidden);
        cache.hidden_tap.?.reset(cache.len);
        cache.has_recurrent_snap = false;

        for (tokens, 0..) |tok, ri| {
            try self.forwardToken(cache, tok, cache.len, true, now_ns);
            out_sampled[ri] = try self.readArgmax(cache);
            try self.scratch.hidden.download(0, std.mem.sliceAsBytes(self.hidden_bf16));
            try cache.hidden_tap.?.captureRow(@intCast(ri), self.hidden_bf16);
            if (ri == 0 and tokens.len > 1) try self.snapshotRecurrent(cache);
        }
    }

    /// Rolls a speculative verify window back to `kept_rows` accepted tokens, restoring recurrent state.
    pub fn keepVerifiedPrefix(self: *Day0CudaEngine, cache: *StreamCache, tokens: []const u32, kept_rows: usize, now_ns: i64) !void {
        const drop = try frontier.SpecVerifyPlan.rollbackPrefix(kept_rows, tokens.len, &cache.len);
        if (cache.has_paged_slot) self.paged_kv.truncateStream(cache.paged_slot, cache.len);
        if (drop > 0 and cache.has_recurrent_snap and kept_rows >= 1) {
            try self.restoreRecurrent(cache);
            const replay_n = kept_rows - 1;
            if (replay_n > 0) {
                const replay_start = cache.len - @as(u32, @intCast(replay_n));
                for (0..replay_n) |ri| {
                    try self.forwardToken(cache, tokens[ri + 1], replay_start + @as(u32, @intCast(ri)), false, now_ns);
                }
            }
        }
        cache.has_recurrent_snap = false;
    }

    fn snapshotRecurrent(self: *Day0CudaEngine, cache: *StreamCache) !void {
        if (cache.conv_states) |cb| {
            const bytes = cache.conv_stride_bytes * self.model.linear_layers;
            if (cache.conv_snap == null) cache.conv_snap = try self.gpa.alloc(u8, bytes);
            try cb.download(0, cache.conv_snap.?);
            cache.has_recurrent_snap = true;
        }
        if (cache.delta_states) |db| {
            const bytes = cache.delta_stride_bytes * self.model.linear_layers;
            if (cache.delta_snap == null) cache.delta_snap = try self.gpa.alloc(u8, bytes);
            try db.download(0, cache.delta_snap.?);
            cache.has_recurrent_snap = true;
        }
    }

    fn restoreRecurrent(_: *Day0CudaEngine, cache: *StreamCache) !void {
        if (cache.conv_states) |cb| if (cache.conv_snap) |cs| try cb.upload(0, cs);
        if (cache.delta_states) |db| if (cache.delta_snap) |ds| try db.upload(0, ds);
    }

    pub fn readArgmax(self: *Day0CudaEngine, cache: *const StreamCache) !u32 {
        try self.stream.synchronize();
        var out: [1]u32 = .{0};
        try cache.argmax_out.download(0, std.mem.sliceAsBytes(&out));
        return out[0];
    }

    pub fn downloadLogitsF32(self: *Day0CudaEngine, cache: *const StreamCache, dst: []f32) !void {
        try self.stream.synchronize();
        try cache.logits.download(0, std.mem.sliceAsBytes(self.logit_bf16));
        const n = @min(dst.len, self.logit_bf16.len);
        for (0..n) |i| dst[i] = st.bf16ToF32(self.logit_bf16[i]);
    }

    fn runLayers(self: *Day0CudaEngine, cache: *StreamCache, sc: *Scratch, pos: u32, rows: u32) !void {
        const m = self.model;
        const c = m.cfg;
        const s = self.stream;
        const t = self.tuner;
        const total_h = rows * c.hidden;

        for (m.layers, 0..) |*lw, li| {
            const in_b: ?u64 = if (lw.in_norm_b) |b| b.ptr else null;
            const mixer_in: u64 = if (lw.in_norm) |in_w| blk: {
                try ops.norm(m, s, sc.hidden.ptr, in_w.ptr, in_b, sc.norm_out.ptr, rows, m.norm_add_one);
                break :blk sc.norm_out.ptr;
            } else sc.hidden.ptr;

            if (lw.attn) |*aw| {
                const is_sw = c.layerKind(li) == .sliding_attention;
                const q_dst = if (c.attn_output_gate) sc.q_gate_buf.?.ptr else sc.q_buf.ptr;
                try ops.linear(m, t, s, mixer_in, &aw.q_proj, q_dst, rows);
                if (c.attn_output_gate) try ops.splitQGate(m, s, q_dst, sc.q_buf.ptr, rows);
                try ops.linear(m, t, s, mixer_in, &aw.k_proj, sc.k_buf.ptr, rows);
                try ops.linear(m, t, s, mixer_in, &aw.v_proj, sc.v_buf.ptr, rows);
                if (aw.q_norm) |qn| try ops.qkNorm(m, s, sc.q_buf.ptr, qn.ptr, c.heads, c.head_dim, rows, aw.qk_norm_full);
                if (aw.k_norm) |kn| try ops.qkNorm(m, s, sc.k_buf.ptr, kn.ptr, c.kv_heads, c.head_dim, rows, aw.qk_norm_full);

                const kv_off = @as(u64, lw.attn_idx) * cache.layer_stride_bytes;
                const kc_ptr = cache.k_buf.ptr + kv_off;
                const vc_ptr = cache.v_buf.ptr + kv_off;
                const use_local = is_sw and m.rope_local != null;
                const use_short = !use_local and m.rope_short != null and pos + rows <= @as(u32, @intFromFloat(@max(c.rope.orig_max_pos, 1.0)));
                const rf_ptr = if (use_local) m.rope_local.?.ptr else if (use_short) m.rope_short.?.ptr else m.rope_global.ptr;
                const msc: f32 = if (use_local) 1.0 else if (use_short) m.rope_short_mscale else m.rope_global_mscale;
                try ops.ropeKv(m, s, sc.q_buf.ptr, sc.k_buf.ptr, sc.v_buf.ptr, kc_ptr, vc_ptr, rf_ptr, pos, rows, cache.capacity, msc, c.isNoRope(li));
                const win: u32 = if (is_sw) c.sliding_window else 0;
                try ops.gqaAttn(m, t, s, sc.q_buf.ptr, kc_ptr, vc_ptr, sc.attn_out.ptr, pos, rows, cache.capacity, win);
                if (c.attn_output_gate) {
                    try ops.applyAttnGate(m, s, sc.attn_out.ptr, sc.q_gate_buf.?.ptr, rows, 0);
                } else if (aw.gate_proj) |*gp| {
                    try ops.linear(m, t, s, mixer_in, gp, sc.q_gate_buf.?.ptr, rows);
                    try ops.applyAttnGate(m, s, sc.attn_out.ptr, sc.q_gate_buf.?.ptr, rows, aw.gate_mode);
                }
                try ops.linear(m, t, s, sc.attn_out.ptr, &aw.o_proj, sc.residual.ptr, rows);
            } else if (lw.deltanet) |*gw| {
                try ops.linear(m, t, s, mixer_in, &gw.in_proj_qkv, sc.gdn_qkv.?.ptr, rows);
                try ops.linear(m, t, s, mixer_in, &gw.in_proj_z, sc.gdn_z.?.ptr, rows);
                try ops.linear(m, t, s, mixer_in, &gw.in_proj_a, sc.gdn_a.?.ptr, rows);
                try ops.linear(m, t, s, mixer_in, &gw.in_proj_b, sc.gdn_b.?.ptr, rows);
                const c_off = @as(u64, lw.linear_idx) * cache.conv_stride_bytes;
                const d_off = @as(u64, lw.linear_idx) * cache.delta_stride_bytes;
                try ops.gdnRun(m, t, s, gw, sc.gdn_qkv.?.ptr, sc.gdn_qkv_act.?.ptr, sc.gdn_z.?.ptr, sc.gdn_a.?.ptr, sc.gdn_b.?.ptr, sc.gdn_y.?.ptr, sc.gdn_out.?.ptr, cache.conv_states.?.ptr + c_off, cache.delta_states.?.ptr + d_off, rows);
                try ops.linear(m, t, s, sc.gdn_out.?.ptr, &gw.out_proj, sc.residual.ptr, rows);
            }

            const post_only = lw.in_norm == null and lw.pre_ff_norm == null;
            const mlp_in: u64 = if (post_only) blk: {
                if (lw.post_attn_norm) |pan| {
                    const pan_b: ?u64 = if (lw.post_attn_norm_b) |b| b.ptr else null;
                    try ops.norm(m, s, sc.residual.ptr, pan.ptr, pan_b, sc.residual.ptr, rows, m.norm_add_one);
                }
                try ops.addRes(m, s, sc.hidden.ptr, sc.residual.ptr, sc.hidden.ptr, total_h, c.residual_scale);
                break :blk sc.hidden.ptr;
            } else if (lw.pre_ff_norm) |pff| blk: {
                if (lw.post_attn_norm) |pan| {
                    const pan_b: ?u64 = if (lw.post_attn_norm_b) |b| b.ptr else null;
                    try ops.norm(m, s, sc.residual.ptr, pan.ptr, pan_b, sc.residual.ptr, rows, m.norm_add_one);
                }
                const pff_b: ?u64 = if (lw.pre_ff_norm_b) |b| b.ptr else null;
                try ops.fusedAddNorm(m, t, s, sc.hidden.ptr, sc.residual.ptr, pff.ptr, pff_b, sc.hidden.ptr, sc.norm_out.ptr, rows, m.norm_add_one, c.residual_scale);
                break :blk sc.norm_out.ptr;
            } else if (lw.post_attn_norm) |pan| blk: {
                const pan_b: ?u64 = if (lw.post_attn_norm_b) |b| b.ptr else null;
                try ops.fusedAddNorm(m, t, s, sc.hidden.ptr, sc.residual.ptr, pan.ptr, pan_b, sc.hidden.ptr, sc.norm_out.ptr, rows, m.norm_add_one, c.residual_scale);
                break :blk sc.norm_out.ptr;
            } else blk: {
                try ops.addRes(m, s, sc.hidden.ptr, sc.residual.ptr, sc.hidden.ptr, total_h, c.residual_scale);
                try ops.norm(m, s, sc.hidden.ptr, lw.in_norm.?.ptr, in_b, sc.norm_out.ptr, rows, m.norm_add_one);
                break :blk sc.norm_out.ptr;
            };

            if (lw.dense_mlp) |*mlp| {
                try ops.linear(m, t, s, mlp_in, &mlp.gate, sc.mlp_gate.ptr, rows);
                try ops.linear(m, t, s, mlp_in, &mlp.up, sc.mlp_up.ptr, rows);
                try ops.actMul(m, s, sc.mlp_gate.ptr, sc.mlp_up.ptr, sc.mlp_act.ptr, rows * c.intermediate);
                try ops.linear(m, t, s, sc.mlp_act.ptr, &mlp.down, sc.residual.ptr, rows);
            } else if (lw.moe) |*moe| {
                try self.runMoe(sc, moe, mlp_in, rows);
            }

            if (lw.post_ff_norm) |pfn| {
                const pfn_b: ?u64 = if (lw.post_ff_norm_b) |b| b.ptr else null;
                try ops.norm(m, s, sc.residual.ptr, pfn.ptr, pfn_b, sc.residual.ptr, rows, m.norm_add_one);
            }
            try ops.addRes(m, s, sc.hidden.ptr, sc.residual.ptr, sc.hidden.ptr, total_h, c.residual_scale);
        }
    }

    fn runMoe(self: *Day0CudaEngine, sc: *Scratch, moe: *const dm.MoeWeights, mlp_in: u64, rows: u32) !void {
        const m = self.model;
        const mc = m.cfg.moe.?;
        const s = self.stream;
        const t = self.tuner;
        for (0..rows) |r| {
            const x_row = mlp_in + @as(u64, r) * m.cfg.hidden * 2;
            const res_row = sc.residual.ptr + @as(u64, r) * m.cfg.hidden * 2;
            try ops.linear(m, t, s, x_row, &moe.router, sc.moe_logits.ptr, 1);
            try ops.moeRoute(m, s, sc.moe_logits.ptr, 0, false, sc.moe_ids.ptr, sc.moe_weights.ptr);
            for (0..mc.top_k) |k| {
                const slot: u32 = @intCast(k);
                try ops.moeLinear(m, s, x_row, &moe.gate, sc.moe_ids.ptr, sc.mlp_gate.ptr, slot);
                try ops.moeLinear(m, s, x_row, &moe.up, sc.moe_ids.ptr, sc.mlp_up.ptr, slot);
                try ops.actMul(m, s, sc.mlp_gate.ptr, sc.mlp_up.ptr, sc.mlp_act.ptr, mc.width);
                try ops.moeLinear(m, s, sc.mlp_act.ptr, &moe.down, sc.moe_ids.ptr, sc.moe_exp_out.ptr, slot);
                try ops.moeAccum(m, s, res_row, sc.moe_exp_out.ptr, sc.moe_weights.ptr, slot, k == 0);
            }
        }
        if (moe.shared_gate) |*sg| {
            try ops.linear(m, t, s, mlp_in, sg, sc.mlp_gate.ptr, rows);
            try ops.linear(m, t, s, mlp_in, &moe.shared_up.?, sc.mlp_up.ptr, rows);
            try ops.actMul(m, s, sc.mlp_gate.ptr, sc.mlp_up.ptr, sc.mlp_act.ptr, rows * mc.shared_width);
            try ops.linear(m, t, s, sc.mlp_act.ptr, &moe.shared_down.?, sc.moe_exp_out.ptr, rows);
            if (moe.shared_expert_gate) |seg| {
                try ops.sharedGateAccum(m, s, sc.residual.ptr, sc.moe_exp_out.ptr, mlp_in, seg.ptr, rows);
            } else {
                try ops.addRes(m, s, sc.residual.ptr, sc.moe_exp_out.ptr, sc.residual.ptr, rows * m.cfg.hidden, 1.0);
            }
        }
    }

    fn finishLogits(self: *Day0CudaEngine, cache: *StreamCache, sc: *Scratch, rows: u32, compute: bool) !void {
        if (!compute) return;
        const m = self.model;
        const s = self.stream;
        const last_row = sc.hidden.ptr + @as(u64, rows - 1) * m.cfg.hidden * 2;
        const fn_b: ?u64 = if (m.final_norm_b) |b| b.ptr else null;
        try ops.norm(m, s, last_row, m.final_norm.ptr, fn_b, sc.norm_out.ptr, 1, m.norm_add_one);
        const head = if (m.lm_head) |*lh| lh else &m.embed;
        try ops.linear(m, self.tuner, s, sc.norm_out.ptr, head, cache.logits.ptr, 1);
        try ops.logitPost(m, s, cache.logits.ptr);
        try ops.argmax(m, s, cache.logits.ptr, sc.argmax_vals.ptr, sc.argmax_ids.ptr, cache.argmax_out.ptr);
    }
};
