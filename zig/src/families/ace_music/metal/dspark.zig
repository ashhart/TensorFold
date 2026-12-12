//! Metal BF16 DSpark 5-layer speculative draft model with rank-256 Markov head for ACE-Music-V1-Flash.
const std = @import("std");
const st = @import("core").safetensors;
const Gpu = @import("gpu.zig").Gpu;
const k = @import("kernels.zig");
const ql = @import("qwen_layer.zig");
const lm_mod = @import("lm.zig");
const rel = @import("../release.zig");
const prompt = @import("../prompt.zig");
const samp = @import("../sampling.zig");

pub const draft_layers: usize = 5;
pub const draft_rot_dim: usize = 256;
pub const max_draft_block: usize = 8;
pub const max_cands: usize = 1024;
pub const cache_cap: usize = lm_mod.max_ctx + max_draft_block;

const DraftLayerWeights = struct {
    in_norm: u64,
    post_norm: u64,
    q_proj: u64,
    k_proj: u64,
    v_proj: u64,
    o_proj: u64,
    q_norm: u64,
    k_norm: u64,
    gate_proj: u64,
    up_proj: u64,
    down_proj: u64,
};

pub const DraftProposal = struct {
    count: usize,
    tokens: [max_draft_block]u32,
    rows: [max_draft_block]u32,
    cand_lens: [max_draft_block]usize,
    cands: [max_draft_block][max_cands]samp.Candidate,

    pub fn candsAt(self: *const DraftProposal, i: usize) []const samp.Candidate {
        return self.cands[i][0..self.cand_lens[i]];
    }
};

pub const DSpark = struct {
    gpa: std.mem.Allocator,
    g: *Gpu,
    vocab_size: usize,
    mask_token_id: u32,
    block_size: usize,
    markov_rank: usize,
    rope_theta: f32,
    fc_w: u64,
    hidden_norm_w: u64,
    norm_w: u64,
    markov_w1: u64,
    markov_w2: u64,
    layers: [draft_layers]DraftLayerWeights,
    kv_k: [draft_layers]u64,
    kv_v: [draft_layers]u64,
    context: usize = 0,
    ids_buf: u64,
    hidden_buf: u64,
    normed_buf: u64,
    q_buf: u64,
    k_buf: u64,
    v_buf: u64,
    q_rot_buf: u64,
    attn_buf: u64,
    mixed_buf: u64,
    gate_buf: u64,
    up_buf: u64,
    logits_buf: u64,

    pub fn load(gpa: std.mem.Allocator, io: std.Io, g: *Gpu, dir: []const u8, meta: *const rel.Release) !*DSpark {
        const dmeta = meta.drafter orelse return error.MissingDrafter;
        const self = try gpa.create(DSpark);
        errdefer gpa.destroy(self);
        const prev_owner = g.own(self);
        defer _ = g.own(prev_owner);
        errdefer g.release(self);

        const path = try std.fs.path.join(gpa, &.{ dir, "drafter", "model.safetensors" });
        defer gpa.free(path);
        var file = try st.File.open(gpa, io, path);
        defer file.close(io);

        self.gpa = gpa;
        self.g = g;
        self.vocab_size = meta.lm.vocab_size;
        self.mask_token_id = dmeta.mask_token_id;
        self.block_size = @min(dmeta.block_size, max_draft_block);
        self.markov_rank = dmeta.markov_rank;
        self.rope_theta = @floatCast(dmeta.rope_theta);
        self.context = 0;

        self.fc_w = try ql.uploadTensor(g, &file, "fc.weight", .bf16);
        self.hidden_norm_w = try ql.uploadTensor(g, &file, "hidden_norm.weight", .bf16);
        self.norm_w = try ql.uploadTensor(g, &file, "norm.weight", .bf16);
        self.markov_w1 = try ql.uploadTensor(g, &file, "markov_head.markov_w1.weight", .bf16);
        self.markov_w2 = try ql.uploadTensor(g, &file, "markov_head.markov_w2.weight", .bf16);

        var buf: [128]u8 = undefined;
        for (0..draft_layers) |i| {
            self.layers[i] = .{
                .in_norm = try ql.uploadTensor(g, &file, try std.fmt.bufPrint(&buf, "layers.{d}.input_layernorm.weight", .{i}), .bf16),
                .post_norm = try ql.uploadTensor(g, &file, try std.fmt.bufPrint(&buf, "layers.{d}.post_attention_layernorm.weight", .{i}), .bf16),
                .q_proj = try ql.uploadTensor(g, &file, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.q_proj.weight", .{i}), .bf16),
                .k_proj = try ql.uploadTensor(g, &file, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.k_proj.weight", .{i}), .bf16),
                .v_proj = try ql.uploadTensor(g, &file, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.v_proj.weight", .{i}), .bf16),
                .o_proj = try ql.uploadTensor(g, &file, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.o_proj.weight", .{i}), .bf16),
                .q_norm = try ql.uploadTensor(g, &file, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.q_norm.weight", .{i}), .bf16),
                .k_norm = try ql.uploadTensor(g, &file, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.k_norm.weight", .{i}), .bf16),
                .gate_proj = try ql.uploadTensor(g, &file, try std.fmt.bufPrint(&buf, "layers.{d}.mlp.gate_proj.weight", .{i}), .bf16),
                .up_proj = try ql.uploadTensor(g, &file, try std.fmt.bufPrint(&buf, "layers.{d}.mlp.up_proj.weight", .{i}), .bf16),
                .down_proj = try ql.uploadTensor(g, &file, try std.fmt.bufPrint(&buf, "layers.{d}.mlp.down_proj.weight", .{i}), .bf16),
            };
        }

        const kv_bytes = cache_cap * ql.attn_kv_dim * 2;
        for (0..draft_layers) |i| {
            self.kv_k[i] = try g.alloc(kv_bytes);
            self.kv_v[i] = try g.alloc(kv_bytes);
        }

        const cap = lm_mod.prefill_chunk;
        const d = lm_mod.hidden_size;
        const inter = lm_mod.inter_size;
        self.ids_buf = try g.alloc(max_draft_block * 4);
        self.hidden_buf = try g.alloc(cap * d * 2);
        self.normed_buf = try g.alloc(cap * d * 2);
        self.q_buf = try g.alloc(max_draft_block * ql.attn_q_dim * 2);
        self.k_buf = try g.alloc(cap * ql.attn_kv_dim * 2);
        self.v_buf = try g.alloc(cap * ql.attn_kv_dim * 2);
        self.q_rot_buf = try g.alloc(max_draft_block * ql.attn_q_dim * 2);
        self.attn_buf = try g.alloc(max_draft_block * ql.attn_q_dim * 2);
        self.mixed_buf = try g.alloc(max_draft_block * d * 2);
        self.gate_buf = try g.alloc(max_draft_block * inter * 2);
        self.up_buf = try g.alloc(max_draft_block * inter * 2);
        self.logits_buf = try g.alloc(max_draft_block * self.vocab_size * 4);
        return self;
    }

    pub fn deinit(self: *DSpark) void {
        self.g.release(self);
        self.gpa.destroy(self);
    }

    pub fn reset(self: *DSpark) void {
        self.context = 0;
    }

    /// Projects committed target hidden taps ([rows, 5 * 2048]) into all 5 draft KV caches.
    pub fn append(self: *DSpark, taps_gpu: u64, rows: usize) !void {
        if (rows == 0) return;
        if (self.context + rows > lm_mod.max_ctx) return error.ContextOverflow;
        const g = self.g;
        const d = lm_mod.hidden_size;
        const fc_in = lm_mod.tap_count * d;
        k.linearBf16(g, self.fc_w, taps_gpu, null, self.normed_buf, rows, d, fc_in, fc_in, d, false);
        k.rmsnorm(g, self.normed_buf, null, self.hidden_norm_w, self.hidden_buf, rows, d, ql.rms_eps);
        for (0..draft_layers) |i| {
            const lw = &self.layers[i];
            k.rmsnorm(g, self.hidden_buf, null, lw.in_norm, self.normed_buf, rows, d, ql.rms_eps);
            k.linearBf16(g, lw.k_proj, self.normed_buf, null, self.k_buf, rows, ql.attn_kv_dim, d, d, ql.attn_kv_dim, false);
            k.linearBf16(g, lw.v_proj, self.normed_buf, null, self.v_buf, rows, ql.attn_kv_dim, d, d, ql.attn_kv_dim, false);
            k.qkRopeGate(g, g.dummy, self.k_buf, self.v_buf, lw.q_norm, lw.k_norm, g.dummy, g.dummy, self.kv_k[i], self.kv_v[i], rows, 0, ql.attn_kv_heads, ql.attn_head_dim, draft_rot_dim, self.context, false, true, self.rope_theta, ql.rms_eps);
        }
        self.context += rows;
    }

    /// Proposes `count` tokens after `anchor` via non-causal attention + chained Markov bias head.
    pub fn draft(
        self: *DSpark,
        lm: *const lm_mod.LoopLM,
        anchor: u32,
        count: usize,
        stage: samp.Stage,
        vocab: prompt.Vocab,
        cfg: samp.StageSampling,
        history: []const u32,
        rng: *samp.Rng,
        out: *DraftProposal,
    ) !void {
        const c = @min(count, self.block_size);
        if (c == 0 or self.context + c > cache_cap) return error.InvalidDraftCount;
        const g = self.g;
        const d = lm_mod.hidden_size;
        const inter = lm_mod.inter_size;

        var block_ids: [max_draft_block]u32 = undefined;
        block_ids[0] = anchor;
        for (1..c) |i| block_ids[i] = self.mask_token_id;
        try g.put(self.ids_buf, std.mem.sliceAsBytes(block_ids[0..c]));

        k.embed(g, self.ids_buf, lm.embed_w, self.normed_buf, c, d);
        k.rmsnorm(g, self.normed_buf, null, self.hidden_norm_w, self.hidden_buf, c, d, ql.rms_eps);

        for (0..draft_layers) |i| {
            const lw = &self.layers[i];
            k.rmsnorm(g, self.hidden_buf, null, lw.in_norm, self.normed_buf, c, d, ql.rms_eps);
            k.linearBf16(g, lw.q_proj, self.normed_buf, null, self.q_buf, c, ql.attn_q_dim, d, d, ql.attn_q_dim, false);
            k.linearBf16(g, lw.k_proj, self.normed_buf, null, self.k_buf, c, ql.attn_kv_dim, d, d, ql.attn_kv_dim, false);
            k.linearBf16(g, lw.v_proj, self.normed_buf, null, self.v_buf, c, ql.attn_kv_dim, d, d, ql.attn_kv_dim, false);
            k.qkRopeGate(g, self.q_buf, self.k_buf, self.v_buf, lw.q_norm, lw.k_norm, self.q_rot_buf, g.dummy, self.kv_k[i], self.kv_v[i], c, ql.attn_heads, ql.attn_kv_heads, ql.attn_head_dim, draft_rot_dim, self.context, false, true, self.rope_theta, ql.rms_eps);
            k.attention(g, self.q_rot_buf, self.kv_k[i], self.kv_v[i], null, self.attn_buf, c, self.context + 1, self.context, ql.attn_heads, ql.attn_kv_heads, ql.attn_head_dim, false);
            k.linearBf16(g, lw.o_proj, self.attn_buf, null, self.mixed_buf, c, d, ql.attn_q_dim, ql.attn_q_dim, d, false);
            k.rmsnorm(g, self.hidden_buf, self.mixed_buf, lw.post_norm, self.normed_buf, c, d, ql.rms_eps);
            k.linearBf16(g, lw.gate_proj, self.normed_buf, null, self.gate_buf, c, inter, d, d, inter, false);
            k.linearBf16(g, lw.up_proj, self.normed_buf, null, self.up_buf, c, inter, d, d, inter, false);
            k.swiglu(g, self.gate_buf, self.up_buf, self.gate_buf, c * inter);
            k.linearBf16(g, lw.down_proj, self.gate_buf, null, self.hidden_buf, c, d, inter, inter, d, true);
        }
        k.rmsnorm(g, self.hidden_buf, null, self.norm_w, self.normed_buf, c, d, ql.rms_eps);

        const is_music = (stage == .music);
        const n_out = if (is_music) lm.music_vocab.ids_host.len else self.vocab_size;
        const subset_gpu: ?u64 = if (is_music) lm.music_vocab.ids_gpu else null;
        if (subset_gpu) |sub| {
            k.logitsSubset(g, lm.embed_w, self.normed_buf, sub, self.logits_buf, c, n_out, d);
        } else {
            k.logitsFull(g, lm.embed_w, self.normed_buf, self.logits_buf, c, n_out, d);
        }

        out.count = c;
        const win_keep = @min(history.len, @as(usize, cfg.window));
        var hist_buf: [128]u32 = undefined;
        @memcpy(hist_buf[0..win_keep], history[history.len - win_keep ..]);
        var hist_len = win_keep;
        var prev_tok = anchor;

        for (0..c) |slot| {
            const slot_logits_gpu = self.logits_buf + slot * n_out * 4;
            k.dsparkMarkov(g, self.markov_w1, self.markov_w2, subset_gpu, slot_logits_gpu, n_out, self.markov_rank, prev_tok);
            try g.flush();
            const logits = g.hostTyped(f32, slot_logits_gpu, n_out);
            if (!is_music) {
                samp.maskTextStage(logits, stage, vocab);
                samp.applyWindowPenalty(logits, hist_buf[0..hist_len], cfg.window, cfg.penalty, 0);
            } else {
                samp.applyWindowPenalty(logits[2..], hist_buf[0..hist_len], cfg.window, cfg.penalty, vocab.first_music);
            }
            const active = samp.filterDistribution(logits, cfg, &out.cands[slot]);
            out.cand_lens[slot] = active.len;
            const chosen_row: u32 = if (cfg.temperature <= 0.0) active[0].idx else blk: {
                const u = rng.uniform01();
                var cum: f64 = 0;
                for (active) |cand| {
                    cum += cand.prob;
                    if (u < cum) break :blk cand.idx;
                }
                break :blk active[active.len - 1].idx;
            };
            const tok = if (is_music) lm.music_vocab.ids_host[chosen_row] else chosen_row;
            out.rows[slot] = chosen_row;
            out.tokens[slot] = tok;
            if (hist_len < hist_buf.len) {
                hist_buf[hist_len] = tok;
                hist_len += 1;
            }
            prev_tok = tok;
        }
    }
};
