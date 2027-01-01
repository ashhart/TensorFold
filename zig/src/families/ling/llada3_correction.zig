//! LLaDA3.0 TVCE CorrectionHead: sequential 512-wide GRU + top-20 shortlist rescorer (Metal & CUDA shared).
const std = @import("std");

pub const pool_size: usize = 20;
pub const max_drafts: usize = 15;
pub const gru_hidden: usize = 512;
pub const key_dim: usize = 1024;
pub const strength_hidden: usize = 32;

/// True when `vocab` satisfies the 2-half x 128-bucket shortlist kernel geometry (>= 512, multiple of 256).
pub fn validShortlistVocab(vocab: usize) bool {
    return vocab >= 512 and (vocab & 255) == 0;
}

/// True when a LLaDA3 config satisfies self-spec admission geometry before per-layer right-conv checks.
pub fn admitsSelfSpecConfig(is_llada3: bool, has_soldiff: bool, block_size: u32, mask_token: ?u32, vocab: u32) bool {
    const mt = mask_token orelse return false;
    return is_llada3 and has_soldiff and block_size >= 2 and mt < vocab and validShortlistVocab(vocab);
}

/// Resolved per-round self-spec block geometry and whether TVCE CorrectionHead can run (`n_mask >= 2`).
pub const DraftPlan = struct {
    block: usize,
    n_mask: usize,
    want: usize,
    use_corr: bool,
    n_tok: usize,
    n_key: usize,
};

/// Compute block, mask count, and CorrectionHead eligibility without underflowing when `max_block == 2`.
pub fn planDraft(max_block: usize, depth: usize, has_corr: bool) !DraftPlan {
    if (max_block < 2 or max_block > max_drafts + 1) return error.InvalidDraftLength;
    const block: usize = if (depth <= 7 and max_block >= 8) 8 else max_block;
    const n_mask: usize = block - 1;
    const want: usize = @min(depth, n_mask);
    const use_corr = has_corr and n_mask >= 2;
    return .{
        .block = block,
        .n_mask = n_mask,
        .want = want,
        .use_corr = use_corr,
        .n_tok = if (use_corr) 2 + (n_mask - 2) * pool_size else 0,
        .n_key = if (use_corr) (n_mask - 1) * pool_size else 0,
    };
}

/// Host FP32/BF16 weights for the sequential GRU + TVCE step (~9 MiB; wide [D] GEMMs run on GPU).
pub const HostWeights = struct {
    width: usize,
    weight_hh: []f32, // [3 * 512, 512]
    proj_bf16: []f32, // [1024, 512] (rounded through bf16 to match llada3_correction.py)
    gate_bias: []f32, // [1024] (rounded through bf16)
    strength0_w: [strength_hidden * 4]f32, // [32, 4]
    strength0_b: [strength_hidden]f32, // [32]
    strength2_w: [strength_hidden]f32, // [1, 32]
    strength2_b: f32,
    has_learned_power: bool,
    scale_weight: [strength_hidden]f32 = @splat(0),
    preview: []f32 = &.{}, // [width] when has_learned_power

    pub fn deinit(self: *HostWeights, gpa: std.mem.Allocator) void {
        gpa.free(self.weight_hh);
        gpa.free(self.proj_bf16);
        gpa.free(self.gate_bias);
        if (self.preview.len > 0) gpa.free(self.preview);
        self.* = undefined;
    }
};

/// Precomputed per-round inputs (produced by preview pass + 4 batched GPU GEMMs).
pub const RoundInputs = struct {
    /// Number of draft positions (7 or 15; for LLaDA3.0-Air-Preview B16, n = 15).
    n: usize,
    /// Anchor (pending) token ID, and first sampled/greedy draft token ID (position 0).
    anchor: u32,
    first_token: u32,
    /// Shortlist candidate IDs [n][20] and full-vocab log-probabilities [n][20].
    ids: []const u32,
    lp: []const f32,
    /// Preview post-norm hidden states [n][width] in BF16 (only rows 1..n used for preview dot).
    hidden_bf16: []const u16,
    /// Precomputed token_weight @ embed([anchor, first_token, ids[1..n-1, 0..20]]) -> [2 + (n-2)*20][1536].
    tok_inputs: []const f32,
    /// L2 norms of embed([anchor, first_token, ids[1..n-1, 0..20]]) -> [2 + (n-2)*20].
    tok_norms: []const f32,
    /// Precomputed context_weight @ l2_norm(hidden[0..n-1]) -> [n-1][1536].
    context: []const f32,
    /// Precomputed gate_weight @ hidden[1..n] (without bias; bias added here) -> [n-1][1024].
    gate_raw: []const f32,
    /// Precomputed key_weight @ rms_norm(embed(ids[1..n, 0..20])) -> [(n-1)*20][1024] BF16.
    keys_bf16: []const u16,
};

pub inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

pub inline fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7FFF_FFFF) > 0x7F80_0000) return @truncate((u >> 16) | 0x0040);
    const lsb: u32 = (u >> 16) & 1;
    return @truncate((u +% (0x7FFF + lsb)) >> 16);
}

pub inline fn roundBf16(x: f32) f32 {
    return bf16ToF32(f32ToBf16(x));
}

inline fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

inline fn silu(x: f32) f32 {
    return x * sigmoid(x);
}

/// SIMD 8-wide dot product on 32-aligned slices (matches standard FP32 matvec precision).
fn dotSimd(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len and a.len % 8 == 0);
    const V = @Vector(8, f32);
    var acc0: V = @splat(0.0);
    var acc1: V = @splat(0.0);
    var i: usize = 0;
    while (i + 16 <= a.len) : (i += 16) {
        const a0: V = a[i..][0..8].*;
        const b0: V = b[i..][0..8].*;
        const a1: V = a[i + 8 ..][0..8].*;
        const b1: V = b[i + 8 ..][0..8].*;
        acc0 = @mulAdd(V, a0, b0, acc0);
        acc1 = @mulAdd(V, a1, b1, acc1);
    }
    while (i < a.len) : (i += 8) {
        const a0: V = a[i..][0..8].*;
        const b0: V = b[i..][0..8].*;
        acc0 = @mulAdd(V, a0, b0, acc0);
    }
    return @reduce(.Add, acc0 + acc1);
}

/// SIMD dot product of BF16 vector with FP32 vector (length % 8 == 0).
fn dotBf16F32(a_bf16: []const u16, b: []const f32) f32 {
    std.debug.assert(a_bf16.len == b.len and a_bf16.len % 8 == 0);
    const V = @Vector(8, f32);
    var acc: V = @splat(0.0);
    var i: usize = 0;
    while (i < a_bf16.len) : (i += 8) {
        var av: [8]f32 = undefined;
        inline for (0..8) |j| av[j] = bf16ToF32(a_bf16[i + j]);
        const a0: V = av;
        const b0: V = b[i..][0..8].*;
        acc = @mulAdd(V, a0, b0, acc);
    }
    return @reduce(.Add, acc);
}

/// Prepare normalized hidden and embedding buffers for the 4 batched GPU CorrectionHead GEMMs.
pub fn prepareGemmInputs(
    width: usize,
    vocab: usize,
    n: usize,
    anchor: u32,
    first_token: u32,
    ids: []const u32,
    hidden_bf16: []const u16,
    embed_bf16: []const u16,
    ctx_in_bf16: []u16,
    tok_in_bf16: []u16,
    tok_norms: []f32,
    key_in_bf16: []u16,
) !void {
    if (n < 2 or n > max_drafts) return error.InvalidDraftLength;
    if (anchor >= vocab or first_token >= vocab) return error.LingTokenOutOfRange;
    if (ids.len < n * pool_size or hidden_bf16.len < n * width) return error.InvalidDraftLength;
    const n_tok = 2 + (n - 2) * pool_size;
    const n_key = (n - 1) * pool_size;
    if (ctx_in_bf16.len < (n - 1) * width or tok_in_bf16.len < n_tok * width or tok_norms.len < n_tok or key_in_bf16.len < n_key * width) {
        return error.InvalidDraftLength;
    }

    // 1. L2-normalized context hidden states for rows 0..n-1.
    for (0..n - 1) |r| {
        const src = hidden_bf16[r * width ..][0..width];
        const dst = ctx_in_bf16[r * width ..][0..width];
        var ss: f32 = 0.0;
        for (src) |b| {
            const v = bf16ToF32(b);
            ss += v * v;
        }
        const inv = 1.0 / @max(@sqrt(ss), 1e-12);
        for (src, dst) |b, *out| out.* = f32ToBf16(bf16ToF32(b) * inv);
    }

    // 2. Gather token embeddings + L2 norms for anchor, first_token, and ids[1..n-1, 0..20].
    const copyEmbedNorm = struct {
        fn run(emb: []const u16, w: usize, v: usize, tok: u32, dst: []u16) !f32 {
            if (tok >= v) return error.LingTokenOutOfRange;
            const src = emb[@as(usize, tok) * w ..][0..w];
            @memcpy(dst, src);
            var ss: f32 = 0.0;
            for (src) |b| {
                const fv = bf16ToF32(b);
                ss += fv * fv;
            }
            return @sqrt(ss);
        }
    }.run;

    tok_norms[0] = try copyEmbedNorm(embed_bf16, width, vocab, anchor, tok_in_bf16[0..width]);
    tok_norms[1] = try copyEmbedNorm(embed_bf16, width, vocab, first_token, tok_in_bf16[width..][0..width]);
    for (1..n - 1) |step_i| {
        for (0..pool_size) |m| {
            const tid = ids[step_i * pool_size + m];
            const row = 2 + (step_i - 1) * pool_size + m;
            tok_norms[row] = try copyEmbedNorm(embed_bf16, width, vocab, tid, tok_in_bf16[row * width ..][0..width]);
        }
    }

    // 3. RMSNorm (eps=1e-5) of embeddings for keys ids[1..n, 0..20].
    const inv_w: f32 = 1.0 / @as(f32, @floatFromInt(width));
    for (1..n) |step_i| {
        for (0..pool_size) |m| {
            const tid = ids[step_i * pool_size + m];
            if (tid >= vocab) return error.LingTokenOutOfRange;
            const src = embed_bf16[@as(usize, tid) * width ..][0..width];
            const dst = key_in_bf16[((step_i - 1) * pool_size + m) * width ..][0..width];
            var ss: f32 = 0.0;
            for (src) |b| {
                const fv = bf16ToF32(b);
                ss += fv * fv;
            }
            const rstd = 1.0 / @sqrt(ss * inv_w + 1e-5);
            for (src, dst) |b, *out| out.* = f32ToBf16(bf16ToF32(b) * rstd);
        }
    }
}

/// Prepare normalized hidden and embedding buffers from pre-gathered CUDA embeddings (`n >= 2`).
pub fn prepareGathered(
    width: usize,
    n: usize,
    hidden_bf16: []const u16,
    emb_bf16: []const u16,
    ctx_in_bf16: []u16,
    tok_in_bf16: []u16,
    tok_norms: []f32,
    key_in_bf16: []u16,
) void {
    std.debug.assert(n >= 2);
    const n_tok = 2 + (n - 2) * pool_size;
    const n_key = (n - 1) * pool_size;
    for (0..n - 1) |r| {
        const src = hidden_bf16[r * width ..][0..width];
        const dst = ctx_in_bf16[r * width ..][0..width];
        var ss: f32 = 0.0;
        for (src) |b| {
            const v = bf16ToF32(b);
            ss += v * v;
        }
        const inv = 1.0 / @max(@sqrt(ss), 1e-12);
        for (src, dst) |b, *out| out.* = f32ToBf16(bf16ToF32(b) * inv);
    }
    for (0..n_tok) |r| {
        const src = emb_bf16[r * width ..][0..width];
        @memcpy(tok_in_bf16[r * width ..][0..width], src);
        var ss: f32 = 0.0;
        for (src) |b| {
            const v = bf16ToF32(b);
            ss += v * v;
        }
        tok_norms[r] = @sqrt(ss);
    }
    const inv_w: f32 = 1.0 / @as(f32, @floatFromInt(width));
    for (0..n_key) |r| {
        const src = emb_bf16[(2 + r) * width ..][0..width];
        const dst = key_in_bf16[r * width ..][0..width];
        var ss: f32 = 0.0;
        for (src) |b| {
            const v = bf16ToF32(b);
            ss += v * v;
        }
        const rstd = 1.0 / @sqrt(ss * inv_w + 1e-5);
        for (src, dst) |b, *out| out.* = f32ToBf16(bf16ToF32(b) * rstd);
    }
}

/// Compute eta (strength) for position step `step` (0..n-2) and parent rank `rank` (0..20).
fn computeEta(w: *const HostWeights, inp: *const RoundInputs, step: usize, rank: usize) f32 {
    const prior_raw: f32 = if (rank < pool_size) inp.lp[step * pool_size + rank] else -10.0;
    const prior: f32 = std.math.clamp(prior_raw, -10.0, 0.0);
    const next_lp = inp.lp[(step + 1) * pool_size ..][0..pool_size];
    const gap: f32 = std.math.clamp(next_lp[0] - next_lp[1], 0.0, 10.0);
    const depth: f32 = @as(f32, @floatFromInt(step + 2)) / 15.0;
    const feat = [4]f32{
        depth,
        gap / 10.0,
        prior / 10.0,
        @as(f32, @floatFromInt(rank)) / @as(f32, @floatFromInt(pool_size)),
    };
    var eta_in: f32 = w.strength2_b;
    for (0..strength_hidden) |j| {
        const row = w.strength0_w[j * 4 ..][0..4];
        const pre = row[0] * feat[0] + row[1] * feat[1] + row[2] * feat[2] + row[3] * feat[3] + w.strength0_b[j];
        const h = silu(pre);
        eta_in += w.strength2_w[j] * h;
    }
    return 2.0 * sigmoid(eta_in);
}

/// Run the sequential 512-wide GRU + top-20 rescorer and write `out_tokens[0..inp.n]` (greedy).
pub fn draftGreedy(w: *const HostWeights, inp: *const RoundInputs, out_tokens: []u32) !void {
    const n = inp.n;
    if (n < 2 or n > max_drafts or out_tokens.len < n) return error.InvalidDraftLength;
    const n_tok = 2 + (n - 2) * pool_size;
    if (inp.ids.len < n * pool_size or inp.lp.len < n * pool_size or
        inp.tok_inputs.len < n_tok * 3 * gru_hidden or inp.tok_norms.len < n_tok or
        inp.context.len < (n - 1) * 3 * gru_hidden or inp.gate_raw.len < (n - 1) * key_dim or
        inp.keys_bf16.len < (n - 1) * pool_size * key_dim)
    {
        return error.InvalidDraftLength;
    }

    // Initial GRU state from anchor (zero prior hidden state, no preview context).
    var state: [gru_hidden]f32 = undefined;
    const init_z = inp.tok_inputs[gru_hidden .. 2 * gru_hidden];
    const init_n = inp.tok_inputs[2 * gru_hidden .. 3 * gru_hidden];
    for (0..gru_hidden) |k| {
        state[k] = (1.0 - sigmoid(init_z[k])) * std.math.tanh(init_n[k]);
    }

    out_tokens[0] = inp.first_token;
    var rank: usize = pool_size;
    for (0..pool_size) |m| {
        if (inp.ids[m] == inp.first_token) {
            rank = m;
            break;
        }
    }

    var state_bf16: [gru_hidden]f32 = undefined;
    var query: [key_dim]f32 = undefined;
    var gi: [3 * gru_hidden]f32 = undefined;
    var hh: [3 * gru_hidden]f32 = undefined;

    for (1..n) |i| {
        const step = i - 1;
        const parent_idx: usize = if (i == 1) 1 else (2 + (i - 2) * pool_size + rank);
        const p_in = inp.tok_inputs[parent_idx * 3 * gru_hidden ..][0 .. 3 * gru_hidden];
        const p_norm = inp.tok_norms[parent_idx];
        const ctx = inp.context[step * 3 * gru_hidden ..][0 .. 3 * gru_hidden];
        for (0..3 * gru_hidden) |k| gi[k] = p_in[k] + ctx[k] * p_norm;

        for (0..3 * gru_hidden) |k| {
            hh[k] = dotSimd(w.weight_hh[k * gru_hidden ..][0..gru_hidden], &state);
        }
        for (0..gru_hidden) |k| {
            const r_gate = sigmoid(gi[k] + hh[k]);
            const z_gate = sigmoid(gi[gru_hidden + k] + hh[gru_hidden + k]);
            const new_val = std.math.tanh(gi[2 * gru_hidden + k] + r_gate * hh[2 * gru_hidden + k]);
            state[k] = new_val + z_gate * (state[k] - new_val);
            state_bf16[k] = roundBf16(state[k]);
        }

        const g_raw = inp.gate_raw[step * key_dim ..][0..key_dim];
        for (0..key_dim) |c| {
            const p_val = dotSimd(w.proj_bf16[c * gru_hidden ..][0..gru_hidden], &state_bf16);
            const g_val = sigmoid(roundBf16(g_raw[c] + w.gate_bias[c])) * 2.0;
            query[c] = roundBf16(p_val * g_val);
        }

        const eta = computeEta(w, inp, step, rank);
        const cand_ids = inp.ids[i * pool_size ..][0..pool_size];
        const cand_lp = inp.lp[i * pool_size ..][0..pool_size];
        const step_keys = inp.keys_bf16[step * pool_size * key_dim ..][0 .. pool_size * key_dim];

        var best_score: f32 = -std.math.inf(f32);
        var best_m: usize = 0;
        for (0..pool_size) |m| {
            const delta = roundBf16(dotBf16F32(step_keys[m * key_dim ..][0..key_dim], &query));
            const score = cand_lp[m] + eta * delta;
            if (score > best_score) {
                best_score = score;
                best_m = m;
            }
        }
        rank = best_m;
        out_tokens[i] = cand_ids[best_m];
    }
}

test "llada3 correction head: zero-delta preserves native argmax and nonzero delta rescales candidate rank" {
    const t = std.testing;
    const a = t.allocator;
    const width: usize = 32;
    const n: usize = 4;

    var w = HostWeights{
        .width = width,
        .weight_hh = try a.alloc(f32, 3 * gru_hidden * gru_hidden),
        .proj_bf16 = try a.alloc(f32, key_dim * gru_hidden),
        .gate_bias = try a.alloc(f32, key_dim),
        .strength0_w = @splat(0),
        .strength0_b = @splat(0),
        .strength2_w = @splat(0),
        .strength2_b = 0.0, // sigmoid(0) * 2 = 1.0
        .has_learned_power = false,
    };
    defer w.deinit(a);
    @memset(w.weight_hh, 0);
    @memset(w.proj_bf16, 0);
    @memset(w.gate_bias, 0);

    var ids: [n * pool_size]u32 = undefined;
    var lp: [n * pool_size]f32 = undefined;
    for (0..n) |pos| {
        for (0..pool_size) |m| {
            ids[pos * pool_size + m] = @intCast(100 + pos * 30 + m);
            lp[pos * pool_size + m] = -@as(f32, @floatFromInt(m)) * 0.5;
        }
    }
    const hidden = try a.alloc(u16, n * width);
    defer a.free(hidden);
    @memset(hidden, 0);
    const n_tok = 2 + (n - 2) * pool_size;
    const tok_in = try a.alloc(f32, n_tok * 3 * gru_hidden);
    defer a.free(tok_in);
    @memset(tok_in, 0);
    const tok_norms = try a.alloc(f32, n_tok);
    defer a.free(tok_norms);
    @memset(tok_norms, 1.0);
    const ctx = try a.alloc(f32, (n - 1) * 3 * gru_hidden);
    defer a.free(ctx);
    @memset(ctx, 0);
    const gate_raw = try a.alloc(f32, (n - 1) * key_dim);
    defer a.free(gate_raw);
    @memset(gate_raw, 0);
    const keys = try a.alloc(u16, (n - 1) * pool_size * key_dim);
    defer a.free(keys);
    @memset(keys, 0);

    const inp = RoundInputs{
        .n = n,
        .anchor = 7,
        .first_token = ids[0],
        .ids = &ids,
        .lp = &lp,
        .hidden_bf16 = hidden,
        .tok_inputs = tok_in,
        .tok_norms = tok_norms,
        .context = ctx,
        .gate_raw = gate_raw,
        .keys_bf16 = keys,
    };

    var out: [n]u32 = undefined;
    try draftGreedy(&w, &inp, &out);
    for (0..n) |pos| try t.expectEqual(ids[pos * pool_size], out[pos]);

    // Drive state[0] > 0, proj[0, 0] = 1.0, and candidate m=3 key[0] = 4.0 to flip pos=1 selection to m=3.
    tok_in[1 * 3 * gru_hidden + 2 * gru_hidden + 0] = 2.0; // inn[0] for first_token -> new_val = tanh(2) ~ 0.964
    w.proj_bf16[0] = 1.0;
    keys[0 * pool_size * key_dim + 3 * key_dim + 0] = f32ToBf16(4.0);
    try draftGreedy(&w, &inp, &out);
    try t.expectEqual(ids[0], out[0]);
    try t.expectEqual(ids[1 * pool_size + 3], out[1]);
}

test "llada3 self-spec: block_size == 2 skips CorrectionHead without underflow and vocab guard fails closed" {
    const t = std.testing;
    // block_size == 2 -> n_mask == 1: CorrectionHead must be gated off so n_mask - 2 never underflows.
    const p2 = try planDraft(2, 1, true);
    try t.expectEqual(@as(usize, 2), p2.block);
    try t.expectEqual(@as(usize, 1), p2.n_mask);
    try t.expectEqual(@as(usize, 1), p2.want);
    try t.expect(!p2.use_corr);
    try t.expectEqual(@as(usize, 0), p2.n_tok);
    try t.expectEqual(@as(usize, 0), p2.n_key);

    // Depth larger than n_mask clamps cleanly when block_size == 2.
    const p2_clamp = try planDraft(2, 4, true);
    try t.expectEqual(@as(usize, 1), p2_clamp.want);
    try t.expect(!p2_clamp.use_corr);

    // block_size == 3 -> n_mask == 2: smallest CorrectionHead-eligible shape.
    const p3 = try planDraft(3, 2, true);
    try t.expectEqual(@as(usize, 3), p3.block);
    try t.expectEqual(@as(usize, 2), p3.n_mask);
    try t.expect(p3.use_corr);
    try t.expectEqual(@as(usize, 2), p3.n_tok);
    try t.expectEqual(@as(usize, 20), p3.n_key);

    // Adaptive block=8 vs block=16 sizing and refusal of block < 2.
    const p8 = try planDraft(16, 4, true);
    try t.expectEqual(@as(usize, 8), p8.block);
    try t.expectEqual(@as(usize, 7), p8.n_mask);
    try t.expectEqual(@as(usize, 4), p8.want);
    try t.expect(p8.use_corr);
    try t.expectEqual(@as(usize, 2 + 5 * pool_size), p8.n_tok);
    try t.expectEqual(@as(usize, 6 * pool_size), p8.n_key);

    const p16 = try planDraft(16, 12, true);
    try t.expectEqual(@as(usize, 16), p16.block);
    try t.expectEqual(@as(usize, 15), p16.n_mask);
    try t.expect(p16.use_corr);
    try t.expectEqual(@as(usize, 2 + 13 * pool_size), p16.n_tok);
    try t.expectEqual(@as(usize, 14 * pool_size), p16.n_key);

    try t.expectError(error.InvalidDraftLength, planDraft(1, 1, true));
    try t.expectError(error.InvalidDraftLength, planDraft(max_drafts + 2, 1, true));

    // Direct CorrectionHead calls also refuse n == 1 without underflow.
    var empty_u16: [0]u16 = .{};
    var empty_f32: [0]f32 = .{};
    var one_ids: [pool_size]u32 = @splat(0);
    var one_lp: [pool_size]f32 = @splat(0);
    try t.expectError(error.InvalidDraftLength, prepareGemmInputs(
        32,
        512,
        1,
        0,
        0,
        &one_ids,
        &empty_u16,
        &empty_u16,
        &empty_u16,
        &empty_u16,
        &empty_f32,
        &empty_u16,
    ));
    var out1: [1]u32 = undefined;
    var dummy_w: HostWeights = undefined;
    const inp1: RoundInputs = .{
        .n = 1,
        .anchor = 0,
        .first_token = 0,
        .ids = &one_ids,
        .lp = &one_lp,
        .hidden_bf16 = &empty_u16,
        .tok_inputs = &empty_f32,
        .tok_norms = &empty_f32,
        .context = &empty_f32,
        .gate_raw = &empty_f32,
        .keys_bf16 = &empty_u16,
    };
    try t.expectError(error.InvalidDraftLength, draftGreedy(&dummy_w, &inp1, &out1));

    // Shortlist vocab admission invariant: >= 512 and multiple of 256.
    try t.expect(!validShortlistVocab(0));
    try t.expect(!validShortlistVocab(256));
    try t.expect(!validShortlistVocab(511));
    try t.expect(!validShortlistVocab(600));
    try t.expect(!validShortlistVocab(157179));
    try t.expect(validShortlistVocab(512));
    try t.expect(validShortlistVocab(157184));
    try t.expect(!admitsSelfSpecConfig(true, true, 32, 10, 256));
    try t.expect(!admitsSelfSpecConfig(true, true, 32, 10, 600));
    try t.expect(!admitsSelfSpecConfig(true, true, 32, 512, 512));
    try t.expect(!admitsSelfSpecConfig(true, true, 1, 10, 512));
    try t.expect(!admitsSelfSpecConfig(true, true, 32, null, 512));
    try t.expect(!admitsSelfSpecConfig(false, true, 32, 10, 512));
    try t.expect(!admitsSelfSpecConfig(true, false, 32, 10, 512));
    try t.expect(admitsSelfSpecConfig(true, true, 2, 10, 512));
    try t.expect(admitsSelfSpecConfig(true, true, 32, 156894, 157184));
}
