//! SiOQ CVQ W7: Provably Exact (0-ULP, Class A) Cauchy-Schwarz SLC-Resident `lm_head` Shortlist Verifier. Pairs with

const std = @import("std");

pub const Error = error{
    InvalidArg,
    OutOfMemory,
};

/// Conservative upward rounding factor for IEEE-754 dot-product & L2-norm rounding error. Guarantees `upper_bound >=
pub fn roundUpFactor(dim: usize) f64 {
    // 1 + (dim + 8) * eps_f32 gives an airtight mathematical envelope over f32 FMA/dot accumulation.
    const eps_f32: f64 = 1.1920928955078125e-7; // 2^-23
    return 1.0 + @as(f64, @floatFromInt(dim + 8)) * eps_f32;
}

/// Computes a mathematically conservative upper bound on `||h||_2` in `f64` (returns `NaN` on non-finite `h`).
pub fn hNorm2Upper(h: []const f32) f64 {
    var sum_sq: f64 = 0.0;
    for (h) |v| {
        if (!std.math.isFinite(v)) return std.math.nan(f64);
        const d: f64 = @floatCast(v);
        sum_sq += d * d;
    }
    if (!std.math.isFinite(sum_sq)) return std.math.inf(f64);
    const norm = @sqrt(sum_sq);
    return norm * roundUpFactor(h.len);
}

/// Precomputed L2-norm envelope over the cold vocabulary tail `[shortlist_len .. vocab_size)`.
pub const TailEnvelope = struct {
    vocab_size: usize,
    shortlist_len: usize,
    /// Global conservative upper bound `>= max_{v in [shortlist_len, vocab_size)} ||W_v||_2`.
    max_tail_norm: f32,
    /// Optional block size (rows per cold block) when `block_max_norms` is populated.
    block_rows: usize = 0,
    /// Optional per-cold-block conservative upper bounds `block_max_norms[b] >= max_{v in block b} ||W_v||_2`.
    block_max_norms: []const f32 = &.{},

    pub fn validate(self: TailEnvelope) Error!void {
        if (self.vocab_size == 0 or self.shortlist_len == 0 or self.shortlist_len > self.vocab_size) {
            return error.InvalidArg;
        }
        if (!std.math.isFinite(self.max_tail_norm) or self.max_tail_norm < 0.0) return error.InvalidArg;
        if (self.block_max_norms.len > 0) {
            if (self.block_rows == 0) return error.InvalidArg;
            const cold = self.vocab_size - self.shortlist_len;
            const expected_blocks = (cold + self.block_rows - 1) / self.block_rows;
            if (self.block_max_norms.len != expected_blocks) return error.InvalidArg;
            for (self.block_max_norms) |bn| {
                if (!std.math.isFinite(bn) or bn < 0.0) return error.InvalidArg;
            }
        }
    }
};

/// Builds a conservative global + block-level `TailEnvelope` from dense `f32` `lm_head` rows
pub fn buildTailEnvelope(
    alloc: std.mem.Allocator,
    weights: []const f32,
    vocab_size: usize,
    hidden_dim: usize,
    shortlist_len: usize,
    block_rows: usize,
) Error!struct { envelope: TailEnvelope, owned_blocks: []f32 } {
    if (vocab_size == 0 or hidden_dim == 0 or shortlist_len == 0 or shortlist_len > vocab_size) {
        return error.InvalidArg;
    }
    const need = std.math.mul(usize, vocab_size, hidden_dim) catch return error.InvalidArg;
    if (weights.len != need) return error.InvalidArg;

    const cold = vocab_size - shortlist_len;
    const n_blocks = if (block_rows > 0 and cold > 0) (cold + block_rows - 1) / block_rows else 0;
    const blocks = if (n_blocks > 0)
        alloc.alloc(f32, n_blocks) catch return error.OutOfMemory
    else
        alloc.alloc(f32, 0) catch return error.OutOfMemory;
    errdefer alloc.free(blocks);
    @memset(blocks, 0.0);

    var global_max: f64 = 0.0;
    const guard = roundUpFactor(hidden_dim);
    var v: usize = shortlist_len;
    while (v < vocab_size) : (v += 1) {
        const row = weights[v * hidden_dim ..][0..hidden_dim];
        var sq: f64 = 0.0;
        for (row) |w| {
            if (!std.math.isFinite(w)) return error.InvalidArg;
            const wd: f64 = @floatCast(w);
            sq += wd * wd;
        }
        // Round conservatively UP to f32 so the stored bound never underestimates ||W_v||_2.
        const norm_up: f64 = @sqrt(sq) * guard;
        const norm_f32: f32 = std.math.nextAfter(f32, @floatCast(norm_up), std.math.inf(f32));
        if (@as(f64, norm_f32) > global_max) global_max = @floatCast(norm_f32);
        if (n_blocks > 0) {
            const b = (v - shortlist_len) / block_rows;
            if (norm_f32 > blocks[b]) blocks[b] = norm_f32;
        }
    }

    return .{
        .envelope = .{
            .vocab_size = vocab_size,
            .shortlist_len = shortlist_len,
            .max_tail_norm = @floatCast(global_max),
            .block_rows = if (n_blocks > 0) block_rows else 0,
            .block_max_norms = blocks,
        },
        .owned_blocks = blocks,
    };
}

/// Validates a `SIOQ_AUX_SUBTYPE_DRAFT_VOCAB_MAP` permutation table (`permuted_row -> canonical_token_id`). Enforces
pub fn validateDraftVocabMap(alloc: std.mem.Allocator, vocab_map: []const u32, vocab_size: usize) Error!void {
    if (vocab_size == 0 or vocab_map.len != vocab_size) return error.InvalidArg;
    const seen = alloc.alloc(bool, vocab_size) catch return error.OutOfMemory;
    defer alloc.free(seen);
    @memset(seen, false);
    for (vocab_map) |tok| {
        if (tok >= vocab_size or seen[tok]) return error.InvalidArg;
        seen[tok] = true;
    }
}

/// Strict Cauchy-Schwarz early-exit decision for greedy (`temperature == 0.0`) decode. Returns `true` ONLY when
pub fn canSkipColdTail(
    top1_shortlist: f32,
    h_norm2_upper: f64,
    max_tail_norm: f32,
    temperature: f32,
) bool {
    if (!std.math.isFinite(temperature) or temperature != 0.0) return false;
    if (!std.math.isFinite(top1_shortlist) or !std.math.isFinite(h_norm2_upper) or !std.math.isFinite(max_tail_norm)) {
        return false;
    }
    if (h_norm2_upper < 0.0 or max_tail_norm < 0.0) return false;
    const upper_tail: f64 = @as(f64, @floatCast(max_tail_norm)) * h_norm2_upper;
    if (!std.math.isFinite(upper_tail)) return false;
    return @as(f64, @floatCast(top1_shortlist)) > upper_tail;
}

/// Cauchy-Schwarz certification for `SIOQ_TIER_I8_HEAD (12)` quantized shortlist logits: given quantized top-1 `(s1,
pub fn certifyI8HeadTop1(
    top1_quant_logit: f32,
    top1_err_l2: f32,
    runner_up_quant_logit: f32,
    runner_up_err_l2: f32,
    h_norm2_upper: f64,
    temperature: f32,
) bool {
    if (!std.math.isFinite(temperature) or temperature != 0.0) return false;
    if (!std.math.isFinite(top1_quant_logit) or !std.math.isFinite(runner_up_quant_logit) or
        !std.math.isFinite(top1_err_l2) or !std.math.isFinite(runner_up_err_l2) or
        !std.math.isFinite(h_norm2_upper)) return false;
    if (top1_err_l2 < 0.0 or runner_up_err_l2 < 0.0 or h_norm2_upper < 0.0) return false;
    const lo_top1: f64 = @as(f64, @floatCast(top1_quant_logit)) - @as(f64, @floatCast(top1_err_l2)) * h_norm2_upper;
    const hi_top2: f64 = @as(f64, @floatCast(runner_up_quant_logit)) + @as(f64, @floatCast(runner_up_err_l2)) * h_norm2_upper;
    if (!std.math.isFinite(lo_top1) or !std.math.isFinite(hi_top2)) return false;
    return lo_top1 > hi_top2;
}

pub const ShortlistResult = struct {
    /// Winning canonical token ID (matches brute-force full-vocab greedy argmax bit-for-bit!).
    token_id: u32,
    /// Exact winning logit value.
    logit: f32,
    /// Number of cold tail rows actually evaluated (`0` when global Cauchy-Schwarz bound succeeds).
    cold_rows_scanned: usize,
    /// Number of cold blocks pruned by block-level envelope.
    cold_blocks_pruned: usize,
    /// Whether full-vocab scan was forced (e.g., `temperature > 0` or non-finite guard).
    full_scan_forced: bool,
};

fn dotF32(row: []const f32, h: []const f32) f32 {
    var acc: f32 = 0.0;
    for (row, h) |w, x| {
        acc = @mulAdd(f32, w, x, acc);
    }
    return acc;
}

pub fn betterCandidate(logit: f32, tok: u32, best_logit: f32, best_tok: u32) bool {
    if (logit > best_logit) return true;
    if (logit == best_logit and tok < best_tok) return true;
    return false;
}

/// Evaluates greedy argmax over `weights[vocab_size][hidden_dim]` using the hot SLC shortlist `[0..K)` + exact
pub fn evalGreedyShortlist(
    weights: []const f32,
    h: []const f32,
    env: TailEnvelope,
    vocab_map: ?[]const u32,
    temperature: f32,
) Error!ShortlistResult {
    try env.validate();
    const hidden_dim = h.len;
    if (hidden_dim == 0) return error.InvalidArg;
    const need = std.math.mul(usize, env.vocab_size, hidden_dim) catch return error.InvalidArg;
    if (weights.len != need) return error.InvalidArg;
    if (vocab_map) |vm| if (vm.len != env.vocab_size) return error.InvalidArg;

    const h_norm_up = hNorm2Upper(h);

    // 1. Always evaluate hot SLC shortlist [0 .. shortlist_len)
    var best_logit: f32 = -std.math.inf(f32);
    var best_tok: u32 = std.math.maxInt(u32);
    for (0..env.shortlist_len) |r| {
        const s = dotF32(weights[r * hidden_dim ..][0..hidden_dim], h);
        const tok: u32 = if (vocab_map) |vm| vm[r] else @intCast(r);
        if (r == 0 or betterCandidate(s, tok, best_logit, best_tok)) {
            best_logit = s;
            best_tok = tok;
        }
    }

    // 2. Global Cauchy-Schwarz fast-path check (provably 0-ULP exact!)
    if (env.shortlist_len == env.vocab_size or canSkipColdTail(best_logit, h_norm_up, env.max_tail_norm, temperature)) {
        return .{
            .token_id = best_tok,
            .logit = best_logit,
            .cold_rows_scanned = 0,
            .cold_blocks_pruned = env.block_max_norms.len,
            .full_scan_forced = false,
        };
    }

    const force_full = !std.math.isFinite(temperature) or temperature != 0.0 or !std.math.isFinite(h_norm_up) or !std.math.isFinite(best_logit);

    // 3. Fallback: block-level Cauchy-Schwarz pruning (if greedy & finite), else full cold scan
    var cold_scanned: usize = 0;
    var blocks_pruned: usize = 0;
    if (!force_full and env.block_max_norms.len > 0) {
        const cold = env.vocab_size - env.shortlist_len;
        for (env.block_max_norms, 0..) |bn, b| {
            const r0 = env.shortlist_len + b * env.block_rows;
            const r1 = @min(env.vocab_size, env.shortlist_len + @min(cold, (b + 1) * env.block_rows));
            if (canSkipColdTail(best_logit, h_norm_up, bn, 0.0)) {
                blocks_pruned += 1;
                continue;
            }
            var r = r0;
            while (r < r1) : (r += 1) {
                const s = dotF32(weights[r * hidden_dim ..][0..hidden_dim], h);
                const tok: u32 = if (vocab_map) |vm| vm[r] else @intCast(r);
                if (betterCandidate(s, tok, best_logit, best_tok)) {
                    best_logit = s;
                    best_tok = tok;
                }
                cold_scanned += 1;
            }
        }
    } else {
        var r = env.shortlist_len;
        while (r < env.vocab_size) : (r += 1) {
            const s = dotF32(weights[r * hidden_dim ..][0..hidden_dim], h);
            const tok: u32 = if (vocab_map) |vm| vm[r] else @intCast(r);
            if (betterCandidate(s, tok, best_logit, best_tok)) {
                best_logit = s;
                best_tok = tok;
            }
            cold_scanned += 1;
        }
    }

    return .{
        .token_id = best_tok,
        .logit = best_logit,
        .cold_rows_scanned = cold_scanned,
        .cold_blocks_pruned = blocks_pruned,
        .full_scan_forced = force_full,
    };
}

/// Brute-force reference greedy argmax across all `vocab_size` rows (for 0-ULP verification).
pub fn evalFullRef(weights: []const f32, h: []const f32, vocab_size: usize, vocab_map: ?[]const u32) struct { token_id: u32, logit: f32 } {
    const d = h.len;
    var best_logit: f32 = -std.math.inf(f32);
    var best_tok: u32 = std.math.maxInt(u32);
    for (0..vocab_size) |r| {
        const s = dotF32(weights[r * d ..][0..d], h);
        const tok: u32 = if (vocab_map) |vm| vm[r] else @intCast(r);
        if (r == 0 or betterCandidate(s, tok, best_logit, best_tok)) {
            best_logit = s;
            best_tok = tok;
        }
    }
    return .{ .token_id = best_tok, .logit = best_logit };
}

pub const screen = @import("sioq_lm_head_screen.zig");
pub const max_certified_top_k = screen.max_certified_top_k;
pub const i8_group_size = screen.i8_group_size;
pub const split_k_lanes = screen.split_k_lanes;
pub const bf16ToF32 = screen.bf16ToF32;
pub const f32ToBf16Rne = screen.f32ToBf16Rne;
pub const dotBf16FixedSplitK = screen.dotBf16FixedSplitK;
pub const ScreenQuery = screen.ScreenQuery;
pub const I8ShadowHead = screen.I8ShadowHead;
pub const dotI8Shadow = screen.dotI8Shadow;
pub const TopKItem = screen.TopKItem;
pub const TopKScreenResult = screen.TopKScreenResult;
pub const evalFullBf16TopKRef = screen.evalFullBf16TopKRef;
pub const evalCertifiedTopK = screen.evalCertifiedTopK;
