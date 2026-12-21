//! Certified INT8 Cauchy-Schwarz screening and exact BF16 fixed split-K rescore.
const std = @import("std");
const shortlist = @import("sioq_lm_head_shortlist.zig");
const Error = shortlist.Error;
const hNorm2Upper = shortlist.hNorm2Upper;
const roundUpFactor = shortlist.roundUpFactor;
const betterCandidate = shortlist.betterCandidate;

// P2 Extension: Per-Row Cauchy-Schwarz INT8 Shadow Screening + Exact BF16 Fixed Split-K Rescore Supports greedy (T=0,

/// Maximum bounded top-K supported for certified zero-KLD screening (above this, fail closed to full BF16).
pub const max_certified_top_k: usize = 64;
/// Group size for `SIOQ_TIER_I8_HEAD (12)` per-group symmetric INT8 shadow weights.
pub const i8_group_size: usize = 32;
/// Fixed split-K lane width matching Metal `mv.metal` and CUDA fixed-order BF16 rescore.
pub const split_k_lanes: usize = 32;

pub inline fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub inline fn f32ToBf16Rne(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    if (std.math.isNan(v)) return 0x7fc0;
    return @truncate((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

/// Exact fixed split-K order BF16 dot product (32 lane chains of FMA + deterministic binary tree reduction).
pub fn dotBf16FixedSplitK(row_bf16: []const u16, x_bf16: []const u16) f32 {
    std.debug.assert(row_bf16.len == x_bf16.len);
    var lanes: [split_k_lanes]f32 = @splat(0.0);
    var i: usize = 0;
    while (i < row_bf16.len) : (i += 1) {
        const lane = i & (split_k_lanes - 1);
        lanes[lane] = @mulAdd(f32, bf16ToF32(x_bf16[i]), bf16ToF32(row_bf16[i]), lanes[lane]);
    }
    // Deterministic butterfly tree reduction (stride 1, 2, 4, 8, 16) matching simd_shuffle_xor / __shfl_xor_sync.
    var stride: usize = 1;
    while (stride < split_k_lanes) : (stride <<= 1) {
        var j: usize = 0;
        while (j < split_k_lanes) : (j += stride * 2) {
            lanes[j] = lanes[j] + lanes[j + stride];
        }
    }
    return lanes[0];
}

/// Sampling query descriptor determining whether certified zero-KLD screening is eligible.
pub const ScreenQuery = struct {
    temperature: f32 = 0.0,
    top_k: u32 = 0,
    top_p: f32 = 1.0,
    min_p: f32 = 0.0,
    /// When true (e.g. `CERT=1` margin verification), certifies at least top-2 exact BF16 logits & margin.
    need_top2_margin: bool = false,

    /// Returns the exact certified `k` (`1..=64`) if certified screening is mathematically zero-KLD exact, or `null`
    pub fn requiredK(q: ScreenQuery) ?usize {
        if (!std.math.isFinite(q.temperature) or q.temperature < 0.0) return null;
        if (!std.math.isFinite(q.top_p) or !std.math.isFinite(q.min_p)) return null;
        if (q.temperature == 0.0) {
            return if (q.need_top2_margin) 2 else 1;
        }
        // T > 0: certified zero-KLD ONLY when top_k is explicitly bounded in [1, 64]. Unbounded top_k == 0 or top_k >
        if (q.top_k == 0 or q.top_k > max_certified_top_k) return null;
        const k: usize = q.top_k;
        return if (q.need_top2_margin and k < 2) 2 else k;
    }
};

/// `SIOQ_TIER_I8_HEAD (12)` per-32 symmetric INT8 shadow head + conservative per-row Cauchy-Schwarz error bounds
pub const I8ShadowHead = struct {
    vocab_size: usize,
    hidden_dim: usize,
    groups_per_row: usize,
    /// Per-32 symmetric INT8 quantized shadow weights `[vocab_size][hidden_dim]`.
    q_codes: []i8,
    /// Per-32 group scales `[vocab_size][groups_per_row]` (`amax / 127.0`).
    scales: []f32,
    /// Conservative per-row Cauchy-Schwarz error bound `c_r` `[vocab_size]` (always finite, >= 0, rounded UP).
    c_bounds: []f32,

    pub fn deinit(self: *I8ShadowHead, alloc: std.mem.Allocator) void {
        alloc.free(self.q_codes);
        alloc.free(self.scales);
        alloc.free(self.c_bounds);
        self.* = undefined;
    }

    /// Quantizes BF16 `head.weight` `[vocab_size][hidden_dim]` once at load into `I8ShadowHead` with mathematically
    pub fn buildFromBf16(
        alloc: std.mem.Allocator,
        w_bf16: []const u16,
        vocab_size: usize,
        hidden_dim: usize,
    ) Error!I8ShadowHead {
        if (vocab_size == 0 or hidden_dim == 0) return error.InvalidArg;
        const need = std.math.mul(usize, vocab_size, hidden_dim) catch return error.InvalidArg;
        if (w_bf16.len != need) return error.InvalidArg;
        const groups_per_row = (hidden_dim + i8_group_size - 1) / i8_group_size;

        const q_codes = alloc.alloc(i8, need) catch return error.OutOfMemory;
        errdefer alloc.free(q_codes);
        const scales = alloc.alloc(f32, vocab_size * groups_per_row) catch return error.OutOfMemory;
        errdefer alloc.free(scales);
        const c_bounds = alloc.alloc(f32, vocab_size) catch return error.OutOfMemory;
        errdefer alloc.free(c_bounds);

        // Slack absorbs worst-case FP32 dot rounding differences between exact BF16 fixed split-K and INT8 shadow.
        const eps_f32: f64 = 1.1920928955078125e-7; // 2^-23
        const two_neg_10: f64 = 1.0 / 1024.0; // 2^-10
        const fp_slack: f64 = @max(two_neg_10, 2.0 * @as(f64, @floatFromInt(hidden_dim + 16)) * eps_f32);
        const guard = roundUpFactor(hidden_dim);

        for (0..vocab_size) |r| {
            const w_row = w_bf16[r * hidden_dim ..][0..hidden_dim];
            const q_row = q_codes[r * hidden_dim ..][0..hidden_dim];
            const s_row = scales[r * groups_per_row ..][0..groups_per_row];

            var err_sq: f64 = 0.0;
            var w_sq: f64 = 0.0;

            for (0..groups_per_row) |g| {
                const j0 = g * i8_group_size;
                const j1 = @min(hidden_dim, j0 + i8_group_size);
                var amax: f32 = 0.0;
                for (j0..j1) |j| {
                    const wf = bf16ToF32(w_row[j]);
                    if (!std.math.isFinite(wf)) return error.InvalidArg;
                    amax = @max(amax, @abs(wf));
                }
                const sc: f32 = if (amax > 0.0) amax / 127.0 else 0.0;
                s_row[g] = sc;
                const inv_sc: f32 = if (sc > 0.0) 1.0 / sc else 0.0;
                for (j0..j1) |j| {
                    const wf = bf16ToF32(w_row[j]);
                    const qi_f = if (sc > 0.0) @round(wf * inv_sc) else 0.0;
                    const qi_clamped: i8 = @intFromFloat(std.math.clamp(qi_f, -127.0, 127.0));
                    q_row[j] = qi_clamped;
                    const wq: f64 = @as(f64, @floatFromInt(qi_clamped)) * @as(f64, @floatCast(sc));
                    const wd: f64 = @floatCast(wf);
                    const diff = wd - wq;
                    err_sq += diff * diff;
                    w_sq += wd * wd;
                }
            }

            const c_f64 = (@sqrt(err_sq) + fp_slack * @sqrt(w_sq)) * guard;
            // Round strictly UP to f32 so the stored bound never underestimates c_r.
            const c_f32: f32 = std.math.nextAfter(f32, @floatCast(c_f64), std.math.inf(f32));
            c_bounds[r] = c_f32;
        }

        return .{
            .vocab_size = vocab_size,
            .hidden_dim = hidden_dim,
            .groups_per_row = groups_per_row,
            .q_codes = q_codes,
            .scales = scales,
            .c_bounds = c_bounds,
        };
    }

    /// Validates pre-packed `SIOQ_TIER_I8_HEAD (12)` buffers (copied into owned storage).
    pub fn buildFromPrepacked(
        alloc: std.mem.Allocator,
        q_codes: []const i8,
        scales: []const f32,
        c_bounds: []const f32,
        vocab_size: usize,
        hidden_dim: usize,
    ) Error!I8ShadowHead {
        if (vocab_size == 0 or hidden_dim == 0) return error.InvalidArg;
        const need = std.math.mul(usize, vocab_size, hidden_dim) catch return error.InvalidArg;
        const groups_per_row = (hidden_dim + i8_group_size - 1) / i8_group_size;
        if (q_codes.len != need or scales.len != vocab_size * groups_per_row or c_bounds.len != vocab_size) {
            return error.InvalidArg;
        }
        for (c_bounds) |cb| if (!std.math.isFinite(cb) or cb < 0.0) return error.InvalidArg;
        for (scales) |sc| if (!std.math.isFinite(sc) or sc < 0.0) return error.InvalidArg;
        const qc = alloc.dupe(i8, q_codes) catch return error.OutOfMemory;
        errdefer alloc.free(qc);
        const sc = alloc.dupe(f32, scales) catch return error.OutOfMemory;
        errdefer alloc.free(sc);
        const cb = alloc.dupe(f32, c_bounds) catch return error.OutOfMemory;
        return .{
            .vocab_size = vocab_size,
            .hidden_dim = hidden_dim,
            .groups_per_row = groups_per_row,
            .q_codes = qc,
            .scales = sc,
            .c_bounds = cb,
        };
    }
};

/// Computes the INT8 shadow dot product for one row against `x_f32`.
pub fn dotI8Shadow(q_row: []const i8, s_row: []const f32, x_f32: []const f32) f32 {
    const d = q_row.len;
    const ng = s_row.len;
    var acc: f32 = 0.0;
    for (0..ng) |g| {
        const j0 = g * i8_group_size;
        const j1 = @min(d, j0 + i8_group_size);
        var gsum: f32 = 0.0;
        for (j0..j1) |j| {
            gsum = @mulAdd(f32, @as(f32, @floatFromInt(q_row[j])), x_f32[j], gsum);
        }
        acc = @mulAdd(f32, gsum, s_row[g], acc);
    }
    return acc;
}

pub const TopKItem = struct {
    token_id: u32 = std.math.maxInt(u32),
    logit: f32 = -std.math.inf(f32),
};

pub const TopKScreenResult = struct {
    /// Exact BF16 top-K items sorted by `(logit desc, token_id asc)` in `[0..k)`.
    items: [max_certified_top_k]TopKItem = @splat(.{}),
    /// Number of certified exact top-K entries (`1..=64`).
    k: usize = 0,
    /// Number of rows actually evaluated in exact BF16 (`k` initial seeds + surviving candidates).
    survivors_rescored: usize = 0,
    /// Number of vocabulary rows mathematically pruned without touching BF16 weights.
    rows_pruned: usize = 0,
    /// True if query was unbounded, non-finite, or exceeded `max_survivors` (full BF16 scan used).
    fell_back_full: bool = false,
    /// Exact BF16 top-1 minus top-2 logit margin (`NaN` if `k < 2`).
    top2_margin: f32 = std.math.nan(f32),
};

fn insertTopK(buf: []TopKItem, len: *usize, cap: usize, cand: TopKItem) void {
    // Keep buf[0..len.*] sorted descending by (logit, lower token_id).
    var pos: usize = len.*;
    if (pos == cap) {
        if (!betterCandidate(cand.logit, cand.token_id, buf[cap - 1].logit, buf[cap - 1].token_id)) return;
        pos = cap - 1;
    } else {
        len.* += 1;
    }
    while (pos > 0 and betterCandidate(cand.logit, cand.token_id, buf[pos - 1].logit, buf[pos - 1].token_id)) {
        buf[pos] = buf[pos - 1];
        pos -= 1;
    }
    buf[pos] = cand;
}

/// Brute-force reference exact BF16 top-K using identical `dotBf16FixedSplitK` order (for 0-ULP verification).
pub fn evalFullBf16TopKRef(
    w_bf16: []const u16,
    x_bf16: []const u16,
    vocab_size: usize,
    k: usize,
    vocab_map: ?[]const u32,
) Error!TopKScreenResult {
    const d = x_bf16.len;
    if (vocab_size == 0 or d == 0 or k == 0 or k > max_certified_top_k or k > vocab_size) return error.InvalidArg;
    if (w_bf16.len != vocab_size * d) return error.InvalidArg;
    if (vocab_map) |vm| if (vm.len != vocab_size) return error.InvalidArg;

    var res: TopKScreenResult = .{ .k = k, .survivors_rescored = vocab_size, .rows_pruned = 0, .fell_back_full = true };
    var len: usize = 0;
    for (0..vocab_size) |r| {
        const s = dotBf16FixedSplitK(w_bf16[r * d ..][0..d], x_bf16);
        const tok: u32 = if (vocab_map) |vm| vm[r] else @intCast(r);
        insertTopK(res.items[0..k], &len, k, .{ .token_id = tok, .logit = s });
    }
    res.top2_margin = if (k >= 2) res.items[0].logit - res.items[1].logit else std.math.nan(f32);
    return res;
}

/// Certified zero-KLD `lm_head` screening + exact BF16 fixed split-K survivor rescore! - Computes `dot_q[r]` via
pub fn evalCertifiedTopK(
    alloc: std.mem.Allocator,
    shadow: *const I8ShadowHead,
    w_bf16: []const u16,
    x_bf16: []const u16,
    query: ScreenQuery,
    vocab_map: ?[]const u32,
    max_survivors: usize,
) Error!TopKScreenResult {
    const V = shadow.vocab_size;
    const D = shadow.hidden_dim;
    if (x_bf16.len != D or w_bf16.len != V * D) return error.InvalidArg;
    if (vocab_map) |vm| if (vm.len != V) return error.InvalidArg;

    const k_opt = query.requiredK();
    if (k_opt == null) {
        // Unbounded query (e.g. T > 0 without top_k <= 64, or invalid temp): fail closed to full BF16!
        const fallback_k: usize = @min(V, if (query.need_top2_margin) @as(usize, 2) else @as(usize, 1));
        return evalFullBf16TopKRef(w_bf16, x_bf16, V, fallback_k, vocab_map);
    }
    const k = @min(k_opt.?, V);

    // Convert x_bf16 -> f32 and compute conservative ||x||_2 upper bound
    const x_f32 = alloc.alloc(f32, D) catch return error.OutOfMemory;
    defer alloc.free(x_f32);
    for (x_bf16, x_f32) |b, *xf| xf.* = bf16ToF32(b);
    const x_norm_up = hNorm2Upper(x_f32);
    if (!std.math.isFinite(x_norm_up)) {
        return evalFullBf16TopKRef(w_bf16, x_bf16, V, k, vocab_map);
    }

    // Pass 1: INT8 shadow dot products + track top-k seed row indices by (dot_q desc, canonical_id asc)
    const dot_q = alloc.alloc(f32, V) catch return error.OutOfMemory;
    defer alloc.free(dot_q);
    var seed_items: [max_certified_top_k]TopKItem = @splat(.{});
    var seed_rows: [max_certified_top_k]usize = @splat(0);
    var seed_len: usize = 0;

    for (0..V) |r| {
        const dq = dotI8Shadow(
            shadow.q_codes[r * D ..][0..D],
            shadow.scales[r * shadow.groups_per_row ..][0..shadow.groups_per_row],
            x_f32,
        );
        dot_q[r] = dq;
        if (!std.math.isFinite(dq)) {
            return evalFullBf16TopKRef(w_bf16, x_bf16, V, k, vocab_map);
        }
        const tok: u32 = if (vocab_map) |vm| vm[r] else @intCast(r);
        // Track row index alongside TopKItem in sorted order
        var pos: usize = seed_len;
        if (pos == k) {
            if (!betterCandidate(dq, tok, seed_items[k - 1].logit, seed_items[k - 1].token_id)) continue;
            pos = k - 1;
        } else {
            seed_len += 1;
        }
        while (pos > 0 and betterCandidate(dq, tok, seed_items[pos - 1].logit, seed_items[pos - 1].token_id)) {
            seed_items[pos] = seed_items[pos - 1];
            seed_rows[pos] = seed_rows[pos - 1];
            pos -= 1;
        }
        seed_items[pos] = .{ .token_id = tok, .logit = dq };
        seed_rows[pos] = r;
    }

    // Pass 2: Rescore the `k` initial seeds in exact BF16 fixed split-K order to obtain tight exact threshold `tau_k`.
    var res: TopKScreenResult = .{ .k = k, .fell_back_full = false };
    var exact_len: usize = 0;
    for (0..seed_len) |si| {
        const r = seed_rows[si];
        const exact_s = dotBf16FixedSplitK(w_bf16[r * D ..][0..D], x_bf16);
        if (!std.math.isFinite(exact_s)) {
            return evalFullBf16TopKRef(w_bf16, x_bf16, V, k, vocab_map);
        }
        const tok: u32 = if (vocab_map) |vm| vm[r] else @intCast(r);
        insertTopK(res.items[0..k], &exact_len, k, .{ .token_id = tok, .logit = exact_s });
    }
    const tau_k: f64 = @floatCast(res.items[exact_len - 1].logit);

    // Pass 3: Cauchy-Schwarz pruning — prune row r ONLY when `dot_q[r] + ||x||_2 * c_r < tau_k` strictly! Rescore ONLY
    var rescored: usize = seed_len;
    var pruned: usize = 0;
    const cap_limit = if (max_survivors == 0) V else max_survivors;

    for (0..V) |r| {
        // Skip already-rescored seed rows
        var is_seed = false;
        for (0..seed_len) |si| {
            if (seed_rows[si] == r) {
                is_seed = true;
                break;
            }
        }
        if (is_seed) continue;

        const ub: f64 = @as(f64, @floatCast(dot_q[r])) + x_norm_up * @as(f64, @floatCast(shadow.c_bounds[r]));
        // Strict `<` guarantees exact ties are NEVER pruned!
        if (std.math.isFinite(ub) and ub < tau_k) {
            pruned += 1;
            continue;
        }
        rescored += 1;
        if (rescored > cap_limit and cap_limit < V) {
            return evalFullBf16TopKRef(w_bf16, x_bf16, V, k, vocab_map);
        }
        const exact_s = dotBf16FixedSplitK(w_bf16[r * D ..][0..D], x_bf16);
        const tok: u32 = if (vocab_map) |vm| vm[r] else @intCast(r);
        insertTopK(res.items[0..k], &exact_len, k, .{ .token_id = tok, .logit = exact_s });
    }

    res.survivors_rescored = rescored;
    res.rows_pruned = pruned;
    res.top2_margin = if (k >= 2) res.items[0].logit - res.items[1].logit else std.math.nan(f32);
    return res;
}
