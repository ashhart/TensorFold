//! Cross-batch exactness audit engine, lowest-ID argmax verifier, and SHA-256 sealed transcript receipt.
const std = @import("std");
const cr = @import("canonical_reduce.zig");

pub const Error = cr.Error;

pub const ArgmaxResult = struct {
    index: u32,
    value: f32,
    value_bits: u32,
};

pub const MismatchKind = enum {
    logit_bits,
    argmax_token,
    sampled_token,
    kv_prefix_digest,
};

/// One stream's inference transcript (solo `c=1` or concurrent `c=2..64`).
pub const StreamTranscript = struct {
    stream_id: u64,
    steps: usize,
    vocab: usize,
    logits: []const f32,
    sampled_tokens: []const u32,
    kv_prefix_digest: [32]u8,
};

/// Permutation-invariant sealed receipt certifying solo (`c=1`) vs concurrent (`c=2..64`) exactness.
pub const InvarianceReceipt = struct {
    all_exact: bool = true,
    streams_checked: usize = 0,
    steps_checked: usize = 0,
    logits_checked: usize = 0,
    max_ulp_diff: u32 = 0,
    bit_mismatches: usize = 0,
    sign_zero_mismatches: usize = 0,
    argmax_mismatches: usize = 0,
    token_mismatches: usize = 0,
    kv_digest_mismatches: usize = 0,
    first_mismatch_stream: ?u64 = null,
    first_mismatch_pos: ?usize = null,
    first_mismatch_kind: ?MismatchKind = null,
    transcript_sha256: [32]u8 = @splat(0),
};

/// Exact lowest-ID argmax over finite f32 logits (deterministic on ties including `-0.0` vs `+0.0`).
pub fn argmaxExact(logits: []const f32) Error!ArgmaxResult {
    @setFloatMode(.strict);
    if (logits.len == 0) return error.InvalidShape;
    if (logits.len > std.math.maxInt(u32)) return error.DimensionOverflow;

    for (logits) |v| {
        if (!std.math.isFinite(v)) return error.NonFiniteInput;
    }

    var best_idx: usize = 0;
    var best_val: f32 = logits[0];
    for (logits[1..], 1..) |v, i| {
        // Strict `>`: any tie (including `-0.0 == +0.0`) preserves the lowest token ID.
        if (v > best_val) {
            best_val = v;
            best_idx = i;
        }
    }
    return .{
        .index = @intCast(best_idx),
        .value = best_val,
        .value_bits = @bitCast(best_val),
    };
}

fn floatToOrdered(x: f32) i64 {
    if (x == 0.0) return 0;
    const bits: u32 = @bitCast(x);
    if ((bits & 0x8000_0000) != 0) {
        return -@as(i64, @intCast(bits & 0x7FFF_FFFF));
    }
    return @as(i64, @intCast(bits));
}

/// Exact ordered IEEE-754 ULP distance between two finite f32 values (`+0.0` and `-0.0` have ULP distance `0`).
pub fn ulpDistance(a: f32, b: f32) Error!u32 {
    if (!std.math.isFinite(a) or !std.math.isFinite(b)) return error.NonFiniteInput;
    const oa = floatToOrdered(a);
    const ob = floatToOrdered(b);
    const diff = if (oa >= ob) oa - ob else ob - oa;
    return @intCast(diff);
}

/// Perturbs a finite f32 logit by `delta_ulps` (planted fault injector for audit self-tests).
pub fn perturbUlps(value: f32, delta_ulps: i32) Error!f32 {
    if (!std.math.isFinite(value)) return error.NonFiniteInput;
    const ord = floatToOrdered(value) + @as(i64, delta_ulps);
    const max_ord: i64 = 0x7F7F_FFFF;
    if (ord > max_ord or ord < -max_ord) return error.NonFiniteOutput;
    if (ord == 0) return 0.0;
    if (ord < 0) {
        const mag: u32 = @intCast(-ord);
        return @bitCast(mag | 0x8000_0000);
    }
    const mag: u32 = @intCast(ord);
    return @bitCast(mag);
}

const StreamPair = struct {
    stream_id: u64,
    solo_idx: usize,
    conc_idx: usize,
};

fn pairLess(_: void, a: StreamPair, b: StreamPair) bool {
    return a.stream_id < b.stream_id;
}

fn recordMismatch(r: *InvarianceReceipt, sid: u64, pos: usize, kind: MismatchKind) void {
    r.all_exact = false;
    if (r.first_mismatch_stream == null) {
        r.first_mismatch_stream = sid;
        r.first_mismatch_pos = pos;
        r.first_mismatch_kind = kind;
    }
}

fn hashU64Le(hasher: *std.crypto.hash.sha2.Sha256, v: u64) void {
    var b: [8]u8 = undefined;
    std.mem.writeInt(u64, &b, v, .little);
    hasher.update(&b);
}

fn hashU32Le(hasher: *std.crypto.hash.sha2.Sha256, v: u32) void {
    var b: [4]u8 = undefined;
    std.mem.writeInt(u32, &b, v, .little);
    hasher.update(&b);
}

/// Computes a deterministic SHA-256 digest over a stream's KV / prefix cache f32 state.
pub fn digestKvPrefix(kv_state: []const f32) Error![32]u8 {
    for (kv_state) |v| {
        if (!std.math.isFinite(v)) return error.NonFiniteInput;
    }
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("TF-KV-PREFIX-V1");
    hashU64Le(&h, kv_state.len);
    for (kv_state) |v| {
        hashU32Le(&h, @bitCast(v));
    }
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

/// Verifies bit-exact equivalence between solo (`c=1`) and concurrent (`c=2..64`) transcripts in any stream order.
pub fn verifyBatchInvariant(
    allocator: std.mem.Allocator,
    solo: []const StreamTranscript,
    concurrent: []const StreamTranscript,
) Error!InvarianceReceipt {
    if (solo.len == 0 or solo.len > cr.max_batch) return error.InvalidBatchSize;
    if (solo.len != concurrent.len) return error.StreamCountMismatch;

    const pairs = try allocator.alloc(StreamPair, solo.len);
    defer allocator.free(pairs);

    // Validate bijection between solo and concurrent stream IDs with zero duplicates.
    for (solo, 0..) |st, i| {
        for (solo[0..i]) |prev| {
            if (prev.stream_id == st.stream_id) return error.PermutationInvalid;
        }
        var found: ?usize = null;
        for (concurrent, 0..) |ct, j| {
            if (ct.stream_id == st.stream_id) {
                if (found != null) return error.PermutationInvalid;
                found = j;
            }
        }
        const ci = found orelse return error.PermutationInvalid;
        pairs[i] = .{ .stream_id = st.stream_id, .solo_idx = i, .conc_idx = ci };
    }

    // Sort canonically by ascending stream_id so receipts and SHA-256 seals are permutation-invariant.
    std.mem.sort(StreamPair, pairs, {}, pairLess);

    var receipt: InvarianceReceipt = .{};
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("TF-BATCH-INVAR-V1");
    hashU64Le(&h, pairs.len);

    for (pairs) |pair| {
        const s = solo[pair.solo_idx];
        const c = concurrent[pair.conc_idx];
        if (s.steps == 0 or s.vocab == 0) return error.InvalidShape;
        if (s.steps != c.steps or s.vocab != c.vocab) return error.BufferSizeMismatch;
        const logit_len = std.math.mul(usize, s.steps, s.vocab) catch return error.DimensionOverflow;
        if (s.logits.len != logit_len or c.logits.len != logit_len) return error.BufferSizeMismatch;
        if (s.sampled_tokens.len != s.steps or c.sampled_tokens.len != s.steps) return error.BufferSizeMismatch;

        receipt.streams_checked += 1;
        hashU64Le(&h, s.stream_id);
        hashU64Le(&h, s.steps);
        hashU64Le(&h, s.vocab);

        for (0..s.steps) |t| {
            receipt.steps_checked += 1;
            const s_row = s.logits[t * s.vocab .. (t + 1) * s.vocab];
            const c_row = c.logits[t * s.vocab .. (t + 1) * s.vocab];

            const s_arg = try argmaxExact(s_row);
            const c_arg = try argmaxExact(c_row);
            if (s_arg.index != c_arg.index) {
                receipt.argmax_mismatches += 1;
                recordMismatch(&receipt, s.stream_id, t, .argmax_token);
            }

            for (0..s.vocab) |v_idx| {
                const pos = t * s.vocab + v_idx;
                const sb: u32 = @bitCast(s_row[v_idx]);
                const cb: u32 = @bitCast(c_row[v_idx]);
                receipt.logits_checked += 1;
                hashU32Le(&h, sb);
                hashU32Le(&h, cb);
                if (sb != cb) {
                    receipt.bit_mismatches += 1;
                    const ulp = try ulpDistance(s_row[v_idx], c_row[v_idx]);
                    if (ulp == 0) receipt.sign_zero_mismatches += 1;
                    if (ulp > receipt.max_ulp_diff) receipt.max_ulp_diff = ulp;
                    recordMismatch(&receipt, s.stream_id, pos, .logit_bits);
                }
            }

            hashU32Le(&h, s.sampled_tokens[t]);
            hashU32Le(&h, c.sampled_tokens[t]);
            if (s.sampled_tokens[t] != c.sampled_tokens[t]) {
                receipt.token_mismatches += 1;
                recordMismatch(&receipt, s.stream_id, t, .sampled_token);
            }
        }

        h.update(&s.kv_prefix_digest);
        h.update(&c.kv_prefix_digest);
        if (!std.mem.eql(u8, &s.kv_prefix_digest, &c.kv_prefix_digest)) {
            receipt.kv_digest_mismatches += 1;
            recordMismatch(&receipt, s.stream_id, 0, .kv_prefix_digest);
        }
    }

    h.update(&.{@intFromBool(receipt.all_exact)});
    h.final(&receipt.transcript_sha256);
    return receipt;
}
