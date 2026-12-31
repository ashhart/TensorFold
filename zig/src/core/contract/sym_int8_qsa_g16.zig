//! Group-16 symmetric INT8 0-ULP two-pass QSA block selector contract (160 B/block) and host oracle.
const std = @import("std");
const q = @import("sym_int8_qsa.zig");

pub const di: usize = 128;
pub const group_size: usize = 16;
pub const num_groups: usize = di / group_size;
pub const bf16_block_bytes: usize = di * 2;
pub const int8_block_bytes: usize = 160;
pub const max_fp16_scale: f32 = 65504.0;
pub const dot_round_coeff: f32 = 20.0 * @as(f32, 0x1.0p-24);
pub const subnormal_slack: f32 = 256.0 * @as(f32, 0x1.0p-149);
pub const max_safe_dot_bound: f32 = 0x1.0p+122; // 32x below FLT_MAX: rules out intermediate FP32 FMA overflow

/// Packed 160-byte group-16 symmetric INT8 pooled block (16-byte aligned, -37.5% vs 256 B BF16).
pub const Block = extern struct {
    codes: [di]i8,
    scales: [num_groups]f16,
    err_l2: f32,
    k_norm: f32,
    k_hat_norm: f32,
    pad: u32,
};

comptime {
    if (@sizeOf(Block) != int8_block_bytes) @compileError("QSA INT8-g16 Block must be exactly 160 bytes");
    if (@offsetOf(Block, "scales") != 128) @compileError("scales must be at byte offset 128");
    if (@offsetOf(Block, "err_l2") != 144) @compileError("err_l2 must be at byte offset 144");
}

pub const IntervalF32 = struct { lo: f32, hi: f32 };

/// Planted fault controls: `.none` is production; faults intentionally corrupt the bound or rescore.
pub const Fault = enum {
    none,
    zero_bound,
    quarter_bound,
    half_q_norm,
    skip_rescore,
};

pub fn roundBf16(x: f32) f32 {
    if (!std.math.isFinite(x)) return x;
    const bits: u32 = @bitCast(x);
    const lsb: u32 = (bits >> 16) & 1;
    const rounded: u32 = bits +% (0x7fff +% lsb);
    return @bitCast(rounded & 0xffff_0000);
}

pub fn f32Up(x: f32) f32 {
    if (!std.math.isFinite(x)) return x;
    return std.math.nextAfter(f32, x, std.math.inf(f32));
}

pub fn f32Down(x: f32) f32 {
    if (!std.math.isFinite(x)) return x;
    return std.math.nextAfter(f32, x, -std.math.inf(f32));
}

/// Conservative round-up cast from non-negative f64 to f32.
fn d2fUp(x: f64) f32 {
    if (!std.math.isFinite(x)) return std.math.inf(f32);
    const f: f32 = @floatCast(x);
    if (!std.math.isFinite(f)) return std.math.inf(f32);
    return if (@as(f64, f) < x) f32Up(f) else f;
}

/// Conservative round-up square root of non-negative f64.
fn sqrtUpF64(x: f64) f64 {
    if (x <= 0.0) return 0.0;
    if (!std.math.isFinite(x)) return std.math.inf(f64);
    const r = @sqrt(x);
    return if (r * r < x) q.up(r) else r;
}

/// Conservative round-up f32 arithmetic helpers (exact upper/lower bounds without altering FPU rounding mode).
fn addUp(a: f32, b: f32) f32 {
    const exact: f64 = @as(f64, a) + @as(f64, b);
    const f: f32 = @floatCast(exact);
    if (!std.math.isFinite(f)) return f;
    return if (@as(f64, f) < exact) f32Up(f) else f;
}

fn addDown(a: f32, b: f32) f32 {
    const exact: f64 = @as(f64, a) + @as(f64, b);
    const f: f32 = @floatCast(exact);
    if (!std.math.isFinite(f)) return f;
    return if (@as(f64, f) > exact) f32Down(f) else f;
}

fn subDown(a: f32, b: f32) f32 {
    return addDown(a, -b);
}

fn fmaUp(a: f32, b: f32, c: f32) f32 {
    const exact: f64 = @mulAdd(f64, @as(f64, a), @as(f64, b), @as(f64, c));
    const f: f32 = @floatCast(exact);
    if (!std.math.isFinite(f)) return f;
    return if (@as(f64, f) < exact) f32Up(f) else f;
}

fn divUp(a: f32, b: f32) f32 {
    const exact: f64 = @as(f64, a) / @as(f64, b);
    const f: f32 = @floatCast(exact);
    if (!std.math.isFinite(f)) return f;
    return if (@as(f64, f) < exact) f32Up(f) else f;
}

fn divDown(a: f32, b: f32) f32 {
    const exact: f64 = @as(f64, a) / @as(f64, b);
    const f: f32 = @floatCast(exact);
    if (!std.math.isFinite(f)) return f;
    return if (@as(f64, f) > exact) f32Down(f) else f;
}

/// Order-preserving IEEE-754 key matching `fn_qsa_key` in `flashnext_batch.cu`.
pub fn qsaKey(v: f32) u32 {
    const bits: u32 = @bitCast(v);
    return if ((bits & 0x8000_0000) != 0) ~bits else (bits | 0x8000_0000);
}

/// Pack one BF16-rounded 128-dim pooled key vector into a 160-byte `INT8-g16` block with proved L2 residual bounds.
pub fn packBlock(keys: [di]f32) Block {
    var out: Block = .{
        .codes = @splat(0),
        .scales = @splat(@as(f16, 0.0)),
        .err_l2 = std.math.inf(f32),
        .k_norm = std.math.inf(f32),
        .k_hat_norm = std.math.inf(f32),
        .pad = 0,
    };
    for (keys) |k| {
        if (!std.math.isFinite(k)) return out;
    }
    var err_sq: f64 = 0.0;
    var k_sq: f64 = 0.0;
    var kh_sq: f64 = 0.0;
    for (0..num_groups) |g| {
        const base = g * group_size;
        var absmax: f32 = 0.0;
        for (0..group_size) |i| absmax = @max(absmax, @abs(keys[base + i]));
        const s_f32: f32 = absmax / 127.0;
        if (!std.math.isFinite(s_f32) or s_f32 > max_fp16_scale) {
            return .{
                .codes = @splat(0),
                .scales = @splat(@as(f16, 0.0)),
                .err_l2 = std.math.inf(f32),
                .k_norm = std.math.inf(f32),
                .k_hat_norm = std.math.inf(f32),
                .pad = 0,
            };
        }
        const sh: f16 = @floatCast(s_f32);
        const sf: f32 = @floatCast(sh);
        out.scales[g] = sh;
        for (0..group_size) |i| {
            const kd = keys[base + i];
            const c: i8 = if (sf > 0.0) q.code(kd, sf) else 0;
            out.codes[base + i] = c;
            const dk: f64 = @as(f64, kd);
            const dkh: f64 = @as(f64, sf) * @as(f64, @floatFromInt(c));
            const diff_lo = q.down(dk - dkh);
            const diff_hi = q.up(dk - dkh);
            const r_abs = @max(@abs(diff_lo), @abs(diff_hi));
            err_sq = q.up(err_sq + q.up(r_abs * r_abs));
            k_sq = q.up(k_sq + q.up(dk * dk));
            kh_sq = q.up(kh_sq + q.up(dkh * dkh));
        }
    }
    out.err_l2 = d2fUp(sqrtUpF64(err_sq));
    out.k_norm = d2fUp(sqrtUpF64(k_sq));
    out.k_hat_norm = d2fUp(sqrtUpF64(kh_sq));
    out.pad = 0;
    return out;
}

/// Exact `fn_qsa_scores` reduction order (32 lanes x 4 FMAs -> 5-level warp tree -> ReLU -> head sum -> / sqrt(128)).
pub fn exactScore(iq: []const f32, hi: usize, k_bf16: [di]f32) f32 {
    const scale: f32 = @sqrt(@as(f32, @floatFromInt(di)));
    var total: f32 = 0.0;
    for (0..hi) |h| {
        const qh = iq[h * di ..][0..di];
        var lanes: [32]f32 = undefined;
        for (0..32) |l| {
            var part: f32 = 0.0;
            inline for (0..4) |e| {
                part = @mulAdd(f32, k_bf16[4 * l + e], qh[4 * l + e], part);
            }
            lanes[l] = part;
        }
        // warp_sum xor-butterfly reduction (offset 16, 8, 4, 2, 1)
        var step: usize = 16;
        while (step > 0) : (step >>= 1) {
            for (0..step) |i| lanes[i] = lanes[i] + lanes[i + step];
        }
        total = total + @max(lanes[0], 0.0);
    }
    return total / scale;
}

/// Pass-1 proved score interval [lo, hi] from a packed 160 B block; non-finite fails closed to [-Inf, +Inf].
pub fn scoreInterval(iq: []const f32, hi: usize, blk: *const Block, fault: Fault) IntervalF32 {
    const scale: f32 = @sqrt(@as(f32, @floatFromInt(di)));
    var q_norms: [8]f32 = @splat(0.0);
    for (0..hi) |h| {
        const qh = iq[h * di ..][0..di];
        var sq: f64 = 0.0;
        for (qh) |qv| {
            if (!std.math.isFinite(qv)) return .{ .lo = -std.math.inf(f32), .hi = std.math.inf(f32) };
            const d: f64 = @as(f64, qv);
            sq = q.up(sq + q.up(d * d));
        }
        q_norms[h] = if (fault == .half_q_norm) d2fUp(sqrtUpF64(sq)) * 0.5 else d2fUp(sqrtUpF64(sq));
    }
    const k_sum = addUp(blk.k_norm, blk.k_hat_norm);
    var k_err = fmaUp(dot_round_coeff, k_sum, blk.err_l2);
    if (fault == .zero_bound) k_err = 0.0;
    if (fault == .quarter_bound) k_err = k_err * 0.25;
    if (!std.math.isFinite(k_err)) return .{ .lo = -std.math.inf(f32), .hi = std.math.inf(f32) };

    var tot_lo: f32 = 0.0;
    var tot_hi: f32 = 0.0;
    for (0..hi) |h| {
        const qh = iq[h * di ..][0..di];
        var gdot: [num_groups]f32 = undefined;
        for (0..num_groups) |g| {
            const sf: f32 = @floatCast(blk.scales[g]);
            var acc: f32 = 0.0;
            for (0..group_size) |i| {
                const kh = sf * @as(f32, @floatFromInt(blk.codes[g * group_size + i]));
                acc = @mulAdd(f32, kh, qh[g * group_size + i], acc);
            }
            gdot[g] = acc;
        }
        // 8-lane butterfly reduction (4, 2, 1)
        const s0 = (gdot[0] + gdot[4]) + (gdot[2] + gdot[6]);
        const s1 = (gdot[1] + gdot[5]) + (gdot[3] + gdot[7]);
        const dot_p1 = s0 + s1;
        const eps_h = if (fault == .zero_bound) 0.0 else fmaUp(q_norms[h], k_err, subnormal_slack);
        const qk_ub = fmaUp(q_norms[h], @max(blk.k_norm, blk.k_hat_norm), 0.0);
        if (!std.math.isFinite(dot_p1) or !std.math.isFinite(eps_h) or (fault == .none and !(qk_ub < max_safe_dot_bound))) {
            return .{ .lo = -std.math.inf(f32), .hi = std.math.inf(f32) };
        }
        const r_lo = @max(subDown(dot_p1, eps_h), 0.0);
        const r_hi = @max(addUp(dot_p1, eps_h), 0.0);
        tot_lo = addDown(tot_lo, r_lo);
        tot_hi = addUp(tot_hi, r_hi);
    }
    var lo = divDown(tot_lo, scale);
    var hi_v = divUp(tot_hi, scale);
    if (!std.math.isFinite(lo) or !std.math.isFinite(hi_v)) {
        return .{ .lo = -std.math.inf(f32), .hi = std.math.inf(f32) };
    }
    if (lo == 0.0) lo = 0.0;
    if (hi_v == 0.0) hi_v = 0.0;
    return .{ .lo = lo, .hi = hi_v };
}

pub const SelectStats = struct {
    sure: usize,
    ambiguous: usize,
    pruned: usize,
};

fn nthKey(keys: []const u32, rank_1based: usize, scratch: []u32) u32 {
    @memcpy(scratch, keys);
    std.mem.sort(u32, scratch, {}, std.sort.desc(u32));
    return scratch[rank_1based - 1];
}

/// Reference exact BF16 top-`top` selection matching `fn_qsa_select` (ascending, lowest-index tie-break).
pub fn selectExact(
    a: std.mem.Allocator,
    iq: []const f32,
    hi: usize,
    exact_keys: []const [di]f32,
    top: usize,
    out_blocks: []u32,
) !void {
    const n = exact_keys.len;
    const keys = try a.alloc(u32, n);
    defer a.free(keys);
    const sorted = try a.alloc(u32, n);
    defer a.free(sorted);
    for (0..n) |b| keys[b] = qsaKey(exactScore(iq, hi, exact_keys[b]));
    const cut = nthKey(keys, top, sorted);
    var gt: usize = 0;
    for (keys) |k| {
        if (k > cut) gt += 1;
    }
    var need_eq = top - gt;
    var at: usize = 0;
    for (keys, 0..) |k, b| {
        if (k > cut) {
            out_blocks[at] = @intCast(b);
            at += 1;
        } else if (k == cut and need_eq > 0) {
            out_blocks[at] = @intCast(b);
            at += 1;
            need_eq -= 1;
        }
    }
    std.debug.assert(at == top);
}

/// Two-pass certified INT8-g16 selector: Pass 1 screens via proved [lo, hi]; Pass 2 rescores candidates.
pub fn selectTwoPass(
    a: std.mem.Allocator,
    iq: []const f32,
    hi: usize,
    blocks: []const Block,
    exact_keys: []const [di]f32,
    top: usize,
    fault: Fault,
    out_blocks: []u32,
) !SelectStats {
    const n = blocks.len;
    const lo_keys = try a.alloc(u32, n);
    defer a.free(lo_keys);
    const hi_keys = try a.alloc(u32, n);
    defer a.free(hi_keys);
    const tmp = try a.alloc(u32, n);
    defer a.free(tmp);
    var any_nf = false;
    for (0..n) |b| {
        const iv = scoreInterval(iq, hi, &blocks[b], fault);
        if (!std.math.isFinite(iv.lo) or !std.math.isFinite(iv.hi)) any_nf = true;
        lo_keys[b] = qsaKey(iv.lo);
        hi_keys[b] = qsaKey(iv.hi);
    }
    var sure = try std.ArrayList(u32).initCapacity(a, top);
    defer sure.deinit(a);
    var amb = try std.ArrayList(u32).initCapacity(a, n);
    defer amb.deinit(a);
    if (any_nf) {
        for (0..n) |b| try amb.append(a, @intCast(b));
    } else {
        const tau_l = nthKey(lo_keys, top, tmp);
        const tau_u = nthKey(hi_keys, top + 1, tmp);
        for (0..n) |b| {
            if (lo_keys[b] > tau_u and sure.items.len < top) {
                try sure.append(a, @intCast(b));
            } else if (hi_keys[b] >= tau_l) {
                try amb.append(a, @intCast(b));
            }
        }
    }
    const rem = top - sure.items.len;
    const picked_amb = try a.alloc(u32, rem);
    defer a.free(picked_amb);
    if (rem > 0) {
        const amb_keys = try a.alloc(u32, amb.items.len);
        defer a.free(amb_keys);
        const amb_sorted = try a.alloc(u32, amb.items.len);
        defer a.free(amb_sorted);
        for (amb.items, 0..) |b, idx| {
            amb_keys[idx] = if (fault == .skip_rescore)
                hi_keys[b]
            else
                qsaKey(exactScore(iq, hi, exact_keys[b]));
        }
        const cut = nthKey(amb_keys, rem, amb_sorted);
        var gt: usize = 0;
        for (amb_keys) |k| {
            if (k > cut) gt += 1;
        }
        var need_eq = rem - gt;
        var at: usize = 0;
        for (amb.items, amb_keys) |b, k| {
            if (k > cut) {
                picked_amb[at] = b;
                at += 1;
            } else if (k == cut and need_eq > 0) {
                picked_amb[at] = b;
                at += 1;
                need_eq -= 1;
            }
        }
        std.debug.assert(at == rem);
    }
    // Sorted merge of disjoint ascending lists sure and picked_amb
    var i: usize = 0;
    var j: usize = 0;
    var w: usize = 0;
    while (i < sure.items.len and j < picked_amb.len) : (w += 1) {
        if (sure.items[i] < picked_amb[j]) {
            out_blocks[w] = sure.items[i];
            i += 1;
        } else {
            out_blocks[w] = picked_amb[j];
            j += 1;
        }
    }
    while (i < sure.items.len) : ({
        i += 1;
        w += 1;
    }) out_blocks[w] = sure.items[i];
    while (j < picked_amb.len) : ({
        j += 1;
        w += 1;
    }) out_blocks[w] = picked_amb[j];
    std.debug.assert(w == top);
    return .{ .sure = sure.items.len, .ambiguous = amb.items.len, .pruned = n - sure.items.len - amb.items.len };
}

test "sym-int8 g16: 160 B layout (-37.5% VRAM) and proved interval bounds across normal, subnormal, extreme, and non-finite inputs" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 160), @sizeOf(Block));
    try t.expectEqual(@as(usize, 256), bf16_block_bytes);
    var prng = std.Random.DefaultPrng.init(0x12425_001);
    const rng = prng.random();
    const scales = [_]f32{ 1.0, 1e-3, 1e3, 1e-20, 1e-38, 0.0 };
    var iq: [4 * di]f32 = undefined;
    var k: [di]f32 = undefined;
    for (0..300) |iter| {
        const ms = scales[iter % scales.len];
        const qs = scales[(iter / scales.len) % scales.len];
        for (&iq) |*x| x.* = roundBf16((rng.float(f32) * 2.0 - 1.0) * qs);
        for (&k) |*x| x.* = roundBf16((rng.float(f32) * 2.0 - 1.0) * ms);
        const blk = packBlock(k);
        const exact = exactScore(&iq, 4, k);
        const iv = scoreInterval(&iq, 4, &blk, .none);
        try t.expect(qsaKey(iv.lo) <= qsaKey(exact));
        try t.expect(qsaKey(exact) <= qsaKey(iv.hi));
    }
    // Non-finite key fails closed to [-Inf, +Inf]
    k[17] = std.math.nan(f32);
    const bad = packBlock(k);
    try t.expect(!std.math.isFinite(bad.err_l2));
    const iv_bad = scoreInterval(&iq, 4, &bad, .none);
    try t.expect(!std.math.isFinite(iv_bad.lo) and !std.math.isFinite(iv_bad.hi));
}

test "sym-int8 g16: two-pass selection matches exact BF16 bit-for-bit on random, tied, and non-finite inputs; planted faults caught" {
    const t = std.testing;
    const a = t.allocator;
    var prng = std.Random.DefaultPrng.init(0x12425_002);
    const rng = prng.random();
    const n_blocks: usize = 256;
    const top: usize = 32;
    var iq: [4 * di]f32 = undefined;
    for (&iq) |*x| x.* = roundBf16((rng.float(f32) * 2.0 - 1.0) * 2.0);
    const keys = try a.alloc([di]f32, n_blocks);
    defer a.free(keys);
    const blks = try a.alloc(Block, n_blocks);
    defer a.free(blks);
    // Construct realistic heavy-tailed distribution plus tied blocks and one adversarial near-tie pair
    for (0..n_blocks) |b| {
        const amp: f32 = if (b < 20) 3.0 else if (b < 60) 1.5 else 0.5;
        for (0..di) |d| keys[b][d] = roundBf16((rng.float(f32) * 2.0 - 1.0) * amp);
        if (b >= 30 and b < 36) keys[b] = keys[30]; // exact tie cluster across boundary
        blks[b] = packBlock(keys[b]);
    }
    const want = try a.alloc(u32, top);
    defer a.free(want);
    const got = try a.alloc(u32, top);
    defer a.free(got);
    try selectExact(a, &iq, 4, keys, top, want);
    const stats = try selectTwoPass(a, &iq, 4, blks, keys, top, .none, got);
    try t.expectEqualSlices(u32, want, got);
    try t.expect(stats.pruned > 0);

    // Non-finite block in context still matches exact bit-for-bit
    keys[7][3] = std.math.nan(f32);
    blks[7] = packBlock(keys[7]);
    try selectExact(a, &iq, 4, keys, top, want);
    _ = try selectTwoPass(a, &iq, 4, blks, keys, top, .none, got);
    try t.expectEqualSlices(u32, want, got);

    // Planted fault controls MUST diverge on tightly-packed boundary keys where quantization flips order
    for (0..n_blocks) |b| {
        for (0..di) |d| keys[b][d] = roundBf16((rng.float(f32) * 2.0 - 1.0) * 0.02 + 1.0);
        blks[b] = packBlock(keys[b]);
    }
    for (&iq) |*x| x.* = roundBf16((rng.float(f32) * 2.0 - 1.0) * 0.5 + 0.5);
    try selectExact(a, &iq, 4, keys, top, want);
    _ = try selectTwoPass(a, &iq, 4, blks, keys, top, .none, got);
    try t.expectEqualSlices(u32, want, got);
    for ([_]Fault{ .zero_bound, .skip_rescore }) |fault| {
        _ = try selectTwoPass(a, &iq, 4, blks, keys, top, fault, got);
        try t.expect(!std.mem.eql(u32, want, got));
    }
}

test "sym-int8 g16: finite BF16 intermediate FP32 FMA overflow witness fails closed and matches exact BF16" {
    const t = std.testing;
    const a = t.allocator;
    var iq: [4 * di]f32 = @splat(0.0);
    iq[0] = @bitCast(@as(u32, 0x7e81) << 16);
    iq[1] = @bitCast(@as(u32, 0xfe81) << 16);
    var keys: [2][di]f32 = .{ @splat(0.0), @splat(0.0) };
    keys[0][0] = 3.984375;
    keys[0][1] = 3.984375;
    keys[0][2] = 8.0;
    keys[1][0] = 2.0;
    const blks: [2]Block = .{ packBlock(keys[0]), packBlock(keys[1]) };
    try t.expect(std.math.isPositiveInf(exactScore(&iq, 4, keys[0])));
    var want: [1]u32 = undefined;
    var got: [1]u32 = undefined;
    try selectExact(a, &iq, 4, &keys, 1, &want);
    try t.expectEqual(@as(u32, 0), want[0]);
    _ = try selectTwoPass(a, &iq, 4, &blks, &keys, 1, .none, &got);
    try t.expectEqualSlices(u32, &want, &got);
}

test "sym_int8_qsa_g16: mixed-magnitude BF16 query [2^61, 2^-80, 0...] preserves strict upward norm and 0-ULP parity" {
    const hi: usize = 4;
    var iq: [hi * di]f32 = @splat(0.0);
    // BF16 exact values: 2^61 (0x5e00) and 2^-80 (0x1780)
    iq[0] = @as(f32, 0x1.0p+61);
    iq[1] = @as(f32, 0x1.0p-80);
    var k0: [di]f32 = @splat(0.0);
    var k1: [di]f32 = @splat(0.0);
    k0[0] = 1.0;
    k0[1] = 1.0;
    k0[2] = 0.25;
    k1[0] = 1.0;
    k1[1] = 0.5;
    const keys = [_][di]f32{ k0, k1 };
    const blks = [_]Block{ packBlock(k0), packBlock(k1) };
    // Verify strict upward interval soundness on both blocks
    for (0..2) |b| {
        const iv = scoreInterval(&iq, hi, &blks[b], .none);
        const exact = exactScore(&iq, hi, keys[b]);
        try std.testing.expect(iv.lo <= exact and exact <= iv.hi);
    }
    var got: [1]u32 = undefined;
    var want: [1]u32 = undefined;
    _ = try selectTwoPass(std.testing.allocator, &iq, hi, &blks, &keys, 1, .none, &got);
    try selectExact(std.testing.allocator, &iq, hi, &keys, 1, &want);
    try std.testing.expectEqualSlices(u32, &want, &got);
}

test "sym_int8_qsa_g16: residual-aligned query strictly satisfies containment and fails RED on halved q_norm or quarter_bound" {
    const t = std.testing;
    var prng = std.Random.DefaultPrng.init(0x51a7_9e3d);
    const rng = prng.random();
    const cases: usize = 512;
    var half_fails: usize = 0;
    var quarter_fails: usize = 0;
    for (0..cases) |_| {
        var key: [di]f32 = undefined;
        for (&key) |*x| x.* = roundBf16((rng.float(f32) * 2.0 - 1.0) * 4.0);
        const blk = packBlock(key);
        var khat: [di]f32 = undefined;
        var res: [di]f32 = undefined;
        var rk: f64 = 0.0;
        var kk: f64 = 0.0;
        var rr: f64 = 0.0;
        for (0..di) |d| {
            const kh: f32 = @as(f32, @floatCast(blk.scales[d / group_size])) * @as(f32, @floatFromInt(blk.codes[d]));
            const r: f32 = key[d] - kh;
            khat[d] = kh;
            res[d] = r;
            rk += @as(f64, kh) * @as(f64, r);
            kk += @as(f64, kh) * @as(f64, kh);
            rr += @as(f64, r) * @as(f64, r);
        }
        if (kk == 0.0 or rr == 0.0) continue;
        const lam: f64 = @max(0.0, -rk / kk) + 1e-3 * @sqrt(rr / kk);
        var iq: [4 * di]f32 = @splat(0.0);
        for (0..4) |h| {
            for (0..di) |d| {
                const qv: f32 = @floatCast(@as(f64, res[d]) + lam * @as(f64, khat[d]));
                iq[h * di + d] = roundBf16(qv);
            }
        }
        const exact = exactScore(&iq, 4, key);
        const ok = scoreInterval(&iq, 4, &blk, .none);
        try t.expect(ok.lo <= exact and exact <= ok.hi);
        const bad_half = scoreInterval(&iq, 4, &blk, .half_q_norm);
        if (!(bad_half.lo <= exact and exact <= bad_half.hi)) half_fails += 1;
        const bad_qtr = scoreInterval(&iq, 4, &blk, .quarter_bound);
        if (!(bad_qtr.lo <= exact and exact <= bad_qtr.hi)) quarter_fails += 1;
    }
    try t.expectEqual(cases, half_fails);
    try t.expectEqual(cases, quarter_fails);
}
