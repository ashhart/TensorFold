const std = @import("std");
const spv = @import("spv.zig");
const owner = @import("kernels_dspark.zig");
const common = @import("kernels_dspark_common.zig");
const RANK = common.RANK;
const UNPADDED_VOCAB = common.UNPADDED_VOCAB;
const VEC_WG_SIZE = common.VEC_WG_SIZE;
const LOGITS_ROWS_PER_WG = common.LOGITS_ROWS_PER_WG;
const LOGITS_STAGE0_GROUPS = common.LOGITS_STAGE0_GROUPS;
const RESID_NORM_FLAG_INIT = common.RESID_NORM_FLAG_INIT;
const RESID_NORM_FLAG_OUT_F16 = common.RESID_NORM_FLAG_OUT_F16;
const ATTN_FLAG_LOCAL = common.ATTN_FLAG_LOCAL;
const ATTN_FLAG_OUT_F16 = common.ATTN_FLAG_OUT_F16;
const SWIGLU_FLAG_OUT_F16 = common.SWIGLU_FLAG_OUT_F16;
const FUSE_TAPS_OUT_F16_BIT = common.FUSE_TAPS_OUT_F16_BIT;
const LOGIT_CAP_F32 = common.LOGIT_CAP_F32;
const buildDsparkFuseTaps = owner.buildDsparkFuseTaps;
const buildDsparkResidualNorm = owner.buildDsparkResidualNorm;
const buildDsparkAttention = owner.buildDsparkAttention;
const buildDsparkSwiglu = owner.buildDsparkSwiglu;

const validate_mod = @import("kernels_dspark_validate_test.zig");

test "persistent 320-wg strided stage0 and stage1 online softmax argmax tie-break parity" {
    const a = std.testing.allocator;
    const sentinel: u32 = 0xFFFFFFFF;
    const neg_max: f32 = -3.4028234e38;
    const Stat = struct { m: f32, l: f32, bv: f32, bi: u32 };
    const Out = struct { id: u32, prob: f32 };

    const sim = struct {
        fn mergeStat(x: Stat, y: Stat) Stat {
            const a_has = x.l > 0.0;
            const b_has = y.l > 0.0;
            const both = a_has and b_has;
            const max_ab = @max(x.m, y.m);
            const nm = if (both) max_ab else if (b_has) y.m else x.m;
            const nl = if (both)
                x.l * @exp(x.m - max_ab) + y.l * @exp(y.m - max_ab)
            else if (b_has)
                y.l
            else
                x.l;
            const b_wins = (y.bi != sentinel) and (x.bi == sentinel or y.bv > x.bv or (y.bv == x.bv and y.bi < x.bi));
            return .{
                .m = nm,
                .l = nl,
                .bv = if (b_wins) y.bv else x.bv,
                .bi = if (b_wins) y.bi else x.bi,
            };
        }

        fn runStage0And1(raw_logits: []const f32, visit_counts: ?[]u32) Out {
            const vocab_count: u32 = @intCast(raw_logits.len);
            const v_stride: u32 = LOGITS_STAGE0_GROUPS * LOGITS_ROWS_PER_WG;
            var stats_buf: [LOGITS_STAGE0_GROUPS]Stat = undefined;

            for (0..LOGITS_STAGE0_GROUPS) |wg_u| {
                const wg_x: u32 = @intCast(wg_u);
                var wave_stats: [LOGITS_ROWS_PER_WG]Stat = undefined;
                for (0..LOGITS_ROWS_PER_WG) |wy_u| {
                    const wy: u32 = @intCast(wy_u);
                    var st = Stat{ .m = neg_max, .l = 0.0, .bv = neg_max, .bi = sentinel };
                    var v: u32 = wg_x * LOGITS_ROWS_PER_WG + wy;
                    while (v < vocab_count) : (v += v_stride) {
                        if (visit_counts) |vc| vc[v] += 1;
                        const raw = raw_logits[v];
                        const clamped = std.math.clamp(raw / LOGIT_CAP_F32, @as(f32, -15.0), @as(f32, 15.0));
                        const capped = LOGIT_CAP_F32 * std.math.tanh(clamped);
                        const raw_bits: u32 = @bitCast(raw);
                        const cap_bits: u32 = @bitCast(capped);
                        const not_nan = (raw_bits & 0x7FFFFFFF) <= 0x7F800000;
                        const cap_fin = (cap_bits & 0x7F800000) != 0x7F800000;
                        if (not_nan and cap_fin) {
                            const has_prev = st.l > 0.0;
                            const new_m = if (has_prev) @max(st.m, capped) else capped;
                            const new_l = if (has_prev)
                                @mulAdd(f32, st.l, @exp(st.m - new_m), @exp(capped - new_m))
                            else
                                1.0;
                            const c_wins = (st.bi == sentinel) or (capped > st.bv) or (capped == st.bv and v < st.bi);
                            st.m = new_m;
                            st.l = new_l;
                            if (c_wins) {
                                st.bv = capped;
                                st.bi = v;
                            }
                        }
                    }
                    wave_stats[wy_u] = st;
                }
                var acc = wave_stats[0];
                for (1..LOGITS_ROWS_PER_WG) |k| acc = mergeStat(acc, wave_stats[k]);
                stats_buf[wg_u] = acc;
            }

            // Mirror Stage 1 256-thread strided accumulation + tree reduction over 320 stats.
            var sh: [VEC_WG_SIZE]Stat = undefined;
            for (0..VEC_WG_SIZE) |lid| {
                var acc = Stat{ .m = neg_max, .l = 0.0, .bv = neg_max, .bi = sentinel };
                var g: usize = lid;
                while (g < LOGITS_STAGE0_GROUPS) : (g += VEC_WG_SIZE) {
                    acc = mergeStat(acc, stats_buf[g]);
                }
                sh[lid] = acc;
            }
            inline for (.{ 128, 64, 32, 16, 8, 4, 2, 1 }) |stride| {
                for (0..stride) |lid| {
                    sh[lid] = mergeStat(sh[lid], sh[lid + stride]);
                }
            }
            const fin = sh[0];
            const has_winner = fin.bi != sentinel;
            const final_id: u32 = if (has_winner) fin.bi else 0;
            const prob_ok = has_winner and fin.l > 0.0;
            const prob_out: f32 = if (prob_ok)
                std.math.clamp(@exp(fin.bv - fin.m) / fin.l, @as(f32, 0.0), @as(f32, 1.0))
            else
                0.0;
            return .{ .id = final_id, .prob = prob_out };
        }

        fn runRefF64(raw_logits: []const f32) Out {
            var best_v: f32 = neg_max;
            var best_i: u32 = sentinel;
            var max_d: f64 = -std.math.inf(f64);
            var valid_n: usize = 0;
            for (raw_logits, 0..) |raw, idx| {
                const clamped = std.math.clamp(raw / LOGIT_CAP_F32, @as(f32, -15.0), @as(f32, 15.0));
                const capped = LOGIT_CAP_F32 * std.math.tanh(clamped);
                const raw_bits: u32 = @bitCast(raw);
                const cap_bits: u32 = @bitCast(capped);
                if ((raw_bits & 0x7FFFFFFF) <= 0x7F800000 and (cap_bits & 0x7F800000) != 0x7F800000) {
                    valid_n += 1;
                    max_d = @max(max_d, @as(f64, capped));
                    const id: u32 = @intCast(idx);
                    if (best_i == sentinel or capped > best_v or (capped == best_v and id < best_i)) {
                        best_v = capped;
                        best_i = id;
                    }
                }
            }
            if (valid_n == 0) return .{ .id = 0, .prob = 0.0 };
            var sum_d: f64 = 0.0;
            for (raw_logits) |raw| {
                const clamped = std.math.clamp(raw / LOGIT_CAP_F32, @as(f32, -15.0), @as(f32, 15.0));
                const capped = LOGIT_CAP_F32 * std.math.tanh(clamped);
                const raw_bits: u32 = @bitCast(raw);
                const cap_bits: u32 = @bitCast(capped);
                if ((raw_bits & 0x7FFFFFFF) <= 0x7F800000 and (cap_bits & 0x7F800000) != 0x7F800000) {
                    sum_d += @exp(@as(f64, capped) - max_d);
                }
            }
            return .{ .id = best_i, .prob = @floatCast(@exp(@as(f64, best_v) - max_d) / sum_d) };
        }
    };

    // Edge cases: empty vocab, tiny vocab (< 2560), exact 2560, 2561, and all-NaN vocab.
    const empty_out = sim.runStage0And1(&.{}, null);
    try std.testing.expectEqual(@as(u32, 0), empty_out.id);
    try std.testing.expectEqual(@as(f32, 0.0), empty_out.prob);

    const tiny = [_]f32{ 1.0, 2.5, -1.0, 2.5, 0.0, -3.0, 0.5, 1.25, 2.5, -0.5, 1.5 };
    const tiny_got = sim.runStage0And1(&tiny, null);
    const tiny_ref = sim.runRefF64(&tiny);
    try std.testing.expectEqual(@as(u32, 1), tiny_got.id);
    try std.testing.expectEqual(tiny_ref.id, tiny_got.id);
    try std.testing.expectApproxEqAbs(tiny_ref.prob, tiny_got.prob, 1e-6);

    const nan_val = std.math.nan(f32);
    const all_nan = [_]f32{ nan_val, nan_val, nan_val, nan_val };
    const all_nan_out = sim.runStage0And1(&all_nan, null);
    try std.testing.expectEqual(@as(u32, 0), all_nan_out.id);
    try std.testing.expectEqual(@as(f32, 0.0), all_nan_out.prob);

    const sizes = [_]usize{ 2560, 2561, 8197 };
    for (sizes) |sz| {
        const buf = try a.alloc(f32, sz);
        defer a.free(buf);
        const visits = try a.alloc(u32, sz);
        defer a.free(visits);
        @memset(visits, 0);

        for (0..sz) |i| {
            const x: i32 = @intCast((i *% 2654435761) & 0xFFFF);
            buf[i] = (@as(f32, @floatFromInt(x)) / 65535.0) * 16.0 - 8.0;
        }
        if (sz == 8197) {
            buf[12] = 18.5;
            buf[2565] = 18.5;
            buf[3000] = 18.5;
            buf[7777] = 18.5;
            buf[0] = nan_val;
            buf[2560] = nan_val;
            buf[5120] = nan_val;
            buf[7680] = nan_val;
        }
        const got = sim.runStage0And1(buf, visits);
        const ref = sim.runRefF64(buf);
        for (visits) |c| try std.testing.expectEqual(@as(u32, 1), c);
        try std.testing.expectEqual(ref.id, got.id);
        if (sz == 8197) try std.testing.expectEqual(@as(u32, 12), got.id);
        try std.testing.expectApproxEqAbs(ref.prob, got.prob, 1e-5);
    }

    // Verify +Inf softcaps to +30 and remains valid while NaN is ignored.
    const inf_buf = [_]f32{ nan_val, 5.0, std.math.inf(f32), -std.math.inf(f32), 12.0 };
    const inf_got = sim.runStage0And1(&inf_buf, null);
    const inf_ref = sim.runRefF64(&inf_buf);
    try std.testing.expectEqual(@as(u32, 2), inf_got.id);
    try std.testing.expectEqual(inf_ref.id, inf_got.id);
    try std.testing.expectApproxEqAbs(inf_ref.prob, inf_got.prob, 1e-6);

    // Full UNPADDED_VOCAB (200,058) bijection, argmax, tie-break, and probability check.
    const full = try a.alloc(f32, UNPADDED_VOCAB);
    defer a.free(full);
    const full_visits = try a.alloc(u32, UNPADDED_VOCAB);
    defer a.free(full_visits);
    @memset(full_visits, 0);
    for (0..UNPADDED_VOCAB) |i| {
        const h: u32 = (@as(u32, @intCast(i)) *% 747796405 +% 2891336453) >> 16;
        full[i] = (@as(f32, @floatFromInt(h & 0xFFFF)) / 65535.0) * 14.0 - 7.0;
    }
    full[199999] = 19.25;
    full[42001] = 19.25;
    const full_got = sim.runStage0And1(full, full_visits);
    const full_ref = sim.runRefF64(full);
    for (full_visits) |c| try std.testing.expectEqual(@as(u32, 1), c);
    try std.testing.expectEqual(@as(u32, 42001), full_got.id);
    try std.testing.expectEqual(full_ref.id, full_got.id);
    try std.testing.expectApproxEqAbs(full_ref.prob, full_got.prob, 1e-5);

    // Verify register-pinned (x0_v4, x1_v4, sx) QK4_256 lane dot math matches direct dequantized dot.
    var lam: [RANK]f32 = undefined;
    for (0..RANK) |i| lam[i] = (@as(f32, @floatFromInt(i)) - 127.5) * 0.01;
    const scales = [4]f32{ 0.125, 0.25, 0.0625, 0.5 };
    const biases = [4]f32{ -0.75, -1.25, 0.5, -2.0 };
    var words_q4: [32]u32 = undefined;
    for (0..32) |lane| {
        var w: u32 = 0;
        for (0..8) |ni| {
            const q: u32 = @intCast((lane * 5 + ni * 3 + 1) & 0xF);
            w |= q << @intCast(ni * 4);
        }
        words_q4[lane] = w;
    }
    var pinned_dot: f32 = 0.0;
    var direct_dot: f64 = 0.0;
    for (0..32) |lane| {
        const sub = lane >> 3;
        var sx: f32 = 0.0;
        var dq: f32 = 0.0;
        for (0..8) |ni| {
            const x = lam[lane * 8 + ni];
            const q: f32 = @floatFromInt((words_q4[lane] >> @intCast(ni * 4)) & 0xF);
            sx += x;
            dq = @mulAdd(f32, x, q, dq);
            direct_dot += @as(f64, scales[sub] * q + biases[sub]) * @as(f64, x);
        }
        pinned_dot += @mulAdd(f32, scales[sub], dq, biases[sub] * sx);
    }
    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(direct_dot)), pinned_dot, 1e-4);
}

test "dspark optional fp16 output flags spirv contract and backwards compatibility" {
    const a = std.testing.allocator;

    const inspect = struct {
        fn hasCap(words: []const u32, cap: u32) bool {
            var pos: usize = 5;
            while (pos < words.len) {
                const hdr = words[pos];
                const wc: usize = hdr >> 16;
                const op: u16 = @truncate(hdr);
                if (op == spv.Op.capability and wc == 2 and words[pos + 1] == cap) return true;
                pos += wc;
            }
            return false;
        }
        fn hasOp(words: []const u32, target: u16) bool {
            var pos: usize = 5;
            while (pos < words.len) {
                const hdr = words[pos];
                const wc: usize = hdr >> 16;
                const op: u16 = @truncate(hdr);
                if (op == target) return true;
                pos += wc;
            }
            return false;
        }
        fn hasGlslOp(words: []const u32, glsl_op: u32) bool {
            var pos: usize = 5;
            while (pos < words.len) {
                const hdr = words[pos];
                const wc: usize = hdr >> 16;
                const op: u16 = @truncate(hdr);
                if (op == spv.Op.ext_inst and wc >= 5 and words[pos + 4] == glsl_op) return true;
                pos += wc;
            }
            return false;
        }
        fn hasConst(words: []const u32, bits: u32) bool {
            var pos: usize = 5;
            while (pos < words.len) {
                const hdr = words[pos];
                const wc: usize = hdr >> 16;
                const op: u16 = @truncate(hdr);
                if (op == spv.Op.constant and wc == 4 and words[pos + 3] == bits) return true;
                pos += wc;
            }
            return false;
        }
    };

    // 1. ResidualNorm flag decode compatibility and SPIR-V FP16 contract.
    for (0..4) |f_u| {
        const f: u32 = @intCast(f_u);
        const do_add = (f & RESID_NORM_FLAG_INIT) == 0;
        const out_f16 = (f & RESID_NORM_FLAG_OUT_F16) != 0;
        try std.testing.expectEqual(f_u == 0 or f_u == 2, do_add);
        try std.testing.expectEqual(f_u >= 2, out_f16);
    }
    const rn_words = try buildDsparkResidualNorm(a);
    defer a.free(rn_words);
    try std.testing.expect(inspect.hasCap(rn_words, spv.Cap.float16));
    try std.testing.expect(inspect.hasCap(rn_words, spv.Cap.storage_buffer_16bit_access));
    try std.testing.expect(inspect.hasOp(rn_words, spv.Op.f_convert));
    try std.testing.expect(inspect.hasOp(rn_words, spv.Op.bitwise_and));
    try std.testing.expect(inspect.hasConst(rn_words, RESID_NORM_FLAG_INIT));
    try std.testing.expect(inspect.hasConst(rn_words, RESID_NORM_FLAG_OUT_F16));

    // 2. Attention flag decode compatibility and SPIR-V FP16 contract.
    for (0..4) |f_u| {
        const f: u32 = @intCast(f_u);
        const is_local = (f & ATTN_FLAG_LOCAL) != 0;
        const out_f16 = (f & ATTN_FLAG_OUT_F16) != 0;
        try std.testing.expectEqual(f_u == 1 or f_u == 3, is_local);
        try std.testing.expectEqual(f_u >= 2, out_f16);
    }
    const attn_words = try buildDsparkAttention(a);
    defer a.free(attn_words);
    try std.testing.expect(inspect.hasGlslOp(attn_words, spv.Glsl.pack_half_2x16));
    try std.testing.expect(inspect.hasOp(attn_words, spv.Op.bitwise_and));
    try std.testing.expect(inspect.hasConst(attn_words, ATTN_FLAG_LOCAL));
    try std.testing.expect(inspect.hasConst(attn_words, ATTN_FLAG_OUT_F16));

    // 3. SwiGLU flag decode compatibility and SPIR-V FP16 contract.
    try std.testing.expectEqual(false, (0 & SWIGLU_FLAG_OUT_F16) != 0);
    try std.testing.expectEqual(true, (SWIGLU_FLAG_OUT_F16 & SWIGLU_FLAG_OUT_F16) != 0);
    const swiglu_words = try buildDsparkSwiglu(a);
    defer a.free(swiglu_words);
    try std.testing.expect(inspect.hasCap(swiglu_words, spv.Cap.float16));
    try std.testing.expect(inspect.hasCap(swiglu_words, spv.Cap.storage_buffer_16bit_access));
    try std.testing.expect(inspect.hasOp(swiglu_words, spv.Op.f_convert));
    try std.testing.expect(inspect.hasOp(swiglu_words, spv.Op.bitwise_and));
    try std.testing.expect(inspect.hasConst(swiglu_words, SWIGLU_FLAG_OUT_F16));

    // 4. FuseTaps stride_rows + FUSE_TAPS_OUT_F16_BIT decode compatibility and SPIR-V FP16 contract.
    for ([_]u32{ 1, 2, 16, 128 }) |chunk| {
        const raw_f32: u32 = chunk;
        const raw_f16: u32 = chunk | FUSE_TAPS_OUT_F16_BIT;
        try std.testing.expectEqual(chunk, raw_f32 & 0x7FFFFFFF);
        try std.testing.expectEqual(false, (raw_f32 & FUSE_TAPS_OUT_F16_BIT) != 0);
        try std.testing.expectEqual(chunk, raw_f16 & 0x7FFFFFFF);
        try std.testing.expectEqual(true, (raw_f16 & FUSE_TAPS_OUT_F16_BIT) != 0);
    }
    const ft_words = try buildDsparkFuseTaps(a);
    defer a.free(ft_words);
    try std.testing.expect(inspect.hasCap(ft_words, spv.Cap.float16));
    try std.testing.expect(inspect.hasCap(ft_words, spv.Cap.storage_buffer_16bit_access));
    try std.testing.expect(inspect.hasOp(ft_words, spv.Op.f_convert));
    try std.testing.expect(inspect.hasOp(ft_words, spv.Op.bitwise_and));
    try std.testing.expect(inspect.hasConst(ft_words, 0x7FFFFFFF));
    try std.testing.expect(inspect.hasConst(ft_words, FUSE_TAPS_OUT_F16_BIT));
}
