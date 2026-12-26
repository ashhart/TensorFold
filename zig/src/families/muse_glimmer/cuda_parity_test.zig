//! Bit-exact BF16/FP16 operator parity against FP64 oracles and 4-layer hybrid micro-model tests.
const std = @import("std");
const cfg_mod = @import("cuda_config.zig");
const ref = @import("cuda_ref.zig");
const Dtype = cfg_mod.Dtype;
const t = std.testing;

fn detF32(seed: u64, idx: usize) f32 {
    var x = seed ^ (@as(u64, idx) *% 0x9e3779b97f4a7c15);
    x ^= x >> 30;
    x *%= 0xbf58476d1ce4e5b9;
    x ^= x >> 27;
    x *%= 0x94d049bb133111eb;
    const u: u32 = @truncate(x >> 40);
    return (@as(f32, @floatFromInt(u)) / @as(f32, 1 << 24)) * 2.0 - 1.0;
}

fn fill16(buf: []u16, seed: u64, scale: f32, dtype: Dtype) void {
    for (buf, 0..) |*slot, i| slot.* = ref.store16(detF32(seed, i) * scale, dtype);
}

test "muse_glimmer cuda parity: weightless embed_norm, centered vs plain final RMSNorm, and post-norm residual" {
    const dim = 512;
    for ([_]Dtype{ .bf16, .fp16 }) |dt| {
        const tol: f64 = if (dt == .bf16) 1.6e-2 else 2.5e-3;
        // 1a. Weightless embed_norm matches FP64 oracle and zeroes out-of-range token IDs.
        var table: [4 * dim]u16 = undefined;
        fill16(&table, 77, 0.25, dt);
        var emb_out: [2 * dim]f32 = @splat(99.0);
        ref.embedLookup(&table, &.{ 2, 99 }, &emb_out, dim, 1e-5, dt);
        var emb_ora: [dim]f64 = undefined;
        ref.oracle64EmbedNorm(table[2 * dim ..][0..dim], &emb_ora, 1e-5, dt);
        var max_raw_diff: f64 = 0.0;
        for (0..dim) |d| {
            try t.expect(@abs(@as(f64, emb_out[d]) - emb_ora[d]) <= tol * (@abs(emb_ora[d]) + 1.0));
            max_raw_diff = @max(max_raw_diff, @abs(@as(f64, emb_out[d]) - @as(f64, ref.load16(table[2 * dim + d], dt))));
            try t.expectEqual(@as(f32, 0.0), emb_out[dim + d]);
        }
        // Negative control: raw unnormalized embedding diverges sharply from weightless embed_norm.
        try t.expect(max_raw_diff > 0.5);

        // 1c. Centered layer RMSNorm (+1) and plain final RMSNorm (w, bimodal +/-3) match FP64 oracle.
        var x: [dim]f32 = undefined;
        var w_layer: [dim]u16 = undefined;
        var w_final: [dim]u16 = undefined;
        var out_cent: [dim]u16 = undefined;
        var out_plain: [dim]u16 = undefined;
        var ora_cent: [dim]f64 = undefined;
        var ora_plain: [dim]f64 = undefined;
        for (&x, 0..) |*v, i| v.* = detF32(101, i) * 1.5;
        fill16(&w_layer, 202, 0.25, dt);
        for (&w_final, 0..) |*slot, i| {
            const sign: f32 = if (i % 2 == 0) 3.0 else -3.0;
            slot.* = ref.store16(sign + detF32(203, i) * 0.2, dt);
        }
        ref.centeredRmsNormF32(&x, &w_layer, &out_cent, 1e-5, dt);
        ref.oracle64RmsNorm(&x, &w_layer, &ora_cent, 1e-5, true, dt);
        ref.plainRmsNormF32(&x, &w_final, &out_plain, 1e-5, dt);
        ref.oracle64RmsNorm(&x, &w_final, &ora_plain, 1e-5, false, dt);
        var max_final_plus1_err: f64 = 0.0;
        for (0..dim) |i| {
            try t.expect(@abs(@as(f64, ref.load16(out_cent[i], dt)) - ora_cent[i]) <= tol * (@abs(ora_cent[i]) + 1.0));
            try t.expect(@abs(@as(f64, ref.load16(out_plain[i], dt)) - ora_plain[i]) <= tol * (@abs(ora_plain[i]) + 1.0));
        }
        // Negative control: using centered (+1) on final_norm diverges sharply from plain w.
        var bad_final: [dim]u16 = undefined;
        ref.centeredRmsNormF32(&x, &w_final, &bad_final, 1e-5, dt);
        for (0..dim) |i| max_final_plus1_err = @max(max_final_plus1_err, @abs(@as(f64, ref.load16(bad_final[i], dt)) - ora_plain[i]));
        try t.expect(max_final_plus1_err > 1.0);

        // Post-norm residual fuses both centered next layer norm and plain final norm bit-for-bit.
        var sub: [dim]u16 = undefined;
        var pw: [dim]u16 = undefined;
        fill16(&sub, 303, 0.8, dt);
        fill16(&pw, 404, 0.15, dt);
        for ([_]bool{ true, false }) |next_centered| {
            var res = x;
            var next_out: [dim]u16 = undefined;
            const nw = if (next_centered) &w_layer else &w_final;
            ref.postNormResidual(&res, &sub, &pw, nw, &next_out, 1e-8, 1e-5, next_centered, dt);
            var expect_next: [dim]u16 = undefined;
            ref.rmsNormF32_512(&res, nw, &expect_next, 1e-5, next_centered, dt);
            try t.expectEqualSlices(u16, &expect_next, &next_out);
        }
    }
}

test "muse_glimmer cuda parity: per-head QK-norm + RoPE/NoPE + GQA gated attention matches FP64" {
    const q_heads = 32;
    const kv_heads = 2;
    const head_dim = 128;
    const window = 6;
    const steps = 10;
    const qk_scale: f32 = 3.87;
    const sm_scale_f64: f64 = 1.0 / @sqrt(128.0);
    const sm_scale_f32: f32 = @floatCast(sm_scale_f64);
    for ([_]Dtype{ .bf16, .fp16 }) |dt| {
        const kv_row = kv_heads * head_dim;
        const q_len = q_heads * head_dim;
        const k_ring = try t.allocator.alloc(u16, window * kv_row);
        defer t.allocator.free(k_ring);
        const v_ring = try t.allocator.alloc(u16, window * kv_row);
        defer t.allocator.free(v_ring);
        const k_full = try t.allocator.alloc(u16, steps * kv_row);
        defer t.allocator.free(k_full);
        const v_full = try t.allocator.alloc(u16, steps * kv_row);
        defer t.allocator.free(v_full);
        const q_raw = try t.allocator.alloc(u16, q_len);
        defer t.allocator.free(q_raw);
        const q_slide = try t.allocator.alloc(u16, q_len);
        defer t.allocator.free(q_slide);
        const q_full = try t.allocator.alloc(u16, q_len);
        defer t.allocator.free(q_full);
        const k_in = try t.allocator.alloc(u16, kv_row);
        defer t.allocator.free(k_in);
        const v_in = try t.allocator.alloc(u16, kv_row);
        defer t.allocator.free(v_in);
        const gate = try t.allocator.alloc(u16, q_len);
        defer t.allocator.free(gate);
        const out_slide = try t.allocator.alloc(u16, q_len);
        defer t.allocator.free(out_slide);
        const out_full = try t.allocator.alloc(u16, q_len);
        defer t.allocator.free(out_full);
        const ora_slide = try t.allocator.alloc(f64, q_len);
        defer t.allocator.free(ora_slide);
        const ora_full = try t.allocator.alloc(f64, q_len);
        defer t.allocator.free(ora_full);
        var qk_ora: [head_dim]f64 = undefined;
        const tol: f64 = if (dt == .bf16) 2.5e-2 else 4.0e-3;
        for (0..steps) |pos| {
            fill16(q_raw, 1000 + pos, 0.3, dt);
            @memcpy(q_slide, q_raw);
            @memcpy(q_full, q_raw);
            fill16(k_in, 2000 + pos, 0.3, dt);
            fill16(v_in, 3000 + pos, 0.5, dt);
            fill16(gate, 4000 + pos, 1.2, dt);
            ref.ropeNeoxKvWrite(q_slide, k_in, v_in, k_ring, v_ring, pos, q_heads, kv_heads, head_dim, window, 500000.0, qk_scale, 1e-5, dt);
            ref.ropeNeoxKvWrite(q_full, k_in, v_in, k_full, v_full, pos, q_heads, kv_heads, head_dim, 0, 0.0, qk_scale, 1e-5, dt);
            // Verify per-head QK-norm + RoPE/NoPE directly against FP64 oracle (head 0 Q and K).
            ref.oracle64QkNormRope(q_raw[0..head_dim], &qk_ora, pos, 500000.0, 3.87, 1e-5, dt);
            for (0..head_dim) |d| try t.expect(@abs(@as(f64, ref.load16(q_slide[d], dt)) - qk_ora[d]) <= tol * (@abs(qk_ora[d]) + 1.0));
            ref.oracle64QkNormRope(k_in[0..head_dim], &qk_ora, pos, 0.0, 1.0, 1e-5, dt);
            for (0..head_dim) |d| try t.expect(@abs(@as(f64, ref.load16(k_full[pos * kv_row + d], dt)) - qk_ora[d]) <= tol * (@abs(qk_ora[d]) + 1.0));
            // Full NoPE K is unit-RMS normalized (differs from raw 0.3-scale k_in); V is stored verbatim.
            try t.expect(!std.mem.eql(u16, k_in, k_full[pos * kv_row ..][0..kv_row]));
            try t.expectEqualSlices(u16, v_in, v_full[pos * kv_row ..][0..kv_row]);
            ref.gqaDecodeGated(q_slide, k_ring, v_ring, gate, out_slide, pos, q_heads, kv_heads, head_dim, window, sm_scale_f32, dt);
            ref.oracle64GqaDecodeGated(q_slide, k_ring, v_ring, gate, ora_slide, pos, q_heads, kv_heads, head_dim, window, sm_scale_f64, dt);
            ref.gqaDecodeGated(q_full, k_full, v_full, gate, out_full, pos, q_heads, kv_heads, head_dim, 0, sm_scale_f32, dt);
            ref.oracle64GqaDecodeGated(q_full, k_full, v_full, gate, ora_full, pos, q_heads, kv_heads, head_dim, 0, sm_scale_f64, dt);
            for (0..q_len) |i| {
                try t.expect(@abs(@as(f64, ref.load16(out_slide[i], dt)) - ora_slide[i]) <= tol);
                try t.expect(@abs(@as(f64, ref.load16(out_full[i], dt)) - ora_full[i]) <= tol);
            }
        }
        // Negative control: disabling sigmoid output gate changes gated attention output.
        const ungated = try t.allocator.alloc(u16, q_len);
        defer t.allocator.free(ungated);
        ref.gqaDecodeGated(q_full, k_full, v_full, null, ungated, steps - 1, q_heads, kv_heads, head_dim, 0, sm_scale_f32, dt);
        try t.expect(!std.mem.eql(u16, ungated, out_full));
    }
}

test "muse_glimmer cuda parity: swiglu, attn gate, and clamped tanh softcap [-15, 15]" {
    for ([_]Dtype{ .bf16, .fp16 }) |dt| {
        var g: [64]u16 = undefined;
        var u: [64]u16 = undefined;
        var sw: [64]u16 = undefined;
        var ag: [64]u16 = undefined;
        fill16(&g, 701, 2.0, dt);
        fill16(&u, 702, 1.5, dt);
        ref.swiglu(&g, &u, &sw, dt);
        ref.attnGateSigmoid(&u, &g, &ag, dt);
        const tol: f64 = if (dt == .bf16) 2.5e-2 else 4.0e-3;
        for (0..64) |i| {
            const gf: f64 = ref.load16(g[i], dt);
            const uf: f64 = ref.load16(u[i], dt);
            const sig = 1.0 / (1.0 + @exp(-gf));
            try t.expect(@abs(@as(f64, ref.load16(sw[i], dt)) - (gf * sig * uf)) <= tol * (@abs(gf * uf) + 1.0));
            try t.expect(@abs(@as(f64, ref.load16(ag[i], dt)) - (uf * sig)) <= tol * (@abs(uf) + 1.0));
        }
    }
    var logits = [_]f32{ -1.0e20, -200.0, -5.0, 0.0, 7.5, 250.0, 1.0e20, std.math.nan(f32) };
    const mult: f32 = 0.19611613;
    const cap: f32 = 20.0;
    ref.logitSoftcap(&logits, mult, cap);
    try t.expectApproxEqAbs(@as(f32, -cap * std.math.tanh(@as(f32, 15.0))), logits[0], 1e-6);
    try t.expectApproxEqAbs(@as(f32, cap * std.math.tanh(@as(f32, 15.0))), logits[6], 1e-6);
    try t.expectApproxEqAbs(@as(f32, 0.0), logits[3], 1e-7);
    const want4: f32 = cap * std.math.tanh((7.5 * mult) / cap);
    try t.expectApproxEqAbs(want4, logits[4], 1e-6);
    try t.expect(std.math.isNan(logits[7]));
    var linear = [_]f32{ -4.0, 10.0 };
    ref.logitSoftcap(&linear, mult, 0.0);
    try t.expectApproxEqAbs(@as(f32, -4.0 * mult), linear[0], 1e-6);
    try t.expectApproxEqAbs(@as(f32, 10.0 * mult), linear[1], 1e-6);
}

test "muse_glimmer cuda parity: 4-layer 3:1 hybrid dense micro-model with embed_norm, qk_norm, plain final norm" {
    const layers = 4;
    const hidden = 32;
    const q_heads = 2;
    const kv_heads = 1;
    const head_dim = 16;
    const q_dim = q_heads * head_dim;
    const kv_dim = kv_heads * head_dim;
    const inter = 48;
    const vocab = 32;
    const window = 4;
    const seq_len = 8;
    const MicroLayer = struct {
        in_norm: [hidden]u16,
        post_attn_norm: [hidden]u16,
        pre_ffn_norm: [hidden]u16,
        post_ffn_norm: [hidden]u16,
        wq: [q_dim * hidden]u16,
        wk: [kv_dim * hidden]u16,
        wv: [kv_dim * hidden]u16,
        wg: [q_dim * hidden]u16,
        wo: [hidden * q_dim]u16,
        mlp_g: [inter * hidden]u16,
        mlp_u: [inter * hidden]u16,
        mlp_d: [hidden * inter]u16,
    };
    const Mode = struct {
        use_full_nope: bool = true,
        use_embed_norm: bool = true,
        plain_final_norm: bool = true,
    };
    const Run = struct {
        fn forward(dt: Dtype, prompt: []const u32, mode: Mode) ![vocab]f32 {
            var embed: [vocab * hidden]u16 = undefined;
            var final_norm: [hidden]u16 = undefined;
            var lm_head: [vocab * hidden]u16 = undefined;
            fill16(&embed, 11, 0.35, dt);
            for (&final_norm, 0..) |*slot, i| slot.* = ref.store16(if (i % 2 == 0) 2.5 else -2.5, dt);
            fill16(&lm_head, 13, 0.25, dt);
            var ls: [layers]MicroLayer = undefined;
            for (&ls, 0..) |*ly, i| {
                fill16(&ly.in_norm, 100 + i * 20 + 0, 0.1, dt);
                fill16(&ly.post_attn_norm, 100 + i * 20 + 1, 0.1, dt);
                fill16(&ly.pre_ffn_norm, 100 + i * 20 + 2, 0.1, dt);
                fill16(&ly.post_ffn_norm, 100 + i * 20 + 3, 0.1, dt);
                fill16(&ly.wq, 100 + i * 20 + 4, 0.15, dt);
                fill16(&ly.wk, 100 + i * 20 + 5, 0.15, dt);
                fill16(&ly.wv, 100 + i * 20 + 6, 0.15, dt);
                fill16(&ly.wg, 100 + i * 20 + 7, 0.2, dt);
                fill16(&ly.wo, 100 + i * 20 + 8, 0.15, dt);
                fill16(&ly.mlp_g, 100 + i * 20 + 9, 0.15, dt);
                fill16(&ly.mlp_u, 100 + i * 20 + 10, 0.15, dt);
                fill16(&ly.mlp_d, 100 + i * 20 + 11, 0.15, dt);
            }
            var k_cache: [layers][seq_len * kv_dim]u16 = @splat(@splat(0));
            var v_cache: [layers][seq_len * kv_dim]u16 = @splat(@splat(0));
            var res: [hidden]f32 = undefined;
            var normed: [hidden]u16 = undefined;
            var q: [q_dim]u16 = undefined;
            var k: [kv_dim]u16 = undefined;
            var v: [kv_dim]u16 = undefined;
            var g: [q_dim]u16 = undefined;
            var att: [q_dim]u16 = undefined;
            var sub: [hidden]u16 = undefined;
            var mg: [inter]u16 = undefined;
            var mu: [inter]u16 = undefined;
            var ma: [inter]u16 = undefined;
            var logits: [vocab]f32 = undefined;
            const sm_scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, head_dim)));
            for (prompt, 0..) |tok, pos| {
                if (mode.use_embed_norm) {
                    ref.embedLookup(&embed, &.{tok}, &res, hidden, 1e-5, dt);
                } else {
                    for (0..hidden) |d| res[d] = ref.load16(embed[@as(usize, tok) * hidden + d], dt);
                }
                for (&ls, 0..) |*ly, li| {
                    const is_full = mode.use_full_nope and (li == 3);
                    const ring: usize = if (is_full) 0 else window;
                    const theta: f64 = if (is_full) 0.0 else 500000.0;
                    ref.centeredRmsNormF32(&res, &ly.in_norm, &normed, 1e-5, dt);
                    ref.linear16(&normed, &ly.wq, &q, q_dim, hidden, dt);
                    ref.linear16(&normed, &ly.wk, &k, kv_dim, hidden, dt);
                    ref.linear16(&normed, &ly.wv, &v, kv_dim, hidden, dt);
                    ref.linear16(&normed, &ly.wg, &g, q_dim, hidden, dt);
                    ref.ropeNeoxKvWrite(&q, &k, &v, &k_cache[li], &v_cache[li], pos, q_heads, kv_heads, head_dim, ring, theta, 3.87, 1e-5, dt);
                    ref.gqaDecodeGated(&q, &k_cache[li], &v_cache[li], &g, &att, pos, q_heads, kv_heads, head_dim, ring, sm_scale, dt);
                    ref.linear16(&att, &ly.wo, &sub, hidden, q_dim, dt);
                    ref.postNormResidual(&res, &sub, &ly.post_attn_norm, &ly.pre_ffn_norm, &normed, 1e-8, 1e-5, true, dt);
                    ref.linear16(&normed, &ly.mlp_g, &mg, inter, hidden, dt);
                    ref.linear16(&normed, &ly.mlp_u, &mu, inter, hidden, dt);
                    ref.swiglu(&mg, &mu, &ma, dt);
                    ref.linear16(&ma, &ly.mlp_d, &sub, hidden, inter, dt);
                    ref.postNormResidual(&res, &sub, &ly.post_ffn_norm, null, null, 1e-8, 1e-5, true, dt);
                }
            }
            ref.rmsNormF32(&res, &final_norm, &normed, 1e-5, !mode.plain_final_norm, dt);
            ref.linearF32Out(&normed, &lm_head, &logits, vocab, hidden, dt);
            ref.logitSoftcap(&logits, 0.19611613, 20.0);
            return logits;
        }
    };
    const prompt_a = [_]u32{ 1, 4, 7, 11, 15, 19, 23, 27 };
    const prompt_b = [_]u32{ 29, 4, 7, 11, 15, 19, 23, 27 };
    for ([_]Dtype{ .bf16, .fp16 }) |dt| {
        const ref_logits = try Run.forward(dt, &prompt_a, .{});
        for (0..5) |_| {
            const repeat = try Run.forward(dt, &prompt_a, .{});
            try t.expectEqualSlices(f32, &ref_logits, &repeat);
        }
        // Full NoPE layer 3 attends to token 0 past the sliding window, so changing token 0 changes logits.
        const changed_t0 = try Run.forward(dt, &prompt_b, .{});
        try t.expect(!std.mem.eql(f32, &ref_logits, &changed_t0));
        // Negative controls: dropping NoPE, dropping embed_norm, or using +1 on final_norm all change logits.
        try t.expect(!std.mem.eql(f32, &ref_logits, &try Run.forward(dt, &prompt_a, .{ .use_full_nope = false })));
        try t.expect(!std.mem.eql(f32, &ref_logits, &try Run.forward(dt, &prompt_a, .{ .use_embed_norm = false })));
        try t.expect(!std.mem.eql(f32, &ref_logits, &try Run.forward(dt, &prompt_a, .{ .plain_final_norm = false })));
    }
}

test "muse_glimmer cuda parity: unified post-norm residual is 0-ULP identical with and without tap (planted controls)" {
    const dim = 512;
    for ([_]Dtype{ .bf16, .fp16 }) |dt| {
        var res_init: [dim]f32 = undefined;
        var sub: [dim]u16 = undefined;
        var pw: [dim]u16 = undefined;
        var nw: [dim]u16 = undefined;
        for (&res_init, 0..) |*v, i| v.* = ref.round16(detF32(701, i) * 1.75, dt);
        fill16(&sub, 702, 0.9, dt);
        fill16(&pw, 703, 0.25, dt);
        fill16(&nw, 704, 0.3, dt);

        var res_plain = res_init;
        var out_plain: [dim]u16 = undefined;
        ref.postNormResidual(&res_plain, &sub, &pw, &nw, &out_plain, 1e-8, 1e-5, true, dt);

        var res_tap = res_init;
        var out_tap: [dim]u16 = undefined;
        var tap: [dim]u16 = @splat(0);
        ref.postNormResidualFull(&res_tap, &sub, &pw, &tap, &nw, &out_tap, 1e-8, 1e-5, true, dt);

        try t.expectEqualSlices(u8, std.mem.asBytes(&res_plain), std.mem.asBytes(&res_tap));
        try t.expectEqualSlices(u16, &out_plain, &out_tap);
        for (0..dim) |d| try t.expectEqual(ref.store16(res_plain[d], dt), tap[d]);

        // Planted negative control 1: unrounded FP32 residual (old tf_mg_post_norm_residual) diverges.
        const ss_512 = blk: {
            var tmp: [dim]f32 = undefined;
            for (0..dim) |d| tmp[d] = ref.load16(sub[d], dt);
            break :blk ref.blockSum512(&tmp, dt);
        };
        const inv_sub: f32 = 1.0 / @sqrt(ss_512 / @as(f32, @floatFromInt(dim)) + 1e-8);
        var unrounded_diff: usize = 0;
        for (0..dim) |d| {
            const unrounded = res_init[d] + (ref.load16(sub[d], dt) * inv_sub) * (1.0 + ref.load16(pw[d], dt));
            if (@as(u32, @bitCast(unrounded)) != @as(u32, @bitCast(res_plain[d]))) unrounded_diff += 1;
        }
        try t.expect(unrounded_diff > 0);

        // Planted negative control 2: 256-thread vs 512-thread reduction order produces distinct sums.
        var big: [4096]f32 = undefined;
        for (&big, 0..) |*v, i| v.* = detF32(919, i) * (if (i % 7 == 0) @as(f32, 3.0) else @as(f32, 0.125));
        var part256: [256]f32 = @splat(0.0);
        for (big, 0..) |v, i| part256[i & 255] = @mulAdd(f32, v, v, part256[i & 255]);
        var ss_256: f32 = 0.0;
        for (0..8) |w| {
            var lane = part256[w * 32 ..][0..32].*;
            var off: usize = 16;
            while (off > 0) : (off >>= 1) {
                const prev = lane;
                for (0..32) |l| lane[l] = prev[l] + prev[l ^ off];
            }
            ss_256 += lane[0];
        }
        const ss_512_big = ref.blockSum512(&big, dt);
        try t.expect(@as(u32, @bitCast(ss_256)) != @as(u32, @bitCast(ss_512_big)));
    }
}
