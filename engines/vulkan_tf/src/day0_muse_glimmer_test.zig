//! Host admission, SPIR-V contract, 0-ULP decode==verify parity, and NaN-proof tests for Muse-Glimmer Day-0.
const std = @import("std");
const admit = @import("day0_admit.zig");
const cg = @import("day0_codegen.zig");
const dmh = @import("day0_model_helpers.zig");
const dsb = @import("day0_spv_builder.zig");
const dserver = @import("day0_server.zig");
const req_mod = @import("server_request.zig");
const spv = @import("spv.zig");
const verify_spv = @import("kernels_ops_verify.zig");
const verify_mod = @import("day0_verify.zig");

const rdna_caps: cg.SubgroupCaps = .{
    .vendor_id = 0x1002,
    .device_id = 0x1586,
    .min_sg = 32,
    .max_sg = 64,
    .default_sg = 32,
    .has_sg_ctrl = true,
    .has_full_subgroups = true,
};

fn mustAdmit(json_text: []const u8) !struct { arena: std.heap.ArenaAllocator, cfg: admit.Config } {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    errdefer arena.deinit();
    var why: []const u8 = "";
    const cfg = (try admit.config(arena.allocator(), json_text, &why)) orelse {
        std.debug.print("unexpected Muse-Glimmer refusal: {s}\n", .{why});
        return error.UnexpectedRefusal;
    };
    return .{ .arena = arena, .cfg = cfg };
}

fn mustRefuse(json_text: []const u8, needle: []const u8) !void {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var why: []const u8 = "";
    const cfg = try admit.config(arena.allocator(), json_text, &why);
    try std.testing.expect(cfg == null);
    try std.testing.expect(std.mem.indexOf(u8, why, needle) != null);
}

fn expectTensorOk(c: admit.Config, name: []const u8, d: admit.Dtype, shape: []const usize) !void {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const res = try admit.tensor(arena.allocator(), c, name, d, shape);
    if (res) |why| {
        std.debug.print("unexpected Muse-Glimmer tensor refusal for {s}: {s}\n", .{ name, why });
        return error.UnexpectedTensorRefusal;
    }
}

fn hasClampedTanh(words: []const u32) bool {
    const bits_neg15: u32 = @bitCast(@as(f32, -15.0));
    const bits_pos15: u32 = @bitCast(@as(f32, 15.0));
    var id_neg15: u32 = 0;
    var id_pos15: u32 = 0;
    var saw_clamp = false;
    var saw_tanh = false;
    var pos: usize = 5;
    while (pos < words.len) {
        const hdr = words[pos];
        const wc: usize = hdr >> 16;
        const op: u16 = @truncate(hdr);
        if (wc == 0 or pos + wc > words.len) break;
        const inst = words[pos .. pos + wc];
        if (op == spv.Op.constant and wc == 4) {
            if (inst[3] == bits_neg15) id_neg15 = inst[2];
            if (inst[3] == bits_pos15) id_pos15 = inst[2];
        } else if (op == spv.Op.ext_inst and wc >= 6) {
            if (inst[4] == spv.Glsl.f_clamp and wc == 8 and inst[6] == id_neg15 and inst[7] == id_pos15) {
                saw_clamp = true;
            }
            if (inst[4] == spv.Glsl.tanh and saw_clamp) saw_tanh = true;
        }
        pos += wc;
    }
    return saw_clamp and saw_tanh;
}

fn round16(x: f32, dt: cg.FloatDType) f32 {
    return switch (dt) {
        .bf16 => verify_mod.bf16ToF32(verify_mod.f32ToBf16(x)),
        .f16 => @floatCast(@as(f16, @floatCast(x))),
    };
}

fn encode16(x: f32, dt: cg.FloatDType) u16 {
    return switch (dt) {
        .bf16 => verify_mod.f32ToBf16(x),
        .f16 => @bitCast(@as(f16, @floatCast(x))),
    };
}

fn sigmoidSafe(x: f32) f32 {
    const xc = std.math.clamp(x, -80.0, 80.0);
    return 1.0 / (1.0 + @exp(-xc));
}

fn siluSafe(x: f32) f32 {
    return x * sigmoidSafe(x);
}

const TinyCfg = struct {
    const layers: usize = 4;
    const hidden: usize = 64;
    const inter: usize = 128;
    const heads: usize = 4;
    const kv_heads: usize = 2;
    const head_dim: usize = 128;
    const q_dim: usize = heads * head_dim;
    const kv_dim: usize = kv_heads * head_dim;
    const vocab: usize = 32;
    const max_seq: usize = 16;
    const swa: usize = 3;
    const rms_eps: f32 = 1e-5;
    const post_eps: f32 = 1e-8;
    const qk_scale: f32 = 3.87;
    const out_mult: f32 = 0.19611613513818404;
    const softcap: f32 = 20.0;
    const theta: f64 = 500000.0;

    fn isFull(li: usize) bool {
        return (li + 1) % 4 == 0;
    }
};

const TinyLayer = struct {
    in_norm: [TinyCfg.hidden]f32,
    q_w: [TinyCfg.q_dim * TinyCfg.hidden]f32,
    k_w: [TinyCfg.kv_dim * TinyCfg.hidden]f32,
    v_w: [TinyCfg.kv_dim * TinyCfg.hidden]f32,
    g_w: [TinyCfg.q_dim * TinyCfg.hidden]f32,
    o_w: [TinyCfg.hidden * TinyCfg.q_dim]f32,
    post_attn: [TinyCfg.hidden]f32,
    pre_ffn: [TinyCfg.hidden]f32,
    mlp_gate: [TinyCfg.inter * TinyCfg.hidden]f32,
    mlp_up: [TinyCfg.inter * TinyCfg.hidden]f32,
    mlp_down: [TinyCfg.hidden * TinyCfg.inter]f32,
    post_ffn: [TinyCfg.hidden]f32,
};

const TinyWeights = struct {
    embed: [TinyCfg.vocab * TinyCfg.hidden]f32,
    final_norm: [TinyCfg.hidden]f32,
    lm_head: [TinyCfg.vocab * TinyCfg.hidden]f32,
    layers: [TinyCfg.layers]TinyLayer,

    fn fillSlice(dst: []f32, rng: std.Random, scale: f32, bias: f32, dt: cg.FloatDType) void {
        for (dst) |*v| v.* = round16(bias + (rng.float(f32) * 2.0 - 1.0) * scale, dt);
    }

    fn init(a: std.mem.Allocator, dt: cg.FloatDType) !*TinyWeights {
        const w = try a.create(TinyWeights);
        var prng = std.Random.DefaultPrng.init(0x51a7_4210);
        const rng = prng.random();
        fillSlice(&w.embed, rng, 0.25, 0.0, dt);
        fillSlice(&w.final_norm, rng, 0.15, 1.0, dt);
        fillSlice(&w.lm_head, rng, 0.20, 0.0, dt);
        for (&w.layers) |*lay| {
            fillSlice(&lay.in_norm, rng, 0.1, 0.0, dt);
            fillSlice(&lay.q_w, rng, 0.09, 0.0, dt);
            fillSlice(&lay.k_w, rng, 0.09, 0.0, dt);
            fillSlice(&lay.v_w, rng, 0.09, 0.0, dt);
            fillSlice(&lay.g_w, rng, 0.12, 0.0, dt);
            fillSlice(&lay.o_w, rng, 0.07, 0.0, dt);
            fillSlice(&lay.post_attn, rng, 0.1, 0.0, dt);
            fillSlice(&lay.pre_ffn, rng, 0.1, 0.0, dt);
            fillSlice(&lay.mlp_gate, rng, 0.08, 0.0, dt);
            fillSlice(&lay.mlp_up, rng, 0.08, 0.0, dt);
            fillSlice(&lay.mlp_down, rng, 0.07, 0.0, dt);
            fillSlice(&lay.post_ffn, rng, 0.1, 0.0, dt);
        }
        return w;
    }
};

const TinyKv = struct {
    k: [TinyCfg.layers][TinyCfg.kv_heads][TinyCfg.max_seq][TinyCfg.head_dim]f32,
    v: [TinyCfg.layers][TinyCfg.kv_heads][TinyCfg.max_seq][TinyCfg.head_dim]f32,

    fn init(a: std.mem.Allocator) !*TinyKv {
        const kv = try a.create(TinyKv);
        @memset(std.mem.asBytes(kv), 0);
        return kv;
    }
};

fn rmsNormRow(x: []const f32, w: ?[]const f32, out: []f32, eps: f32, add_one: bool, dt: cg.FloatDType) void {
    var ss: f32 = 0.0;
    for (x) |v| ss = @mulAdd(f32, v, v, ss);
    const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(x.len)) + eps);
    for (x, 0..) |v, i| {
        const eff_w: f32 = if (w) |wt| (if (add_one) 1.0 + wt[i] else wt[i]) else 1.0;
        out[i] = round16(v * inv * eff_w, dt);
    }
}

fn matVec(x: []const f32, w: []const f32, out: []f32, n: usize, k: usize, dt: cg.FloatDType) void {
    for (0..n) |r| {
        var acc: f32 = 0.0;
        const row = w[r * k ..][0..k];
        for (0..k) |j| acc = @mulAdd(f32, x[j], row[j], acc);
        out[r] = round16(acc, dt);
    }
}

fn applyQkNormRopeKv(
    q: []f32,
    k_in: []const f32,
    v_in: []const f32,
    kv: *TinyKv,
    li: usize,
    pos: usize,
    dt: cg.FloatDType,
) void {
    const hd = TinyCfg.head_dim;
    const half = hd / 2;
    const no_rope = TinyCfg.isFull(li);
    for (0..TinyCfg.heads) |h| {
        const qh = q[h * hd ..][0..hd];
        var ss: f32 = 0.0;
        for (qh) |v| ss = @mulAdd(f32, v, v, ss);
        const sc = (1.0 / @sqrt(ss / @as(f32, @floatFromInt(hd)) + TinyCfg.rms_eps)) * TinyCfg.qk_scale;
        for (0..half) |d| {
            const y0 = round16(qh[d] * sc, dt);
            const y1 = round16(qh[d + half] * sc, dt);
            if (!no_rope) {
                const inv_f: f32 = @floatCast(1.0 / std.math.pow(f64, TinyCfg.theta, @as(f64, @floatFromInt(2 * d)) / @as(f64, @floatFromInt(hd))));
                const ang = @as(f32, @floatFromInt(pos)) * inv_f;
                const c = @cos(ang);
                const s = @sin(ang);
                qh[d] = round16(y0 * c - y1 * s, dt);
                qh[d + half] = round16(y1 * c + y0 * s, dt);
            } else {
                qh[d] = y0;
                qh[d + half] = y1;
            }
        }
    }
    for (0..TinyCfg.kv_heads) |kh| {
        const ksrc = k_in[kh * hd ..][0..hd];
        const vsrc = v_in[kh * hd ..][0..hd];
        var ss: f32 = 0.0;
        for (ksrc) |v| ss = @mulAdd(f32, v, v, ss);
        const rstd = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(hd)) + TinyCfg.rms_eps);
        for (0..half) |d| {
            const y0 = round16(ksrc[d] * rstd, dt);
            const y1 = round16(ksrc[d + half] * rstd, dt);
            if (!no_rope) {
                const inv_f: f32 = @floatCast(1.0 / std.math.pow(f64, TinyCfg.theta, @as(f64, @floatFromInt(2 * d)) / @as(f64, @floatFromInt(hd))));
                const ang = @as(f32, @floatFromInt(pos)) * inv_f;
                const c = @cos(ang);
                const s = @sin(ang);
                kv.k[li][kh][pos][d] = round16(y0 * c - y1 * s, dt);
                kv.k[li][kh][pos][d + half] = round16(y1 * c + y0 * s, dt);
            } else {
                kv.k[li][kh][pos][d] = y0;
                kv.k[li][kh][pos][d + half] = y1;
            }
            kv.v[li][kh][pos][d] = vsrc[d];
            kv.v[li][kh][pos][d + half] = vsrc[d + half];
        }
    }
}

fn causalAttnGated(
    q_row: []const f32,
    gate_row: []const f32,
    kv: *const TinyKv,
    li: usize,
    pos: usize,
    out_row: []f32,
    dt: cg.FloatDType,
) void {
    const hd = TinyCfg.head_dim;
    const seq_end = pos + 1;
    const win: usize = if (TinyCfg.isFull(li)) 0 else TinyCfg.swa;
    const t_start: usize = if (win > 0 and seq_end > win) seq_end - win else 0;
    const sm_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const group = TinyCfg.heads / TinyCfg.kv_heads;

    for (0..TinyCfg.heads) |qh| {
        const kh = qh / group;
        const qv = q_row[qh * hd ..][0..hd];
        const gv = gate_row[qh * hd ..][0..hd];
        var m: f32 = -std.math.inf(f32);
        var l: f32 = 0.0;
        var acc: [hd]f32 = @splat(0.0);
        for (t_start..seq_end) |t| {
            var dot: f32 = 0.0;
            for (0..hd) |d| dot = @mulAdd(f32, qv[d], kv.k[li][kh][t][d], dot);
            const score = dot * sm_scale;
            const m_new = @max(m, score);
            const alpha: f32 = if (m > -std.math.inf(f32)) @exp(m - m_new) else 0.0;
            const p = @exp(score - m_new);
            l = @mulAdd(f32, l, alpha, p);
            m = m_new;
            for (0..hd) |d| acc[d] = @mulAdd(f32, kv.v[li][kh][t][d], p, acc[d] * alpha);
        }
        const inv_l: f32 = if (l > 0.0) 1.0 / l else 0.0;
        for (0..hd) |d| {
            const gated = (acc[d] * inv_l) * sigmoidSafe(gv[d]);
            out_row[qh * hd + d] = round16(gated, dt);
        }
    }
}

fn forwardRowsMuse(
    w: *const TinyWeights,
    kv: *TinyKv,
    tokens: []const u32,
    pos_start: usize,
    out_logits_bytes: []u8,
    out_argmax: []u32,
    dt: cg.FloatDType,
) void {
    const H = TinyCfg.hidden;
    const I = TinyCfg.inter;
    const Q = TinyCfg.q_dim;
    const KV = TinyCfg.kv_dim;
    const V = TinyCfg.vocab;
    const rows = tokens.len;
    var h_mat: [8][H]f32 = undefined;
    var x_mat: [8][H]f32 = undefined;
    var q_mat: [8][Q]f32 = undefined;
    var k_mat: [8][KV]f32 = undefined;
    var v_mat: [8][KV]f32 = undefined;
    var g_mat: [8][Q]f32 = undefined;
    var a_mat: [8][Q]f32 = undefined;
    var res_mat: [8][H]f32 = undefined;
    var mg_mat: [8][I]f32 = undefined;
    var mu_mat: [8][I]f32 = undefined;

    for (0..rows) |r| {
        const erow = w.embed[tokens[r] * H ..][0..H];
        rmsNormRow(erow, null, &h_mat[r], TinyCfg.rms_eps, false, dt);
    }

    for (0..TinyCfg.layers) |li| {
        const lay = &w.layers[li];
        for (0..rows) |r| {
            rmsNormRow(&h_mat[r], &lay.in_norm, &x_mat[r], TinyCfg.rms_eps, true, dt);
            matVec(&x_mat[r], &lay.q_w, &q_mat[r], Q, H, dt);
            matVec(&x_mat[r], &lay.k_w, &k_mat[r], KV, H, dt);
            matVec(&x_mat[r], &lay.v_w, &v_mat[r], KV, H, dt);
            matVec(&x_mat[r], &lay.g_w, &g_mat[r], Q, H, dt);
            applyQkNormRopeKv(&q_mat[r], &k_mat[r], &v_mat[r], kv, li, pos_start + r, dt);
        }
        for (0..rows) |r| {
            causalAttnGated(&q_mat[r], &g_mat[r], kv, li, pos_start + r, &a_mat[r], dt);
            matVec(&a_mat[r], &lay.o_w, &res_mat[r], H, Q, dt);
            var post_a: [H]f32 = undefined;
            rmsNormRow(&res_mat[r], &lay.post_attn, &post_a, TinyCfg.post_eps, true, dt);
            for (0..H) |d| h_mat[r][d] = round16(h_mat[r][d] + post_a[d], dt);
            rmsNormRow(&h_mat[r], &lay.pre_ffn, &x_mat[r], TinyCfg.rms_eps, true, dt);
            matVec(&x_mat[r], &lay.mlp_gate, &mg_mat[r], I, H, dt);
            matVec(&x_mat[r], &lay.mlp_up, &mu_mat[r], I, H, dt);
            for (0..I) |d| mg_mat[r][d] = round16(siluSafe(mg_mat[r][d]) * mu_mat[r][d], dt);
            matVec(&mg_mat[r], &lay.mlp_down, &res_mat[r], H, I, dt);
            var post_f: [H]f32 = undefined;
            rmsNormRow(&res_mat[r], &lay.post_ffn, &post_f, TinyCfg.post_eps, true, dt);
            for (0..H) |d| h_mat[r][d] = round16(h_mat[r][d] + post_f[d], dt);
        }
    }

    for (0..rows) |r| {
        rmsNormRow(&h_mat[r], &w.final_norm, &x_mat[r], TinyCfg.rms_eps, false, dt);
        var raw_l: [V]f32 = undefined;
        matVec(&x_mat[r], &w.lm_head, &raw_l, V, H, dt);
        var best_v: f32 = -std.math.inf(f32);
        var best_i: u32 = 0;
        for (0..V) |vi| {
            const capped = round16(verify_mod.cpuRefSoftcap(raw_l[vi] * TinyCfg.out_mult, TinyCfg.softcap), dt);
            std.mem.writeInt(u16, out_logits_bytes[(r * V + vi) * 2 ..][0..2], encode16(capped, dt), .little);
            if (capped > best_v) {
                best_v = capped;
                best_i = @intCast(vi);
            }
        }
        out_argmax[r] = best_i;
    }
}

test "day0 muse_glimmer: multimodal text_config admission, 3:1 SWA-2048/NoPE, norms, vision ignore, sampling" {
    const mm_json =
        \\{
        \\  "model_type": "muse_glimmer",
        \\  "vision_config": {"hidden_size": 1152, "num_hidden_layers": 50},
        \\  "text_config": {
        \\    "model_type": "muse_glimmer_text",
        \\    "hidden_size": 6656,
        \\    "intermediate_size": 19968,
        \\    "num_hidden_layers": 8,
        \\    "num_attention_heads": 32,
        \\    "num_key_value_heads": 2,
        \\    "head_dim": 128,
        \\    "vocab_size": 202048,
        \\    "max_position_embeddings": 1048576,
        \\    "sliding_window": 2048,
        \\    "rms_norm_eps": 1e-5,
        \\    "post_norm_eps": 1e-8,
        \\    "qk_scale_factor": 3.87,
        \\    "output_multiplier": 0.19611613513818404,
        \\    "final_logit_softcapping": 20.0,
        \\    "hidden_activation": "silu",
        \\    "tie_word_embeddings": false,
        \\    "layer_types": [
        \\      "sliding_attention", "sliding_attention", "sliding_attention", "full_attention",
        \\      "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"
        \\    ],
        \\    "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0, 500000.0, 500000.0, 500000.0, 0],
        \\    "eos_token_id": 200001
        \\  }
        \\}
    ;
    var r = try mustAdmit(mm_json);
    defer r.arena.deinit();
    const c = r.cfg;
    try std.testing.expect(admit.isMuseGlimmer(c.model_type));
    try std.testing.expect(c.norm_add_one);
    try std.testing.expect(c.final_norm_plain);
    try std.testing.expect(c.embed_rms_norm);
    try std.testing.expect(c.weightless_qk_norm);
    try std.testing.expectEqual(@as(u32, 1048576), c.max_pos);
    try std.testing.expectEqual(@as(u32, 2048), c.sliding_window);
    try std.testing.expectApproxEqAbs(@as(f32, 500000.0), c.rope_theta, 1e-2);
    try std.testing.expectApproxEqAbs(@as(f32, 3.87), c.qk_scale_factor, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0 / @sqrt(128.0)), c.effectiveAttnScale(), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.19611613513818404), c.effectiveLogitScale(), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 20.0), c.final_logit_softcapping, 1e-5);
    for (0..8) |li| {
        const want_full = (li == 3 or li == 7);
        try std.testing.expectEqual(if (want_full) admit.LayerKind.full_attention else admit.LayerKind.sliding_attention, c.layerKind(li));
        try std.testing.expectEqual(want_full, c.isNoRope(li));
    }

    const dc = dmh.configFromAdmit(c);
    try std.testing.expectEqual(@as(u32, 1048576), dc.max_pos);
    try std.testing.expect(dc.norm_add_one and dc.final_norm_plain and dc.embed_rms_norm and dc.weightless_qk_norm);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0 / @sqrt(128.0)), dc.effectiveAttnScale(), 1e-6);

    try expectTensorOk(c, "model.vision_tower.layers.0.attn.q_proj.weight", .bf16, &.{ 1152, 1152 });
    try expectTensorOk(c, "model.vision_adapter.fc1.weight", .bf16, &.{ 4608, 4608 });
    try expectTensorOk(c, "model.vision_projection.weight", .bf16, &.{ 6656, 4608 });
    try expectTensorOk(c, "model.language_model.embed_tokens.weight", .bf16, &.{ 202048, 6656 });
    try expectTensorOk(c, "model.language_model.layers.0.self_attn.gate_proj.weight", .bf16, &.{ 4096, 6656 });
    try expectTensorOk(c, "model.language_model.layers.3.pre_feedforward_layernorm.weight", .bf16, &.{6656});
    try expectTensorOk(c, "model.language_model.layers.3.post_feedforward_layernorm.weight", .bf16, &.{6656});
    try expectTensorOk(c, "model.language_model.norm.weight", .bf16, &.{6656});
    try expectTensorOk(c, "lm_head.weight", .bf16, &.{ 202048, 6656 });

    const text_only =
        \\{"model_type":"muse_glimmer_text","hidden_size":256,"intermediate_size":512,
        \\"num_hidden_layers":4,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":128,
        \\"vocab_size":1024,"max_position_embeddings":8192,"sliding_window":2048,
        \\"rms_norm_eps":1e-5,"rope_theta":500000.0,"hidden_act":"silu"}
    ;
    var rt = try mustAdmit(text_only);
    defer rt.arena.deinit();
    try std.testing.expectEqual(admit.LayerKind.sliding_attention, rt.cfg.layerKind(0));
    try std.testing.expectEqual(admit.LayerKind.full_attention, rt.cfg.layerKind(3));
    try std.testing.expect(!rt.cfg.isNoRope(0) and rt.cfg.isNoRope(3));

    for ([_][]const u8{ "muse_glimmer", "muse_glimmer_text" }) |mt| {
        const sp = dserver.defaultSamplingParams(mt);
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), sp.temperature, 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 0.95), sp.top_p, 1e-6);
        try std.testing.expectEqual(@as(u32, 64), sp.top_k);
    }
    const def_llama = dserver.defaultSamplingParams("llama");
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), def_llama.temperature, 1e-6);
    try std.testing.expectEqual(@as(u32, 0), def_llama.top_k);

    const parsed_req = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, "{\"temperature\":0.0}", .{});
    defer parsed_req.deinit();
    const sp_mg = dserver.defaultSamplingParams("muse_glimmer");
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), req_mod.getJsonF32(parsed_req.value.object, "temperature", sp_mg.temperature), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.95), req_mod.getJsonF32(parsed_req.value.object, "top_p", sp_mg.top_p), 1e-6);
    try std.testing.expectEqual(@as(u32, 64), req_mod.getJsonU32(parsed_req.value.object, "top_k", sp_mg.top_k));
}

test "day0 muse_glimmer: fail-closed refusals on unsupported vision, quant, and layer_rope_theta" {
    const tc =
        \\"model_type":"muse_glimmer_text","hidden_size":256,"intermediate_size":512,
        \\"num_hidden_layers":4,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":128,
        \\"vocab_size":1024,"max_position_embeddings":8192,"rms_norm_eps":1e-5,"hidden_act":"silu"
    ;
    try mustRefuse("{\"model_type\":\"muse_glimmer\",\"vision_config\":\"bad\",\"text_config\":{" ++ tc ++ ",\"rope_theta\":500000.0}}", "vision_config");
    try mustRefuse("{\"model_type\":\"muse_glimmer\",\"quantization_config\":{\"quant_method\":\"fp8\"},\"text_config\":{" ++ tc ++ ",\"quantization_config\":null,\"rope_theta\":500000.0}}", "BF16/FP16");
    try mustRefuse("{\"model_type\":\"muse_glimmer\",\"text_config\":{" ++ tc ++ ",\"quantization\":{\"bits\":4,\"group_size\":64},\"rope_theta\":500000.0}}", "BF16/FP16");
    try mustRefuse("{\"model_type\":\"muse_glimmer\",\"text_config\":{" ++ tc ++ ",\"layer_rope_theta\":[500000.0,-1.0,500000.0,0]}}", "layer_rope_theta");
    try mustRefuse("{\"model_type\":\"muse_glimmer\",\"text_config\":{" ++ tc ++ ",\"layer_types\":[\"sliding_attention\",\"sliding_attention\",\"sliding_attention\",\"full_attention\"],\"layer_rope_theta\":[500000.0,10000.0,500000.0,0]}}", "uniform positive");
    try mustRefuse("{\"model_type\":\"muse_glimmer\",\"text_config\":{" ++ tc ++ ",\"layer_rope_theta\":[500000.0,0]}}", "layer_rope_theta");
}

test "day0 muse_glimmer: SPIR-V 1.5 synthesis, barrier safety, and clamped tanh across BF16/FP16" {
    const a = std.testing.allocator;
    for ([_]cg.FloatDType{ .bf16, .f16 }) |dt| {
        const emb_k: cg.KernelKey = .{ .kind = .day0_embed, .k = 6656, .dtype = dt, .embed_rms_norm = true };
        const emb_w = try cg.synthesize(a, emb_k, cg.baselineGenome(emb_k, rdna_caps), rdna_caps);
        defer a.free(emb_w);
        try dsb.validateSpvHeaderAndLocalSize(emb_w, 256, 1, 1);
        try verify_spv.verifyKernelModule(emb_w);
        try std.testing.expectEqual([3]u32{ 1, 1, 1 }, cg.dispatchGeometry(emb_k, cg.baselineGenome(emb_k, rdna_caps), 1));

        const rk_k: cg.KernelKey = .{ .kind = .day0_rope_kv, .k = 128, .n = 34, .dtype = dt, .weightless_qk_norm = true };
        const rk_w = try cg.synthesize(a, rk_k, cg.baselineGenome(rk_k, rdna_caps), rdna_caps);
        defer a.free(rk_w);
        try dsb.validateSpvHeaderAndLocalSize(rk_w, 64, 1, 1);
        try verify_spv.verifyKernelModule(rk_w);
        try std.testing.expectEqual([3]u32{ 1, 34, 1 }, cg.dispatchGeometry(rk_k, cg.baselineGenome(rk_k, rdna_caps), 1));

        for ([_]bool{ false, true }) |add1| {
            const nk: cg.KernelKey = .{ .kind = .day0_add_norm, .k = 6656, .n = 1, .dtype = dt, .norm_add_one = add1 };
            const ng = cg.baselineGenome(nk, rdna_caps);
            const nw = try cg.synthesize(a, nk, ng, rdna_caps);
            defer a.free(nw);
            try dsb.validateSpvHeaderAndLocalSize(nw, ng.local_size_x, 1, 1);
            try verify_spv.verifyKernelModule(nw);
        }

        for ([_]u8{ 32, 64 }) |sg| {
            const pf_k: cg.KernelKey = .{ .kind = .day0_prefill, .k = 128, .n = 32, .dtype = dt };
            const pf_g: cg.Day0Genome = .{ .subgroup_size = sg, .local_size_x = sg, .rows_per_wg = 1 };
            const pf_w = try cg.synthesize(a, pf_k, pf_g, rdna_caps);
            defer a.free(pf_w);
            try dsb.validateSpvHeaderAndLocalSize(pf_w, sg, 1, 1);
            try verify_spv.verifyKernelModule(pf_w);
            try std.testing.expect(hasClampedTanh(pf_w));
        }

        const lp_k: cg.KernelKey = .{ .kind = .day0_logit_post, .k = 202048, .dtype = dt };
        const lp_w = try cg.synthesize(a, lp_k, cg.baselineGenome(lp_k, rdna_caps), rdna_caps);
        defer a.free(lp_w);
        try dsb.validateSpvHeaderAndLocalSize(lp_w, 256, 1, 1);
        try verify_spv.verifyKernelModule(lp_w);
        try std.testing.expect(hasClampedTanh(lp_w));
    }
}

test "day0 muse_glimmer: 0-ULP decode == multi-row verify parity (BF16/FP16) and NaN-proof extreme logits" {
    const a = std.testing.allocator;
    const seq = [_]u32{ 3, 11, 27, 5, 19, 0, 31, 14 };
    const V = TinyCfg.vocab;
    const tail: [32]u8 = @splat(verify_mod.tail_sentinel_byte);

    for ([_]cg.FloatDType{ .bf16, .f16 }) |dt| {
        const w = try TinyWeights.init(a, dt);
        defer a.destroy(w);
        const kv_dec = try TinyKv.init(a);
        defer a.destroy(kv_dec);
        const kv_ver = try TinyKv.init(a);
        defer a.destroy(kv_ver);

        var dec_logits: [seq.len * V * 2]u8 = undefined;
        var ver_logits: [seq.len * V * 2]u8 = undefined;
        var dec_toks: [seq.len]u32 = undefined;
        var ver_toks: [seq.len]u32 = undefined;

        for (seq, 0..) |tok, pos| {
            forwardRowsMuse(w, kv_dec, &.{tok}, pos, dec_logits[pos * V * 2 ..][0 .. V * 2], dec_toks[pos .. pos + 1], dt);
        }
        forwardRowsMuse(w, kv_ver, seq[0..4], 0, ver_logits[0 .. 4 * V * 2], ver_toks[0..4], dt);
        forwardRowsMuse(w, kv_ver, seq[4..8], 4, ver_logits[4 * V * 2 ..][0 .. 4 * V * 2], ver_toks[4..8], dt);

        const res = verify_mod.verifyOutputBuffers(&dec_logits, &ver_logits, dt, &tail);
        try std.testing.expect(res.passed_exact and res.bit_exact);
        try std.testing.expectEqual(@as(u32, 0), res.max_ulp_err);
        try std.testing.expectEqualSlices(u32, &dec_toks, &ver_toks);

        var planted = ver_logits;
        const orig_u16 = std.mem.readInt(u16, planted[0..2], .little);
        std.mem.writeInt(u16, planted[0..2], orig_u16 +% 1, .little);
        const bad = verify_mod.verifyOutputBuffers(&dec_logits, &planted, dt, &tail);
        try std.testing.expect(!bad.passed_exact and !bad.bit_exact);
        try std.testing.expectEqual(@as(u32, 1), bad.max_ulp_err);
    }

    const extremes = [_]f32{ 1.0e30, -1.0e30, 65504.0, -65504.0, 1.0e38, -1.0e38, std.math.inf(f32), -std.math.inf(f32) };
    for (extremes) |raw| {
        const capped = verify_mod.cpuRefSoftcap(raw * TinyCfg.out_mult, TinyCfg.softcap);
        try std.testing.expect(std.math.isFinite(capped));
        try std.testing.expect(@abs(capped) <= TinyCfg.softcap + 1e-4);
        const want: f32 = if (raw > 0.0) TinyCfg.softcap else -TinyCfg.softcap;
        try std.testing.expectApproxEqAbs(want, capped, 1e-4);
    }
}
