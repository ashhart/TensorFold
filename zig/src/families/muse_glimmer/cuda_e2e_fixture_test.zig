//! Synthetic multi-layer Muse-Glimmer checkpoint fixture, CPU reference, and independent FP64 oracle.
const std = @import("std");
const core = @import("core");
const cfg_mod = @import("cuda_config.zig");
const ref = @import("cuda_ref.zig");

const Dtype = cfg_mod.Dtype;

pub const Micro = struct {
    pub const layers: usize = 4;
    pub const hidden: usize = 64;
    pub const heads: usize = 4;
    pub const kv_heads: usize = 2;
    pub const head_dim: usize = 128;
    pub const q_dim: usize = heads * head_dim;
    pub const kv_dim: usize = kv_heads * head_dim;
    pub const inter: usize = 96;
    pub const vocab: usize = 32;
    pub const window: usize = 3;
    pub const max_pos: usize = 64;
    pub const rms_eps: f64 = 1e-5;
    pub const post_eps: f64 = 1e-8;
    pub const qk_scale: f64 = 3.87;
    pub const out_mult: f64 = 0.19611613513818404;
    pub const softcap: f64 = 20.0;
    pub const rope_theta: f64 = 500000.0;
};

fn detF32(seed: u64, idx: usize) f32 {
    var x = seed ^ (@as(u64, idx) *% 0x9e3779b97f4a7c15);
    x ^= x >> 30;
    x *%= 0xbf58476d1ce4e5b9;
    x ^= x >> 27;
    x *%= 0x94d049bb133111eb;
    const u: u32 = @truncate(x >> 40);
    return (@as(f32, @floatFromInt(u)) / @as(f32, 1 << 24)) * 2.0 - 1.0;
}

fn fill16(buf: []u16, seed: u64, scale: f32, dt: Dtype) void {
    for (buf, 0..) |*slot, i| slot.* = ref.store16(detF32(seed, i) * scale, dt);
}

pub const HostWeights = struct {
    embed: [Micro.vocab * Micro.hidden]u16,
    final_norm: [Micro.hidden]u16,
    lm_head: [Micro.vocab * Micro.hidden]u16,
    ly: [Micro.layers]Layer,

    pub const Layer = struct {
        in_norm: [Micro.hidden]u16,
        post_attn: [Micro.hidden]u16,
        pre_ffn: [Micro.hidden]u16,
        post_ffn: [Micro.hidden]u16,
        wq: [Micro.q_dim * Micro.hidden]u16,
        wk: [Micro.kv_dim * Micro.hidden]u16,
        wv: [Micro.kv_dim * Micro.hidden]u16,
        wg: [Micro.q_dim * Micro.hidden]u16,
        wo: [Micro.hidden * Micro.q_dim]u16,
        mg: [Micro.inter * Micro.hidden]u16,
        mu: [Micro.inter * Micro.hidden]u16,
        md: [Micro.hidden * Micro.inter]u16,
    };

    pub fn build(dt: Dtype) HostWeights {
        var hw: HostWeights = undefined;
        fill16(&hw.embed, 11, 0.35, dt);
        for (&hw.final_norm, 0..) |*slot, i| {
            const sign: f32 = if (i % 2 == 0) 2.5 else -2.5;
            slot.* = ref.store16(sign + detF32(12, i) * 0.15, dt);
        }
        fill16(&hw.lm_head, 13, 0.25, dt);
        for (&hw.ly, 0..) |*ly, i| {
            const b = 100 + i * 20;
            fill16(&ly.in_norm, b + 0, 0.10, dt);
            fill16(&ly.post_attn, b + 1, 0.10, dt);
            fill16(&ly.pre_ffn, b + 2, 0.10, dt);
            fill16(&ly.post_ffn, b + 3, 0.10, dt);
            fill16(&ly.wq, b + 4, 0.12, dt);
            fill16(&ly.wk, b + 5, 0.12, dt);
            fill16(&ly.wv, b + 6, 0.12, dt);
            fill16(&ly.wg, b + 7, 0.20, dt);
            fill16(&ly.wo, b + 8, 0.12, dt);
            fill16(&ly.mg, b + 9, 0.12, dt);
            fill16(&ly.mu, b + 10, 0.12, dt);
            fill16(&ly.md, b + 11, 0.12, dt);
        }
        return hw;
    }
};

pub fn writeCheckpoint(
    gpa: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    hw: *const HostWeights,
    dt: Dtype,
    multimodal: bool,
    sharded: bool,
) !void {
    const dt_cfg = if (dt == .bf16) "bfloat16" else "float16";
    const dt_st = if (dt == .bf16) "BF16" else "F16";
    const text_body = try std.fmt.allocPrint(gpa,
        \\"attention_bias":false,"bos_token_id":1,"eos_token_id":2,"final_logit_softcapping":{d},
        \\"head_dim":{d},"hidden_activation":"silu","hidden_size":{d},"intermediate_size":{d},
        \\"max_position_embeddings":{d},"model_type":"muse_glimmer_text","num_attention_heads":{d},
        \\"num_hidden_layers":{d},"num_key_value_heads":{d},"output_multiplier":{d},"pad_token_id":0,
        \\"post_norm_eps":{e},"qk_scale_factor":{d},"quantization_config":null,"rms_norm_eps":{e},
        \\"rope_parameters":{{"rope_theta":{d},"rope_type":"default"}},"sliding_window":{d},
        \\"tie_word_embeddings":false,"vocab_size":{d},
        \\"layer_types":["sliding_attention","sliding_attention","sliding_attention","full_attention"],
        \\"layer_rope_theta":[500000.0,500000.0,500000.0,0]
    , .{
        Micro.softcap,  Micro.head_dim, Micro.hidden,     Micro.inter,    Micro.max_pos,
        Micro.heads,    Micro.layers,   Micro.kv_heads,   Micro.out_mult, Micro.post_eps,
        Micro.qk_scale, Micro.rms_eps,  Micro.rope_theta, Micro.window,   Micro.vocab,
    });
    defer gpa.free(text_body);
    const cfg_json = if (multimodal)
        try std.fmt.allocPrint(gpa, "{{\"model_type\":\"muse_glimmer\",\"dtype\":\"{s}\",\"quantization_config\":null,\"vision_config\":{{\"hidden_size\":16}},\"text_config\":{{{s}}}}}", .{ dt_cfg, text_body })
    else
        try std.fmt.allocPrint(gpa, "{{\"dtype\":\"{s}\",{s}}}", .{ dt_cfg, text_body });
    defer gpa.free(cfg_json);
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });
    try dir.writeFile(io, .{ .sub_path = "generation_config.json", .data = "{\"eos_token_id\":[2,3]}" });

    const pfx = if (multimodal) "model.language_model." else "model.";
    var s0: std.ArrayList(core.checkpoint_fixture.Entry) = .empty;
    defer s0.deinit(gpa);
    var s1: std.ArrayList(core.checkpoint_fixture.Entry) = .empty;
    defer s1.deinit(gpa);
    var names: std.ArrayList([]u8) = .empty;
    defer {
        for (names.items) |n| gpa.free(n);
        names.deinit(gpa);
    }
    const push = struct {
        fn f(a: std.mem.Allocator, dst: *std.ArrayList(core.checkpoint_fixture.Entry), nl: *std.ArrayList([]u8), name: []const u8, dts: []const u8, sh: []const usize, bytes: []const u8) !void {
            const copy = try a.dupe(u8, name);
            try nl.append(a, copy);
            try dst.append(a, .{ .name = copy, .dtype = dts, .shape = sh, .bytes = bytes });
        }
    }.f;

    const emb_nm = try std.fmt.allocPrint(gpa, "{s}embed_tokens.weight", .{pfx});
    defer gpa.free(emb_nm);
    const nrm_nm = try std.fmt.allocPrint(gpa, "{s}norm.weight", .{pfx});
    defer gpa.free(nrm_nm);
    try push(gpa, &s0, &names, emb_nm, dt_st, &.{ Micro.vocab, Micro.hidden }, std.mem.sliceAsBytes(&hw.embed));
    try push(gpa, if (sharded) &s1 else &s0, &names, nrm_nm, dt_st, &.{Micro.hidden}, std.mem.sliceAsBytes(&hw.final_norm));
    try push(gpa, if (sharded) &s1 else &s0, &names, "lm_head.weight", dt_st, &.{ Micro.vocab, Micro.hidden }, std.mem.sliceAsBytes(&hw.lm_head));

    var buf: [160]u8 = undefined;
    for (&hw.ly, 0..) |*ly, i| {
        const dst = if (sharded and i >= 2) &s1 else &s0;
        const specs = [_]struct { suf: []const u8, sh: []const usize, bytes: []const u8 }{
            .{ .suf = "input_layernorm.weight", .sh = &.{Micro.hidden}, .bytes = std.mem.sliceAsBytes(&ly.in_norm) },
            .{ .suf = "post_attention_layernorm.weight", .sh = &.{Micro.hidden}, .bytes = std.mem.sliceAsBytes(&ly.post_attn) },
            .{ .suf = "pre_feedforward_layernorm.weight", .sh = &.{Micro.hidden}, .bytes = std.mem.sliceAsBytes(&ly.pre_ffn) },
            .{ .suf = "post_feedforward_layernorm.weight", .sh = &.{Micro.hidden}, .bytes = std.mem.sliceAsBytes(&ly.post_ffn) },
            .{ .suf = "self_attn.q_proj.weight", .sh = &.{ Micro.q_dim, Micro.hidden }, .bytes = std.mem.sliceAsBytes(&ly.wq) },
            .{ .suf = "self_attn.k_proj.weight", .sh = &.{ Micro.kv_dim, Micro.hidden }, .bytes = std.mem.sliceAsBytes(&ly.wk) },
            .{ .suf = "self_attn.v_proj.weight", .sh = &.{ Micro.kv_dim, Micro.hidden }, .bytes = std.mem.sliceAsBytes(&ly.wv) },
            .{ .suf = "self_attn.gate_proj.weight", .sh = &.{ Micro.q_dim, Micro.hidden }, .bytes = std.mem.sliceAsBytes(&ly.wg) },
            .{ .suf = "self_attn.o_proj.weight", .sh = &.{ Micro.hidden, Micro.q_dim }, .bytes = std.mem.sliceAsBytes(&ly.wo) },
            .{ .suf = "mlp.gate_proj.weight", .sh = &.{ Micro.inter, Micro.hidden }, .bytes = std.mem.sliceAsBytes(&ly.mg) },
            .{ .suf = "mlp.up_proj.weight", .sh = &.{ Micro.inter, Micro.hidden }, .bytes = std.mem.sliceAsBytes(&ly.mu) },
            .{ .suf = "mlp.down_proj.weight", .sh = &.{ Micro.hidden, Micro.inter }, .bytes = std.mem.sliceAsBytes(&ly.md) },
        };
        for (specs) |sp| {
            const nm = try std.fmt.bufPrint(&buf, "{s}layers.{d}.{s}", .{ pfx, i, sp.suf });
            try push(gpa, dst, &names, nm, dt_st, sp.sh, sp.bytes);
        }
    }
    // Realistic 4D FP32 vision patch tensor verifies text-only loading ignores vision tower cleanly.
    const vis_patch = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    if (multimodal) {
        try push(gpa, if (sharded) &s1 else &s0, &names, "model.vision_tower.patch_embedder.weight", "F32", &.{ 1, 1, 2, 2 }, std.mem.sliceAsBytes(&vis_patch));
    }
    if (!sharded) {
        try core.checkpoint_fixture.write(gpa, io, dir, "model.safetensors", s0.items);
        return;
    }
    const f0 = "model-00001-of-00002.safetensors";
    const f1 = "model-00002-of-00002.safetensors";
    try core.checkpoint_fixture.write(gpa, io, dir, f0, s0.items);
    try core.checkpoint_fixture.write(gpa, io, dir, f1, s1.items);
    var idx_json: std.ArrayList(u8) = .empty;
    defer idx_json.deinit(gpa);
    try idx_json.appendSlice(gpa, "{\"weight_map\":{");
    var first_item = true;
    for (s0.items) |e| {
        if (!first_item) try idx_json.append(gpa, ',');
        first_item = false;
        try idx_json.print(gpa, "\"{s}\":\"{s}\"", .{ e.name, f0 });
    }
    for (s1.items) |e| {
        if (!first_item) try idx_json.append(gpa, ',');
        first_item = false;
        try idx_json.print(gpa, "\"{s}\":\"{s}\"", .{ e.name, f1 });
    }
    try idx_json.appendSlice(gpa, "}}");
    try dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = idx_json.items });
}

pub fn cpuForwardRef(hw: *const HostWeights, dt: Dtype, prompt: []const u32) [Micro.vocab]f32 {
    var k_cache: [Micro.layers][Micro.max_pos * Micro.kv_dim]u16 = @splat(@splat(0));
    var v_cache: [Micro.layers][Micro.max_pos * Micro.kv_dim]u16 = @splat(@splat(0));
    var res: [Micro.hidden]f32 = undefined;
    var normed: [Micro.hidden]u16 = undefined;
    var q: [Micro.q_dim]u16 = undefined;
    var k: [Micro.kv_dim]u16 = undefined;
    var v: [Micro.kv_dim]u16 = undefined;
    var g: [Micro.q_dim]u16 = undefined;
    var att: [Micro.q_dim]u16 = undefined;
    var sub: [Micro.hidden]u16 = undefined;
    var mg: [Micro.inter]u16 = undefined;
    var mu: [Micro.inter]u16 = undefined;
    var ma: [Micro.inter]u16 = undefined;
    var logits: [Micro.vocab]f32 = undefined;
    const sm_scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, Micro.head_dim)));
    for (prompt, 0..) |tok, pos| {
        ref.embedLookup(&hw.embed, &.{tok}, &res, Micro.hidden, @floatCast(Micro.rms_eps), dt);
        ref.centeredRmsNormF32(&res, &hw.ly[0].in_norm, &normed, @floatCast(Micro.rms_eps), dt);
        for (&hw.ly, 0..) |*ly, li| {
            const is_full = (li == 3);
            const ring_win: usize = if (is_full) 0 else Micro.window;
            const theta: f64 = if (is_full) 0.0 else Micro.rope_theta;
            ref.linear16(&normed, &ly.wq, &q, Micro.q_dim, Micro.hidden, dt);
            ref.linear16(&normed, &ly.wk, &k, Micro.kv_dim, Micro.hidden, dt);
            ref.linear16(&normed, &ly.wv, &v, Micro.kv_dim, Micro.hidden, dt);
            ref.linear16(&normed, &ly.wg, &g, Micro.q_dim, Micro.hidden, dt);
            ref.ropeNeoxKvWriteRing(&q, &k, &v, &k_cache[li], &v_cache[li], @intCast(pos), Micro.heads, Micro.kv_heads, Micro.head_dim, Micro.max_pos, ring_win, theta, @floatCast(Micro.qk_scale), @floatCast(Micro.rms_eps), dt);
            ref.gqaDecodeGatedRing(&q, &k_cache[li], &v_cache[li], &g, &att, @intCast(pos), Micro.heads, Micro.kv_heads, Micro.head_dim, Micro.max_pos, ring_win, sm_scale, dt);
            ref.linear16(&att, &ly.wo, &sub, Micro.hidden, Micro.q_dim, dt);
            ref.postNormResidual(&res, &sub, &ly.post_attn, &ly.pre_ffn, &normed, @floatCast(Micro.post_eps), @floatCast(Micro.rms_eps), true, dt);
            ref.linear16(&normed, &ly.mg, &mg, Micro.inter, Micro.hidden, dt);
            ref.linear16(&normed, &ly.mu, &mu, Micro.inter, Micro.hidden, dt);
            ref.swiglu(&mg, &mu, &ma, dt);
            ref.linear16(&ma, &ly.md, &sub, Micro.hidden, Micro.inter, dt);
            const is_last = (li + 1 == Micro.layers);
            const next_w: []const u16 = if (is_last) &hw.final_norm else &hw.ly[li + 1].in_norm;
            ref.postNormResidual(&res, &sub, &ly.post_ffn, next_w, &normed, @floatCast(Micro.post_eps), @floatCast(Micro.rms_eps), !is_last, dt);
        }
    }
    ref.linearF32Out(&normed, &hw.lm_head, &logits, Micro.vocab, Micro.hidden, dt);
    ref.logitSoftcap(&logits, @floatCast(Micro.out_mult), @floatCast(Micro.softcap));
    return logits;
}

fn oracle64Linear(x: []const f64, w: []const u16, out: []f64, out_dim: usize, in_dim: usize, dt: Dtype) void {
    for (0..out_dim) |o| {
        var acc: f64 = 0.0;
        const row = o * in_dim;
        for (0..in_dim) |i| acc += x[i] * @as(f64, ref.load16(w[row + i], dt));
        out[o] = acc;
    }
}

fn oracle64Rms(x: []const f64, w: ?[]const u16, out: []f64, eps: f64, centered: bool, dt: Dtype) void {
    var ss: f64 = 0.0;
    for (x) |v| ss += v * v;
    const inv = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(x.len)) + eps);
    for (x, 0..) |v, i| {
        const sc: f64 = if (w) |wp| (if (centered) 1.0 + @as(f64, ref.load16(wp[i], dt)) else @as(f64, ref.load16(wp[i], dt))) else 1.0;
        out[i] = v * inv * sc;
    }
}

/// Independent pure-FP64 multi-layer Muse-Glimmer oracle (zero BF16/FP16 intermediate rounding).
pub fn oracle64Forward(hw: *const HostWeights, dt: Dtype, prompt: []const u32) [Micro.vocab]f64 {
    var k_cache: [Micro.layers][Micro.max_pos * Micro.kv_dim]f64 = @splat(@splat(0.0));
    var v_cache: [Micro.layers][Micro.max_pos * Micro.kv_dim]f64 = @splat(@splat(0.0));
    var res: [Micro.hidden]f64 = undefined;
    var normed: [Micro.hidden]f64 = undefined;
    var q: [Micro.q_dim]f64 = undefined;
    var k: [Micro.kv_dim]f64 = undefined;
    var v: [Micro.kv_dim]f64 = undefined;
    var g: [Micro.q_dim]f64 = undefined;
    var att: [Micro.q_dim]f64 = undefined;
    var sub: [Micro.hidden]f64 = undefined;
    var post: [Micro.hidden]f64 = undefined;
    var mg: [Micro.inter]f64 = undefined;
    var mu: [Micro.inter]f64 = undefined;
    var ma: [Micro.inter]f64 = undefined;
    var logits: [Micro.vocab]f64 = undefined;
    const sm_scale: f64 = 1.0 / @sqrt(@as(f64, Micro.head_dim));
    const half = Micro.head_dim / 2;
    const group = Micro.heads / Micro.kv_heads;
    for (prompt, 0..) |tok, pos| {
        ref.oracle64EmbedNorm(hw.embed[@as(usize, tok) * Micro.hidden ..][0..Micro.hidden], &res, Micro.rms_eps, dt);
        for (&hw.ly, 0..) |*ly, li| {
            const is_full = (li == 3);
            oracle64Rms(&res, &ly.in_norm, &normed, Micro.rms_eps, true, dt);
            oracle64Linear(&normed, &ly.wq, &q, Micro.q_dim, Micro.hidden, dt);
            oracle64Linear(&normed, &ly.wk, &k, Micro.kv_dim, Micro.hidden, dt);
            oracle64Linear(&normed, &ly.wv, &v, Micro.kv_dim, Micro.hidden, dt);
            oracle64Linear(&normed, &ly.wg, &g, Micro.q_dim, Micro.hidden, dt);
            for (0..Micro.heads) |h| {
                const off = h * Micro.head_dim;
                var ss: f64 = 0.0;
                for (0..Micro.head_dim) |d| ss += q[off + d] * q[off + d];
                const mult = Micro.qk_scale / @sqrt(ss / @as(f64, Micro.head_dim) + Micro.rms_eps);
                for (0..half) |p| {
                    const x0 = q[off + p] * mult;
                    const x1 = q[off + p + half] * mult;
                    if (!is_full) {
                        const inv = std.math.pow(f64, Micro.rope_theta, -2.0 * @as(f64, @floatFromInt(p)) / @as(f64, Micro.head_dim));
                        const ang = @as(f64, @floatFromInt(pos)) * inv;
                        q[off + p] = x0 * @cos(ang) - x1 * @sin(ang);
                        q[off + p + half] = x0 * @sin(ang) + x1 * @cos(ang);
                    } else {
                        q[off + p] = x0;
                        q[off + p + half] = x1;
                    }
                }
            }
            const dst_row = pos * Micro.kv_dim;
            for (0..Micro.kv_heads) |h| {
                const src = h * Micro.head_dim;
                const dst = dst_row + src;
                var ss: f64 = 0.0;
                for (0..Micro.head_dim) |d| ss += k[src + d] * k[src + d];
                const mult = 1.0 / @sqrt(ss / @as(f64, Micro.head_dim) + Micro.rms_eps);
                for (0..half) |p| {
                    const k0 = k[src + p] * mult;
                    const k1 = k[src + p + half] * mult;
                    if (!is_full) {
                        const inv = std.math.pow(f64, Micro.rope_theta, -2.0 * @as(f64, @floatFromInt(p)) / @as(f64, Micro.head_dim));
                        const ang = @as(f64, @floatFromInt(pos)) * inv;
                        k_cache[li][dst + p] = k0 * @cos(ang) - k1 * @sin(ang);
                        k_cache[li][dst + p + half] = k0 * @sin(ang) + k1 * @cos(ang);
                    } else {
                        k_cache[li][dst + p] = k0;
                        k_cache[li][dst + p + half] = k1;
                    }
                    v_cache[li][dst + p] = v[src + p];
                    v_cache[li][dst + p + half] = v[src + p + half];
                }
            }
            const start: usize = if (!is_full and pos >= Micro.window) pos - Micro.window + 1 else 0;
            for (0..Micro.heads) |qh| {
                const kvh = qh / group;
                const qb = qh * Micro.head_dim;
                var max_s: f64 = -std.math.inf(f64);
                for (start..pos + 1) |ti| {
                    var dot: f64 = 0.0;
                    const kb = ti * Micro.kv_dim + kvh * Micro.head_dim;
                    for (0..Micro.head_dim) |d| dot += q[qb + d] * k_cache[li][kb + d];
                    max_s = @max(max_s, dot * sm_scale);
                }
                var acc: [Micro.head_dim]f64 = @splat(0.0);
                var denom: f64 = 0.0;
                for (start..pos + 1) |ti| {
                    var dot: f64 = 0.0;
                    const kb = ti * Micro.kv_dim + kvh * Micro.head_dim;
                    for (0..Micro.head_dim) |d| dot += q[qb + d] * k_cache[li][kb + d];
                    const w = @exp(dot * sm_scale - max_s);
                    denom += w;
                    for (0..Micro.head_dim) |d| acc[d] += w * v_cache[li][kb + d];
                }
                for (0..Micro.head_dim) |d| {
                    const sig = 1.0 / (1.0 + @exp(-g[qb + d]));
                    att[qb + d] = (acc[d] / denom) * sig;
                }
            }
            oracle64Linear(&att, &ly.wo, &sub, Micro.hidden, Micro.q_dim, dt);
            oracle64Rms(&sub, &ly.post_attn, &post, Micro.post_eps, true, dt);
            for (0..Micro.hidden) |d| res[d] += post[d];
            oracle64Rms(&res, &ly.pre_ffn, &normed, Micro.rms_eps, true, dt);
            oracle64Linear(&normed, &ly.mg, &mg, Micro.inter, Micro.hidden, dt);
            oracle64Linear(&normed, &ly.mu, &mu, Micro.inter, Micro.hidden, dt);
            for (0..Micro.inter) |d| ma[d] = (mg[d] / (1.0 + @exp(-mg[d]))) * mu[d];
            oracle64Linear(&ma, &ly.md, &sub, Micro.hidden, Micro.inter, dt);
            oracle64Rms(&sub, &ly.post_ffn, &post, Micro.post_eps, true, dt);
            for (0..Micro.hidden) |d| res[d] += post[d];
        }
    }
    oracle64Rms(&res, &hw.final_norm, &normed, Micro.rms_eps, false, dt);
    oracle64Linear(&normed, &hw.lm_head, &logits, Micro.vocab, Micro.hidden, dt);
    for (&logits) |*slot| {
        const sc = slot.* * Micro.out_mult;
        const u = std.math.clamp(sc / Micro.softcap, -15.0, 15.0);
        slot.* = Micro.softcap * std.math.tanh(u);
    }
    return logits;
}
