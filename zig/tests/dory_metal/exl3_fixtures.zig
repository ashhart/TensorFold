//! Synthetic EXL3 + Block-FP8 + EXL3-K5 head checkpoint fixtures for Dory Metal tests.
const std = @import("std");
const tf = @import("tensorfold");
const dory = tf.dory_metal;
const bfr = tf.bf16_round;
const Config = dory.Config;
const h = @import("helpers.zig");
const RawEntry = h.RawEntry;
const writeRawSafetensors = h.writeRawSafetensors;
const bf16BytesFromF64 = h.bf16BytesFromF64;
const f16Bytes = h.f16Bytes;
const i16Bytes = h.i16Bytes;
const mcgScalarBytes = h.mcgScalarBytes;
const randF16Vec = h.randF16Vec;
const makeExl3LinearWith = h.makeExl3LinearWith;
const makeExl3LinearWithHalves = h.makeExl3LinearWithHalves;
const makeExl3Linear = h.makeExl3Linear;

pub fn writeExl3Fp8Option3aCheckpoint(
    a: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    c: Config,
    rw: *dory.ref.Weights,
) !void {
    var prng = std.Random.DefaultPrng.init(0xd0e1e304);
    const rng = prng.random();
    const d = c.hidden;
    const inter = c.intermediate;
    const qd = c.qDim();
    const kvd = c.kvDim();
    const w_k4: tf.exl3_format.Width = .{ .halves = 8 };

    var dense_shard: std.ArrayList(RawEntry) = .empty;
    var input_shard: std.ArrayList(RawEntry) = .empty;
    var rec_shard: std.ArrayList(RawEntry) = .empty;
    var out_shard: std.ArrayList(RawEntry) = .empty;

    // 1. Row-local EXL3-K4 (mcg) backbone.embeddings
    {
        const tr = c.vocab / 16;
        const tc = d / 16;
        const tile_words = w_k4.tileWords();
        const trellis = try a.alloc(i16, tr * tc * tile_words);
        for (trellis) |*t| t.* = rng.int(i16);
        const suh = try randF16Vec(a, rng, c.vocab, 0.8, 1.2, false);
        const svh = try randF16Vec(a, rng, d, 0.1, 0.2, false);
        try dense_shard.append(a, .{
            .name = "backbone.embeddings.trellis",
            .dtype = "I16",
            .shape = try a.dupe(usize, &.{ tr, tc, tile_words }),
            .raw = try i16Bytes(a, trellis),
        });
        try dense_shard.append(a, .{
            .name = "backbone.embeddings.suh",
            .dtype = "F16",
            .shape = try a.dupe(usize, &.{c.vocab}),
            .raw = try f16Bytes(a, suh),
        });
        try dense_shard.append(a, .{
            .name = "backbone.embeddings.svh",
            .dtype = "F16",
            .shape = try a.dupe(usize, &.{d}),
            .raw = try f16Bytes(a, svh),
        });
        try dense_shard.append(a, .{
            .name = "backbone.embeddings.mcg",
            .dtype = "I32",
            .shape = &.{},
            .raw = try mcgScalarBytes(a),
        });

        const wq_f16 = try a.alloc(f16, c.vocab * d);
        tf.exl3_format.unpack(w_k4, .mcg, trellis, tr, tc, wq_f16);
        const emb_f64 = try a.alloc(f64, c.vocab * d);
        for (emb_f64, wq_f16) |*dst_v, src_v| dst_v.* = @floatCast(src_v);
        tf.exl3_format.rotate(emb_f64, c.vocab, d, 1);
        for (0..c.vocab) |row| {
            const su: f64 = @floatCast(suh[row]);
            for (0..d) |col| {
                const sv: f64 = @floatCast(svh[col]);
                rw.embed[row * d + col] = bfr.bf16(emb_f64[row * d + col] * sv * su);
            }
        }
    }

    // 2. 128x128 OCP E4M3FN Block-FP8 lm_head + BF16 logit_scale
    {
        const q_u8 = try a.alloc(u8, c.vocab * d);
        for (q_u8) |*b| {
            var code: u8 = rng.int(u8);
            if ((code & 0x7f) == 0x7f) code ^= 1;
            b.* = code;
        }
        const nb = c.vocab / 128;
        const kb = d / 128;
        const scales = try a.alloc(f32, nb * kb);
        const scales_raw = try a.alloc(u8, nb * kb * 4);
        for (scales, 0..) |*sc, i| {
            sc.* = 0.0001 + rng.float(f32) * 0.00015;
            std.mem.writeInt(u32, scales_raw[4 * i ..][0..4], @bitCast(sc.*), .little);
        }
        try dense_shard.append(a, .{
            .name = "lm_head.weight",
            .dtype = "F8_E4M3",
            .shape = try a.dupe(usize, &.{ c.vocab, d }),
            .raw = q_u8,
        });
        try dense_shard.append(a, .{
            .name = "lm_head.weight_scale_inv",
            .dtype = "F32",
            .shape = try a.dupe(usize, &.{ nb, kb }),
            .raw = scales_raw,
        });
        try dense_shard.append(a, .{
            .name = "lm_head.logit_scale",
            .dtype = "BF16",
            .shape = try a.dupe(usize, &.{c.vocab}),
            .raw = try bf16BytesFromF64(a, rw.logit_scale),
        });
        for (0..c.vocab) |row| {
            for (0..d) |col| {
                const sc: f64 = @floatCast(scales[(row / 128) * kb + (col / 128)]);
                rw.head[row * d + col] = tf.quant.fp8.e4m3(q_u8[row * d + col]) * sc;
            }
        }
    }

    // 3. Sublayers: EXL3-K4 (mcg) linears with shared suh across q/k/v/g and gate/up + BF16 1D scales
    for (rw.subs, 0..) |*sub, i| {
        const pre = try std.fmt.allocPrint(a, "backbone.layers.{d}.", .{i});
        const shard = if (i < c.input) &input_shard else if (i < c.input + c.recurrent) &rec_shard else &out_shard;
        switch (sub.*) {
            .mlp => |*pm| {
                try dense_shard.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}mlp_alpha", .{pre}), .dtype = "BF16", .shape = try a.dupe(usize, &.{d}), .raw = try bf16BytesFromF64(a, pm.alpha) });
                try dense_shard.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}mixer.suv_gate", .{pre}), .dtype = "BF16", .shape = try a.dupe(usize, &.{inter}), .raw = try bf16BytesFromF64(a, pm.suv_gate) });
                try dense_shard.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}mixer.suv_up", .{pre}), .dtype = "BF16", .shape = try a.dupe(usize, &.{inter}), .raw = try bf16BytesFromF64(a, pm.suv_up) });
                const gu_suh = try randF16Vec(a, rng, d, 0.75, 1.25, true);
                try makeExl3Linear(a, rng, shard, try std.fmt.allocPrint(a, "{s}mixer.gate_proj", .{pre}), inter, d, gu_suh, pm.gate.w);
                try makeExl3Linear(a, rng, shard, try std.fmt.allocPrint(a, "{s}mixer.up_proj", .{pre}), inter, d, gu_suh, pm.up.w);
                try makeExl3Linear(a, rng, shard, try std.fmt.allocPrint(a, "{s}mixer.down_proj", .{pre}), d, inter, null, pm.down.w);
            },
            .attn => |*pa| {
                try dense_shard.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}attn_alpha", .{pre}), .dtype = "BF16", .shape = try a.dupe(usize, &.{d}), .raw = try bf16BytesFromF64(a, pa.alpha) });
                try dense_shard.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}mixer.sqk", .{pre}), .dtype = "BF16", .shape = try a.dupe(usize, &.{qd}), .raw = try bf16BytesFromF64(a, pa.sqk) });
                try dense_shard.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}mixer.s_gate", .{pre}), .dtype = "BF16", .shape = try a.dupe(usize, &.{qd}), .raw = try bf16BytesFromF64(a, pa.s_gate) });
                const qkvg_suh = try randF16Vec(a, rng, d, 0.75, 1.25, true);
                try makeExl3Linear(a, rng, shard, try std.fmt.allocPrint(a, "{s}mixer.q_proj", .{pre}), qd, d, qkvg_suh, pa.q.w);
                try makeExl3Linear(a, rng, shard, try std.fmt.allocPrint(a, "{s}mixer.k_proj", .{pre}), kvd, d, qkvg_suh, pa.k.w);
                try makeExl3Linear(a, rng, shard, try std.fmt.allocPrint(a, "{s}mixer.v_proj", .{pre}), kvd, d, qkvg_suh, pa.v.w);
                try makeExl3Linear(a, rng, shard, try std.fmt.allocPrint(a, "{s}mixer.g_proj", .{pre}), qd, d, qkvg_suh, pa.g.w);
                try makeExl3Linear(a, rng, shard, try std.fmt.allocPrint(a, "{s}mixer.o_proj", .{pre}), d, qd, null, pa.o.w);
            },
        }
    }

    const shard_names = [_][]const u8{
        "dense-00001.safetensors",
        "exl3-input.safetensors",
        "exl3-recurrent.safetensors",
        "exl3-output.safetensors",
    };
    const shard_lists = [_][]const RawEntry{
        dense_shard.items,
        input_shard.items,
        rec_shard.items,
        out_shard.items,
    };
    var idx_w: std.Io.Writer.Allocating = .init(a);
    try idx_w.writer.writeAll("{\"metadata\":{},\"weight_map\":{");
    var first_entry = true;
    for (shard_names, shard_lists) |sname, slist| {
        try writeRawSafetensors(a, io, dir, sname, slist);
        for (slist) |e| {
            try idx_w.writer.print("{s}\"{s}\":\"{s}\"", .{ if (first_entry) "" else ",", e.name, sname });
            first_entry = false;
        }
    }
    try idx_w.writer.writeAll("}}");
    try dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = idx_w.written() });

    var cfg_w: std.Io.Writer.Allocating = .init(a);
    try cfg_w.writer.print(
        \\{{"model_type":"dory","vocab_size":{d},"hidden_size":{d},"intermediate_size":{d},"num_hidden_layers":{d},
        \\"num_attention_heads":{d},"num_key_value_heads":{d},"head_dim":{d},"n_input_layers":{d},"n_recurrent_layers":{d},
        \\"n_output_layers":{d},"n_recurrent_loops":{d},"sliding_window":{d},"max_position_embeddings":{d},
        \\"initializer_range":{d},"ngpt_alpha_init":{d},"attention_output_gate_logit_scale_init":null,
        \\"tie_word_embeddings":false,"mlp_bias":false,"attention_bias":false,"hidden_act":"silu",
        \\"quantization_config":{{"quant_method":"exl3","format":"dory-exl3-fp8-v2","linear_k":4,"linear_codebook":"mcg",
        \\"embed_format":"exl3_k4_mcg_row_local","lm_head_format":"fp8_e4m3_block_128x128","shared_group_suh":true,"bits":4.0}},
        \\"rope_parameters":{{"sliding_attention":{{"rope_type":"default","rope_theta":{d},"partial_rotary_factor":1.0}},
        \\"full_attention":{{"rope_type":"default","rope_theta":{d},"partial_rotary_factor":1.0}}}},
        \\"layer_types":[
    , .{
        c.vocab,      c.hidden,   c.intermediate, c.sublayers,
        c.heads,      c.kv_heads, c.head_dim,     c.input,
        c.recurrent,  c.output,   c.loops,        c.window,
        c.positions,  c.std,      c.alpha_init,   c.theta_sliding,
        c.theta_full,
    });
    for (c.kinds[0..c.sublayers], 0..) |k, i| {
        const nm = switch (k) {
            .sliding => "sliding_attention",
            .full => "full_attention",
            .mlp => "mlp",
        };
        try cfg_w.writer.print("{s}\"{s}\"", .{ if (i == 0) "" else ",", nm });
    }
    try cfg_w.writer.writeAll("]}");
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_w.written() });
}

pub fn writeExl3FlagshipCheckpoint(
    a: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    c: Config,
    rw: *dory.ref.Weights,
    pre_folded_head: bool,
) !void {
    var prng = std.Random.DefaultPrng.init(if (pre_folded_head) 0xd0e1f01d else 0xd0e1f1a6);
    const rng = prng.random();
    const d = c.hidden;
    const inter = c.intermediate;
    const qd = c.qDim();
    const kvd = c.kvDim();
    const w_k3: tf.exl3_format.Width = .{ .halves = 6 };
    const w_k5: tf.exl3_format.Width = .{ .halves = 10 };

    var dense_shard: std.ArrayList(RawEntry) = .empty;
    var input_shard: std.ArrayList(RawEntry) = .empty;
    var rec_shard: std.ArrayList(RawEntry) = .empty;
    var out_shard: std.ArrayList(RawEntry) = .empty;

    // 1. Row-local EXL3-K3 (halves=6, mcg) backbone.embeddings
    {
        const tr = c.vocab / 16;
        const tc = d / 16;
        const tile_words = w_k3.tileWords();
        const trellis = try a.alloc(i16, tr * tc * tile_words);
        for (trellis) |*t| t.* = rng.int(i16);
        const suh = try randF16Vec(a, rng, c.vocab, 0.8, 1.2, false);
        const svh = try randF16Vec(a, rng, d, 0.1, 0.2, false);
        try dense_shard.append(a, .{ .name = "backbone.embeddings.trellis", .dtype = "I16", .shape = try a.dupe(usize, &.{ tr, tc, tile_words }), .raw = try i16Bytes(a, trellis) });
        try dense_shard.append(a, .{ .name = "backbone.embeddings.suh", .dtype = "F16", .shape = try a.dupe(usize, &.{c.vocab}), .raw = try f16Bytes(a, suh) });
        try dense_shard.append(a, .{ .name = "backbone.embeddings.svh", .dtype = "F16", .shape = try a.dupe(usize, &.{d}), .raw = try f16Bytes(a, svh) });
        try dense_shard.append(a, .{ .name = "backbone.embeddings.mcg", .dtype = "I32", .shape = &.{}, .raw = try mcgScalarBytes(a) });

        const wq_f16 = try a.alloc(f16, c.vocab * d);
        tf.exl3_format.unpack(w_k3, .mcg, trellis, tr, tc, wq_f16);
        const emb_f64 = try a.alloc(f64, c.vocab * d);
        for (emb_f64, wq_f16) |*dst_v, src_v| dst_v.* = @floatCast(src_v);
        tf.exl3_format.rotate(emb_f64, c.vocab, d, 1);
        for (0..c.vocab) |row| {
            const su: f64 = @floatCast(suh[row]);
            for (0..d) |col| {
                const sv: f64 = @floatCast(svh[col]);
                rw.embed[row * d + col] = bfr.bf16(emb_f64[row * d + col] * sv * su);
            }
        }
    }

    // 2. EXL3-K5 (halves=10, mcg) lm_head + optional lm_head.logit_scale (or pre-folded svh)
    {
        const tk = d / 16;
        const tn = c.vocab / 16;
        const tile_words = w_k5.tileWords();
        const trellis = try a.alloc(i16, tk * tn * tile_words);
        for (trellis) |*t| t.* = rng.int(i16);
        const suh = try randF16Vec(a, rng, d, 0.75, 1.25, true);
        const scale_hi: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));
        const svh = try randF16Vec(a, rng, c.vocab, 0.5 * scale_hi, 1.1 * scale_hi, true);

        try dense_shard.append(a, .{ .name = "lm_head.trellis", .dtype = "I16", .shape = try a.dupe(usize, &.{ tk, tn, tile_words }), .raw = try i16Bytes(a, trellis) });
        try dense_shard.append(a, .{ .name = "lm_head.suh", .dtype = "F16", .shape = try a.dupe(usize, &.{d}), .raw = try f16Bytes(a, suh) });
        try dense_shard.append(a, .{ .name = "lm_head.svh", .dtype = "F16", .shape = try a.dupe(usize, &.{c.vocab}), .raw = try f16Bytes(a, svh) });
        try dense_shard.append(a, .{ .name = "lm_head.mcg", .dtype = "I32", .shape = &.{}, .raw = try mcgScalarBytes(a) });

        const w_kn = try a.alloc(f64, d * c.vocab);
        const scratch = try a.alloc(f64, 2 * d * c.vocab);
        tf.exl3_format.dequantize(w_k5, .mcg, trellis, tk, tn, suh, svh, w_kn, scratch);
        for (0..c.vocab) |row| {
            for (0..d) |col| {
                rw.head[row * d + col] = w_kn[col * c.vocab + row];
            }
        }
        if (pre_folded_head) {
            for (rw.logit_scale) |*lv| lv.* = c.std;
        } else {
            try dense_shard.append(a, .{ .name = "lm_head.logit_scale", .dtype = "BF16", .shape = try a.dupe(usize, &.{c.vocab}), .raw = try bf16BytesFromF64(a, rw.logit_scale) });
        }
    }

    // 3. Mixed EXL3-K3/K4 sublayers matching flagship pack slices: input_mlp_k3.
    for (rw.subs, 0..) |*sub, i| {
        const pre = try std.fmt.allocPrint(a, "backbone.layers.{d}.", .{i});
        const in_input = i < c.input;
        const in_rec = i >= c.input and i < c.input + c.recurrent;
        const shard = if (in_input) &input_shard else if (in_rec) &rec_shard else &out_shard;
        switch (sub.*) {
            .mlp => |*pm| {
                try dense_shard.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}mlp_alpha", .{pre}), .dtype = "BF16", .shape = try a.dupe(usize, &.{d}), .raw = try bf16BytesFromF64(a, pm.alpha) });
                try dense_shard.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}mixer.suv_gate", .{pre}), .dtype = "BF16", .shape = try a.dupe(usize, &.{inter}), .raw = try bf16BytesFromF64(a, pm.suv_gate) });
                try dense_shard.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}mixer.suv_up", .{pre}), .dtype = "BF16", .shape = try a.dupe(usize, &.{inter}), .raw = try bf16BytesFromF64(a, pm.suv_up) });
                const gu_suh = try randF16Vec(a, rng, d, 0.75, 1.25, true);
                const gu_h: u16 = if (in_input) 6 else 8;
                const dn_h: u16 = if (in_input or in_rec) 6 else 8;
                try makeExl3LinearWithHalves(a, rng, shard, try std.fmt.allocPrint(a, "{s}mixer.gate_proj", .{pre}), inter, d, gu_h, gu_suh, pm.gate.w);
                try makeExl3LinearWithHalves(a, rng, shard, try std.fmt.allocPrint(a, "{s}mixer.up_proj", .{pre}), inter, d, gu_h, gu_suh, pm.up.w);
                try makeExl3LinearWithHalves(a, rng, shard, try std.fmt.allocPrint(a, "{s}mixer.down_proj", .{pre}), d, inter, dn_h, null, pm.down.w);
            },
            .attn => |*pa| {
                try dense_shard.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}attn_alpha", .{pre}), .dtype = "BF16", .shape = try a.dupe(usize, &.{d}), .raw = try bf16BytesFromF64(a, pa.alpha) });
                try dense_shard.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}mixer.sqk", .{pre}), .dtype = "BF16", .shape = try a.dupe(usize, &.{qd}), .raw = try bf16BytesFromF64(a, pa.sqk) });
                try dense_shard.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}mixer.s_gate", .{pre}), .dtype = "BF16", .shape = try a.dupe(usize, &.{qd}), .raw = try bf16BytesFromF64(a, pa.s_gate) });
                const qkvg_suh = try randF16Vec(a, rng, d, 0.75, 1.25, true);
                const g_h: u16 = if (!in_input and !in_rec) 6 else 8; // mixed K4 qkv + K3 g on output attn
                const o_h: u16 = if (in_rec) 6 else 8; // rec_attn_o_k3
                try makeExl3LinearWithHalves(a, rng, shard, try std.fmt.allocPrint(a, "{s}mixer.q_proj", .{pre}), qd, d, 8, qkvg_suh, pa.q.w);
                try makeExl3LinearWithHalves(a, rng, shard, try std.fmt.allocPrint(a, "{s}mixer.k_proj", .{pre}), kvd, d, 8, qkvg_suh, pa.k.w);
                try makeExl3LinearWithHalves(a, rng, shard, try std.fmt.allocPrint(a, "{s}mixer.v_proj", .{pre}), kvd, d, 8, qkvg_suh, pa.v.w);
                try makeExl3LinearWithHalves(a, rng, shard, try std.fmt.allocPrint(a, "{s}mixer.g_proj", .{pre}), qd, d, g_h, qkvg_suh, pa.g.w);
                try makeExl3LinearWithHalves(a, rng, shard, try std.fmt.allocPrint(a, "{s}mixer.o_proj", .{pre}), d, qd, o_h, null, pa.o.w);
            },
        }
    }

    const shard_names = [_][]const u8{ "dense-00001.safetensors", "exl3-input.safetensors", "exl3-recurrent.safetensors", "exl3-output.safetensors" };
    const shard_lists = [_][]const RawEntry{ dense_shard.items, input_shard.items, rec_shard.items, out_shard.items };
    var idx_w: std.Io.Writer.Allocating = .init(a);
    try idx_w.writer.writeAll("{\"metadata\":{},\"weight_map\":{");
    var first_entry = true;
    for (shard_names, shard_lists) |sname, slist| {
        try writeRawSafetensors(a, io, dir, sname, slist);
        for (slist) |e| {
            try idx_w.writer.print("{s}\"{s}\":\"{s}\"", .{ if (first_entry) "" else ",", e.name, sname });
            first_entry = false;
        }
    }
    try idx_w.writer.writeAll("}}");
    try dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = idx_w.written() });

    const head_fmt = if (pre_folded_head) "exl3_k5_mcg_folded" else "exl3_k5_mcg";
    var cfg_w: std.Io.Writer.Allocating = .init(a);
    try cfg_w.writer.print(
        \\{{"model_type":"dory","vocab_size":{d},"hidden_size":{d},"intermediate_size":{d},"num_hidden_layers":{d},
        \\"num_attention_heads":{d},"num_key_value_heads":{d},"head_dim":{d},"n_input_layers":{d},"n_recurrent_layers":{d},
        \\"n_output_layers":{d},"n_recurrent_loops":{d},"sliding_window":{d},"max_position_embeddings":{d},
        \\"initializer_range":{d},"ngpt_alpha_init":{d},"attention_output_gate_logit_scale_init":null,
        \\"tie_word_embeddings":false,"mlp_bias":false,"attention_bias":false,"hidden_act":"silu",
        \\"quantization_config":{{"quant_method":"exl3","format":"dory-exl3-mixed-v1","linear_k":"mixed","linear_codebook":"mcg",
        \\"embed_format":"exl3_k3_mcg_row_local","lm_head_format":"{s}","shared_group_suh":true,"bits":3.7}},
        \\"rope_parameters":{{"sliding_attention":{{"rope_type":"default","rope_theta":{d},"partial_rotary_factor":1.0}},
        \\"full_attention":{{"rope_type":"default","rope_theta":{d},"partial_rotary_factor":1.0}}}},
        \\"layer_types":[
    , .{
        c.vocab,         c.hidden,     c.intermediate, c.sublayers,
        c.heads,         c.kv_heads,   c.head_dim,     c.input,
        c.recurrent,     c.output,     c.loops,        c.window,
        c.positions,     c.std,        c.alpha_init,   head_fmt,
        c.theta_sliding, c.theta_full,
    });
    for (c.kinds[0..c.sublayers], 0..) |k, i| {
        const nm = switch (k) {
            .sliding => "sliding_attention",
            .full => "full_attention",
            .mlp => "mlp",
        };
        try cfg_w.writer.print("{s}\"{s}\"", .{ if (i == 0) "" else ",", nm });
    }
    try cfg_w.writer.writeAll("]}");
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_w.written() });
}

pub fn writeExl3MixedAndK5HeadCheckpoint(
    a: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    c: Config,
    rw: *dory.ref.Weights,
) !void {
    var prng = std.Random.DefaultPrng.init(0xd0e1e355);
    const rng = prng.random();
    const d = c.hidden;
    const inter = c.intermediate;
    const qd = c.qDim();
    const kvd = c.kvDim();

    var shard: std.ArrayList(RawEntry) = .empty;
    // BF16 embeddings + EXL3-K5 (mcg) lm_head + BF16 logit_scale
    try shard.append(a, .{
        .name = "backbone.embeddings.weight",
        .dtype = "BF16",
        .shape = try a.dupe(usize, &.{ c.vocab, d }),
        .raw = try bf16BytesFromF64(a, rw.embed),
    });
    for (rw.embed) |*v| v.* = bfr.bf16(v.*);
    try makeExl3LinearWith(a, rng, &shard, "lm_head", c.vocab, d, 10, .mcg, null, rw.head);
    try shard.append(a, .{
        .name = "lm_head.logit_scale",
        .dtype = "BF16",
        .shape = try a.dupe(usize, &.{c.vocab}),
        .raw = try bf16BytesFromF64(a, rw.logit_scale),
    });

    // Sublayers covering K3 mcg, K5 mcg, mixed-bit K3/K4/K5 + inst3/mcg/mul1 in the same sublayer.
    for (rw.subs, 0..) |*sub, i| {
        const pre = try std.fmt.allocPrint(a, "backbone.layers.{d}.", .{i});
        switch (sub.*) {
            .mlp => |*pm| {
                try shard.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}mlp_alpha", .{pre}), .dtype = "BF16", .shape = try a.dupe(usize, &.{d}), .raw = try bf16BytesFromF64(a, pm.alpha) });
                try shard.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}mixer.suv_gate", .{pre}), .dtype = "BF16", .shape = try a.dupe(usize, &.{inter}), .raw = try bf16BytesFromF64(a, pm.suv_gate) });
                try shard.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}mixer.suv_up", .{pre}), .dtype = "BF16", .shape = try a.dupe(usize, &.{inter}), .raw = try bf16BytesFromF64(a, pm.suv_up) });
                const gu_suh = try randF16Vec(a, rng, d, 0.75, 1.25, true);
                if (i == 1) {
                    // Uniform EXL3-K5 (mcg)
                    try makeExl3LinearWith(a, rng, &shard, try std.fmt.allocPrint(a, "{s}mixer.gate_proj", .{pre}), inter, d, 10, .mcg, gu_suh, pm.gate.w);
                    try makeExl3LinearWith(a, rng, &shard, try std.fmt.allocPrint(a, "{s}mixer.up_proj", .{pre}), inter, d, 10, .mcg, gu_suh, pm.up.w);
                    try makeExl3LinearWith(a, rng, &shard, try std.fmt.allocPrint(a, "{s}mixer.down_proj", .{pre}), d, inter, 10, .mcg, null, pm.down.w);
                } else if (i == 3) {
                    // Mixed-bit + inst3 / mul1 codebooks
                    try makeExl3LinearWith(a, rng, &shard, try std.fmt.allocPrint(a, "{s}mixer.gate_proj", .{pre}), inter, d, 10, .inst3, gu_suh, pm.gate.w);
                    try makeExl3LinearWith(a, rng, &shard, try std.fmt.allocPrint(a, "{s}mixer.up_proj", .{pre}), inter, d, 6, .mul1, gu_suh, pm.up.w);
                    try makeExl3LinearWith(a, rng, &shard, try std.fmt.allocPrint(a, "{s}mixer.down_proj", .{pre}), d, inter, 8, .inst3, null, pm.down.w);
                } else {
                    // Uniform EXL3-K3 (mcg)
                    try makeExl3LinearWith(a, rng, &shard, try std.fmt.allocPrint(a, "{s}mixer.gate_proj", .{pre}), inter, d, 6, .mcg, gu_suh, pm.gate.w);
                    try makeExl3LinearWith(a, rng, &shard, try std.fmt.allocPrint(a, "{s}mixer.up_proj", .{pre}), inter, d, 6, .mcg, gu_suh, pm.up.w);
                    try makeExl3LinearWith(a, rng, &shard, try std.fmt.allocPrint(a, "{s}mixer.down_proj", .{pre}), d, inter, 6, .mcg, null, pm.down.w);
                }
            },
            .attn => |*pa| {
                try shard.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}attn_alpha", .{pre}), .dtype = "BF16", .shape = try a.dupe(usize, &.{d}), .raw = try bf16BytesFromF64(a, pa.alpha) });
                try shard.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}mixer.sqk", .{pre}), .dtype = "BF16", .shape = try a.dupe(usize, &.{qd}), .raw = try bf16BytesFromF64(a, pa.sqk) });
                try shard.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}mixer.s_gate", .{pre}), .dtype = "BF16", .shape = try a.dupe(usize, &.{qd}), .raw = try bf16BytesFromF64(a, pa.s_gate) });
                const qkvg_suh = try randF16Vec(a, rng, d, 0.75, 1.25, true);
                if (i == 0) {
                    // Uniform EXL3-K3 (mcg)
                    try makeExl3LinearWith(a, rng, &shard, try std.fmt.allocPrint(a, "{s}mixer.q_proj", .{pre}), qd, d, 6, .mcg, qkvg_suh, pa.q.w);
                    try makeExl3LinearWith(a, rng, &shard, try std.fmt.allocPrint(a, "{s}mixer.k_proj", .{pre}), kvd, d, 6, .mcg, qkvg_suh, pa.k.w);
                    try makeExl3LinearWith(a, rng, &shard, try std.fmt.allocPrint(a, "{s}mixer.v_proj", .{pre}), kvd, d, 6, .mcg, qkvg_suh, pa.v.w);
                    try makeExl3LinearWith(a, rng, &shard, try std.fmt.allocPrint(a, "{s}mixer.g_proj", .{pre}), qd, d, 6, .mcg, qkvg_suh, pa.g.w);
                    try makeExl3LinearWith(a, rng, &shard, try std.fmt.allocPrint(a, "{s}mixer.o_proj", .{pre}), d, qd, 6, .mcg, null, pa.o.w);
                } else if (i == 2) {
                    // Mixed-bit K3/K4/K5 + inst3/mcg/mul1 in one fused qkvg launch
                    try makeExl3LinearWith(a, rng, &shard, try std.fmt.allocPrint(a, "{s}mixer.q_proj", .{pre}), qd, d, 6, .mcg, qkvg_suh, pa.q.w);
                    try makeExl3LinearWith(a, rng, &shard, try std.fmt.allocPrint(a, "{s}mixer.k_proj", .{pre}), kvd, d, 8, .mul1, qkvg_suh, pa.k.w);
                    try makeExl3LinearWith(a, rng, &shard, try std.fmt.allocPrint(a, "{s}mixer.v_proj", .{pre}), kvd, d, 10, .inst3, qkvg_suh, pa.v.w);
                    try makeExl3LinearWith(a, rng, &shard, try std.fmt.allocPrint(a, "{s}mixer.g_proj", .{pre}), qd, d, 10, .mcg, qkvg_suh, pa.g.w);
                    try makeExl3LinearWith(a, rng, &shard, try std.fmt.allocPrint(a, "{s}mixer.o_proj", .{pre}), d, qd, 8, .mul1, null, pa.o.w);
                } else {
                    // Uniform EXL3-K5 (mcg)
                    try makeExl3LinearWith(a, rng, &shard, try std.fmt.allocPrint(a, "{s}mixer.q_proj", .{pre}), qd, d, 10, .mcg, qkvg_suh, pa.q.w);
                    try makeExl3LinearWith(a, rng, &shard, try std.fmt.allocPrint(a, "{s}mixer.k_proj", .{pre}), kvd, d, 10, .mcg, qkvg_suh, pa.k.w);
                    try makeExl3LinearWith(a, rng, &shard, try std.fmt.allocPrint(a, "{s}mixer.v_proj", .{pre}), kvd, d, 10, .mcg, qkvg_suh, pa.v.w);
                    try makeExl3LinearWith(a, rng, &shard, try std.fmt.allocPrint(a, "{s}mixer.g_proj", .{pre}), qd, d, 10, .mcg, qkvg_suh, pa.g.w);
                    try makeExl3LinearWith(a, rng, &shard, try std.fmt.allocPrint(a, "{s}mixer.o_proj", .{pre}), d, qd, 10, .mcg, null, pa.o.w);
                }
            },
        }
    }

    try writeRawSafetensors(a, io, dir, "model.safetensors", shard.items);
    var cfg_w: std.Io.Writer.Allocating = .init(a);
    try cfg_w.writer.print(
        \\{{"model_type":"dory","vocab_size":{d},"hidden_size":{d},"intermediate_size":{d},"num_hidden_layers":{d},
        \\"num_attention_heads":{d},"num_key_value_heads":{d},"head_dim":{d},"n_input_layers":{d},"n_recurrent_layers":{d},
        \\"n_output_layers":{d},"n_recurrent_loops":{d},"sliding_window":{d},"max_position_embeddings":{d},
        \\"initializer_range":{d},"ngpt_alpha_init":{d},"attention_output_gate_logit_scale_init":null,
        \\"tie_word_embeddings":false,"mlp_bias":false,"attention_bias":false,"hidden_act":"silu",
        \\"quantization_config":{{"quant_method":"exl3","format":"dory-exl3-fp8-v2","linear_k":5,"linear_codebook":"mcg",
        \\"embed_format":"bf16","lm_head_format":"exl3_k5_mcg","shared_group_suh":true,"bits":5.0}},
        \\"rope_parameters":{{"sliding_attention":{{"rope_type":"default","rope_theta":{d},"partial_rotary_factor":1.0}},
        \\"full_attention":{{"rope_type":"default","rope_theta":{d},"partial_rotary_factor":1.0}}}},
        \\"layer_types":[
    , .{
        c.vocab,      c.hidden,   c.intermediate, c.sublayers,
        c.heads,      c.kv_heads, c.head_dim,     c.input,
        c.recurrent,  c.output,   c.loops,        c.window,
        c.positions,  c.std,      c.alpha_init,   c.theta_sliding,
        c.theta_full,
    });
    for (c.kinds[0..c.sublayers], 0..) |k, i| {
        const nm = switch (k) {
            .sliding => "sliding_attention",
            .full => "full_attention",
            .mlp => "mlp",
        };
        try cfg_w.writer.print("{s}\"{s}\"", .{ if (i == 0) "" else ",", nm });
    }
    try cfg_w.writer.writeAll("]}");
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_w.written() });
}
