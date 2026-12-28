//! Synthetic Qwen4-MoE FITQ 2.0 end-to-end checkpoint generator and chunk-vs-step parity selftest.
const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;
const M = @import("metal");
const tf = @import("tensorfold");
const F = @import("qwen4").family;
const codes = tf.fitq.v2.codes;

const StPart = struct { name: []const u8, dtype: []const u8, shape: []const usize, bytes: []const u8 };
const LogicalPart = struct { key: []const u8, st_name: []const u8, bytes: []const u8 };
const ManifestRec = struct {
    name: []const u8,
    kind: enum { exact, signs, @"packed", plain8 },
    layer: i64,
    role: []const u8,
    shape: []const usize,
    dtype: []const u8 = "",
    code: ?codes.Code = null,
    rot_in: usize = 1,
    rot_out: usize = 1,
    sign_in: ?[]const u8 = null,
    parts: []const LogicalPart,
    sha256_hex: [64]u8 = undefined,
};

fn nextRand(st: *u64) u32 {
    var x = st.*;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    st.* = x;
    return @truncate(x);
}

fn randBf16(a: std.mem.Allocator, count: usize, seed: u64, scale: f32) ![]u8 {
    const out = try a.alloc(u8, count * 2);
    var st = seed +% 0x9E3779B97F4A7C15;
    for (0..count) |i| {
        const u: f32 = @as(f32, @floatFromInt(nextRand(&st) & 0xFFFFFF)) / @as(f32, 1 << 24) - 0.5;
        std.mem.writeInt(u16, out[2 * i ..][0..2], tf.quant.convert.bf16(u * scale), .little);
    }
    return out;
}

fn randBytes(a: std.mem.Allocator, len: usize, seed: u64) ![]u8 {
    const out = try a.alloc(u8, len);
    var st = seed +% 0x517CC1B727220A95;
    var i: usize = 0;
    while (i + 4 <= len) : (i += 4) std.mem.writeInt(u32, out[i..][0..4], nextRand(&st), .little);
    while (i < len) : (i += 1) out[i] = @truncate(nextRand(&st));
    return out;
}

fn randScalesF32(a: std.mem.Allocator, n: usize, seed: u64, lo: f32, hi: f32) ![]u8 {
    const out = try a.alloc(u8, n * 4);
    var st = seed +% 0xD1B54A32D192ED03;
    for (0..n) |i| {
        const u: f32 = @as(f32, @floatFromInt(nextRand(&st) & 0xFFFFFF)) / @as(f32, 1 << 24);
        const v: f32 = lo + u * (hi - lo);
        std.mem.writeInt(u32, out[4 * i ..][0..4], @bitCast(v), .little);
    }
    return out;
}

const Builder = struct {
    a: std.mem.Allocator,
    st_parts: std.ArrayList(StPart) = .empty,
    recs: std.ArrayList(ManifestRec) = .empty,

    fn addExact(b: *Builder, name: []const u8, layer: i64, shape: []const usize, bytes: []const u8) !void {
        const sh = try b.a.dupe(usize, shape);
        try b.st_parts.append(b.a, .{ .name = name, .dtype = "BF16", .shape = sh, .bytes = bytes });
        const parts = try b.a.dupe(LogicalPart, &.{.{ .key = "data", .st_name = name, .bytes = bytes }});
        try b.recs.append(b.a, .{ .name = name, .kind = .exact, .layer = layer, .role = "native", .shape = sh, .dtype = "BF16", .parts = parts });
    }

    fn addSigns(b: *Builder, name: []const u8, layer: i64, n: usize, block: usize, seed: u64) !void {
        const sw = (n + 31) / 32;
        const bits = try randBytes(b.a, sw * 4, seed);
        const st_name = try std.fmt.allocPrint(b.a, "{s}.bits", .{name});
        try b.st_parts.append(b.a, .{ .name = st_name, .dtype = "U32", .shape = try b.a.dupe(usize, &.{sw}), .bytes = bits });
        const parts = try b.a.dupe(LogicalPart, &.{.{ .key = "bits", .st_name = st_name, .bytes = bits }});
        try b.recs.append(b.a, .{ .name = name, .kind = .signs, .layer = layer, .role = "signs", .shape = try b.a.dupe(usize, &.{n}), .rot_in = block, .parts = parts });
    }

    fn addCoded(b: *Builder, name: []const u8, layer: i64, role: []const u8, n: usize, k: usize, code_id: u32, rot_in: usize, rot_out: usize, sign_in: ?[]const u8, seed: u64) !void {
        const sh = try b.a.dupe(usize, &.{ n, k });
        var lparts: std.ArrayList(LogicalPart) = .empty;
        if (rot_out > 1) {
            const sw = (n + 31) / 32;
            const os = try randBytes(b.a, sw * 4, seed + 1);
            const st_os = try std.fmt.allocPrint(b.a, "{s}.out_signs", .{name});
            try b.st_parts.append(b.a, .{ .name = st_os, .dtype = "U32", .shape = try b.a.dupe(usize, &.{sw}), .bytes = os });
            try lparts.append(b.a, .{ .key = "out_signs", .st_name = st_os, .bytes = os });
        }
        const s_scale: f32 = if (code_id == 15) 0.0004 else 0.015;
        const sr = try randScalesF32(b.a, n, seed + 2, s_scale * 0.5, s_scale);
        const st_sr = try std.fmt.allocPrint(b.a, "{s}.s_row", .{name});
        try b.st_parts.append(b.a, .{ .name = st_sr, .dtype = "F32", .shape = try b.a.dupe(usize, &.{n}), .bytes = sr });
        try lparts.append(b.a, .{ .key = "s_row", .st_name = st_sr, .bytes = sr });

        if (code_id == 15) {
            const u8p = try randBytes(b.a, n * k, seed + 3);
            const st_u8 = try std.fmt.allocPrint(b.a, "{s}.u8", .{name});
            try b.st_parts.append(b.a, .{ .name = st_u8, .dtype = "U8", .shape = sh, .bytes = u8p });
            try lparts.append(b.a, .{ .key = "u8", .st_name = st_u8, .bytes = u8p });
            try b.recs.append(b.a, .{ .name = name, .kind = .plain8, .layer = layer, .role = role, .shape = sh, .rot_in = rot_in, .rot_out = rot_out, .sign_in = sign_in, .parts = try lparts.toOwnedSlice(b.a) });
        } else {
            const cc: codes.Code = @fromBackingInt(@intCast(code_id));
            const w = cc.spec().W;
            const stream_b = try randBytes(b.a, (k / 16) * (n / 16) * w * 4, seed + 3);
            const st_s = try std.fmt.allocPrint(b.a, "{s}.streams", .{name});
            try b.st_parts.append(b.a, .{ .name = st_s, .dtype = "U32", .shape = try b.a.dupe(usize, &.{ k / 16, n / 16, w }), .bytes = stream_b });
            try lparts.append(b.a, .{ .key = "streams", .st_name = st_s, .bytes = stream_b });
            try b.recs.append(b.a, .{ .name = name, .kind = .@"packed", .layer = layer, .role = role, .shape = sh, .code = cc, .rot_in = rot_in, .rot_out = rot_out, .sign_in = sign_in, .parts = try lparts.toOwnedSlice(b.a) });
        }
    }

    fn writeAll(b: *Builder, io: std.Io, dir: []const u8) !void {
        const a = b.a;
        std.mem.sort(ManifestRec, b.recs.items, {}, struct {
            fn less(_: void, x: ManifestRec, y: ManifestRec) bool {
                return std.mem.order(u8, x.name, y.name) == .lt;
            }
        }.less);
        for (b.recs.items) |*r| {
            var h = Sha256.init(.{});
            for (r.parts) |pt| h.update(pt.bytes);
            _ = std.fmt.bufPrint(&r.sha256_hex, "{x}", .{h.finalResult()}) catch unreachable;
        }
        var hdr: std.ArrayList(u8) = .empty;
        try hdr.append(a, '{');
        var off: usize = 0;
        for (b.st_parts.items, 0..) |pt, i| {
            const aligned = std.mem.alignForward(usize, off, 256);
            off = aligned;
            if (i != 0) try hdr.append(a, ',');
            try hdr.print(a, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ pt.name, pt.dtype });
            for (pt.shape, 0..) |d, j| {
                if (j != 0) try hdr.append(a, ',');
                try hdr.print(a, "{d}", .{d});
            }
            try hdr.print(a, "],\"data_offsets\":[{d},{d}]}}", .{ off, off + pt.bytes.len });
            off += pt.bytes.len;
        }
        try hdr.append(a, '}');
        const doff = std.mem.alignForward(usize, 8 + hdr.items.len, 256);
        const shard = try a.alloc(u8, doff + off);
        @memset(shard, 0);
        std.mem.writeInt(u64, shard[0..8], doff - 8, .little);
        @memcpy(shard[8..][0..hdr.items.len], hdr.items);
        @memset(shard[8 + hdr.items.len .. doff], ' ');
        var pos: usize = 0;
        for (b.st_parts.items) |pt| {
            pos = std.mem.alignForward(usize, pos, 256);
            @memcpy(shard[doff + pos ..][0..pt.bytes.len], pt.bytes);
            pos += pt.bytes.len;
        }
        var sh_dig: [32]u8 = undefined;
        Sha256.hash(shard, &sh_dig, .{});
        var sh_hex: [64]u8 = undefined;
        _ = std.fmt.bufPrint(&sh_hex, "{x}", .{sh_dig}) catch unreachable;

        var tsha: std.ArrayList(u8) = .empty;
        try tsha.append(a, '{');
        for (b.recs.items, 0..) |r, i| {
            if (i != 0) try tsha.append(a, ',');
            try tsha.print(a, "\"{s}\":\"{s}\"", .{ r.name, r.sha256_hex });
        }
        try tsha.append(a, '}');

        var tens: std.ArrayList(u8) = .empty;
        var logical_tens: std.ArrayList(u8) = .empty;
        try tens.append(a, '{');
        try logical_tens.append(a, '{');
        for (b.recs.items, 0..) |r, i| {
            if (i != 0) {
                try tens.append(a, ',');
                try logical_tens.append(a, ',');
            }
            try tens.print(a, "\"{s}\":{{", .{r.name});
            try logical_tens.print(a, "\"{s}\":{{", .{r.name});
            try writeRecJson(a, &tens, r, false);
            try writeRecJson(a, &logical_tens, r, true);
            try tens.append(a, '}');
            try logical_tens.append(a, '}');
        }
        try tens.append(a, '}');
        try logical_tens.append(a, '}');

        const logical_str = try std.fmt.allocPrint(a, "{{\"tensor_sha256\":{s},\"tensors\":{s}}}", .{ tsha.items, logical_tens.items });
        var wdig: [32]u8 = undefined;
        Sha256.hash(logical_str, &wdig, .{});
        var w_hex: [64]u8 = undefined;
        _ = std.fmt.bufPrint(&w_hex, "{x}", .{wdig}) catch unreachable;

        const z64 = "0000000000000000000000000000000000000000000000000000000000000000";
        const manifest = try std.fmt.allocPrint(
            a,
            "{{\"format\":\"FITQ\",\"meta\":{{\"names\":{{\"embedding\":\"e\",\"experts\":\"x\",\"head\":\"h\",\"layers\":\"l\"}},\"partial\":null,\"shards\":[{{\"bytes\":{d},\"data_offset\":{d},\"file\":\"model.safetensors\",\"group\":\"core\",\"sha256\":\"{s}\"}}],\"signature\":\"{s}\",\"snapshot\":\"2.0-dev\",\"tensor_sha256\":{s},\"weights_sha256\":\"{s}\"}},\"tensors\":{s},\"tile_order\":\"input_major\",\"version\":2}}",
            .{ shard.len, doff, sh_hex, z64, tsha.items, w_hex, tens.items },
        );
        var sig_dig: [32]u8 = undefined;
        Sha256.hash(manifest, &sig_dig, .{});
        var sig_hex: [64]u8 = undefined;
        _ = std.fmt.bufPrint(&sig_hex, "{x}", .{sig_dig}) catch unreachable;
        const sig_at = std.mem.indexOf(u8, manifest, "\"signature\":\"" ++ z64 ++ "\"").? + "\"signature\":\"".len;
        @memcpy(manifest[sig_at..][0..64], &sig_hex);

        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ dir, "model.safetensors" }), .data = shard });
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ dir, tf.fitq.v2.manifest_filename }), .data = manifest });
    }
};

fn writeShape(a: std.mem.Allocator, out: *std.ArrayList(u8), shape: []const usize) !void {
    try out.append(a, '[');
    for (shape, 0..) |d, i| {
        if (i != 0) try out.append(a, ',');
        try out.print(a, "{d}", .{d});
    }
    try out.append(a, ']');
}

fn writeParts(a: std.mem.Allocator, out: *std.ArrayList(u8), parts: []const LogicalPart) !void {
    try out.appendSlice(a, ",\"parts\":{");
    for (parts, 0..) |pt, i| {
        if (i != 0) try out.append(a, ',');
        try out.print(a, "\"{s}\":\"{s}\"", .{ pt.key, pt.st_name });
    }
    try out.append(a, '}');
}

fn writeOptStr(a: std.mem.Allocator, out: *std.ArrayList(u8), val: ?[]const u8) !void {
    if (val) |s| try out.print(a, "\"{s}\"", .{s}) else try out.appendSlice(a, "null");
}

fn writeRecJson(a: std.mem.Allocator, out: *std.ArrayList(u8), r: ManifestRec, logical: bool) !void {
    switch (r.kind) {
        .exact => {
            try out.print(a, "\"dtype\":\"{s}\",\"kind\":\"exact\",\"layer\":{d}", .{ r.dtype, r.layer });
            if (!logical) try writeParts(a, out, r.parts);
            try out.print(a, ",\"role\":\"{s}\",\"shape\":", .{r.role});
            try writeShape(a, out, r.shape);
            if (!logical) try out.appendSlice(a, ",\"shard\":0");
        },
        .signs => {
            try out.print(a, "\"block\":{d},\"kind\":\"signs\",\"layer\":{d},\"n\":{d}", .{ r.rot_in, r.layer, r.shape[0] });
            if (!logical) try writeParts(a, out, r.parts);
            try out.print(a, ",\"role\":\"{s}\",\"shape\":", .{r.role});
            try writeShape(a, out, r.shape);
            if (!logical) try out.appendSlice(a, ",\"shard\":0");
        },
        .plain8 => {
            try out.print(a, "\"effort\":\"default\",\"kind\":\"plain8\",\"layer\":{d}", .{r.layer});
            if (!logical) try writeParts(a, out, r.parts);
            try out.print(a, ",\"role\":\"{s}\",\"rot_in\":{d},\"rot_out\":{d},\"shape\":", .{ r.role, r.rot_in, r.rot_out });
            try writeShape(a, out, r.shape);
            if (!logical) try out.appendSlice(a, ",\"shard\":0");
            try out.appendSlice(a, ",\"sign_in\":");
            try writeOptStr(a, out, r.sign_in);
        },
        .@"packed" => {
            const cc = r.code.?;
            try out.print(a, "\"code\":\"{s}\",\"effort\":\"default\",\"kind\":\"packed\",\"layer\":{d}", .{ cc.name(), r.layer });
            if (!logical) try writeParts(a, out, r.parts);
            try out.print(a, ",\"role\":\"{s}\",\"rot_in\":{d},\"rot_out\":{d},\"shape\":", .{ r.role, r.rot_in, r.rot_out });
            try writeShape(a, out, r.shape);
            if (!logical) try out.appendSlice(a, ",\"shard\":0");
            try out.appendSlice(a, ",\"sign_in\":");
            try writeOptStr(a, out, r.sign_in);
            try out.appendSlice(a, ",\"tile_order\":\"input_major\",\"unit\":");
            if (logical)
                try out.print(a, "\"{x:0>8}\"", .{cc.spec().unit_bits})
            else
                try out.print(a, "{d}", .{cc.spec().unit64()});
        },
    }
}

fn buildFitq2Qwen4Moe(a: std.mem.Allocator, io: std.Io, dir: []const u8) !void {
    const cfg_json =
        \\{"model_type":"qwen4_moe","tie_word_embeddings":false,"language_model_only":true,
        \\"quantization_config":{"manifest":"fitq_manifest.json","quant_method":"fitq","tile_order":"input_major","version":2},
        \\"text_config":{
        \\  "model_type":"qwen4_moe_text","hidden_size":256,"vocab_size":128,"num_hidden_layers":2,
        \\  "max_position_embeddings":64,"rms_norm_eps":1e-6,"hidden_act":"silu","attention_bias":false,
        \\  "num_attention_heads":2,"num_key_value_heads":1,"head_dim":256,
        \\  "rope_parameters":{"rope_type":"default","partial_rotary_factor":0.25,"rope_theta":10000000,"mrope_interleaved":true,"mrope_section":[11,11,10]},
        \\  "partial_rotary_factor":0.25,"linear_num_key_heads":2,"linear_num_value_heads":2,
        \\  "linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,
        \\  "mamba_ssm_dtype":"float32","hc_count":2,"hc_lowrank":64,"indexer_n_heads":1,"indexer_kv_heads":1,
        \\  "indexer_head_dim":128,"indexer_budget":16,"indexer_compress_ratio":4,"output_gate_type":"sigmoid",
        \\  "layer_types":["linear_attention","full_attention"],"num_experts":256,"num_experts_per_tok":8,
        \\  "moe_intermediate_size":512,"shared_expert_intermediate_size":512,"norm_topk_prob":true,"router_aux_loss_coef":0.001,
        \\  "output_router_logits":false,"eos_token_id":0,"tie_word_embeddings":false
        \\}}
    ;
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ dir, "config.json" }), .data = cfg_json });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ dir, "tokenizer.json" }), .data = "{}" });

    var b: Builder = .{ .a = a };
    const pre = "model.language_model.";
    const h: usize = 256;
    const w: usize = 512;
    const ne: usize = 256;
    const inter: usize = 512;

    try b.addExact(pre ++ "embed_tokens.weight", -1, &.{ 128, h }, try randBf16(a, 128 * h, 1, 0.2));
    try b.addSigns("lm_head.sign_in", -1, h, 128, 2);
    try b.addCoded("lm_head.weight", -1, "head", 128, h, 14, 128, 128, "lm_head.sign_in", 3);
    try b.addExact(pre ++ "hyper_connection_mixer.hc_norm.weight", -1, &.{w}, try randBf16(a, w, 4, 0.05));
    try b.addExact(pre ++ "hyper_connection_mixer.input_mix_weight_down.weight", -1, &.{ 64, w }, try randBf16(a, 64 * w, 5, 0.05));
    try b.addExact(pre ++ "hyper_connection_mixer.input_mix_weight_up.weight", -1, &.{ w, 64 }, try randBf16(a, w * 64, 6, 0.05));

    for (0..2) |li| {
        const ls = try std.fmt.allocPrint(a, "{s}layers.{d}", .{ pre, li });
        const seed: u64 = 100 + li * 10000;
        const l_i: i64 = @intCast(li);
        for ([_][]const u8{ "attn_hyper_connection", "mlp_hyper_connection" }, 0..) |hc, hi| {
            const hp = try std.fmt.allocPrint(a, "{s}.{s}", .{ ls, hc });
            try b.addExact(try std.fmt.allocPrint(a, "{s}.hc_norm.weight", .{hp}), l_i, &.{w}, try randBf16(a, w, seed + hi * 10, 0.05));
            try b.addExact(try std.fmt.allocPrint(a, "{s}.input_mix_weight_down.weight", .{hp}), l_i, &.{ 64, w }, try randBf16(a, 64 * w, seed + hi * 10 + 1, 0.05));
            try b.addExact(try std.fmt.allocPrint(a, "{s}.input_mix_weight_up.weight", .{hp}), l_i, &.{ w, 64 }, try randBf16(a, w * 64, seed + hi * 10 + 2, 0.05));
            try b.addExact(try std.fmt.allocPrint(a, "{s}.block_inject_weight.weight", .{hp}), l_i, &.{ 2, w }, try randBf16(a, 2 * w, seed + hi * 10 + 3, 0.05));
        }
        const attn_si = try std.fmt.allocPrint(a, "{s}.attn.sign_in", .{ls});
        try b.addSigns(attn_si, l_i, h, 128, seed + 25);
        if (li == 0) {
            try b.addCoded(try std.fmt.allocPrint(a, "{s}.linear_attn.in_proj_qkv.weight", .{ls}), l_i, "core", 768, h, 10, 128, 128, attn_si, seed + 30);
            try b.addCoded(try std.fmt.allocPrint(a, "{s}.linear_attn.in_proj_z.weight", .{ls}), l_i, "core", 256, h, 12, 128, 128, attn_si, seed + 31);
            try b.addExact(try std.fmt.allocPrint(a, "{s}.linear_attn.in_proj_b.weight", .{ls}), l_i, &.{ 2, h }, try randBf16(a, 2 * h, seed + 32, 0.05));
            try b.addExact(try std.fmt.allocPrint(a, "{s}.linear_attn.in_proj_a.weight", .{ls}), l_i, &.{ 2, h }, try randBf16(a, 2 * h, seed + 33, 0.05));
            try b.addCoded(try std.fmt.allocPrint(a, "{s}.linear_attn.out_proj.weight", .{ls}), l_i, "core", h, 256, 15, 1, 1, null, seed + 34);
            try b.addExact(try std.fmt.allocPrint(a, "{s}.linear_attn.conv1d.weight", .{ls}), l_i, &.{ 768, 1, 4 }, try randBf16(a, 768 * 4, seed + 35, 0.05));
            try b.addExact(try std.fmt.allocPrint(a, "{s}.linear_attn.A_log", .{ls}), l_i, &.{2}, try randBf16(a, 2, seed + 36, 0.1));
            try b.addExact(try std.fmt.allocPrint(a, "{s}.linear_attn.dt_bias", .{ls}), l_i, &.{2}, try randBf16(a, 2, seed + 37, 0.1));
            try b.addExact(try std.fmt.allocPrint(a, "{s}.linear_attn.norm.weight", .{ls}), l_i, &.{128}, try randBf16(a, 128, seed + 38, 0.1));
        } else {
            try b.addCoded(try std.fmt.allocPrint(a, "{s}.self_attn.q_proj.weight", .{ls}), l_i, "core", 1024, h, 10, 128, 128, attn_si, seed + 40);
            try b.addCoded(try std.fmt.allocPrint(a, "{s}.self_attn.k_proj.weight", .{ls}), l_i, "core", 256, h, 12, 128, 128, attn_si, seed + 41);
            try b.addCoded(try std.fmt.allocPrint(a, "{s}.self_attn.v_proj.weight", .{ls}), l_i, "core", 256, h, 14, 128, 128, attn_si, seed + 42);
            const o_si = try std.fmt.allocPrint(a, "{s}.self_attn.o.sign_in", .{ls});
            try b.addSigns(o_si, l_i, 512, 128, seed + 43);
            try b.addCoded(try std.fmt.allocPrint(a, "{s}.self_attn.o_proj.weight", .{ls}), l_i, "core", h, 512, 11, 128, 128, o_si, seed + 44);
            try b.addExact(try std.fmt.allocPrint(a, "{s}.self_attn.indexer.index_qk_proj.weight", .{ls}), l_i, &.{ 256, h }, try randBf16(a, 256 * h, seed + 45, 0.05));
            try b.addExact(try std.fmt.allocPrint(a, "{s}.self_attn.q_norm.weight", .{ls}), l_i, &.{256}, try randBf16(a, 256, seed + 46, 0.05));
            try b.addExact(try std.fmt.allocPrint(a, "{s}.self_attn.k_norm.weight", .{ls}), l_i, &.{256}, try randBf16(a, 256, seed + 47, 0.05));
            try b.addExact(try std.fmt.allocPrint(a, "{s}.self_attn.indexer.q_layernorm.weight", .{ls}), l_i, &.{128}, try randBf16(a, 128, seed + 48, 0.05));
            try b.addExact(try std.fmt.allocPrint(a, "{s}.self_attn.indexer.k_layernorm.weight", .{ls}), l_i, &.{128}, try randBf16(a, 128, seed + 49, 0.05));
        }
        try b.addExact(try std.fmt.allocPrint(a, "{s}.mlp.gate.weight", .{ls}), l_i, &.{ ne, h }, try randBf16(a, ne * h, seed + 50, 0.05));
        try b.addExact(try std.fmt.allocPrint(a, "{s}.mlp.shared_expert_gate.weight", .{ls}), l_i, &.{ 1, h }, try randBf16(a, h, seed + 51, 0.05));
        const sh_si = try std.fmt.allocPrint(a, "{s}.mlp.shared.sign_in", .{ls});
        try b.addSigns(sh_si, l_i, h, 128, seed + 52);
        const dn_si = try std.fmt.allocPrint(a, "{s}.mlp.down.sign_in", .{ls});
        try b.addSigns(dn_si, l_i, inter, 128, seed + 53);
        try b.addCoded(try std.fmt.allocPrint(a, "{s}.mlp.shared_expert.gate_proj.weight", .{ls}), l_i, "core", inter, h, 10, 128, 128, sh_si, seed + 54);
        try b.addCoded(try std.fmt.allocPrint(a, "{s}.mlp.shared_expert.up_proj.weight", .{ls}), l_i, "core", inter, h, 12, 128, 128, sh_si, seed + 55);
        try b.addCoded(try std.fmt.allocPrint(a, "{s}.mlp.shared_expert.down_proj.weight", .{ls}), l_i, "core", h, inter, 15, 128, 128, dn_si, seed + 56);

        // Layer 0 shares one sign_in for gate/up (fused); layer 1 varies sign_in (unfused fallback).
        const gu_si0 = try std.fmt.allocPrint(a, "{s}.mlp.experts.gu0.sign_in", .{ls});
        try b.addSigns(gu_si0, l_i, h, 128, seed + 60);
        const gu_si1 = if (li == 1) blk: {
            const nm = try std.fmt.allocPrint(a, "{s}.mlp.experts.gu1.sign_in", .{ls});
            try b.addSigns(nm, l_i, h, 128, seed + 61);
            break :blk nm;
        } else gu_si0;
        for (0..ne) |ei| {
            const cid: u32 = @intCast(ei % 16);
            const g_si = if (li == 1 and (ei & 1) == 1) gu_si1 else gu_si0;
            try b.addCoded(try std.fmt.allocPrint(a, "{s}.mlp.experts.{d}.gate_proj.weight", .{ ls, ei }), l_i, "expert", inter, h, cid, 128, 128, g_si, seed + 100 + ei * 3);
            try b.addCoded(try std.fmt.allocPrint(a, "{s}.mlp.experts.{d}.up_proj.weight", .{ ls, ei }), l_i, "expert", inter, h, @intCast((ei + 5) % 16), 128, 128, g_si, seed + 101 + ei * 3);
            try b.addCoded(try std.fmt.allocPrint(a, "{s}.mlp.experts.{d}.down_proj.weight", .{ ls, ei }), l_i, "expert", h, inter, @intCast((ei + 11) % 16), 128, 128, dn_si, seed + 102 + ei * 3);
        }
    }
    try b.writeAll(io, dir);
}

pub fn verifyFitq2Qwen4Moe(a: std.mem.Allocator, io: std.Io, comptime Session: type) !void {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const tmp_path = "/tmp/tf_qwen4_fitq2_selftest";
    std.Io.Dir.cwd().deleteTree(io, tmp_path) catch {};
    try std.Io.Dir.cwd().createDirPath(io, tmp_path);
    defer std.Io.Dir.cwd().deleteTree(io, tmp_path) catch {};
    try buildFitq2Qwen4Moe(arena.allocator(), io, tmp_path);

    var why: tf.fitq.Why = .{};
    var det = (try tf.fitq.folder.detectModel(a, io, tmp_path, .{ .why = &why })) orelse return error.Fitq2DetectFailed;
    defer det.deinit();
    if (!det.isFitq2()) return error.ExpectedFitq2;

    const pool = M.objc.Pool.push();
    defer pool.pop();
    const s = try Session.init(a, io, tmp_path, 32, 16);
    defer s.deinit(a);
    const vocab = s.engine.c.vocab;
    const toks = [_]u32{ 1, 5, 9, 13 };
    var p: F.Problem = .{};
    const slot1 = try s.engine.lease();
    try s.engine.forward(&.{.{ .state = &slot1.state, .tokens = &toks }}, Session.E_NoDraw, &p);
    try s.storage.drain();
    const chunk_last = try a.dupe(u8, slot1.last.contents()[0 .. vocab * 2]);
    defer a.free(chunk_last);
    try s.engine.release(slot1);

    const slot2 = try s.engine.lease();
    for (toks) |tok| {
        const one = [_]u32{tok};
        try s.engine.forward(&.{.{ .state = &slot2.state, .tokens = &one }}, Session.E_NoDraw, &p);
        try s.engine.keep(slot2, 1);
    }
    try s.storage.drain();
    const step_last = slot2.last.contents()[0 .. vocab * 2];
    var max_diff: f32 = 0.0;
    var max_mag: f32 = 0.0;
    for (0..vocab) |i| {
        const av: f32 = @bitCast(@as(u32, std.mem.readInt(u16, chunk_last[2 * i ..][0..2], .little)) << 16);
        const bv: f32 = @bitCast(@as(u32, std.mem.readInt(u16, step_last[2 * i ..][0..2], .little)) << 16);
        if (!std.math.isFinite(av) or !std.math.isFinite(bv)) return error.NonFiniteLogit;
        max_mag = @max(max_mag, @abs(av));
        max_diff = @max(max_diff, @abs(av - bv));
    }
    try s.engine.release(slot2);
    std.debug.print("selftest[qwen4_moe-fitq2-e2e]: format=FITQ 2.0 ({s}) vocab={d} max_mag={d:.4} chunk_vs_step_diff={d:.6}\n", .{
        det.default_code orelse "mixed", vocab, max_mag, max_diff,
    });
    if (max_mag == 0.0 or max_diff > 0.05) return error.SyntheticModelParityFailed;
}
