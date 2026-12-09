//! Qwen4 EXL3 checkpoint admission: Mia-AiLab MCG + inline BF16 PLE and MUL1 + sidecar coverage.
const std = @import("std");
const core = @import("core");
const cfg = @import("config.zig");
const admission = @import("native_admission.zig");
const exl3 = @import("exl3_checkpoint.zig");
const weights = @import("weights.zig");
const Reader = @import("reader.zig").Reader;
const Placed = @import("device_weights.zig").Placed;
const fixture = @import("reader_fixture.zig");
const ngram = @import("hybrid_ngram");

const a = std.testing.allocator;

test "Qwen4 EXL3 admission recognizes both model type spellings only for EXL3" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    const tags = .{ "qwen4_exp", "qwen4_moe" };
    inline for (tags) |declared| {
        const prefix = "{\"model_type\":\"" ++ declared ++ "\",\"quantization_config\":{\"quant_method\":";
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = prefix ++ "\"exl3\"}}" });
        inline for (tags) |tag| try std.testing.expect(exl3.matches(a, io, dir, tag));
        try std.testing.expect(!exl3.matches(a, io, dir, "qwen4"));
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = prefix ++ "\"mlx\"}}" });
        inline for (tags) |tag| try std.testing.expect(!exl3.matches(a, io, dir, tag));
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen4\",\"quantization_config\":{\"quant_method\":\"exl3\"}}" });
    try std.testing.expect(!exl3.matches(a, io, dir, "qwen4_exp"));
}

test "Qwen4 EXL3 admission uses the family loader's config.json read limit" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    const json = "{\"model_type\":\"qwen4_exp\",\"quantization_config\":{\"quant_method\":\"exl3\"}}";
    const limit = 64 << 20;
    const padded = try a.alloc(u8, limit);
    defer a.free(padded);
    @memcpy(padded[0..json.len], json);
    @memset(padded[json.len..], ' ');
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = padded[0 .. limit - 1] });
    try std.testing.expect(exl3.matches(a, io, dir, "qwen4_exp"));
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = padded });
    try std.testing.expect(!exl3.matches(a, io, dir, "qwen4_exp"));
}

pub const Recording = struct {
    pub const Buffer = []u8;
    live: usize = 0,
    pub fn allocationBytes(n: usize) !u64 {
        return std.mem.alignForward(usize, n, 256);
    }
    pub fn upload(r: *Recording, bytes: []const u8) !Buffer {
        const copy = try a.dupe(u8, bytes);
        r.live += 1;
        return copy;
    }
    pub fn release(r: *Recording, bytes: Buffer) void {
        a.free(bytes);
        r.live -= 1;
    }
    pub fn drain(_: *Recording) !void {}
};

pub fn miaConfig(mem: std.mem.Allocator, quant_json: []const u8) ![]u8 {
    return std.fmt.allocPrint(mem,
        \\{{
        \\  "architectures": ["Qwen4MoeForConditionalGeneration"],
        \\  "model_type": "qwen4_moe",
        \\  "tie_word_embeddings": false,
        \\  "quantization_config": {s},
        \\  "text_config": {{
        \\    "model_type": "qwen4_moe_text",
        \\    "hidden_size": 256,
        \\    "vocab_size": 256,
        \\    "eos_token_id": 2,
        \\    "bos_token_id": 1,
        \\    "num_hidden_layers": 1,
        \\    "max_position_embeddings": 1024,
        \\    "rms_norm_eps": 1e-6,
        \\    "hidden_act": "silu",
        \\    "num_attention_heads": 2,
        \\    "num_key_value_heads": 1,
        \\    "head_dim": 256,
        \\    "partial_rotary_factor": 0.25,
        \\    "rope_parameters": {{ "rope_theta": 10000000, "partial_rotary_factor": 0.25, "rope_type": "default" }},
        \\    "linear_num_key_heads": 2,
        \\    "linear_num_value_heads": 2,
        \\    "linear_key_head_dim": 128,
        \\    "linear_value_head_dim": 128,
        \\    "linear_conv_kernel_dim": 4,
        \\    "hc_count": 2,
        \\    "hc_lowrank": 128,
        \\    "indexer_n_heads": 2,
        \\    "indexer_kv_heads": 1,
        \\    "indexer_head_dim": 128,
        \\    "indexer_budget": 128,
        \\    "indexer_compress_ratio": 4,
        \\    "output_gate_type": "sigmoid",
        \\    "layer_types": ["linear_attention"],
        \\    "ple_layer_ids": [1],
        \\    "ple_embed_dim": 512,
        \\    "ple_conv_kernel_size": 4,
        \\    "ngram_size": 3,
        \\    "heads_per_ngram": 2,
        \\    "ngram_vocab_size_base": 16,
        \\    "make_ngram_vocab_size_divisible_by": 4,
        \\    "split_ngram_parts": 2,
        \\    "num_experts": 256,
        \\    "num_experts_per_tok": 8,
        \\    "moe_intermediate_size": 512,
        \\    "shared_expert_intermediate_size": 512,
        \\    "mtp_num_hidden_layers": 1,
        \\    "tie_word_embeddings": false
        \\  }}
        \\}}
    , .{quant_json});
}

fn miaFull35bConfig(mem: std.mem.Allocator) ![]u8 {
    // Mirrors Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB config.json (40 layers, 3:1 linear/full, PLE layer 2).
    var layers: std.Io.Writer.Allocating = .init(mem);
    try layers.writer.writeAll("[");
    for (0..40) |i| {
        if (i != 0) try layers.writer.writeAll(",");
        try layers.writer.writeAll(if ((i + 1) % 4 == 0) "\"full_attention\"" else "\"linear_attention\"");
    }
    try layers.writer.writeAll("]");
    return std.fmt.allocPrint(mem,
        \\{{
        \\  "architectures": ["Qwen4MoeForConditionalGeneration"],
        \\  "model_type": "qwen4_moe",
        \\  "tie_word_embeddings": false,
        \\  "language_model_only": false,
        \\  "quantization_config": {{
        \\    "quant_method": "exl3",
        \\    "codebook": "mcg",
        \\    "out_scales": "always",
        \\    "bits": 3,
        \\    "expert_bpw": 2.6667,
        \\    "head_bits": 6,
        \\    "quantized_scope": "full_16gb",
        \\    "mtp_quantized": true,
        \\    "quantizer_identity": {{ "has_post_ldlq_sv": true, "has_fast_g_scale": true }}
        \\  }},
        \\  "text_config": {{
        \\    "model_type": "qwen4_moe_text",
        \\    "hidden_size": 2048,
        \\    "vocab_size": 248320,
        \\    "eos_token_id": 248044,
        \\    "bos_token_id": 248044,
        \\    "num_hidden_layers": 40,
        \\    "max_position_embeddings": 1048576,
        \\    "rms_norm_eps": 1e-6,
        \\    "hidden_act": "silu",
        \\    "num_attention_heads": 16,
        \\    "num_key_value_heads": 2,
        \\    "head_dim": 256,
        \\    "partial_rotary_factor": 0.25,
        \\    "rope_parameters": {{ "mrope_interleaved": true, "mrope_section": [11, 11, 10], "rope_theta": 10000000, "partial_rotary_factor": 0.25, "rope_type": "default" }},
        \\    "linear_num_key_heads": 16,
        \\    "linear_num_value_heads": 32,
        \\    "linear_key_head_dim": 128,
        \\    "linear_value_head_dim": 128,
        \\    "linear_conv_kernel_dim": 4,
        \\    "hc_count": 4,
        \\    "hc_lowrank": 256,
        \\    "indexer_n_heads": 4,
        \\    "indexer_kv_heads": 1,
        \\    "indexer_head_dim": 128,
        \\    "indexer_budget": 2048,
        \\    "indexer_compress_ratio": 4,
        \\    "output_gate_type": "sigmoid",
        \\    "layer_types": {s},
        \\    "ple_layer_ids": [2],
        \\    "ple_embed_dim": 2048,
        \\    "ple_conv_kernel_size": 4,
        \\    "ngram_size": 3,
        \\    "heads_per_ngram": 8,
        \\    "ngram_vocab_size_base": 10000000,
        \\    "make_ngram_vocab_size_divisible_by": 512,
        \\    "split_ngram_parts": 128,
        \\    "num_experts": 256,
        \\    "num_experts_per_tok": 8,
        \\    "moe_intermediate_size": 512,
        \\    "shared_expert_intermediate_size": 512,
        \\    "mtp_num_hidden_layers": 1,
        \\    "tie_word_embeddings": false
        \\  }}
        \\}}
    , .{layers.written()});
}

pub const Exl3Sink = struct {
    mem: std.mem.Allocator,
    c: *const cfg.Config,
    nonzero: bool = false,
    marker_override: ?u32 = null,
    corrupt_halves: bool = false,
    extra_marker: bool = false,
    mixed_mlx4: bool = false,
    items: std.ArrayList(fixture.Item) = .empty,

    fn push(s: *@This(), name: []const u8, shape: weights.Shape, dtype: []const u8, bytes: []const u8) !void {
        try s.items.append(s.mem, .{ .name = name, .shape = shape, .dtype = dtype, .bytes = bytes });
    }

    fn quantizeMlx4(s: *@This(), name: []const u8, n: usize, k: usize, group: usize) !void {
        const w_bytes = try s.mem.alloc(u8, n * (k / 8) * 4);
        @memset(w_bytes, 0x11);
        const sb_bytes = try s.mem.alloc(u8, n * (k / group) * 2);
        for (0..n * (k / group)) |i| std.mem.writeInt(u16, sb_bytes[2 * i ..][0..2], 0x3c00, .little);
        try s.push(try std.fmt.allocPrint(s.mem, "{s}.weight", .{name}), .{ .rank = 2, .dims = .{ n, k / 8, 1 } }, "U32", w_bytes);
        try s.push(try std.fmt.allocPrint(s.mem, "{s}.scales", .{name}), .{ .rank = 2, .dims = .{ n, k / group, 1 } }, "BF16", sb_bytes);
        try s.push(try std.fmt.allocPrint(s.mem, "{s}.biases", .{name}), .{ .rank = 2, .dims = .{ n, k / group, 1 } }, "BF16", sb_bytes);
    }

    fn quantizeMatrix(s: *@This(), name: []const u8, w: weights.Want) !void {
        const n = w.shape.dims[0];
        const k = w.shape.dims[1];
        const is_expert = w.exl3_part == .routed;
        const is_hc = std.mem.indexOf(u8, name, "hyper_connection.input_mix_weight_") != null;
        // Mirror Mia-AiLab 16GB (2/3/6/8-bit) or mixed 2.5bpw mul1 routed experts (halves == 5).
        var halves: usize = if (s.mixed_mlx4) 5 else if (is_hc) 16 else if (!is_expert) 12 else if (std.mem.indexOf(u8, name, ".experts.0.gate_proj") != null or std.mem.indexOf(u8, name, ".experts.0.up_proj") != null) 4 else 6;
        if (s.corrupt_halves and is_expert and std.mem.indexOf(u8, name, ".experts.0.gate_proj") != null) halves = 5;
        const words = halves * 8;
        const trellis = try s.mem.alloc(u8, (k / 16) * (n / 16) * words * 2);
        @memset(trellis, 0x33);
        if (s.nonzero) {
            const salt = std.hash.Wyhash.hash(7563, name);
            for (trellis, 0..) |*v, i| v.* = @truncate(salt +% (i *% 73) +% (i / 11));
        }
        const suh = try s.mem.alloc(u8, k * 2);
        const svh = try s.mem.alloc(u8, n * 2);
        for (0..k) |i| std.mem.writeInt(u16, suh[2 * i ..][0..2], @bitCast(@as(f16, if (s.nonzero) 0.015625 else 0.25)), .little);
        for (0..n) |i| std.mem.writeInt(u16, svh[2 * i ..][0..2], @bitCast(@as(f16, if (s.nonzero) 0.03125 else -1.5)), .little);
        try s.push(try std.fmt.allocPrint(s.mem, "{s}.trellis", .{name}), .{ .rank = 3, .dims = .{ k / 16, n / 16, words } }, "I16", trellis);
        try s.push(try std.fmt.allocPrint(s.mem, "{s}.suh", .{name}), .{ .rank = 1, .dims = .{ k, 1, 1 } }, "F16", suh);
        try s.push(try std.fmt.allocPrint(s.mem, "{s}.svh", .{name}), .{ .rank = 1, .dims = .{ n, 1, 1 } }, "F16", svh);
        if (exl3.markerTail(w.exl3_codebook)) |tail| {
            const raw = try s.mem.alloc(u8, 4);
            const val: u32 = s.marker_override orelse if (w.exl3_codebook == .mcg) core.exl3_format.McgMul else core.exl3_format.Mul1Mul;
            std.mem.writeInt(u32, raw[0..4], val, .little);
            try s.push(try std.fmt.allocPrint(s.mem, "{s}.{s}", .{ name, tail }), .{ .rank = 0 }, "I32", raw);
        }
        if (s.extra_marker and is_expert and std.mem.indexOf(u8, name, ".experts.0.gate_proj") != null) {
            const raw = try s.mem.alloc(u8, 4);
            std.mem.writeInt(u32, raw[0..4], core.exl3_format.Mul1Mul, .little);
            try s.push(try std.fmt.allocPrint(s.mem, "{s}.mul1", .{name}), .{ .rank = 0 }, "I32", raw);
        }
    }

    pub fn take(s: *@This(), name: []const u8, w: weights.Want) !void {
        const is_matrix = w.role == .matrix or w.role == .embedding;
        if (s.mixed_mlx4 and is_matrix and w.role != .embedding) {
            if (w.exl3_part == .routed) return s.quantizeMatrix(name, w);
            if (w.recipe.format == .mlx4) return s.quantizeMlx4(name, w.shape.dims[0], w.shape.dims[1], w.recipe.group);
        } else if (w.exl3_checkpoint and is_matrix and w.role != .embedding) {
            const n = w.shape.dims[0];
            const k = w.shape.dims[1];
            const keep_bf16 = std.mem.indexOf(u8, name, "hyper_connection_mixer.") != null or
                std.mem.endsWith(u8, name, ".block_inject_weight") or
                std.mem.endsWith(u8, name, ".mlp.gate") or
                std.mem.endsWith(u8, name, ".mlp.shared_expert_gate") or
                std.mem.endsWith(u8, name, ".linear_attn.in_proj_a") or
                std.mem.endsWith(u8, name, ".linear_attn.in_proj_b");
            if (w.exl3_part == .routed or (!keep_bf16 and n % 128 == 0 and k % 128 == 0)) return s.quantizeMatrix(name, w);
        }
        var count: usize = 1;
        for (w.shape.dims[0..w.shape.rank]) |d| count *= d;
        const integers = w.role == .integer_vector;
        const bytes = try s.mem.alloc(u8, count * (if (integers) @as(usize, 8) else 2));
        @memset(bytes, 0);
        if (integers) {
            var prime: u64 = s.c.ngram_vocab - 1;
            var offset: i64 = 0;
            for (0..count) |i| {
                prime = try ngram.nextPrime(prime);
                const val: i64 = if (std.mem.endsWith(u8, name, "layer_multipliers"))
                    try ngram.multiplier(s.c.seed, 0, i, s.c.vocab)
                else if (std.mem.endsWith(u8, name, "ngram_heads_offsets")) offset else @intCast(prime);
                std.mem.writeInt(i64, bytes[i * 8 ..][0..8], val, .little);
                offset += @as(i64, @intCast(prime));
            }
        } else if (w.role == .bf16_table) {
            for (0..count) |i| std.mem.writeInt(u16, bytes[2 * i ..][0..2], @intCast(0x3c00 + (i % 64)), .little);
        }
        if (s.nonzero and !integers and w.role != .bf16_table) {
            const key = try std.fmt.allocPrint(s.mem, "{s}{s}", .{ name, if (is_matrix) ".weight" else "" });
            const direct = std.mem.endsWith(u8, key, ".linear_attn.norm.weight");
            const norm = !direct and (std.mem.endsWith(u8, key, "norm.weight") or
                std.mem.endsWith(u8, key, "norm_key.weight") or std.mem.endsWith(u8, key, "norm_query.weight") or
                std.mem.endsWith(u8, key, "norm_conv.weight"));
            const values = try @import("../../../tests/qwen4/math.zig").source(s.mem, key, count, norm, direct);
            for (values, 0..) |v, i| std.mem.writeInt(u16, bytes[2 * i ..][0..2], v, .little);
        }
        try s.push(try std.fmt.allocPrint(s.mem, "{s}{s}", .{ name, if (is_matrix) ".weight" else "" }), w.shape, if (integers) "I64" else "BF16", bytes);
    }
};

test "Qwen4 EXL3 Mia-AiLab: config variants, dual-backend admission, inline BF16 PLE and mixed-bit MCG" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    const io = std.testing.io;

    const variants = [_][]const u8{
        "{\"quant_method\":\"exl3\",\"codebook\":\"mcg\",\"out_scales\":\"always\",\"bits\":2,\"expert_bpw\":2.0,\"head_bits\":6,\"quantized_scope\":\"full_16gb\",\"mtp_quantized\":true}",
        "{\"quant_method\":\"exl3\",\"codebook\":\"mcg\",\"out_scales\":\"always\",\"bits\":3,\"expert_bpw\":2.6667,\"head_bits\":6,\"quantized_scope\":\"full_16gb\",\"mtp_quantized\":true,\"quantizer_identity\":{\"has_post_ldlq_sv\":true}}",
        "{\"quant_method\":\"exl3\",\"codebook\":\"mcg\",\"out_scales\":\"always\",\"bits\":4,\"expert_bpw\":4.0,\"head_bits\":8,\"quantized_scope\":\"full_16gb\",\"mtp_quantized\":true}",
        "{\"quant_method\":\"exl3\",\"codebook\":\"mul1\"}",
        "{\"quant_method\":\"exl3\",\"codebook\":\"mul1\",\"out_scales\":true}",
        "{\"quant_method\":\"exl3\",\"codebook\":\"mul1\",\"out_scales\":false}",
        "{\"quant_method\":\"exl3\",\"codebook\":\"mul1\",\"out_scales\":true,\"backbone_bits\":4,\"backbone_group_size\":64,\"backbone_exclude\":[\"model.language_model.layers.0.attn_hyper_connection.block_inject_weight\"]}",
        "{\"quant_method\":\"exl3\",\"codebook\":\"inst3\"}",
    };
    const expected_cb = [_]exl3.Codebook{ .mcg, .mcg, .mcg, .mul1, .mul1, .mul1, .mul1, .inst3 };
    for (variants, expected_cb) |qjson, cb| {
        var p: cfg.Problem = .{};
        var c = try cfg.parse(a, try miaConfig(mem, qjson), &p);
        defer c.deinit();
        try std.testing.expectEqual(@TypeOf(c.quant.mode).exl3, c.quant.mode);
        try std.testing.expectEqual(cb, c.quant.exl3_codebook);
        _ = try admission.check(&c, .cuda, &p);
        _ = try admission.check(&c, .metal, &p);
        try std.testing.expectError(error.UnsupportedQwen4, admission.check(&c, .vulkan, &p));
    }

    // backbone_exclude suffix matching requires a full name or '.' boundary (layers.1 must not match layers.11/21).
    {
        var pb: cfg.Problem = .{};
        var cb = try cfg.parse(a, try miaConfig(mem, "{\"quant_method\":\"exl3\",\"codebook\":\"mul1\",\"backbone_bits\":4,\"backbone_group_size\":64,\"backbone_exclude\":[\"layers.1.mlp.down_proj\"]}"), &pb);
        defer cb.deinit();
        try std.testing.expectEqual(@import("quant.zig").Format.bf16, (try cb.quant.of("model.language_model.layers.1.mlp.down_proj", &pb)).format);
        try std.testing.expectEqual(@import("quant.zig").Format.bf16, (try cb.quant.of("layers.1.mlp.down_proj", &pb)).format);
        try std.testing.expectEqual(@import("quant.zig").Format.mlx4, (try cb.quant.of("model.language_model.layers.11.mlp.down_proj", &pb)).format);
        try std.testing.expectEqual(@import("quant.zig").Format.mlx4, (try cb.quant.of("model.language_model.layers.21.mlp.down_proj", &pb)).format);
    }

    // Full 40-layer Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB config parses and passes CUDA & Metal admission.
    {
        var p35: cfg.Problem = .{};
        var c35 = try cfg.parse(a, try miaFull35bConfig(mem), &p35);
        defer c35.deinit();
        try std.testing.expectEqual(exl3.Codebook.mcg, c35.quant.exl3_codebook);
        try std.testing.expect(c35.ple[1]);
        _ = try admission.check(&c35, .cuda, &p35);
        _ = try admission.check(&c35, .metal, &p35);
        // 13.0 GiB weights fit cleanly under a 16 GiB GPU budget with 8K context on CUDA and Metal.
        const opts: admission.Options = .{ .capacity = 8192, .streams = 1, .budget = 16 * (1 << 30) };
        const plan_cuda = try admission.Plan.make(&c35, .cuda, 13 * (1 << 30), opts, &p35);
        const plan_metal = try admission.Plan.make(&c35, .metal, 13 * (1 << 30), opts, &p35);
        try std.testing.expect(plan_cuda.device <= opts.budget);
        try std.testing.expect(plan_metal.device <= opts.budget);
    }

    for ([_][]const u8{
        "{\"quant_method\":\"exl3\"}",
        "{\"quant_method\":\"exl3\",\"codebook\":\"bogus\"}",
        "{\"quant_method\":\"exl3\",\"codebook\":\"mcg\",\"out_scales\":\"bogus\"}",
        "{\"quant_method\":\"exl3\",\"codebook\":\"mcg\",\"out_scales\":123}",
        "{\"quant_method\":\"exl3\",\"codebook\":\"mul1\",\"backbone_bits\":3}",
        "{\"quant_method\":\"exl3\",\"codebook\":\"mul1\",\"backbone_bits\":4,\"backbone_group_size\":16}",
        "{\"quant_method\":\"exl3\",\"codebook\":\"mcg\",\"activation_quant_algo\":\"FP8\"}",
    }) |bad_q| {
        var p: cfg.Problem = .{};
        try std.testing.expectError(error.UnsupportedQwen4, cfg.parse(a, try miaConfig(mem, bad_q), &p));
    }

    // End-to-end synthetic Mia-AiLab 16GB-style checkpoint: MCG + mixed 2/3/6/8-bit + inline BF16 PLE + MTP unread.
    const cfg_text = try miaConfig(mem, variants[1]);
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, cfg_text, &p);
    defer c.deinit();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", mem);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_text });
    try std.testing.expect(exl3.matches(a, io, dir, "qwen4_exp"));
    try std.testing.expect(!exl3.hasSidecar(a, io, dir));

    var sink: Exl3Sink = .{ .mem = mem, .c = &c };
    try weights.walkLayout(&c, .conditional, .bf16, .safetensors, &sink, &p);
    const mtp_mcg = try mem.alloc(u8, 4);
    std.mem.writeInt(u32, mtp_mcg[0..4], core.exl3_format.McgMul, .little);
    try sink.push("mtp.layers.0.mlp.experts.0.down_proj.mcg", .{ .rank = 0 }, "I32", mtp_mcg);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = try fixture.image(mem, sink.items.items, null) });

    var reader = try Reader.open(a, io, dir, &c, &p);
    defer reader.close();
    try std.testing.expectEqual(weights.PackedPle.bf16, reader.stats.packed_ple);
    const e0_gate = try reader.exl3Parts("model.language_model.layers.0.mlp.experts.0.gate_proj", 512, 256, .mcg, &p);
    const e1_gate = try reader.exl3Parts("model.language_model.layers.0.mlp.experts.1.gate_proj", 512, 256, .mcg, &p);
    try std.testing.expectEqual(@as(u16, 4), e0_gate.halves);
    try std.testing.expectEqual(@as(u16, 6), e1_gate.halves);
    try std.testing.expectEqual(exl3.Codebook.mcg, e0_gate.codebook);

    var backend: Recording = .{};
    var placed = try Placed(Recording).open(a, &backend, &reader, &c, std.math.maxInt(u64), &p);
    defer placed.close() catch {};
    const head = placed.matrices.get("lm_head").?;
    try std.testing.expectEqual(@as(u16, 12), head.exl3_halves);
    try std.testing.expectEqual(exl3.Codebook.mcg, head.exl3_codebook);
    const hc_down = placed.matrices.get("model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down").?;
    try std.testing.expectEqual(@as(u16, 16), hc_down.exl3_halves);
    try std.testing.expectEqual(exl3.Codebook.mcg, hc_down.exl3_codebook);
    const router = placed.matrices.get("model.language_model.layers.0.mlp.gate").?;
    try std.testing.expectEqual(@as(u16, 0), router.exl3_halves);
    const ple_name = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding";
    try std.testing.expect((try placed.rowBytes(ple_name, 0, 128, &p)) != null);
    var ple_row: [128]u16 = undefined;
    try placed.lookup(ple_name, 0, &ple_row, &p);
    try std.testing.expectEqual(@as(u16, 0x3c00), ple_row[0]);
    try std.testing.expectEqual(@as(u16, 0x3c01), ple_row[1]);

    // Negative controls: corrupted MCG scalar, odd half-bit MCG tile, and dual MCG+MUL1 markers must fail closed.
    for ([_]struct { ov: ?u32, odd: bool, dual: bool }{
        .{ .ov = core.exl3_format.McgMul ^ 1, .odd = false, .dual = false },
        .{ .ov = null, .odd = true, .dual = false },
        .{ .ov = null, .odd = false, .dual = true },
    }) |neg| {
        var bad_tmp = std.testing.tmpDir(.{});
        defer bad_tmp.cleanup();
        const bad_dir = try bad_tmp.dir.realPathFileAlloc(io, ".", mem);
        var bad_sink: Exl3Sink = .{ .mem = mem, .c = &c, .marker_override = neg.ov, .corrupt_halves = neg.odd, .extra_marker = neg.dual };
        try weights.walkLayout(&c, .conditional, .bf16, .safetensors, &bad_sink, &p);
        try bad_tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = try fixture.image(mem, bad_sink.items.items, null) });
        var bad_p: cfg.Problem = .{};
        try std.testing.expectError(error.UnsupportedQwen4, Reader.open(a, io, bad_dir, &c, &bad_p));
    }
}

fn publishedMixed35bConfig(mem: std.mem.Allocator) ![]u8 {
    // Mirrors BobClawblaw/Qwen4-35B-A3B-Abliterated-v1-EXL3-2p5bpw-iOS @ a988f02b542fc007dd9e248b2f7a9b7d6bb97e64.
    var layers: std.Io.Writer.Allocating = .init(mem);
    try layers.writer.writeAll("[");
    for (0..40) |i| {
        if (i != 0) try layers.writer.writeAll(",");
        try layers.writer.writeAll(if ((i + 1) % 4 == 0) "\"full_attention\"" else "\"linear_attention\"");
    }
    try layers.writer.writeAll("]");
    var excl: std.Io.Writer.Allocating = .init(mem);
    try excl.writer.writeAll("[");
    for (0..40) |i| {
        if (i != 0) try excl.writer.writeAll(",");
        try excl.writer.print("\"model.language_model.layers.{d}.attn_hyper_connection.block_inject_weight\",\"model.language_model.layers.{d}.mlp_hyper_connection.block_inject_weight\"", .{ i, i });
    }
    try excl.writer.writeAll("]");
    return std.fmt.allocPrint(mem,
        \\{{"architectures":["Qwen4MoeForConditionalGeneration"],"image_token_id":248056,"language_model_only":false,"model_type":"qwen4_moe","tie_word_embeddings":false,"transformers_version":"5.26.0.dev0","video_token_id":248057,"vision_end_token_id":248054,"vision_start_token_id":248053,
        \\"vision_config":{{"deepstack_visual_indexes":[],"depth":27,"hidden_act":"gelu_pytorch_tanh","hidden_size":1152,"in_channels":3,"initializer_range":0.02,"intermediate_size":4304,"model_type":"qwen4_moe_vision","num_heads":16,"num_position_embeddings":2304,"out_hidden_size":2048,"patch_size":16,"spatial_merge_size":2,"temporal_patch_size":2}},
        \\"quantization_config":{{"quant_method":"exl3","bits":2.5,"head_bits":16,"out_scales":true,"codebook":"mul1","version":"0.1.0","expert_bits":2.5,"backbone_bits":4,"backbone_group_size":64,"backbone_exclude":{s}}},
        \\"text_config":{{"attention_bias":false,"attention_dropout":0.0,"bos_token_id":248044,"dtype":"bfloat16","eos_token_id":248044,"full_attention_interval":4,"hc_count":4,"hc_lowrank":256,"head_dim":256,"heads_per_ngram":8,"hidden_act":"silu","hidden_size":2048,"indexer_budget":2048,"indexer_compress_ratio":4,"indexer_head_dim":128,"indexer_kv_heads":1,"indexer_n_heads":4,"initializer_range":0.02,"layer_types":{s},"linear_conv_kernel_dim":4,"linear_key_head_dim":128,"linear_num_key_heads":16,"linear_num_value_heads":32,"linear_value_head_dim":128,"make_ngram_vocab_size_divisible_by":512,"mamba_ssm_dtype":"float32","max_position_embeddings":1048576,"model_type":"qwen4_moe_text","moe_intermediate_size":512,"mtp_num_hidden_layers":1,"mtp_use_dedicated_embeddings":false,"ngram_size":3,"ngram_vocab_size_base":10000000,"num_attention_heads":16,"num_experts":256,"num_experts_per_tok":8,"num_hidden_layers":40,"num_key_value_heads":2,"output_gate_type":"sigmoid","output_router_logits":false,"pad_token_id":null,"partial_rotary_factor":0.25,"ple_conv_kernel_size":4,"ple_embed_dim":2048,"ple_layer_ids":[2],"rms_norm_eps":1e-6,"rope_parameters":{{"mrope_interleaved":true,"mrope_section":[11,11,10],"partial_rotary_factor":0.25,"rope_theta":10000000,"rope_type":"default"}},"router_aux_loss_coef":0.001,"shared_expert_intermediate_size":512,"split_ngram_parts":128,"tie_word_embeddings":false,"use_cache":true,"vocab_size":248320}}}}
    , .{ excl.written(), layers.written() });
}

test "Qwen4 EXL3 published mixed-backbone: BobClawblaw/Qwen4-35B-A3B-Abliterated-v1-EXL3-2p5bpw-iOS" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    const io = std.testing.io;
    const Fmt = @import("quant.zig").Format;

    // 1. Parse and admit the exact published 40-layer config.json and verify all backbone tensor classes.
    var p35: cfg.Problem = .{};
    var c35 = try cfg.parse(a, try publishedMixed35bConfig(mem), &p35);
    defer c35.deinit();
    try std.testing.expectEqual(@TypeOf(c35.quant.mode).exl3, c35.quant.mode);
    try std.testing.expectEqual(exl3.Codebook.mul1, c35.quant.exl3_codebook);
    try std.testing.expectEqual(Fmt.mlx4, c35.quant.default.format);
    try std.testing.expectEqual(@as(usize, 64), c35.quant.default.group);
    _ = try admission.check(&c35, .metal, &p35);
    _ = try admission.check(&c35, .cuda, &p35);
    try std.testing.expectError(error.UnsupportedQwen4, admission.check(&c35, .vulkan, &p35));
    for ([_][]const u8{
        "lm_head",
        "model.language_model.hyper_connection_mixer.input_mix_weight_down",
        "model.language_model.hyper_connection_mixer.input_mix_weight_up",
        "model.language_model.layers.0.linear_attn.in_proj_qkv",
        "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down",
        "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up",
        "model.language_model.layers.0.mlp.shared_expert.gate_proj",
        "model.language_model.layers.3.self_attn.q_proj",
    }) |qname| {
        const r = try c35.quant.of(qname, &p35);
        try std.testing.expectEqual(Fmt.mlx4, r.format);
        try std.testing.expectEqual(@as(usize, 64), r.group);
    }
    for ([_][]const u8{
        "model.language_model.embed_tokens",
        "model.language_model.layers.0.mlp.gate",
        "model.language_model.layers.0.mlp.shared_expert_gate",
        "model.language_model.layers.39.mlp.gate",
    }) |bname| try std.testing.expectEqual(Fmt.bf16, (try c35.quant.of(bname, &p35)).format);
    for (0..40) |i| {
        var b1: [96]u8 = undefined;
        var b2: [96]u8 = undefined;
        const a_name = try std.fmt.bufPrint(&b1, "model.language_model.layers.{d}.attn_hyper_connection.block_inject_weight", .{i});
        const m_name = try std.fmt.bufPrint(&b2, "model.language_model.layers.{d}.mlp_hyper_connection.block_inject_weight", .{i});
        try std.testing.expectEqual(Fmt.bf16, (try c35.quant.of(a_name, &p35)).format);
        try std.testing.expectEqual(Fmt.bf16, (try c35.quant.of(m_name, &p35)).format);
    }

    // 2. End-to-end Reader + Placed load on scaled mixed MLX4-g64 backbone + 2.5bpw mul1 routed EXL3 layout.
    const qjson = "{\"quant_method\":\"exl3\",\"bits\":2.5,\"head_bits\":16,\"out_scales\":true,\"codebook\":\"mul1\",\"version\":\"0.1.0\",\"expert_bits\":2.5,\"backbone_bits\":4,\"backbone_group_size\":64,\"backbone_exclude\":[\"model.language_model.layers.0.attn_hyper_connection.block_inject_weight\",\"model.language_model.layers.0.mlp_hyper_connection.block_inject_weight\"]}";
    const cfg_text = try miaConfig(mem, qjson);
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, cfg_text, &p);
    defer c.deinit();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", mem);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_text });
    var sink: Exl3Sink = .{ .mem = mem, .c = &c, .mixed_mlx4 = true };
    try weights.walkLayout(&c, .conditional, .bf16, .safetensors, &sink, &p);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = try fixture.image(mem, sink.items.items, null) });

    var reader = try Reader.open(a, io, dir, &c, &p);
    defer reader.close();
    const e0 = try reader.exl3Parts("model.language_model.layers.0.mlp.experts.0.gate_proj", 512, 256, .mul1, &p);
    try std.testing.expectEqual(@as(u16, 5), e0.halves);
    try std.testing.expectEqual(exl3.Codebook.mul1, e0.codebook);
    var backend: Recording = .{};
    var placed = try Placed(Recording).open(a, &backend, &reader, &c, std.math.maxInt(u64), &p);
    defer placed.close() catch {};
    for ([_][]const u8{
        "lm_head",
        "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down",
        "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up",
        "model.language_model.layers.0.mlp.shared_expert.gate_proj",
    }) |mname| {
        const m = placed.matrices.get(mname).?;
        try std.testing.expectEqual(@as(u16, 0), m.exl3_halves);
        try std.testing.expectEqual(core.weight_only.Format.mlx4, m.params.format);
        try std.testing.expectEqual(@as(c_int, 64), m.params.group);
    }
    for ([_][]const u8{
        "model.language_model.layers.0.attn_hyper_connection.block_inject_weight",
        "model.language_model.layers.0.mlp_hyper_connection.block_inject_weight",
        "model.language_model.layers.0.mlp.gate",
        "model.language_model.layers.0.mlp.shared_expert_gate",
    }) |bname| {
        const m = placed.matrices.get(bname).?;
        try std.testing.expectEqual(@as(u16, 0), m.exl3_halves);
        try std.testing.expectEqual(core.weight_only.Format.bf16, m.params.format);
    }
}
