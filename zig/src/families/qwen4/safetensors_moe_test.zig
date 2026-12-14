//! Admission, header validation, byte accounting, and PLE F32 scale tests for Qwen4 safetensors MoE.
const std = @import("std");
const cfg = @import("config.zig");
const quant = @import("quant.zig");
const weights = @import("weights.zig");
const sf = @import("safetensors_moe.zig");
const cuda_sf = @import("cuda_safetensors_experts.zig");
const admission = @import("native_admission.zig");
const Reader = @import("reader.zig").Reader;
const Placed = @import("device_weights.zig").Placed;
const fixture = @import("reader_fixture.zig");
const st = @import("core").safetensors;
const ngram = @import("hybrid_ngram");

const a = std.testing.allocator;

test "only stacked decision experts bypass CUDA packing" {
    for (std.enums.values(sf.Format)) |fmt| {
        try std.testing.expect(!cuda_sf.useRowMajor(fmt, false));
        try std.testing.expectEqual(fmt == .bf16_stacked, cuda_sf.useRowMajor(fmt, true));
    }
}

fn entry(dtype: st.DType, dims: []const usize) st.Entry {
    var e: st.Entry = .{ .dtype = dtype, .rank = @intCast(dims.len), .shape = @splat(1), .begin = 0, .end = dtype.size() };
    for (dims, 0..) |d, i| {
        e.shape[i] = d;
        e.end *= d;
    }
    return e;
}

fn layerTypesJson(mem: std.mem.Allocator, count: usize) ![]u8 {
    var w: std.Io.Writer.Allocating = .init(mem);
    try w.writer.writeAll("[");
    for (0..count) |i| {
        if (i != 0) try w.writer.writeAll(",");
        try w.writer.writeAll(if ((i + 1) % 4 == 0) "\"full_attention\"" else "\"linear_attention\"");
    }
    try w.writer.writeAll("]");
    return mem.dupe(u8, w.written());
}

fn nvfp4QuantJson(mem: std.mem.Allocator, layers: usize, ple_layer: usize, ignore_key: []const u8) ![]u8 {
    var ql: std.Io.Writer.Allocating = .init(mem);
    try ql.writer.writeAll("{");
    for (0..layers) |i| {
        if (i != 0) try ql.writer.writeAll(",");
        try ql.writer.print("\"model.language_model.layers.{d}.mlp.experts\":{{\"quant_algo\":\"NVFP4\",\"group_size\":16}}", .{i});
    }
    try ql.writer.print(",\"model.language_model.layers.{d}.ple.ple_embedding.ngram_embedding\":{{\"quant_algo\":\"FP8\"}}", .{ple_layer});
    try ql.writer.writeAll("}");
    return std.fmt.allocPrint(mem,
        \\{{
        \\  "quant_method": "modelopt",
        \\  "quant_algo": "MIXED_PRECISION",
        \\  "producer": {{ "name": "modelopt", "version": "0.48.0" }},
        \\  "{s}": ["lm_head", "model.language_model.embed_tokens", "model.language_model.hyper_connection_mixer*"],
        \\  "config_groups": {{
        \\    "group_0": {{ "weights": {{ "num_bits": 4, "type": "float", "group_size": 16 }}, "targets": ["model.language_model.layers.0.mlp.experts"] }},
        \\    "group_1": {{ "weights": {{ "num_bits": 8, "type": "float" }}, "targets": ["model.language_model.layers.{d}.ple.ple_embedding.ngram_embedding"] }}
        \\  }},
        \\  "quantized_layers": {s}
        \\}}
    , .{ ignore_key, ple_layer, ql.written() });
}

fn fp8QuantJson(mem: std.mem.Allocator, layers: usize) ![]u8 {
    var skip: std.Io.Writer.Allocating = .init(mem);
    try skip.writer.writeAll("[\"lm_head\",\"model.language_model.embed_tokens\",\"model.language_model.hyper_connection_mixer.input_mix_weight_down\",\"model.language_model.hyper_connection_mixer.input_mix_weight_up\"");
    const per_layer = [_][]const u8{
        "attn_hyper_connection.block_inject_weight",
        "attn_hyper_connection.input_mix_weight_down",
        "attn_hyper_connection.input_mix_weight_up",
        "mlp_hyper_connection.block_inject_weight",
        "mlp_hyper_connection.input_mix_weight_down",
        "mlp_hyper_connection.input_mix_weight_up",
        "linear_attn.in_proj_a",
        "linear_attn.in_proj_b",
        "linear_attn.in_proj_qkv",
        "linear_attn.in_proj_z",
        "linear_attn.out_proj",
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "self_attn.indexer.index_qk_proj",
        "mlp.gate",
        "mlp.shared_expert_gate",
        "mlp.shared_expert.gate_proj",
        "mlp.shared_expert.up_proj",
        "mlp.shared_expert.down_proj",
        "ple.key_proj",
        "ple.value_proj",
    };
    for (0..layers) |i| for (per_layer) |tail| {
        try skip.writer.print(",\"model.language_model.layers.{d}.{s}\"", .{ i, tail });
    };
    const mtp_skip = [_][]const u8{
        "mtp.fc_embedding",
        "mtp.fc_hidden",
        "mtp.hyper_connection_mixer.input_mix_weight_down",
        "mtp.hyper_connection_mixer.input_mix_weight_up",
        "mtp.layers.0.attn_hyper_connection.block_inject_weight",
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_down",
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_up",
        "mtp.layers.0.mlp_hyper_connection.block_inject_weight",
        "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down",
        "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up",
        "mtp.layers.0.self_attn.q_proj",
        "mtp.layers.0.self_attn.k_proj",
        "mtp.layers.0.self_attn.v_proj",
        "mtp.layers.0.self_attn.o_proj",
        "mtp.layers.0.self_attn.indexer.index_qk_proj",
        "mtp.layers.0.mlp.gate",
        "mtp.layers.0.mlp.shared_expert_gate",
        "mtp.layers.0.mlp.shared_expert.gate_proj",
        "mtp.layers.0.mlp.shared_expert.up_proj",
        "mtp.layers.0.mlp.shared_expert.down_proj",
    };
    for (mtp_skip) |name| try skip.writer.print(",\"{s}\"", .{name});
    try skip.writer.writeAll("]");
    return std.fmt.allocPrint(mem,
        \\{{
        \\  "quant_method": "fp8",
        \\  "activation_scheme": "dynamic",
        \\  "weight_per_tensor": false,
        \\  "act_per_tensor": false,
        \\  "weight_block_size": [128, 128],
        \\  "modules_to_convert": ["ple.ple_embedding.ngram_embedding"],
        \\  "modules_to_not_convert": {s}
        \\}}
    , .{skip.written()});
}

fn full35bConfig(mem: std.mem.Allocator, quant_json: ?[]const u8) ![]u8 {
    const lt = try layerTypesJson(mem, 40);
    const q_field = if (quant_json) |q| try std.fmt.allocPrint(mem, "\"quantization_config\": {s},", .{q}) else "";
    return std.fmt.allocPrint(mem,
        \\{{
        \\  "architectures": ["Qwen4MoeForConditionalGeneration"],
        \\  "model_type": "qwen4_moe",
        \\  "tie_word_embeddings": false,
        \\  "vision_config": {{ "depth": 27, "hidden_size": 1152 }},
        \\  {s}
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
        \\    "full_attention_interval": 4,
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
        \\    "norm_topk_prob": true,
        \\    "mtp_num_hidden_layers": 1,
        \\    "tie_word_embeddings": false
        \\  }}
        \\}}
    , .{ q_field, lt });
}

fn smallMoeConfig(mem: std.mem.Allocator, quant_json: ?[]const u8) ![]u8 {
    const q_field = if (quant_json) |q| try std.fmt.allocPrint(mem, "\"quantization_config\": {s},", .{q}) else "";
    return std.fmt.allocPrint(mem,
        \\{{
        \\  "architectures": ["Qwen4MoeForConditionalGeneration"],
        \\  "model_type": "qwen4_moe",
        \\  "tie_word_embeddings": false,
        \\  "vision_config": {{ "depth": 1 }},
        \\  {s}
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
        \\    "norm_topk_prob": true,
        \\    "mtp_num_hidden_layers": 1,
        \\    "tie_word_embeddings": false
        \\  }}
        \\}}
    , .{q_field});
}

test "Qwen4 safetensors MoE: official Qwen4-35B and Cyber-Frost NVFP4, Block-FP8 and BF16 configs admit and fit" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    const cases = [_]struct {
        quant: ?[]const u8,
        dir_fmt: sf.DirFormat,
        mode: @TypeOf((quant.Config{}).mode),
        sf_fmt: sf.Format,
        budget_gib: u64,
    }{
        .{ .quant = try nvfp4QuantJson(mem, 40, 1, "exclude_modules"), .dir_fmt = .nvfp4, .mode = .modelopt, .sf_fmt = .nvfp4, .budget_gib = 32 },
        .{ .quant = try nvfp4QuantJson(mem, 40, 1, "ignore"), .dir_fmt = .nvfp4, .mode = .modelopt, .sf_fmt = .nvfp4, .budget_gib = 32 },
        .{ .quant = try fp8QuantJson(mem, 40), .dir_fmt = .fp8_block128, .mode = .fp8_block, .sf_fmt = .fp8_block128, .budget_gib = 96 },
        .{ .quant = null, .dir_fmt = .bf16, .mode = .bf16, .sf_fmt = .bf16_stacked, .budget_gib = 96 },
    };
    for (cases) |case| {
        const text = try full35bConfig(mem, case.quant);
        var p: cfg.Problem = .{};
        var c = try cfg.parse(a, text, &p);
        defer c.deinit();
        try std.testing.expectEqual(case.mode, c.quant.mode);
        try std.testing.expectEqual(case.dir_fmt, sf.configFormat(a, text, false));
        try std.testing.expectEqual(@as(usize, 40), c.layers);
        try std.testing.expectEqual(@as(usize, 256), c.experts);
        try std.testing.expect(c.vision and c.ple[1] and c.mtp_layers == 1);
        _ = try admission.check(&c, .cuda, &p);
        try std.testing.expectEqual(quant.Format.bf16, (try c.quant.of("model.language_model.layers.0.linear_attn.in_proj_qkv", &p)).format);
        try std.testing.expectEqual(quant.Format.bf16, (try c.quant.of("lm_head", &p)).format);
        const exp_recipe = try c.quant.of("model.language_model.layers.0.mlp.experts", &p);
        const ple_recipe = try c.quant.of("model.language_model.layers.1.ple.ple_embedding.ngram_embedding", &p);
        switch (case.mode) {
            .modelopt => {
                try std.testing.expect(exp_recipe.format == .nvfp4 and exp_recipe.group == 16);
                try std.testing.expect(ple_recipe.format == .fp8 and ple_recipe.group == 0);
            },
            .fp8_block => {
                try std.testing.expect(exp_recipe.format == .fp8 and exp_recipe.group == 128);
                try std.testing.expect(ple_recipe.format == .fp8);
            },
            .bf16 => {
                try std.testing.expect(exp_recipe.format == .bf16 and ple_recipe.format == .bf16);
            },
            else => unreachable,
        }
        const exp_bytes = try cuda_sf.deviceBytes(case.sf_fmt, &c, 16, 1024);
        // Reserve ~5.5 GiB for the dense BF16 backbone and verify 32 GiB (NVFP4) / 96 GiB (FP8, BF16) fit.
        const total_weights = exp_bytes + (5500 << 20);
        const plan = try admission.Plan.make(&c, .cuda, total_weights, .{ .capacity = 8192, .streams = 1, .budget = case.budget_gib << 30 }, &p);
        try std.testing.expect(plan.device <= (case.budget_gib << 30));
    }
    const bad_quants = [_]struct { json: []const u8, want: []const u8 }{
        .{ .json = "{\"quant_method\":\"fp8\",\"weight_block_size\":[128,64]}", .want = "quantization_config.weight_block_size" },
        .{ .json = "{\"quant_method\":\"fp8\",\"weight_block_size\":[128,128],\"weight_per_tensor\":true}", .want = "weight_per_tensor" },
        .{ .json = "{\"quant_method\":\"fp8\",\"weight_block_size\":[128,128],\"act_per_tensor\":true}", .want = "act_per_tensor" },
        .{ .json = "{\"quant_method\":\"fp8\",\"weight_block_size\":[128,128],\"activation_scheme\":\"static\"}", .want = "quantization_config.activation_scheme" },
        .{ .json = "{\"quant_method\":\"fp8\",\"weight_block_size\":[128,128],\"kv_cache_quant_algo\":\"FP8\"}", .want = "kv_cache_quant_algo" },
        .{ .json = "{\"quant_method\":\"modelopt\",\"quant_algo\":\"MIXED_PRECISION\",\"config_groups\":\"bad\",\"quantized_layers\":{}}", .want = "quantization_config.config_groups" },
    };
    for (bad_quants) |bad| {
        const text = try full35bConfig(mem, bad.json);
        var p: cfg.Problem = .{};
        try std.testing.expectError(error.UnsupportedQwen4, cfg.parse(a, text, &p));
        try std.testing.expectEqualStrings(bad.want, p.name());
    }
}

const HeaderBuilder = struct {
    mem: std.mem.Allocator,
    map: st.Header = .empty,
    f32_ple_scale: bool = true,
    pub fn take(s: *@This(), name: []const u8, w: weights.Want) !void {
        const matrix = w.role == .matrix or w.role == .embedding;
        const key = try std.fmt.allocPrint(s.mem, "{s}{s}", .{ name, if (matrix) ".weight" else "" });
        if (w.role == .table_scale and s.f32_ple_scale) {
            try s.map.put(s.mem, key, entry(.f32, &.{}));
            return;
        }
        const dtype: st.DType = switch (w.role) {
            .integer_vector => .i64,
            .fp8_table => .f8_e4m3,
            else => .bf16,
        };
        try s.map.put(s.mem, key, entry(dtype, w.shape.dims[0..w.shape.rank]));
    }
};

test "Qwen4 safetensors MoE: NVFP4, Block-FP8 and BF16 headers admit strictly with F32 PLE scale and vision/MTP unread" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    const pre = "model.language_model.layers.0.mlp.experts";

    // 1. ModelOpt NVFP4 experts + F32 0-D PLE scale + BF16 dense/shared/MTP + ignored model.visual.*.
    {
        var p: cfg.Problem = .{};
        var c = try cfg.parse(a, try smallMoeConfig(mem, try nvfp4QuantJson(mem, 1, 0, "exclude_modules")), &p);
        defer c.deinit();
        var hb: HeaderBuilder = .{ .mem = mem, .f32_ple_scale = true };
        try weights.walkLayout(&c, .conditional, .scaled_fp8, .safetensors, &hb, &p);
        for (0..c.experts) |ei| inline for (sf.projections, 0..) |proj, j| {
            const n = if (j == 2) c.hidden else c.intermediate;
            const k = if (j == 2) c.intermediate else c.hidden;
            try hb.map.put(mem, try std.fmt.allocPrint(mem, "{s}.{d}.{s}.weight", .{ pre, ei, proj }), entry(.u8, &.{ n, k / 2 }));
            try hb.map.put(mem, try std.fmt.allocPrint(mem, "{s}.{d}.{s}.weight_scale", .{ pre, ei, proj }), entry(.f8_e4m3, &.{ n, k / 16 }));
            try hb.map.put(mem, try std.fmt.allocPrint(mem, "{s}.{d}.{s}.weight_scale_2", .{ pre, ei, proj }), entry(.f32, &.{}));
            try hb.map.put(mem, try std.fmt.allocPrint(mem, "{s}.{d}.{s}.input_scale", .{ pre, ei, proj }), entry(.f32, &.{}));
        };
        try hb.map.put(mem, "model.visual.blocks.0.attn.qkv.weight", entry(.bf16, &.{ 64, 32 }));
        try hb.map.put(mem, "mtp.layers.0.mlp.experts.gate_up_proj", entry(.bf16, &.{ 256, 1024, 256 }));
        const stats = try weights.admitLayout(a, &c, .conditional, hb.map, .safetensors, &p);
        try std.testing.expectEqual(sf.Format.nvfp4, stats.routed);
        try std.testing.expectEqual(weights.PackedPle.scaled_fp8, stats.packed_ple);
        try hb.map.put(mem, "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale", entry(.bf16, &.{ 512, 16 }));
        try std.testing.expectError(error.UnsupportedQwen4, weights.admitLayout(a, &c, .conditional, hb.map, .safetensors, &p));
        try std.testing.expectEqualStrings("model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale", p.name());
    }

    // 2. Block-FP8 [128, 128] experts (F32 weight_scale_inv) + F32 0-D PLE scale + BF16 dense/shared.
    {
        var p: cfg.Problem = .{};
        var c = try cfg.parse(a, try smallMoeConfig(mem, try fp8QuantJson(mem, 1)), &p);
        defer c.deinit();
        var hb: HeaderBuilder = .{ .mem = mem, .f32_ple_scale = true };
        try weights.walkLayout(&c, .conditional, .scaled_fp8, .safetensors, &hb, &p);
        for (0..c.experts) |ei| inline for (sf.projections, 0..) |proj, j| {
            const n = if (j == 2) c.hidden else c.intermediate;
            const k = if (j == 2) c.intermediate else c.hidden;
            try hb.map.put(mem, try std.fmt.allocPrint(mem, "{s}.{d}.{s}.weight", .{ pre, ei, proj }), entry(.f8_e4m3, &.{ n, k }));
            try hb.map.put(mem, try std.fmt.allocPrint(mem, "{s}.{d}.{s}.weight_scale_inv", .{ pre, ei, proj }), entry(.f32, &.{ n / 128, k / 128 }));
        };
        const stats = try weights.admitLayout(a, &c, .conditional, hb.map, .safetensors, &p);
        try std.testing.expectEqual(sf.Format.fp8_block128, stats.routed);
        try hb.map.put(mem, "model.language_model.layers.0.mlp.experts.0.down_proj.weight_scale_inv", entry(.f32, &.{ 2, 3 }));
        try std.testing.expectError(error.UnsupportedQwen4, weights.admitLayout(a, &c, .conditional, hb.map, .safetensors, &p));
        try std.testing.expectEqualStrings("model.language_model.layers.0.mlp.experts.0.down_proj.weight_scale_inv", p.name());
    }

    // 3. Official BF16 stacked experts (gate_up_proj + down_proj) + BF16 PLE shards without weight_scale.
    {
        var p: cfg.Problem = .{};
        var c = try cfg.parse(a, try smallMoeConfig(mem, null), &p);
        defer c.deinit();
        var hb: HeaderBuilder = .{ .mem = mem, .f32_ple_scale = false };
        try weights.walkLayout(&c, .conditional, .bf16, .safetensors, &hb, &p);
        try hb.map.put(mem, pre ++ ".gate_up_proj", entry(.bf16, &.{ 256, 1024, 256 }));
        try hb.map.put(mem, pre ++ ".down_proj", entry(.bf16, &.{ 256, 256, 512 }));
        const stats = try weights.admitLayout(a, &c, .conditional, hb.map, .safetensors, &p);
        try std.testing.expectEqual(sf.Format.bf16_stacked, stats.routed);
        try std.testing.expectEqual(weights.PackedPle.bf16, stats.packed_ple);
    }
}

const Recording = struct {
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

test "Qwen4 safetensors MoE: CPU-offloaded FP8 PLE with F32 scalar weight_scale decodes cleanly beside BF16 dense" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    const io = std.testing.io;
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, try smallMoeConfig(mem, null), &p);
    defer c.deinit();

    var items: std.ArrayList(fixture.Item) = .empty;
    const DenseSink = struct {
        mem: std.mem.Allocator,
        c: *const cfg.Config,
        items: *std.ArrayList(fixture.Item),
        pub fn take(s: *@This(), name: []const u8, w: weights.Want) !void {
            var count: usize = 1;
            for (w.shape.dims[0..w.shape.rank]) |d| count *= d;
            const is_matrix = w.role == .matrix or w.role == .embedding;
            if (w.role == .table_scale) {
                const raw = try s.mem.alloc(u8, 4);
                std.mem.writeInt(u32, raw[0..4], @bitCast(@as(f32, 0.5)), .little);
                try s.items.append(s.mem, .{ .name = try s.mem.dupe(u8, name), .shape = .{ .rank = 0 }, .dtype = "F32", .bytes = raw });
                return;
            }
            const elem: usize = if (w.role == .integer_vector) 8 else if (w.role == .fp8_table) 1 else 2;
            const bytes = try s.mem.alloc(u8, count * elem);
            @memset(bytes, 0);
            if (w.role == .fp8_table) {
                @memset(bytes, 0x38);
            } else if (w.role == .integer_vector) {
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
            }
            const key = try std.fmt.allocPrint(s.mem, "{s}{s}", .{ name, if (is_matrix) ".weight" else "" });
            const dt: []const u8 = if (w.role == .integer_vector) "I64" else if (w.role == .fp8_table) "F8_E4M3" else "BF16";
            try s.items.append(s.mem, .{ .name = key, .shape = w.shape, .dtype = dt, .bytes = bytes });
        }
    };
    var sink: DenseSink = .{ .mem = mem, .c = &c, .items = &items };
    try weights.walkLayout(&c, .conditional, .scaled_fp8, .safetensors, &sink, &p);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", mem);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = try fixture.image(mem, items.items, null) });
    var reader = try Reader.open(a, io, dir, &c, &p);
    defer reader.close();
    try std.testing.expectEqual(weights.PackedPle.scaled_fp8, reader.stats.packed_ple);
    var backend: Recording = .{};
    var placed = try Placed(Recording).open(a, &backend, &reader, &c, std.math.maxInt(u64), &p);
    defer placed.close() catch {};
    var row: [128]u16 = undefined;
    try placed.lookup("model.language_model.layers.0.ple.ple_embedding.ngram_embedding", 0, &row, &p);
    // FP8 E4M3 0x38 == 1.0 scaled by F32 0.5 == 0.5 -> BF16 0x3f00.
    try std.testing.expectEqual(@as(u16, 0x3f00), row[0]);
    try std.testing.expectEqual(@as(u16, 0x3f00), row[127]);
}

test "Qwen4 safetensors MoE: CUDA routing plan layout and device byte formulas stay aligned and bounded" {
    const small = try cuda_sf.planLayout(16, 256, 1024);
    try std.testing.expect(!small.wide);
    try std.testing.expectEqual(@as(usize, 0), small.members);
    try std.testing.expect(small.items % 16 == 0 and small.counts % 16 == 0 and small.total % 16 == 0);
    try std.testing.expect(small.items >= 16 * 8 * 4);
    const wide = try cuda_sf.planLayout(256, 256, 1024);
    try std.testing.expect(wide.wide);
    try std.testing.expect(wide.rank % 16 == 0 and wide.hist % 16 == 0 and wide.hist > wide.rank);
    try std.testing.expect(wide.total >= wide.hist + 2 * 256 * 4);
    try std.testing.expectError(error.Qwen4RouterShape, cuda_sf.planLayout(0, 256, 1024));
}
