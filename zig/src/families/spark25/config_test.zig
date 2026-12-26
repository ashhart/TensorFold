//! Spark 2.5 config admission: fixture snapshots, field mutations, refusal parity and planted controls.
const std = @import("std");
const cfg = @import("config.zig");
const fields = @import("config_fields");
const eos_ids = @import("checkpoint_eos");
const t = std.testing;

const fixture = @embedFile("fixtures/config.json");

const stripped_tables =
    \\,
    \\  "quantization": {
    \\    "group_size": 64,
    \\    "bits": 8,
    \\    "mode": "affine"
    \\  },
    \\  "quantization_config": {
    \\    "group_size": 64,
    \\    "bits": 8,
    \\    "mode": "affine"
    \\  }
    \\}
;

fn edited(a: std.mem.Allocator, base: []const u8, from: []const u8, to: []const u8) ![]u8 {
    if (std.mem.indexOf(u8, base, from) == null) return error.EditMatchedNothing;
    return std.mem.replaceOwned(u8, a, base, from, to);
}

fn expectRefused(doc: []const u8, want: cfg.Error, part: []const u8) !void {
    var p: cfg.Problem = .{};
    if (cfg.parseWhy(t.allocator, doc, &p)) |_| return error.ExpectedRefusal else |e| {
        try t.expectEqual(want, e);
        if (std.mem.indexOf(u8, p.text(), part) == null) {
            std.debug.print("refusal {t} has problem \"{s}\", missing \"{s}\"\n", .{ e, p.text(), part });
            return error.ProblemMissingPart;
        }
    }
}

fn expectOk(doc: []const u8) !cfg.Config {
    var p: cfg.Problem = .{};
    return cfg.parseWhy(t.allocator, doc, &p);
}

fn expectRefusedText(doc: []const u8, want: cfg.Error, text: []const u8) !void {
    var p: cfg.Problem = .{};
    if (cfg.parseWhy(t.allocator, doc, &p)) |_| return error.ExpectedRefusal else |e| {
        try t.expectEqual(want, e);
        if (!std.mem.eql(u8, p.text(), text)) {
            std.debug.print("refusal {t} has problem \"{s}\", want \"{s}\"\n", .{ e, p.text(), text });
            return error.ProblemTextDiffers;
        }
    }
}

fn eosDoc(a: std.mem.Allocator, form: []const u8) ![]u8 {
    return edited(a, fixture, "  \"eos_token_id\": 1,", try std.fmt.allocPrint(a, "  \"eos_token_id\": {s},", .{form}));
}

test "Spark 2.5 fixture snapshots keep the 8-bit and bf16 release configs" {
    const c = try expectOk(fixture);
    try t.expectEqual(cfg.spark4b, c.geo);
    try t.expectEqual(@as(u8, 8), c.bits);
    try t.expectEqual(@as(usize, 1 << 20), c.context);
    try t.expectEqual(@as([4]u32, .{ 1, 0, 0, 0 }), c.eos);
    try t.expectEqual(@as(usize, 1), c.eos_count);

    const stripped = try edited(t.allocator, fixture, stripped_tables, "\n}");
    defer t.allocator.free(stripped);
    const bf = try expectOk(stripped);
    try t.expectEqual(cfg.bf16, bf.bits);
    try t.expectEqual(@as(usize, 1 << 20), bf.context);
    try t.expectEqual(@as(usize, 1), bf.eos_count);
    try t.expectEqualSlices(u32, &.{1}, bf.eos[0..bf.eos_count]);
}

test "Spark 2.5 EOS snapshots preserve nesting, duplicates, first four slots and overflow" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cases = [_]struct { form: []const u8, eos: [4]u32, count: usize }{
        .{ .form = "1", .eos = .{ 1, 0, 0, 0 }, .count = 1 },
        .{ .form = "[5]", .eos = .{ 5, 0, 0, 0 }, .count = 1 },
        .{ .form = "[1,2,3,4]", .eos = .{ 1, 2, 3, 4 }, .count = 4 },
        .{ .form = "[1,1,2,3,4]", .eos = .{ 1, 1, 2, 3 }, .count = 4 },
        .{ .form = "[1,2,3,4,5]", .eos = .{ 1, 2, 3, 4 }, .count = 4 },
        .{ .form = "[[1,2],3,4,5]", .eos = .{ 1, 2, 3, 4 }, .count = 4 },
        .{ .form = "[[1,2]]", .eos = .{ 1, 2, 0, 0 }, .count = 2 },
        .{ .form = "[1,2,3,4,5,6,7,8]", .eos = .{ 1, 2, 3, 4 }, .count = 4 },
    };
    for (cases) |case| {
        const c = try expectOk(try eosDoc(a, case.form));
        try t.expectEqual(case.eos, c.eos);
        try t.expectEqual(case.count, c.eos_count);
    }
}

test "Spark 2.5 EOS refusals and root-only precedence keep baseline codes" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{ "null", "[]", "true", "1.0", "\"1\"", "-1", "131072", "4294967296", "99999999999999999999", "{}", "[1,null]", "[1,true]", "[[1,2,null]]", "[1,2,3,4,-1]", "[1,2,3,4,131072]", "[1,2,3,4,1.0]", "[1,2,3,4,null]" }) |form| {
        try expectRefused(try eosDoc(a, form), error.BadSparkEos, "eos_token_id");
    }
    const no_eos = try edited(a, fixture, "  \"eos_token_id\": 1,\n", "");
    try expectRefused(no_eos, error.BadSparkConfig, "config.json: eos_token_id is missing");
    const nested_only = try edited(a, no_eos, "  \"model_type\": \"spark2_5\",", "  \"model_type\": \"spark2_5\",\n  \"text_config\": { \"eos_token_id\": 7 },");
    try expectRefused(nested_only, error.BadSparkConfig, "config.json: eos_token_id is missing");
    const both = try edited(a, fixture, "  \"eos_token_id\": 1,", "  \"eos_token_id\": 1,\n  \"text_config\": { \"eos_token_id\": 7 },");
    const c = try expectOk(both);
    try t.expectEqualSlices(u32, &.{1}, c.eos[0..c.eos_count]);
}

test "Spark 2.5 geometry, rotary, quantization and context mutations keep codes with field diagnostics" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cases = [_]struct { from: []const u8, to: []const u8, err: cfg.Error, part: []const u8 }{
        .{ .from = "  \"hidden_size\": 2560,", .to = "", .err = error.BadSparkConfig, .part = "config.json: hidden_size is missing" },
        .{ .from = "  \"hidden_size\": 2560,", .to = "  \"hidden_size\": 5120,", .err = error.UnsupportedSparkGeometry, .part = "config.json: hidden_size" },
        .{ .from = "  \"hidden_size\": 2560,", .to = "  \"hidden_size\": 2560.0,", .err = error.BadSparkConfig, .part = "config.json: hidden_size is a float, not an integer" },
        .{ .from = "  \"hidden_size\": 2560,", .to = "  \"hidden_size\": \"2560\",", .err = error.BadSparkConfig, .part = "config.json: hidden_size is a string, not an integer" },
        .{ .from = "  \"hidden_size\": 2560,", .to = "  \"hidden_size\": true,", .err = error.BadSparkConfig, .part = "config.json: hidden_size is a bool, not an integer" },
        .{ .from = "  \"hidden_size\": 2560,", .to = "  \"hidden_size\": null,", .err = error.BadSparkConfig, .part = "config.json: hidden_size is null, not an integer" },
        .{ .from = "  \"hidden_size\": 2560,", .to = "  \"hidden_size\": 99999999999999999999,", .err = error.BadSparkConfig, .part = "config.json: hidden_size is a number past 64 bits, not an integer" },
        .{ .from = "  \"hidden_size\": 2560,", .to = "  \"hidden_size\": -5,", .err = error.UnsupportedSparkGeometry, .part = "config.json: hidden_size is -5" },
        .{ .from = "  \"vocab_size\": 131072,", .to = "  \"vocab_size\": 131073,", .err = error.UnsupportedSparkGeometry, .part = "config.json: vocab_size" },
        .{ .from = "  \"num_hidden_layers\": 36,", .to = "  \"num_hidden_layers\": 35,", .err = error.UnsupportedSparkGeometry, .part = "config.json: num_hidden_layers" },
        .{ .from = "  \"intermediate_size\": 10240,", .to = "  \"intermediate_size\": 10241,", .err = error.UnsupportedSparkGeometry, .part = "config.json: intermediate_size" },
        .{ .from = "  \"num_attention_heads\": 16,", .to = "  \"num_attention_heads\": 15,", .err = error.UnsupportedSparkGeometry, .part = "config.json: num_attention_heads" },
        .{ .from = "  \"num_key_value_heads\": 4,", .to = "  \"num_key_value_heads\": 3,", .err = error.UnsupportedSparkGeometry, .part = "config.json: num_key_value_heads" },
        .{ .from = "  \"head_dim\": 256,", .to = "  \"head_dim\": 128,", .err = error.UnsupportedSparkGeometry, .part = "config.json: head_dim" },
        .{ .from = "  \"sliding_window\": 512,", .to = "  \"sliding_window\": 1024,", .err = error.UnsupportedSparkGeometry, .part = "config.json: sliding_window" },
        .{ .from = "  \"rms_norm_eps\": 1e-06,", .to = "", .err = error.BadSparkConfig, .part = "config.json: rms_norm_eps is missing" },
        .{ .from = "  \"rms_norm_eps\": 1e-06,", .to = "  \"rms_norm_eps\": \"1e-06\",", .err = error.BadSparkConfig, .part = "config.json: rms_norm_eps is a string, not a number" },
        .{ .from = "  \"rms_norm_eps\": 1e-06,", .to = "  \"rms_norm_eps\": 1e-05,", .err = error.UnsupportedSparkGeometry, .part = "config.json: rms_norm_eps" },
        .{ .from = "  \"hidden_act\": \"gelu\",", .to = "  \"hidden_act\": \"silu\",", .err = error.UnsupportedSparkGeometry, .part = "hidden_act" },
        .{ .from = "  \"hidden_act\": \"gelu\",", .to = "  \"hidden_act\": \"gelu_pytorch_tanh\",", .err = error.UnsupportedSparkGeometry, .part = "hidden_act must be \"gelu\"" },
        .{ .from = "  \"hidden_act\": \"gelu\",", .to = "  \"hidden_act\": \"gelu_python\",", .err = error.UnsupportedSparkGeometry, .part = "hidden_act must be \"gelu\"" },
        .{ .from = "  \"hidden_act\": \"gelu\",", .to = "  \"hidden_act\": \"gelu_new\",", .err = error.UnsupportedSparkGeometry, .part = "hidden_act must be \"gelu\"" },
        .{ .from = "  \"hidden_act\": \"gelu\",", .to = "  \"hidden_act\": \"GELU\",", .err = error.UnsupportedSparkGeometry, .part = "hidden_act must be \"gelu\"" },
        .{ .from = "  \"hidden_act\": \"gelu\",", .to = "  \"hidden_act\": 5,", .err = error.UnsupportedSparkGeometry, .part = "hidden_act" },
        .{ .from = "  \"hidden_act\": \"gelu\",", .to = "", .err = error.UnsupportedSparkGeometry, .part = "config.json: hidden_act is missing" },
        .{ .from = "  \"gate_attn_act_mode\": \"sigmoid\",", .to = "  \"gate_attn_act_mode\": \"tanh\",", .err = error.UnsupportedSparkGeometry, .part = "gate_attn_act_mode" },
        .{ .from = "  \"gate_attn_act_mode\": \"sigmoid\",", .to = "", .err = error.UnsupportedSparkGeometry, .part = "config.json: gate_attn_act_mode is missing" },
        .{ .from = "  \"model_type\": \"spark2_5\",", .to = "  \"model_type\": \"spark3\",", .err = error.BadSparkConfig, .part = "model_type" },
        .{ .from = "  \"model_type\": \"spark2_5\",", .to = "  \"model_type\": 5,", .err = error.BadSparkConfig, .part = "model_type" },
        .{ .from = "  \"model_type\": \"spark2_5\",", .to = "", .err = error.BadSparkConfig, .part = "config.json: model_type is missing" },
        .{ .from = "  \"layer_types\": [", .to = "  \"layer_types\": 5,\n  \"tmp\": [", .err = error.UnsupportedSparkGeometry, .part = "layer_types" },
        .{ .from = "    \"sliding_attention\",\n    \"sliding_attention\",\n    \"sliding_attention\",\n    \"full_attention\",", .to = "    \"linear_attention\",\n    \"sliding_attention\",\n    \"sliding_attention\",\n    \"full_attention\",", .err = error.UnsupportedSparkGeometry, .part = "layer_types[0]" },
        .{ .from = "  \"rope_parameters\": {", .to = "  \"rope_parameters\": 5,\n  \"tmp_rope\": {", .err = error.BadSparkConfig, .part = "rope_parameters" },
        .{ .from = "  \"rope_parameters\": {\n    \"full_attention\": {\n      \"partial_rotary_factor\": 0.25,\n      \"rope_theta\": 5000000\n    },\n    \"sliding_attention\": {\n      \"partial_rotary_factor\": 1.0,\n      \"rope_theta\": 10000\n    }\n  },\n", .to = "", .err = error.BadSparkConfig, .part = "rope_parameters is missing" },
        .{ .from = "    \"sliding_attention\": {\n      \"partial_rotary_factor\": 1.0,", .to = "    \"sliding_x\": {\n      \"partial_rotary_factor\": 1.0,", .err = error.BadSparkConfig, .part = "sliding_attention is missing" },
        .{ .from = "      \"partial_rotary_factor\": 0.25,\n      \"rope_theta\": 5000000", .to = "      \"partial_rotary_factor\": 0.25", .err = error.BadSparkConfig, .part = "config.json rope_parameters.full_attention: rope_theta is missing" },
        .{ .from = "    \"full_attention\": {\n      \"partial_rotary_factor\": 0.25,\n      \"rope_theta\": 5000000\n    },", .to = "    \"full_attention\": {\n      \"rope_theta\": 5000000\n    },", .err = error.BadSparkConfig, .part = "full_attention: partial_rotary_factor is missing" },
        .{ .from = "    \"full_attention\": {\n      \"partial_rotary_factor\": 0.25,", .to = "    \"full_attention\": {\n      \"rope_type\": null,\n      \"partial_rotary_factor\": 0.25,", .err = error.UnsupportedSparkRotary, .part = "rope_type" },
        .{ .from = "      \"rope_theta\": 10000", .to = "      \"rope_theta\": 1000", .err = error.UnsupportedSparkRotary, .part = "config.json rope_parameters.sliding_attention: rope_theta" },
        .{ .from = "      \"rope_theta\": 5000000", .to = "      \"rope_theta\": \"5000000\"", .err = error.BadSparkConfig, .part = "rope_theta is a string, not a number" },
        .{ .from = "      \"partial_rotary_factor\": 0.25", .to = "      \"partial_rotary_factor\": 0.5", .err = error.UnsupportedSparkRotary, .part = "full_attention: partial_rotary_factor" },
        .{ .from = "  \"quantization\": {\n    \"group_size\": 64,\n    \"bits\": 8,\n    \"mode\": \"affine\"\n  },", .to = "  \"quantization\": {\n    \"bits\": 8,\n    \"mode\": \"affine\"\n  },", .err = error.BadSparkConfig, .part = "config.json quantization: group_size is missing" },
        .{ .from = "  \"quantization\": {\n    \"group_size\": 64,\n    \"bits\": 8,\n    \"mode\": \"affine\"\n  },", .to = "  \"quantization\": {\n    \"group_size\": 64,\n    \"mode\": \"affine\"\n  },", .err = error.BadSparkConfig, .part = "config.json quantization: bits is missing" },
        .{ .from = "  \"quantization\": {\n    \"group_size\": 64,\n    \"bits\": 8,\n    \"mode\": \"affine\"\n  },", .to = "  \"quantization\": null,", .err = error.BadSparkConfig, .part = "config.json quantization is not an object" },
        .{ .from = "  \"quantization_config\": {", .to = "  \"quantization_config\": 5,\n  \"tmp_qc\": {", .err = error.BadSparkConfig, .part = "config.json quantization_config is not an object" },
        .{ .from = "    \"group_size\": 64,", .to = "    \"group_size\": 32,", .err = error.UnsupportedSparkQuantization, .part = "quantization: group_size" },
        .{ .from = "    \"bits\": 8,", .to = "    \"bits\": 7,", .err = error.UnsupportedSparkQuantization, .part = "quantization: bits" },
        .{ .from = "    \"bits\": 8,", .to = "    \"bits\": \"8\",", .err = error.BadSparkConfig, .part = "config.json quantization: bits is a string, not an integer" },
        .{ .from = "    \"mode\": \"affine\"\n  },\n  \"quantization_config\": {", .to = "    \"mode\": null\n  },\n  \"quantization_config\": {", .err = error.UnsupportedSparkQuantization, .part = "quantization: mode" },
        .{ .from = "  \"quantization\": {\n    \"group_size\": 64,\n    \"bits\": 8,\n    \"mode\": \"affine\"\n  },", .to = "  \"quantization\": {\n    \"group_size\": 64,\n    \"bits\": 8,\n    \"mode\": \"affine\",\n    \"extra\": 1\n  },", .err = error.UnsupportedSparkQuantization, .part = "extra" },
        .{ .from = "  \"quantization_config\": {\n    \"group_size\": 64,\n    \"bits\": 8,", .to = "  \"quantization_config\": {\n    \"group_size\": 64,\n    \"bits\": 4,", .err = error.UnsupportedSparkQuantization, .part = "quantization_config disagrees with quantization" },
        .{ .from = "  \"max_position_embeddings\": 1048576,", .to = "", .err = error.BadSparkConfig, .part = "config.json: max_position_embeddings is missing" },
        .{ .from = "  \"max_position_embeddings\": 1048576,", .to = "  \"max_position_embeddings\": 0,", .err = error.BadSparkContext, .part = "config.json: max_position_embeddings" },
        .{ .from = "  \"max_position_embeddings\": 1048576,", .to = "  \"max_position_embeddings\": -1,", .err = error.BadSparkContext, .part = "config.json: max_position_embeddings" },
        .{ .from = "  \"max_position_embeddings\": 1048576,", .to = "  \"max_position_embeddings\": 1048577,", .err = error.BadSparkContext, .part = "config.json: max_position_embeddings" },
        .{ .from = "  \"max_position_embeddings\": 1048576,", .to = "  \"max_position_embeddings\": 1.0,", .err = error.BadSparkConfig, .part = "max_position_embeddings is a float, not an integer" },
    };
    for (cases) |case| {
        const doc = try edited(a, fixture, case.from, case.to);
        try expectRefused(doc, case.err, case.part);
    }
}

test "Spark 2.5 flags keep baseline malformed tolerance and refusal order" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{ "1", "0", "null", "\"true\"", "[]", "{}" }) |form| {
        const doc = try edited(a, fixture, "  \"attention_bias\": false,", try std.fmt.allocPrint(a, "  \"attention_bias\": {s},", .{form}));
        const c = try expectOk(doc);
        try t.expectEqual(@as(u8, 8), c.bits);
    }
    const missing_bias = try edited(a, fixture, "  \"attention_bias\": false,\n", "");
    _ = try expectOk(missing_bias);
    for ([_][]const u8{ "1", "null", "\"true\"" }) |form| {
        const doc = try edited(a, fixture, "  \"mlp_bias\": false,", try std.fmt.allocPrint(a, "  \"mlp_bias\": {s},", .{form}));
        _ = try expectOk(doc);
    }
    try expectRefused(try edited(a, fixture, "  \"attention_bias\": false,", "  \"attention_bias\": true,"), error.UnsupportedSparkGeometry, "attention_bias");
    try expectRefused(try edited(a, fixture, "  \"mlp_bias\": false,", "  \"mlp_bias\": true,"), error.UnsupportedSparkGeometry, "mlp_bias");
    for ([_][]const u8{ "false", "1", "null", "\"true\"", "MISSING" }) |form| {
        const doc = if (std.mem.eql(u8, form, "MISSING"))
            try edited(a, fixture, "  \"headwise_attn_output_gate\": true,\n", "")
        else
            try edited(a, fixture, "  \"headwise_attn_output_gate\": true,", try std.fmt.allocPrint(a, "  \"headwise_attn_output_gate\": {s},", .{form}));
        try expectRefused(doc, error.UnsupportedSparkGeometry, "headwise_attn_output_gate");
    }
    for ([_][]const u8{ "false", "1", "null", "\"true\"", "MISSING" }) |form| {
        const doc = if (std.mem.eql(u8, form, "MISSING"))
            try edited(a, fixture, "  \"tie_word_embeddings\": true,\n", "")
        else
            try edited(a, fixture, "  \"tie_word_embeddings\": true,", try std.fmt.allocPrint(a, "  \"tie_word_embeddings\": {s},", .{form}));
        try expectRefused(doc, error.UnsupportedSparkGeometry, "tie_word_embeddings");
    }
}

test "Spark 2.5 error precedence matches baseline characterization" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const bad_model = try edited(a, fixture, "  \"model_type\": \"spark2_5\",", "  \"model_type\": \"spark3\",");
    try expectRefused(try edited(a, bad_model, "  \"attention_bias\": false,", "  \"attention_bias\": true,"), error.BadSparkConfig, "model_type");
    try expectRefused(try edited(a, try edited(a, fixture, "  \"attention_bias\": false,", "  \"attention_bias\": true,"), "  \"hidden_size\": 2560,\n", ""), error.UnsupportedSparkGeometry, "attention_bias");
    try expectRefused(try edited(a, try edited(a, fixture, "  \"hidden_size\": 2560,", "  \"hidden_size\": 5120,"), "  \"rms_norm_eps\": 1e-06,", "  \"rms_norm_eps\": \"bad\","), error.UnsupportedSparkGeometry, "hidden_size");
    try expectRefused(try edited(a, try edited(a, fixture, "  \"hidden_size\": 2560,\n", ""), "  \"rms_norm_eps\": 1e-06,\n", ""), error.BadSparkConfig, "config.json: hidden_size is missing");
    try expectRefused(try edited(a, try edited(a, fixture, "  \"rms_norm_eps\": 1e-06,", "  \"rms_norm_eps\": 1e-05,"), "    \"sliding_attention\",\n    \"sliding_attention\",\n    \"sliding_attention\",\n    \"full_attention\",", "    \"linear_attention\",\n    \"sliding_attention\",\n    \"sliding_attention\",\n    \"full_attention\","), error.UnsupportedSparkGeometry, "rms_norm_eps");
    try expectRefused(try edited(a, try edited(a, fixture, "      \"rope_theta\": 10000", "      \"rope_theta\": 1000"), "    \"sliding_attention\",\n    \"sliding_attention\",\n    \"sliding_attention\",\n    \"full_attention\",", "    \"linear_attention\",\n    \"sliding_attention\",\n    \"sliding_attention\",\n    \"full_attention\","), error.UnsupportedSparkGeometry, "layer_types[0]");
    try expectRefused(try edited(a, try edited(a, fixture, "  \"quantization\": {\n    \"group_size\": 64,\n    \"bits\": 8,\n    \"mode\": \"affine\"\n  },", "  \"quantization\": 5,"), "  \"max_position_embeddings\": 1048576,", "  \"max_position_embeddings\": 0,"), error.BadSparkConfig, "quantization is not an object");
    try expectRefused(try edited(a, try edited(a, fixture, "  \"max_position_embeddings\": 1048576,", "  \"max_position_embeddings\": 0,"), "  \"eos_token_id\": 1,", "  \"eos_token_id\": true,"), error.BadSparkContext, "max_position_embeddings");
    try expectRefused(try edited(a, try edited(a, fixture, "  \"max_position_embeddings\": 1048576,", "  \"max_position_embeddings\": 0,"), "  \"eos_token_id\": 1,\n", ""), error.BadSparkContext, "max_position_embeddings");
    try expectRefused(try edited(a, try edited(a, fixture, "    \"bits\": 8,", "    \"bits\": 7,"), "  \"eos_token_id\": 1,", "  \"eos_token_id\": [],"), error.UnsupportedSparkQuantization, "quantization: bits");
    try expectRefused(try edited(a, try edited(a, fixture, "      \"rope_theta\": 10000", "      \"rope_theta\": 1000"), "  \"eos_token_id\": 1,", "  \"eos_token_id\": true,"), error.UnsupportedSparkRotary, "rope_theta");
    try expectRefused(try edited(a, fixture, "  \"eos_token_id\": 1,\n", ""), error.BadSparkConfig, "config.json: eos_token_id is missing");
}

test "Spark 2.5 planted controls differ from the preserved reader" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const no_eos = try edited(a, fixture, "  \"eos_token_id\": 1,\n", "");
    const nested_only = try edited(a, no_eos, "  \"model_type\": \"spark2_5\",", "  \"model_type\": \"spark2_5\",\n  \"text_config\": { \"eos_token_id\": 7 },");
    const parsed = try std.json.parseFromSlice(std.json.Value, a, nested_only, .{});
    const text = parsed.value.object.get("text_config").?;
    var control: [4]u32 = undefined;
    const fallback = try eos_ids.collect(&control, eos_ids.spark25, parsed.value, text, .null, cfg.vocab);
    try t.expectEqualSlices(u32, &.{7}, fallback);
    try expectRefused(nested_only, error.BadSparkConfig, "config.json: eos_token_id is missing");

    const dedupe_policy: eos_ids.Policy = .{ .nested = true, .max = 4, .required = true, .dedupe = true, .overflow = false, .nulls = false };
    const overflow_policy: eos_ids.Policy = .{ .nested = true, .max = 4, .required = true, .dedupe = false, .overflow = true, .nulls = false };
    const nulls_policy: eos_ids.Policy = .{ .nested = true, .max = 4, .required = true, .dedupe = false, .overflow = false, .nulls = true };
    const dup_doc = try eosDoc(a, "[1,1,2]");
    const overflow_doc = try eosDoc(a, "[1,2,3,4,5]");
    const null_doc = try eosDoc(a, "[1,null]");
    const dup_parsed = try std.json.parseFromSlice(std.json.Value, a, dup_doc, .{});
    const overflow_parsed = try std.json.parseFromSlice(std.json.Value, a, overflow_doc, .{});
    const null_parsed = try std.json.parseFromSlice(std.json.Value, a, null_doc, .{});
    try t.expectEqualSlices(u32, &.{ 1, 2 }, try eos_ids.collect(&control, dedupe_policy, dup_parsed.value, .null, .null, cfg.vocab));
    try t.expectEqualSlices(u32, &.{ 1, 2, 3, 4 }, try eos_ids.collect(&control, nulls_policy, overflow_parsed.value, .null, .null, cfg.vocab));
    try t.expectEqualSlices(u32, &.{1}, try eos_ids.collect(&control, nulls_policy, null_parsed.value, .null, .null, cfg.vocab));
    try t.expectError(error.TooManyEos, eos_ids.collect(&control, overflow_policy, overflow_parsed.value, .null, .null, cfg.vocab));
    const kept = try expectOk(dup_doc);
    try t.expectEqualSlices(u32, &.{ 1, 1, 2 }, kept.eos[0..kept.eos_count]);
    const truncated = try expectOk(overflow_doc);
    try t.expectEqualSlices(u32, &.{ 1, 2, 3, 4 }, truncated.eos[0..truncated.eos_count]);
    try expectRefused(null_doc, error.BadSparkEos, "eos_token_id");

    const loose_bias = try edited(a, fixture, "  \"attention_bias\": false,", "  \"attention_bias\": 1,");
    const bias_parsed = try std.json.parseFromSlice(std.json.Value, a, loose_bias, .{});
    var problem: fields.Problem = .{};
    const r: fields.Reader = .{ .object = bias_parsed.value.object, .source = "config.json", .problem = &problem };
    try t.expectError(error.BadConfigField, r.optionalFlag("attention_bias", .refused));
    _ = try expectOk(loose_bias);
}

test "Spark 2.5 refuses an empty root eos_token_id beside a valid nested text_config without fallback" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{ "[]", "null" }) |empty| {
        const doc = try edited(a, fixture, "  \"eos_token_id\": 1,", try std.fmt.allocPrint(a, "  \"eos_token_id\": {s},\n  \"text_config\": {{ \"eos_token_id\": 7 }},", .{empty}));
        // baseline refusal with its exact diagnostic, even though the tower names a valid id
        try expectRefusedText(doc, error.BadSparkEos, "config.json: eos_token_id is invalid");
        try t.expectError(error.BadSparkEos, cfg.parse(t.allocator, doc));
        // collect would take 7 for an empty root; parse hands it no tower, and null fails in both
        const parsed = try std.json.parseFromSlice(std.json.Value, a, doc, .{});
        const text = parsed.value.object.get("text_config").?;
        var control: [4]u32 = undefined;
        if (std.mem.eql(u8, empty, "[]")) {
            try t.expectEqualSlices(u32, &.{7}, try eos_ids.collect(&control, eos_ids.spark25, parsed.value, text, .null, cfg.vocab));
        } else {
            try t.expectError(error.BadEosValue, eos_ids.collect(&control, eos_ids.spark25, parsed.value, text, .null, cfg.vocab));
        }
        // without the tower the empty root refuses the same way
        try expectRefusedText(try eosDoc(a, empty), error.BadSparkEos, "config.json: eos_token_id is invalid");
    }
}

test "Spark 2.5 refuses a nested invalid EOS tail after four valid ids without fallback" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{
        "[[1,2],[3,4],null]",
        "[[1,2],[3,4],-1]",
        "[[1,2],[3,4],131072]",
        "[[1,2],[3,4],true]",
        "[[1,2],[3,4],1.0]",
        "[1,2,3,[4,true]]",
        "[[1,2],[3,4],[5,null]]",
    }) |tail| {
        try expectRefusedText(try eosDoc(a, tail), error.BadSparkEos, "config.json: eos_token_id is invalid");
        // with a valid nested text_config alternative the invalid tail is still refused, not replaced by 7
        const doc = try edited(a, fixture, "  \"eos_token_id\": 1,", try std.fmt.allocPrint(a, "  \"eos_token_id\": {s},\n  \"text_config\": {{ \"eos_token_id\": 7 }},", .{tail}));
        try expectRefusedText(doc, error.BadSparkEos, "config.json: eos_token_id is invalid");
        try t.expectError(error.BadSparkEos, cfg.parse(t.allocator, doc));
    }
    // without the invalid tail the nested overflow is validated then dropped and the root's first four stay
    const ok = try edited(a, fixture, "  \"eos_token_id\": 1,", "  \"eos_token_id\": [[1,2],[3,4],[5]],\n  \"text_config\": { \"eos_token_id\": 7 },");
    const c = try expectOk(ok);
    try t.expectEqualSlices(u32, &.{ 1, 2, 3, 4 }, c.eos[0..c.eos_count]);
}

test "Spark 2.5 parseWhy writes the exact refusal text while parse and Config.read discard it" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cases = [_]struct { doc: []const u8, err: cfg.Error, text: []const u8 }{
        .{ .doc = try eosDoc(a, "[]"), .err = error.BadSparkEos, .text = "config.json: eos_token_id is invalid" },
        .{ .doc = try eosDoc(a, "[1,2,3,4,null]"), .err = error.BadSparkEos, .text = "config.json: eos_token_id is invalid" },
        .{ .doc = try edited(a, fixture, "  \"max_position_embeddings\": 1048576,", "  \"max_position_embeddings\": 0,"), .err = error.BadSparkContext, .text = "config.json: max_position_embeddings is 0, outside 1..1048576" },
        .{ .doc = try edited(a, fixture, "  \"hidden_size\": 2560,", "  \"hidden_size\": 5120,"), .err = error.UnsupportedSparkGeometry, .text = "config.json: hidden_size is 5120, expected 2560" },
        .{ .doc = try edited(a, fixture, "    \"bits\": 8,", "    \"bits\": 7,"), .err = error.UnsupportedSparkQuantization, .text = "config.json quantization: bits is 7, not a supported width" },
    };
    for (cases) |case| {
        var p: cfg.Problem = .{ .len = 4 };
        p.bytes[0] = 'x';
        try t.expectError(case.err, cfg.parseWhy(t.allocator, case.doc, &p));
        try t.expectEqualStrings(case.text, p.text());
        try t.expectError(case.err, cfg.parse(t.allocator, case.doc));
    }
    // a successful parse clears an earlier Problem; JSON syntax and duplicate-key errors return with it empty
    var p: cfg.Problem = .{};
    try t.expectError(error.BadSparkEos, cfg.parseWhy(t.allocator, cases[0].doc, &p));
    _ = try cfg.parseWhy(t.allocator, fixture, &p);
    try t.expectEqual(@as(usize, 0), p.text().len);
    for ([_][]const u8{ "{\"model_type\":", "{\"model_type\":\"spark2_5\",\"model_type\":\"spark2_5\"}" }) |raw| {
        var why: ?cfg.Error = null;
        if (cfg.parseWhy(t.allocator, raw, &p)) |_| return error.ExpectedRefusal else |e| why = e;
        var code: ?cfg.Error = null;
        if (cfg.parse(t.allocator, raw)) |_| return error.ExpectedRefusal else |e| code = e;
        try t.expectEqual(code, why);
        try t.expectEqual(@as(usize, 0), p.text().len);
    }
    // Config.read keeps the code only: the same refusal text is available just to parseWhy callers
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cases[0].doc });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    try t.expectError(error.BadSparkEos, cfg.Config.read(a, io, dir));
}
