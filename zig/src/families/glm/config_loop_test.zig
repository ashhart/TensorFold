//! GLM-5.4's config reader against the released config.json, and each altered field refused by its name.
const std = @import("std");
const t = std.testing;
const fields = @import("config_fields");
const loop = @import("config_loop.zig");
const config_dsa = @import("config_dsa.zig");
const Value = std.json.Value;

/// zai-org/GLM-5.4-BF16 at a546af7b525aac32187222e5fcff6a67ed960a08, config.json as stored.
const released = @embedFile("glm54_config_fixture.json");
const released_sha256 = "ba027299a802475dab5c850239736383e191098fe92ab003166aa18e67ea8ff0";

test "GLM-5.4 config: the released file parses to full GLM-5.3's layers in 106 runs" {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(released, &digest, .{});
    try t.expectEqualStrings(released_sha256, &std.fmt.bytesToHex(digest, .lower));
    var problem: fields.Problem = .{};
    const c = try loop.parse(t.allocator, released, &problem);
    try t.expectEqual(loop.Loop{ .prelude = 26, .body = 28, .coda = 24 }, c.loop);
    try t.expectEqual(@as(u32, 106), c.loop.runs());
    const full = try config_dsa.dsaConfig(t.allocator, 78, 3, 256, 154880);
    defer t.allocator.free(full);
    var want = try config_dsa.parse(t.allocator, full);
    want.eos = .{ 154820, 154827, 154829 }; // dsaConfig writes one id of its own
    want.eos_n = 3;
    want.exl3 = false; // and an EXL3 block, where the release stores bf16
    want.head_unit = c.head_unit;
    want.loop = c.loop;
    try t.expectEqualDeep(want, c);
    for ([_][]const u8{ "mxfp8", "fitq" }, [_]bool{ true, false }) |method, mxfp8| {
        const text = try std.fmt.allocPrint(t.allocator, "{{\"quantization_config\": {{\"quant_method\": \"{s}\"}}, {s}", .{ method, std.mem.trimStart(u8, released, "{ \n") });
        defer t.allocator.free(text);
        try t.expectEqual(mxfp8, (try loop.parse(t.allocator, text, &problem)).loop.mxfp8);
    }
}

test "GLM-5.4 config: the runs visit the prelude once, the loop twice and the coda once, in order" {
    const l: loop.Loop = .{ .prelude = 26, .body = 28, .coda = 24 };
    var seen: [78]u8 = @splat(0);
    for (0..l.runs()) |i| seen[l.layerOf(@intCast(i))] += 1;
    for (seen, 0..) |n, i| try t.expectEqual(@as(u8, if (i >= 26 and i < 54) 2 else 1), n);
    for ([_][2]u32{ .{ 0, 0 }, .{ 25, 25 }, .{ 26, 26 }, .{ 53, 53 }, .{ 54, 26 }, .{ 81, 53 }, .{ 82, 54 }, .{ 105, 77 } }) |p|
        try t.expectEqual(p[1], l.layerOf(p[0]));
}

/// The released config with `path`'s value replaced by the JSON text `with`, or removed when null.
fn altered(a: std.mem.Allocator, path: []const []const u8, with: ?[]const u8) ![]u8 {
    var root = try std.json.parseFromSliceLeaky(Value, a, released, .{});
    var at: *Value = &root;
    for (path[0 .. path.len - 1]) |k| at = at.object.getPtr(k) orelse return error.NoSuchField;
    const key = path[path.len - 1];
    if (!at.object.contains(key)) return error.NoSuchField; // a renamed field would make its case vacuous
    if (with) |text| {
        at.object.getPtr(key).?.* = try std.json.parseFromSliceLeaky(Value, a, text, .{});
    } else _ = at.object.orderedRemove(key);
    return std.json.Stringify.valueAlloc(a, root, .{});
}

fn refused(path: []const []const u8, with: ?[]const u8) !void {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const json = try altered(arena.allocator(), path, with);
    var problem: fields.Problem = .{};
    if (loop.parse(t.allocator, json, &problem)) |_| {
        std.debug.print("accepted {s} = {s}\n", .{ path[path.len - 1], with orelse "(removed)" });
        return error.Accepted;
    } else |err| try t.expectEqual(error.BadConfigField, err);
    if (std.mem.indexOf(u8, problem.text(), path[path.len - 1]) == null) {
        std.debug.print("{s} is not named in: {s}\n", .{ path[path.len - 1], problem.text() });
        return error.FieldNotNamed;
    }
}

test "GLM-5.4 config: every field read is refused by name when it is missing or of another type" {
    const text = [_][]const u8{
        "model_type",            "dtype",               "hidden_act",            "scoring_func",             "topk_method",         "moe_router_dtype",
        "hidden_size",           "intermediate_size",   "moe_intermediate_size", "num_attention_heads",      "num_key_value_heads", "qk_head_dim",
        "qk_nope_head_dim",      "qk_rope_head_dim",    "v_head_dim",            "q_lora_rank",              "kv_lora_rank",        "index_n_heads",
        "index_head_dim",        "index_topk",          "num_experts_per_tok",   "n_shared_experts",         "n_group",             "topk_group",
        "loop_cycles",           "loop_swa_window",     "rope_interleave",       "indexer_rope_interleave",  "norm_topk_prob",      "index_share_for_mtp_iteration",
        "attention_bias",        "tie_word_embeddings", "rms_norm_eps",          "routed_scaling_factor",    "rope_parameters",     "num_hidden_layers",
        "first_k_dense_replace", "n_routed_experts",    "vocab_size",            "num_nextn_predict_layers", "eos_token_id",        "max_position_embeddings",
        "loop_prelude_layers",   "loop_layers",         "loop_coda_layers",      "layer_types",              "mlp_layer_types",     "indexer_types",
    };
    for (text) |k| for ([_]?[]const u8{ null, "null", "{}" }) |with| {
        if (with != null and std.mem.eql(u8, k, "rope_parameters") and with.?[0] == '{') continue; // an object: its own fields refuse
        try refused(&.{ "text_config", k }, with);
    };
    for ([_][]const u8{ "rope_type", "rope_theta", "partial_rotary_factor", "mrope_section" }) |k| for ([_]?[]const u8{ null, "null" }) |with| try refused(&.{ "text_config", "rope_parameters", k }, with);
    const vision = [_][]const u8{ "model_type", "hidden_act", "depth", "hidden_size", "intermediate_size", "num_heads", "patch_size", "spatial_merge_size", "temporal_patch_size", "in_channels", "image_size", "out_hidden_size", "projection_intermediate_size", "attention_bias" };
    for (vision) |k| for ([_]?[]const u8{ null, "null" }) |with| try refused(&.{ "vision_config", k }, with);
    for ([_][]const u8{ "model_type", "tie_word_embeddings", "text_config", "vision_config" }) |k| for ([_]?[]const u8{ null, "null" }) |with| try refused(&.{k}, with);
}

test "GLM-5.4 config: a value the layers, the loop or the tower do not take is refused by name" {
    const Case = struct { []const []const u8, []const u8 };
    const cases = [_]Case{
        .{ &.{"model_type"}, "\"glm_moe_dsa\"" },
        .{ &.{"tie_word_embeddings"}, "true" },
        .{ &.{ "text_config", "hidden_size" }, "4096" },
        .{ &.{ "text_config", "qk_nope_head_dim" }, "256" },
        .{ &.{ "text_config", "index_topk" }, "1024" },
        .{ &.{ "text_config", "n_group" }, "2" },
        .{ &.{ "text_config", "loop_cycles" }, "1" },
        .{ &.{ "text_config", "loop_cycles" }, "3" },
        .{ &.{ "text_config", "loop_swa_window" }, "256" },
        .{ &.{ "text_config", "loop_layers" }, "29" }, // 26 + 29 + 24 is not 78
        .{ &.{ "text_config", "loop_layers" }, "0" },
        .{ &.{ "text_config", "loop_coda_layers" }, "0" },
        .{ &.{ "text_config", "loop_prelude_layers" }, "-1" },
        .{ &.{ "text_config", "loop_prelude_layers" }, "4294967296" },
        .{ &.{ "text_config", "num_hidden_layers" }, "79" },
        .{ &.{ "text_config", "first_k_dense_replace" }, "79" },
        .{ &.{ "text_config", "mlp_layer_types" }, "[]" },
        .{ &.{ "text_config", "n_routed_experts" }, "257" },
        .{ &.{ "text_config", "n_routed_experts" }, "7" },
        .{ &.{ "text_config", "num_nextn_predict_layers" }, "2" },
        .{ &.{ "text_config", "vocab_size" }, "154881" },
        .{ &.{ "text_config", "vocab_size" }, "154752.5" },
        .{ &.{ "text_config", "eos_token_id" }, "[]" },
        .{ &.{ "text_config", "eos_token_id" }, "[154880]" },
        .{ &.{ "text_config", "eos_token_id" }, "[1, 2, 3, 4]" },
        .{ &.{ "text_config", "max_position_embeddings" }, "1048577" },
        .{ &.{ "text_config", "norm_topk_prob" }, "false" },
        .{ &.{ "text_config", "attention_bias" }, "true" },
        .{ &.{ "text_config", "moe_router_dtype" }, "\"bfloat16\"" },
        .{ &.{ "text_config", "rms_norm_eps" }, "1e-06" },
        .{ &.{ "text_config", "rope_parameters", "rope_type" }, "\"yarn\"" },
        .{ &.{ "text_config", "rope_parameters", "rope_theta" }, "10000" },
        .{ &.{ "text_config", "rope_parameters", "partial_rotary_factor" }, "0.5" },
        .{ &.{ "text_config", "rope_parameters", "mrope_section" }, "[12, 12, 8]" },
        .{ &.{ "text_config", "rope_parameters", "mrope_section" }, "[8, 12]" },
        .{ &.{ "vision_config", "depth" }, "27" },
        .{ &.{ "vision_config", "out_hidden_size" }, "4096" },
        .{ &.{ "vision_config", "attention_bias" }, "false" },
    };
    for (cases) |c| try refused(c[0], c[1]);
}

/// The released config with entry `i` of text_config's per-layer list `key` set to `word`.
fn relisted(a: std.mem.Allocator, key: []const u8, i: usize, word: []const u8) ![]u8 {
    var root = try std.json.parseFromSliceLeaky(Value, a, released, .{});
    root.object.getPtr("text_config").?.object.getPtr(key).?.array.items[i] = .{ .string = word };
    return std.json.Stringify.valueAlloc(a, root, .{});
}

test "GLM-5.4 config: the loop and the coda open on layers with their own indexer; other layers may share" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var problem: fields.Problem = .{};
    for ([_]usize{ 0, 26, 54 }) |i| {
        try t.expectError(error.BadConfigField, loop.parse(t.allocator, try relisted(a, "indexer_types", i, "shared"), &problem));
        try t.expectEqualStrings(try std.fmt.allocPrint(a, "config.json text_config: indexer_types entry {d} is \"shared\", not \"full\"", .{i}), problem.text());
    }
    const c = try loop.parse(t.allocator, try relisted(a, "indexer_types", 30, "shared"), &problem);
    try t.expectEqual(@as(u32, 26), c.indexFrom(33));
    for ([_]struct { []const u8, usize, []const u8 }{ .{ "indexer_types", 7, "none" }, .{ "layer_types", 40, "full_attention" }, .{ "mlp_layer_types", 2, "sparse" }, .{ "mlp_layer_types", 3, "dense" } }) |x| {
        try t.expectError(error.BadConfigField, loop.parse(t.allocator, try relisted(a, x[0], x[1], x[2]), &problem));
        try t.expect(std.mem.indexOf(u8, problem.text(), x[0]) != null);
    }
}

test "GLM-5.4 config: a float width is refused even when it is whole" {
    // edited as text: the JSON writer prints 6144.0 back as 6144
    const at = "\"index_topk\": 2048";
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, released, at));
    const json = try std.mem.replaceOwned(u8, t.allocator, released, at, at ++ ".0");
    defer t.allocator.free(json);
    var problem: fields.Problem = .{};
    try t.expectError(error.BadConfigField, loop.parse(t.allocator, json, &problem));
    try t.expectEqualStrings("config.json text_config: index_topk is a float, not an integer", problem.text());
}

test "GLM-5.4 config: text that is not JSON, or not an object, is refused, and no input leaks" {
    var problem: fields.Problem = .{};
    for ([_][]const u8{ "", "{", "[]", "7" }) |json| {
        try t.expectError(error.BadConfigField, loop.parse(t.allocator, json, &problem));
        try t.expectStringStartsWith(problem.text(), "config.json: document ");
    }
    try t.checkAllAllocationFailures(t.allocator, struct {
        fn run(gpa: std.mem.Allocator) !void {
            var p: fields.Problem = .{};
            _ = try loop.parse(gpa, released, &p);
        }
    }.run, .{});
}

test "GLM-5.4 config: FITQ's block sets the EXL3 kernels' packed layout and whole blocks of the head" {
    const quant = "\"quantization_config\": {\"quant_method\": \"fitq\", \"manifest\": \"fitq_manifest.json\"}, ";
    const text = try std.mem.replaceOwned(u8, t.allocator, released, "\"model_type\": \"glm_loop\"", quant ++ "\"model_type\": \"glm_loop\"");
    defer t.allocator.free(text);
    try t.expect(text.len > released.len);
    var problem: fields.Problem = .{};
    const c = try loop.parse(t.allocator, text, &problem);
    try t.expect(c.fitq and c.exl3 and c.exl3_mul1 and c.head_unit == 128);
    try t.expect(!(try loop.parse(t.allocator, released, &problem)).fitq);
}
