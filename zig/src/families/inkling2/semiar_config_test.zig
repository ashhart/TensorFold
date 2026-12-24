//! Semi-AR block-causal DFlash2 config.json: the public header, its refusals, and how the engines name and gate it.
const std = @import("std");
const t = std.testing;
const dm = @import("core").draft_metadata;
const target_config = @import("config.zig");
const semiar = @import("semiar_config.zig");
const drafter_meta = @import("drafter_metadata.zig");

/// The public five-layer header. A field the file gives at the root and under `dflash_config` appears twice.
pub const public_header =
    \\{"architecture":"SemiARBlockCausalDFlash2","architectures":["SemiARBlockCausalDFlash2"],
    \\"hidden_size":2304,"intermediate_size":6912,"num_hidden_layers":5,"num_attention_heads":32,"num_key_value_heads":8,
    \\"head_dim":128,"sliding_window":2048,"rms_norm_eps":1e-06,"rope_theta":10000.0,"vocab_size":201024,
    \\"unpadded_vocab_size":200058,"mask_token_id":200056,"conv_kernel_size":2,"conv_group_size":16,"selector_rank":256,
    \\"selector_top_k":16,"final_logit_softcapping":30.0,"mini_block_size":8,"target_layer_ids":[5,23,41,48],
    \\"ffn_dims":[6912,6912,6912,6912,6912],
    \\"dflash_config":{"target_layer_ids":[5,23,41,48],"block_size":8,"mask_token_id":200056,"mini_block_size":8,
    \\"train_num_blocks":3,"selector_rank":256,"selector_top_k":16,"conv_kernel_size":2,"conv_group_size":16},"temet_v8_config":{"bypass_slot0_selector":true}}
;

/// The header with every `find` replaced by `repl` must be refused with `err`.
fn refusing(find: []const u8, repl: []const u8, err: anyerror) !void {
    const text = try std.mem.replaceOwned(u8, t.allocator, public_header, find, repl);
    defer t.allocator.free(text);
    try t.expect(std.mem.indexOf(u8, public_header, find) != null);
    try t.expectError(err, semiar.parse(t.allocator, text));
}

/// The header with every `find` replaced by `repl`, which must change it, parses.
fn accepting(find: []const u8, repl: []const u8) !semiar.Config {
    const text = try std.mem.replaceOwned(u8, t.allocator, public_header, find, repl);
    defer t.allocator.free(text);
    try t.expect(!std.mem.eql(u8, text, public_header));
    return semiar.parse(t.allocator, text);
}

test "Semi-AR config: the public header parses with one architecture copy, without the bypass and at fewer trained blocks" {
    const c = try semiar.parse(t.allocator, public_header);
    try t.expect(c.bypass_slot0_selector);
    try t.expectEqual(@as(u8, 3), c.blocks);
    try t.expectEqual(c, try accepting("\"architecture\":\"SemiARBlockCausalDFlash2\",", ""));
    try t.expectEqual(c, try accepting("\"architectures\":[\"SemiARBlockCausalDFlash2\"],", ""));
    // Under `temet_v8_config` only the slot-zero bypass is read: an absent one, a false one and another key all parse.
    try t.expectEqual(semiar.Config{ .bypass_slot0_selector = false }, try accepting(",\"temet_v8_config\":{\"bypass_slot0_selector\":true}", ""));
    try t.expectEqual(semiar.Config{ .bypass_slot0_selector = false }, try accepting("\"bypass_slot0_selector\":true", "\"bypass_slot0_selector\":false"));
    try t.expectEqual(c, try accepting("\"bypass_slot0_selector\":true", "\"bypass_slot0_selector\":true,\"another_key\":7"));
    try t.expectEqual(c, try accepting("\"rope_theta\":10000.0,", "\"rope_parameters\":{\"rope_theta\":10000.0},"));
    try t.expectEqual(c, try accepting("\"ffn_dims\":[6912,6912,6912,6912,6912],", ""));
    // The standard DFlash2 header's optional fields parse when they agree with the format.
    try t.expectEqual(c, try accepting("\"rope_theta\":10000.0,", "\"rope_theta\":10000.0,\"rope_scaling\":null,\"mrope_interleaved\":false,"));
    try t.expectEqual(c, try accepting("\"rope_theta\":10000.0,", "\"rope_theta\":10000.0,\"rope_scaling\":{\"rope_type\":\"default\"},"));
    try t.expectEqual(c, try accepting("\"rope_theta\":10000.0,", "\"rope_theta\":10000.0,\"input_encoder_width\":9216,"));
    try t.expectEqual(c, try accepting("\"mini_block_size\":8,\"target_layer_ids\"", "\"block_size\":8,\"mini_block_size\":8,\"target_layer_ids\""));
    try t.expectEqual(c, try accepting("\"rope_theta\":10000.0,", "\"rope_theta\":10000.0,\"train_num_blocks\":3,\"selector_softcap_mode\":\"after_correction\","));
    // A declared target depth is carried to the shared checks against the target.
    const depth = try accepting("\"num_hidden_layers\":5,", "\"num_hidden_layers\":5,\"num_target_layers\":24,");
    try t.expectEqual(@as(?u32, 24), depth.target_layers);
    // The standard header gives the target depth under `dflash_config` instead.
    const nested = try accepting("\"train_num_blocks\":3,", "\"train_num_blocks\":3,\"num_target_layers\":24,");
    try t.expectEqual(@as(?u32, 24), nested.target_layers);
    const small = try accepting("\"train_num_blocks\":3", "\"train_num_blocks\":1");
    try t.expectEqual(@as(u8, 1), small.blocks);
    try t.expectEqual(c, try accepting("\"train_num_blocks\":3,", ""));
}

test "Semi-AR config: another architecture, no architecture or text that is not a JSON object is not this format" {
    try refusing("SemiARBlockCausalDFlash2", "DFlash2DraftModel", error.NotSemiARConfig);
    try refusing("\"architecture\":\"SemiARBlockCausalDFlash2\",\"architectures\":[\"SemiARBlockCausalDFlash2\"],", "", error.NotSemiARConfig);
    try t.expectError(error.NotSemiARConfig, semiar.parse(t.allocator, "not json"));
    try t.expectError(error.NotSemiARConfig, semiar.parse(t.allocator, "[\"SemiARBlockCausalDFlash2\"]"));
}

test "Semi-AR config: two architecture copies that disagree are a conflict, and a malformed copy is unsupported" {
    try refusing("\"architectures\":[\"SemiARBlockCausalDFlash2\"]", "\"architectures\":[\"DFlash2DraftModel\"]", error.SemiARArchitectureConflict);
    try refusing("\"architecture\":\"SemiARBlockCausalDFlash2\"", "\"architecture\":\"DFlash2DraftModel\"", error.SemiARArchitectureConflict);
    try refusing("\"architectures\":[\"SemiARBlockCausalDFlash2\"]", "\"architectures\":[]", error.UnsupportedSemiARConfig);
    try refusing("\"architectures\":[\"SemiARBlockCausalDFlash2\"]", "\"architectures\":\"SemiARBlockCausalDFlash2\"", error.UnsupportedSemiARConfig);
    try refusing("\"architecture\":\"SemiARBlockCausalDFlash2\"", "\"architecture\":7", error.UnsupportedSemiARConfig);
}

test "Semi-AR config: a value outside the public five-layer payload is unsupported, and so is a missing field" {
    const Case = struct { find: []const u8, repl: []const u8 };
    const cases = [_]Case{
        .{ .find = "\"hidden_size\":2304", .repl = "\"hidden_size\":4096" },
        .{ .find = "\"intermediate_size\":6912", .repl = "\"intermediate_size\":6913" },
        .{ .find = "\"intermediate_size\":6912", .repl = "\"intermediate_size\":6656" },
        .{ .find = "\"num_hidden_layers\":5", .repl = "\"num_hidden_layers\":6" },
        .{ .find = "\"num_hidden_layers\":5", .repl = "\"num_hidden_layers\":5.0" },
        .{ .find = "\"num_attention_heads\":32", .repl = "\"num_attention_heads\":33" },
        .{ .find = "\"num_key_value_heads\":8", .repl = "\"num_key_value_heads\":4" },
        .{ .find = "\"head_dim\":128", .repl = "\"head_dim\":64" },
        .{ .find = "\"head_dim\":128,", .repl = "" },
        .{ .find = "\"sliding_window\":2048", .repl = "\"sliding_window\":4096" },
        .{ .find = "\"rms_norm_eps\":1e-06", .repl = "\"rms_norm_eps\":1e-05" },
        .{ .find = "\"rope_theta\":10000.0", .repl = "\"rope_theta\":500000.0" },
        .{ .find = "\"rope_theta\":10000.0,", .repl = "" },
        .{ .find = "\"rope_theta\":10000.0,", .repl = "\"rope_theta\":10000.0,\"rope_scaling\":{\"rope_type\":\"linear\",\"factor\":2.0}," },
        .{ .find = "\"rope_theta\":10000.0,", .repl = "\"rope_theta\":10000.0,\"rope_scaling\":null,\"factor\":2.0," },
        .{ .find = "\"rope_theta\":10000.0,", .repl = "\"rope_theta\":10000.0,\"factor\":2.0," },
        .{ .find = "\"rope_theta\":10000.0,", .repl = "\"rope_theta\":10000.0,\"rope_type\":\"yarn\"," },
        .{ .find = "\"rope_theta\":10000.0,", .repl = "\"rope_theta\":10000.0,\"partial_rotary_factor\":0.5," },
        .{ .find = "\"rope_theta\":10000.0,", .repl = "\"rope_theta\":10000.0,\"mrope_section\":[24,20,20]," },
        .{ .find = "\"rope_theta\":10000.0,", .repl = "\"rope_theta\":10000.0,\"mrope_interleaved\":true," },
        .{ .find = "\"rope_theta\":10000.0,", .repl = "\"rope_parameters\":{\"rope_theta\":10000.0,\"factor\":2.0}," },
        .{ .find = "\"rope_theta\":10000.0,", .repl = "\"rope_parameters\":{\"rope_theta\":10000.0,\"rope_type\":\"linear\"}," },
        .{ .find = "\"rope_theta\":10000.0,", .repl = "\"rope_theta\":10000.0,\"input_encoder_width\":4096," },
        .{ .find = "\"num_hidden_layers\":5,", .repl = "\"num_hidden_layers\":5,\"num_target_layers\":0," },
        .{ .find = "\"num_hidden_layers\":5,", .repl = "\"num_hidden_layers\":5,\"num_target_layers\":4294967296," },
        .{ .find = "\"train_num_blocks\":3,", .repl = "\"train_num_blocks\":3,\"num_target_layers\":9223372036854775808," },
        .{ .find = "\"vocab_size\":201024", .repl = "\"vocab_size\":200064" },
        .{ .find = "\"unpadded_vocab_size\":200058", .repl = "\"unpadded_vocab_size\":201024" },
        .{ .find = "\"unpadded_vocab_size\":200058,", .repl = "" },
        .{ .find = "\"mask_token_id\":200056", .repl = "\"mask_token_id\":200057" },
        .{ .find = "\"mask_token_id\":200056", .repl = "\"mask_token_id\":-1" },
        .{ .find = "\"conv_kernel_size\":2", .repl = "\"conv_kernel_size\":3" },
        .{ .find = "\"conv_group_size\":16", .repl = "\"conv_group_size\":32" },
        .{ .find = "\"selector_rank\":256", .repl = "\"selector_rank\":128" },
        .{ .find = "\"selector_top_k\":16", .repl = "\"selector_top_k\":32" },
        .{ .find = "\"selector_top_k\":16", .repl = "\"selector_top_k\":16,\"selector_softcap_mode\":\"before_correction\"" },
        .{ .find = "\"final_logit_softcapping\":30.0", .repl = "\"final_logit_softcapping\":0.0" },
        .{ .find = "\"final_logit_softcapping\":30.0,", .repl = "" },
        .{ .find = "\"block_size\":8", .repl = "\"block_size\":4" },
        .{ .find = "\"mini_block_size\":8", .repl = "\"mini_block_size\":4" },
        .{ .find = "\"train_num_blocks\":3", .repl = "\"train_num_blocks\":4" },
        .{ .find = "\"train_num_blocks\":3", .repl = "\"train_num_blocks\":0" },
        .{ .find = "\"target_layer_ids\":[5,23,41,48]", .repl = "\"target_layer_ids\":[5,23,41,47]" },
        .{ .find = "\"target_layer_ids\":[5,23,41,48]", .repl = "\"target_layer_ids\":[23,5,41,48]" },
        .{ .find = "\"target_layer_ids\":[5,23,41,48]", .repl = "\"target_layer_ids\":[5,23,41]" },
        .{ .find = "\"target_layer_ids\":[5,23,41,48]", .repl = "\"target_layer_ids\":[5,23,41,49]" },
        .{ .find = "\"ffn_dims\":[6912,6912,6912,6912,6912]", .repl = "\"ffn_dims\":[6912,6912,6912,6912,6656]" },
        .{ .find = "\"ffn_dims\":[6912,6912,6912,6912,6912]", .repl = "\"ffn_dims\":[6912,6912,6912,6912]" },
        .{ .find = "\"bypass_slot0_selector\":true", .repl = "\"bypass_slot0_selector\":1" },
        .{ .find = "\"temet_v8_config\":{\"bypass_slot0_selector\":true}", .repl = "\"temet_v8_config\":true" },
        .{ .find = "\"dflash_config\":{", .repl = "\"dflash_config\":7,\"unused\":{" },
        .{ .find = "\"dflash_config\":{", .repl = "\"another_config\":{" },
    };
    for (cases) |case| try refusing(case.find, case.repl, error.UnsupportedSemiARConfig);
}

test "Semi-AR config: a field the file gives twice must agree with itself, whichever copy changed" {
    const a = t.allocator;
    const Case = struct { find: []const u8, repl: []const u8 };
    const cases = [_]Case{
        .{ .find = "\"unpadded_vocab_size\":200058,\"mask_token_id\":200056", .repl = "\"unpadded_vocab_size\":200058,\"mask_token_id\":200057" },
        .{ .find = "\"unpadded_vocab_size\":200058,\"mask_token_id\":200056", .repl = "\"unpadded_vocab_size\":200058,\"mask_token_id\":200056.0" },
        .{ .find = "\"block_size\":8,\"mask_token_id\":200056", .repl = "\"block_size\":8,\"mask_token_id\":200057" },
        .{ .find = "\"mini_block_size\":8,\"target_layer_ids\":[5,23,41,48]", .repl = "\"mini_block_size\":8,\"target_layer_ids\":[5,23,41,47]" },
        .{ .find = "\"dflash_config\":{\"target_layer_ids\":[5,23,41,48]", .repl = "\"dflash_config\":{\"target_layer_ids\":[5,23,41]" },
        .{ .find = "\"mask_token_id\":200056,\"mini_block_size\":8,", .repl = "\"mask_token_id\":200056,\"mini_block_size\":4," },
        .{ .find = "\"final_logit_softcapping\":30.0,\"mini_block_size\":8", .repl = "\"final_logit_softcapping\":30.0,\"mini_block_size\":4" },
        .{ .find = "\"final_logit_softcapping\":30.0,\"mini_block_size\":8", .repl = "\"final_logit_softcapping\":30.0,\"block_size\":16,\"mini_block_size\":8" },
        .{ .find = "\"rope_theta\":10000.0,", .repl = "\"rope_theta\":10000.0,\"train_num_blocks\":2," },
        .{ .find = "\"conv_kernel_size\":2,\"conv_group_size\":16,\"selector_rank\":256,", .repl = "\"conv_kernel_size\":2,\"conv_group_size\":32,\"selector_rank\":256," },
        .{ .find = "\"train_num_blocks\":3,\"selector_rank\":256", .repl = "\"train_num_blocks\":3,\"selector_rank\":128" },
        .{ .find = "\"selector_rank\":256,\"selector_top_k\":16,\"conv_kernel_size\"", .repl = "\"selector_rank\":256,\"selector_top_k\":32,\"conv_kernel_size\"" },
    };
    for (cases) |case| try refusing(case.find, case.repl, error.SemiARConfigConflict);
    // The target depth the standard header gives in both places must agree with itself too.
    const nested = try std.mem.replaceOwned(u8, a, public_header, "\"train_num_blocks\":3,", "\"train_num_blocks\":3,\"num_target_layers\":24,");
    defer a.free(nested);
    const both = try std.mem.replaceOwned(u8, a, nested, "\"num_hidden_layers\":5", "\"num_hidden_layers\":5,\"num_target_layers\":48");
    defer a.free(both);
    try t.expectError(error.SemiARConfigConflict, semiar.parse(a, both));
    // A selector mode under `dflash_config` must agree with a copy at the root.
    const mode = try std.mem.replaceOwned(u8, a, public_header, "\"selector_rank\":256,\"selector_top_k\":16,\"conv_kernel_size\"", "\"selector_rank\":256,\"selector_top_k\":16,\"selector_softcap_mode\":\"after_correction\",\"conv_kernel_size\"");
    defer a.free(mode);
    const mode_both = try std.mem.replaceOwned(u8, a, mode, "\"selector_top_k\":16,\"final_logit_softcapping\"", "\"selector_top_k\":16,\"selector_softcap_mode\":\"before_correction\",\"final_logit_softcapping\"");
    defer a.free(mode_both);
    try t.expectError(error.SemiARConfigConflict, semiar.parse(a, mode_both));
    // Two copies of a null or of an object agree when they are the same value, and not otherwise.
    const twice = try std.mem.replaceOwned(u8, a, public_header, "\"rope_theta\":10000.0,", "\"rope_theta\":10000.0,\"unused_key\":null,\"unused_object\":{\"a\":[1,2]},");
    defer a.free(twice);
    const twice_both = try std.mem.replaceOwned(u8, a, twice, "\"dflash_config\":{", "\"dflash_config\":{\"unused_key\":null,\"unused_object\":{\"a\":[1,2]},");
    defer a.free(twice_both);
    try t.expectEqual(try semiar.parse(a, public_header), try semiar.parse(a, twice_both));
    const twice_other = try std.mem.replaceOwned(u8, a, twice_both, "\"unused_object\":{\"a\":[1,2]},\"target_layer_ids\"", "\"unused_object\":{\"a\":[1,3]},\"target_layer_ids\"");
    defer a.free(twice_other);
    try t.expectError(error.SemiARConfigConflict, semiar.parse(a, twice_other));
}

test "Inkling 2 drafter folders classify once: Semi-AR by either architecture copy, DFlash2, and DSpark for everything else" {
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(root);
    const Case = struct { name: []const u8, config: ?[]const u8, kind: drafter_meta.Kind };
    const cases = [_]Case{
        .{ .name = "dflash2", .config = "{\"architectures\":[\"DFlash2DraftModel\"]}", .kind = .dflash2 },
        .{ .name = "dspark", .config = null, .kind = .dspark },
        .{ .name = "other", .config = "{\"model_type\":\"other\"}", .kind = .dspark },
        .{ .name = "malformed", .config = "not json", .kind = .dspark },
        .{ .name = "public", .config = public_header, .kind = .semiar },
        .{ .name = "listed", .config = try std.mem.replaceOwned(u8, a, public_header, "\"architecture\":\"SemiARBlockCausalDFlash2\",", ""), .kind = .semiar },
        .{ .name = "single", .config = try std.mem.replaceOwned(u8, a, public_header, "\"architectures\":[\"SemiARBlockCausalDFlash2\"],", ""), .kind = .semiar },
        .{ .name = "conflict", .config = try std.mem.replaceOwned(u8, a, public_header, "\"architectures\":[\"SemiARBlockCausalDFlash2\"]", "\"architectures\":[\"DFlash2DraftModel\"]"), .kind = .semiar },
        .{ .name = "six", .config = try std.mem.replaceOwned(u8, a, public_header, "\"num_hidden_layers\":5", "\"num_hidden_layers\":6"), .kind = .semiar },
    };
    defer for (cases[5..]) |case| a.free(case.config.?);
    for (cases) |case| {
        try tmp.dir.createDirPath(t.io, case.name);
        if (case.config) |text| {
            const file = try std.fmt.allocPrint(a, "{s}/config.json", .{case.name});
            defer a.free(file);
            try tmp.dir.writeFile(t.io, .{ .sub_path = file, .data = text });
        }
        const dir = try std.fs.path.join(a, &.{ root, case.name });
        defer a.free(dir);
        try t.expectEqual(case.kind, drafter_meta.classify(a, t.io, dir));
    }
    // A .safetensors path is DSpark's, whatever lies beside it.
    const shard = try std.fmt.allocPrint(a, "{s}/public/model.safetensors", .{root});
    defer a.free(shard);
    try t.expectEqual(.dspark, drafter_meta.classify(a, t.io, shard));
}

test "Inkling 2 Semi-AR pre-upload gate: the public header borrows the target tokenizer; another target or tokenizer is refused" {
    const a = t.allocator;
    var why: target_config.Why = .{};
    const target = try target_config.parse(a, @import("config_test.zig").mini, &why);
    const narrow = try target_config.parse(a, @import("config_test.zig").tiny_mini, &why);
    var target_tmp = t.tmpDir(.{});
    defer target_tmp.cleanup();
    var draft_tmp = t.tmpDir(.{});
    defer draft_tmp.cleanup();
    const target_dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{target_tmp.sub_path});
    defer a.free(target_dir);
    const draft_dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{draft_tmp.sub_path});
    defer a.free(draft_dir);
    try target_tmp.dir.writeFile(t.io, .{ .sub_path = "tokenizer.json", .data = "{\"vocab\":{\"hello\":0}}" });
    try draft_tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = public_header });
    var diag: dm.Diagnostic = .{};
    const ok = try drafter_meta.validateSemiARJson(a, t.io, &target, target_dir, draft_dir, public_header, &diag);
    try t.expect(ok.derived.tokenizer_borrowed);
    try t.expectEqual(@as(u32, 2304 * 4), ok.input_encoder_width);
    try t.expectError(error.HiddenSizeMismatch, drafter_meta.validateSemiARJson(a, t.io, &narrow, target_dir, draft_dir, public_header, &diag));
    // A declared target depth goes through the shared target-depth check.
    const shallow = try std.mem.replaceOwned(u8, a, public_header, "\"num_hidden_layers\":5", "\"num_hidden_layers\":5,\"num_target_layers\":1");
    defer a.free(shallow);
    try t.expectError(error.TargetDepthMismatch, drafter_meta.validateSemiARJson(a, t.io, &target, target_dir, draft_dir, shallow, &diag));
    try draft_tmp.dir.writeFile(t.io, .{ .sub_path = "tokenizer.json", .data = "{\"vocab\":{\"other\":0}}" });
    try t.expectError(error.TokenizerIdentityMismatch, drafter_meta.validateSemiARJson(a, t.io, &target, target_dir, draft_dir, public_header, &diag));
    // The format's own refusals keep their names through the same gate.
    const six = try std.mem.replaceOwned(u8, a, public_header, "\"num_hidden_layers\":5", "\"num_hidden_layers\":6");
    defer a.free(six);
    try t.expectError(error.UnsupportedSemiARConfig, drafter_meta.validateSemiARJson(a, t.io, &target, target_dir, draft_dir, six, &diag));
}
