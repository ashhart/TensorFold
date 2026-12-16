//! Production pre-upload metadata & tokenizer adapter tests for Inkling 2 Mini DFlash2 and DSpark.
const std = @import("std");
const t = std.testing;
const dm = @import("core").draft_metadata;
const target_config = @import("config.zig");
const drafter_meta = @import("drafter_metadata.zig");

const valid_df2 =
    \\{"architectures":["DFlash2DraftModel"],"head_dim":128,"hidden_size":2304,"intermediate_size":6912,
    \\"num_attention_heads":32,"num_hidden_layers":5,"num_key_value_heads":8,"rms_norm_eps":1e-6,
    \\"rope_parameters":{"rope_theta":10000.0},"sliding_window":2048,"vocab_size":201024,
    \\"dflash_config":{"block_size":8,"conv_group_size":16,"conv_kernel_size":2,"final_logit_softcapping":30.0,
    \\"mask_token_id":200056,"selector_rank":256,"selector_softcap_mode":"after_correction","selector_top_k":16,
    \\"target_layer_ids":[5,23,41,48]}}
;

const UploadRecorder = struct {
    uploads: usize = 0,

    fn loadDFlash2(
        self: *@This(),
        gpa: std.mem.Allocator,
        io: std.Io,
        target: *const target_config.Config,
        target_dir: ?[]const u8,
        drafter_dir: []const u8,
        diag: ?*dm.Diagnostic,
    ) !dm.ResolvedMetadata {
        const path = try std.fs.path.join(gpa, &.{ drafter_dir, "config.json" });
        defer gpa.free(path);
        const text = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 20));
        defer gpa.free(text);
        const r = try drafter_meta.validateDFlash2Json(gpa, io, target, target_dir, drafter_dir, text, diag);
        self.uploads += 1;
        return r;
    }

    fn loadDSpark(
        self: *@This(),
        gpa: std.mem.Allocator,
        io: std.Io,
        target: *const target_config.Config,
        target_dir: ?[]const u8,
        drafter_dir: []const u8,
        diag: ?*dm.Diagnostic,
    ) !dm.ResolvedMetadata {
        const r = try drafter_meta.validateDSpark(gpa, io, target, target_dir, drafter_dir, diag);
        self.uploads += 1;
        return r;
    }
};

test "Inkling 2 DFlash2 production pre-upload gate: borrowed tokenizer, named errors, zero uploads" {
    const a = t.allocator;
    var why: target_config.Why = .{};
    const target = try target_config.parse(a, @import("config_test.zig").mini, &why);

    var target_tmp = t.tmpDir(.{});
    defer target_tmp.cleanup();
    var draft_tmp = t.tmpDir(.{});
    defer draft_tmp.cleanup();
    const target_dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{target_tmp.sub_path});
    defer a.free(target_dir);
    const draft_dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{draft_tmp.sub_path});
    defer a.free(draft_dir);

    // Legitimate tokenizer-less drafter borrowing target tokenizer succeeds and records derivation.
    try target_tmp.dir.writeFile(t.io, .{ .sub_path = "tokenizer.json", .data = "{\"vocab\":{\"hello\":0}}" });
    try draft_tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = valid_df2 });
    var rec: UploadRecorder = .{};
    var diag: dm.Diagnostic = .{};
    const ok = try rec.loadDFlash2(a, t.io, &target, target_dir, draft_dir, &diag);
    try t.expectEqual(@as(usize, 1), rec.uploads);
    try t.expect(ok.derived.tokenizer_borrowed);
    try t.expect(ok.derived.input_encoder_width);
    try t.expectEqual(@as(u32, 2304 * 4), ok.input_encoder_width);

    // Every broken metadata fixture fails closed with exact named error and makes zero upload calls.
    rec.uploads = 0;
    const BadCase = struct { find: []const u8, repl: []const u8, err: anyerror };
    const cases = [_]BadCase{
        .{ .find = "\"hidden_size\":2304", .repl = "\"hidden_size\":4096", .err = error.HiddenSizeMismatch },
        .{ .find = "\"vocab_size\":201024", .repl = "\"vocab_size\":151936", .err = error.VocabSizeMismatch },
        .{ .find = "\"target_layer_ids\":[5,23,41,48]", .repl = "\"target_layer_ids\":[5,23,41,49]", .err = error.TapLayerOutOfRange },
        .{ .find = "\"target_layer_ids\":[5,23,41,48]", .repl = "\"target_layer_ids\":[5,5,41,48]", .err = error.DuplicateTapLayer },
        .{ .find = "\"mask_token_id\":200056", .repl = "\"mask_token_id\":201024", .err = error.MaskTokenOutOfRange },
        .{ .find = "\"rope_theta\":10000.0", .repl = "\"rope_theta\":0.0", .err = error.MissingRopeTheta },
        .{ .find = "\"rope_theta\":10000.0", .repl = "\"rope_theta\":10000.0,\"mrope_section\":[2147483648,0,0]", .err = error.DimensionOverflow },
        .{ .find = "\"rope_theta\":10000.0", .repl = "\"rope_theta\":10000.0,\"partial_rotary_factor\":0.5", .err = error.RopeScalingMismatch },
        .{ .find = "\"rope_theta\":10000.0", .repl = "\"rope_theta\":10000.0,\"mrope_section\":[24,20,20]", .err = error.MropeSectionMismatch },
        .{ .find = "\"rope_theta\":10000.0", .repl = "\"rope_theta\":10000.0,\"mrope_interleaved\":true", .err = error.MissingMropeSections },
        .{ .find = "\"rope_theta\":10000.0", .repl = "\"rope_theta\":10000.0,\"rope_type\":\"yarn\"", .err = error.RopeScalingMismatch },
        .{ .find = "\"rope_theta\":10000.0", .repl = "\"rope_theta\":10000.0,\"factor\":2.0", .err = error.RopeScalingMismatch },
        .{ .find = "\"num_key_value_heads\":8", .repl = "\"num_key_value_heads\":5", .err = error.InvalidHeadGeometry },
    };
    for (cases) |case| {
        const bad = try std.mem.replaceOwned(u8, a, valid_df2, case.find, case.repl);
        defer a.free(bad);
        try draft_tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = bad });
        try t.expectError(case.err, rec.loadDFlash2(a, t.io, &target, target_dir, draft_dir, &diag));
        try t.expect(diag.len > 0);
        try t.expectEqual(@as(usize, 0), rec.uploads);
    }

    // Restore valid config; mismatched draft tokenizer fails closed with zero uploads.
    try draft_tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = valid_df2 });
    try draft_tmp.dir.writeFile(t.io, .{ .sub_path = "tokenizer.json", .data = "{\"vocab\":{\"other\":0}}" });
    try t.expectError(error.TokenizerIdentityMismatch, rec.loadDFlash2(a, t.io, &target, target_dir, draft_dir, &diag));
    try t.expectEqual(@as(usize, 0), rec.uploads);

    // Unreadable draft tokenizer.json (directory) fails closed with TokenizerReadFailed and zero uploads.
    try draft_tmp.dir.deleteFile(t.io, "tokenizer.json");
    try draft_tmp.dir.createDirPath(t.io, "tokenizer.json");
    try t.expectError(error.TokenizerReadFailed, rec.loadDFlash2(a, t.io, &target, target_dir, draft_dir, &diag));
    try t.expectEqual(@as(usize, 0), rec.uploads);
}

test "Inkling 2 DSpark production pre-upload gate: borrowed tokenizer, mismatch, read error, zero uploads" {
    const a = t.allocator;
    var why: target_config.Why = .{};
    const target = try target_config.parse(a, @import("config_test.zig").mini, &why);

    var target_tmp = t.tmpDir(.{});
    defer target_tmp.cleanup();
    var draft_tmp = t.tmpDir(.{});
    defer draft_tmp.cleanup();
    const target_dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{target_tmp.sub_path});
    defer a.free(target_dir);
    const draft_dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{draft_tmp.sub_path});
    defer a.free(draft_dir);

    try target_tmp.dir.writeFile(t.io, .{ .sub_path = "tokenizer.json", .data = "{\"vocab\":{\"ink\":0}}" });
    var rec: UploadRecorder = .{};
    var diag: dm.Diagnostic = .{};

    // Tokenizer-less DSpark dir borrows target tokenizer.
    const ok = try rec.loadDSpark(a, t.io, &target, target_dir, draft_dir, &diag);
    try t.expectEqual(@as(usize, 1), rec.uploads);
    try t.expect(ok.derived.tokenizer_borrowed);

    // Mismatched draft tokenizer fails closed with zero uploads.
    rec.uploads = 0;
    try draft_tmp.dir.writeFile(t.io, .{ .sub_path = "tokenizer.json", .data = "{\"vocab\":{\"wrong\":0}}" });
    try t.expectError(error.TokenizerIdentityMismatch, rec.loadDSpark(a, t.io, &target, target_dir, draft_dir, &diag));
    try t.expectEqual(@as(usize, 0), rec.uploads);

    // Unreadable target tokenizer.json fails closed with TokenizerReadFailed and zero uploads.
    try target_tmp.dir.deleteFile(t.io, "tokenizer.json");
    try target_tmp.dir.createDirPath(t.io, "tokenizer.json");
    try t.expectError(error.TokenizerReadFailed, rec.loadDSpark(a, t.io, &target, target_dir, draft_dir, &diag));
    try t.expectEqual(@as(usize, 0), rec.uploads);
}
