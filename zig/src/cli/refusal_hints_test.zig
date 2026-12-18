//! Unit and regression tests for actionable smart refusal hints (directly on std.testing.allocator).
const std = @import("std");
const hints = @import("refusal_hints.zig");
const t = std.testing;

test "refusal_hints: error names, sidecar incompatibility evidence, and precedence" {
    try t.expectEqual(hints.Category.unsupported_architecture, hints.fromErrorName("UnsupportedArchitecture").?);
    try t.expectEqual(hints.Category.tfq_expert_sidecars_unsupported, hints.fromErrorName("TfqExpertSidecarsUnsupported").?);
    try t.expectEqual(hints.Category.missing_tensor, hints.fromErrorName("MissingTensor").?);
    try t.expectEqual(hints.Category.out_of_memory, hints.fromErrorName("OutOfMemory").?);
    try t.expectEqual(hints.Category.context_too_large, hints.fromErrorName("ContextTooLarge").?);
    try t.expectEqual(hints.Category.missing_grammar_library, hints.fromErrorName("NoGrammarLibrary").?);
    try t.expectEqual(hints.Category.missing_grammar_library, hints.fromError(error.NoGrammarLibrary).?);
    try t.expectEqual(hints.Category.missing_grammar_library, hints.fromErrorName("MissingGrammarLibrary").?);
    try t.expectEqual(hints.Category.missing_grammar_library, hints.classifyMessage("error.NoGrammarLibrary").?);
    var h_ng = (try hints.buildFromError(t.allocator, error.NoGrammarLibrary, .{ .os = .linux })).?;
    defer h_ng.deinit();
    try t.expectEqual(hints.Category.missing_grammar_library, h_ng.category);
    try t.expectEqualStrings("doctor", h_ng.next_argv[1]);
    try t.expectEqual(hints.Category.driver_too_old, hints.fromErrorName("DriverTooOld").?);
    try t.expectEqual(hints.Category.corrupt_shard, hints.fromErrorName("CorruptShard").?);
    try t.expectEqual(hints.Category.checksum_mismatch, hints.fromErrorName("ShardChecksumMismatch").?);
    try t.expectEqual(hints.Category.slow_or_tmpfs_spill, hints.fromErrorName("SlowOrTmpfsSpill").?);

    try t.expectEqual(hints.Category.checksum_mismatch, hints.classifyMessage("SHA-256 mismatch while reading moe_L00.tffp6").?);
    try t.expectEqual(hints.Category.corrupt_shard, hints.classifyMessage("truncated header in moe_L00.tffp6").?);
    try t.expectEqual(hints.Category.out_of_memory, hints.classifyMessage("out of device memory allocating moe_L00.tffp6").?);
    try t.expectEqual(@as(?hints.Category, null), hints.classifyMessage("opened moe_L00.tffp6 in 12ms"));
    try t.expectEqual(@as(?hints.Category, null), hints.classifyMessage("cannot load moe_L00.tffp6: permission denied"));
    try t.expectEqual(@as(?hints.Category, null), hints.classifyMessage("cannot serve moe_L00.tffp6: I/O error"));
    try t.expectEqual(hints.Category.tfq_expert_sidecars_unsupported, hints.classifyMessage("moe_L00.tffp6 expert sidecars are unsupported on Metal").?);
    try t.expectEqual(hints.Category.tfq_expert_sidecars_unsupported, hints.classifyMessage("expert sidecar requires CUDA").?);
    try t.expectEqual(hints.Category.unsupported_architecture, hints.classifyMessage("minicpm5_moe: no registered Zig family").?);
}

test "refusal_hints: context suggestion bounds, OOM saturating arithmetic, and model recommendations" {
    const a = t.allocator;

    try t.expectEqual(@as(?u32, null), hints.suggestContext(.{ .requested_context = 512, .model_max_context = 4096 }));
    try t.expectEqual(@as(?u32, 512), hints.suggestContext(.{ .requested_context = 1024, .model_max_context = 4096 }));
    try t.expectEqual(@as(?u32, 4096), hints.suggestContext(.{ .requested_context = 65536, .model_max_context = 4096 }));
    try t.expectEqual(@as(?u32, null), hints.suggestContext(.{ .requested_context = 0, .model_max_context = 512 }));
    try t.expectEqual(@as(?u32, 8192), hints.suggestContext(.{ .requested_context = 0, .model_max_context = 0 }));

    var h_sat = try hints.build(a, .out_of_memory, .{
        .backend = .cuda,
        .model_id = "org/huge",
        .model_locator = .hub_repo,
        .memory_gib = std.math.maxInt(u64),
        .weights_gib = std.math.maxInt(u64) - 1,
        .requested_context = 8192,
    });
    defer h_sat.deinit();
    try t.expectEqual(@as(?u32, null), h_sat.suggested_context);

    try t.expectEqualStrings("mlx-community/Qwen3.5-2B-MLX-4bit", hints.recommendModel(.cpu, 64, "").?);
    try t.expectEqualStrings("mlx-community/Qwen3.5-2B-MLX-4bit", hints.recommendModel(.vulkan, 64, "").?);
    try t.expectEqualStrings("mlx-community/Qwen3.5-2B-MLX-4bit", hints.recommendModel(.rocm, 16, "").?);
    try t.expectEqual(@as(?[]const u8, null), hints.recommendModel(.unknown, 64, ""));
    try t.expectEqual(@as(?[]const u8, null), hints.recommendModel(.cpu, 64, "mlx-community/Qwen3.5-2B-MLX-4bit@main"));
}

test "refusal_hints: ambiguous two-component relative paths vs resolved local dir vs explicit Hub repo" {
    const a = t.allocator;
    const io = t.io;

    const cats = [_]hints.Category{ .missing_tensor, .corrupt_shard, .checksum_mismatch };
    for (cats) |cat| {
        var h_ambig = try hints.build(a, cat, .{
            .backend = .metal,
            .os = .macos,
            .model_id = "models/Qwen",
            .model_locator = .unknown,
            .shard_path = "model-00001.safetensors",
            .tensor_name = "lm_head.weight",
        });
        defer h_ambig.deinit();
        try t.expect(std.mem.indexOf(u8, h_ambig.next_command, " pull ") == null);
        try t.expect(std.mem.indexOf(u8, h_ambig.next_command, " rm ") == null);
        if (h_ambig.alt_command) |alt| {
            try t.expect(std.mem.indexOf(u8, alt, " pull ") == null);
            try t.expect(std.mem.indexOf(u8, alt, " rm ") == null);
        }
        try t.expectEqualStrings("info", h_ambig.next_argv[1]);
        try t.expectEqualStrings("models/Qwen", h_ambig.next_argv[2]);
    }

    var h_hub = try hints.build(a, .checksum_mismatch, .{
        .backend = .cuda,
        .os = .linux,
        .model_id = "TensorFold/Qwen3.8-27B-MLX-4bit",
        .model_locator = .hub_repo,
        .shard_path = "model-00001.safetensors",
    });
    defer h_hub.deinit();
    try t.expectEqualStrings("pull", h_hub.next_argv[1]);
    try t.expectEqualStrings("TensorFold/Qwen3.8-27B-MLX-4bit", h_hub.next_argv[2]);
    try t.expect(std.mem.indexOf(u8, h_hub.alt_command.?, "tensorfold rm TensorFold/Qwen3.8-27B-MLX-4bit") != null);

    var h_hub_win = try hints.build(a, .checksum_mismatch, .{
        .backend = .cuda,
        .os = .windows,
        .model_id = "TensorFold/Qwen3.8-27B-MLX-4bit",
        .model_locator = .hub_repo,
    });
    defer h_hub_win.deinit();
    try t.expect(std.mem.indexOf(u8, h_hub_win.alt_command.?, "&&") == null);

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "models/Qwen");
    const abs_dir = try tmp.dir.realPathFileAlloc(io, "models/Qwen", a);
    defer a.free(abs_dir);
    try t.expectEqual(hints.LocatorKind.local_path, hints.resolveLocatorKind(io, abs_dir));
    try t.expectEqual(hints.LocatorKind.local_path, hints.resolveLocatorKind(io, "~/models/Qwen"));
    try t.expectEqual(hints.LocatorKind.hub_repo, hints.resolveLocatorKind(io, "nonexistent-org-9f8e7d/nonexistent-model-1a2b3c"));
    try t.expectEqual(hints.LocatorKind.unknown, hints.resolveLocatorKind(io, ""));
    try t.expectEqual(hints.LocatorKind.local_path, hints.resolveLocatorKindInDir(tmp.dir, io, "models/Qwen"));
    try t.expectEqual(hints.LocatorKind.hub_repo, hints.resolveLocatorKindInDir(tmp.dir, io, "other/Qwen"));
}

test "refusal_hints: Windows PowerShell verbatim quoting and POSIX shell quoting preserve arguments" {
    const a = t.allocator;

    const w_dollar = try hints.shellQuoteAlloc(a, .windows, "D:\\Models\\$draft");
    defer a.free(w_dollar);
    try t.expectEqualStrings("'D:\\Models\\$draft'", w_dollar);

    const w_pct = try hints.shellQuoteAlloc(a, .windows, "D:\\Models\\%TEMP%");
    defer a.free(w_pct);
    try t.expectEqualStrings("'D:\\Models\\%TEMP%'", w_pct);

    const w_apos = try hints.shellQuoteAlloc(a, .windows, "D:\\Models\\a'b");
    defer a.free(w_apos);
    try t.expectEqualStrings("'D:\\Models\\a''b'", w_apos);

    const w_space = try hints.shellQuoteAlloc(a, .windows, "D:\\Models\\My Model");
    defer a.free(w_space);
    try t.expectEqualStrings("'D:\\Models\\My Model'", w_space);

    const w_at = try hints.shellQuoteAlloc(a, .windows, "@splat");
    defer a.free(w_at);
    try t.expectEqualStrings("'@splat'", w_at);

    var h_win = try hints.build(a, .missing_tensor, .{
        .backend = .cuda,
        .os = .windows,
        .model_id = "D:\\Models\\$draft",
        .model_locator = .local_path,
    });
    defer h_win.deinit();
    try t.expectEqualStrings("D:\\Models\\$draft", h_win.next_argv[2]);
    try t.expectEqualStrings("tensorfold info 'D:\\Models\\$draft'", h_win.next_command);

    var h_posix = try hints.build(a, .corrupt_shard, .{
        .backend = .cuda,
        .os = .linux,
        .model_id = "/tmp/my model $(id) 'q'",
        .model_locator = .local_path,
    });
    defer h_posix.deinit();
    try t.expectEqualStrings("/tmp/my model $(id) 'q'", h_posix.next_argv[2]);
    try t.expectEqualStrings("tensorfold info '/tmp/my model $(id) '\\''q'\\'''", h_posix.next_command);
}

test "refusal_hints: all categories render human prose, JSON round-trip, and TFQ-only naming" {
    const a = t.allocator;
    const banned = [_][]const u8{ "TFQ" ++ "3", "TFQ" ++ "5", "TFQ" ++ "6", "TFP" ++ "6" };

    for (std.enums.values(hints.Category)) |cat| {
        var h = try hints.build(a, cat, .{
            .backend = .metal,
            .os = .macos,
            .model_id = "org/model",
            .model_locator = .hub_repo,
            .model_type = "minicpm5_moe",
            .memory_gib = 32,
            .weights_gib = 18,
            .requested_context = 65536,
            .model_max_context = 32768,
            .shard_path = "moe_L00.tffp6",
            .tensor_name = "model.embed_tokens.weight",
            .driver_version = "570.12",
            .spill_path = "/dev/shm/spill",
            .spill_fs = "tmpfs",
        });
        defer h.deinit();

        var human_out: std.Io.Writer.Allocating = .init(a);
        defer human_out.deinit();
        try hints.formatHuman(h, &human_out.writer);
        const text = human_out.written();
        try t.expect(std.mem.indexOf(u8, text, "Error: ") != null);
        try t.expect(std.mem.indexOf(u8, text, "Why:  ") != null);
        try t.expect(std.mem.indexOf(u8, text, "Next: ") != null);
        for (banned) |tok| try t.expect(std.mem.indexOf(u8, text, tok) == null);

        const json = try hints.formatJsonAlloc(a, h);
        defer a.free(json);
        var parsed = try std.json.parseFromSlice(std.json.Value, a, json, .{});
        defer parsed.deinit();
        try t.expectEqualStrings(cat.code(), parsed.value.object.get("category").?.string);
        try t.expect(parsed.value.object.get("next_argv").?.array.items.len >= 2);
    }
}

test "refusal_hints: deepseek_v41 points to tensorfold-dsv41, build step, and recipe" {
    const a = t.allocator;
    try t.expectEqual(hints.Category.unsupported_architecture, hints.classifyMessage("deepseek_v41 checkpoints are served by tensorfold-dsv41").?);

    var h_mac = try hints.build(a, .unsupported_architecture, .{
        .backend = .metal,
        .os = .macos,
        .model_id = "/models/DeepSeek-V4.1-Flash-1214-TFQ",
        .model_locator = .local_path,
        .model_type = "deepseek_v41",
    });
    defer h_mac.deinit();
    try t.expect(std.mem.indexOf(u8, h_mac.what, "tensorfold-dsv41") != null);
    try t.expect(std.mem.indexOf(u8, h_mac.why, "docs/recipes/deepseek-v41-metal.md") != null);
    try t.expect(std.mem.indexOf(u8, h_mac.why, "zig build dsv41-metal-serve") != null);
    try t.expectEqualStrings("tensorfold-dsv41", h_mac.next_argv[0]);
    try t.expectEqualStrings("tensorfold-dsv41 serve /models/DeepSeek-V4.1-Flash-1214-TFQ --parallel 1 --context 32768 --prompt-cache-gib 1", h_mac.next_command);
    try t.expectEqualStrings("zig build dsv41-metal-serve", h_mac.alt_command.?);

    var h_cuda = try hints.build(a, .unsupported_architecture, .{
        .backend = .cuda,
        .os = .linux,
        .model_id = "/models/dsv41",
        .model_locator = .local_path,
        .model_type = "deepseek_v41",
    });
    defer h_cuda.deinit();
    try t.expect(std.mem.indexOf(u8, h_cuda.why, "docs/recipes/deepseek-v41-cuda.md") != null);
    try t.expectEqualStrings("zig build dsv41-serve", h_cuda.alt_command.?);
}
