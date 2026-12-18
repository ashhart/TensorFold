//! Unit, negative-corpus, tokenizer-error, and planted-fault tests for draft-vs-target metadata validation.
const std = @import("std");
const dm = @import("draft_metadata.zig");
const t = std.testing;

const qwen4_taps = [_]u32{ 19, 23, 27, 31, 35 };
const inkling2_taps = [_]u32{ 5, 23, 41, 48 };
const tok_a: dm.TokenizerDigest = .{ .present = @splat(0x5a) };
const tok_b: dm.TokenizerDigest = .{ .present = @splat(0x3c) };

fn qwen4Target() dm.TargetMetadata {
    return .{
        .family = .qwen4,
        .position_kind = .rope,
        .hidden_size = 2048,
        .vocab_size = 248320,
        .effective_depth = 40,
        .allow_final_norm_tap = false,
        .tokenizer = tok_a,
        .rope = .{
            .theta = 10_000_000.0,
            .rope_type = .default,
            .factor = 1.0,
            .partial_rotary_factor = 0.25,
            .head_dim = 256,
            .mrope_section = .{ 11, 11, 10 },
            .mrope_interleaved = true,
        },
        .ple = .{
            .enabled = true,
            .ple_heads = 4,
            .ple_head_dim = 0,
            .ple_width = 16,
            .ple_layer_count = 10,
        },
    };
}

fn qwen4DFlash2() dm.DrafterMetadata {
    return .{
        .kind = .dflash2,
        .hidden_size = 2048,
        .input_encoder_width = 2048 * 5,
        .vocab_size = 248320,
        .draft_vocab_size = 248320,
        .declared_target_depth = 40,
        .tap_layers = &qwen4_taps,
        .mask_token_id = 248077,
        .q_heads = 16,
        .kv_heads = 2,
        .tokenizer = tok_a,
        .tokenizer_policy = .borrow_if_absent,
        .rope = .{
            .theta = 1_000_000.0,
            .rope_type = .default,
            .factor = 1.0,
            .partial_rotary_factor = 1.0,
            .head_dim = 128,
        },
        .rope_policy = .independent_profile,
    };
}

fn qwen4Mtp() dm.DrafterMetadata {
    return .{
        .kind = .mtp,
        .hidden_size = 2048,
        .tokenizer = tok_a,
        .rope = .{ .rope_type = .default, .factor = 1.0 },
        .rope_policy = .match_target,
    };
}

fn inkling2Target() dm.TargetMetadata {
    return .{
        .family = .inkling2,
        .position_kind = .relative_bias,
        .hidden_size = 2304,
        .vocab_size = 201024,
        .unpadded_vocab_size = 200058,
        .effective_depth = 48,
        .allow_final_norm_tap = true,
        .tokenizer = tok_a,
        .rope = .{ .head_dim = 128 },
    };
}

fn inkling2DFlash2() dm.DrafterMetadata {
    return .{
        .kind = .dflash2,
        .hidden_size = 2304,
        .vocab_size = 201024,
        .tap_layers = &inkling2_taps,
        .mask_token_id = 200056,
        .q_heads = 32,
        .kv_heads = 8,
        .tokenizer = .absent,
        .tokenizer_policy = .borrow_if_absent,
        .rope = .{
            .theta = 10000.0,
            .rope_type = .default,
            .factor = 1.0,
            .partial_rotary_factor = 1.0,
            .head_dim = 128,
        },
        .rope_policy = .independent_profile,
    };
}

test "draft_metadata: valid family profiles, derived invariants, and <1ms scalar timing" {
    var diag: dm.Diagnostic = .{};

    // Qwen4 DFlash2 uses independent plain-RoPE profile; target M-RoPE is validated but not mis-inherited.
    const r_q4 = try dm.validate(qwen4Target(), qwen4DFlash2(), &diag);
    try t.expectEqual(@as(u32, 2048), r_q4.hidden_size);
    try t.expectEqual(@as(u32, 10240), r_q4.input_encoder_width);
    try t.expectEqual(@as(u32, 128), r_q4.rotary_dim);
    try t.expect(r_q4.mrope_section == null);
    try t.expectEqual(@as(u32, 4), r_q4.ple_head_dim);
    try t.expect(r_q4.derived.ple_head_dim);
    try t.expect(!r_q4.derived.mrope_section);

    // Qwen4 MTP matches target RoPE and inherits M-RoPE section/interleaving with matching rotary_dim=64.
    const r_mtp = try dm.validate(qwen4Target(), qwen4Mtp(), &diag);
    try t.expectEqual(@as(u32, 248320), r_mtp.vocab_size);
    try t.expectEqual(@as(f64, 10_000_000.0), r_mtp.rope_theta);
    try t.expectEqual(@as(u32, 64), r_mtp.rotary_dim);
    try t.expectEqual([3]u32{ 11, 11, 10 }, r_mtp.mrope_section.?);
    try t.expectEqual(true, r_mtp.mrope_interleaved.?);
    try t.expect(r_mtp.derived.vocab_size and r_mtp.derived.rope_theta and r_mtp.derived.mrope_section and r_mtp.derived.mrope_interleaved);

    // Inkling 2 target uses relative_bias (no target RoPE theta); tokenizer-less drafter borrows target tokenizer.
    const r_ink = try dm.validate(inkling2Target(), inkling2DFlash2(), &diag);
    try t.expectEqual(@as(u32, 2304 * 4), r_ink.input_encoder_width);
    try t.expect(r_ink.derived.input_encoder_width);
    try t.expect(r_ink.derived.target_depth);
    try t.expect(r_ink.derived.tokenizer_borrowed);

    // Pure typed scalar validation must remain well under 1 ms per call (separate from disk/SHA-256 I/O).
    const start_ns = std.Io.Clock.awake.now(t.io).toNanoseconds();
    const iters: usize = 256;
    for (0..iters) |_| {
        _ = try dm.validate(qwen4Target(), qwen4DFlash2(), &diag);
    }
    const elapsed_ns = std.Io.Clock.awake.now(t.io).toNanoseconds() - start_ns;
    try t.expect(@divFloor(elapsed_ns, @as(i96, iters)) < std.time.ns_per_ms);
}

test "draft_metadata: >=16 broken configs, no magic defaults, and checked M-RoPE doubling fail closed" {
    var diag: dm.Diagnostic = .{};

    // 1. Hidden size mismatch and missing hidden size.
    var d1 = qwen4DFlash2();
    d1.hidden_size = 4096;
    try t.expectError(error.HiddenSizeMismatch, dm.validate(qwen4Target(), d1, &diag));
    try t.expect(diag.len > 0);
    d1.hidden_size = null;
    try t.expectError(error.HiddenSizeMismatch, dm.validate(qwen4Target(), d1, &diag));

    // 2. Input encoder width mismatch.
    var d2 = qwen4DFlash2();
    d2.input_encoder_width = 2048 * 4;
    try t.expectError(error.InputEncoderWidthMismatch, dm.validate(qwen4Target(), d2, &diag));

    // 3. Out-of-range tap layer (respecting allow_final_norm_tap boundary).
    var d3 = qwen4DFlash2();
    const bad_taps = [_]u32{ 19, 23, 27, 31, 40 };
    d3.tap_layers = &bad_taps;
    try t.expectError(error.TapLayerOutOfRange, dm.validate(qwen4Target(), d3, &diag));
    var d3_ink = inkling2DFlash2();
    const bad_ink_taps = [_]u32{ 5, 23, 41, 49 };
    d3_ink.tap_layers = &bad_ink_taps;
    try t.expectError(error.TapLayerOutOfRange, dm.validate(inkling2Target(), d3_ink, &diag));

    // 4. Duplicate and empty tap layers.
    var d4 = qwen4DFlash2();
    const dup_taps = [_]u32{ 19, 23, 23, 31, 35 };
    d4.tap_layers = &dup_taps;
    try t.expectError(error.DuplicateTapLayer, dm.validate(qwen4Target(), d4, &diag));
    d4.tap_layers = &.{};
    try t.expectError(error.EmptyTapLayers, dm.validate(qwen4Target(), d4, &diag));

    // 5. Mismatched vocab, out-of-range draft_vocab_size, and mask_token_id.
    var d5 = qwen4DFlash2();
    d5.vocab_size = 151936;
    try t.expectError(error.VocabSizeMismatch, dm.validate(qwen4Target(), d5, &diag));
    d5 = qwen4DFlash2();
    d5.draft_vocab_size = 248321;
    try t.expectError(error.VocabSizeMismatch, dm.validate(qwen4Target(), d5, &diag));
    d5 = qwen4DFlash2();
    d5.mask_token_id = 248320;
    try t.expectError(error.MaskTokenOutOfRange, dm.validate(qwen4Target(), d5, &diag));

    // 6. Tokenizer identity mismatch, absent draft under require_both, and unverified draft without target.
    var d6 = qwen4DFlash2();
    d6.tokenizer = tok_b;
    try t.expectError(error.TokenizerIdentityMismatch, dm.validate(qwen4Target(), d6, &diag));
    d6.tokenizer = .absent;
    d6.tokenizer_policy = .require_both;
    try t.expectError(error.TokenizerIdentityMismatch, dm.validate(qwen4Target(), d6, &diag));
    var t6 = qwen4Target();
    t6.tokenizer = .absent;
    try t.expectError(error.TokenizerIdentityMismatch, dm.validate(t6, qwen4DFlash2(), &diag));

    // 7. Declared target depth mismatch.
    var d7 = qwen4DFlash2();
    d7.declared_target_depth = 48;
    try t.expectError(error.TargetDepthMismatch, dm.validate(qwen4Target(), d7, &diag));

    // 8. Checked M-RoPE sum mismatch, addition overflow, and doubling overflow (zero panic).
    var t8 = qwen4Target();
    t8.rope.mrope_section = .{ 11, 11, 11 };
    try t.expectError(error.MropeSectionMismatch, dm.validate(t8, qwen4Mtp(), &diag));
    t8.rope.mrope_section = .{ std.math.maxInt(u32), 1, 0 };
    try t.expectError(error.DimensionOverflow, dm.validate(t8, qwen4Mtp(), &diag));
    t8.rope.mrope_section = .{ 0x8000_0000, 0, 0 };
    try t.expectError(error.DimensionOverflow, dm.validate(t8, qwen4Mtp(), &diag));
    t8.rope.mrope_section = .{ 0x4000_0000, 0x4000_0000, 0 };
    try t.expectError(error.DimensionOverflow, dm.validate(t8, qwen4Mtp(), &diag));
    var d8 = qwen4DFlash2();
    d8.rope.mrope_section = .{ 0x8000_0000, 0, 0 };
    try t.expectError(error.DimensionOverflow, dm.validate(qwen4Target(), d8, &diag));

    // 9. Target mrope_interleaved=true without section and missing target head_dim for target mrope.
    var t9 = qwen4Target();
    t9.rope.mrope_section = null;
    t9.rope.mrope_interleaved = true;
    try t.expectError(error.MissingMropeSections, dm.validate(t9, qwen4Mtp(), &diag));
    t9 = qwen4Target();
    t9.rope.head_dim = null;
    try t.expectError(error.InvalidHeadGeometry, dm.validate(t9, qwen4DFlash2(), &diag));

    // 10. match_target rejects different explicit head_dim (even without M-RoPE) and mismatched interleaving.
    var t10_plain = qwen4Target();
    t10_plain.rope.mrope_section = null;
    t10_plain.rope.mrope_interleaved = null;
    var d10 = qwen4Mtp();
    d10.rope.head_dim = 128;
    try t.expectError(error.InvalidHeadGeometry, dm.validate(t10_plain, d10, &diag));
    try t.expectError(error.InvalidHeadGeometry, dm.validate(qwen4Target(), d10, &diag));
    d10.rope.head_dim = 256;
    _ = try dm.validate(t10_plain, d10, &diag);
    d10 = qwen4Mtp();
    d10.rope.mrope_interleaved = false;
    try t.expectError(error.MropeSectionMismatch, dm.validate(qwen4Target(), d10, &diag));

    // 11. No magic head_dim=128 or partial_rotary_factor=1.0 fallback when omitted.
    var d11 = inkling2DFlash2();
    d11.rope.head_dim = null;
    try t.expectError(error.InvalidHeadGeometry, dm.validate(inkling2Target(), d11, &diag));
    d11 = inkling2DFlash2();
    d11.rope.partial_rotary_factor = null;
    try t.expectError(error.RopeScalingMismatch, dm.validate(inkling2Target(), d11, &diag));

    // 12. match_target cannot bind to relative_bias target; rope_theta and scaling mismatches refused.
    var d12 = inkling2DFlash2();
    d12.rope_policy = .match_target;
    try t.expectError(error.RopeScalingMismatch, dm.validate(inkling2Target(), d12, &diag));
    var d12_mtp = qwen4Mtp();
    d12_mtp.rope.theta = 500_000.0;
    try t.expectError(error.RopeThetaMismatch, dm.validate(qwen4Target(), d12_mtp, &diag));
    d12_mtp = qwen4Mtp();
    d12_mtp.rope.rope_type = .yarn;
    try t.expectError(error.RopeScalingMismatch, dm.validate(qwen4Target(), d12_mtp, &diag));

    // 13. Non-positive or non-finite rope_theta.
    var d13 = qwen4DFlash2();
    d13.rope.theta = 0.0;
    try t.expectError(error.MissingRopeTheta, dm.validate(qwen4Target(), d13, &diag));
    d13.rope.theta = std.math.nan(f64);
    try t.expectError(error.MissingRopeTheta, dm.validate(qwen4Target(), d13, &diag));

    // 14. PLE invariants (non-divisible, mismatched product, disabled nonzero, overflow, drafter mismatch).
    var t14 = qwen4Target();
    t14.ple.ple_width = 17;
    try t.expectError(error.InvalidPleInvariants, dm.validate(t14, qwen4Mtp(), &diag));
    t14 = qwen4Target();
    t14.ple.ple_head_dim = 5;
    try t.expectError(error.InvalidPleInvariants, dm.validate(t14, qwen4Mtp(), &diag));
    t14 = qwen4Target();
    t14.ple.ple_heads = 0x10000;
    t14.ple.ple_head_dim = 0x10001;
    try t.expectError(error.DimensionOverflow, dm.validate(t14, qwen4Mtp(), &diag));
    var d14 = qwen4Mtp();
    d14.ple = .{ .enabled = true, .ple_heads = 8, .ple_head_dim = 2, .ple_width = 16, .ple_layer_count = 10 };
    try t.expectError(error.PleMetadataMismatch, dm.validate(qwen4Target(), d14, &diag));

    // 15. Invalid head geometry (q_heads not divisible by kv_heads).
    var d15 = qwen4DFlash2();
    d15.kv_heads = 3;
    try t.expectError(error.InvalidHeadGeometry, dm.validate(qwen4Target(), d15, &diag));

    // 16. Hidden * tap_count overflow.
    var t16 = qwen4Target();
    t16.hidden_size = std.math.maxInt(u32) / 2;
    var d16 = qwen4DFlash2();
    d16.hidden_size = t16.hidden_size;
    d16.input_encoder_width = null;
    try t.expectError(error.DimensionOverflow, dm.validate(t16, d16, &diag));
}

test "draft_metadata: hashTokenizerFile distinguishes absent vs read error vs oversized vs OOM" {
    const a = t.allocator;
    var dir_a = t.tmpDir(.{});
    defer dir_a.cleanup();
    var dir_b = t.tmpDir(.{});
    defer dir_b.cleanup();

    const path_a = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{dir_a.sub_path});
    defer a.free(path_a);
    const path_b = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{dir_b.sub_path});
    defer a.free(path_b);

    // Genuine absence returns .absent.
    try t.expectEqual(dm.TokenizerDigest.absent, try dm.hashTokenizerFile(a, t.io, path_a));

    // Readable matching files produce identical digests; modified file triggers TokenizerIdentityMismatch.
    try dir_a.dir.writeFile(t.io, .{ .sub_path = "tokenizer.json", .data = "{\"version\":\"1.0\",\"vocab\":{\"a\":0}}" });
    try dir_b.dir.writeFile(t.io, .{ .sub_path = "tokenizer.json", .data = "{\"version\":\"1.0\",\"vocab\":{\"a\":0}}" });
    const h_a = try dm.hashTokenizerFile(a, t.io, path_a);
    const h_b = try dm.hashTokenizerFile(a, t.io, path_b);
    var t_meta = qwen4Target();
    t_meta.tokenizer = h_a;
    var d_meta = qwen4DFlash2();
    d_meta.tokenizer = h_b;
    _ = try dm.validate(t_meta, d_meta, null);

    try dir_b.dir.writeFile(t.io, .{ .sub_path = "tokenizer.json", .data = "{\"version\":\"1.0\",\"vocab\":{\"a\":0,\"b\":1}}" });
    d_meta.tokenizer = try dm.hashTokenizerFile(a, t.io, path_b);
    try t.expectError(error.TokenizerIdentityMismatch, dm.validate(t_meta, d_meta, null));

    // Oversized file fails closed with TokenizerTooLarge (never silently returns .absent).
    try t.expectError(error.TokenizerTooLarge, dm.hashTokenizerFileLimited(a, t.io, path_a, 8));

    // Allocation failure fails closed with OutOfMemory.
    var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    try t.expectError(error.OutOfMemory, dm.hashTokenizerFile(failing.allocator(), t.io, path_a));

    // Unreadable directory named tokenizer.json triggers TokenizerReadFailed (even when running as root).
    var dir_bad = t.tmpDir(.{});
    defer dir_bad.cleanup();
    try dir_bad.dir.createDirPath(t.io, "tokenizer.json");
    const path_bad = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{dir_bad.sub_path});
    defer a.free(path_bad);
    try t.expectError(error.TokenizerReadFailed, dm.hashTokenizerFile(a, t.io, path_bad));
}
