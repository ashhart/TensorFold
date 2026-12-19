//! Unit and security invariant tests for SHA-256 KV lineage seals and UTF-8 checkpoint anchors.
const std = @import("std");
const tbl = @import("root.zig");

fn makeDigest(seed: u8) tbl.Digest {
    var out: tbl.Digest = undefined;
    for (&out, 0..) |*b, i| b.* = seed ^ @as(u8, @intCast((i * 29 + 13) & 0xff));
    return out;
}

fn makeModel(tag: u8) tbl.ModelLineage {
    return .{
        .model_digest = makeDigest(tag),
        .tokenizer_sha = makeDigest(tag +% 0x11),
        .kv_dtype_tag = 0x0001_0002 + @as(u32, tag),
        .rope_digest = makeDigest(tag +% 0x22),
    };
}

test "reasoning branch mode maps cleanly to warm turn echo rules and BranchKind" {
    try std.testing.expectEqual(tbl.BranchKind.stripped_reasoning, tbl.branchKindForReasoningMode(.stripped_think));
    try std.testing.expectEqual(tbl.BranchKind.keep_reasoning, tbl.branchKindForReasoningMode(.keep_reply));

    try std.testing.expectEqual(@as(?tbl.ReasoningBranchMode, .stripped_think), tbl.reasoningModeForBranchKind(.stripped_reasoning));
    try std.testing.expectEqual(@as(?tbl.ReasoningBranchMode, .keep_reply), tbl.reasoningModeForBranchKind(.keep_reasoning));
    try std.testing.expect(tbl.reasoningModeForBranchKind(.tool_fork) == null);
    try std.testing.expect(tbl.reasoningModeForBranchKind(.edit_resume) == null);

    try std.testing.expectEqual(tbl.BranchKind.stripped_reasoning, tbl.branchKindForWarmTurn(false, null, false));
    try std.testing.expectEqual(tbl.BranchKind.stripped_reasoning, tbl.branchKindForWarmTurn(false, true, false));
    try std.testing.expectEqual(tbl.BranchKind.keep_reasoning, tbl.branchKindForWarmTurn(false, false, false));

    try std.testing.expectEqual(tbl.BranchKind.keep_reasoning, tbl.branchKindForWarmTurn(true, true, true));
    try std.testing.expectEqual(tbl.BranchKind.stripped_reasoning, tbl.branchKindForWarmTurn(false, false, true));
}

test "shadow token hash and seal match domain-separated LE encoding and detect single-bit flips" {
    const model = makeModel(0x31);
    const tokens = [_]u32{ 101, 202, 303, 404 };
    const tok_sha = tbl.hashShadowTokens(&tokens);
    const kv_sha = makeDigest(0x77);
    const seal_strip = tbl.computeShadowSeal(model, .stripped_think, tokens.len, tok_sha, kv_sha);
    const seal_keep = tbl.computeShadowSeal(model, .keep_reply, tokens.len, tok_sha, kv_sha);

    try std.testing.expect(!std.mem.eql(u8, &seal_strip, &seal_keep));
    try std.testing.expectEqual(
        seal_strip,
        tbl.computeShadowSeal(model, .stripped_think, tokens.len, tok_sha, kv_sha),
    );

    var alt_model = model;
    alt_model.kv_dtype_tag ^= 1;
    try std.testing.expect(!std.mem.eql(
        u8,
        &seal_strip,
        &tbl.computeShadowSeal(alt_model, .stripped_think, tokens.len, tok_sha, kv_sha),
    ));
    try std.testing.expect(!std.mem.eql(u8, &model.weightRevisionSha(), &alt_model.weightRevisionSha()));

    var alt_tokens = tokens;
    alt_tokens[3] ^= 1;
    try std.testing.expect(!std.mem.eql(u8, &tok_sha, &tbl.hashShadowTokens(&alt_tokens)));
}

test "bindShadowHandoffToAnchor wires verified dual branches zero-copy into BranchLedger" {
    const model = makeModel(0x45);
    const rev = model.weightRevisionSha();
    const prefix_tokens = [_]u32{ 11, 22, 33, 44, 55, 66, 77, 88 };
    const tok_sha = tbl.hashShadowTokens(&prefix_tokens);
    const root_kv = makeDigest(0x90);
    const strip_kv = makeDigest(0x91);
    const keep_kv = makeDigest(0x92);

    const root_seal = tbl.computeBranchPrefixSeal(
        model,
        .keep_reasoning,
        null,
        prefix_tokens.len,
        0,
        true,
        tok_sha,
        root_kv,
    );

    const strip_shadow = tbl.computeShadowSeal(model, .stripped_think, prefix_tokens.len, tok_sha, strip_kv);
    const keep_shadow = tbl.computeShadowSeal(model, .keep_reply, prefix_tokens.len, tok_sha, keep_kv);

    const bound_strip = try tbl.bindShadowHandoffToAnchor(.{
        .model = model,
        .mode = .stripped_think,
        .committed_tokens = prefix_tokens.len,
        .shared_pages = 4,
        .prefix_tokens = &prefix_tokens,
        .kv_payload_sha256 = strip_kv,
        .shadow_seal = strip_shadow,
    }, root_seal.seal);

    const bound_keep = try tbl.bindShadowHandoffToAnchor(.{
        .model = model,
        .mode = .keep_reply,
        .committed_tokens = prefix_tokens.len,
        .shared_pages = 4,
        .prefix_tokens = &prefix_tokens,
        .kv_payload_sha256 = keep_kv,
        .shadow_seal = keep_shadow,
    }, root_seal.seal);

    var ledger = try tbl.BranchLedger.init(std.testing.allocator, .{ .max_branches = 8, .max_physical_pages = 32 });
    defer ledger.deinit();

    const root_id = try ledger.createRoot(.{
        .kind = .keep_reasoning,
        .anchor = .{
            .token_offset = prefix_tokens.len,
            .utf8_safe_boundary = true,
            .prefix_sha256 = tok_sha,
            .shared_pages = 0,
        },
        .total_tokens = prefix_tokens.len,
        .delta_pages = 4,
        .root_checkpoint_pages = 4,
        .weight_revision_sha = rev,
    });

    const strip_id = try ledger.forkBranch(.{
        .parent_branch_id = root_id,
        .kind = bound_strip.kind,
        .anchor = bound_strip.anchor,
        .total_tokens = 24,
        .delta_pages = 2,
        .weight_revision_sha = bound_strip.weight_revision_sha,
    });
    const keep_id = try ledger.forkBranch(.{
        .parent_branch_id = root_id,
        .kind = bound_keep.kind,
        .anchor = bound_keep.anchor,
        .total_tokens = 48,
        .delta_pages = 6,
        .weight_revision_sha = bound_keep.weight_revision_sha,
    });

    try std.testing.expectEqual(@as(u32, 12), ledger.snapshotStats().used_physical_pages);
    try std.testing.expectEqual(tbl.BranchKind.stripped_reasoning, ledger.getBranch(strip_id).?.kind);
    try std.testing.expectEqual(tbl.BranchKind.keep_reasoning, ledger.getBranch(keep_id).?.kind);

    var tampered = strip_shadow;
    tampered[0] ^= 0x80;
    try std.testing.expectError(error.ShadowSealMismatch, tbl.bindShadowHandoffToAnchor(.{
        .model = model,
        .mode = .stripped_think,
        .committed_tokens = prefix_tokens.len,
        .shared_pages = 4,
        .prefix_tokens = &prefix_tokens,
        .kv_payload_sha256 = strip_kv,
        .shadow_seal = tampered,
    }, root_seal.seal));

    try std.testing.expectError(error.TokenCountMismatch, tbl.bindShadowHandoffToAnchor(.{
        .model = model,
        .mode = .stripped_think,
        .committed_tokens = prefix_tokens.len + 1,
        .shared_pages = 4,
        .prefix_tokens = &prefix_tokens,
        .kv_payload_sha256 = strip_kv,
        .shadow_seal = strip_shadow,
    }, root_seal.seal));

    try std.testing.expectError(error.UnsafeUtf8Boundary, tbl.bindShadowHandoffToAnchor(.{
        .model = model,
        .mode = .stripped_think,
        .committed_tokens = prefix_tokens.len,
        .shared_pages = 4,
        .prefix_tokens = &prefix_tokens,
        .kv_payload_sha256 = strip_kv,
        .shadow_seal = strip_shadow,
        .utf8_safe_boundary = false,
    }, root_seal.seal));
}

test "verifyBranchPrefixSeal rejects every field mismatch and digest tamper fail-closed" {
    const model = makeModel(0x52);
    const parent = makeDigest(0x60);
    const tok_sha = makeDigest(0x61);
    const kv_sha = makeDigest(0x62);
    const valid = tbl.computeBranchPrefixSeal(model, .tool_fork, parent, 256, 4, true, tok_sha, kv_sha);

    try tbl.verifyBranchPrefixSeal(valid, model, .tool_fork, parent, 256, 4, tok_sha, kv_sha);

    var unsafe_seal = valid;
    unsafe_seal.utf8_safe_boundary = false;
    try std.testing.expectError(
        error.UnsafeUtf8Boundary,
        tbl.verifyBranchPrefixSeal(unsafe_seal, model, .tool_fork, parent, 256, 4, tok_sha, kv_sha),
    );
    try std.testing.expectError(
        error.ModelLineageMismatch,
        tbl.verifyBranchPrefixSeal(valid, makeModel(0x53), .tool_fork, parent, 256, 4, tok_sha, kv_sha),
    );
    try std.testing.expectError(
        error.BranchKindMismatch,
        tbl.verifyBranchPrefixSeal(valid, model, .edit_resume, parent, 256, 4, tok_sha, kv_sha),
    );
    try std.testing.expectError(
        error.ParentSealMismatch,
        tbl.verifyBranchPrefixSeal(valid, model, .tool_fork, null, 256, 4, tok_sha, kv_sha),
    );
    try std.testing.expectError(
        error.TokenOffsetMismatch,
        tbl.verifyBranchPrefixSeal(valid, model, .tool_fork, parent, 255, 4, tok_sha, kv_sha),
    );
    try std.testing.expectError(
        error.SharedPagesMismatch,
        tbl.verifyBranchPrefixSeal(valid, model, .tool_fork, parent, 256, 5, tok_sha, kv_sha),
    );
    try std.testing.expectError(
        error.TokenDigestMismatch,
        tbl.verifyBranchPrefixSeal(valid, model, .tool_fork, parent, 256, 4, makeDigest(0x63), kv_sha),
    );
    try std.testing.expectError(
        error.KvDigestMismatch,
        tbl.verifyBranchPrefixSeal(valid, model, .tool_fork, parent, 256, 4, tok_sha, makeDigest(0x64)),
    );

    var forged = valid;
    forged.seal[31] ^= 1;
    try std.testing.expectError(
        error.SealDigestMismatch,
        tbl.verifyBranchPrefixSeal(forged, model, .tool_fork, parent, 256, 4, tok_sha, kv_sha),
    );
}

test "UTF-8 checkpoint validation and floor snapping never split multibyte codepoints" {
    const text = "A\xc3\xa9\xe4\xb8\xad\xf0\x9f\x9a\x80Z";
    const safe_offsets = [_]usize{ 0, 1, 3, 6, 10, 11 };
    const unsafe_offsets = [_]usize{ 2, 4, 5, 7, 8, 9 };

    for (safe_offsets) |off| {
        try tbl.validateUtf8Checkpoint(text, off);
        try std.testing.expect(tbl.isUtf8Boundary(text, off));
        try std.testing.expectEqual(off, try tbl.snapUtf8BoundaryFloor(text, off));
    }
    for (unsafe_offsets) |off| {
        try std.testing.expectError(error.SplitsUtf8Codepoint, tbl.validateUtf8Checkpoint(text, off));
        try std.testing.expect(!tbl.isUtf8Boundary(text, off));
    }

    try std.testing.expectEqual(@as(usize, 1), try tbl.snapUtf8BoundaryFloor(text, 2));
    try std.testing.expectEqual(@as(usize, 3), try tbl.snapUtf8BoundaryFloor(text, 4));
    try std.testing.expectEqual(@as(usize, 3), try tbl.snapUtf8BoundaryFloor(text, 5));
    try std.testing.expectEqual(@as(usize, 6), try tbl.snapUtf8BoundaryFloor(text, 7));
    try std.testing.expectEqual(@as(usize, 6), try tbl.snapUtf8BoundaryFloor(text, 8));
    try std.testing.expectEqual(@as(usize, 6), try tbl.snapUtf8BoundaryFloor(text, 9));

    try std.testing.expectError(error.OffsetOutOfBounds, tbl.validateUtf8Checkpoint(text, text.len + 1));
    try std.testing.expectError(error.OffsetOutOfBounds, tbl.snapUtf8BoundaryFloor(text, text.len + 1));

    const bad_utf8 = [_]u8{ 'a', 0xff, 'b' };
    try std.testing.expectError(error.InvalidUtf8, tbl.validateUtf8Checkpoint(&bad_utf8, 1));
    try std.testing.expectError(error.InvalidUtf8, tbl.snapUtf8BoundaryFloor(&bad_utf8, 1));

    const overlong = [_]u8{ 0xc0, 0xaf };
    try std.testing.expectError(error.InvalidUtf8, tbl.validateUtf8Checkpoint(&overlong, 0));

    const tokens = [_]u32{ 1, 2, 3 };
    try std.testing.expectError(error.SplitsUtf8Codepoint, tbl.makeVerifiedAnchor(text, 8, 3, 2, &tokens));
    const anchor = try tbl.makeVerifiedAnchor(text, 6, 3, 2, &tokens);
    try std.testing.expect(anchor.utf8_safe_boundary);
    try std.testing.expectEqual(@as(u32, 3), anchor.token_offset);
    try std.testing.expectEqual(@as(u32, 2), anchor.shared_pages);
    try std.testing.expectEqual(tbl.hashShadowTokens(&tokens), anchor.prefix_sha256);
}
