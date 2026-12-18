//! SHA-256 KV-prefix lineage seal binding and UTF-8 checkpoint anchor validation.
const std = @import("std");
const lineage = @import("lineage.zig");

pub const Sha256 = std.crypto.hash.sha2.Sha256;
pub const Digest = [Sha256.digest_length]u8;
pub const BranchKind = lineage.BranchKind;
pub const CheckpointAnchor = lineage.CheckpointAnchor;

/// Reasoning retention mode aligned with background warm and shadow-prefill dual branches.
pub const ReasoningBranchMode = enum(u8) {
    stripped_think = 0,
    keep_reply = 1,
};

/// Immutable model, tokenizer, KV format, and positional identity bound into branch seals.
pub const ModelLineage = struct {
    model_digest: Digest,
    tokenizer_sha: Digest,
    kv_dtype_tag: u32,
    rope_digest: Digest,

    pub fn eql(a: ModelLineage, b: ModelLineage) bool {
        return a.kv_dtype_tag == b.kv_dtype_tag and
            std.mem.eql(u8, &a.model_digest, &b.model_digest) and
            std.mem.eql(u8, &a.tokenizer_sha, &b.tokenizer_sha) and
            std.mem.eql(u8, &a.rope_digest, &b.rope_digest);
    }

    /// Canonical SHA-256 weight revision digest bridging ModelLineage into BranchLedger.
    pub fn weightRevisionSha(self: ModelLineage) Digest {
        var h = Sha256.init(.{});
        h.update("tf.turn_branch_ledger.weight_rev.v1\x00");
        h.update(&self.model_digest);
        h.update(&self.tokenizer_sha);
        hashLe(&h, u32, self.kv_dtype_tag);
        h.update(&self.rope_digest);
        var out: Digest = undefined;
        h.final(&out);
        return out;
    }
};

/// Cryptographic SHA-256 prefix seal binding a ledger branch to model lineage and KV payload.
pub const PrefixLineageSeal = struct {
    model: ModelLineage,
    kind: BranchKind,
    parent_seal: ?Digest,
    token_offset: u32,
    shared_pages: u32,
    utf8_safe_boundary: bool,
    prefix_tokens_sha256: Digest,
    kv_payload_sha256: Digest,
    seal: Digest,
};

/// Verified shadow-prefill handoff payload bound into a zero-copy ledger checkpoint anchor.
pub const ShadowHandoffInput = struct {
    model: ModelLineage,
    mode: ReasoningBranchMode,
    committed_tokens: u32,
    shared_pages: u32,
    prefix_tokens: []const u32,
    kv_payload_sha256: Digest,
    shadow_seal: Digest,
    utf8_safe_boundary: bool = true,
};

/// Result of binding a verified shadow-prefill handoff to a ledger-ready checkpoint anchor.
pub const BoundShadowAnchor = struct {
    kind: BranchKind,
    weight_revision_sha: Digest,
    anchor: CheckpointAnchor,
    seal: PrefixLineageSeal,
};

pub const Utf8AnchorError = error{
    OffsetOutOfBounds,
    InvalidUtf8,
    SplitsUtf8Codepoint,
};

pub const SealVerifyError = error{
    UnsafeUtf8Boundary,
    ModelLineageMismatch,
    BranchKindMismatch,
    ParentSealMismatch,
    TokenOffsetMismatch,
    SharedPagesMismatch,
    TokenCountMismatch,
    TokenDigestMismatch,
    KvDigestMismatch,
    SealDigestMismatch,
    ShadowSealMismatch,
};

/// Maps a shadow-prefill reasoning branch mode to its canonical BranchLedger kind.
pub fn branchKindForReasoningMode(mode: ReasoningBranchMode) BranchKind {
    return switch (mode) {
        .stripped_think => .stripped_reasoning,
        .keep_reply => .keep_reasoning,
    };
}

/// Maps explicit reasoning branch kinds back to ReasoningBranchMode; derived forks return null.
pub fn reasoningModeForBranchKind(kind: BranchKind) ?ReasoningBranchMode {
    return switch (kind) {
        .stripped_reasoning => .stripped_think,
        .keep_reasoning => .keep_reply,
        .tool_fork, .edit_resume => null,
    };
}

/// Selects keep_reasoning or stripped_reasoning matching warm turn echo and clear_thinking rules.
pub fn branchKindForWarmTurn(
    echoes_reasoning: bool,
    clear_thinking: ?bool,
    has_prior_assistant: bool,
) BranchKind {
    const keep = if (has_prior_assistant) echoes_reasoning else (clear_thinking == false);
    return if (keep) .keep_reasoning else .stripped_reasoning;
}

/// Computes canonical SHA-256 over little-endian u32 tokens matching shadow_prefill.hashTokens.
pub fn hashShadowTokens(tokens: []const u32) Digest {
    var h = Sha256.init(.{});
    h.update("tf.shadow_prefill.tokens.v1\x00");
    for (tokens) |tok| hashLe(&h, u32, tok);
    hashLe(&h, u64, @as(u64, tokens.len));
    var out: Digest = undefined;
    h.final(&out);
    return out;
}

/// Computes the shadow-prefill handoff seal matching server/shadow_prefill.computeSeal byte-for-byte.
pub fn computeShadowSeal(
    model: ModelLineage,
    mode: ReasoningBranchMode,
    committed_tokens: u32,
    committed_tokens_sha256: Digest,
    kv_payload_sha256: Digest,
) Digest {
    var h = Sha256.init(.{});
    h.update("tf.shadow_prefill.seal.v1\x00");
    h.update(&model.model_digest);
    h.update(&model.tokenizer_sha);
    hashLe(&h, u32, model.kv_dtype_tag);
    h.update(&model.rope_digest);
    h.update(&.{@backingInt(mode)});
    hashLe(&h, u32, committed_tokens);
    h.update(&committed_tokens_sha256);
    h.update(&kv_payload_sha256);
    var out: Digest = undefined;
    h.final(&out);
    return out;
}

/// Computes a chained SHA-256 prefix seal binding branch lineage, parent seal, tokens, and KV payload.
pub fn computeBranchPrefixSeal(
    model: ModelLineage,
    kind: BranchKind,
    parent_seal: ?Digest,
    token_offset: u32,
    shared_pages: u32,
    utf8_safe_boundary: bool,
    prefix_tokens_sha256: Digest,
    kv_payload_sha256: Digest,
) PrefixLineageSeal {
    var h = Sha256.init(.{});
    h.update("tf.turn_branch_ledger.prefix_seal.v1\x00");
    h.update(&model.model_digest);
    h.update(&model.tokenizer_sha);
    hashLe(&h, u32, model.kv_dtype_tag);
    h.update(&model.rope_digest);
    h.update(&.{@backingInt(kind)});
    h.update(&.{@intFromBool(parent_seal != null)});
    if (parent_seal) |ps| h.update(&ps);
    hashLe(&h, u32, token_offset);
    hashLe(&h, u32, shared_pages);
    h.update(&.{@intFromBool(utf8_safe_boundary)});
    h.update(&prefix_tokens_sha256);
    h.update(&kv_payload_sha256);
    var out: Digest = undefined;
    h.final(&out);
    return .{
        .model = model,
        .kind = kind,
        .parent_seal = parent_seal,
        .token_offset = token_offset,
        .shared_pages = shared_pages,
        .utf8_safe_boundary = utf8_safe_boundary,
        .prefix_tokens_sha256 = prefix_tokens_sha256,
        .kv_payload_sha256 = kv_payload_sha256,
        .seal = out,
    };
}

/// Fail-closed verification of a PrefixLineageSeal against expected lineage, parent, tokens, and KV.
pub fn verifyBranchPrefixSeal(
    bound: PrefixLineageSeal,
    expected_model: ModelLineage,
    expected_kind: BranchKind,
    expected_parent_seal: ?Digest,
    expected_token_offset: u32,
    expected_shared_pages: u32,
    expected_tokens_sha256: Digest,
    expected_kv_sha256: Digest,
) SealVerifyError!void {
    if (!bound.utf8_safe_boundary) return error.UnsafeUtf8Boundary;
    if (!bound.model.eql(expected_model)) return error.ModelLineageMismatch;
    if (bound.kind != expected_kind) return error.BranchKindMismatch;
    if (!optionalDigestEql(bound.parent_seal, expected_parent_seal)) return error.ParentSealMismatch;
    if (bound.token_offset != expected_token_offset) return error.TokenOffsetMismatch;
    if (bound.shared_pages != expected_shared_pages) return error.SharedPagesMismatch;
    if (!std.mem.eql(u8, &bound.prefix_tokens_sha256, &expected_tokens_sha256)) {
        return error.TokenDigestMismatch;
    }
    if (!std.mem.eql(u8, &bound.kv_payload_sha256, &expected_kv_sha256)) {
        return error.KvDigestMismatch;
    }
    const recomputed = computeBranchPrefixSeal(
        bound.model,
        bound.kind,
        bound.parent_seal,
        bound.token_offset,
        bound.shared_pages,
        bound.utf8_safe_boundary,
        bound.prefix_tokens_sha256,
        bound.kv_payload_sha256,
    );
    if (!std.mem.eql(u8, &recomputed.seal, &bound.seal)) return error.SealDigestMismatch;
}

/// Verifies a shadow-prefill handoff receipt and produces a ledger-ready anchor and lineage seal.
pub fn bindShadowHandoffToAnchor(
    input: ShadowHandoffInput,
    parent_seal: ?Digest,
) SealVerifyError!BoundShadowAnchor {
    if (!input.utf8_safe_boundary) return error.UnsafeUtf8Boundary;
    if (input.prefix_tokens.len != input.committed_tokens) return error.TokenCountMismatch;
    const tokens_sha = hashShadowTokens(input.prefix_tokens);
    const expected_shadow = computeShadowSeal(
        input.model,
        input.mode,
        input.committed_tokens,
        tokens_sha,
        input.kv_payload_sha256,
    );
    if (!std.mem.eql(u8, &expected_shadow, &input.shadow_seal)) {
        return error.ShadowSealMismatch;
    }
    const kind = branchKindForReasoningMode(input.mode);
    const prefix_seal = computeBranchPrefixSeal(
        input.model,
        kind,
        parent_seal,
        input.committed_tokens,
        input.shared_pages,
        true,
        tokens_sha,
        input.kv_payload_sha256,
    );
    return .{
        .kind = kind,
        .weight_revision_sha = input.model.weightRevisionSha(),
        .anchor = .{
            .token_offset = input.committed_tokens,
            .utf8_safe_boundary = true,
            .prefix_sha256 = tokens_sha,
            .shared_pages = input.shared_pages,
        },
        .seal = prefix_seal,
    };
}

/// Fails closed unless text is valid UTF-8 and byte_offset lands on a codepoint boundary.
pub fn validateUtf8Checkpoint(text: []const u8, byte_offset: usize) Utf8AnchorError!void {
    if (byte_offset > text.len) return error.OffsetOutOfBounds;
    if (!std.unicode.utf8ValidateSlice(text)) return error.InvalidUtf8;
    if (byte_offset < text.len and (text[byte_offset] & 0xC0) == 0x80) {
        return error.SplitsUtf8Codepoint;
    }
}

/// Returns true iff text is valid UTF-8 and byte_offset does not split a multibyte codepoint.
pub fn isUtf8Boundary(text: []const u8, byte_offset: usize) bool {
    validateUtf8Checkpoint(text, byte_offset) catch return false;
    return true;
}

/// Returns the largest valid UTF-8 codepoint boundary at or before byte_offset without splitting.
pub fn snapUtf8BoundaryFloor(text: []const u8, byte_offset: usize) Utf8AnchorError!usize {
    if (byte_offset > text.len) return error.OffsetOutOfBounds;
    if (!std.unicode.utf8ValidateSlice(text)) return error.InvalidUtf8;
    var pos = byte_offset;
    while (pos > 0 and pos < text.len and (text[pos] & 0xC0) == 0x80) {
        pos -= 1;
    }
    return pos;
}

/// Validates a UTF-8 byte checkpoint and constructs a verified CheckpointAnchor over prefix_tokens.
pub fn makeVerifiedAnchor(
    text: []const u8,
    byte_offset: usize,
    token_offset: u32,
    shared_pages: u32,
    prefix_tokens: []const u32,
) Utf8AnchorError!CheckpointAnchor {
    try validateUtf8Checkpoint(text, byte_offset);
    return .{
        .token_offset = token_offset,
        .utf8_safe_boundary = true,
        .prefix_sha256 = hashShadowTokens(prefix_tokens),
        .shared_pages = shared_pages,
    };
}

pub fn optionalDigestEql(a: ?Digest, b: ?Digest) bool {
    if (a == null and b == null) return true;
    if (a == null or b == null) return false;
    return std.mem.eql(u8, &a.?, &b.?);
}

fn hashLe(h: *Sha256, comptime T: type, value: T) void {
    const le = std.mem.nativeToLittle(T, value);
    h.update(std.mem.asBytes(&le));
}
