//! Canonical execution-witness receipt signing (ephemeral P-256 ECDSA, IEEE-P1363 r||s) and top-k logit hashing.
const std = @import("std");
const api = @import("engine_api");
const parts = @import("witness_parts.zig");
const Sha256 = std.crypto.hash.sha2.Sha256;
const Allocator = std.mem.Allocator;

pub const Ecdsa = std.crypto.sign.ecdsa.EcdsaP256Sha256;
pub const receipt_domain = "tensorfold witness receipt v1";
pub const topk_domain = "tensorfold topk logits v1";
pub const zero_topk_hex: [64]u8 = @splat('0');

/// Exact canonical byte length of a witness receipt message (`witness_parts.field` framing of 8 fixed fields).
pub const receipt_msg_len: usize =
    (8 + receipt_domain.len) + (8 + 64) + (8 + 64) + (8 + 8) + (8 + 8) + (8 + 64) + (8 + 32) + (8 + 8);
pub const emitted_tokens_prefix = "|tokens=";
pub const emitted_tokens_suffix_len: usize = emitted_tokens_prefix.len + 64;
pub const receipt_msg_with_tokens_len: usize = receipt_msg_len + emitted_tokens_suffix_len;

pub const LogitEntry = struct {
    token_id: u32,
    logit: f32,
};

pub const Error = error{
    InvalidFieldLength,
    InvalidHex,
    InvalidPublicKey,
    NonFiniteLogit,
};

/// Generates an ephemeral RAM-only P-256 ECDSA keypair using OS CSPRNG entropy.
pub fn generateKeyPair(io: std.Io) !Ecdsa.KeyPair {
    var seed: [Ecdsa.KeyPair.seed_length]u8 = undefined;
    defer std.crypto.secureZero(u8, &seed);
    while (true) {
        try io.randomSecure(&seed);
        return Ecdsa.KeyPair.generateDeterministic(seed) catch continue;
    }
}

/// Returns the 130-char lowercase hex uncompressed SEC1 public key (`0x04 || x || y`).
pub fn pubkeyHex(kp: *const Ecdsa.KeyPair) [130]u8 {
    return std.fmt.bytesToHex(kp.public_key.toUncompressedSec1(), .lower);
}

pub fn isLowerHex(bytes: []const u8) bool {
    for (bytes) |c| {
        if (!((c >= '0' and c <= '9') or (c >= 'a' and c <= 'f'))) return false;
    }
    return true;
}

/// Appends one length-prefixed field (`u64 LE len || bytes`), matching `witness_parts.field`.
pub fn appendField(buf: []u8, pos: *usize, bytes: []const u8) void {
    std.mem.writeInt(u64, buf[pos.*..][0..8], bytes.len, .little);
    pos.* += 8;
    @memcpy(buf[pos.*..][0..bytes.len], bytes);
    pos.* += bytes.len;
}

/// Canonical receipt message bytes signed by `EcdsaP256Sha256` (IEEE-P1363 `r || s`).
pub fn receiptMessage(
    witness_hex: []const u8,
    binding_hex: []const u8,
    prompt_tokens: u64,
    completion_tokens: u64,
    topk_logit_sha256: []const u8,
    instance_hex: []const u8,
    epoch: u64,
) Error![receipt_msg_len]u8 {
    if (witness_hex.len != 64 or binding_hex.len != 64 or topk_logit_sha256.len != 64 or instance_hex.len != 32)
        return error.InvalidFieldLength;
    if (!isLowerHex(witness_hex) or !isLowerHex(binding_hex) or !isLowerHex(topk_logit_sha256) or !isLowerHex(instance_hex))
        return error.InvalidHex;
    var out: [receipt_msg_len]u8 = undefined;
    var pos: usize = 0;
    var pt: [8]u8 = undefined;
    var ct: [8]u8 = undefined;
    var ep: [8]u8 = undefined;
    std.mem.writeInt(u64, &pt, prompt_tokens, .little);
    std.mem.writeInt(u64, &ct, completion_tokens, .little);
    std.mem.writeInt(u64, &ep, epoch, .little);
    appendField(&out, &pos, receipt_domain);
    appendField(&out, &pos, witness_hex);
    appendField(&out, &pos, binding_hex);
    appendField(&out, &pos, &pt);
    appendField(&out, &pos, &ct);
    appendField(&out, &pos, topk_logit_sha256);
    appendField(&out, &pos, instance_hex);
    appendField(&out, &pos, &ep);
    std.debug.assert(pos == receipt_msg_len);
    return out;
}

/// SHA-256 digest of the canonical receipt message using `witness_parts.field` framing.
pub fn receiptDigest(
    witness_hex: []const u8,
    binding_hex: []const u8,
    prompt_tokens: u64,
    completion_tokens: u64,
    topk_logit_sha256: []const u8,
    instance_hex: []const u8,
    epoch: u64,
) [32]u8 {
    var h = Sha256.init(.{});
    var pt: [8]u8 = undefined;
    var ct: [8]u8 = undefined;
    var ep: [8]u8 = undefined;
    std.mem.writeInt(u64, &pt, prompt_tokens, .little);
    std.mem.writeInt(u64, &ct, completion_tokens, .little);
    std.mem.writeInt(u64, &ep, epoch, .little);
    parts.field(&h, receipt_domain);
    parts.field(&h, witness_hex);
    parts.field(&h, binding_hex);
    parts.field(&h, &pt);
    parts.field(&h, &ct);
    parts.field(&h, topk_logit_sha256);
    parts.field(&h, instance_hex);
    parts.field(&h, &ep);
    return h.finalResult();
}

/// Signs the canonical receipt message with P-256 ECDSA and encodes IEEE-P1363 `r || s` as 128 lowercase hex chars.
pub fn signReceipt(
    kp: *const Ecdsa.KeyPair,
    witness_hex: []const u8,
    binding_hex: []const u8,
    prompt_tokens: u64,
    completion_tokens: u64,
    topk_logit_sha256: []const u8,
    instance_hex: []const u8,
    epoch: u64,
    noise: ?[Ecdsa.noise_length]u8,
) ![128]u8 {
    const msg = try receiptMessage(witness_hex, binding_hex, prompt_tokens, completion_tokens, topk_logit_sha256, instance_hex, epoch);
    const sig = try kp.sign(&msg, noise);
    return std.fmt.bytesToHex(sig.toBytes(), .lower);
}

/// Verifies a 128-hex IEEE-P1363 P-256 signature against a 130-hex uncompressed SEC1 public key and receipt fields.
pub fn verifyReceipt(
    pubkey_hex: []const u8,
    sig_hex: []const u8,
    witness_hex: []const u8,
    binding_hex: []const u8,
    prompt_tokens: u64,
    completion_tokens: u64,
    topk_logit_sha256: []const u8,
    instance_hex: []const u8,
    epoch: u64,
) !void {
    const pk = try parsePubkeyHex(pubkey_hex);
    const sig = try parseSigHex(sig_hex);
    const msg = try receiptMessage(witness_hex, binding_hex, prompt_tokens, completion_tokens, topk_logit_sha256, instance_hex, epoch);
    try sig.verify(&msg, pk);
}

/// Deterministic SHA-256 over emitted token strings and optional uint32 token IDs, matching `witness.ts` `hashEmittedTokens`.
pub fn hashEmittedTokens(tokens: []const []const u8, token_ids: ?[]const u32) Error![32]u8 {
    if (tokens.len > std.math.maxInt(u32)) return error.InvalidFieldLength;
    var h = Sha256.init(.{});
    var len_buf: [4]u8 = undefined;
    std.mem.writeInt(u32, &len_buf, @intCast(tokens.len), .big);
    h.update(&len_buf);
    for (tokens) |tok| {
        if (tok.len > std.math.maxInt(u32)) return error.InvalidFieldLength;
        std.mem.writeInt(u32, &len_buf, @intCast(tok.len), .big);
        h.update(&len_buf);
        h.update(tok);
    }
    if (token_ids) |ids| {
        if (ids.len != tokens.len) return error.InvalidFieldLength;
        h.update("|ids");
        std.mem.writeInt(u32, &len_buf, @intCast(ids.len), .big);
        h.update(&len_buf);
        for (ids) |id| {
            std.mem.writeInt(u32, &len_buf, id, .big);
            h.update(&len_buf);
        }
    }
    return h.finalResult();
}

pub fn hashEmittedTokensHex(tokens: []const []const u8, token_ids: ?[]const u32) Error![64]u8 {
    return std.fmt.bytesToHex(try hashEmittedTokens(tokens, token_ids), .lower);
}

/// Canonical receipt message bytes with optional emitted-tokens binding (`|tokens=<64-hex>`), matching `witness.ts`.
pub fn receiptMessageWithTokens(
    witness_hex: []const u8,
    binding_hex: []const u8,
    prompt_tokens: u64,
    completion_tokens: u64,
    topk_logit_sha256: []const u8,
    instance_hex: []const u8,
    epoch: u64,
    emitted_tokens_sha256: []const u8,
) Error![receipt_msg_with_tokens_len]u8 {
    if (emitted_tokens_sha256.len != 64 or !isLowerHex(emitted_tokens_sha256)) return error.InvalidHex;
    const base = try receiptMessage(witness_hex, binding_hex, prompt_tokens, completion_tokens, topk_logit_sha256, instance_hex, epoch);
    var out: [receipt_msg_with_tokens_len]u8 = undefined;
    @memcpy(out[0..receipt_msg_len], &base);
    @memcpy(out[receipt_msg_len .. receipt_msg_len + emitted_tokens_prefix.len], emitted_tokens_prefix);
    @memcpy(out[receipt_msg_len + emitted_tokens_prefix.len ..], emitted_tokens_sha256);
    return out;
}

/// Signs the canonical receipt message bound to `emitted_tokens_sha256` with P-256 ECDSA (IEEE-P1363 `r || s`).
pub fn signReceiptWithTokens(
    kp: *const Ecdsa.KeyPair,
    witness_hex: []const u8,
    binding_hex: []const u8,
    prompt_tokens: u64,
    completion_tokens: u64,
    topk_logit_sha256: []const u8,
    instance_hex: []const u8,
    epoch: u64,
    emitted_tokens_sha256: []const u8,
    noise: ?[Ecdsa.noise_length]u8,
) ![128]u8 {
    const msg = try receiptMessageWithTokens(witness_hex, binding_hex, prompt_tokens, completion_tokens, topk_logit_sha256, instance_hex, epoch, emitted_tokens_sha256);
    const sig = try kp.sign(&msg, noise);
    return std.fmt.bytesToHex(sig.toBytes(), .lower);
}

/// Verifies a 128-hex P-256 signature bound to `emitted_tokens_sha256`.
pub fn verifyReceiptWithTokens(
    pubkey_hex: []const u8,
    sig_hex: []const u8,
    witness_hex: []const u8,
    binding_hex: []const u8,
    prompt_tokens: u64,
    completion_tokens: u64,
    topk_logit_sha256: []const u8,
    instance_hex: []const u8,
    epoch: u64,
    emitted_tokens_sha256: []const u8,
) !void {
    const pk = try parsePubkeyHex(pubkey_hex);
    const sig = try parseSigHex(sig_hex);
    const msg = try receiptMessageWithTokens(witness_hex, binding_hex, prompt_tokens, completion_tokens, topk_logit_sha256, instance_hex, epoch, emitted_tokens_sha256);
    try sig.verify(&msg, pk);
}

pub fn parsePubkeyHex(pubkey_hex: []const u8) !Ecdsa.PublicKey {
    if (pubkey_hex.len != 130 or !isLowerHex(pubkey_hex)) return error.InvalidPublicKey;
    var raw: [65]u8 = undefined;
    _ = std.fmt.hexToBytes(&raw, pubkey_hex) catch return error.InvalidHex;
    if (raw[0] != 0x04) return error.InvalidPublicKey;
    return Ecdsa.PublicKey.fromSec1(&raw);
}

pub fn parseSigHex(sig_hex: []const u8) !Ecdsa.Signature {
    if (sig_hex.len != 128 or !isLowerHex(sig_hex)) return error.InvalidHex;
    var raw: [64]u8 = undefined;
    _ = std.fmt.hexToBytes(&raw, sig_hex) catch return error.InvalidHex;
    return Ecdsa.Signature.fromBytes(raw);
}

const PackedPair = struct {
    token_id: u32,
    logit_bits: u32,

    fn lessThan(_: void, a: PackedPair, b: PackedPair) bool {
        return if (a.token_id != b.token_id) a.token_id < b.token_id else a.logit_bits < b.logit_bits;
    }
};

/// Deterministic SHA-256 over sorted per-step `(token_id, logit)` pairs; all-zero if empty, rejects NaN/Inf.
pub fn computeTopKLogitSha256(a: Allocator, steps: []const []const LogitEntry) ![32]u8 {
    if (steps.len == 0) return @splat(0);
    var h = Sha256.init(.{});
    parts.field(&h, topk_domain);
    var n_steps: [8]u8 = undefined;
    std.mem.writeInt(u64, &n_steps, steps.len, .little);
    parts.field(&h, &n_steps);
    var pairs: std.ArrayList(PackedPair) = .empty;
    defer pairs.deinit(a);
    var step_bytes: std.ArrayList(u8) = .empty;
    defer step_bytes.deinit(a);
    for (steps) |step| {
        pairs.clearRetainingCapacity();
        try pairs.ensureTotalCapacity(a, step.len);
        for (step) |entry| {
            if (!std.math.isFinite(entry.logit)) return error.NonFiniteLogit;
            const bits: u32 = if (entry.logit == 0) 0 else @bitCast(entry.logit);
            pairs.appendAssumeCapacity(.{ .token_id = entry.token_id, .logit_bits = bits });
        }
        std.mem.sort(PackedPair, pairs.items, {}, PackedPair.lessThan);
        step_bytes.clearRetainingCapacity();
        try step_bytes.resize(a, pairs.items.len * 8);
        for (pairs.items, 0..) |p, i| {
            std.mem.writeInt(u32, step_bytes.items[i * 8 ..][0..4], p.token_id, .little);
            std.mem.writeInt(u32, step_bytes.items[i * 8 + 4 ..][0..4], p.logit_bits, .little);
        }
        parts.field(&h, step_bytes.items);
    }
    return h.finalResult();
}

/// Computes `topk_logit_sha256` hex from collected engine `LogprobRow`s, or 64 zeros when none were collected.
pub fn computeLogprobRowsHex(a: Allocator, rows: []const api.LogprobRow) Allocator.Error![64]u8 {
    if (rows.len == 0) return zero_topk_hex;
    var entries: std.ArrayList(LogitEntry) = .empty;
    defer entries.deinit(a);
    var counts: std.ArrayList(usize) = .empty;
    defer counts.deinit(a);
    for (rows) |row| {
        if (row.count > row.ids.len) return zero_topk_hex;
        const start = entries.items.len;
        if (row.count > 0) {
            for (row.ids[0..row.count], row.logprobs[0..row.count]) |id, lp| {
                if (!std.math.isFinite(lp)) return zero_topk_hex;
                try entries.append(a, .{ .token_id = id, .logit = lp });
            }
        } else if (std.math.isFinite(row.logprob)) {
            try entries.append(a, .{ .token_id = row.token, .logit = row.logprob });
        } else {
            return zero_topk_hex;
        }
        try counts.append(a, entries.items.len - start);
    }
    const slices = try a.alloc([]const LogitEntry, counts.items.len);
    defer a.free(slices);
    var off: usize = 0;
    for (counts.items, 0..) |c, i| {
        slices[i] = entries.items[off .. off + c];
        off += c;
    }
    const digest = computeTopKLogitSha256(a, slices) catch return zero_topk_hex;
    return std.fmt.bytesToHex(digest, .lower);
}
