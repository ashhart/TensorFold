//! Native Ed25519 manifest envelope verifier for Myelin Hive v1: anti-downgrade, anti-rollback, strict schema.
const std = @import("std");
const schema = @import("hive_schema.zig");
const Allocator = std.mem.Allocator;
const Ed25519 = std.crypto.sign.Ed25519;

/// Verifies signed Ed25519 manifest against pinned key, refusing unsigned, zero-key, tamper, and rollback.
pub fn verifyEnvelope(
    a: Allocator,
    raw_json: []const u8,
    expected_chip_sku: ?[]const u8,
    pinned_pub_key: [32]u8,
    last_seen_revision: u64,
) !schema.VerifiedManifest {
    if (std.mem.allEqual(u8, &pinned_pub_key, 0)) return error.UnconfiguredPinnedKey;
    if (raw_json.len == 0 or raw_json.len > schema.max_manifest_bytes) return error.PayloadTooLarge;

    var parsed = std.json.parseFromSlice(std.json.Value, a, raw_json, .{
        .duplicate_field_behavior = .@"error",
        .max_value_len = schema.max_manifest_bytes,
    }) catch return error.InvalidJson;
    defer parsed.deinit();

    if (parsed.value != .object) return error.InvalidJson;
    const env = parsed.value.object;
    var it_env = env.iterator();
    while (it_env.next()) |e| {
        const k = e.key_ptr.*;
        if (!std.mem.eql(u8, k, "payload") and !std.mem.eql(u8, k, "signed") and
            !std.mem.eql(u8, k, "signature_ed25519") and !std.mem.eql(u8, k, "public_key_ed25519"))
        {
            return error.UnexpectedField;
        }
    }

    const signed_val = env.get("signed") orelse return error.UnsignedManifest;
    if (signed_val != .bool or !signed_val.bool) return error.UnsignedManifest;

    const sig_val = env.get("signature_ed25519") orelse return error.InvalidSignatureEncoding;
    if (sig_val != .string or sig_val.string.len != 128) return error.InvalidSignatureEncoding;
    var sig_bytes: [64]u8 = undefined;
    _ = std.fmt.hexToBytes(&sig_bytes, sig_val.string) catch return error.InvalidSignatureEncoding;

    if (env.get("public_key_ed25519")) |pk_val| {
        if (pk_val != .null) {
            if (pk_val != .string or pk_val.string.len != 64) return error.PublicKeyMismatch;
            var env_pk: [32]u8 = undefined;
            _ = std.fmt.hexToBytes(&env_pk, pk_val.string) catch return error.PublicKeyMismatch;
            if (!std.crypto.timing_safe.eql([32]u8, env_pk, pinned_pub_key)) return error.PublicKeyMismatch;
        }
    }

    const payload_val = env.get("payload") orelse return error.InvalidJson;
    if (payload_val != .object) return error.InvalidJson;

    const canonical = try schema.canonicalJsonAlloc(a, payload_val);
    defer a.free(canonical);

    const pk = Ed25519.PublicKey.fromBytes(pinned_pub_key) catch return error.InvalidPublicKey;
    const sig = Ed25519.Signature.fromBytes(sig_bytes);
    sig.verifyStrict(canonical, pk) catch return error.SignatureVerificationFailed;

    return parseVerifiedPayload(a, payload_val.object, expected_chip_sku, last_seen_revision);
}

fn parseVerifiedPayload(
    a: Allocator,
    obj: std.json.ObjectMap,
    expected_chip_sku: ?[]const u8,
    last_seen_revision: u64,
) !schema.VerifiedManifest {
    var it = obj.iterator();
    while (it.next()) |e| {
        const k = e.key_ptr.*;
        if (!std.mem.eql(u8, k, "schema") and !std.mem.eql(u8, k, "privacy") and
            !std.mem.eql(u8, k, "chip_sku") and !std.mem.eql(u8, k, "revision") and
            !std.mem.eql(u8, k, "winners") and !std.mem.eql(u8, k, "candidates"))
        {
            return error.UnexpectedField;
        }
    }

    const schema_v = obj.get("schema") orelse return error.UnsupportedSchema;
    if (schema_v != .string or !std.mem.eql(u8, schema_v.string, schema.schema_version)) return error.UnsupportedSchema;

    const chip_v = obj.get("chip_sku") orelse return error.InvalidChipSku;
    if (chip_v != .string or !schema.isValidChipSku(chip_v.string)) return error.InvalidChipSku;
    if (expected_chip_sku) |want| {
        if (!std.mem.eql(u8, chip_v.string, want)) return error.ChipSkuMismatch;
    }

    const rev_v = obj.get("revision") orelse return error.InvalidManifestEntry;
    if (rev_v != .integer or rev_v.integer < 0) return error.InvalidManifestEntry;
    const revision: u64 = @intCast(rev_v.integer);
    if (revision < last_seen_revision) return error.ManifestRollback;

    const winners_v = obj.get("winners") orelse return error.InvalidManifestEntry;
    const cands_v = obj.get("candidates") orelse return error.InvalidManifestEntry;
    if (winners_v != .array or cands_v != .array) return error.InvalidManifestEntry;
    if (winners_v.array.items.len > schema.max_manifest_winners or
        cands_v.array.items.len > schema.max_manifest_candidates)
    {
        return error.TooManyEntries;
    }

    const chip_owned = try a.dupe(u8, chip_v.string);
    errdefer a.free(chip_owned);
    const winners = try parseEntryList(a, chip_v.string, winners_v.array.items, true);
    errdefer {
        for (winners) |*e| e.deinit(a);
        a.free(winners);
    }
    const candidates = try parseEntryList(a, chip_v.string, cands_v.array.items, false);
    return .{ .chip_sku = chip_owned, .revision = revision, .winners = winners, .candidates = candidates };
}

fn parseEntryList(a: Allocator, chip_sku: []const u8, items: []const std.json.Value, is_winner: bool) ![]schema.ManifestEntry {
    const out = try a.alloc(schema.ManifestEntry, items.len);
    var built: usize = 0;
    errdefer {
        for (out[0..built]) |*e| e.deinit(a);
        a.free(out);
    }
    for (items) |item| {
        out[built] = try parseManifestEntry(a, chip_sku, item, is_winner);
        built += 1;
    }
    return out;
}

fn parseManifestEntry(a: Allocator, chip_sku: []const u8, val: std.json.Value, is_winner: bool) !schema.ManifestEntry {
    if (val != .object) return error.InvalidManifestEntry;
    const obj = val.object;
    var it = obj.iterator();
    while (it.next()) |e| {
        const k = e.key_ptr.*;
        const ok = std.mem.eql(u8, k, "id") or std.mem.eql(u8, k, "quantization") or
            std.mem.eql(u8, k, "codegen_rev") or std.mem.eql(u8, k, "op_kind") or
            std.mem.eql(u8, k, "shape_key") or std.mem.eql(u8, k, "schedule_dna") or
            std.mem.eql(u8, k, "witness_digest") or std.mem.eql(u8, k, "baseline_us") or
            std.mem.eql(u8, k, "candidate_us") or std.mem.eql(u8, k, "gain_pct") or
            std.mem.eql(u8, k, "confirmations") or (is_winner and std.mem.eql(u8, k, "revision"));
        if (!ok) return error.UnexpectedField;
    }

    const id_s = getStr(obj, "id") orelse return error.InvalidManifestEntry;
    const quant_s = getStr(obj, "quantization") orelse return error.InvalidQuantization;
    const rev_s = getStr(obj, "codegen_rev") orelse return error.InvalidCodegenRev;
    const op_s = getStr(obj, "op_kind") orelse return error.InvalidOpKind;
    const shape_s = getStr(obj, "shape_key") orelse return error.InvalidShapeKey;
    const witness_s = getStr(obj, "witness_digest") orelse return error.InvalidWitnessDigest;
    if (!schema.isValidSha256Hex(id_s)) return error.InvalidManifestEntry;
    if (!schema.isValidQuantization(quant_s)) return error.InvalidQuantization;
    if (!schema.isValidCodegenRev(rev_s)) return error.InvalidCodegenRev;
    if (!schema.isValidOpKind(op_s)) return error.InvalidOpKind;
    if (!schema.isValidShapeKey(shape_s)) return error.InvalidShapeKey;
    if (!schema.isValidSha256Hex(witness_s)) return error.InvalidWitnessDigest;

    const dna_val = obj.get("schedule_dna") orelse return error.InvalidScheduleDna;
    const dna = try schema.parseScheduleDnaValue(dna_val);

    const baseline_us = getFiniteNumber(obj, "baseline_us") orelse return error.InvalidTimings;
    const candidate_us = getFiniteNumber(obj, "candidate_us") orelse return error.InvalidTimings;
    const gain_pct = getFiniteNumber(obj, "gain_pct") orelse return error.InvalidTimings;
    if (baseline_us < schema.min_timing_us or candidate_us < schema.min_timing_us or baseline_us > 1e8 or candidate_us >= baseline_us or gain_pct <= 0) {
        return error.InvalidTimings;
    }

    const conf_v = obj.get("confirmations") orelse return error.InvalidManifestEntry;
    if (conf_v != .integer or conf_v.integer < 1) return error.InvalidManifestEntry;

    var entry_rev: u64 = 0;
    if (is_winner) {
        const er_v = obj.get("revision") orelse return error.InvalidManifestEntry;
        if (er_v != .integer or er_v.integer < 0) return error.InvalidManifestEntry;
        entry_rev = @intCast(er_v.integer);
    }

    const expected_id = try schema.computeScheduleId(a, chip_sku, rev_s, op_s, quant_s, dna, shape_s);
    if (!std.mem.eql(u8, id_s, &expected_id)) return error.ScheduleIdMismatch;

    var id_arr: [64]u8 = undefined;
    @memcpy(&id_arr, id_s);
    var witness_arr: [64]u8 = undefined;
    @memcpy(&witness_arr, witness_s);

    const q_dup = try a.dupe(u8, quant_s);
    errdefer a.free(q_dup);
    const r_dup = try a.dupe(u8, rev_s);
    errdefer a.free(r_dup);
    const o_dup = try a.dupe(u8, op_s);
    errdefer a.free(o_dup);
    const s_dup = try a.dupe(u8, shape_s);
    return .{
        .id = id_arr,
        .quantization = q_dup,
        .codegen_rev = r_dup,
        .op_kind = o_dup,
        .shape_key = s_dup,
        .schedule_dna = dna,
        .witness_digest = witness_arr,
        .baseline_us = baseline_us,
        .candidate_us = candidate_us,
        .gain_pct = gain_pct,
        .confirmations = @intCast(conf_v.integer),
        .revision = entry_rev,
    };
}

fn getStr(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = obj.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

fn getFiniteNumber(obj: std.json.ObjectMap, key: []const u8) ?f64 {
    const v = obj.get(key) orelse return null;
    const f: f64 = switch (v) {
        .integer => |n| @floatFromInt(n),
        .float => |x| x,
        else => return null,
    };
    return if (std.math.isFinite(f)) f else null;
}
