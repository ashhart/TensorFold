//! Strict `utq.v1` additive feature flag validation (`per_expert_bpw`, `rate_1p0`, `rate_high`).

const std = @import("std");
const fmt = @import("format.zig");
const AuxKind = @import("auxiliary.zig").Kind;

/// Parsed shard-level `required_features_json` flags relevant to shard validation.
pub const ShardFlags = struct {
    per_expert: bool = false,
    rate_high: bool = false,
};

/// Bitmask covering append-only `pairBit` indices `16..23` (`bpw_x2 = 13..16`, `cb = 1..2`).
pub const rate_high_pair_mask: u32 = 0x00FF_0000;

/// Bitmask covering the core 15 pairs (`bpw_x2 = 3..12`, bits `0..14`).
pub const core15_pair_mask: u32 = 0x0000_7FFF;

/// Validates shard `required_features_json` against known core features and allowed auxiliary kinds.
pub fn parseShardFeatures(arena: std.mem.Allocator, raw: []const u8, allowed: std.EnumSet(AuxKind)) !ShardFlags {
    var flags: ShardFlags = .{};
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, arena, raw, .{}) catch return error.UnsupportedRequiredFeature;
    if (parsed != .array) return error.UnsupportedRequiredFeature;
    for (parsed.array.items) |item| {
        if (item != .string) return error.UnsupportedRequiredFeature;
        if (std.mem.eql(u8, item.string, "per_expert_bpw")) flags.per_expert = true;
        if (std.mem.eql(u8, item.string, "rate_high")) flags.rate_high = true;
        if (fmt.isKnownFeature(item.string)) continue;
        const kind = std.meta.stringToEnum(AuxKind, item.string) orelse return error.UnsupportedRequiredFeature;
        if (!allowed.contains(kind)) return error.UnsupportedRequiredFeature;
    }
    return flags;
}

/// Enforces strict iff on shard `rate_high` declaration versus use of `bpw_x2 >= 13`.
pub fn checkShardRateHigh(has_rate_high: bool, declared_rate_high: bool) !void {
    if (has_rate_high != declared_rate_high) return error.UnsupportedRequiredFeature;
}

fn objectHasFeature(obj: std.json.ObjectMap, name: []const u8) bool {
    const list = obj.get("required_features") orelse return false;
    if (list != .array) return false;
    for (list.array.items) |item| {
        if (item == .string and std.mem.eql(u8, item.string, name)) return true;
    }
    return false;
}

/// Enforces strict iff on `rate_high` in `utq_config.json` and complete-mode `config.json`.
pub fn checkManifestRateHigh(cfg: std.json.ObjectMap, model: ?std.json.ObjectMap, has_rate_high: bool) !void {
    if (has_rate_high != objectHasFeature(cfg, "rate_high")) return error.UnsupportedRequiredFeature;
    const m = model orelse return;
    const qv = m.get("quantization_config") orelse .null;
    if (qv == .null) {
        if (has_rate_high) return error.UnsupportedRequiredFeature;
        return;
    }
    if (qv != .object) return error.UnsupportedRequiredFeature;
    if (has_rate_high != objectHasFeature(qv.object, "rate_high")) return error.UnsupportedRequiredFeature;
}

test "feature_checks: shard and manifest rate_high iff rejects missing and unused declarations" {
    try checkShardRateHigh(false, false);
    try checkShardRateHigh(true, true);
    try std.testing.expectError(error.UnsupportedRequiredFeature, checkShardRateHigh(true, false));
    try std.testing.expectError(error.UnsupportedRequiredFeature, checkShardRateHigh(false, true));

    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const flags = try parseShardFeatures(a, "[\"lsb_ring\",\"rate_1p0\",\"rate_high\",\"per_expert_bpw\"]", .empty);
    try std.testing.expect(flags.per_expert and flags.rate_high);
    try std.testing.expectError(error.UnsupportedRequiredFeature, parseShardFeatures(a, "[\"future_feat\"]", .empty));

    const cfg_hi = (try std.json.parseFromSliceLeaky(std.json.Value, a, "{\"required_features\":[\"rate_high\"]}", .{})).object;
    const cfg_lo = (try std.json.parseFromSliceLeaky(std.json.Value, a, "{\"required_features\":[]}", .{})).object;
    const empty_model = (try std.json.parseFromSliceLeaky(std.json.Value, a, "{}", .{})).object;
    try std.testing.expectError(error.UnsupportedRequiredFeature, checkManifestRateHigh(cfg_hi, empty_model, true));
    try checkManifestRateHigh(cfg_lo, empty_model, false);
    const null_q_model = (try std.json.parseFromSliceLeaky(std.json.Value, a, "{\"quantization_config\":null}", .{})).object;
    try checkManifestRateHigh(cfg_lo, null_q_model, false);
    try std.testing.expectError(error.UnsupportedRequiredFeature, checkManifestRateHigh(cfg_hi, null_q_model, true));
    const model_other = (try std.json.parseFromSliceLeaky(
        std.json.Value,
        a,
        "{\"quantization_config\":{\"quant_method\":\"other\",\"required_features\":[]}}",
        .{},
    )).object;
    try std.testing.expectError(error.UnsupportedRequiredFeature, checkManifestRateHigh(cfg_hi, model_other, true));
}
