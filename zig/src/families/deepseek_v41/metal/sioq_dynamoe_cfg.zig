//! Environment parsing, memory sizing, and MixedK aux validation for Metal SiOQ-DynaMoE.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const ks = @import("kernel_sources");
const env = @import("sys").environment;
const sioq = core.sioq_v098_types;
const sioq_hi = core.sioq_v098_hi;
const proto = core.sioq_dynamoe_proto;
const lru = core.sioq_dynamoe_lru;
const host = @import("dsv41");
const sioq_math = host.sioq_v098_math;
const experts_mod = @import("experts.zig");
const weights_mod = @import("weights.zig");
const e8m0_lut = @import("e8m0_lut.zig");
const Config = host.config.Config;
const ExpertPtrs = experts_mod.ExpertPtrs;

const meta = @import("sioq_dynamoe_meta.zig");
const Mode = meta.Mode;
const CommitMode = meta.CommitMode;
const MixedExpertMeta = meta.MixedExpertMeta;

pub fn parseHotSplitEnv() lru.HotSplit {
    const idx = env.read(u32, "TF_DSV41_DYNAMOE_HOT_SPLIT", 0) catch 0;
    return switch (idx) {
        1, 2 => .triple,
        3, 4 => .down,
        else => .hybrid21,
    };
}

pub fn parseModeEnv() Mode {
    const idx = env.read(u32, "TF_DSV41_DYNAMOE_MODE", 0) catch 0;
    return switch (idx) {
        1, 2 => .static,
        3 => .pinned,
        4, 5, 6 => .off,
        else => .adaptive,
    };
}

pub fn parseCommitModeEnv() CommitMode {
    const idx = env.read(u32, "TF_DSV41_DYNAMOE_COMMIT", 0) catch 0;
    return if (idx == 1) .prefill_sync else .async;
}

pub fn parsePinPctEnv(mode: Mode) u32 {
    if (mode == .pinned or mode == .static) return 100;
    const v = env.read(u32, "TF_DSV41_DYNAMOE_PIN_PCT", 70) catch 70;
    return @min(v, 100);
}

pub const AUTO_TRUNK_AND_HEADROOM_GIB: u64 = 36;
pub const AUTO_HOT_GIB_CAP: u64 = 256;

pub fn computeAutoHotGib(ws_gib: u64, cold_gib: u64) u64 {
    const reserve_gib = cold_gib +| AUTO_TRUNK_AND_HEADROOM_GIB;
    return @min(ws_gib -| reserve_gib, AUTO_HOT_GIB_CAP);
}

pub fn parseHotGibStr(raw_opt: ?[]const u8, ws_gib: u64, cold_gib: u64) !u64 {
    if (raw_opt) |raw| {
        const s = std.mem.trim(u8, raw, " \t\r\n");
        if (s.len > 0 and !std.ascii.eqlIgnoreCase(s, "auto")) {
            return std.fmt.parseInt(u64, s, 10) catch {
                if (!@import("builtin").is_test) std.log.err("dsv41 metal sioq-dynamoe: invalid TF_DSV41_DYNAMOE_HOT_GIB='{s}' (expected whole integer GiB or 'auto')", .{s});
                return error.InvalidHotGib;
            };
        }
    }
    return computeAutoHotGib(ws_gib, cold_gib);
}

pub fn parseHotGibEnv(device: mtl.Device, cold_total_bytes: u64, ws_gib_out: ?*u64) !u64 {
    const ws_gib = device.maxWorkingSet() >> 30;
    if (ws_gib_out) |p| p.* = ws_gib;
    const cold_gib = (cold_total_bytes + ((@as(u64, 1) << 30) - 1)) >> 30;
    const raw_opt: ?[]const u8 = env.path("TF_DSV41_DYNAMOE_HOT_GIB", env.Process.get(.{}, "TF_DSV41_DYNAMOE_HOT_GIB")) catch null;
    return parseHotGibStr(raw_opt, ws_gib, cold_gib);
}

pub const CptNaxChoice = enum { none, i8, bf };

pub fn selectCptNaxTiled(can_i8: bool, can_bf: bool) CptNaxChoice {
    if (can_bf) return .bf;
    if (can_i8) return .i8;
    return .none;
}

pub fn isSupportedRateQ4(rate_q4: u32) bool {
    return rate_q4 >= 8 and rate_q4 <= 16 and rate_q4 != 15;
}

/// Even-only rate_q4 set accepted in `SIOQ_TIER_MIXED_EXPERT_BANK (14)` banks: `{4, 6, 8, 10, 12}`.
pub fn isSupportedMixedRateQ4(rate_q4: u32) bool {
    return switch (rate_q4) {
        4, 6, 8, 10, 12 => true,
        else => false,
    };
}

/// Exact packed trellis data bytes for one expert of shape `(rows, cols)` at quarter-step `rate_q4`.
pub fn expectedExpertDataBytes(rows: u32, cols: u32, rate_q4: u32) u64 {
    return (@as(u64, rows) / 32) * @as(u64, cols) * @as(u64, rate_q4);
}

/// Minimum exact trellis scale bytes for one expert of shape `(rows, cols)` under `scale_mode`.
pub fn expectedExpertScaleBytes(rows: u32, cols: u32, scale_mode: u32) !u64 {
    if ((rows & 127) != 0 or (cols & 127) != 0) return error.BadExpertShape;
    const tr_cnt: u64 = rows / 128;
    const tc_cnt: u64 = cols / 128;
    return switch (scale_mode) {
        @backingInt(sioq.ScaleMode.tile128_fp16) => tr_cnt * tc_cnt * 2,
        @backingInt(sioq.ScaleMode.trellis_g128_f16) => @as(u64, rows) * tc_cnt * 2,
        @backingInt(sioq.ScaleMode.trellis_row_u4_g128) => @as(u64, rows) * (2 + ((tc_cnt + 1) >> 1)),
        else => error.Unsupported,
    };
}

/// Fail-closed parser & validator for `SIOQ_TIER_MIXED_EXPERT_BANK (14)` per-expert aux table
pub fn parseMixedExpertAux(
    gpa: std.mem.Allocator,
    aux_raw: []const u8,
    num_experts: u32,
    ep_lo: u32,
    ep_len: u32,
    rows: u32,
    cols: u32,
    layer_cb: u32,
    scale_mode: u32,
    td_data_bytes: u64,
    td_scale_bytes: u64,
) ![]sioq.ExpertTierEntry {
    const entry_sz = @sizeOf(sioq.ExpertTierEntry);
    const want_aux_bytes = std.math.mul(usize, num_experts, entry_sz) catch return error.BadSioqHeader;
    if (num_experts == 0 or ep_len == 0 or aux_raw.len != want_aux_bytes) return error.BadSioqHeader;
    if (@as(u64, ep_lo) + @as(u64, ep_len) > num_experts) return error.BadExpertShape;

    const min_scale = try expectedExpertScaleBytes(rows, cols, scale_mode);
    const out = try gpa.alloc(sioq.ExpertTierEntry, ep_len);
    errdefer gpa.free(out);

    for (0..ep_len) |loc| {
        const global_e: u32 = ep_lo + @as(u32, @intCast(loc));
        var ent: sioq.ExpertTierEntry = undefined;
        @memcpy(std.mem.asBytes(&ent), aux_raw[@as(usize, global_e) * entry_sz ..][0..entry_sz]);
        if (ent.expert_id != global_e) return error.BadSioqHeader;
        if (ent.sub_tier != @backingInt(sioq.Tier.trellis_i8)) return error.Unsupported;
        if (!isSupportedMixedRateQ4(ent.rate_q4)) return error.Unsupported;
        if (ent.codebook != layer_cb) return error.Unsupported;
        if ((ent.data_rel_off & 127) != 0) return error.BadSioqHeader;
        const want_data = expectedExpertDataBytes(rows, cols, ent.rate_q4);
        if (@as(u64, ent.data_bytes) != want_data) return error.BadSioqHeader;
        const data_end = std.math.add(u64, ent.data_rel_off, ent.data_bytes) catch return error.BadSioqHeader;
        if (data_end > td_data_bytes) return error.BadSioqHeader;
        if ((ent.scale_rel_off & 1) != 0 or @as(u64, ent.scale_bytes) < min_scale) return error.BadSioqHeader;
        const scale_end = std.math.add(u64, ent.scale_rel_off, ent.scale_bytes) catch return error.BadSioqHeader;
        if (scale_end > td_scale_bytes) return error.BadSioqHeader;
        out[loc] = ent;
    }
    return out;
}
