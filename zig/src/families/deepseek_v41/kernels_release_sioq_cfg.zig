//! Runtime config and CTA grid sizing for DeepSeek-V4.1 SiOQ CUDA expert kernels.
const std = @import("std");
const env = @import("sys").environment;
const hotTileR4 = @import("kernels_release_sioq.zig").hotTileR4;

pub const min_prompt_window_rows: u32 = 16;
pub const default_prompt_window_rows: u32 = 64;
pub const max_prompt_window_rows: u32 = 128;

var cached_prompt_window_rows: std.atomic.Value(u32) = std.atomic.Value(u32).init(0);
var cached_hot_cpasync: std.atomic.Value(u8) = std.atomic.Value(u8).init(0);
var cached_cpt_down_dec1: std.atomic.Value(u8) = std.atomic.Value(u8).init(0);
var cached_cpt_pf_cta: std.atomic.Value(u8) = std.atomic.Value(u8).init(0);
var cached_cpt_fp8_cta: std.atomic.Value(u8) = std.atomic.Value(u8).init(0);
var cached_cpt_fp8_dec: std.atomic.Value(u8) = std.atomic.Value(u8).init(0);
var cached_hot_pf_cpasync: std.atomic.Value(u8) = std.atomic.Value(u8).init(0);
var cached_cpt_scale_mult_init: std.atomic.Value(u8) = std.atomic.Value(u8).init(0);
var cached_cpt_scale_mult_bits: [3]std.atomic.Value(u32) = .{
    std.atomic.Value(u32).init(@bitCast(@as(f32, 1.0))),
    std.atomic.Value(u32).init(@bitCast(@as(f32, 1.0))),
    std.atomic.Value(u32).init(@bitCast(@as(f32, 1.0))),
};

/// Parses `TF_DSV41_CPT_SCALE_MULT` (`"w1,w3,w2"` or single scalar `"m"`; default `{1.0, 1.0, 1.0}`). Non-finite or
pub fn parseCptScaleMult(raw: ?[]const u8) [3]f32 {
    const def = [3]f32{ 1.0, 1.0, 1.0 };
    const text = raw orelse return def;
    const trimmed = std.mem.trim(u8, text, " \t\r\n");
    if (trimmed.len == 0) return def;

    var out: [3]f32 = def;
    var count: usize = 0;
    var it = std.mem.splitScalar(u8, trimmed, ',');
    while (it.next()) |part| {
        if (count >= 3) return def;
        const tok = std.mem.trim(u8, part, " \t\r\n");
        const v = std.fmt.parseFloat(f32, tok) catch return def;
        if (!std.math.isFinite(v) or v <= 0.0) return def;
        out[count] = v;
        count += 1;
    }
    if (count == 1) return .{ out[0], out[0], out[0] };
    if (count == 3) return out;
    return def;
}

/// Cached process-wide `TF_DSV41_CPT_SCALE_MULT` (Phase 2A Stage 1 forward-only de-shrink diagnostic hook).
pub fn cptScaleMult() [3]f32 {
    if (cached_cpt_scale_mult_init.load(.acquire) != 0) {
        return .{
            @bitCast(cached_cpt_scale_mult_bits[0].load(.monotonic)),
            @bitCast(cached_cpt_scale_mult_bits[1].load(.monotonic)),
            @bitCast(cached_cpt_scale_mult_bits[2].load(.monotonic)),
        };
    }
    const raw: ?[]const u8 = env.path("TF_DSV41_CPT_SCALE_MULT", env.Process.get(.{}, "TF_DSV41_CPT_SCALE_MULT")) catch null;
    const parsed = parseCptScaleMult(raw);
    for (0..3) |i| cached_cpt_scale_mult_bits[i].store(@bitCast(parsed[i]), .monotonic);
    cached_cpt_scale_mult_init.store(1, .release);
    return parsed;
}

pub fn parseBoolFlagDefault(raw: ?[]const u8, default_val: bool) bool {
    const text = raw orelse return default_val;
    const trimmed = std.mem.trim(u8, text, " \t\r\n");
    if (trimmed.len == 0) return default_val;
    if (std.mem.eql(u8, trimmed, "1") or
        std.ascii.eqlIgnoreCase(trimmed, "true") or
        std.ascii.eqlIgnoreCase(trimmed, "yes") or
        std.ascii.eqlIgnoreCase(trimmed, "on")) return true;
    if (std.mem.eql(u8, trimmed, "0") or
        std.ascii.eqlIgnoreCase(trimmed, "false") or
        std.ascii.eqlIgnoreCase(trimmed, "no") or
        std.ascii.eqlIgnoreCase(trimmed, "off")) return false;
    return default_val;
}

pub fn parseBoolFlag(raw: ?[]const u8) bool {
    return parseBoolFlagDefault(raw, false);
}

/// `TF_DS_HOT_CPASYNC`: enable 4-stage cp.async CTA-tiled hot MXFP4 expert kernels (default true; set =0 to disable).
pub fn hotCpAsyncEnabled() bool {
    const cur = cached_hot_cpasync.load(.acquire);
    if (cur != 0) return cur == 2;
    const on = env.read(bool, "TF_DS_HOT_CPASYNC", true) catch true;
    cached_hot_cpasync.store(if (on) 2 else 1, .release);
    return on;
}

/// `TF_DS_CPT_DOWN_DEC1=1`: enable 128-thread 4-way K-split `cpt_down_dec1` for n_rows <= 1 (default 0 for A-B-B-A).
pub fn cptDownDec1Enabled() bool {
    const cur = cached_cpt_down_dec1.load(.acquire);
    if (cur != 0) return cur == 2;
    const on = env.read(bool, "TF_DS_CPT_DOWN_DEC1", false) catch false;
    cached_cpt_down_dec1.store(if (on) 2 else 1, .release);
    return on;
}

/// `TF_DS_CPT_PF_CTA`: enable persistent 1-D `(cold_slot, rtile_BM64, col_BN64)` CTA-tiled CPT prefill kernels
pub fn cptPfCtaEnabled() bool {
    const cur = cached_cpt_pf_cta.load(.acquire);
    if (cur != 0) return cur == 2;
    const on = env.read(bool, "TF_DS_CPT_PF_CTA", true) catch true;
    cached_cpt_pf_cta.store(if (on) 2 else 1, .release);
    return on;
}

/// Persistent CTA cap for `tf_dsv41_sioq_cpt_{gateup,down}_cta`: 2 CTAs/SM x 48 SMs on GB10 (`__launch_bounds__(256,
pub const cpt_pf_cta_max_grid: u32 = 96;

/// `TF_DS_CPT_FP8_CTA`: enable persistent sm_121a block-scaled FP8 TC prefill kernels `cpt_{gateup,down}_fp8_cta`
pub fn cptFp8CtaEnabled() bool {
    const cur = cached_cpt_fp8_cta.load(.acquire);
    if (cur != 0) return cur == 2;
    const on = env.read(bool, "TF_DS_CPT_FP8_CTA", true) catch true;
    cached_cpt_fp8_cta.store(if (on) 2 else 1, .release);
    return on;
}

/// `TF_DS_CPT_FP8_DEC`: enable dedicated 0-spill CPT-FP8 decode kernels `cpt_{gateup,down}_dec{,1}_fp8` (default true;
pub fn cptFp8DecEnabled() bool {
    const cur = cached_cpt_fp8_dec.load(.acquire);
    if (cur != 0) return cur == 2;
    const on = env.read(bool, "TF_DS_CPT_FP8_DEC", true) catch true;
    cached_cpt_fp8_dec.store(if (on) 2 else 1, .release);
    return on;
}

/// Persistent CTA caps for `tf_dsv41_sioq_cpt_{gateup,down}_fp8_cta`: - gateup (BM=64, BN=64, 3 CTAs/SM x 48 SMs = 144
pub const cpt_fp8_gu_cta_max_grid: u32 = 144;
pub const cpt_fp8_dn_cta_max_grid: u32 = 96;

pub fn cptFp8CtaGridX(out_dim: u32, bn: u32, max_active: u32, n_rows: u32, topk: u32, cap: u32) u32 {
    const cols: u64 = @as(u64, out_dim) / @as(u64, bn);
    const pairs: u64 = @as(u64, n_rows) * @as(u64, @max(topk, 1));
    const max_rtiles: u64 = (pairs + 63) / 64 + @as(u64, max_active);
    return @intCast(@max(@as(u64, 1), @min(max_rtiles * cols, @as(u64, cap))));
}

/// `TF_DS_HOT_PF_CPASYNC=0`: opt out of high-occupancy L2-hinted cp.async `hot_{gateup,down}_pf_r4` (default ON —
pub fn hotPfCpAsyncEnabled() bool {
    const cur = cached_hot_pf_cpasync.load(.acquire);
    if (cur != 0) return cur == 2;
    const on = env.read(bool, "TF_DS_HOT_PF_CPASYNC", true) catch true;
    cached_hot_pf_cpasync.store(if (on) 2 else 1, .release);
    return on;
}

/// Bounded persistent CTA caps for `tf_dsv41_sioq_hot_{gateup,down}_pf_r4` (2 waves on 48 SMs).
pub const hot_pf_r4_gateup_max_grid: u32 = 288;
pub const hot_pf_r4_down_max_grid: u32 = 192;

/// Bounded CTA grid size for `tf_dsv41_sioq_hot_{gateup,down}_pf_r4`.
pub fn hotPfR4GridX(n: u32, max_active: u32, n_rows: u32, topk: u32, nb: u32) u32 {
    const t = hotTileR4(nb);
    const blocks: u64 = (@as(u64, n) + t.cols - 1) / t.cols;
    const pairs: u64 = @as(u64, n_rows) * @as(u64, @max(topk, 1));
    const max_rtiles: u64 = (pairs + t.pairs - 1) / t.pairs + @as(u64, max_active);
    const cap: u64 = if (nb == 2) hot_pf_r4_gateup_max_grid else hot_pf_r4_down_max_grid;
    return @intCast(@max(@as(u64, 1), @min(max_rtiles * blocks, cap)));
}

/// 1-D persistent CTA grid size for `tf_dsv41_sioq_cpt_{gateup,down}_cta`: `min(total_tiles_upper, 96)`. Builds
pub fn cptPfCtaGridX(out_dim: u32, max_active: u32, n_rows: u32, topk: u32) u32 {
    const cols: u64 = @as(u64, out_dim) / 64;
    const pairs: u64 = @as(u64, n_rows) * @as(u64, @max(topk, 1));
    const max_rtiles: u64 = (pairs + 63) / 64 + @as(u64, max_active);
    return @intCast(@max(@as(u64, 1), @min(max_rtiles * cols, @as(u64, cpt_pf_cta_max_grid))));
}

/// Parses `TF_DS_PROMPT_WINDOW_ROWS` (MiaAI 0051): rows <= window use the 64-thread CPT decode kernel instead of the
pub fn parsePromptWindowRows(raw: ?[]const u8) u32 {
    const text = raw orelse return default_prompt_window_rows;
    const trimmed = std.mem.trim(u8, text, " \t\r\n");
    if (trimmed.len == 0) return default_prompt_window_rows;
    const v = std.fmt.parseInt(u32, trimmed, 10) catch return default_prompt_window_rows;
    if (v < min_prompt_window_rows or v > max_prompt_window_rows) return default_prompt_window_rows;
    return v;
}

pub fn promptWindowRows() u32 {
    const cur = cached_prompt_window_rows.load(.acquire);
    if (cur != 0) return cur;
    const parsed = env.read(u32, "TF_DS_PROMPT_WINDOW_ROWS", default_prompt_window_rows) catch default_prompt_window_rows;
    cached_prompt_window_rows.store(parsed, .release);
    return parsed;
}
