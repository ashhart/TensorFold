//! AGX Thor's (sm_110) prompt hyper-connection read-out on tcgen05 (thor_hc.cu). The lane path (readoutKeep with the
//! checkpoint's bf16 hc weights) makes five passes over a pass's streams: normalize, the down projection on qmmf.cu, the
//! activation, the up projection on the Thor lane, the mix. Here two kernels read the streams once each: tf_thor_hc_down
//! (the norm in front of the MMAs, the K slices added in order behind them, then the activation and inject gates, and
//! each row's 1 / rms values) and tf_thor_hc_upmix (a CTA a 128-row x 64-dim tile, two CTAs a multiprocessor: the four
//! streams' up projections, then the mix with the normed streams recomputed from h and those 1 / rms values), after
//! tf_thor_hc_tile has put both weights into the MMAs' blocks inside the lane path's unused up rows. Same products in the
//! same order and the same roundings: the lane path's bits. The write-backs in front of the read-outs
//! (tf_thor_hc_wb_slices / tf_thor_hc_wb_moe: glue._hc_writeback's arithmetic, every load before the first store) go
//! with them. The default on compute capability 11.0 for prompt passes of min_rows rows or more; TF_THOR_HC=0, smaller
//! passes, any other GPU or build keep the lane path and the generic write-backs. The write-backs read only what the sums
//! need (the same values in the same order: the same bits): tf_thor_hc_wb_moe takes the shared expert's slot from the
//! shared expert's own fp32 rows, so those passes skip fn_shared_scatter, and tf_thor_hc_wb_slices adds the part's zero
//! slice as +0.0 without reading it; TF_THOR_HC_LEAN=0 keeps the scatter and the zero slice's reads.
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");

pub const env = "TF_THOR_HC";
/// TF_THOR_HC_LEAN=0: the batch scatters the shared expert's rows into y's last slot again (fn_shared_scatter) and the
/// slices write-back reads the zero slice.
pub const lean_env = "TF_THOR_HC_LEAN";
/// The MoE combine's routed slots (production's formula, HD-2026-11-01-65): bf16 (the default: the down epilogue rounds
/// each slot once to bf16, thor_experts.cu V_Y16, and tf_thor_hc_wb_moe16 sums them widened) or fp32 (the kill switch:
/// the fp32 slots and tf_thor_hc_wb_moe, the earlier bits).
pub const slots_env = "TF_THOR_MOE_SLOTS";
/// Target 1B controls: pre-tiled weight cache, 1280-row (20 MiB) L2-pinned strip tiling, and 516 TF MXFP8 down.
pub const cache_env = "TF_THOR_HC_CACHE";
pub const strip_rows_env = "TF_THOR_HC_STRIP_ROWS";
pub const fp8_env = "TF_THOR_HC_FP8";
pub const l2_pin_env = "TF_THOR_HC_L2_PIN";
/// 2-kernel L2-pinned strip-fused wb_down64 -> upmix_128 (opt-in via TF_THOR_HC_STRIP_FUSE=1; default OFF in favor of 3-kernel L2-hot strips).
pub const strip_fuse_env = "TF_THOR_HC_STRIP_FUSE";
/// 100% lossless BF16 BR (s.part) & SH (s.shared_out) on 1-rank prompt (default ON on 35B d8; =0 kill switch).
pub const bf16_br_env = "TF_THOR_HC_BF16_BR";
/// v12 Track M1 master toggle (`TF_THOR_V12_HC=0` falls back cleanly to v11 serial S=1280 HC).
pub const v12_env = "TF_THOR_V12_HC";
/// M1 L2-resident direct-RINV strip pipeline (default ON on 35B d8; =0 kill switch falls back to v11 serial).
pub const pingpong_env = "TF_THOR_HC_PINGPONG";
/// 2-stream ping-pong overlap for M1 (default ON on 35B d8; =0 forces 1-stream strips).
pub const pingpong_2stream_env = "TF_THOR_HC_2STREAM";
/// 2-stream CUDA-Graph capture/replay for M1 (`GRAPH2 S=640 M64_S2+U256`, -134.9 ms / 1.16x; =0 disables graph capture).
pub const graph_env = "TF_THOR_HC_GRAPH";
/// Strip height override for M1 direct-RINV pipeline (default 640 rows = 10 MiB H_strip -> 40 CTAs `64s4`; =0 disables M1).
pub const wb_strip_env = "TF_THOR_HC_WB_STRIP";
/// v13 Track F3 master toggle (default ON under TF_THOR_V13=1 / TF_THOR_V13_F3_HC=1).
pub const v13_f3_env = "TF_THOR_V13_F3_HC";
/// v13 Track F3 upmix_256 fused activation quant emit override: auto (default under V13), bf16, rht4, dual_rht4, mx8, dual_mx8.
pub const v13_upmix_quant_env = "TF_THOR_V13_F3_UPMIX_QUANT";
/// v14 Track P3 MXFP8 down kernel geometry selector: auto (default: 64s4 for <=5 tiles / 40 CTAs @ S=640, 64s2 for >=6 tiles), 64s2, 64s4, 32s2, 128s2.
pub const down_variant_env = "TF_THOR_HC_DOWN_VARIANT";
/// v15 Track P2b direct-MXFP8 emit in writeback + zero-normalizer 2-CTA down (`TF_THOR_V15_HC_WB_MX8=1` or `TF_THOR_V15=1`).
pub const v15_wb_mx8_env = "TF_THOR_V15_HC_WB_MX8";
/// v16.1 Worker L2: L2-fit strip height + decoupled `ev_down` 3-slot ring overlap for `upmix` (`TF_THOR_V161_HC_L2FIT=1`).
pub const v161_l2fit_env = "TF_THOR_V161_HC_L2FIT";
/// v16.1 L2-fit strip height override (`256|384|512|640`; default `384` when `TF_THOR_V161_HC_L2FIT=1`).
pub const v161_strip_env = "TF_THOR_V161_HC_STRIP";
/// v16.2 Worker C: 1-CTA-per-32-row K128 full-width MXFP8 down_d8 (`TF_THOR_V162_HC_DOWN_FAST=1`, default OFF; 4x->1x norm, 2x->1x H L2, 0 bit diffs!).
pub const v162_hc_down_fast_env = "TF_THOR_V162_HC_DOWN_FAST";
/// v16.3 Worker L3 master opt-in toggle (`TF_THOR_V163_HC_FAST=1`, default OFF): enables BM64 1-CTA K128 down, asymmetric S_attn=1280, and <=48-reg split-wave wb_moe16.
pub const v163_hc_fast_env = "TF_THOR_V163_HC_FAST";
/// v16.3 Worker L3a sub-toggle (`TF_THOR_V163_HC_DOWN_BM64=0|1|attn|both`, default OFF): 1-CTA BM64 K128 down on `attn` (slices/mode0) or `both` (all HC).
pub const v163_hc_down_bm64_env = "TF_THOR_V163_HC_DOWN_BM64";
/// v16.3 Worker L3a asymmetric HC-Attn strip height (`TF_THOR_V163_HC_ATTN_STRIP=1280`, default 0/OFF -> uses uniform `pingpong_rows`; `=1280` under `TF_THOR_V163_HC_FAST=1`).
pub const v163_hc_attn_strip_env = "TF_THOR_V163_HC_ATTN_STRIP";
/// v16.3 Worker L3b sub-toggle (`TF_THOR_V163_WB_REG48=1`, default OFF): split-wave <=48-reg 6-CTA/SM `tf_thor_hc_wb_moe16_shbf16_rinv_v163`.
pub const v163_wb_reg48_env = "TF_THOR_V163_WB_REG48";
/// v17 Worker B: hardware `discard.global.L2` on dead HC inputs/scratch (`TF_THOR_V17_HC_DISCARD_L2=1`, default OFF).
pub const v17_hc_discard_l2_env = "TF_THOR_V17_HC_DISCARD_L2";
/// v17 Worker B: 1-read direct-MXFP8 HC pipeline with 1-CTA zero-normalizer `down_from_mx8_{32,64}_1c` + L2-fit strip (`TF_THOR_V17_HC_1READ=1`, default OFF).
pub const v17_hc_1read_env = "TF_THOR_V17_HC_1READ";
/// v17 Worker B optional strip height override under `TF_THOR_V17_HC_1READ=1` / `TF_THOR_V17_PF_I8_H=1` (0 = uniform `pingpong_rows`, e.g. 640).
pub const v17_hc_strip_env = "TF_THOR_V17_HC_STRIP";
/// v17 Worker B Tier-2 opt-in parity flag (default OFF): Block-32 symmetric INT8 + BF16-scale 4-stream H across L1..L38.
pub const v17_pf_i8_h_env = "TF_THOR_V17_PF_I8_H";
/// v18 Worker B: S=1280 + BM64 on single-slot `moe_sum` / Attn (keeps S=640 + BM32 on 8-slot `moe16`; `TF_THOR_V18_HC_BM64_MOE=1`, default OFF).
pub const v18_hc_bm64_moe_env = "TF_THOR_V18_HC_BM64_MOE";
/// v18 Worker B: early-exit `epi_done` mbarrier on 3-stage BM64 K128 down (`TF_THOR_V18_HC_DOWN_EE=1`, default OFF).
pub const v18_hc_down_ee_env = "TF_THOR_V18_HC_DOWN_EE";
/// v18 Worker B: 2-CTA/SM bank-conflict-free stride-13 XSM + `st_cs_v4` `upmix_256` (`TF_THOR_V18_HC_UPMIX_OPT=1`, default OFF; 100% bit-exact).
pub const v18_hc_upmix_opt_env = "TF_THOR_V18_HC_UPMIX_OPT";
/// v18 Combiner AxB fusion: direct L2-hot `MoeFold -> hc_wb_moe_sum + next attn_hc` band pipeline (`TF_THOR_V18_MOE_FOLD_HC=1`, default OFF).
pub const v18_moe_fold_hc_env = "TF_THOR_V18_MOE_FOLD_HC";
/// Optional band count override for `TF_THOR_V18_MOE_FOLD_HC=1` (`TF_THOR_V18_MOE_FOLD_HC_BANDS`, 0 = auto 128-aligned L2-hot).
pub const v18_moe_fold_hc_bands_env = "TF_THOR_V18_MOE_FOLD_HC_BANDS";

pub fn v18MoeFoldHcWantedFor(v: ?[]const u8) bool {
    return is_d8 and optIn(v);
}

pub fn v18MoeFoldHcWanted() bool {
    return v18MoeFoldHcWantedFor(if (std.c.getenv(v18_moe_fold_hc_env)) |v| std.mem.span(v) else null);
}

pub fn v18MoeFoldHcBandsFrom(v: ?[]const u8) usize {
    const s = v orelse return 0;
    const parsed = std.fmt.parseInt(usize, s, 10) catch return 0;
    if (parsed == 0 or parsed > 16) return 0;
    return parsed;
}

pub fn v18MoeFoldHcBandsWanted() usize {
    return v18MoeFoldHcBandsFrom(if (std.c.getenv(v18_moe_fold_hc_bands_env)) |v| std.mem.span(v) else null);
}

/// v19 Worker 1 (wHC): 1-stream BM=64 S=1280 BF16-tcgen05 stream-linearity `fused_wb_down_64_v19` + L2-hot `upmix_256` (`TF_THOR_V19_HC_FUSED_WBDN=1`, default OFF).
pub const v19_hc_fused_wbdn_env = "TF_THOR_V19_HC_FUSED_WBDN";
/// v19 Worker 1 optional strip height override under `TF_THOR_V19_HC_FUSED_WBDN=1` (default 1280 = 20 CTAs = 1.000 exact wave).
pub const v19_hc_strip_env = "TF_THOR_V19_HC_STRIP";
/// v19 Worker 1: fast 0-bit-diff BF16 sigmoid in `upmix_256` (`TF_THOR_V19_HC_FAST_SIGMOID=0|1`, default OFF=0; 0/65,536 bit-diffs).
pub const v19_hc_fast_sigmoid_env = "TF_THOR_V19_HC_FAST_SIGMOID";
/// v19 Worker 1: hardware `.ticks=10000000` sleep on `mbarrier.try_wait.parity` in HC kernels (`TF_THOR_V19_HC_BAR_TICKS=1`, default OFF).
pub const v19_hc_bar_ticks_env = "TF_THOR_V19_HC_BAR_TICKS";
/// V19 Combiner Hook #3: opt-in C=4 partial-column `wb_moe_fold_cols_v19` + `runBandReadoutFromHRinvV19`
/// zero-Y_sum MoE S2 -> HC fusion preserving B=2/C=4 & CUDA Graph capture (`TF_THOR_V19_MOE_FOLD_COLS=1`, default OFF).
pub const v19_moe_fold_cols_env = "TF_THOR_V19_MOE_FOLD_COLS";
/// V19.1 Combiner Micro-fix B: opt-in widened HC CUDA Graph cache (`TF_THOR_V191_HC_GRAPH_CACHE=1`, default OFF=0 -> 128).
/// Eliminates mid-pass `stream.synchronize()` + `128x cuGraphExecDestroy` (`3.37 ms` GPU gap on cold video / multi-shape prefill).
pub const v191_hc_graph_cache_env = "TF_THOR_V191_HC_GRAPH_CACHE";
pub fn v191MaxGraphsFrom(v: ?[]const u8) usize {
    const s = v orelse return max_cached_graphs;
    const t = std.mem.trim(u8, s, " \t\r\n");
    if (t.len == 0 or std.mem.eql(u8, t, "0") or std.ascii.eqlIgnoreCase(t, "false") or std.ascii.eqlIgnoreCase(t, "off")) return max_cached_graphs;
    if (std.mem.eql(u8, t, "1") or std.ascii.eqlIgnoreCase(t, "true") or std.ascii.eqlIgnoreCase(t, "on")) return 1024;
    const n = std.fmt.parseInt(usize, t, 10) catch return max_cached_graphs;
    return @min(@max(n, max_cached_graphs), @as(usize, 4096));
}
pub fn v19MoeFoldColsWantedFor(v: ?[]const u8) bool {
    return optIn(v);
}
pub fn v19MoeFoldColsWanted() bool {
    return v19MoeFoldColsWantedFor(if (std.c.getenv(v19_moe_fold_cols_env)) |v| std.mem.span(v) else null);
}
pub const default_v19_strip_rows: usize = 1280;

pub fn v19FastSigmoidFrom(value: ?[]const u8) u8 {
    const s = value orelse return 0;
    if (s.len == 0 or std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "off") or std.ascii.eqlIgnoreCase(s, "false")) return 0;
    if (std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "on") or std.ascii.eqlIgnoreCase(s, "true")) return 1;
    return 0;
}

pub fn v19StripFrom(value: ?[]const u8) usize {
    const s = value orelse return default_v19_strip_rows;
    const parsed = std.fmt.parseInt(usize, s, 10) catch return default_v19_strip_rows;
    if (parsed == 0) return default_v19_strip_rows;
    const aligned = parsed & ~@as(usize, 127);
    return std.math.clamp(aligned, @as(usize, 256), @as(usize, 2048));
}

pub fn graphV19Tag(fused_wbdn: bool, fast_sig: u8, bar_ticks: bool) u8 {
    return (if (fused_wbdn) @as(u8, 1) else 0) |
        ((fast_sig & 3) << 1) |
        (if (bar_ticks) @as(u8, 8) else 0);
}
/// Legacy standalone strip tiling disabled by default (use M1 or TF_THOR_HC_STRIP_FUSE=1).
pub const default_strip_rows: usize = 0;
/// 20 SMs x 64 rows x 16 KiB = 20.0 MiB H_strip (< 32 MiB Thor L2), 1 exact wave of wb_down64 + 8 exact waves of upmix_128.
pub const default_strip_fuse_rows: usize = 1280;
/// Uniform M1 L2-resident strip height: 640 rows = 10.0 MiB H_strip -> 40 CTAs `64s4` (1.000 exact 2/SM wave).
pub const default_pingpong_rows: usize = 640;
/// V16.3 asymmetric HC-Attn strip height: 1280 rows = 20.0 MiB H_strip + 5.0 MiB BR (< 32 MiB L2) -> 20 CTAs `64_1c` (1.000 exact 1/SM wave).
pub const default_v163_attn_strip_rows: usize = 1280;
/// Safe upper clamp for `TF_THOR_V163_HC_ATTN_STRIP` so 2-slot double-buffered `act + rinv` always fits cached scratch (`2.06 MiB << 8.25 MiB`).
pub const max_v163_attn_strip_rows: usize = 2048;
/// V16.1 L2-fit default strip height: 384 rows = 6.0 MiB H_strip -> 24 CTAs `64s4`/`upmix_256` (<= 24.7 MiB peak L2 < 32 MiB).
pub const default_v161_l2fit_rows: usize = 384;
/// V16.1 decoupled `ev_down` ring slot count (`rinv_buf[s % 3]`, `ev_wb[s % 3]`, `ev_down[s % 3]`).
pub const v161_ring_slots: usize = 3;
/// Fixed NVFP4 activation global scale matching thor_lane.zig (W4_ACT_GS = 4.0).
pub const nvfp4_act_gs: f32 = 4.0;

pub const Slots = enum { bf16, fp32 };
pub const UpmixEmit = enum(u3) { bf16 = 0, rht4 = 1, dual_rht4 = 2, mx8 = 3, dual_mx8 = 4 };
pub const DownVariant = enum(u3) { auto = 0, s64_2 = 1, s64_4 = 2, s32_2 = 3, s128_2 = 4, s32_1c = 5, s64_1c = 6 };
pub const DownBm64Mode = enum(u2) { off = 0, attn = 1, both = 2 };

pub const QuantOut = struct {
    mode: UpmixEmit = .bf16,
    out_q: u64 = 0,
    out_sf: u64 = 0,
    act_gs: f32 = nvfp4_act_gs,
};

/// CUgraphInstantiate_flags: CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY = 8 (CUDA 12.0+).
/// Required so `GRAPH2` honors per-node `hc_stream` / `CU_LAUNCH_ATTRIBUTE_PRIORITY` instead of inheriting launch-stream priority 0.
pub const graph_instantiate_use_node_priority: u64 = 8;

/// Parse `TF_THOR_HC_DOWN_VARIANT`: auto unless explicitly overridden; refuses invalid values.
pub fn downVariantFrom(value: ?[]const u8) !DownVariant {
    const v = value orelse return .auto;
    if (std.mem.eql(u8, v, "auto")) return .auto;
    if (std.mem.eql(u8, v, "64s2") or std.mem.eql(u8, v, "s64_2")) return .s64_2;
    if (std.mem.eql(u8, v, "64s4") or std.mem.eql(u8, v, "s64_4")) return .s64_4;
    if (std.mem.eql(u8, v, "32s2") or std.mem.eql(u8, v, "s32_2")) return .s32_2;
    if (std.mem.eql(u8, v, "128s2") or std.mem.eql(u8, v, "s128_2")) return .s128_2;
    if (std.mem.eql(u8, v, "32_1c") or std.mem.eql(u8, v, "s32_1c") or std.mem.eql(u8, v, "321c")) return .s32_1c;
    if (std.mem.eql(u8, v, "64_1c") or std.mem.eql(u8, v, "s64_1c") or std.mem.eql(u8, v, "641c")) return .s64_1c;
    return error.BadThorHcDownVariant;
}

/// Select the 2-CTA/SM MXFP8 down geometry so every strip height (`S=512..2048`) fills all 20 Thor SMs (`>=20` CTAs, `<=112 KiB` SMEM):
/// - `tiles128 <= 5` (`S <= 640`): `s64_4` (`32` CTAs @ 512, `40` CTAs @ 640 = 1.000 exact 2/SM wave, `93.1 KiB`).
/// - `tiles128 >= 6` (`S >= 768`, incl. 1024/1280/2048): `s64_2` (`24..64` CTAs, `109.1 KiB`, 2 CTAs/SM — never regresses to 1-CTA/SM `s128_2`!).
pub fn selectDownVariant(tiles128: usize, pref: DownVariant, has_64s2: bool, has_64s4: bool, has_32s2: bool, has_128s2: bool) DownVariant {
    switch (pref) {
        .s64_4 => if (has_64s4) return .s64_4,
        .s64_2 => if (has_64s2) return .s64_2,
        .s32_2 => if (has_32s2) return .s32_2,
        .s128_2 => if (has_128s2) return .s128_2,
        .auto, .s32_1c, .s64_1c => {},
    }
    if (tiles128 <= 5) {
        if (has_64s4) return .s64_4;
        if (tiles128 >= 5 and has_64s2) return .s64_2;
        if (has_32s2) return .s32_2;
        if (has_64s2) return .s64_2;
    } else {
        if (has_64s2) return .s64_2;
        if (has_64s4) return .s64_4;
        if (has_32s2) return .s32_2;
    }
    if (has_128s2) return .s128_2;
    return .auto;
}

/// V16.2 selector: when `fast_on` (`TF_THOR_V162_HC_DOWN_FAST=1`) and `pref == .auto` (or explicit `.s32_1c`) and
/// `tf_thor_hc_down_d8_mx8_32_1c_rinv` is loaded, routes to `.s32_1c` (20 CTAs @ S=640, 1.0x norm, 1.0x H L2);
/// otherwise delegates identically to `selectDownVariant` (strict OFF invariance).
pub fn selectDownVariantV162(tiles128: usize, pref: DownVariant, fast_on: bool, has_32_1c: bool, has_64s2: bool, has_64s4: bool, has_32s2: bool, has_128s2: bool) DownVariant {
    if (pref == .s32_1c and has_32_1c) return .s32_1c;
    if (pref == .auto and fast_on and has_32_1c) return .s32_1c;
    return selectDownVariant(tiles128, pref, has_64s2, has_64s4, has_32s2, has_128s2);
}

/// V16.3 selector: routes to `.s64_1c` (`BM64=64`, 20 CTAs @ `S_attn=1280` = 1.000 exact 1/SM wave, 10 CTAs @ `S_moe=640`)
/// when explicit `pref == .s64_1c` or `pref == .auto` with `bm64_mode` active for this call (`attn` or `both`);
/// otherwise delegates identically to `selectDownVariantV162` (strict OFF invariance).
pub fn selectDownVariantV163(
    tiles128: usize,
    pref: DownVariant,
    is_attn: bool,
    bm64_mode: DownBm64Mode,
    fast32_on: bool,
    has_64_1c: bool,
    has_32_1c: bool,
    has_64s2: bool,
    has_64s4: bool,
    has_32s2: bool,
    has_128s2: bool,
) DownVariant {
    if (pref == .s64_1c and has_64_1c) return .s64_1c;
    const want_bm64 = switch (bm64_mode) {
        .off => false,
        .attn => is_attn,
        .both => true,
    };
    if (pref == .auto and want_bm64 and has_64_1c) return .s64_1c;
    return selectDownVariantV162(tiles128, pref, fast32_on, has_32_1c, has_64s2, has_64s4, has_32s2, has_128s2);
}

/// CTA count launched by each MXFP8 down geometry for `tiles128` 128-row tiles.
pub fn downGridCtas(tiles128: usize, variant: DownVariant) usize {
    return switch (variant) {
        .s64_4 => tiles128 * 8,
        .s64_2 => tiles128 * 4,
        .s32_2 => tiles128 * 8,
        .s128_2 => tiles128 * 2,
        .s32_1c => tiles128 * 4,
        .s64_1c => tiles128 * 2,
        .auto => tiles128 * 2,
    };
}

/// Parse `TF_THOR_V163_HC_DOWN_BM64` (`0|off|false`, `attn`, `1|both|all`); when unset, inherits `.both` iff `TF_THOR_V163_HC_FAST=1`.
pub fn v163DownBm64From(specific: ?[]const u8, master_fast: ?[]const u8) !DownBm64Mode {
    if (specific) |s| {
        if (std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "off") or std.ascii.eqlIgnoreCase(s, "false")) return .off;
        if (std.ascii.eqlIgnoreCase(s, "attn")) return .attn;
        if (std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "both") or std.ascii.eqlIgnoreCase(s, "all")) return .both;
        return error.BadThorHcDownBm64;
    }
    return if (optIn(master_fast)) .both else .off;
}

/// Parse `TF_THOR_V163_HC_ATTN_STRIP`: 0 disables asymmetric HC-Attn strip; otherwise 128-row-aligned clamp in `[256, 2048]`.
/// When unset, defaults to `1280` iff `TF_THOR_V163_HC_FAST=1`, else `0` (strict V16.2 invariance).
pub fn v163AttnStripFrom(specific: ?[]const u8, master_fast: ?[]const u8) usize {
    const fallback: usize = if (optIn(master_fast)) default_v163_attn_strip_rows else 0;
    const s = specific orelse return fallback;
    const raw = std.fmt.parseInt(usize, s, 10) catch return fallback;
    if (raw == 0) return 0;
    const aligned = raw & ~@as(usize, 127);
    return std.math.clamp(aligned, @as(usize, 256), max_v163_attn_strip_rows);
}

/// V16.3 split-wave <=48-reg `wb_moe16_shbf16_rinv_v163` toggle (`TF_THOR_V163_WB_REG48` overrides `TF_THOR_V163_HC_FAST`).
pub fn v163WbReg48Wanted(specific: ?[]const u8, master_fast: ?[]const u8) bool {
    return v13MasterFlag(specific, master_fast);
}

/// True for non-MoE HC blocks (`slices` post-Attn/GDN and `mode0` layer-0 entry) that have no `Y16` tensor (`H + BR <= 26.2 MB < 32 MiB L2` @ `S=1280`).
pub fn isAttnHc(wb: WbMode) bool {
    return switch (wb) {
        .slices, .mode0 => true,
        .moe16, .moe_sum => false,
    };
}

/// Effective strip height for a ping-pong HC call: applies `attn_strip` ONLY to non-MoE `HC-Attn` calls when `attn_strip > 0` and `base_step > 0`.
pub fn effectiveStripForWb(base_step: usize, attn_strip: usize, wb: WbMode) usize {
    if (base_step == 0 or attn_strip == 0) return base_step;
    return if (isAttnHc(wb)) attn_strip else base_step;
}

/// Encode active V16.2/V16.3 kernel variants into `GraphKey.down_tag` while preserving bit 0 for V16.2 (`0`/`1`).
pub fn graphDownTag(v162_fast: bool, v163_bm64: DownBm64Mode, v163_wb_reg48: bool) u8 {
    return (if (v162_fast) @as(u8, 1) else 0) |
        (@as(u8, @intFromEnum(v163_bm64)) << 1) |
        (if (v163_wb_reg48) @as(u8, 8) else 0);
}

pub fn graphDownTagV17(v162_fast: bool, v163_bm64: DownBm64Mode, v163_wb_reg48: bool, v17_disc: bool, v17_1read: bool, v17_i8: bool) u8 {
    return graphDownTag(v162_fast, v163_bm64, v163_wb_reg48) |
        (if (v17_disc) @as(u8, 16) else 0) |
        (if (v17_1read) @as(u8, 32) else 0) |
        (if (v17_i8) @as(u8, 64) else 0);
}

pub fn graphV18Tag(bm64_moe: bool, down_ee: bool, upmix_opt: bool) u8 {
    return (if (bm64_moe) @as(u8, 1) else 0) |
        (if (down_ee) @as(u8, 2) else 0) |
        (if (upmix_opt) @as(u8, 4) else 0);
}

/// V18 Combiner-ready direct L2-hot MoE band accumulator format for 8-warp/row fused `moe_fold -> hc_wb_moe_sum`.
pub const MoeFoldFmt = enum(u2) { f16 = 0, f32 = 1, i32 = 2, i64 = 3 };

/// V17-B4 Tier-2 Block-32 INT8 H layout packed in-place inside `s.h` (`cap * wt.wide * 2` B):
/// - `H_I8` (`int8_t[rows, 8192]`): offset `0`
/// - `H_ISC` (`bf16[rows, 256]`): offset `i8ScaleOffsetBytes(rows)`
pub fn i8ScaleOffsetBytes(rows: usize) usize {
    return std.mem.alignForward(usize, rows * wt.wide, 256);
}

pub fn i8TotalBytes(rows: usize) usize {
    return i8ScaleOffsetBytes(rows) + rows * (wt.wide / 32) * 2;
}

pub const V17OneReadMode = enum(u2) { off = 0, both = 1, attn = 2, moe = 3 };

pub fn v17OneReadModeFrom(raw: ?[]const u8) V17OneReadMode {
    const s = raw orelse return .off;
    if (std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on") or std.ascii.eqlIgnoreCase(s, "both")) return .both;
    if (std.ascii.eqlIgnoreCase(s, "attn")) return .attn;
    if (std.ascii.eqlIgnoreCase(s, "moe")) return .moe;
    return .off;
}

pub fn v17OneReadApplies(mode: V17OneReadMode, is_attn: bool) bool {
    return switch (mode) {
        .off => false,
        .both => true,
        .attn => is_attn,
        .moe => !is_attn,
    };
}

pub fn v17HcStripFrom(raw: ?[]const u8) usize {
    const s = raw orelse return 0;
    const v = std.fmt.parseInt(usize, s, 10) catch return 0;
    if (v == 0) return 0;
    const aligned = v & ~@as(usize, 127);
    return std.math.clamp(aligned, @as(usize, 256), max_v163_attn_strip_rows);
}

/// Master V13 toggle helper: specific env wins if set; else falls back to `TF_THOR_V13=1`.
pub fn v13MasterFlag(specific: ?[]const u8, master: ?[]const u8) bool {
    if (specific) |s| return !std.mem.eql(u8, s, "0") and !std.ascii.eqlIgnoreCase(s, "false") and !std.ascii.eqlIgnoreCase(s, "off");
    return optIn(master);
}

/// V15-P2b direct-MXFP8 toggle: specific env `TF_THOR_V15_HC_WB_MX8` wins if set; else falls back to `TF_THOR_V15=1`.
pub fn v15WbMx8Wanted(specific: ?[]const u8, master: ?[]const u8) bool {
    return v13MasterFlag(specific, master);
}

/// Opt-in helper: off unless explicitly "1".
pub fn optIn(v: ?[]const u8) bool {
    return if (v) |s| std.mem.eql(u8, s, "1") else false;
}

/// Parse `TF_THOR_V13_F3_UPMIX_QUANT`: bf16 unless explicitly set; refuses invalid values.
pub fn upmixEmitFrom(value: ?[]const u8) !UpmixEmit {
    const v = value orelse return .bf16;
    return std.meta.stringToEnum(UpmixEmit, v) orelse error.BadThorHcUpmixEmit;
}

/// Strip-aligned NVFP4 / MXFP8 activation scale byte offset for row offset `r0` (must be 128-row aligned).
pub fn sfStripOffsetBytes(r0: usize, mode: UpmixEmit) usize {
    std.debug.assert((r0 & 127) == 0);
    const tile128 = r0 >> 7;
    return switch (mode) {
        .bf16 => 0,
        .rht4, .dual_rht4 => tile128 * ((((wt.dims >> 4) + 3) & ~@as(usize, 3)) >> 2) * 512,
        .mx8, .dual_mx8 => tile128 * ((((wt.dims >> 5) + 3) & ~@as(usize, 3)) >> 2) * 512,
    };
}

/// Strip-aligned quantized activation payload byte offset for row offset `r0`.
pub fn qStripOffsetBytes(r0: usize, mode: UpmixEmit) usize {
    return switch (mode) {
        .bf16 => 0,
        .rht4, .dual_rht4 => r0 * (wt.dims >> 1),
        .mx8, .dual_mx8 => r0 * wt.dims,
    };
}

/// The routed slots from `TF_THOR_MOE_SLOTS`: bf16 when unset.
pub fn slotsFrom(value: ?[]const u8) !Slots {
    const v = value orelse return .bf16;
    return std.meta.stringToEnum(Slots, v) orelse error.BadThorMoeSlots;
}

/// Strip rows from `TF_THOR_HC_STRIP_ROWS`: 0 disables strip tiling; otherwise rounded down to a 128-row tile multiple.
pub fn stripRowsFrom(value: ?[]const u8) usize {
    const s = value orelse return default_strip_rows;
    const raw = std.fmt.parseInt(usize, s, 10) catch return default_strip_rows;
    if (raw == 0) return 0;
    return @max(@as(usize, 128), raw & ~@as(usize, 127));
}

/// Strip rows for M1 2-stream ping-pong from `TF_THOR_HC_WB_STRIP`: default 640; 0 disables; rounded down to 128-row tile multiple (>= 256).
pub fn pingPongRowsFrom(value: ?[]const u8) usize {
    const s = value orelse return default_pingpong_rows;
    const raw = std.fmt.parseInt(usize, s, 10) catch return default_pingpong_rows;
    if (raw == 0) return 0;
    return @max(@as(usize, 256), raw & ~@as(usize, 127));
}

/// Strip rows for V16.1 L2-fit decoupled 3-slot ring from `TF_THOR_V161_HC_STRIP`: default 384; rounded down to 128-row tile multiple clamped to `[256, 640]`.
pub fn v161L2FitStripFrom(value: ?[]const u8) usize {
    const s = value orelse return default_v161_l2fit_rows;
    const raw = std.fmt.parseInt(usize, s, 10) catch return default_v161_l2fit_rows;
    if (raw == 0) return default_v161_l2fit_rows;
    const aligned = raw & ~@as(usize, 127);
    return std.math.clamp(aligned, @as(usize, 256), @as(usize, 640));
}

/// Effective M1 ping-pong strip height: strictly invariant when `l2fit == false` (ignores `TF_THOR_V161_HC_STRIP`);
/// when `l2fit == true`, honors `TF_THOR_HC_WB_STRIP=0` disable and otherwise resolves `TF_THOR_V161_HC_STRIP` (default 384).
pub fn effectivePingPongRows(l2fit: bool, wb_strip: ?[]const u8, v161_strip: ?[]const u8) usize {
    const base = pingPongRowsFrom(wb_strip);
    if (!l2fit) return base;
    if (base == 0) return 0;
    return v161L2FitStripFrom(v161_strip);
}

/// Ring slot index (`s % 3`) for `rinv_buf`, `ev_wb`, and `ev_down` in V16.1 decoupled 3-slot ring mode.
pub fn v161RingSlot(s: usize) usize {
    return s % v161_ring_slots;
}

/// Producer `ev_down` slot gating strip `s`'s `wb` launch (`(s - 2) % 3` for `s >= 2`, null for `s < 2`).
/// Waiting on `ev_down[(s - 2) % 3]` starts `wb(s)` immediately during `upmix(s - 2)` while transitively
/// guaranteeing `upmix(s - 3)` released `rinv_buf[s % 3]` and `down(s - 2)` released `h_mx8_buf[s & 1]`.
pub fn v161DownWaitSlot(s: usize) ?usize {
    if (s < 2) return null;
    return (s - 2) % v161_ring_slots;
}

/// Double-buffered `H_MX8`/`H_SF` slot index (`s & 1`), race-free under `ev_down[(s - 2) % 3]` because `upmix` never reads `H_MX8`/`H_SF`.
pub fn v161Mx8Slot(s: usize) usize {
    return s & 1;
}

/// Scratch bytes required by the V16.1 decoupled 3-slot ring: 1 L2-hot `act` slot (strictly sequential on `hc_stream`)
/// + 3 256B-aligned `rinv` slots (`rinv_buf[0..3]`).
pub fn v161RingScratchBytes(step: usize) usize {
    const act_slot_bytes = actBytes(step);
    const rinv_slot_bytes = std.mem.alignForward(usize, step * wt.streams * 4, 256);
    return act_slot_bytes + v161_ring_slots * rinv_slot_bytes;
}
pub const is_d8 = wt.dims == 2048 and wt.low == 256;
pub const capability = 110;
/// thor_hc.cu's launch shapes: the down kernel's 14 warps (sum, normalize, load, MMA) and 4 stages of 55,296 bytes
/// (122B) or 3 stages of 67,584 bytes (35B single-CTA 256+16 cols), the up kernel's 10 warps (mix, load, MMA) and 2
/// stages of 49,152 bytes, the tile kernel's 256 threads.
pub const down_threads = 448;
pub const down_smem: u32 = if (is_d8) 3 * 67584 + 3 * 256 + 10 * 8 + 8 else 4 * 55296 + 4 * 256 + 16 * 8 + 8;
pub const down_s2_smem: u32 = 4 * 51200 + 4 * 256 + 13 * 8 + 8;
pub const down_mx8_smem: u32 = 4 * 35840 + 4 * 256 + 13 * 8 + 8;
pub const down_mx8_1c_smem: u32 = 4 * 46080 + 4 * 256 + 13 * 8 + 8;
pub const down_mx8_64_threads: u32 = 384;
pub const down_mx8_64_smem: u32 = 4 * 37888 + 4 * 256 + 13 * 8 + 8;
pub const down_mx8_64_s2_smem: u32 = 4 * 27648 + 4 * 256 + 17 * 8 + 8;
pub const down_mx8_64_s4_smem: u32 = 4 * 23552 + 4 * 256 + 17 * 8 + 8;
pub const down_mx8_32_threads: u32 = 224;
pub const down_mx8_32_s2_smem: u32 = 4 * 23552 + 4 * 256 + 17 * 8 + 8;
pub const down_mx8_32_1c_threads: u32 = 608;
pub const down_mx8_32_1c_smem: u32 = 3 * 66560 + 3 * 512 + 13 * 8 + 8;
pub const down_mx8_64_1c_threads: u32 = 640;
pub const down_mx8_64_1c_smem: u32 = 3 * 74752 + 3 * 512 + 13 * 8 + 8;
pub const down_mx8_64_1c_ee_v18_smem: u32 = 3 * 74752 + 3 * 512 + 14 * 8 + 8;
pub const v19_fused_wb_down_64_threads: u32 = 640;
pub const v19_fused_mode0_smem: u32 = 4 * 49152 + 4 * 64 * 4 + 22 * 8 + 8;
pub const v19_fused_slices_smem: u32 = 4 * 57344 + 4 * 64 * 4 + 22 * 8 + 8;
pub const v19_fused_moe_sum_smem: u32 = 3 * 65536 + 4 * 64 * 4 + 20 * 8 + 8;
pub const down_from_mx8_s4_threads: u32 = 192;
pub const down_from_mx8_s4_smem: u32 = 3 * 29696 + 10 * 8 + 8;
pub const down_from_mx8_32_1c_threads: u32 = 128;
pub const down_from_mx8_64_1c_threads: u32 = 160;
pub const down_from_mx8_1c_smem: u32 = 3 * 58368 + 13 * 8 + 8;
pub const wb_down64_threads: u32 = 512;
pub const wb_down64_smem: u32 = 4 * 33792 + 4 * 256 + 64 * 16 + 13 * 8 + 8;
pub const up_threads = 320;
pub const up_smem: u32 = 2 * 49152 + 7 * 8 + 8;
pub const up256_smem: u32 = 2 * 49152 + 16384 + 12 * 8 + 8;
/// Down columns a CTA (122B: two CTAs of 176 cover 324; 35B: one CTA covers 256+16=272), the up kernel's dims a CTA.
pub const tn = if (is_d8) 272 else 176;
pub const db = 64;
pub const db4 = 4 * db;
/// The lane path's down slices (122B: 8; 35B single-accumulator matches cuBLASLt SK=1).
pub const slices = if (is_d8) 1 else 8;
/// From this many rows (qmmf's fused kernel: the slices meet in one block; smaller passes keep the lane path).
pub const min_rows = 256;
/// The pre-tiled weights: 122B [2][160][176x64] and [40][5][4][64x64]; 35B [128][272x64] and [32][4][4][64x64].
pub const down_tile_bytes: usize = (if (is_d8) @as(usize, 1) else 2) * (wt.wide / 64) * tn * 64 * 2;
/// 35B MXFP8 pre-tiled down weight: [128 K-blocks][2 CTAs][10,240 B] = 2.50 MiB.
pub const down_mx8_tile_bytes: usize = (wt.wide / 64) * 2 * 10240;
pub const up_tile_bytes: usize = (wt.dims / db) * (wt.low / 64) * wt.streams * db * 64 * 2;

/// On unless TF_THOR_HC=0 (the kill switch: the lane path).
pub fn wanted(v: ?[]const u8) bool {
    return if (v) |s| !std.mem.eql(u8, s, "0") else true;
}

/// Default ON (`1`) for 2-stream CUDA-Graph capture/replay on sm_110 35B (`d8`) + `64s4` @ `WB_STRIP=640`;
/// `TF_THOR_HC_GRAPH=0` (or `TF_THOR_HC_2STREAM=0`) cleanly disables graph capture.
pub fn graph2Wanted(d8: bool, two_stream: bool, v: ?[]const u8) bool {
    return d8 and two_stream and wanted(v);
}

/// The tiled act rows of a `rows`-row call: [row tiles][5][128 x 64] bf16.
pub fn actBytes(rows: usize) usize {
    return (rows + 127) / 128 * 128 * wt.low * 2;
}

/// V15-P2b per-slot L2-hot H_MX8 byte size (`[rows, wide]` E4M3, 256B aligned; 5.00 MiB @ 640 rows).
pub fn mx8SlotBytes(rows: usize) usize {
    return std.mem.alignForward(usize, rows * wt.wide, 256);
}

/// V15-P2b per-slot L2-hot H_SF byte size (`[tiles128, wide/128, 512 B]` SfAtom UE8M0, 256B aligned; 160 KiB @ 640 rows).
pub fn sfSlotBytes(rows: usize) usize {
    return std.mem.alignForward(usize, ((rows + 127) / 128) * (wt.wide / 128) * 512, 256);
}

/// Scratch the read-out needs: both tiled weights, the tiled act rows and each row's four 1 / rms values.
pub fn scratchBytes(rows: usize) usize {
    return down_tile_bytes + up_tile_bytes + actBytes(rows) + rows * wt.streams * 4;
}

const Encode = cuda.thor_experts.Thor.Encode;
const TensorMap = cuda.thor_experts.Thor.TensorMap;

/// CUDA 13.2 driver ABI for L2 persisting access-policy window (verified against /usr/local/cuda/include/cuda.h).
const cu_stream_attr_access_policy_window: c_int = 1;
const cu_access_property_normal: c_int = 0;
const cu_access_property_persisting: c_int = 2;
const cu_limit_persisting_l2_cache_size: c_int = 6;
const cu_dev_attr_max_persisting_l2_cache_size: c_int = 108;
const cu_dev_attr_max_access_policy_window_size: c_int = 109;

const AccessPolicyWindow = extern struct {
    base_ptr: ?*anyopaque = null,
    num_bytes: usize = 0,
    hit_ratio: f32 = 0.0,
    hit_prop: c_int = cu_access_property_normal,
    miss_prop: c_int = cu_access_property_normal,
};

const StreamAttrValue = extern union {
    pad: [64]u8,
    window: AccessPolicyWindow,
};

comptime {
    std.debug.assert(@sizeOf(StreamAttrValue) == 64);
}

const StreamSetAttr = *const fn (cuda.abi.Stream, c_int, *const StreamAttrValue) callconv(.c) cuda.abi.Result;
const CtxSetLimit = *const fn (c_int, usize) callconv(.c) cuda.abi.Result;
const DeviceGetAttrRaw = *const fn (*c_int, c_int, cuda.abi.Device) callconv(.c) cuda.abi.Result;

const CacheKey = struct { codes: u64, is_up: bool, n_rows: u32, fp8: bool };
const max_cached_graphs: usize = 128;

const GraphKey = struct {
    stream: u64,
    wb_tag: u8,
    flags: u8,
    down_tag: u8 = 0,
    v18_tag: u8 = 0,
    v19_tag: u8 = 0,
    world: u16,
    n_down: u32,
    rows: u32,
    step: u32,
    h: u64,
    scale: u64,
    wd: u64,
    wu: u64,
    inj_out: u64,
    mixed: u64,
    xsm: u64,
    act_base: u64,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    q_out: u64,
    q_sf: u64,

    fn make(stream: cuda.Stream, wb: WbMode, lean: bool, qout: QuantOut, use_mx8: bool, l2fit: bool, h: u64, scale: u64, wd: u64, wu: u64, n_down: usize, inj_out: u64, mixed: u64, xsm: u64, act_base: u64, rows: usize, step: usize) GraphKey {
        return makeWithDown(stream, wb, lean, qout, use_mx8, l2fit, 0, h, scale, wd, wu, n_down, inj_out, mixed, xsm, act_base, rows, step);
    }

    fn makeWithDown(stream: cuda.Stream, wb: WbMode, lean: bool, qout: QuantOut, use_mx8: bool, l2fit: bool, down_tag: u8, h: u64, scale: u64, wd: u64, wu: u64, n_down: usize, inj_out: u64, mixed: u64, xsm: u64, act_base: u64, rows: usize, step: usize) GraphKey {
        return makeWithV18(stream, wb, lean, qout, use_mx8, l2fit, down_tag, 0, h, scale, wd, wu, n_down, inj_out, mixed, xsm, act_base, rows, step);
    }

    fn makeWithV18(stream: cuda.Stream, wb: WbMode, lean: bool, qout: QuantOut, use_mx8: bool, l2fit: bool, down_tag: u8, v18_tag: u8, h: u64, scale: u64, wd: u64, wu: u64, n_down: usize, inj_out: u64, mixed: u64, xsm: u64, act_base: u64, rows: usize, step: usize) GraphKey {
        return makeWithV19(stream, wb, lean, qout, use_mx8, l2fit, down_tag, v18_tag, 0, h, scale, wd, wu, n_down, inj_out, mixed, xsm, act_base, rows, step);
    }

    fn makeWithV19(stream: cuda.Stream, wb: WbMode, lean: bool, qout: QuantOut, use_mx8: bool, l2fit: bool, down_tag: u8, v18_tag: u8, v19_tag: u8, h: u64, scale: u64, wd: u64, wu: u64, n_down: usize, inj_out: u64, mixed: u64, xsm: u64, act_base: u64, rows: usize, step: usize) GraphKey {
        const st_h: u64 = if (stream.handle) |p| @intFromPtr(p) else 0;
        var wb_tag: u8 = 0;
        var flags: u8 = (if (n_down > wt.low) @as(u8, 4) else 0) |
            (if (use_mx8) @as(u8, 8) else 0) |
            (@as(u8, @intFromEnum(qout.mode)) << 4) |
            (if (l2fit) @as(u8, 0x80) else 0);
        var world: u16 = 0;
        var a0: u64 = 0;
        var a1: u64 = 0;
        var a2: u64 = 0;
        var a3: u64 = 0;
        switch (wb) {
            .mode0 => wb_tag = 0,
            .slices => |sl| {
                wb_tag = 1;
                if (sl.zero and sl.world > 1 and lean) flags |= 1;
                if (sl.br_bf16) flags |= 2;
                world = @intCast(sl.world);
                a0 = sl.inj_in;
                a1 = sl.br;
                a2 = sl.rs;
            },
            .moe16 => |mo| {
                wb_tag = 2;
                if (mo.sh_bf16 and mo.sh != 0) flags |= 2;
                a0 = mo.inj_in;
                a1 = mo.y;
                a2 = mo.wts;
                a3 = mo.sh;
            },
            .moe_sum => |ms| {
                wb_tag = if (ms.moe_bf16) 4 else 3;
                if (ms.sh_bf16 and ms.sh != 0) flags |= 2;
                a0 = ms.inj_in;
                a1 = ms.moe_f32;
                a2 = ms.wts;
                a3 = ms.sh;
            },
        }
        return .{
            .stream = st_h,
            .wb_tag = wb_tag,
            .flags = flags,
            .down_tag = down_tag,
            .v18_tag = v18_tag,
            .v19_tag = v19_tag,
            .world = world,
            .n_down = @intCast(n_down),
            .rows = @intCast(rows),
            .step = @intCast(step),
            .h = h,
            .scale = scale,
            .wd = wd,
            .wu = wu,
            .inj_out = inj_out,
            .mixed = mixed,
            .xsm = xsm,
            .act_base = act_base,
            .a0 = a0,
            .a1 = a1,
            .a2 = a2,
            .a3 = a3,
            .q_out = qout.out_q,
            .q_sf = qout.out_sf,
        };
    }
};

const State = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    cache: std.AutoHashMapUnmanaged(CacheKey, cuda.DeviceBuffer) = .empty,
    graphs: std.AutoHashMapUnmanaged(GraphKey, cuda.graph.Exec) = .empty,
    stream_set_attr: ?StreamSetAttr = null,
    max_window_bytes: usize = 0,
    part_bf16: bool = false,
    sh_bf16: bool = false,
    hc_stream: cuda.Stream,
    /// Negative highest-priority CUDA value for `hc_stream` & `CU_LAUNCH_ATTRIBUTE_PRIORITY` (0 = default/unsupported).
    hc_priority: c_int = 0,
    ev_start: cuda.Event,
    ev_end: cuda.Event,
    ev_wb: [2]cuda.Event,
    ev_hc: [2]cuda.Event,
    /// V16.1 decoupled 3-slot ring events (created ONLY when `TF_THOR_V161_HC_L2FIT=1`; null when OFF).
    ev_wb2: ?cuda.Event = null,
    ev_down: ?[v161_ring_slots]cuda.Event = null,
    /// V15-P2b lazily-allocated double-buffered L2-hot strip scratch (`2 * (H_MX8 + H_SF)` = 10.31 MiB @ step=640).
    mx8_buf: ?cuda.DeviceBuffer = null,
    /// V19 lazily-allocated 5.0 MiB L2-hot BF16 BR staging buffer for single-pass `fused_wb_down_64_moe_sum_bf16_v19` (0 B when OFF).
    v19_br_tmp: ?cuda.DeviceBuffer = null,
    /// V17-B4 Tier-2 active row count when `s.h` currently holds packed Block-32 INT8 `H_I8` + `H_ISC` (0 = standard BF16 `s.h`).
    i8_h_rows: usize = 0,

    fn evWb(s: *const State, slot: usize) cuda.Event {
        return switch (slot) {
            0 => s.ev_wb[0],
            1 => s.ev_wb[1],
            2 => s.ev_wb2.?,
            else => unreachable,
        };
    }

    fn ensureMx8Buf(s: *State, step: usize) ?u64 {
        const need = 2 * (mx8SlotBytes(step) + sfSlotBytes(step));
        if (s.mx8_buf) |buf| {
            if (buf.len >= need) return buf.ptr;
            // Invalidate cached graphs before freeing/growing the backing pointer.
            s.hc_stream.synchronize() catch {};
            var git = s.graphs.valueIterator();
            while (git.next()) |exec| exec.deinit();
            s.graphs.clearRetainingCapacity();
            var old = buf;
            old.free();
            s.mx8_buf = null;
        }
        const buf = cuda.DeviceBuffer.alloc(s.d, need) catch return null;
        s.mx8_buf = buf;
        return buf.ptr;
    }

    fn ensureV19BrTmp(s: *State, step: usize) ?u64 {
        const need = step * wt.dims * 2;
        if (s.v19_br_tmp) |buf| {
            if (buf.len >= need) return buf.ptr;
            s.hc_stream.synchronize() catch {};
            var git = s.graphs.valueIterator();
            while (git.next()) |exec| exec.deinit();
            s.graphs.clearRetainingCapacity();
            var old = buf;
            old.free();
            s.v19_br_tmp = null;
        }
        const buf = cuda.DeviceBuffer.alloc(s.d, need) catch return null;
        s.v19_br_tmp = buf;
        return buf.ptr;
    }

    fn deinit(s: *State) void {
        var git = s.graphs.valueIterator();
        while (git.next()) |exec| exec.deinit();
        s.graphs.deinit(s.gpa);
        if (s.mx8_buf) |*b| b.free();
        if (s.v19_br_tmp) |*b| b.free();
        s.hc_stream.deinit();
        s.ev_start.deinit();
        s.ev_end.deinit();
        for (&s.ev_wb) |*e| e.deinit();
        for (&s.ev_hc) |*e| e.deinit();
        if (s.ev_wb2) |*e| e.deinit();
        if (s.ev_down) |*arr| for (arr) |*e| e.deinit();
        var it = s.cache.valueIterator();
        while (it.next()) |buf| buf.free();
        s.cache.deinit(s.gpa);
        s.gpa.destroy(s);
    }
};

/// The down kernel's map of the streams h [rows][wide] bf16: boxes of 64 inputs x 128 rows, 128-byte swizzle, 256-byte
/// L2 promotion, zeros past the last row.
fn streamsMap(enc: Encode, h: u64, rows: usize) !TensorMap {
    var m: TensorMap = undefined;
    const dims = [2]u64{ wt.wide, rows };
    const strides = [1]u64{wt.wide * 2};
    const box = [2]u32{ 64, 128 };
    const step = [2]u32{ 1, 1 };
    // CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 9, INTERLEAVE_NONE 0, SWIZZLE_128B 3, L2_PROMOTION_L2_256B 3, OOB_FILL_NONE 0
    if (enc(&m, 9, 2, @ptrFromInt(h), &dims, &strides, &box, &step, 0, 3, 3, 0) != 0) return error.TensorMapRefused;
    return m;
}

/// The wb_down64 / down_mx8_64 kernel's map of the streams h [rows][wide] bf16: boxes of 64 inputs x 64 rows, 128-byte swizzle.
fn streamsMap64(enc: Encode, h: u64, rows: usize) !TensorMap {
    var m: TensorMap = undefined;
    const dims = [2]u64{ wt.wide, rows };
    const strides = [1]u64{wt.wide * 2};
    const box = [2]u32{ 64, 64 };
    const step = [2]u32{ 1, 1 };
    if (enc(&m, 9, 2, @ptrFromInt(h), &dims, &strides, &box, &step, 0, 3, 3, 0) != 0) return error.TensorMapRefused;
    return m;
}

/// V19 TMA map of a `[rows][D=2048]` BF16 branch tensor (`BR`, `MOE`, `SH`, `BR_TMP`): 64x64 box, 128B swizzle.
fn dimsMap64(enc: Encode, p: u64, rows: usize) !TensorMap {
    var m: TensorMap = undefined;
    const dims = [2]u64{ wt.dims, rows };
    const strides = [1]u64{wt.dims * 2};
    const box = [2]u32{ 64, 64 };
    const step = [2]u32{ 1, 1 };
    if (enc(&m, 9, 2, @ptrFromInt(p), &dims, &strides, &box, &step, 0, 3, 3, 0) != 0) return error.TensorMapRefused;
    return m;
}

/// The down_mx8_32_s2 kernel's map of the streams h [rows][wide] bf16: boxes of 64 inputs x 32 rows, 128-byte swizzle.
fn streamsMap32(enc: Encode, h: u64, rows: usize) !TensorMap {
    var m: TensorMap = undefined;
    const dims = [2]u64{ wt.wide, rows };
    const strides = [1]u64{wt.wide * 2};
    const box = [2]u32{ 64, 32 };
    const step = [2]u32{ 1, 1 };
    if (enc(&m, 9, 2, @ptrFromInt(h), &dims, &strides, &box, &step, 0, 3, 3, 0) != 0) return error.TensorMapRefused;
    return m;
}

/// V15-P2b down_from_mx8_s4 kernel's map of H_MX8 [rows][wide] E4M3 (UINT8): boxes of 128 bytes x 128 rows, 128B swizzle.
fn streamsMapMx8(enc: Encode, h_mx8: u64, rows: usize) !TensorMap {
    var m: TensorMap = undefined;
    const dims = [2]u64{ wt.wide, @max(rows, 1) };
    const strides = [1]u64{wt.wide};
    const box = [2]u32{ 128, 128 };
    const step = [2]u32{ 1, 1 };
    // CU_TENSOR_MAP_DATA_TYPE_UINT8 0, INTERLEAVE_NONE 0, SWIZZLE_128B 3, L2_PROMOTION_L2_256B 3, OOB_FILL_NONE 0
    if (enc(&m, 0, 2, @ptrFromInt(h_mx8), &dims, &strides, &box, &step, 0, 3, 3, 0) != 0) return error.TensorMapRefused;
    return m;
}

/// V17-B3 down_from_mx8_{32,64}_1c map of H_MX8 [rows][wide] E4M3 (UINT8): boxes of 128 bytes x {32,64} rows, 128B swizzle.
fn streamsMapMx8Box(enc: Encode, h_mx8: u64, rows: usize, box_rows: u32) !TensorMap {
    var m: TensorMap = undefined;
    const dims = [2]u64{ wt.wide, @max(rows, 1) };
    const strides = [1]u64{wt.wide};
    const box = [2]u32{ 128, box_rows };
    const step = [2]u32{ 1, 1 };
    if (enc(&m, 0, 2, @ptrFromInt(h_mx8), &dims, &strides, &box, &step, 0, 3, 3, 0) != 0) return error.TensorMapRefused;
    return m;
}

/// V17-B4 Tier-2 upmix_256_*_i8 map of H_I8 [rows][wide] INT8 (UINT8): boxes of 64 bytes x 128 rows, SWIZZLE_NONE.
fn streamsMapI8(enc: Encode, h_i8: u64, rows: usize) !TensorMap {
    var m: TensorMap = undefined;
    const dims = [2]u64{ wt.wide, @max(rows, 1) };
    const strides = [1]u64{wt.wide};
    const box = [2]u32{ 64, 128 };
    const step = [2]u32{ 1, 1 };
    // CU_TENSOR_MAP_DATA_TYPE_UINT8 0, INTERLEAVE_NONE 0, SWIZZLE_NONE 0, L2_PROMOTION_L2_256B 3, OOB_FILL_NONE 0
    if (enc(&m, 0, 2, @ptrFromInt(h_i8), &dims, &strides, &box, &step, 0, 0, 3, 0) != 0) return error.TensorMapRefused;
    return m;
}

/// V17-B4 zero-H_MX8 down_d8_i8_{32,64}_1c_rinv map of H_I8 [rows][wide] INT8: boxes of 128 bytes x {32,64} rows, SWIZZLE_NONE.
fn streamsMapI8Box(enc: Encode, h_i8: u64, rows: usize, box_rows: u32) !TensorMap {
    var m: TensorMap = undefined;
    const dims = [2]u64{ wt.wide, @max(rows, 1) };
    const strides = [1]u64{wt.wide};
    const box = [2]u32{ 128, box_rows };
    const step = [2]u32{ 1, 1 };
    if (enc(&m, 0, 2, @ptrFromInt(h_i8), &dims, &strides, &box, &step, 0, 0, 3, 0) != 0) return error.TensorMapRefused;
    return m;
}

pub const WbMode = union(enum) {
    mode0,
    slices: struct { br: u64, inj_in: u64, rs: usize, world: usize, zero: bool, br_bf16: bool },
    moe16: struct { inj_in: u64, y: u64, wts: u64, sh: u64, sh_bf16: bool },
    moe_sum: struct { inj_in: u64, moe_f32: u64, wts: u64, sh: u64, sh_bf16: bool, moe_bf16: bool = false },
};

pub const ThorHc = struct {
    enc: Encode,
    mod: cuda.Module,
    tile: cuda.Function,
    tile_mx8: ?cuda.Function,
    tile_rht4: ?cuda.Function = null,
    tile_mx8_fp8: ?cuda.Function = null,
    tile_rht4_fp8: ?cuda.Function = null,
    down: cuda.Function,
    down_s2: ?cuda.Function = null,
    down_mx8: ?cuda.Function = null,
    down_mx8_rinv: ?cuda.Function = null,
    down_mx8_1c: ?cuda.Function = null,
    down_mx8_64: ?cuda.Function = null,
    down_mx8_64_rinv: ?cuda.Function = null,
    down_mx8_64_s2_rinv: ?cuda.Function = null,
    down_mx8_64_s4_rinv: ?cuda.Function = null,
    down_mx8_32_s2_rinv: ?cuda.Function = null,
    down_mx8_32_1c_rinv: ?cuda.Function = null,
    down_mx8_64_1c_rinv: ?cuda.Function = null,
    down_from_mx8_s4: ?cuda.Function = null,
    wb_down64_mode0: ?cuda.Function = null,
    wb_down64_slices: ?cuda.Function = null,
    wb_down64_slices_bf16: ?cuda.Function = null,
    wb_down64_moe16: ?cuda.Function = null,
    wb_down64_moe16_shbf16: ?cuda.Function = null,
    upmix: cuda.Function,
    upmix_256: ?cuda.Function = null,
    upmix_256_rht4: ?cuda.Function = null,
    upmix_256_dual_rht4: ?cuda.Function = null,
    upmix_256_mx8: ?cuda.Function = null,
    upmix_256_dual_mx8: ?cuda.Function = null,
    wb_mode0: ?cuda.Function = null,
    wb_slices: cuda.Function,
    wb_slices_bf16: ?cuda.Function = null,
    wb_moe: cuda.Function,
    wb_moe_shbf16: ?cuda.Function = null,
    wb_moe16: cuda.Function,
    wb_moe16_shbf16: ?cuda.Function = null,
    wb_moe_sum: ?cuda.Function = null,
    wb_moe_sum_shbf16: ?cuda.Function = null,
    wb_moe_sum_bf16: ?cuda.Function = null,
    wb_moe_sum_bf16_shbf16: ?cuda.Function = null,
    wb_mode0_rinv: ?cuda.Function = null,
    wb_slices_rinv: ?cuda.Function = null,
    wb_slices_bf16_rinv: ?cuda.Function = null,
    wb_moe16_rinv: ?cuda.Function = null,
    wb_moe16_shbf16_rinv: ?cuda.Function = null,
    wb_moe16_shbf16_rinv_v163: ?cuda.Function = null,
    wb_moe_sum_rinv: ?cuda.Function = null,
    wb_moe_sum_shbf16_rinv: ?cuda.Function = null,
    wb_moe_sum_bf16_rinv: ?cuda.Function = null,
    wb_moe_sum_bf16_shbf16_rinv: ?cuda.Function = null,
    wb_mode0_rinv_mx8: ?cuda.Function = null,
    wb_slices_rinv_mx8: ?cuda.Function = null,
    wb_slices_bf16_rinv_mx8: ?cuda.Function = null,
    wb_moe16_rinv_mx8: ?cuda.Function = null,
    wb_moe16_shbf16_rinv_mx8: ?cuda.Function = null,
    wb_moe_sum_rinv_mx8: ?cuda.Function = null,
    wb_moe_sum_shbf16_rinv_mx8: ?cuda.Function = null,
    // V17-B2 & V17-B3: hardware discard.global.L2 WB + 1-CTA zero-normalizer direct-MXFP8 down kernels.
    down_from_mx8_32_1c: ?cuda.Function = null,
    down_from_mx8_32_1c_disc: ?cuda.Function = null,
    down_from_mx8_64_1c: ?cuda.Function = null,
    down_from_mx8_64_1c_disc: ?cuda.Function = null,
    wb_slices_bf16_rinv_disc: ?cuda.Function = null,
    wb_slices_bf16_rinv_mx8_disc: ?cuda.Function = null,
    wb_moe16_shbf16_rinv_v163_disc: ?cuda.Function = null,
    wb_moe16_shbf16_rinv_v163_mx8: ?cuda.Function = null,
    wb_moe16_shbf16_rinv_v163_mx8_disc: ?cuda.Function = null,
    wb_moe_sum_rinv_disc: ?cuda.Function = null,
    wb_moe_sum_shbf16_rinv_disc: ?cuda.Function = null,
    wb_moe_sum_rinv_mx8_disc: ?cuda.Function = null,
    wb_moe_sum_shbf16_rinv_mx8_disc: ?cuda.Function = null,
    wb_moe_sum_bf16_rinv_disc: ?cuda.Function = null,
    wb_moe_sum_bf16_shbf16_rinv_disc: ?cuda.Function = null,
    wb_moe_sum_bf16_rinv_mx8: ?cuda.Function = null,
    wb_moe_sum_bf16_shbf16_rinv_mx8: ?cuda.Function = null,
    wb_moe_sum_bf16_rinv_mx8_disc: ?cuda.Function = null,
    wb_moe_sum_bf16_shbf16_rinv_mx8_disc: ?cuda.Function = null,
    // V17-B4 Tier-2 opt-in Block-32 INT8 H kernels (default OFF).
    h_bf16_to_i8: ?cuda.Function = null,
    h_i8_to_bf16: ?cuda.Function = null,
    down_i8_32_1c_rinv: ?cuda.Function = null,
    down_i8_64_1c_rinv: ?cuda.Function = null,
    wb_mode0_i8_rinv: ?cuda.Function = null,
    wb_slices_bf16_i8_rinv: ?cuda.Function = null,
    wb_moe16_shbf16_i8_rinv: ?cuda.Function = null,
    wb_moe_sum_shbf16_i8_rinv: ?cuda.Function = null,
    wb_moe_sum_bf16_shbf16_i8_rinv: ?cuda.Function = null,
    wb_mode0_i8_rinv_mx8: ?cuda.Function = null,
    wb_slices_bf16_i8_rinv_mx8: ?cuda.Function = null,
    wb_slices_bf16_i8_rinv_mx8_disc: ?cuda.Function = null,
    wb_moe16_shbf16_i8_rinv_mx8: ?cuda.Function = null,
    wb_moe16_shbf16_i8_rinv_mx8_disc: ?cuda.Function = null,
    wb_moe_sum_shbf16_i8_rinv_mx8: ?cuda.Function = null,
    wb_moe_sum_bf16_shbf16_i8_rinv_mx8: ?cuda.Function = null,
    wb_moe_sum_shbf16_i8_rinv_mx8_disc: ?cuda.Function = null,
    wb_moe_sum_bf16_shbf16_i8_rinv_mx8_disc: ?cuda.Function = null,
    upmix_256_i8: ?cuda.Function = null,
    upmix_256_rht4_i8: ?cuda.Function = null,
    upmix_256_dual_rht4_i8: ?cuda.Function = null,
    upmix_256_mx8_i8: ?cuda.Function = null,
    upmix_256_dual_mx8_i8: ?cuda.Function = null,
    // V18 lossless kernels: 8-warp MoeFold, early-exit down_64, 2-CTA/SM bank-conflict-free upmix_256 ([bf16, rht4, dual_rht4, mx8, dual_mx8])
    wb_moe_fold_f16_rinv_v18: ?cuda.Function = null,
    wb_moe_fold_f32_rinv_v18: ?cuda.Function = null,
    wb_moe_fold_i32_rinv_v18: ?cuda.Function = null,
    wb_moe_fold_i64_rinv_v18: ?cuda.Function = null,
    down_mx8_64_1c_ee_v18: ?cuda.Function = null,
    upmix_256_v18: [5]?cuda.Function = .{ null, null, null, null, null },
    // V19 Worker 1 (wHC) kernels: single-pass fused_wb_down_64, timed-barrier down_ee, fast-sigmoid/bt upmix_256, C=4 MoeFoldCols
    fused_wb_down_64_mode0_v19: ?cuda.Function = null,
    fused_wb_down_64_slices_bf16_v19: ?cuda.Function = null,
    fused_wb_down_64_moe_sum_bf16_v19: ?cuda.Function = null,
    down_mx8_64_1c_ee_bt_v19: ?cuda.Function = null,
    upmix_256_bt_v19: [5]?cuda.Function = .{ null, null, null, null, null },
    upmix_256_fs1_nobt_v19: [5]?cuda.Function = .{ null, null, null, null, null },
    upmix_256_fs1_v19: [5]?cuda.Function = .{ null, null, null, null, null },
    wb_moe_fold_cols_f16_v19: ?cuda.Function = null,
    wb_moe_fold_cols_f32_v19: ?cuda.Function = null,
    wb_moe_fold_cols_i32_v19: ?cuda.Function = null,
    wb_moe_fold_cols_i64_v19: ?cuda.Function = null,
    widen: cuda.Function,
    sh16_scatter: ?cuda.Function = null,
    /// Heap-owned mutable cache, L2 access policy, and M1 ping-pong stream/event state (safe across value copies).
    state: ?*State = null,
    /// Pre-tile down/up weights once and cache on device (eliminating 80x per-chunk retiling).
    cache_on: bool = true,
    /// Legacy standalone strip height in rows (0 disables legacy strip tiling; opt-in via TF_THOR_HC_STRIP_ROWS).
    strip_rows: usize = default_strip_rows,
    /// 2-kernel L2-pinned strip-fused wb_down64 -> upmix_128 (opt-in via TF_THOR_HC_STRIP_FUSE=1; default OFF).
    strip_fuse: bool = false,
    /// Strip height for strip-fused wb_down64 -> upmix_128 (1280 rows = 20 MiB H_strip, or TF_THOR_HC_STRIP_ROWS override).
    strip_fuse_rows: usize = default_strip_fuse_rows,
    /// M1 direct-RINV L2-resident strip pipeline (default ON on 35B d8; TF_THOR_V12_HC=0 / TF_THOR_HC_PINGPONG=0 kill switch).
    pingpong: bool = false,
    /// Use 2-stream overlap inside runPingPong (default ON on 35B d8; TF_THOR_HC_2STREAM=0 forces 1-stream strips).
    two_stream: bool = false,
    /// Capture & replay 2-stream ping-pong via CUDA Graph (`GRAPH2 S=640 M64_S4+U256`, default ON; TF_THOR_HC_GRAPH=0 disables).
    graph2: bool = false,
    /// Uniform strip height for M1 pipeline (default 640 rows -> 64s4; override via TF_THOR_HC_WB_STRIP).
    pingpong_rows: usize = default_pingpong_rows,
    /// 100% lossless BF16 BR (s.part) & SH (s.shared_out) on 1-rank prompt (default ON on 35B d8; TF_THOR_HC_BF16_BR=0 disables).
    bf16_br: bool = false,
    /// Use 516 TF MXFP8 down kernel on non-BF16 (mxfp8/rht4) weights.
    fp8_down: bool = true,
    /// Use CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW to pin H_strip in L2 (default OFF = 0 MiB matching W11; opt-in via TF_THOR_HC_L2_PIN=1).
    l2_pin: bool = false,
    /// v13 Track F3 master enable (default ON under TF_THOR_V13=1 / TF_THOR_V13_F3_HC=1).
    v13_f3: bool = false,
    /// v13 Track F3 upmix_256 fused activation quant emit override (null = auto per downstream weight under v13_f3).
    v13_upmix_emit: ?UpmixEmit = null,
    /// v14 Track P3 MXFP8 down geometry override (default auto: 64s4 <=5 tiles, 64s2 >=6 tiles).
    down_variant: DownVariant = .auto,
    /// v15 Track P2b direct-MXFP8 emit in writeback + zero-normalizer 2-CTA down (TF_THOR_V15_HC_WB_MX8=1 or TF_THOR_V15=1).
    v15_wb_mx8: bool = false,
    /// v16.1 Worker L2: L2-fit strip height + decoupled `ev_down` 3-slot ring overlap (`TF_THOR_V161_HC_L2FIT=1`).
    v161_l2fit: bool = false,
    /// v16.2 Worker C: 1-CTA-per-32-row K128 full-width MXFP8 down_d8 (`TF_THOR_V162_HC_DOWN_FAST=1`, default OFF).
    v162_hc_down_fast: bool = false,
    /// v16.3 Worker L3a: 1-CTA-per-64-row K128 full-width MXFP8 down_d8 (`TF_THOR_V163_HC_DOWN_BM64=1|attn|both`, default OFF).
    v163_down_bm64: DownBm64Mode = .off,
    /// v16.3 Worker L3a: asymmetric strip height for HC-Attn (`TF_THOR_V163_HC_ATTN_STRIP=1280`, default 0 = uniform `pingpong_rows`).
    v163_attn_strip: usize = 0,
    /// v16.3 Worker L3b: split-wave <=48-reg 6-CTA/SM `wb_moe16_shbf16_rinv_v163` (`TF_THOR_V163_WB_REG48=1`, default OFF).
    v163_wb_reg48: bool = false,
    /// v17 Worker B: hardware `discard.global.L2` on dead HC inputs/scratch (`TF_THOR_V17_HC_DISCARD_L2=1`, default OFF).
    v17_hc_discard_l2: bool = false,
    /// v17 Worker B: 1-read direct-MXFP8 HC pipeline (`TF_THOR_V17_HC_1READ=0|1|both|attn|moe`, default OFF).
    v17_hc_1read: V17OneReadMode = .off,
    /// v17 Worker B optional strip override under `TF_THOR_V17_HC_1READ=1` / `TF_THOR_V17_PF_I8_H=1` (0 = uniform `pingpong_rows`).
    v17_hc_strip: usize = 0,
    /// v17 Worker B Tier-2 opt-in parity flag: Block-32 symmetric INT8 H across L1..L38 (`TF_THOR_V17_PF_I8_H=1`, default OFF).
    v17_pf_i8_h: bool = false,
    /// v18 Worker B flags (ALL strictly default OFF = 0 -> guaranteed Step-0 invariance).
    v18_hc_bm64_moe: bool = false,
    v18_hc_down_ee: bool = false,
    v18_hc_upmix_opt: bool = false,
    /// v19 Worker 1 flags (ALL strictly default OFF = 0 -> guaranteed Step-0 invariance).
    v19_hc_fused_wbdn: bool = false,
    v19_hc_strip: usize = default_v19_strip_rows,
    v19_hc_fast_sigmoid: u8 = 0,
    v19_hc_bar_ticks: bool = false,
    /// V19.1 Combiner Micro-fix B: graph cache cap (default 128; `TF_THOR_V191_HC_GRAPH_CACHE=1` -> 1024).
    v191_max_graphs: usize = max_cached_graphs,
    /// The write-backs skip the shared rows' scatter and the zero slice's reads; off: TF_THOR_HC_LEAN=0.
    lean: bool,
    /// The MoE combine's routed slots (TF_THOR_MOE_SLOTS): bf16 when the experts' down call can store them (Thor.useY16).
    slots: Slots,

    /// The kernels on compute capability 11.0 unless TF_THOR_HC=0; null otherwise.
    pub fn load(d: *const cuda.Driver) !?ThorHc {
        if (!wanted(if (std.c.getenv(env)) |v| std.mem.span(v) else null)) return null;
        if (!cuda.kernels.available or cuda.kernels.thor_hc.len == 0) return null;
        if ((try d.capability(0)) != capability) return null;
        if (!is_d8 and (wt.dims != 2560 or wt.low != 320)) return null;
        var lib = d.lib;
        const enc = lib.lookup(Encode, "cuTensorMapEncodeTiled") orelse return null;
        var mod = try cuda.Module.load(d, cuda.kernels.thor_hc);
        errdefer mod.unload();
        const down = try mod.function(if (is_d8) "tf_thor_hc_down_d8" else "tf_thor_hc_down");
        try down.allowDynamicShared(down_smem);
        const upmix = try mod.function(if (is_d8) "tf_thor_hc_upmix_d8" else "tf_thor_hc_upmix");
        try upmix.allowDynamicShared(up_smem);
        var down_s2: ?cuda.Function = null;
        var down_mx8: ?cuda.Function = null;
        var down_mx8_rinv: ?cuda.Function = null;
        var down_mx8_1c: ?cuda.Function = null;
        var down_mx8_64: ?cuda.Function = null;
        var down_mx8_64_rinv: ?cuda.Function = null;
        var down_mx8_64_s2_rinv: ?cuda.Function = null;
        var down_mx8_64_s4_rinv: ?cuda.Function = null;
        var down_mx8_32_s2_rinv: ?cuda.Function = null;
        var down_mx8_32_1c_rinv: ?cuda.Function = null;
        var down_mx8_64_1c_rinv: ?cuda.Function = null;
        var down_from_mx8_s4: ?cuda.Function = null;
        var upmix_256: ?cuda.Function = null;
        var upmix_256_rht4: ?cuda.Function = null;
        var upmix_256_dual_rht4: ?cuda.Function = null;
        var upmix_256_mx8: ?cuda.Function = null;
        var upmix_256_dual_mx8: ?cuda.Function = null;
        var wb_down64_mode0: ?cuda.Function = null;
        var wb_down64_slices: ?cuda.Function = null;
        var wb_down64_slices_bf16: ?cuda.Function = null;
        var wb_down64_moe16: ?cuda.Function = null;
        var wb_down64_moe16_shbf16: ?cuda.Function = null;
        var wb_mode0: ?cuda.Function = null;
        var wb_slices_bf16: ?cuda.Function = null;
        var wb_moe_shbf16: ?cuda.Function = null;
        var wb_moe16_shbf16: ?cuda.Function = null;
        var wb_moe_sum: ?cuda.Function = null;
        var wb_moe_sum_shbf16: ?cuda.Function = null;
        var wb_moe_sum_bf16: ?cuda.Function = null;
        var wb_moe_sum_bf16_shbf16: ?cuda.Function = null;
        var wb_mode0_rinv: ?cuda.Function = null;
        var wb_slices_rinv: ?cuda.Function = null;
        var wb_slices_bf16_rinv: ?cuda.Function = null;
        var wb_moe16_rinv: ?cuda.Function = null;
        var wb_moe16_shbf16_rinv: ?cuda.Function = null;
        var wb_moe16_shbf16_rinv_v163: ?cuda.Function = null;
        var wb_moe_sum_rinv: ?cuda.Function = null;
        var wb_moe_sum_shbf16_rinv: ?cuda.Function = null;
        var wb_moe_sum_bf16_rinv: ?cuda.Function = null;
        var wb_moe_sum_bf16_shbf16_rinv: ?cuda.Function = null;
        var wb_mode0_rinv_mx8: ?cuda.Function = null;
        var wb_slices_rinv_mx8: ?cuda.Function = null;
        var wb_slices_bf16_rinv_mx8: ?cuda.Function = null;
        var wb_moe16_rinv_mx8: ?cuda.Function = null;
        var wb_moe16_shbf16_rinv_mx8: ?cuda.Function = null;
        var wb_moe_sum_rinv_mx8: ?cuda.Function = null;
        var wb_moe_sum_shbf16_rinv_mx8: ?cuda.Function = null;
        var down_from_mx8_32_1c: ?cuda.Function = null;
        var down_from_mx8_32_1c_disc: ?cuda.Function = null;
        var down_from_mx8_64_1c: ?cuda.Function = null;
        var down_from_mx8_64_1c_disc: ?cuda.Function = null;
        var wb_slices_bf16_rinv_disc: ?cuda.Function = null;
        var wb_slices_bf16_rinv_mx8_disc: ?cuda.Function = null;
        var wb_moe16_shbf16_rinv_v163_disc: ?cuda.Function = null;
        var wb_moe16_shbf16_rinv_v163_mx8: ?cuda.Function = null;
        var wb_moe16_shbf16_rinv_v163_mx8_disc: ?cuda.Function = null;
        var wb_moe_sum_rinv_disc: ?cuda.Function = null;
        var wb_moe_sum_shbf16_rinv_disc: ?cuda.Function = null;
        var wb_moe_sum_rinv_mx8_disc: ?cuda.Function = null;
        var wb_moe_sum_shbf16_rinv_mx8_disc: ?cuda.Function = null;
        var wb_moe_sum_bf16_rinv_disc: ?cuda.Function = null;
        var wb_moe_sum_bf16_shbf16_rinv_disc: ?cuda.Function = null;
        var wb_moe_sum_bf16_rinv_mx8: ?cuda.Function = null;
        var wb_moe_sum_bf16_shbf16_rinv_mx8: ?cuda.Function = null;
        var wb_moe_sum_bf16_rinv_mx8_disc: ?cuda.Function = null;
        var wb_moe_sum_bf16_shbf16_rinv_mx8_disc: ?cuda.Function = null;
        var h_bf16_to_i8: ?cuda.Function = null;
        var h_i8_to_bf16: ?cuda.Function = null;
        var down_i8_32_1c_rinv: ?cuda.Function = null;
        var down_i8_64_1c_rinv: ?cuda.Function = null;
        var wb_mode0_i8_rinv: ?cuda.Function = null;
        var wb_slices_bf16_i8_rinv: ?cuda.Function = null;
        var wb_moe16_shbf16_i8_rinv: ?cuda.Function = null;
        var wb_moe_sum_shbf16_i8_rinv: ?cuda.Function = null;
        var wb_moe_sum_bf16_shbf16_i8_rinv: ?cuda.Function = null;
        var wb_mode0_i8_rinv_mx8: ?cuda.Function = null;
        var wb_slices_bf16_i8_rinv_mx8: ?cuda.Function = null;
        var wb_slices_bf16_i8_rinv_mx8_disc: ?cuda.Function = null;
        var wb_moe16_shbf16_i8_rinv_mx8: ?cuda.Function = null;
        var wb_moe16_shbf16_i8_rinv_mx8_disc: ?cuda.Function = null;
        var wb_moe_sum_shbf16_i8_rinv_mx8: ?cuda.Function = null;
        var wb_moe_sum_bf16_shbf16_i8_rinv_mx8: ?cuda.Function = null;
        var wb_moe_sum_shbf16_i8_rinv_mx8_disc: ?cuda.Function = null;
        var wb_moe_sum_bf16_shbf16_i8_rinv_mx8_disc: ?cuda.Function = null;
        var upmix_256_i8: ?cuda.Function = null;
        var upmix_256_rht4_i8: ?cuda.Function = null;
        var upmix_256_dual_rht4_i8: ?cuda.Function = null;
        var upmix_256_mx8_i8: ?cuda.Function = null;
        var upmix_256_dual_mx8_i8: ?cuda.Function = null;
        var wb_moe_fold_f16_rinv_v18: ?cuda.Function = null;
        var wb_moe_fold_f32_rinv_v18: ?cuda.Function = null;
        var wb_moe_fold_i32_rinv_v18: ?cuda.Function = null;
        var wb_moe_fold_i64_rinv_v18: ?cuda.Function = null;
        var down_mx8_64_1c_ee_v18: ?cuda.Function = null;
        var upmix_256_v18: [5]?cuda.Function = .{ null, null, null, null, null };
        var fused_wb_down_64_mode0_v19: ?cuda.Function = null;
        var fused_wb_down_64_slices_bf16_v19: ?cuda.Function = null;
        var fused_wb_down_64_moe_sum_bf16_v19: ?cuda.Function = null;
        var down_mx8_64_1c_ee_bt_v19: ?cuda.Function = null;
        var upmix_256_bt_v19: [5]?cuda.Function = .{ null, null, null, null, null };
        var upmix_256_fs1_nobt_v19: [5]?cuda.Function = .{ null, null, null, null, null };
        var upmix_256_fs1_v19: [5]?cuda.Function = .{ null, null, null, null, null };
        var wb_moe_fold_cols_f16_v19: ?cuda.Function = null;
        var wb_moe_fold_cols_f32_v19: ?cuda.Function = null;
        var wb_moe_fold_cols_i32_v19: ?cuda.Function = null;
        var wb_moe_fold_cols_i64_v19: ?cuda.Function = null;
        var sh16_scatter: ?cuda.Function = null;
        var tile_mx8_fp8: ?cuda.Function = null;
        var tile_rht4_fp8: ?cuda.Function = null;
        var state: ?*State = null;
        errdefer if (state) |st| st.deinit();
        const cache_on = is_d8 and wanted(if (std.c.getenv(cache_env)) |v| std.mem.span(v) else null);
        const strip_rows = if (is_d8) stripRowsFrom(if (std.c.getenv(strip_rows_env)) |v| std.mem.span(v) else null) else 0;
        const fp8_down = is_d8 and wanted(if (std.c.getenv(fp8_env)) |v| std.mem.span(v) else null);
        const strip_fuse_req = is_d8 and optIn(if (std.c.getenv(strip_fuse_env)) |v| std.mem.span(v) else null);
        const pingpong_req = is_d8 and wanted(if (std.c.getenv(v12_env)) |v| std.mem.span(v) else null) and wanted(if (std.c.getenv(pingpong_env)) |v| std.mem.span(v) else null);
        const two_stream_req = is_d8 and wanted(if (std.c.getenv(pingpong_2stream_env)) |v| std.mem.span(v) else null);
        const graph2_req = graph2Wanted(is_d8, two_stream_req, if (std.c.getenv(graph_env)) |v| std.mem.span(v) else null);
        const v161_l2fit_req = is_d8 and optIn(if (std.c.getenv(v161_l2fit_env)) |v| std.mem.span(v) else null);
        const v162_hc_down_fast_req = is_d8 and optIn(if (std.c.getenv(v162_hc_down_fast_env)) |v| std.mem.span(v) else null);
        const v163_hc_fast_val = if (std.c.getenv(v163_hc_fast_env)) |v| std.mem.span(v) else null;
        const v163_down_bm64_req: DownBm64Mode = if (is_d8) try v163DownBm64From(if (std.c.getenv(v163_hc_down_bm64_env)) |v| std.mem.span(v) else null, v163_hc_fast_val) else .off;
        const v163_attn_strip_req: usize = if (is_d8) v163AttnStripFrom(if (std.c.getenv(v163_hc_attn_strip_env)) |v| std.mem.span(v) else null, v163_hc_fast_val) else 0;
        const v163_wb_reg48_req: bool = is_d8 and v163WbReg48Wanted(if (std.c.getenv(v163_wb_reg48_env)) |v| std.mem.span(v) else null, v163_hc_fast_val);
        const wb_strip_val = if (std.c.getenv(wb_strip_env)) |v| std.mem.span(v) else null;
        const v161_strip_val = if (std.c.getenv(v161_strip_env)) |v| std.mem.span(v) else null;
        const pingpong_rows = if (is_d8) effectivePingPongRows(v161_l2fit_req, wb_strip_val, v161_strip_val) else 0;
        const bf16_br_req = is_d8 and wanted(if (std.c.getenv(bf16_br_env)) |v| std.mem.span(v) else null);
        const v13_master_val = if (std.c.getenv("TF_THOR_V13")) |v| std.mem.span(v) else null;
        const v13_f3_req = is_d8 and v13MasterFlag(if (std.c.getenv(v13_f3_env)) |v| std.mem.span(v) else null, v13_master_val);
        const upmix_quant_raw = if (std.c.getenv(v13_upmix_quant_env)) |v| std.mem.span(v) else null;
        const v13_upmix_emit: ?UpmixEmit = if (is_d8 and upmix_quant_raw != null) try upmixEmitFrom(upmix_quant_raw) else null;
        const down_variant: DownVariant = if (is_d8) try downVariantFrom(if (std.c.getenv(down_variant_env)) |v| std.mem.span(v) else null) else .auto;
        const v15_master_val = if (std.c.getenv("TF_THOR_V15")) |v| std.mem.span(v) else null;
        const v15_wb_mx8_req = is_d8 and v15WbMx8Wanted(if (std.c.getenv(v15_wb_mx8_env)) |v| std.mem.span(v) else null, v15_master_val);
        const v17_hc_discard_l2_req = is_d8 and optIn(if (std.c.getenv(v17_hc_discard_l2_env)) |v| std.mem.span(v) else null);
        const v17_hc_1read_req: V17OneReadMode = if (is_d8) v17OneReadModeFrom(if (std.c.getenv(v17_hc_1read_env)) |v| std.mem.span(v) else null) else .off;
        const v17_hc_strip_req: usize = if (is_d8) v17HcStripFrom(if (std.c.getenv(v17_hc_strip_env)) |v| std.mem.span(v) else null) else 0;
        const v17_pf_i8_h_req = is_d8 and optIn(if (std.c.getenv(v17_pf_i8_h_env)) |v| std.mem.span(v) else null);
        const v18_hc_bm64_moe_req = is_d8 and optIn(if (std.c.getenv(v18_hc_bm64_moe_env)) |v| std.mem.span(v) else null);
        const v18_hc_down_ee_req = is_d8 and optIn(if (std.c.getenv(v18_hc_down_ee_env)) |v| std.mem.span(v) else null);
        const v18_hc_upmix_opt_req = is_d8 and optIn(if (std.c.getenv(v18_hc_upmix_opt_env)) |v| std.mem.span(v) else null);
        const v19_hc_fused_wbdn_req = is_d8 and optIn(if (std.c.getenv(v19_hc_fused_wbdn_env)) |v| std.mem.span(v) else null);
        const v19_hc_strip_req: usize = if (is_d8) v19StripFrom(if (std.c.getenv(v19_hc_strip_env)) |v| std.mem.span(v) else null) else default_v19_strip_rows;
        const v19_hc_fast_sigmoid_req: u8 = if (is_d8) v19FastSigmoidFrom(if (std.c.getenv(v19_hc_fast_sigmoid_env)) |v| std.mem.span(v) else null) else 0;
        const v19_hc_bar_ticks_req = is_d8 and optIn(if (std.c.getenv(v19_hc_bar_ticks_env)) |v| std.mem.span(v) else null);
        const v191_max_graphs: usize = if (is_d8) v191MaxGraphsFrom(if (std.c.getenv(v191_hc_graph_cache_env)) |v| std.mem.span(v) else null) else max_cached_graphs;
        var strip_fuse = false;
        const strip_fuse_rows: usize = if (strip_rows > 0) strip_rows else default_strip_fuse_rows;
        var pingpong = false;
        var v15_wb_mx8 = false;
        var v161_l2fit = false;
        var v162_hc_down_fast = false;
        var v163_down_bm64: DownBm64Mode = .off;
        var v163_attn_strip: usize = 0;
        var v163_wb_reg48 = false;
        var v17_hc_discard_l2 = false;
        var v17_hc_1read: V17OneReadMode = .off;
        var v17_hc_strip: usize = 0;
        var v17_pf_i8_h = false;
        var v18_hc_bm64_moe = false;
        var v18_hc_down_ee = false;
        var v18_hc_upmix_opt = false;
        var v19_hc_fused_wbdn = false;
        var v19_hc_fast_sigmoid: u8 = 0;
        var v19_hc_bar_ticks = false;
        var bf16_br = false;
        var l2_pin = false;
        if (is_d8) {
            if (mod.function("tf_thor_hc_down_d8_s2")) |f| {
                f.allowDynamicShared(down_s2_smem) catch {};
                down_s2 = f;
            } else |_| {}
            if (mod.function("tf_thor_hc_down_d8_mx8")) |f| {
                f.allowDynamicShared(down_mx8_smem) catch {};
                down_mx8 = f;
            } else |_| {}
            if (mod.function("tf_thor_hc_down_d8_mx8_rinv")) |f| {
                f.allowDynamicShared(down_mx8_smem) catch {};
                down_mx8_rinv = f;
            } else |_| {}
            if (mod.function("tf_thor_hc_down_d8_mx8_1c")) |f| {
                f.allowDynamicShared(down_mx8_1c_smem) catch {};
                down_mx8_1c = f;
            } else |_| {}
            if (mod.function("tf_thor_hc_down_d8_mx8_64")) |f| {
                f.allowDynamicShared(down_mx8_64_smem) catch {};
                down_mx8_64 = f;
            } else |_| {}
            if (mod.function("tf_thor_hc_down_d8_mx8_64_rinv")) |f| {
                f.allowDynamicShared(down_mx8_64_smem) catch {};
                down_mx8_64_rinv = f;
            } else |_| {}
            if (mod.function("tf_thor_hc_down_d8_mx8_64_s2_rinv")) |f| {
                f.allowDynamicShared(down_mx8_64_s2_smem) catch {};
                down_mx8_64_s2_rinv = f;
            } else |_| {}
            if (mod.function("tf_thor_hc_down_d8_mx8_64_s4_rinv")) |f| {
                f.allowDynamicShared(down_mx8_64_s4_smem) catch {};
                down_mx8_64_s4_rinv = f;
            } else |_| {}
            if (mod.function("tf_thor_hc_down_d8_mx8_32_s2_rinv")) |f| {
                f.allowDynamicShared(down_mx8_32_s2_smem) catch {};
                down_mx8_32_s2_rinv = f;
            } else |_| {}
            if (mod.function("tf_thor_hc_down_d8_mx8_32_1c_rinv")) |f| {
                f.allowDynamicShared(down_mx8_32_1c_smem) catch {};
                down_mx8_32_1c_rinv = f;
            } else |_| {}
            if (mod.function("tf_thor_hc_down_d8_mx8_64_1c_rinv")) |f| {
                f.allowDynamicShared(down_mx8_64_1c_smem) catch {};
                down_mx8_64_1c_rinv = f;
            } else |_| {}
            if (mod.function("tf_thor_hc_down_d8_from_mx8_s4")) |f| {
                f.allowDynamicShared(down_from_mx8_s4_smem) catch {};
                down_from_mx8_s4 = f;
            } else |_| {}
            if (mod.function("tf_thor_hc_down_d8_from_mx8_32_1c")) |f| {
                f.allowDynamicShared(down_from_mx8_1c_smem) catch {};
                down_from_mx8_32_1c = f;
            } else |_| {}
            if (mod.function("tf_thor_hc_down_d8_from_mx8_32_1c_disc")) |f| {
                f.allowDynamicShared(down_from_mx8_1c_smem) catch {};
                down_from_mx8_32_1c_disc = f;
            } else |_| {}
            if (mod.function("tf_thor_hc_down_d8_from_mx8_64_1c")) |f| {
                f.allowDynamicShared(down_from_mx8_1c_smem) catch {};
                down_from_mx8_64_1c = f;
            } else |_| {}
            if (mod.function("tf_thor_hc_down_d8_from_mx8_64_1c_disc")) |f| {
                f.allowDynamicShared(down_from_mx8_1c_smem) catch {};
                down_from_mx8_64_1c_disc = f;
            } else |_| {}
            if (mod.function("tf_thor_hc_upmix_d8_256")) |f| {
                f.allowDynamicShared(up256_smem) catch {};
                upmix_256 = f;
            } else |_| {}
            if (mod.function("tf_thor_hc_upmix_d8_256_rht4")) |f| {
                f.allowDynamicShared(up256_smem) catch {};
                upmix_256_rht4 = f;
            } else |_| {}
            if (mod.function("tf_thor_hc_upmix_d8_256_dual_rht4")) |f| {
                f.allowDynamicShared(up256_smem) catch {};
                upmix_256_dual_rht4 = f;
            } else |_| {}
            if (mod.function("tf_thor_hc_upmix_d8_256_mx8")) |f| {
                f.allowDynamicShared(up256_smem) catch {};
                upmix_256_mx8 = f;
            } else |_| {}
            if (mod.function("tf_thor_hc_upmix_d8_256_dual_mx8")) |f| {
                f.allowDynamicShared(up256_smem) catch {};
                upmix_256_dual_mx8 = f;
            } else |_| {}
            if (mod.function("tf_thor_hc_wb_down64_mode0_mx8_d8")) |f| {
                f.allowDynamicShared(wb_down64_smem) catch {};
                wb_down64_mode0 = f;
            } else |_| {}
            if (mod.function("tf_thor_hc_wb_down64_slices_mx8_d8")) |f| {
                f.allowDynamicShared(wb_down64_smem) catch {};
                wb_down64_slices = f;
            } else |_| {}
            if (mod.function("tf_thor_hc_wb_down64_slices_bf16_mx8_d8")) |f| {
                f.allowDynamicShared(wb_down64_smem) catch {};
                wb_down64_slices_bf16 = f;
            } else |_| {}
            if (mod.function("tf_thor_hc_wb_down64_moe16_mx8_d8")) |f| {
                f.allowDynamicShared(wb_down64_smem) catch {};
                wb_down64_moe16 = f;
            } else |_| {}
            if (mod.function("tf_thor_hc_wb_down64_moe16_shbf16_mx8_d8")) |f| {
                f.allowDynamicShared(wb_down64_smem) catch {};
                wb_down64_moe16_shbf16 = f;
            } else |_| {}
            wb_mode0 = mod.function("tf_thor_hc_wb_mode0_d8") catch null;
            wb_slices_bf16 = mod.function("tf_thor_hc_wb_slices_bf16_d8") catch null;
            wb_moe_shbf16 = mod.function("tf_thor_hc_wb_moe_shbf16_d8") catch null;
            wb_moe16_shbf16 = mod.function("tf_thor_hc_wb_moe16_shbf16_d8") catch null;
            wb_moe_sum = mod.function("tf_thor_hc_wb_moe_sum_d8") catch null;
            wb_moe_sum_shbf16 = mod.function("tf_thor_hc_wb_moe_sum_shbf16_d8") catch null;
            wb_moe_sum_bf16 = mod.function("tf_thor_hc_wb_moe_sum_bf16_d8") catch null;
            wb_moe_sum_bf16_shbf16 = mod.function("tf_thor_hc_wb_moe_sum_bf16_shbf16_d8") catch null;
            wb_mode0_rinv = mod.function("tf_thor_hc_wb_mode0_rinv_d8") catch null;
            wb_slices_rinv = mod.function("tf_thor_hc_wb_slices_rinv_d8") catch null;
            wb_slices_bf16_rinv = mod.function("tf_thor_hc_wb_slices_bf16_rinv_d8") catch null;
            wb_moe16_rinv = mod.function("tf_thor_hc_wb_moe16_rinv_d8") catch null;
            wb_moe16_shbf16_rinv = mod.function("tf_thor_hc_wb_moe16_shbf16_rinv_d8") catch null;
            wb_moe16_shbf16_rinv_v163 = mod.function("tf_thor_hc_wb_moe16_shbf16_rinv_v163") catch null;
            wb_moe_sum_rinv = mod.function("tf_thor_hc_wb_moe_sum_rinv_d8") catch null;
            wb_moe_sum_shbf16_rinv = mod.function("tf_thor_hc_wb_moe_sum_shbf16_rinv_d8") catch null;
            wb_moe_sum_bf16_rinv = mod.function("tf_thor_hc_wb_moe_sum_bf16_rinv_d8") catch null;
            wb_moe_sum_bf16_shbf16_rinv = mod.function("tf_thor_hc_wb_moe_sum_bf16_shbf16_rinv_d8") catch null;
            wb_mode0_rinv_mx8 = mod.function("tf_thor_hc_wb_mode0_rinv_mx8_d8") catch null;
            wb_slices_rinv_mx8 = mod.function("tf_thor_hc_wb_slices_rinv_mx8_d8") catch null;
            wb_slices_bf16_rinv_mx8 = mod.function("tf_thor_hc_wb_slices_bf16_rinv_mx8_d8") catch null;
            wb_moe16_rinv_mx8 = mod.function("tf_thor_hc_wb_moe16_rinv_mx8_d8") catch null;
            wb_moe16_shbf16_rinv_mx8 = mod.function("tf_thor_hc_wb_moe16_shbf16_rinv_mx8_d8") catch null;
            wb_moe_sum_rinv_mx8 = mod.function("tf_thor_hc_wb_moe_sum_rinv_mx8_d8") catch null;
            wb_moe_sum_shbf16_rinv_mx8 = mod.function("tf_thor_hc_wb_moe_sum_shbf16_rinv_mx8_d8") catch null;
            wb_slices_bf16_rinv_disc = mod.function("tf_thor_hc_wb_slices_bf16_rinv_disc_d8") catch null;
            wb_slices_bf16_rinv_mx8_disc = mod.function("tf_thor_hc_wb_slices_bf16_rinv_mx8_disc_d8") catch null;
            wb_moe16_shbf16_rinv_v163_disc = mod.function("tf_thor_hc_wb_moe16_shbf16_rinv_v163_disc") catch null;
            wb_moe16_shbf16_rinv_v163_mx8 = mod.function("tf_thor_hc_wb_moe16_shbf16_rinv_v163_mx8") catch null;
            wb_moe16_shbf16_rinv_v163_mx8_disc = mod.function("tf_thor_hc_wb_moe16_shbf16_rinv_v163_mx8_disc") catch null;
            wb_moe_sum_rinv_disc = mod.function("tf_thor_hc_wb_moe_sum_rinv_disc_d8") catch null;
            wb_moe_sum_shbf16_rinv_disc = mod.function("tf_thor_hc_wb_moe_sum_shbf16_rinv_disc_d8") catch null;
            wb_moe_sum_rinv_mx8_disc = mod.function("tf_thor_hc_wb_moe_sum_rinv_mx8_disc_d8") catch null;
            wb_moe_sum_shbf16_rinv_mx8_disc = mod.function("tf_thor_hc_wb_moe_sum_shbf16_rinv_mx8_disc_d8") catch null;
            wb_moe_sum_bf16_rinv_disc = mod.function("tf_thor_hc_wb_moe_sum_bf16_rinv_disc_d8") catch null;
            wb_moe_sum_bf16_shbf16_rinv_disc = mod.function("tf_thor_hc_wb_moe_sum_bf16_shbf16_rinv_disc_d8") catch null;
            wb_moe_sum_bf16_rinv_mx8 = mod.function("tf_thor_hc_wb_moe_sum_bf16_rinv_mx8_d8") catch null;
            wb_moe_sum_bf16_shbf16_rinv_mx8 = mod.function("tf_thor_hc_wb_moe_sum_bf16_shbf16_rinv_mx8_d8") catch null;
            wb_moe_sum_bf16_rinv_mx8_disc = mod.function("tf_thor_hc_wb_moe_sum_bf16_rinv_mx8_disc_d8") catch null;
            wb_moe_sum_bf16_shbf16_rinv_mx8_disc = mod.function("tf_thor_hc_wb_moe_sum_bf16_shbf16_rinv_mx8_disc_d8") catch null;
            h_bf16_to_i8 = mod.function("tf_thor_hc_h_bf16_to_i8") catch null;
            h_i8_to_bf16 = mod.function("tf_thor_hc_h_i8_to_bf16") catch null;
            if (mod.function("tf_thor_hc_down_d8_i8_32_1c_rinv")) |f| {
                f.allowDynamicShared(down_mx8_32_1c_smem) catch {};
                down_i8_32_1c_rinv = f;
            } else |_| {}
            if (mod.function("tf_thor_hc_down_d8_i8_64_1c_rinv")) |f| {
                f.allowDynamicShared(down_mx8_64_1c_smem) catch {};
                down_i8_64_1c_rinv = f;
            } else |_| {}
            wb_mode0_i8_rinv = mod.function("tf_thor_hc_wb_mode0_i8_rinv_d8") catch null;
            wb_slices_bf16_i8_rinv = mod.function("tf_thor_hc_wb_slices_bf16_i8_rinv_d8") catch null;
            wb_moe16_shbf16_i8_rinv = mod.function("tf_thor_hc_wb_moe16_shbf16_i8_rinv_d8") catch null;
            wb_moe_sum_shbf16_i8_rinv = mod.function("tf_thor_hc_wb_moe_sum_shbf16_i8_rinv_d8") catch null;
            wb_moe_sum_bf16_shbf16_i8_rinv = mod.function("tf_thor_hc_wb_moe_sum_bf16_shbf16_i8_rinv_d8") catch null;
            wb_mode0_i8_rinv_mx8 = mod.function("tf_thor_hc_wb_mode0_i8_rinv_mx8_d8") catch null;
            wb_slices_bf16_i8_rinv_mx8 = mod.function("tf_thor_hc_wb_slices_bf16_i8_rinv_mx8_d8") catch null;
            wb_slices_bf16_i8_rinv_mx8_disc = mod.function("tf_thor_hc_wb_slices_bf16_i8_rinv_mx8_disc_d8") catch null;
            wb_moe16_shbf16_i8_rinv_mx8 = mod.function("tf_thor_hc_wb_moe16_shbf16_i8_rinv_mx8_d8") catch null;
            wb_moe16_shbf16_i8_rinv_mx8_disc = mod.function("tf_thor_hc_wb_moe16_shbf16_i8_rinv_mx8_disc_d8") catch null;
            wb_moe_sum_shbf16_i8_rinv_mx8 = mod.function("tf_thor_hc_wb_moe_sum_shbf16_i8_rinv_mx8_d8") catch null;
            wb_moe_sum_bf16_shbf16_i8_rinv_mx8 = mod.function("tf_thor_hc_wb_moe_sum_bf16_shbf16_i8_rinv_mx8_d8") catch null;
            wb_moe_sum_shbf16_i8_rinv_mx8_disc = mod.function("tf_thor_hc_wb_moe_sum_shbf16_i8_rinv_mx8_disc_d8") catch null;
            wb_moe_sum_bf16_shbf16_i8_rinv_mx8_disc = mod.function("tf_thor_hc_wb_moe_sum_bf16_shbf16_i8_rinv_mx8_disc_d8") catch null;
            if (mod.function("tf_thor_hc_upmix_d8_256_i8")) |f| {
                f.allowDynamicShared(up256_smem) catch {};
                upmix_256_i8 = f;
            } else |_| {}
            if (mod.function("tf_thor_hc_upmix_d8_256_rht4_i8")) |f| {
                f.allowDynamicShared(up256_smem) catch {};
                upmix_256_rht4_i8 = f;
            } else |_| {}
            if (mod.function("tf_thor_hc_upmix_d8_256_dual_rht4_i8")) |f| {
                f.allowDynamicShared(up256_smem) catch {};
                upmix_256_dual_rht4_i8 = f;
            } else |_| {}
            if (mod.function("tf_thor_hc_upmix_d8_256_mx8_i8")) |f| {
                f.allowDynamicShared(up256_smem) catch {};
                upmix_256_mx8_i8 = f;
            } else |_| {}
            if (mod.function("tf_thor_hc_upmix_d8_256_dual_mx8_i8")) |f| {
                f.allowDynamicShared(up256_smem) catch {};
                upmix_256_dual_mx8_i8 = f;
            } else |_| {}
            wb_moe_fold_f16_rinv_v18 = mod.function("tf_thor_hc_wb_moe_fold_f16_rinv_v18") catch null;
            wb_moe_fold_f32_rinv_v18 = mod.function("tf_thor_hc_wb_moe_fold_f32_rinv_v18") catch null;
            wb_moe_fold_i32_rinv_v18 = mod.function("tf_thor_hc_wb_moe_fold_i32_rinv_v18") catch null;
            wb_moe_fold_i64_rinv_v18 = mod.function("tf_thor_hc_wb_moe_fold_i64_rinv_v18") catch null;
            if (mod.function("tf_thor_hc_down_d8_mx8_64_1c_ee_v18")) |f| {
                f.allowDynamicShared(down_mx8_64_1c_ee_v18_smem) catch {};
                down_mx8_64_1c_ee_v18 = f;
            } else |_| {}
            const v18_up_names = [5][:0]const u8{
                "tf_thor_hc_upmix_d8_256_v18",
                "tf_thor_hc_upmix_d8_256_rht4_v18",
                "tf_thor_hc_upmix_d8_256_dual_rht4_v18",
                "tf_thor_hc_upmix_d8_256_mx8_v18",
                "tf_thor_hc_upmix_d8_256_dual_mx8_v18",
            };
            for (0..5) |vi| {
                if (mod.function(v18_up_names[vi])) |f| {
                    f.allowDynamicShared(up256_smem) catch {};
                    upmix_256_v18[vi] = f;
                } else |_| {}
            }
            if (mod.function("tf_thor_hc_fused_wb_down_64_mode0_v19")) |f| {
                f.allowDynamicShared(v19_fused_mode0_smem) catch {};
                fused_wb_down_64_mode0_v19 = f;
            } else |_| {}
            if (mod.function("tf_thor_hc_fused_wb_down_64_slices_bf16_v19")) |f| {
                f.allowDynamicShared(v19_fused_slices_smem) catch {};
                fused_wb_down_64_slices_bf16_v19 = f;
            } else |_| {}
            if (mod.function("tf_thor_hc_fused_wb_down_64_moe_sum_bf16_v19")) |f| {
                f.allowDynamicShared(v19_fused_moe_sum_smem) catch {};
                fused_wb_down_64_moe_sum_bf16_v19 = f;
            } else |_| {}
            if (mod.function("tf_thor_hc_down_d8_mx8_64_1c_ee_bt_v19")) |f| {
                f.allowDynamicShared(down_mx8_64_1c_ee_v18_smem) catch {};
                down_mx8_64_1c_ee_bt_v19 = f;
            } else |_| {}
            const v19_up_sets = .{
                .{ &upmix_256_bt_v19, [5][:0]const u8{
                    "tf_thor_hc_upmix_d8_256_bt_v19",
                    "tf_thor_hc_upmix_d8_256_rht4_bt_v19",
                    "tf_thor_hc_upmix_d8_256_dual_rht4_bt_v19",
                    "tf_thor_hc_upmix_d8_256_mx8_bt_v19",
                    "tf_thor_hc_upmix_d8_256_dual_mx8_bt_v19",
                } },
                .{ &upmix_256_fs1_nobt_v19, [5][:0]const u8{
                    "tf_thor_hc_upmix_d8_256_fs1_nobt_v19",
                    "tf_thor_hc_upmix_d8_256_rht4_fs1_nobt_v19",
                    "tf_thor_hc_upmix_d8_256_dual_rht4_fs1_nobt_v19",
                    "tf_thor_hc_upmix_d8_256_mx8_fs1_nobt_v19",
                    "tf_thor_hc_upmix_d8_256_dual_mx8_fs1_nobt_v19",
                } },
                .{ &upmix_256_fs1_v19, [5][:0]const u8{
                    "tf_thor_hc_upmix_d8_256_fs1_v19",
                    "tf_thor_hc_upmix_d8_256_rht4_fs1_v19",
                    "tf_thor_hc_upmix_d8_256_dual_rht4_fs1_v19",
                    "tf_thor_hc_upmix_d8_256_mx8_fs1_v19",
                    "tf_thor_hc_upmix_d8_256_dual_mx8_fs1_v19",
                } },
            };
            inline for (v19_up_sets) |entry| {
                for (0..5) |vi| {
                    if (mod.function(entry[1][vi])) |f| {
                        f.allowDynamicShared(up256_smem) catch {};
                        entry[0][vi] = f;
                    } else |_| {}
                }
            }
            wb_moe_fold_cols_f16_v19 = mod.function("tf_thor_hc_wb_moe_fold_cols_f16_v19") catch null;
            wb_moe_fold_cols_f32_v19 = mod.function("tf_thor_hc_wb_moe_fold_cols_f32_v19") catch null;
            wb_moe_fold_cols_i32_v19 = mod.function("tf_thor_hc_wb_moe_fold_cols_i32_v19") catch null;
            wb_moe_fold_cols_i64_v19 = mod.function("tf_thor_hc_wb_moe_fold_cols_i64_v19") catch null;
            sh16_scatter = mod.function("tf_thor_hc_sh16_scatter_d8") catch null;
            tile_mx8_fp8 = mod.function("tf_thor_hc_tile_d8_mx8_fp8") catch null;
            tile_rht4_fp8 = mod.function("tf_thor_hc_tile_d8_rht4_fp8") catch null;
            strip_fuse = strip_fuse_req and fp8_down and wb_down64_mode0 != null and wb_down64_slices != null and wb_down64_moe16 != null;
            pingpong = pingpong_req and pingpong_rows > 0 and !strip_fuse and fp8_down and
                (down_mx8_64_s4_rinv != null or down_mx8_64_s2_rinv != null or down_mx8_64_rinv != null) and
                wb_mode0_rinv != null and
                wb_slices_rinv != null and wb_slices_bf16_rinv != null and
                wb_moe16_rinv != null and wb_moe16_shbf16_rinv != null and
                wb_moe_sum_rinv != null and wb_moe_sum_shbf16_rinv != null;
            v15_wb_mx8 = v15_wb_mx8_req and pingpong and
                down_from_mx8_s4 != null and
                wb_mode0_rinv_mx8 != null and
                wb_slices_rinv_mx8 != null and wb_slices_bf16_rinv_mx8 != null and
                wb_moe16_rinv_mx8 != null and wb_moe16_shbf16_rinv_mx8 != null and
                wb_moe_sum_rinv_mx8 != null and wb_moe_sum_shbf16_rinv_mx8 != null;
            v161_l2fit = v161_l2fit_req and pingpong;
            v162_hc_down_fast = v162_hc_down_fast_req and pingpong and down_mx8_32_1c_rinv != null;
            v163_down_bm64 = if (pingpong and down_mx8_64_1c_rinv != null) v163_down_bm64_req else .off;
            v163_attn_strip = if (pingpong) v163_attn_strip_req else 0;
            v163_wb_reg48 = v163_wb_reg48_req and pingpong and wb_moe16_shbf16_rinv_v163 != null;
            v17_hc_discard_l2 = v17_hc_discard_l2_req and pingpong and down_from_mx8_32_1c_disc != null;
            const can_1read = pingpong and down_from_mx8_32_1c != null and
                wb_mode0_rinv_mx8 != null and wb_slices_rinv_mx8 != null and wb_slices_bf16_rinv_mx8 != null and
                wb_moe16_rinv_mx8 != null and wb_moe16_shbf16_rinv_mx8 != null and
                wb_moe_sum_rinv_mx8 != null and wb_moe_sum_shbf16_rinv_mx8 != null;
            v17_hc_1read = if (can_1read) v17_hc_1read_req else .off;
            bf16_br = bf16_br_req and wb_slices_bf16 != null and wb_moe16_shbf16 != null and wb_moe_shbf16 != null and sh16_scatter != null and
                (wb_moe_sum == null or wb_moe_sum_shbf16 != null) and
                (!strip_fuse or (wb_down64_slices_bf16 != null and wb_down64_moe16_shbf16 != null));
            v17_pf_i8_h = v17_pf_i8_h_req and pingpong and bf16_br and down_from_mx8_32_1c != null and
                down_i8_32_1c_rinv != null and down_i8_64_1c_rinv != null and
                wb_mode0_i8_rinv != null and wb_slices_bf16_i8_rinv != null and
                wb_moe16_shbf16_i8_rinv != null and wb_moe_sum_shbf16_i8_rinv != null and
                wb_moe_sum_bf16_shbf16_i8_rinv != null and
                h_bf16_to_i8 != null and h_i8_to_bf16 != null and
                wb_mode0_i8_rinv_mx8 != null and wb_slices_bf16_i8_rinv_mx8 != null and
                wb_moe16_shbf16_i8_rinv_mx8 != null and
                wb_moe_sum_shbf16_i8_rinv_mx8 != null and wb_moe_sum_bf16_shbf16_i8_rinv_mx8 != null and
                upmix_256_i8 != null and upmix_256_rht4_i8 != null and upmix_256_dual_rht4_i8 != null and
                upmix_256_mx8_i8 != null and upmix_256_dual_mx8_i8 != null;
            v17_hc_strip = if (v17_hc_1read != .off or v17_pf_i8_h) v17_hc_strip_req else 0;
            v18_hc_bm64_moe = v18_hc_bm64_moe_req and pingpong and down_mx8_64_1c_rinv != null;
            v18_hc_down_ee = v18_hc_down_ee_req and pingpong and down_mx8_64_1c_ee_v18 != null;
            v18_hc_upmix_opt = v18_hc_upmix_opt_req and pingpong and upmix_256_v18[0] != null;
            v19_hc_fused_wbdn = v19_hc_fused_wbdn_req and pingpong and
                fused_wb_down_64_mode0_v19 != null and
                fused_wb_down_64_slices_bf16_v19 != null and
                fused_wb_down_64_moe_sum_bf16_v19 != null;
            v19_hc_bar_ticks = v19_hc_bar_ticks_req and pingpong and
                (down_mx8_64_1c_ee_bt_v19 != null or upmix_256_bt_v19[0] != null);
            v19_hc_fast_sigmoid = if (pingpong and v19_hc_fast_sigmoid_req == 1 and
                (upmix_256_fs1_nobt_v19[0] != null or upmix_256_fs1_v19[0] != null)) 1 else 0;
            const l2_pin_env_val = if (std.c.getenv(l2_pin_env)) |v| std.mem.span(v) else null;
            l2_pin = optIn(l2_pin_env_val);
            const gpa = std.heap.c_allocator;
            const st = try gpa.create(State);
            errdefer gpa.destroy(st);
            var hc_priority: c_int = 0;
            var hc_stream: cuda.Stream = blk: {
                var least: c_int = 0;
                var greatest: c_int = 0;
                if (d.api.cuCtxGetStreamPriorityRange(&least, &greatest) == 0 and greatest < 0) {
                    if (cuda.Stream.initPriority(d, .highest)) |ps| {
                        hc_priority = greatest;
                        break :blk ps;
                    } else |_| {}
                }
                break :blk try cuda.Stream.init(d, true);
            };
            errdefer hc_stream.deinit();
            var ev_start = try cuda.Event.init(d, false);
            errdefer ev_start.deinit();
            var ev_end = try cuda.Event.init(d, false);
            errdefer ev_end.deinit();
            var ev_wb0 = try cuda.Event.init(d, false);
            errdefer ev_wb0.deinit();
            var ev_wb1 = try cuda.Event.init(d, false);
            errdefer ev_wb1.deinit();
            var ev_hc0 = try cuda.Event.init(d, false);
            errdefer ev_hc0.deinit();
            var ev_hc1 = try cuda.Event.init(d, false);
            errdefer ev_hc1.deinit();
            var ev_wb2: ?cuda.Event = null;
            errdefer if (ev_wb2) |*e| e.deinit();
            var ev_down: ?[v161_ring_slots]cuda.Event = null;
            errdefer if (ev_down) |*arr| for (arr) |*e| e.deinit();
            if (v161_l2fit) {
                ev_wb2 = try cuda.Event.init(d, false);
                var d0 = try cuda.Event.init(d, false);
                errdefer d0.deinit();
                var d1 = try cuda.Event.init(d, false);
                errdefer d1.deinit();
                const d2 = try cuda.Event.init(d, false);
                ev_down = .{ d0, d1, d2 };
            }
            var max_win: usize = 0;
            const set_attr = lib.lookup(StreamSetAttr, "cuStreamSetAttribute");
            if (l2_pin and set_attr != null) {
                if (lib.lookup(DeviceGetAttrRaw, "cuDeviceGetAttribute")) |get_attr| {
                    var dev: cuda.abi.Device = 0;
                    if (d.api.cuCtxGetDevice(&dev) == 0 or d.api.cuDeviceGet(&dev, 0) == 0) {
                        var max_persist: c_int = 0;
                        var max_w: c_int = 0;
                        if (get_attr(&max_persist, cu_dev_attr_max_persisting_l2_cache_size, dev) == 0 and
                            get_attr(&max_w, cu_dev_attr_max_access_policy_window_size, dev) == 0 and
                            max_persist > 0 and max_w > 0)
                        {
                            const want_persist: usize = @min(@as(usize, @intCast(max_persist)), 20 << 20);
                            if (lib.lookup(CtxSetLimit, "cuCtxSetLimit")) |set_lim| {
                                if (set_lim(cu_limit_persisting_l2_cache_size, want_persist) == 0) {
                                    max_win = @min(@as(usize, @intCast(max_w)), want_persist);
                                }
                            }
                        }
                    }
                }
            }
            st.* = .{
                .gpa = gpa,
                .d = d,
                .stream_set_attr = if (max_win > 0) set_attr else null,
                .max_window_bytes = max_win,
                .hc_stream = hc_stream,
                .hc_priority = hc_priority,
                .ev_start = ev_start,
                .ev_end = ev_end,
                .ev_wb = .{ ev_wb0, ev_wb1 },
                .ev_hc = .{ ev_hc0, ev_hc1 },
                .ev_wb2 = ev_wb2,
                .ev_down = ev_down,
            };
            state = st;
            if (v18_hc_bm64_moe or v18_hc_down_ee or v18_hc_upmix_opt) {
                std.log.info("thor hc v18: bm64_moe={}, down_ee={}, upmix_opt={}, moe_fold={}", .{
                    v18_hc_bm64_moe,
                    v18_hc_down_ee,
                    v18_hc_upmix_opt,
                    wb_moe_fold_f16_rinv_v18 != null,
                });
            }
            if (v19_hc_fused_wbdn or v19_hc_fast_sigmoid > 0 or v19_hc_bar_ticks) {
                std.log.info("thor hc v19: fused_wbdn={} (strip={d}), fast_sig={d}, bar_ticks={}, moe_fold_cols={}", .{
                    v19_hc_fused_wbdn,
                    v19_hc_strip_req,
                    v19_hc_fast_sigmoid,
                    v19_hc_bar_ticks,
                    wb_moe_fold_cols_f16_v19 != null,
                });
            }
            std.log.info("thor hc (d8): m1={} ({d} rows, attn_strip={d}, 2strm={}, prio={d}, graph2={}, l2fit={}, up256={}, down={s}, s4={}, v162_32_1c={}, v163_bm64={s}, v163_wb48={}, v17_disc={}, v17_1read={s}, v17_i8_h={}), v13_f3={} (up_emit={s}), v15_wb_mx8={}, strip_fuse={} ({d} rows), bf16_br={}, cache={}, l2_pin_win={d} MiB", .{
                pingpong,
                pingpong_rows,
                v163_attn_strip,
                two_stream_req,
                hc_priority,
                graph2_req,
                v161_l2fit,
                upmix_256 != null,
                @tagName(down_variant),
                down_mx8_64_s4_rinv != null,
                v162_hc_down_fast,
                @tagName(v163_down_bm64),
                v163_wb_reg48,
                v17_hc_discard_l2,
                @tagName(v17_hc_1read),
                v17_pf_i8_h,
                v13_f3_req,
                if (v13_upmix_emit) |e| @tagName(e) else if (v13_f3_req) "auto" else "bf16",
                v15_wb_mx8,
                strip_fuse,
                strip_fuse_rows,
                bf16_br,
                cache_on,
                max_win >> 20,
            });
        }
        return .{
            .enc = enc,
            .mod = mod,
            .tile = try mod.function(if (is_d8) "tf_thor_hc_tile_d8_bf16" else "tf_thor_hc_tile"),
            .tile_mx8 = if (is_d8) try mod.function("tf_thor_hc_tile_d8_mx8") else null,
            .tile_rht4 = if (is_d8) mod.function("tf_thor_hc_tile_d8_rht4") catch null else null,
            .tile_mx8_fp8 = tile_mx8_fp8,
            .tile_rht4_fp8 = tile_rht4_fp8,
            .down = down,
            .down_s2 = down_s2,
            .down_mx8 = down_mx8,
            .down_mx8_rinv = down_mx8_rinv,
            .down_mx8_1c = down_mx8_1c,
            .down_mx8_64 = down_mx8_64,
            .down_mx8_64_rinv = down_mx8_64_rinv,
            .down_mx8_64_s2_rinv = down_mx8_64_s2_rinv,
            .down_mx8_64_s4_rinv = down_mx8_64_s4_rinv,
            .down_mx8_32_s2_rinv = down_mx8_32_s2_rinv,
            .down_mx8_32_1c_rinv = down_mx8_32_1c_rinv,
            .down_mx8_64_1c_rinv = down_mx8_64_1c_rinv,
            .down_from_mx8_s4 = down_from_mx8_s4,
            .wb_down64_mode0 = wb_down64_mode0,
            .wb_down64_slices = wb_down64_slices,
            .wb_down64_slices_bf16 = wb_down64_slices_bf16,
            .wb_down64_moe16 = wb_down64_moe16,
            .wb_down64_moe16_shbf16 = wb_down64_moe16_shbf16,
            .upmix = upmix,
            .upmix_256 = upmix_256,
            .upmix_256_rht4 = upmix_256_rht4,
            .upmix_256_dual_rht4 = upmix_256_dual_rht4,
            .upmix_256_mx8 = upmix_256_mx8,
            .upmix_256_dual_mx8 = upmix_256_dual_mx8,
            .wb_mode0 = wb_mode0,
            .wb_slices = try mod.function(if (is_d8) "tf_thor_hc_wb_slices_d8" else "tf_thor_hc_wb_slices"),
            .wb_slices_bf16 = wb_slices_bf16,
            .wb_moe = try mod.function(if (is_d8) "tf_thor_hc_wb_moe_d8" else "tf_thor_hc_wb_moe"),
            .wb_moe_shbf16 = wb_moe_shbf16,
            .wb_moe16 = try mod.function(if (is_d8) "tf_thor_hc_wb_moe16_d8" else "tf_thor_hc_wb_moe16"),
            .wb_moe16_shbf16 = wb_moe16_shbf16,
            .wb_moe_sum = wb_moe_sum,
            .wb_moe_sum_shbf16 = wb_moe_sum_shbf16,
            .wb_moe_sum_bf16 = wb_moe_sum_bf16,
            .wb_moe_sum_bf16_shbf16 = wb_moe_sum_bf16_shbf16,
            .wb_mode0_rinv = wb_mode0_rinv,
            .wb_slices_rinv = wb_slices_rinv,
            .wb_slices_bf16_rinv = wb_slices_bf16_rinv,
            .wb_moe16_rinv = wb_moe16_rinv,
            .wb_moe16_shbf16_rinv = wb_moe16_shbf16_rinv,
            .wb_moe16_shbf16_rinv_v163 = wb_moe16_shbf16_rinv_v163,
            .wb_moe_sum_rinv = wb_moe_sum_rinv,
            .wb_moe_sum_shbf16_rinv = wb_moe_sum_shbf16_rinv,
            .wb_moe_sum_bf16_rinv = wb_moe_sum_bf16_rinv,
            .wb_moe_sum_bf16_shbf16_rinv = wb_moe_sum_bf16_shbf16_rinv,
            .wb_mode0_rinv_mx8 = wb_mode0_rinv_mx8,
            .wb_slices_rinv_mx8 = wb_slices_rinv_mx8,
            .wb_slices_bf16_rinv_mx8 = wb_slices_bf16_rinv_mx8,
            .wb_moe16_rinv_mx8 = wb_moe16_rinv_mx8,
            .wb_moe16_shbf16_rinv_mx8 = wb_moe16_shbf16_rinv_mx8,
            .wb_moe_sum_rinv_mx8 = wb_moe_sum_rinv_mx8,
            .wb_moe_sum_shbf16_rinv_mx8 = wb_moe_sum_shbf16_rinv_mx8,
            .down_from_mx8_32_1c = down_from_mx8_32_1c,
            .down_from_mx8_32_1c_disc = down_from_mx8_32_1c_disc,
            .down_from_mx8_64_1c = down_from_mx8_64_1c,
            .down_from_mx8_64_1c_disc = down_from_mx8_64_1c_disc,
            .wb_slices_bf16_rinv_disc = wb_slices_bf16_rinv_disc,
            .wb_slices_bf16_rinv_mx8_disc = wb_slices_bf16_rinv_mx8_disc,
            .wb_moe16_shbf16_rinv_v163_disc = wb_moe16_shbf16_rinv_v163_disc,
            .wb_moe16_shbf16_rinv_v163_mx8 = wb_moe16_shbf16_rinv_v163_mx8,
            .wb_moe16_shbf16_rinv_v163_mx8_disc = wb_moe16_shbf16_rinv_v163_mx8_disc,
            .wb_moe_sum_rinv_disc = wb_moe_sum_rinv_disc,
            .wb_moe_sum_shbf16_rinv_disc = wb_moe_sum_shbf16_rinv_disc,
            .wb_moe_sum_rinv_mx8_disc = wb_moe_sum_rinv_mx8_disc,
            .wb_moe_sum_shbf16_rinv_mx8_disc = wb_moe_sum_shbf16_rinv_mx8_disc,
            .wb_moe_sum_bf16_rinv_disc = wb_moe_sum_bf16_rinv_disc,
            .wb_moe_sum_bf16_shbf16_rinv_disc = wb_moe_sum_bf16_shbf16_rinv_disc,
            .wb_moe_sum_bf16_rinv_mx8 = wb_moe_sum_bf16_rinv_mx8,
            .wb_moe_sum_bf16_shbf16_rinv_mx8 = wb_moe_sum_bf16_shbf16_rinv_mx8,
            .wb_moe_sum_bf16_rinv_mx8_disc = wb_moe_sum_bf16_rinv_mx8_disc,
            .wb_moe_sum_bf16_shbf16_rinv_mx8_disc = wb_moe_sum_bf16_shbf16_rinv_mx8_disc,
            .h_bf16_to_i8 = h_bf16_to_i8,
            .h_i8_to_bf16 = h_i8_to_bf16,
            .down_i8_32_1c_rinv = down_i8_32_1c_rinv,
            .down_i8_64_1c_rinv = down_i8_64_1c_rinv,
            .wb_mode0_i8_rinv = wb_mode0_i8_rinv,
            .wb_slices_bf16_i8_rinv = wb_slices_bf16_i8_rinv,
            .wb_moe16_shbf16_i8_rinv = wb_moe16_shbf16_i8_rinv,
            .wb_moe_sum_shbf16_i8_rinv = wb_moe_sum_shbf16_i8_rinv,
            .wb_moe_sum_bf16_shbf16_i8_rinv = wb_moe_sum_bf16_shbf16_i8_rinv,
            .wb_mode0_i8_rinv_mx8 = wb_mode0_i8_rinv_mx8,
            .wb_slices_bf16_i8_rinv_mx8 = wb_slices_bf16_i8_rinv_mx8,
            .wb_slices_bf16_i8_rinv_mx8_disc = wb_slices_bf16_i8_rinv_mx8_disc,
            .wb_moe16_shbf16_i8_rinv_mx8 = wb_moe16_shbf16_i8_rinv_mx8,
            .wb_moe16_shbf16_i8_rinv_mx8_disc = wb_moe16_shbf16_i8_rinv_mx8_disc,
            .wb_moe_sum_shbf16_i8_rinv_mx8 = wb_moe_sum_shbf16_i8_rinv_mx8,
            .wb_moe_sum_bf16_shbf16_i8_rinv_mx8 = wb_moe_sum_bf16_shbf16_i8_rinv_mx8,
            .wb_moe_sum_shbf16_i8_rinv_mx8_disc = wb_moe_sum_shbf16_i8_rinv_mx8_disc,
            .wb_moe_sum_bf16_shbf16_i8_rinv_mx8_disc = wb_moe_sum_bf16_shbf16_i8_rinv_mx8_disc,
            .upmix_256_i8 = upmix_256_i8,
            .upmix_256_rht4_i8 = upmix_256_rht4_i8,
            .upmix_256_dual_rht4_i8 = upmix_256_dual_rht4_i8,
            .upmix_256_mx8_i8 = upmix_256_mx8_i8,
            .upmix_256_dual_mx8_i8 = upmix_256_dual_mx8_i8,
            .wb_moe_fold_f16_rinv_v18 = wb_moe_fold_f16_rinv_v18,
            .wb_moe_fold_f32_rinv_v18 = wb_moe_fold_f32_rinv_v18,
            .wb_moe_fold_i32_rinv_v18 = wb_moe_fold_i32_rinv_v18,
            .wb_moe_fold_i64_rinv_v18 = wb_moe_fold_i64_rinv_v18,
            .down_mx8_64_1c_ee_v18 = down_mx8_64_1c_ee_v18,
            .upmix_256_v18 = upmix_256_v18,
            .fused_wb_down_64_mode0_v19 = fused_wb_down_64_mode0_v19,
            .fused_wb_down_64_slices_bf16_v19 = fused_wb_down_64_slices_bf16_v19,
            .fused_wb_down_64_moe_sum_bf16_v19 = fused_wb_down_64_moe_sum_bf16_v19,
            .down_mx8_64_1c_ee_bt_v19 = down_mx8_64_1c_ee_bt_v19,
            .upmix_256_bt_v19 = upmix_256_bt_v19,
            .upmix_256_fs1_nobt_v19 = upmix_256_fs1_nobt_v19,
            .upmix_256_fs1_v19 = upmix_256_fs1_v19,
            .wb_moe_fold_cols_f16_v19 = wb_moe_fold_cols_f16_v19,
            .wb_moe_fold_cols_f32_v19 = wb_moe_fold_cols_f32_v19,
            .wb_moe_fold_cols_i32_v19 = wb_moe_fold_cols_i32_v19,
            .wb_moe_fold_cols_i64_v19 = wb_moe_fold_cols_i64_v19,
            .widen = try mod.function(if (is_d8) "tf_thor_hc_y16_widen_d8" else "tf_thor_hc_y16_widen"),
            .sh16_scatter = sh16_scatter,
            .state = state,
            .cache_on = cache_on,
            .strip_rows = strip_rows,
            .strip_fuse = strip_fuse,
            .strip_fuse_rows = strip_fuse_rows,
            .pingpong = pingpong,
            .two_stream = two_stream_req,
            .graph2 = graph2_req,
            .pingpong_rows = pingpong_rows,
            .bf16_br = bf16_br,
            .fp8_down = fp8_down,
            .l2_pin = l2_pin,
            .v13_f3 = v13_f3_req,
            .v13_upmix_emit = v13_upmix_emit,
            .down_variant = down_variant,
            .v15_wb_mx8 = v15_wb_mx8,
            .v161_l2fit = v161_l2fit,
            .v162_hc_down_fast = v162_hc_down_fast,
            .v163_down_bm64 = v163_down_bm64,
            .v163_attn_strip = v163_attn_strip,
            .v163_wb_reg48 = v163_wb_reg48,
            .v17_hc_discard_l2 = v17_hc_discard_l2,
            .v17_hc_1read = v17_hc_1read,
            .v17_hc_strip = v17_hc_strip,
            .v17_pf_i8_h = v17_pf_i8_h,
            .v18_hc_bm64_moe = v18_hc_bm64_moe,
            .v18_hc_down_ee = v18_hc_down_ee,
            .v18_hc_upmix_opt = v18_hc_upmix_opt,
            .v19_hc_fused_wbdn = v19_hc_fused_wbdn,
            .v19_hc_strip = v19_hc_strip_req,
            .v19_hc_fast_sigmoid = v19_hc_fast_sigmoid,
            .v19_hc_bar_ticks = v19_hc_bar_ticks,
            .v191_max_graphs = v191_max_graphs,
            .lean = wanted(if (std.c.getenv(lean_env)) |v| std.mem.span(v) else null),
            .slots = try slotsFrom(if (std.c.getenv(slots_env)) |v| std.mem.span(v) else null),
        };
    }

    pub fn unload(t: *ThorHc) void {
        if (t.state) |st| {
            st.deinit();
            t.state = null;
        }
        t.mod.unload();
    }

    /// Whether a call of `rows` rows takes this path: enough rows, and the scratch (`room` bytes) holds the tiles.
    pub fn takes(rows: usize, room: usize) bool {
        return rows >= min_rows and scratchBytes(rows) <= room;
    }

    pub fn setPartBf16(t: ThorHc, v: bool) void {
        if (t.state) |st| st.part_bf16 = v;
    }

    pub fn takePartBf16(t: ThorHc) bool {
        const st = t.state orelse return false;
        const v = st.part_bf16;
        st.part_bf16 = false;
        return v;
    }

    pub fn peekPartBf16(t: ThorHc) bool {
        return if (t.state) |st| st.part_bf16 else false;
    }

    pub fn peekSharedBf16(t: ThorHc) bool {
        return if (t.state) |st| st.sh_bf16 else false;
    }

    /// V17-B4 Tier-2 opt-in Block-32 INT8 H capability & state helpers.
    pub fn canV17I8H(t: ThorHc) bool {
        return t.v17_pf_i8_h and t.state != null;
    }

    pub fn setI8HRows(t: ThorHc, rows: usize) void {
        if (t.state) |st| st.i8_h_rows = rows;
    }

    pub fn i8HRows(t: ThorHc) usize {
        return if (t.state) |st| st.i8_h_rows else 0;
    }

    pub fn compressHToI8(t: ThorHc, stream: cuda.Stream, h_bf16: u64, dst_packed: u64, rows: usize) !void {
        if (rows == 0) return;
        const h_isc = dst_packed + i8ScaleOffsetBytes(rows);
        var a: cuda.Args = .{};
        for ([_]u64{ h_bf16, dst_packed, h_isc }) |v| a.add(v);
        a.add(@as(c_int, @intCast(rows)));
        try cuda.launch.launch(t.h_bf16_to_i8.?, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, stream, &a);
    }

    pub fn decompressHFromI8(t: ThorHc, stream: cuda.Stream, h_packed: u64, dst_bf16: u64, rows: usize) !void {
        if (rows == 0) return;
        const h_isc = h_packed + i8ScaleOffsetBytes(rows);
        var a: cuda.Args = .{};
        for ([_]u64{ h_packed, h_isc, dst_bf16 }) |v| a.add(v);
        a.add(@as(c_int, @intCast(rows)));
        try cuda.launch.launch(t.h_i8_to_bf16.?, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, stream, &a);
    }

    fn wbSupportsI8(t: ThorHc, wb: WbMode) bool {
        return switch (wb) {
            .mode0 => true,
            .slices => |sl| sl.br_bf16 and (sl.world == 1 or (sl.zero and t.lean)),
            .moe16 => |mo| mo.sh_bf16 and mo.sh != 0,
            .moe_sum => |ms| ms.sh_bf16 and ms.sh != 0,
        };
    }

    pub fn setSharedBf16(t: ThorHc, v: bool) void {
        if (t.state) |st| st.sh_bf16 = v;
    }

    pub fn isSharedBf16(t: ThorHc) bool {
        const st = t.state orelse return false;
        return st.sh_bf16;
    }

    pub fn takeSharedBf16(t: ThorHc) bool {
        const st = t.state orelse return false;
        const v = st.sh_bf16;
        st.sh_bf16 = false;
        return v;
    }

    pub fn canStripFuse(t: ThorHc, down: cuda.qmmf.Weight) bool {
        return is_d8 and t.strip_fuse and t.fp8_down and
            ((down.mode == .mxfp8 and t.tile_mx8_fp8 != null) or (down.mode == .rht4 and t.tile_rht4_fp8 != null));
    }

    pub fn canPingPong(t: ThorHc, down: cuda.qmmf.Weight) bool {
        return is_d8 and t.pingpong and t.fp8_down and t.state != null and
            ((down.mode == .mxfp8 and t.tile_mx8_fp8 != null) or (down.mode == .rht4 and t.tile_rht4_fp8 != null));
    }

    /// Launch an HC kernel with `CU_LAUNCH_ATTRIBUTE_PRIORITY` when `priority < 0` so high-priority
    /// `hc_down`/`hc_upmix` preempts `hc_wb` tail CTAs in BOTH `GRAPH2` capture/replay and eager 2-stream mode.
    fn launchHcKernel(f: cuda.Function, cfg: cuda.launch.Config, stream: cuda.Stream, args: *cuda.Args, priority: c_int) !void {
        if (priority >= 0) return cuda.launch.launch(f, cfg, stream, args);
        try cfg.validate();
        var attrs: [1]cuda.abi.LaunchAttribute = .{.{
            .id = .priority,
            .value = .{ .pad = @splat(0) },
        }};
        attrs[0].value.int = priority;
        const lc: cuda.abi.LaunchConfig = .{
            .grid_x = cfg.grid.x,
            .grid_y = cfg.grid.y,
            .grid_z = cfg.grid.z,
            .block_x = cfg.block.x,
            .block_y = cfg.block.y,
            .block_z = cfg.block.z,
            .shared_bytes = cfg.shared,
            .stream = stream.handle,
            .attrs = &attrs,
            .num_attrs = 1,
        };
        try f.d.check(f.d.api.cuLaunchKernelEx(&lc, f.handle, args.pointers(), null), "cuLaunchKernelEx(hc_prio)");
    }

    fn instantiateGraph(g: cuda.graph.Graph, use_node_priority: bool) !cuda.graph.Exec {
        if (use_node_priority) {
            var e: cuda.abi.GraphExec = null;
            if (g.d.api.cuGraphInstantiateWithFlags(&e, g.handle, graph_instantiate_use_node_priority) == cuda.abi.success) {
                return .{ .d = g.d, .handle = e };
            }
        }
        return g.instantiate();
    }

    /// glue's hc_writeback MODE 4 for `rows` rows: the out projection's `world` fp32 (or 1-rank bf16) slices into h;
    /// zero: the last slice is the part's zero slice (cuda_zero_slice.zig), added as +0.0 without reading it.
    pub fn writebackSlices(t: ThorHc, stream: cuda.Stream, h: u64, pss: u64, branch: u64, inj: u64, rs: usize, rows: usize, world: usize, zero: bool, br_bf16: bool) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ h, h, pss, branch, inj }) |v| a.add(v);
        a.add(@as(i64, @intCast(rs)));
        a.add(@as(c_int, @intCast(world)));
        a.add(@as(c_int, @intFromBool(zero and world > 1 and t.lean)));
        const gy: u32 = if (is_d8) 1 else wt.dims / 256;
        const f = if (is_d8 and br_bf16) t.wb_slices_bf16.? else t.wb_slices;
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(rows), .y = gy }, .block = .{ .x = 256 } }, stream, &a);
    }

    /// glue's hc_writeback MODE 2 for `rows` rows: the slots' fp32 rows y and weights wts into h; shared (0: none): the
    /// shared expert's fp32 (or bf16 when sh_bf16) rows [rows][dims], read for the last slot instead of y's. y16: the
    /// routed slots are bf16 in the upper half of each slot's fp32 row (V_Y16), summed by tf_thor_hc_wb_moe16.
    pub fn writebackMoe(t: ThorHc, stream: cuda.Stream, h: u64, pss: u64, inj: u64, y: u64, wts: u64, shared: u64, rows: usize, y16: bool, sh_bf16: bool) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ h, h, pss, inj, y, wts }) |v| a.add(v);
        a.add(@as(c_int, @intCast(wt.slots - 1)));
        a.add(@as(c_int, @intCast(wt.slots)));
        a.add(shared);
        const gy: u32 = if (is_d8) 1 else wt.dims / 256;
        const f = if (is_d8 and sh_bf16 and shared != 0)
            (if (y16) t.wb_moe16_shbf16.? else t.wb_moe_shbf16.?)
        else if (y16)
            t.wb_moe16
        else
            t.wb_moe;
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(rows), .y = gy }, .block = .{ .x = 256 } }, stream, &a);
    }

    /// Mode 0 writeback (streams' partial squared sums alone, zero H write, L2::evict_last read) for `rows` rows.
    pub fn writebackMode0(t: ThorHc, stream: cuda.Stream, h: u64, pss: u64, rows: usize) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        a.add(h);
        a.add(pss);
        try cuda.launch.launch(t.wb_mode0.?, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, stream, &a);
    }

    /// True when all four V15.1 BF16 MoE-sum writeback kernels (PSS + direct-RINV, with/without BF16 shared) are loaded.
    pub fn hasWbMoeSumBf16(t: ThorHc) bool {
        return t.wb_moe_sum_bf16 != null and t.wb_moe_sum_bf16_shbf16 != null and
            t.wb_moe_sum_bf16_rinv != null and t.wb_moe_sum_bf16_shbf16_rinv != null;
    }

    /// Fused MoE-sum writeback for `rows` rows (pairs with down_w4a4_sum_dyn eliminating 86 GB y16 bounce):
    /// streams pre-summed routed moe_f32 [rows, dims] + optional shared [rows, dims] (bf16 when sh_bf16, else fp32),
    /// applies exact single Mode-2 BF16 rounding, updates H with L2::evict_last, and writes PSS.
    pub fn writebackMoeSum(t: ThorHc, stream: cuda.Stream, h: u64, pss: u64, inj: u64, moe_f32: u64, wts: u64, shared: u64, rows: usize, sh_bf16: bool) !void {
        return t.writebackMoeSumMode(stream, h, pss, inj, moe_f32, wts, shared, rows, sh_bf16, false);
    }

    /// As `writebackMoeSum`, selecting V15.1 BF16 (`moe_bf16=true`, 16B/thread) or FP32 (`moe_bf16=false`, 32B/thread).
    pub fn writebackMoeSumMode(t: ThorHc, stream: cuda.Stream, h: u64, pss: u64, inj: u64, moe_in: u64, wts: u64, shared: u64, rows: usize, sh_bf16: bool, moe_bf16: bool) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        for ([_]u64{ h, h, pss, inj, moe_in, wts }) |v| a.add(v);
        a.add(@as(c_int, @intCast(wt.slots)));
        a.add(shared);
        const f = if (moe_bf16)
            (if (sh_bf16 and shared != 0) t.wb_moe_sum_bf16_shbf16.? else t.wb_moe_sum_bf16.?)
        else
            (if (sh_bf16 and shared != 0) t.wb_moe_sum_shbf16.? else t.wb_moe_sum.?);
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, stream, &a);
    }

    /// Widen BF16 shared_out [rows, dims] into FP32 y's last slot [rows, slots, dims] when a non-thor reader needs it.
    pub fn scatterSh16(t: ThorHc, stream: cuda.Stream, sh: u64, y: u64, rows: usize) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        a.add(sh);
        a.add(y);
        a.add(@as(c_int, @intCast(wt.slots)));
        try cuda.launch.launch(t.sh16_scatter.?, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, stream, &a);
    }

    /// The routed slots of `rows` rows of y widened in place from V_Y16's bf16 to fp32 (exact), for a reader of fp32
    /// slots; the shared slot is left as it is.
    pub fn widenY16(t: ThorHc, stream: cuda.Stream, y: u64, rows: usize) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        a.add(y);
        a.add(@as(c_int, @intCast(wt.slots)));
        try cuda.launch.launch(t.widen, .{ .grid = .{ .x = @intCast(rows), .y = wt.slots - 1 }, .block = .{ .x = 256 } }, stream, &a);
    }

    fn tileBf16Into(t: ThorHc, stream: cuda.Stream, w: cuda.qmmf.Weight, out: u64, is_up: bool, n_rows: usize) !void {
        const chunks: usize = (if (is_up) up_tile_bytes else down_tile_bytes) / 16;
        const up_i: c_int = @intFromBool(is_up);
        const nr_i: c_int = @intCast(n_rows);
        var a: cuda.Args = .{};
        if (is_d8 and w.mode == .rht4) {
            a.add(w.codes);
            a.add(w.scales);
            a.add(w.row_scales);
            a.add(out);
            a.add(up_i);
            a.add(nr_i);
            try cuda.launch.launch(t.tile_rht4.?, .{ .grid = .{ .x = @intCast(((chunks / 2) + 255) / 256) }, .block = .{ .x = 256 } }, stream, &a);
        } else if (is_d8 and w.mode == .mxfp8) {
            a.add(w.codes);
            a.add(w.scales);
            a.add(out);
            a.add(up_i);
            a.add(nr_i);
            try cuda.launch.launch(t.tile_mx8.?, .{ .grid = .{ .x = @intCast((chunks + 255) / 256) }, .block = .{ .x = 256 } }, stream, &a);
        } else {
            a.add(w.codes);
            a.add(out);
            a.add(up_i);
            if (is_d8) a.add(nr_i);
            try cuda.launch.launch(t.tile, .{ .grid = .{ .x = @intCast((chunks + 255) / 256) }, .block = .{ .x = 256 } }, stream, &a);
        }
    }

    fn tileDownMx8Into(t: ThorHc, stream: cuda.Stream, w: cuda.qmmf.Weight, out: u64, n_rows: usize) !void {
        var a: cuda.Args = .{};
        if (w.mode == .rht4) {
            const threads_total: usize = (wt.wide / 64) * tn * 4;
            a.add(w.codes);
            a.add(w.scales);
            a.add(w.row_scales);
            a.add(out);
            a.add(@as(c_int, @intCast(n_rows)));
            try cuda.launch.launch(t.tile_rht4_fp8.?, .{ .grid = .{ .x = @intCast((threads_total + 255) / 256) }, .block = .{ .x = 256 } }, stream, &a);
        } else {
            const threads_total: usize = (wt.wide / 64) * tn * 2 * 4;
            a.add(w.codes);
            a.add(w.scales);
            a.add(out);
            a.add(@as(c_int, @intCast(n_rows)));
            try cuda.launch.launch(t.tile_mx8_fp8.?, .{ .grid = .{ .x = @intCast((threads_total + 255) / 256) }, .block = .{ .x = 256 } }, stream, &a);
        }
    }

    fn resolveWeight(t: ThorHc, stream: cuda.Stream, w: cuda.qmmf.Weight, is_up: bool, n_rows: usize, fp8: bool, fallback_out: u64) !u64 {
        if (t.cache_on) if (t.state) |st| {
            const key: CacheKey = .{ .codes = w.codes, .is_up = is_up, .n_rows = @intCast(n_rows), .fp8 = fp8 };
            if (st.cache.get(key)) |buf| return buf.ptr;
            const bytes: usize = if (is_up) up_tile_bytes else if (fp8) down_mx8_tile_bytes else down_tile_bytes;
            if (cuda.DeviceBuffer.alloc(st.d, bytes)) |buf| {
                var owned = buf;
                errdefer owned.free();
                if (fp8) {
                    try t.tileDownMx8Into(stream, w, owned.ptr, n_rows);
                } else {
                    try t.tileBf16Into(stream, w, owned.ptr, is_up, n_rows);
                }
                try st.cache.put(st.gpa, key, owned);
                return owned.ptr;
            } else |_| {}
        };
        if (fp8) {
            try t.tileDownMx8Into(stream, w, fallback_out, n_rows);
        } else {
            try t.tileBf16Into(stream, w, fallback_out, is_up, n_rows);
        }
        return fallback_out;
    }

    pub fn setL2Window(t: ThorHc, stream: cuda.Stream, base_ptr: u64, bytes: usize) void {
        const st = t.state orelse return;
        const set_attr = st.stream_set_attr orelse return;
        if (st.max_window_bytes == 0) return;
        var val: StreamAttrValue = .{ .pad = @splat(0) };
        if (bytes > 0) {
            val.window = .{
                .base_ptr = @ptrFromInt(base_ptr),
                .num_bytes = @min(bytes, st.max_window_bytes),
                .hit_ratio = 1.0,
                .hit_prop = cu_access_property_persisting,
                .miss_prop = cu_access_property_normal,
            };
        } else {
            val.window = .{
                .base_ptr = null,
                .num_bytes = 0,
                .hit_ratio = 0.0,
                .hit_prop = cu_access_property_normal,
                .miss_prop = cu_access_property_normal,
            };
        }
        _ = set_attr(stream.handle, cu_stream_attr_access_policy_window, &val);
    }

    /// 2-kernel L2-pinned strip-fused (wb_down64 -> upmix_128) at 1,280 rows/strip (20 MiB H_strip < 32 MiB Thor L2).
    /// Eliminates all PSS traffic, absorbs wb_mode0/wb_slices/wb_moe16 into down64, and keeps H_strip L2-hot for upmix_128.
    pub fn runStripFused(t: ThorHc, stream: cuda.Stream, wb: WbMode, h: u64, scale: u64, down: cuda.qmmf.Weight, up: cuda.qmmf.Weight, n_down: usize, inj_out: u64, mixed: u64, xsm: u64, rows: usize, scratch: u64) !void {
        const wd_fallback = scratch;
        const wu_fallback = wd_fallback + down_tile_bytes;
        const wd = try t.resolveWeight(stream, down, false, n_down, true, wd_fallback);
        const wu = try t.resolveWeight(stream, up, true, wt.wide, false, wu_fallback);
        const weights_cached = (wd != wd_fallback and wu != wu_fallback);
        const act_base = if (weights_cached) scratch else (wu_fallback + up_tile_bytes);
        const strip = t.strip_fuse_rows;
        var r0: usize = 0;
        while (r0 < rows) {
            const m = @min(strip, rows - r0);
            const tiles64: usize = (m + 63) / 64;
            const tiles128: usize = (m + 127) / 128;
            const h_s = h + r0 * wt.wide * 2;
            const inj_out_s = if (n_down > wt.low) inj_out + r0 * wt.streams * 2 else inj_out;
            const mixed_s = mixed + r0 * wt.dims * 2;
            const xsm_s = xsm + r0 * (wt.dims / 32) * 4;
            const rinv_s = act_base + actBytes(m);
            if (t.l2_pin) t.setL2Window(stream, h_s, m * wt.wide * 2);
            const map64 = try streamsMap64(t.enc, h_s, m);
            const map128 = try streamsMap(t.enc, h_s, m);
            var b: cuda.Args = .{};
            switch (wb) {
                .mode0 => {
                    for ([_]u64{ h_s, scale, wd, act_base, inj_out_s, rinv_s }) |v| b.add(v);
                    b.add(@as(c_int, @intCast(m)));
                    b.add(wt.eps);
                    b.add(@as(c_int, @intCast(n_down)));
                    b.add(map64);
                    try cuda.launch.launch(t.wb_down64_mode0.?, .{ .grid = .{ .x = @intCast(tiles64) }, .block = .{ .x = wb_down64_threads }, .shared = wb_down64_smem }, stream, &b);
                },
                .slices => |sl| {
                    const br_s = sl.br + r0 * wt.dims * (if (sl.br_bf16) @as(usize, 2) else 4);
                    const inj_in_s = sl.inj_in + r0 * wt.streams * 2;
                    for ([_]u64{ h_s, scale, wd, act_base, inj_in_s, inj_out_s, rinv_s, br_s }) |v| b.add(v);
                    b.add(@as(i64, @intCast(sl.rs)));
                    b.add(@as(c_int, @intCast(sl.world)));
                    b.add(@as(c_int, @intFromBool(sl.zero and sl.world > 1 and t.lean)));
                    b.add(@as(c_int, @intCast(m)));
                    b.add(wt.eps);
                    b.add(@as(c_int, @intCast(n_down)));
                    b.add(map64);
                    const f = if (sl.br_bf16) t.wb_down64_slices_bf16.? else t.wb_down64_slices.?;
                    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(tiles64) }, .block = .{ .x = wb_down64_threads }, .shared = wb_down64_smem }, stream, &b);
                },
                .moe16 => |mo| {
                    const inj_in_s = mo.inj_in + r0 * wt.streams * 2;
                    const y_s = mo.y + r0 * wt.slots * wt.dims * 4;
                    const wts_s = mo.wts + r0 * wt.slots * 4;
                    const sh_s: u64 = if (mo.sh != 0) mo.sh + r0 * wt.dims * (if (mo.sh_bf16) @as(usize, 2) else 4) else 0;
                    for ([_]u64{ h_s, scale, wd, act_base, inj_in_s, inj_out_s, rinv_s, sh_s, y_s, wts_s }) |v| b.add(v);
                    b.add(@as(c_int, @intCast(m)));
                    b.add(wt.eps);
                    b.add(@as(c_int, @intCast(n_down)));
                    b.add(map64);
                    const f = if (mo.sh_bf16 and sh_s != 0) t.wb_down64_moe16_shbf16.? else t.wb_down64_moe16.?;
                    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(tiles64) }, .block = .{ .x = wb_down64_threads }, .shared = wb_down64_smem }, stream, &b);
                },
                .moe_sum => return error.UnsupportedWbMode,
            }
            var u: cuda.Args = .{};
            for ([_]u64{ act_base, wu, rinv_s, scale, mixed_s, xsm_s }) |v| u.add(v);
            u.add(@as(c_int, @intCast(m)));
            u.add(map128);
            try cuda.launch.launch(t.upmix, .{ .grid = .{ .x = @intCast(tiles128 * (wt.dims / db)) }, .block = .{ .x = up_threads }, .shared = up_smem }, stream, &u);
            r0 += m;
        }
        if (t.l2_pin) t.setL2Window(stream, 0, 0);
    }

    fn launchWbRinvI8(t: ThorHc, stream: cuda.Stream, wb: WbMode, h: u64, h_isc: u64, rinv: u64, scale: u64, h_mx8: u64, h_sf: u64, r0: usize, m: usize, use_mx8: bool) !void {
        const h_i8_s = h + r0 * wt.wide;
        const h_isc_s = h_isc + r0 * (wt.wide / 32) * 2;
        const grid_x: u32 = if (use_mx8) @intCast(((m + 127) / 128) * 128) else @intCast(m);
        var a: cuda.Args = .{};
        const f: cuda.Function = switch (wb) {
            .mode0 => blk: {
                for ([_]u64{ h_i8_s, h_isc_s, rinv }) |v| a.add(v);
                a.add(wt.eps);
                break :blk if (use_mx8) t.wb_mode0_i8_rinv_mx8.? else t.wb_mode0_i8_rinv.?;
            },
            .slices => |sl| blk: {
                const br_s = sl.br + r0 * wt.dims * 2;
                const inj_in_s = sl.inj_in + r0 * wt.streams * 2;
                for ([_]u64{ h_i8_s, h_isc_s, rinv, br_s, inj_in_s }) |v| a.add(v);
                a.add(@as(c_int, @intFromBool(sl.zero and sl.world > 1 and t.lean)));
                a.add(wt.eps);
                break :blk if (use_mx8) t.wb_slices_bf16_i8_rinv_mx8.? else t.wb_slices_bf16_i8_rinv.?;
            },
            .moe16 => |mo| blk: {
                const inj_in_s = mo.inj_in + r0 * wt.streams * 2;
                const y_s = mo.y + r0 * wt.slots * wt.dims * 4;
                const wts_s = mo.wts + r0 * wt.slots * 4;
                const sh_s = mo.sh + r0 * wt.dims * 2;
                for ([_]u64{ h_i8_s, h_isc_s, rinv, inj_in_s, y_s, wts_s }) |v| a.add(v);
                a.add(@as(c_int, @intCast(wt.slots)));
                a.add(sh_s);
                a.add(wt.eps);
                break :blk if (use_mx8) t.wb_moe16_shbf16_i8_rinv_mx8.? else t.wb_moe16_shbf16_i8_rinv.?;
            },
            .moe_sum => |ms| blk: {
                const inj_in_s = ms.inj_in + r0 * wt.streams * 2;
                const moe_elem_bytes: usize = if (ms.moe_bf16) 2 else 4;
                const moe_s = ms.moe_f32 + r0 * wt.dims * moe_elem_bytes;
                const wts_s = ms.wts + r0 * wt.slots * 4;
                const sh_s = ms.sh + r0 * wt.dims * 2;
                for ([_]u64{ h_i8_s, h_isc_s, rinv, inj_in_s, moe_s, wts_s }) |v| a.add(v);
                a.add(@as(c_int, @intCast(wt.slots)));
                a.add(sh_s);
                a.add(wt.eps);
                if (use_mx8) {
                    break :blk if (ms.moe_bf16)
                        t.wb_moe_sum_bf16_shbf16_i8_rinv_mx8.?
                    else
                        t.wb_moe_sum_shbf16_i8_rinv_mx8.?;
                }
                break :blk if (ms.moe_bf16)
                    t.wb_moe_sum_bf16_shbf16_i8_rinv.?
                else
                    t.wb_moe_sum_shbf16_i8_rinv.?;
            },
        };
        if (use_mx8) {
            a.add(scale);
            a.add(h_mx8);
            a.add(h_sf);
            a.add(@as(c_int, @intCast(m)));
        }
        try cuda.launch.launch(f, .{ .grid = .{ .x = grid_x }, .block = .{ .x = 256 } }, stream, &a);
    }

    fn launchWbRinv(t: ThorHc, stream: cuda.Stream, wb: WbMode, h: u64, h_isc: u64, rinv: u64, scale: u64, h_mx8: u64, h_sf: u64, r0: usize, m: usize, use_mx8: bool) !void {
        if (h_isc != 0) return t.launchWbRinvI8(stream, wb, h, h_isc, rinv, scale, h_mx8, h_sf, r0, m, use_mx8);
        const h_s = h + r0 * wt.wide * 2;
        const grid_x: u32 = if (use_mx8) @intCast(((m + 127) / 128) * 128) else @intCast(m);
        var a: cuda.Args = .{};
        const f: cuda.Function = switch (wb) {
            .mode0 => blk: {
                a.add(h_s);
                a.add(rinv);
                a.add(wt.eps);
                break :blk if (use_mx8) t.wb_mode0_rinv_mx8.? else t.wb_mode0_rinv.?;
            },
            .slices => |sl| blk: {
                const br_s = sl.br + r0 * wt.dims * (if (sl.br_bf16) @as(usize, 2) else 4);
                const inj_in_s = sl.inj_in + r0 * wt.streams * 2;
                for ([_]u64{ h_s, h_s, rinv, br_s, inj_in_s }) |v| a.add(v);
                a.add(@as(i64, @intCast(sl.rs)));
                a.add(@as(c_int, @intCast(sl.world)));
                a.add(@as(c_int, @intFromBool(sl.zero and sl.world > 1 and t.lean)));
                a.add(wt.eps);
                if (use_mx8) {
                    break :blk if (sl.br_bf16) t.wb_slices_bf16_rinv_mx8.? else t.wb_slices_rinv_mx8.?;
                }
                break :blk if (sl.br_bf16) t.wb_slices_bf16_rinv.? else t.wb_slices_rinv.?;
            },
            .moe16 => |mo| blk: {
                const inj_in_s = mo.inj_in + r0 * wt.streams * 2;
                const y_s = mo.y + r0 * wt.slots * wt.dims * 4;
                const wts_s = mo.wts + r0 * wt.slots * 4;
                const sh_s: u64 = if (mo.sh != 0) mo.sh + r0 * wt.dims * (if (mo.sh_bf16) @as(usize, 2) else 4) else 0;
                for ([_]u64{ h_s, h_s, rinv, inj_in_s, y_s, wts_s }) |v| a.add(v);
                a.add(@as(c_int, @intCast(wt.slots - 1)));
                a.add(@as(c_int, @intCast(wt.slots)));
                a.add(sh_s);
                a.add(wt.eps);
                if (use_mx8) {
                    if (mo.sh_bf16 and sh_s != 0) {
                        if (t.wb_moe16_shbf16_rinv_v163_mx8 != null) break :blk t.wb_moe16_shbf16_rinv_v163_mx8.?;
                        break :blk t.wb_moe16_shbf16_rinv_mx8.?;
                    }
                    break :blk t.wb_moe16_rinv_mx8.?;
                }
                if (mo.sh_bf16 and sh_s != 0) {
                    break :blk if (t.v163_wb_reg48 and t.wb_moe16_shbf16_rinv_v163 != null) t.wb_moe16_shbf16_rinv_v163.? else t.wb_moe16_shbf16_rinv.?;
                }
                break :blk t.wb_moe16_rinv.?;
            },
            .moe_sum => |ms| blk: {
                const inj_in_s = ms.inj_in + r0 * wt.streams * 2;
                const moe_elem_bytes: usize = if (ms.moe_bf16) 2 else 4;
                const moe_s = ms.moe_f32 + r0 * wt.dims * moe_elem_bytes;
                const wts_s = ms.wts + r0 * wt.slots * 4;
                const sh_s: u64 = if (ms.sh != 0) ms.sh + r0 * wt.dims * (if (ms.sh_bf16) @as(usize, 2) else 4) else 0;
                for ([_]u64{ h_s, h_s, rinv, inj_in_s, moe_s, wts_s }) |v| a.add(v);
                a.add(@as(c_int, @intCast(wt.slots)));
                a.add(sh_s);
                a.add(wt.eps);
                const sh_b = ms.sh_bf16 and sh_s != 0;
                if (ms.moe_bf16) {
                    if (use_mx8) {
                        break :blk if (sh_b) t.wb_moe_sum_bf16_shbf16_rinv_mx8.? else t.wb_moe_sum_bf16_rinv_mx8.?;
                    }
                    break :blk if (sh_b) t.wb_moe_sum_bf16_shbf16_rinv.? else t.wb_moe_sum_bf16_rinv.?;
                }
                if (use_mx8) {
                    break :blk if (sh_b) t.wb_moe_sum_shbf16_rinv_mx8.? else t.wb_moe_sum_rinv_mx8.?;
                }
                break :blk if (sh_b) t.wb_moe_sum_shbf16_rinv.? else t.wb_moe_sum_rinv.?;
            },
        };
        if (use_mx8) {
            a.add(scale);
            a.add(h_mx8);
            a.add(h_sf);
            a.add(@as(c_int, @intCast(m)));
        }
        try cuda.launch.launch(f, .{ .grid = .{ .x = grid_x }, .block = .{ .x = 256 } }, stream, &a);
    }

    fn launchDownRinv(
        t: ThorHc,
        stream: cuda.Stream,
        wd: u64,
        h: u64,
        h_isc: u64,
        rinv: u64,
        scale: u64,
        h_mx8: u64,
        h_sf: u64,
        use_mx8: bool,
        is_attn: bool,
        n_down: usize,
        inj_out: u64,
        act: u64,
        r0: usize,
        m: usize,
        priority: c_int,
    ) !void {
        const tiles128: usize = (m + 127) / 128;
        const h_s = h + r0 * wt.wide * 2;
        const inj_out_s = if (n_down > wt.low) inj_out + r0 * wt.streams * 2 else inj_out;
        if (use_mx8) {
            if ((v17OneReadApplies(t.v17_hc_1read, is_attn) or h_isc != 0) and t.down_from_mx8_32_1c != null) {
                // V17-B3: 1-CTA zero-normalizer K128 direct-MXFP8 down + optional race-free hardware discard.global.L2 on H_MX8!
                const use_bm64 = tiles128 >= 8 and t.down_from_mx8_64_1c != null;
                const box_rows: u32 = if (use_bm64) 64 else 32;
                const map_mx8 = try streamsMapMx8Box(t.enc, h_mx8, m, box_rows);
                var b: cuda.Args = .{};
                for ([_]u64{ h_mx8, h_sf, wd, act, inj_out_s }) |v| b.add(v);
                b.add(@as(c_int, @intCast(m)));
                b.add(@as(c_int, @intCast(n_down)));
                b.add(map_mx8);
                const f_dn = if (use_bm64)
                    (if (t.v17_hc_discard_l2 and t.down_from_mx8_64_1c_disc != null) t.down_from_mx8_64_1c_disc.? else t.down_from_mx8_64_1c.?)
                else
                    (if (t.v17_hc_discard_l2 and t.down_from_mx8_32_1c_disc != null) t.down_from_mx8_32_1c_disc.? else t.down_from_mx8_32_1c.?);
                const grid_x: u32 = if (use_bm64) @intCast(tiles128 * 2) else @intCast(tiles128 * 4);
                const thr: u32 = if (use_bm64) down_from_mx8_64_1c_threads else down_from_mx8_32_1c_threads;
                try launchHcKernel(f_dn, .{ .grid = .{ .x = grid_x }, .block = .{ .x = thr }, .shared = down_from_mx8_1c_smem }, stream, &b, priority);
                return;
            }
            // V15-P2b: zero-normalizer 2-CTA Cluster direct-MXFP8 down consuming L2-hot H_MX8 + H_SF emitted by wb!
            const map_mx8 = try streamsMapMx8(t.enc, h_mx8, m);
            var b: cuda.Args = .{};
            for ([_]u64{ h_sf, wd, act, inj_out_s }) |v| b.add(v);
            b.add(@as(c_int, @intCast(m)));
            b.add(@as(c_int, @intCast(n_down)));
            b.add(map_mx8);
            try launchHcKernel(t.down_from_mx8_s4.?, .{ .grid = .{ .x = @intCast(tiles128 * 4) }, .block = .{ .x = down_from_mx8_s4_threads }, .shared = down_from_mx8_s4_smem }, stream, &b, priority);
            return;
        }
        if (h_isc != 0) {
            // V17-B4 zero-H_MX8 direct L2-hot H_I8 1-CTA K128 down (HALF TMA bytes, 20 CTAs 1.000 wave, 0 H_MX8 buffer!).
            const h_i8_s = h + r0 * wt.wide;
            const h_isc_s = h_isc + r0 * (wt.wide / 32) * 2;
            const use_bm64 = tiles128 >= 8 and t.down_i8_64_1c_rinv != null;
            const box_rows: u32 = if (use_bm64) 64 else 32;
            const map_i8 = try streamsMapI8Box(t.enc, h_i8_s, m, box_rows);
            var bi: cuda.Args = .{};
            for ([_]u64{ h_isc_s, rinv, scale, wd, act, inj_out_s }) |v| bi.add(v);
            bi.add(@as(c_int, @intCast(m)));
            bi.add(@as(c_int, @intCast(n_down)));
            bi.add(map_i8);
            if (use_bm64) {
                try launchHcKernel(t.down_i8_64_1c_rinv.?, .{ .grid = .{ .x = @intCast(tiles128 * 2) }, .block = .{ .x = down_mx8_64_1c_threads }, .shared = down_mx8_64_1c_smem }, stream, &bi, priority);
            } else {
                try launchHcKernel(t.down_i8_32_1c_rinv.?, .{ .grid = .{ .x = @intCast(tiles128 * 4) }, .block = .{ .x = down_mx8_32_1c_threads }, .shared = down_mx8_32_1c_smem }, stream, &bi, priority);
            }
            return;
        }
        var b: cuda.Args = .{};
        for ([_]u64{ h_s, rinv, scale, wd, act, inj_out_s }) |v| b.add(v);
        b.add(@as(c_int, @intCast(m)));
        b.add(@as(c_int, @intCast(n_down)));
        // v14 Track P3 -> v16.2 (`32_1c`) -> v16.3 (`64_1c` BM64 K128) -> v18 BM64_MOE + DOWN_EE.
        const bm64_mode: DownBm64Mode = if (t.v18_hc_bm64_moe and is_attn) .both else t.v163_down_bm64;
        const chosen = selectDownVariantV163(
            tiles128,
            t.down_variant,
            is_attn,
            bm64_mode,
            t.v162_hc_down_fast,
            t.down_mx8_64_1c_rinv != null,
            t.down_mx8_32_1c_rinv != null,
            t.down_mx8_64_s2_rinv != null,
            t.down_mx8_64_s4_rinv != null,
            t.down_mx8_32_s2_rinv != null,
            t.down_mx8_rinv != null,
        );
        switch (chosen) {
            .s64_1c => {
                const map64 = try streamsMap64(t.enc, h_s, m);
                b.add(map64);
                const use_v19_bt = t.v19_hc_bar_ticks and t.down_mx8_64_1c_ee_bt_v19 != null;
                const f_d64 = if (use_v19_bt) t.down_mx8_64_1c_ee_bt_v19.? else if (t.v18_hc_down_ee) t.down_mx8_64_1c_ee_v18.? else t.down_mx8_64_1c_rinv.?;
                const sm_d64: u32 = if (use_v19_bt or t.v18_hc_down_ee) down_mx8_64_1c_ee_v18_smem else down_mx8_64_1c_smem;
                try launchHcKernel(f_d64, .{ .grid = .{ .x = @intCast(downGridCtas(tiles128, .s64_1c)) }, .block = .{ .x = down_mx8_64_1c_threads }, .shared = sm_d64 }, stream, &b, priority);
            },
            .s32_1c => {
                const map32 = try streamsMap32(t.enc, h_s, m);
                b.add(map32);
                try launchHcKernel(t.down_mx8_32_1c_rinv.?, .{ .grid = .{ .x = @intCast(downGridCtas(tiles128, .s32_1c)) }, .block = .{ .x = down_mx8_32_1c_threads }, .shared = down_mx8_32_1c_smem }, stream, &b, priority);
            },
            .s64_4 => {
                const map64 = try streamsMap64(t.enc, h_s, m);
                b.add(map64);
                try launchHcKernel(t.down_mx8_64_s4_rinv.?, .{ .grid = .{ .x = @intCast(downGridCtas(tiles128, .s64_4)) }, .block = .{ .x = down_mx8_64_threads }, .shared = down_mx8_64_s4_smem }, stream, &b, priority);
            },
            .s64_2 => {
                const map64 = try streamsMap64(t.enc, h_s, m);
                b.add(map64);
                try launchHcKernel(t.down_mx8_64_s2_rinv.?, .{ .grid = .{ .x = @intCast(downGridCtas(tiles128, .s64_2)) }, .block = .{ .x = down_mx8_64_threads }, .shared = down_mx8_64_s2_smem }, stream, &b, priority);
            },
            .s32_2 => {
                const map32 = try streamsMap32(t.enc, h_s, m);
                b.add(map32);
                try launchHcKernel(t.down_mx8_32_s2_rinv.?, .{ .grid = .{ .x = @intCast(downGridCtas(tiles128, .s32_2)) }, .block = .{ .x = down_mx8_32_threads }, .shared = down_mx8_32_s2_smem }, stream, &b, priority);
            },
            .s128_2 => {
                const map128 = try streamsMap(t.enc, h_s, m);
                b.add(map128);
                try launchHcKernel(t.down_mx8_rinv.?, .{ .grid = .{ .x = @intCast(downGridCtas(tiles128, .s128_2)) }, .block = .{ .x = down_threads }, .shared = down_mx8_smem }, stream, &b, priority);
            },
            .auto => {
                const map64 = try streamsMap64(t.enc, h_s, m);
                b.add(map64);
                try launchHcKernel(t.down_mx8_64_rinv.?, .{ .grid = .{ .x = @intCast(tiles128 * 2) }, .block = .{ .x = down_mx8_64_threads }, .shared = down_mx8_64_smem }, stream, &b, priority);
            },
        }
    }

    fn launchUpmixRinvQuantI8(
        t: ThorHc,
        stream: cuda.Stream,
        wu: u64,
        h: u64,
        h_isc: u64,
        rinv: u64,
        scale: u64,
        mixed: u64,
        xsm: u64,
        qout: QuantOut,
        act: u64,
        r0: usize,
        m: usize,
        priority: c_int,
    ) !void {
        const tiles128: usize = (m + 127) / 128;
        const h_i8_s = h + r0 * wt.wide;
        const h_isc_s = h_isc + r0 * (wt.wide / 32) * 2;
        const mixed_s = if (mixed != 0) mixed + r0 * wt.dims * 2 else 0;
        const xsm_s = if (xsm != 0) xsm + r0 * (wt.dims / 32) * 4 else 0;
        const map_i8 = try streamsMapI8(t.enc, h_i8_s, m);
        const grid_u256: u32 = @intCast(tiles128 * (wt.dims / db4));
        if (qout.mode != .bf16 and qout.out_q != 0 and qout.out_sf != 0) {
            const q_s = qout.out_q + qStripOffsetBytes(r0, qout.mode);
            const sf_s = qout.out_sf + sfStripOffsetBytes(r0, qout.mode);
            var u: cuda.Args = .{};
            switch (qout.mode) {
                .rht4 => {
                    for ([_]u64{ act, wu, rinv, scale, h_isc_s, q_s, sf_s }) |v| u.add(v);
                    u.add(qout.act_gs);
                    u.add(@as(c_int, @intCast(m)));
                    u.add(map_i8);
                    try launchHcKernel(t.upmix_256_rht4_i8.?, .{ .grid = .{ .x = grid_u256 }, .block = .{ .x = up_threads }, .shared = up256_smem }, stream, &u, priority);
                    return;
                },
                .dual_rht4 => {
                    for ([_]u64{ act, wu, rinv, scale, h_isc_s, mixed_s, xsm_s, q_s, sf_s }) |v| u.add(v);
                    u.add(qout.act_gs);
                    u.add(@as(c_int, @intCast(m)));
                    u.add(map_i8);
                    try launchHcKernel(t.upmix_256_dual_rht4_i8.?, .{ .grid = .{ .x = grid_u256 }, .block = .{ .x = up_threads }, .shared = up256_smem }, stream, &u, priority);
                    return;
                },
                .mx8 => {
                    for ([_]u64{ act, wu, rinv, scale, h_isc_s, q_s, sf_s }) |v| u.add(v);
                    u.add(@as(c_int, @intCast(m)));
                    u.add(map_i8);
                    try launchHcKernel(t.upmix_256_mx8_i8.?, .{ .grid = .{ .x = grid_u256 }, .block = .{ .x = up_threads }, .shared = up256_smem }, stream, &u, priority);
                    return;
                },
                .dual_mx8 => {
                    for ([_]u64{ act, wu, rinv, scale, h_isc_s, mixed_s, xsm_s, q_s, sf_s }) |v| u.add(v);
                    u.add(@as(c_int, @intCast(m)));
                    u.add(map_i8);
                    try launchHcKernel(t.upmix_256_dual_mx8_i8.?, .{ .grid = .{ .x = grid_u256 }, .block = .{ .x = up_threads }, .shared = up256_smem }, stream, &u, priority);
                    return;
                },
                .bf16 => {},
            }
        }
        var u: cuda.Args = .{};
        for ([_]u64{ act, wu, rinv, scale, h_isc_s, mixed_s, xsm_s }) |v| u.add(v);
        u.add(@as(c_int, @intCast(m)));
        u.add(map_i8);
        try launchHcKernel(t.upmix_256_i8.?, .{ .grid = .{ .x = grid_u256 }, .block = .{ .x = up_threads }, .shared = up256_smem }, stream, &u, priority);
    }

    fn launchUpmixRinvQuant(
        t: ThorHc,
        stream: cuda.Stream,
        wu: u64,
        h: u64,
        h_isc: u64,
        rinv: u64,
        scale: u64,
        mixed: u64,
        xsm: u64,
        qout: QuantOut,
        act: u64,
        r0: usize,
        m: usize,
        priority: c_int,
    ) !void {
        if (h_isc != 0) return t.launchUpmixRinvQuantI8(stream, wu, h, h_isc, rinv, scale, mixed, xsm, qout, act, r0, m, priority);
        const tiles128: usize = (m + 127) / 128;
        const h_s = h + r0 * wt.wide * 2;
        const mixed_s = if (mixed != 0) mixed + r0 * wt.dims * 2 else 0;
        const xsm_s = if (xsm != 0) xsm + r0 * (wt.dims / 32) * 4 else 0;
        const map128 = try streamsMap(t.enc, h_s, m);
        const grid_u256: u32 = @intCast(tiles128 * (wt.dims / db4));
        if (qout.mode != .bf16 and qout.out_q != 0 and qout.out_sf != 0) {
            const q_s = qout.out_q + qStripOffsetBytes(r0, qout.mode);
            const sf_s = qout.out_sf + sfStripOffsetBytes(r0, qout.mode);
            var u: cuda.Args = .{};
            switch (qout.mode) {
                .rht4 => {
                    for ([_]u64{ act, wu, rinv, scale, q_s, sf_s }) |v| u.add(v);
                    u.add(qout.act_gs);
                    u.add(@as(c_int, @intCast(m)));
                    u.add(map128);
                    const f_r4 = t.selectUpmix256Fn(1, t.upmix_256_rht4).?;
                    try launchHcKernel(f_r4, .{ .grid = .{ .x = grid_u256 }, .block = .{ .x = up_threads }, .shared = up256_smem }, stream, &u, priority);
                    return;
                },
                .dual_rht4 => {
                    for ([_]u64{ act, wu, rinv, scale, mixed_s, xsm_s, q_s, sf_s }) |v| u.add(v);
                    u.add(qout.act_gs);
                    u.add(@as(c_int, @intCast(m)));
                    u.add(map128);
                    const f_dr4 = t.selectUpmix256Fn(2, t.upmix_256_dual_rht4).?;
                    try launchHcKernel(f_dr4, .{ .grid = .{ .x = grid_u256 }, .block = .{ .x = up_threads }, .shared = up256_smem }, stream, &u, priority);
                    return;
                },
                .mx8 => {
                    for ([_]u64{ act, wu, rinv, scale, q_s, sf_s }) |v| u.add(v);
                    u.add(@as(c_int, @intCast(m)));
                    u.add(map128);
                    const f_mx = t.selectUpmix256Fn(3, t.upmix_256_mx8).?;
                    try launchHcKernel(f_mx, .{ .grid = .{ .x = grid_u256 }, .block = .{ .x = up_threads }, .shared = up256_smem }, stream, &u, priority);
                    return;
                },
                .dual_mx8 => {
                    for ([_]u64{ act, wu, rinv, scale, mixed_s, xsm_s, q_s, sf_s }) |v| u.add(v);
                    u.add(@as(c_int, @intCast(m)));
                    u.add(map128);
                    const f_dmx = t.selectUpmix256Fn(4, t.upmix_256_dual_mx8).?;
                    try launchHcKernel(f_dmx, .{ .grid = .{ .x = grid_u256 }, .block = .{ .x = up_threads }, .shared = up256_smem }, stream, &u, priority);
                    return;
                },
                .bf16 => {},
            }
        }
        var u: cuda.Args = .{};
        for ([_]u64{ act, wu, rinv, scale, mixed_s, xsm_s }) |v| u.add(v);
        u.add(@as(c_int, @intCast(m)));
        u.add(map128);
        const f_bf = t.selectUpmix256Fn(0, t.upmix_256);
        if (f_bf) |up256| {
            try launchHcKernel(up256, .{ .grid = .{ .x = grid_u256 }, .block = .{ .x = up_threads }, .shared = up256_smem }, stream, &u, priority);
        } else {
            try launchHcKernel(t.upmix, .{ .grid = .{ .x = @intCast(tiles128 * (wt.dims / db)) }, .block = .{ .x = up_threads }, .shared = up_smem }, stream, &u, priority);
        }
    }

    fn launchDownUpmixRinvQuant(
        t: ThorHc,
        stream: cuda.Stream,
        wd: u64,
        wu: u64,
        h: u64,
        h_isc: u64,
        rinv: u64,
        scale: u64,
        h_mx8: u64,
        h_sf: u64,
        use_mx8: bool,
        is_attn: bool,
        n_down: usize,
        inj_out: u64,
        mixed: u64,
        xsm: u64,
        qout: QuantOut,
        act: u64,
        r0: usize,
        m: usize,
        priority: c_int,
    ) !void {
        try t.launchDownRinv(stream, wd, h, h_isc, rinv, scale, h_mx8, h_sf, use_mx8, is_attn, n_down, inj_out, act, r0, m, priority);
        try t.launchUpmixRinvQuant(stream, wu, h, h_isc, rinv, scale, mixed, xsm, qout, act, r0, m, priority);
    }

    /// V16.1 L2-fit decoupled `ev_down` 3-slot ring overlap (`TF_THOR_V161_HC_L2FIT=1`).
    /// Eliminates the serial `upmix_256` bubble by pacing `wb(s)` on `ev_down[(s - 2) % 3]` instead of `ev_hc[(s - 2) & 1]`:
    /// - `wb(s)` launches as soon as `down(s - 2)` finishes (overlapping 100% of `upmix(s - 2)`!).
    /// - `rinv_buf[s % 3]` (3 slots) is strictly race-free because `upmix(s - 3) < down(s - 2) < ev_down[(s - 2) % 3] < wb(s)`.
    /// - `act_base` (1 L2-hot slot) is strictly sequential on `hc_stream` (`down(s) -> upmix(s) -> down(s + 1)`).
    /// - `h_mx8_buf[s & 1]` / `h_sf_buf[s & 1]` (2 slots) are strictly race-free because only `down(s - 2)` reads them.
    fn runTwoStreamL2FitBody(
        t: ThorHc,
        st: *State,
        stream: cuda.Stream,
        wb: WbMode,
        h: u64,
        h_isc: u64,
        scale: u64,
        wd: u64,
        wu: u64,
        n_down: usize,
        inj_out: u64,
        mixed: u64,
        xsm: u64,
        qout: QuantOut,
        act_base: u64,
        mx8_base: u64,
        rows: usize,
        step: usize,
    ) !void {
        const hc_stream = st.hc_stream;
        const act_slot_bytes = actBytes(step);
        const rinv_slot_bytes = std.mem.alignForward(usize, step * wt.streams * 4, 256);
        const rinv_base = act_base + act_slot_bytes;
        const rinv_buf = [v161_ring_slots]u64{
            rinv_base,
            rinv_base + rinv_slot_bytes,
            rinv_base + 2 * rinv_slot_bytes,
        };
        const use_mx8 = (mx8_base != 0);
        const mx8_slot = mx8SlotBytes(step);
        const sf_slot = sfSlotBytes(step);
        const mx8_stride = mx8_slot + sf_slot;
        const h_mx8_buf = [2]u64{ mx8_base, mx8_base + mx8_stride };
        const h_sf_buf = [2]u64{ mx8_base + mx8_slot, mx8_base + mx8_stride + mx8_slot };
        const ev_down = st.ev_down.?;
        const n_strips = (rows + step - 1) / step;

        try st.ev_start.record(stream);
        try hc_stream.wait(st.ev_start);
        var s: usize = 0;
        while (s < n_strips) : (s += 1) {
            const r0 = s * step;
            const m = @min(step, rows - r0);
            const slot = v161RingSlot(s);
            const mx8_idx = v161Mx8Slot(s);
            if (v161DownWaitSlot(s)) |wait_slot| try stream.wait(ev_down[wait_slot]);
            try t.launchWbRinv(stream, wb, h, h_isc, rinv_buf[slot], scale, h_mx8_buf[mx8_idx], h_sf_buf[mx8_idx], r0, m, use_mx8);
            const wb_ev = st.evWb(slot);
            try wb_ev.record(stream);
            try hc_stream.wait(wb_ev);
            try t.launchDownRinv(hc_stream, wd, h, h_isc, rinv_buf[slot], scale, h_mx8_buf[mx8_idx], h_sf_buf[mx8_idx], use_mx8, isAttnHc(wb) or (t.v18_hc_bm64_moe and wb != .moe16), n_down, inj_out, act_base, r0, m, st.hc_priority);
            if (s + 2 < n_strips) try ev_down[slot].record(hc_stream);
            try t.launchUpmixRinvQuant(hc_stream, wu, h, h_isc, rinv_buf[slot], scale, mixed, xsm, qout, act_base, r0, m, st.hc_priority);
        }
        try st.ev_end.record(hc_stream);
        try stream.wait(st.ev_end);
    }

    fn runTwoStreamBody(
        t: ThorHc,
        st: *State,
        stream: cuda.Stream,
        wb: WbMode,
        h: u64,
        h_isc: u64,
        scale: u64,
        wd: u64,
        wu: u64,
        n_down: usize,
        inj_out: u64,
        mixed: u64,
        xsm: u64,
        qout: QuantOut,
        act_base: u64,
        mx8_base: u64,
        rows: usize,
        step: usize,
    ) !void {
        if (t.v161_l2fit) {
            return t.runTwoStreamL2FitBody(st, stream, wb, h, h_isc, scale, wd, wu, n_down, inj_out, mixed, xsm, qout, act_base, mx8_base, rows, step);
        }
        const hc_stream = st.hc_stream;
        const act_slot_bytes = actBytes(step);
        const rinv_slot_bytes = std.mem.alignForward(usize, step * wt.streams * 4, 256);
        const act_buf = [2]u64{ act_base, act_base + act_slot_bytes };
        const rinv_buf = [2]u64{ act_base + 2 * act_slot_bytes, act_base + 2 * act_slot_bytes + rinv_slot_bytes };
        const use_mx8 = (mx8_base != 0);
        const mx8_slot = mx8SlotBytes(step);
        const sf_slot = sfSlotBytes(step);
        const mx8_stride = mx8_slot + sf_slot;
        const h_mx8_buf = [2]u64{ mx8_base, mx8_base + mx8_stride };
        const h_sf_buf = [2]u64{ mx8_base + mx8_slot, mx8_base + mx8_stride + mx8_slot };
        const n_strips = (rows + step - 1) / step;

        try st.ev_start.record(stream);
        try hc_stream.wait(st.ev_start);
        var s: usize = 0;
        while (s < n_strips) : (s += 1) {
            const r0 = s * step;
            const m = @min(step, rows - r0);
            const buf = s & 1;
            // Wait until hc_stream finishes strip (s - 2) before reusing rinv_buf[buf] + h_mx8_buf[buf]/h_sf_buf[buf] (<= 2 strips in L2).
            if (s >= 2) try stream.wait(st.ev_hc[buf]);
            try t.launchWbRinv(stream, wb, h, h_isc, rinv_buf[buf], scale, h_mx8_buf[buf], h_sf_buf[buf], r0, m, use_mx8);
            try st.ev_wb[buf].record(stream);
            try hc_stream.wait(st.ev_wb[buf]);
            try t.launchDownUpmixRinvQuant(hc_stream, wd, wu, h, h_isc, rinv_buf[buf], scale, h_mx8_buf[buf], h_sf_buf[buf], use_mx8, isAttnHc(wb) or (t.v18_hc_bm64_moe and wb != .moe16), n_down, inj_out, mixed, xsm, qout, act_buf[buf], r0, m, st.hc_priority);
            try st.ev_hc[buf].record(hc_stream);
        }
        try st.ev_end.record(hc_stream);
        try stream.wait(st.ev_end);
    }

    /// V18 Combiner API: returns true if high-MLP 8-warp/row direct L2-hot `moe_fold -> hc_wb_moe_sum` kernel is available for `fmt`.
    pub fn hasV18MoeFold(t: ThorHc, fmt: MoeFoldFmt) bool {
        return switch (fmt) {
            .f16 => t.wb_moe_fold_f16_rinv_v18 != null,
            .f32 => t.wb_moe_fold_f32_rinv_v18 != null,
            .i32 => t.wb_moe_fold_i32_rinv_v18 != null,
            .i64 => t.wb_moe_fold_i64_rinv_v18 != null,
        };
    }

    /// V18 Combiner API: high-MLP 8-warp/row direct fused `moe_fold -> hc_wb_moe_sum` (`grid=band_rows, block=256`).
    /// Reads L2-hot band scratch (`band_rows x 2048` in `f16|f32|i32|i64`), folds `SH * wts[slots-1]`, updates
    /// `H[row_lo..row_lo+band_rows]`, emits `RINV`, and optionally zeros/discards `fold_scratch` (ZERO `Y_sum` bounce!).
    pub fn writebackMoeFoldV18(
        t: ThorHc,
        stream: cuda.Stream,
        fmt: MoeFoldFmt,
        h: u64,
        rinv: u64,
        inj_in: u64,
        fold_scratch: u64,
        inv_scale: f32,
        wts: u64,
        sh: u64,
        row_lo: usize,
        band_rows: usize,
        do_zero: bool,
        do_discard: bool,
    ) !void {
        if (band_rows == 0) return;
        const f: cuda.Function = switch (fmt) {
            .f16 => t.wb_moe_fold_f16_rinv_v18 orelse return error.MissingThorHcKernel,
            .f32 => t.wb_moe_fold_f32_rinv_v18 orelse return error.MissingThorHcKernel,
            .i32 => t.wb_moe_fold_i32_rinv_v18 orelse return error.MissingThorHcKernel,
            .i64 => t.wb_moe_fold_i64_rinv_v18 orelse return error.MissingThorHcKernel,
        };
        var a: cuda.Args = .{};
        for ([_]u64{ h, rinv, inj_in, fold_scratch }) |v| a.add(v);
        if (fmt == .i32 or fmt == .i64) a.add(inv_scale);
        a.add(wts);
        a.add(@as(c_int, @intCast(wt.slots)));
        a.add(sh);
        a.add(wt.eps);
        a.add(@as(c_int, @intCast(row_lo)));
        a.add(@as(c_int, @intCast(band_rows)));
        a.add(@as(c_int, @intFromBool(do_zero)));
        a.add(@as(c_int, @intFromBool(do_discard)));
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(band_rows) }, .block = .{ .x = 256 } }, stream, &a);
    }

    /// V18 Combiner API: 2-stream overlapped band-level fused `moe_fold_8w` (`stream`) + `down_64_ee + upmix_256` (`hc_stream`)
    /// on an L2-hot MoE band `[row_lo .. row_lo + band_rows)`. Eliminates the entire `Y_sum` buffer (`21.2 GB` DRAM traffic @ 32K)
    /// AND preserves full 2-stream DRAM/TC overlap at S=1280!
    pub fn runBandFoldAndReadoutV18(
        t: ThorHc,
        stream: cuda.Stream,
        fmt: MoeFoldFmt,
        h: u64,
        scale: u64,
        down: cuda.qmmf.Weight,
        up: cuda.qmmf.Weight,
        n_down: usize,
        inj_in: u64,
        fold_scratch: u64,
        inv_scale: f32,
        wts: u64,
        sh: u64,
        inj_out: u64,
        mixed: u64,
        xsm: u64,
        qout: QuantOut,
        row_lo: usize,
        band_rows: usize,
        do_zero: bool,
        do_discard: bool,
        scratch: u64,
    ) !void {
        if (band_rows == 0) return;
        const wd_fallback = scratch;
        const wu_fallback = wd_fallback + down_tile_bytes;
        const wd = try t.resolveWeight(stream, down, false, n_down, true, wd_fallback);
        const wu = try t.resolveWeight(stream, up, true, wt.wide, false, wu_fallback);
        const weights_cached = (wd != wd_fallback and wu != wu_fallback);
        const act_base = if (weights_cached) scratch else (wu_fallback + up_tile_bytes);
        const step: usize = if (t.v163_attn_strip > 0) t.v163_attn_strip else default_v163_attn_strip_rows;
        const elem_bytes: usize = switch (fmt) {
            .f16 => 2,
            .f32, .i32 => 4,
            .i64 => 8,
        };
        const st = t.state.?;
        const act_slot_bytes = actBytes(@min(step, band_rows));
        const rinv_slot_bytes = std.mem.alignForward(usize, @min(step, band_rows) * wt.streams * 4, 256);
        const avail_scratch = if (weights_cached) scratchBytes(band_rows) else (actBytes(band_rows) + band_rows * wt.streams * 4);
        const use_2s = t.two_stream and band_rows > step and (2 * (act_slot_bytes + rinv_slot_bytes) <= avail_scratch);

        if (!use_2s) {
            const rinv0 = act_base + act_slot_bytes;
            var b_off: usize = 0;
            while (b_off < band_rows) {
                const m = @min(step, band_rows - b_off);
                const r_abs = row_lo + b_off;
                const sc_s = fold_scratch + b_off * wt.dims * elem_bytes;
                try t.writebackMoeFoldV18(stream, fmt, h, rinv0, inj_in, sc_s, inv_scale, wts, sh, r_abs, m, do_zero, do_discard);
                try t.launchDownUpmixRinvQuant(stream, wd, wu, h, 0, rinv0, scale, 0, 0, false, true, n_down, inj_out, mixed, xsm, qout, act_base, r_abs, m, 0);
                b_off += m;
            }
            return;
        }

        const hc_stream = st.hc_stream;
        const act_buf = [2]u64{ act_base, act_base + act_slot_bytes };
        const rinv_buf = [2]u64{ act_base + 2 * act_slot_bytes, act_base + 2 * act_slot_bytes + rinv_slot_bytes };
        const n_strips = (band_rows + step - 1) / step;
        try st.ev_start.record(stream);
        try hc_stream.wait(st.ev_start);
        var s: usize = 0;
        while (s < n_strips) : (s += 1) {
            const b_off = s * step;
            const m = @min(step, band_rows - b_off);
            const r_abs = row_lo + b_off;
            const buf = s & 1;
            const sc_s = fold_scratch + b_off * wt.dims * elem_bytes;
            if (s >= 2) try stream.wait(st.ev_hc[buf]);
            try t.writebackMoeFoldV18(stream, fmt, h, rinv_buf[buf], inj_in, sc_s, inv_scale, wts, sh, r_abs, m, do_zero, do_discard);
            try st.ev_wb[buf].record(stream);
            try hc_stream.wait(st.ev_wb[buf]);
            try t.launchDownUpmixRinvQuant(hc_stream, wd, wu, h, 0, rinv_buf[buf], scale, 0, 0, false, true, n_down, inj_out, mixed, xsm, qout, act_buf[buf], r_abs, m, st.hc_priority);
            try st.ev_hc[buf].record(hc_stream);
        }
        try st.ev_end.record(hc_stream);
        try stream.wait(st.ev_end);
    }

    /// V18 Combiner API: 2-stream overlapped band-level `wb_moe_sum_bf16_rinv` (`stream`) + `down_64_ee + upmix_256` (`hc_stream`)
    /// on an L2-hot BF16 `Y_sum` band `[row_lo .. row_lo + band_rows)` emitted by W-resident deterministic S2 (`V18_MOE_S2_DET=1`).
    pub fn runBandMoeSumBf16AndReadoutV18(
        t: ThorHc,
        stream: cuda.Stream,
        h: u64,
        scale: u64,
        down: cuda.qmmf.Weight,
        up: cuda.qmmf.Weight,
        n_down: usize,
        inj_in: u64,
        moe_bf16: u64,
        wts: u64,
        sh: u64,
        inj_out: u64,
        mixed: u64,
        xsm: u64,
        qout: QuantOut,
        row_lo: usize,
        band_rows: usize,
        scratch: u64,
    ) !void {
        if (band_rows == 0) return;
        const wd_fallback = scratch;
        const wu_fallback = wd_fallback + down_tile_bytes;
        const wd = try t.resolveWeight(stream, down, false, n_down, true, wd_fallback);
        const wu = try t.resolveWeight(stream, up, true, wt.wide, false, wu_fallback);
        const weights_cached = (wd != wd_fallback and wu != wu_fallback);
        const act_base = if (weights_cached) scratch else (wu_fallback + up_tile_bytes);
        const step: usize = if (t.v163_attn_strip > 0) t.v163_attn_strip else default_v163_attn_strip_rows;
        const wb: WbMode = .{ .moe_sum = .{
            .inj_in = inj_in,
            .moe_f32 = moe_bf16,
            .wts = wts,
            .sh = sh,
            .sh_bf16 = sh != 0,
            .moe_bf16 = true,
        } };
        const st = t.state.?;
        const act_slot_bytes = actBytes(@min(step, band_rows));
        const rinv_slot_bytes = std.mem.alignForward(usize, @min(step, band_rows) * wt.streams * 4, 256);
        const avail_scratch = if (weights_cached) scratchBytes(band_rows) else (actBytes(band_rows) + band_rows * wt.streams * 4);
        const use_2s = t.two_stream and band_rows > step and (2 * (act_slot_bytes + rinv_slot_bytes) <= avail_scratch);

        if (!use_2s) {
            const rinv0 = act_base + act_slot_bytes;
            var b_off: usize = 0;
            while (b_off < band_rows) {
                const m = @min(step, band_rows - b_off);
                const r_abs = row_lo + b_off;
                try t.launchWbRinv(stream, wb, h, 0, rinv0, scale, 0, 0, r_abs, m, false);
                try t.launchDownUpmixRinvQuant(stream, wd, wu, h, 0, rinv0, scale, 0, 0, false, true, n_down, inj_out, mixed, xsm, qout, act_base, r_abs, m, 0);
                b_off += m;
            }
            return;
        }

        const hc_stream = st.hc_stream;
        const act_buf = [2]u64{ act_base, act_base + act_slot_bytes };
        const rinv_buf = [2]u64{ act_base + 2 * act_slot_bytes, act_base + 2 * act_slot_bytes + rinv_slot_bytes };
        const n_strips = (band_rows + step - 1) / step;
        try st.ev_start.record(stream);
        try hc_stream.wait(st.ev_start);
        var s: usize = 0;
        while (s < n_strips) : (s += 1) {
            const b_off = s * step;
            const m = @min(step, band_rows - b_off);
            const r_abs = row_lo + b_off;
            const buf = s & 1;
            if (s >= 2) try stream.wait(st.ev_hc[buf]);
            try t.launchWbRinv(stream, wb, h, 0, rinv_buf[buf], scale, 0, 0, r_abs, m, false);
            try st.ev_wb[buf].record(stream);
            try hc_stream.wait(st.ev_wb[buf]);
            try t.launchDownUpmixRinvQuant(hc_stream, wd, wu, h, 0, rinv_buf[buf], scale, 0, 0, false, true, n_down, inj_out, mixed, xsm, qout, act_buf[buf], r_abs, m, st.hc_priority);
            try st.ev_hc[buf].record(hc_stream);
        }
        try st.ev_end.record(hc_stream);
        try stream.wait(st.ev_end);
    }

    fn selectUpmix256Fn(t: ThorHc, idx: usize, fallback: ?cuda.Function) ?cuda.Function {
        const v18_f = if (t.v18_hc_upmix_opt) (t.upmix_256_v18[idx] orelse fallback) else fallback;
        if (t.v19_hc_fast_sigmoid == 1) {
            if (t.v19_hc_bar_ticks) return t.upmix_256_fs1_v19[idx] orelse v18_f;
            return t.upmix_256_fs1_nobt_v19[idx] orelse t.upmix_256_fs1_v19[idx] orelse v18_f;
        }
        if (t.v19_hc_bar_ticks) return t.upmix_256_bt_v19[idx] orelse v18_f;
        return v18_f;
    }

    fn v19FusedWbSupported(t: ThorHc, wb: WbMode) bool {
        return switch (wb) {
            .mode0 => t.fused_wb_down_64_mode0_v19 != null,
            .slices => |sl| sl.br_bf16 and (sl.world == 1 or (sl.zero and t.lean)) and t.fused_wb_down_64_slices_bf16_v19 != null,
            .moe_sum => |ms| ms.moe_bf16 and (ms.sh == 0 or ms.sh_bf16) and t.fused_wb_down_64_moe_sum_bf16_v19 != null,
            .moe16 => false,
        };
    }

    fn launchFusedWbDown64V19(
        t: ThorHc,
        stream: cuda.Stream,
        wb: WbMode,
        h: u64,
        rinv: u64,
        scale: u64,
        wd_bf16: u64,
        act: u64,
        inj_out: u64,
        br_tmp: u64,
        n_down: usize,
        r0: usize,
        m: usize,
    ) !void {
        const tiles128: usize = (m + 127) / 128;
        const grid_x: u32 = @intCast(tiles128 * 2);
        const h_s = h + r0 * wt.wide * 2;
        const inj_out_s = if (n_down > wt.low) inj_out + r0 * wt.streams * 2 else inj_out;
        const tm_h = try streamsMap64(t.enc, h_s, m);
        var a: cuda.Args = .{};
        switch (wb) {
            .mode0 => {
                for ([_]u64{ h_s, rinv, scale, wd_bf16, act, inj_out_s }) |v| a.add(v);
                a.add(@as(c_int, @intCast(m)));
                a.add(@as(c_int, @intCast(n_down)));
                a.add(wt.eps);
                a.add(tm_h);
                try cuda.launch.launch(t.fused_wb_down_64_mode0_v19.?, .{ .grid = .{ .x = grid_x }, .block = .{ .x = v19_fused_wb_down_64_threads }, .shared = v19_fused_mode0_smem }, stream, &a);
            },
            .slices => |sl| {
                const inj_in_s = sl.inj_in + r0 * wt.streams * 2;
                const br_s = sl.br + r0 * wt.dims * 2;
                const tm_br = try dimsMap64(t.enc, br_s, m);
                for ([_]u64{ h_s, rinv, scale, wd_bf16, act, inj_in_s, inj_out_s }) |v| a.add(v);
                a.add(@as(c_int, @intFromBool(sl.zero and sl.world > 1 and t.lean)));
                a.add(@as(c_int, @intCast(m)));
                a.add(@as(c_int, @intCast(n_down)));
                a.add(wt.eps);
                a.add(tm_h);
                a.add(tm_br);
                try cuda.launch.launch(t.fused_wb_down_64_slices_bf16_v19.?, .{ .grid = .{ .x = grid_x }, .block = .{ .x = v19_fused_wb_down_64_threads }, .shared = v19_fused_slices_smem }, stream, &a);
            },
            .moe_sum => |ms| {
                const inj_in_s = ms.inj_in + r0 * wt.streams * 2;
                const moe_s = ms.moe_f32 + r0 * wt.dims * 2;
                const has_sh = ms.sh != 0;
                const sh_s: u64 = if (has_sh) ms.sh + r0 * wt.dims * 2 else moe_s;
                const wts_s: u64 = if (ms.wts != 0) ms.wts + r0 * wt.slots * 4 else 0;
                const tm_moe = try dimsMap64(t.enc, moe_s, m);
                const tm_sh = try dimsMap64(t.enc, sh_s, m);
                const tm_br_tmp = try dimsMap64(t.enc, br_tmp, m);
                for ([_]u64{ h_s, rinv, scale, wd_bf16, act, inj_in_s, inj_out_s, wts_s, br_tmp }) |v| a.add(v);
                a.add(@as(c_int, @intCast(wt.slots)));
                a.add(@as(c_int, @intFromBool(has_sh)));
                a.add(@as(c_int, @intCast(m)));
                a.add(@as(c_int, @intCast(n_down)));
                a.add(wt.eps);
                a.add(tm_h);
                a.add(tm_moe);
                a.add(tm_sh);
                a.add(tm_br_tmp);
                try cuda.launch.launch(t.fused_wb_down_64_moe_sum_bf16_v19.?, .{ .grid = .{ .x = grid_x }, .block = .{ .x = v19_fused_wb_down_64_threads }, .shared = v19_fused_moe_sum_smem }, stream, &a);
            },
            .moe16 => return error.UnsupportedWbMode,
        }
    }

    fn runV19FusedOneStreamBody(
        t: ThorHc,
        stream: cuda.Stream,
        wb: WbMode,
        h: u64,
        scale: u64,
        wd_bf16: u64,
        wu: u64,
        n_down: usize,
        inj_out: u64,
        mixed: u64,
        xsm: u64,
        qout: QuantOut,
        act_base: u64,
        rinv0: u64,
        br_tmp: u64,
        rows: usize,
        step: usize,
    ) !void {
        var r0: usize = 0;
        while (r0 < rows) {
            const m = @min(step, rows - r0);
            try t.launchFusedWbDown64V19(stream, wb, h, rinv0, scale, wd_bf16, act_base, inj_out, br_tmp, n_down, r0, m);
            try t.launchUpmixRinvQuant(stream, wu, h, 0, rinv0, scale, mixed, xsm, qout, act_base, r0, m, 0);
            r0 += m;
        }
    }

    /// Pre-resolve and cache `(down, up)` tiled weights before CUDA Graph capture so `runBandReadoutFromHRinvV19`
    /// never invokes lazy weight packing inside a captured graph.
    pub fn preResolveWeights(
        t: ThorHc,
        stream: cuda.Stream,
        down: cuda.qmmf.Weight,
        up: cuda.qmmf.Weight,
        n_down: usize,
        scratch: u64,
    ) !struct { wd: u64, wu: u64, cached: bool } {
        const wd_fallback = scratch;
        const wu_fallback = wd_fallback + down_tile_bytes;
        const wd = try t.resolveWeight(stream, down, false, n_down, true, wd_fallback);
        const wu = try t.resolveWeight(stream, up, true, wt.wide, false, wu_fallback);
        return .{ .wd = wd, .wu = wu, .cached = (wd != wd_fallback and wu != wu_fallback) };
    }

    /// V19 Combiner API: returns true if partial-column (`C=4` / arbitrary 256-col multiple) `wb_moe_fold_cols_*_v19` is available.
    pub fn hasV19MoeFoldCols(t: ThorHc, fmt: MoeFoldFmt) bool {
        return switch (fmt) {
            .f16 => t.wb_moe_fold_cols_f16_v19 != null,
            .f32 => t.wb_moe_fold_cols_f32_v19 != null,
            .i32 => t.wb_moe_fold_cols_i32_v19 != null,
            .i64 => t.wb_moe_fold_cols_i64_v19 != null,
        };
    }

    /// V19 Combiner Partial-Column `C=4` Clean Hook:
    /// Consumes an L2-hot MoE S2 scratch tile `fold_scratch[band_rows, col_width]` covering rows `[row_lo .. row_lo + band_rows)`
    /// and columns `[col_lo .. col_lo + col_width)` (`col_lo`, `col_width` multiples of 256; e.g. `col_width = 512` for C=4).
    /// Applies `inv_scale` across ALL 4 formats (`f16|f32|i32|i64`), folds `SH`, updates `H` in-place, writes slice partial
    /// sums to `pss`, and emits `rinv[0..band_rows]` directly on the final column chunk (`col_lo + col_width == 2048`).
    pub fn writebackMoeFoldColsV19(
        t: ThorHc,
        stream: cuda.Stream,
        fmt: MoeFoldFmt,
        h: u64,
        pss: u64,
        rinv: u64,
        inj_in: u64,
        fold_scratch: u64,
        inv_scale: f32,
        wts: u64,
        sh: u64,
        row_lo: usize,
        band_rows: usize,
        col_lo: usize,
        col_width: usize,
        do_zero: bool,
        do_discard: bool,
    ) !void {
        if (band_rows == 0 or col_width == 0) return;
        if ((col_lo & 255) != 0 or (col_width & 255) != 0 or col_lo + col_width > wt.dims) return error.InvalidArgument;
        const warps_per_row = col_width >> 8;
        if (warps_per_row == 0 or (8 % warps_per_row) != 0) return error.InvalidArgument;
        const rows_per_cta = 8 / warps_per_row;
        const f: cuda.Function = switch (fmt) {
            .f16 => t.wb_moe_fold_cols_f16_v19 orelse return error.MissingThorHcKernel,
            .f32 => t.wb_moe_fold_cols_f32_v19 orelse return error.MissingThorHcKernel,
            .i32 => t.wb_moe_fold_cols_i32_v19 orelse return error.MissingThorHcKernel,
            .i64 => t.wb_moe_fold_cols_i64_v19 orelse return error.MissingThorHcKernel,
        };
        var a: cuda.Args = .{};
        for ([_]u64{ h, pss, rinv, inj_in, fold_scratch }) |v| a.add(v);
        a.add(inv_scale);
        a.add(wts);
        a.add(@as(c_int, @intCast(wt.slots)));
        a.add(sh);
        a.add(wt.eps);
        a.add(@as(c_int, @intCast(row_lo)));
        a.add(@as(c_int, @intCast(band_rows)));
        a.add(@as(c_int, @intCast(col_lo)));
        a.add(@as(c_int, @intCast(col_width)));
        a.add(@as(c_int, @intFromBool(do_zero)));
        a.add(@as(c_int, @intFromBool(do_discard)));
        const grid_x: u32 = @intCast((band_rows + rows_per_cta - 1) / rows_per_cta);
        try cuda.launch.launch(f, .{ .grid = .{ .x = grid_x }, .block = .{ .x = 256 } }, stream, &a);
    }

    /// V19 Combiner API: runs strip-tiled `down_64_ee_bt_v19 + upmix_256_v19` readout over a band `[row_lo .. row_lo + band_rows)`
    /// whose `H` and band-local `rinv[0..band_rows]` were already updated by `writebackMoeFoldColsV19` (`C=4` zero-Y_sum fusion).
    pub fn runBandReadoutFromHRinvV19(
        t: ThorHc,
        stream: cuda.Stream,
        h: u64,
        rinv_band: u64,
        scale: u64,
        down: cuda.qmmf.Weight,
        up: cuda.qmmf.Weight,
        n_down: usize,
        inj_out: u64,
        mixed: u64,
        xsm: u64,
        qout: QuantOut,
        row_lo: usize,
        band_rows: usize,
        scratch: u64,
    ) !void {
        if (band_rows == 0) return;
        const wd_fallback = scratch;
        const wu_fallback = wd_fallback + down_tile_bytes;
        const wd = try t.resolveWeight(stream, down, false, n_down, true, wd_fallback);
        const wu = try t.resolveWeight(stream, up, true, wt.wide, false, wu_fallback);
        const weights_cached = (wd != wd_fallback and wu != wu_fallback);
        const act_base = if (weights_cached) scratch else (wu_fallback + up_tile_bytes);
        const step: usize = t.v19_hc_strip;
        var b_off: usize = 0;
        while (b_off < band_rows) {
            const m = @min(step, band_rows - b_off);
            const r_abs = row_lo + b_off;
            const rinv_s = rinv_band + b_off * wt.streams * 4;
            try t.launchDownUpmixRinvQuant(stream, wd, wu, h, 0, rinv_s, scale, 0, 0, false, true, n_down, inj_out, mixed, xsm, qout, act_base, r_abs, m, 0);
            b_off += m;
        }
    }

    /// M1-v2 + v13-F3 + v15-P2b direct-RINV L2-resident strip pipeline (`GRAPH2` uniform S=640 `64s4` / `from_mx8_s4`, high-prio `hc_stream`).
    pub fn runPingPongQuant(
        t: ThorHc,
        stream: cuda.Stream,
        wb: WbMode,
        h: u64,
        scale: u64,
        down: cuda.qmmf.Weight,
        up: cuda.qmmf.Weight,
        n_down: usize,
        inj_out: u64,
        mixed: u64,
        xsm: u64,
        qout: QuantOut,
        rows: usize,
        scratch: u64,
    ) !void {
        if (rows == 0) return;
        const st = t.state.?;
        const use_i8 = st.i8_h_rows > 0;
        const wd_fallback = scratch;
        const wu_fallback = wd_fallback + down_tile_bytes;

        // V19 Cross-Stage L2-Resident 1-Stream `fused_wb_down_64_v19 -> upmix_256_v19` (opt-in TF_THOR_V19_HC_FUSED_WBDN=1):
        //   Uses BF16 pre-tiled W_down (4.25 MiB) for stream-linearity tcgen05 (0 MXFP8 quantizer warps, 1x H read,
        //   1x H write evict_last -> 100% L2-hot in upmix_256 -> alpha_H = 1.00x!) with full 1-stream CUDA Graph capture!
        if (t.v19_hc_fused_wbdn and !use_i8 and t.v19FusedWbSupported(wb)) {
            const step = t.v19_hc_strip;
            const br_tmp: u64 = if (wb == .moe_sum) (st.ensureV19BrTmp(step) orelse 0) else 0;
            if (wb != .moe_sum or br_tmp != 0) {
                const wd_bf16 = try t.resolveWeight(stream, down, false, n_down, false, wd_fallback);
                const wu = try t.resolveWeight(stream, up, true, wt.wide, false, wu_fallback);
                const weights_cached = (wd_bf16 != wd_fallback and wu != wu_fallback);
                const act_base = if (weights_cached) scratch else (wu_fallback + up_tile_bytes);
                const rinv0 = act_base + actBytes(@min(step, rows));
                if (rows <= step) {
                    try t.launchFusedWbDown64V19(stream, wb, h, rinv0, scale, wd_bf16, act_base, inj_out, br_tmp, n_down, 0, rows);
                    try t.launchUpmixRinvQuant(stream, wu, h, 0, rinv0, scale, mixed, xsm, qout, act_base, 0, rows, 0);
                    return;
                }
                if (t.graph2 and (cuda.graph.captureStatus(stream) catch .active) == .none) {
                    const v18_tag = graphV18Tag(t.v18_hc_bm64_moe, t.v18_hc_down_ee, t.v18_hc_upmix_opt);
                    const v19_tag = graphV19Tag(true, t.v19_hc_fast_sigmoid, t.v19_hc_bar_ticks);
                    const key = GraphKey.makeWithV19(stream, wb, t.lean, qout, false, false, 0, v18_tag, v19_tag, h, scale, wd_bf16, wu, n_down, inj_out, mixed, xsm, act_base, rows, step);
                    if (st.graphs.get(key)) |exec| {
                        try exec.launchOn(stream);
                        return;
                    }
                    if (st.graphs.count() >= t.v191_max_graphs) {
                        stream.synchronize() catch {};
                        var git = st.graphs.valueIterator();
                        while (git.next()) |exec| exec.deinit();
                        st.graphs.clearRetainingCapacity();
                    }
                    if (cuda.graph.beginCapture(stream, .thread_local)) |_| {
                        var ended = false;
                        errdefer if (!ended) {
                            if (cuda.graph.endCapture(stream)) |bad| {
                                var tmp = bad;
                                tmp.deinit();
                            } else |_| {}
                        };
                        try t.runV19FusedOneStreamBody(stream, wb, h, scale, wd_bf16, wu, n_down, inj_out, mixed, xsm, qout, act_base, rinv0, br_tmp, rows, step);
                        var g = try cuda.graph.endCapture(stream);
                        ended = true;
                        defer g.deinit();
                        if (instantiateGraph(g, false)) |exec| {
                            var owned = exec;
                            errdefer owned.deinit();
                            try st.graphs.put(st.gpa, key, owned);
                            try owned.launchOn(stream);
                            return;
                        } else |_| {}
                    } else |_| {}
                }
                try t.runV19FusedOneStreamBody(stream, wb, h, scale, wd_bf16, wu, n_down, inj_out, mixed, xsm, qout, act_base, rinv0, br_tmp, rows, step);
                return;
            }
        }

        const wd = try t.resolveWeight(stream, down, false, n_down, true, wd_fallback);
        const wu = try t.resolveWeight(stream, up, true, wt.wide, false, wu_fallback);
        const weights_cached = (wd != wd_fallback and wu != wu_fallback);
        const act_base = if (weights_cached) scratch else (wu_fallback + up_tile_bytes);
        if (use_i8 and (st.i8_h_rows != rows or !t.wbSupportsI8(wb))) return error.UnexpectedTensor;
        const h_isc: u64 = if (use_i8) h + i8ScaleOffsetBytes(st.i8_h_rows) else 0;
        const is_attn = isAttnHc(wb);
        const use_1read = v17OneReadApplies(t.v17_hc_1read, is_attn);
        const v18_bm64_here = t.v18_hc_bm64_moe and (wb != .moe16);
        const step = if ((use_1read or use_i8) and t.v17_hc_strip > 0)
            t.v17_hc_strip
        else if (v18_bm64_here)
            (if (t.v163_attn_strip > 0) t.v163_attn_strip else default_v163_attn_strip_rows)
        else
            effectiveStripForWb(t.pingpong_rows, t.v163_attn_strip, wb);
        const is_moe_bf16 = switch (wb) {
            .moe_sum => |ms| ms.moe_bf16,
            else => false,
        };
        const can_moe_bf16_mx8 = t.wb_moe_sum_bf16_rinv_mx8 != null and t.wb_moe_sum_bf16_shbf16_rinv_mx8 != null;
        const want_mx8 = (use_1read and (!is_moe_bf16 or can_moe_bf16_mx8)) or (t.v15_wb_mx8 and !is_moe_bf16 and !use_i8);
        const mx8_base: u64 = if (want_mx8) (st.ensureMx8Buf(step) orelse 0) else 0;
        const use_mx8 = (mx8_base != 0);
        const h_mx8_0: u64 = mx8_base;
        const h_sf_0: u64 = if (use_mx8) mx8_base + mx8SlotBytes(step) else 0;

        // Single strip (rows <= step): run directly on `stream` with zero cross-stream event overhead.
        if (rows <= step) {
            const rinv0 = act_base + actBytes(rows);
            try t.launchWbRinv(stream, wb, h, h_isc, rinv0, scale, h_mx8_0, h_sf_0, 0, rows, use_mx8);
            try t.launchDownUpmixRinvQuant(stream, wd, wu, h, h_isc, rinv0, scale, h_mx8_0, h_sf_0, use_mx8, is_attn or v18_bm64_here, n_down, inj_out, mixed, xsm, qout, act_base, 0, rows, 0);
            return;
        }

        const act_slot_bytes = actBytes(step);
        const rinv_slot_bytes = std.mem.alignForward(usize, step * wt.streams * 4, 256);
        const avail_scratch = if (weights_cached) scratchBytes(rows) else (actBytes(rows) + rows * wt.streams * 4);
        const can_double_buf = if (t.v161_l2fit)
            v161RingScratchBytes(step) <= avail_scratch
        else
            (2 * (act_slot_bytes + rinv_slot_bytes) <= avail_scratch);
        if (!t.two_stream or !can_double_buf) {
            const rinv0 = act_base + act_slot_bytes;
            var r0: usize = 0;
            while (r0 < rows) {
                const m = @min(step, rows - r0);
                try t.launchWbRinv(stream, wb, h, h_isc, rinv0, scale, h_mx8_0, h_sf_0, r0, m, use_mx8);
                try t.launchDownUpmixRinvQuant(stream, wd, wu, h, h_isc, rinv0, scale, h_mx8_0, h_sf_0, use_mx8, is_attn or v18_bm64_here, n_down, inj_out, mixed, xsm, qout, act_base, r0, m, 0);
                r0 += m;
            }
            return;
        }

        if (t.graph2 and (cuda.graph.captureStatus(stream) catch .active) == .none) {
            const down_tag = graphDownTagV17(t.v162_hc_down_fast, t.v163_down_bm64, t.v163_wb_reg48, t.v17_hc_discard_l2, use_1read, use_i8);
            const v18_tag = graphV18Tag(v18_bm64_here, t.v18_hc_down_ee, t.v18_hc_upmix_opt);
            const v19_tag = graphV19Tag(false, t.v19_hc_fast_sigmoid, t.v19_hc_bar_ticks);
            const key = GraphKey.makeWithV19(stream, wb, t.lean, qout, use_mx8, t.v161_l2fit, down_tag, v18_tag, v19_tag, h, scale, wd, wu, n_down, inj_out, mixed, xsm, act_base, rows, step);
            if (st.graphs.get(key)) |exec| {
                try exec.launchOn(stream);
                return;
            }
            if (st.graphs.count() >= t.v191_max_graphs) {
                stream.synchronize() catch {};
                var git = st.graphs.valueIterator();
                while (git.next()) |exec| exec.deinit();
                st.graphs.clearRetainingCapacity();
            }
            if (cuda.graph.beginCapture(stream, .thread_local)) |_| {
                var ended = false;
                errdefer if (!ended) {
                    if (cuda.graph.endCapture(stream)) |bad| {
                        var tmp = bad;
                        tmp.deinit();
                    } else |_| {}
                };
                try t.runTwoStreamBody(st, stream, wb, h, h_isc, scale, wd, wu, n_down, inj_out, mixed, xsm, qout, act_base, mx8_base, rows, step);
                var g = try cuda.graph.endCapture(stream);
                ended = true;
                defer g.deinit();
                if (instantiateGraph(g, st.hc_priority < 0)) |exec| {
                    var owned = exec;
                    errdefer owned.deinit();
                    try st.graphs.put(st.gpa, key, owned);
                    try owned.launchOn(stream);
                    return;
                } else |_| {}
            } else |_| {}
        }

        try t.runTwoStreamBody(st, stream, wb, h, h_isc, scale, wd, wu, n_down, inj_out, mixed, xsm, qout, act_base, mx8_base, rows, step);
    }

    /// M1-v2 direct-RINV L2-resident strip pipeline (`GRAPH2 S=640 M64_S2+U256`, -134.9 ms / 1.16x 40L MoE16, 0 diffs).
    /// Runs cached 2-stream CUDA Graph by default (0 host launch gaps, 10 MiB H_strip < 32 MiB L2); falls back cleanly
    /// to eager 2-stream (TF_THOR_HC_GRAPH=0) or 1-stream (TF_THOR_HC_2STREAM=0) or when outer capture is active.
    pub fn runPingPong(
        t: ThorHc,
        stream: cuda.Stream,
        wb: WbMode,
        h: u64,
        scale: u64,
        down: cuda.qmmf.Weight,
        up: cuda.qmmf.Weight,
        n_down: usize,
        inj_out: u64,
        mixed: u64,
        xsm: u64,
        rows: usize,
        scratch: u64,
    ) !void {
        return t.runPingPongQuant(stream, wb, h, scale, down, up, n_down, inj_out, mixed, xsm, .{}, rows, scratch);
    }

    pub const Prepared = struct {
        wd: u64,
        wu: u64,
        act_base: u64,
        use_fp8: bool,
    };

    /// Resolve/cache pre-tiled down and up weights once per layer before an L2-hot strip loop.
    pub fn prepare(t: ThorHc, stream: cuda.Stream, down: cuda.qmmf.Weight, up: cuda.qmmf.Weight, n_down: usize, scratch: u64) !Prepared {
        const use_fp8 = is_d8 and t.fp8_down and t.down_mx8 != null and
            ((down.mode == .mxfp8 and t.tile_mx8_fp8 != null) or (down.mode == .rht4 and t.tile_rht4_fp8 != null));
        const wd_fallback = scratch;
        const wu_fallback = wd_fallback + down_tile_bytes;
        const wd = try t.resolveWeight(stream, down, false, n_down, use_fp8, wd_fallback);
        const wu = try t.resolveWeight(stream, up, true, wt.wide, false, wu_fallback);
        const weights_cached = (wd != wd_fallback and wu != wu_fallback);
        const act_base = if (weights_cached) scratch else (wu_fallback + up_tile_bytes);
        return .{ .wd = wd, .wu = wu, .act_base = act_base, .use_fp8 = use_fp8 };
    }

    /// Launch down + upmix for one strip of `rows` rows using pre-resolved weights (zero HashMap lookups per strip).
    pub fn runPrepared(t: ThorHc, stream: cuda.Stream, p: Prepared, h: u64, pss: u64, scale: u64, n_down: usize, inj: u64, mixed: u64, xsm: u64, rows: usize) !void {
        const tiles: usize = (rows + 127) / 128;
        const rinv = p.act_base + actBytes(rows);
        const map = try streamsMap(t.enc, h, rows);
        var b: cuda.Args = .{};
        for ([_]u64{ h, pss, scale, p.wd, p.act_base, inj, rinv }) |v| b.add(v);
        b.add(@as(c_int, @intCast(rows)));
        b.add(wt.eps);
        b.add(@as(c_int, @intCast(n_down)));
        if (!is_d8) b.add(@as(c_int, slices));
        b.add(map);
        if (p.use_fp8) {
            if (t.down_mx8_1c != null and tiles > 10) {
                try cuda.launch.launch(t.down_mx8_1c.?, .{ .grid = .{ .x = @intCast(tiles) }, .block = .{ .x = down_threads }, .shared = down_mx8_1c_smem }, stream, &b);
            } else {
                try cuda.launch.launch(t.down_mx8.?, .{ .grid = .{ .x = @intCast(tiles * 2) }, .block = .{ .x = down_threads }, .shared = down_mx8_smem }, stream, &b);
            }
        } else if (is_d8 and t.down_s2 != null and tiles <= 10) {
            try cuda.launch.launch(t.down_s2.?, .{ .grid = .{ .x = @intCast(tiles * 2) }, .block = .{ .x = down_threads }, .shared = down_s2_smem }, stream, &b);
        } else {
            const down_grid: u32 = if (is_d8) @intCast(tiles) else @intCast(tiles * 2);
            try cuda.launch.launch(t.down, .{ .grid = .{ .x = down_grid }, .block = .{ .x = down_threads }, .shared = down_smem }, stream, &b);
        }
        var u: cuda.Args = .{};
        for ([_]u64{ p.act_base, p.wu, rinv, scale, mixed, xsm }) |v| u.add(v);
        u.add(@as(c_int, @intCast(rows)));
        u.add(map);
        try cuda.launch.launch(t.upmix, .{ .grid = .{ .x = @intCast(tiles * (wt.dims / db)) }, .block = .{ .x = up_threads }, .shared = up_smem }, stream, &u);
    }

    /// The read-out of `rows` rows of streams h (their write-back sums pss): mixed and its sums xsm, the inject gates
    /// inj (when the down weight has the inject rows: n_down > low); down / up = the lane's packed bf16 or mxfp8 weights.
    pub fn run(t: ThorHc, stream: cuda.Stream, h: u64, pss: u64, scale: u64, down: cuda.qmmf.Weight, up: cuda.qmmf.Weight, n_down: usize, inj: u64, mixed: u64, xsm: u64, rows: usize, scratch: u64) !void {
        const p = try t.prepare(stream, down, up, n_down, scratch);
        if (is_d8 and t.strip_rows > 0 and rows > t.strip_rows and (p.use_fp8 or t.down_s2 != null)) {
            const pss_row_bytes: usize = (wt.dims / 256) * wt.streams * 4;
            const n_strips = (rows + t.strip_rows - 1) / t.strip_rows;
            // Iterate strips in reverse order so the trailing strip just written to L2 by writeback stays L2-hot
            // across wb -> down -> upmix, and every earlier strip loads H_strip (<= 20 MiB) once into L2 for down -> upmix!
            var si = n_strips;
            while (si > 0) {
                si -= 1;
                const r0 = si * t.strip_rows;
                const m = @min(t.strip_rows, rows - r0);
                const h_s = h + r0 * wt.wide * 2;
                const pss_s = pss + r0 * pss_row_bytes;
                const inj_s = if (n_down > wt.low) inj + r0 * wt.streams * 2 else inj;
                const mixed_s = mixed + r0 * wt.dims * 2;
                const xsm_s = xsm + r0 * (wt.dims / 32) * 4;
                if (t.l2_pin) t.setL2Window(stream, h_s, m * wt.wide * 2);
                try t.runPrepared(stream, p, h_s, pss_s, scale, n_down, inj_s, mixed_s, xsm_s, m);
            }
            if (t.l2_pin) t.setL2Window(stream, 0, 0);
            return;
        }
        if (is_d8 and t.l2_pin and rows * wt.wide * 2 <= 24 << 20) t.setL2Window(stream, h, rows * wt.wide * 2);
        try t.runPrepared(stream, p, h, pss, scale, n_down, inj, mixed, xsm, rows);
        if (is_d8 and t.l2_pin and rows * wt.wide * 2 <= 24 << 20) t.setL2Window(stream, 0, 0);
    }
};

test "TF_THOR_HC: on by default, only 0 turns it off" {
    try std.testing.expect(wanted(null));
    try std.testing.expect(wanted("1"));
    try std.testing.expect(!wanted("0"));
}

test "TF_THOR_MOE_SLOTS: bf16 unless set, fp32 is the kill switch, anything else refused" {
    try std.testing.expectEqual(Slots.bf16, try slotsFrom(null));
    try std.testing.expectEqual(Slots.bf16, try slotsFrom("bf16"));
    try std.testing.expectEqual(Slots.fp32, try slotsFrom("fp32"));
    try std.testing.expectError(error.BadThorMoeSlots, slotsFrom("0"));
}

test "the read-out's slices are the lane path's; the scratch is the pass capacity's up rows" {
    if (!is_d8) {
        try std.testing.expectEqual(@as(u32, slices), cuda.qmmf.splitK(wt.low + wt.streams, wt.wide));
        try std.testing.expectEqual(@as(u32, slices), cuda.qmmf.splitK(wt.low, wt.wide));
    }
    const room = 7680 * wt.wide * 2; // Scratch.hc_up at the cc 11.0 pass size
    try std.testing.expect(ThorHc.takes(7680, room) and ThorHc.takes(min_rows, room));
    try std.testing.expect(!ThorHc.takes(min_rows - 1, room));
    try std.testing.expect(!ThorHc.takes(min_rows, min_rows * wt.wide * 2)); // a 256-row capacity: the lane path
    // Strip tiling defaults off (0); explicit env overrides round down to 128-row tiles.
    try std.testing.expectEqual(@as(usize, 0), stripRowsFrom(null));
    try std.testing.expectEqual(@as(usize, 0), stripRowsFrom("0"));
    try std.testing.expectEqual(@as(usize, 1024), stripRowsFrom("1024"));
    try std.testing.expectEqual(@as(usize, 1024), stripRowsFrom("1080"));
    try std.testing.expect(!optIn(null));
    try std.testing.expect(optIn("1"));
    try std.testing.expect(down_s2_smem + 1024 <= 227 * 1024);
    try std.testing.expect(down_mx8_smem + 1024 <= 227 * 1024);
    try std.testing.expect(down_mx8_1c_smem + 1024 <= 227 * 1024);
    try std.testing.expect(down_mx8_64_smem + 1024 <= 227 * 1024);
    try std.testing.expect(down_mx8_64_smem <= 155 * 1024);
    try std.testing.expectEqual(@as(usize, 128), v191MaxGraphsFrom(null));
    try std.testing.expectEqual(@as(usize, 128), v191MaxGraphsFrom("0"));
    try std.testing.expectEqual(@as(usize, 1024), v191MaxGraphsFrom("1"));
    try std.testing.expectEqual(@as(usize, 512), v191MaxGraphsFrom("512"));
    try std.testing.expectEqual(@as(usize, 4096), v191MaxGraphsFrom("99999"));
    try std.testing.expect(2 * (down_mx8_64_s2_smem + 1024) <= 228 * 1024);
    try std.testing.expect(2 * (down_mx8_64_s4_smem + 1024) <= 228 * 1024);
    try std.testing.expect(2 * (down_mx8_32_s2_smem + 1024) <= 228 * 1024);
    try std.testing.expect(2 * (up256_smem + 1024) <= 228 * 1024);
    try std.testing.expect(down_mx8_64_s2_smem <= 112 * 1024);
    try std.testing.expect(down_mx8_64_s4_smem <= 112 * 1024);
    try std.testing.expect(down_mx8_32_s2_smem <= 112 * 1024);
    try std.testing.expect(wb_down64_smem + 1024 <= 227 * 1024);
    try std.testing.expectEqual(@as(usize, 1280), default_strip_fuse_rows);
    try std.testing.expectEqual(@as(usize, 640), default_pingpong_rows);
    try std.testing.expectEqual(@as(usize, 640), pingPongRowsFrom(null));
    try std.testing.expectEqual(@as(usize, 0), pingPongRowsFrom("0"));
    try std.testing.expectEqual(@as(usize, 256), pingPongRowsFrom("128"));
    try std.testing.expectEqual(@as(usize, 256), pingPongRowsFrom("256"));
    try std.testing.expectEqual(@as(usize, 512), pingPongRowsFrom("512"));
    try std.testing.expectEqual(@as(usize, 640), pingPongRowsFrom("640"));
    try std.testing.expectEqual(@as(usize, 640), pingPongRowsFrom("700"));
    try std.testing.expectEqual(@as(usize, 768), pingPongRowsFrom("768"));
    try std.testing.expectEqual(@as(usize, 1280), pingPongRowsFrom("1280"));
    if (is_d8) {
        try std.testing.expectEqual(@as(usize, 320 * 1024), actBytes(default_pingpong_rows));
        try std.testing.expectEqual(@as(usize, 10 * 1024), default_pingpong_rows * wt.streams * 4);
        try std.testing.expectEqual(@as(usize, 8), wt.dims / db4);
        // v13 Track F3 (pruned to proven winners: M64_S2 + U256_RHT4/MX8; Sub-Layer A & F3-B Y8 deleted in W14):
        try std.testing.expect(v13MasterFlag("1", null));
        try std.testing.expect(v13MasterFlag(null, "1"));
        try std.testing.expect(!v13MasterFlag("0", "1"));
        try std.testing.expect(!v13MasterFlag(null, "0"));
        try std.testing.expect(!v13MasterFlag(null, null));
        try std.testing.expect(!optIn(null));
        try std.testing.expect(!optIn("0"));
        try std.testing.expect(optIn("1"));
        try std.testing.expectEqual(UpmixEmit.bf16, try upmixEmitFrom(null));
        try std.testing.expectEqual(UpmixEmit.rht4, try upmixEmitFrom("rht4"));
        try std.testing.expectEqual(UpmixEmit.dual_rht4, try upmixEmitFrom("dual_rht4"));
        try std.testing.expectEqual(UpmixEmit.mx8, try upmixEmitFrom("mx8"));
        try std.testing.expectEqual(UpmixEmit.dual_mx8, try upmixEmitFrom("dual_mx8"));
        try std.testing.expectError(error.BadThorHcUpmixEmit, upmixEmitFrom("invalid"));
        // Strip-aligned quant payload & 128x4 SfAtom scale offsets at r0 = 640 (5 tiles of 128 rows):
        try std.testing.expectEqual(@as(usize, 640 * 1024), qStripOffsetBytes(640, .rht4));
        try std.testing.expectEqual(@as(usize, 640 * 2048), qStripOffsetBytes(640, .mx8));
        try std.testing.expectEqual(@as(usize, 5 * 32 * 512), sfStripOffsetBytes(640, .rht4));
        try std.testing.expectEqual(@as(usize, 5 * 16 * 512), sfStripOffsetBytes(640, .mx8));
        const s0: cuda.Stream = .{ .d = undefined, .handle = null };
        const q_none: QuantOut = .{};
        const q_rht4: QuantOut = .{ .mode = .rht4, .out_q = 900, .out_sf = 950 };
        const k1 = GraphKey.make(s0, .{ .moe16 = .{ .inj_in = 1, .y = 2, .wts = 3, .sh = 4, .sh_bf16 = true } }, true, q_none, false, false, 10, 20, 30, 40, 260, 50, 60, 70, 80, 32768, 640);
        const k2 = GraphKey.make(s0, .{ .moe16 = .{ .inj_in = 1, .y = 2, .wts = 3, .sh = 4, .sh_bf16 = false } }, true, q_none, false, false, 10, 20, 30, 40, 260, 50, 60, 70, 80, 32768, 640);
        const k3 = GraphKey.make(s0, .{ .slices = .{ .br = 2, .inj_in = 1, .rs = 3, .world = 1, .zero = true, .br_bf16 = true } }, true, q_none, false, false, 10, 20, 30, 40, 260, 50, 60, 70, 80, 32768, 640);
        const k5 = GraphKey.make(s0, .{ .moe16 = .{ .inj_in = 1, .y = 2, .wts = 3, .sh = 4, .sh_bf16 = true } }, true, q_rht4, false, false, 10, 20, 30, 40, 260, 50, 60, 70, 80, 32768, 640);
        const k6 = GraphKey.make(s0, .{ .moe16 = .{ .inj_in = 1, .y = 2, .wts = 3, .sh = 4, .sh_bf16 = true } }, true, q_rht4, true, false, 10, 20, 30, 40, 260, 50, 60, 70, 80, 32768, 640);
        try std.testing.expect(!std.meta.eql(k1, k2));
        try std.testing.expect(!std.meta.eql(k1, k3));
        try std.testing.expect(!std.meta.eql(k1, k5));
        try std.testing.expect(!std.meta.eql(k5, k6));
        try std.testing.expectEqual(@as(u8, 6), k1.flags); // has_inj_out(4) | sh_bf16(2)
        try std.testing.expectEqual(@as(u8, 4), k2.flags);
        try std.testing.expectEqual(@as(u8, 22), k5.flags); // rht4(16) | has_inj_out(4) | sh_bf16(2)
        try std.testing.expectEqual(@as(u8, 30), k6.flags); // rht4(16) | use_mx8(8) | has_inj_out(4) | sh_bf16(2)
        // v14 Track P3: 2-CTA/SM full-wave MXFP8 down selection across S ∈ {512, 640, 1024, 1280, 2048} (>=20 CTAs, 0% idle SMs!).
        try std.testing.expectEqual(DownVariant.auto, try downVariantFrom(null));
        try std.testing.expectEqual(DownVariant.auto, try downVariantFrom("auto"));
        try std.testing.expectEqual(DownVariant.s64_2, try downVariantFrom("64s2"));
        try std.testing.expectEqual(DownVariant.s64_4, try downVariantFrom("64s4"));
        try std.testing.expectEqual(DownVariant.s32_2, try downVariantFrom("32s2"));
        try std.testing.expectEqual(DownVariant.s128_2, try downVariantFrom("128s2"));
        try std.testing.expectError(error.BadThorHcDownVariant, downVariantFrom("bad"));
        for ([_]usize{ 4, 5, 8, 10, 16 }) |t128| {
            const v = selectDownVariant(t128, .auto, true, true, true, true);
            const ctas = downGridCtas(t128, v);
            try std.testing.expect(ctas >= 32); // 0% idle SMs on 20-SM Thor; S=640 -> 40 CTAs = 1.000 exact 2/SM wave!
            try std.testing.expect(v != .s128_2); // never regresses to 1-CTA/SM down_mx8_rinv
        }
        try std.testing.expectEqual(DownVariant.s64_4, selectDownVariant(4, .auto, true, true, true, true));
        try std.testing.expectEqual(@as(usize, 32), downGridCtas(4, .s64_4));
        try std.testing.expectEqual(DownVariant.s64_4, selectDownVariant(5, .auto, true, true, true, true));
        try std.testing.expectEqual(@as(usize, 40), downGridCtas(5, .s64_4));
        try std.testing.expectEqual(DownVariant.s64_2, selectDownVariant(8, .auto, true, true, true, true));
        try std.testing.expectEqual(@as(usize, 32), downGridCtas(8, .s64_2));
        try std.testing.expectEqual(DownVariant.s64_2, selectDownVariant(10, .auto, true, true, true, true));
        try std.testing.expectEqual(@as(usize, 40), downGridCtas(10, .s64_2));
    }
    comptime {
        _ = &ThorHc.load;
        _ = &ThorHc.unload;
        _ = &ThorHc.canPingPong;
        _ = &ThorHc.runPingPong;
        _ = &ThorHc.runPingPongQuant;
    }
}

test "V14-P3/W15D uniform WB_STRIP=640 (64s4) defaults and GRAPH2 priority launch ABI" {
    const t = std.testing;
    try t.expect(graph2Wanted(true, true, null));
    try t.expect(graph2Wanted(true, true, "1"));
    try t.expect(!graph2Wanted(true, true, "0"));
    try t.expect(!graph2Wanted(true, false, null));
    try t.expect(!graph2Wanted(false, true, null));
    try t.expectEqual(@as(usize, 640), default_pingpong_rows);
    try t.expectEqual(@as(usize, 640), pingPongRowsFrom(null));
    try t.expectEqual(@as(usize, 0), pingPongRowsFrom("0"));
    try t.expectEqual(@as(usize, 512), pingPongRowsFrom("512"));
    try t.expectEqual(DownVariant.auto, try downVariantFrom(null));
    try t.expectEqual(DownVariant.s64_4, selectDownVariant(5, .auto, true, true, true, true));
    try t.expectEqual(@as(usize, 40), downGridCtas(5, .s64_4));
    try t.expect(down_mx8_64_s4_smem <= 112 * 1024);

    // CU_LAUNCH_ATTRIBUTE_PRIORITY + CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY ABI sanity for GRAPH2 preemption.
    try t.expectEqual(@as(c_uint, 8), @intFromEnum(cuda.abi.LaunchAttributeId.priority));
    try t.expectEqual(@as(u64, 8), graph_instantiate_use_node_priority);
}

test "V15-P2b direct-MXFP8 emit geometry, L2 slot sizing, and env gating" {
    const t = std.testing;
    try t.expectEqual(@as(u32, 192), down_from_mx8_s4_threads);
    try t.expectEqual(@as(u32, 89176), down_from_mx8_s4_smem);
    try t.expect(2 * (down_from_mx8_s4_smem + 1024) <= 228 * 1024);
    try t.expect(v15WbMx8Wanted("1", null));
    try t.expect(v15WbMx8Wanted(null, "1"));
    try t.expect(!v15WbMx8Wanted("0", "1"));
    try t.expect(!v15WbMx8Wanted(null, null));
    if (is_d8) {
        try t.expectEqual(@as(usize, 640 * 8192), mx8SlotBytes(640));
        try t.expectEqual(@as(usize, 5 * 64 * 512), sfSlotBytes(640));
        try t.expectEqual(@as(usize, 3 * 64 * 512), sfSlotBytes(300));
        try t.expect(mx8SlotBytes(640) + sfSlotBytes(640) <= 6 * 1024 * 1024);
    }
}

test "V15.1 GraphKey separates moe_sum FP32 vs BF16 modes cleanly" {
    const t = std.testing;
    const stream: cuda.Stream = .{ .d = undefined, .handle = null };
    const k_f32 = GraphKey.make(stream, .{ .moe_sum = .{ .inj_in = 1, .moe_f32 = 2, .wts = 3, .sh = 4, .sh_bf16 = true, .moe_bf16 = false } }, true, .{}, false, false, 10, 20, 30, 40, 260, 50, 60, 70, 80, 32591, 640);
    const k_bf16 = GraphKey.make(stream, .{ .moe_sum = .{ .inj_in = 1, .moe_f32 = 2, .wts = 3, .sh = 4, .sh_bf16 = true, .moe_bf16 = true } }, true, .{}, false, false, 10, 20, 30, 40, 260, 50, 60, 70, 80, 32591, 640);
    try t.expectEqual(@as(u8, 3), k_f32.wb_tag);
    try t.expectEqual(@as(u8, 4), k_bf16.wb_tag);
    try t.expect(!std.meta.eql(k_f32, k_bf16));
}

test "V16.1 HC L2-fit env parsing, alignment clamping, OFF invariance, 3-slot ring indexing, and scratch sizing" {
    const t = std.testing;
    // 1. Opt-in flag defaults strictly OFF; only explicit "1" enables it.
    try t.expect(!optIn(null));
    try t.expect(!optIn("0"));
    try t.expect(optIn("1"));
    try t.expectEqual(@as(usize, 384), default_v161_l2fit_rows);
    try t.expectEqual(@as(usize, 3), v161_ring_slots);

    // 2. TF_THOR_V161_HC_STRIP parsing, 128-row alignment rounding, and [256, 640] clamping.
    try t.expectEqual(@as(usize, 384), v161L2FitStripFrom(null));
    try t.expectEqual(@as(usize, 384), v161L2FitStripFrom("0"));
    try t.expectEqual(@as(usize, 384), v161L2FitStripFrom("invalid"));
    try t.expectEqual(@as(usize, 256), v161L2FitStripFrom("128"));
    try t.expectEqual(@as(usize, 256), v161L2FitStripFrom("200"));
    try t.expectEqual(@as(usize, 256), v161L2FitStripFrom("256"));
    try t.expectEqual(@as(usize, 256), v161L2FitStripFrom("300"));
    try t.expectEqual(@as(usize, 384), v161L2FitStripFrom("384"));
    try t.expectEqual(@as(usize, 384), v161L2FitStripFrom("450"));
    try t.expectEqual(@as(usize, 512), v161L2FitStripFrom("512"));
    try t.expectEqual(@as(usize, 512), v161L2FitStripFrom("600"));
    try t.expectEqual(@as(usize, 640), v161L2FitStripFrom("640"));
    try t.expectEqual(@as(usize, 640), v161L2FitStripFrom("768"));
    try t.expectEqual(@as(usize, 640), v161L2FitStripFrom("1280"));

    // 3. Strict OFF invariance: when l2fit=false, TF_THOR_V161_HC_STRIP is completely ignored.
    try t.expectEqual(@as(usize, 640), effectivePingPongRows(false, null, null));
    try t.expectEqual(@as(usize, 640), effectivePingPongRows(false, null, "256"));
    try t.expectEqual(@as(usize, 640), effectivePingPongRows(false, null, "384"));
    try t.expectEqual(@as(usize, 512), effectivePingPongRows(false, "512", "256"));
    try t.expectEqual(@as(usize, 0), effectivePingPongRows(false, "0", "384"));

    // 4. ON mode: defaults to 384, sweeps 256/384/512/640 cleanly, honors TF_THOR_HC_WB_STRIP=0 kill switch.
    try t.expectEqual(@as(usize, 384), effectivePingPongRows(true, null, null));
    try t.expectEqual(@as(usize, 384), effectivePingPongRows(true, "640", null));
    try t.expectEqual(@as(usize, 256), effectivePingPongRows(true, null, "256"));
    try t.expectEqual(@as(usize, 384), effectivePingPongRows(true, null, "384"));
    try t.expectEqual(@as(usize, 512), effectivePingPongRows(true, null, "512"));
    try t.expectEqual(@as(usize, 640), effectivePingPongRows(true, null, "640"));
    try t.expectEqual(@as(usize, 0), effectivePingPongRows(true, "0", "384"));

    // 5. Decoupled ev_down 3-slot ring indexing & zero-collision invariants across 128 strips.
    try t.expectEqual(@as(?usize, null), v161DownWaitSlot(0));
    try t.expectEqual(@as(?usize, null), v161DownWaitSlot(1));
    var s: usize = 0;
    while (s < 128) : (s += 1) {
        const slot = v161RingSlot(s);
        try t.expectEqual(s % 3, slot);
        try t.expectEqual(s & 1, v161Mx8Slot(s));
        if (s >= 2) {
            const w = v161DownWaitSlot(s).?;
            try t.expectEqual((s - 2) % 3, w);
            // Strip s writes rinv[s%3], while upmix(s-2) reads rinv[(s-2)%3] and down(s-1) waits on rinv[(s-1)%3]: all 3 distinct!
            try t.expect(slot != w);
            try t.expect(slot != v161RingSlot(s - 1));
            try t.expect(w != v161RingSlot(s - 1));
            // Strip s reuses h_mx8[s&1] == h_mx8[(s-2)&1] strictly after ev_down[w] proves down(s-2) finished!
            try t.expectEqual(v161Mx8Slot(s - 2), v161Mx8Slot(s));
        }
    }

    // 6. Scratch sizing & uncached fit bounds for every L2-fit strip height (both 35B and 80B/122B shapes).
    for ([_]usize{ 256, 384, 512, 640 }) |step| {
        try t.expectEqual(@as(usize, 0), step & 127);
        const need = v161RingScratchBytes(step);
        // Fits inside even uncached scratch for ANY multi-strip call (rows >= step + 1) and inside cached scratchBytes!
        try t.expect(need <= actBytes(step + 1) + (step + 1) * wt.streams * 4);
        try t.expect(need <= scratchBytes(step + 1));
        try t.expect(need <= scratchBytes(32768));
        // Smaller than legacy 2-slot (2*act + 2*rinv) footprint at every step!
        const legacy_2slot = 2 * (actBytes(step) + std.mem.alignForward(usize, step * wt.streams * 4, 256));
        try t.expect(need < legacy_2slot);
    }

    if (is_d8) {
        // Exact 35B (d8) scratch sizes (1x L2-hot act + 3x rinv) and 64s4 CTA geometry for 256/384/512/640.
        try t.expectEqual(@as(usize, 140 * 1024), v161RingScratchBytes(256));
        try t.expectEqual(@as(usize, 210 * 1024), v161RingScratchBytes(384));
        try t.expectEqual(@as(usize, 280 * 1024), v161RingScratchBytes(512));
        try t.expectEqual(@as(usize, 350 * 1024), v161RingScratchBytes(640));
        try t.expectEqual(DownVariant.s64_4, selectDownVariant(2, .auto, true, true, true, true));
        try t.expectEqual(DownVariant.s64_4, selectDownVariant(3, .auto, true, true, true, true));
        try t.expectEqual(@as(usize, 16), downGridCtas(2, .s64_4));
        try t.expectEqual(@as(usize, 24), downGridCtas(3, .s64_4));
        // L2-fit H_strip + MX8 slot sizing check: 384 -> 6 MiB H, 3 MiB H_MX8; 256 -> 4 MiB H, 2 MiB H_MX8.
        try t.expectEqual(@as(usize, 6 * 1024 * 1024), 384 * wt.wide * 2);
        try t.expectEqual(@as(usize, 4 * 1024 * 1024), 256 * wt.wide * 2);
        try t.expectEqual(@as(usize, 3 * 1024 * 1024), mx8SlotBytes(384));
        try t.expectEqual(@as(usize, 2 * 1024 * 1024), mx8SlotBytes(256));
        try t.expectEqual(@as(usize, 3 * 64 * 512), sfSlotBytes(384));
        try t.expectEqual(@as(usize, 2 * 64 * 512), sfSlotBytes(256));
        // GraphKey cleanly separates l2fit=false vs l2fit=true at identical step=640, and separates 384 vs 256.
        const stream: cuda.Stream = .{ .d = undefined, .handle = null };
        const q_rht4: QuantOut = .{ .mode = .rht4, .out_q = 900, .out_sf = 950 };
        const k_off_640 = GraphKey.make(stream, .{ .moe16 = .{ .inj_in = 1, .y = 2, .wts = 3, .sh = 4, .sh_bf16 = true } }, true, q_rht4, false, false, 10, 20, 30, 40, 260, 50, 60, 70, 80, 32768, 640);
        const k_on_640 = GraphKey.make(stream, .{ .moe16 = .{ .inj_in = 1, .y = 2, .wts = 3, .sh = 4, .sh_bf16 = true } }, true, q_rht4, false, true, 10, 20, 30, 40, 260, 50, 60, 70, 80, 32768, 640);
        const k_on_384 = GraphKey.make(stream, .{ .moe16 = .{ .inj_in = 1, .y = 2, .wts = 3, .sh = 4, .sh_bf16 = true } }, true, q_rht4, false, true, 10, 20, 30, 40, 260, 50, 60, 70, 80, 32768, 384);
        const k_on_256 = GraphKey.make(stream, .{ .moe16 = .{ .inj_in = 1, .y = 2, .wts = 3, .sh = 4, .sh_bf16 = true } }, true, q_rht4, false, true, 10, 20, 30, 40, 260, 50, 60, 70, 80, 32768, 256);
        try t.expect(!std.meta.eql(k_off_640, k_on_640));
        try t.expect(!std.meta.eql(k_on_640, k_on_384));
        try t.expect(!std.meta.eql(k_on_384, k_on_256));
        try t.expectEqual(@as(u8, 22), k_off_640.flags);
        try t.expectEqual(@as(u8, 22 | 0x80), k_on_640.flags);
    }
}

test "V16.2 HC down_mx8_32_1c_rinv (TF_THOR_V162_HC_DOWN_FAST=1): SMEM/grid/selector, GraphKey separation & OFF invariance" {
    const t = std.testing;
    // 1. SMEM & thread ABI match thor_hc_d8.cuh F32_* constants exactly and fit 1 CTA/SM <= 227 KiB.
    try t.expectEqual(@as(u32, 608), down_mx8_32_1c_threads);
    try t.expectEqual(@as(u32, 201328), down_mx8_32_1c_smem);
    try t.expect(down_mx8_32_1c_smem + 1024 <= 227 * 1024);

    // 2. Variant parsing & CTA grid counts (S=640 -> tiles128=5 -> 20 CTAs = 1.000 exact Thor wave!).
    try t.expectEqual(DownVariant.s32_1c, try downVariantFrom("32_1c"));
    try t.expectEqual(DownVariant.s32_1c, try downVariantFrom("s32_1c"));
    try t.expectEqual(DownVariant.s32_1c, try downVariantFrom("321c"));
    try t.expectEqual(@as(usize, 20), downGridCtas(5, .s32_1c));
    try t.expectEqual(@as(usize, 16), downGridCtas(4, .s32_1c));
    try t.expectEqual(@as(usize, 12), downGridCtas(3, .s32_1c));
    try t.expectEqual(@as(usize, 40), downGridCtas(10, .s32_1c));

    // 3. Strict OFF invariance: when fast_on=false, selectDownVariantV162 is bit-identical to selectDownVariant.
    for ([_]usize{ 2, 3, 4, 5, 6, 8, 10, 16 }) |t128| {
        const base = selectDownVariant(t128, .auto, true, true, true, true);
        const off = selectDownVariantV162(t128, .auto, false, true, true, true, true, true);
        try t.expectEqual(base, off);
    }
    // When fast_on=true and kernel is loaded, auto selects .s32_1c; explicit override (e.g. .s64_4) still wins!
    try t.expectEqual(DownVariant.s32_1c, selectDownVariantV162(5, .auto, true, true, true, true, true, true));
    try t.expectEqual(DownVariant.s32_1c, selectDownVariantV162(3, .auto, true, true, true, true, true, true));
    try t.expectEqual(DownVariant.s64_4, selectDownVariantV162(5, .s64_4, true, true, true, true, true, true));
    // Missing kernel cleanly falls back to baseline 64s4.
    try t.expectEqual(DownVariant.s64_4, selectDownVariantV162(5, .auto, true, false, true, true, true, true));

    // 4. GraphKey separates fast_on=false vs fast_on=true without disturbing existing flags bits.
    const stream: cuda.Stream = .{ .d = undefined, .handle = null };
    const q_rht4: QuantOut = .{ .mode = .rht4, .out_q = 900, .out_sf = 950 };
    const k_off = GraphKey.makeWithDown(stream, .{ .moe16 = .{ .inj_in = 1, .y = 2, .wts = 3, .sh = 4, .sh_bf16 = true } }, true, q_rht4, false, false, 0, 10, 20, 30, 40, wt.low + 4, 50, 60, 70, 80, 32768, 640);
    const k_on = GraphKey.makeWithDown(stream, .{ .moe16 = .{ .inj_in = 1, .y = 2, .wts = 3, .sh = 4, .sh_bf16 = true } }, true, q_rht4, false, false, 1, 10, 20, 30, 40, wt.low + 4, 50, 60, 70, 80, 32768, 640);
    try t.expect(!std.meta.eql(k_off, k_on));
    try t.expectEqual(@as(u8, 22), k_off.flags);
    try t.expectEqual(@as(u8, 22), k_on.flags);
    try t.expectEqual(@as(u8, 0), k_off.down_tag);
    try t.expectEqual(@as(u8, 1), k_on.down_tag);
}

test "V16.3 L3 HC BM64 1-CTA K128 down, asymmetric S_attn=1280, split-wave wb_moe16 <=48-reg, scratch sizing & OFF invariance" {
    const t = std.testing;

    // 1. SMEM & thread ABI match thor_hc_d8.cuh F64_* constants exactly and fit 1 CTA/SM <= 226 KiB (<= 227 KiB opt-in).
    try t.expectEqual(@as(u32, 640), down_mx8_64_1c_threads);
    try t.expectEqual(@as(u32, 225904), down_mx8_64_1c_smem);
    try t.expect(down_mx8_64_1c_smem <= 226 * 1024);
    try t.expect(down_mx8_64_1c_smem + 1024 <= 227 * 1024);

    // 2. Variant parsing & CTA grid counts: S_attn=1280 -> tiles128=10 -> 20 CTAs (1.000 exact Thor 1/SM wave!); S_moe=640 -> 10 CTAs.
    try t.expectEqual(DownVariant.s64_1c, try downVariantFrom("64_1c"));
    try t.expectEqual(DownVariant.s64_1c, try downVariantFrom("s64_1c"));
    try t.expectEqual(DownVariant.s64_1c, try downVariantFrom("641c"));
    try t.expectEqual(@as(usize, 20), downGridCtas(10, .s64_1c));
    try t.expectEqual(@as(usize, 10), downGridCtas(5, .s64_1c));
    try t.expectEqual(@as(usize, 12), downGridCtas(6, .s64_1c));
    try t.expectEqual(@as(usize, 16), downGridCtas(8, .s64_1c));

    // 3. Opt-in env parsing & strict OFF invariance (all default OFF when unset).
    try t.expectEqual(DownBm64Mode.off, try v163DownBm64From(null, null));
    try t.expectEqual(DownBm64Mode.off, try v163DownBm64From("0", "1"));
    try t.expectEqual(DownBm64Mode.off, try v163DownBm64From("off", "1"));
    try t.expectEqual(DownBm64Mode.attn, try v163DownBm64From("attn", null));
    try t.expectEqual(DownBm64Mode.attn, try v163DownBm64From("attn", "1"));
    try t.expectEqual(DownBm64Mode.both, try v163DownBm64From("1", null));
    try t.expectEqual(DownBm64Mode.both, try v163DownBm64From("both", null));
    try t.expectEqual(DownBm64Mode.both, try v163DownBm64From(null, "1"));
    try t.expectError(error.BadThorHcDownBm64, v163DownBm64From("bogus", null));

    try t.expectEqual(@as(usize, 0), v163AttnStripFrom(null, null));
    try t.expectEqual(@as(usize, 1280), v163AttnStripFrom(null, "1"));
    try t.expectEqual(@as(usize, 0), v163AttnStripFrom("0", "1"));
    try t.expectEqual(@as(usize, 1280), v163AttnStripFrom("1280", null));
    try t.expectEqual(@as(usize, 1024), v163AttnStripFrom("1080", null));
    try t.expectEqual(@as(usize, 256), v163AttnStripFrom("128", null));
    try t.expectEqual(@as(usize, 2048), v163AttnStripFrom("4096", null));

    try t.expect(!v163WbReg48Wanted(null, null));
    try t.expect(v163WbReg48Wanted("1", null));
    try t.expect(v163WbReg48Wanted(null, "1"));
    try t.expect(!v163WbReg48Wanted("0", "1"));

    // 4. Asymmetric strip dispatch: applies S_attn=1280 ONLY to non-MoE HC-Attn (slices/mode0), keeps HC-MoE at 640.
    const wb_slices: WbMode = .{ .slices = .{ .br = 2, .inj_in = 1, .rs = 3, .world = 1, .zero = true, .br_bf16 = true } };
    const wb_mode0: WbMode = .mode0;
    const wb_moe16: WbMode = .{ .moe16 = .{ .inj_in = 1, .y = 2, .wts = 3, .sh = 4, .sh_bf16 = true } };
    const wb_moe_sum: WbMode = .{ .moe_sum = .{ .inj_in = 1, .moe_f32 = 2, .wts = 3, .sh = 4, .sh_bf16 = true, .moe_bf16 = true } };
    try t.expect(isAttnHc(wb_slices));
    try t.expect(isAttnHc(wb_mode0));
    try t.expect(!isAttnHc(wb_moe16));
    try t.expect(!isAttnHc(wb_moe_sum));
    // Default OFF (attn_strip=0): strictly invariant across all WbModes.
    try t.expectEqual(@as(usize, 640), effectiveStripForWb(640, 0, wb_slices));
    try t.expectEqual(@as(usize, 640), effectiveStripForWb(640, 0, wb_moe16));
    // Asymmetric ON (attn_strip=1280): slices/mode0 -> 1280, moe16/moe_sum -> 640; base_step=0 kill switch still wins.
    try t.expectEqual(@as(usize, 1280), effectiveStripForWb(640, 1280, wb_slices));
    try t.expectEqual(@as(usize, 1280), effectiveStripForWb(640, 1280, wb_mode0));
    try t.expectEqual(@as(usize, 640), effectiveStripForWb(640, 1280, wb_moe16));
    try t.expectEqual(@as(usize, 640), effectiveStripForWb(640, 1280, wb_moe_sum));
    try t.expectEqual(@as(usize, 0), effectiveStripForWb(0, 1280, wb_slices));

    // 5. Selector behavior: OFF invariance, attn-only vs both, explicit override, missing-kernel fallback.
    for ([_]usize{ 3, 4, 5, 6, 8, 10, 16 }) |t128| {
        const v162_off = selectDownVariantV162(t128, .auto, false, true, true, true, true, true);
        const v163_off = selectDownVariantV163(t128, .auto, true, .off, false, true, true, true, true, true, true);
        try t.expectEqual(v162_off, v163_off);
        const v162_on = selectDownVariantV162(t128, .auto, true, true, true, true, true, true);
        const v163_v162 = selectDownVariantV163(t128, .auto, false, .off, true, true, true, true, true, true, true);
        try t.expectEqual(v162_on, v163_v162);
    }
    // `attn` mode: HC-Attn -> 64_1c (20 CTAs @ 1280); HC-MoE -> 32_1c when v162=true, else baseline 64s4 @ 640!
    try t.expectEqual(DownVariant.s64_1c, selectDownVariantV163(10, .auto, true, .attn, true, true, true, true, true, true, true));
    try t.expectEqual(DownVariant.s32_1c, selectDownVariantV163(5, .auto, false, .attn, true, true, true, true, true, true, true));
    try t.expectEqual(DownVariant.s64_4, selectDownVariantV163(5, .auto, false, .attn, false, true, true, true, true, true, true));
    // `both` mode: BOTH HC-Attn and HC-MoE -> 64_1c!
    try t.expectEqual(DownVariant.s64_1c, selectDownVariantV163(10, .auto, true, .both, true, true, true, true, true, true, true));
    try t.expectEqual(DownVariant.s64_1c, selectDownVariantV163(5, .auto, false, .both, true, true, true, true, true, true, true));
    // Explicit override still wins, and missing 64_1c symbol falls back cleanly to V16.2/baseline.
    try t.expectEqual(DownVariant.s32_1c, selectDownVariantV163(10, .s32_1c, true, .both, true, true, true, true, true, true, true));
    try t.expectEqual(DownVariant.s64_4, selectDownVariantV163(5, .s64_4, true, .both, true, true, true, true, true, true, true));
    try t.expectEqual(DownVariant.s32_1c, selectDownVariantV163(10, .auto, true, .both, true, false, true, true, true, true, true));
    try t.expectEqual(DownVariant.s64_2, selectDownVariantV163(10, .auto, true, .both, false, false, true, true, true, true, true));

    // 6. Scratch buffer capacity verification for S_attn=1280 (and max clamp 2048):
    //    2-slot double-buffered `act + rinv` AND 3-slot L2-fit ring fit strictly inside `scratchBytes(rows)` for ANY `rows >= 256`!
    for ([_]usize{ 1280, 2048 }) |step| {
        try t.expectEqual(@as(usize, 0), step & 127);
        const two_slot = 2 * (actBytes(step) + std.mem.alignForward(usize, step * wt.streams * 4, 256));
        try t.expect(two_slot <= scratchBytes(min_rows));
        try t.expect(two_slot <= scratchBytes(32768));
        try t.expect(v161RingScratchBytes(step) <= scratchBytes(min_rows));
        try t.expect(v161RingScratchBytes(step) <= actBytes(step + 1) + (step + 1) * wt.streams * 4);
    }
    if (is_d8) {
        // Exact 35B S_attn=1280 sizes: 2*(640 KiB + 20 KiB) = 1,351,680 B (1.29 MiB << 8.25 MiB cached scratch!),
        // and H_strip (20.0 MiB) + BR_bf16 (5.0 MiB) = 25.0 MiB (26.21 MB) < 32 MiB Thor L2!
        try t.expectEqual(@as(usize, 640 * 1024), actBytes(1280));
        try t.expectEqual(@as(usize, 20 * 1024), std.mem.alignForward(usize, 1280 * wt.streams * 4, 256));
        try t.expectEqual(@as(usize, 1351680), 2 * (actBytes(1280) + std.mem.alignForward(usize, 1280 * wt.streams * 4, 256)));
        try t.expectEqual(@as(usize, 20 * 1024 * 1024), 1280 * wt.wide * 2);
        try t.expectEqual(@as(usize, 5 * 1024 * 1024), 1280 * wt.dims * 2);
        try t.expect(1280 * wt.wide * 2 + 1280 * wt.dims * 2 < 32 * 1024 * 1024);
    }

    // 7. GraphKey & down_tag separation across V16.2/V16.3 modes and asymmetric strip sizes.
    try t.expectEqual(@as(u8, 0), graphDownTag(false, .off, false));
    try t.expectEqual(@as(u8, 1), graphDownTag(true, .off, false));
    try t.expectEqual(@as(u8, 2), graphDownTag(false, .attn, false));
    try t.expectEqual(@as(u8, 4), graphDownTag(false, .both, false));
    try t.expectEqual(@as(u8, 8), graphDownTag(false, .off, true));
    try t.expectEqual(@as(u8, 13), graphDownTag(true, .both, true));
    const stream: cuda.Stream = .{ .d = undefined, .handle = null };
    const q_rht4: QuantOut = .{ .mode = .rht4, .out_q = 900, .out_sf = 950 };
    const k_v162_attn = GraphKey.makeWithDown(stream, wb_slices, true, q_rht4, false, false, graphDownTag(true, .off, false), 10, 20, 30, 40, wt.low + 4, 50, 60, 70, 80, 32768, 640);
    const k_v163_attn = GraphKey.makeWithDown(stream, wb_slices, true, q_rht4, false, false, graphDownTag(true, .both, true), 10, 20, 30, 40, wt.low + 4, 50, 60, 70, 80, 32768, 1280);
    const k_v162_moe = GraphKey.makeWithDown(stream, wb_moe16, true, q_rht4, false, false, graphDownTag(true, .off, false), 10, 20, 30, 40, wt.low + 4, 50, 60, 70, 80, 32768, 640);
    const k_v163_moe = GraphKey.makeWithDown(stream, wb_moe16, true, q_rht4, false, false, graphDownTag(true, .both, true), 10, 20, 30, 40, wt.low + 4, 50, 60, 70, 80, 32768, 640);
    try t.expect(!std.meta.eql(k_v162_attn, k_v163_attn));
    try t.expect(!std.meta.eql(k_v162_moe, k_v163_moe));
    try t.expect(!std.meta.eql(k_v163_attn, k_v163_moe));
}

test "V17-B2/B3/B4 HC discard.global.L2, 1-read direct-MXFP8, and Tier-2 PF_I8_H layout & GraphKey separation" {
    const t = std.testing;
    // OFF invariance: all V17 bits clear when flags are false.
    const base_tag = graphDownTag(true, .both, true);
    try t.expectEqual(base_tag, graphDownTagV17(true, .both, true, false, false, false));
    // Bit separation across V17 flags (disc=16, 1read=32, i8=64).
    const t_disc = graphDownTagV17(true, .both, true, true, false, false);
    const t_1r = graphDownTagV17(true, .both, true, true, true, false);
    const t_i8 = graphDownTagV17(true, .both, true, true, true, true);
    try t.expect(t_disc != base_tag);
    try t.expect(t_1r != t_disc);
    try t.expect(t_i8 != t_1r);
    try t.expectEqual(@as(u8, 64), t_i8 ^ t_1r);

    // V17OneReadMode parsing & selective attn/moe gating.
    try t.expectEqual(V17OneReadMode.off, v17OneReadModeFrom(null));
    try t.expectEqual(V17OneReadMode.off, v17OneReadModeFrom("0"));
    try t.expectEqual(V17OneReadMode.both, v17OneReadModeFrom("1"));
    try t.expectEqual(V17OneReadMode.both, v17OneReadModeFrom("both"));
    try t.expectEqual(V17OneReadMode.attn, v17OneReadModeFrom("attn"));
    try t.expectEqual(V17OneReadMode.moe, v17OneReadModeFrom("moe"));
    try t.expect(!v17OneReadApplies(.off, true) and !v17OneReadApplies(.off, false));
    try t.expect(v17OneReadApplies(.both, true) and v17OneReadApplies(.both, false));
    try t.expect(v17OneReadApplies(.attn, true) and !v17OneReadApplies(.attn, false));
    try t.expect(!v17OneReadApplies(.moe, true) and v17OneReadApplies(.moe, false));

    // Strip override parsing & alignment clamping.
    try t.expectEqual(@as(usize, 0), v17HcStripFrom(null));
    try t.expectEqual(@as(usize, 0), v17HcStripFrom("0"));
    try t.expectEqual(@as(usize, 512), v17HcStripFrom("512"));
    try t.expectEqual(@as(usize, 640), v17HcStripFrom("640"));
    try t.expectEqual(@as(usize, 1280), v17HcStripFrom("1280"));
    try t.expectEqual(@as(usize, 256), v17HcStripFrom("128"));

    // Tier-2 I8/32 H in-place storage fits strictly inside existing BF16 `s.h` (`rows * 16384 B`) with 256B scale alignment.
    for ([_]usize{ 256, 640, 1024, 32767, 32768 }) |rows| {
        const sc_off = i8ScaleOffsetBytes(rows);
        const tot = i8TotalBytes(rows);
        try t.expectEqual(@as(usize, 0), sc_off % 256);
        try t.expect(sc_off >= rows * wt.wide);
        try t.expect(tot < rows * wt.wide * 2);
    }
}

test "V18 Worker B HC flags default OFF, SMEM budget, and GraphKey v18_tag separation" {
    const t = std.testing;
    try t.expectEqual(@as(u8, 0), graphV18Tag(false, false, false));
    try t.expectEqual(@as(u8, 1), graphV18Tag(true, false, false));
    try t.expectEqual(@as(u8, 3), graphV18Tag(true, true, false));
    try t.expectEqual(@as(u8, 7), graphV18Tag(true, true, true));
    try t.expect(down_mx8_64_1c_ee_v18_smem + 1024 <= 227 * 1024);
    const stream: cuda.Stream = .{ .d = undefined, .handle = null };
    const k0 = GraphKey.makeWithV18(stream, .{ .moe_sum = .{ .inj_in = 1, .moe_f32 = 2, .wts = 3, .sh = 4, .sh_bf16 = true, .moe_bf16 = true } }, true, .{}, false, false, 0, 0, 10, 20, 30, 40, 260, 50, 60, 70, 80, 32768, 1280);
    const k7 = GraphKey.makeWithV18(stream, .{ .moe_sum = .{ .inj_in = 1, .moe_f32 = 2, .wts = 3, .sh = 4, .sh_bf16 = true, .moe_bf16 = true } }, true, .{}, false, false, 0, 7, 10, 20, 30, 40, 260, 50, 60, 70, 80, 32768, 1280);
    try t.expectEqual(@as(u8, 0), k0.v18_tag);
    try t.expectEqual(@as(u8, 7), k7.v18_tag);
    try t.expect(!std.meta.eql(k0, k7));
    _ = &ThorHc.hasV18MoeFold;
    _ = &ThorHc.writebackMoeFoldV18;
    _ = &ThorHc.runBandFoldAndReadoutV18;
    _ = &ThorHc.runBandMoeSumBf16AndReadoutV18;
    try t.expect(!v18MoeFoldHcWantedFor(null));
    try t.expect(!v18MoeFoldHcWantedFor("0"));
    try t.expectEqual(is_d8, v18MoeFoldHcWantedFor("1"));
    try t.expectEqual(@as(usize, 0), v18MoeFoldHcBandsFrom(null));
    try t.expectEqual(@as(usize, 8), v18MoeFoldHcBandsFrom("8"));
    try t.expectEqual(@as(usize, 0), v18MoeFoldHcBandsFrom("32"));
}

test "V19 Worker 1 HC flags default OFF, SMEM budget, GraphKey v19_tag separation, and C=4 hook symbols" {
    const t = std.testing;
    try t.expectEqual(@as(u8, 0), v19FastSigmoidFrom(null));
    try t.expectEqual(@as(u8, 0), v19FastSigmoidFrom("0"));
    try t.expectEqual(@as(u8, 1), v19FastSigmoidFrom("1"));
    try t.expectEqual(@as(u8, 0), v19FastSigmoidFrom("2"));
    try t.expectEqual(@as(u8, 0), v19FastSigmoidFrom("3"));
    try t.expectEqual(@as(usize, 1280), v19StripFrom(null));
    try t.expectEqual(@as(usize, 1280), v19StripFrom("0"));
    try t.expectEqual(@as(usize, 1024), v19StripFrom("1024"));
    try t.expectEqual(@as(usize, 640), v19StripFrom("640"));
    try t.expectEqual(@as(u8, 0), graphV19Tag(false, 0, false));
    try t.expectEqual(@as(u8, 1), graphV19Tag(true, 0, false));
    try t.expectEqual(@as(u8, 11), graphV19Tag(true, 1, true));
    try t.expect(v19_fused_mode0_smem + 1024 <= 227 * 1024);
    try t.expect(v19_fused_slices_smem + 1024 <= 227 * 1024);
    try t.expect(v19_fused_moe_sum_smem + 1024 <= 227 * 1024);
    const stream: cuda.Stream = .{ .d = undefined, .handle = null };
    const wb: WbMode = .{ .moe_sum = .{ .inj_in = 1, .moe_f32 = 2, .wts = 3, .sh = 4, .sh_bf16 = true, .moe_bf16 = true } };
    const k0 = GraphKey.makeWithV19(stream, wb, true, .{}, false, false, 0, 7, 0, 10, 20, 30, 40, 260, 50, 60, 70, 80, 32768, 1280);
    const k1 = GraphKey.makeWithV19(stream, wb, true, .{}, false, false, 0, 7, 11, 10, 20, 30, 40, 260, 50, 60, 70, 80, 32768, 1280);
    try t.expectEqual(@as(u8, 0), k0.v19_tag);
    try t.expectEqual(@as(u8, 11), k1.v19_tag);
    try t.expect(!std.meta.eql(k0, k1));
    _ = &ThorHc.hasV19MoeFoldCols;
    _ = &ThorHc.writebackMoeFoldColsV19;
    _ = &ThorHc.runBandReadoutFromHRinvV19;
    _ = &ThorHc.preResolveWeights;
    try t.expect(!v19MoeFoldColsWantedFor(null));
    try t.expect(!v19MoeFoldColsWantedFor("0"));
    try t.expect(v19MoeFoldColsWantedFor("1"));
}
