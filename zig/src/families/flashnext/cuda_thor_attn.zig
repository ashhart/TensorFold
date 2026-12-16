//! AGX Thor's (sm_110a) prompt attention rows (thor_attn.cu + thor_attn_tc_d8.cuh):
//!   - Dynamic-SMEM 1-warp/row `tf_thor_union_d8_dyn` (18.5 KiB @ 32K -> 4 CTAs/SM) + compact 512-block IDs (`idw < 0`)
//!   - HK-major `[HK, tok, HD]` KV scratch (100% L2-fit on Thor 32 MiB L2) with `.cs` streaming, `cp_wait2`,
//!     zero-tile/4-key skip, lazy softmax, LJF + 20-SM Wave-Tail Split-K, `fused_rows = 2048`, fused `attnGate` epilogue
//!   - `TF_THOR_ATTN_FP8`:
//!       - `qk` (DEFAULT): Hybrid 516 TF FP8-QK + exact 258 TF BF16-PV (21.9 MiB/head @ 28.5K, ~+0.0001 dNLL, zero c_run bug)
//!       - `mxf8_hv`:      Hadamard-256 per-token FP8 V + hardware MXFP8 block-32 P (14.6 MiB/head, 516 TF QK & PV, causal!)
//!       - `off` / `0`:    100% lossless HK-major BF16 K+V (29.2 MiB/head @ 28.5K)
//!       - `all_pcv`:      Per-Channel-V 516 TF FP8 K+V (14.6 MiB/head @ 28.5K, commutes exact sV[hk, d] to epilogue)
//!   - Shared chunk RoPE `cos/sin` LUT (`tf_thor_rope_lut`) + direct HK-major KV / FP8 Q emission (`tf_thor_kv4_prep_lut[_paged]`)
//!     eliminating 220x/chunk redundant FP64 trig and skipping current-chunk KV4 dequantization.
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const Heads = @import("cuda_heads.zig").Heads;
const Pg = @import("cuda_glue.zig").Pg;

pub const env = "TF_THOR_ATTN";
pub const tc_env = "TF_THOR_ATTN_TC";
pub const bf16_kv_env = "TF_THOR_ATTN_BF16_KV";
pub const fp8_env = "TF_THOR_ATTN_FP8";
pub const v12_mxf8_hv_env = "TF_THOR_V12_MXF8_HV";
pub const v13_env = "TF_THOR_V13";
pub const f1_epiq_env = "TF_THOR_V13_F1_EPIQ";
pub const split_tail_env = "TF_THOR_ATTN_SPLIT_TAIL";
pub const fuse_gate_env = "TF_THOR_ATTN_FUSE_GATE";
pub const fused_rows_env = "TF_THOR_ATTN_FUSED_ROWS";
pub const select_compact_env = "TF_THOR_SELECT_COMPACT";
pub const rope_lut_env = "TF_THOR_ROPE_LUT";
pub const v15_dsa_gr8_env = "TF_THOR_V15_DSA_GR8";
pub const v15_dsa_fast_pv_env = "TF_THOR_V15_DSA_FAST_PV";
pub const v16_dsa_nobar_env = "TF_THOR_V16_DSA_NOBAR";

pub const default_bf16_kv_max_keys: usize = 36864;
pub const capability = 110;
pub const symbol = "tf_thor_attn";
pub const union_d8_symbol = "tf_thor_union_d8";
pub const union_d8_dyn_symbol = "tf_thor_union_d8_dyn";
pub const union_d8_gr8_dyn_symbol = "tf_thor_union_d8_gr8_dyn";
pub const tc_d8_symbol = "tf_thor_attn_tc_d8";
pub const tc_d8_hk_symbol = "tf_thor_attn_tc_d8_hk";
pub const tc_d8_hk_split_symbol = "tf_thor_attn_tc_d8_hk_split";
pub const tc_d8_kv4_symbol = "tf_thor_attn_tc_d8_kv4";
pub const tc_d8_kv4_paged_symbol = "tf_thor_attn_tc_d8_kv4_paged";
pub const tc_d8_qk_fp8_symbol = "tf_thor_attn_tc_d8_qk_fp8";
pub const tc_d8_qk_fp8_split_symbol = "tf_thor_attn_tc_d8_qk_fp8_split";
pub const tc_d8_pcv_fp8_symbol = "tf_thor_attn_tc_d8_pcv_fp8";
pub const tc_d8_pcv_fp8_split_symbol = "tf_thor_attn_tc_d8_pcv_fp8_split";
pub const tc_d8_mxf8_hv_symbol = "tf_thor_attn_tc_d8_mxf8_hv";
pub const tc_d8_mxf8_hv_split_symbol = "tf_thor_attn_tc_d8_mxf8_hv_split";
pub const tc_d8_mxf8_hv_epiq_symbol = "tf_thor_attn_tc_d8_mxf8_hv_epiq";
pub const tc_d8_mxf8_hv_epiq_split_symbol = "tf_thor_attn_tc_d8_mxf8_hv_epiq_split";
pub const tc_d8_mxf8_hv_fast_symbol = "tf_thor_attn_tc_d8_mxf8_hv_fast";
pub const tc_d8_mxf8_hv_fast_split_symbol = "tf_thor_attn_tc_d8_mxf8_hv_fast_split";
pub const tc_d8_mxf8_hv_fast_epiq_symbol = "tf_thor_attn_tc_d8_mxf8_hv_fast_epiq";
pub const tc_d8_mxf8_hv_fast_epiq_split_symbol = "tf_thor_attn_tc_d8_mxf8_hv_fast_epiq_split";
pub const tc_d8_mxf8_hv_gr8_symbol = "tf_thor_attn_tc_d8_mxf8_hv_gr8";
pub const tc_d8_mxf8_hv_gr8_split_symbol = "tf_thor_attn_tc_d8_mxf8_hv_gr8_split";
pub const tc_d8_mxf8_hv_gr8_epiq_symbol = "tf_thor_attn_tc_d8_mxf8_hv_gr8_epiq";
pub const tc_d8_mxf8_hv_gr8_epiq_split_symbol = "tf_thor_attn_tc_d8_mxf8_hv_gr8_epiq_split";
pub const tc_d8_mxf8_hv_v16_nobar_symbol = "tf_thor_attn_tc_d8_mxf8_hv_v16_nobar";
pub const tc_d8_mxf8_hv_v16_nobar_split_symbol = "tf_thor_attn_tc_d8_mxf8_hv_v16_nobar_split";
pub const tc_d8_mxf8_hv_v16_nobar_epiq_symbol = "tf_thor_attn_tc_d8_mxf8_hv_v16_nobar_epiq";
pub const tc_d8_mxf8_hv_v16_nobar_epiq_split_symbol = "tf_thor_attn_tc_d8_mxf8_hv_v16_nobar_epiq_split";
pub const split_merge_symbol = "tf_thor_attn_split_merge";
pub const split_merge_mxf8_symbol = "tf_thor_attn_split_merge_mxf8";
pub const split_merge_gr8_symbol = "tf_thor_attn_split_merge_gr8";
pub const split_merge_gr8_mxf8_symbol = "tf_thor_attn_split_merge_gr8_mxf8";
pub const kv4_dequant_symbol = "tf_thor_kv4_dequant_range";
pub const kv4_dequant_paged_symbol = "tf_thor_kv4_dequant_range_paged";
pub const kv4_dequant_hk_symbol = "tf_thor_kv4_dequant_hk";
pub const kv4_dequant_hk_paged_symbol = "tf_thor_kv4_dequant_hk_paged";
pub const kv4_dequant_qk_fp8_symbol = "tf_thor_kv4_dequant_qk_fp8";
pub const kv4_dequant_qk_fp8_paged_symbol = "tf_thor_kv4_dequant_qk_fp8_paged";
pub const kv4_dequant_k_fp8_symbol = "tf_thor_kv4_dequant_k_fp8";
pub const kv4_dequant_k_fp8_paged_symbol = "tf_thor_kv4_dequant_k_fp8_paged";
pub const kv4_v_pcv_amax_symbol = "tf_thor_kv4_v_pcv_amax";
pub const kv4_v_pcv_amax_paged_symbol = "tf_thor_kv4_v_pcv_amax_paged";
pub const kv4_v_pcv_quant_symbol = "tf_thor_kv4_v_pcv_quant";
pub const kv4_v_pcv_quant_paged_symbol = "tf_thor_kv4_v_pcv_quant_paged";
pub const kv4_dequant_hv_fp8_symbol = "tf_thor_kv4_dequant_hv_fp8_contig";
pub const kv4_dequant_hv_fp8_paged_symbol = "tf_thor_kv4_dequant_hv_fp8_paged";
pub const rope_lut_symbol = "tf_thor_rope_lut";
pub const prep_lut_symbol = "tf_thor_kv4_prep_lut";
pub const prep_lut_paged_symbol = "tf_thor_kv4_prep_lut_paged";
pub const threads: u32 = 128;

/// thor_attn::smem_bytes: 4 warps' key slots (16 rows of 528 bytes) and value slots (64 rows of 144 bytes), the 16 x 72
/// bf16 probability tile, 4 warps' 64 key ids. Three CTAs a multiprocessor with the 512 static bytes.
pub const smem: u32 = 4 * (16 * 528 + 64 * 144) + 16 * 72 * 2 + 4 * 64 * 4;

// Native sm_110a tcgen05 16-row union-paged QSA geometry (G = 8, HD = 256, full 1M = 1,048,576-key context).
pub const tc_gr: usize = 16;
pub const tc_max_rows: usize = 2048;
pub const tc_min_rows: usize = 16;
pub const tc_key_reach: usize = 1048576;
pub const tc_umax: usize = 8208;
pub const tc_bw: usize = 1028;
pub const tc_compact_idw: usize = 516;
pub const tc_union_threads: u32 = 512;
pub const tc_union_rb_w: usize = 256;
pub const tc_union_mw_max: usize = 8192;
pub const tc_union_smem: u32 = unionSmem(tc_union_mw_max);
pub const tc_fwd_threads: u32 = 416;
pub const tc_fwd_mxf8_hv_threads: u32 = 672;
const tc_fwd_extra_smem: u32 = 2 * 2 * 128 * 4 + 2 * 8 * 4;
const tc_fwd_extra_mxf8_hv_smem: u32 = 2 * 4 * 128 * 4 + 2 * 4 * 128 * 4 + 2 * 16 * 4;
const tc_fwd_base_bf16: u32 = (((3 + 2) * (64 * 256 * 2) + 2 * (128 * 64 * 2) + 19 * 8 + 16) + 15) & ~@as(u32, 15);
pub const tc_fwd_smem: u32 = tc_fwd_base_bf16 + tc_fwd_extra_smem;
pub const tc_fwd_kv4_smem: u32 = ((tc_fwd_smem + 127) & ~@as(u32, 127)) + 2 * (64 * 144) + 4 * 16 * 8 + 4 * 16;
const tc_fwd_base_qk: u32 = ((4 * (64 * 256) + 3 * (64 * 256 * 2) + 2 * (128 * 64 * 2) + 8 * 64 * 4 + 23 * 8 + 16) + 15) & ~@as(u32, 15);
pub const tc_fwd_qk_fp8_smem: u32 = tc_fwd_base_qk + tc_fwd_extra_smem;
const tc_fwd_base_pcv: u32 = (((4 + 4) * (64 * 256) + 2 * (128 * 64) + 8 * 64 * 4 + 256 * 4 + 25 * 8 + 16) + 15) & ~@as(u32, 15);
pub const tc_fwd_pcv_fp8_smem: u32 = tc_fwd_base_pcv + tc_fwd_extra_smem;
const tc_fwd_base_mxf8_hv: u32 = (((4 + 4) * (64 * 256) + 2 * (128 * 64) + 2 * (8 * 64 * 4) + 128 + 3 * 512 + 512 + 25 * 8 + 16) + 15) & ~@as(u32, 15);
pub const tc_fwd_mxf8_hv_smem: u32 = tc_fwd_base_mxf8_hv + tc_fwd_extra_mxf8_hv_smem;
// V15-P3a: 8-row union-paged GR=8 (64 queries/CTA, 2 CTAs/SM: 114,160 B SMEM + 256 TMEM cols, 288T).
pub const tc_gr8: usize = 8;
pub const tc_umax_gr8: usize = 4112;
pub const tc_bw_gr8: usize = 516;
pub const tc_union_gr8_threads: u32 = 256;
pub const tc_union_gr8_smem: u32 = unionGr8Smem(tc_union_mw_max);
pub const tc_fwd_mxf8_hv_gr8_threads: u32 = 288;
const tc_gr8_s_vs: u32 = (2 + 2) * (64 * 256) + 128 * 256 + 2 * (64 * 64) + 8 * 64 * 4 + 64;
const tc_gr8_s_sfa: u32 = (tc_gr8_s_vs + 8 * 64 * 4 + 127) & ~@as(u32, 127);
const tc_gr8_s_bar: u32 = tc_gr8_s_sfa + 3 * 512 + 8 * 4 * 4 + 8 * 2;
const tc_gr8_s_ex: u32 = (tc_gr8_s_bar + 15 * 8 + 16 + 15) & ~@as(u32, 15);
pub const tc_fwd_mxf8_hv_gr8_smem: u32 = tc_gr8_s_ex + (2 * 128 * 4 + 2 * 64 * 4 + 32 + 48);

// Thor T5000 (20 SMs) Wave-Tail Split-K parameters.
pub const thor_sms: usize = 20;
pub const split_tail_min_keys: usize = 4096;
pub const max_split_slices: usize = 80;

pub const Fp8Mode = enum(u8) {
    off = 0,
    qk = 1,
    all_pcv = 2,
    mxf8_hv = 3,
};

pub const RunResult = enum {
    not_handled,
    done_unfused,
    done_fused_gate,
};

pub const CompactBufs = struct {
    ids: u64,
    nk: u64,
    spr: u64,
    idw: usize,
};

pub const SplitSpec = extern struct {
    po: u64,
    pm: u64,
    pl: u64,
    n_full: c_int,
    g_groups: c_int,
    split_s: c_int,
    _pad: c_int = 0,
};

pub const SplitPlan = struct {
    n_full: usize,
    rem: usize,
    split_s: usize,
    total_ctas: usize,
};

/// Dynamic `union_d8` bitmap words (multiple of 16, clamped to [16, 8192]): 256 words @ 32K -> 18,496 B SMEM (4 CTAs/SM).
pub fn dynMw(lim: usize) usize {
    const max_blk = (lim + 3) / 4;
    const raw_w = (max_blk + 31) / 32;
    const aligned = @max(@as(usize, 16), (raw_w + 15) & ~@as(usize, 15));
    return @min(tc_union_mw_max, aligned);
}

/// Dynamic SMEM bytes for `tf_thor_union_d8_dyn` with `dyn_mw` bitmap words.
pub fn unionSmem(dyn_mw: usize) u32 {
    return @intCast(dyn_mw * 4 + dyn_mw * 4 + tc_gr * tc_union_rb_w * 4 + (tc_union_threads / 32) * 4);
}

/// Dynamic SMEM bytes for V15-P3a `tf_thor_union_d8_gr8_dyn` (GR=8, 256T) with `dyn_mw` bitmap words.
pub fn unionGr8Smem(dyn_mw: usize) u32 {
    return @intCast(dyn_mw * 4 + dyn_mw * 4 + tc_gr8 * tc_union_rb_w * 4 + (tc_union_gr8_threads / 32) * 4);
}

/// Compute a 20-SM wave-aligned tail split plan (e.g., 128 -> 120 + 8*5 = 160 CTAs; 256 -> 240 + 16*5 = 320 CTAs).
pub fn splitTailPlan(n_tasks: usize, keys: usize) ?SplitPlan {
    if (keys < split_tail_min_keys or n_tasks < thor_sms) return null;
    const rem = n_tasks % thor_sms;
    if (rem == 0) return null;
    const candidates = [_]usize{ 2, 4, 5 };
    for (candidates) |s| {
        const tail_ctas = rem * s;
        if (tail_ctas <= max_split_slices and tail_ctas % thor_sms == 0) {
            const n_full = n_tasks - rem;
            return .{ .n_full = n_full, .rem = rem, .split_s = s, .total_ctas = n_full + tail_ctas };
        }
    }
    return null;
}

/// FP8 attention policy (`TF_THOR_ATTN_FP8`): default `.qk` (Hybrid FP8-QK + exact BF16-PV);
/// `"off"`/`"0"` -> lossless BF16 `.off`; `"mxf8_hv"`/`"hv"` -> Hadamard-256 per-token V_FP8 + MXFP8 block-32 P `.mxf8_hv`;
/// `"all_pcv"`/`"pcv"` -> Per-Channel-V FP8 K+V `.all_pcv`.
pub fn fp8ModeFrom(v: ?[]const u8) Fp8Mode {
    const s = v orelse return .qk;
    if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "off") or std.mem.eql(u8, s, "bf16")) return .off;
    if (std.mem.eql(u8, s, "mxf8_hv") or std.mem.eql(u8, s, "hv")) return .mxf8_hv;
    if (std.mem.eql(u8, s, "all_pcv") or std.mem.eql(u8, s, "pcv")) return .all_pcv;
    if (std.mem.eql(u8, s, "qk") or std.mem.eql(u8, s, "1")) return .qk;
    return .qk;
}

/// Resolve FP8 attention mode honoring master v12 toggle `TF_THOR_V12_MXF8_HV=0/1` over `TF_THOR_ATTN_FP8`.
pub fn fp8ModeWithV12(fp8_v: ?[]const u8, v12_hv_v: ?[]const u8) Fp8Mode {
    if (v12_hv_v) |s| {
        if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return .mxf8_hv;
        if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) {
            const base = fp8ModeFrom(fp8_v);
            return if (base == .mxf8_hv) .qk else base;
        }
    }
    return fp8ModeFrom(fp8_v);
}

/// Fused prompt-row grouping (`TF_THOR_ATTN_FUSED_ROWS`): default 2048 (kill switch `1024`).
pub fn fusedRowsFrom(v: ?[]const u8) usize {
    const s = v orelse return tc_max_rows;
    const raw = std.fmt.parseInt(usize, s, 10) catch return tc_max_rows;
    const clamped = @min(tc_max_rows, @max(@as(usize, 512), raw));
    return (clamped / 512) * 512;
}

/// On unless `"0"` (kill switch).
pub fn wanted(v: ?[]const u8) bool {
    return if (v) |s| !std.mem.eql(u8, s, "0") else true;
}

/// Opt-in V13-F1 fused MXFP8 epilogue toggle (`TF_THOR_V13_F1_EPIQ=1`). Default OFF preserves v11/v12 bit-for-bit.
pub fn f1EpiqEnabled(v: ?[]const u8) bool {
    const s = v orelse return false;
    return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
}

/// Total active prompt rows `n` for this layer inferred directly from group-0 launch params (`keys = pos0 + rows`,
/// `layer_lim = pos0 + n`), decoupling `EPIQ_MXF8` completely from `st.q_fp8_*` / `prepKv4Lut` / `pos0 > 0` / macro-strips.
pub fn epiqTotalRows(rows: usize, keys: usize, layer_lim: usize) usize {
    if (layer_lim < keys) return 0;
    return rows + (layer_lim - keys);
}

/// Whether all `g0` row groups of a layer can emit MXFP8 directly into `thor_lane` scratch without any tail fallback to BF16.
pub fn canUseEpiqMxf8(
    f1_epiq: bool,
    want_gate: bool,
    has_fn: bool,
    total_n: usize,
    fused_rows: usize,
    eff_layer_lim: usize,
    bf16_kv_max_keys: usize,
) bool {
    if (!f1_epiq or !want_gate or !has_fn or total_n < tc_min_rows or fused_rows == 0) return false;
    if (bf16_kv_max_keys == 0 or eff_layer_lim > bf16_kv_max_keys) return false;
    const tail = total_n % fused_rows;
    return tail == 0 or tail >= tc_min_rows;
}

/// Max prompt keys for the reusable single-layer HK-major KV scratch (`TF_THOR_ATTN_BF16_KV`).
/// Unset or "1": default_bf16_kv_max_keys (36,864). "0": disabled.
pub fn bf16KvMaxKeysFrom(v: ?[]const u8) usize {
    const s = v orelse return default_bf16_kv_max_keys;
    if (std.mem.eql(u8, s, "0")) return 0;
    if (std.mem.eql(u8, s, "1")) return default_bf16_kv_max_keys;
    const raw = std.fmt.parseInt(usize, s, 10) catch return default_bf16_kv_max_keys;
    return if (raw < 1024) 0 else @min(raw, tc_key_reach);
}

fn envSlice(name: [*:0]const u8) ?[]const u8 {
    return if (std.c.getenv(name)) |v| std.mem.span(v) else null;
}

fn up256(n: usize) usize {
    return (n + 255) & ~@as(usize, 255);
}

const SplitLayout = struct {
    po: usize,
    pm: usize,
    pl: usize,
    total: usize,

    fn of(slices: usize) SplitLayout {
        var o: usize = 0;
        const po = o;
        o += up256(slices * 128 * wt.head_dim * 4);
        const pm = o;
        o += up256(slices * 128 * 4);
        const pl = o;
        o += up256(slices * 128 * 4);
        return .{ .po = po, .pm = pm, .pl = pl, .total = o };
    }
};

const KvState = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    k_buf: ?cuda.DeviceBuffer = null,
    v_buf: ?cuda.DeviceBuffer = null,
    k_sc: ?cuda.DeviceBuffer = null,
    v_sc: ?cuda.DeviceBuffer = null,
    v_amax: ?cuda.DeviceBuffer = null,
    v_pcv_sc: ?cuda.DeviceBuffer = null,
    split_buf: ?cuda.DeviceBuffer = null,
    split_oom: bool = false,
    alloc_keys: usize = 0,
    alloc_kv: usize = 0,
    alloc_mode: Fp8Mode = .off,
    oom: bool = false,
    // Incremental KV dequant tracking
    last_kc: u64 = 0,
    last_vc: u64 = 0,
    last_pg_pt: u64 = 0,
    last_kv: usize = 0,
    last_keys: usize = 0,
    last_pos: u64 = 0,
    // Direct prep_lut HK-major KV emission tracking
    direct_kc: u64 = 0,
    direct_vc: u64 = 0,
    direct_pg_pt: u64 = 0,
    direct_kv: usize = 0,
    direct_mode: Fp8Mode = .off,
    direct_t0: usize = 0,
    direct_t1: usize = 0,
    prefix_done: usize = 0,
    // Per-Channel-V materialization tracking (computed once per layer across all g0 groups)
    pcv_v_kc: u64 = 0,
    pcv_v_vc: u64 = 0,
    pcv_v_pg_pt: u64 = 0,
    pcv_v_kv: usize = 0,
    pcv_v_lim: usize = 0,
    // Chunk-shared RoPE cos/sin LUT
    rope_cos: ?cuda.DeviceBuffer = null,
    rope_sin: ?cuda.DeviceBuffer = null,
    alloc_rope_rows: usize = 0,
    rope_oom: bool = false,
    rope_valid: bool = false,
    rope_pos0: usize = 0,
    rope_rows: usize = 0,
    rope_inv: u64 = 0,
    // Pre-quantized FP8 Q scratch (eliminates per-CTA BF16->FP8 Q quant)
    q_fp8: ?cuda.DeviceBuffer = null,
    q_sc: ?cuda.DeviceBuffer = null,
    alloc_q_rows: usize = 0,
    q_oom: bool = false,
    q_fp8_valid: bool = false,
    q_fp8_kc: u64 = 0,
    q_fp8_pos0: usize = 0,
    q_fp8_rows: usize = 0,
    // V13-F1 direct MXFP8 epilogue handoff into thor_lane scratch (spans all g0 groups of one layer).
    epiq_active: bool = false,
    epiq_kc: u64 = 0,
    epiq_pg_pt: u64 = 0,
    epiq_gated_base: u64 = 0,
    epiq_total_rows: usize = 0,
    epiq_x_q: u64 = 0,
    epiq_x_sf: u64 = 0,

    fn deinit(st: *KvState) void {
        if (st.k_buf) |*b| b.free();
        if (st.v_buf) |*b| b.free();
        if (st.k_sc) |*b| b.free();
        if (st.v_sc) |*b| b.free();
        if (st.v_amax) |*b| b.free();
        if (st.v_pcv_sc) |*b| b.free();
        if (st.split_buf) |*b| b.free();
        if (st.rope_cos) |*b| b.free();
        if (st.rope_sin) |*b| b.free();
        if (st.q_fp8) |*b| b.free();
        if (st.q_sc) |*b| b.free();
        st.gpa.destroy(st);
    }

    fn clearDirect(st: *KvState) void {
        st.direct_kc = 0;
        st.direct_t0 = 0;
        st.direct_t1 = 0;
        st.prefix_done = 0;
    }

    fn ensure(st: *KvState, max_keys: usize, kv: usize, mode: Fp8Mode) bool {
        if (st.oom) return false;
        const aligned_keys = (max_keys + 3) & ~@as(usize, 3);
        const need_ksc = mode != .off;
        const need_vsc = mode == .mxf8_hv;
        const need_pcv = mode == .all_pcv;
        const ok_extra = (!need_ksc or st.k_sc != null) and (!need_vsc or st.v_sc != null) and
            (!need_pcv or (st.v_amax != null and st.v_pcv_sc != null));
        if (st.k_buf != null and st.v_buf != null and ok_extra and st.alloc_keys >= aligned_keys and st.alloc_kv == kv and st.alloc_mode == mode) {
            return true;
        }
        if (st.k_buf) |*b| b.free();
        if (st.v_buf) |*b| b.free();
        if (st.k_sc) |*b| b.free();
        if (st.v_sc) |*b| b.free();
        if (st.v_amax) |*b| b.free();
        if (st.v_pcv_sc) |*b| b.free();
        st.k_buf = null;
        st.v_buf = null;
        st.k_sc = null;
        st.v_sc = null;
        st.v_amax = null;
        st.v_pcv_sc = null;
        st.last_kc = 0;
        st.pcv_v_kc = 0;
        st.clearDirect();
        st.epiq_active = false;

        const k_elem: usize = if (mode == .off) 2 else 1;
        const v_elem: usize = if (mode == .all_pcv or mode == .mxf8_hv) 1 else 2;
        const k_bytes = aligned_keys * kv * wt.head_dim * k_elem;
        const v_bytes = aligned_keys * kv * wt.head_dim * v_elem;

        var kb = cuda.DeviceBuffer.alloc(st.d, k_bytes) catch {
            st.oom = true;
            return false;
        };
        var vb = cuda.DeviceBuffer.alloc(st.d, v_bytes) catch {
            kb.free();
            st.oom = true;
            return false;
        };
        var ksc: ?cuda.DeviceBuffer = null;
        if (need_ksc) {
            ksc = cuda.DeviceBuffer.alloc(st.d, aligned_keys * kv * 4) catch {
                kb.free();
                vb.free();
                st.oom = true;
                return false;
            };
        }
        var vsc_tok: ?cuda.DeviceBuffer = null;
        if (need_vsc) {
            vsc_tok = cuda.DeviceBuffer.alloc(st.d, aligned_keys * kv * 4) catch {
                kb.free();
                vb.free();
                if (ksc) |*b| b.free();
                st.oom = true;
                return false;
            };
        }
        var vam: ?cuda.DeviceBuffer = null;
        var vsc: ?cuda.DeviceBuffer = null;
        if (need_pcv) {
            vam = cuda.DeviceBuffer.alloc(st.d, kv * wt.head_dim * 4) catch {
                kb.free();
                vb.free();
                if (ksc) |*b| b.free();
                if (vsc_tok) |*b| b.free();
                st.oom = true;
                return false;
            };
            vsc = cuda.DeviceBuffer.alloc(st.d, kv * wt.head_dim * 4) catch {
                kb.free();
                vb.free();
                if (ksc) |*b| b.free();
                if (vsc_tok) |*b| b.free();
                if (vam) |*b| b.free();
                st.oom = true;
                return false;
            };
        }
        st.k_buf = kb;
        st.v_buf = vb;
        st.k_sc = ksc;
        st.v_sc = vsc_tok;
        st.v_amax = vam;
        st.v_pcv_sc = vsc;
        st.alloc_keys = aligned_keys;
        st.alloc_kv = kv;
        st.alloc_mode = mode;
        return true;
    }

    fn ensureSplit(st: *KvState) ?u64 {
        if (st.split_buf) |b| return b.ptr;
        if (st.split_oom) return null;
        const lay = SplitLayout.of(max_split_slices);
        const buf = cuda.DeviceBuffer.alloc(st.d, lay.total) catch {
            st.split_oom = true;
            return null;
        };
        st.split_buf = buf;
        return buf.ptr;
    }

    fn ensureRope(st: *KvState, rows: usize) bool {
        if (st.rope_oom) return false;
        if (st.rope_cos != null and st.rope_sin != null and st.alloc_rope_rows >= rows) return true;
        if (st.rope_cos) |*b| b.free();
        if (st.rope_sin) |*b| b.free();
        st.rope_cos = null;
        st.rope_sin = null;
        st.rope_valid = false;
        const alloc_r = @max(rows, @as(usize, 1024));
        const bytes = alloc_r * wt.half * 4;
        var rc = cuda.DeviceBuffer.alloc(st.d, bytes) catch {
            st.rope_oom = true;
            return false;
        };
        const rs = cuda.DeviceBuffer.alloc(st.d, bytes) catch {
            rc.free();
            st.rope_oom = true;
            return false;
        };
        st.rope_cos = rc;
        st.rope_sin = rs;
        st.alloc_rope_rows = alloc_r;
        return true;
    }

    fn ensureQFp8(st: *KvState, rows: usize, q_heads: usize) bool {
        if (st.q_oom) return false;
        if (st.q_fp8 != null and st.q_sc != null and st.alloc_q_rows >= rows) return true;
        if (st.q_fp8) |*b| b.free();
        if (st.q_sc) |*b| b.free();
        st.q_fp8 = null;
        st.q_sc = null;
        st.q_fp8_valid = false;
        const alloc_r = @max(rows, @as(usize, 1024));
        var qf = cuda.DeviceBuffer.alloc(st.d, alloc_r * q_heads * wt.head_dim) catch {
            st.q_oom = true;
            return false;
        };
        const qs = cuda.DeviceBuffer.alloc(st.d, alloc_r * q_heads * 4) catch {
            qf.free();
            st.q_oom = true;
            return false;
        };
        st.q_fp8 = qf;
        st.q_sc = qs;
        st.alloc_q_rows = alloc_r;
        return true;
    }
};

const TcLayout = struct {
    pt: usize,
    bits: usize,
    seqk: usize,
    compact_ids: usize,
    compact_nk: usize,
    compact_spr: usize,
    total: usize,

    fn of(rows: usize) TcLayout {
        const g = (rows + tc_gr - 1) / tc_gr;
        const g8 = (rows + tc_gr8 - 1) / tc_gr8;
        var o: usize = 0;
        const pt = o;
        o += up256(@as(usize, @max(g * tc_umax, g8 * tc_umax_gr8)) * 4);
        const bits = o;
        o += up256(@as(usize, @max(g * tc_gr * tc_bw, g8 * tc_gr8 * tc_bw_gr8)) * 4);
        const seqk = o;
        o += up256(@as(usize, @max(g, g8)) * 4);
        const compact_ids = o;
        o += up256(rows * tc_compact_idw * 4);
        const compact_nk = o;
        o += up256(rows * 4);
        const compact_spr = o;
        o += up256(rows * 4);
        return .{
            .pt = pt,
            .bits = bits,
            .seqk = seqk,
            .compact_ids = compact_ids,
            .compact_nk = compact_nk,
            .compact_spr = compact_spr,
            .total = o,
        };
    }
};

/// Upper bound on valid (written) key indices for a tcgen05 QSA prompt launch: never read unwritten tail slots past `keys`.
pub fn keyLimit(keys: usize, cap: usize) usize {
    return @min(keys, cap);
}

pub const ThorAttn = struct {
    mod: cuda.Module,
    lane_mod: ?cuda.Module = null,
    f: cuda.Function,
    tc_union: ?cuda.Function = null,
    tc_union_dyn: ?cuda.Function = null,
    tc_union_gr8_dyn: ?cuda.Function = null,
    tc_fwd: ?cuda.Function = null,
    tc_fwd_hk: ?cuda.Function = null,
    tc_fwd_hk_split: ?cuda.Function = null,
    tc_fwd_kv4: ?cuda.Function = null,
    tc_fwd_kv4_paged: ?cuda.Function = null,
    tc_fwd_qk_fp8: ?cuda.Function = null,
    tc_fwd_qk_fp8_split: ?cuda.Function = null,
    tc_fwd_pcv_fp8: ?cuda.Function = null,
    tc_fwd_pcv_fp8_split: ?cuda.Function = null,
    tc_fwd_mxf8_hv: ?cuda.Function = null,
    tc_fwd_mxf8_hv_split: ?cuda.Function = null,
    tc_fwd_mxf8_hv_epiq: ?cuda.Function = null,
    tc_fwd_mxf8_hv_epiq_split: ?cuda.Function = null,
    tc_fwd_mxf8_hv_fast: ?cuda.Function = null,
    tc_fwd_mxf8_hv_fast_split: ?cuda.Function = null,
    tc_fwd_mxf8_hv_fast_epiq: ?cuda.Function = null,
    tc_fwd_mxf8_hv_fast_epiq_split: ?cuda.Function = null,
    tc_fwd_mxf8_hv_gr8: ?cuda.Function = null,
    tc_fwd_mxf8_hv_gr8_split: ?cuda.Function = null,
    tc_fwd_mxf8_hv_gr8_epiq: ?cuda.Function = null,
    tc_fwd_mxf8_hv_gr8_epiq_split: ?cuda.Function = null,
    tc_fwd_mxf8_hv_v16_nobar: ?cuda.Function = null,
    tc_fwd_mxf8_hv_v16_nobar_split: ?cuda.Function = null,
    tc_fwd_mxf8_hv_v16_nobar_epiq: ?cuda.Function = null,
    tc_fwd_mxf8_hv_v16_nobar_epiq_split: ?cuda.Function = null,
    split_merge: ?cuda.Function = null,
    split_merge_mxf8: ?cuda.Function = null,
    split_merge_gr8: ?cuda.Function = null,
    split_merge_gr8_mxf8: ?cuda.Function = null,
    kv4_dequant: ?cuda.Function = null,
    kv4_dequant_paged: ?cuda.Function = null,
    kv4_dequant_hk: ?cuda.Function = null,
    kv4_dequant_hk_paged: ?cuda.Function = null,
    kv4_dequant_qk_fp8: ?cuda.Function = null,
    kv4_dequant_qk_fp8_paged: ?cuda.Function = null,
    kv4_dequant_k_fp8: ?cuda.Function = null,
    kv4_dequant_k_fp8_paged: ?cuda.Function = null,
    kv4_v_pcv_amax: ?cuda.Function = null,
    kv4_v_pcv_amax_paged: ?cuda.Function = null,
    kv4_v_pcv_quant: ?cuda.Function = null,
    kv4_v_pcv_quant_paged: ?cuda.Function = null,
    kv4_dequant_hv_fp8: ?cuda.Function = null,
    kv4_dequant_hv_fp8_paged: ?cuda.Function = null,
    rope_lut_fn: ?cuda.Function = null,
    prep_lut_fn: ?cuda.Function = null,
    prep_lut_paged_fn: ?cuda.Function = null,
    tc_scratch: ?cuda.DeviceBuffer = null,
    tc_lay: TcLayout = TcLayout.of(tc_max_rows),
    kv_state: ?*KvState = null,
    bf16_kv_max_keys: usize = default_bf16_kv_max_keys,
    fp8_mode: Fp8Mode = .qk,
    split_tail: bool = true,
    fuse_gate: bool = true,
    fused_rows: usize = tc_max_rows,
    compact_select: bool = true,
    rope_lut: bool = true,
    f1_epiq: bool = false,
    v15_dsa_gr8: bool = false,
    v15_dsa_fast_pv: bool = false,
    v16_dsa_nobar: bool = false,

    /// The kernel on compute capability 11.0 unless TF_THOR_ATTN=0; null otherwise.
    pub fn load(d: *const cuda.Driver) !?ThorAttn {
        if (!wanted(envSlice(env))) return null;
        if (!cuda.kernels.available or cuda.kernels.thor_attn.len == 0) return null;
        if ((try d.capability(0)) != capability) return null;
        if (wt.head_dim != 256 or wt.q_heads / wt.kv_heads > 16 or wt.index_idw % 4 != 0) return null;
        var mod = try cuda.Module.load(d, cuda.kernels.thor_attn);
        errdefer mod.unload();
        const f = try mod.function(symbol);
        try f.allowDynamicShared(smem);

        var lane_mod: ?cuda.Module = null;
        errdefer if (lane_mod) |*lm| lm.unload();
        var rope_lut_fn: ?cuda.Function = null;
        var prep_lut_fn: ?cuda.Function = null;
        var prep_lut_paged_fn: ?cuda.Function = null;

        var tc_union: ?cuda.Function = null;
        var tc_union_dyn: ?cuda.Function = null;
        var tc_union_gr8_dyn: ?cuda.Function = null;
        var tc_fwd: ?cuda.Function = null;
        var tc_fwd_hk: ?cuda.Function = null;
        var tc_fwd_hk_split: ?cuda.Function = null;
        var tc_fwd_kv4: ?cuda.Function = null;
        var tc_fwd_kv4_paged: ?cuda.Function = null;
        var tc_fwd_qk_fp8: ?cuda.Function = null;
        var tc_fwd_qk_fp8_split: ?cuda.Function = null;
        var tc_fwd_pcv_fp8: ?cuda.Function = null;
        var tc_fwd_pcv_fp8_split: ?cuda.Function = null;
        var tc_fwd_mxf8_hv: ?cuda.Function = null;
        var tc_fwd_mxf8_hv_split: ?cuda.Function = null;
        var tc_fwd_mxf8_hv_epiq: ?cuda.Function = null;
        var tc_fwd_mxf8_hv_epiq_split: ?cuda.Function = null;
        var tc_fwd_mxf8_hv_fast: ?cuda.Function = null;
        var tc_fwd_mxf8_hv_fast_split: ?cuda.Function = null;
        var tc_fwd_mxf8_hv_fast_epiq: ?cuda.Function = null;
        var tc_fwd_mxf8_hv_fast_epiq_split: ?cuda.Function = null;
        var tc_fwd_mxf8_hv_gr8: ?cuda.Function = null;
        var tc_fwd_mxf8_hv_gr8_split: ?cuda.Function = null;
        var tc_fwd_mxf8_hv_gr8_epiq: ?cuda.Function = null;
        var tc_fwd_mxf8_hv_gr8_epiq_split: ?cuda.Function = null;
        var tc_fwd_mxf8_hv_v16_nobar: ?cuda.Function = null;
        var tc_fwd_mxf8_hv_v16_nobar_split: ?cuda.Function = null;
        var tc_fwd_mxf8_hv_v16_nobar_epiq: ?cuda.Function = null;
        var tc_fwd_mxf8_hv_v16_nobar_epiq_split: ?cuda.Function = null;
        var split_merge: ?cuda.Function = null;
        var split_merge_mxf8: ?cuda.Function = null;
        var split_merge_gr8: ?cuda.Function = null;
        var split_merge_gr8_mxf8: ?cuda.Function = null;
        var kv4_dequant: ?cuda.Function = null;
        var kv4_dequant_paged: ?cuda.Function = null;
        var kv4_dequant_hk: ?cuda.Function = null;
        var kv4_dequant_hk_paged: ?cuda.Function = null;
        var kv4_dequant_qk_fp8: ?cuda.Function = null;
        var kv4_dequant_qk_fp8_paged: ?cuda.Function = null;
        var kv4_dequant_k_fp8: ?cuda.Function = null;
        var kv4_dequant_k_fp8_paged: ?cuda.Function = null;
        var kv4_v_pcv_amax: ?cuda.Function = null;
        var kv4_v_pcv_amax_paged: ?cuda.Function = null;
        var kv4_v_pcv_quant: ?cuda.Function = null;
        var kv4_v_pcv_quant_paged: ?cuda.Function = null;
        var kv4_dequant_hv_fp8: ?cuda.Function = null;
        var kv4_dequant_hv_fp8_paged: ?cuda.Function = null;
        var tc_scratch: ?cuda.DeviceBuffer = null;
        var kv_state: ?*KvState = null;

        const bf16_kv_max_keys = bf16KvMaxKeysFrom(envSlice(bf16_kv_env));
        const v13_on = f1EpiqEnabled(envSlice(v13_env));
        const f1_epiq = if (envSlice(f1_epiq_env)) |v| f1EpiqEnabled(v) else v13_on;
        const v12_hv_eff: ?[]const u8 = envSlice(v12_mxf8_hv_env) orelse (if (f1_epiq) "1" else null);
        const fp8_mode = fp8ModeWithV12(envSlice(fp8_env), v12_hv_eff);
        const split_tail = wanted(envSlice(split_tail_env));
        const fuse_gate = wanted(envSlice(fuse_gate_env));
        const fused_rows = fusedRowsFrom(envSlice(fused_rows_env));
        const compact_select = wanted(envSlice(select_compact_env));
        const rope_lut = wanted(envSlice(rope_lut_env));
        const v15_dsa_gr8 = f1EpiqEnabled(envSlice(v15_dsa_gr8_env));
        const v15_dsa_fast_pv = f1EpiqEnabled(envSlice(v15_dsa_fast_pv_env));
        const v16_dsa_nobar = f1EpiqEnabled(envSlice(v16_dsa_nobar_env));
        const tc_lay = TcLayout.of(tc_max_rows);

        if (wt.q_heads / wt.kv_heads == 8 and wanted(envSlice(tc_env))) {
            if (mod.function(union_d8_symbol)) |uf| {
                if (mod.function(tc_d8_symbol)) |ff| {
                    try uf.allowDynamicShared(tc_union_smem);
                    try ff.allowDynamicShared(tc_fwd_smem);
                    tc_scratch = try cuda.DeviceBuffer.alloc(d, tc_lay.total);
                    tc_union = uf;
                    tc_fwd = ff;
                    if (mod.function(union_d8_dyn_symbol)) |ufd| {
                        ufd.allowDynamicShared(tc_union_smem) catch {};
                        tc_union_dyn = ufd;
                    } else |_| {}
                    if (mod.function(union_d8_gr8_dyn_symbol)) |ufd8| {
                        ufd8.allowDynamicShared(tc_union_gr8_smem) catch {};
                        tc_union_gr8_dyn = ufd8;
                    } else |_| {}
                    if (mod.function(tc_d8_hk_symbol)) |fhk| {
                        fhk.allowDynamicShared(tc_fwd_smem) catch {};
                        tc_fwd_hk = fhk;
                    } else |_| {}
                    if (mod.function(tc_d8_hk_split_symbol)) |fhks| {
                        fhks.allowDynamicShared(tc_fwd_smem) catch {};
                        tc_fwd_hk_split = fhks;
                    } else |_| {}
                    if (mod.function(tc_d8_kv4_symbol)) |fk| {
                        fk.allowDynamicShared(tc_fwd_kv4_smem) catch {};
                        tc_fwd_kv4 = fk;
                    } else |_| {}
                    if (mod.function(tc_d8_kv4_paged_symbol)) |fkp| {
                        fkp.allowDynamicShared(tc_fwd_kv4_smem) catch {};
                        tc_fwd_kv4_paged = fkp;
                    } else |_| {}
                    if (mod.function(tc_d8_qk_fp8_symbol)) |fqk| {
                        fqk.allowDynamicShared(tc_fwd_qk_fp8_smem) catch {};
                        tc_fwd_qk_fp8 = fqk;
                    } else |_| {}
                    if (mod.function(tc_d8_qk_fp8_split_symbol)) |fqks| {
                        fqks.allowDynamicShared(tc_fwd_qk_fp8_smem) catch {};
                        tc_fwd_qk_fp8_split = fqks;
                    } else |_| {}
                    if (mod.function(tc_d8_pcv_fp8_symbol)) |fpcv| {
                        fpcv.allowDynamicShared(tc_fwd_pcv_fp8_smem) catch {};
                        tc_fwd_pcv_fp8 = fpcv;
                    } else |_| {}
                    if (mod.function(tc_d8_pcv_fp8_split_symbol)) |fpcvs| {
                        fpcvs.allowDynamicShared(tc_fwd_pcv_fp8_smem) catch {};
                        tc_fwd_pcv_fp8_split = fpcvs;
                    } else |_| {}
                    if (mod.function(tc_d8_mxf8_hv_symbol)) |fmhv| {
                        fmhv.allowDynamicShared(tc_fwd_mxf8_hv_smem) catch {};
                        tc_fwd_mxf8_hv = fmhv;
                    } else |_| {}
                    if (mod.function(tc_d8_mxf8_hv_split_symbol)) |fmhvs| {
                        fmhvs.allowDynamicShared(tc_fwd_mxf8_hv_smem) catch {};
                        tc_fwd_mxf8_hv_split = fmhvs;
                    } else |_| {}
                    if (mod.function(tc_d8_mxf8_hv_epiq_symbol)) |fmhve| {
                        fmhve.allowDynamicShared(tc_fwd_mxf8_hv_smem) catch {};
                        tc_fwd_mxf8_hv_epiq = fmhve;
                    } else |_| {}
                    if (mod.function(tc_d8_mxf8_hv_epiq_split_symbol)) |fmhves| {
                        fmhves.allowDynamicShared(tc_fwd_mxf8_hv_smem) catch {};
                        tc_fwd_mxf8_hv_epiq_split = fmhves;
                    } else |_| {}
                    if (mod.function(tc_d8_mxf8_hv_fast_symbol)) |fmhvf| {
                        fmhvf.allowDynamicShared(tc_fwd_mxf8_hv_smem) catch {};
                        tc_fwd_mxf8_hv_fast = fmhvf;
                    } else |_| {}
                    if (mod.function(tc_d8_mxf8_hv_fast_split_symbol)) |fmhvfs| {
                        fmhvfs.allowDynamicShared(tc_fwd_mxf8_hv_smem) catch {};
                        tc_fwd_mxf8_hv_fast_split = fmhvfs;
                    } else |_| {}
                    if (mod.function(tc_d8_mxf8_hv_fast_epiq_symbol)) |fmhvfe| {
                        fmhvfe.allowDynamicShared(tc_fwd_mxf8_hv_smem) catch {};
                        tc_fwd_mxf8_hv_fast_epiq = fmhvfe;
                    } else |_| {}
                    if (mod.function(tc_d8_mxf8_hv_fast_epiq_split_symbol)) |fmhvfes| {
                        fmhvfes.allowDynamicShared(tc_fwd_mxf8_hv_smem) catch {};
                        tc_fwd_mxf8_hv_fast_epiq_split = fmhvfes;
                    } else |_| {}
                    if (mod.function(tc_d8_mxf8_hv_gr8_symbol)) |fmhv8| {
                        fmhv8.allowDynamicShared(tc_fwd_mxf8_hv_gr8_smem) catch {};
                        fmhv8.setAttribute(.preferred_shared_memory_carveout, 100) catch {};
                        tc_fwd_mxf8_hv_gr8 = fmhv8;
                    } else |_| {}
                    if (mod.function(tc_d8_mxf8_hv_gr8_split_symbol)) |fmhv8s| {
                        fmhv8s.allowDynamicShared(tc_fwd_mxf8_hv_gr8_smem) catch {};
                        fmhv8s.setAttribute(.preferred_shared_memory_carveout, 100) catch {};
                        tc_fwd_mxf8_hv_gr8_split = fmhv8s;
                    } else |_| {}
                    if (mod.function(tc_d8_mxf8_hv_gr8_epiq_symbol)) |fmhv8e| {
                        fmhv8e.allowDynamicShared(tc_fwd_mxf8_hv_gr8_smem) catch {};
                        fmhv8e.setAttribute(.preferred_shared_memory_carveout, 100) catch {};
                        tc_fwd_mxf8_hv_gr8_epiq = fmhv8e;
                    } else |_| {}
                    if (mod.function(tc_d8_mxf8_hv_gr8_epiq_split_symbol)) |fmhv8es| {
                        fmhv8es.allowDynamicShared(tc_fwd_mxf8_hv_gr8_smem) catch {};
                        fmhv8es.setAttribute(.preferred_shared_memory_carveout, 100) catch {};
                        tc_fwd_mxf8_hv_gr8_epiq_split = fmhv8es;
                    } else |_| {}
                    if (mod.function(tc_d8_mxf8_hv_v16_nobar_symbol)) |fn16| {
                        fn16.allowDynamicShared(tc_fwd_mxf8_hv_smem) catch {};
                        tc_fwd_mxf8_hv_v16_nobar = fn16;
                    } else |_| {}
                    if (mod.function(tc_d8_mxf8_hv_v16_nobar_split_symbol)) |fn16s| {
                        fn16s.allowDynamicShared(tc_fwd_mxf8_hv_smem) catch {};
                        tc_fwd_mxf8_hv_v16_nobar_split = fn16s;
                    } else |_| {}
                    if (mod.function(tc_d8_mxf8_hv_v16_nobar_epiq_symbol)) |fn16e| {
                        fn16e.allowDynamicShared(tc_fwd_mxf8_hv_smem) catch {};
                        tc_fwd_mxf8_hv_v16_nobar_epiq = fn16e;
                    } else |_| {}
                    if (mod.function(tc_d8_mxf8_hv_v16_nobar_epiq_split_symbol)) |fn16es| {
                        fn16es.allowDynamicShared(tc_fwd_mxf8_hv_smem) catch {};
                        tc_fwd_mxf8_hv_v16_nobar_epiq_split = fn16es;
                    } else |_| {}
                    split_merge = mod.function(split_merge_symbol) catch null;
                    split_merge_mxf8 = mod.function(split_merge_mxf8_symbol) catch null;
                    split_merge_gr8 = mod.function(split_merge_gr8_symbol) catch null;
                    split_merge_gr8_mxf8 = mod.function(split_merge_gr8_mxf8_symbol) catch null;
                    kv4_dequant = mod.function(kv4_dequant_symbol) catch null;
                    kv4_dequant_paged = mod.function(kv4_dequant_paged_symbol) catch null;
                    kv4_dequant_hk = mod.function(kv4_dequant_hk_symbol) catch null;
                    kv4_dequant_hk_paged = mod.function(kv4_dequant_hk_paged_symbol) catch null;
                    kv4_dequant_qk_fp8 = mod.function(kv4_dequant_qk_fp8_symbol) catch null;
                    kv4_dequant_qk_fp8_paged = mod.function(kv4_dequant_qk_fp8_paged_symbol) catch null;
                    kv4_dequant_k_fp8 = mod.function(kv4_dequant_k_fp8_symbol) catch null;
                    kv4_dequant_k_fp8_paged = mod.function(kv4_dequant_k_fp8_paged_symbol) catch null;
                    kv4_v_pcv_amax = mod.function(kv4_v_pcv_amax_symbol) catch null;
                    kv4_v_pcv_amax_paged = mod.function(kv4_v_pcv_amax_paged_symbol) catch null;
                    kv4_v_pcv_quant = mod.function(kv4_v_pcv_quant_symbol) catch null;
                    kv4_v_pcv_quant_paged = mod.function(kv4_v_pcv_quant_paged_symbol) catch null;
                    kv4_dequant_hv_fp8 = mod.function(kv4_dequant_hv_fp8_symbol) catch null;
                    kv4_dequant_hv_fp8_paged = mod.function(kv4_dequant_hv_fp8_paged_symbol) catch null;

                    if (rope_lut and cuda.kernels.thor_lane.len > 0) {
                        if (cuda.Module.load(d, cuda.kernels.thor_lane)) |lm| {
                            const rlf = lm.function(rope_lut_symbol) catch null;
                            const plf = lm.function(prep_lut_symbol) catch null;
                            const plpf = lm.function(prep_lut_paged_symbol) catch null;
                            if (rlf != null and plf != null and plpf != null) {
                                lane_mod = lm;
                                rope_lut_fn = rlf;
                                prep_lut_fn = plf;
                                prep_lut_paged_fn = plpf;
                            } else {
                                var tmp = lm;
                                tmp.unload();
                            }
                        } else |_| {}
                    }

                    const gpa = std.heap.c_allocator;
                    const st = try gpa.create(KvState);
                    st.* = .{ .gpa = gpa, .d = d };
                    kv_state = st;
                } else |_| {}
            } else |_| {}
        }

        return .{
            .mod = mod,
            .lane_mod = lane_mod,
            .f = f,
            .tc_union = tc_union,
            .tc_union_dyn = tc_union_dyn,
            .tc_union_gr8_dyn = tc_union_gr8_dyn,
            .tc_fwd = tc_fwd,
            .tc_fwd_hk = tc_fwd_hk,
            .tc_fwd_hk_split = tc_fwd_hk_split,
            .tc_fwd_kv4 = tc_fwd_kv4,
            .tc_fwd_kv4_paged = tc_fwd_kv4_paged,
            .tc_fwd_qk_fp8 = tc_fwd_qk_fp8,
            .tc_fwd_qk_fp8_split = tc_fwd_qk_fp8_split,
            .tc_fwd_pcv_fp8 = tc_fwd_pcv_fp8,
            .tc_fwd_pcv_fp8_split = tc_fwd_pcv_fp8_split,
            .tc_fwd_mxf8_hv = tc_fwd_mxf8_hv,
            .tc_fwd_mxf8_hv_split = tc_fwd_mxf8_hv_split,
            .tc_fwd_mxf8_hv_epiq = tc_fwd_mxf8_hv_epiq,
            .tc_fwd_mxf8_hv_epiq_split = tc_fwd_mxf8_hv_epiq_split,
            .tc_fwd_mxf8_hv_fast = tc_fwd_mxf8_hv_fast,
            .tc_fwd_mxf8_hv_fast_split = tc_fwd_mxf8_hv_fast_split,
            .tc_fwd_mxf8_hv_fast_epiq = tc_fwd_mxf8_hv_fast_epiq,
            .tc_fwd_mxf8_hv_fast_epiq_split = tc_fwd_mxf8_hv_fast_epiq_split,
            .tc_fwd_mxf8_hv_gr8 = tc_fwd_mxf8_hv_gr8,
            .tc_fwd_mxf8_hv_gr8_split = tc_fwd_mxf8_hv_gr8_split,
            .tc_fwd_mxf8_hv_gr8_epiq = tc_fwd_mxf8_hv_gr8_epiq,
            .tc_fwd_mxf8_hv_gr8_epiq_split = tc_fwd_mxf8_hv_gr8_epiq_split,
            .tc_fwd_mxf8_hv_v16_nobar = tc_fwd_mxf8_hv_v16_nobar,
            .tc_fwd_mxf8_hv_v16_nobar_split = tc_fwd_mxf8_hv_v16_nobar_split,
            .tc_fwd_mxf8_hv_v16_nobar_epiq = tc_fwd_mxf8_hv_v16_nobar_epiq,
            .tc_fwd_mxf8_hv_v16_nobar_epiq_split = tc_fwd_mxf8_hv_v16_nobar_epiq_split,
            .split_merge = split_merge,
            .split_merge_mxf8 = split_merge_mxf8,
            .split_merge_gr8 = split_merge_gr8,
            .split_merge_gr8_mxf8 = split_merge_gr8_mxf8,
            .kv4_dequant = kv4_dequant,
            .kv4_dequant_paged = kv4_dequant_paged,
            .kv4_dequant_hk = kv4_dequant_hk,
            .kv4_dequant_hk_paged = kv4_dequant_hk_paged,
            .kv4_dequant_qk_fp8 = kv4_dequant_qk_fp8,
            .kv4_dequant_qk_fp8_paged = kv4_dequant_qk_fp8_paged,
            .kv4_dequant_k_fp8 = kv4_dequant_k_fp8,
            .kv4_dequant_k_fp8_paged = kv4_dequant_k_fp8_paged,
            .kv4_v_pcv_amax = kv4_v_pcv_amax,
            .kv4_v_pcv_amax_paged = kv4_v_pcv_amax_paged,
            .kv4_v_pcv_quant = kv4_v_pcv_quant,
            .kv4_v_pcv_quant_paged = kv4_v_pcv_quant_paged,
            .kv4_dequant_hv_fp8 = kv4_dequant_hv_fp8,
            .kv4_dequant_hv_fp8_paged = kv4_dequant_hv_fp8_paged,
            .rope_lut_fn = rope_lut_fn,
            .prep_lut_fn = prep_lut_fn,
            .prep_lut_paged_fn = prep_lut_paged_fn,
            .tc_scratch = tc_scratch,
            .tc_lay = tc_lay,
            .kv_state = kv_state,
            .bf16_kv_max_keys = bf16_kv_max_keys,
            .fp8_mode = fp8_mode,
            .split_tail = split_tail,
            .fuse_gate = fuse_gate,
            .fused_rows = fused_rows,
            .compact_select = compact_select,
            .rope_lut = rope_lut,
            .f1_epiq = f1_epiq,
            .v15_dsa_gr8 = v15_dsa_gr8,
            .v15_dsa_fast_pv = v15_dsa_fast_pv,
            .v16_dsa_nobar = v16_dsa_nobar,
        };
    }

    pub fn unload(t: *ThorAttn) void {
        if (t.kv_state) |st| {
            st.deinit();
            t.kv_state = null;
        }
        if (t.tc_scratch) |*s| s.free();
        if (t.lane_mod) |*lm| lm.unload();
        t.mod.unload();
    }

    pub fn fusedRows(t: ThorAttn) usize {
        return t.fused_rows;
    }

    pub fn useCompactSelect(t: ThorAttn) bool {
        return t.compact_select and t.tc_scratch != null and (t.tc_union_dyn != null or t.tc_union != null);
    }

    pub fn useFusedGate(t: ThorAttn) bool {
        return t.fuse_gate and t.bf16_kv_max_keys > 0 and (t.tc_fwd_qk_fp8 != null or t.tc_fwd_mxf8_hv != null or t.tc_fwd_hk != null or t.tc_fwd_pcv_fp8 != null);
    }

    pub fn compactIdsBufs(t: ThorAttn) ?CompactBufs {
        const sc = t.tc_scratch orelse return null;
        return .{
            .ids = sc.ptr + t.tc_lay.compact_ids,
            .nk = sc.ptr + t.tc_lay.compact_nk,
            .spr = sc.ptr + t.tc_lay.compact_spr,
            .idw = tc_compact_idw,
        };
    }

    pub fn canUseRopeLut(t: ThorAttn, rows: usize) bool {
        return t.rope_lut and t.rope_lut_fn != null and t.prep_lut_fn != null and t.kv_state != null and
            wt.half == 32 and wt.head_dim == 256 and wt.index_dim == 128 and rows >= 4;
    }

    /// Chunk-shared RoPE `cos/sin` LUT + direct NVFP4 KV / optional HK-major KV / optional FP8 Q prep.
    /// Returns true if handled; false falls back cleanly to standard `kv_nvfp4.attnPrep`.
    pub fn prepKv4Lut(
        t: ThorAttn,
        stream: cuda.Stream,
        proj: u64,
        pos_dev: u64,
        pos0: usize,
        qw: u64,
        kw: u64,
        iw: u64,
        inv: u64,
        q: u64,
        kc: u64,
        vc: u64,
        iq: u64,
        ikc: u64,
        eps: f32,
        rows: usize,
        h: Heads,
        cap: usize,
        pg: Pg,
        emit_q_fp8: bool,
        emit_hk_kv: bool,
        skip_q_when_fp8: bool,
    ) !bool {
        if (!t.canUseRopeLut(rows) or !h.eql(.full)) return false;
        const st = t.kv_state orelse return false;
        if (!st.ensureRope(rows)) return false;
        const cos_ptr = st.rope_cos.?.ptr;
        const sin_ptr = st.rope_sin.?.ptr;

        // Recompute RoPE cos/sin LUT at most once per chunk (shared across all 10 QSA layers).
        if (!st.rope_valid or st.rope_pos0 != pos0 or st.rope_rows < rows or st.rope_inv != inv) {
            const total = rows * wt.half;
            var ra: cuda.Args = .{};
            for ([_]u64{ pos_dev, inv, cos_ptr, sin_ptr }) |p| ra.add(p);
            ra.add(@as(c_int, @intCast(rows)));
            ra.add(@as(c_int, @intCast(wt.half)));
            try cuda.launch.launch(t.rope_lut_fn.?, .{
                .grid = .{ .x = @intCast((total + 255) / 256), .y = 1, .z = 1 },
                .block = .{ .x = 256 },
            }, stream, &ra);
            st.rope_valid = true;
            st.rope_pos0 = pos0;
            st.rope_rows = rows;
            st.rope_inv = inv;
        }

        // Optional direct Q_FP8 emission (when FP8 QK attention is active for this chunk).
        var q_fp8_ptr: u64 = 0;
        var q_sc_ptr: u64 = 0;
        const active_mode = t.effectiveFp8Mode();
        if (emit_q_fp8 and active_mode != .off and st.ensureQFp8(rows, h.q)) {
            q_fp8_ptr = st.q_fp8.?.ptr;
            q_sc_ptr = st.q_sc.?.ptr;
        }
        st.q_fp8_valid = (q_fp8_ptr != 0);
        st.q_fp8_kc = kc;
        st.q_fp8_pos0 = pos0;
        st.q_fp8_rows = rows;
        st.epiq_active = false;

        // Optional direct HK-major KV emission for [pos0, lim_all), eliminating current-chunk KV4 dequant.
        var hk_mode: c_int = 0;
        var hk_stride: usize = 0;
        var k_hk_ptr: u64 = 0;
        var k_sc_hk_ptr: u64 = 0;
        var v_hk_ptr: u64 = 0;
        var v_sc_hk_ptr: u64 = 0;
        const lim_all = keyLimit(pos0 + rows, cap);
        if (emit_hk_kv and t.bf16_kv_max_keys > 0 and lim_all <= t.bf16_kv_max_keys and st.ensure(t.bf16_kv_max_keys, h.kv, active_mode)) {
            hk_stride = st.alloc_keys;
            k_hk_ptr = st.k_buf.?.ptr;
            switch (active_mode) {
                .off => {
                    hk_mode = 1;
                    v_hk_ptr = st.v_buf.?.ptr;
                },
                .qk => {
                    hk_mode = 2;
                    k_sc_hk_ptr = st.k_sc.?.ptr;
                    v_hk_ptr = st.v_buf.?.ptr;
                },
                .all_pcv => {
                    hk_mode = 3;
                    k_sc_hk_ptr = st.k_sc.?.ptr;
                },
                .mxf8_hv => {
                    hk_mode = 4;
                    k_sc_hk_ptr = st.k_sc.?.ptr;
                    v_hk_ptr = st.v_buf.?.ptr;
                    v_sc_hk_ptr = st.v_sc.?.ptr;
                },
            }
            // Invalidate previous layer's scratch state and record direct range [pos0, lim_all).
            st.last_kc = 0;
            st.pcv_v_kc = 0;
            st.direct_kc = kc;
            st.direct_vc = vc;
            st.direct_pg_pt = pg.pt;
            st.direct_kv = h.kv;
            st.direct_mode = active_mode;
            st.direct_t0 = pos0;
            st.direct_t1 = lim_all;
            st.prefix_done = 0;
        }

        const q_bf16_arg: u64 = if (skip_q_when_fp8 and q_fp8_ptr != 0) 0 else q;
        var pa: cuda.Args = .{};
        for ([_]u64{ proj, pos_dev, qw, kw, iw, cos_ptr, sin_ptr, q_bf16_arg, q_fp8_ptr, q_sc_ptr, kc, vc, k_hk_ptr, k_sc_hk_ptr, v_hk_ptr, v_sc_hk_ptr, iq, ikc }) |p| pa.add(p);
        pa.add(eps);
        for ([_]usize{ rows, h.projN(), h.q, h.kv, wt.index_heads, wt.index_dim, wt.half }) |v| pa.add(@as(c_int, @intCast(v)));
        pa.add(hk_mode);
        pa.add(@as(c_int, @intCast(hk_stride)));
        if (pg.pt != 0) pa.add(pg);
        const f_prep = if (pg.pt != 0) t.prep_lut_paged_fn.? else t.prep_lut_fn.?;
        try cuda.launch.launch(f_prep, .{
            .grid = .{ .x = @intCast((rows + 3) / 4), .y = @intCast(h.q + h.kv + wt.index_heads + 1), .z = 1 },
            .block = .{ .x = 128 },
        }, stream, &pa);
        return true;
    }

    pub fn effectiveFp8Mode(t: ThorAttn) Fp8Mode {
        return switch (t.fp8_mode) {
            .off => .off,
            .qk => if (t.tc_fwd_qk_fp8 != null and t.kv4_dequant_qk_fp8 != null) .qk else .off,
            .mxf8_hv => if (t.tc_fwd_mxf8_hv != null and t.kv4_dequant_hv_fp8 != null) .mxf8_hv else if (t.tc_fwd_qk_fp8 != null and t.kv4_dequant_qk_fp8 != null) .qk else .off,
            .all_pcv => if (t.tc_fwd_pcv_fp8 != null and t.kv4_dequant_k_fp8 != null and t.kv4_v_pcv_amax != null and t.kv4_v_pcv_quant != null) .all_pcv else if (t.tc_fwd_qk_fp8 != null and t.kv4_dequant_qk_fp8 != null) .qk else .off,
        };
    }

    fn launchUnion(t: ThorAttn, stream: cuda.Stream, ids: u64, nk: u64, sparse: u64, pos: u64, rows: usize, idw_arg: c_int, pt: u64, seqk: u64, bits: u64, g: usize, lim: usize) !void {
        var ua: cuda.Args = .{};
        for ([_]u64{ ids, nk, sparse, pos }) |p| ua.add(p);
        ua.add(@as(c_int, @intCast(rows)));
        ua.add(idw_arg);
        for ([_]u64{ pt, seqk, bits }) |p| ua.add(p);
        if (t.tc_union_dyn) |ufd| {
            const mw = dynMw(lim);
            ua.add(@as(c_int, @intCast(mw)));
            try cuda.launch.launch(ufd, .{
                .grid = .{ .x = @intCast(g), .y = 1, .z = 1 },
                .block = .{ .x = tc_union_threads },
                .shared = unionSmem(mw),
            }, stream, &ua);
            return;
        }
        try cuda.launch.launch(t.tc_union.?, .{
            .grid = .{ .x = @intCast(g), .y = 1, .z = 1 },
            .block = .{ .x = tc_union_threads },
            .shared = tc_union_smem,
        }, stream, &ua);
    }

    fn launchUnionGr8(t: ThorAttn, stream: cuda.Stream, ids: u64, nk: u64, sparse: u64, pos: u64, rows: usize, idw_arg: c_int, pt: u64, seqk: u64, bits: u64, g8: usize, lim: usize) !void {
        var ua: cuda.Args = .{};
        for ([_]u64{ ids, nk, sparse, pos }) |p| ua.add(p);
        ua.add(@as(c_int, @intCast(rows)));
        ua.add(idw_arg);
        for ([_]u64{ pt, seqk, bits }) |p| ua.add(p);
        const mw = dynMw(lim);
        ua.add(@as(c_int, @intCast(mw)));
        try cuda.launch.launch(t.tc_union_gr8_dyn.?, .{
            .grid = .{ .x = @intCast(g8), .y = 1, .z = 1 },
            .block = .{ .x = tc_union_gr8_threads },
            .shared = unionGr8Smem(mw),
        }, stream, &ua);
    }

    fn launchSplitMergeWith(f: cuda.Function, block_x: u32, stream: cuda.Stream, sp: SplitSpec, out: u64, rows: usize, plan: SplitPlan, gate_p: u64, gate_pw: usize) !void {
        var ma: cuda.Args = .{};
        for ([_]u64{ sp.po, sp.pm, sp.pl, out }) |p| ma.add(p);
        ma.add(@as(c_int, @intCast(rows)));
        ma.add(@as(c_int, @intCast(wt.q_heads)));
        ma.add(sp.n_full);
        ma.add(sp.g_groups);
        ma.add(sp.split_s);
        ma.add(gate_p);
        ma.add(@as(c_int, @intCast(gate_pw)));
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(plan.rem), .y = 1, .z = 1 }, .block = .{ .x = block_x } }, stream, &ma);
    }

    fn launchSplitMerge(t: ThorAttn, stream: cuda.Stream, sp: SplitSpec, out: u64, rows: usize, plan: SplitPlan, gate_p: u64, gate_pw: usize) !void {
        return launchSplitMergeWith(t.split_merge.?, 256, stream, sp, out, rows, plan, gate_p, gate_pw);
    }

    fn launchSplitMergeMxf8With(f: cuda.Function, block_x: u32, stream: cuda.Stream, sp: SplitSpec, x_q: u64, x_sf: u64, row_off: usize, rows: usize, plan: SplitPlan, gate_p: u64, gate_pw: usize) !void {
        var ma: cuda.Args = .{};
        for ([_]u64{ sp.po, sp.pm, sp.pl, x_q, x_sf }) |p| ma.add(p);
        ma.add(@as(c_int, @intCast(row_off)));
        ma.add(@as(c_int, @intCast(rows)));
        ma.add(@as(c_int, @intCast(wt.q_heads)));
        ma.add(sp.n_full);
        ma.add(sp.g_groups);
        ma.add(sp.split_s);
        ma.add(gate_p);
        ma.add(@as(c_int, @intCast(gate_pw)));
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(plan.rem), .y = 1, .z = 1 }, .block = .{ .x = block_x } }, stream, &ma);
    }

    fn launchSplitMergeMxf8(t: ThorAttn, stream: cuda.Stream, sp: SplitSpec, x_q: u64, x_sf: u64, row_off: usize, rows: usize, plan: SplitPlan, gate_p: u64, gate_pw: usize) !void {
        return launchSplitMergeMxf8With(t.split_merge_mxf8.?, 256, stream, sp, x_q, x_sf, row_off, rows, plan, gate_p, gate_pw);
    }

    /// Resolve incremental range `[t0, t1)` that must still be dequantized from `KC/VC` into `st`'s HK-major buffer.
    fn computeDequantRange(st: *KvState, kc: u64, vc: u64, pg_pt: u64, kv: usize, mode: Fp8Mode, pos: u64, lim: usize) struct { t0: usize, t1: usize, used_direct: bool } {
        const direct_hit = st.direct_kc == kc and st.direct_vc == vc and st.direct_pg_pt == pg_pt and
            st.direct_kv == kv and st.direct_mode == mode and lim <= st.direct_t1;
        if (direct_hit) {
            const need_prefix = @min(lim, st.direct_t0);
            if (need_prefix > st.prefix_done) {
                return .{ .t0 = st.prefix_done, .t1 = need_prefix, .used_direct = true };
            }
            return .{ .t0 = 0, .t1 = 0, .used_direct = true };
        }
        st.clearDirect();
        const reuse = st.last_kc == kc and st.last_vc == vc and st.last_pg_pt == pg_pt and
            st.last_kv == kv and st.alloc_mode == mode and pos > st.last_pos and lim > st.last_keys;
        const t0: usize = if (reuse) st.last_keys else 0;
        return .{ .t0 = t0, .t1 = lim, .used_direct = false };
    }

    fn recordDequantDone(st: *KvState, kc: u64, vc: u64, pg_pt: u64, kv: usize, pos: u64, lim: usize, used_direct: bool, t1: usize) void {
        if (used_direct) {
            if (t1 > st.prefix_done) st.prefix_done = t1;
        } else {
            st.last_kc = kc;
            st.last_vc = vc;
            st.last_pg_pt = pg_pt;
            st.last_kv = kv;
            st.last_keys = lim;
            st.last_pos = pos;
        }
    }

    /// Extended sm_110a tcgen05 16-row union-paged QSA over NVFP4 KV cache with compact block IDs,
    /// direct RoPE-LUT Q_FP8 / HK-major KV reuse, Wave-Tail Split-K, and optional fused `attnGate` epilogue.
    pub fn runKv4Opt(
        t: ThorAttn,
        stream: cuda.Stream,
        q: u64,
        kc: u64,
        vc: u64,
        pos: u64,
        ao_out: u64,
        gated_out: u64,
        ids: u64,
        nk: u64,
        sparse: u64,
        rows: usize,
        kv: usize,
        keys: usize,
        cap: usize,
        pg: Pg,
        idw_arg: c_int,
        gate_p: u64,
        gate_pw: usize,
        q_row_off: usize,
        layer_lim: usize,
        epiq_out_w: ?cuda.qmmf.Weight,
    ) !RunResult {
        if (rows == 0) return if (gate_p != 0 and gated_out != 0) .done_fused_gate else .done_unfused;
        const fwd_kv4_fn = if (pg.pt != 0) t.tc_fwd_kv4_paged else t.tc_fwd_kv4;
        if (t.tc_union == null or fwd_kv4_fn == null or t.tc_scratch == null or rows < tc_min_rows or rows > tc_max_rows or keys > tc_key_reach or wt.q_heads / kv != 8) {
            return .not_handled;
        }
        const g = (rows + tc_gr - 1) / tc_gr;
        const s = t.tc_scratch.?.ptr;
        const pt = s + t.tc_lay.pt;
        const bits = s + t.tc_lay.bits;
        const seqk = s + t.tc_lay.seqk;
        const lim = keyLimit(keys, cap);
        const eff_layer_lim = @max(lim, keyLimit(layer_lim, cap));
        const want_gate = t.fuse_gate and gate_p != 0 and gated_out != 0;
        const out_hk: u64 = if (want_gate) gated_out else ao_out;
        const gp_arg: u64 = if (want_gate) gate_p else 0;
        const gpw_arg: usize = if (want_gate) gate_pw else 0;
        const mode = t.effectiveFp8Mode();

        // Check if pre-quantized Q_FP8 is valid for this layer, position offset, and row slice.
        var q_fp8_ptr: u64 = 0;
        var q_sc_ptr: u64 = 0;
        if (mode != .off) {
            if (t.kv_state) |st| {
                if (st.q_fp8_valid and st.q_fp8_kc == kc and st.q_fp8_pos0 + q_row_off + rows == keys and
                    q_row_off + rows <= st.q_fp8_rows and st.q_fp8 != null and st.q_sc != null)
                {
                    q_fp8_ptr = st.q_fp8.?.ptr + q_row_off * wt.q_heads * wt.head_dim;
                    q_sc_ptr = st.q_sc.?.ptr + q_row_off * wt.q_heads * 4;
                }
            }
        }

        // 1) DEFAULT: Hybrid FP8-QK (516 TF) + exact BF16-PV (258 TF) — 21.9 MiB/head L2-fit, zero c_run bug.
        if (mode == .qk and t.bf16_kv_max_keys > 0 and lim <= t.bf16_kv_max_keys and t.tc_fwd_qk_fp8 != null) {
            const dq_qk = if (pg.pt != 0) t.kv4_dequant_qk_fp8_paged else t.kv4_dequant_qk_fp8;
            if (dq_qk != null) {
                if (t.kv_state) |st| {
                    if (st.ensure(t.bf16_kv_max_keys, kv, .qk)) {
                        const kf = st.k_buf.?.ptr;
                        const ksc = st.k_sc.?.ptr;
                        const vb = st.v_buf.?.ptr;
                        const tok_stride = st.alloc_keys;
                        const rng = computeDequantRange(st, kc, vc, pg.pt, kv, .qk, pos, lim);
                        if (rng.t1 > rng.t0) {
                            const count = rng.t1 - rng.t0;
                            var da: cuda.Args = .{};
                            for ([_]u64{ kc, vc, kf, ksc, vb }) |p| da.add(p);
                            da.add(@as(c_int, @intCast(rng.t0)));
                            da.add(@as(c_int, @intCast(count)));
                            da.add(@as(c_int, @intCast(kv)));
                            da.add(@as(c_int, @intCast(tok_stride)));
                            if (pg.pt != 0) da.add(pg);
                            try cuda.launch.launch(dq_qk.?, .{
                                .grid = .{ .x = @intCast((count + 3) / 4), .y = @intCast(kv), .z = 1 },
                                .block = .{ .x = 256 },
                            }, stream, &da);
                        }
                        recordDequantDone(st, kc, vc, pg.pt, kv, pos, lim, rng.used_direct, rng.t1);

                        try t.launchUnion(stream, ids, nk, sparse, pos, rows, idw_arg, pt, seqk, bits, g, lim);

                        if (t.split_tail and t.tc_fwd_qk_fp8_split != null and t.split_merge != null) {
                            if (splitTailPlan(g * kv, lim)) |plan| {
                                if (st.ensureSplit()) |sbuf| {
                                    const slay = SplitLayout.of(max_split_slices);
                                    const sp: SplitSpec = .{
                                        .po = sbuf + slay.po,
                                        .pm = sbuf + slay.pm,
                                        .pl = sbuf + slay.pl,
                                        .n_full = @intCast(plan.n_full),
                                        .g_groups = @intCast(g),
                                        .split_s = @intCast(plan.split_s),
                                    };
                                    var fa: cuda.Args = .{};
                                    for ([_]u64{ q, q_fp8_ptr, q_sc_ptr, kf, ksc, vb, pt, seqk, bits, out_hk }) |p| fa.add(p);
                                    fa.add(@as(c_int, @intCast(rows)));
                                    fa.add(@as(c_int, @intCast(wt.q_heads)));
                                    fa.add(@as(c_int, @intCast(kv)));
                                    fa.add(@as(f32, 0.0625));
                                    fa.add(@as(c_int, @intCast(lim)));
                                    fa.add(@as(c_int, @intCast(tok_stride)));
                                    fa.add(sp);
                                    fa.add(gp_arg);
                                    fa.add(@as(c_int, @intCast(gpw_arg)));
                                    try cuda.launch.launch(t.tc_fwd_qk_fp8_split.?, .{
                                        .grid = .{ .x = @intCast(plan.total_ctas), .y = 1, .z = 1 },
                                        .block = .{ .x = tc_fwd_threads },
                                        .shared = tc_fwd_qk_fp8_smem,
                                    }, stream, &fa);
                                    try t.launchSplitMerge(stream, sp, out_hk, rows, plan, gp_arg, gpw_arg);
                                    return if (want_gate) .done_fused_gate else .done_unfused;
                                }
                            }
                        }

                        var fa: cuda.Args = .{};
                        for ([_]u64{ q, q_fp8_ptr, q_sc_ptr, kf, ksc, vb, pt, seqk, bits, out_hk }) |p| fa.add(p);
                        fa.add(@as(c_int, @intCast(rows)));
                        fa.add(@as(c_int, @intCast(wt.q_heads)));
                        fa.add(@as(c_int, @intCast(kv)));
                        fa.add(@as(f32, 0.0625));
                        fa.add(@as(c_int, @intCast(lim)));
                        fa.add(@as(c_int, @intCast(tok_stride)));
                        fa.add(gp_arg);
                        fa.add(@as(c_int, @intCast(gpw_arg)));
                        try cuda.launch.launch(t.tc_fwd_qk_fp8.?, .{
                            .grid = .{ .x = @intCast(g), .y = @intCast(kv), .z = 1 },
                            .block = .{ .x = tc_fwd_threads },
                            .shared = tc_fwd_qk_fp8_smem,
                        }, stream, &fa);
                        return if (want_gate) .done_fused_gate else .done_unfused;
                    }
                }
            }
        }

        // 1b) OPT-IN: Hadamard-256 Per-Token V_FP8 + Hardware MXFP8 Block-32 P (`TF_THOR_ATTN_FP8=mxf8_hv`) — 14.6 MiB/head, 516 TF QK & PV, 100% causal.
        if (mode == .mxf8_hv and t.bf16_kv_max_keys > 0 and lim <= t.bf16_kv_max_keys and t.tc_fwd_mxf8_hv != null) {
            const dq_hv = if (pg.pt != 0) t.kv4_dequant_hv_fp8_paged else t.kv4_dequant_hv_fp8;
            if (dq_hv != null) {
                if (t.kv_state) |st| {
                    if (st.ensure(t.bf16_kv_max_keys, kv, .mxf8_hv)) {
                        const kf = st.k_buf.?.ptr;
                        const ksc = st.k_sc.?.ptr;
                        const vf = st.v_buf.?.ptr;
                        const vsc = st.v_sc.?.ptr;
                        const tok_stride = st.alloc_keys;
                        const rng = computeDequantRange(st, kc, vc, pg.pt, kv, .mxf8_hv, pos, lim);
                        if (rng.t1 > rng.t0) {
                            const count = rng.t1 - rng.t0;
                            var da: cuda.Args = .{};
                            for ([_]u64{ kc, vc, kf, ksc, vf, vsc }) |p| da.add(p);
                            da.add(@as(c_int, @intCast(rng.t0)));
                            da.add(@as(c_int, @intCast(count)));
                            da.add(@as(c_int, @intCast(kv)));
                            da.add(@as(c_int, @intCast(tok_stride)));
                            if (pg.pt != 0) da.add(pg);
                            try cuda.launch.launch(dq_hv.?, .{
                                .grid = .{ .x = @intCast((count + 3) / 4), .y = @intCast(kv), .z = 1 },
                                .block = .{ .x = 256 },
                            }, stream, &da);
                        }
                        recordDequantDone(st, kc, vc, pg.pt, kv, pos, lim, rng.used_direct, rng.t1);

                        // Select V15-P3a (GR=8) -> V16-P3b (GR=16 NOBAR) -> V15-P3b (Fast PV) -> V14 default.
                        const use_gr8 = t.v15_dsa_gr8 and t.tc_union_gr8_dyn != null and t.tc_fwd_mxf8_hv_gr8 != null;
                        const use_v16_nobar = !use_gr8 and t.v16_dsa_nobar and t.tc_fwd_mxf8_hv_v16_nobar != null;
                        const use_fast = !use_gr8 and !use_v16_nobar and t.v15_dsa_fast_pv and t.tc_fwd_mxf8_hv_fast != null;
                        const hv_g: usize = if (use_gr8) (rows + tc_gr8 - 1) / tc_gr8 else g;
                        const hv_threads: u32 = if (use_gr8) tc_fwd_mxf8_hv_gr8_threads else tc_fwd_mxf8_hv_threads;
                        const hv_smem: u32 = if (use_gr8) tc_fwd_mxf8_hv_gr8_smem else tc_fwd_mxf8_hv_smem;
                        const hv_merge_threads: u32 = if (use_gr8) 128 else 256;
                        const hv_fwd: cuda.Function = if (use_gr8) t.tc_fwd_mxf8_hv_gr8.? else if (use_v16_nobar) t.tc_fwd_mxf8_hv_v16_nobar.? else if (use_fast) t.tc_fwd_mxf8_hv_fast.? else t.tc_fwd_mxf8_hv.?;
                        const hv_fwd_split: ?cuda.Function = if (use_gr8) t.tc_fwd_mxf8_hv_gr8_split else if (use_v16_nobar) t.tc_fwd_mxf8_hv_v16_nobar_split else if (use_fast) t.tc_fwd_mxf8_hv_fast_split else t.tc_fwd_mxf8_hv_split;
                        const hv_fwd_epiq: ?cuda.Function = if (use_gr8) t.tc_fwd_mxf8_hv_gr8_epiq else if (use_v16_nobar) t.tc_fwd_mxf8_hv_v16_nobar_epiq else if (use_fast) t.tc_fwd_mxf8_hv_fast_epiq else t.tc_fwd_mxf8_hv_epiq;
                        const hv_fwd_epiq_split: ?cuda.Function = if (use_gr8) t.tc_fwd_mxf8_hv_gr8_epiq_split else if (use_v16_nobar) t.tc_fwd_mxf8_hv_v16_nobar_epiq_split else if (use_fast) t.tc_fwd_mxf8_hv_fast_epiq_split else t.tc_fwd_mxf8_hv_epiq_split;
                        const hv_merge: ?cuda.Function = if (use_gr8) t.split_merge_gr8 else t.split_merge;
                        const hv_merge_mxf8: ?cuda.Function = if (use_gr8) t.split_merge_gr8_mxf8 else t.split_merge_mxf8;

                        // V13-F1 direct MXFP8 epilogue fusion: emit row-major E4M3 + swizzled 128x4 UE8M0 straight into
                        // thor_lane scratch across all g0 groups of this layer, skipping BF16 s.gated + standalone quant.
                        // W15D fix: acquire per-weight via `tryAcquireWeightMxfp8(stream, total_rows, out_w)` (matching GDN F2)
                        // instead of global `tryAcquireOutProjMxfp8` (which `attachMtp`'s RHT4 MTP `o_proj` poisoned to
                        // `out_proj_all_mx8 = false` on `serve`, silently killing EPIQ_MXF8 on all 10 main QSA layers).
                        if (q_row_off == 0) {
                            st.epiq_active = false;
                            const total_rows = epiqTotalRows(rows, keys, layer_lim);
                            const eff_group: usize = if (total_rows > rows) rows else t.fused_rows;
                            if (epiq_out_w) |out_w| {
                                if (total_rows >= rows and wt.q_heads * wt.head_dim == 4096 and out_w.k == 4096 and
                                    canUseEpiqMxf8(t.f1_epiq, want_gate, hv_fwd_epiq != null, total_rows, eff_group, eff_layer_lim, t.bf16_kv_max_keys))
                                {
                                    if (cuda.thor_lane.tryAcquireWeightMxfp8(stream, total_rows, out_w)) |sl| {
                                        if ((total_rows & 127) != 0) {
                                            const last_tile = total_rows >> 7;
                                            const tile_bytes = (sl.cp >> 2) * 512;
                                            try stream.d.check(stream.d.api.cuMemsetD8Async(sl.x_sf + last_tile * tile_bytes, 0x7F, tile_bytes, stream.handle), "cuMemsetD8Async(epiq_sf_pad)");
                                        }
                                        st.epiq_active = true;
                                        st.epiq_kc = kc;
                                        st.epiq_pg_pt = pg.pt;
                                        st.epiq_gated_base = gated_out;
                                        st.epiq_total_rows = total_rows;
                                        st.epiq_x_q = sl.x_q;
                                        st.epiq_x_sf = sl.x_sf;
                                    }
                                }
                            }
                        }
                        const epiq_this = st.epiq_active and st.epiq_kc == kc and st.epiq_pg_pt == pg.pt and q_row_off + rows <= st.epiq_total_rows;
                        if (use_gr8) {
                            try t.launchUnionGr8(stream, ids, nk, sparse, pos, rows, idw_arg, pt, seqk, bits, hv_g, lim);
                        } else {
                            try t.launchUnion(stream, ids, nk, sparse, pos, rows, idw_arg, pt, seqk, bits, g, lim);
                        }

                        if (epiq_this) {
                            const finish_epiq = (q_row_off + rows == st.epiq_total_rows);
                            if (t.split_tail and hv_fwd_epiq_split != null and hv_merge_mxf8 != null) {
                                if (splitTailPlan(hv_g * kv, lim)) |plan| {
                                    if (st.ensureSplit()) |sbuf| {
                                        const slay = SplitLayout.of(max_split_slices);
                                        const sp: SplitSpec = .{
                                            .po = sbuf + slay.po,
                                            .pm = sbuf + slay.pm,
                                            .pl = sbuf + slay.pl,
                                            .n_full = @intCast(plan.n_full),
                                            .g_groups = @intCast(hv_g),
                                            .split_s = @intCast(plan.split_s),
                                        };
                                        var fa: cuda.Args = .{};
                                        for ([_]u64{ q, q_fp8_ptr, q_sc_ptr, kf, vf, ksc, vsc, pt, seqk, bits, st.epiq_x_q, st.epiq_x_sf }) |p| fa.add(p);
                                        fa.add(@as(c_int, @intCast(q_row_off)));
                                        fa.add(@as(c_int, @intCast(rows)));
                                        fa.add(@as(c_int, @intCast(wt.q_heads)));
                                        fa.add(@as(c_int, @intCast(kv)));
                                        fa.add(@as(f32, 0.0625));
                                        fa.add(@as(c_int, @intCast(lim)));
                                        fa.add(@as(c_int, @intCast(tok_stride)));
                                        fa.add(sp);
                                        fa.add(gp_arg);
                                        fa.add(@as(c_int, @intCast(gpw_arg)));
                                        try cuda.launch.launch(hv_fwd_epiq_split.?, .{
                                            .grid = .{ .x = @intCast(plan.total_ctas), .y = 1, .z = 1 },
                                            .block = .{ .x = hv_threads },
                                            .shared = hv_smem,
                                        }, stream, &fa);
                                        try launchSplitMergeMxf8With(hv_merge_mxf8.?, hv_merge_threads, stream, sp, st.epiq_x_q, st.epiq_x_sf, q_row_off, rows, plan, gp_arg, gpw_arg);
                                        if (finish_epiq) {
                                            cuda.thor_lane.publishPrequantGlobal(stream, st.epiq_gated_base, 4096, st.epiq_total_rows, 4096, st.epiq_x_q, st.epiq_x_sf, .mx8, 1);
                                            st.epiq_active = false;
                                        }
                                        return .done_fused_gate;
                                    }
                                }
                            }
                            var fa: cuda.Args = .{};
                            for ([_]u64{ q, q_fp8_ptr, q_sc_ptr, kf, vf, ksc, vsc, pt, seqk, bits, st.epiq_x_q, st.epiq_x_sf }) |p| fa.add(p);
                            fa.add(@as(c_int, @intCast(q_row_off)));
                            fa.add(@as(c_int, @intCast(rows)));
                            fa.add(@as(c_int, @intCast(wt.q_heads)));
                            fa.add(@as(c_int, @intCast(kv)));
                            fa.add(@as(f32, 0.0625));
                            fa.add(@as(c_int, @intCast(lim)));
                            fa.add(@as(c_int, @intCast(tok_stride)));
                            fa.add(gp_arg);
                            fa.add(@as(c_int, @intCast(gpw_arg)));
                            try cuda.launch.launch(hv_fwd_epiq.?, .{
                                .grid = .{ .x = @intCast(hv_g), .y = @intCast(kv), .z = 1 },
                                .block = .{ .x = hv_threads },
                                .shared = hv_smem,
                            }, stream, &fa);
                            if (finish_epiq) {
                                cuda.thor_lane.publishPrequantGlobal(stream, st.epiq_gated_base, 4096, st.epiq_total_rows, 4096, st.epiq_x_q, st.epiq_x_sf, .mx8, 1);
                                st.epiq_active = false;
                            }
                            return .done_fused_gate;
                        }

                        if (t.split_tail and hv_fwd_split != null and hv_merge != null) {
                            if (splitTailPlan(hv_g * kv, lim)) |plan| {
                                if (st.ensureSplit()) |sbuf| {
                                    const slay = SplitLayout.of(max_split_slices);
                                    const sp: SplitSpec = .{
                                        .po = sbuf + slay.po,
                                        .pm = sbuf + slay.pm,
                                        .pl = sbuf + slay.pl,
                                        .n_full = @intCast(plan.n_full),
                                        .g_groups = @intCast(hv_g),
                                        .split_s = @intCast(plan.split_s),
                                    };
                                    var fa: cuda.Args = .{};
                                    for ([_]u64{ q, q_fp8_ptr, q_sc_ptr, kf, vf, ksc, vsc, pt, seqk, bits, out_hk }) |p| fa.add(p);
                                    fa.add(@as(c_int, @intCast(rows)));
                                    fa.add(@as(c_int, @intCast(wt.q_heads)));
                                    fa.add(@as(c_int, @intCast(kv)));
                                    fa.add(@as(f32, 0.0625));
                                    fa.add(@as(c_int, @intCast(lim)));
                                    fa.add(@as(c_int, @intCast(tok_stride)));
                                    fa.add(sp);
                                    fa.add(gp_arg);
                                    fa.add(@as(c_int, @intCast(gpw_arg)));
                                    try cuda.launch.launch(hv_fwd_split.?, .{
                                        .grid = .{ .x = @intCast(plan.total_ctas), .y = 1, .z = 1 },
                                        .block = .{ .x = hv_threads },
                                        .shared = hv_smem,
                                    }, stream, &fa);
                                    try launchSplitMergeWith(hv_merge.?, hv_merge_threads, stream, sp, out_hk, rows, plan, gp_arg, gpw_arg);
                                    return if (want_gate) .done_fused_gate else .done_unfused;
                                }
                            }
                        }

                        var fa: cuda.Args = .{};
                        for ([_]u64{ q, q_fp8_ptr, q_sc_ptr, kf, vf, ksc, vsc, pt, seqk, bits, out_hk }) |p| fa.add(p);
                        fa.add(@as(c_int, @intCast(rows)));
                        fa.add(@as(c_int, @intCast(wt.q_heads)));
                        fa.add(@as(c_int, @intCast(kv)));
                        fa.add(@as(f32, 0.0625));
                        fa.add(@as(c_int, @intCast(lim)));
                        fa.add(@as(c_int, @intCast(tok_stride)));
                        fa.add(gp_arg);
                        fa.add(@as(c_int, @intCast(gpw_arg)));
                        try cuda.launch.launch(hv_fwd, .{
                            .grid = .{ .x = @intCast(hv_g), .y = @intCast(kv), .z = 1 },
                            .block = .{ .x = hv_threads },
                            .shared = hv_smem,
                        }, stream, &fa);
                        return if (want_gate) .done_fused_gate else .done_unfused;
                    }
                }
            }
        }

        // 2) OPT-IN: Per-Channel-V 516 TF FP8 K + FP8 V (`TF_THOR_ATTN_FP8=all_pcv`) — 14.6 MiB/head, zero c_run bug.
        if (mode == .all_pcv and t.bf16_kv_max_keys > 0 and eff_layer_lim <= t.bf16_kv_max_keys and t.tc_fwd_pcv_fp8 != null) {
            const dq_k = if (pg.pt != 0) t.kv4_dequant_k_fp8_paged else t.kv4_dequant_k_fp8;
            const am_v = if (pg.pt != 0) t.kv4_v_pcv_amax_paged else t.kv4_v_pcv_amax;
            const qv_fn = if (pg.pt != 0) t.kv4_v_pcv_quant_paged else t.kv4_v_pcv_quant;
            if (dq_k != null and am_v != null and qv_fn != null) {
                if (t.kv_state) |st| {
                    if (st.ensure(t.bf16_kv_max_keys, kv, .all_pcv)) {
                        const kf = st.k_buf.?.ptr;
                        const ksc = st.k_sc.?.ptr;
                        const vf = st.v_buf.?.ptr;
                        const vam = st.v_amax.?.ptr;
                        const vsc = st.v_pcv_sc.?.ptr;
                        const tok_stride = st.alloc_keys;

                        const rng = computeDequantRange(st, kc, vc, pg.pt, kv, .all_pcv, pos, lim);
                        if (rng.t1 > rng.t0) {
                            const count = rng.t1 - rng.t0;
                            var dk: cuda.Args = .{};
                            for ([_]u64{ kc, kf, ksc }) |p| dk.add(p);
                            dk.add(@as(c_int, @intCast(rng.t0)));
                            dk.add(@as(c_int, @intCast(count)));
                            dk.add(@as(c_int, @intCast(kv)));
                            dk.add(@as(c_int, @intCast(tok_stride)));
                            if (pg.pt != 0) dk.add(pg);
                            try cuda.launch.launch(dq_k.?, .{
                                .grid = .{ .x = @intCast((count + 7) / 8), .y = @intCast(kv), .z = 1 },
                                .block = .{ .x = 256 },
                            }, stream, &dk);
                        }
                        recordDequantDone(st, kc, vc, pg.pt, kv, pos, lim, rng.used_direct, rng.t1);

                        // Materialize Per-Channel-V FP8 V + V_PCV_SC once per layer for [0, eff_layer_lim).
                        const pcv_hit = st.pcv_v_kc == kc and st.pcv_v_vc == vc and st.pcv_v_pg_pt == pg.pt and
                            st.pcv_v_kv == kv and st.pcv_v_lim >= lim;
                        if (!pcv_hit) {
                            const v_lim = eff_layer_lim;
                            try stream.d.check(stream.d.api.cuMemsetD32Async(vam, 0, kv * wt.head_dim, stream.handle), "cuMemsetD32Async(v_amax)");
                            var aa: cuda.Args = .{};
                            for ([_]u64{ vc, vam }) |p| aa.add(p);
                            aa.add(@as(c_int, @intCast(v_lim)));
                            aa.add(@as(c_int, @intCast(kv)));
                            if (pg.pt != 0) aa.add(pg);
                            const gx_am = @min(@as(usize, 32), (v_lim + 7) / 8);
                            try cuda.launch.launch(am_v.?, .{
                                .grid = .{ .x = @intCast(@max(@as(usize, 1), gx_am)), .y = @intCast(kv), .z = 1 },
                                .block = .{ .x = 256 },
                            }, stream, &aa);

                            var qa: cuda.Args = .{};
                            for ([_]u64{ vc, vam, vf, vsc }) |p| qa.add(p);
                            qa.add(@as(c_int, @intCast(v_lim)));
                            qa.add(@as(c_int, @intCast(kv)));
                            qa.add(@as(c_int, @intCast(tok_stride)));
                            if (pg.pt != 0) qa.add(pg);
                            try cuda.launch.launch(qv_fn.?, .{
                                .grid = .{ .x = @intCast((v_lim + 7) / 8), .y = @intCast(kv), .z = 1 },
                                .block = .{ .x = 256 },
                            }, stream, &qa);

                            st.pcv_v_kc = kc;
                            st.pcv_v_vc = vc;
                            st.pcv_v_pg_pt = pg.pt;
                            st.pcv_v_kv = kv;
                            st.pcv_v_lim = v_lim;
                        }

                        try t.launchUnion(stream, ids, nk, sparse, pos, rows, idw_arg, pt, seqk, bits, g, lim);

                        if (t.split_tail and t.tc_fwd_pcv_fp8_split != null and t.split_merge != null) {
                            if (splitTailPlan(g * kv, lim)) |plan| {
                                if (st.ensureSplit()) |sbuf| {
                                    const slay = SplitLayout.of(max_split_slices);
                                    const sp: SplitSpec = .{
                                        .po = sbuf + slay.po,
                                        .pm = sbuf + slay.pm,
                                        .pl = sbuf + slay.pl,
                                        .n_full = @intCast(plan.n_full),
                                        .g_groups = @intCast(g),
                                        .split_s = @intCast(plan.split_s),
                                    };
                                    var fa: cuda.Args = .{};
                                    for ([_]u64{ q, q_fp8_ptr, q_sc_ptr, kf, vf, ksc, vsc, pt, seqk, bits, out_hk }) |p| fa.add(p);
                                    fa.add(@as(c_int, @intCast(rows)));
                                    fa.add(@as(c_int, @intCast(wt.q_heads)));
                                    fa.add(@as(c_int, @intCast(kv)));
                                    fa.add(@as(f32, 0.0625));
                                    fa.add(@as(c_int, @intCast(lim)));
                                    fa.add(@as(c_int, @intCast(tok_stride)));
                                    fa.add(sp);
                                    fa.add(gp_arg);
                                    fa.add(@as(c_int, @intCast(gpw_arg)));
                                    try cuda.launch.launch(t.tc_fwd_pcv_fp8_split.?, .{
                                        .grid = .{ .x = @intCast(plan.total_ctas), .y = 1, .z = 1 },
                                        .block = .{ .x = tc_fwd_threads },
                                        .shared = tc_fwd_pcv_fp8_smem,
                                    }, stream, &fa);
                                    try t.launchSplitMerge(stream, sp, out_hk, rows, plan, gp_arg, gpw_arg);
                                    return if (want_gate) .done_fused_gate else .done_unfused;
                                }
                            }
                        }

                        var fa: cuda.Args = .{};
                        for ([_]u64{ q, q_fp8_ptr, q_sc_ptr, kf, vf, ksc, vsc, pt, seqk, bits, out_hk }) |p| fa.add(p);
                        fa.add(@as(c_int, @intCast(rows)));
                        fa.add(@as(c_int, @intCast(wt.q_heads)));
                        fa.add(@as(c_int, @intCast(kv)));
                        fa.add(@as(f32, 0.0625));
                        fa.add(@as(c_int, @intCast(lim)));
                        fa.add(@as(c_int, @intCast(tok_stride)));
                        fa.add(gp_arg);
                        fa.add(@as(c_int, @intCast(gpw_arg)));
                        try cuda.launch.launch(t.tc_fwd_pcv_fp8.?, .{
                            .grid = .{ .x = @intCast(g), .y = @intCast(kv), .z = 1 },
                            .block = .{ .x = tc_fwd_threads },
                            .shared = tc_fwd_pcv_fp8_smem,
                        }, stream, &fa);
                        return if (want_gate) .done_fused_gate else .done_unfused;
                    }
                }
            }
        }

        // 3) LOSSLESS HK-major BF16 path (`TF_THOR_ATTN_FP8=off` or fallback if FP8 symbols absent) — 29.2 MiB/head L2-fit.
        const dq_hk = if (pg.pt != 0) t.kv4_dequant_hk_paged else t.kv4_dequant_hk;
        if (t.bf16_kv_max_keys > 0 and lim <= t.bf16_kv_max_keys and t.tc_fwd_hk != null and dq_hk != null) {
            if (t.kv_state) |st| {
                if (st.ensure(t.bf16_kv_max_keys, kv, .off)) {
                    const bk = st.k_buf.?.ptr;
                    const bv = st.v_buf.?.ptr;
                    const tok_stride = st.alloc_keys;
                    const rng = computeDequantRange(st, kc, vc, pg.pt, kv, .off, pos, lim);
                    if (rng.t1 > rng.t0) {
                        const count = rng.t1 - rng.t0;
                        var da: cuda.Args = .{};
                        for ([_]u64{ kc, vc, bk, bv }) |p| da.add(p);
                        da.add(@as(c_int, @intCast(rng.t0)));
                        da.add(@as(c_int, @intCast(count)));
                        da.add(@as(c_int, @intCast(kv)));
                        da.add(@as(c_int, @intCast(tok_stride)));
                        if (pg.pt != 0) da.add(pg);
                        try cuda.launch.launch(dq_hk.?, .{
                            .grid = .{ .x = @intCast((count + 3) / 4), .y = @intCast(kv), .z = 1 },
                            .block = .{ .x = 256 },
                        }, stream, &da);
                    }
                    recordDequantDone(st, kc, vc, pg.pt, kv, pos, lim, rng.used_direct, rng.t1);

                    try t.launchUnion(stream, ids, nk, sparse, pos, rows, idw_arg, pt, seqk, bits, g, lim);

                    if (t.split_tail and t.tc_fwd_hk_split != null and t.split_merge != null) {
                        if (splitTailPlan(g * kv, lim)) |plan| {
                            if (st.ensureSplit()) |sbuf| {
                                const slay = SplitLayout.of(max_split_slices);
                                const sp: SplitSpec = .{
                                    .po = sbuf + slay.po,
                                    .pm = sbuf + slay.pm,
                                    .pl = sbuf + slay.pl,
                                    .n_full = @intCast(plan.n_full),
                                    .g_groups = @intCast(g),
                                    .split_s = @intCast(plan.split_s),
                                };
                                var fa: cuda.Args = .{};
                                for ([_]u64{ q, bk, bv, pt, seqk, bits, out_hk }) |p| fa.add(p);
                                fa.add(@as(c_int, @intCast(rows)));
                                fa.add(@as(c_int, @intCast(wt.q_heads)));
                                fa.add(@as(c_int, @intCast(kv)));
                                fa.add(@as(f32, 0.0625));
                                fa.add(@as(c_int, @intCast(lim)));
                                fa.add(@as(c_int, @intCast(tok_stride)));
                                fa.add(sp);
                                fa.add(gp_arg);
                                fa.add(@as(c_int, @intCast(gpw_arg)));
                                try cuda.launch.launch(t.tc_fwd_hk_split.?, .{
                                    .grid = .{ .x = @intCast(plan.total_ctas), .y = 1, .z = 1 },
                                    .block = .{ .x = tc_fwd_threads },
                                    .shared = tc_fwd_smem,
                                }, stream, &fa);
                                try t.launchSplitMerge(stream, sp, out_hk, rows, plan, gp_arg, gpw_arg);
                                return if (want_gate) .done_fused_gate else .done_unfused;
                            }
                        }
                    }

                    var fa: cuda.Args = .{};
                    for ([_]u64{ q, bk, bv, pt, seqk, bits, out_hk }) |p| fa.add(p);
                    fa.add(@as(c_int, @intCast(rows)));
                    fa.add(@as(c_int, @intCast(wt.q_heads)));
                    fa.add(@as(c_int, @intCast(kv)));
                    fa.add(@as(f32, 0.0625));
                    fa.add(@as(c_int, @intCast(lim)));
                    fa.add(@as(c_int, @intCast(tok_stride)));
                    fa.add(gp_arg);
                    fa.add(@as(c_int, @intCast(gpw_arg)));
                    try cuda.launch.launch(t.tc_fwd_hk.?, .{
                        .grid = .{ .x = @intCast(g), .y = @intCast(kv), .z = 1 },
                        .block = .{ .x = tc_fwd_threads },
                        .shared = tc_fwd_smem,
                    }, stream, &fa);
                    return if (want_gate) .done_fused_gate else .done_unfused;
                }
            }
        }

        // 4) Raw NVFP4 inline-dequant fallback (e.g., > 36K context or BF16 scratch disabled).
        if (t.kv_state) |st| {
            st.last_kc = 0;
            st.clearDirect();
            st.epiq_active = false;
        }
        try t.launchUnion(stream, ids, nk, sparse, pos, rows, idw_arg, pt, seqk, bits, g, lim);
        var fa: cuda.Args = .{};
        for ([_]u64{ q, kc, vc, pt, seqk, bits, ao_out }) |p| fa.add(p);
        fa.add(@as(c_int, @intCast(rows)));
        fa.add(@as(c_int, @intCast(wt.q_heads)));
        fa.add(@as(c_int, @intCast(kv)));
        fa.add(@as(f32, 0.0625));
        fa.add(@as(c_int, @intCast(lim)));
        if (pg.pt != 0) fa.add(pg);
        try cuda.launch.launch(fwd_kv4_fn.?, .{
            .grid = .{ .x = @intCast(g), .y = @intCast(kv), .z = 1 },
            .block = .{ .x = tc_fwd_threads },
            .shared = tc_fwd_kv4_smem,
        }, stream, &fa);
        return .done_unfused;
    }

    /// Backwards-compatible `runKv4` entry point (called by unowned `cuda_thor_pass.zig`).
    pub fn runKv4(t: ThorAttn, stream: cuda.Stream, q: u64, kc: u64, vc: u64, pos: u64, out: u64, ids: u64, nk: u64, sparse: u64, rows: usize, kv: usize, keys: usize, cap: usize, pg: Pg) !bool {
        const res = try t.runKv4Opt(stream, q, kc, vc, pos, out, 0, ids, nk, sparse, rows, kv, keys, cap, pg, @intCast(wt.index_idw), 0, 0, 0, keyLimit(keys, cap), null);
        return res != .not_handled;
    }

    /// fn_attn_fused's launch (Glue.attnFused, unpaged) for `rows` rows from the positions at `pos`: OUT bf16 rows.
    /// Uses native sm_110a tcgen05 16-row union-paged QSA when G == 8, rows in [16..2048], keys <= 1,048,576; else tf_thor_attn.
    pub fn run(t: ThorAttn, stream: cuda.Stream, q: u64, kc: u64, vc: u64, pos: u64, out: u64, ids: u64, nk: u64, sparse: u64, rows: usize, kv: usize, keys: usize, cap: usize) !void {
        if (rows == 0) return;
        if (t.tc_union != null and t.tc_fwd != null and t.tc_scratch != null and rows >= tc_min_rows and rows <= tc_max_rows and keys <= tc_key_reach and wt.q_heads / kv == 8) {
            const g = (rows + tc_gr - 1) / tc_gr;
            const s = t.tc_scratch.?.ptr;
            const pt = s + t.tc_lay.pt;
            const bits = s + t.tc_lay.bits;
            const seqk = s + t.tc_lay.seqk;
            const lim = keyLimit(keys, cap);
            try t.launchUnion(stream, ids, nk, sparse, pos, rows, @intCast(wt.index_idw), pt, seqk, bits, g, lim);
            var fa: cuda.Args = .{};
            for ([_]u64{ q, kc, vc, pt, seqk, bits, out }) |p| fa.add(p);
            fa.add(@as(c_int, @intCast(rows)));
            fa.add(@as(c_int, @intCast(wt.q_heads)));
            fa.add(@as(c_int, @intCast(kv)));
            fa.add(@as(f32, 0.0625));
            fa.add(@as(c_int, @intCast(lim)));
            try cuda.launch.launch(t.tc_fwd.?, .{
                .grid = .{ .x = @intCast(g), .y = @intCast(kv), .z = 1 },
                .block = .{ .x = tc_fwd_threads },
                .shared = tc_fwd_smem,
            }, stream, &fa);
            return;
        }
        var a: cuda.Args = .{};
        for ([_]u64{ q, kc, vc, pos, out, ids, nk, sparse }) |p| a.add(p);
        for ([_]usize{ wt.q_heads, kv, wt.q_heads / kv }) |v| a.add(@as(c_int, @intCast(v)));
        a.add(@as(f32, 0.0625));
        a.add(@as(c_int, @intCast(wt.index_idw)));
        a.add(@as(c_int, 1));
        const cfg: cuda.Config = .{ .grid = .{ .x = @intCast(rows), .y = @intCast(kv), .z = 1 }, .block = .{ .x = threads }, .shared = smem };
        try cuda.launch.launch(t.f, cfg, stream, &a);
    }
};

test "TF_THOR_ATTN: on by default, only 0 turns it off" {
    try std.testing.expect(wanted(null));
    try std.testing.expect(wanted("1"));
    try std.testing.expect(!wanted("0"));
}

test "the shared bytes fit three CTAs on an sm_110 multiprocessor (228 KiB, 1 KiB reserved a CTA, 512 static)" {
    try std.testing.expectEqual(@as(u32, 73984), smem);
    try std.testing.expect(3 * (smem + 512 + 1024) <= 228 * 1024);
}

test "tcgen05 QSA dynamic union, hybrid QK-FP8, PCV-FP8, Wave-Tail Split-K, and env policies" {
    try std.testing.expectEqual(@as(usize, 833), keyLimit(833, 897));
    try std.testing.expectEqual(@as(usize, 1547), keyLimit(1547, 1627));
    try std.testing.expectEqual(@as(usize, 1600), keyLimit(1640, 1600));

    // Dynamic union_d8 SMEM: 18,496 B @ 32K (4 CTAs/SM) and 81,984 B @ 1M (2 CTAs/SM).
    try std.testing.expectEqual(@as(usize, 256), dynMw(32768));
    try std.testing.expectEqual(@as(u32, 18496), unionSmem(dynMw(32768)));
    try std.testing.expect(4 * (unionSmem(dynMw(32768)) + 1024) <= 227 * 1024);
    try std.testing.expectEqual(@as(usize, 8192), dynMw(1048576));
    try std.testing.expectEqual(@as(u32, 81984), tc_union_smem);
    try std.testing.expect(2 * (tc_union_smem + 1024) <= 227 * 1024);

    // All forward kernels (416T legacy/qk/pcv; 672T = 16 softmax + 4 loader + 1 MMA for mxf8_hv) fit Thor's 227 KiB opt-in SMEM.
    try std.testing.expectEqual(@as(u32, 416), tc_fwd_threads);
    try std.testing.expectEqual(@as(u32, 672), tc_fwd_mxf8_hv_threads);
    try std.testing.expectEqual(@as(u32, 198896), tc_fwd_smem);
    try std.testing.expectEqual(@as(u32, 217920), tc_fwd_kv4_smem);
    try std.testing.expectEqual(@as(u32, 200976), tc_fwd_qk_fp8_smem);
    try std.testing.expectEqual(@as(u32, 152864), tc_fwd_pcv_fp8_smem);
    try std.testing.expectEqual(@as(u32, 162272), tc_fwd_mxf8_hv_smem);
    try std.testing.expect(tc_fwd_kv4_smem + 1024 <= 227 * 1024);
    try std.testing.expect(tc_fwd_qk_fp8_smem + 1024 <= 227 * 1024);
    try std.testing.expect(tc_fwd_pcv_fp8_smem + 1024 <= 227 * 1024);
    try std.testing.expect(tc_fwd_mxf8_hv_smem + 1024 <= 227 * 1024);
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(SplitSpec));

    // Env policy checks.
    try std.testing.expectEqual(Fp8Mode.qk, fp8ModeFrom(null));
    try std.testing.expectEqual(Fp8Mode.qk, fp8ModeFrom("qk"));
    try std.testing.expectEqual(Fp8Mode.off, fp8ModeFrom("off"));
    try std.testing.expectEqual(Fp8Mode.off, fp8ModeFrom("0"));
    try std.testing.expectEqual(Fp8Mode.mxf8_hv, fp8ModeFrom("mxf8_hv"));
    try std.testing.expectEqual(Fp8Mode.mxf8_hv, fp8ModeFrom("hv"));
    try std.testing.expectEqual(Fp8Mode.mxf8_hv, fp8ModeWithV12("qk", "1"));
    try std.testing.expectEqual(Fp8Mode.mxf8_hv, fp8ModeWithV12(null, "1"));
    try std.testing.expectEqual(Fp8Mode.qk, fp8ModeWithV12("mxf8_hv", "0"));
    try std.testing.expectEqual(Fp8Mode.off, fp8ModeWithV12("off", "0"));
    try std.testing.expectEqual(Fp8Mode.qk, fp8ModeWithV12(null, null));
    try std.testing.expectEqual(Fp8Mode.all_pcv, fp8ModeFrom("all_pcv"));
    try std.testing.expectEqual(Fp8Mode.all_pcv, fp8ModeFrom("pcv"));
    try std.testing.expectEqual(@as(usize, 2048), fusedRowsFrom(null));
    try std.testing.expectEqual(@as(usize, 1024), fusedRowsFrom("1024"));
    try std.testing.expectEqual(@as(usize, 512), fusedRowsFrom("256"));
    try std.testing.expectEqual(@as(usize, 36864), bf16KvMaxKeysFrom(null));
    try std.testing.expectEqual(@as(usize, 0), bf16KvMaxKeysFrom("0"));
    try std.testing.expectEqual(@as(usize, 36864), bf16KvMaxKeysFrom("1"));
    try std.testing.expectEqual(@as(usize, 65536), bf16KvMaxKeysFrom("65536"));

    // 20-SM wave alignment: both 1024-row (128 tasks -> 160 CTAs) and 2048-row (256 tasks -> 320 CTAs).
    try std.testing.expect(splitTailPlan(128, 2048) == null);
    try std.testing.expect(splitTailPlan(40, 8192) == null);
    const p128 = splitTailPlan(128, 8192).?;
    try std.testing.expectEqual(@as(usize, 120), p128.n_full);
    try std.testing.expectEqual(@as(usize, 8), p128.rem);
    try std.testing.expectEqual(@as(usize, 5), p128.split_s);
    try std.testing.expectEqual(@as(usize, 160), p128.total_ctas);
    const p256 = splitTailPlan(256, 28500).?;
    try std.testing.expectEqual(@as(usize, 240), p256.n_full);
    try std.testing.expectEqual(@as(usize, 16), p256.rem);
    try std.testing.expectEqual(@as(usize, 5), p256.split_s);
    try std.testing.expectEqual(@as(usize, 320), p256.total_ctas);

    // V13-F1 / W15D direct MXFP8 epilogue eligibility gate (independent of prepKv4Lut, pos0 > 0, and paged KV).
    try std.testing.expectEqual(@as(usize, 32545), epiqTotalRows(2048, 2063, 32560)); // pos0=15, n=32545
    try std.testing.expectEqual(@as(usize, 32578), epiqTotalRows(2048, 2063, 32593)); // serve paged pos0=15, n=32578
    try std.testing.expectEqual(@as(usize, 32768), epiqTotalRows(2048, 2048, 32768)); // pos0=0, n=32768
    try std.testing.expectEqual(@as(usize, 1000), epiqTotalRows(1000, 1015, 1015)); // single group, pos0=15
    try std.testing.expectEqual(@as(usize, 0), epiqTotalRows(2048, 3000, 2500)); // invalid layer_lim < keys
    try std.testing.expect(!f1EpiqEnabled(null));
    try std.testing.expect(!f1EpiqEnabled("0"));
    try std.testing.expect(f1EpiqEnabled("1"));
    try std.testing.expect(canUseEpiqMxf8(true, true, true, 32768, 2048, 32768, 36864));
    try std.testing.expect(canUseEpiqMxf8(true, true, true, 32545, 2048, 32560, 36864));
    try std.testing.expect(canUseEpiqMxf8(true, true, true, 32578, 2048, 32593, 36864));
    try std.testing.expect(canUseEpiqMxf8(true, true, true, 28500, 2048, 28500, 36864));
    try std.testing.expect(canUseEpiqMxf8(true, true, true, 2064, 2048, 2064, 36864));
    // Reject tail < 16 (would force last group off tcgen05), keys > bf16_kv_max_keys, or disabled flags.
    try std.testing.expect(!canUseEpiqMxf8(true, true, true, 2055, 2048, 2055, 36864));
    try std.testing.expect(!canUseEpiqMxf8(true, true, true, 1030, 1024, 1045, 36864));
    try std.testing.expect(!canUseEpiqMxf8(true, true, true, 32768, 2048, 40000, 36864));
    try std.testing.expect(!canUseEpiqMxf8(false, true, true, 32768, 2048, 32768, 36864));
    try std.testing.expect(!canUseEpiqMxf8(true, false, true, 32768, 2048, 32768, 36864));
    try std.testing.expect(!canUseEpiqMxf8(true, true, false, 32768, 2048, 32768, 36864));

    // W15D paged-KV serve trajectory check (pos0=15, n=32578, group=2048, kv=2, cap=262144, pg.pt != 0):
    // proves all 16 groups stay on EPIQ_MXF8 (14x epiq_split + split_merge_mxf8, 2x epiq, exact finish on group 15).
    {
        const pos0: usize = 15;
        const n: usize = 32578;
        const group: usize = tc_max_rows;
        const cap: usize = 262144;
        const layer_lim = pos0 + n;
        const eff_layer_lim = keyLimit(layer_lim, cap);
        const total_rows = epiqTotalRows(group, pos0 + group, layer_lim);
        try std.testing.expectEqual(n, total_rows);
        try std.testing.expect(canUseEpiqMxf8(true, true, true, total_rows, group, eff_layer_lim, default_bf16_kv_max_keys));
        var st_mock: KvState = .{ .gpa = std.testing.allocator, .d = undefined };
        const kc_paged: u64 = 0x1000_0000;
        const pg_pt: u64 = 0x2000_0000;
        st_mock.epiq_active = true;
        st_mock.epiq_kc = kc_paged;
        st_mock.epiq_pg_pt = pg_pt;
        st_mock.epiq_total_rows = total_rows;
        var g0: usize = 0;
        var epiq_split_n: usize = 0;
        var epiq_full_n: usize = 0;
        var finished: usize = 0;
        while (g0 < n) : (g0 += group) {
            const gm = @min(group, n - g0);
            const keys = pos0 + g0 + gm;
            const lim = keyLimit(keys, cap);
            const g_cnt = (gm + tc_gr - 1) / tc_gr;
            try std.testing.expect(st_mock.epiq_active and st_mock.epiq_kc == kc_paged and st_mock.epiq_pg_pt == pg_pt and g0 + gm <= st_mock.epiq_total_rows);
            if (splitTailPlan(g_cnt * 2, lim) != null) {
                epiq_split_n += 1;
            } else {
                epiq_full_n += 1;
            }
            if (g0 + gm == st_mock.epiq_total_rows) {
                finished += 1;
                st_mock.epiq_active = false;
            }
        }
        try std.testing.expectEqual(@as(usize, 14), epiq_split_n);
        try std.testing.expectEqual(@as(usize, 2), epiq_full_n);
        try std.testing.expectEqual(@as(usize, 1), finished);
        try std.testing.expect(!st_mock.epiq_active);
    }

    // V15-P3a: GR=8 (64 queries/CTA, 2 CTAs/SM) SMEM, union, TcLayout, and 20-SM wave-tail split checks.
    try std.testing.expectEqual(@as(u32, 288), tc_fwd_mxf8_hv_gr8_threads);
    try std.testing.expectEqual(@as(u32, 114160), tc_fwd_mxf8_hv_gr8_smem);
    try std.testing.expect(2 * (tc_fwd_mxf8_hv_gr8_smem + 1024) <= 227 * 1024);
    try std.testing.expectEqual(@as(u32, 10272), unionGr8Smem(dynMw(32768)));
    try std.testing.expectEqual(@as(u32, 73760), tc_union_gr8_smem);
    try std.testing.expect(tc_union_gr8_smem + 1024 <= 227 * 1024);
    const lay_2048 = TcLayout.of(2048);
    try std.testing.expect(lay_2048.bits - lay_2048.pt >= (2048 / tc_gr8) * tc_umax_gr8 * 4);
    try std.testing.expect(lay_2048.compact_ids - lay_2048.seqk >= (2048 / tc_gr8) * 4);
    const p512 = splitTailPlan(512, 30000).?;
    try std.testing.expectEqual(@as(usize, 500), p512.n_full);
    try std.testing.expectEqual(@as(usize, 12), p512.rem);
    try std.testing.expectEqual(@as(usize, 5), p512.split_s);
    try std.testing.expectEqual(@as(usize, 560), p512.total_ctas);

    // V16-P3b: Zero-barrier NOBAR opt-in flag & symbol contract.
    try std.testing.expectEqualStrings("TF_THOR_V16_DSA_NOBAR", v16_dsa_nobar_env);
    try std.testing.expectEqualStrings("tf_thor_attn_tc_d8_mxf8_hv_v16_nobar", tc_d8_mxf8_hv_v16_nobar_symbol);
    try std.testing.expectEqualStrings("tf_thor_attn_tc_d8_mxf8_hv_v16_nobar_epiq", tc_d8_mxf8_hv_v16_nobar_epiq_symbol);
}
