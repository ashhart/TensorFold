//! AGX Thor's (sm_110) prompt-row dense lane. The lane matmul (qmmf.cu) runs on mma.sync, which datacenter Blackwell
//! keeps far below its tcgen05 rate (K2 spike: qmmf took 31% of an 8k prompt on Thor). A family marks, at load, the
//! weights production's prompt path (thor_dense.py) runs on cuBLAS (`prepare`); calls of at least
//! `TF_THOR_LANE_MIN_ROWS` rows (prompt passes; decode, drafts and verify stay far below it) on those weights unpack the
//! MXFP8 or BF16 weight to row-major bf16 (exact, thor_lane.cu) and multiply on cuBLASLt's sm_110 kernels with fp32
//! sums, the weight's scale and one rounding: production's precision for the same operation. One cuBLASLt algorithm a
//! (n, k, row stride, output) is chosen at `canonical_rows` and kept for every row count, so a row's bits never depend
//! on the rows beside it; `prepare` builds it and loads its kernel, so no request pays for either. Unmarked weights,
//! fewer rows, or `TF_THOR_LANE=0` keep qmmf.cu bit for bit; any GPU other than compute capability 11.0 never loads it.
//! qmmf.Lane holds the one a family attaches and asks it first (Lane.matmulOut).
const std = @import("std");
const qmmf = @import("qmmf.zig");
const lt_ = @import("cublaslt.zig");
const abi = @import("abi.zig");
const driver_ = @import("driver.zig");
const memory = @import("memory.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const kernels = @import("kernels.zig");

const Driver = driver_.Driver;
const DeviceBuffer = memory.DeviceBuffer;
const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;

pub const capability = 110;
pub const env = "TF_THOR_LANE";
pub const rows_env = "TF_THOR_LANE_MIN_ROWS";
pub const mx8_gemm_env = "TF_THOR_LANE_MXFP8_GEMM";
pub const mx8_min_n_env = "TF_THOR_LANE_MXFP8_MIN_N";
pub const mx8_min_k_env = "TF_THOR_LANE_MXFP8_MIN_K";
pub const nvfp4_min_n_env = "TF_THOR_LANE_NVFP4_MIN_N";
pub const nvfp4_min_k_env = "TF_THOR_LANE_NVFP4_MIN_K";
pub const cache_env = "TF_THOR_LANE_CACHE";
pub const cache_mb_env = "TF_THOR_LANE_CACHE_MB";
pub const fp4_nvfp4_env = "TF_THOR_LANE_FP4_NVFP4";
pub const rht4_nvfp4_env = "TF_THOR_LANE_RHT4_NVFP4";
pub const mx8_nvfp4_env = "TF_THOR_LANE_MXFP8_NVFP4";
pub const v12_dense_env = "TF_THOR_V12_DENSE";
pub const v13_env = "TF_THOR_V13";
pub const f1_epiq_env = "TF_THOR_V13_F1_EPIQ";
pub const act_cache_env = "TF_THOR_LANE_ACT_CACHE";
pub const autotune_env = "TF_THOR_LANE_AUTOTUNE";
/// Enable strip-height cuBLASLt autotune buckets (`M ∈ {512, 1024, 2048, 4096}` in addition to `M=16384`; default ON, `=0` kill switch).
pub const strip_autotune_env = "TF_THOR_LANE_STRIP_AUTOTUNE";
/// Enable CUDA 13.2 L2 persisting window pinning (`<= 24 MiB`) on cached dense weights during strip loops (default ON, `=0` kill switch).
pub const l2_pin_env = "TF_THOR_LANE_L2_PIN";
/// V15-C2b: unlock graph-capture-safe cuBLASLt tcgen05 NVFP4/MXFP8 dense projections at C64 verify row counts (`M >= 128`, default OFF).
pub const v15_c64_tcgen05_env = "TF_THOR_V15_C64_TCGEN05";
/// V15-C2b: explicit row-count floor override (`>= 64`) for `thor_lane` C64 tcgen05 dense projections (unset -> 128 when `TF_THOR_V15_C64_TCGEN05=1`).
pub const v15_min_rows_env = "TF_THOR_V15_LANE_MIN_ROWS";
/// V16.1-L4: kill all 4 legacy C64 `qmmf`/`qmmf_rht4` bypasses (`hc_down` padded-N, `shared_gate/up`, `shared_down`, MXFP8 `hc_up` K=256) at `M >= TF_THOR_V161_TCGEN05_MIN_M` (default 128; default OFF -> 100% Step-0 invariant).
pub const v161_c64_tcgen05_env = "TF_THOR_V161_C64_TCGEN05";
/// V16.1-L4: configurable row-count floor (`>= 64`, default 128) when `TF_THOR_V161_C64_TCGEN05=1`, keeping C1/C4/C8 (`M < 128`) on fast small-M `qmmf_rht4`.
pub const v161_min_m_env = "TF_THOR_V161_TCGEN05_MIN_M";
/// V16.5 Track 1: opt-in decode `PrequantPool` fusion (`hc_wbn_d8_lean`, `fn_hc_dense_mix_vec`, `tf_thor_gdn_norm_v32_v16`), default OFF.
pub const v165_decode_prequant_env = "TF_THOR_V165_DECODE_PREQUANT";
/// V16.5 Track 2a: opt-in MXFP8-only (8-bit W8A8) minimum `M` threshold (`>= 64`, default `0` -> uses `min_rows`), keeping NVFP4 strictly `>= min_rows` (>= 128).
pub const v165_mx8_min_m_env = "TF_THOR_V165_MX8_MIN_M";
/// V16.5 Track 3: opt-in lossless cached-BF16 `tcgen05` for PLE (`key_proj` 8192x2048, `value_proj` 2048x2048) at `M >= min_rows` (>= 128), default OFF.
pub const v165_ple0_tcgen05_env = "TF_THOR_V165_PLE0_TCGEN05";
/// V19 Strike #2: opt-in 2D (G=2|4 head-groups x L2-hot strip) GDN weight split (`W_qkvz[g]` + `W_ab`), default OFF.
pub const v19_gdn_2d_g4_env = "TF_THOR_V19_GDN_2D_G4";
/// V19 Strike #2: head-group count (`2` -> 2x6144, `4` -> 4x3072; default 4 until Pass 2 selects winner).
pub const v19_gdn_2d_groups_env = "TF_THOR_V19_GDN_2D_GROUPS";
/// V19 Strike #2: strip height (`256..2560`, 128-aligned) used to pre-warm exact cuBLASLt strip bucket for `W_qkvz[g]`.
pub const v19_gdn_2d_strip_env = "TF_THOR_V19_GDN_2D_STRIP";
/// V19 Strike #2: opt-in local deferred-dispatch hook (`thor_lane.run` -> `cuda_thor_gdn.launchMx8`) for standalone E2E testing without `cuda_batch.zig` edits, default OFF.
pub const v19_gdn_2d_hook_env = "TF_THOR_V19_GDN_2D_HOOK";
/// V19 Strike #4 helper: opt-in load-time `W_qkv` (9856x2048) split into `W_gate` (4096x2048) + `W_qkv_idx` (5760x2048), default OFF.
pub const v19_qkv_split_env = "TF_THOR_V19_QKV_SPLIT";
pub const v19_strip_bucket: u64 = 1280;

pub fn v19Gdn2dGroupsFrom(v: ?[]const u8) u8 {
    const s = v orelse return 2;
    if (std.mem.eql(u8, s, "4")) return 4;
    return 2;
}

pub fn v19Gdn2dStripBucketFrom(v: ?[]const u8, groups: u8) u64 {
    const def: u64 = if (groups == 2) 640 else 1280;
    const s = v orelse return def;
    const parsed = std.fmt.parseInt(u64, s, 10) catch return def;
    const clamped = std.math.clamp(parsed, 256, 2560);
    return (clamped / 128) * 128;
}
pub const default_min_rows: usize = 513;
pub const v15_default_min_rows: usize = 128;
pub const v161_default_min_rows: usize = 128;
pub const v161_default_mx8_min_k: usize = 256;
pub const v161_padded_min_n: usize = 256;
/// Load-time pre-warmed small-M cuBLASLt autotune buckets covering C32/C64 verify (`M=64, 128, 192, 256, 384, 512`).
/// Bucket `64` is pre-warmed only when `min_rows <= 64` (e.g. `TF_THOR_V161_TCGEN05_MIN_M=64`), keeping default `min_rows=128` invariant.
pub const c64_buckets = [_]u64{ 64, 128, 192, 256, 384, 512 };
/// Lower row floor used exclusively by explicit strip-bucket calls (`takesStrip`/`runStrip`) so `S=512` and aligned tail strips stay on cuBLASLt NVFP4/MXFP8 while decode/verify stay gated by `default_min_rows=513`.
pub const strip_min_rows: usize = 256;
/// Persisting L2 cache cap on Thor's 32 MiB L2 (leaves >=8 MiB unpinned for streaming activations; fits W_in_proj=13.58 MiB and W_attn_proj=10.83 MiB).
pub const max_l2_pin_bytes: usize = 24 << 20;
/// Lowered from 4096 -> 512 so lin_out (2048x4096), qsa_out (2048x4096), shared_gate/up (512x2048 or stitched
/// 1024x2048), shared_down (2048x512), and ple_key/val stay on 284 TF MXFP8 / 1,035 TF NVFP4 instead of 124 TF BF16.
pub const default_mx8_min_n: usize = 512;
pub const default_mx8_min_k: usize = 512;
/// Native NVFP4 (ootst) floor: N>=512, K>=256 covers in_proj (12352x2048), self_attn.proj (9856x2048),
/// out_proj (2048x4096), shared_gate/up (512/1024x2048), shared_down (2048x512), ple (8192x2048), and hc_up (8192x256).
pub const default_nvfp4_min_n: usize = 512;
pub const default_nvfp4_min_k: usize = 256;
pub const default_cache_mb: usize = 4096;
/// Fixed NVFP4 activation global scale matching thor_experts_w4a4.cuh (W4_ACT_GS = 4.0 -> max block amax 672).
pub const nvfp4_act_gs: f32 = 4.0;
pub const nvfp4_act_inv_gs: f32 = 0.25;
/// Opt-in MXFP8->RHT64-NVFP4 weight global scale (dense weights |w| <= 5 -> max block amax 168, full normal E4M3).
pub const nvfp4_mxfp8_w_gs: f32 = 16.0;
pub const nvfp4_mxfp8_w_inv_gs: f32 = 0.0625;
/// CUDA 13.2 constants for native Blackwell NVFP4 cuBLASLt (472.5 TF on sm_110a).
const cuda_r_4f_e2m1: c_int = 33;
const scale_vec16_ue4m3: c_int = 1;
const LayoutCreateRaw = *const fn (*lt_.Layout, c_int, u64, u64, i64) callconv(.c) lt_.Status;

/// CUDA 13.2 driver ABI for L2 persisting access-policy window (`cuda.h`).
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

const StreamSetAttr = *const fn (abi.Stream, c_int, *const StreamAttrValue) callconv(.c) abi.Result;
const StreamIsCapturing = *const fn (abi.Stream, *c_int) callconv(.c) abi.Result;
const CtxSetLimit = *const fn (c_int, usize) callconv(.c) abi.Result;
const DeviceGetAttrRaw = *const fn (*c_int, c_int, abi.Device) callconv(.c) abi.Result;

pub const WeightSpan = struct {
    ptr: u64,
    bytes: usize,
};

/// Strip-height cuBLASLt autotune bucket: `>4096` maps to `0` (existing `M=16384` full-prefill bucket),
/// while `<=4096` selects the smallest enclosing strip bucket in `{512, 1024, 2048, 4096}`.
pub fn autotuneBucket(m: usize) u64 {
    if (m > 4096) return 0;
    if (m <= 512) return 512;
    if (m <= 1024) return 1024;
    if (m <= 2048) return 2048;
    return 4096;
}

/// V15-C2b / V16.3-L2b small-M cuBLASLt autotune bucket for C32/C64 verify (`64..512`); `>512` maps to full-prefill bucket `0`.
/// Bucket `64` is selected only when `min_rows <= 64` (e.g. `TF_THOR_V161_TCGEN05_MIN_M=64`), keeping default `min_rows=128` invariant.
pub fn c64AutotuneBucketFor(m: usize, min_rows: usize) u64 {
    if (min_rows <= 64 and m <= 64) return 64;
    if (m <= 128) return 128;
    if (m <= 192) return 192;
    if (m <= 256) return 256;
    if (m <= 384) return 384;
    if (m <= 512) return 512;
    return 0;
}

/// Small-M cuBLASLt autotune bucket (`64, 128, 192, 256, 384, 512`); `>512` maps to full-prefill bucket `0`.
pub fn c64AutotuneBucket(m: usize) u64 {
    return c64AutotuneBucketFor(m, 64);
}

/// Minimum row count validated by `cublasLtMatmulAlgoCheck` during autotune for `bucket`.
/// Small-M C64 buckets validate at their aligned bucket height so fastest `tcgen05` NVFP4/MXFP8 kernels are kept;
/// bucket `0` validates at an odd floor when `c64_on` so arbitrary unaligned `m` always has a valid fallback.
pub fn bucketMinCheckM(bucket: u64, min_rows: usize, c64_on: bool) u64 {
    if (bucket == 0) return if (c64_on) (@as(u64, min_rows) | 1) else @as(u64, min_rows);
    if (!c64_on) return @min(bucket, @as(u64, strip_min_rows));
    return switch (bucket) {
        64 => if (min_rows <= 64) 64 else @as(u64, min_rows),
        128, 192, 256, 384 => bucket,
        else => @min(bucket, @as(u64, strip_min_rows)),
    };
}

/// Clamp L2 persisting window limit safely within hardware limits and `cap` (`max_l2_pin_bytes = 24 MiB`).
pub fn clampL2PinBytes(max_persist: usize, max_window: usize, cap: usize) usize {
    return @min(@min(max_persist, max_window), cap);
}
/// Unpacked weight or quantized activation scratch bytes (288 MiB covers 32K prefill rows up to k=8192 MXFP8/NVFP4
/// without BF16 fallback: Mx8Layout.actOnly(32768, 8192) = 264 MiB, Nvfp4Layout.actOnly(32768, 8192) = 144 MiB).
pub const scratch_bytes: usize = 288 << 20;
pub const workspace_bytes: usize = 32 << 20;
/// The rows each shape's algorithm is chosen at when autotune is disabled; autotune probes at `autotune_rows`.
pub const canonical_rows: u64 = 8192;
pub const autotune_rows: u64 = 16384;
pub const autotune_max_candidates: usize = 32;
/// UE8M0 group scales whose MXFP8 values production unpacks to bf16 (thor_dense.prepare: 3..134); a weight with any
/// other scale stays on qmmf.cu, as there.
pub const scale_lo: u8 = 3;
pub const scale_hi: u8 = 134;

/// Unset: `default_on`. On since 2026-10-30 (session 3, runs p3q-r1/r2): the architect's served quality rule passed
/// (teacher-forced agreement with production 99.37% vs 98.94% lane off, KL no worse; every free-running split from
/// production at a near-tie); "0" keeps qmmf.cu.
pub const default_on = true;
pub fn enabled(v: ?[]const u8) bool {
    const s = v orelse return default_on;
    return !std.mem.eql(u8, s, "0");
}

fn optIn(v: ?[]const u8) bool {
    const s = v orelse return false;
    return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
}

pub fn f1EpiqWantedFor(spec: ?[]const u8, master: ?[]const u8) bool {
    if (spec) |s| return !std.mem.eql(u8, s, "0") and !std.ascii.eqlIgnoreCase(s, "false") and !std.ascii.eqlIgnoreCase(s, "off");
    return optIn(master);
}

/// TF_THOR_LANE_MIN_ROWS: unset, the default; otherwise 64 or more (decode and verify rounds stay on qmmf.cu).
pub fn minRowsFrom(v: ?[]const u8) !usize {
    const s = v orelse return default_min_rows;
    const n = std.fmt.parseInt(usize, s, 10) catch return error.BadThorLaneRows;
    if (n < 64) return error.BadThorLaneRows;
    return n;
}

pub const MinRowsConfig = struct {
    min_rows: usize,
    c64_on: bool,
};

pub const V161MinRowsConfig = struct {
    min_rows: usize,
    c64_on: bool,
    v161_on: bool,
};

/// Resolve V15-C2b `TF_THOR_V15_LANE_MIN_ROWS` / `TF_THOR_V15_C64_TCGEN05` alongside legacy `TF_THOR_LANE_MIN_ROWS`.
pub fn resolveMinRows(v15_rows: ?[]const u8, v15_flag: ?[]const u8, legacy_rows: ?[]const u8) !MinRowsConfig {
    if (v15_rows) |s| {
        const n = std.fmt.parseInt(usize, s, 10) catch return error.BadThorLaneRows;
        if (n < 64) return error.BadThorLaneRows;
        return .{ .min_rows = n, .c64_on = true };
    }
    if (optIn(v15_flag)) {
        const n = if (legacy_rows != null) try minRowsFrom(legacy_rows) else v15_default_min_rows;
        return .{ .min_rows = n, .c64_on = true };
    }
    return .{ .min_rows = try minRowsFrom(legacy_rows), .c64_on = false };
}

/// Resolve V16.1-L4 `TF_THOR_V161_C64_TCGEN05` + `TF_THOR_V161_TCGEN05_MIN_M` on top of V15/legacy settings.
/// Strictly invariant when `v161_flag` is unset/0 (`v161_on = false`, identical to `resolveMinRows`).
pub fn resolveMinRowsV161(
    v161_flag: ?[]const u8,
    v161_min_m: ?[]const u8,
    v15_rows: ?[]const u8,
    v15_flag: ?[]const u8,
    legacy_rows: ?[]const u8,
) !V161MinRowsConfig {
    if (optIn(v161_flag)) {
        if (v161_min_m) |s| {
            const n = std.fmt.parseInt(usize, s, 10) catch return error.BadThorLaneRows;
            if (n < 64) return error.BadThorLaneRows;
            return .{ .min_rows = n, .c64_on = true, .v161_on = true };
        }
        if (v15_rows) |s| {
            const n = std.fmt.parseInt(usize, s, 10) catch return error.BadThorLaneRows;
            if (n < 64) return error.BadThorLaneRows;
            return .{ .min_rows = n, .c64_on = true, .v161_on = true };
        }
        const n = if (legacy_rows != null) try minRowsFrom(legacy_rows) else v161_default_min_rows;
        return .{ .min_rows = n, .c64_on = true, .v161_on = true };
    }
    const base = try resolveMinRows(v15_rows, v15_flag, legacy_rows);
    return .{ .min_rows = base.min_rows, .c64_on = base.c64_on, .v161_on = false };
}

pub fn mx8MinNFrom(v: ?[]const u8) usize {
    const s = v orelse return default_mx8_min_n;
    return std.fmt.parseInt(usize, s, 10) catch default_mx8_min_n;
}

pub fn mx8MinKFrom(v: ?[]const u8) usize {
    const s = v orelse return default_mx8_min_k;
    return std.fmt.parseInt(usize, s, 10) catch default_mx8_min_k;
}

/// V16.1-L4 MXFP8 min-K resolver: lowers default `512 -> 256` when `TF_THOR_V161_C64_TCGEN05=1` (unlocking 80x MXFP8 `hc_up`
/// `8192x256` on tcgen05), while respecting explicit `TF_THOR_LANE_MXFP8_MIN_K` overrides and staying `512` when OFF.
pub fn mx8MinKFromV161(v: ?[]const u8, v161_on: bool) usize {
    const dflt: usize = if (v161_on) v161_default_mx8_min_k else default_mx8_min_k;
    const s = v orelse return dflt;
    return std.fmt.parseInt(usize, s, 10) catch dflt;
}

/// V16.5 boolean opt-in parser (default OFF: only `"1"`, `"true"`, `"on"` enable).
pub fn v165FlagFrom(v: ?[]const u8) bool {
    const s = v orelse return false;
    return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on");
}

/// V16.5 Track 2a MXFP8-only min-M resolver (`TF_THOR_V165_MX8_MIN_M`, default 0 -> `min_rows`).
/// Strictly preserves NVFP4 W4A4 floor at `min_rows` (>= 128) while allowing 8-bit W8A8 MXFP8 down to `>= 64`.
pub fn resolveMx8MinRows(raw: ?[]const u8, min_rows: usize, c64_on: bool) !usize {
    if (!c64_on) return min_rows;
    const s_raw = raw orelse return min_rows;
    const s = std.mem.trim(u8, s_raw, " \t\r\n");
    if (s.len == 0 or std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "off") or std.ascii.eqlIgnoreCase(s, "false")) return min_rows;
    const n = std.fmt.parseInt(usize, s, 10) catch return error.BadThorLaneRows;
    if (n < 64) return error.BadThorLaneRows;
    return @min(n, min_rows);
}

/// True iff `w` is a lossless BF16 PLE projection (`ple.key_proj` 8192x2048 or `ple.value_proj` 2048x2048).
pub fn isPleBf16Weight(w: qmmf.Weight) bool {
    return w.mode == .bf16 and w.k == 2048 and (w.n == 8192 or w.n == 2048);
}

pub fn nvfp4MinNFrom(v: ?[]const u8) usize {
    const s = v orelse return default_nvfp4_min_n;
    return std.fmt.parseInt(usize, s, 10) catch default_nvfp4_min_n;
}

pub fn nvfp4MinKFrom(v: ?[]const u8) usize {
    const s = v orelse return default_nvfp4_min_k;
    return std.fmt.parseInt(usize, s, 10) catch default_nvfp4_min_k;
}

pub fn cacheBytesFrom(cache_v: ?[]const u8, mb_v: ?[]const u8) usize {
    if (!enabled(cache_v)) return 0;
    const mb = if (mb_v) |s| (std.fmt.parseInt(usize, s, 10) catch default_cache_mb) else default_cache_mb;
    return mb << 20;
}

fn up256(n: usize) usize {
    return (n + 255) & ~@as(usize, 255);
}

pub const Mx8Layout = struct {
    w_q: usize,
    w_sf: usize,
    x_q: usize,
    x_sf: usize,
    total: usize,

    pub fn of(m: usize, n: usize, k: usize) Mx8Layout {
        const cp = ((k / 32) + 3) & ~@as(usize, 3);
        const rp_n = (n + 127) & ~@as(usize, 127);
        const rp_m = (m + 127) & ~@as(usize, 127);
        var o: usize = 0;
        const w_q = o;
        o += up256(n * k);
        const w_sf = o;
        o += up256(rp_n * cp);
        const x_q = o;
        o += up256(m * k);
        const x_sf = o;
        o += up256(rp_m * cp);
        return .{ .w_q = w_q, .w_sf = w_sf, .x_q = x_q, .x_sf = x_sf, .total = o };
    }

    /// Scratch layout when weights are cached outside scratch (only activations + scales in scratch).
    pub fn actOnly(m: usize, k: usize) Mx8Layout {
        const cp = ((k / 32) + 3) & ~@as(usize, 3);
        const rp_m = (m + 127) & ~@as(usize, 127);
        var o: usize = 0;
        const x_q = o;
        o += up256(m * k);
        const x_sf = o;
        o += up256(rp_m * cp);
        return .{ .w_q = 0, .w_sf = 0, .x_q = x_q, .x_sf = x_sf, .total = o };
    }

    pub fn weightBytes(n: usize, k: usize) struct { sf_off: usize, total: usize } {
        const cp = ((k / 32) + 3) & ~@as(usize, 3);
        const rp_n = (n + 127) & ~@as(usize, 127);
        const sf_off = up256(n * k);
        return .{ .sf_off = sf_off, .total = sf_off + up256(rp_n * cp) };
    }
};

pub const Nvfp4Layout = struct {
    w_q: usize = 0,
    w_sf: usize = 0,
    x_q: usize,
    x_sf: usize,
    total: usize,

    pub fn of(m: usize, n: usize, k: usize) Nvfp4Layout {
        const cp = ((k / 16) + 3) & ~@as(usize, 3);
        const rp_n = (n + 127) & ~@as(usize, 127);
        const rp_m = (m + 127) & ~@as(usize, 127);
        var o: usize = 0;
        const w_q = o;
        o += up256(n * (k / 2));
        const w_sf = o;
        o += up256(rp_n * cp);
        const x_q = o;
        o += up256(m * (k / 2));
        const x_sf = o;
        o += up256(rp_m * cp);
        return .{ .w_q = w_q, .w_sf = w_sf, .x_q = x_q, .x_sf = x_sf, .total = o };
    }

    pub fn actOnly(m: usize, k: usize) Nvfp4Layout {
        const cp = ((k / 16) + 3) & ~@as(usize, 3);
        const rp_m = (m + 127) & ~@as(usize, 127);
        var o: usize = 0;
        const x_q = o;
        o += up256(m * (k / 2));
        const x_sf = o;
        o += up256(rp_m * cp);
        return .{ .x_q = x_q, .x_sf = x_sf, .total = o };
    }

    pub fn weightBytes(n: usize, k: usize) struct { sf_off: usize, total: usize } {
        const cp = ((k / 16) + 3) & ~@as(usize, 3);
        const rp_n = (n + 127) & ~@as(usize, 127);
        const sf_off = up256(n * (k / 2));
        return .{ .sf_off = sf_off, .total = sf_off + up256(rp_n * cp) };
    }
};

const PlanKind = enum(u2) { bf16 = 0, mx8 = 1, nvfp4 = 2 };
pub const ActKind = enum(u2) { bf16 = 0, mx8 = 1, nvfp4_rht4 = 2, nvfp4_plain = 3 };
const Key = struct { m: u64, n: u64, k: u64, ld: u64, out: u8, kind: PlanKind = .bf16, bucket: u64 = 0 };

pub const ScratchSlice = struct {
    x_q: u64,
    x_sf: u64,
    rp_m: usize,
    cp: usize,
    scratch_lo: usize = 0,
    scratch_hi: usize = 0,
};

pub const WeightQuantSlice = struct {
    slice: ScratchSlice,
    kind: ActKind,
};

pub const ConsumedSlice = struct {
    x_q: u64,
    x_sf: u64,
};

/// Producer-published pre-quantized activation slot (V13-F1/F2/F3 epilogue fusion handoff).
/// Used when an upstream fused kernel (DSA epilogue_mxf8, fused shared_swiglu_*, GDN back_norm, HC upmix_256)
/// writes quantized (x_q, x_sf) directly into thor_lane's scratch for `uses_remaining` immediate consumer(s)
/// (e.g. 1 for o_proj/out_proj/shared_down/proj, 2 for mlp_hc upmix -> shared_gate + shared_up).
/// Supports BOTH exact full-M consume AND 128-row-aligned strip-sliced consume (Sub-Layer A S=640, Shared Strip S=4096).
pub const PrequantSlot = struct {
    valid: bool = false,
    stream: u64 = 0,
    x: u64 = 0,
    ldx: usize = 0,
    m: usize = 0,
    k: usize = 0,
    x_q: u64 = 0,
    x_sf: u64 = 0,
    kind: ActKind = .bf16,
    uses_remaining: u8 = 0,
    rows_budget: usize = 0,
    scratch_lo: usize = 0,
    scratch_hi: usize = 0,

    pub fn matches(p: PrequantSlot, stream_h: u64, x: u64, ldx: usize, m: usize, k: usize, x_q: u64, x_sf: u64, kind: ActKind) bool {
        return p.valid and p.uses_remaining > 0 and p.stream == stream_h and p.kind == kind and
            p.x == x and p.ldx == ldx and p.m == m and p.k == k and p.x_q == x_q and p.x_sf == x_sf;
    }

    pub fn consume(p: *PrequantSlot, stream_h: u64, x: u64, ldx: usize, m: usize, k: usize, x_q: u64, x_sf: u64, kind: ActKind) bool {
        if (!p.matches(stream_h, x, ldx, m, k, x_q, x_sf, kind)) return false;
        p.uses_remaining -= 1;
        if (p.rows_budget >= m) p.rows_budget -= m else p.rows_budget = 0;
        if (p.uses_remaining == 0) p.valid = false;
        return true;
    }

    /// Consume either the full buffer (`x == p.x, m == p.m`) OR a 128-row-aligned strip slice `[r0..r0+m)`.
    /// Returns the exact sliced `(x_q, x_sf)` device pointers on hit, or null without mutating state on miss.
    pub fn consumeSlice(p: *PrequantSlot, stream_h: u64, x: u64, ldx: usize, m: usize, k: usize, kind: ActKind) ?ConsumedSlice {
        if (!p.valid or p.stream != stream_h or p.kind != kind or p.ldx != ldx or p.k != k or m == 0) return null;
        const budget = if (p.rows_budget > 0) p.rows_budget else @as(usize, p.uses_remaining) * p.m;
        if (budget < m) return null;
        if (x < p.x) return null;
        const row_bytes = ldx * 2;
        const byte_off = x - p.x;
        if (byte_off % row_bytes != 0) return null;
        const r0: usize = @intCast(byte_off / row_bytes);
        if ((r0 & 127) != 0 or r0 + m > p.m) return null;
        // Intermediate strips must be 128-row multiples so 128x4 SfAtom tiles align; final strip may end at p.m.
        if (r0 + m < p.m and (m & 127) != 0) return null;
        const q_row_bytes: usize = switch (kind) {
            .mx8 => k,
            .nvfp4_rht4, .nvfp4_plain => k / 2,
            .bf16 => return null,
        };
        const cp: usize = switch (kind) {
            .mx8 => ((k / 32) + 3) & ~@as(usize, 3),
            .nvfp4_rht4, .nvfp4_plain => ((k / 16) + 3) & ~@as(usize, 3),
            .bf16 => return null,
        };
        const out_q = p.x_q + r0 * q_row_bytes;
        const out_sf = p.x_sf + r0 * cp; // (r0 / 128) * (cp / 4) * 512 == r0 * cp
        const rem = budget - m;
        p.rows_budget = rem;
        p.uses_remaining = if (rem == 0) 0 else @intCast(@min(@as(usize, 255), (rem + p.m - 1) / p.m));
        if (rem == 0) p.valid = false;
        return .{ .x_q = out_q, .x_sf = out_sf };
    }

    pub fn overlapsScratch(p: PrequantSlot, lo: usize, hi: usize) bool {
        return p.valid and p.scratch_hi > p.scratch_lo and lo < p.scratch_hi and p.scratch_lo < hi;
    }

    pub fn clear(p: *PrequantSlot) void {
        p.valid = false;
        p.uses_remaining = 0;
        p.rows_budget = 0;
        p.scratch_lo = 0;
        p.scratch_hi = 0;
    }
};

/// Two-slot disjoint-bank scratch pool over `thor_lane.scratch` (288 MiB):
/// Bank 0 allocates at `[0 .. total)`, Bank 1 at `[scratch_bytes - total .. scratch_bytes)` (256B aligned).
/// Allows concurrent producers without aliasing or extra VRAM (e.g., F3 `mlp_hc` `s.mixed` 36-66 MiB +
/// F1 Shared Strip `S=4096` `shared_act` 1.1 MiB on opposite bank).
pub const PrequantPool = struct {
    slots: [2]PrequantSlot = .{ .{}, .{} },

    pub fn clearAll(pool: *PrequantPool) void {
        for (&pool.slots) |*s| s.clear();
    }

    pub fn clearOverlapping(pool: *PrequantPool, lo: usize, hi: usize) void {
        for (&pool.slots) |*s| if (s.overlapsScratch(lo, hi)) s.clear();
    }

    /// Find a scratch offset in `[0, capacity)` for `total` bytes disjoint from all valid slots.
    pub fn findDisjointOffset(pool: *const PrequantPool, total: usize, capacity: usize) ?usize {
        if (total == 0 or total > capacity) return null;
        if (!pool.overlapsAny(0, total)) return 0;
        const hi_off = (capacity - total) & ~@as(usize, 255);
        if (hi_off + total <= capacity and !pool.overlapsAny(hi_off, hi_off + total)) return hi_off;
        return null;
    }

    pub fn overlapsAny(pool: *const PrequantPool, lo: usize, hi: usize) bool {
        for (pool.slots) |s| if (s.overlapsScratch(lo, hi)) return true;
        return false;
    }

    pub fn publish(pool: *PrequantPool, slot: PrequantSlot) void {
        if (!slot.valid) return;
        for (&pool.slots) |*s| {
            if (s.valid and (s.x == slot.x or s.overlapsScratch(slot.scratch_lo, slot.scratch_hi))) s.clear();
        }
        for (&pool.slots) |*s| {
            if (!s.valid) {
                s.* = slot;
                return;
            }
        }
        pool.slots[0] = slot;
    }

    pub fn consumeSlice(pool: *PrequantPool, stream_h: u64, x: u64, ldx: usize, m: usize, k: usize, kind: ActKind) ?ConsumedSlice {
        for (&pool.slots) |*s| {
            if (s.consumeSlice(stream_h, x, ldx, m, k, kind)) |hit| return hit;
        }
        return null;
    }

    pub fn hasFor(pool: *const PrequantPool, stream_h: u64, x: u64, ldx: usize, m: usize, k: usize) bool {
        for (pool.slots) |p| {
            if (p.valid and p.stream == stream_h and p.x == x and p.ldx == ldx and p.m == m and p.k == k and
                (p.rows_budget > 0 or p.uses_remaining > 0)) return true;
        }
        return false;
    }
};

var active_thor = std.atomic.Value(?*Thor).init(null);

inline fn streamHandle(s: Stream) u64 {
    return if (s.handle) |p| @intFromPtr(p) else 0;
}

const CachedMx8 = struct {
    buf: DeviceBuffer,
    sf_off: usize,
    n_eff: usize = 0,
};

const CachedNvfp4 = struct {
    buf: DeviceBuffer,
    sf_off: usize,
    w_inv_gs: f32,
    n_eff: usize = 0,
};

/// Pre-permuted/sliced NVFP4 or MXFP8 weight matrix cached on device at load time (zero runtime re-quantization).
pub const CachedSubWeight = struct {
    buf: DeviceBuffer,
    sf_off: usize,
    n: usize,
    k: usize,
    w_inv_gs: f32,
    kind: ActKind,

    pub fn span(self: CachedSubWeight) WeightSpan {
        return .{ .ptr = self.buf.ptr, .bytes = self.buf.len };
    }
};

/// V19 Strike #2 load-time permutation of GDN `W_in_proj` (12352x2048) into:
/// - `qkvz[0..3]`: 4 disjoint head-group weights `[Q_g(512)|K_g(512)|V_g(1024)|Z_g(1024)]` (`N=3072`, exact 24x128 aligned)
/// - `ab`: `[b(32)|a(32)]` zero-padded to `N=ab.n` (`128` or `256` per cuBLASLt support)
pub const CachedGdn2dSplit = struct {
    qkvz: [4]CachedSubWeight,
    groups: u8,
    group_n: usize,
    ab: CachedSubWeight,
    w_scale: f32,
    kind: ActKind,

    pub fn free(self: *CachedGdn2dSplit) void {
        for (self.qkvz[0..self.groups]) |*q| q.buf.free();
        self.ab.buf.free();
    }
};

/// V19 Strike #4 load-time split of DSA `W_qkv` (9856x2048) into:
/// - `gate`: contiguous `[GATE_0(256) | ... | GATE_15(256)]` (`N=4096`, 4.50 MiB NVFP4)
/// - `qkv_idx`: `[Q_0..Q_15(4096) | K(512) | V(512) | IQ(512) | IK(128)]` (`N=5760`, 6.33 MiB NVFP4, L2-hot S=1280 strips)
pub const CachedQkvSplit = struct {
    gate: CachedSubWeight,
    qkv_idx: CachedSubWeight,
    w_scale: f32,
    kind: ActKind,

    pub fn free(self: *CachedQkvSplit) void {
        self.gate.buf.free();
        self.qkv_idx.buf.free();
    }
};

/// Once-quantized full-sequence activation `(x_q, x_sf)` reusable across head-group strips and split projections.
pub const QuantInput = struct {
    x_q: u64,
    x_sf: u64,
    m: usize,
    k: usize,
    kind: ActKind,

    pub fn sliceRows(self: QuantInput, r0: usize) ConsumedSlice {
        std.debug.assert((r0 & 127) == 0 and r0 <= self.m);
        const q_row_bytes: usize = if (self.kind == .mx8) self.k else self.k / 2;
        const cp: usize = if (self.kind == .mx8) (((self.k / 32) + 3) & ~@as(usize, 3)) else (((self.k / 16) + 3) & ~@as(usize, 3));
        return .{ .x_q = self.x_q + r0 * q_row_bytes, .x_sf = self.x_sf + r0 * cp };
    }
};

const PendingGdn2dProj = struct {
    valid: bool = false,
    stream: u64 = 0,
    x: u64 = 0,
    ldx: usize = 0,
    m: usize = 0,
    w: qmmf.Weight = undefined,
    y_proj: u64 = 0,
};

pub const PendingGdn2dHandle = struct {
    thor: *Thor,
    x: u64,
    ldx: usize,
    w: qmmf.Weight,
};

/// Single-reuse activation quantization cache for back-to-back sibling projections reading the same input buffer
/// (e.g. shared_gate -> shared_up on s.mixed, ple_key -> ple_val on s.ple_emb). Guarded by 10 exact invariants
/// including stream match, y != last_y, w.codes != last_w_codes, w.n == last_n, distinct plain vs RHT4 activation basis,
/// and invalidated immediately after 1 reuse or any non-matching call so mutated buffers never reuse stale state.
const ActCache = struct {
    valid: bool = false,
    stream: u64 = 0,
    x: u64 = 0,
    y: u64 = 0,
    w_codes: u64 = 0,
    ldx: usize = 0,
    m: usize = 0,
    n: usize = 0,
    k: usize = 0,
    x_q: u64 = 0,
    x_sf: u64 = 0,
    kind: ActKind = .bf16,

    fn matches(c: ActCache, stream_h: u64, x: u64, y: u64, w_codes: u64, ldx: usize, m: usize, n: usize, k: usize, x_q: u64, x_sf: u64, kind: ActKind) bool {
        return c.valid and c.stream == stream_h and c.kind == kind and c.x == x and c.y != y and c.w_codes != w_codes and
            c.ldx == ldx and c.m == m and c.n == n and c.k == k and c.x_q == x_q and c.x_sf == x_sf;
    }
};

const Plan = struct {
    desc: lt_.MatmulDesc,
    a: lt_.Layout,
    b: lt_.Layout,
    c: lt_.Layout,
    algo: lt_.Algo = undefined,
    ws: usize = 0,

    fn deinit(p: *Plan, api: lt_.Api) void {
        _ = api.cublasLtMatrixLayoutDestroy(p.c);
        _ = api.cublasLtMatrixLayoutDestroy(p.b);
        _ = api.cublasLtMatrixLayoutDestroy(p.a);
        _ = api.cublasLtMatmulDescDestroy(p.desc);
    }
};

pub const Thor = struct {
    gpa: std.mem.Allocator,
    d: *const Driver,
    lt: lt_.Library,
    layout_create_raw: ?LayoutCreateRaw = null,
    handle: lt_.Handle,
    mod: Module,
    unpack_mx: Function,
    unpack_bf: Function,
    unpack_rht4: ?Function = null,
    repack_mx: ?Function = null,
    repack_rht4: ?Function = null,
    repack_fp4_nvfp4: ?Function = null,
    repack_rht4_nvfp4: ?Function = null,
    quant_mx: ?Function = null,
    quant_fp4_nvfp4: ?Function = null,
    quant_rht4_nvfp4: ?Function = null,
    swiglu_rht4_nvfp4: ?Function = null,
    swiglu_fp4_nvfp4: ?Function = null,
    swiglu_mxfp8: ?Function = null,
    gather_nvfp4: ?Function = null,
    gather_mx8: ?Function = null,
    mx8_gemm: bool = false,
    mx8_min_n: usize = default_mx8_min_n,
    mx8_min_k: usize = default_mx8_min_k,
    nvfp4_min_n: usize = default_nvfp4_min_n,
    nvfp4_min_k: usize = default_nvfp4_min_k,
    fp4_nvfp4: bool = false,
    rht4_nvfp4: bool = false,
    mx8_nvfp4: bool = false,
    f1_epiq_on: bool = false,
    act_cache_on: bool = true,
    autotune_on: bool = true,
    strip_autotune_on: bool = true,
    c64_tcgen05_on: bool = false,
    v161_c64_tcgen05_on: bool = false,
    v165_decode_prequant_on: bool = false,
    v165_ple0_tcgen05_on: bool = false,
    v19_gdn_2d_g4_on: bool = false,
    v19_gdn_2d_groups: u8 = 2,
    v19_gdn_strip_bucket: u64 = 640,
    v19_gdn_2d_hook_on: bool = false,
    v19_qkv_split_on: bool = false,
    l2_pin_on: bool = true,
    stream_set_attr: ?StreamSetAttr = null,
    stream_is_capturing: ?StreamIsCapturing = null,
    last_capturing: bool = false,
    l2_max_window_bytes: usize = 0,
    act_cache: ActCache = .{},
    prequant: PrequantPool = .{},
    out_proj_prepared: usize = 0,
    out_proj_all_mx8: bool = true,
    hc_up_prepared: usize = 0,
    out_proj_main_prepared: usize = 0,
    out_proj_main_all_mx8: bool = true,
    main_model_sealed: bool = false,
    max_cache_bytes: usize = default_cache_mb << 20,
    cache_bytes: usize = 0,
    scratch: DeviceBuffer,
    workspace: DeviceBuffer,
    min_rows: usize,
    mx8_min_rows: usize = default_min_rows,
    sms: usize,
    /// The one stream calls may come from: the unpacked weight lives in one scratch buffer.
    stream: ?u64 = null,
    /// Scoped auxiliary stream (e.g. `cuda_batch_side.Side.stream`) strictly event-serialized with `stream` via fork/join.
    aux_stream: ?u64 = null,
    algos: std.AutoHashMapUnmanaged(Key, lt_.Algo) = .empty,
    plans: std.AutoHashMapUnmanaged(Key, Plan) = .empty,
    /// Pre-swizzled MXFP8 weights cached once at load (keyed by w.codes), eliminating per-chunk repackMx8 DRAM bounce.
    cached_mx8: std.AutoHashMapUnmanaged(u64, CachedMx8) = .empty,
    /// Pre-swizzled NVFP4 VEC16_UE4M3 weights cached once at load (keyed by w.codes), hitting 472.5 TF on sm_110a.
    cached_nvfp4: std.AutoHashMapUnmanaged(u64, CachedNvfp4) = .empty,
    /// Pre-unpacked row-major BF16 weights cached once at load for PLE (`key_proj` 32 MiB + `value_proj` 8 MiB, V16.5 opt-in).
    cached_bf16: std.AutoHashMapUnmanaged(u64, DeviceBuffer) = .empty,
    /// V19 Strike #2: per-layer permuted GDN `W_qkvz[4]` + `W_ab` cache (keyed by w.codes, opt-in default OFF).
    cached_gdn_2d: std.AutoHashMapUnmanaged(u64, CachedGdn2dSplit) = .empty,
    /// V19 Strike #4 helper: per-layer split DSA `W_gate` + `W_qkv_idx` cache (keyed by w.codes, opt-in default OFF).
    cached_qkv_split: std.AutoHashMapUnmanaged(u64, CachedQkvSplit) = .empty,
    /// Opt-in deferred GDN `in_proj` state when `TF_THOR_V19_GDN_2D_HOOK=1` bridges `thor_lane.run` -> `cuda_thor_gdn.launchMx8`.
    pending_gdn_2d: PendingGdn2dProj = .{},
    /// The weights `prepare` took, by their packed codes' device address.
    marked: std.AutoHashMapUnmanaged(u64, void) = .empty,
    warned: bool = false,

    /// The switch on (TF_THOR_LANE), then `open`; null otherwise.
    pub fn load(d: *const Driver) !?*Thor {
        if (!enabled(if (std.c.getenv(env)) |v| std.mem.span(v) else null)) return null;
        return open(d);
    }

    /// Compute capability 11.0 with cuBLASLt present, whatever the switch says (tests); null otherwise.
    pub fn open(d: *const Driver) !?*Thor {
        if (!kernels.available) return null;
        if ((try d.capability(0)) != capability) return null;
        const rows_cfg = try resolveMinRowsV161(
            if (std.c.getenv(v161_c64_tcgen05_env)) |v| std.mem.span(v) else null,
            if (std.c.getenv(v161_min_m_env)) |v| std.mem.span(v) else null,
            if (std.c.getenv(v15_min_rows_env)) |v| std.mem.span(v) else null,
            if (std.c.getenv(v15_c64_tcgen05_env)) |v| std.mem.span(v) else null,
            if (std.c.getenv(rows_env)) |v| std.mem.span(v) else null,
        );
        const min_rows = rows_cfg.min_rows;
        const c64_tcgen05_on = rows_cfg.c64_on;
        const v161_c64_tcgen05_on = rows_cfg.v161_on;
        const v165_decode_prequant_on = v165FlagFrom(if (std.c.getenv(v165_decode_prequant_env)) |v| std.mem.span(v) else null);
        const mx8_min_rows = try resolveMx8MinRows(
            if (std.c.getenv(v165_mx8_min_m_env)) |v| std.mem.span(v) else null,
            min_rows,
            c64_tcgen05_on,
        );
        const v165_ple0_tcgen05_on = v165FlagFrom(if (std.c.getenv(v165_ple0_tcgen05_env)) |v| std.mem.span(v) else null);
        const v19_gdn_2d_g4_on = optIn(if (std.c.getenv(v19_gdn_2d_g4_env)) |v| std.mem.span(v) else null);
        const v19_gdn_2d_groups = v19Gdn2dGroupsFrom(if (std.c.getenv(v19_gdn_2d_groups_env)) |v| std.mem.span(v) else null);
        const v19_gdn_strip_bucket = v19Gdn2dStripBucketFrom(if (std.c.getenv(v19_gdn_2d_strip_env)) |v| std.mem.span(v) else null, v19_gdn_2d_groups);
        const v19_gdn_2d_hook_on = v19_gdn_2d_g4_on and optIn(if (std.c.getenv(v19_gdn_2d_hook_env)) |v| std.mem.span(v) else null);
        const v19_qkv_split_on = optIn(if (std.c.getenv(v19_qkv_split_env)) |v| std.mem.span(v) else null);
        const mx8_wanted = enabled(if (std.c.getenv(mx8_gemm_env)) |v| std.mem.span(v) else null);
        const mx8_min_n = mx8MinNFrom(if (std.c.getenv(mx8_min_n_env)) |v| std.mem.span(v) else null);
        const mx8_min_k = mx8MinKFromV161(if (std.c.getenv(mx8_min_k_env)) |v| std.mem.span(v) else null, v161_c64_tcgen05_on);
        const nvfp4_min_n = nvfp4MinNFrom(if (std.c.getenv(nvfp4_min_n_env)) |v| std.mem.span(v) else null);
        const nvfp4_min_k = nvfp4MinKFrom(if (std.c.getenv(nvfp4_min_k_env)) |v| std.mem.span(v) else null);
        const max_cache_bytes = cacheBytesFrom(
            if (std.c.getenv(cache_env)) |v| std.mem.span(v) else null,
            if (std.c.getenv(cache_mb_env)) |v| std.mem.span(v) else null,
        );
        const v12_dense_on = enabled(if (std.c.getenv(v12_dense_env)) |v| std.mem.span(v) else null);
        const f1_epiq_on = f1EpiqWantedFor(
            if (std.c.getenv(f1_epiq_env)) |v| std.mem.span(v) else null,
            if (std.c.getenv(v13_env)) |v| std.mem.span(v) else null,
        );
        const fp4_nvfp4_wanted = v12_dense_on and enabled(if (std.c.getenv(fp4_nvfp4_env)) |v| std.mem.span(v) else null);
        const rht4_nvfp4_wanted = v12_dense_on and enabled(if (std.c.getenv(rht4_nvfp4_env)) |v| std.mem.span(v) else null);
        const mx8_nvfp4_wanted = optIn(if (std.c.getenv(mx8_nvfp4_env)) |v| std.mem.span(v) else null);
        const act_cache_on = enabled(if (std.c.getenv(act_cache_env)) |v| std.mem.span(v) else null);
        const autotune_on = enabled(if (std.c.getenv(autotune_env)) |v| std.mem.span(v) else null);
        const strip_autotune_on = autotune_on and enabled(if (std.c.getenv(strip_autotune_env)) |v| std.mem.span(v) else null);
        const l2_pin_on = enabled(if (std.c.getenv(l2_pin_env)) |v| std.mem.span(v) else null);
        var lt = lt_.Library.open() catch |e| {
            std.log.warn("thor lane: cuBLASLt unavailable ({s}); prompt rows stay on qmmf.cu", .{@errorName(e)});
            return null;
        };
        errdefer lt.close();
        const layout_create_raw = lt.lib.lookup(LayoutCreateRaw, "cublasLtMatrixLayoutCreate");
        const gpa = std.heap.c_allocator;
        const t = try gpa.create(Thor);
        errdefer gpa.destroy(t);
        var handle: lt_.Handle = null;
        try lt.check(lt.api.cublasLtCreate(&handle), "cublasLtCreate");
        errdefer _ = lt.api.cublasLtDestroy(handle);
        var mod = try Module.load(d, kernels.thor_lane);
        errdefer mod.unload();
        var device: c_int = 0;
        var sms: c_int = 0;
        try d.check(d.api.cuDeviceGet(&device, 0), "cuDeviceGet");
        try d.check(d.api.cuDeviceGetAttribute(&sms, .multiprocessor_count, device), "cuDeviceGetAttribute");
        var scratch = try DeviceBuffer.alloc(d, scratch_bytes);
        errdefer scratch.free();
        const workspace = try DeviceBuffer.alloc(d, workspace_bytes);
        const unpack_rht4 = mod.function("tf_thor_lane_unpack_rht4_bf16") catch null;
        const repack_mx = if (mx8_wanted) mod.function("tf_thor_lane_repack_mxfp8") catch null else null;
        const repack_rht4 = if (mx8_wanted) mod.function("tf_thor_lane_repack_rht4_mx8") catch null else null;
        const quant_mx = if (mx8_wanted) mod.function("tf_thor_lane_quant_mxfp8") catch null else null;
        const repack_fp4_nvfp4 = if (fp4_nvfp4_wanted) mod.function("tf_thor_lane_repack_fp4_nvfp4") catch null else null;
        const quant_fp4_nvfp4 = if (fp4_nvfp4_wanted) mod.function("tf_thor_lane_quant_fp4_nvfp4") catch null else null;
        const repack_rht4_nvfp4 = if (rht4_nvfp4_wanted) mod.function("tf_thor_lane_repack_rht4_nvfp4") catch null else null;
        const quant_rht4_nvfp4 = if (rht4_nvfp4_wanted or mx8_nvfp4_wanted) mod.function("tf_thor_lane_quant_rht4_nvfp4") catch null else null;
        const swiglu_rht4_nvfp4 = if (f1_epiq_on) mod.function("tf_thor_shared_swiglu_rht4_nvfp4") catch null else null;
        const swiglu_fp4_nvfp4 = if (f1_epiq_on) mod.function("tf_thor_shared_swiglu_fp4_nvfp4") catch null else null;
        const swiglu_mxfp8 = if (f1_epiq_on) mod.function("tf_thor_shared_swiglu_mxfp8") catch null else null;
        const gather_nvfp4 = mod.function("tf_thor_lane_gather_nvfp4") catch null;
        const gather_mx8 = mod.function("tf_thor_lane_gather_mx8") catch null;
        const mx8_on = mx8_wanted and repack_mx != null and quant_mx != null;
        const fp4_nvfp4_on = fp4_nvfp4_wanted and max_cache_bytes > 0 and layout_create_raw != null and repack_fp4_nvfp4 != null and quant_fp4_nvfp4 != null;
        const rht4_nvfp4_on = rht4_nvfp4_wanted and max_cache_bytes > 0 and layout_create_raw != null and repack_rht4_nvfp4 != null and quant_rht4_nvfp4 != null;
        const mx8_nvfp4_on = mx8_nvfp4_wanted and max_cache_bytes > 0 and layout_create_raw != null and quant_rht4_nvfp4 != null;
        var l2_max_win: usize = 0;
        var lib = d.lib;
        const set_attr = if (l2_pin_on) lib.lookup(StreamSetAttr, "cuStreamSetAttribute") else null;
        const stream_is_capturing = lib.lookup(StreamIsCapturing, "cuStreamIsCapturing");
        if (l2_pin_on and set_attr != null) {
            if (lib.lookup(DeviceGetAttrRaw, "cuDeviceGetAttribute")) |get_attr| {
                var dev: abi.Device = 0;
                if (d.api.cuCtxGetDevice(&dev) == 0 or d.api.cuDeviceGet(&dev, 0) == 0) {
                    var max_persist: c_int = 0;
                    var max_w: c_int = 0;
                    if (get_attr(&max_persist, cu_dev_attr_max_persisting_l2_cache_size, dev) == 0 and
                        get_attr(&max_w, cu_dev_attr_max_access_policy_window_size, dev) == 0 and
                        max_persist > 0 and max_w > 0)
                    {
                        const want = clampL2PinBytes(@intCast(max_persist), @intCast(max_w), max_l2_pin_bytes);
                        if (want > 0) {
                            if (lib.lookup(CtxSetLimit, "cuCtxSetLimit")) |set_lim| {
                                if (set_lim(cu_limit_persisting_l2_cache_size, want) == 0) {
                                    l2_max_win = want;
                                }
                            }
                        }
                    }
                }
            }
        }
        t.* = .{
            .gpa = gpa,
            .d = d,
            .lt = lt,
            .layout_create_raw = layout_create_raw,
            .handle = handle,
            .mod = mod,
            .unpack_mx = try mod.function("tf_thor_lane_unpack_mxfp8"),
            .unpack_bf = try mod.function("tf_thor_lane_unpack_bf16"),
            .unpack_rht4 = unpack_rht4,
            .repack_mx = repack_mx,
            .repack_rht4 = repack_rht4,
            .repack_fp4_nvfp4 = repack_fp4_nvfp4,
            .repack_rht4_nvfp4 = repack_rht4_nvfp4,
            .quant_mx = quant_mx,
            .quant_fp4_nvfp4 = quant_fp4_nvfp4,
            .quant_rht4_nvfp4 = quant_rht4_nvfp4,
            .swiglu_rht4_nvfp4 = swiglu_rht4_nvfp4,
            .swiglu_fp4_nvfp4 = swiglu_fp4_nvfp4,
            .swiglu_mxfp8 = swiglu_mxfp8,
            .gather_nvfp4 = gather_nvfp4,
            .gather_mx8 = gather_mx8,
            .mx8_gemm = mx8_on,
            .mx8_min_n = mx8_min_n,
            .mx8_min_k = mx8_min_k,
            .nvfp4_min_n = nvfp4_min_n,
            .nvfp4_min_k = nvfp4_min_k,
            .fp4_nvfp4 = fp4_nvfp4_on,
            .rht4_nvfp4 = rht4_nvfp4_on,
            .mx8_nvfp4 = mx8_nvfp4_on,
            .f1_epiq_on = f1_epiq_on,
            .act_cache_on = act_cache_on,
            .autotune_on = autotune_on,
            .strip_autotune_on = strip_autotune_on,
            .c64_tcgen05_on = c64_tcgen05_on,
            .v161_c64_tcgen05_on = v161_c64_tcgen05_on,
            .v165_decode_prequant_on = v165_decode_prequant_on,
            .v165_ple0_tcgen05_on = v165_ple0_tcgen05_on,
            .v19_gdn_2d_g4_on = v19_gdn_2d_g4_on,
            .v19_gdn_2d_groups = v19_gdn_2d_groups,
            .v19_gdn_strip_bucket = v19_gdn_strip_bucket,
            .v19_gdn_2d_hook_on = v19_gdn_2d_hook_on,
            .v19_qkv_split_on = v19_qkv_split_on,
            .l2_pin_on = l2_pin_on,
            .stream_set_attr = if (l2_max_win > 0) set_attr else null,
            .stream_is_capturing = stream_is_capturing,
            .l2_max_window_bytes = l2_max_win,
            .max_cache_bytes = max_cache_bytes,
            .scratch = scratch,
            .workspace = workspace,
            .min_rows = min_rows,
            .mx8_min_rows = mx8_min_rows,
            .sms = @intCast(sms),
        };
        active_thor.store(t, .release);
        if (mx8_on or fp4_nvfp4_on or rht4_nvfp4_on) {
            std.log.info("thor lane: prompt rows (>= {d}, mx8>={d}) on cuBLASLt (MXFP8 N>={d} K>={d}, NVFP4 N>={d} K>={d}, cache={d} MiB, fp4_nvfp4={}, rht4_nvfp4={}, mx8_nvfp4={}, f1_epiq={}, v15_c64={}, v161_c64={}, v165_preq={}, v165_ple0={})", .{
                min_rows,
                mx8_min_rows,
                mx8_min_n,
                mx8_min_k,
                nvfp4_min_n,
                nvfp4_min_k,
                max_cache_bytes >> 20,
                fp4_nvfp4_on,
                rht4_nvfp4_on,
                mx8_nvfp4_on,
                f1_epiq_on,
                c64_tcgen05_on,
                v161_c64_tcgen05_on,
                v165_decode_prequant_on,
                v165_ple0_tcgen05_on,
            });
        } else {
            std.log.info("thor lane: prompt rows (>= {d}) of MXFP8/BF16 lane weights on cuBLASLt ({s}=0 keeps qmmf.cu)", .{ min_rows, env });
        }
        return t;
    }

    pub fn unload(t: *Thor) void {
        _ = active_thor.cmpxchgStrong(t, null, .acq_rel, .monotonic);
        var mit = t.cached_mx8.valueIterator();
        while (mit.next()) |c| c.buf.free();
        t.cached_mx8.deinit(t.gpa);
        var nit = t.cached_nvfp4.valueIterator();
        while (nit.next()) |c| c.buf.free();
        t.cached_nvfp4.deinit(t.gpa);
        var bit = t.cached_bf16.valueIterator();
        while (bit.next()) |b| b.free();
        t.cached_bf16.deinit(t.gpa);
        var git = t.cached_gdn_2d.valueIterator();
        while (git.next()) |g| g.free();
        t.cached_gdn_2d.deinit(t.gpa);
        var qit = t.cached_qkv_split.valueIterator();
        while (qit.next()) |q| q.free();
        t.cached_qkv_split.deinit(t.gpa);
        var it = t.plans.valueIterator();
        while (it.next()) |p| p.deinit(t.lt.api);
        t.plans.deinit(t.gpa);
        t.algos.deinit(t.gpa);
        t.marked.deinit(t.gpa);
        t.workspace.free();
        t.scratch.free();
        t.mod.unload();
        _ = t.lt.api.cublasLtDestroy(t.handle);
        t.lt.close();
        t.gpa.destroy(t);
    }

    /// At load, one weight a family puts on this lane: MXFP8 or BF16 that fits the scratch, every MXFP8 scale inside
    /// [scale_lo, scale_hi] (`scales`: the packed scale bytes on the host). Marks it, then runs one call a output type
    /// on `x` and `y` (device scratch of min_rows rows of the widest k, and of the widest n in fp32) so its algorithm,
    /// plans, cached pre-swizzled buffers, and cuBLASLt kernel exist before any request. False: stays on qmmf.cu.
    pub fn prepare(t: *Thor, s: Stream, w: qmmf.Weight, scales: ?[]const u8, x: u64, y: u64) !bool {
        if (w.mode != .fp4 and w.mode != .mxfp8 and w.mode != .bf16 and w.mode != .rht4) return false;
        if (w.mode == .rht4 and (t.unpack_rht4 == null or w.row_scales == 0)) return false;
        const fp4_padded = w.mode == .fp4 and t.v161_c64_tcgen05_on and t.useNvfp4Padded(t.min_rows, w);
        if (w.mode == .fp4 and !t.useNvfp4(t.min_rows, w) and !fp4_padded) return false;
        const k: usize = w.k;
        if (k % qmmf.group != 0 or w.n % 4 != 0) return false;
        if (w.mode != .fp4 and @as(usize, w.npad) * k * 2 > scratch_bytes) return false;
        if (w.mode == .mxfp8 and !exactScales(scales orelse return false, w.n, w.k)) return false;
        if (fp4_padded) {
            t.preparePaddedF32(s, w, x) catch return false;
            t.act_cache.valid = false;
            t.prequant.clearAll();
            if (!t.hasPaddedLowPrecCached(t.min_rows, w)) return false;
            try t.marked.put(t.gpa, w.codes, {});
            return true;
        }
        if (w.mode == .fp4) {
            // Plain .fp4 runs exclusively on native NVFP4 cuBLASLt (no BF16 unpack fallback); verify plan + cache first.
            if (w.n % 8 == 0) _ = t.planNvfp4(s, t.min_rows, w.n, k, .bf16) catch return false;
            _ = t.planNvfp4(s, t.min_rows, w.n, k, .f32) catch return false;
            if ((try t.getOrCacheNvfp4(s, w)) == null) return false;
        }
        if (t.v165_ple0_tcgen05_on and t.c64_tcgen05_on and isPleBf16Weight(w)) {
            _ = try t.getOrCacheBf16(s, w);
        }
        if (w.n % 8 == 0) try t.run(s, x, k, t.min_rows, w, y, .bf16);
        try t.run(s, x, k, t.min_rows, w, y, .f32);
        t.act_cache.valid = false;
        t.prequant.clearAll();
        // Track main-model hc_up / mixer.down / out_proj before attachMtp() so MTP's RHT4 o_proj never poisons GDN MXFP8 prequant.
        if ((w.n == 8192 and w.k == 256) or (w.n == 10240 and w.k == 320)) {
            t.hc_up_prepared += 1;
        } else if ((w.n == 256 and w.k == 8192) or (w.n == 320 and w.k == 10240)) {
            t.main_model_sealed = true;
        }
        if (w.n == 2048 and w.k == 4096) {
            t.out_proj_prepared += 1;
            const is_cached_mx8 = !t.useNvfp4(t.min_rows, w) and t.useMx8(t.min_rows, w) and t.cached_mx8.contains(w.codes);
            if (!is_cached_mx8) t.out_proj_all_mx8 = false;
            if (t.hc_up_prepared > 0 and (t.hc_up_prepared & 1) == 1) t.main_model_sealed = true;
            if (!t.main_model_sealed) {
                t.out_proj_main_prepared += 1;
                if (!is_cached_mx8) t.out_proj_main_all_mx8 = false;
            }
        }
        try t.marked.put(t.gpa, w.codes, {});
        if (t.c64_tcgen05_on) {
            // V15-C2b / V16.5: pre-warm both full-prefill bucket 0 and small-M C64 buckets (64 for MXFP8 if enabled, 128..512)
            // once at load time before CUDA Graph capture so no runtime call ever runs selectBestAlgo or touches PrequantPool.
            if (t.useNvfp4(default_min_rows, w)) {
                if (w.n % 8 == 0) {
                    if (t.planNvfp4Bucket(s, default_min_rows, w.n, k, .bf16, 0)) |_| {} else |_| {}
                }
                if (t.planNvfp4Bucket(s, default_min_rows, w.n, k, .f32, 0)) |_| {} else |_| {}
            } else if (t.useMx8(default_min_rows, w)) {
                if (w.n % 8 == 0) {
                    if (t.planMx8Bucket(s, default_min_rows, w.n, k, .bf16, 0)) |_| {} else |_| {}
                }
                if (t.planMx8Bucket(s, default_min_rows, w.n, k, .f32, 0)) |_| {} else |_| {}
            } else if (t.v165_ple0_tcgen05_on and w.mode == .bf16 and t.cached_bf16.contains(w.codes)) {
                if (w.n % 8 == 0) {
                    if (t.planBucket(s, default_min_rows, w.n, k, k, .bf16, 0)) |_| {} else |_| {}
                }
                if (t.planBucket(s, default_min_rows, w.n, k, k, .f32, 0)) |_| {} else |_| {}
            }
            if (t.hasLowPrecCached(t.min_rows, w)) {
                const eff_min_b: usize = if (w.mode == .mxfp8 and !t.mx8_nvfp4 and t.cached_mx8.contains(w.codes)) t.mx8_min_rows else t.min_rows;
                for (c64_buckets) |b| {
                    if (b < eff_min_b) continue;
                    const bm: usize = @intCast(b);
                    if (bm >= t.min_rows and t.useNvfp4(bm, w)) {
                        if (w.n % 8 == 0) {
                            if (t.planNvfp4Bucket(s, bm, w.n, k, .bf16, b)) |_| {} else |_| {}
                        }
                        if (t.planNvfp4Bucket(s, bm, w.n, k, .f32, b)) |_| {} else |_| {}
                    } else if (t.useMx8(bm, w)) {
                        if (w.n % 8 == 0) {
                            if (t.planMx8Bucket(s, bm, w.n, k, .bf16, b)) |_| {} else |_| {}
                        }
                        if (t.planMx8Bucket(s, bm, w.n, k, .f32, b)) |_| {} else |_| {}
                    }
                }
            } else if (t.v165_ple0_tcgen05_on and w.mode == .bf16 and t.cached_bf16.contains(w.codes)) {
                for (c64_buckets) |b| {
                    if (b < t.min_rows) continue;
                    const bm: usize = @intCast(b);
                    if (w.n % 8 == 0) {
                        if (t.planBucket(s, bm, w.n, k, k, .bf16, b)) |_| {} else |_| {}
                    }
                    if (t.planBucket(s, bm, w.n, k, k, .f32, b)) |_| {} else |_| {}
                }
            } else if (t.v161_c64_tcgen05_on and t.paddedWeightEligible(w)) {
                // V16.1-L4: cache & pre-warm narrow/unaligned-N dense weights (`hc_down` 260->272, 80B 324->336,
                // `mixer.down` 256->256) once at load so C64 decode/verify runs tcgen05 with zero capture allocs/syncs.
                t.preparePaddedF32(s, w, x) catch {};
            }
            t.act_cache.valid = false;
            t.prequant.clearAll();
        }
        if (t.strip_autotune_on and w.n == 12352 and w.k == 2048 and w.n % 8 == 0) {
            // Pre-warm GDN macro-strip cuBLASLt buckets (S=512 + merged tail <=1024) once at load when PrequantPool is empty.
            _ = t.prepareStrip(s, w, 512, .bf16) catch false;
            _ = t.prepareStrip(s, w, 1024, .bf16) catch false;
            t.act_cache.valid = false;
            t.prequant.clearAll();
        }
        if (t.v19_gdn_2d_g4_on and w.n == 12352 and w.k == 2048) {
            _ = t.prepareGdn2dSplit(s, w) catch null;
            t.act_cache.valid = false;
            t.prequant.clearAll();
        }
        if (t.v19_qkv_split_on and w.n == 9856 and w.k == 2048) {
            _ = t.prepareQkvSplit(s, w) catch null;
            t.act_cache.valid = false;
            t.prequant.clearAll();
        } else if (t.strip_autotune_on and w.n == 512 and w.k == 2048 and w.n % 8 == 0) {
            // Pre-warm shared-expert gate/up strip buckets once at load so runStrip never autotunes over live PrequantPool.
            _ = t.prepareStrip(s, w, 2048, .bf16) catch false;
            _ = t.prepareStrip(s, w, 4096, .bf16) catch false;
            t.act_cache.valid = false;
            t.prequant.clearAll();
        } else if (t.strip_autotune_on and w.n == 2048 and w.k == 512 and w.n % 8 == 0) {
            // Pre-warm shared-expert down strip buckets once at load (both bf16 and f32 output modes).
            _ = t.prepareStrip(s, w, 2048, .bf16) catch false;
            _ = t.prepareStrip(s, w, 4096, .bf16) catch false;
            _ = t.prepareStrip(s, w, 2048, .f32) catch false;
            _ = t.prepareStrip(s, w, 4096, .f32) catch false;
            t.act_cache.valid = false;
            t.prequant.clearAll();
        }
        return true;
    }

    /// Whether `w` already has a pre-swizzled NVFP4 or MXFP8 weight buffer cached on device (zero graph-capture alloc/unpack).
    pub fn hasLowPrecCached(t: *const Thor, m: usize, w: qmmf.Weight) bool {
        if (t.useNvfp4(m, w)) {
            if (t.cached_nvfp4.get(w.codes)) |c| if (c.n_eff == w.n) return true;
        }
        if (w.mode != .fp4 and t.useMx8(m, w)) {
            if (t.cached_mx8.get(w.codes)) |c| if (c.n_eff == w.n) return true;
        }
        return false;
    }

    /// 16-aligned padded output width (`260 -> 272`, `324 -> 336`, `256 -> 256`) for cuBLASLt tcgen05 narrow-N FP32 GEMMs.
    pub fn paddedN(w: qmmf.Weight) usize {
        return (@as(usize, w.n) + 15) & ~@as(usize, 15);
    }

    /// True iff `w` is a narrow/unaligned-N dense projection (`hc_down` 260x8192 -> 272, 80B 324x10240 -> 336,
    /// `mixer.down` 256x8192 -> 256) eligible for zero-padded-N cuBLASLt tcgen05 FP32 readout under `TF_THOR_V161_C64_TCGEN05=1`.
    pub fn paddedWeightEligible(t: *const Thor, w: qmmf.Weight) bool {
        if (!t.v161_c64_tcgen05_on) return false;
        if (w.n < v161_padded_min_n or w.n % 4 != 0 or w.k < 2048 or w.k % 128 != 0) return false;
        if (paddedN(w) > w.npad) return false;
        if (t.useNvfp4(t.min_rows, w) or t.useMx8(t.min_rows, w)) return false;
        return t.useNvfp4Padded(t.min_rows, w) or t.useMx8Padded(t.min_rows, w);
    }

    pub fn useNvfp4Padded(t: *const Thor, m: usize, w: qmmf.Weight) bool {
        if (!t.v161_c64_tcgen05_on) return false;
        const ok_fp4 = w.mode == .fp4 and t.fp4_nvfp4;
        const ok_rht4 = w.mode == .rht4 and t.rht4_nvfp4 and w.row_scales != 0;
        const ok_mx8 = w.mode == .mxfp8 and t.mx8_nvfp4;
        if (!ok_fp4 and !ok_rht4 and !ok_mx8) return false;
        const n_eff = paddedN(w);
        if (w.n < v161_padded_min_n or w.n % 4 != 0 or n_eff > w.npad) return false;
        if (w.k < 2048 or w.k < t.nvfp4_min_k or w.k % 128 != 0) return false;
        return Nvfp4Layout.actOnly(m, w.k).total <= scratch_bytes;
    }

    pub fn useMx8Padded(t: *const Thor, m: usize, w: qmmf.Weight) bool {
        if (!t.v161_c64_tcgen05_on) return false;
        const ok_mode = w.mode == .mxfp8 or (w.mode == .rht4 and t.repack_rht4 != null and w.row_scales != 0);
        if (!t.mx8_gemm or !ok_mode) return false;
        const n_eff = paddedN(w);
        if (w.n < v161_padded_min_n or w.n % 4 != 0 or n_eff > w.npad) return false;
        if (w.k < 2048 or w.k < t.mx8_min_k or w.k % 128 != 0) return false;
        return Mx8Layout.actOnly(m, w.k).total <= scratch_bytes;
    }

    pub fn hasPaddedLowPrecCached(t: *const Thor, m: usize, w: qmmf.Weight) bool {
        const n_eff = paddedN(w);
        if (t.useNvfp4Padded(m, w)) {
            if (t.cached_nvfp4.get(w.codes)) |c| if (c.n_eff == n_eff) return true;
        }
        if (w.mode != .fp4 and t.useMx8Padded(m, w)) {
            if (t.cached_mx8.get(w.codes)) |c| if (c.n_eff == n_eff) return true;
        }
        return false;
    }

    /// Scoped opt-in for an auxiliary stream (`cuda_batch_side.Side.stream`) strictly event-serialized with `t.stream`
    /// via `fork.record -> aux.wait(fork)` and `join.record(aux) -> main.wait(join)`. Clears `act_cache` at boundaries
    /// and evicts any unconsumed `prequant` slots belonging to the departing auxiliary stream.
    pub fn setAuxStream(t: *Thor, s: ?Stream) void {
        const prev = t.aux_stream;
        const next: ?u64 = if (s) |st| streamHandle(st) else null;
        t.act_cache.valid = false;
        if (prev) |ph| {
            if (next == null or next.? != ph) {
                for (&t.prequant.slots) |*slot| {
                    if (slot.valid and slot.stream == ph) slot.clear();
                }
            }
        }
        t.aux_stream = next;
    }

    /// Eligibility for zero-padded-N FP32 cuBLASLt tcgen05 readout (`hc_down` 260->272 at `m >= min_rows`,
    /// or MXFP8-only padded-N down to `mx8_min_rows` under `TF_THOR_V165_MX8_MIN_M`; NEVER NVFP4 below `min_rows`).
    /// Strictly requires pre-cached weight so CUDA Graph capture performs zero allocs/repacks/syncs.
    pub fn takesPaddedF32(t: *Thor, s: Stream, m: usize, w: qmmf.Weight, ldx: usize) bool {
        if (!t.v161_c64_tcgen05_on or !t.marked.contains(w.codes)) return false;
        if (m < t.min_rows) {
            if (w.mode != .mxfp8 or !t.cached_mx8.contains(w.codes)) return false;
            if (m < t.mx8_min_rows or t.mx8_nvfp4 or !t.useMx8Padded(m, w)) return false;
            const cw = t.cached_mx8.get(w.codes) orelse return false;
            if (cw.n_eff != paddedN(w)) return false;
        } else {
            if (!t.hasPaddedLowPrecCached(m, w)) return false;
        }
        if (ldx < w.k or ldx % 8 != 0) return false;
        return t.allowsStream(s);
    }

    fn allowsStream(t: *Thor, s: Stream) bool {
        const h = streamHandle(s);
        if (t.aux_stream) |ah| if (ah == h) return true;
        if (t.stream == null) t.stream = h;
        if (t.stream.? == h) return true;
        if (!t.warned) std.log.warn("thor lane: a second stream; its prompt rows stay on qmmf.cu", .{});
        t.warned = true;
        return false;
    }

    fn isCapturing(t: *const Thor, s: Stream) bool {
        const f = t.stream_is_capturing orelse return false;
        var status: c_int = 0;
        return f(s.handle, &status) == 0 and status != 0;
    }

    /// Output-aware eligibility: `.f32` outputs require n % 4 == 0 (16B aligned), `.bf16` requires n % 8 == 0.
    pub fn takesOut(t: *Thor, s: Stream, m: usize, w: qmmf.Weight, ldx: usize, out: qmmf.Out) bool {
        if (out == .bf16 and w.n % 8 != 0) return false;
        return t.takes(s, m, w, ldx);
    }

    /// The calls this lane takes: enough rows on a prepared weight, aligned rows, and the one stream the scratch
    /// belongs to (another stream's calls stay on qmmf.cu, said once).
    /// Below `default_min_rows` (V15-C2b / V16.1 / V16.5 C64 tcgen05), only cached NVFP4/MXFP8 (or V16.5 cached PLE BF16)
    /// weights are taken so small-M decode/verify never falls back to BF16 unpack or allocates during CUDA Graph capture.
    /// HARD QUALITY LAW: NVFP4 (4-bit W4A4) NEVER runs below `t.min_rows` (>= 128); only 8-bit W8A8 MXFP8 may run down to `t.mx8_min_rows`.
    pub fn takes(t: *Thor, s: Stream, m: usize, w: qmmf.Weight, ldx: usize) bool {
        if (!t.marked.contains(w.codes)) return false;
        if (m < t.min_rows) {
            if (w.mode != .mxfp8 or !t.cached_mx8.contains(w.codes)) return false;
            if (m < t.mx8_min_rows or t.mx8_nvfp4 or !t.useMx8(m, w)) return false;
            const cw = t.cached_mx8.get(w.codes) orelse return false;
            if (cw.n_eff != w.n) return false;
            return t.takesCommon(s, m, w, ldx);
        }
        if (t.c64_tcgen05_on and m < default_min_rows and !t.hasLowPrecCached(m, w)) {
            if (!(w.mode == .bf16 and t.v165_ple0_tcgen05_on and t.cached_bf16.contains(w.codes))) return false;
        }
        return t.takesCommon(s, m, w, ldx);
    }

    /// Strip-bucket eligibility (`m >= strip_min_rows = 256`) so `S=512` and 128-row-aligned tail strips stay on cuBLASLt
    /// NVFP4/MXFP8 while decode/verify keep the strict `default_min_rows = 513` floor in `takes()`.
    pub fn takesStrip(t: *Thor, s: Stream, m: usize, w: qmmf.Weight, ldx: usize, out: qmmf.Out) bool {
        if (m < strip_min_rows or !t.marked.contains(w.codes)) return false;
        if (out == .bf16 and w.n % 8 != 0) return false;
        return t.takesCommon(s, m, w, ldx);
    }

    fn takesCommon(t: *Thor, s: Stream, m: usize, w: qmmf.Weight, ldx: usize) bool {
        if (w.mode == .fp4 and (!t.useNvfp4(m, w) or !t.cached_nvfp4.contains(w.codes))) return false;
        if (ldx < w.k or ldx % 8 != 0) return false;
        return t.allowsStream(s);
    }

    /// Pre-warm and cache the strip-height cuBLASLt algorithm & plan for `(strip_m, w.n, w.k, out)` ahead of a strip loop.
    pub fn prepareStrip(t: *Thor, s: Stream, w: qmmf.Weight, strip_m: usize, out: qmmf.Out) !bool {
        if (!t.takesStrip(s, strip_m, w, w.k, out)) return false;
        const bucket: u64 = if (t.strip_autotune_on) autotuneBucket(strip_m) else 0;
        if (t.useNvfp4(strip_m, w)) {
            _ = try t.planNvfp4Bucket(s, strip_m, w.n, w.k, out, bucket);
            _ = try t.getOrCacheNvfp4(s, w);
            return true;
        }
        if (t.useMx8(strip_m, w)) {
            _ = try t.planMx8Bucket(s, strip_m, w.n, w.k, out, bucket);
            _ = try t.getOrCacheMx8(s, w);
            return true;
        }
        _ = try t.planBucket(s, strip_m, w.n, w.k, w.k, out, bucket);
        return true;
    }

    /// Contiguous cached device span `(ptr, bytes)` for `w` (NVFP4 or MXFP8), used for L2 persisting-window pinning.
    pub fn cachedWeightSpan(t: *const Thor, w: qmmf.Weight) ?WeightSpan {
        if (t.cached_nvfp4.get(w.codes)) |c| return .{ .ptr = c.buf.ptr, .bytes = c.buf.len };
        if (t.cached_mx8.get(w.codes)) |c| return .{ .ptr = c.buf.ptr, .bytes = c.buf.len };
        return null;
    }

    /// Set a CUDA 13.2 `CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW` persisting L2 window (clamped to `l2_max_window_bytes <= 24 MiB`).
    pub fn setL2Window(t: *const Thor, s: Stream, ptr: u64, bytes: usize, hit_ratio: f32) bool {
        const set_attr = t.stream_set_attr orelse return false;
        var val: StreamAttrValue = .{ .pad = @splat(0) };
        if (ptr != 0 and bytes > 0 and t.l2_max_window_bytes > 0) {
            const win_bytes = @min(bytes, t.l2_max_window_bytes);
            val.window = .{
                .base_ptr = @ptrFromInt(ptr),
                .num_bytes = win_bytes,
                .hit_ratio = std.math.clamp(hit_ratio, 0.0, 1.0),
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
        return set_attr(s.handle, cu_stream_attr_access_policy_window, &val) == 0;
    }

    /// Pin cached dense weight `w` (e.g. `W_in_proj = 13.58 MiB` or `W_attn_proj = 10.83 MiB`) in Thor's persisting L2
    /// across a strip loop so `W` stays L2-hot across all `32K / S` strips. Returns false if uncached or > 24 MiB.
    pub fn pinWeightL2(t: *const Thor, s: Stream, w: qmmf.Weight, hit_ratio: f32) bool {
        if (!t.l2_pin_on or t.l2_max_window_bytes == 0) return false;
        const span = t.cachedWeightSpan(w) orelse return false;
        if (span.bytes == 0 or span.bytes > t.l2_max_window_bytes) return false;
        return t.setL2Window(s, span.ptr, span.bytes, hit_ratio);
    }

    /// Clear the stream's L2 access-policy window back to default streaming behavior after a strip loop.
    pub fn unpinL2(t: *const Thor, s: Stream) void {
        _ = t.setL2Window(s, 0, 0, 0.0);
    }

    /// Whether this call can use native Blackwell block-scaled NVFP4 VEC16_UE4M3 cuBLASLt (1,035 TF ootst).
    fn useNvfp4(t: *const Thor, m: usize, w: qmmf.Weight) bool {
        const ok_fp4 = w.mode == .fp4 and t.fp4_nvfp4;
        const ok_rht4 = w.mode == .rht4 and t.rht4_nvfp4 and w.row_scales != 0;
        const ok_mx8 = w.mode == .mxfp8 and t.mx8_nvfp4;
        if (!ok_fp4 and !ok_rht4 and !ok_mx8) return false;
        if (w.n < t.nvfp4_min_n or w.k < t.nvfp4_min_k or w.n % 16 != 0 or w.k % 128 != 0) return false;
        return Nvfp4Layout.actOnly(m, w.k).total <= scratch_bytes;
    }

    /// Whether this call uses native Blackwell block-scaled MXFP8 x MXFP8 cuBLASLt instead of BF16 unpack.
    /// Exact BF16 weights (`w.mode == .bf16`) are 100% untouched.
    fn useMx8(t: *const Thor, m: usize, w: qmmf.Weight) bool {
        const ok_mode = w.mode == .mxfp8 or (w.mode == .rht4 and t.repack_rht4 != null and w.row_scales != 0);
        if (!t.mx8_gemm or !ok_mode) return false;
        if (w.n < t.mx8_min_n or w.k < t.mx8_min_k or w.n % 16 != 0 or w.k % 128 != 0) return false;
        if (t.cached_mx8.contains(w.codes) or t.max_cache_bytes > 0) {
            if (Mx8Layout.actOnly(m, w.k).total <= scratch_bytes) return true;
        }
        return Mx8Layout.of(m, w.n, w.k).total <= scratch_bytes;
    }

    fn getOrCacheNvfp4(t: *Thor, s: Stream, w: qmmf.Weight) !?CachedNvfp4 {
        return t.getOrCacheNvfp4WithN(s, w, w.n);
    }

    fn getOrCacheNvfp4WithN(t: *Thor, s: Stream, w: qmmf.Weight, n_eff: usize) !?CachedNvfp4 {
        if (t.cached_nvfp4.get(w.codes)) |c| {
            return if (c.n_eff == n_eff) c else null;
        }
        const wb = Nvfp4Layout.weightBytes(n_eff, w.k);
        if (t.max_cache_bytes == 0 or wb.total > t.max_cache_bytes -| t.cache_bytes) return null;
        var buf = DeviceBuffer.alloc(t.d, wb.total) catch return null;
        errdefer buf.free();
        if (n_eff != w.n) {
            try t.d.check(t.d.api.cuMemsetD8Async(buf.ptr, 0, wb.total, s.handle), "cuMemsetD8Async(nvfp4 pad)");
        }
        const w_q = buf.ptr;
        const w_sf = buf.ptr + wb.sf_off;
        var w_inv_gs: f32 = 1.0;
        if (w.mode == .fp4) {
            // 100% bit-lossless permutation of qmmf .fp4 tiles -> row-major E2M1 + swizzled VEC16_UE4M3 scales.
            // w.scale carries weight_scale_2 directly, so w_inv_gs = 1.0.
            w_inv_gs = 1.0;
            try t.repackFp4Nvfp4(s, w, w_q, w_sf);
        } else if (w.mode == .rht4) {
            const rs_host = try t.gpa.alloc(f32, w.n);
            defer t.gpa.free(rs_host);
            const rs_bytes = std.mem.sliceAsBytes(rs_host);
            try t.d.check(t.d.api.cuMemcpyDtoH_v2(rs_bytes.ptr, w.row_scales, rs_bytes.len), "cuMemcpyDtoH(row_scales)");
            var max_rs: f32 = 0.0;
            for (rs_host) |v| {
                const a = @abs(v);
                if (std.math.isFinite(a) and a > max_rs) max_rs = a;
            }
            if (max_rs <= 0.0 or !std.math.isFinite(max_rs)) {
                buf.free();
                return null;
            }
            w_inv_gs = max_rs;
            try t.repackRht4Nvfp4(s, w, w_q, w_sf, 1.0 / max_rs);
        } else {
            // Opt-in MXFP8 -> exact BF16 unpack into scratch -> forward RHT-64 NVFP4 into cached buffer.
            try t.unpack(s, w);
            w_inv_gs = nvfp4_mxfp8_w_inv_gs;
            try t.quantRht4Nvfp4(s, t.scratch.ptr, w.k, w.n, w.k, w_q, w_sf, nvfp4_mxfp8_w_gs);
        }
        const entry: CachedNvfp4 = .{ .buf = buf, .sf_off = wb.sf_off, .w_inv_gs = w_inv_gs, .n_eff = n_eff };
        try t.cached_nvfp4.put(t.gpa, w.codes, entry);
        t.cache_bytes += wb.total;
        return entry;
    }

    fn getOrCacheMx8(t: *Thor, s: Stream, w: qmmf.Weight) !?CachedMx8 {
        return t.getOrCacheMx8WithN(s, w, w.n);
    }

    fn getOrCacheMx8WithN(t: *Thor, s: Stream, w: qmmf.Weight, n_eff: usize) !?CachedMx8 {
        if (t.cached_mx8.get(w.codes)) |c| {
            return if (c.n_eff == n_eff) c else null;
        }
        const wb = Mx8Layout.weightBytes(n_eff, w.k);
        if (t.max_cache_bytes == 0 or wb.total > t.max_cache_bytes -| t.cache_bytes) return null;
        var buf = DeviceBuffer.alloc(t.d, wb.total) catch return null;
        errdefer buf.free();
        if (n_eff != w.n) {
            try t.d.check(t.d.api.cuMemsetD8Async(buf.ptr, 0, wb.total, s.handle), "cuMemsetD8Async(mx8 pad)");
        }
        try t.repackMx8(s, w, buf.ptr, buf.ptr + wb.sf_off);
        const entry: CachedMx8 = .{ .buf = buf, .sf_off = wb.sf_off, .n_eff = n_eff };
        try t.cached_mx8.put(t.gpa, w.codes, entry);
        t.cache_bytes += wb.total;
        return entry;
    }

    /// Cache an unpacked row-major BF16 weight on device at load time (V16.5 PLE `key_proj` 32 MiB + `value_proj` 8 MiB,
    /// hard-capped at 2 entries = 40 MiB max). Eliminates per-call unpack & scratch clobber for graph-safe BF16 tcgen05.
    fn getOrCacheBf16(t: *Thor, s: Stream, w: qmmf.Weight) !?DeviceBuffer {
        if (t.cached_bf16.get(w.codes)) |b| return b;
        if (w.mode != .bf16 or t.cached_bf16.count() >= 2) return null;
        const bytes: usize = @as(usize, w.n) * @as(usize, w.k) * 2;
        if (t.max_cache_bytes == 0 or bytes > t.max_cache_bytes -| t.cache_bytes) return null;
        var buf = DeviceBuffer.alloc(t.d, bytes) catch return null;
        errdefer buf.free();
        try t.unpack(s, w);
        try t.d.check(t.d.api.cuMemcpyDtoDAsync_v2(buf.ptr, t.scratch.ptr, bytes, s.handle), "cuMemcpyDtoDAsync(bf16 cache)");
        try t.cached_bf16.put(t.gpa, w.codes, buf);
        t.cache_bytes += bytes;
        return buf;
    }

    /// Cache & pre-warm bucket 0 + all C64 small-M buckets (`64` for MXFP8 if enabled, `128..512`) for a padded-N FP32 weight (`hc_down` 260->272).
    fn preparePaddedF32(t: *Thor, s: Stream, w: qmmf.Weight, x: u64) !void {
        const n_eff = paddedN(w);
        if (t.useNvfp4Padded(t.min_rows, w)) {
            if ((try t.getOrCacheNvfp4WithN(s, w, n_eff)) == null) return;
            _ = t.planNvfp4Bucket(s, default_min_rows, n_eff, w.k, .f32, 0) catch {};
            for (c64_buckets) |b| {
                if (b < t.min_rows) continue;
                _ = t.planNvfp4Bucket(s, @intCast(b), n_eff, w.k, .f32, b) catch {};
            }
        } else if (w.mode != .fp4 and t.useMx8Padded(t.min_rows, w)) {
            if ((try t.getOrCacheMx8WithN(s, w, n_eff)) == null) return;
            _ = t.planMx8Bucket(s, default_min_rows, n_eff, w.k, .f32, 0) catch {};
            const eff_min_b: usize = if (w.mode == .mxfp8) t.mx8_min_rows else t.min_rows;
            for (c64_buckets) |b| {
                if (b < eff_min_b) continue;
                _ = t.planMx8Bucket(s, @intCast(b), n_eff, w.k, .f32, b) catch {};
            }
        } else return;
        // When autotune is disabled, execute one warmup launch into a tiny temp buffer so cuBLASLt loads the cubin before capture.
        if (!t.autotune_on) {
            var tmp_y = DeviceBuffer.alloc(t.d, t.min_rows * n_eff * 4) catch return;
            defer tmp_y.free();
            t.runPaddedF32(s, x, w.k, t.min_rows, w, tmp_y.ptr) catch {};
        }
    }

    /// Consume a PrequantPool slice on `stream_h`, or (when `stream_h` is the strictly fork/join event-serialized
    /// `aux_stream`, e.g. `cuda_batch_side.Side.stream`) safely consume a primary-stream published slot (`mlp_hc` `s.mixed`).
    pub fn consumePrequant(t: *Thor, stream_h: u64, x: u64, ldx: usize, m: usize, k: usize, kind: ActKind) ?ConsumedSlice {
        if (t.prequant.consumeSlice(stream_h, x, ldx, m, k, kind)) |hit| return hit;
        if (t.aux_stream) |ah| {
            if (stream_h == ah) {
                if (t.stream) |main_h| {
                    if (main_h != ah) return t.prequant.consumeSlice(main_h, x, ldx, m, k, kind);
                }
            }
        }
        return null;
    }

    /// Graph-capture-safe padded-N FP32 cuBLASLt tcgen05 matmul (`y [m, paddedN(w)]` f32, rows `0..w.n-1` exact,
    /// rows `w.n..paddedN(w)-1` zero). Requires `takesPaddedF32` (pre-cached weight, zero allocs/repacks/syncs).
    pub fn runPaddedF32(t: *Thor, s: Stream, x: u64, ldx: usize, m: usize, w: qmmf.Weight, y: u64) !void {
        const capturing = t.isCapturing(s);
        if (capturing != t.last_capturing) {
            t.act_cache.valid = false;
            t.last_capturing = capturing;
        }
        const stream_h = streamHandle(s);
        const n_eff = paddedN(w);
        const bucket_min: usize = if (w.mode == .mxfp8 and !t.mx8_nvfp4) t.mx8_min_rows else t.min_rows;
        const bucket: u64 = if (m < default_min_rows) c64AutotuneBucketFor(m, bucket_min) else 0;
        if (m >= t.min_rows and t.useNvfp4Padded(m, w)) {
            if (t.cached_nvfp4.get(w.codes)) |cw| {
                if (cw.n_eff == n_eff) {
                    const p = try t.planNvfp4Bucket(s, m, n_eff, w.k, .f32, bucket);
                    const lay = Nvfp4Layout.actOnly(m, w.k);
                    const w_q = cw.buf.ptr;
                    const w_sf = cw.buf.ptr + cw.sf_off;
                    const act_kind: ActKind = if (w.mode == .fp4) .nvfp4_plain else .nvfp4_rht4;
                    var x_q: u64 = 0;
                    var x_sf: u64 = 0;
                    if (t.consumePrequant(stream_h, x, ldx, m, w.k, act_kind)) |hit| {
                        x_q = hit.x_q;
                        x_sf = hit.x_sf;
                    } else {
                        const off = t.prequant.findDisjointOffset(lay.total, scratch_bytes) orelse blk: {
                            t.prequant.clearOverlapping(0, lay.total);
                            break :blk @as(usize, 0);
                        };
                        x_q = t.scratch.ptr + off + lay.x_q;
                        x_sf = t.scratch.ptr + off + lay.x_sf;
                        if (w.mode == .fp4) {
                            try t.quantFp4Nvfp4(s, x, ldx, m, w.k, x_q, x_sf, nvfp4_act_gs);
                        } else {
                            try t.quantRht4Nvfp4(s, x, ldx, m, w.k, x_q, x_sf, nvfp4_act_gs);
                        }
                    }
                    t.act_cache.valid = false;
                    try t.lt.check(t.lt.api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_a_scale_pointer, &w_sf, @sizeOf(u64)), "set a scale ptr(nvfp4 pad)");
                    try t.lt.check(t.lt.api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_b_scale_pointer, &x_sf, @sizeOf(u64)), "set b scale ptr(nvfp4 pad)");
                    const alpha: f32 = w.scale * cw.w_inv_gs * nvfp4_act_inv_gs;
                    const zero: f32 = 0;
                    try t.lt.check(t.lt.api.cublasLtMatmul(t.handle, p.desc, &alpha, w_q, p.a, x_q, p.b, &zero, y, p.c, y, p.c, &p.algo, t.workspace.ptr, workspace_bytes, s.handle), "cublasLtMatmul(nvfp4 pad)");
                    return;
                }
            }
        }
        if (w.mode != .fp4 and t.useMx8Padded(m, w)) {
            if (t.cached_mx8.get(w.codes)) |cw| {
                if (cw.n_eff == n_eff) {
                    const p = try t.planMx8Bucket(s, m, n_eff, w.k, .f32, bucket);
                    const lay = Mx8Layout.actOnly(m, w.k);
                    const w_q = cw.buf.ptr;
                    const w_sf = cw.buf.ptr + cw.sf_off;
                    var x_q: u64 = 0;
                    var x_sf: u64 = 0;
                    if (t.consumePrequant(stream_h, x, ldx, m, w.k, .mx8)) |hit| {
                        x_q = hit.x_q;
                        x_sf = hit.x_sf;
                    } else {
                        const off = t.prequant.findDisjointOffset(lay.total, scratch_bytes) orelse blk: {
                            t.prequant.clearOverlapping(0, lay.total);
                            break :blk @as(usize, 0);
                        };
                        x_q = t.scratch.ptr + off + lay.x_q;
                        x_sf = t.scratch.ptr + off + lay.x_sf;
                        try t.quantMx8(s, x, ldx, m, w.k, x_q, x_sf);
                    }
                    t.act_cache.valid = false;
                    try t.lt.check(t.lt.api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_a_scale_pointer, &w_sf, @sizeOf(u64)), "set a scale ptr(mx8 pad)");
                    try t.lt.check(t.lt.api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_b_scale_pointer, &x_sf, @sizeOf(u64)), "set b scale ptr(mx8 pad)");
                    const zero: f32 = 0;
                    try t.lt.check(t.lt.api.cublasLtMatmul(t.handle, p.desc, &w.scale, w_q, p.a, x_q, p.b, &zero, y, p.c, y, p.c, &p.algo, t.workspace.ptr, workspace_bytes, s.handle), "cublasLtMatmul(mx8 pad)");
                    return;
                }
            }
        }
        return error.NoAlgorithm;
    }

    /// y [m, n] (bf16 or fp32) = x [m, k] (rows `ldx` apart) times w, fp32 sums times w.scale, one rounding.
    pub fn run(t: *Thor, s: Stream, x: u64, ldx: usize, m: usize, w: qmmf.Weight, y: u64, out: qmmf.Out) !void {
        const bucket: u64 = if (t.c64_tcgen05_on and m < default_min_rows) blk: {
            if (m >= t.min_rows and t.useNvfp4(m, w)) break :blk c64AutotuneBucketFor(m, t.min_rows);
            if (t.useMx8(m, w)) break :blk c64AutotuneBucketFor(m, if (w.mode == .mxfp8 and !t.mx8_nvfp4) t.mx8_min_rows else t.min_rows);
            if (w.mode == .bf16 and t.v165_ple0_tcgen05_on and t.cached_bf16.contains(w.codes)) break :blk c64AutotuneBucketFor(m, t.min_rows);
            break :blk 0;
        } else 0;
        return t.runWithBucket(s, x, ldx, m, w, y, out, bucket);
    }

    /// Strip-bucket matmul selecting the strip-height autotuned cuBLASLt algorithm bucket (`M ∈ {512, 1024, 2048, 4096}`).
    pub fn runStrip(t: *Thor, s: Stream, x: u64, ldx: usize, m: usize, w: qmmf.Weight, y: u64, out: qmmf.Out) !void {
        const bucket: u64 = if (t.strip_autotune_on) autotuneBucket(m) else 0;
        return t.runWithBucket(s, x, ldx, m, w, y, out, bucket);
    }

    fn runWithBucket(t: *Thor, s: Stream, x: u64, ldx: usize, m: usize, w: qmmf.Weight, y: u64, out: qmmf.Out, bucket: u64) !void {
        const capturing = t.isCapturing(s);
        if (capturing != t.last_capturing) {
            // Reset act_cache across CUDA Graph capture boundaries so node 0 never reuses pre-capture scratch.
            t.act_cache.valid = false;
            t.last_capturing = capturing;
        }
        const stream_h = streamHandle(s);
        if (t.pending_gdn_2d.valid) {
            // Fail-closed flush if a previous deferred GDN `in_proj` was not consumed by `cuda_thor_gdn.launchMx8`.
            const p = t.pending_gdn_2d;
            t.pending_gdn_2d.valid = false;
            try t.runWithBucketCore(.{ .d = t.d, .handle = @ptrFromInt(p.stream) }, p.x, p.ldx, p.m, p.w, p.y_proj, .bf16, 0);
        }
        if (t.v19_gdn_2d_hook_on and t.v19_gdn_2d_g4_on and !capturing and
            w.n == 12352 and w.k == 2048 and out == .bf16 and m >= 512 and t.hasGdn2dSplit(w))
        {
            t.pending_gdn_2d = .{ .valid = true, .stream = stream_h, .x = x, .ldx = ldx, .m = m, .w = w, .y_proj = y };
            return;
        }
        return t.runWithBucketCore(s, x, ldx, m, w, y, out, bucket);
    }

    /// Direct matmul bypassing the V19 deferred GDN hook (fail-closed fallback).
    pub fn runDirectNoHook(t: *Thor, s: Stream, x: u64, ldx: usize, m: usize, w: qmmf.Weight, y: u64, out: qmmf.Out) !void {
        return t.runWithBucketCore(s, x, ldx, m, w, y, out, 0);
    }

    fn runWithBucketCore(t: *Thor, s: Stream, x: u64, ldx: usize, m: usize, w: qmmf.Weight, y: u64, out: qmmf.Out, bucket: u64) !void {
        const stream_h = streamHandle(s);
        if (m >= t.min_rows and t.useNvfp4(m, w)) {
            if (t.planNvfp4Bucket(s, m, w.n, w.k, out, bucket)) |p| {
                if (try t.getOrCacheNvfp4(s, w)) |cw| {
                    const lay = Nvfp4Layout.actOnly(m, w.k);
                    const w_q = cw.buf.ptr;
                    const w_sf = cw.buf.ptr + cw.sf_off;
                    const act_kind: ActKind = if (w.mode == .fp4) .nvfp4_plain else .nvfp4_rht4;
                    var x_q: u64 = 0;
                    var x_sf: u64 = 0;
                    if (t.consumePrequant(stream_h, x, ldx, m, w.k, act_kind)) |hit| {
                        x_q = hit.x_q;
                        x_sf = hit.x_sf;
                        t.act_cache.valid = false;
                    } else {
                        const off = t.prequant.findDisjointOffset(lay.total, scratch_bytes) orelse blk: {
                            t.prequant.clearOverlapping(0, lay.total);
                            break :blk @as(usize, 0);
                        };
                        x_q = t.scratch.ptr + off + lay.x_q;
                        x_sf = t.scratch.ptr + off + lay.x_sf;
                        if (t.act_cache_on and t.act_cache.matches(stream_h, x, y, w.codes, ldx, m, w.n, w.k, x_q, x_sf, act_kind)) {
                            t.act_cache.valid = false;
                        } else {
                            if (w.mode == .fp4) {
                                try t.quantFp4Nvfp4(s, x, ldx, m, w.k, x_q, x_sf, nvfp4_act_gs);
                            } else {
                                try t.quantRht4Nvfp4(s, x, ldx, m, w.k, x_q, x_sf, nvfp4_act_gs);
                            }
                            t.act_cache = .{ .valid = t.act_cache_on, .stream = stream_h, .x = x, .y = y, .w_codes = w.codes, .ldx = ldx, .m = m, .n = w.n, .k = w.k, .x_q = x_q, .x_sf = x_sf, .kind = act_kind };
                        }
                    }
                    try t.lt.check(t.lt.api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_a_scale_pointer, &w_sf, @sizeOf(u64)), "set a scale ptr(nvfp4)");
                    try t.lt.check(t.lt.api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_b_scale_pointer, &x_sf, @sizeOf(u64)), "set b scale ptr(nvfp4)");
                    const alpha: f32 = w.scale * cw.w_inv_gs * nvfp4_act_inv_gs;
                    const zero: f32 = 0;
                    try t.lt.check(t.lt.api.cublasLtMatmul(t.handle, p.desc, &alpha, w_q, p.a, x_q, p.b, &zero, y, p.c, y, p.c, &p.algo, t.workspace.ptr, workspace_bytes, s.handle), "cublasLtMatmul(nvfp4)");
                    return;
                }
            } else |_| {}
        }
        if (w.mode == .fp4) return error.NoAlgorithm;
        if (t.useMx8(m, w)) {
            if (t.planMx8Bucket(s, m, w.n, w.k, out, bucket)) |p| {
                var w_q: u64 = 0;
                var w_sf: u64 = 0;
                var x_q: u64 = 0;
                var x_sf: u64 = 0;
                var ok_layout = false;
                var weight_in_scratch = false;
                var prequant_hit = false;
                if (try t.getOrCacheMx8(s, w)) |cw| {
                    const lay = Mx8Layout.actOnly(m, w.k);
                    if (lay.total <= scratch_bytes) {
                        w_q = cw.buf.ptr;
                        w_sf = cw.buf.ptr + cw.sf_off;
                        if (t.consumePrequant(stream_h, x, ldx, m, w.k, .mx8)) |hit| {
                            x_q = hit.x_q;
                            x_sf = hit.x_sf;
                            prequant_hit = true;
                        } else {
                            const off = t.prequant.findDisjointOffset(lay.total, scratch_bytes) orelse blk: {
                                t.prequant.clearOverlapping(0, lay.total);
                                break :blk @as(usize, 0);
                            };
                            x_q = t.scratch.ptr + off + lay.x_q;
                            x_sf = t.scratch.ptr + off + lay.x_sf;
                        }
                        ok_layout = true;
                    }
                }
                if (!ok_layout) {
                    const lay = Mx8Layout.of(m, w.n, w.k);
                    if (lay.total <= scratch_bytes) {
                        t.prequant.clearOverlapping(0, lay.total);
                        w_q = t.scratch.ptr + lay.w_q;
                        w_sf = t.scratch.ptr + lay.w_sf;
                        x_q = t.scratch.ptr + lay.x_q;
                        x_sf = t.scratch.ptr + lay.x_sf;
                        try t.repackMx8(s, w, w_q, w_sf);
                        ok_layout = true;
                        weight_in_scratch = true;
                    }
                }
                if (ok_layout) {
                    if (prequant_hit) {
                        t.act_cache.valid = false;
                    } else if (!weight_in_scratch and t.act_cache_on and t.act_cache.matches(stream_h, x, y, w.codes, ldx, m, w.n, w.k, x_q, x_sf, .mx8)) {
                        t.act_cache.valid = false;
                    } else {
                        try t.quantMx8(s, x, ldx, m, w.k, x_q, x_sf);
                        t.act_cache = .{ .valid = t.act_cache_on and !weight_in_scratch, .stream = stream_h, .x = x, .y = y, .w_codes = w.codes, .ldx = ldx, .m = m, .n = w.n, .k = w.k, .x_q = x_q, .x_sf = x_sf, .kind = .mx8 };
                    }
                    try t.lt.check(t.lt.api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_a_scale_pointer, &w_sf, @sizeOf(u64)), "set a scale ptr(mx8)");
                    try t.lt.check(t.lt.api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_b_scale_pointer, &x_sf, @sizeOf(u64)), "set b scale ptr(mx8)");
                    const zero: f32 = 0;
                    try t.lt.check(t.lt.api.cublasLtMatmul(t.handle, p.desc, &w.scale, w_q, p.a, x_q, p.b, &zero, y, p.c, y, p.c, &p.algo, t.workspace.ptr, workspace_bytes, s.handle), "cublasLtMatmul(mx8)");
                    return;
                }
            } else |_| {}
        }
        // V16.5 Track 3: lossless cached-BF16 PLE tcgen05 (zero unpack, zero scratch clobber, CUDA-Graph safe).
        if (w.mode == .bf16 and t.v165_ple0_tcgen05_on) {
            if (t.cached_bf16.get(w.codes)) |cw| {
                const p = try t.planBucket(s, m, w.n, w.k, ldx, out, bucket);
                const zero: f32 = 0;
                try t.lt.check(t.lt.api.cublasLtMatmul(t.handle, p.desc, &w.scale, cw.ptr, p.a, x, p.b, &zero, y, p.c, y, p.c, &p.algo, t.workspace.ptr, workspace_bytes, s.handle), "cublasLtMatmul(bf16 cached)");
                return;
            }
        }
        t.act_cache.valid = false;
        t.prequant.clearAll();
        const p = try t.planBucket(s, m, w.n, w.k, ldx, out, bucket);
        try t.unpack(s, w);
        const zero: f32 = 0;
        try t.lt.check(t.lt.api.cublasLtMatmul(t.handle, p.desc, &w.scale, t.scratch.ptr, p.a, x, p.b, &zero, y, p.c, y, p.c, &p.algo, t.workspace.ptr, workspace_bytes, s.handle), "cublasLtMatmul");
    }

    /// Acquire a disjoint bank in thor_lane's scratch for an upstream fused epilogue kernel (F1 DSA, F2 GDN, F3 HC, V16.5 Decode).
    pub fn tryAcquireScratch(t: *Thor, s: Stream, m: usize, k: usize, kind: ActKind) ?ScratchSlice {
        const req_min: usize = if (kind == .mx8) t.mx8_min_rows else t.min_rows;
        if (m < req_min or k % 64 != 0) return null;
        const h = streamHandle(s);
        const on_aux = if (t.aux_stream) |ah| ah == h else false;
        if (!on_aux) {
            if (t.stream != null and t.stream.? != h) return null;
            if (t.stream == null) t.stream = h;
        }
        const rp_m = (m + 127) & ~@as(usize, 127);
        switch (kind) {
            .mx8 => {
                const lay = Mx8Layout.actOnly(m, k);
                const off = t.prequant.findDisjointOffset(lay.total, scratch_bytes) orelse return null;
                t.act_cache.valid = false;
                return .{
                    .x_q = t.scratch.ptr + off + lay.x_q,
                    .x_sf = t.scratch.ptr + off + lay.x_sf,
                    .rp_m = rp_m,
                    .cp = ((k / 32) + 3) & ~@as(usize, 3),
                    .scratch_lo = off,
                    .scratch_hi = off + lay.total,
                };
            },
            .nvfp4_rht4, .nvfp4_plain => {
                const lay = Nvfp4Layout.actOnly(m, k);
                const off = t.prequant.findDisjointOffset(lay.total, scratch_bytes) orelse return null;
                t.act_cache.valid = false;
                return .{
                    .x_q = t.scratch.ptr + off + lay.x_q,
                    .x_sf = t.scratch.ptr + off + lay.x_sf,
                    .rp_m = rp_m,
                    .cp = ((k / 16) + 3) & ~@as(usize, 3),
                    .scratch_lo = off,
                    .scratch_hi = off + lay.total,
                };
            },
            .bf16 => return null,
        }
    }

    /// Determine exact quantized activation basis `thor_lane.run` will execute for prepared weight `w` at `m` rows.
    pub fn weightActKind(t: *const Thor, m: usize, w: qmmf.Weight) ?ActKind {
        if (!t.marked.contains(w.codes)) return null;
        if (m >= t.min_rows and t.useNvfp4(m, w)) {
            if (t.cached_nvfp4.get(w.codes)) |c| if (c.n_eff == w.n) {
                return if (w.mode == .fp4) .nvfp4_plain else .nvfp4_rht4;
            };
        }
        const mx_min: usize = if (w.mode == .mxfp8 and !t.mx8_nvfp4) t.mx8_min_rows else t.min_rows;
        if (w.mode != .fp4 and m >= mx_min and t.useMx8(m, w)) {
            if (t.cached_mx8.get(w.codes)) |c| if (c.n_eff == w.n) return .mx8;
        }
        return null;
    }

    /// Determine exact quantized activation basis `thor_lane.runPaddedF32` will execute for padded-N weight `w` (`hc_down` 260->272).
    pub fn weightActKindPadded(t: *const Thor, m: usize, w: qmmf.Weight) ?ActKind {
        if (!t.v161_c64_tcgen05_on or !t.marked.contains(w.codes)) return null;
        const n_eff = paddedN(w);
        if (m >= t.min_rows and t.useNvfp4Padded(m, w)) {
            if (t.cached_nvfp4.get(w.codes)) |c| if (c.n_eff == n_eff) {
                return if (w.mode == .fp4) .nvfp4_plain else .nvfp4_rht4;
            };
        }
        const mx_min: usize = if (w.mode == .mxfp8 and !t.mx8_nvfp4) t.mx8_min_rows else t.min_rows;
        if (w.mode != .fp4 and m >= mx_min and t.useMx8Padded(m, w)) {
            if (t.cached_mx8.get(w.codes)) |c| if (c.n_eff == n_eff) return .mx8;
        }
        return null;
    }

    /// Acquire a disjoint scratch slice matching the exact quantized basis of padded-N weight `w` (`hc_down` 260->272).
    pub fn tryAcquireForPaddedWeight(t: *Thor, s: Stream, m: usize, w: qmmf.Weight) ?WeightQuantSlice {
        const kind = t.weightActKindPadded(m, w) orelse return null;
        const sl = t.tryAcquireScratch(s, m, w.k, kind) orelse return null;
        return .{ .slice = sl, .kind = kind };
    }

    /// Acquire a disjoint scratch slice matching the exact quantized basis of prepared weight `w`.
    pub fn tryAcquireForWeight(t: *Thor, s: Stream, m: usize, w: qmmf.Weight) ?WeightQuantSlice {
        const kind = t.weightActKind(m, w) orelse return null;
        const sl = t.tryAcquireScratch(s, m, w.k, kind) orelse return null;
        return .{ .slice = sl, .kind = kind };
    }

    /// Acquire a disjoint scratch slice ONLY when BOTH weights `w0`, `w1` share the same quantized basis (e.g. shared_gate + shared_up).
    pub fn tryAcquireForWeightPair(t: *Thor, s: Stream, m: usize, w0: qmmf.Weight, w1: qmmf.Weight) ?WeightQuantSlice {
        if (w0.k != w1.k) return null;
        const k0 = t.weightActKind(m, w0) orelse return null;
        const k1 = t.weightActKind(m, w1) orelse return null;
        if (k0 != k1) return null;
        const sl = t.tryAcquireScratch(s, m, w0.k, k0) orelse return null;
        return .{ .slice = sl, .kind = k0 };
    }

    /// Publish a freshly pre-quantized activation buffer for `uses` immediate downstream Thor.run consumer(s).
    pub fn publishPrequant(t: *Thor, s: Stream, x: u64, ldx: usize, m: usize, k: usize, x_q: u64, x_sf: u64, kind: ActKind, uses: u8) void {
        t.act_cache.valid = false;
        if (uses == 0 or kind == .bf16) return;
        const total = switch (kind) {
            .mx8 => Mx8Layout.actOnly(m, k).total,
            .nvfp4_rht4, .nvfp4_plain => Nvfp4Layout.actOnly(m, k).total,
            .bf16 => 0,
        };
        const lo: usize = if (x_q >= t.scratch.ptr and x_q - t.scratch.ptr <= scratch_bytes) @intCast(x_q - t.scratch.ptr) else 0;
        const hi: usize = @min(scratch_bytes, lo + total);
        t.prequant.publish(.{
            .valid = true,
            .stream = streamHandle(s),
            .x = x,
            .ldx = ldx,
            .m = m,
            .k = k,
            .x_q = x_q,
            .x_sf = x_sf,
            .kind = kind,
            .uses_remaining = uses,
            .rows_budget = m * uses,
            .scratch_lo = lo,
            .scratch_hi = hi,
        });
    }

    pub fn hasPrequantFor(t: *const Thor, s: Stream, x: u64, ldx: usize, m: usize, k: usize) bool {
        return t.prequant.hasFor(streamHandle(s), x, ldx, m, k);
    }

    /// True iff `PrequantPool` holds a live entry for `(s, x, ldx, m, w.k)` matching the exact quantized basis of `w`.
    pub fn hasPrequantForWeight(t: *const Thor, s: Stream, x: u64, ldx: usize, m: usize, w: qmmf.Weight) bool {
        const kind = t.weightActKind(m, w) orelse return false;
        const sh = streamHandle(s);
        for (t.prequant.slots) |p| {
            if (p.valid and p.stream == sh and p.x == x and p.ldx == ldx and p.m == m and p.k == w.k and p.kind == kind and
                (p.rows_budget > 0 or p.uses_remaining > 0)) return true;
        }
        return false;
    }

    /// Whether `shared_down` can consume fused SwiGLU+quant output directly from thor_lane scratch.
    pub fn canFuseSharedSwiGLU(t: *const Thor, m: usize, width: usize, w_down: qmmf.Weight) bool {
        if (!t.f1_epiq_on or width % 64 != 0 or w_down.k != width or m < t.min_rows) return false;
        if (t.useNvfp4(m, w_down) and t.cached_nvfp4.contains(w_down.codes)) {
            if (w_down.mode == .fp4) return t.swiglu_fp4_nvfp4 != null;
            if (w_down.mode == .rht4) return t.swiglu_rht4_nvfp4 != null;
        }
        if (w_down.mode != .fp4 and t.useMx8(m, w_down) and t.cached_mx8.contains(w_down.codes)) {
            return t.swiglu_mxfp8 != null;
        }
        return false;
    }

    /// V13-F1 Fused Shared-Expert SwiGLU + inline RHT4/FP4/MXFP8 quant straight into a disjoint bank of thor_lane scratch.
    pub fn runFusedSharedSwiGLU(t: *Thor, s: Stream, gate: u64, up: u64, act_key: u64, m: usize, width: usize, w_down: qmmf.Weight, out: qmmf.Out) !bool {
        if (!t.f1_epiq_on or width % 64 != 0 or w_down.k != width) return false;
        if (!t.takesOut(s, m, w_down, width, out)) return false;
        const rp_m = (m + 127) & ~@as(usize, 127);
        if (m >= t.min_rows and t.useNvfp4(m, w_down) and t.cached_nvfp4.contains(w_down.codes)) {
            const lay = Nvfp4Layout.actOnly(m, width);
            const off = t.prequant.findDisjointOffset(lay.total, scratch_bytes) orelse return false;
            const x_q = t.scratch.ptr + off + lay.x_q;
            const x_sf = t.scratch.ptr + off + lay.x_sf;
            if (w_down.mode == .rht4) {
                const f = t.swiglu_rht4_nvfp4 orelse return false;
                const total_warps: usize = (rp_m * (width / 64)) / 4;
                var a: launch_.Args = .{};
                a.add(gate);
                a.add(up);
                a.add(x_q);
                a.add(x_sf);
                a.add(nvfp4_act_gs);
                a.add(@as(i32, @intCast(m)));
                a.add(@as(i32, @intCast(width)));
                const blocks = @min((total_warps + 7) / 8, t.sms * 16);
                try launch_.launch(f, .{ .grid = .{ .x = @intCast(blocks), .y = 1, .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } }, s, &a);
                t.publishPrequant(s, act_key, width, m, width, x_q, x_sf, .nvfp4_rht4, 1);
                return true;
            }
            if (w_down.mode == .fp4) {
                const f = t.swiglu_fp4_nvfp4 orelse return false;
                const total_threads: usize = rp_m * (width / 64) * 8;
                var a: launch_.Args = .{};
                a.add(gate);
                a.add(up);
                a.add(x_q);
                a.add(x_sf);
                a.add(nvfp4_act_gs);
                a.add(@as(i32, @intCast(m)));
                a.add(@as(i32, @intCast(width)));
                const blocks = @min((total_threads + 255) / 256, t.sms * 16);
                try launch_.launch(f, .{ .grid = .{ .x = @intCast(blocks), .y = 1, .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } }, s, &a);
                t.publishPrequant(s, act_key, width, m, width, x_q, x_sf, .nvfp4_plain, 1);
                return true;
            }
        }
        if (w_down.mode != .fp4 and t.useMx8(m, w_down) and t.cached_mx8.contains(w_down.codes)) {
            const f = t.swiglu_mxfp8 orelse return false;
            const lay = Mx8Layout.actOnly(m, width);
            const off = t.prequant.findDisjointOffset(lay.total, scratch_bytes) orelse return false;
            const x_q = t.scratch.ptr + off + lay.x_q;
            const x_sf = t.scratch.ptr + off + lay.x_sf;
            const total_threads: usize = rp_m * (width / 32) * 4;
            var a: launch_.Args = .{};
            a.add(gate);
            a.add(up);
            a.add(x_q);
            a.add(x_sf);
            a.add(@as(i32, @intCast(m)));
            a.add(@as(i32, @intCast(width)));
            const blocks = @min((total_threads + 255) / 256, t.sms * 16);
            try launch_.launch(f, .{ .grid = .{ .x = @intCast(blocks), .y = 1, .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } }, s, &a);
            t.publishPrequant(s, act_key, width, m, width, x_q, x_sf, .mx8, 1);
            return true;
        }
        return false;
    }

    fn repackFp4Nvfp4(t: *Thor, s: Stream, w: qmmf.Weight, out_q: u64, out_sf: u64) !void {
        const rp_n = (@as(usize, w.n) + 127) & ~@as(usize, 127);
        const runs: usize = rp_n * (w.k / 64) * 4;
        var a: launch_.Args = .{};
        a.add(w.codes);
        a.add(w.scales);
        a.add(out_q);
        a.add(out_sf);
        a.add(@as(i32, @intCast(w.n)));
        a.add(@as(i32, @intCast(w.npad)));
        a.add(@as(i32, @intCast(w.k)));
        a.add(@as(i64, @intCast(runs)));
        const blocks = @min((runs + 255) / 256, t.sms * 16);
        try launch_.launch(t.repack_fp4_nvfp4.?, .{
            .grid = .{ .x = @intCast(blocks), .y = 1, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
        }, s, &a);
    }

    fn quantFp4Nvfp4(t: *Thor, s: Stream, x: u64, ldx: usize, m: usize, k: usize, out_q: u64, out_sf: u64, act_gs: f32) !void {
        const rp_m = (m + 127) & ~@as(usize, 127);
        const total_threads: usize = rp_m * (k / 64) * 8;
        var a: launch_.Args = .{};
        a.add(x);
        a.add(out_q);
        a.add(out_sf);
        a.add(act_gs);
        a.add(@as(i32, @intCast(m)));
        a.add(@as(i32, @intCast(k)));
        a.add(@as(i32, @intCast(ldx)));
        const blocks = @min((total_threads + 255) / 256, t.sms * 16);
        try launch_.launch(t.quant_fp4_nvfp4.?, .{
            .grid = .{ .x = @intCast(blocks), .y = 1, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
        }, s, &a);
    }

    fn repackRht4Nvfp4(t: *Thor, s: Stream, w: qmmf.Weight, out_q: u64, out_sf: u64, inv_w_global: f32) !void {
        const rp_n = (@as(usize, w.n) + 127) & ~@as(usize, 127);
        const runs: usize = rp_n * (w.k / 64) * 4;
        var a: launch_.Args = .{};
        a.add(w.codes);
        a.add(w.scales);
        a.add(w.row_scales);
        a.add(out_q);
        a.add(out_sf);
        a.add(inv_w_global);
        a.add(@as(i32, @intCast(w.n)));
        a.add(@as(i32, @intCast(w.npad)));
        a.add(@as(i32, @intCast(w.k)));
        a.add(@as(i64, @intCast(runs)));
        const blocks = @min((runs + 255) / 256, t.sms * 16);
        try launch_.launch(t.repack_rht4_nvfp4.?, .{
            .grid = .{ .x = @intCast(blocks), .y = 1, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
        }, s, &a);
    }

    fn quantRht4Nvfp4(t: *Thor, s: Stream, x: u64, ldx: usize, m: usize, k: usize, out_q: u64, out_sf: u64, act_gs: f32) !void {
        const rp_m = (m + 127) & ~@as(usize, 127);
        const total_warps: usize = (rp_m * (k / 64)) / 4;
        var a: launch_.Args = .{};
        a.add(x);
        a.add(out_q);
        a.add(out_sf);
        a.add(act_gs);
        a.add(@as(i32, @intCast(m)));
        a.add(@as(i32, @intCast(k)));
        a.add(@as(i32, @intCast(ldx)));
        const blocks = @min((total_warps + 7) / 8, t.sms * 16);
        try launch_.launch(t.quant_rht4_nvfp4.?, .{
            .grid = .{ .x = @intCast(blocks), .y = 1, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
        }, s, &a);
    }

    fn repackMx8(t: *Thor, s: Stream, w: qmmf.Weight, out_q: u64, out_sf: u64) !void {
        const rp_n = (@as(usize, w.n) + 127) & ~@as(usize, 127);
        if (w.mode == .rht4) {
            const runs: usize = rp_n * (w.k / 64) * 4;
            var a: launch_.Args = .{};
            a.add(w.codes);
            a.add(w.scales);
            a.add(w.row_scales);
            a.add(out_q);
            a.add(out_sf);
            a.add(@as(i32, @intCast(w.n)));
            a.add(@as(i32, @intCast(w.npad)));
            a.add(@as(i32, @intCast(w.k)));
            a.add(@as(i64, @intCast(runs)));
            const blocks = @min((runs + 255) / 256, t.sms * 16);
            return launch_.launch(t.repack_rht4.?, .{
                .grid = .{ .x = @intCast(blocks), .y = 1, .z = 1 },
                .block = .{ .x = 256, .y = 1, .z = 1 },
            }, s, &a);
        }
        const runs: usize = rp_n * w.k / 8;
        var a: launch_.Args = .{};
        a.add(w.codes);
        a.add(w.scales);
        a.add(out_q);
        a.add(out_sf);
        a.add(@as(i32, @intCast(w.n)));
        a.add(@as(i32, @intCast(w.npad)));
        a.add(@as(i32, @intCast(w.k)));
        a.add(@as(i64, @intCast(runs)));
        const blocks = @min((runs + 255) / 256, t.sms * 16);
        try launch_.launch(t.repack_mx.?, .{
            .grid = .{ .x = @intCast(blocks), .y = 1, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
        }, s, &a);
    }

    pub fn quantMx8At(t: *Thor, s: Stream, x: u64, ldx: usize, m: usize, k: usize, out_q: u64, out_sf: u64) !void {
        if (t.quant_mx == null) return error.NoAlgorithm;
        return t.quantMx8(s, x, ldx, m, k, out_q, out_sf);
    }

    fn quantMx8(t: *Thor, s: Stream, x: u64, ldx: usize, m: usize, k: usize, out_q: u64, out_sf: u64) !void {
        const rp_m = (m + 127) & ~@as(usize, 127);
        const total_threads: usize = rp_m * (k / 32) * 4;
        var a: launch_.Args = .{};
        a.add(x);
        a.add(out_q);
        a.add(out_sf);
        a.add(@as(i32, @intCast(m)));
        a.add(@as(i32, @intCast(k)));
        a.add(@as(i32, @intCast(ldx)));
        const blocks = @min((total_threads + 255) / 256, t.sms * 16);
        try launch_.launch(t.quant_mx.?, .{
            .grid = .{ .x = @intCast(blocks), .y = 1, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
        }, s, &a);
    }

    fn selectBestAlgo(
        t: *Thor,
        s: Stream,
        p_probe: *const Plan,
        p_min: *const Plan,
        kind: PlanKind,
        probe_m: u64,
        n: usize,
        k: usize,
        out: qmmf.Out,
        w_ptr: u64,
        x_ptr: u64,
        w_sf_ptr: u64,
        x_sf_ptr: u64,
        w_sf_bytes: usize,
        x_sf_bytes: usize,
        sf_fill_byte: u8,
        ab_total_bytes: usize,
    ) !lt_.Algo {
        const api = t.lt.api;
        var pref: lt_.Preference = null;
        try t.lt.check(api.cublasLtMatmulPreferenceCreate(&pref), "cublasLtMatmulPreferenceCreate");
        defer _ = api.cublasLtMatmulPreferenceDestroy(pref);
        const limit: u64 = workspace_bytes;
        try t.lt.check(api.cublasLtMatmulPreferenceSetAttribute(pref, lt_.pref_max_workspace_bytes, &limit, @sizeOf(u64)), "set workspace");

        var found: [autotune_max_candidates]lt_.Heuristic = undefined;
        var count: c_int = 0;
        const req: c_int = if (t.autotune_on) autotune_max_candidates else 1;
        try t.lt.check(api.cublasLtMatmulAlgoGetHeuristic(t.handle, p_probe.desc, p_probe.a, p_probe.b, p_probe.c, p_probe.c, pref, req, &found, &count), "cublasLtMatmulAlgoGetHeuristic");
        if (count < 1) return error.NoAlgorithm;
        const n_cand: usize = @intCast(count);

        var first_ok: ?usize = null;
        for (0..n_cand) |i| {
            if (found[i].state != 0 or found[i].workspace_size > workspace_bytes) continue;
            var chk_min: lt_.Heuristic = undefined;
            const st_min = api.cublasLtMatmulAlgoCheck(t.handle, p_min.desc, p_min.a, p_min.b, p_min.c, p_min.c, &found[i].algo, &chk_min);
            if (st_min == 0 and chk_min.state == 0 and chk_min.workspace_size <= workspace_bytes) {
                first_ok = i;
                break;
            }
        }
        const fallback_idx = first_ok orelse if (found[0].state == 0) @as(usize, 0) else return error.NoAlgorithm;
        // Never overwrite thor_lane.scratch, allocate, sync, or clear PrequantPool when capturing or when any producer slot is live.
        if (!t.autotune_on or n_cand <= 1 or ab_total_bytes > scratch_bytes or t.prequant.overlapsAny(0, scratch_bytes) or t.isCapturing(s)) {
            if (kind != .bf16 and t.autotune_on) {
                std.log.info("thor lane autotune ({s}, M={d}, N={d}, K={d}, {s}): algo #{d} kept (cand={d}, ab={d} MiB)", .{
                    @tagName(kind),
                    probe_m,
                    n,
                    k,
                    @tagName(out),
                    fallback_idx,
                    n_cand,
                    ab_total_bytes >> 20,
                });
            }
            return found[fallback_idx].algo;
        }

        const elem_bytes: usize = if (out == .f32) 4 else 2;
        const y_bytes: usize = @as(usize, @intCast(probe_m)) * n * elem_bytes;
        var probe_y = DeviceBuffer.alloc(t.d, y_bytes) catch return found[fallback_idx].algo;
        defer probe_y.free();

        t.act_cache.valid = false;
        t.prequant.clearAll();
        t.d.check(t.d.api.cuMemsetD8Async(t.scratch.ptr, 0, ab_total_bytes, s.handle), "cuMemsetD8Async(autotune ab)") catch return found[fallback_idx].algo;
        if (w_sf_bytes > 0) {
            t.d.check(t.d.api.cuMemsetD8Async(w_sf_ptr, sf_fill_byte, w_sf_bytes, s.handle), "cuMemsetD8Async(autotune w_sf)") catch return found[fallback_idx].algo;
        }
        if (x_sf_bytes > 0) {
            t.d.check(t.d.api.cuMemsetD8Async(x_sf_ptr, sf_fill_byte, x_sf_bytes, s.handle), "cuMemsetD8Async(autotune x_sf)") catch return found[fallback_idx].algo;
        }
        if (kind != .bf16) {
            t.lt.check(api.cublasLtMatmulDescSetAttribute(p_probe.desc, lt_.desc_a_scale_pointer, &w_sf_ptr, @sizeOf(u64)), "autotune set a scale") catch return found[fallback_idx].algo;
            t.lt.check(api.cublasLtMatmulDescSetAttribute(p_probe.desc, lt_.desc_b_scale_pointer, &x_sf_ptr, @sizeOf(u64)), "autotune set b scale") catch return found[fallback_idx].algo;
        }

        var ev_start = stream_.Event.init(t.d, true) catch return found[fallback_idx].algo;
        defer ev_start.deinit();
        var ev_end = stream_.Event.init(t.d, true) catch return found[fallback_idx].algo;
        defer ev_end.deinit();

        const alpha: f32 = 1.0;
        const beta: f32 = 0.0;
        var best_idx: usize = fallback_idx;
        var best_ms: f32 = std.math.inf(f32);
        var h0_ms: f32 = std.math.inf(f32);
        var tested: usize = 0;
        var rej_min: usize = 0;

        for (0..n_cand) |i| {
            if (found[i].state != 0 or found[i].workspace_size > workspace_bytes) continue;
            var chk_min: lt_.Heuristic = undefined;
            const st_min = api.cublasLtMatmulAlgoCheck(t.handle, p_min.desc, p_min.a, p_min.b, p_min.c, p_min.c, &found[i].algo, &chk_min);
            if (st_min != 0 or chk_min.state != 0 or chk_min.workspace_size > workspace_bytes) {
                rej_min += 1;
                continue;
            }

            // 1 warmup + 2 timed launches at `probe_m` (~0.1-2 ms total per candidate, cached once per unique shape+bucket).
            if (api.cublasLtMatmul(t.handle, p_probe.desc, &alpha, w_ptr, p_probe.a, x_ptr, p_probe.b, &beta, probe_y.ptr, p_probe.c, probe_y.ptr, p_probe.c, &found[i].algo, t.workspace.ptr, workspace_bytes, s.handle) != 0) continue;
            ev_start.record(s) catch continue;
            var run_ok = true;
            for (0..2) |_| {
                if (api.cublasLtMatmul(t.handle, p_probe.desc, &alpha, w_ptr, p_probe.a, x_ptr, p_probe.b, &beta, probe_y.ptr, p_probe.c, probe_y.ptr, p_probe.c, &found[i].algo, t.workspace.ptr, workspace_bytes, s.handle) != 0) {
                    run_ok = false;
                    break;
                }
            }
            if (!run_ok) continue;
            ev_end.record(s) catch continue;
            ev_end.synchronize() catch continue;
            const ms = (ev_start.elapsedMs(ev_end) catch continue) * 0.5;
            tested += 1;
            if (i == fallback_idx) h0_ms = ms;
            if (ms > 0.0 and ms < best_ms) {
                best_ms = ms;
                best_idx = i;
            }
        }
        if (best_idx != fallback_idx and std.math.isFinite(h0_ms) and std.math.isFinite(best_ms)) {
            std.log.info("thor lane autotune ({s}, M={d}, N={d}, K={d}, {s}): algo #{d} ({d:.3} ms) beat #{d} ({d:.3} ms, {d:.2}x; cand={d}, tested={d}, rej_min={d})", .{
                @tagName(kind),
                probe_m,
                n,
                k,
                @tagName(out),
                best_idx,
                best_ms,
                fallback_idx,
                h0_ms,
                h0_ms / best_ms,
                n_cand,
                tested,
                rej_min,
            });
        } else if (kind != .bf16 and std.math.isFinite(best_ms)) {
            std.log.info("thor lane autotune ({s}, M={d}, N={d}, K={d}, {s}): algo #{d} ({d:.3} ms) kept (cand={d}, tested={d}, rej_min={d})", .{
                @tagName(kind),
                probe_m,
                n,
                k,
                @tagName(out),
                best_idx,
                best_ms,
                n_cand,
                tested,
                rej_min,
            });
        }
        return found[best_idx].algo;
    }

    fn planNvfp4(t: *Thor, s: Stream, m: usize, n: usize, k: usize, out: qmmf.Out) !*const Plan {
        return t.planNvfp4Bucket(s, m, n, k, out, 0);
    }

    fn planNvfp4Bucket(t: *Thor, s: Stream, m: usize, n: usize, k: usize, out: qmmf.Out, bucket: u64) !*const Plan {
        var cur_bucket = bucket;
        while (true) {
            const key: Key = .{ .m = m, .n = n, .k = k, .ld = k, .out = @intFromEnum(out), .kind = .nvfp4, .bucket = cur_bucket };
            if (t.plans.getPtr(key)) |p| return p;
            const algo = try t.algoForNvfp4Bucket(s, n, k, out, cur_bucket);
            var p = try t.makeNvfp4(m, n, k, out, t.scratch.ptr, t.scratch.ptr);
            var checked: lt_.Heuristic = undefined;
            const st = t.lt.api.cublasLtMatmulAlgoCheck(t.handle, p.desc, p.a, p.b, p.c, p.c, &algo, &checked);
            if (st != 0 or checked.state != 0 or checked.workspace_size > workspace_bytes) {
                p.deinit(t.lt.api);
                if (cur_bucket != 0) {
                    cur_bucket = 0;
                    continue;
                }
                return error.NoAlgorithm;
            }
            p.algo = algo;
            p.ws = checked.workspace_size;
            t.plans.put(t.gpa, key, p) catch |e| {
                p.deinit(t.lt.api);
                return e;
            };
            return t.plans.getPtr(key).?;
        }
    }

    fn algoForNvfp4Bucket(t: *Thor, s: Stream, n: usize, k: usize, out: qmmf.Out, bucket: u64) !lt_.Algo {
        const key: Key = .{ .m = bucket, .n = n, .k = k, .ld = k, .out = @intFromEnum(out), .kind = .nvfp4 };
        if (t.algos.get(key)) |a| return a;
        const api = t.lt.api;
        const probe_m: u64 = if (bucket != 0) bucket else if (t.autotune_on) autotune_rows else canonical_rows;
        const min_check_m: u64 = bucketMinCheckM(bucket, t.min_rows, t.c64_tcgen05_on);
        const lay = Nvfp4Layout.of(@intCast(probe_m), n, k);
        const w_ptr = t.scratch.ptr + lay.w_q;
        const w_sf = t.scratch.ptr + lay.w_sf;
        const x_ptr = t.scratch.ptr + lay.x_q;
        const x_sf = t.scratch.ptr + lay.x_sf;
        var p = try t.makeNvfp4(probe_m, n, k, out, w_sf, x_sf);
        defer p.deinit(api);
        var p_min = try t.makeNvfp4(min_check_m, n, k, out, w_sf, x_sf);
        defer p_min.deinit(api);
        const algo = try t.selectBestAlgo(s, &p, &p_min, .nvfp4, probe_m, n, k, out, w_ptr, x_ptr, w_sf, x_sf, lay.x_q - lay.w_sf, lay.total - lay.x_sf, 0x38, lay.total);
        try t.algos.put(t.gpa, key, algo);
        return algo;
    }

    fn makeNvfp4(t: *Thor, m: u64, n: u64, k: u64, out: qmmf.Out, w_sf: u64, x_sf: u64) !Plan {
        const create_raw = t.layout_create_raw orelse return error.NoAlgorithm;
        const api = t.lt.api;
        var p: Plan = .{ .desc = null, .a = null, .b = null, .c = null };
        try t.lt.check(api.cublasLtMatmulDescCreate(&p.desc, lt_.compute_32f, .f32), "cublasLtMatmulDescCreate");
        errdefer _ = api.cublasLtMatmulDescDestroy(p.desc);
        const ta: c_int = @backingInt(lt_.Op.t);
        const tb: c_int = @backingInt(lt_.Op.n);
        const sm: c_int = scale_vec16_ue4m3;
        try t.lt.check(api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_transa, &ta, @sizeOf(c_int)), "set transa");
        try t.lt.check(api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_transb, &tb, @sizeOf(c_int)), "set transb");
        try t.lt.check(api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_a_scale_mode, &sm, @sizeOf(c_int)), "set a scale mode");
        try t.lt.check(api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_b_scale_mode, &sm, @sizeOf(c_int)), "set b scale mode");
        try t.lt.check(api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_a_scale_pointer, &w_sf, @sizeOf(u64)), "set a scale ptr");
        try t.lt.check(api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_b_scale_pointer, &x_sf, @sizeOf(u64)), "set b scale ptr");
        try t.lt.check(create_raw(&p.a, cuda_r_4f_e2m1, k, n, @intCast(k)), "layout W(e2m1)");
        errdefer _ = api.cublasLtMatrixLayoutDestroy(p.a);
        try t.lt.check(create_raw(&p.b, cuda_r_4f_e2m1, k, m, @intCast(k)), "layout X(e2m1)");
        errdefer _ = api.cublasLtMatrixLayoutDestroy(p.b);
        try t.lt.check(api.cublasLtMatrixLayoutCreate(&p.c, if (out == .f32) .f32 else .bf16, n, m, @intCast(n)), "layout D");
        return p;
    }

    fn planMx8Bucket(t: *Thor, s: Stream, m: usize, n: usize, k: usize, out: qmmf.Out, bucket: u64) !*const Plan {
        var cur_bucket = bucket;
        while (true) {
            const key: Key = .{ .m = m, .n = n, .k = k, .ld = k, .out = @intFromEnum(out), .kind = .mx8, .bucket = cur_bucket };
            if (t.plans.getPtr(key)) |p| return p;
            const algo = try t.algoForMx8Bucket(s, n, k, out, cur_bucket);
            var p = try t.makeMx8(m, n, k, out, t.scratch.ptr, t.scratch.ptr);
            var checked: lt_.Heuristic = undefined;
            const st = t.lt.api.cublasLtMatmulAlgoCheck(t.handle, p.desc, p.a, p.b, p.c, p.c, &algo, &checked);
            if (st != 0 or checked.state != 0 or checked.workspace_size > workspace_bytes) {
                p.deinit(t.lt.api);
                if (cur_bucket != 0) {
                    cur_bucket = 0;
                    continue;
                }
                return error.NoAlgorithm;
            }
            p.algo = algo;
            p.ws = checked.workspace_size;
            t.plans.put(t.gpa, key, p) catch |e| {
                p.deinit(t.lt.api);
                return e;
            };
            return t.plans.getPtr(key).?;
        }
    }

    fn algoForMx8Bucket(t: *Thor, s: Stream, n: usize, k: usize, out: qmmf.Out, bucket: u64) !lt_.Algo {
        const key: Key = .{ .m = bucket, .n = n, .k = k, .ld = k, .out = @intFromEnum(out), .kind = .mx8 };
        if (t.algos.get(key)) |a| return a;
        const api = t.lt.api;
        const probe_m: u64 = if (bucket != 0) bucket else if (t.autotune_on) autotune_rows else canonical_rows;
        const min_check_m: u64 = bucketMinCheckM(bucket, t.mx8_min_rows, t.c64_tcgen05_on);
        const lay = Mx8Layout.of(@intCast(probe_m), n, k);
        const w_ptr = t.scratch.ptr + lay.w_q;
        const w_sf = t.scratch.ptr + lay.w_sf;
        const x_ptr = t.scratch.ptr + lay.x_q;
        const x_sf = t.scratch.ptr + lay.x_sf;
        var p = try t.makeMx8(probe_m, n, k, out, w_sf, x_sf);
        defer p.deinit(api);
        var p_min = try t.makeMx8(min_check_m, n, k, out, w_sf, x_sf);
        defer p_min.deinit(api);
        const algo = try t.selectBestAlgo(s, &p, &p_min, .mx8, probe_m, n, k, out, w_ptr, x_ptr, w_sf, x_sf, lay.x_q - lay.w_sf, lay.total - lay.x_sf, 0x7F, lay.total);
        try t.algos.put(t.gpa, key, algo);
        return algo;
    }

    fn makeMx8(t: *Thor, m: u64, n: u64, k: u64, out: qmmf.Out, w_sf: u64, x_sf: u64) !Plan {
        const api = t.lt.api;
        var p: Plan = .{ .desc = null, .a = null, .b = null, .c = null };
        try t.lt.check(api.cublasLtMatmulDescCreate(&p.desc, lt_.compute_32f, .f32), "cublasLtMatmulDescCreate");
        errdefer _ = api.cublasLtMatmulDescDestroy(p.desc);
        const ta: c_int = @backingInt(lt_.Op.t);
        const tb: c_int = @backingInt(lt_.Op.n);
        const sm: c_int = lt_.scale_vec32_ue8m0;
        try t.lt.check(api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_transa, &ta, @sizeOf(c_int)), "set transa");
        try t.lt.check(api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_transb, &tb, @sizeOf(c_int)), "set transb");
        try t.lt.check(api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_a_scale_mode, &sm, @sizeOf(c_int)), "set a scale mode");
        try t.lt.check(api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_b_scale_mode, &sm, @sizeOf(c_int)), "set b scale mode");
        try t.lt.check(api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_a_scale_pointer, &w_sf, @sizeOf(u64)), "set a scale ptr");
        try t.lt.check(api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_b_scale_pointer, &x_sf, @sizeOf(u64)), "set b scale ptr");
        try t.lt.check(api.cublasLtMatrixLayoutCreate(&p.a, .e4m3, k, n, @intCast(k)), "layout W(e4m3)");
        errdefer _ = api.cublasLtMatrixLayoutDestroy(p.a);
        try t.lt.check(api.cublasLtMatrixLayoutCreate(&p.b, .e4m3, k, m, @intCast(k)), "layout X(e4m3)");
        errdefer _ = api.cublasLtMatrixLayoutDestroy(p.b);
        try t.lt.check(api.cublasLtMatrixLayoutCreate(&p.c, if (out == .f32) .f32 else .bf16, n, m, @intCast(n)), "layout D");
        return p;
    }

    /// w's packed bytes to row-major bf16 [n, k] in the scratch buffer, on `s`.
    pub fn unpack(t: *Thor, s: Stream, w: qmmf.Weight) !void {
        if (w.mode == .rht4) {
            const runs: usize = @as(usize, w.npad) * (w.k / 64) * 4;
            var a: launch_.Args = .{};
            a.add(w.codes);
            a.add(w.scales);
            a.add(w.row_scales);
            a.add(t.scratch.ptr);
            a.add(@as(i32, @intCast(w.n)));
            a.add(@as(i32, @intCast(w.k)));
            a.add(@as(i64, @intCast(runs)));
            const blocks = @min((runs + 255) / 256, t.sms * 16);
            return launch_.launch(t.unpack_rht4.?, .{
                .grid = .{ .x = @intCast(blocks), .y = 1, .z = 1 },
                .block = .{ .x = 256, .y = 1, .z = 1 },
            }, s, &a);
        }
        const per: usize = if (w.mode == .mxfp8) 8 else 4;
        const runs: usize = @as(usize, w.npad) * w.k / per;
        var a: launch_.Args = .{};
        a.add(w.codes);
        if (w.mode == .mxfp8) a.add(w.scales);
        a.add(t.scratch.ptr);
        a.add(@as(i32, @intCast(w.n)));
        a.add(@as(i32, @intCast(w.k)));
        a.add(@as(i64, @intCast(runs)));
        const blocks = @min((runs + 255) / 256, t.sms * 16);
        try launch_.launch(if (w.mode == .mxfp8) t.unpack_mx else t.unpack_bf, .{
            .grid = .{ .x = @intCast(blocks), .y = 1, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
        }, s, &a);
    }

    fn planBucket(t: *Thor, s: Stream, m: usize, n: usize, k: usize, ldx: usize, out: qmmf.Out, bucket: u64) !*const Plan {
        var cur_bucket = bucket;
        while (true) {
            const key: Key = .{ .m = m, .n = n, .k = k, .ld = ldx, .out = @intFromEnum(out), .bucket = cur_bucket };
            if (t.plans.getPtr(key)) |p| return p;
            const algo = try t.algoForBucket(s, n, k, ldx, out, cur_bucket);
            var p = try t.make(m, n, k, ldx, out);
            var checked: lt_.Heuristic = undefined;
            const st = t.lt.api.cublasLtMatmulAlgoCheck(t.handle, p.desc, p.a, p.b, p.c, p.c, &algo, &checked);
            if (st != 0 or checked.state != 0 or checked.workspace_size > workspace_bytes) {
                p.deinit(t.lt.api);
                if (cur_bucket != 0) {
                    cur_bucket = 0;
                    continue;
                }
                std.log.err("thor lane: the ({d}, {d}, {d}) algorithm does not run {d} rows ({d}/{d})", .{ n, k, ldx, m, st, checked.state });
                return error.NoAlgorithm;
            }
            p.algo = algo;
            p.ws = checked.workspace_size;
            t.plans.put(t.gpa, key, p) catch |e| {
                p.deinit(t.lt.api);
                return e;
            };
            return t.plans.getPtr(key).?;
        }
    }

    /// Top-32 autotuned (TF_THOR_LANE_AUTOTUNE=1, M=16384 or strip bucket) or first heuristic (M=8192) for (n, k, ldx, out), cached once.
    fn algoForBucket(t: *Thor, s: Stream, n: usize, k: usize, ldx: usize, out: qmmf.Out, bucket: u64) !lt_.Algo {
        const key: Key = .{ .m = bucket, .n = n, .k = k, .ld = ldx, .out = @intFromEnum(out) };
        if (t.algos.get(key)) |a| return a;
        const api = t.lt.api;
        const probe_m: u64 = if (bucket != 0) bucket else if (t.autotune_on) autotune_rows else canonical_rows;
        const min_check_m: u64 = bucketMinCheckM(bucket, t.min_rows, t.c64_tcgen05_on);
        var p = try t.make(probe_m, n, k, ldx, out);
        defer p.deinit(api);
        var p_min = try t.make(min_check_m, n, k, ldx, out);
        defer p_min.deinit(api);
        const w_bytes = up256(n * k * 2);
        const x_bytes = up256(@as(usize, @intCast(probe_m)) * ldx * 2);
        const algo = try t.selectBestAlgo(s, &p, &p_min, .bf16, probe_m, n, k, out, t.scratch.ptr, t.scratch.ptr + w_bytes, 0, 0, 0, 0, 0, w_bytes + x_bytes);
        try t.algos.put(t.gpa, key, algo);
        return algo;
    }

    /// Column-major view of the row-major product: D^T [n, m] = W [n, k] (stored k x n, transposed) . X^T [k, m].
    fn make(t: *Thor, m: u64, n: u64, k: u64, ldx: u64, out: qmmf.Out) !Plan {
        const api = t.lt.api;
        var p: Plan = .{ .desc = null, .a = null, .b = null, .c = null };
        try t.lt.check(api.cublasLtMatmulDescCreate(&p.desc, lt_.compute_32f, .f32), "cublasLtMatmulDescCreate");
        errdefer _ = api.cublasLtMatmulDescDestroy(p.desc);
        const ta: c_int = @backingInt(lt_.Op.t);
        const tb: c_int = @backingInt(lt_.Op.n);
        try t.lt.check(api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_transa, &ta, @sizeOf(c_int)), "set transa");
        try t.lt.check(api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_transb, &tb, @sizeOf(c_int)), "set transb");
        try t.lt.check(api.cublasLtMatrixLayoutCreate(&p.a, .bf16, k, n, @intCast(k)), "layout W");
        errdefer _ = api.cublasLtMatrixLayoutDestroy(p.a);
        try t.lt.check(api.cublasLtMatrixLayoutCreate(&p.b, .bf16, k, m, @intCast(ldx)), "layout X");
        errdefer _ = api.cublasLtMatrixLayoutDestroy(p.b);
        try t.lt.check(api.cublasLtMatrixLayoutCreate(&p.c, if (out == .f32) .f32 else .bf16, n, m, @intCast(n)), "layout D");
        return p;
    }

    // ---- V19 Strike #2 (GDN 2D G=4) & Strike #4 (DSA W_qkv Split) Load-Time Weight Cache & Direct GEMM API ----

    fn gatherSubWeight(
        t: *Thor,
        s: Stream,
        src_q: u64,
        src_sf: u64,
        kind: ActKind,
        w_inv_gs: f32,
        map_kind: i32,
        group_idx: i32,
        dst_n: usize,
        k: usize,
    ) !CachedSubWeight {
        const is_mx8 = (kind == .mx8);
        const sf_off: usize = if (is_mx8) Mx8Layout.weightBytes(dst_n, k).sf_off else Nvfp4Layout.weightBytes(dst_n, k).sf_off;
        const total: usize = if (is_mx8) Mx8Layout.weightBytes(dst_n, k).total else Nvfp4Layout.weightBytes(dst_n, k).total;
        if (t.max_cache_bytes == 0 or total > t.max_cache_bytes -| t.cache_bytes) return error.OutOfMemory;
        const gf = (if (is_mx8) t.gather_mx8 else t.gather_nvfp4) orelse return error.NoAlgorithm;
        var buf = try DeviceBuffer.alloc(t.d, total);
        errdefer buf.free();
        const rp_dst: u32 = @intCast((dst_n + 127) & ~@as(usize, 127));
        var a: launch_.Args = .{};
        a.add(src_q);
        a.add(src_sf);
        a.add(buf.ptr);
        a.add(buf.ptr + sf_off);
        a.add(map_kind);
        a.add(group_idx);
        a.add(@as(i32, @intCast(dst_n)));
        a.add(@as(i32, @intCast(k)));
        try launch_.launch(gf, .{ .grid = .{ .x = rp_dst, .y = 1, .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } }, s, &a);
        t.cache_bytes += total;
        return .{ .buf = buf, .sf_off = sf_off, .n = dst_n, .k = k, .w_inv_gs = w_inv_gs, .kind = kind };
    }

    fn prewarmSubWeightPlans(t: *Thor, s: Stream, kind: ActKind, n: usize, k: usize, strip_bucket: u64) bool {
        if (kind == .mx8) {
            _ = t.planMx8Bucket(s, default_min_rows, n, k, .bf16, 0) catch return false;
            if (strip_bucket != 0 and t.strip_autotune_on) {
                _ = t.planMx8Bucket(s, @intCast(strip_bucket), n, k, .bf16, strip_bucket) catch {};
            }
            return true;
        }
        _ = t.planNvfp4Bucket(s, default_min_rows, n, k, .bf16, 0) catch return false;
        if (strip_bucket != 0 and t.strip_autotune_on) {
            _ = t.planNvfp4Bucket(s, @intCast(strip_bucket), n, k, .bf16, strip_bucket) catch {};
        }
        return true;
    }

    /// True iff `w` (`W_in_proj` 12352x2048) has cached V19 2D G=4 head-group weights (`W_qkvz[4]` + `W_ab`).
    pub fn hasGdn2dSplit(t: *const Thor, w: qmmf.Weight) bool {
        return t.cached_gdn_2d.contains(w.codes);
    }

    pub fn getGdn2dSplit(t: *const Thor, w: qmmf.Weight) ?*const CachedGdn2dSplit {
        return t.cached_gdn_2d.getPtr(w.codes);
    }

    /// Permute cached `W_in_proj` (12352x2048 NVFP4 or MXFP8) ONCE into 4x3072 `W_qkvz[g]` + `W_ab` (`N=128` or `256`),
    /// pre-warming cuBLASLt plans for both `bucket=1280` and `bucket=0`. 100% bit-exact with original `W_in_proj`.
    pub fn prepareGdn2dSplit(t: *Thor, s: Stream, w: qmmf.Weight) !?*const CachedGdn2dSplit {
        if (w.n != 12352 or w.k != 2048) return null;
        if (t.cached_gdn_2d.getPtr(w.codes)) |existing| return existing;
        var src_q: u64 = 0;
        var src_sf: u64 = 0;
        var w_inv_gs: f32 = 1.0;
        var kind: ActKind = .bf16;
        if (t.cached_nvfp4.get(w.codes)) |c| {
            if (c.n_eff != w.n) return null;
            src_q = c.buf.ptr;
            src_sf = c.buf.ptr + c.sf_off;
            w_inv_gs = c.w_inv_gs;
            kind = if (w.mode == .fp4) .nvfp4_plain else .nvfp4_rht4;
        } else if (t.cached_mx8.get(w.codes)) |c| {
            if (c.n_eff != w.n) return null;
            src_q = c.buf.ptr;
            src_sf = c.buf.ptr + c.sf_off;
            w_inv_gs = 1.0;
            kind = .mx8;
        } else return null;

        const groups: u8 = t.v19_gdn_2d_groups;
        const group_n: usize = if (groups == 2) 6144 else 3072;
        const map_kind: i32 = if (groups == 2) 4 else 0;
        if (!t.prewarmSubWeightPlans(s, kind, group_n, w.k, t.v19_gdn_strip_bucket)) return null;
        // Probe minimum cuBLASLt-supported padded N for W_ab (64 real rows): prefer N=128 (8 MiB @ 32K), fallback N=256.
        const ab_n: usize = if (t.prewarmSubWeightPlans(s, kind, 128, w.k, 0))
            128
        else if (t.prewarmSubWeightPlans(s, kind, 256, w.k, 0))
            256
        else
            return null;

        var qkvz: [4]CachedSubWeight = undefined;
        var built: usize = 0;
        errdefer for (0..built) |i| qkvz[i].buf.free();
        for (0..groups) |g| {
            qkvz[g] = try t.gatherSubWeight(s, src_q, src_sf, kind, w_inv_gs, map_kind, @intCast(g), group_n, w.k);
            built += 1;
        }
        var ab = try t.gatherSubWeight(s, src_q, src_sf, kind, w_inv_gs, 1, 0, ab_n, w.k);
        errdefer ab.buf.free();

        try t.cached_gdn_2d.put(t.gpa, w.codes, .{
            .qkvz = qkvz,
            .groups = groups,
            .group_n = group_n,
            .ab = ab,
            .w_scale = w.scale,
            .kind = kind,
        });
        return t.cached_gdn_2d.getPtr(w.codes);
    }

    /// True iff `w` (`W_qkv` 9856x2048) has cached V19 split weights (`W_gate` 4096 + `W_qkv_idx` 5760).
    pub fn hasQkvSplit(t: *const Thor, w: qmmf.Weight) bool {
        return t.cached_qkv_split.contains(w.codes);
    }

    pub fn getQkvSplit(t: *const Thor, w: qmmf.Weight) ?*const CachedQkvSplit {
        return t.cached_qkv_split.getPtr(w.codes);
    }

    /// V19 Strike #4 Helper (for `v19-wDSA` & Combiner): split cached `W_qkv` (9856x2048 NVFP4 or MXFP8) ONCE into
    /// `W_gate` (`[4096, 2048]`, 4.50 MiB NVFP4) + `W_qkv_idx` (`[5760, 2048]`, 6.33 MiB NVFP4 for L2-hot S=1280 strips).
    /// 100% bit-exact with original `W_qkv`; pre-warms cuBLASLt plans for both full `W_gate` and S=1280 `W_qkv_idx`.
    pub fn prepareQkvSplit(t: *Thor, s: Stream, w: qmmf.Weight) !?*const CachedQkvSplit {
        if (w.n != 9856 or w.k != 2048) return null;
        if (t.cached_qkv_split.getPtr(w.codes)) |existing| return existing;
        var src_q: u64 = 0;
        var src_sf: u64 = 0;
        var w_inv_gs: f32 = 1.0;
        var kind: ActKind = .bf16;
        if (t.cached_nvfp4.get(w.codes)) |c| {
            if (c.n_eff != w.n) return null;
            src_q = c.buf.ptr;
            src_sf = c.buf.ptr + c.sf_off;
            w_inv_gs = c.w_inv_gs;
            kind = if (w.mode == .fp4) .nvfp4_plain else .nvfp4_rht4;
        } else if (t.cached_mx8.get(w.codes)) |c| {
            if (c.n_eff != w.n) return null;
            src_q = c.buf.ptr;
            src_sf = c.buf.ptr + c.sf_off;
            w_inv_gs = 1.0;
            kind = .mx8;
        } else return null;

        if (!t.prewarmSubWeightPlans(s, kind, 4096, w.k, 0)) return null;
        if (!t.prewarmSubWeightPlans(s, kind, 5760, w.k, v19_strip_bucket)) return null;

        var gate = try t.gatherSubWeight(s, src_q, src_sf, kind, w_inv_gs, 2, 0, 4096, w.k);
        errdefer gate.buf.free();
        var qkv_idx = try t.gatherSubWeight(s, src_q, src_sf, kind, w_inv_gs, 3, 0, 5760, w.k);
        errdefer qkv_idx.buf.free();

        try t.cached_qkv_split.put(t.gpa, w.codes, .{ .gate = gate, .qkv_idx = qkv_idx, .w_scale = w.scale, .kind = kind });
        return t.cached_qkv_split.getPtr(w.codes);
    }

    /// Acquire or quantize full-sequence `[m, k]` input activation ONCE for multi-strip / multi-group split execution.
    /// Consumes upstream `PrequantPool` (e.g. `hc.upmix_256` RHT4/MXFP8) when present, or quantizes into a scratch bank
    /// strictly disjoint from `[avoid_ptr, avoid_ptr + avoid_bytes)` (e.g. Bank-0/Bank-1 MXFP8 output buffer).
    pub fn acquireSplitInput(
        t: *Thor,
        s: Stream,
        x: u64,
        ldx: usize,
        m: usize,
        k: usize,
        kind: ActKind,
        avoid_ptr: u64,
        avoid_bytes: usize,
    ) !?QuantInput {
        if (kind == .bf16 or m == 0) return null;
        const sh = streamHandle(s);
        if (t.consumePrequant(sh, x, ldx, m, k, kind)) |hit| {
            t.act_cache.valid = false;
            return .{ .x_q = hit.x_q, .x_sf = hit.x_sf, .m = m, .k = k, .kind = kind };
        }
        const total: usize = switch (kind) {
            .mx8 => Mx8Layout.actOnly(m, k).total,
            .nvfp4_rht4, .nvfp4_plain => Nvfp4Layout.actOnly(m, k).total,
            .bf16 => return null,
        };
        if (total > scratch_bytes) return null;
        const base = t.scratch.ptr;
        const avoid_in_scratch = avoid_bytes > 0 and avoid_ptr >= base and avoid_ptr < base + scratch_bytes;
        const avoid_lo: usize = if (avoid_in_scratch) @intCast(avoid_ptr - base) else 0;
        const avoid_hi: usize = if (avoid_in_scratch) @min(scratch_bytes, avoid_lo + avoid_bytes) else 0;
        const overlapsAvoid = struct {
            fn check(lo: usize, hi: usize, alo: usize, ahi: usize) bool {
                return ahi > alo and lo < ahi and alo < hi;
            }
        }.check;
        const hi_off = (scratch_bytes - total) & ~@as(usize, 255);
        const off: usize = if (!overlapsAvoid(0, total, avoid_lo, avoid_hi) and !t.prequant.overlapsAny(0, total))
            0
        else if (hi_off + total <= scratch_bytes and !overlapsAvoid(hi_off, hi_off + total, avoid_lo, avoid_hi) and !t.prequant.overlapsAny(hi_off, hi_off + total))
            hi_off
        else if (!overlapsAvoid(0, total, avoid_lo, avoid_hi)) blk: {
            t.prequant.clearOverlapping(0, total);
            break :blk @as(usize, 0);
        } else if (hi_off + total <= scratch_bytes and !overlapsAvoid(hi_off, hi_off + total, avoid_lo, avoid_hi)) blk: {
            t.prequant.clearOverlapping(hi_off, hi_off + total);
            break :blk hi_off;
        } else return null;

        const x_q: u64 = switch (kind) {
            .mx8 => base + off + Mx8Layout.actOnly(m, k).x_q,
            .nvfp4_rht4, .nvfp4_plain => base + off + Nvfp4Layout.actOnly(m, k).x_q,
            .bf16 => unreachable,
        };
        const x_sf: u64 = switch (kind) {
            .mx8 => base + off + Mx8Layout.actOnly(m, k).x_sf,
            .nvfp4_rht4, .nvfp4_plain => base + off + Nvfp4Layout.actOnly(m, k).x_sf,
            .bf16 => unreachable,
        };
        switch (kind) {
            .mx8 => try t.quantMx8(s, x, ldx, m, k, x_q, x_sf),
            .nvfp4_plain => try t.quantFp4Nvfp4(s, x, ldx, m, k, x_q, x_sf, nvfp4_act_gs),
            .nvfp4_rht4 => try t.quantRht4Nvfp4(s, x, ldx, m, k, x_q, x_sf, nvfp4_act_gs),
            .bf16 => unreachable,
        }
        t.act_cache.valid = false;
        return .{ .x_q = x_q, .x_sf = x_sf, .m = m, .k = k, .kind = kind };
    }

    /// Pin a cached split sub-weight (e.g. `W_qkvz[g]` 3.38 MiB or `W_qkv_idx` 6.33 MiB) in Thor's persisting L2 window.
    pub fn pinSubWeightL2(t: *const Thor, s: Stream, sub: CachedSubWeight, hit_ratio: f32) bool {
        if (!t.l2_pin_on or t.l2_max_window_bytes == 0) return false;
        const sp = sub.span();
        if (sp.bytes == 0 or sp.bytes > t.l2_max_window_bytes) return false;
        return t.setL2Window(s, sp.ptr, sp.bytes, hit_ratio);
    }

    /// Direct cuBLASLt NVFP4/MXFP8 matmul on a cached split sub-weight and pre-quantized `(x_q, x_sf)` on any stream `s`.
    pub fn runCachedSubWeight(
        t: *Thor,
        s: Stream,
        sub: CachedSubWeight,
        w_scale: f32,
        x_q: u64,
        x_sf: u64,
        m: usize,
        y: u64,
        out: qmmf.Out,
        bucket: u64,
    ) !void {
        const w_q = sub.buf.ptr;
        const w_sf = sub.buf.ptr + sub.sf_off;
        const zero: f32 = 0.0;
        if (sub.kind == .mx8) {
            const p = try t.planMx8Bucket(s, m, sub.n, sub.k, out, bucket);
            try t.lt.check(t.lt.api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_a_scale_pointer, &w_sf, @sizeOf(u64)), "set a scale ptr(sub mx8)");
            try t.lt.check(t.lt.api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_b_scale_pointer, &x_sf, @sizeOf(u64)), "set b scale ptr(sub mx8)");
            try t.lt.check(t.lt.api.cublasLtMatmul(t.handle, p.desc, &w_scale, w_q, p.a, x_q, p.b, &zero, y, p.c, y, p.c, &p.algo, t.workspace.ptr, workspace_bytes, s.handle), "cublasLtMatmul(sub mx8)");
            return;
        }
        const p = try t.planNvfp4Bucket(s, m, sub.n, sub.k, out, bucket);
        try t.lt.check(t.lt.api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_a_scale_pointer, &w_sf, @sizeOf(u64)), "set a scale ptr(sub nvfp4)");
        try t.lt.check(t.lt.api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_b_scale_pointer, &x_sf, @sizeOf(u64)), "set b scale ptr(sub nvfp4)");
        const alpha: f32 = w_scale * sub.w_inv_gs * nvfp4_act_inv_gs;
        try t.lt.check(t.lt.api.cublasLtMatmul(t.handle, p.desc, &alpha, w_q, p.a, x_q, p.b, &zero, y, p.c, y, p.c, &p.algo, t.workspace.ptr, workspace_bytes, s.handle), "cublasLtMatmul(sub nvfp4)");
    }

    /// Run full-sequence `W_ab` (`[m, ab.n]` BF16, cols `0..31 = b`, `32..63 = a`) once per GDN layer.
    pub fn runGdn2dAb(t: *Thor, s: Stream, split: *const CachedGdn2dSplit, inp: QuantInput, y_ab: u64) !void {
        return t.runCachedSubWeight(s, split.ab, split.w_scale, inp.x_q, inp.x_sf, inp.m, y_ab, .bf16, 0);
    }

    /// Run one `(g, [r0 .. r0 + cur))` strip of `W_qkvz[g]` (`[cur, split.group_n]` BF16) into L2-resident `y_tile`.
    pub fn runGdn2dGroupStrip(t: *Thor, s: Stream, split: *const CachedGdn2dSplit, g: usize, inp: QuantInput, r0: usize, cur: usize, y_tile: u64) !void {
        const sl = inp.sliceRows(r0);
        const bucket: u64 = if (t.strip_autotune_on) t.v19_gdn_strip_bucket else 0;
        return t.runCachedSubWeight(s, split.qkvz[g], split.w_scale, sl.x_q, sl.x_sf, cur, y_tile, .bf16, bucket);
    }

    /// V19 Strike #4 helper: run full-sequence `W_gate` (`[m, 4096]` contiguous BF16) once per DSA layer.
    pub fn runQkvGate(t: *Thor, s: Stream, split: *const CachedQkvSplit, inp: QuantInput, y_gate: u64) !void {
        return t.runCachedSubWeight(s, split.gate, split.w_scale, inp.x_q, inp.x_sf, inp.m, y_gate, .bf16, 0);
    }

    /// V19 Strike #4 helper: run one `[r0 .. r0 + cur)` strip of `W_qkv_idx` (`[cur, 5760]` BF16) into L2-hot `y_pa_strip`.
    pub fn runQkvIdxStrip(t: *Thor, s: Stream, split: *const CachedQkvSplit, inp: QuantInput, r0: usize, cur: usize, y_pa_strip: u64) !void {
        const sl = inp.sliceRows(r0);
        const bucket: u64 = if (t.strip_autotune_on) v19_strip_bucket else 0;
        return t.runCachedSubWeight(s, split.qkv_idx, split.w_scale, sl.x_q, sl.x_sf, cur, y_pa_strip, .bf16, bucket);
    }
};

/// Cross-module take of an opt-in deferred GDN `in_proj` (`TF_THOR_V19_GDN_2D_HOOK=1`) for E2E testing inside `cuda_thor_gdn.launchMx8`.
pub fn takePendingGdn2dGlobal(s: Stream, y_proj: u64, m: usize) ?PendingGdn2dHandle {
    const t = active_thor.load(.acquire) orelse return null;
    if (!t.pending_gdn_2d.valid) return null;
    if (t.pending_gdn_2d.stream != streamHandle(s) or t.pending_gdn_2d.y_proj != y_proj or t.pending_gdn_2d.m != m) return null;
    const p = t.pending_gdn_2d;
    t.pending_gdn_2d.valid = false;
    return .{ .thor = t, .x = p.x, .ldx = p.ldx, .w = p.w };
}

/// Cross-module zero-copy scratch acquisition for fused MXFP8 `out_proj`/`o_proj` epilogues (DSA F1 & GDN F2).
pub fn tryAcquireOutProjMxfp8(s: Stream, m: usize, k: usize) ?ScratchSlice {
    if (k != 4096) return null;
    const t = active_thor.load(.acquire) orelse return null;
    if (!t.f1_epiq_on or t.out_proj_prepared == 0 or !t.out_proj_all_mx8) return null;
    return t.tryAcquireScratch(s, m, k, .mx8);
}

/// V16.5 Track 1: cross-module query for `TF_THOR_V165_DECODE_PREQUANT=1`.
pub fn v165DecodePrequantOn() bool {
    const t = active_thor.load(.acquire) orelse return false;
    return t.v165_decode_prequant_on;
}

/// V16.5 Track 1: cross-module zero-copy scratch acquisition for fused `tf_thor_gdn_norm_v32_v16_mx8` -> `out_proj` (`2048x4096` MXFP8).
/// Uses `out_proj_main_all_mx8` (sealed before `attachMtp()`) so MTP's RHT4 `o_proj` never poisons main-model GDN prequant.
pub fn tryAcquireGdnOutProjMxfp8(s: Stream, m: usize) ?ScratchSlice {
    const t = active_thor.load(.acquire) orelse return null;
    if (!t.v165_decode_prequant_on or t.out_proj_main_prepared == 0 or !t.out_proj_main_all_mx8) return null;
    return t.tryAcquireScratch(s, m, 4096, .mx8);
}

/// Cross-module per-weight zero-copy scratch acquisition for MXFP8 `out_proj` (F2 GDN).
pub fn tryAcquireWeightMxfp8(s: Stream, m: usize, w: qmmf.Weight) ?ScratchSlice {
    const t = active_thor.load(.acquire) orelse return null;
    if ((t.weightActKind(m, w) orelse return null) != .mx8) return null;
    return t.tryAcquireScratch(s, m, w.k, .mx8);
}

/// Cross-module check whether prepared weight `w` will consume MXFP8 activation at `m` rows.
pub fn canConsumeMxfp8Global(m: usize, w: qmmf.Weight) bool {
    const t = active_thor.load(.acquire) orelse return false;
    return (t.weightActKind(m, w) orelse return false) == .mx8;
}

/// Cross-module per-weight zero-copy scratch acquisition matching exact quantized basis (F3 HC `upmix_256` -> `proj`).
pub fn tryAcquireWeightQuantGlobal(s: Stream, m: usize, w: qmmf.Weight) ?WeightQuantSlice {
    const t = active_thor.load(.acquire) orelse return null;
    return t.tryAcquireForWeight(s, m, w);
}

/// Cross-module sibling-pair scratch acquisition (F3 HC `upmix_256_dual` -> `shared_gate` + `shared_up`).
pub fn tryAcquireWeightPairQuantGlobal(s: Stream, m: usize, w0: qmmf.Weight, w1: qmmf.Weight) ?WeightQuantSlice {
    const t = active_thor.load(.acquire) orelse return null;
    return t.tryAcquireForWeightPair(s, m, w0, w1);
}

/// Cross-module MXFP8 activation quantizer into caller-supplied `(out_q, out_sf)` (used by V13-F2 `launchCutsMx8` tail tiles).
pub fn quantMx8AtGlobal(s: Stream, x: u64, ldx: usize, m: usize, k: usize, out_q: u64, out_sf: u64) !void {
    const t = active_thor.load(.acquire) orelse return error.NoAlgorithm;
    return t.quantMx8At(s, x, ldx, m, k, out_q, out_sf);
}

/// Cross-module zero-copy scratch acquisition for any fused epilogue (e.g. F3 HC `upmix_256` -> RHT4/MXFP8).
pub fn tryAcquireScratchGlobal(s: Stream, m: usize, k: usize, kind: ActKind) ?ScratchSlice {
    const t = active_thor.load(.acquire) orelse return null;
    return t.tryAcquireScratch(s, m, k, kind);
}

/// Cross-module publish into active `thor_lane`'s `PrequantPool` for immediate downstream consumer(s).
pub fn publishPrequantGlobal(s: Stream, x: u64, ldx: usize, m: usize, k: usize, x_q: u64, x_sf: u64, kind: ActKind, uses: u8) void {
    const t = active_thor.load(.acquire) orelse return;
    t.publishPrequant(s, x, ldx, m, k, x_q, x_sf, kind, uses);
}

pub fn clearPrequantGlobal() void {
    const t = active_thor.load(.acquire) orelse return;
    t.prequant.clearAll();
}

/// Every real row's UE8M0 scale (packed [npad/64][k/64][64][2], mxfp8.packScales) inside [scale_lo, scale_hi].
pub fn exactScales(packed_: []const u8, n: usize, k: usize) bool {
    const kg = k / qmmf.group;
    for (packed_, 0..) |e, i| {
        const row = (i / (128 * kg)) * 64 + (i / 2) % 64;
        if (row < n and (e < scale_lo or e > scale_hi)) return false;
    }
    return true;
}

test "a weight takes the lane only with every real row's scale in production's exact range" {
    const n = 70; // two 64-row tiles, 58 rows of padding (scale 0) in the second
    const k = 128;
    var packed_: [128 * (k / 64) * 2]u8 = @splat(0);
    for (&packed_, 0..) |*e, i| {
        if ((i / (128 * (k / 64))) * 64 + (i / 2) % 64 < n) e.* = 127;
    }
    try std.testing.expect(exactScales(&packed_, n, k));
    for ([_]u8{ scale_lo - 1, scale_hi + 1 }) |bad| {
        var p = packed_;
        p[(128 * (k / 64)) + 2 * 5 + 1] = bad; // tile 1 (rows 64..127), row 69, second half
        try std.testing.expect(!exactScales(&p, n, k));
        p[(128 * (k / 64)) + 2 * 5 + 1] = 127;
        p[(128 * (k / 64)) + 2 * 6] = bad; // row 70: padding
        try std.testing.expect(exactScales(&p, n, k));
    }
}

test "TF_THOR_LANE: 1 on, 0 off, unset the default; and the row floor keeps decode rounds off it" {
    try std.testing.expect(enabled(null) == default_on and enabled("1") and !enabled("0"));
    try std.testing.expectEqual(default_min_rows, try minRowsFrom(null));
    try std.testing.expectEqual(@as(usize, 512), try minRowsFrom("512"));
    for ([_][]const u8{ "0", "63", "-1", "x", "" }) |bad| try std.testing.expectError(error.BadThorLaneRows, minRowsFrom(bad));
    // Target 1A + M4 defaults: MXFP8 N>=512/K>=512 and NVFP4 N>=512/K>=256 cover all Qwen4 dense shapes without BF16 fallback.
    try std.testing.expectEqual(@as(usize, 512), mx8MinNFrom(null));
    try std.testing.expectEqual(@as(usize, 512), mx8MinKFrom(null));
    try std.testing.expectEqual(@as(usize, 512), nvfp4MinNFrom(null));
    try std.testing.expectEqual(@as(usize, 256), nvfp4MinKFrom(null));
    try std.testing.expectEqual(@as(usize, 1024), nvfp4MinNFrom("1024"));
    try std.testing.expectEqual(@as(usize, 512), nvfp4MinKFrom("512"));
    try std.testing.expectEqual(@as(usize, 4096 << 20), cacheBytesFrom(null, null));
    try std.testing.expectEqual(@as(usize, 0), cacheBytesFrom("0", null));
    try std.testing.expectEqual(@as(usize, 512 << 20), cacheBytesFrom("1", "512"));
    // Every Qwen4-35B dense shape takes native NVFP4 (ootst) for both plain .fp4 and .rht4 at M=32768.
    var mock_thor: Thor = undefined;
    mock_thor.fp4_nvfp4 = true;
    mock_thor.rht4_nvfp4 = true;
    mock_thor.mx8_nvfp4 = false;
    mock_thor.nvfp4_min_n = default_nvfp4_min_n;
    mock_thor.nvfp4_min_k = default_nvfp4_min_k;
    const dense_shapes = [_][2]u32{
        .{ 12352, 2048 }, // linear_attn in_proj
        .{ 9856, 2048 }, // self_attn proj
        .{ 2048, 4096 }, // out_proj / o_proj
        .{ 512, 2048 }, // shared_gate / shared_up
        .{ 1024, 2048 }, // stitched shared_gate_up
        .{ 2048, 512 }, // shared_down
        .{ 8192, 2048 }, // ple.key_proj
        .{ 8192, 256 }, // hc_up
    };
    for (dense_shapes) |sh| {
        const w_fp4: qmmf.Weight = .{ .mode = .fp4, .codes = 1, .scales = 2, .scale = 0.01, .n = sh[0], .k = sh[1], .npad = (sh[0] + 127) & ~@as(u32, 127) };
        const w_rht4: qmmf.Weight = .{ .mode = .rht4, .codes = 1, .scales = 2, .row_scales = 3, .scale = 1.0, .n = sh[0], .k = sh[1], .npad = (sh[0] + 127) & ~@as(u32, 127) };
        try std.testing.expect(mock_thor.useNvfp4(32768, w_fp4));
        try std.testing.expect(mock_thor.useNvfp4(32768, w_rht4));
    }
    // hc_down (260x8192, n % 16 != 0 and n < 512) cleanly declines useNvfp4.
    const w_hc_down: qmmf.Weight = .{ .mode = .fp4, .codes = 1, .scales = 2, .scale = 0.01, .n = 260, .k = 8192, .npad = 384 };
    try std.testing.expect(!mock_thor.useNvfp4(32768, w_hc_down));
    // 16K and 32K prefill dense shapes fit scratch_bytes (288 MiB) with cached weights for MXFP8 and NVFP4 up to K=8192.
    try std.testing.expect(Mx8Layout.actOnly(16384, 4096).total <= scratch_bytes);
    try std.testing.expect(Mx8Layout.actOnly(16384, 2048).total <= scratch_bytes);
    try std.testing.expect(Mx8Layout.actOnly(32768, 2048).total <= scratch_bytes);
    try std.testing.expect(Mx8Layout.actOnly(32768, 4096).total <= scratch_bytes);
    try std.testing.expect(Mx8Layout.actOnly(32768, 8192).total <= scratch_bytes);
    try std.testing.expect(Nvfp4Layout.actOnly(16384, 4096).total <= scratch_bytes);
    try std.testing.expect(Nvfp4Layout.actOnly(16384, 2048).total <= scratch_bytes);
    try std.testing.expect(Nvfp4Layout.actOnly(32768, 4096).total <= scratch_bytes);
    try std.testing.expect(Nvfp4Layout.actOnly(32768, 8192).total <= scratch_bytes);
    // Autotune probe buffers at M=16384 fit scratch_bytes for all 35B dense shapes.
    try std.testing.expect(Mx8Layout.of(autotune_rows, 12352, 2048).total <= scratch_bytes);
    try std.testing.expect(Mx8Layout.of(autotune_rows, 2048, 4096).total <= scratch_bytes);
    try std.testing.expect(Mx8Layout.of(autotune_rows, 260, 8192).total <= scratch_bytes);
    try std.testing.expect(Nvfp4Layout.of(autotune_rows, 12352, 2048).total <= scratch_bytes);
    try std.testing.expect(Nvfp4Layout.of(autotune_rows, 2048, 4096).total <= scratch_bytes);
    try std.testing.expect(Nvfp4Layout.of(autotune_rows, 8192, 256).total <= scratch_bytes);
    // Sibling activation cache matches shared_gate -> shared_up, refuses same-y / different-n / different-stream / plain-vs-rht4 reuse.
    const ac: ActCache = .{ .valid = true, .stream = 0xAA, .x = 0x1000, .y = 0x2000, .w_codes = 0x3000, .ldx = 2048, .m = 16384, .n = 512, .k = 2048, .x_q = 0x4000, .x_sf = 0x5000, .kind = .mx8 };
    try std.testing.expect(ac.matches(0xAA, 0x1000, 0x2800, 0x3800, 2048, 16384, 512, 2048, 0x4000, 0x5000, .mx8));
    try std.testing.expect(!ac.matches(0xBB, 0x1000, 0x2800, 0x3800, 2048, 16384, 512, 2048, 0x4000, 0x5000, .mx8));
    try std.testing.expect(!ac.matches(0xAA, 0x1000, 0x2000, 0x3800, 2048, 16384, 512, 2048, 0x4000, 0x5000, .mx8));
    try std.testing.expect(!ac.matches(0xAA, 0x1000, 0x2800, 0x3800, 2048, 16384, 12352, 2048, 0x4000, 0x5000, .mx8));
    try std.testing.expect(!ac.matches(0xAA, 0x1000, 0x2800, 0x3000, 2048, 16384, 512, 2048, 0x4000, 0x5000, .mx8));
    const ac_fp4: ActCache = .{ .valid = true, .stream = 0xAA, .x = 0x1000, .y = 0x2000, .w_codes = 0x3000, .ldx = 2048, .m = 32768, .n = 512, .k = 2048, .x_q = 0x4000, .x_sf = 0x5000, .kind = .nvfp4_plain };
    try std.testing.expect(ac_fp4.matches(0xAA, 0x1000, 0x2800, 0x3800, 2048, 32768, 512, 2048, 0x4000, 0x5000, .nvfp4_plain));
    try std.testing.expect(!ac_fp4.matches(0xAA, 0x1000, 0x2800, 0x3800, 2048, 32768, 512, 2048, 0x4000, 0x5000, .nvfp4_rht4));
}

test "V13-F1 PrequantSlot handoff supports 1-use epilogue (o_proj/shared_down) and 2-use shared_gate+up reuse" {
    // 1-use handoff: DSA epilogue_mxf8 -> o_proj (M=32768, K=4096)
    var pq: PrequantSlot = .{
        .valid = true,
        .stream = 0xAA,
        .x = 0x1000,
        .ldx = 4096,
        .m = 32768,
        .k = 4096,
        .x_q = 0x4000,
        .x_sf = 0x5000,
        .kind = .mx8,
        .uses_remaining = 1,
    };
    // Rejects wrong stream, wrong kind, wrong x/m/k without consuming.
    try std.testing.expect(!pq.consume(0xBB, 0x1000, 4096, 32768, 4096, 0x4000, 0x5000, .mx8));
    try std.testing.expect(!pq.consume(0xAA, 0x1000, 4096, 32768, 4096, 0x4000, 0x5000, .nvfp4_rht4));
    try std.testing.expect(!pq.consume(0xAA, 0x1001, 4096, 32768, 4096, 0x4000, 0x5000, .mx8));
    try std.testing.expect(pq.valid and pq.uses_remaining == 1);
    // Exact match consumes and invalidates.
    try std.testing.expect(pq.consume(0xAA, 0x1000, 4096, 32768, 4096, 0x4000, 0x5000, .mx8));
    try std.testing.expect(!pq.valid and pq.uses_remaining == 0);
    try std.testing.expect(!pq.consume(0xAA, 0x1000, 4096, 32768, 4096, 0x4000, 0x5000, .mx8));

    // 2-use handoff: HC upmix -> shared_gate (use 1) + shared_up (use 2)
    var pq2: PrequantSlot = .{
        .valid = true,
        .stream = 0xCC,
        .x = 0x2000,
        .ldx = 2048,
        .m = 32768,
        .k = 2048,
        .x_q = 0x6000,
        .x_sf = 0x7000,
        .kind = .nvfp4_rht4,
        .uses_remaining = 2,
    };
    try std.testing.expect(pq2.consume(0xCC, 0x2000, 2048, 32768, 2048, 0x6000, 0x7000, .nvfp4_rht4));
    try std.testing.expect(pq2.valid and pq2.uses_remaining == 1);
    try std.testing.expect(pq2.consume(0xCC, 0x2000, 2048, 32768, 2048, 0x6000, 0x7000, .nvfp4_rht4));
    try std.testing.expect(!pq2.valid and pq2.uses_remaining == 0);
}

test "V13 unified 2-bank PrequantPool: disjoint Sub-Layer A (F1/F2+F3) and S=4096 Shared Strip + Fused SwiGLU" {
    try std.testing.expect(!f1EpiqWantedFor(null, null));
    try std.testing.expect(f1EpiqWantedFor("1", null));
    try std.testing.expect(f1EpiqWantedFor(null, "1"));
    try std.testing.expect(!f1EpiqWantedFor("0", "1"));

    // Seam 1: F2 GDN MXFP8 (32768x4096 = 136 MiB @ bank 0) + F3 Sub-Layer A U256_DUAL_RHT4 (32768x2048 = 36 MiB @ bank 1)
    var pool: PrequantPool = .{};
    const lay_out = Mx8Layout.actOnly(32768, 4096);
    const off0 = pool.findDisjointOffset(lay_out.total, scratch_bytes).?;
    try std.testing.expectEqual(@as(usize, 0), off0);
    const base_scratch: u64 = 0x1_0000_0000;
    pool.publish(.{
        .valid = true,
        .stream = 0x11,
        .x = 0x5000_0000,
        .ldx = 4096,
        .m = 32768,
        .k = 4096,
        .x_q = base_scratch + off0 + lay_out.x_q,
        .x_sf = base_scratch + off0 + lay_out.x_sf,
        .kind = .mx8,
        .uses_remaining = 1,
        .rows_budget = 32768,
        .scratch_lo = off0,
        .scratch_hi = off0 + lay_out.total,
    });
    const lay_mlp = Nvfp4Layout.actOnly(32768, 2048);
    const off1 = pool.findDisjointOffset(lay_mlp.total, scratch_bytes).?;
    try std.testing.expect(off1 >= off0 + lay_out.total);
    try std.testing.expect(off1 + lay_mlp.total <= scratch_bytes);
    // Sub-Layer A consumes Bank 0 in 50x640 + 1x768 strips (total 32768 rows):
    var r0: usize = 0;
    var strips: usize = 0;
    while (r0 < 32768) {
        const rem = 32768 - r0;
        const m = if (rem < 1280) rem else 640;
        const hit = pool.consumeSlice(0x11, 0x5000_0000 + r0 * 4096 * 2, 4096, m, 4096, .mx8).?;
        try std.testing.expectEqual(base_scratch + lay_out.x_q + r0 * 4096, hit.x_q);
        try std.testing.expectEqual(base_scratch + lay_out.x_sf + r0 * 128, hit.x_sf);
        r0 += m;
        strips += 1;
    }
    try std.testing.expectEqual(@as(usize, 51), strips);
    try std.testing.expect(!pool.overlapsAny(0, lay_out.total));

    // Seam 2: Publish Bank 1 (`s.mixed` 32768x2048 RHT4, 2 uses) and consume in S=4096 strips while
    // `runFusedSharedSwiGLU` concurrently allocates `4096x512` `shared_act` in Bank 0!
    pool.publish(.{
        .valid = true,
        .stream = 0x11,
        .x = 0x6000_0000,
        .ldx = 2048,
        .m = 32768,
        .k = 2048,
        .x_q = base_scratch + off1 + lay_mlp.x_q,
        .x_sf = base_scratch + off1 + lay_mlp.x_sf,
        .kind = .nvfp4_rht4,
        .uses_remaining = 2,
        .rows_budget = 32768 * 2,
        .scratch_lo = off1,
        .scratch_hi = off1 + lay_mlp.total,
    });
    const lay_act = Nvfp4Layout.actOnly(4096, 512);
    var sr: usize = 0;
    while (sr < 32768) : (sr += 4096) {
        const h0 = pool.consumeSlice(0x11, 0x6000_0000 + sr * 2048 * 2, 2048, 4096, 2048, .nvfp4_rht4).?;
        const h1 = pool.consumeSlice(0x11, 0x6000_0000 + sr * 2048 * 2, 2048, 4096, 2048, .nvfp4_rht4).?;
        try std.testing.expectEqual(h0.x_q, h1.x_q);
        try std.testing.expectEqual(base_scratch + off1 + lay_mlp.x_q + sr * 1024, h0.x_q);
        try std.testing.expectEqual(base_scratch + off1 + lay_mlp.x_sf + sr * 128, h0.x_sf);
        const act_off = pool.findDisjointOffset(lay_act.total, scratch_bytes).?;
        try std.testing.expectEqual(@as(usize, 0), act_off);
        try std.testing.expect(act_off + lay_act.total <= off1);
        pool.publish(.{
            .valid = true,
            .stream = 0x11,
            .x = 0x7000_0000,
            .ldx = 512,
            .m = 4096,
            .k = 512,
            .x_q = base_scratch + act_off + lay_act.x_q,
            .x_sf = base_scratch + act_off + lay_act.x_sf,
            .kind = .nvfp4_rht4,
            .uses_remaining = 1,
            .rows_budget = 4096,
            .scratch_lo = act_off,
            .scratch_hi = act_off + lay_act.total,
        });
        const hd = pool.consumeSlice(0x11, 0x7000_0000, 512, 4096, 512, .nvfp4_rht4).?;
        try std.testing.expectEqual(base_scratch + lay_act.x_q, hd.x_q);
    }
    try std.testing.expect(!pool.overlapsAny(0, scratch_bytes));

    // Verify (mx8, M=16384, N=2048, K=4096) autotune probe fits scratch_bytes with headroom and checks up to 32 candidates.
    try std.testing.expectEqual(@as(usize, 32), autotune_max_candidates);
    try std.testing.expect(Mx8Layout.of(@intCast(autotune_rows), 2048, 4096).total <= scratch_bytes);
}

test "V14-P3 strip autotune buckets, strip_min_rows floor, and 24 MiB persisting L2 pin clamping" {
    // Strip-height cuBLASLt autotune buckets: >4096 preserves existing M=16384 bucket (0); <=4096 maps cleanly.
    try std.testing.expectEqual(@as(u64, 512), autotuneBucket(256));
    try std.testing.expectEqual(@as(u64, 512), autotuneBucket(512));
    try std.testing.expectEqual(@as(u64, 1024), autotuneBucket(513));
    try std.testing.expectEqual(@as(u64, 1024), autotuneBucket(1024));
    try std.testing.expectEqual(@as(u64, 2048), autotuneBucket(1536));
    try std.testing.expectEqual(@as(u64, 2048), autotuneBucket(2048));
    try std.testing.expectEqual(@as(u64, 4096), autotuneBucket(4096));
    try std.testing.expectEqual(@as(u64, 0), autotuneBucket(4097));
    try std.testing.expectEqual(@as(u64, 0), autotuneBucket(32768));
    // Plan Key isolates run() (bucket=0) from runStrip() (bucket=4096) at identical m=4096.
    const k_full: Key = .{ .m = 4096, .n = 512, .k = 2048, .ld = 2048, .out = 0, .kind = .nvfp4, .bucket = 0 };
    const k_strip: Key = .{ .m = 4096, .n = 512, .k = 2048, .ld = 2048, .out = 0, .kind = .nvfp4, .bucket = 4096 };
    try std.testing.expect(!std.meta.eql(k_full, k_strip));

    // Decode/verify safety floor untouched (513) while strip floor allows S=512 and 256-row tails.
    try std.testing.expectEqual(@as(usize, 513), default_min_rows);
    try std.testing.expectEqual(@as(usize, 256), strip_min_rows);

    // L2 persisting cap clamping (<= 24 MiB) fits W_in_proj (13.58 MiB) & W_attn_proj (10.83 MiB) cleanly.
    try std.testing.expectEqual(@as(usize, 24 << 20), max_l2_pin_bytes);
    try std.testing.expectEqual(@as(usize, 24 << 20), clampL2PinBytes(28 << 20, 64 << 20, max_l2_pin_bytes));
    try std.testing.expectEqual(@as(usize, 16 << 20), clampL2PinBytes(16 << 20, 64 << 20, max_l2_pin_bytes));
    try std.testing.expectEqual(@as(usize, 12 << 20), clampL2PinBytes(28 << 20, 12 << 20, max_l2_pin_bytes));
    const w_in_proj = Nvfp4Layout.weightBytes(12352, 2048);
    const w_attn_proj = Nvfp4Layout.weightBytes(9856, 2048);
    try std.testing.expect(w_in_proj.total <= max_l2_pin_bytes);
    try std.testing.expect(w_attn_proj.total <= max_l2_pin_bytes);

    // PrequantPool strip-sliced consumption across strip heights S ∈ {512, 1024, 2048, 4096}.
    for ([_]usize{ 512, 1024, 2048, 4096 }) |strip_s| {
        var pool: PrequantPool = .{};
        const lay = Nvfp4Layout.actOnly(32768, 2048);
        const base: u64 = 0x2_0000_0000;
        pool.publish(.{
            .valid = true,
            .stream = 0x22,
            .x = 0x8000_0000,
            .ldx = 2048,
            .m = 32768,
            .k = 2048,
            .x_q = base + lay.x_q,
            .x_sf = base + lay.x_sf,
            .kind = .nvfp4_rht4,
            .uses_remaining = 1,
            .rows_budget = 32768,
            .scratch_lo = 0,
            .scratch_hi = lay.total,
        });
        var r0: usize = 0;
        while (r0 < 32768) : (r0 += strip_s) {
            const hit = pool.consumeSlice(0x22, 0x8000_0000 + r0 * 2048 * 2, 2048, strip_s, 2048, .nvfp4_rht4).?;
            try std.testing.expectEqual(base + lay.x_q + r0 * 1024, hit.x_q);
            try std.testing.expectEqual(base + lay.x_sf + r0 * 128, hit.x_sf);
        }
        try std.testing.expect(!pool.overlapsAny(0, scratch_bytes));
    }

    // W15C-1: GDN S=512 L2 macro-strip Bank 0 (s.mixed [32545, 2048] NVFP4) + Bank 1 (s.gout [32545, 4096] MXFP8)
    // coexist disjointly inside 288 MiB scratch across 63x512 + 1x289 tail strip with zero overlap or eviction.
    {
        var pool: PrequantPool = .{};
        const n_32k: usize = 32545;
        const lay_in = Nvfp4Layout.actOnly(n_32k, 2048);
        const lay_out = Mx8Layout.actOnly(n_32k, 4096);
        const base: u64 = 0x3_0000_0000;
        const off_in = pool.findDisjointOffset(lay_in.total, scratch_bytes).?;
        try std.testing.expectEqual(@as(usize, 0), off_in);
        pool.publish(.{
            .valid = true,
            .stream = 0x33,
            .x = 0x9000_0000,
            .ldx = 2048,
            .m = n_32k,
            .k = 2048,
            .x_q = base + off_in + lay_in.x_q,
            .x_sf = base + off_in + lay_in.x_sf,
            .kind = .nvfp4_rht4,
            .uses_remaining = 1,
            .rows_budget = n_32k,
            .scratch_lo = off_in,
            .scratch_hi = off_in + lay_in.total,
        });
        const off_out = pool.findDisjointOffset(lay_out.total, scratch_bytes).?;
        try std.testing.expect(off_out >= off_in + lay_in.total);
        try std.testing.expect(off_out + lay_out.total <= scratch_bytes);
        pool.publish(.{
            .valid = true,
            .stream = 0x33,
            .x = 0xA000_0000,
            .ldx = 4096,
            .m = n_32k,
            .k = 4096,
            .x_q = base + off_out + lay_out.x_q,
            .x_sf = base + off_out + lay_out.x_sf,
            .kind = .mx8,
            .uses_remaining = 1,
            .rows_budget = n_32k,
            .scratch_lo = off_out,
            .scratch_hi = off_out + lay_out.total,
        });
        try std.testing.expect(pool.overlapsAny(0, scratch_bytes));
        var r0: usize = 0;
        var strips: usize = 0;
        while (r0 < n_32k) {
            const rem = n_32k - r0;
            const m = if (rem <= 512 or rem - 512 < strip_min_rows) rem else 512;
            const hit = pool.consumeSlice(0x33, 0x9000_0000 + r0 * 2048 * 2, 2048, m, 2048, .nvfp4_rht4).?;
            try std.testing.expectEqual(base + off_in + lay_in.x_q + r0 * 1024, hit.x_q);
            try std.testing.expectEqual(base + off_in + lay_in.x_sf + r0 * 128, hit.x_sf);
            r0 += m;
            strips += 1;
        }
        try std.testing.expectEqual(@as(usize, 64), strips);
        // Bank 0 (s.mixed) is now exhausted while Bank 1 (s.gout) remains intact for out_proj.
        try std.testing.expect(!pool.overlapsAny(off_in, off_in + lay_in.total));
        const hit_out = pool.consumeSlice(0x33, 0xA000_0000, 4096, n_32k, 4096, .mx8).?;
        try std.testing.expectEqual(base + off_out + lay_out.x_q, hit_out.x_q);
        try std.testing.expectEqual(base + off_out + lay_out.x_sf, hit_out.x_sf);
        try std.testing.expect(!pool.overlapsAny(0, scratch_bytes));
    }
}

test "V15-C2b C64 tcgen05 env gating, small-M buckets, min_check_m, and scratch fit" {
    // Default OFF preserves V14 W15D floor (513) identically.
    const dflt = try resolveMinRows(null, null, null);
    try std.testing.expectEqual(@as(usize, 513), dflt.min_rows);
    try std.testing.expect(!dflt.c64_on);
    const off = try resolveMinRows(null, "0", null);
    try std.testing.expectEqual(@as(usize, 513), off.min_rows);
    try std.testing.expect(!off.c64_on);

    // TF_THOR_V15_C64_TCGEN05=1 unlocks M >= 128; explicit TF_THOR_V15_LANE_MIN_ROWS overrides floor.
    const on = try resolveMinRows(null, "1", null);
    try std.testing.expectEqual(@as(usize, 128), on.min_rows);
    try std.testing.expect(on.c64_on);
    const on_leg = try resolveMinRows(null, "true", "192");
    try std.testing.expectEqual(@as(usize, 192), on_leg.min_rows);
    try std.testing.expect(on_leg.c64_on);
    const ovr = try resolveMinRows("192", "0", "513");
    try std.testing.expectEqual(@as(usize, 192), ovr.min_rows);
    try std.testing.expect(ovr.c64_on);
    try std.testing.expectError(error.BadThorLaneRows, resolveMinRows("32", null, null));

    // Small-M C64 buckets map 128/192/256/384/512 cleanly and >512 back to full-prefill bucket 0.
    try std.testing.expectEqual(@as(u64, 128), c64AutotuneBucket(128));
    try std.testing.expectEqual(@as(u64, 192), c64AutotuneBucket(129));
    try std.testing.expectEqual(@as(u64, 192), c64AutotuneBucket(192));
    try std.testing.expectEqual(@as(u64, 256), c64AutotuneBucket(193));
    try std.testing.expectEqual(@as(u64, 256), c64AutotuneBucket(256));
    try std.testing.expectEqual(@as(u64, 384), c64AutotuneBucket(384));
    try std.testing.expectEqual(@as(u64, 512), c64AutotuneBucket(512));
    try std.testing.expectEqual(@as(u64, 0), c64AutotuneBucket(513));

    // Bucket min-check validation keeps aligned C64 kernels while bucket 0 validates an odd fallback.
    try std.testing.expectEqual(@as(u64, 513), bucketMinCheckM(0, 513, false));
    try std.testing.expectEqual(@as(u64, 129), bucketMinCheckM(0, 128, true));
    try std.testing.expectEqual(@as(u64, 128), bucketMinCheckM(128, 128, true));
    try std.testing.expectEqual(@as(u64, 192), bucketMinCheckM(192, 128, true));
    try std.testing.expectEqual(@as(u64, 256), bucketMinCheckM(256, 128, true));
    try std.testing.expectEqual(@as(u64, 384), bucketMinCheckM(384, 128, true));
    try std.testing.expectEqual(@as(u64, 256), bucketMinCheckM(512, 128, true));

    // Every C64 bucket autotune probe fits comfortably inside scratch_bytes for all Qwen4-35B dense shapes.
    for (c64_buckets) |b| {
        const bm: usize = @intCast(b);
        try std.testing.expect(Nvfp4Layout.of(bm, 12352, 2048).total <= scratch_bytes);
        try std.testing.expect(Nvfp4Layout.of(bm, 9856, 2048).total <= scratch_bytes);
        try std.testing.expect(Mx8Layout.of(bm, 2048, 4096).total <= scratch_bytes);
    }
}

test "V16.1-L4 C64 tcgen05 env gating, mx8_min_k=256 (35B & 80B), padded-N hc_down, M<128 C1 guard, and aux_stream" {
    const t = std.testing;
    // 1. Strict OFF invariance: unset or "0" keeps Step 0 defaults (min_rows=513, mx8_min_k=512, v161_on=false).
    const off_dflt = try resolveMinRowsV161(null, null, null, null, null);
    try t.expectEqual(@as(usize, 513), off_dflt.min_rows);
    try t.expect(!off_dflt.c64_on and !off_dflt.v161_on);
    try t.expectEqual(@as(usize, 512), mx8MinKFromV161(null, off_dflt.v161_on));
    const off_zero = try resolveMinRowsV161("0", "192", null, null, null);
    try t.expectEqual(@as(usize, 513), off_zero.min_rows);
    try t.expect(!off_zero.c64_on and !off_zero.v161_on);
    try t.expectEqual(@as(usize, 512), mx8MinKFromV161(null, off_zero.v161_on));

    // 2. TF_THOR_V161_C64_TCGEN05=1 defaults to min_rows=128, c64_on=true, mx8_min_k=256; TF_THOR_V161_TCGEN05_MIN_M overrides.
    const on_dflt = try resolveMinRowsV161("1", null, null, null, null);
    try t.expectEqual(@as(usize, 128), on_dflt.min_rows);
    try t.expect(on_dflt.c64_on and on_dflt.v161_on);
    try t.expectEqual(@as(usize, 256), mx8MinKFromV161(null, on_dflt.v161_on));
    try t.expectEqual(@as(usize, 512), mx8MinKFromV161("512", on_dflt.v161_on));
    const on_ovr = try resolveMinRowsV161("1", "192", null, null, null);
    try t.expectEqual(@as(usize, 192), on_ovr.min_rows);
    try t.expect(on_ovr.c64_on and on_ovr.v161_on);
    try t.expectError(error.BadThorLaneRows, resolveMinRowsV161("1", "32", null, null, null));

    // 3. MXFP8 K=256 unlocks 35B hc_up (8192x256) and cleanly declines 80B hc_up (10240x320, 320 % 128 != 0).
    var mock: Thor = undefined;
    mock.gpa = t.allocator;
    mock.mx8_gemm = true;
    mock.mx8_min_n = default_mx8_min_n;
    mock.mx8_min_k = mx8MinKFromV161(null, true);
    mock.nvfp4_min_n = default_nvfp4_min_n;
    mock.nvfp4_min_k = default_nvfp4_min_k;
    mock.fp4_nvfp4 = true;
    mock.rht4_nvfp4 = true;
    mock.mx8_nvfp4 = false;
    mock.c64_tcgen05_on = true;
    mock.v161_c64_tcgen05_on = true;
    mock.v165_decode_prequant_on = false;
    mock.v165_ple0_tcgen05_on = false;
    mock.min_rows = 128;
    mock.mx8_min_rows = 128;
    mock.max_cache_bytes = default_cache_mb << 20;
    mock.repack_rht4 = null;
    mock.stream = null;
    mock.aux_stream = null;
    mock.warned = true;
    mock.act_cache = .{};
    mock.prequant = .{};
    mock.marked = .empty;
    defer mock.marked.deinit(t.allocator);
    mock.cached_nvfp4 = .empty;
    defer mock.cached_nvfp4.deinit(t.allocator);
    mock.cached_mx8 = .empty;
    defer mock.cached_mx8.deinit(t.allocator);
    mock.cached_bf16 = .empty;
    defer mock.cached_bf16.deinit(t.allocator);

    const w_hc_up_35b: qmmf.Weight = .{ .mode = .mxfp8, .codes = 0x101, .scales = 2, .scale = 1.0, .n = 8192, .k = 256, .npad = 8192 };
    const w_hc_up_80b: qmmf.Weight = .{ .mode = .mxfp8, .codes = 0x102, .scales = 2, .scale = 1.0, .n = 10240, .k = 320, .npad = 10240 };
    try t.expect(mock.useMx8(256, w_hc_up_35b));
    try t.expect(!mock.useMx8(256, w_hc_up_80b));

    // 4. Padded-N eligibility: 35B hc_down (260x8192 -> 272 <= 384), 80B hc_down (324x10240 -> 336 <= 384), mixer.down (256x8192 -> 256).
    const w_hc_dn_35b_rht4: qmmf.Weight = .{ .mode = .rht4, .codes = 0x201, .scales = 2, .row_scales = 3, .scale = 1.0, .n = 260, .k = 8192, .npad = 384 };
    const w_hc_dn_35b_mx8: qmmf.Weight = .{ .mode = .mxfp8, .codes = 0x202, .scales = 2, .scale = 1.0, .n = 260, .k = 8192, .npad = 384 };
    const w_hc_dn_80b_rht4: qmmf.Weight = .{ .mode = .rht4, .codes = 0x203, .scales = 2, .row_scales = 3, .scale = 1.0, .n = 324, .k = 10240, .npad = 384 };
    const w_mixer_dn_35b: qmmf.Weight = .{ .mode = .rht4, .codes = 0x204, .scales = 2, .row_scales = 3, .scale = 1.0, .n = 256, .k = 8192, .npad = 256 };
    try t.expectEqual(@as(usize, 272), Thor.paddedN(w_hc_dn_35b_rht4));
    try t.expectEqual(@as(usize, 336), Thor.paddedN(w_hc_dn_80b_rht4));
    try t.expectEqual(@as(usize, 256), Thor.paddedN(w_mixer_dn_35b));
    try t.expect(mock.paddedWeightEligible(w_hc_dn_35b_rht4));
    try t.expect(mock.paddedWeightEligible(w_hc_dn_35b_mx8));
    try t.expect(mock.paddedWeightEligible(w_hc_dn_80b_rht4));
    try t.expect(mock.paddedWeightEligible(w_mixer_dn_35b));
    // Regular dense weights (>= 512) are NOT padded-eligible (handled directly by unpadded useNvfp4/useMx8).
    const w_shared_gate: qmmf.Weight = .{ .mode = .rht4, .codes = 0x301, .scales = 2, .row_scales = 3, .scale = 1.0, .n = 512, .k = 2048, .npad = 512 };
    try t.expect(!mock.paddedWeightEligible(w_shared_gate));

    // 5. M=1..64 stays strictly OFF tcgen05 (C1/C4/C8 zero regression); M=128..512 takes tcgen05 once cached.
    try mock.marked.put(t.allocator, w_hc_dn_35b_rht4.codes, {});
    try mock.marked.put(t.allocator, w_shared_gate.codes, {});
    try mock.cached_nvfp4.put(t.allocator, w_hc_dn_35b_rht4.codes, .{ .buf = .{ .d = undefined, .ptr = 0x1000, .len = 1 }, .sf_off = 0, .w_inv_gs = 1.0, .n_eff = 272 });
    try mock.cached_nvfp4.put(t.allocator, w_shared_gate.codes, .{ .buf = .{ .d = undefined, .ptr = 0x2000, .len = 1 }, .sf_off = 0, .w_inv_gs = 1.0, .n_eff = 512 });

    const s_main: Stream = .{ .d = undefined, .handle = @ptrFromInt(0x1000) };
    const s_side: Stream = .{ .d = undefined, .handle = @ptrFromInt(0x2000) };
    for ([_]usize{ 1, 4, 8, 16, 32, 64, 127 }) |m| {
        try t.expect(!mock.takesPaddedF32(s_main, m, w_hc_dn_35b_rht4, 8192));
        try t.expect(!mock.takesOut(s_main, m, w_shared_gate, 2048, .bf16));
    }
    for ([_]usize{ 128, 192, 256, 384, 512 }) |m| {
        try t.expect(mock.takesPaddedF32(s_main, m, w_hc_dn_35b_rht4, 8192));
        try t.expect(mock.takesOut(s_main, m, w_shared_gate, 2048, .bf16));
    }
    // Padded cached entry (n_eff=272) never aliases normal unpadded takes() (n=260).
    try t.expect(!mock.hasLowPrecCached(256, w_hc_dn_35b_rht4));
    try t.expect(!mock.takes(s_main, 256, w_hc_dn_35b_rht4, 8192));

    // 6. Scoped aux_stream allows event-serialized side stream (shared expert) without clobbering primary stream or leaking slots.
    try t.expect(!mock.takesOut(s_side, 256, w_shared_gate, 2048, .bf16));
    mock.act_cache = .{ .valid = true, .stream = streamHandle(s_main), .x = 1, .y = 2, .w_codes = 3, .ldx = 2048, .m = 256, .n = 512, .k = 2048, .x_q = 4, .x_sf = 5, .kind = .nvfp4_rht4 };
    mock.setAuxStream(s_side);
    try t.expect(!mock.act_cache.valid);
    try t.expect(mock.takesOut(s_side, 256, w_shared_gate, 2048, .bf16));
    try t.expectEqual(@as(?u64, streamHandle(s_main)), mock.stream);
    mock.prequant.publish(.{ .valid = true, .stream = streamHandle(s_side), .x = 0x10, .ldx = 512, .m = 256, .k = 512, .x_q = 0x20, .x_sf = 0x30, .kind = .nvfp4_rht4, .uses_remaining = 1, .rows_budget = 256, .scratch_lo = 0, .scratch_hi = 1024 });
    mock.setAuxStream(null);
    try t.expect(!mock.prequant.hasFor(streamHandle(s_side), 0x10, 512, 256, 512));
    try t.expect(!mock.takesOut(s_side, 256, w_shared_gate, 2048, .bf16));

    // 7. Every C64 bucket autotune probe fits scratch_bytes for padded hc_down (35B 272x8192, 80B 336x10240) and hc_up (8192x256).
    for (c64_buckets) |b| {
        const bm: usize = @intCast(b);
        try t.expect(Nvfp4Layout.of(bm, 272, 8192).total <= scratch_bytes);
        try t.expect(Mx8Layout.of(bm, 272, 8192).total <= scratch_bytes);
        try t.expect(Nvfp4Layout.of(bm, 336, 10240).total <= scratch_bytes);
        try t.expect(Mx8Layout.of(bm, 336, 10240).total <= scratch_bytes);
        try t.expect(Mx8Layout.of(bm, 8192, 256).total <= scratch_bytes);
    }
    try t.expect(Nvfp4Layout.of(autotune_rows, 272, 8192).total <= scratch_bytes);
    try t.expect(Mx8Layout.of(autotune_rows, 272, 8192).total <= scratch_bytes);
    try t.expect(Mx8Layout.of(autotune_rows, 336, 10240).total <= scratch_bytes);
}

test "V16.3-L2b MIN_M=64 tcgen05 bucket selection, C1/C4/C8 guard (M<=48 unaffected), and M=64..127 layout alignment" {
    const t = std.testing;
    // 1. Default V16.1/V16.2 (TF_THOR_V161_TCGEN05_MIN_M unset) stays 128; explicit "64" unlocks [64, 128).
    const cfg_dflt = try resolveMinRowsV161("1", null, null, null, null);
    try t.expectEqual(@as(usize, 128), cfg_dflt.min_rows);
    const cfg_64 = try resolveMinRowsV161("1", "64", null, null, null);
    try t.expectEqual(@as(usize, 64), cfg_64.min_rows);
    try t.expect(cfg_64.c64_on and cfg_64.v161_on);
    try t.expectError(error.BadThorLaneRows, resolveMinRowsV161("1", "63", null, null, null));

    // 2. Bucket `64` is strictly gated when min_rows <= 64; default min_rows=128 stays 100% invariant.
    try t.expectEqual(@as(u64, 64), c64AutotuneBucket(64));
    try t.expectEqual(@as(u64, 128), c64AutotuneBucket(65));
    try t.expectEqual(@as(u64, 128), c64AutotuneBucket(127));
    try t.expectEqual(@as(u64, 128), c64AutotuneBucket(128));
    try t.expectEqual(@as(u64, 64), c64AutotuneBucketFor(64, 64));
    try t.expectEqual(@as(u64, 128), c64AutotuneBucketFor(64, 128));
    try t.expectEqual(@as(u64, 128), c64AutotuneBucketFor(96, 64));
    try t.expectEqual(@as(u64, 128), c64AutotuneBucketFor(127, 64));
    try t.expectEqual(@as(u64, 0), c64AutotuneBucketFor(513, 64));

    // 3. bucketMinCheckM validates aligned 64 when min_rows<=64, odd fallback 65 for bucket 0 (arbitrary unaligned M>=64).
    try t.expectEqual(@as(u64, 64), bucketMinCheckM(64, 64, true));
    try t.expectEqual(@as(u64, 65), bucketMinCheckM(0, 64, true));
    try t.expectEqual(@as(u64, 128), bucketMinCheckM(128, 64, true));
    try t.expectEqual(@as(u64, 128), bucketMinCheckM(64, 128, true));
    try t.expectEqual(@as(u64, 64), bucketMinCheckM(64, 64, false));

    // 4. With min_rows=64: C1/C4/C8 (M <= 48, and up to 63) stay strictly OFF tcgen05; M in [64, 512] takes tcgen05.
    var mock: Thor = undefined;
    mock.gpa = t.allocator;
    mock.mx8_gemm = true;
    mock.mx8_min_n = default_mx8_min_n;
    mock.mx8_min_k = mx8MinKFromV161(null, true);
    mock.nvfp4_min_n = default_nvfp4_min_n;
    mock.nvfp4_min_k = default_nvfp4_min_k;
    mock.fp4_nvfp4 = true;
    mock.rht4_nvfp4 = true;
    mock.mx8_nvfp4 = false;
    mock.c64_tcgen05_on = true;
    mock.v161_c64_tcgen05_on = true;
    mock.v165_decode_prequant_on = false;
    mock.v165_ple0_tcgen05_on = false;
    mock.min_rows = 64;
    mock.mx8_min_rows = 64;
    mock.max_cache_bytes = default_cache_mb << 20;
    mock.repack_rht4 = null;
    mock.stream = null;
    mock.aux_stream = null;
    mock.warned = true;
    mock.act_cache = .{};
    mock.prequant = .{};
    mock.marked = .empty;
    defer mock.marked.deinit(t.allocator);
    mock.cached_nvfp4 = .empty;
    defer mock.cached_nvfp4.deinit(t.allocator);
    mock.cached_mx8 = .empty;
    defer mock.cached_mx8.deinit(t.allocator);
    mock.cached_bf16 = .empty;
    defer mock.cached_bf16.deinit(t.allocator);

    const w_in_proj: qmmf.Weight = .{ .mode = .rht4, .codes = 0x401, .scales = 2, .row_scales = 3, .scale = 1.0, .n = 12352, .k = 2048, .npad = 12416 };
    const w_out_proj: qmmf.Weight = .{ .mode = .mxfp8, .codes = 0x402, .scales = 2, .scale = 1.0, .n = 2048, .k = 4096, .npad = 2048 };
    const w_hc_down: qmmf.Weight = .{ .mode = .rht4, .codes = 0x403, .scales = 2, .row_scales = 3, .scale = 1.0, .n = 260, .k = 8192, .npad = 384 };
    try mock.marked.put(t.allocator, w_in_proj.codes, {});
    try mock.marked.put(t.allocator, w_out_proj.codes, {});
    try mock.marked.put(t.allocator, w_hc_down.codes, {});
    try mock.cached_nvfp4.put(t.allocator, w_in_proj.codes, .{ .buf = .{ .d = undefined, .ptr = 0x1000, .len = 1 }, .sf_off = 0, .w_inv_gs = 1.0, .n_eff = 12352 });
    try mock.cached_mx8.put(t.allocator, w_out_proj.codes, .{ .buf = .{ .d = undefined, .ptr = 0x2000, .len = 1 }, .sf_off = 0, .n_eff = 2048 });
    try mock.cached_nvfp4.put(t.allocator, w_hc_down.codes, .{ .buf = .{ .d = undefined, .ptr = 0x3000, .len = 1 }, .sf_off = 0, .w_inv_gs = 1.0, .n_eff = 272 });

    const s_main: Stream = .{ .d = undefined, .handle = @ptrFromInt(0x1000) };
    for ([_]usize{ 1, 4, 8, 16, 24, 32, 48, 63 }) |m| {
        try t.expect(!mock.takesOut(s_main, m, w_in_proj, 2048, .bf16));
        try t.expect(!mock.takesOut(s_main, m, w_out_proj, 4096, .f32));
        try t.expect(!mock.takesPaddedF32(s_main, m, w_hc_down, 8192));
    }
    for ([_]usize{ 64, 65, 80, 96, 112, 127, 128, 192, 256 }) |m| {
        try t.expect(mock.takesOut(s_main, m, w_in_proj, 2048, .bf16));
        try t.expect(mock.takesOut(s_main, m, w_out_proj, 4096, .f32));
        try t.expect(mock.takesPaddedF32(s_main, m, w_hc_down, 8192));
        // Verify 256B-aligned activation/SfAtom layouts (rp_m padded up to 128) fit scratch_bytes for every M in [64, 256].
        const nl = Nvfp4Layout.actOnly(m, 2048);
        const ml = Mx8Layout.actOnly(m, 4096);
        try t.expect((nl.x_sf & 255) == 0 and nl.total <= scratch_bytes);
        try t.expect((ml.x_sf & 255) == 0 and ml.total <= scratch_bytes);
    }
    // Verify load-time pre-warm probe buffers at bucket=64 fit scratch_bytes for every dense & padded-N shape.
    try t.expect(Nvfp4Layout.of(64, 12352, 2048).total <= scratch_bytes);
    try t.expect(Nvfp4Layout.of(64, 9856, 2048).total <= scratch_bytes);
    try t.expect(Mx8Layout.of(64, 2048, 4096).total <= scratch_bytes);
    try t.expect(Nvfp4Layout.of(64, 272, 8192).total <= scratch_bytes);
    try t.expect(Mx8Layout.of(64, 8192, 256).total <= scratch_bytes);
}

test "V16.5 MX8_MIN_M=64 enforces HARD QUALITY LAW (NVFP4 >= 128), PLE0 BF16 caching, and aux_stream PrequantPool handoff" {
    const t = std.testing;
    // 1. Default OFF invariance for all 3 V16.5 thor_lane env flags.
    try t.expect(!v165FlagFrom(null));
    try t.expect(!v165FlagFrom("0"));
    try t.expect(!v165FlagFrom("false"));
    try t.expect(v165FlagFrom("1"));
    try t.expect(v165FlagFrom("true"));
    try t.expect(v165FlagFrom("on"));
    try t.expectEqual(@as(usize, 128), try resolveMx8MinRows(null, 128, true));
    try t.expectEqual(@as(usize, 128), try resolveMx8MinRows("0", 128, true));
    try t.expectEqual(@as(usize, 64), try resolveMx8MinRows("64", 128, true));
    try t.expectEqual(@as(usize, 128), try resolveMx8MinRows("64", 128, false)); // C64 off -> stays at min_rows
    try t.expectError(error.BadThorLaneRows, resolveMx8MinRows("63", 128, true));

    // 2. isPleBf16Weight matches ONLY lossless PLE BF16 projections (8192x2048 and 2048x2048).
    const w_ple_key: qmmf.Weight = .{ .mode = .bf16, .codes = 0x501, .scales = 0, .scale = 1.0, .n = 8192, .k = 2048, .npad = 8192 };
    const w_ple_val: qmmf.Weight = .{ .mode = .bf16, .codes = 0x502, .scales = 0, .scale = 1.0, .n = 2048, .k = 2048, .npad = 2048 };
    const w_non_ple: qmmf.Weight = .{ .mode = .bf16, .codes = 0x503, .scales = 0, .scale = 1.0, .n = 2048, .k = 4096, .npad = 2048 };
    try t.expect(isPleBf16Weight(w_ple_key));
    try t.expect(isPleBf16Weight(w_ple_val));
    try t.expect(!isPleBf16Weight(w_non_ple));

    var mock: Thor = undefined;
    mock.gpa = t.allocator;
    mock.mx8_gemm = true;
    mock.mx8_min_n = default_mx8_min_n;
    mock.mx8_min_k = v161_default_mx8_min_k;
    mock.nvfp4_min_n = default_nvfp4_min_n;
    mock.nvfp4_min_k = default_nvfp4_min_k;
    mock.fp4_nvfp4 = true;
    mock.rht4_nvfp4 = true;
    mock.mx8_nvfp4 = false;
    mock.c64_tcgen05_on = true;
    mock.v161_c64_tcgen05_on = true;
    mock.v165_decode_prequant_on = true;
    mock.v165_ple0_tcgen05_on = true;
    mock.min_rows = 128;
    mock.mx8_min_rows = 64;
    mock.max_cache_bytes = default_cache_mb << 20;
    mock.repack_rht4 = null;
    mock.stream = null;
    mock.aux_stream = null;
    mock.warned = true;
    mock.act_cache = .{};
    mock.prequant = .{};
    mock.scratch = .{ .d = undefined, .ptr = 0x100000, .len = scratch_bytes };
    mock.marked = .empty;
    defer mock.marked.deinit(t.allocator);
    mock.cached_nvfp4 = .empty;
    defer mock.cached_nvfp4.deinit(t.allocator);
    mock.cached_mx8 = .empty;
    defer mock.cached_mx8.deinit(t.allocator);
    mock.cached_bf16 = .empty;
    defer mock.cached_bf16.deinit(t.allocator);

    const w_rht4: qmmf.Weight = .{ .mode = .rht4, .codes = 0x601, .scales = 2, .row_scales = 3, .scale = 1.0, .n = 12352, .k = 2048, .npad = 12416 };
    const w_fp4: qmmf.Weight = .{ .mode = .fp4, .codes = 0x602, .scales = 2, .scale = 0.01, .n = 2048, .k = 2048, .npad = 2048 };
    const w_mx8: qmmf.Weight = .{ .mode = .mxfp8, .codes = 0x603, .scales = 2, .scale = 1.0, .n = 2048, .k = 4096, .npad = 2048 };
    const w_hc_dn_rht4: qmmf.Weight = .{ .mode = .rht4, .codes = 0x604, .scales = 2, .row_scales = 3, .scale = 1.0, .n = 260, .k = 8192, .npad = 384 };
    const w_hc_dn_mx8: qmmf.Weight = .{ .mode = .mxfp8, .codes = 0x605, .scales = 2, .scale = 1.0, .n = 260, .k = 8192, .npad = 384 };

    for ([_]qmmf.Weight{ w_rht4, w_fp4, w_mx8, w_hc_dn_rht4, w_hc_dn_mx8, w_ple_key, w_ple_val }) |w| {
        try mock.marked.put(t.allocator, w.codes, {});
    }
    try mock.cached_nvfp4.put(t.allocator, w_rht4.codes, .{ .buf = .{ .d = undefined, .ptr = 1, .len = 1 }, .sf_off = 0, .w_inv_gs = 1.0, .n_eff = w_rht4.n });
    try mock.cached_nvfp4.put(t.allocator, w_fp4.codes, .{ .buf = .{ .d = undefined, .ptr = 2, .len = 1 }, .sf_off = 0, .w_inv_gs = 1.0, .n_eff = w_fp4.n });
    try mock.cached_nvfp4.put(t.allocator, w_hc_dn_rht4.codes, .{ .buf = .{ .d = undefined, .ptr = 3, .len = 1 }, .sf_off = 0, .w_inv_gs = 1.0, .n_eff = 272 });
    try mock.cached_mx8.put(t.allocator, w_mx8.codes, .{ .buf = .{ .d = undefined, .ptr = 4, .len = 1 }, .sf_off = 0, .n_eff = w_mx8.n });
    try mock.cached_mx8.put(t.allocator, w_hc_dn_mx8.codes, .{ .buf = .{ .d = undefined, .ptr = 5, .len = 1 }, .sf_off = 0, .n_eff = 272 });
    try mock.cached_bf16.put(t.allocator, w_ple_key.codes, .{ .d = undefined, .ptr = 6, .len = 32 << 20 });
    try mock.cached_bf16.put(t.allocator, w_ple_val.codes, .{ .d = undefined, .ptr = 7, .len = 8 << 20 });

    const s_main: Stream = .{ .d = undefined, .handle = @ptrFromInt(0x1000) };
    const s_side: Stream = .{ .d = undefined, .handle = @ptrFromInt(0x2000) };

    // 3. HARD QUALITY LAW: M in [64, 127] takes 8-bit MXFP8 ONLY; NVFP4 (rht4/fp4) and PLE BF16 stay strictly >= 128!
    for ([_]usize{ 1, 16, 48, 63 }) |m| {
        try t.expect(!mock.takesOut(s_main, m, w_mx8, 4096, .f32));
        try t.expect(!mock.takesPaddedF32(s_main, m, w_hc_dn_mx8, 8192));
    }
    for ([_]usize{ 64, 81, 105, 127 }) |m| {
        try t.expect(mock.takesOut(s_main, m, w_mx8, 4096, .f32));
        try t.expect(mock.takesPaddedF32(s_main, m, w_hc_dn_mx8, 8192));
        try t.expect(!mock.takesOut(s_main, m, w_rht4, 2048, .bf16));
        try t.expect(!mock.takesOut(s_main, m, w_fp4, 2048, .bf16));
        try t.expect(!mock.takesPaddedF32(s_main, m, w_hc_dn_rht4, 8192));
        try t.expect(!mock.takesOut(s_main, m, w_ple_key, 2048, .bf16));
        try t.expect(!mock.takesOut(s_main, m, w_ple_val, 2048, .f32));
        try t.expectEqual(@as(?ActKind, .mx8), mock.weightActKind(m, w_mx8));
        try t.expectEqual(@as(?ActKind, .mx8), mock.weightActKindPadded(m, w_hc_dn_mx8));
        try t.expectEqual(@as(?ActKind, null), mock.weightActKind(m, w_rht4));
        try t.expectEqual(@as(?ActKind, null), mock.weightActKindPadded(m, w_hc_dn_rht4));
    }
    // 4. M >= 128 takes NVFP4, MXFP8, padded hc_down, AND lossless cached PLE BF16 (.bf16 key + .f32 val).
    for ([_]usize{ 128, 192, 256 }) |m| {
        try t.expect(mock.takesOut(s_main, m, w_rht4, 2048, .bf16));
        try t.expect(mock.takesOut(s_main, m, w_mx8, 4096, .f32));
        try t.expect(mock.takesPaddedF32(s_main, m, w_hc_dn_rht4, 8192));
        try t.expect(mock.takesOut(s_main, m, w_ple_key, 2048, .bf16));
        try t.expect(mock.takesOut(s_main, m, w_ple_val, 2048, .f32));
        try t.expectEqual(@as(?ActKind, .nvfp4_rht4), mock.weightActKindPadded(m, w_hc_dn_rht4));
    }
    // PLE0 OFF declines BF16 below default_min_rows (513).
    mock.v165_ple0_tcgen05_on = false;
    try t.expect(!mock.takesOut(s_main, 256, w_ple_key, 2048, .bf16));
    try t.expect(!mock.takesOut(s_main, 256, w_ple_val, 2048, .f32));

    // 5. Primary -> aux_stream PrequantPool handoff (mlp_hc dense_mix on s_main -> shared_gate + shared_up on s_side).
    const sl = mock.tryAcquireScratch(s_main, 256, 2048, .nvfp4_rht4).?;
    mock.publishPrequant(s_main, 0x9000, 2048, 256, 2048, sl.x_q, sl.x_sf, .nvfp4_rht4, 2);
    // Without setAuxStream, s_side cannot consume s_main's slot.
    try t.expect(mock.consumePrequant(streamHandle(s_side), 0x9000, 2048, 256, 2048, .nvfp4_rht4) == null);
    mock.setAuxStream(s_side);
    const hit1 = mock.consumePrequant(streamHandle(s_side), 0x9000, 2048, 256, 2048, .nvfp4_rht4).?;
    try t.expectEqual(sl.x_q, hit1.x_q);
    const hit2 = mock.consumePrequant(streamHandle(s_side), 0x9000, 2048, 256, 2048, .nvfp4_rht4).?;
    try t.expectEqual(sl.x_q, hit2.x_q);
    // Retired cleanly after 2 uses.
    try t.expect(mock.consumePrequant(streamHandle(s_side), 0x9000, 2048, 256, 2048, .nvfp4_rht4) == null);
    mock.setAuxStream(null);
}

test "V19 QuantInput 128-row slice offsets and default-OFF flags" {
    try std.testing.expect(!optIn(null));
    try std.testing.expect(!optIn("0"));
    try std.testing.expect(optIn("1"));
    const qi_nv4: QuantInput = .{ .x_q = 0x1000_0000, .x_sf = 0x2000_0000, .m = 32768, .k = 2048, .kind = .nvfp4_rht4 };
    const sl0 = qi_nv4.sliceRows(0);
    try std.testing.expectEqual(@as(u64, 0x1000_0000), sl0.x_q);
    try std.testing.expectEqual(@as(u64, 0x2000_0000), sl0.x_sf);
    const sl1 = qi_nv4.sliceRows(1280);
    try std.testing.expectEqual(@as(u64, 0x1000_0000 + 1280 * 1024), sl1.x_q);
    try std.testing.expectEqual(@as(u64, 0x2000_0000 + 1280 * 128), sl1.x_sf);
    const qi_mx8: QuantInput = .{ .x_q = 0x3000_0000, .x_sf = 0x4000_0000, .m = 32768, .k = 2048, .kind = .mx8 };
    const slm = qi_mx8.sliceRows(1280);
    try std.testing.expectEqual(@as(u64, 0x3000_0000 + 1280 * 2048), slm.x_q);
    try std.testing.expectEqual(@as(u64, 0x4000_0000 + 1280 * 64), slm.x_sf);
}
