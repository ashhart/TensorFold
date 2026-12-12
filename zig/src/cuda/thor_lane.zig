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
pub const default_min_rows: usize = 513;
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
/// Unpacked weight or quantized activation scratch bytes (288 MiB covers 32K prefill rows up to k=8192 MXFP8/NVFP4
/// without BF16 fallback: Mx8Layout.actOnly(32768, 8192) = 264 MiB, Nvfp4Layout.actOnly(32768, 8192) = 144 MiB).
pub const scratch_bytes: usize = 288 << 20;
pub const workspace_bytes: usize = 32 << 20;
/// The rows each shape's algorithm is chosen at when autotune is disabled; autotune probes at `autotune_rows`.
pub const canonical_rows: u64 = 8192;
pub const autotune_rows: u64 = 16384;
pub const autotune_max_candidates: usize = 16;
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

pub fn mx8MinNFrom(v: ?[]const u8) usize {
    const s = v orelse return default_mx8_min_n;
    return std.fmt.parseInt(usize, s, 10) catch default_mx8_min_n;
}

pub fn mx8MinKFrom(v: ?[]const u8) usize {
    const s = v orelse return default_mx8_min_k;
    return std.fmt.parseInt(usize, s, 10) catch default_mx8_min_k;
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
const Key = struct { m: u64, n: u64, k: u64, ld: u64, out: u8, kind: PlanKind = .bf16 };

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
/// Allows two concurrent/nested producers without aliasing or extra VRAM:
///   (1) F1/F2 `out_proj` (136 MiB @ bank 0) + F3 Sub-Layer A `upmix_256_dual` (36-66 MiB @ bank 1)
///   (2) F3 `mlp_hc` `s.mixed` (36-66 MiB @ bank 0/1) + F1 Shared Strip `S=4096` `shared_act` (1.1 MiB @ opposite bank)
pub const PrequantPool = struct {
    slots: [2]PrequantSlot = .{ .{}, .{} },
    reserved_lo: usize = 0,
    reserved_hi: usize = 0,

    pub fn clearAll(pool: *PrequantPool) void {
        for (&pool.slots) |*s| s.clear();
        pool.reserved_lo = 0;
        pool.reserved_hi = 0;
    }

    pub fn reserveRange(pool: *PrequantPool, lo: usize, hi: usize) void {
        pool.reserved_lo = lo;
        pool.reserved_hi = hi;
    }

    pub fn clearReserved(pool: *PrequantPool) void {
        pool.reserved_lo = 0;
        pool.reserved_hi = 0;
    }

    pub fn clearOverlapping(pool: *PrequantPool, lo: usize, hi: usize) void {
        for (&pool.slots) |*s| if (s.overlapsScratch(lo, hi)) s.clear();
    }

    /// Find a scratch offset in `[0, capacity)` for `total` bytes disjoint from all valid slots and any reserved range.
    pub fn findDisjointOffset(pool: *const PrequantPool, total: usize, capacity: usize) ?usize {
        if (total == 0 or total > capacity) return null;
        if (!pool.overlapsAny(0, total)) return 0;
        const hi_off = (capacity - total) & ~@as(usize, 255);
        if (hi_off + total <= capacity and !pool.overlapsAny(hi_off, hi_off + total)) return hi_off;
        return null;
    }

    pub fn overlapsAny(pool: *const PrequantPool, lo: usize, hi: usize) bool {
        if (pool.reserved_hi > pool.reserved_lo and lo < pool.reserved_hi and pool.reserved_lo < hi) return true;
        for (pool.slots) |s| if (s.overlapsScratch(lo, hi)) return true;
        return false;
    }

    pub fn publish(pool: *PrequantPool, slot: PrequantSlot) void {
        if (!slot.valid) return;
        if (pool.reserved_hi > pool.reserved_lo and slot.scratch_lo == pool.reserved_lo and slot.scratch_hi == pool.reserved_hi) {
            pool.clearReserved();
        }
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
};

const CachedNvfp4 = struct {
    buf: DeviceBuffer,
    sf_off: usize,
    w_inv_gs: f32,
};

/// Single-reuse activation quantization cache for back-to-back sibling projections reading the same input buffer
/// (e.g. shared_gate -> shared_up on s.mixed, ple_key -> ple_val on s.ple_emb). Guarded by 9 exact invariants
/// including y != last_y, w.codes != last_w_codes, w.n == last_n, distinct plain vs RHT4 activation basis,
/// and invalidated immediately after 1 reuse or any non-matching call so mutated buffers never reuse stale state.
const ActCache = struct {
    valid: bool = false,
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

    fn matches(c: ActCache, x: u64, y: u64, w_codes: u64, ldx: usize, m: usize, n: usize, k: usize, x_q: u64, x_sf: u64, kind: ActKind) bool {
        return c.valid and c.kind == kind and c.x == x and c.y != y and c.w_codes != w_codes and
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
    act_cache: ActCache = .{},
    prequant: PrequantPool = .{},
    out_proj_prepared: usize = 0,
    out_proj_all_mx8: bool = true,
    max_cache_bytes: usize = default_cache_mb << 20,
    cache_bytes: usize = 0,
    scratch: DeviceBuffer,
    workspace: DeviceBuffer,
    min_rows: usize,
    sms: usize,
    /// The one stream calls may come from: the unpacked weight lives in one scratch buffer.
    stream: ?u64 = null,
    algos: std.AutoHashMapUnmanaged(Key, lt_.Algo) = .empty,
    plans: std.AutoHashMapUnmanaged(Key, Plan) = .empty,
    /// Pre-swizzled MXFP8 weights cached once at load (keyed by w.codes), eliminating per-chunk repackMx8 DRAM bounce.
    cached_mx8: std.AutoHashMapUnmanaged(u64, CachedMx8) = .empty,
    /// Pre-swizzled NVFP4 VEC16_UE4M3 weights cached once at load (keyed by w.codes), hitting 472.5 TF on sm_110a.
    cached_nvfp4: std.AutoHashMapUnmanaged(u64, CachedNvfp4) = .empty,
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
        const min_rows = try minRowsFrom(if (std.c.getenv(rows_env)) |v| std.mem.span(v) else null);
        const mx8_wanted = enabled(if (std.c.getenv(mx8_gemm_env)) |v| std.mem.span(v) else null);
        const mx8_min_n = mx8MinNFrom(if (std.c.getenv(mx8_min_n_env)) |v| std.mem.span(v) else null);
        const mx8_min_k = mx8MinKFrom(if (std.c.getenv(mx8_min_k_env)) |v| std.mem.span(v) else null);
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
        const mx8_on = mx8_wanted and repack_mx != null and quant_mx != null;
        const fp4_nvfp4_on = fp4_nvfp4_wanted and max_cache_bytes > 0 and layout_create_raw != null and repack_fp4_nvfp4 != null and quant_fp4_nvfp4 != null;
        const rht4_nvfp4_on = rht4_nvfp4_wanted and max_cache_bytes > 0 and layout_create_raw != null and repack_rht4_nvfp4 != null and quant_rht4_nvfp4 != null;
        const mx8_nvfp4_on = mx8_nvfp4_wanted and max_cache_bytes > 0 and layout_create_raw != null and quant_rht4_nvfp4 != null;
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
            .max_cache_bytes = max_cache_bytes,
            .scratch = scratch,
            .workspace = workspace,
            .min_rows = min_rows,
            .sms = @intCast(sms),
        };
        active_thor.store(t, .release);
        if (mx8_on or fp4_nvfp4_on or rht4_nvfp4_on) {
            std.log.info("thor lane: prompt rows (>= {d}) on cuBLASLt (MXFP8 N>={d} K>={d}, NVFP4 N>={d} K>={d}, cache={d} MiB, fp4_nvfp4={}, rht4_nvfp4={}, mx8_nvfp4={}, f1_epiq={})", .{
                min_rows,
                mx8_min_n,
                mx8_min_k,
                nvfp4_min_n,
                nvfp4_min_k,
                max_cache_bytes >> 20,
                fp4_nvfp4_on,
                rht4_nvfp4_on,
                mx8_nvfp4_on,
                f1_epiq_on,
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
        if (w.mode == .fp4 and !t.useNvfp4(t.min_rows, w)) return false;
        const k: usize = w.k;
        if (k % qmmf.group != 0 or w.n % 4 != 0) return false;
        if (w.mode != .fp4 and @as(usize, w.npad) * k * 2 > scratch_bytes) return false;
        if (w.mode == .mxfp8 and !exactScales(scales orelse return false, w.n, w.k)) return false;
        if (w.mode == .fp4) {
            // Plain .fp4 runs exclusively on native NVFP4 cuBLASLt (no BF16 unpack fallback); verify plan + cache first.
            if (w.n % 8 == 0) _ = t.planNvfp4(s, t.min_rows, w.n, k, .bf16) catch return false;
            _ = t.planNvfp4(s, t.min_rows, w.n, k, .f32) catch return false;
            if ((try t.getOrCacheNvfp4(s, w)) == null) return false;
        }
        if (w.n % 8 == 0) try t.run(s, x, k, t.min_rows, w, y, .bf16);
        try t.run(s, x, k, t.min_rows, w, y, .f32);
        t.act_cache.valid = false;
        t.prequant.clearAll();
        if (w.n == 2048 and w.k == 4096) {
            t.out_proj_prepared += 1;
            const is_cached_mx8 = !t.useNvfp4(t.min_rows, w) and t.useMx8(t.min_rows, w) and t.cached_mx8.contains(w.codes);
            if (!is_cached_mx8) t.out_proj_all_mx8 = false;
        }
        try t.marked.put(t.gpa, w.codes, {});
        return true;
    }

    /// Output-aware eligibility: `.f32` outputs require n % 4 == 0 (16B aligned), `.bf16` requires n % 8 == 0.
    pub fn takesOut(t: *Thor, s: Stream, m: usize, w: qmmf.Weight, ldx: usize, out: qmmf.Out) bool {
        if (out == .bf16 and w.n % 8 != 0) return false;
        return t.takes(s, m, w, ldx);
    }

    /// The calls this lane takes: enough rows on a prepared weight, aligned rows, and the one stream the scratch
    /// belongs to (another stream's calls stay on qmmf.cu, said once).
    pub fn takes(t: *Thor, s: Stream, m: usize, w: qmmf.Weight, ldx: usize) bool {
        if (m < t.min_rows or !t.marked.contains(w.codes)) return false;
        if (w.mode == .fp4 and (!t.useNvfp4(m, w) or !t.cached_nvfp4.contains(w.codes))) return false;
        if (ldx < w.k or ldx % 8 != 0) return false;
        const h: u64 = if (s.handle) |p| @intFromPtr(p) else 0;
        if (t.stream == null) t.stream = h;
        if (t.stream.? == h) return true;
        if (!t.warned) std.log.warn("thor lane: a second stream; its prompt rows stay on qmmf.cu", .{});
        t.warned = true;
        return false;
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
        if (t.cached_nvfp4.get(w.codes)) |c| return c;
        const wb = Nvfp4Layout.weightBytes(w.n, w.k);
        if (t.max_cache_bytes == 0 or wb.total > t.max_cache_bytes -| t.cache_bytes) return null;
        var buf = DeviceBuffer.alloc(t.d, wb.total) catch return null;
        errdefer buf.free();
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
        const entry: CachedNvfp4 = .{ .buf = buf, .sf_off = wb.sf_off, .w_inv_gs = w_inv_gs };
        try t.cached_nvfp4.put(t.gpa, w.codes, entry);
        t.cache_bytes += wb.total;
        return entry;
    }

    fn getOrCacheMx8(t: *Thor, s: Stream, w: qmmf.Weight) !?CachedMx8 {
        if (t.cached_mx8.get(w.codes)) |c| return c;
        const wb = Mx8Layout.weightBytes(w.n, w.k);
        if (t.max_cache_bytes == 0 or wb.total > t.max_cache_bytes -| t.cache_bytes) return null;
        var buf = DeviceBuffer.alloc(t.d, wb.total) catch return null;
        errdefer buf.free();
        try t.repackMx8(s, w, buf.ptr, buf.ptr + wb.sf_off);
        const entry: CachedMx8 = .{ .buf = buf, .sf_off = wb.sf_off };
        try t.cached_mx8.put(t.gpa, w.codes, entry);
        t.cache_bytes += wb.total;
        return entry;
    }

    /// y [m, n] (bf16 or fp32) = x [m, k] (rows `ldx` apart) times w, fp32 sums times w.scale, one rounding.
    pub fn run(t: *Thor, s: Stream, x: u64, ldx: usize, m: usize, w: qmmf.Weight, y: u64, out: qmmf.Out) !void {
        const stream_h = streamHandle(s);
        if (t.useNvfp4(m, w)) {
            if (t.planNvfp4(s, m, w.n, w.k, out)) |p| {
                if (try t.getOrCacheNvfp4(s, w)) |cw| {
                    const lay = Nvfp4Layout.actOnly(m, w.k);
                    const w_q = cw.buf.ptr;
                    const w_sf = cw.buf.ptr + cw.sf_off;
                    const act_kind: ActKind = if (w.mode == .fp4) .nvfp4_plain else .nvfp4_rht4;
                    var x_q: u64 = 0;
                    var x_sf: u64 = 0;
                    if (t.prequant.consumeSlice(stream_h, x, ldx, m, w.k, act_kind)) |hit| {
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
                        if (t.act_cache_on and t.act_cache.matches(x, y, w.codes, ldx, m, w.n, w.k, x_q, x_sf, act_kind)) {
                            t.act_cache.valid = false;
                        } else {
                            if (w.mode == .fp4) {
                                try t.quantFp4Nvfp4(s, x, ldx, m, w.k, x_q, x_sf, nvfp4_act_gs);
                            } else {
                                try t.quantRht4Nvfp4(s, x, ldx, m, w.k, x_q, x_sf, nvfp4_act_gs);
                            }
                            t.act_cache = .{ .valid = t.act_cache_on, .x = x, .y = y, .w_codes = w.codes, .ldx = ldx, .m = m, .n = w.n, .k = w.k, .x_q = x_q, .x_sf = x_sf, .kind = act_kind };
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
            if (t.planMx8(s, m, w.n, w.k, out)) |p| {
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
                        if (t.prequant.consumeSlice(stream_h, x, ldx, m, w.k, .mx8)) |hit| {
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
                    } else if (!weight_in_scratch and t.act_cache_on and t.act_cache.matches(x, y, w.codes, ldx, m, w.n, w.k, x_q, x_sf, .mx8)) {
                        t.act_cache.valid = false;
                    } else {
                        try t.quantMx8(s, x, ldx, m, w.k, x_q, x_sf);
                        t.act_cache = .{ .valid = t.act_cache_on and !weight_in_scratch, .x = x, .y = y, .w_codes = w.codes, .ldx = ldx, .m = m, .n = w.n, .k = w.k, .x_q = x_q, .x_sf = x_sf, .kind = .mx8 };
                    }
                    try t.lt.check(t.lt.api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_a_scale_pointer, &w_sf, @sizeOf(u64)), "set a scale ptr(mx8)");
                    try t.lt.check(t.lt.api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_b_scale_pointer, &x_sf, @sizeOf(u64)), "set b scale ptr(mx8)");
                    const zero: f32 = 0;
                    try t.lt.check(t.lt.api.cublasLtMatmul(t.handle, p.desc, &w.scale, w_q, p.a, x_q, p.b, &zero, y, p.c, y, p.c, &p.algo, t.workspace.ptr, workspace_bytes, s.handle), "cublasLtMatmul(mx8)");
                    return;
                }
            } else |_| {}
        }
        t.act_cache.valid = false;
        t.prequant.clearAll();
        const p = try t.plan(s, m, w.n, w.k, ldx, out);
        try t.unpack(s, w);
        const zero: f32 = 0;
        try t.lt.check(t.lt.api.cublasLtMatmul(t.handle, p.desc, &w.scale, t.scratch.ptr, p.a, x, p.b, &zero, y, p.c, y, p.c, &p.algo, t.workspace.ptr, workspace_bytes, s.handle), "cublasLtMatmul");
    }

    /// Acquire a disjoint bank in thor_lane's scratch for an upstream fused epilogue kernel (F1 DSA, F2 GDN, F3 HC).
    pub fn tryAcquireScratch(t: *Thor, s: Stream, m: usize, k: usize, kind: ActKind) ?ScratchSlice {
        if (m < t.min_rows or k % 64 != 0) return null;
        const h = streamHandle(s);
        if (t.stream != null and t.stream.? != h) return null;
        if (t.stream == null) t.stream = h;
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
        if (t.useNvfp4(m, w) and t.cached_nvfp4.contains(w.codes)) {
            return if (w.mode == .fp4) .nvfp4_plain else .nvfp4_rht4;
        }
        if (w.mode != .fp4 and t.useMx8(m, w) and t.cached_mx8.contains(w.codes)) return .mx8;
        return null;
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
        if (t.useNvfp4(m, w_down) and t.cached_nvfp4.contains(w_down.codes)) {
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
        if (!t.autotune_on or n_cand <= 1 or ab_total_bytes > scratch_bytes) {
            return found[fallback_idx].algo;
        }

        const elem_bytes: usize = if (out == .f32) 4 else 2;
        const y_bytes: usize = @as(usize, autotune_rows) * n * elem_bytes;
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

        for (0..n_cand) |i| {
            if (found[i].state != 0 or found[i].workspace_size > workspace_bytes) continue;
            var chk_min: lt_.Heuristic = undefined;
            const st_min = api.cublasLtMatmulAlgoCheck(t.handle, p_min.desc, p_min.a, p_min.b, p_min.c, p_min.c, &found[i].algo, &chk_min);
            if (st_min != 0 or chk_min.state != 0 or chk_min.workspace_size > workspace_bytes) continue;

            // 1 warmup + 2 timed launches at M=16384 (~1-2 ms total per candidate, cached once per unique shape).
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
            if (i == fallback_idx) h0_ms = ms;
            if (ms > 0.0 and ms < best_ms) {
                best_ms = ms;
                best_idx = i;
            }
        }
        if (best_idx != fallback_idx and std.math.isFinite(h0_ms) and std.math.isFinite(best_ms)) {
            std.log.info("thor lane autotune ({s}, M={d}, N={d}, K={d}, {s}): algo #{d} ({d:.3} ms) beat #{d} ({d:.3} ms, {d:.2}x)", .{
                @tagName(kind),
                autotune_rows,
                n,
                k,
                @tagName(out),
                best_idx,
                best_ms,
                fallback_idx,
                h0_ms,
                h0_ms / best_ms,
            });
        }
        return found[best_idx].algo;
    }

    fn planNvfp4(t: *Thor, s: Stream, m: usize, n: usize, k: usize, out: qmmf.Out) !*const Plan {
        const key: Key = .{ .m = m, .n = n, .k = k, .ld = k, .out = @intFromEnum(out), .kind = .nvfp4 };
        if (t.plans.getPtr(key)) |p| return p;
        const algo = try t.algoForNvfp4(s, n, k, out);
        var p = try t.makeNvfp4(m, n, k, out, t.scratch.ptr, t.scratch.ptr);
        errdefer p.deinit(t.lt.api);
        var checked: lt_.Heuristic = undefined;
        const st = t.lt.api.cublasLtMatmulAlgoCheck(t.handle, p.desc, p.a, p.b, p.c, p.c, &algo, &checked);
        if (st != 0 or checked.state != 0 or checked.workspace_size > workspace_bytes) {
            return error.NoAlgorithm;
        }
        p.algo = algo;
        p.ws = checked.workspace_size;
        try t.plans.put(t.gpa, key, p);
        return t.plans.getPtr(key).?;
    }

    fn algoForNvfp4(t: *Thor, s: Stream, n: usize, k: usize, out: qmmf.Out) !lt_.Algo {
        const key: Key = .{ .m = 0, .n = n, .k = k, .ld = k, .out = @intFromEnum(out), .kind = .nvfp4 };
        if (t.algos.get(key)) |a| return a;
        const api = t.lt.api;
        const probe_m: u64 = if (t.autotune_on) autotune_rows else canonical_rows;
        const lay = Nvfp4Layout.of(@intCast(probe_m), n, k);
        const w_ptr = t.scratch.ptr + lay.w_q;
        const w_sf = t.scratch.ptr + lay.w_sf;
        const x_ptr = t.scratch.ptr + lay.x_q;
        const x_sf = t.scratch.ptr + lay.x_sf;
        var p = try t.makeNvfp4(probe_m, n, k, out, w_sf, x_sf);
        defer p.deinit(api);
        var p_min = try t.makeNvfp4(t.min_rows, n, k, out, w_sf, x_sf);
        defer p_min.deinit(api);
        const algo = try t.selectBestAlgo(s, &p, &p_min, .nvfp4, n, k, out, w_ptr, x_ptr, w_sf, x_sf, lay.x_q - lay.w_sf, lay.total - lay.x_sf, 0x38, lay.total);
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

    fn planMx8(t: *Thor, s: Stream, m: usize, n: usize, k: usize, out: qmmf.Out) !*const Plan {
        const key: Key = .{ .m = m, .n = n, .k = k, .ld = k, .out = @intFromEnum(out), .kind = .mx8 };
        if (t.plans.getPtr(key)) |p| return p;
        const algo = try t.algoForMx8(s, n, k, out);
        var p = try t.makeMx8(m, n, k, out, t.scratch.ptr, t.scratch.ptr);
        errdefer p.deinit(t.lt.api);
        var checked: lt_.Heuristic = undefined;
        const st = t.lt.api.cublasLtMatmulAlgoCheck(t.handle, p.desc, p.a, p.b, p.c, p.c, &algo, &checked);
        if (st != 0 or checked.state != 0 or checked.workspace_size > workspace_bytes) {
            return error.NoAlgorithm;
        }
        p.algo = algo;
        p.ws = checked.workspace_size;
        try t.plans.put(t.gpa, key, p);
        return t.plans.getPtr(key).?;
    }

    fn algoForMx8(t: *Thor, s: Stream, n: usize, k: usize, out: qmmf.Out) !lt_.Algo {
        const key: Key = .{ .m = 0, .n = n, .k = k, .ld = k, .out = @intFromEnum(out), .kind = .mx8 };
        if (t.algos.get(key)) |a| return a;
        const api = t.lt.api;
        const probe_m: u64 = if (t.autotune_on) autotune_rows else canonical_rows;
        const lay = Mx8Layout.of(@intCast(probe_m), n, k);
        const w_ptr = t.scratch.ptr + lay.w_q;
        const w_sf = t.scratch.ptr + lay.w_sf;
        const x_ptr = t.scratch.ptr + lay.x_q;
        const x_sf = t.scratch.ptr + lay.x_sf;
        var p = try t.makeMx8(probe_m, n, k, out, w_sf, x_sf);
        defer p.deinit(api);
        var p_min = try t.makeMx8(t.min_rows, n, k, out, w_sf, x_sf);
        defer p_min.deinit(api);
        const algo = try t.selectBestAlgo(s, &p, &p_min, .mx8, n, k, out, w_ptr, x_ptr, w_sf, x_sf, lay.x_q - lay.w_sf, lay.total - lay.x_sf, 0x7F, lay.total);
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

    fn plan(t: *Thor, s: Stream, m: usize, n: usize, k: usize, ldx: usize, out: qmmf.Out) !*const Plan {
        const key: Key = .{ .m = m, .n = n, .k = k, .ld = ldx, .out = @intFromEnum(out) };
        if (t.plans.getPtr(key)) |p| return p;
        const algo = try t.algoFor(s, n, k, ldx, out);
        var p = try t.make(m, n, k, ldx, out);
        errdefer p.deinit(t.lt.api);
        var checked: lt_.Heuristic = undefined;
        const st = t.lt.api.cublasLtMatmulAlgoCheck(t.handle, p.desc, p.a, p.b, p.c, p.c, &algo, &checked);
        if (st != 0 or checked.state != 0 or checked.workspace_size > workspace_bytes) {
            std.log.err("thor lane: the ({d}, {d}, {d}) algorithm does not run {d} rows ({d}/{d})", .{ n, k, ldx, m, st, checked.state });
            return error.NoAlgorithm;
        }
        p.algo = algo;
        p.ws = checked.workspace_size;
        try t.plans.put(t.gpa, key, p);
        return t.plans.getPtr(key).?;
    }

    /// Top-16 autotuned (TF_THOR_LANE_AUTOTUNE=1, M=16384) or first heuristic (M=8192) for (n, k, ldx, out), cached once.
    fn algoFor(t: *Thor, s: Stream, n: usize, k: usize, ldx: usize, out: qmmf.Out) !lt_.Algo {
        const key: Key = .{ .m = 0, .n = n, .k = k, .ld = ldx, .out = @intFromEnum(out) };
        if (t.algos.get(key)) |a| return a;
        const api = t.lt.api;
        const probe_m: u64 = if (t.autotune_on) autotune_rows else canonical_rows;
        var p = try t.make(probe_m, n, k, ldx, out);
        defer p.deinit(api);
        var p_min = try t.make(t.min_rows, n, k, ldx, out);
        defer p_min.deinit(api);
        const w_bytes = up256(n * k * 2);
        const x_bytes = up256(@as(usize, @intCast(probe_m)) * ldx * 2);
        const algo = try t.selectBestAlgo(s, &p, &p_min, .bf16, n, k, out, t.scratch.ptr, t.scratch.ptr + w_bytes, 0, 0, 0, 0, 0, w_bytes + x_bytes);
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
};

/// Cross-module zero-copy scratch acquisition for fused MXFP8 `out_proj`/`o_proj` epilogues (DSA F1 & GDN F2).
pub fn tryAcquireOutProjMxfp8(s: Stream, m: usize, k: usize) ?ScratchSlice {
    if (k != 4096) return null;
    const t = active_thor.load(.acquire) orelse return null;
    if (!t.f1_epiq_on or t.out_proj_prepared == 0 or !t.out_proj_all_mx8) return null;
    return t.tryAcquireScratch(s, m, k, .mx8);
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

/// Cross-module sibling-pair acquisition that also reserves its scratch bank while an interleaved producer (e.g. Sub-Layer A) runs.
pub fn reserveWeightPairQuantGlobal(s: Stream, m: usize, w0: qmmf.Weight, w1: qmmf.Weight) ?WeightQuantSlice {
    const t = active_thor.load(.acquire) orelse return null;
    const res = t.tryAcquireForWeightPair(s, m, w0, w1) orelse return null;
    t.prequant.reserveRange(res.slice.scratch_lo, res.slice.scratch_hi);
    return res;
}

pub fn clearReservedGlobal() void {
    const t = active_thor.load(.acquire) orelse return;
    t.prequant.clearReserved();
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
    // Sibling activation cache matches shared_gate -> shared_up, refuses same-y / different-n / plain-vs-rht4 reuse.
    const ac: ActCache = .{ .valid = true, .x = 0x1000, .y = 0x2000, .w_codes = 0x3000, .ldx = 2048, .m = 16384, .n = 512, .k = 2048, .x_q = 0x4000, .x_sf = 0x5000, .kind = .mx8 };
    try std.testing.expect(ac.matches(0x1000, 0x2800, 0x3800, 2048, 16384, 512, 2048, 0x4000, 0x5000, .mx8));
    try std.testing.expect(!ac.matches(0x1000, 0x2000, 0x3800, 2048, 16384, 512, 2048, 0x4000, 0x5000, .mx8));
    try std.testing.expect(!ac.matches(0x1000, 0x2800, 0x3800, 2048, 16384, 12352, 2048, 0x4000, 0x5000, .mx8));
    try std.testing.expect(!ac.matches(0x1000, 0x2800, 0x3000, 2048, 16384, 512, 2048, 0x4000, 0x5000, .mx8));
    const ac_fp4: ActCache = .{ .valid = true, .x = 0x1000, .y = 0x2000, .w_codes = 0x3000, .ldx = 2048, .m = 32768, .n = 512, .k = 2048, .x_q = 0x4000, .x_sf = 0x5000, .kind = .nvfp4_plain };
    try std.testing.expect(ac_fp4.matches(0x1000, 0x2800, 0x3800, 2048, 32768, 512, 2048, 0x4000, 0x5000, .nvfp4_plain));
    try std.testing.expect(!ac_fp4.matches(0x1000, 0x2800, 0x3800, 2048, 32768, 512, 2048, 0x4000, 0x5000, .nvfp4_rht4));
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

    // Seam 3: Reserved bank protection (Sub-Layer A when F1/F2 did NOT publish Bank 0):
    // Bank 0 reserved for `upmix_256_dual` -> interleaved `tl.run(640x4096)` allocates strictly disjoint high offset!
    const res_off = pool.findDisjointOffset(lay_mlp.total, scratch_bytes).?;
    try std.testing.expectEqual(@as(usize, 0), res_off);
    pool.reserveRange(res_off, res_off + lay_mlp.total);
    const strip_out = Mx8Layout.actOnly(640, 4096);
    const tmp_off = pool.findDisjointOffset(strip_out.total, scratch_bytes).?;
    try std.testing.expect(tmp_off >= res_off + lay_mlp.total);
    try std.testing.expect(tmp_off + strip_out.total <= scratch_bytes);
    pool.publish(.{
        .valid = true,
        .stream = 0x11,
        .x = 0x6000_0000,
        .ldx = 2048,
        .m = 32768,
        .k = 2048,
        .x_q = base_scratch + res_off + lay_mlp.x_q,
        .x_sf = base_scratch + res_off + lay_mlp.x_sf,
        .kind = .nvfp4_rht4,
        .uses_remaining = 2,
        .rows_budget = 65536,
        .scratch_lo = res_off,
        .scratch_hi = res_off + lay_mlp.total,
    });
    try std.testing.expectEqual(@as(usize, 0), pool.reserved_hi);
}
