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
/// Strip height override for M1 direct-RINV pipeline (default 640 rows = 10 MiB H_strip, 20 CTAs down + 40 CTAs upmix; =0 disables).
pub const wb_strip_env = "TF_THOR_HC_WB_STRIP";
/// v13 Track F3 master toggle (default ON under TF_THOR_V13=1 / TF_THOR_V13_F3_HC=1).
pub const v13_f3_env = "TF_THOR_V13_F3_HC";
/// v13 Track F3 upmix_256 fused activation quant emit override: auto (default under V13), bf16, rht4, dual_rht4, mx8, dual_mx8.
pub const v13_upmix_quant_env = "TF_THOR_V13_F3_UPMIX_QUANT";
/// v13 Track F3 Sub-Layer B MoE writeback consumer mode: y16 (default), y8 (opt-in F3-B zero-atomic MXFP8).
pub const v13_moe_mode_env = "TF_THOR_V13_F3_MOE_MODE";
/// v13 Track F3 Sub-Layer A L2-coupled out_proj -> part_ring -> wb_slices -> mlp_hc toggle (default ON under V13-F3).
pub const v13_sublayer_a_env = "TF_THOR_V13_F3_SUBLAYER_A";
/// Legacy standalone strip tiling disabled by default (use M1 or TF_THOR_HC_STRIP_FUSE=1).
pub const default_strip_rows: usize = 0;
/// 20 SMs x 64 rows x 16 KiB = 20.0 MiB H_strip (< 32 MiB Thor L2), 1 exact wave of wb_down64 + 8 exact waves of upmix_128.
pub const default_strip_fuse_rows: usize = 1280;
/// M1 L2-resident strip height: 640 rows = 10.0 MiB H_strip (20 CTAs down_64_s2 = 1.0 SM wave, 40 CTAs upmix_256 = 1.0 2/SM wave!).
pub const default_pingpong_rows: usize = 640;
/// Fixed NVFP4 activation global scale matching thor_lane.zig (W4_ACT_GS = 4.0).
pub const nvfp4_act_gs: f32 = 4.0;
/// Sub-Layer A L2-pinned part_ring slot (640 x 2048 BF16 = 2.5 MiB; merged tail up to 1280 rows = 5.0 MiB/slot, 2 slots = 10.0 MiB <= 20 MiB L2 window).
pub const sublayer_a_part_strip_bytes: usize = default_pingpong_rows * wt.dims * 2;
pub const sublayer_a_part_slot_bytes: usize = 2 * sublayer_a_part_strip_bytes;

pub const Slots = enum { bf16, fp32 };
pub const UpmixEmit = enum(u3) { bf16 = 0, rht4 = 1, dual_rht4 = 2, mx8 = 3, dual_mx8 = 4 };
pub const MoeMode = enum(u1) { y16 = 0, y8 = 1 };

pub const QuantOut = struct {
    mode: UpmixEmit = .bf16,
    out_q: u64 = 0,
    out_sf: u64 = 0,
    act_gs: f32 = nvfp4_act_gs,
};

/// Master V13 toggle helper: specific env wins if set; else falls back to `TF_THOR_V13=1`.
pub fn v13MasterFlag(specific: ?[]const u8, master: ?[]const u8) bool {
    if (specific) |s| return !std.mem.eql(u8, s, "0") and !std.ascii.eqlIgnoreCase(s, "false") and !std.ascii.eqlIgnoreCase(s, "off");
    return optIn(master);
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

/// Parse `TF_THOR_V13_F3_MOE_MODE`: y16 unless explicitly set; refuses invalid values.
pub fn moeModeFrom(value: ?[]const u8) !MoeMode {
    const v = value orelse return .y16;
    return std.meta.stringToEnum(MoeMode, v) orelse error.BadThorHcMoeMode;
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

/// Strip rows for M1 2-stream ping-pong from `TF_THOR_HC_WB_STRIP`: default 512; 0 disables; rounded down to 128-row tile multiple (>= 256).
pub fn pingPongRowsFrom(value: ?[]const u8) usize {
    const s = value orelse return default_pingpong_rows;
    const raw = std.fmt.parseInt(usize, s, 10) catch return default_pingpong_rows;
    if (raw == 0) return 0;
    return @max(@as(usize, 256), raw & ~@as(usize, 127));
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
pub const down_mx8_64_s2_smem: u32 = 4 * 27648 + 4 * 256 + 13 * 8 + 8;
pub const down_mx8_32_threads: u32 = 224;
pub const down_mx8_32_s2_smem: u32 = 4 * 23552 + 4 * 256 + 13 * 8 + 8;
pub const wb_down64_threads: u32 = 512;
pub const wb_down64_smem: u32 = 4 * 33792 + 4 * 256 + 64 * 16 + 13 * 8 + 8;
pub const up_threads = 320;
pub const up_smem: u32 = 2 * 49152 + 7 * 8 + 8;
pub const up256_smem: u32 = 2 * 49152 + 16384 + 11 * 8 + 8;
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

/// The tiled act rows of a `rows`-row call: [row tiles][5][128 x 64] bf16.
pub fn actBytes(rows: usize) usize {
    return (rows + 127) / 128 * 128 * wt.low * 2;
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

    fn make(stream: cuda.Stream, wb: WbMode, lean: bool, qout: QuantOut, h: u64, scale: u64, wd: u64, wu: u64, n_down: usize, inj_out: u64, mixed: u64, xsm: u64, act_base: u64, rows: usize, step: usize) GraphKey {
        const st_h: u64 = if (stream.handle) |p| @intFromPtr(p) else 0;
        var wb_tag: u8 = 0;
        var flags: u8 = (if (n_down > wt.low) @as(u8, 4) else 0) |
            (@as(u8, @intFromEnum(qout.mode)) << 4);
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
                wb_tag = 3;
                if (ms.sh_bf16 and ms.sh != 0) flags |= 2;
                a0 = ms.inj_in;
                a1 = ms.moe_f32;
                a2 = ms.wts;
                a3 = ms.sh;
            },
            .moe8 => |m8| {
                wb_tag = 4;
                if (m8.sh_bf16 and m8.sh != 0) flags |= 2;
                world = @intCast(m8.y8_row_slots);
                a0 = m8.inj_in;
                a1 = m8.y8_codes;
                a2 = m8.y8_scales ^ (m8.wts << 1);
                a3 = m8.sh ^ (@as(u64, @intCast(m8.y8_stride_b)) << 32) ^ @as(u64, @intCast(m8.y8_sf_stride_b));
            },
        }
        return .{
            .stream = st_h,
            .wb_tag = wb_tag,
            .flags = flags,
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
    ev_start: cuda.Event,
    ev_end: cuda.Event,
    ev_wb: [2]cuda.Event,
    ev_hc: [2]cuda.Event,

    fn deinit(s: *State) void {
        var git = s.graphs.valueIterator();
        while (git.next()) |exec| exec.deinit();
        s.graphs.deinit(s.gpa);
        s.hc_stream.deinit();
        s.ev_start.deinit();
        s.ev_end.deinit();
        for (&s.ev_wb) |*e| e.deinit();
        for (&s.ev_hc) |*e| e.deinit();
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

pub const WbMode = union(enum) {
    mode0,
    slices: struct { br: u64, inj_in: u64, rs: usize, world: usize, zero: bool, br_bf16: bool },
    moe16: struct { inj_in: u64, y: u64, wts: u64, sh: u64, sh_bf16: bool },
    moe_sum: struct { inj_in: u64, moe_f32: u64, wts: u64, sh: u64, sh_bf16: bool },
    moe8: struct {
        inj_in: u64,
        y8_codes: u64,
        y8_scales: u64,
        wts: u64,
        sh: u64,
        sh_bf16: bool,
        y8_row_slots: usize = wt.slots,
        y8_stride_b: usize = wt.dims,
        y8_sf_stride_b: usize = wt.dims / 32,
    },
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
    down_mx8_32_s2_rinv: ?cuda.Function = null,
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
    wb_mode0_rinv: ?cuda.Function = null,
    wb_slices_rinv: ?cuda.Function = null,
    wb_slices_bf16_rinv: ?cuda.Function = null,
    wb_moe16_rinv: ?cuda.Function = null,
    wb_moe16_shbf16_rinv: ?cuda.Function = null,
    wb_moe_sum_rinv: ?cuda.Function = null,
    wb_moe_sum_shbf16_rinv: ?cuda.Function = null,
    wb_moe8_rinv: ?cuda.Function = null,
    wb_moe8_shbf16_rinv: ?cuda.Function = null,
    y16_to_y8: ?cuda.Function = null,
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
    /// Capture & replay 2-stream ping-pong via CUDA Graph (`GRAPH2 S=640 M64_S2+U256`; TF_THOR_HC_GRAPH=0 disables).
    graph2: bool = false,
    /// Strip height for M1 pipeline (default 640 rows = 10 MiB H_strip; override via TF_THOR_HC_WB_STRIP).
    pingpong_rows: usize = default_pingpong_rows,
    /// 100% lossless BF16 BR (s.part) & SH (s.shared_out) on 1-rank prompt (default ON on 35B d8; TF_THOR_HC_BF16_BR=0 disables).
    bf16_br: bool = false,
    /// Use 516 TF MXFP8 down kernel on non-BF16 (mxfp8/rht4) weights.
    fp8_down: bool = true,
    /// Use CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW to pin H_strip in L2 (default ON with strip_fuse unless TF_THOR_HC_L2_PIN=0).
    l2_pin: bool = false,
    /// v13 Track F3 master enable (default ON under TF_THOR_V13=1 / TF_THOR_V13_F3_HC=1).
    v13_f3: bool = false,
    /// v13 Track F3 upmix_256 fused activation quant emit override (null = auto per downstream weight under v13_f3).
    v13_upmix_emit: ?UpmixEmit = null,
    /// v13 Track F3 Sub-Layer B MoE writeback consumer mode (y16 default, y8 opt-in via TF_THOR_V13_MOE_Y8=1).
    v13_moe_mode: MoeMode = .y16,
    /// v13 Track F3 Sub-Layer A L2-coupled strip toggle (default ON under v13_f3 unless TF_THOR_V13_F3_SUBLAYER_A=0).
    v13_sublayer_a: bool = false,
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
        var down_mx8_32_s2_rinv: ?cuda.Function = null;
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
        var wb_mode0_rinv: ?cuda.Function = null;
        var wb_slices_rinv: ?cuda.Function = null;
        var wb_slices_bf16_rinv: ?cuda.Function = null;
        var wb_moe16_rinv: ?cuda.Function = null;
        var wb_moe16_shbf16_rinv: ?cuda.Function = null;
        var wb_moe_sum_rinv: ?cuda.Function = null;
        var wb_moe_sum_shbf16_rinv: ?cuda.Function = null;
        var wb_moe8_rinv: ?cuda.Function = null;
        var wb_moe8_shbf16_rinv: ?cuda.Function = null;
        var y16_to_y8: ?cuda.Function = null;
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
        const graph2_req = is_d8 and two_stream_req and wanted(if (std.c.getenv(graph_env)) |v| std.mem.span(v) else null);
        const pingpong_rows = if (is_d8) pingPongRowsFrom(if (std.c.getenv(wb_strip_env)) |v| std.mem.span(v) else null) else 0;
        const bf16_br_req = is_d8 and wanted(if (std.c.getenv(bf16_br_env)) |v| std.mem.span(v) else null);
        const v13_master_val = if (std.c.getenv("TF_THOR_V13")) |v| std.mem.span(v) else null;
        const v13_f3_req = is_d8 and v13MasterFlag(if (std.c.getenv(v13_f3_env)) |v| std.mem.span(v) else null, v13_master_val);
        const upmix_quant_raw = if (std.c.getenv(v13_upmix_quant_env)) |v| std.mem.span(v) else null;
        const v13_upmix_emit: ?UpmixEmit = if (is_d8 and upmix_quant_raw != null) try upmixEmitFrom(upmix_quant_raw) else null;
        const moe_y8_opt = is_d8 and optIn(if (std.c.getenv("TF_THOR_V13_MOE_Y8")) |v| std.mem.span(v) else null);
        const moe_mode_raw = if (std.c.getenv(v13_moe_mode_env)) |v| std.mem.span(v) else null;
        const v13_moe_mode: MoeMode = if (!is_d8) .y16 else if (moe_mode_raw != null) try moeModeFrom(moe_mode_raw) else if (moe_y8_opt) .y8 else .y16;
        const sublayer_a_raw = if (std.c.getenv(v13_sublayer_a_env)) |v| std.mem.span(v) else null;
        const v13_sublayer_a_req = is_d8 and (if (sublayer_a_raw != null) optIn(sublayer_a_raw) else v13_f3_req);
        var strip_fuse = false;
        const strip_fuse_rows: usize = if (strip_rows > 0) strip_rows else default_strip_fuse_rows;
        var pingpong = false;
        var bf16_br = false;
        var l2_pin = false;
        var v13_sublayer_a = false;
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
            if (mod.function("tf_thor_hc_down_d8_mx8_32_s2_rinv")) |f| {
                f.allowDynamicShared(down_mx8_32_s2_smem) catch {};
                down_mx8_32_s2_rinv = f;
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
            wb_mode0_rinv = mod.function("tf_thor_hc_wb_mode0_rinv_d8") catch null;
            wb_slices_rinv = mod.function("tf_thor_hc_wb_slices_rinv_d8") catch null;
            wb_slices_bf16_rinv = mod.function("tf_thor_hc_wb_slices_bf16_rinv_d8") catch null;
            wb_moe16_rinv = mod.function("tf_thor_hc_wb_moe16_rinv_d8") catch null;
            wb_moe16_shbf16_rinv = mod.function("tf_thor_hc_wb_moe16_shbf16_rinv_d8") catch null;
            wb_moe_sum_rinv = mod.function("tf_thor_hc_wb_moe_sum_rinv_d8") catch null;
            wb_moe_sum_shbf16_rinv = mod.function("tf_thor_hc_wb_moe_sum_shbf16_rinv_d8") catch null;
            wb_moe8_rinv = mod.function("tf_thor_hc_wb_moe8_rinv_d8") catch null;
            wb_moe8_shbf16_rinv = mod.function("tf_thor_hc_wb_moe8_shbf16_rinv_d8") catch null;
            y16_to_y8 = mod.function("tf_thor_hc_y16_to_y8_d8") catch null;
            sh16_scatter = mod.function("tf_thor_hc_sh16_scatter_d8") catch null;
            tile_mx8_fp8 = mod.function("tf_thor_hc_tile_d8_mx8_fp8") catch null;
            tile_rht4_fp8 = mod.function("tf_thor_hc_tile_d8_rht4_fp8") catch null;
            strip_fuse = strip_fuse_req and fp8_down and wb_down64_mode0 != null and wb_down64_slices != null and wb_down64_moe16 != null;
            pingpong = pingpong_req and pingpong_rows > 0 and !strip_fuse and fp8_down and
                (down_mx8_64_s2_rinv != null or down_mx8_64_rinv != null) and
                wb_mode0_rinv != null and
                wb_slices_rinv != null and wb_slices_bf16_rinv != null and
                wb_moe16_rinv != null and wb_moe16_shbf16_rinv != null and
                wb_moe_sum_rinv != null and wb_moe_sum_shbf16_rinv != null;
            v13_sublayer_a = v13_sublayer_a_req and pingpong and two_stream_req and wb_slices_bf16_rinv != null;
            bf16_br = bf16_br_req and wb_slices_bf16 != null and wb_moe16_shbf16 != null and wb_moe_shbf16 != null and sh16_scatter != null and
                (wb_moe_sum == null or wb_moe_sum_shbf16 != null) and
                (!strip_fuse or (wb_down64_slices_bf16 != null and wb_down64_moe16_shbf16 != null));
            const l2_pin_env_val = if (std.c.getenv(l2_pin_env)) |v| std.mem.span(v) else null;
            l2_pin = if (strip_fuse or v13_sublayer_a)
                wanted(l2_pin_env_val)
            else
                optIn(l2_pin_env_val);
            const gpa = std.heap.c_allocator;
            const st = try gpa.create(State);
            errdefer gpa.destroy(st);
            var hc_stream = try cuda.Stream.init(d, true);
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
                .ev_start = ev_start,
                .ev_end = ev_end,
                .ev_wb = .{ ev_wb0, ev_wb1 },
                .ev_hc = .{ ev_hc0, ev_hc1 },
            };
            state = st;
            std.log.info("thor hc (d8): m1={} ({d} rows, 2strm={}, graph2={}, up256={}), v13_f3={} (m64_s2+up256q, up_emit={s}, moe={s}, subA={}), strip_fuse={} ({d} rows), bf16_br={}, cache={}, l2_pin_win={d} MiB", .{
                pingpong,
                pingpong_rows,
                two_stream_req,
                graph2_req,
                upmix_256 != null,
                v13_f3_req,
                if (v13_upmix_emit) |e| @tagName(e) else if (v13_f3_req) "auto" else "bf16",
                @tagName(v13_moe_mode),
                v13_sublayer_a,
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
            .down_mx8_32_s2_rinv = down_mx8_32_s2_rinv,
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
            .wb_mode0_rinv = wb_mode0_rinv,
            .wb_slices_rinv = wb_slices_rinv,
            .wb_slices_bf16_rinv = wb_slices_bf16_rinv,
            .wb_moe16_rinv = wb_moe16_rinv,
            .wb_moe16_shbf16_rinv = wb_moe16_shbf16_rinv,
            .wb_moe_sum_rinv = wb_moe_sum_rinv,
            .wb_moe_sum_shbf16_rinv = wb_moe_sum_shbf16_rinv,
            .wb_moe8_rinv = wb_moe8_rinv,
            .wb_moe8_shbf16_rinv = wb_moe8_shbf16_rinv,
            .y16_to_y8 = y16_to_y8,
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
            .v13_moe_mode = v13_moe_mode,
            .v13_sublayer_a = v13_sublayer_a,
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

    /// Fused MoE-sum writeback for `rows` rows (pairs with down_w4a4_sum_dyn eliminating 86 GB y16 bounce):
    /// streams pre-summed routed moe_f32 [rows, dims] + optional shared [rows, dims] (bf16 when sh_bf16, else fp32),
    /// applies exact single Mode-2 BF16 rounding, updates H with L2::evict_last, and writes PSS.
    pub fn writebackMoeSum(t: ThorHc, stream: cuda.Stream, h: u64, pss: u64, inj: u64, moe_f32: u64, wts: u64, shared: u64, rows: usize, sh_bf16: bool) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        for ([_]u64{ h, h, pss, inj, moe_f32, wts }) |v| a.add(v);
        a.add(@as(c_int, @intCast(wt.slots)));
        a.add(shared);
        const f = if (sh_bf16 and shared != 0) t.wb_moe_sum_shbf16.? else t.wb_moe_sum.?;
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
                .moe_sum, .moe8 => return error.UnsupportedWbMode,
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

    fn launchWbRinv(t: ThorHc, stream: cuda.Stream, wb: WbMode, h: u64, rinv: u64, r0: usize, m: usize) !void {
        const h_s = h + r0 * wt.wide * 2;
        var a: cuda.Args = .{};
        switch (wb) {
            .mode0 => {
                a.add(h_s);
                a.add(rinv);
                a.add(wt.eps);
                try cuda.launch.launch(t.wb_mode0_rinv.?, .{ .grid = .{ .x = @intCast(m) }, .block = .{ .x = 256 } }, stream, &a);
            },
            .slices => |sl| {
                const br_s = sl.br + r0 * wt.dims * (if (sl.br_bf16) @as(usize, 2) else 4);
                const inj_in_s = sl.inj_in + r0 * wt.streams * 2;
                for ([_]u64{ h_s, h_s, rinv, br_s, inj_in_s }) |v| a.add(v);
                a.add(@as(i64, @intCast(sl.rs)));
                a.add(@as(c_int, @intCast(sl.world)));
                a.add(@as(c_int, @intFromBool(sl.zero and sl.world > 1 and t.lean)));
                a.add(wt.eps);
                const f = if (sl.br_bf16) t.wb_slices_bf16_rinv.? else t.wb_slices_rinv.?;
                try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(m) }, .block = .{ .x = 256 } }, stream, &a);
            },
            .moe16 => |mo| {
                const inj_in_s = mo.inj_in + r0 * wt.streams * 2;
                const y_s = mo.y + r0 * wt.slots * wt.dims * 4;
                const wts_s = mo.wts + r0 * wt.slots * 4;
                const sh_s: u64 = if (mo.sh != 0) mo.sh + r0 * wt.dims * (if (mo.sh_bf16) @as(usize, 2) else 4) else 0;
                for ([_]u64{ h_s, h_s, rinv, inj_in_s, y_s, wts_s }) |v| a.add(v);
                a.add(@as(c_int, @intCast(wt.slots - 1)));
                a.add(@as(c_int, @intCast(wt.slots)));
                a.add(sh_s);
                a.add(wt.eps);
                const f = if (mo.sh_bf16 and sh_s != 0) t.wb_moe16_shbf16_rinv.? else t.wb_moe16_rinv.?;
                try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(m) }, .block = .{ .x = 256 } }, stream, &a);
            },
            .moe_sum => |ms| {
                const inj_in_s = ms.inj_in + r0 * wt.streams * 2;
                const moe_s = ms.moe_f32 + r0 * wt.dims * 4;
                const wts_s = ms.wts + r0 * wt.slots * 4;
                const sh_s: u64 = if (ms.sh != 0) ms.sh + r0 * wt.dims * (if (ms.sh_bf16) @as(usize, 2) else 4) else 0;
                for ([_]u64{ h_s, h_s, rinv, inj_in_s, moe_s, wts_s }) |v| a.add(v);
                a.add(@as(c_int, @intCast(wt.slots)));
                a.add(sh_s);
                a.add(wt.eps);
                const f = if (ms.sh_bf16 and sh_s != 0) t.wb_moe_sum_shbf16_rinv.? else t.wb_moe_sum_rinv.?;
                try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(m) }, .block = .{ .x = 256 } }, stream, &a);
            },
            .moe8 => |m8| {
                const inj_in_s = m8.inj_in + r0 * wt.streams * 2;
                const y8c_s = m8.y8_codes + r0 * m8.y8_row_slots * m8.y8_stride_b;
                const y8s_s = m8.y8_scales + r0 * m8.y8_row_slots * m8.y8_sf_stride_b;
                const wts_s = m8.wts + r0 * wt.slots * 4;
                const sh_s: u64 = if (m8.sh != 0) m8.sh + r0 * wt.dims * (if (m8.sh_bf16) @as(usize, 2) else 4) else 0;
                for ([_]u64{ h_s, h_s, rinv, inj_in_s, y8c_s, y8s_s, wts_s }) |v| a.add(v);
                a.add(@as(c_int, @intCast(wt.slots - 1)));
                a.add(@as(c_int, @intCast(wt.slots)));
                a.add(@as(c_int, @intCast(m8.y8_row_slots)));
                a.add(@as(i64, @intCast(m8.y8_stride_b)));
                a.add(@as(i64, @intCast(m8.y8_sf_stride_b)));
                a.add(sh_s);
                a.add(wt.eps);
                const f = if (m8.sh_bf16 and sh_s != 0) t.wb_moe8_shbf16_rinv.? else t.wb_moe8_rinv.?;
                try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(m) }, .block = .{ .x = 256 } }, stream, &a);
            },
        }
    }

    /// v13 Track F3-B utility: encode Y16 BF16 routed slots -> MXFP8 Y8 (E4M3 codes + UE8M0 gs=32 scales).
    pub fn encodeY16ToY8(t: ThorHc, stream: cuda.Stream, y: u64, y8_codes: u64, y8_scales: u64, rows: usize, y8_row_slots: usize, y8_stride_b: usize, y8_sf_stride_b: usize) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        for ([_]u64{ y, y8_codes, y8_scales }) |v| a.add(v);
        a.add(@as(c_int, @intCast(wt.slots)));
        a.add(@as(c_int, @intCast(y8_row_slots)));
        a.add(@as(i64, @intCast(y8_stride_b)));
        a.add(@as(i64, @intCast(y8_sf_stride_b)));
        try cuda.launch.launch(t.y16_to_y8.?, .{ .grid = .{ .x = @intCast(rows), .y = wt.slots - 1 }, .block = .{ .x = 256 } }, stream, &a);
    }

    /// v13 Track F3 Sub-Layer A 2-stream L2-coupled strip driver (`out_proj` -> L2-pinned `part_ring` -> `wb_slices_bf16_rinv` -> `down_mx8_64_s2_rinv` -> `upmix_256[_quant]`).
    /// Consumes a caller-supplied per-strip emitter callback `emit_fn(ctx, stream, r0, m, pslot)` that writes `m x 2048` BF16 into L2-pinned `pslot`.
    pub fn runSublayerACoupled(
        t: ThorHc,
        stream: cuda.Stream,
        h: u64,
        scale: u64,
        down: cuda.qmmf.Weight,
        up: cuda.qmmf.Weight,
        n_down: usize,
        inj_in: u64,
        inj_out: u64,
        part_ring: u64,
        mixed: u64,
        xsm: u64,
        qout: QuantOut,
        rows: usize,
        scratch: u64,
        ctx: anytype,
        comptime emit_fn: fn (@TypeOf(ctx), cuda.Stream, usize, usize, u64) anyerror!void,
    ) !void {
        if (rows == 0) return;
        const st = t.state orelse return error.OptionNotBuilt;
        const wd_fallback = scratch;
        const wu_fallback = wd_fallback + down_tile_bytes;
        const wd = try t.resolveWeight(stream, down, false, n_down, true, wd_fallback);
        const wu = try t.resolveWeight(stream, up, true, wt.wide, false, wu_fallback);
        const weights_cached = (wd != wd_fallback and wu != wu_fallback);
        const act_base = if (weights_cached) scratch else (wu_fallback + up_tile_bytes);
        const step = t.pingpong_rows;
        const max_strip = 2 * step;
        const act_slot_bytes = actBytes(max_strip);
        const rinv_slot_bytes = std.mem.alignForward(usize, max_strip * wt.streams * 4, 256);
        const act_buf = [2]u64{ act_base, act_base + act_slot_bytes };
        const rinv_buf = [2]u64{ act_base + 2 * act_slot_bytes, act_base + 2 * act_slot_bytes + rinv_slot_bytes };
        const part_slot_bytes = max_strip * wt.dims * 2;
        const hc_stream = st.hc_stream;

        if (t.l2_pin) {
            t.setL2Window(stream, part_ring, 2 * part_slot_bytes);
            t.setL2Window(hc_stream, part_ring, 2 * part_slot_bytes);
        }
        defer if (t.l2_pin) {
            t.setL2Window(stream, 0, 0);
            t.setL2Window(hc_stream, 0, 0);
        };

        try st.ev_start.record(stream);
        try hc_stream.wait(st.ev_start);

        var r0: usize = 0;
        var s_idx: usize = 0;
        while (r0 < rows) : (s_idx += 1) {
            const rem = rows - r0;
            // Merge trailing sub-step remainder into the final strip (m in [step, 2*step - 1]) so every strip
            // has r0 128-aligned AND m >= 640 (>= thor_lane.min_rows and >= 5 tiles for down_mx8_64_s2_rinv!).
            const m = if (rem < 2 * step) rem else step;
            const buf = s_idx & 1;
            const pslot = part_ring + buf * part_slot_bytes;
            if (s_idx >= 2) try stream.wait(st.ev_hc[buf]);
            try emit_fn(ctx, stream, r0, m, pslot);
            const h_s = h + r0 * wt.wide * 2;
            const inj_in_s = inj_in + r0 * wt.streams * 2;
            var wa: cuda.Args = .{};
            for ([_]u64{ h_s, h_s, rinv_buf[buf], pslot, inj_in_s }) |v| wa.add(v);
            wa.add(@as(i64, @intCast(m * wt.dims)));
            wa.add(@as(c_int, 1));
            wa.add(@as(c_int, 0));
            wa.add(wt.eps);
            try cuda.launch.launch(t.wb_slices_bf16_rinv.?, .{ .grid = .{ .x = @intCast(m) }, .block = .{ .x = 256 } }, stream, &wa);
            try st.ev_wb[buf].record(stream);
            try hc_stream.wait(st.ev_wb[buf]);
            try t.launchDownUpmixRinvQuant(hc_stream, wd, wu, h, rinv_buf[buf], scale, n_down, inj_out, mixed, xsm, qout, act_buf[buf], r0, m);
            try st.ev_hc[buf].record(hc_stream);
            r0 += m;
        }
        try st.ev_end.record(hc_stream);
        try stream.wait(st.ev_end);
    }

    /// v13 Track F3 Sub-Layer A helper: run one L2-coupled strip (wb_slices_bf16_rinv -> down_64_s2 -> upmix_256[_quant])
    /// consuming a fixed L2-pinned `part_strip` (`m x 2048` BF16 = 2.5 MiB) written immediately prior by `out_proj`.
    pub fn runCoupledSliceStrip(
        t: ThorHc,
        stream: cuda.Stream,
        p: Prepared,
        h: u64,
        scale: u64,
        inj_in: u64,
        part_strip: u64,
        n_down: usize,
        inj_out: u64,
        mixed: u64,
        xsm: u64,
        qout: QuantOut,
        r0: usize,
        m: usize,
    ) !void {
        if (m == 0) return;
        const rinv = p.act_base + actBytes(m);
        const h_s = h + r0 * wt.wide * 2;
        const inj_in_s = inj_in + r0 * wt.streams * 2;
        var wa: cuda.Args = .{};
        for ([_]u64{ h_s, h_s, rinv, part_strip, inj_in_s }) |v| wa.add(v);
        wa.add(@as(i64, @intCast(m * wt.dims)));
        wa.add(@as(c_int, 1));
        wa.add(@as(c_int, 0));
        wa.add(wt.eps);
        try cuda.launch.launch(t.wb_slices_bf16_rinv.?, .{ .grid = .{ .x = @intCast(m) }, .block = .{ .x = 256 } }, stream, &wa);
        try t.launchDownUpmixRinvQuant(stream, p.wd, p.wu, h, rinv, scale, n_down, inj_out, mixed, xsm, qout, p.act_base, r0, m);
    }

    fn launchDownUpmixRinvQuant(
        t: ThorHc,
        stream: cuda.Stream,
        wd: u64,
        wu: u64,
        h: u64,
        rinv: u64,
        scale: u64,
        n_down: usize,
        inj_out: u64,
        mixed: u64,
        xsm: u64,
        qout: QuantOut,
        act: u64,
        r0: usize,
        m: usize,
    ) !void {
        const tiles128: usize = (m + 127) / 128;
        const h_s = h + r0 * wt.wide * 2;
        const inj_out_s = if (n_down > wt.low) inj_out + r0 * wt.streams * 2 else inj_out;
        const mixed_s = if (mixed != 0) mixed + r0 * wt.dims * 2 else 0;
        const xsm_s = if (xsm != 0) xsm + r0 * (wt.dims / 32) * 4 else 0;
        const map128 = try streamsMap(t.enc, h_s, m);
        var b: cuda.Args = .{};
        for ([_]u64{ h_s, rinv, scale, wd, act, inj_out_s }) |v| b.add(v);
        b.add(@as(c_int, @intCast(m)));
        b.add(@as(c_int, @intCast(n_down)));
        // Proven Window #12 winner: v12 M64_S2 (`down_mx8_64_s2_rinv`, 2 CTAs/SM, 4x rows/SM vs deleted M32_1C!)
        // paired directly with fused U256_RHT4 / U256_MX8!
        if (tiles128 >= 10 and t.down_mx8_rinv != null) {
            b.add(map128);
            try cuda.launch.launch(t.down_mx8_rinv.?, .{ .grid = .{ .x = @intCast(tiles128 * 2) }, .block = .{ .x = down_threads }, .shared = down_mx8_smem }, stream, &b);
        } else if (tiles128 >= 5 and t.down_mx8_64_s2_rinv != null) {
            const map64 = try streamsMap64(t.enc, h_s, m);
            b.add(map64);
            try cuda.launch.launch(t.down_mx8_64_s2_rinv.?, .{ .grid = .{ .x = @intCast(tiles128 * 4) }, .block = .{ .x = down_mx8_64_threads }, .shared = down_mx8_64_s2_smem }, stream, &b);
        } else if (t.down_mx8_32_s2_rinv != null) {
            const map32 = try streamsMap32(t.enc, h_s, m);
            b.add(map32);
            try cuda.launch.launch(t.down_mx8_32_s2_rinv.?, .{ .grid = .{ .x = @intCast(tiles128 * 8) }, .block = .{ .x = down_mx8_32_threads }, .shared = down_mx8_32_s2_smem }, stream, &b);
        } else {
            const map64 = try streamsMap64(t.enc, h_s, m);
            b.add(map64);
            try cuda.launch.launch(t.down_mx8_64_rinv.?, .{ .grid = .{ .x = @intCast(tiles128 * 2) }, .block = .{ .x = down_mx8_64_threads }, .shared = down_mx8_64_smem }, stream, &b);
        }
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
                    try cuda.launch.launch(t.upmix_256_rht4.?, .{ .grid = .{ .x = grid_u256 }, .block = .{ .x = up_threads }, .shared = up256_smem }, stream, &u);
                    return;
                },
                .dual_rht4 => {
                    for ([_]u64{ act, wu, rinv, scale, mixed_s, xsm_s, q_s, sf_s }) |v| u.add(v);
                    u.add(qout.act_gs);
                    u.add(@as(c_int, @intCast(m)));
                    u.add(map128);
                    try cuda.launch.launch(t.upmix_256_dual_rht4.?, .{ .grid = .{ .x = grid_u256 }, .block = .{ .x = up_threads }, .shared = up256_smem }, stream, &u);
                    return;
                },
                .mx8 => {
                    for ([_]u64{ act, wu, rinv, scale, q_s, sf_s }) |v| u.add(v);
                    u.add(@as(c_int, @intCast(m)));
                    u.add(map128);
                    try cuda.launch.launch(t.upmix_256_mx8.?, .{ .grid = .{ .x = grid_u256 }, .block = .{ .x = up_threads }, .shared = up256_smem }, stream, &u);
                    return;
                },
                .dual_mx8 => {
                    for ([_]u64{ act, wu, rinv, scale, mixed_s, xsm_s, q_s, sf_s }) |v| u.add(v);
                    u.add(@as(c_int, @intCast(m)));
                    u.add(map128);
                    try cuda.launch.launch(t.upmix_256_dual_mx8.?, .{ .grid = .{ .x = grid_u256 }, .block = .{ .x = up_threads }, .shared = up256_smem }, stream, &u);
                    return;
                },
                .bf16 => {},
            }
        }
        var u: cuda.Args = .{};
        for ([_]u64{ act, wu, rinv, scale, mixed_s, xsm_s }) |v| u.add(v);
        u.add(@as(c_int, @intCast(m)));
        u.add(map128);
        if (t.upmix_256) |up256| {
            try cuda.launch.launch(up256, .{ .grid = .{ .x = grid_u256 }, .block = .{ .x = up_threads }, .shared = up256_smem }, stream, &u);
        } else {
            try cuda.launch.launch(t.upmix, .{ .grid = .{ .x = @intCast(tiles128 * (wt.dims / db)) }, .block = .{ .x = up_threads }, .shared = up_smem }, stream, &u);
        }
    }

    fn runTwoStreamBody(
        t: ThorHc,
        st: *State,
        stream: cuda.Stream,
        wb: WbMode,
        h: u64,
        scale: u64,
        wd: u64,
        wu: u64,
        n_down: usize,
        inj_out: u64,
        mixed: u64,
        xsm: u64,
        qout: QuantOut,
        act_base: u64,
        rows: usize,
        step: usize,
    ) !void {
        const hc_stream = st.hc_stream;
        const act_slot_bytes = actBytes(step);
        const rinv_slot_bytes = std.mem.alignForward(usize, step * wt.streams * 4, 256);
        const act_buf = [2]u64{ act_base, act_base + act_slot_bytes };
        const rinv_buf = [2]u64{ act_base + 2 * act_slot_bytes, act_base + 2 * act_slot_bytes + rinv_slot_bytes };
        const n_strips = (rows + step - 1) / step;

        try st.ev_start.record(stream);
        try hc_stream.wait(st.ev_start);
        var s: usize = 0;
        while (s < n_strips) : (s += 1) {
            const r0 = s * step;
            const m = @min(step, rows - r0);
            const buf = s & 1;
            // Wait until hc_stream finishes strip (s - 2) before reusing rinv_buf[buf] (also bounds L2 to <= 2 in-flight strips).
            if (s >= 2) try stream.wait(st.ev_hc[buf]);
            try t.launchWbRinv(stream, wb, h, rinv_buf[buf], r0, m);
            try st.ev_wb[buf].record(stream);
            try hc_stream.wait(st.ev_wb[buf]);
            try t.launchDownUpmixRinvQuant(hc_stream, wd, wu, h, rinv_buf[buf], scale, n_down, inj_out, mixed, xsm, qout, act_buf[buf], r0, m);
            try st.ev_hc[buf].record(hc_stream);
        }
        try st.ev_end.record(hc_stream);
        try stream.wait(st.ev_end);
    }

    /// M1-v2 + v13-F3 direct-RINV L2-resident strip pipeline (`GRAPH2 S=640`, optional direct/dual RHT4/MXFP8 upmix emit).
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
        const wd_fallback = scratch;
        const wu_fallback = wd_fallback + down_tile_bytes;
        const wd = try t.resolveWeight(stream, down, false, n_down, true, wd_fallback);
        const wu = try t.resolveWeight(stream, up, true, wt.wide, false, wu_fallback);
        const weights_cached = (wd != wd_fallback and wu != wu_fallback);
        const act_base = if (weights_cached) scratch else (wu_fallback + up_tile_bytes);
        const step = t.pingpong_rows;

        // Single strip (rows <= step): run directly on `stream` with zero cross-stream event overhead.
        if (rows <= step) {
            const rinv0 = act_base + actBytes(rows);
            try t.launchWbRinv(stream, wb, h, rinv0, 0, rows);
            try t.launchDownUpmixRinvQuant(stream, wd, wu, h, rinv0, scale, n_down, inj_out, mixed, xsm, qout, act_base, 0, rows);
            return;
        }

        const act_slot_bytes = actBytes(step);
        const rinv_slot_bytes = std.mem.alignForward(usize, step * wt.streams * 4, 256);
        const can_double_buf = weights_cached or (2 * (act_slot_bytes + rinv_slot_bytes) <= actBytes(rows) + rows * wt.streams * 4);
        if (!t.two_stream or !can_double_buf) {
            const rinv0 = act_base + act_slot_bytes;
            var r0: usize = 0;
            while (r0 < rows) {
                const m = @min(step, rows - r0);
                try t.launchWbRinv(stream, wb, h, rinv0, r0, m);
                try t.launchDownUpmixRinvQuant(stream, wd, wu, h, rinv0, scale, n_down, inj_out, mixed, xsm, qout, act_base, r0, m);
                r0 += m;
            }
            return;
        }

        const st = t.state.?;
        if (t.graph2 and (cuda.graph.captureStatus(stream) catch .active) == .none) {
            const key = GraphKey.make(stream, wb, t.lean, qout, h, scale, wd, wu, n_down, inj_out, mixed, xsm, act_base, rows, step);
            if (st.graphs.get(key)) |exec| {
                try exec.launchOn(stream);
                return;
            }
            if (st.graphs.count() >= max_cached_graphs) {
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
                try t.runTwoStreamBody(st, stream, wb, h, scale, wd, wu, n_down, inj_out, mixed, xsm, qout, act_base, rows, step);
                var g = try cuda.graph.endCapture(stream);
                ended = true;
                defer g.deinit();
                if (g.instantiate()) |exec| {
                    var owned = exec;
                    errdefer owned.deinit();
                    try st.graphs.put(st.gpa, key, owned);
                    try owned.launchOn(stream);
                    return;
                } else |_| {}
            } else |_| {}
        }

        try t.runTwoStreamBody(st, stream, wb, h, scale, wd, wu, n_down, inj_out, mixed, xsm, qout, act_base, rows, step);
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
    try std.testing.expect(2 * (down_mx8_64_s2_smem + 1024) <= 228 * 1024);
    try std.testing.expect(2 * (down_mx8_32_s2_smem + 1024) <= 228 * 1024);
    try std.testing.expect(2 * (up256_smem + 1024) <= 228 * 1024);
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
        // v13 Track F3 (pruned to Window #12 winners: M64_S2 + U256_RHT4/MX8 + Sub-Layer A + opt-in F3-B Y8):
        try std.testing.expectEqual(@as(usize, 2_621_440), sublayer_a_part_strip_bytes); // 2.5 MiB
        try std.testing.expectEqual(@as(usize, 5_242_880), sublayer_a_part_slot_bytes); // 5.0 MiB max merged tail slot
        try std.testing.expect(v13MasterFlag("1", null));
        try std.testing.expect(v13MasterFlag(null, "1"));
        try std.testing.expect(!v13MasterFlag("0", "1"));
        try std.testing.expect(!v13MasterFlag(null, "0"));
        try std.testing.expect(!v13MasterFlag(null, null));
        try std.testing.expectEqual(UpmixEmit.bf16, try upmixEmitFrom(null));
        try std.testing.expectEqual(UpmixEmit.rht4, try upmixEmitFrom("rht4"));
        try std.testing.expectEqual(UpmixEmit.dual_rht4, try upmixEmitFrom("dual_rht4"));
        try std.testing.expectEqual(UpmixEmit.mx8, try upmixEmitFrom("mx8"));
        try std.testing.expectEqual(UpmixEmit.dual_mx8, try upmixEmitFrom("dual_mx8"));
        try std.testing.expectError(error.BadThorHcUpmixEmit, upmixEmitFrom("invalid"));
        try std.testing.expectEqual(MoeMode.y16, try moeModeFrom(null));
        try std.testing.expectEqual(MoeMode.y8, try moeModeFrom("y8"));
        try std.testing.expectError(error.BadThorHcMoeMode, moeModeFrom("l2sum_fold"));
        try std.testing.expectError(error.BadThorHcMoeMode, moeModeFrom("invalid"));
        // Strip-aligned quant payload & 128x4 SfAtom scale offsets at r0 = 640 (5 tiles of 128 rows):
        try std.testing.expectEqual(@as(usize, 640 * 1024), qStripOffsetBytes(640, .rht4));
        try std.testing.expectEqual(@as(usize, 640 * 2048), qStripOffsetBytes(640, .mx8));
        try std.testing.expectEqual(@as(usize, 5 * 32 * 512), sfStripOffsetBytes(640, .rht4));
        try std.testing.expectEqual(@as(usize, 5 * 16 * 512), sfStripOffsetBytes(640, .mx8));
        const s0: cuda.Stream = .{ .d = undefined, .handle = null };
        const q_none: QuantOut = .{};
        const q_rht4: QuantOut = .{ .mode = .rht4, .out_q = 900, .out_sf = 950 };
        const k1 = GraphKey.make(s0, .{ .moe16 = .{ .inj_in = 1, .y = 2, .wts = 3, .sh = 4, .sh_bf16 = true } }, true, q_none, 10, 20, 30, 40, 260, 50, 60, 70, 80, 32768, 640);
        const k2 = GraphKey.make(s0, .{ .moe16 = .{ .inj_in = 1, .y = 2, .wts = 3, .sh = 4, .sh_bf16 = false } }, true, q_none, 10, 20, 30, 40, 260, 50, 60, 70, 80, 32768, 640);
        const k3 = GraphKey.make(s0, .{ .slices = .{ .br = 2, .inj_in = 1, .rs = 3, .world = 1, .zero = true, .br_bf16 = true } }, true, q_none, 10, 20, 30, 40, 260, 50, 60, 70, 80, 32768, 640);
        const k5 = GraphKey.make(s0, .{ .moe16 = .{ .inj_in = 1, .y = 2, .wts = 3, .sh = 4, .sh_bf16 = true } }, true, q_rht4, 10, 20, 30, 40, 260, 50, 60, 70, 80, 32768, 640);
        const k6 = GraphKey.make(s0, .{ .moe8 = .{ .inj_in = 1, .y8_codes = 2, .y8_scales = 3, .wts = 4, .sh = 5, .sh_bf16 = true } }, true, q_rht4, 10, 20, 30, 40, 260, 50, 60, 70, 80, 32768, 640);
        try std.testing.expect(!std.meta.eql(k1, k2));
        try std.testing.expect(!std.meta.eql(k1, k3));
        try std.testing.expect(!std.meta.eql(k1, k5));
        try std.testing.expect(!std.meta.eql(k5, k6));
        try std.testing.expectEqual(@as(u8, 6), k1.flags); // has_inj_out(4) | sh_bf16(2)
        try std.testing.expectEqual(@as(u8, 4), k2.flags);
        try std.testing.expectEqual(@as(u8, 22), k5.flags); // rht4(16) | has_inj_out(4) | sh_bf16(2)
        try std.testing.expectEqual(@as(u8, 4), k6.wb_tag);
    }
    comptime {
        _ = &ThorHc.load;
        _ = &ThorHc.unload;
        _ = &ThorHc.canPingPong;
        _ = &ThorHc.runPingPong;
        _ = &ThorHc.runPingPongQuant;
        _ = &ThorHc.runSublayerACoupled;
        _ = &ThorHc.runCoupledSliceStrip;
        _ = &ThorHc.encodeY16ToY8;
    }
}
