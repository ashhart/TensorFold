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
/// Disabled by default (empirical nsys ablation showed 1280-row strips regressed +183 ms due to 26 grid drains);
/// TF_THOR_HC_STRIP_ROWS=1280 re-enables strip tiling, TF_THOR_HC_L2_PIN=1 re-enables L2 window pinning.
pub const default_strip_rows: usize = 0;
pub const Slots = enum { bf16, fp32 };

/// Opt-in helper: off unless explicitly "1".
pub fn optIn(v: ?[]const u8) bool {
    return if (v) |s| std.mem.eql(u8, s, "1") else false;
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
pub const up_threads = 320;
pub const up_smem: u32 = 2 * 49152 + 7 * 8 + 8;
/// Down columns a CTA (122B: two CTAs of 176 cover 324; 35B: one CTA covers 256+16=272), the up kernel's dims a CTA.
pub const tn = if (is_d8) 272 else 176;
pub const db = 64;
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

const State = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    cache: std.AutoHashMapUnmanaged(CacheKey, cuda.DeviceBuffer) = .empty,
    stream_set_attr: ?StreamSetAttr = null,
    max_window_bytes: usize = 0,

    fn deinit(s: *State) void {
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
    down_mx8_1c: ?cuda.Function = null,
    upmix: cuda.Function,
    wb_slices: cuda.Function,
    wb_moe: cuda.Function,
    wb_moe16: cuda.Function,
    widen: cuda.Function,
    /// Heap-owned mutable cache + L2 access policy state (safe across value copies of ThorHc).
    state: ?*State = null,
    /// Pre-tile down/up weights once and cache on device (eliminating 80x per-chunk retiling).
    cache_on: bool = true,
    /// L2-pinned strip height in rows (0 disables strip tiling; opt-in via TF_THOR_HC_STRIP_ROWS).
    strip_rows: usize = default_strip_rows,
    /// Use 516 TF MXFP8 down kernel on non-BF16 (mxfp8/rht4) weights.
    fp8_down: bool = true,
    /// Use CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW to pin H_strip in L2 (opt-in via TF_THOR_HC_L2_PIN=1).
    l2_pin: bool = false,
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
        var down_mx8_1c: ?cuda.Function = null;
        var tile_mx8_fp8: ?cuda.Function = null;
        var tile_rht4_fp8: ?cuda.Function = null;
        var state: ?*State = null;
        const cache_on = is_d8 and wanted(if (std.c.getenv(cache_env)) |v| std.mem.span(v) else null);
        const strip_rows = if (is_d8) stripRowsFrom(if (std.c.getenv(strip_rows_env)) |v| std.mem.span(v) else null) else 0;
        const fp8_down = is_d8 and wanted(if (std.c.getenv(fp8_env)) |v| std.mem.span(v) else null);
        const l2_pin = is_d8 and optIn(if (std.c.getenv(l2_pin_env)) |v| std.mem.span(v) else null);
        if (is_d8) {
            if (mod.function("tf_thor_hc_down_d8_s2")) |f| {
                f.allowDynamicShared(down_s2_smem) catch {};
                down_s2 = f;
            } else |_| {}
            if (mod.function("tf_thor_hc_down_d8_mx8")) |f| {
                f.allowDynamicShared(down_mx8_smem) catch {};
                down_mx8 = f;
            } else |_| {}
            if (mod.function("tf_thor_hc_down_d8_mx8_1c")) |f| {
                f.allowDynamicShared(down_mx8_1c_smem) catch {};
                down_mx8_1c = f;
            } else |_| {}
            tile_mx8_fp8 = mod.function("tf_thor_hc_tile_d8_mx8_fp8") catch null;
            tile_rht4_fp8 = mod.function("tf_thor_hc_tile_d8_rht4_fp8") catch null;
            const gpa = std.heap.c_allocator;
            const st = try gpa.create(State);
            errdefer gpa.destroy(st);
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
            };
            state = st;
            std.log.info("thor hc (d8): strip_rows={d}, cache={}, fp8_down={}, l2_pin_win={d} MiB", .{
                strip_rows,
                cache_on,
                fp8_down and down_mx8 != null and tile_mx8_fp8 != null,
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
            .down_mx8_1c = down_mx8_1c,
            .upmix = upmix,
            .wb_slices = try mod.function(if (is_d8) "tf_thor_hc_wb_slices_d8" else "tf_thor_hc_wb_slices"),
            .wb_moe = try mod.function(if (is_d8) "tf_thor_hc_wb_moe_d8" else "tf_thor_hc_wb_moe"),
            .wb_moe16 = try mod.function(if (is_d8) "tf_thor_hc_wb_moe16_d8" else "tf_thor_hc_wb_moe16"),
            .widen = try mod.function(if (is_d8) "tf_thor_hc_y16_widen_d8" else "tf_thor_hc_y16_widen"),
            .state = state,
            .cache_on = cache_on,
            .strip_rows = strip_rows,
            .fp8_down = fp8_down,
            .l2_pin = l2_pin,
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

    /// glue's hc_writeback MODE 4 for `rows` rows: the out projection's `world` fp32 slices (rs values apart) into h;
    /// zero: the last slice is the part's zero slice (cuda_zero_slice.zig), added as +0.0 without reading it.
    pub fn writebackSlices(t: ThorHc, stream: cuda.Stream, h: u64, pss: u64, branch: u64, inj: u64, rs: usize, rows: usize, world: usize, zero: bool) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ h, h, pss, branch, inj }) |v| a.add(v);
        a.add(@as(i64, @intCast(rs)));
        a.add(@as(c_int, @intCast(world)));
        a.add(@as(c_int, @intFromBool(zero and world > 1 and t.lean)));
        const gy: u32 = if (is_d8) 1 else wt.dims / 256;
        try cuda.launch.launch(t.wb_slices, .{ .grid = .{ .x = @intCast(rows), .y = gy }, .block = .{ .x = 256 } }, stream, &a);
    }

    /// glue's hc_writeback MODE 2 for `rows` rows: the slots' fp32 rows y and weights wts into h; shared (0: none): the
    /// shared expert's fp32 rows [rows][dims], read for the last slot instead of y's. y16: the routed slots are bf16 in
    /// the upper half of each slot's fp32 row (V_Y16), summed by tf_thor_hc_wb_moe16.
    pub fn writebackMoe(t: ThorHc, stream: cuda.Stream, h: u64, pss: u64, inj: u64, y: u64, wts: u64, shared: u64, rows: usize, y16: bool) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ h, h, pss, inj, y, wts }) |v| a.add(v);
        a.add(@as(c_int, @intCast(wt.slots - 1)));
        a.add(@as(c_int, @intCast(wt.slots)));
        a.add(shared);
        const gy: u32 = if (is_d8) 1 else wt.dims / 256;
        try cuda.launch.launch(if (y16) t.wb_moe16 else t.wb_moe, .{ .grid = .{ .x = @intCast(rows), .y = gy }, .block = .{ .x = 256 } }, stream, &a);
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

    fn setL2Window(t: ThorHc, stream: cuda.Stream, base_ptr: u64, bytes: usize) void {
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

    /// The read-out of `rows` rows of streams h (their write-back sums pss): mixed and its sums xsm, the inject gates
    /// inj (when the down weight has the inject rows: n_down > low); down / up = the lane's packed bf16 or mxfp8 weights.
    pub fn run(t: ThorHc, stream: cuda.Stream, h: u64, pss: u64, scale: u64, down: cuda.qmmf.Weight, up: cuda.qmmf.Weight, n_down: usize, inj: u64, mixed: u64, xsm: u64, rows: usize, scratch: u64) !void {
        const use_fp8 = is_d8 and t.fp8_down and t.down_mx8 != null and
            ((down.mode == .mxfp8 and t.tile_mx8_fp8 != null) or (down.mode == .rht4 and t.tile_rht4_fp8 != null));
        const wd_fallback = scratch;
        const wu_fallback = wd_fallback + down_tile_bytes;
        const wd = try t.resolveWeight(stream, down, false, n_down, use_fp8, wd_fallback);
        const wu = try t.resolveWeight(stream, up, true, wt.wide, false, wu_fallback);
        const weights_cached = (wd != wd_fallback and wu != wu_fallback);
        const act_base = if (weights_cached) scratch else (wu_fallback + up_tile_bytes);

        if (is_d8 and t.strip_rows > 0 and rows > t.strip_rows and (use_fp8 or t.down_s2 != null)) {
            const pss_row_bytes: usize = (wt.dims / 256) * wt.streams * 4;
            const n_strips = (rows + t.strip_rows - 1) / t.strip_rows;
            // Iterate strips in reverse order so the trailing strip just written to L2 by writeback stays L2-hot
            // across wb -> down -> upmix, and every earlier strip loads H_strip (<= 20 MiB) once into L2 for down -> upmix!
            var si = n_strips;
            while (si > 0) {
                si -= 1;
                const r0 = si * t.strip_rows;
                const m = @min(t.strip_rows, rows - r0);
                const tiles_m: usize = (m + 127) / 128;
                const h_s = h + r0 * wt.wide * 2;
                const pss_s = pss + r0 * pss_row_bytes;
                const inj_s = if (n_down > wt.low) inj + r0 * wt.streams * 2 else inj;
                const mixed_s = mixed + r0 * wt.dims * 2;
                const xsm_s = xsm + r0 * (wt.dims / 32) * 4;
                const rinv_s = act_base + actBytes(m);
                if (t.l2_pin) t.setL2Window(stream, h_s, m * wt.wide * 2);
                const map = try streamsMap(t.enc, h_s, m);
                var b: cuda.Args = .{};
                for ([_]u64{ h_s, pss_s, scale, wd, act_base, inj_s, rinv_s }) |v| b.add(v);
                b.add(@as(c_int, @intCast(m)));
                b.add(wt.eps);
                b.add(@as(c_int, @intCast(n_down)));
                b.add(map);
                const down_fn = if (use_fp8) t.down_mx8.? else t.down_s2.?;
                const down_sm = if (use_fp8) down_mx8_smem else down_s2_smem;
                try cuda.launch.launch(down_fn, .{ .grid = .{ .x = @intCast(tiles_m * 2) }, .block = .{ .x = down_threads }, .shared = down_sm }, stream, &b);
                var u: cuda.Args = .{};
                for ([_]u64{ act_base, wu, rinv_s, scale, mixed_s, xsm_s }) |v| u.add(v);
                u.add(@as(c_int, @intCast(m)));
                u.add(map);
                try cuda.launch.launch(t.upmix, .{ .grid = .{ .x = @intCast(tiles_m * (wt.dims / db)) }, .block = .{ .x = up_threads }, .shared = up_smem }, stream, &u);
            }
            if (t.l2_pin) t.setL2Window(stream, 0, 0);
            return;
        }

        const tiles: usize = (rows + 127) / 128;
        const rinv = act_base + actBytes(rows);
        if (is_d8 and t.l2_pin and rows * wt.wide * 2 <= 24 << 20) t.setL2Window(stream, h, rows * wt.wide * 2);
        const map = try streamsMap(t.enc, h, rows);
        var b: cuda.Args = .{};
        for ([_]u64{ h, pss, scale, wd, act_base, inj, rinv }) |v| b.add(v);
        b.add(@as(c_int, @intCast(rows)));
        b.add(wt.eps);
        b.add(@as(c_int, @intCast(n_down)));
        if (!is_d8) b.add(@as(c_int, slices));
        b.add(map);
        if (use_fp8) {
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
        for ([_]u64{ act_base, wu, rinv, scale, mixed, xsm }) |v| u.add(v);
        u.add(@as(c_int, @intCast(rows)));
        u.add(map);
        try cuda.launch.launch(t.upmix, .{ .grid = .{ .x = @intCast(tiles * (wt.dims / db)) }, .block = .{ .x = up_threads }, .shared = up_smem }, stream, &u);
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
}
