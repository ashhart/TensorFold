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
pub const Slots = enum { bf16, fp32 };

/// The routed slots from `TF_THOR_MOE_SLOTS`: bf16 when unset.
pub fn slotsFrom(value: ?[]const u8) !Slots {
    const v = value orelse return .bf16;
    return std.meta.stringToEnum(Slots, v) orelse error.BadThorMoeSlots;
}
pub const is_d8 = wt.dims == 2048 and wt.low == 256;
pub const capability = 110;
/// thor_hc.cu's launch shapes: the down kernel's 14 warps (sum, normalize, load, MMA) and 4 stages of 55,296 bytes
/// (122B) or 3 stages of 67,584 bytes (35B single-CTA 256+16 cols), the up kernel's 10 warps (mix, load, MMA) and 2
/// stages of 49,152 bytes, the tile kernel's 256 threads.
pub const down_threads = 448;
pub const down_smem: u32 = if (is_d8) 3 * 67584 + 3 * 256 + 10 * 8 + 8 else 4 * 55296 + 4 * 256 + 16 * 8 + 8;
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
    down: cuda.Function,
    upmix: cuda.Function,
    wb_slices: cuda.Function,
    wb_moe: cuda.Function,
    wb_moe16: cuda.Function,
    widen: cuda.Function,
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
        return .{
            .enc = enc,
            .mod = mod,
            .tile = try mod.function(if (is_d8) "tf_thor_hc_tile_d8_bf16" else "tf_thor_hc_tile"),
            .tile_mx8 = if (is_d8) try mod.function("tf_thor_hc_tile_d8_mx8") else null,
            .tile_rht4 = if (is_d8) mod.function("tf_thor_hc_tile_d8_rht4") catch null else null,
            .down = down,
            .upmix = upmix,
            .wb_slices = try mod.function(if (is_d8) "tf_thor_hc_wb_slices_d8" else "tf_thor_hc_wb_slices"),
            .wb_moe = try mod.function(if (is_d8) "tf_thor_hc_wb_moe_d8" else "tf_thor_hc_wb_moe"),
            .wb_moe16 = try mod.function(if (is_d8) "tf_thor_hc_wb_moe16_d8" else "tf_thor_hc_wb_moe16"),
            .widen = try mod.function(if (is_d8) "tf_thor_hc_y16_widen_d8" else "tf_thor_hc_y16_widen"),
            .lean = wanted(if (std.c.getenv(lean_env)) |v| std.mem.span(v) else null),
            .slots = try slotsFrom(if (std.c.getenv(slots_env)) |v| std.mem.span(v) else null),
        };
    }

    pub fn unload(t: *ThorHc) void {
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

    /// The read-out of `rows` rows of streams h (their write-back sums pss): mixed and its sums xsm, the inject gates
    /// inj (when the down weight has the inject rows: n_down > low); down / up = the lane's packed bf16 or mxfp8 weights.
    pub fn run(t: ThorHc, stream: cuda.Stream, h: u64, pss: u64, scale: u64, down: cuda.qmmf.Weight, up: cuda.qmmf.Weight, n_down: usize, inj: u64, mixed: u64, xsm: u64, rows: usize, scratch: u64) !void {
        const wd = scratch;
        const wu = wd + down_tile_bytes;
        const act = wu + up_tile_bytes;
        const rinv = act + actBytes(rows);
        const tiles: usize = (rows + 127) / 128;
        for ([_]struct { w: cuda.qmmf.Weight, out: u64, is_up: c_int, chunks: usize, n_rows: c_int }{
            .{ .w = down, .out = wd, .is_up = 0, .chunks = down_tile_bytes / 16, .n_rows = @intCast(n_down) },
            .{ .w = up, .out = wu, .is_up = 1, .chunks = up_tile_bytes / 16, .n_rows = @intCast(wt.wide) },
        }) |c| {
            var a: cuda.Args = .{};
            if (is_d8 and c.w.mode == .rht4) {
                a.add(c.w.codes);
                a.add(c.w.scales);
                a.add(c.w.row_scales);
                a.add(c.out);
                a.add(c.is_up);
                a.add(c.n_rows);
                try cuda.launch.launch(t.tile_rht4.?, .{ .grid = .{ .x = @intCast(((c.chunks / 2) + 255) / 256) }, .block = .{ .x = 256 } }, stream, &a);
            } else if (is_d8 and c.w.mode == .mxfp8) {
                a.add(c.w.codes);
                a.add(c.w.scales);
                a.add(c.out);
                a.add(c.is_up);
                a.add(c.n_rows);
                try cuda.launch.launch(t.tile_mx8.?, .{ .grid = .{ .x = @intCast((c.chunks + 255) / 256) }, .block = .{ .x = 256 } }, stream, &a);
            } else {
                a.add(c.w.codes);
                a.add(c.out);
                a.add(c.is_up);
                if (is_d8) a.add(c.n_rows);
                try cuda.launch.launch(t.tile, .{ .grid = .{ .x = @intCast((c.chunks + 255) / 256) }, .block = .{ .x = 256 } }, stream, &a);
            }
        }
        const map = try streamsMap(t.enc, h, rows);
        var b: cuda.Args = .{};
        for ([_]u64{ h, pss, scale, wd, act, inj, rinv }) |v| b.add(v);
        b.add(@as(c_int, @intCast(rows)));
        b.add(wt.eps);
        b.add(@as(c_int, @intCast(n_down)));
        if (!is_d8) b.add(@as(c_int, slices));
        b.add(map);
        const down_grid: u32 = if (is_d8) @intCast(tiles) else @intCast(tiles * 2);
        try cuda.launch.launch(t.down, .{ .grid = .{ .x = down_grid }, .block = .{ .x = down_threads }, .shared = down_smem }, stream, &b);
        var u: cuda.Args = .{};
        for ([_]u64{ act, wu, rinv, scale, mixed, xsm }) |v| u.add(v);
        u.add(@as(c_int, @intCast(rows)));
        u.add(map);
        try cuda.launch.launch(t.upmix, .{ .grid = .{ .x = @intCast(tiles * (wt.dims / db)) }, .block = .{ .x = up_threads }, .shared = up_smem }, stream, &u);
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
}
