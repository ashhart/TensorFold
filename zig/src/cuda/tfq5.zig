//! Shared CUDA TFQ5 (`PWV5` v5 + `TFP5` v5, 1.5..5.0 bpw Gaussian Trellis) runtime, mixed-rowblk, and MoE.
const std = @import("std");
const fmt = @import("tfq3_format.zig");
const tfq5 = fmt.tfq5;
const tp = fmt.tfq_tp;
const driver = @import("driver.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const kernels = @import("kernels.zig");
const memory = @import("memory.zig");
pub const moe_rt = @import("tfq5_moe.zig");

pub const MoeLayer = moe_rt.MoeLayer;
pub const OwnedMoeLayer = moe_rt.OwnedMoeLayer;
pub const hasTables = moe_rt.hasTables;
pub const hasDense = moe_rt.hasDense;
pub const findMoeShard = moe_rt.findMoeShard;
pub const hasMoeLayer = moe_rt.hasMoeLayer;
pub const expertSlice = moe_rt.expertSlice;
pub const CompactedMoeSlice = moe_rt.CompactedMoeSlice;
pub const compactMoeSlice = moe_rt.compactMoeSlice;
pub const uploadMoePathSlice = moe_rt.uploadMoePathSlice;
pub const uploadMoeLayerSlice = moe_rt.uploadMoeLayerSlice;

const Driver = driver.Driver;
const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;
const DeviceBuffer = memory.DeviceBuffer;

/// Uploaded 16 KiB `PWV5` v5 table buffer with FP16 and OCP E4M3FN lookup tables.
pub const UploadedTables = struct {
    buf: DeviceBuffer,

    pub fn lutFp16Ptr(self: UploadedTables) u64 {
        return self.buf.ptr + tfq5.lut_fp16_offset;
    }

    pub fn lutE4m3Ptr(self: UploadedTables) u64 {
        return self.buf.ptr + tfq5.lut_e4m3_offset;
    }

    pub fn deinit(self: *UploadedTables) void {
        self.buf.free();
        self.* = undefined;
    }

    pub fn free(self: *UploadedTables) void {
        self.deinit();
    }
};

/// One dense TFQ5 matrix `[n, k]` on device (uniform `rate_x2 in 3..10` or `FLAG_PER_ROWBLK_RATE` mixed).
pub const DenseWeight = struct {
    words: u64,
    scales: u64,
    lut_fp16: u64,
    lut_e4m3: u64,
    su: u64 = 0,
    sv: u64 = 0,
    rowblk_rates: u64 = 0,
    rowblk_word_offs: u64 = 0,
    n: u32,
    k: u32,
    rate_x2: u8,

    pub fn isMixed(w: DenseWeight) bool {
        return w.rate_x2 == 0 and w.rowblk_rates != 0 and w.rowblk_word_offs != 0;
    }

    /// Zero-copy Col-TP view of output rows `[from, from + count)` (128-aligned; works for uniform AND mixed).
    pub fn sliceRows(w: DenseWeight, from: u32, count: u32) !DenseWeight {
        if (w.isMixed()) {
            const rr = try tp.validateAlignedSlice(w.n, from, count);
            if (w.k == 0 or (w.k % 128) != 0) return error.InvalidMatrixGeometry;
            const br0: u64 = rr.blockStart();
            const nbc: u64 = w.k >> 7;
            return .{
                .words = w.words,
                .scales = w.scales + br0 * nbc * 2,
                .lut_fp16 = w.lut_fp16,
                .lut_e4m3 = w.lut_e4m3,
                .su = w.su,
                .sv = if (w.sv != 0) w.sv + @as(u64, rr.start) * 2 else 0,
                .rowblk_rates = w.rowblk_rates + br0,
                .rowblk_word_offs = w.rowblk_word_offs + br0 * 8,
                .n = rr.count,
                .k = w.k,
                .rate_x2 = 0,
            };
        }
        const span = try tp.colSpanTfq5(w.n, w.k, w.rate_x2, .{ .start = from, .count = count });
        return .{
            .words = w.words + @as(u64, span.word_off) * 4,
            .scales = w.scales + @as(u64, span.sc_off) * 2,
            .lut_fp16 = w.lut_fp16,
            .lut_e4m3 = w.lut_e4m3,
            .su = w.su,
            .sv = if (w.sv != 0) w.sv + @as(u64, span.sv_off) * 2 else 0,
            .n = span.r,
            .k = span.c,
            .rate_x2 = w.rate_x2,
        };
    }
};

pub const PrefillKind = enum { fp16, fp8 };

/// The decode split from the shape alone (one row's SM fill), never the row count: one sum order at any batch.
pub fn pickSplitK(n: u32, k: u32) u32 {
    if (n < 128 or k < 256) return 1;
    const nbr: u32 = n >> 7;
    if (nbr >= 128) return 1;
    return @max(@as(u32, 1), @min(@as(u32, 8), @min((128 + nbr - 1) / nbr, k >> 7)));
}

/// Rows per `tf_tfq5_decode_rows_*` block (0: one-row blocks); free to follow the row count, no sum order uses it.
pub fn rowsPerBlock(n: u32, split_k: u32, rows: usize) u32 {
    const per_row: usize = @max(@as(usize, 1), @as(usize, n >> 7) * split_k);
    if (rows <= 1 or per_row * rows <= one_row_blocks_max) return 0;
    const groups = @min(rows, (128 + per_row - 1) / per_row);
    return @intCast(@min(@as(usize, 8), (rows + groups - 1) / groups));
}
/// One-row blocks while all rows fit in this many blocks; past it, the fewest row groups that still give 128 blocks.
pub const one_row_blocks_max: usize = 300;

fn rateIndex(rate_x2: u8) !usize {
    if (!tfq5.validRateX2(rate_x2)) return error.InvalidTfq5Rate;
    return @as(usize, rate_x2 - 3);
}

const decode_names = [8][:0]const u8{
    "tf_tfq5_decode_r3", "tf_tfq5_decode_r4", "tf_tfq5_decode_r5", "tf_tfq5_decode_r6",
    "tf_tfq5_decode_r7", "tf_tfq5_decode_r8", "tf_tfq5_decode_r9", "tf_tfq5_decode_r10",
};
const decode_rows_names = [8][:0]const u8{
    "tf_tfq5_decode_rows_r3", "tf_tfq5_decode_rows_r4", "tf_tfq5_decode_rows_r5", "tf_tfq5_decode_rows_r6",
    "tf_tfq5_decode_rows_r7", "tf_tfq5_decode_rows_r8", "tf_tfq5_decode_rows_r9", "tf_tfq5_decode_rows_r10",
};
const prefill_f16_names = [8][:0]const u8{
    "tf_tfq5_prefill_f16_r3", "tf_tfq5_prefill_f16_r4", "tf_tfq5_prefill_f16_r5", "tf_tfq5_prefill_f16_r6",
    "tf_tfq5_prefill_f16_r7", "tf_tfq5_prefill_f16_r8", "tf_tfq5_prefill_f16_r9", "tf_tfq5_prefill_f16_r10",
};
const prefill_fp8_names = [8][:0]const u8{
    "tf_tfq5_prefill_fp8_r3", "tf_tfq5_prefill_fp8_r4", "tf_tfq5_prefill_fp8_r5", "tf_tfq5_prefill_fp8_r6",
    "tf_tfq5_prefill_fp8_r7", "tf_tfq5_prefill_fp8_r8", "tf_tfq5_prefill_fp8_r9", "tf_tfq5_prefill_fp8_r10",
};

/// Compiled TFQ5 CUDA module with preallocated prefill rotation, Split-K partials, and MoE activation scratch.
pub const Kernels = struct {
    d: *const Driver,
    mod: Module,
    fwht_x: Function,
    reduce_sv: Function,
    decode: [8]Function,
    decode_rows: [8]Function,
    prefill_f16: [8]Function,
    prefill_fp8: [8]Function,
    decode_mixed: Function,
    decode_rows_mixed: Function,
    prefill_f16_mixed: Function,
    prefill_fp8_mixed: Function,
    moe_gu: Function,
    moe_down: Function,
    moe_own_picks: Function,
    moe_ergo_up_relu2: Function,
    moe_ergo_down_rmsnorm_sum: Function,
    xrot: ?DeviceBuffer = null,
    xrot_elems: usize = 0,
    partials: ?DeviceBuffer = null,
    partials_floats: usize = 0,
    moe_act: ?DeviceBuffer = null,
    moe_act_floats: usize = 0,
    /// Benches only: rows per multi-row block (0 = one-row blocks) in place of `rowsPerBlock`.
    rows_per_block: ?u32 = null,
    /// The routed kernels with a BF16 shared expert's blocks ahead of theirs (tfq5_moe_shared.zig).
    shared: ?@import("tfq5_moe_shared.zig").Fns = null,

    pub fn load(d: *const Driver) !Kernels {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var mod = try Module.load(d, kernels.tfq5);
        errdefer mod.unload();
        return fromModule(d, mod);
    }

    pub fn fromModule(d: *const Driver, mod: Module) !Kernels {
        var dec: [8]Function = undefined;
        var dec_rows: [8]Function = undefined;
        var pf16: [8]Function = undefined;
        var pf8: [8]Function = undefined;
        for (0..8) |i| {
            dec[i] = try mod.function(decode_names[i]);
            dec_rows[i] = try mod.function(decode_rows_names[i]);
            pf16[i] = try mod.function(prefill_f16_names[i]);
            pf8[i] = try mod.function(prefill_fp8_names[i]);
        }
        return .{
            .d = d,
            .mod = mod,
            .fwht_x = try mod.function("tf_tfq5_fwht_x"),
            .reduce_sv = try mod.function("tf_tfq5_reduce_sv"),
            .decode = dec,
            .decode_rows = dec_rows,
            .prefill_f16 = pf16,
            .prefill_fp8 = pf8,
            .decode_mixed = try mod.function("tf_tfq5_decode_mixed"),
            .decode_rows_mixed = try mod.function("tf_tfq5_decode_rows_mixed"),
            .prefill_f16_mixed = try mod.function("tf_tfq5_prefill_f16_mixed"),
            .prefill_fp8_mixed = try mod.function("tf_tfq5_prefill_fp8_mixed"),
            .moe_gu = try mod.function("tf_tfq5_moe_gu_swiglu"),
            .moe_down = try mod.function("tf_tfq5_moe_down"),
            .moe_own_picks = try mod.function("tf_tfq5_moe_own_picks"),
            .moe_ergo_up_relu2 = try mod.function("tfq5_moe_ergo_up_relu2_bf16_k"),
            .moe_ergo_down_rmsnorm_sum = try mod.function("tfq5_moe_ergo_down_rmsnorm_sum_bf16_k"),
            .shared = try @import("tfq5_moe_shared.zig").Fns.init(mod),
        };
    }

    pub fn reserve(k: *Kernels, max_xrot_elems: usize, max_partials_floats: usize) !void {
        if (max_xrot_elems > k.xrot_elems) {
            const buf = try DeviceBuffer.alloc(k.d, try std.math.mul(usize, max_xrot_elems, 2));
            if (k.xrot) |*old| old.free();
            k.xrot = buf;
            k.xrot_elems = max_xrot_elems;
        }
        if (max_partials_floats > k.partials_floats) {
            const buf = try DeviceBuffer.alloc(k.d, try std.math.mul(usize, max_partials_floats, 4));
            if (k.partials) |*old| old.free();
            k.partials = buf;
            k.partials_floats = max_partials_floats;
        }
    }

    pub fn reserveMoe(k: *Kernels, max_act_floats: usize) !void {
        if (max_act_floats > k.moe_act_floats) {
            const buf = try DeviceBuffer.alloc(k.d, try std.math.mul(usize, max_act_floats, 4));
            if (k.moe_act) |*old| old.free();
            k.moe_act = buf;
            k.moe_act_floats = max_act_floats;
        }
    }

    pub fn unload(k: *Kernels) void {
        if (k.xrot) |*b| b.free();
        if (k.partials) |*b| b.free();
        if (k.moe_act) |*b| b.free();
        k.mod.unload();
        k.* = undefined;
    }

    /// Warp-level Split-K decode (uniform or `FLAG_PER_ROWBLK_RATE` mixed; `split_k == 0` picks the shape's split).
    pub fn matvecDecode(
        k: *const Kernels,
        stream: Stream,
        w: DenseWeight,
        x: u64,
        ldx: usize,
        out: u64,
        ldo: usize,
        rows: usize,
        split_k_req: u32,
        in_f32: bool,
        out_f32: bool,
    ) !void {
        if (rows == 0 or w.n == 0 or w.k == 0 or (w.n % 128) != 0 or (w.k % 128) != 0 or ldx < w.k or ldo < w.n) {
            return error.InvalidTfq5Geometry;
        }
        const mixed = w.isMixed();
        const idx = if (mixed) 0 else try rateIndex(w.rate_x2);
        const nbc: u32 = w.k >> 7;
        const split_k: u32 = if (split_k_req == 0) pickSplitK(w.n, w.k) else @min(split_k_req, nbc);
        const parts_ptr: u64 = if (split_k > 1) blk: {
            const need = try std.math.mul(usize, rows * @as(usize, w.n), split_k);
            if (need > k.partials_floats) return error.Tfq5ScratchNotReserved;
            break :blk (k.partials orelse return error.Tfq5ScratchNotReserved).ptr;
        } else 0;
        const per_block: u32 = if (rows == 1) 0 else @min(k.rows_per_block orelse rowsPerBlock(w.n, split_k, rows), 8);
        var a: launch_.Args = .{};
        a.add(w.words);
        a.add(w.scales);
        a.add(w.lut_fp16);
        a.add(w.su);
        a.add(w.sv);
        a.add(x);
        a.add(out);
        a.add(parts_ptr);
        if (mixed) {
            a.add(w.rowblk_rates);
            a.add(w.rowblk_word_offs);
        }
        a.add(w.n);
        a.add(w.k);
        a.add(@as(u32, @intCast(ldx)));
        a.add(@as(u32, @intCast(ldo)));
        a.add(split_k);
        a.add(@as(u32, @intFromBool(in_f32)));
        a.add(@as(u32, @intFromBool(out_f32)));
        const r32: u32 = @intCast(rows);
        if (per_block > 0) {
            a.add(r32);
            a.add(per_block);
        }
        const f = if (per_block > 0) (if (mixed) k.decode_rows_mixed else k.decode_rows[idx]) else if (mixed) k.decode_mixed else k.decode[idx];
        const z: u32 = if (per_block > 0) (r32 + per_block - 1) / per_block else r32;
        try launch_.launch(f, .{ .grid = .{ .x = w.n >> 7, .y = split_k, .z = z }, .block = .{ .x = 256 } }, stream, &a);
        if (split_k > 1) try k.launchReduceSv(stream, parts_ptr, w.sv, out, w.n, ldo, rows, split_k, out_f32);
    }

    fn launchReduceSv(k: *const Kernels, stream: Stream, parts_ptr: u64, sv: u64, out: u64, n: u32, ldo: usize, rows: usize, split_k: u32, out_f32: bool) !void {
        var a: launch_.Args = .{};
        a.add(parts_ptr);
        a.add(sv);
        a.add(out);
        a.add(n);
        a.add(@as(u32, @intCast(ldo)));
        a.add(split_k);
        a.add(@as(u32, @intFromBool(out_f32)));
        try launch_.launch(
            k.reduce_sv,
            .{ .grid = .{ .x = n >> 7, .y = @intCast(rows) }, .block = .{ .x = 32 } },
            stream,
            &a,
        );
    }

    /// `BM=64, BN=128` Tensor Core prefill GEMM (`fp16` or `fp8`, uniform or `FLAG_PER_ROWBLK_RATE` mixed).
    pub fn gemmPrefill(
        k: *const Kernels,
        stream: Stream,
        w: DenseWeight,
        x: u64,
        ldx: usize,
        out: u64,
        ldo: usize,
        rows: usize,
        kind: PrefillKind,
        in_f32: bool,
        out_f32: bool,
    ) !void {
        if (w.isMixed()) return k.gemmPrefillMixed(stream, w, x, ldx, out, ldo, rows, kind, in_f32, out_f32);
        if (rows == 0 or w.n == 0 or w.k == 0 or (w.n % 128) != 0 or (w.k % 128) != 0 or ldx < w.k or ldo < w.n) {
            return error.InvalidTfq5Geometry;
        }
        const idx = try rateIndex(w.rate_x2);
        const xrot = k.xrot orelse return error.Tfq5ScratchNotReserved;
        const cap_rows: usize = @min(@as(usize, 512), k.xrot_elems / w.k);
        if (cap_rows == 0) return error.Tfq5ScratchNotReserved;
        const in_elem: usize = if (in_f32) 4 else 2;
        const out_elem: usize = if (out_f32) 4 else 2;
        const nbc: u32 = w.k >> 7;

        var done: usize = 0;
        while (done < rows) {
            const take: usize = @min(rows - done, cap_rows);
            const x_off = x + done * ldx * in_elem;
            const y_off = out + done * ldo * out_elem;
            try k.launchFwhtX(stream, x_off, w.su, xrot.ptr, w.k, ldx, take, in_f32, nbc);
            var a: launch_.Args = .{};
            a.add(w.words);
            a.add(w.scales);
            a.add(w.lut_fp16);
            if (kind == .fp8) a.add(w.lut_e4m3);
            a.add(w.sv);
            a.add(xrot.ptr);
            a.add(y_off);
            a.add(@as(u32, @intCast(take)));
            a.add(w.n);
            a.add(w.k);
            a.add(@as(u32, @intCast(ldo)));
            a.add(@as(u32, @intFromBool(out_f32)));
            const f = if (kind == .fp8) k.prefill_fp8[idx] else k.prefill_f16[idx];
            try launch_.launch(f, .{ .grid = .{ .x = w.n >> 7, .y = @intCast((take + 63) / 64) }, .block = .{ .x = 256 } }, stream, &a);
            done += take;
        }
    }

    /// `BM=64, BN=128` Tensor Core prefill GEMM for `FLAG_PER_ROWBLK_RATE` mixed-width tensors.
    pub fn gemmPrefillMixed(
        k: *const Kernels,
        stream: Stream,
        w: DenseWeight,
        x: u64,
        ldx: usize,
        out: u64,
        ldo: usize,
        rows: usize,
        kind: PrefillKind,
        in_f32: bool,
        out_f32: bool,
    ) !void {
        if (!w.isMixed()) return error.InvalidTfq5Rate;
        if (rows == 0 or w.n == 0 or w.k == 0 or (w.n % 128) != 0 or (w.k % 128) != 0 or ldx < w.k or ldo < w.n) {
            return error.InvalidTfq5Geometry;
        }
        const xrot = k.xrot orelse return error.Tfq5ScratchNotReserved;
        const cap_rows: usize = @min(@as(usize, 512), k.xrot_elems / w.k);
        if (cap_rows == 0) return error.Tfq5ScratchNotReserved;
        const in_elem: usize = if (in_f32) 4 else 2;
        const out_elem: usize = if (out_f32) 4 else 2;
        const nbc: u32 = w.k >> 7;

        var done: usize = 0;
        while (done < rows) {
            const take: usize = @min(rows - done, cap_rows);
            const x_off = x + done * ldx * in_elem;
            const y_off = out + done * ldo * out_elem;
            try k.launchFwhtX(stream, x_off, w.su, xrot.ptr, w.k, ldx, take, in_f32, nbc);
            var a: launch_.Args = .{};
            a.add(w.words);
            a.add(w.scales);
            a.add(w.lut_fp16);
            if (kind == .fp8) a.add(w.lut_e4m3);
            a.add(w.sv);
            a.add(xrot.ptr);
            a.add(y_off);
            a.add(w.rowblk_rates);
            a.add(w.rowblk_word_offs);
            a.add(@as(u32, @intCast(take)));
            a.add(w.n);
            a.add(w.k);
            a.add(@as(u32, @intCast(ldo)));
            a.add(@as(u32, @intFromBool(out_f32)));
            const f = if (kind == .fp8) k.prefill_fp8_mixed else k.prefill_f16_mixed;
            try launch_.launch(f, .{ .grid = .{ .x = w.n >> 7, .y = @intCast((take + 63) / 64) }, .block = .{ .x = 256 } }, stream, &a);
            done += take;
        }
    }

    fn launchFwhtX(k: *const Kernels, stream: Stream, x_off: u64, su: u64, xrot_ptr: u64, c: u32, ldx: usize, take: usize, in_f32: bool, nbc: u32) !void {
        var a: launch_.Args = .{};
        a.add(x_off);
        a.add(su);
        a.add(xrot_ptr);
        a.add(c);
        a.add(@as(u32, @intCast(ldx)));
        a.add(@as(u32, @intFromBool(in_f32)));
        try launch_.launch(k.fwht_x, .{ .grid = .{ .x = nbc, .y = @intCast(take) }, .block = .{ .x = 32 } }, stream, &a);
    }

    /// Auto-dispatches Split-K decode (`rows <= 8`) or `BM=64, BN=128` Tensor Core prefill (`rows > 8`).
    pub fn dense(k: *const Kernels, stream: Stream, w: DenseWeight, x: u64, ldx: usize, out: u64, ldo: usize, rows: usize, in_f32: bool, out_f32: bool, prefill_kind: PrefillKind) !void {
        if (rows <= 8) return k.matvecDecode(stream, w, x, ldx, out, ldo, rows, 0, in_f32, out_f32);
        return k.gemmPrefill(stream, w, x, ldx, out, ldo, rows, prefill_kind, in_f32, out_f32);
    }

    /// Routed TFQ5 MoE with GLM clamp (`mode = .swiglu_clamp`) or plain SwiGLU (`mode = .swiglu_plain`).
    pub fn moe(k: *const Kernels, stream: Stream, l: MoeLayer, x: u64, x_stride: usize, picks: u64, pick_stride: u32, ey: u64, out_slot_stride: u32, rows: usize, top_k: u32, lim: f32, mode: tfq5.MoeActMode, in_f32: bool, out_f32: bool) !void {
        return moe_rt.launchMoe(k, stream, l, x, x_stride, picks, pick_stride, ey, out_slot_stride, rows, top_k, mode, lim, 0.0, in_f32, out_f32);
    }

    /// Routed TFQ5 MoE with Inkling-2 tanh softcap (`gate_cap`, `up_cap`).
    pub fn moeSoftcap(k: *const Kernels, stream: Stream, l: MoeLayer, x: u64, x_stride: usize, picks: u64, pick_stride: u32, ey: u64, out_slot_stride: u32, rows: usize, top_k: u32, gate_cap: f32, up_cap: f32, in_f32: bool, out_f32: bool) !void {
        return moe_rt.launchMoe(k, stream, l, x, x_stride, picks, pick_stride, ey, out_slot_stride, rows, top_k, .swiglu_softcap, gate_cap, up_cap, in_f32, out_f32);
    }

    /// Remaps global routed expert ids into `[0, count)` for EP-in-TP ranks, setting non-owned ids to `-1`.
    pub fn remapOwnPicks(k: *const Kernels, stream: Stream, picks_in: u64, picks_out: u64, total: u32, first: u32, count: u32) !void {
        return moe_rt.launchOwnPicks(k, stream, picks_in, picks_out, total, first, count);
    }

    /// 2-projection Ergo TFQ5 MoE `up_proj` + fused `bf16(relu(f32(u))^2)`.
    pub fn moeErgoUpRelu2(k: *const Kernels, stream: Stream, l: MoeLayer, x: u64, x_stride: usize, picks: u64, pick_stride: u32, act_out: u64, rows: usize, top_k: u32, in_f32: bool, act_f32: bool) !void {
        return moe_rt.launchMoeErgoUpRelu2(k, stream, l, x, x_stride, picks, pick_stride, act_out, rows, top_k, in_f32, act_f32);
    }

    /// 2-projection Ergo TFQ MoE `down_proj` + per-expert output RMSNorm (`eps=1e-12`, BF16 rounded) + FP32.
    pub fn moeErgoDownRmsNormSum(k: *const Kernels, stream: Stream, l: MoeLayer, act_in: u64, expert_norm_w: u64, picks: u64, pick_stride: u32, weights: u64, weight_stride: u32, out: u64, out_stride: u32, rows: usize, top_k: u32, eps: f32, act_f32: bool, out_f32: bool, norm_w_bf16: bool) !void {
        return moe_rt.launchMoeErgoDownRmsNormSum(k, stream, l, act_in, expert_norm_w, picks, pick_stride, weights, weight_stride, out, out_stride, rows, top_k, eps, act_f32, out_f32, norm_w_bf16);
    }

    /// Full 2-projection Ergo TFQ5 MoE (`up_relu2` -> `down_rmsnorm_sum`) using chunked `moe_act` scratch.
    pub fn moeErgo(k: *const Kernels, stream: Stream, l: MoeLayer, x: u64, x_stride: usize, expert_norm_w: u64, picks: u64, pick_stride: u32, weights: u64, weight_stride: u32, out: u64, out_stride: u32, rows: usize, top_k: u32, eps: f32, in_f32: bool, out_f32: bool, norm_w_bf16: bool) !void {
        return moe_rt.launchMoeErgo(k, stream, l, x, x_stride, expert_norm_w, picks, pick_stride, weights, weight_stride, out, out_stride, rows, top_k, eps, in_f32, out_f32, norm_w_bf16);
    }
};

/// Uploads the canonical in-memory 16 KiB `PWV5` v5 table to device memory.
pub fn uploadCanonicalTables(d: *const Driver) !UploadedTables {
    const pw = tfq5.buildCanonicalPwV5();
    return .{ .buf = try DeviceBuffer.fromHost(d, std.mem.asBytes(&pw)) };
}

/// Uploads validated `dir/pw_v5_tables.bin` (16 KiB `PWV5` v5) to device memory.
pub fn uploadTables(gpa: std.mem.Allocator, io: std.Io, d: *const Driver, dir: []const u8) !UploadedTables {
    const path = try std.fs.path.join(gpa, &.{ dir, "pw_v5_tables.bin" });
    defer gpa.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(32 << 10));
    defer gpa.free(bytes);
    _ = try tfq5.validatePwV5Tables(bytes);
    return .{ .buf = try DeviceBuffer.fromHost(d, bytes) };
}

/// Collection of `TFP5` v5 dense shards uploaded to device memory (uniform and `FLAG_PER_ROWBLK_RATE` mixed).
pub const Tfp5Store = @import("tfq5_store.zig").Tfp5Store;

test "CUDA TFQ5: expert row chunks use actual staging capacity" {
    var scratch: moe_rt.ActScratch = .{ .ptr = 0, .elements = 4095, .fp32 = false };
    try std.testing.expectError(error.Tfq5ScratchNotReserved, scratch.rowCapacity(8, 512));
    scratch.elements = 8191;
    try std.testing.expectEqual(@as(usize, 1), try scratch.rowCapacity(8, 512));
    scratch.elements = 8192;
    try std.testing.expectEqual(@as(usize, 2), try scratch.rowCapacity(8, 512));
}

test "CUDA TFQ5: DenseWeight.sliceRows Col-TP offsets (uniform and mixed) and Split-K heuristic" {
    const w: DenseWeight = .{
        .words = 0x100000,
        .scales = 0x200000,
        .lut_fp16 = 0x300040,
        .lut_e4m3 = 0x301040,
        .su = 0x400000,
        .sv = 0x500000,
        .n = 512,
        .k = 256,
        .rate_x2 = 6,
    };
    const s = try w.sliceRows(256, 256);
    const blk_words: u64 = 256 * 6;
    try std.testing.expectEqual(@as(u64, 0x100000 + 2 * 2 * blk_words * 4), s.words);
    try std.testing.expectEqual(@as(u64, 0x200000 + 2 * 2 * 2), s.scales);
    try std.testing.expectEqual(@as(u64, 0x400000), s.su);
    try std.testing.expectEqual(@as(u64, 0x500000 + 256 * 2), s.sv);
    try std.testing.expectEqual(@as(u32, 256), s.n);
    try std.testing.expectError(error.UnalignedTpShard, w.sliceRows(64, 128));

    const wm: DenseWeight = .{
        .words = 0x100000,
        .scales = 0x200000,
        .lut_fp16 = 0x300040,
        .lut_e4m3 = 0x301040,
        .su = 0x400000,
        .sv = 0x500000,
        .rowblk_rates = 0x600000,
        .rowblk_word_offs = 0x601000,
        .n = 512,
        .k = 256,
        .rate_x2 = 0,
    };
    const sm = try wm.sliceRows(256, 256);
    try std.testing.expect(sm.isMixed());
    try std.testing.expectEqual(@as(u64, 0x100000), sm.words);
    try std.testing.expectEqual(@as(u64, 0x200000 + 2 * 2 * 2), sm.scales);
    try std.testing.expectEqual(@as(u64, 0x500000 + 256 * 2), sm.sv);
    try std.testing.expectEqual(@as(u64, 0x600000 + 2), sm.rowblk_rates);
    try std.testing.expectEqual(@as(u64, 0x601000 + 2 * 8), sm.rowblk_word_offs);
    try std.testing.expectEqual(@as(u32, 4), pickSplitK(4096, 14336));
    try std.testing.expectEqual(@as(u32, 8), pickSplitK(1024, 1024));
    try std.testing.expectEqual(@as(u32, 1), pickSplitK(16384, 4096));
    // no divide by zero: n below 128 returns first; n = 128 is the smallest divisor
    try std.testing.expectEqual(@as(u32, 1), pickSplitK(0, 14336));
    try std.testing.expectEqual(@as(u32, 8), pickSplitK(128, 1024));
    try std.testing.expectEqual(@as(u32, 0), rowsPerBlock(3584, 5, 2)); // 280 one-row blocks
    try std.testing.expectEqual(@as(u32, 4), rowsPerBlock(3584, 5, 4));
    try std.testing.expectEqual(@as(u32, 4), rowsPerBlock(1024, 8, 8)); // 64 blocks a row: two groups
    try std.testing.expectEqual(@as(u32, 8), rowsPerBlock(248320, 1, 8));
    for (1..9) |rows| try std.testing.expect(rowsPerBlock(128, 1, rows) <= 8);
}

test {
    _ = moe_rt;
}
