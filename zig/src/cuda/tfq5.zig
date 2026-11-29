//! Shared CUDA TFQ5 (`PWV5` v5 + `TFP5` v5, 1.5..5.0 bpw Gaussian Trellis) runtime, Split-K decode, and MMA prefill.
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

/// One dense TFQ5 matrix `[n, k]` on device (`rate_x2 in 3..10`, optional `su[k]` and `sv[n]` fp16 scales).
pub const DenseWeight = struct {
    words: u64,
    scales: u64,
    lut_fp16: u64,
    lut_e4m3: u64,
    su: u64 = 0,
    sv: u64 = 0,
    n: u32,
    k: u32,
    rate_x2: u8,

    /// Zero-copy Col-TP view of output rows `[from, from + count)` (must be 128-aligned).
    pub fn sliceRows(w: DenseWeight, from: u32, count: u32) !DenseWeight {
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

/// Picks a Split-K factor in `1..8` that saturates SMs for small output-block counts while bounding partials.
pub fn pickSplitK(n: u32, k: u32, rows: usize) u32 {
    if (rows > 4 or n < 128 or k < 256) return 1;
    const nbr: u32 = n >> 7;
    const nbc: u32 = k >> 7;
    const target_blocks: u32 = 128;
    const active: u32 = nbr * @as(u32, @intCast(rows));
    if (active >= target_blocks) return 1;
    const want = (target_blocks + active - 1) / active;
    return @max(@as(u32, 1), @min(@as(u32, 8), @min(want, nbc)));
}

fn rateIndex(rate_x2: u8) !usize {
    if (!tfq5.validRateX2(rate_x2)) return error.InvalidTfq5Rate;
    return @as(usize, rate_x2 - 3);
}

const decode_names = [8][:0]const u8{
    "tf_tfq5_decode_r3", "tf_tfq5_decode_r4", "tf_tfq5_decode_r5", "tf_tfq5_decode_r6",
    "tf_tfq5_decode_r7", "tf_tfq5_decode_r8", "tf_tfq5_decode_r9", "tf_tfq5_decode_r10",
};
const prefill_f16_names = [8][:0]const u8{
    "tf_tfq5_prefill_f16_r3", "tf_tfq5_prefill_f16_r4", "tf_tfq5_prefill_f16_r5", "tf_tfq5_prefill_f16_r6",
    "tf_tfq5_prefill_f16_r7", "tf_tfq5_prefill_f16_r8", "tf_tfq5_prefill_f16_r9", "tf_tfq5_prefill_f16_r10",
};
const prefill_fp8_names = [8][:0]const u8{
    "tf_tfq5_prefill_fp8_r3", "tf_tfq5_prefill_fp8_r4", "tf_tfq5_prefill_fp8_r5", "tf_tfq5_prefill_fp8_r6",
    "tf_tfq5_prefill_fp8_r7", "tf_tfq5_prefill_fp8_r8", "tf_tfq5_prefill_fp8_r9", "tf_tfq5_prefill_fp8_r10",
};

/// Compiled TFQ5 CUDA module with preallocated prefill rotation and Split-K reduction scratch buffers.
pub const Kernels = struct {
    d: *const Driver,
    mod: Module,
    fwht_x: Function,
    reduce_sv: Function,
    decode: [8]Function,
    prefill_f16: [8]Function,
    prefill_fp8: [8]Function,
    xrot: ?DeviceBuffer = null,
    xrot_elems: usize = 0,
    partials: ?DeviceBuffer = null,
    partials_floats: usize = 0,

    pub fn load(d: *const Driver) !Kernels {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var mod = try Module.load(d, kernels.tfq5);
        errdefer mod.unload();
        var dec: [8]Function = undefined;
        var pf16: [8]Function = undefined;
        var pf8: [8]Function = undefined;
        for (0..8) |i| {
            dec[i] = try mod.function(decode_names[i]);
            pf16[i] = try mod.function(prefill_f16_names[i]);
            pf8[i] = try mod.function(prefill_fp8_names[i]);
        }
        return .{
            .d = d,
            .mod = mod,
            .fwht_x = try mod.function("tf_tfq5_fwht_x"),
            .reduce_sv = try mod.function("tf_tfq5_reduce_sv"),
            .decode = dec,
            .prefill_f16 = pf16,
            .prefill_fp8 = pf8,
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

    pub fn unload(k: *Kernels) void {
        if (k.xrot) |*b| b.free();
        if (k.partials) |*b| b.free();
        k.mod.unload();
        k.* = undefined;
    }

    /// Warp-level Split-K decode (`split_k == 0` picks automatic Split-K; fused `su`/`sv` FWHT-128).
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
        const idx = try rateIndex(w.rate_x2);
        const nbc: u32 = w.k >> 7;
        const split_k: u32 = if (split_k_req == 0) pickSplitK(w.n, w.k, rows) else @min(split_k_req, nbc);
        const parts_ptr: u64 = if (split_k > 1) blk: {
            const need = try std.math.mul(usize, rows * @as(usize, w.n), split_k);
            if (need > k.partials_floats) return error.Tfq5ScratchNotReserved;
            break :blk (k.partials orelse return error.Tfq5ScratchNotReserved).ptr;
        } else 0;

        {
            var a: launch_.Args = .{};
            a.add(w.words);
            a.add(w.scales);
            a.add(w.lut_fp16);
            a.add(w.su);
            a.add(w.sv);
            a.add(x);
            a.add(out);
            a.add(parts_ptr);
            a.add(w.n);
            a.add(w.k);
            a.add(@as(u32, @intCast(ldx)));
            a.add(@as(u32, @intCast(ldo)));
            a.add(split_k);
            a.add(@as(u32, @intFromBool(in_f32)));
            a.add(@as(u32, @intFromBool(out_f32)));
            try launch_.launch(
                k.decode[idx],
                .{ .grid = .{ .x = w.n >> 7, .y = split_k, .z = @intCast(rows) }, .block = .{ .x = 256 } },
                stream,
                &a,
            );
        }
        if (split_k > 1) {
            var a: launch_.Args = .{};
            a.add(parts_ptr);
            a.add(w.sv);
            a.add(out);
            a.add(w.n);
            a.add(@as(u32, @intCast(ldo)));
            a.add(split_k);
            a.add(@as(u32, @intFromBool(out_f32)));
            try launch_.launch(
                k.reduce_sv,
                .{ .grid = .{ .x = w.n >> 7, .y = @intCast(rows) }, .block = .{ .x = 32 } },
                stream,
                &a,
            );
        }
    }

    /// `BM=64, BN=128` Tensor Core prefill GEMM (`fp16` `m16n8k16` or `fp8` `m16n8k32` on `sm_89+`).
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
            {
                var a: launch_.Args = .{};
                a.add(x_off);
                a.add(w.su);
                a.add(xrot.ptr);
                a.add(w.k);
                a.add(@as(u32, @intCast(ldx)));
                a.add(@as(u32, @intFromBool(in_f32)));
                try launch_.launch(
                    k.fwht_x,
                    .{ .grid = .{ .x = nbc, .y = @intCast(take) }, .block = .{ .x = 32 } },
                    stream,
                    &a,
                );
            }
            {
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
                try launch_.launch(
                    f,
                    .{ .grid = .{ .x = w.n >> 7, .y = @intCast((take + 63) / 64) }, .block = .{ .x = 256 } },
                    stream,
                    &a,
                );
            }
            done += take;
        }
    }

    /// Auto-dispatches Split-K decode (`rows <= 8`) or `BM=64, BN=128` Tensor Core prefill (`rows > 8`).
    pub fn dense(
        k: *const Kernels,
        stream: Stream,
        w: DenseWeight,
        x: u64,
        ldx: usize,
        out: u64,
        ldo: usize,
        rows: usize,
        in_f32: bool,
        out_f32: bool,
        prefill_kind: PrefillKind,
    ) !void {
        if (rows <= 8) {
            return k.matvecDecode(stream, w, x, ldx, out, ldo, rows, 0, in_f32, out_f32);
        }
        return k.gemmPrefill(stream, w, x, ldx, out, ldo, rows, prefill_kind, in_f32, out_f32);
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

/// Collection of `TFP5` v5 dense shards uploaded to device memory with O(1) tensor lookup.
pub const Tfp5Store = struct {
    gpa: std.mem.Allocator,
    tables: UploadedTables,
    buffers: std.ArrayList(DeviceBuffer) = .empty,
    tensors: std.StringHashMapUnmanaged(DenseWeight) = .empty,
    bytes: usize = 0,

    pub fn loadFile(gpa: std.mem.Allocator, io: std.Io, d: *const Driver, dir: []const u8, file: []const u8) !Tfp5Store {
        const path = try std.fs.path.join(gpa, &.{ dir, file });
        defer gpa.free(path);
        const tables = try uploadTables(gpa, io, d, dir);
        var store: Tfp5Store = .{ .gpa = gpa, .tables = tables, .bytes = tables.buf.len };
        errdefer store.deinit();
        try store.addFile(io, d, path);
        return store;
    }

    pub fn addFile(store: *Tfp5Store, io: std.Io, d: *const Driver, path: []const u8) !void {
        var f = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer f.close(io);
        const stat = try f.stat(io);
        const len: usize = std.math.cast(usize, stat.size) orelse return error.InvalidTfq5Shard;
        var map = try std.Io.File.MemoryMap.create(io, f, .{ .len = len, .protection = .{ .read = true, .write = false }, .populate = false });
        defer map.destroy(io);
        const parsed = try tfq5.validateTfp5Shard(map.memory);
        const h = parsed.header;
        const sc_slice = map.memory[@intCast(h.off_scales)..][0 .. @as(usize, @intCast(h.total_scale_halfs)) * 2];
        const su_sv_slice = map.memory[@intCast(h.off_su_sv)..@intCast(h.off_weights)];
        const w_slice = map.memory[@intCast(h.off_weights)..][0 .. @as(usize, @intCast(h.total_weight_words)) * 4];

        var d_sc = try DeviceBuffer.fromHost(d, sc_slice);
        errdefer d_sc.free();
        var d_susv: ?DeviceBuffer = if (su_sv_slice.len > 0) try DeviceBuffer.fromHost(d, su_sv_slice) else null;
        errdefer if (d_susv) |*b| b.free();
        var d_w = try DeviceBuffer.fromHost(d, w_slice);
        errdefer d_w.free();

        const susv_ptr: u64 = if (d_susv) |b| b.ptr else 0;
        for (parsed.metas) |m| {
            const name = fmt.canonicalName(m.nameSlice());
            if (store.tensors.contains(name)) return error.DuplicateTfq5Tensor;
            const owned = try store.gpa.dupe(u8, name);
            errdefer store.gpa.free(owned);
            try store.tensors.put(store.gpa, owned, .{
                .words = d_w.ptr + m.word_off * 4,
                .scales = d_sc.ptr + @as(u64, m.sc_off) * 2,
                .lut_fp16 = store.tables.lutFp16Ptr(),
                .lut_e4m3 = store.tables.lutE4m3Ptr(),
                .su = if (m.hasSu()) susv_ptr + @as(u64, m.su_off) * 2 else 0,
                .sv = if (m.hasSv()) susv_ptr + @as(u64, m.sv_off) * 2 else 0,
                .n = m.r,
                .k = m.c,
                .rate_x2 = @intCast(m.rate_x2),
            });
        }
        try store.buffers.append(store.gpa, d_sc);
        if (d_susv) |b| try store.buffers.append(store.gpa, b);
        try store.buffers.append(store.gpa, d_w);
        store.bytes += sc_slice.len + su_sv_slice.len + w_slice.len;
    }

    pub fn get(store: *const Tfp5Store, name: []const u8) ?DenseWeight {
        return store.tensors.get(fmt.canonicalName(name));
    }

    pub fn deinit(store: *Tfp5Store) void {
        var it = store.tensors.keyIterator();
        while (it.next()) |key| store.gpa.free(key.*);
        store.tensors.deinit(store.gpa);
        for (store.buffers.items) |*b| b.free();
        store.buffers.deinit(store.gpa);
        store.tables.deinit();
        store.* = undefined;
    }
};

test "CUDA TFQ5: DenseWeight.sliceRows Col-TP offsets, sv slicing, and Split-K heuristic" {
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
    try std.testing.expectEqual(@as(u32, 4), pickSplitK(4096, 14336, 1));
    try std.testing.expectEqual(@as(u32, 1), pickSplitK(14336, 4096, 8));
}
