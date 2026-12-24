//! NemoChonk CUDA SiOQ v0.9.8 multi-shard loader, validator, staging, and GEMM runner reusing shared CUDA kernels.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const kt = @import("kernel_types.zig");

pub const fmt = core.sioq_v098;
pub const hi6_kernels = cuda.sioq_hi6_lut64;
pub const hsq4_kernels = cuda.sioq_hsq4_g16;

pub const Kind = enum(u8) {
    native_bf16 = 0,
    native_fp32 = 1,
    hi6_lut64 = 2,
    hi6_g128 = 3,
    mxfp4_experts = 4,
};

pub const DeviceTensor = struct {
    kind: Kind,
    use_rot: bool,
    rot_seed_right: u64,
    rot_ptr: u64 = 0,
    num_experts: u32 = 0,
    rows: u32,
    cols: u32,
    data_ptr: u64,
    scale_ptr: u64 = 0,
    data_bytes: u64,
    scale_bytes: u64 = 0,
};

pub const RotKey = struct {
    seed: u64,
    k: u32,
};

/// Exact SplitMix64 step matching `sioq_math.c` (`splitmix64_next`).
pub fn splitmix64Next(state: *u64) u64 {
    state.* +%= 0x9E3779B97F4A7C15;
    var z: u64 = state.*;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

/// Deterministic FWHT-128 sign vector matching `sioq_gen_signs(seed, out.len, out)`.
pub fn genRotSigns(seed: u64, out: []f32) void {
    var st: u64 = seed;
    var bits: u64 = 0;
    for (out, 0..) |*dst, i| {
        if ((i & 63) == 0) bits = splitmix64Next(&st);
        dst.* = if (((bits >> @intCast(i & 63)) & 1) != 0) 1.0 else -1.0;
    }
}

/// Returns true iff `dir/model-00000.sioq` exists on disk.
pub fn dirHasSioq(io: std.Io, a: std.mem.Allocator, dir: []const u8) bool {
    const p = std.fs.path.join(a, &.{ dir, "model-00000.sioq" }) catch return false;
    defer a.free(p);
    std.Io.Dir.cwd().access(io, p, .{}) catch return false;
    return true;
}

/// Returns true for vision/MM projector tensors skipped in text-only serving mode.
pub fn isVisionTensor(name: []const u8) bool {
    return std.mem.startsWith(u8, name, "vision_encoder.") or
        std.mem.startsWith(u8, name, "patch_merger.") or
        std.mem.startsWith(u8, name, "pre_mm_projector_norm.") or
        std.mem.startsWith(u8, name, "vision_language_adapter.") or
        std.mem.startsWith(u8, name, "mm_embeddings.");
}

/// Returns true iff `abi` is an sm_80+ NVIDIA CUDA layout ABI supported by the shared kernels.
pub fn isCudaAbi(abi: u32) bool {
    return abi == @backingInt(fmt.LayoutAbi.nv_sm12x) or
        abi == @backingInt(fmt.LayoutAbi.nv_sm8x) or
        abi == @backingInt(fmt.LayoutAbi.nv_sm89) or
        abi == @backingInt(fmt.LayoutAbi.nv_sm90) or
        abi == @backingInt(fmt.LayoutAbi.nv_sm100);
}

fn fp16ScalesFiniteNonNeg(buf: []const u8) bool {
    if (buf.len == 0 or (buf.len & 1) != 0) return false;
    var i: usize = 0;
    while (i < buf.len) : (i += 2) {
        const h: u16 = @as(u16, buf[i]) | (@as(u16, buf[i + 1]) << 8);
        if ((h & 0x7C00) == 0x7C00) return false;
        if ((h & 0x8000) != 0 and (h & 0x7FFF) != 0) return false;
    }
    return true;
}

/// Fail-closed validation of one `SIOQ0001 v0.9.8` descriptor for NemoChonk CUDA staging.
pub fn validateDesc(d: *const fmt.TensorDesc, views: fmt.TensorViews) !struct { kind: Kind, use_rot: bool } {
    if (d.aux_bytes != 0) return error.UnsupportedSioqTensor;
    const data = views.data orelse return error.MissingTensor;

    if (d.tier == @backingInt(fmt.Tier.native_bf16)) {
        const need = std.math.mul(u64, d.rows, std.math.mul(u64, d.cols, 2) catch return error.Overflow) catch return error.Overflow;
        if (data.len != need) return error.InvalidShape;
        return .{ .kind = .native_bf16, .use_rot = false };
    }

    if (d.tier == @backingInt(fmt.Tier.native_fp32)) {
        const need = std.math.mul(u64, d.rows, std.math.mul(u64, d.cols, 4) catch return error.Overflow) catch return error.Overflow;
        if (data.len != need) return error.InvalidShape;
        return .{ .kind = .native_fp32, .use_rot = false };
    }

    const scales = views.scales orelse return error.MissingTensor;

    if (d.tier == @backingInt(fmt.Tier.mxfp4)) {
        if (d.scale_mode != @backingInt(fmt.ScaleMode.ue8m0_raw)) return error.UnsupportedSioqTier;
        if (d.rotation != 0) return error.UnsupportedSioqRotation;
        if (d.reserved[0] != 1) return error.UnsupportedSioqLayout;
        if (d.num_experts == 0 or d.rows == 0 or d.cols == 0 or (d.cols & 31) != 0) return error.InvalidShape;
        if (d.rows % d.num_experts != 0) return error.InvalidShape;
        const need_codes: usize = @as(usize, d.rows) * @as(usize, d.cols >> 1);
        const need_scales: usize = @as(usize, d.rows) * @as(usize, d.cols >> 5);
        if (data.len != need_codes or scales.len != need_scales) return error.InvalidShape;
        for (scales) |b| if (b == 0xFF) return error.InvalidSioqScale;
        return .{ .kind = .mxfp4_experts, .use_rot = false };
    }

    if (d.tier == @backingInt(fmt.Tier.hi6)) {
        if (d.rows == 0 or d.cols == 0 or (d.cols & 127) != 0 or d.cols > fmt.INT8_K_MAX) return error.InvalidShape;
        if (d.act_mode != @backingInt(fmt.ActMode.i8_blk128)) return error.UnsupportedSioqActMode;
        if (d.rotation > 1) return error.UnsupportedSioqRotation;
        const use_rot = (d.rotation == 1);
        if (use_rot and d.rot_seed_right == 0) return error.InvalidSioqRotSeed;
        const need_codes: usize = @as(usize, d.rows) * @as(usize, d.cols >> 2) * 3;
        const need_blk: usize = @as(usize, d.rows) * @as(usize, d.cols >> 7) * 2;
        if (data.len != need_codes) return error.InvalidShape;
        if (d.scale_mode == @backingInt(fmt.ScaleMode.hi6_lut64_g128)) {
            if (scales.len != 64 + need_blk) return error.InvalidShape;
            for (scales[0..64]) |b| if (b == 0x80) return error.InvalidSioqLut;
            if (!fp16ScalesFiniteNonNeg(scales[64..])) return error.InvalidSioqScale;
            return .{ .kind = .hi6_lut64, .use_rot = use_rot };
        }
        if (d.scale_mode == @backingInt(fmt.ScaleMode.hi_g128_f16)) {
            if (scales.len != need_blk) return error.InvalidShape;
            if (!fp16ScalesFiniteNonNeg(scales)) return error.InvalidSioqScale;
            return .{ .kind = .hi6_g128, .use_rot = use_rot };
        }
        return error.UnsupportedSioqTier;
    }

    return error.UnsupportedSioqTier;
}

/// Upload `src` into a new `DeviceBuffer` in `CUDA_STREAM_CHUNK_BYTES` (64 MiB) chunks.
pub fn uploadChunked(d: *const cuda.Driver, src: []const u8) !cuda.DeviceBuffer {
    var buf = try cuda.DeviceBuffer.alloc(d, @max(src.len, 16));
    errdefer buf.free();
    var off: usize = 0;
    while (off < src.len) {
        const take = @min(fmt.CUDA_STREAM_CHUNK_BYTES, src.len - off);
        try buf.upload(off, src[off..][0..take]);
        off += take;
    }
    return buf;
}

pub const StagedPack = struct {
    gpa: std.mem.Allocator,
    layout_abi: u32,
    tensors: std.StringHashMapUnmanaged(DeviceTensor) = .empty,
    buffers: std.ArrayList(cuda.DeviceBuffer) = .empty,
    rot_bufs: std.AutoHashMapUnmanaged(RotKey, cuda.DeviceBuffer) = .empty,
    device_bytes: u64 = 0,
    max_k: u32 = 0,
    max_n: u32 = 0,
    ignored_vision_tensors: usize = 0,

    pub fn load(gpa: std.mem.Allocator, d: *const cuda.Driver, dir: []const u8) !StagedPack {
        return loadFiltered(gpa, d, dir, null);
    }

    pub fn loadFiltered(
        gpa: std.mem.Allocator,
        d: *const cuda.Driver,
        dir: []const u8,
        skip_fn: ?*const fn ([]const u8) bool,
    ) !StagedPack {
        var loader = try fmt.SioqLoader.open(dir);
        defer loader.close();
        if (!isCudaAbi(loader.header.layout_abi)) return error.UnsupportedSioqAbi;
        var out = StagedPack{ .gpa = gpa, .layout_abi = loader.header.layout_abi };
        errdefer out.deinit();

        for (loader.descs) |*desc| {
            const raw_name = desc.nameSlice();
            if (skip_fn) |sf| {
                if (sf(raw_name)) {
                    out.ignored_vision_tensors += 1;
                    continue;
                }
            }
            const views = try loader.tensorViews(desc);
            const v = try validateDesc(desc, views);
            const data_bytes = views.data orelse return error.MissingTensor;
            const name_dup = try gpa.dupe(u8, raw_name);
            errdefer gpa.free(name_dup);

            var d_buf = try uploadChunked(d, data_bytes);
            errdefer d_buf.free();
            try out.buffers.append(gpa, d_buf);
            out.device_bytes += data_bytes.len;

            var s_ptr: u64 = 0;
            var s_len: u64 = 0;
            if (views.scales) |sc_bytes| {
                var s_buf = try uploadChunked(d, sc_bytes);
                errdefer s_buf.free();
                try out.buffers.append(gpa, s_buf);
                s_ptr = s_buf.ptr;
                s_len = sc_bytes.len;
                out.device_bytes += sc_bytes.len;
            }

            const rot_ptr: u64 = if (v.use_rot)
                try out.getOrUploadRotSigns(d, desc.rot_seed_right, desc.cols)
            else
                0;
            if (v.kind == .hi6_lut64 or v.kind == .hi6_g128) {
                out.max_k = @max(out.max_k, desc.cols);
                if (!std.mem.eql(u8, raw_name, "output.weight") and !std.mem.eql(u8, raw_name, "output")) {
                    out.max_n = @max(out.max_n, desc.rows);
                }
            }

            const gop = try out.tensors.getOrPut(gpa, name_dup);
            if (gop.found_existing) return error.DuplicateTensor;
            gop.value_ptr.* = .{
                .kind = v.kind,
                .use_rot = v.use_rot,
                .rot_seed_right = desc.rot_seed_right,
                .rot_ptr = rot_ptr,
                .num_experts = desc.num_experts,
                .rows = desc.rows,
                .cols = desc.cols,
                .data_ptr = d_buf.ptr,
                .scale_ptr = s_ptr,
                .data_bytes = data_bytes.len,
                .scale_bytes = s_len,
            };
        }
        return out;
    }

    pub fn getOrUploadRotSigns(self: *StagedPack, d: *const cuda.Driver, seed: u64, k: u32) !u64 {
        if ((k & 127) != 0) return error.InvalidShape;
        const key: RotKey = .{ .seed = seed, .k = k };
        if (self.rot_bufs.get(key)) |b| return b.ptr;
        const host = try self.gpa.alloc(f32, k);
        defer self.gpa.free(host);
        genRotSigns(seed, host);
        const bytes = std.mem.sliceAsBytes(host);
        var buf = try uploadChunked(d, bytes);
        errdefer buf.free();
        try self.rot_bufs.put(self.gpa, key, buf);
        self.device_bytes += bytes.len;
        return buf.ptr;
    }

    pub fn lookup(self: *const StagedPack, name: []const u8) ?DeviceTensor {
        if (self.tensors.get(name)) |t| return t;
        var buf: [256]u8 = undefined;
        if (std.mem.endsWith(u8, name, ".weight")) {
            if (self.tensors.get(name[0 .. name.len - ".weight".len])) |t| return t;
        } else {
            const with_w = std.fmt.bufPrint(&buf, "{s}.weight", .{name}) catch return null;
            if (self.tensors.get(with_w)) |t| return t;
        }
        return null;
    }

    pub fn lookupExpert(self: *const StagedPack, prefix: []const u8, proj: []const u8) ?DeviceTensor {
        var b: [256]u8 = undefined;
        if (std.fmt.bufPrint(&b, "{s}.experts.{s}", .{ prefix, proj })) |k| {
            if (self.tensors.get(k)) |t| return t;
        } else |_| {}
        if (std.fmt.bufPrint(&b, "{s}.experts.{s}.weight", .{ prefix, proj })) |k| {
            if (self.tensors.get(k)) |t| return t;
        } else |_| {}
        if (std.fmt.bufPrint(&b, "{s}.ffn.experts.{s}", .{ prefix, proj })) |k| {
            if (self.tensors.get(k)) |t| return t;
        } else |_| {}
        return null;
    }

    pub fn deinit(self: *StagedPack) void {
        var rit = self.rot_bufs.valueIterator();
        while (rit.next()) |b| b.free();
        self.rot_bufs.deinit(self.gpa);
        var it = self.tensors.keyIterator();
        while (it.next()) |kp| self.gpa.free(kp.*);
        self.tensors.deinit(self.gpa);
        for (self.buffers.items) |*b| b.free();
        self.buffers.deinit(self.gpa);
    }
};

/// Live CUDA SiOQ v0.9.8 execution runner (`HI6_LUT64` + uniform `HI6_G128`) for NemoChonk.
pub const Runner = struct {
    hsq4: hsq4_kernels.Kernels,
    hi6: hi6_kernels.Kernels,
    act_i8: cuda.DeviceBuffer,
    act_scales: cuda.DeviceBuffer,
    out_f32: cuda.DeviceBuffer,
    dummy_rot: cuda.DeviceBuffer,
    max_rows: u32,
    max_k: u32,
    max_out_elems: usize,

    pub fn init(
        d: *const cuda.Driver,
        max_rows: u32,
        max_k: u32,
        max_layer_n: u32,
        max_logit_rows: u32,
        vocab: u32,
    ) !Runner {
        if (max_rows == 0 or max_k == 0 or max_layer_n == 0) return error.InvalidSioqScratch;
        var hsq4 = try hsq4_kernels.Kernels.load(d);
        errdefer hsq4.unload();
        var hi6 = try hi6_kernels.Kernels.load(d);
        errdefer hi6.unload();

        const r: usize = max_rows;
        const k: usize = max_k;
        const max_out_elems: usize = @max(@as(usize, max_rows) * max_layer_n, @as(usize, max_logit_rows) * vocab);
        var act_i8 = try cuda.DeviceBuffer.alloc(d, r * k);
        errdefer act_i8.free();
        var act_scales = try cuda.DeviceBuffer.alloc(d, r * @max(@as(usize, 1), k >> 7) * @sizeOf(f32));
        errdefer act_scales.free();
        var out_f32 = try cuda.DeviceBuffer.alloc(d, max_out_elems * @sizeOf(f32));
        errdefer out_f32.free();
        var dummy_rot = try cuda.DeviceBuffer.alloc(d, 16);
        errdefer dummy_rot.free();
        const zeros: [16]u8 = @splat(0);
        try dummy_rot.upload(0, &zeros);

        return .{
            .hsq4 = hsq4,
            .hi6 = hi6,
            .act_i8 = act_i8,
            .act_scales = act_scales,
            .out_f32 = out_f32,
            .dummy_rot = dummy_rot,
            .max_rows = max_rows,
            .max_k = max_k,
            .max_out_elems = max_out_elems,
        };
    }

    pub fn deinit(self: *Runner) void {
        self.dummy_rot.free();
        self.out_f32.free();
        self.act_scales.free();
        self.act_i8.free();
        self.hi6.unload();
        self.hsq4.unload();
        self.* = undefined;
    }

    pub fn project(
        self: *const Runner,
        s: cuda.Stream,
        w: kt.SioqWeight,
        x: u64,
        y: u64,
        rows: u32,
        x_stride: u32,
        y_stride: u32,
        out_f32: bool,
    ) !void {
        if (rows == 0 or w.N == 0) return;
        if (rows > self.max_rows or w.K > self.max_k or (w.K & 127) != 0) return error.InvalidShape;
        const rot_ptr: u64 = if (w.use_rot) w.rot_ptr else self.dummy_rot.ptr;
        try self.hsq4.quantize(s, x, rot_ptr, self.act_i8.ptr, self.act_scales.ptr, rows, w.K, x_stride, w.use_rot, true, false);

        const direct_f32 = out_f32 and (y_stride == w.N);
        const dst_ptr = if (direct_f32) y else self.out_f32.ptr;
        if (!direct_f32 and @as(usize, rows) * w.N > self.max_out_elems) return error.InvalidShape;

        switch (w.kind) {
            .hi6_lut64 => try self.hi6.hi6Lut64Gemm(s, self.act_i8.ptr, self.act_scales.ptr, w.data_ptr, w.scale_ptr, dst_ptr, rows, w.N, w.K),
            .hi6_g128 => try self.hsq4.hi6UnifGemm(s, self.act_i8.ptr, self.act_scales.ptr, w.data_ptr, w.scale_ptr, dst_ptr, rows, w.N, w.K),
        }

        if (!direct_f32) {
            try self.hsq4.castOut(s, self.out_f32.ptr, y, rows, w.N, y_stride, if (out_f32) .f32 else .bf16);
        }
    }
};

test "nemochonk cuda_sioq ABI gate and fail-closed HI6_LUT64/HI6_G128/MXFP4 validation" {
    try std.testing.expect(isCudaAbi(@backingInt(fmt.LayoutAbi.nv_sm12x)));
    try std.testing.expect(isCudaAbi(@backingInt(fmt.LayoutAbi.nv_sm8x)));
    try std.testing.expect(!isCudaAbi(@backingInt(fmt.LayoutAbi.nv_sm70)));
    try std.testing.expect(!isCudaAbi(@backingInt(fmt.LayoutAbi.apple_nax)));
    try std.testing.expect(!isCudaAbi(@backingInt(fmt.LayoutAbi.amd_gfx115x)));

    var signs: [128]f32 = undefined;
    genRotSigns(0xDEADBEEF12345678, &signs);
    for (signs) |v| try std.testing.expect(v == 1.0 or v == -1.0);

    var desc = std.mem.zeroes(fmt.TensorDesc);
    desc.tier = @backingInt(fmt.Tier.hi6);
    desc.scale_mode = @backingInt(fmt.ScaleMode.hi6_lut64_g128);
    desc.act_mode = @backingInt(fmt.ActMode.i8_blk128);
    desc.rows = 1;
    desc.cols = 128;
    var codes: [96]u8 = @splat(0);
    var scales: [66]u8 = @splat(0);
    scales[64] = 0x00;
    scales[65] = 0x3C;
    try std.testing.expectEqual(Kind.hi6_lut64, (try validateDesc(&desc, .{ .data = &codes, .scales = &scales, .aux = null })).kind);
    scales[3] = 0x80;
    try std.testing.expectError(error.InvalidSioqLut, validateDesc(&desc, .{ .data = &codes, .scales = &scales, .aux = null }));

    desc.scale_mode = @backingInt(fmt.ScaleMode.hi_g128_f16);
    var g_scales = [_]u8{ 0x00, 0x3C };
    try std.testing.expectEqual(Kind.hi6_g128, (try validateDesc(&desc, .{ .data = &codes, .scales = &g_scales, .aux = null })).kind);
    g_scales = .{ 0x00, 0x7C };
    try std.testing.expectError(error.InvalidSioqScale, validateDesc(&desc, .{ .data = &codes, .scales = &g_scales, .aux = null }));

    var mx = std.mem.zeroes(fmt.TensorDesc);
    mx.tier = @backingInt(fmt.Tier.mxfp4);
    mx.scale_mode = @backingInt(fmt.ScaleMode.ue8m0_raw);
    mx.num_experts = 2;
    mx.rows = 4;
    mx.cols = 64;
    mx.reserved[0] = 1;
    const mx_codes: [128]u8 = @splat(0x31);
    var mx_scales: [8]u8 = @splat(120);
    try std.testing.expectEqual(Kind.mxfp4_experts, (try validateDesc(&mx, .{ .data = &mx_codes, .scales = &mx_scales, .aux = null })).kind);
    mx_scales[7] = 0xFF;
    try std.testing.expectError(error.InvalidSioqScale, validateDesc(&mx, .{ .data = &mx_codes, .scales = &mx_scales, .aux = null }));

    comptime {
        _ = &StagedPack.loadFiltered;
        _ = &StagedPack.getOrUploadRotSigns;
        _ = &Runner.init;
        _ = &Runner.project;
        _ = &hsq4_kernels.Kernels.load;
        _ = &hi6_kernels.Kernels.load;
    }
}
