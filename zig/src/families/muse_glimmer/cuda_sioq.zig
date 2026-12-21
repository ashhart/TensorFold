//! Muse-Glimmer-1.5-30B CUDA `SIOQ0001 v0.9.8` multi-shard loader, fail-closed validator, 64 MiB-chunked VRAM staging
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const cfg_mod = @import("cuda_config.zig");
pub const fmt = core.sioq_v098;
pub const hi6_kernels = cuda.sioq_hi6_lut64;
pub const hsq4_kernels = cuda.sioq_hsq4_g16;

pub const Kind = enum(u8) {
    native_bf16 = 0,
    hi6_lut64 = 1,
    hsq4_gauss_g16 = 2,
};

pub const DeviceTensor = struct {
    kind: Kind,
    blk128: bool,
    use_rot: bool,
    rot_seed_right: u64,
    rot_ptr: u64 = 0,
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

/// Exact SplitMix64 step matching `sioq/src/core/sioq_math.c` (`splitmix64_next`).
pub fn splitmix64Next(state: *u64) u64 {
    state.* +%= 0x9E3779B97F4A7C15;
    var z: u64 = state.*;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

/// Exact deterministic FWHT-128 sign vector matching `sioq_gen_signs(seed, out.len, out)`.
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

/// Returns true iff `abi` is a supported NVIDIA CUDA layout ABI.
pub fn isCudaAbi(abi: u32) bool {
    return abi == @backingInt(fmt.LayoutAbi.nv_sm12x) or
        abi == @backingInt(fmt.LayoutAbi.nv_sm8x) or
        abi == @backingInt(fmt.LayoutAbi.nv_sm89) or
        abi == @backingInt(fmt.LayoutAbi.nv_sm90) or
        abi == @backingInt(fmt.LayoutAbi.nv_sm100);
}

/// Computes total staged bytes inside a `SIOQ0001 v0.9.8` directory without GPU allocation. Pass `skip_fn = null` when
pub fn weightBytes(dir: []const u8, skip_fn: ?*const fn ([]const u8) bool) !u64 {
    var loader = try fmt.SioqLoader.open(dir);
    defer loader.close();
    if (!isCudaAbi(loader.header.layout_abi)) return error.UnsupportedSioqAbi;
    var total: u64 = 0;
    for (loader.descs) |*desc| {
        if (skip_fn) |sf| if (sf(desc.nameSlice())) continue;
        const views = try loader.tensorViews(desc);
        _ = try validateDesc(desc, views);
        total += desc.data_bytes + desc.scale_bytes;
    }
    return total;
}

/// Computes total text-only staged bytes inside a `SIOQ0001 v0.9.8` directory without GPU allocation.
pub fn textWeightBytes(dir: []const u8, skip_fn: *const fn ([]const u8) bool) !u64 {
    return weightBytes(dir, skip_fn);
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

/// Fail-closed validation of one `SIOQ0001 v0.9.8` descriptor for Muse-Glimmer CUDA staging.
pub fn validateDesc(d: *const fmt.TensorDesc, views: fmt.TensorViews) !struct { kind: Kind, blk128: bool, use_rot: bool } {
    if (d.aux_bytes != 0) return error.UnsupportedSioqTensor;
    if (d.tier == @backingInt(fmt.Tier.native_bf16)) {
        const data = views.data orelse return error.MissingTensor;
        const need = std.math.mul(u64, d.rows, std.math.mul(u64, d.cols, 2) catch return error.Overflow) catch return error.Overflow;
        if (data.len != need) return error.InvalidShape;
        return .{ .kind = .native_bf16, .blk128 = false, .use_rot = false };
    }
    if (d.rows == 0 or d.cols == 0 or (d.cols & 127) != 0 or d.cols > fmt.INT8_K_MAX) return error.InvalidShape;
    if (d.rotation > 1) return error.UnsupportedSioqRotation;
    const use_rot = (d.rotation == 1);
    if (use_rot and d.rot_seed_right == 0) return error.InvalidSioqRotSeed;
    const codes = views.data orelse return error.MissingTensor;
    const scales = views.scales orelse return error.MissingTensor;

    if (d.tier == @backingInt(fmt.Tier.hi6)) {
        if (d.scale_mode != @backingInt(fmt.ScaleMode.hi6_lut64_g128)) return error.UnsupportedSioqTier;
        if (d.act_mode != @backingInt(fmt.ActMode.i8_blk128)) return error.UnsupportedSioqActMode;
        const need_codes: usize = @as(usize, d.rows) * @as(usize, d.cols >> 2) * 3;
        const need_blk: usize = @as(usize, d.rows) * @as(usize, d.cols >> 7) * 2;
        if (codes.len != need_codes or scales.len != 64 + need_blk) return error.InvalidShape;
        for (scales[0..64]) |b| if (b == 0x80) return error.InvalidSioqLut;
        if (!fp16ScalesFiniteNonNeg(scales[64..])) return error.InvalidSioqScale;
        return .{ .kind = .hi6_lut64, .blk128 = true, .use_rot = use_rot };
    }

    if (d.tier == @backingInt(fmt.Tier.hsq4)) {
        if (d.scale_mode != @backingInt(fmt.ScaleMode.hsq4_row_u4_g16)) return error.UnsupportedSioqTier;
        if (d.act_mode != @backingInt(fmt.ActMode.i8_rot) and d.act_mode != @backingInt(fmt.ActMode.i8_blk128)) {
            return error.UnsupportedSioqActMode;
        }
        const need_codes: usize = @as(usize, d.rows) * @as(usize, d.cols >> 1);
        const need_super: usize = @as(usize, d.rows) * 2;
        const need_sub: usize = @as(usize, d.rows) * @as(usize, d.cols >> 5);
        if (codes.len != need_codes or scales.len != need_super + need_sub) return error.InvalidShape;
        if (!fp16ScalesFiniteNonNeg(scales[0..need_super])) return error.InvalidSioqScale;
        return .{
            .kind = .hsq4_gauss_g16,
            .blk128 = (d.act_mode == @backingInt(fmt.ActMode.i8_blk128)),
            .use_rot = use_rot,
        };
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
        var out = StagedPack{
            .gpa = gpa,
            .layout_abi = loader.header.layout_abi,
        };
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
            const name_dup = try gpa.dupe(u8, raw_name);
            errdefer gpa.free(name_dup);

            const data_bytes = views.data.?;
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

            const rot_ptr: u64 = if (v.use_rot) try out.getOrUploadRotSigns(d, desc.rot_seed_right, desc.cols) else 0;
            if (v.kind != .native_bf16) {
                out.max_k = @max(out.max_k, desc.cols);
                out.max_n = @max(out.max_n, desc.rows);
            }

            const gop = try out.tensors.getOrPut(gpa, name_dup);
            if (gop.found_existing) return error.DuplicateTensor;
            gop.value_ptr.* = .{
                .kind = v.kind,
                .blk128 = v.blk128,
                .use_rot = v.use_rot,
                .rot_seed_right = desc.rot_seed_right,
                .rot_ptr = rot_ptr,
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

    /// Look up tensor by exact name or stem (with/without `.weight` suffix).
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

/// Live CUDA SiOQ v0.9.8 execution runner (`HI6_LUT64` + `HSQ4_GAUSS_G16`) for Muse-Glimmer.
pub const Runner = struct {
    hsq4: hsq4_kernels.Kernels,
    hi6: ?hi6_kernels.Kernels = null,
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
        is_sm70: bool,
    ) !Runner {
        if (max_rows == 0 or max_k == 0 or max_layer_n == 0) return error.InvalidSioqScratch;
        var hsq4 = try hsq4_kernels.Kernels.load(d);
        errdefer hsq4.unload();
        if (is_sm70) return error.UnsupportedSioqArch;
        var hi6: ?hi6_kernels.Kernels = try hi6_kernels.Kernels.load(d);
        errdefer if (hi6) |*k| k.unload();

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
        if (self.hi6) |*k| k.unload();
        self.hsq4.unload();
        self.* = undefined;
    }

    /// Execute `y[rows, N] = x[rows, K] @ W[N, K]^T` on a quantized `HI6_LUT64` or `HSQ4_GAUSS_G16` tensor.
    pub fn project(
        self: *const Runner,
        s: cuda.Stream,
        mat: DeviceTensor,
        x: u64,
        y: u64,
        rows: u32,
        x_stride: u32,
        y_stride: u32,
        dtype: cfg_mod.Dtype,
        out_f32: bool,
    ) !void {
        if (rows == 0) return;
        const n = mat.rows;
        const k = mat.cols;
        if (rows > self.max_rows or k > self.max_k or (k & 127) != 0) return error.InvalidShape;
        const rot_ptr: u64 = if (mat.use_rot) mat.rot_ptr else self.dummy_rot.ptr;
        try self.hsq4.quantize(
            s,
            x,
            rot_ptr,
            self.act_i8.ptr,
            self.act_scales.ptr,
            rows,
            k,
            x_stride,
            mat.use_rot,
            mat.blk128,
            dtype == .fp16,
        );

        const direct_f32 = out_f32 and (y_stride == n);
        const dst_ptr = if (direct_f32) y else self.out_f32.ptr;
        if (!direct_f32 and @as(usize, rows) * n > self.max_out_elems) return error.InvalidShape;

        switch (mat.kind) {
            .hi6_lut64 => {
                if (self.hi6) |k80| {
                    try k80.hi6Lut64Gemm(s, self.act_i8.ptr, self.act_scales.ptr, mat.data_ptr, mat.scale_ptr, dst_ptr, rows, n, k);
                } else {
                    return error.BuiltWithoutKernels;
                }
            },
            .hsq4_gauss_g16 => {
                try self.hsq4.hsq4G16Gemm(s, self.act_i8.ptr, self.act_scales.ptr, mat.data_ptr, mat.scale_ptr, dst_ptr, rows, n, k, mat.blk128);
            },
            .native_bf16 => return error.UnsupportedSioqTier,
        }

        if (!direct_f32) {
            const out_dt: hsq4_kernels.OutDtype = if (out_f32) .f32 else if (dtype == .fp16) .fp16 else .bf16;
            try self.hsq4.castOut(s, self.out_f32.ptr, y, rows, n, y_stride, out_dt);
        }
    }
};

test "muse_glimmer cuda_sioq ABI gate, SplitMix64 sign parity, and fail-closed descriptor validation" {
    try std.testing.expect(isCudaAbi(@backingInt(fmt.LayoutAbi.nv_sm12x)));
    try std.testing.expect(!isCudaAbi(@backingInt(fmt.LayoutAbi.nv_sm70)));
    try std.testing.expect(!isCudaAbi(@backingInt(fmt.LayoutAbi.apple_nax)));
    try std.testing.expect(!isCudaAbi(@backingInt(fmt.LayoutAbi.amd_gfx115x)));

    var signs: [128]f32 = undefined;
    genRotSigns(0x123456789ABCDEF0, &signs);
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
    scales[65] = 0x3C; // 1.0
    const ok = try validateDesc(&desc, .{ .data = &codes, .scales = &scales, .aux = null });
    try std.testing.expectEqual(Kind.hi6_lut64, ok.kind);

    // Forbidden 0x80 byte in LUT64 must fail closed
    scales[10] = 0x80;
    try std.testing.expectError(error.InvalidSioqLut, validateDesc(&desc, .{ .data = &codes, .scales = &scales, .aux = null }));
    scales[10] = 0;

    // NaN FP16 scale must fail closed
    scales[64] = 0x01;
    scales[65] = 0x7E;
    try std.testing.expectError(error.InvalidSioqScale, validateDesc(&desc, .{ .data = &codes, .scales = &scales, .aux = null }));

    // HSQ4_GAUSS_G16 validation (both I8_ROT and I8_BLK128)
    var hsq = std.mem.zeroes(fmt.TensorDesc);
    hsq.tier = @backingInt(fmt.Tier.hsq4);
    hsq.scale_mode = @backingInt(fmt.ScaleMode.hsq4_row_u4_g16);
    hsq.act_mode = @backingInt(fmt.ActMode.i8_rot);
    hsq.rotation = 1;
    hsq.rot_seed_right = 0x5109;
    hsq.rows = 1;
    hsq.cols = 128;
    const hsq_codes: [64]u8 = @splat(0x73);
    const hsq_scales = [_]u8{ 0x00, 0x3C, 0x12, 0x34, 0x56, 0x78 };
    const hsq_ok = try validateDesc(&hsq, .{ .data = &hsq_codes, .scales = &hsq_scales, .aux = null });
    try std.testing.expectEqual(Kind.hsq4_gauss_g16, hsq_ok.kind);
    try std.testing.expect(!hsq_ok.blk128 and hsq_ok.use_rot);
    hsq.act_mode = @backingInt(fmt.ActMode.i8_blk128);
    try std.testing.expect((try validateDesc(&hsq, .{ .data = &hsq_codes, .scales = &hsq_scales, .aux = null })).blk128);

    // Force full semantic type-checking of Runner and StagedPack launch wiring on host.
    comptime {
        _ = &StagedPack.loadFiltered;
        _ = &StagedPack.getOrUploadRotSigns;
        _ = &Runner.init;
        _ = &Runner.project;
        _ = &hsq4_kernels.Kernels.load;
    }
}
