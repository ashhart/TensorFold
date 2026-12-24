//! Muse-Glimmer-1.5-30B HIP `SIOQ0001 v0.9.8` multi-shard loader, fail-closed validator, 64 MiB-chunked device staging
const std = @import("std");
const core = @import("core");
const hip = @import("hip");
const cfg_mod = @import("cuda_config.zig");
pub const fmt = core.sioq_v098;
pub const sioq_k = hip.sioq_v098;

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

pub fn dirHasSioq(io: std.Io, a: std.mem.Allocator, dir: []const u8) bool {
    const p = std.fs.path.join(a, &.{ dir, "model-00000.sioq" }) catch return false;
    defer a.free(p);
    std.Io.Dir.cwd().access(io, p, .{}) catch return false;
    return true;
}

pub fn isHipAbi(abi: u32) bool {
    return abi == @backingInt(fmt.LayoutAbi.amd_gfx115x) or
        abi == @backingInt(fmt.LayoutAbi.amd_rdna4);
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
        return .{ .kind = .hsq4_gauss_g16, .blk128 = (d.act_mode == @backingInt(fmt.ActMode.i8_blk128)), .use_rot = use_rot };
    }

    return error.UnsupportedSioqTier;
}

pub fn textWeightBytes(dir: []const u8, skip_fn: *const fn ([]const u8) bool) !u64 {
    var loader = try fmt.SioqLoader.open(dir);
    defer loader.close();
    if (!isHipAbi(loader.header.layout_abi)) return error.UnsupportedSioqAbi;
    var total: u64 = 0;
    for (loader.descs) |*desc| {
        if (skip_fn(desc.nameSlice())) continue;
        const views = try loader.tensorViews(desc);
        _ = try validateDesc(desc, views);
        total += desc.data_bytes + desc.scale_bytes;
    }
    return total;
}

pub const StagedPack = struct {
    gpa: std.mem.Allocator,
    layout_abi: u32,
    tensors: std.StringHashMapUnmanaged(DeviceTensor) = .empty,
    buffers: std.ArrayList(hip.DeviceBuffer) = .empty,
    rot_bufs: std.AutoHashMapUnmanaged(RotKey, hip.DeviceBuffer) = .empty,
    device_bytes: u64 = 0,
    max_k: u32 = 0,
    max_n: u32 = 0,
    ignored_vision_tensors: usize = 0,

    pub fn loadFiltered(
        gpa: std.mem.Allocator,
        r: *const hip.Runtime,
        dir: []const u8,
        skip_fn: ?*const fn ([]const u8) bool,
    ) !StagedPack {
        var loader = try fmt.SioqLoader.open(dir);
        defer loader.close();
        if (!isHipAbi(loader.header.layout_abi)) return error.UnsupportedSioqAbi;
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
            var d_buf = try hip.DeviceBuffer.fromHost(r, data_bytes);
            errdefer d_buf.free();
            try out.buffers.append(gpa, d_buf);
            out.device_bytes += data_bytes.len;

            var s_ptr: u64 = 0;
            var s_len: u64 = 0;
            if (views.scales) |sc_bytes| {
                var s_buf = try hip.DeviceBuffer.fromHost(r, sc_bytes);
                errdefer s_buf.free();
                try out.buffers.append(gpa, s_buf);
                s_ptr = s_buf.base();
                s_len = sc_bytes.len;
                out.device_bytes += sc_bytes.len;
            }

            const rot_ptr: u64 = if (v.use_rot) try out.getOrUploadRotSigns(r, desc.rot_seed_right, desc.cols) else 0;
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
                .data_ptr = d_buf.base(),
                .scale_ptr = s_ptr,
                .data_bytes = data_bytes.len,
                .scale_bytes = s_len,
            };
        }
        return out;
    }

    pub fn getOrUploadRotSigns(self: *StagedPack, r: *const hip.Runtime, seed: u64, k: u32) !u64 {
        const key: RotKey = .{ .seed = seed, .k = k };
        if (self.rot_bufs.get(key)) |b| return b.base();
        const host = try self.gpa.alloc(f32, k);
        defer self.gpa.free(host);
        genRotSigns(seed, host);
        const bytes = std.mem.sliceAsBytes(host);
        var buf = try hip.DeviceBuffer.fromHost(r, bytes);
        errdefer buf.free();
        try self.rot_bufs.put(self.gpa, key, buf);
        self.device_bytes += bytes.len;
        return buf.base();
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

pub const Runner = struct {
    mod: hip.Module,
    k: sioq_k.Kernels,
    act_i8: hip.DeviceBuffer,
    act_scales: hip.DeviceBuffer,
    out_f32: hip.DeviceBuffer,
    max_rows: u32,
    max_k: u32,
    max_out_elems: usize,

    pub fn init(
        r: *const hip.Runtime,
        max_rows: u32,
        max_k: u32,
        max_layer_n: u32,
        max_logit_rows: u32,
        vocab: u32,
    ) !Runner {
        if (max_rows == 0 or max_k == 0 or max_layer_n == 0) return error.InvalidSioqScratch;
        const img = hip.kernels.images[@backingInt(hip.kernels.Group.sioq_v098)];
        var mod = try hip.Module.load(r, img);
        errdefer mod.unload();
        const k = try sioq_k.Kernels.load(mod);
        const rows_sz: usize = max_rows;
        const k_sz: usize = max_k;
        const max_out_elems: usize = @max(@as(usize, max_rows) * max_layer_n, @as(usize, max_logit_rows) * vocab);
        var act_i8 = try hip.DeviceBuffer.alloc(r, rows_sz * k_sz);
        errdefer act_i8.free();
        var act_scales = try hip.DeviceBuffer.alloc(r, rows_sz * @max(@as(usize, 1), k_sz >> 7) * @sizeOf(f32));
        errdefer act_scales.free();
        var out_f32 = try hip.DeviceBuffer.alloc(r, max_out_elems * @sizeOf(f32));
        errdefer out_f32.free();
        return .{
            .mod = mod,
            .k = k,
            .act_i8 = act_i8,
            .act_scales = act_scales,
            .out_f32 = out_f32,
            .max_rows = max_rows,
            .max_k = max_k,
            .max_out_elems = max_out_elems,
        };
    }

    pub fn deinit(self: *Runner) void {
        self.out_f32.free();
        self.act_scales.free();
        self.act_i8.free();
        self.mod.unload();
        self.* = undefined;
    }

    pub fn project(
        self: *const Runner,
        s: hip.Stream,
        mat: DeviceTensor,
        x: u64,
        y: u64,
        rows: u32,
        in_dim: u32,
        out_dim: u32,
        dtype: cfg_mod.Dtype,
        out_f32: bool,
    ) !void {
        if (rows == 0) return;
        const n = mat.rows;
        const k = mat.cols;
        if (in_dim != k or out_dim != n) return error.InvalidShape;
        if (rows > self.max_rows or k > self.max_k or (k & 127) != 0) return error.InvalidShape;
        if (dtype != .bf16) return error.UnsupportedDtype;
        const rot_ptr: u64 = if (mat.use_rot) mat.rot_ptr else 0;
        const in_kind: u32 = 2; // bf16 in sioq_v098.hip

        switch (mat.kind) {
            .hi6_lut64 => {
                try self.k.fwht128QuantBlk128(s, x, rot_ptr, self.act_i8.base(), self.act_scales.base(), rows, k, in_kind);
                const direct = out_f32;
                const dst = if (direct) y else self.out_f32.base();
                if (!direct and @as(usize, rows) * n > self.max_out_elems) return error.InvalidShape;
                try self.k.hi6Lut64Gemm(s, self.act_i8.base(), self.act_scales.base(), mat.data_ptr, mat.scale_ptr, dst, rows, n, k);
                if (!direct) try self.k.f32ToBf16(s, dst, y, @as(u64, rows) * n);
            },
            .hsq4_gauss_g16 => {
                const direct = out_f32;
                const dst = if (direct) y else self.out_f32.base();
                if (!direct and @as(usize, rows) * n > self.max_out_elems) return error.InvalidShape;
                if (mat.blk128) {
                    try self.k.fwht128QuantBlk128(s, x, rot_ptr, self.act_i8.base(), self.act_scales.base(), rows, k, in_kind);
                    try self.k.hsq4G16Blk128Gemm(s, self.act_i8.base(), self.act_scales.base(), mat.data_ptr, mat.scale_ptr, dst, rows, n, k);
                } else {
                    try self.k.fwht128QuantRow(s, x, rot_ptr, self.act_i8.base(), self.act_scales.base(), rows, k, in_kind);
                    try self.k.hsq4G16Gemm(s, self.act_i8.base(), self.act_scales.base(), mat.data_ptr, mat.scale_ptr, dst, rows, n, k);
                }
                if (!direct) try self.k.f32ToBf16(s, dst, y, @as(u64, rows) * n);
            },
            .native_bf16 => return error.UnsupportedSioqTier,
        }
    }
};
