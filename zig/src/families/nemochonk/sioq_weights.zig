//! Multi-shard SIOQ0001 v0.9.8 zero-copy loader, validator, and SplitMix64 rotation helper for NemoChonk.
const std = @import("std");
const mtl = @import("metal");
const cb = @import("core_bridge");
pub const fmt = cb.sioq_v098;
const store = @import("store.zig");
const abi = @import("kernels_abi.zig");

pub const Ref = store.Ref;
pub const SioqKind = abi.SioqKind;
pub const SioqMat = abi.SioqMat;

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

/// Checks that an FP16 little-endian buffer contains only finite, non-negative values (allows +0.0/-0.0).
pub fn fp16ScalesFiniteNonNeg(buf: []const u8) bool {
    if (buf.len == 0 or (buf.len & 1) != 0) return false;
    var i: usize = 0;
    while (i < buf.len) : (i += 2) {
        const h: u16 = @as(u16, buf[i]) | (@as(u16, buf[i + 1]) << 8);
        if ((h & 0x7C00) == 0x7C00) return false;
        if ((h & 0x8000) != 0 and (h & 0x7FFF) != 0) return false;
    }
    return true;
}

/// Checks that a 64-byte HI6_LUT64 int8 table contains no forbidden `0x80` (`-128`) byte.
pub fn lut64Valid(lut: []const u8) bool {
    if (lut.len != 64) return false;
    for (lut) |b| {
        if (b == 0x80) return false;
    }
    return true;
}

/// Checks that a UE8M0 scale byte buffer contains no forbidden `0xFF` (NaN) byte.
pub fn ue8m0ScalesFinite(buf: []const u8) bool {
    if (buf.len == 0) return false;
    for (buf) |b| {
        if (b == 0xFF) return false;
    }
    return true;
}

pub const ValidatedMat = struct {
    kind: SioqKind,
    use_rot: bool,
};

/// Fail-closed validation of one quantized `HI6_LUT64` or uniform `HI6` (`HI_G128_F16`) descriptor.
pub fn validateHi6Desc(
    d: *const fmt.TensorDesc,
    views: fmt.TensorViews,
    want_n: u32,
    want_k: u32,
) !ValidatedMat {
    if (want_n == 0 or want_k == 0 or (want_k & 127) != 0 or want_k > fmt.INT8_K_MAX) return error.TensorShape;
    if (d.rows != want_n or d.cols != want_k) return error.TensorShape;
    if (d.aux_bytes != 0) return error.UnsupportedSioqTensor;
    if (d.tier != @backingInt(fmt.Tier.hi6)) return error.UnsupportedSioqTier;
    if (d.act_mode != @backingInt(fmt.ActMode.i8_blk128)) return error.UnsupportedSioqActMode;
    if (d.rotation > 1) return error.UnsupportedSioqRotation;
    const use_rot = (d.rotation == 1);
    if (use_rot and d.rot_seed_right == 0) return error.InvalidSioqRotSeed;

    const codes = views.data orelse return error.MissingTensor;
    const scales = views.scales orelse return error.MissingTensor;
    const need_codes: usize = @as(usize, want_n) * @as(usize, want_k >> 2) * 3;
    const need_blk: usize = @as(usize, want_n) * @as(usize, want_k >> 7) * 2;
    if (codes.len != need_codes) return error.TensorShape;

    if (d.scale_mode == @backingInt(fmt.ScaleMode.hi6_lut64_g128)) {
        if (scales.len != 64 + need_blk) return error.TensorShape;
        if (!lut64Valid(scales[0..64])) return error.InvalidSioqLut;
        if (!fp16ScalesFiniteNonNeg(scales[64..])) return error.InvalidSioqScale;
        return .{ .kind = .hi6_lut64, .use_rot = use_rot };
    }

    if (d.scale_mode == @backingInt(fmt.ScaleMode.hi_g128_f16)) {
        if (scales.len != need_blk) return error.TensorShape;
        if (!fp16ScalesFiniteNonNeg(scales)) return error.InvalidSioqScale;
        return .{ .kind = .hi6_g128, .use_rot = use_rot };
    }

    return error.UnsupportedSioqTier;
}

/// Fail-closed validation of one stacked OCP MXFP4 routed expert tensor (`[E * out_dim, in_dim]`).
pub fn validateMxfp4ExpertDesc(
    d: *const fmt.TensorDesc,
    views: fmt.TensorViews,
    want_e: u32,
    want_out: u32,
    want_in: u32,
) !void {
    if (want_e == 0 or want_out == 0 or want_in == 0 or (want_in & 31) != 0) return error.TensorShape;
    const total_rows = std.math.mul(u32, want_e, want_out) catch return error.TensorShape;
    if (d.tier != @backingInt(fmt.Tier.mxfp4)) return error.UnsupportedSioqTier;
    if (d.scale_mode != @backingInt(fmt.ScaleMode.ue8m0_raw)) return error.UnsupportedSioqTier;
    if (d.rotation != 0) return error.UnsupportedSioqRotation;
    if (d.aux_bytes != 0) return error.UnsupportedSioqTensor;
    if (d.num_experts != want_e) return error.TensorShape;
    if (d.rows != total_rows or d.cols != want_in) return error.TensorShape;
    // reserved[0] == 1 marks row-major [E, N, K/2] MXFP4 layout (matches NEMOCHONK_V098_REPACK_REPORT).
    if (d.reserved[0] != 1) return error.UnsupportedSioqLayout;

    const codes = views.data orelse return error.MissingTensor;
    const scales = views.scales orelse return error.MissingTensor;
    const need_codes: usize = @as(usize, total_rows) * @as(usize, want_in >> 1);
    const need_scales: usize = @as(usize, total_rows) * @as(usize, want_in >> 5);
    if (codes.len != need_codes or scales.len != need_scales) return error.TensorShape;
    if (!ue8m0ScalesFinite(scales)) return error.InvalidSioqScale;
}

/// Returns true iff `dir/model-00000.sioq` exists on disk.
pub fn dirHasSioq(io: std.Io, a: std.mem.Allocator, dir: []const u8) bool {
    const p = std.fs.path.join(a, &.{ dir, "model-00000.sioq" }) catch return false;
    defer a.free(p);
    std.Io.Dir.cwd().access(io, p, .{}) catch return false;
    return true;
}

/// Host reference unpack for HI6_LUT64 matching `sioq_hi6_lut64_unpack_i8` bit-for-bit.
pub fn unpackHi6Lut64I8(codes: []const u8, scales_packed: []const u8, n: u32, k: u32, out_i8: []i8) !void {
    if (n == 0 or k == 0 or (k & 127) != 0) return error.TensorShape;
    const lo_bytes: usize = k >> 1;
    const hi_bytes: usize = k >> 2;
    const row_bytes: usize = lo_bytes + hi_bytes;
    if (codes.len != @as(usize, n) * row_bytes or scales_packed.len < 64) return error.TensorShape;
    if (out_i8.len != @as(usize, n) * @as(usize, k)) return error.TensorShape;
    if (!lut64Valid(scales_packed[0..64])) return error.InvalidSioqLut;
    const lut: *const [64]i8 = @ptrCast(scales_packed.ptr);
    for (0..n) |r| {
        const lo = codes[r * row_bytes ..][0..lo_bytes];
        const hi = codes[r * row_bytes + lo_bytes ..][0..hi_bytes];
        const dst = out_i8[r * k ..][0..k];
        for (0..k) |c| {
            const lo4: u8 = if ((c & 1) == 0) (lo[c >> 1] & 0x0F) else (lo[c >> 1] >> 4);
            const hi2: u8 = (hi[c >> 2] >> @intCast((c & 3) * 2)) & 0x03;
            dst[c] = lut[@as(usize, lo4) | (@as(usize, hi2) << 4)];
        }
    }
}

/// Host reference unpack for uniform HI6 (`HI_G128_F16`) matching `sioq_hi6_unpack_i8` bit-for-bit.
pub fn unpackHi6UnifI8(codes: []const u8, n: u32, k: u32, out_i8: []i8) !void {
    if (n == 0 or k == 0 or (k & 127) != 0) return error.TensorShape;
    const lo_bytes: usize = k >> 1;
    const hi_bytes: usize = k >> 2;
    const row_bytes: usize = lo_bytes + hi_bytes;
    if (codes.len != @as(usize, n) * row_bytes or out_i8.len != @as(usize, n) * @as(usize, k)) return error.TensorShape;
    for (0..n) |r| {
        const lo = codes[r * row_bytes ..][0..lo_bytes];
        const hi = codes[r * row_bytes + lo_bytes ..][0..hi_bytes];
        const dst = out_i8[r * k ..][0..k];
        for (0..k) |c| {
            const lo4: u8 = if ((c & 1) == 0) (lo[c >> 1] & 0x0F) else (lo[c >> 1] >> 4);
            const hi2: u8 = (hi[c >> 2] >> @intCast((c & 3) * 2)) & 0x03;
            const u6_val: u32 = @as(u32, lo4) | (@as(u32, hi2) << 4);
            const i8_bits: u8 = @intCast(((u6_val << 2) & 0xFC) ^ 0x80);
            dst[c] = @bitCast(i8_bits);
        }
    }
}

/// Exact OCP E2M1 nibble decode -> f32.
pub fn e2m1ToF32(nib: u4) f32 {
    const lut = [16]f32{
        0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    };
    return lut[nib];
}

/// Exact UE8M0 scale decode -> f32 (`2^(e-127)` for `e in 0..254`, `NaN` for `e == 255`).
pub fn ue8m0ToF32(e: u8) f32 {
    if (e == 255) return std.math.nan(f32);
    if (e == 0) return @bitCast(@as(u32, 0x0040_0000)); // 2^-127 (subnormal)
    return @bitCast(@as(u32, e) << 23);
}

pub const Mxfp4Pair = struct {
    w1_codes: Ref,
    w1_scales: Ref,
    w2_codes: Ref,
    w2_scales: Ref,
    w1_bytes_per_e: usize,
    w1s_bytes_per_e: usize,
    w2_bytes_per_e: usize,
    w2s_bytes_per_e: usize,
};

/// Zero-copy Metal store over a multi-shard `SIOQ0001 v0.9.8` NemoChonk directory (`model-00000.sioq..`).
pub const SioqStore = struct {
    gpa: std.mem.Allocator,
    device: mtl.Device,
    loader: fmt.SioqLoader,
    shard_bufs: [fmt.MAX_SHARDS]?mtl.Buffer = @splat(null),
    index: std.StringHashMapUnmanaged(*const fmt.TensorDesc) = .empty,
    rot_bufs: std.AutoHashMapUnmanaged(RotKey, mtl.Buffer) = .empty,
    total_bytes: u64 = 0,
    max_k: u32 = 0,
    max_n: u32 = 0,
    has_quant_linear: bool = false,

    pub fn open(gpa: std.mem.Allocator, device: mtl.Device, dir: []const u8) !SioqStore {
        var loader = try fmt.SioqLoader.open(dir);
        errdefer loader.close();
        if (loader.shard_count == 0 or loader.shard_count > fmt.MAX_SHARDS) return error.InvalidSioqShards;
        if (loader.header.layout_abi != @backingInt(fmt.LayoutAbi.apple_nax) and
            loader.header.layout_abi != @backingInt(fmt.LayoutAbi.apple_msimd) and
            loader.header.layout_abi != @backingInt(fmt.LayoutAbi.default))
        {
            return error.UnsupportedSioqAbi;
        }
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        var st = SioqStore{
            .gpa = gpa,
            .device = device,
            .loader = loader,
        };
        errdefer st.deinit();

        for (0..st.loader.shard_count) |si| {
            const sh = st.loader.shards[si] orelse return error.InvalidSioqShards;
            st.shard_bufs[si] = try device.bufferNoCopy(@constCast(sh.mem.ptr), sh.mem.len, opts);
            st.total_bytes += sh.mem.len;
        }
        for (st.loader.descs) |*d| {
            const gop = try st.index.getOrPut(gpa, d.nameSlice());
            if (gop.found_existing) return error.DuplicateTensor;
            gop.value_ptr.* = d;
            if (d.tier == @backingInt(fmt.Tier.hi6)) {
                st.max_k = @max(st.max_k, d.cols);
                st.max_n = @max(st.max_n, d.rows);
                st.has_quant_linear = true;
            }
        }
        return st;
    }

    pub fn deinit(st: *SioqStore) void {
        var rit = st.rot_bufs.valueIterator();
        while (rit.next()) |b| b.deinit();
        st.rot_bufs.deinit(st.gpa);
        st.index.deinit(st.gpa);
        for (&st.shard_bufs) |*slot| {
            if (slot.*) |b| {
                b.deinit();
                slot.* = null;
            }
        }
        st.loader.close();
    }

    pub fn appendBuffers(st: *const SioqStore, out: *std.ArrayList(mtl.Buffer), a: std.mem.Allocator) !void {
        for (st.shard_bufs[0..st.loader.shard_count]) |slot| {
            if (slot) |b| try out.append(a, b);
        }
        var rit = st.rot_bufs.valueIterator();
        while (rit.next()) |b| try out.append(a, b.*);
    }

    pub fn getRotSigns(st: *SioqStore, seed: u64, k: u32) !Ref {
        const key: RotKey = .{ .seed = seed, .k = k };
        if (st.rot_bufs.get(key)) |b| return .{ .buf = b, .off = 0 };
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const buf = try st.device.buffer(@as(usize, k) * @sizeOf(f32), opts);
        errdefer buf.deinit();
        genRotSigns(seed, buf.slice(f32, k));
        try st.rot_bufs.put(st.gpa, key, buf);
        return .{ .buf = buf, .off = 0 };
    }

    fn lookupLinear(st: *const SioqStore, base_name: []const u8) ?*const fmt.TensorDesc {
        if (st.index.get(base_name)) |d| return d;
        var buf: [192]u8 = undefined;
        if (std.mem.endsWith(u8, base_name, ".weight")) {
            const stem = base_name[0 .. base_name.len - ".weight".len];
            if (st.index.get(stem)) |d| return d;
        } else {
            const with_w = std.fmt.bufPrint(&buf, "{s}.weight", .{base_name}) catch return null;
            if (st.index.get(with_w)) |d| return d;
        }
        return null;
    }

    /// Returns true when the SiOQ pack includes the MTP-0 layer tensors required for MTP drafting.
    pub fn hasMtpTensors(st: *const SioqStore) bool {
        const required = [_][]const u8{
            "mtp_norm_e.weight",
            "mtp_norm_h.weight",
            "mtp_linear.weight",
            "mtp_layers.0.attention_norm.weight",
            "mtp_layers.0.ffn_norm.weight",
            "mtp_norm.weight",
        };
        for (required) |name| {
            if (st.lookupLinear(name) == null) return false;
        }
        return true;
    }

    /// Loads one dense linear projection (`HI6_LUT64`, `HI6_G128`, or `NATIVE_BF16`) zero-copy.
    pub fn getLinear(st: *SioqStore, name: []const u8, want_n: u32, want_k: u32) !abi.DenseWeight {
        const d = st.lookupLinear(name) orelse {
            std.log.err("nemochonk sioq: missing linear tensor {s}", .{name});
            return error.MissingTensor;
        };
        const buf = st.shard_bufs[d.shard_index] orelse return error.InvalidSioqShards;
        if (d.tier == @backingInt(fmt.Tier.native_bf16)) {
            if (d.rows != want_n or d.cols != want_k) return error.TensorShape;
            const need_bytes: usize = @as(usize, want_n) * @as(usize, want_k) * 2;
            if (d.data_bytes != need_bytes) return error.TensorShape;
            return .{ .w = .{ .buf = buf, .off = @intCast(d.data_offset) }, .N = want_n, .K = want_k };
        }
        const views = try st.loader.tensorViews(d);
        const v = try validateHi6Desc(d, views, want_n, want_k);
        const rot_ref: ?Ref = if (v.use_rot) try st.getRotSigns(d.rot_seed_right, want_k) else null;
        return .{
            .w = .{ .buf = buf, .off = @intCast(d.data_offset) },
            .N = want_n,
            .K = want_k,
            .sioq = .{
                .kind = v.kind,
                .use_rot = v.use_rot,
                .rot_seed_right = d.rot_seed_right,
                .n = want_n,
                .k = want_k,
                .codes = .{ .buf = buf, .off = @intCast(d.data_offset) },
                .scales = .{ .buf = buf, .off = @intCast(d.scale_offset) },
                .rot_signs = rot_ref,
            },
        };
    }

    fn lookupExpert(st: *const SioqStore, prefix: []const u8, proj: []const u8) ?*const fmt.TensorDesc {
        var b: [192]u8 = undefined;
        const candidates = [_][]const u8{
            std.fmt.bufPrint(&b, "{s}.experts.{s}", .{ prefix, proj }) catch return null,
        };
        if (st.index.get(candidates[0])) |d| return d;
        const c2 = std.fmt.bufPrint(&b, "{s}.experts.{s}.weight", .{ prefix, proj }) catch return null;
        if (st.index.get(c2)) |d| return d;
        const c3 = std.fmt.bufPrint(&b, "{s}.ffn.experts.{s}", .{ prefix, proj }) catch return null;
        if (st.index.get(c3)) |d| return d;
        return null;
    }

    /// Loads stacked lossless OCP MXFP4 routed expert pair `(w1, w2)` zero-copy from shard buffers.
    pub fn getMxfp4ExpertPair(st: *SioqStore, prefix: []const u8, E: u32, I: u32, L: u32) !Mxfp4Pair {
        const d1 = st.lookupExpert(prefix, "w1") orelse {
            std.log.err("nemochonk sioq: missing stacked MXFP4 {s}.experts.w1", .{prefix});
            return error.MissingTensor;
        };
        const d2 = st.lookupExpert(prefix, "w2") orelse {
            std.log.err("nemochonk sioq: missing stacked MXFP4 {s}.experts.w2", .{prefix});
            return error.MissingTensor;
        };
        try validateMxfp4ExpertDesc(d1, try st.loader.tensorViews(d1), E, I, L);
        try validateMxfp4ExpertDesc(d2, try st.loader.tensorViews(d2), E, L, I);
        const b1 = st.shard_bufs[d1.shard_index] orelse return error.InvalidSioqShards;
        const b2 = st.shard_bufs[d2.shard_index] orelse return error.InvalidSioqShards;
        return .{
            .w1_codes = .{ .buf = b1, .off = @intCast(d1.data_offset) },
            .w1_scales = .{ .buf = b1, .off = @intCast(d1.scale_offset) },
            .w2_codes = .{ .buf = b2, .off = @intCast(d2.data_offset) },
            .w2_scales = .{ .buf = b2, .off = @intCast(d2.scale_offset) },
            .w1_bytes_per_e = @as(usize, I) * (L >> 1),
            .w1s_bytes_per_e = @as(usize, I) * (L >> 5),
            .w2_bytes_per_e = @as(usize, L) * (I >> 1),
            .w2s_bytes_per_e = @as(usize, L) * (I >> 5),
        };
    }

    pub fn source(st: *SioqStore) store.Source {
        return .{ .ptr = st, .getFn = getFn };
    }

    fn getFn(ptr: *anyopaque, name: []const u8, dtype: store.DType, shape: []const u32, optional: bool) anyerror!?store.Tensor {
        const st: *SioqStore = @ptrCast(@alignCast(ptr));
        const d = st.lookupLinear(name) orelse {
            if (optional) return null;
            std.log.err("nemochonk sioq: missing tensor {s}", .{name});
            return error.MissingTensor;
        };
        const sh_buf = st.shard_bufs[d.shard_index] orelse return error.InvalidSioqShards;
        const want_tier: u32 = switch (dtype) {
            .bf16 => @backingInt(fmt.Tier.native_bf16),
            .f32 => @backingInt(fmt.Tier.native_fp32),
            .u8 => {
                if (optional) return null;
                return error.UnexpectedSioqTier;
            },
        };
        if (d.tier != want_tier) {
            if (optional) return null;
            return error.UnexpectedSioqTier;
        }
        var t_shape: [4]u32 = .{ 1, 1, 1, 1 };
        const rank: u8 = if (shape.len > 0) @intCast(shape.len) else if (d.cols == 1) 1 else 2;
        if (rank == 1) {
            t_shape[0] = if (d.rows == 1) d.cols else d.rows;
        } else if (rank == 2) {
            t_shape[0] = d.rows;
            t_shape[1] = d.cols;
        } else {
            @memcpy(t_shape[0..rank], shape);
        }
        const t = store.Tensor{
            .ref = .{ .buf = sh_buf, .off = @intCast(d.data_offset) },
            .dtype = dtype,
            .shape = t_shape,
            .rank = rank,
        };
        if (d.data_bytes != t.bytes()) return error.TensorShape;
        if (shape.len > 0) try t.expect(dtype, shape);
        return t;
    }
};

test "nemochonk sioq_weights validates HI6_LUT64, HI6_G128, stacked MXFP4, and unpack helpers" {
    // 1. SplitMix64 sign parity
    var signs: [128]f32 = undefined;
    genRotSigns(0xDEADBEEF12345678, &signs);
    var st: u64 = 0xDEADBEEF12345678;
    const w0 = splitmix64Next(&st);
    try std.testing.expectEqual(@as(f32, if ((w0 & 1) != 0) 1.0 else -1.0), signs[0]);
    for (signs) |v| try std.testing.expect(v == 1.0 or v == -1.0);

    // 2. HI6_LUT64 fail-closed & unpack round-trip
    var desc_hi6 = std.mem.zeroes(fmt.TensorDesc);
    desc_hi6.tier = @backingInt(fmt.Tier.hi6);
    desc_hi6.scale_mode = @backingInt(fmt.ScaleMode.hi6_lut64_g128);
    desc_hi6.act_mode = @backingInt(fmt.ActMode.i8_blk128);
    desc_hi6.rotation = 1;
    desc_hi6.rot_seed_right = 42;
    desc_hi6.rows = 1;
    desc_hi6.cols = 128;
    var codes: [96]u8 = undefined;
    @memset(codes[0..64], 0x11); // lo4 = 1
    @memset(codes[64..96], 0x55); // hi2 = 1 -> u6 = 17
    var lut_scales: [66]u8 = @splat(0);
    lut_scales[17] = 55;
    lut_scales[64] = 0x00;
    lut_scales[65] = 0x3C; // 1.0
    const ok_lut = try validateHi6Desc(&desc_hi6, .{ .data = &codes, .scales = &lut_scales, .aux = null }, 1, 128);
    try std.testing.expectEqual(SioqKind.hi6_lut64, ok_lut.kind);
    try std.testing.expect(ok_lut.use_rot);
    var out_i8: [128]i8 = undefined;
    try unpackHi6Lut64I8(&codes, &lut_scales, 1, 128, &out_i8);
    for (out_i8) |v| try std.testing.expectEqual(@as(i8, 55), v);
    lut_scales[5] = 0x80;
    try std.testing.expectError(error.InvalidSioqLut, validateHi6Desc(&desc_hi6, .{ .data = &codes, .scales = &lut_scales, .aux = null }, 1, 128));

    // 3. Uniform HI6_G128 fail-closed & unpack round-trip (u6 = 17 -> (17<<2)^0x80 = 68^128 = 196 = -60)
    desc_hi6.scale_mode = @backingInt(fmt.ScaleMode.hi_g128_f16);
    var g128_scales = [_]u8{ 0x00, 0x3C };
    const ok_g128 = try validateHi6Desc(&desc_hi6, .{ .data = &codes, .scales = &g128_scales, .aux = null }, 1, 128);
    try std.testing.expectEqual(SioqKind.hi6_g128, ok_g128.kind);
    try unpackHi6UnifI8(&codes, 1, 128, &out_i8);
    for (out_i8) |v| try std.testing.expectEqual(@as(i8, -60), v);
    g128_scales = .{ 0x01, 0x7E }; // NaN
    try std.testing.expectError(error.InvalidSioqScale, validateHi6Desc(&desc_hi6, .{ .data = &codes, .scales = &g128_scales, .aux = null }, 1, 128));

    // 4. Stacked MXFP4 expert validation (rejects 0xFF UE8M0 and reserved[0] != 1)
    var desc_mx = std.mem.zeroes(fmt.TensorDesc);
    desc_mx.tier = @backingInt(fmt.Tier.mxfp4);
    desc_mx.scale_mode = @backingInt(fmt.ScaleMode.ue8m0_raw);
    desc_mx.num_experts = 2;
    desc_mx.rows = 4; // 2 * 2
    desc_mx.cols = 64;
    desc_mx.reserved[0] = 1;
    const mx_codes: [4 * 32]u8 = @splat(0x21);
    var mx_scales: [4 * 2]u8 = @splat(127);
    try validateMxfp4ExpertDesc(&desc_mx, .{ .data = &mx_codes, .scales = &mx_scales, .aux = null }, 2, 2, 64);
    mx_scales[3] = 0xFF;
    try std.testing.expectError(error.InvalidSioqScale, validateMxfp4ExpertDesc(&desc_mx, .{ .data = &mx_codes, .scales = &mx_scales, .aux = null }, 2, 2, 64));
    mx_scales[3] = 127;
    desc_mx.reserved[0] = 0;
    try std.testing.expectError(error.UnsupportedSioqLayout, validateMxfp4ExpertDesc(&desc_mx, .{ .data = &mx_codes, .scales = &mx_scales, .aux = null }, 2, 2, 64));
    try std.testing.expectEqual(@as(f32, 1.0), ue8m0ToF32(127));
    try std.testing.expect(std.math.isNan(ue8m0ToF32(255)));
    try std.testing.expectEqual(@as(f32, 6.0), e2m1ToF32(7));
    try std.testing.expectEqual(@as(f32, -6.0), e2m1ToF32(15));
}
