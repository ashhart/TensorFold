//! Multi-shard SIOQ0001 v0.9.8 zero-copy loader, fail-closed validator, and SplitMix64 rotation helper for Muse Glimme
const std = @import("std");
const mtl = @import("metal");
const cb = @import("core_bridge");
pub const fmt = cb.sioq_v098;
const store = @import("store.zig");

pub const Ref = store.Ref;

pub const Kind = enum(u8) {
    hi6_lut64 = 1,
    hsq4_gauss_g16 = 2,
};

pub const SioqMat = struct {
    kind: Kind,
    blk128: bool,
    use_rot: bool,
    rot_seed_right: u64,
    n: u32,
    k: u32,
    codes: Ref,
    scales: Ref,
    rot_signs: ?Ref = null,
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

/// Checks that an FP16 little-endian buffer contains only finite, non-negative values (allows +0.0/-0.0).
pub fn fp16ScalesFiniteNonNeg(buf: []const u8) bool {
    if (buf.len == 0 or (buf.len & 1) != 0) return false;
    var i: usize = 0;
    while (i < buf.len) : (i += 2) {
        const h: u16 = @as(u16, buf[i]) | (@as(u16, buf[i + 1]) << 8);
        if ((h & 0x7C00) == 0x7C00) return false; // NaN or Inf
        if ((h & 0x8000) != 0 and (h & 0x7FFF) != 0) return false; // negative scale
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

pub const ValidatedMat = struct {
    kind: Kind,
    blk128: bool,
    use_rot: bool,
};

/// Fail-closed validation of one quantized SIOQ0001 v0.9.8 descriptor against expected `[want_n, want_k]`.
pub fn validateQuantDesc(
    d: *const fmt.TensorDesc,
    views: fmt.TensorViews,
    want_n: u32,
    want_k: u32,
) !ValidatedMat {
    if (want_n == 0 or want_k == 0 or (want_k & 127) != 0 or want_k > fmt.INT8_K_MAX) return error.TensorShape;
    if (d.rows != want_n or d.cols != want_k) return error.TensorShape;
    if (d.aux_bytes != 0) return error.UnsupportedSioqTensor;
    if (d.rotation > 1) return error.UnsupportedSioqRotation;
    const use_rot = (d.rotation == 1);
    if (use_rot and d.rot_seed_right == 0) return error.InvalidSioqRotSeed;

    const codes = views.data orelse return error.MissingTensor;
    const scales = views.scales orelse return error.MissingTensor;

    if (d.tier == @backingInt(fmt.Tier.hi6)) {
        if (d.scale_mode != @backingInt(fmt.ScaleMode.hi6_lut64_g128)) return error.UnsupportedSioqTier;
        if (d.act_mode != @backingInt(fmt.ActMode.i8_blk128)) return error.UnsupportedSioqActMode;
        const need_codes: usize = @as(usize, want_n) * @as(usize, want_k >> 2) * 3;
        const need_blk: usize = @as(usize, want_n) * @as(usize, want_k >> 7) * 2;
        if (codes.len != need_codes or scales.len != 64 + need_blk) return error.TensorShape;
        if (!lut64Valid(scales[0..64])) return error.InvalidSioqLut;
        if (!fp16ScalesFiniteNonNeg(scales[64..])) return error.InvalidSioqScale;
        return .{ .kind = .hi6_lut64, .blk128 = true, .use_rot = use_rot };
    }

    if (d.tier == @backingInt(fmt.Tier.hsq4)) {
        if (d.scale_mode != @backingInt(fmt.ScaleMode.hsq4_row_u4_g16)) return error.UnsupportedSioqTier;
        if (d.act_mode != @backingInt(fmt.ActMode.i8_rot) and d.act_mode != @backingInt(fmt.ActMode.i8_blk128)) {
            return error.UnsupportedSioqActMode;
        }
        const need_codes: usize = @as(usize, want_n) * @as(usize, want_k >> 1);
        const need_super: usize = @as(usize, want_n) * 2;
        const need_sub: usize = @as(usize, want_n) * @as(usize, want_k >> 5);
        if (codes.len != need_codes or scales.len != need_super + need_sub) return error.TensorShape;
        if (!fp16ScalesFiniteNonNeg(scales[0..need_super])) return error.InvalidSioqScale;
        return .{
            .kind = .hsq4_gauss_g16,
            .blk128 = (d.act_mode == @backingInt(fmt.ActMode.i8_blk128)),
            .use_rot = use_rot,
        };
    }

    return error.UnsupportedSioqTier;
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

// Matches MG_SIOQ_HSQ4_G16_TAB in mg_sioq_common.h bit-for-bit.
const hsq4_g16_tab = [256]i8{
    -8,   -6,   -5,  -4,  -3,  -2,  -1,  0,  0, 1,  2,  3,  4,  5,  6,   8,
    -16,  -13,  -10, -8,  -6,  -4,  -3,  -1, 1, 3,  4,  6,  8,  10, 13,  16,
    -23,  -19,  -15, -12, -9,  -6,  -4,  -1, 1, 4,  6,  9,  12, 15, 19,  23,
    -31,  -25,  -20, -16, -12, -9,  -5,  -2, 2, 5,  9,  12, 16, 20, 25,  31,
    -39,  -31,  -25, -20, -15, -11, -6,  -2, 2, 6,  11, 15, 20, 25, 31,  39,
    -47,  -38,  -30, -24, -18, -13, -8,  -3, 3, 8,  13, 18, 24, 30, 38,  47,
    -54,  -44,  -35, -28, -21, -15, -9,  -3, 3, 9,  15, 21, 28, 35, 44,  54,
    -62,  -50,  -40, -32, -24, -17, -10, -4, 4, 10, 17, 24, 32, 40, 50,  62,
    -70,  -56,  -45, -35, -27, -19, -11, -4, 4, 11, 19, 27, 35, 45, 56,  70,
    -78,  -63,  -50, -39, -30, -21, -13, -4, 4, 13, 21, 30, 39, 50, 63,  78,
    -85,  -69,  -55, -43, -33, -23, -14, -5, 5, 14, 23, 33, 43, 55, 69,  85,
    -93,  -75,  -60, -47, -36, -26, -15, -5, 5, 15, 26, 36, 47, 60, 75,  93,
    -101, -81,  -65, -51, -39, -28, -16, -6, 6, 16, 28, 39, 51, 65, 81,  101,
    -109, -88,  -70, -55, -42, -30, -18, -6, 6, 18, 30, 42, 55, 70, 88,  109,
    -116, -94,  -75, -59, -45, -32, -19, -7, 7, 19, 32, 45, 59, 75, 94,  116,
    -124, -100, -80, -63, -48, -34, -20, -7, 7, 20, 34, 48, 63, 80, 100, 124,
};

pub fn hsq4GaussG16ToI8(code: u8, mg: u8) i8 {
    return hsq4_g16_tab[(@as(usize, mg & 0x0F) << 4) | (code & 0x0F)];
}

/// Host reference unpack for HSQ4_GAUSS_G16 matching `sioq_hsq4_unpack_i8` bit-for-bit.
pub fn unpackHsq4G16I8(codes: []const u8, scales: []const u8, n: u32, k: u32, out_i8: []i8) !void {
    if (n == 0 or k == 0 or (k & 127) != 0) return error.TensorShape;
    const code_row: usize = k >> 1;
    const sub_row: usize = k >> 5;
    const super_bytes: usize = @as(usize, n) * 2;
    if (codes.len != @as(usize, n) * code_row or scales.len != super_bytes + @as(usize, n) * sub_row) return error.TensorShape;
    if (out_i8.len != @as(usize, n) * @as(usize, k)) return error.TensorShape;
    const sub_base = scales[super_bytes..];
    for (0..n) |r| {
        const crow = codes[r * code_row ..][0..code_row];
        const srow = sub_base[r * sub_row ..][0..sub_row];
        const dst = out_i8[r * k ..][0..k];
        for (0..(k >> 5)) |b32| {
            const sp = srow[b32];
            inline for (0..2) |g2| {
                const mg: u8 = (sp >> @intCast(g2 * 4)) & 0x0F;
                const c0 = (b32 << 5) + (g2 << 4);
                for (0..8) |i| {
                    const pk = crow[(c0 >> 1) + i];
                    dst[c0 + 2 * i + 0] = hsq4GaussG16ToI8(pk & 0x0F, mg);
                    dst[c0 + 2 * i + 1] = hsq4GaussG16ToI8(pk >> 4, mg);
                }
            }
        }
    }
}

/// Zero-copy Metal store over a multi-shard `SIOQ0001 v0.9.8` directory (`model-00000.sioq..`).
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
            if (d.tier == @backingInt(fmt.Tier.hi6) or d.tier == @backingInt(fmt.Tier.hsq4)) {
                st.max_k = @max(st.max_k, d.cols);
                st.max_n = @max(st.max_n, d.rows);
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

    /// Loads one quantized linear projection (`HI6_LUT64` or `HSQ4_GAUSS_G16`) if present as non-BF16. Returns `null`
    pub fn getQuantLinear(st: *SioqStore, weight_name: []const u8, want_n: u32, want_k: u32) !?SioqMat {
        const d = st.index.get(weight_name) orelse return null;
        if (d.tier == @backingInt(fmt.Tier.native_bf16)) return null;
        const views = try st.loader.tensorViews(d);
        const v = try validateQuantDesc(d, views, want_n, want_k);
        const buf = st.shard_bufs[d.shard_index] orelse return error.InvalidSioqShards;
        const rot_ref: ?Ref = if (v.use_rot) try st.getRotSigns(d.rot_seed_right, want_k) else null;
        return .{
            .kind = v.kind,
            .blk128 = v.blk128,
            .use_rot = v.use_rot,
            .rot_seed_right = d.rot_seed_right,
            .n = want_n,
            .k = want_k,
            .codes = .{ .buf = buf, .off = @intCast(d.data_offset) },
            .scales = .{ .buf = buf, .off = @intCast(d.scale_offset) },
            .rot_signs = rot_ref,
        };
    }

    pub fn source(st: *SioqStore) store.Source {
        return .{ .ptr = st, .getFn = getFn };
    }

    fn getFn(ptr: *anyopaque, name: []const u8, dtype: ?store.DType, shape: []const u32, optional: bool) anyerror!?store.Tensor {
        const st: *SioqStore = @ptrCast(@alignCast(ptr));
        const d = st.index.get(name) orelse {
            if (optional) return null;
            std.log.err("muse_glimmer sioq: missing tensor {s}", .{name});
            return error.MissingTensor;
        };
        if (d.tier != @backingInt(fmt.Tier.native_bf16)) {
            if (optional) return null;
            return error.UnexpectedSioqTier;
        }
        const sh_buf = st.shard_bufs[d.shard_index] orelse return error.InvalidSioqShards;
        const sh = st.loader.shards[d.shard_index] orelse return error.InvalidSioqShards;
        const is_1d = (shape.len == 1 or d.cols == 1 and shape.len <= 1);
        const expected_rank: u8 = if (shape.len > 0) @intCast(shape.len) else if (is_1d) 1 else 2;
        const t = store.Tensor{
            .ref = .{ .buf = sh_buf, .off = @intCast(d.data_offset) },
            .dtype = .bf16,
            .shape = if (expected_rank == 1)
                .{ d.rows, 1, 1 }
            else
                .{ d.rows, d.cols, 1 },
            .rank = expected_rank,
            .host = sh.mem[@intCast(d.data_offset)..@intCast(d.data_offset + d.data_bytes)],
            .host_is_mmap = true,
        };
        const expected_bytes: usize = t.count() * 2;
        if (d.data_bytes != expected_bytes) return error.TensorShape;
        if (dtype) |want_dt| {
            if (shape.len > 0) {
                try t.expect(want_dt, shape);
            } else if (t.dtype != want_dt) {
                return error.TensorShape;
            }
        } else if (shape.len > 0) {
            if (t.rank != shape.len or !std.mem.eql(u32, t.shape[0..t.rank], shape)) return error.TensorShape;
        }
        return t;
    }
};

test "sioq_weights SplitMix64 sign parity, LUT/scale fail-closed checks, and HSQ4/HI6 unpack" {
    var signs: [128]f32 = undefined;
    genRotSigns(0x123456789ABCDEF0, &signs);
    // Recompute first value independently
    var s: u64 = 0x123456789ABCDEF0;
    const w0 = splitmix64Next(&s);
    const want0: f32 = if ((w0 & 1) != 0) 1.0 else -1.0;
    try std.testing.expectEqual(want0, signs[0]);
    for (signs) |v| try std.testing.expect(v == 1.0 or v == -1.0);

    // Fail-closed LUT64 check rejects forbidden 0x80 (-128)
    var lut: [64]u8 = @splat(0);
    try std.testing.expect(lut64Valid(&lut));
    lut[63] = 0x80;
    try std.testing.expect(!lut64Valid(&lut));

    // Fail-closed FP16 scale check rejects NaN, Inf, negative; admits +0.0 and finite positive
    const ok_sc = [_]u8{ 0x00, 0x00, 0x00, 0x3C }; // 0.0, 1.0
    const neg_sc = [_]u8{ 0x00, 0xBC }; // -1.0
    const nan_sc = [_]u8{ 0x01, 0x7E }; // NaN
    const inf_sc = [_]u8{ 0x00, 0x7C }; // +Inf
    try std.testing.expect(fp16ScalesFiniteNonNeg(&ok_sc));
    try std.testing.expect(!fp16ScalesFiniteNonNeg(&neg_sc));
    try std.testing.expect(!fp16ScalesFiniteNonNeg(&nan_sc));
    try std.testing.expect(!fp16ScalesFiniteNonNeg(&inf_sc));

    // HI6_LUT64 unpack round-trip: N=1, K=128, all codes -> idx=17 (lo=1, hi=1)
    var hi_codes: [96]u8 = undefined;
    @memset(hi_codes[0..64], 0x11); // lo4 = 1 for every element
    @memset(hi_codes[64..96], 0x55); // hi2 = 1 for every element (01_01_01_01)
    var hi_scales: [64 + 2]u8 = @splat(0);
    hi_scales[17] = 42;
    hi_scales[64] = 0x00;
    hi_scales[65] = 0x3C;
    var unpacked_hi: [128]i8 = undefined;
    try unpackHi6Lut64I8(&hi_codes, &hi_scales, 1, 128, &unpacked_hi);
    for (unpacked_hi) |v| try std.testing.expectEqual(@as(i8, 42), v);

    // HSQ4_GAUSS_G16 unpack round-trip: N=1, K=128, q4=15, mg4=15 -> +124; q4=0, mg4=15 -> -124
    var hsq_codes: [64]u8 = @splat(0xF0); // even=0, odd=15
    var hsq_scales: [2 + 4]u8 = .{ 0x00, 0x3C, 0xFF, 0xFF, 0xFF, 0xFF }; // super=1.0, all mg4=15
    var unpacked_hsq: [128]i8 = undefined;
    try unpackHsq4G16I8(&hsq_codes, &hsq_scales, 1, 128, &unpacked_hsq);
    for (0..64) |i| {
        try std.testing.expectEqual(@as(i8, -124), unpacked_hsq[2 * i + 0]);
        try std.testing.expectEqual(@as(i8, 124), unpacked_hsq[2 * i + 1]);
    }
}
