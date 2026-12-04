//! Owned affine or native lane projections; packed device views borrow these exact buffers.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");

pub const Projection = struct {
    w: cuda.DeviceBuffer,
    s: cuda.DeviceBuffer,
    b: cuda.DeviceBuffer,
    n: usize,
    k: usize,
    native: ?cuda.qmmf.Weight = null,
    affine8: ?cuda.qlinear.AffineN = null,

    pub fn isNative(self: Projection) bool {
        return self.native != null or self.affine8 != null;
    }

    pub fn free(self: *Projection) void {
        self.w.free();
        self.s.free();
        self.b.free();
    }

    pub fn empty(d: *const cuda.Driver) Projection {
        const z: cuda.DeviceBuffer = .{ .d = d, .ptr = 0, .len = 0 };
        return .{ .w = z, .s = z, .b = z, .n = 0, .k = 0 };
    }
};

/// GPU packer for MLX 8-bit group-32 projections: uploads raw codes/scales/biases and tiles them on the device.
pub const Affine8Packer = struct {
    d: *const cuda.Driver,
    stream: cuda.Stream,
    affine8_mod: cuda.Module,
    pack_mod: cuda.Module,
    pack8_g32_fn: cuda.Function,
    scales_fn: cuda.Function,

    pub fn init(d: *const cuda.Driver) !Affine8Packer {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var stream = try cuda.Stream.init(d, false);
        errdefer stream.deinit();
        var affine8_mod = try cuda.Module.load(d, cuda.kernels.affine8);
        errdefer affine8_mod.unload();
        var pack_mod = try cuda.Module.load(d, cuda.kernels.affine4_pack);
        errdefer pack_mod.unload();
        return .{
            .d = d,
            .stream = stream,
            .affine8_mod = affine8_mod,
            .pack_mod = pack_mod,
            .pack8_g32_fn = try affine8_mod.function("tf_affine8_pack8_g32"),
            .scales_fn = try pack_mod.function(cuda.qlinear.symbols.pack_scales),
        };
    }

    pub fn deinit(self: *Affine8Packer) void {
        self.pack_mod.unload();
        self.affine8_mod.unload();
        self.stream.deinit();
        self.* = undefined;
    }

    pub fn ensure(slot: *?Affine8Packer, d: *const cuda.Driver) !*const Affine8Packer {
        if (slot.*) |*p| {
            if (p.d == d) return p;
            p.deinit();
            slot.* = null;
        }
        slot.* = try Affine8Packer.init(d);
        return &slot.*.?;
    }

    pub fn drop(slot: *?Affine8Packer) void {
        if (slot.*) |*p| p.deinit();
        slot.* = null;
    }

    /// Pack row-major MLX 8-bit group-32 planes (`w` `[n, k]`, `s`/`b` `[n, k/32]` bf16) into a tiled `Projection`.
    pub fn pack(self: *const Affine8Packer, words: []const u8, scales: []const u8, biases: []const u8, n: usize, k: usize) !Projection {
        if (n == 0 or k == 0 or k % 32 != 0) return error.UnexpectedTensor;
        const kg = k / 32;
        if (words.len != try std.math.mul(usize, n, k) or scales.len != try std.math.mul(usize, try std.math.mul(usize, n, kg), 2) or biases.len != scales.len)
            return error.UnexpectedTensor;
        const lay = cuda.qlinear.AffineN.layoutGroup(n, k, 8, 32);
        var p = Projection.empty(self.d);
        errdefer p.free();
        p.n = n;
        p.k = k;
        {
            var raw_w = try cuda.DeviceBuffer.fromHost(self.d, words);
            defer raw_w.free();
            p.w = try cuda.DeviceBuffer.alloc(self.d, lay.words);
            const total: u64 = @as(u64, lay.npad / 64) * kg * 512;
            var g: cuda.Args = .{};
            g.add(raw_w.ptr);
            for ([_]usize{ 8, n, k / 4, kg }) |v| g.add(@as(c_int, @intCast(v)));
            g.add(p.w.ptr);
            g.add(@as(c_longlong, @intCast(total)));
            try cuda.launch.launch(self.pack8_g32_fn, .{ .grid = .{ .x = @intCast((total + 255) / 256) }, .block = .{ .x = 256 } }, self.stream, &g);
            try self.stream.synchronize();
        }
        {
            var raw_s = try cuda.DeviceBuffer.fromHost(self.d, scales);
            defer raw_s.free();
            var raw_b = try cuda.DeviceBuffer.fromHost(self.d, biases);
            defer raw_b.free();
            p.s = try cuda.DeviceBuffer.alloc(self.d, lay.scales);
            p.b = try cuda.DeviceBuffer.alloc(self.d, lay.scales);
            // tf_transpose_pad16 bounds-checks col < n and zero-fills rows n..npad-1.
            const cells = @as(u64, kg) * lay.npad;
            const cfg: cuda.Config = .{ .grid = .{ .x = @intCast((cells + 255) / 256) }, .block = .{ .x = 256 } };
            var gs: cuda.Args = .{};
            gs.add(raw_s.ptr);
            for ([_]usize{ n, kg, lay.npad }) |v| gs.add(@as(c_int, @intCast(v)));
            gs.add(p.s.ptr);
            try cuda.launch.launch(self.scales_fn, cfg, self.stream, &gs);
            var gb: cuda.Args = .{};
            gb.add(raw_b.ptr);
            for ([_]usize{ n, kg, lay.npad }) |v| gb.add(@as(c_int, @intCast(v)));
            gb.add(p.b.ptr);
            try cuda.launch.launch(self.scales_fn, cfg, self.stream, &gb);
            try self.stream.synchronize();
        }
        p.affine8 = .{ .w = p.w.ptr, .s = p.s.ptr, .b = p.b.ptr, .n = n, .k = k, .npad = lay.npad, .bits = 8, .group = 32 };
        return p;
    }
};

/// Repack the checkpoint's BF16 bits without rounding or widening the resident weight.
pub fn dense(gpa: std.mem.Allocator, driver: *const cuda.Driver, t: core.safetensors.Tensor) !Projection {
    if (t.rank != 2 or t.dtype != .bf16 or t.dim(0) == 0 or t.dim(1) == 0 or t.dim(1) % 64 != 0)
        return error.UnexpectedTensor;
    const n = t.dim(0);
    const k = t.dim(1);
    const count = try std.math.mul(usize, n, k);
    if (t.bytes.len != try std.math.mul(usize, count, 2)) return error.UnexpectedTensor;
    const input = try gpa.alloc(u16, count);
    defer gpa.free(input);
    for (input, 0..) |*v, i| v.* = std.mem.readInt(u16, t.bytes[i * 2 ..][0..2], .little);
    const tiled = try gpa.alloc(u16, cuda.nvfp4.padded(n) * k);
    defer gpa.free(tiled);
    cuda.qmmf.packBf16(tiled, input, n, k);
    var p = Projection.empty(driver);
    p.w = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(tiled));
    p.n = n;
    p.k = k;
    p.native = cuda.modelopt.bf16Weight(p.w.ptr, n, k);
    return p;
}

/// E4M3 codes and UE8M0 group-32 scales are permuted only; calibration metadata is not applied as another scale.
pub fn mxfp8(gpa: std.mem.Allocator, driver: *const cuda.Driver, w: core.safetensors.Tensor, s: core.safetensors.Tensor) !Projection {
    if (w.rank != 2 or w.dtype != .f8_e4m3 or w.dim(0) == 0 or w.dim(1) == 0 or w.dim(1) % 64 != 0)
        return error.UnexpectedTensor;
    const n = w.dim(0);
    const k = w.dim(1);
    const count = try std.math.mul(usize, n, k);
    if (w.bytes.len != count or !s.is(.u8, &.{ n, k / 32 }) or s.bytes.len != count / 32)
        return error.UnexpectedTensor;
    const codes = try gpa.alloc(u8, cuda.mxfp8.padded(n) * k);
    defer gpa.free(codes);
    const scales = try gpa.alloc(u8, codes.len / 32);
    defer gpa.free(scales);
    cuda.mxfp8.packCodes(codes, w.bytes, n, k);
    cuda.mxfp8.packScales(scales, s.bytes, n, k);
    var p = Projection.empty(driver);
    p.w = try cuda.DeviceBuffer.fromHost(driver, codes);
    errdefer p.w.free();
    p.s = try cuda.DeviceBuffer.fromHost(driver, scales);
    p.n = n;
    p.k = k;
    p.native = cuda.mxfp8.weight(p.w.ptr, p.s.ptr, n, k);
    return p;
}
