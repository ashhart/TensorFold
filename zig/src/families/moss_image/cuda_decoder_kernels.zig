//! MOSS-Image's image decoder kernels (moss_image_decoder.cu): their launches and picture geometry.
const std = @import("std");
const cuda = @import("cuda");

fn int(x: usize) c_int {
    return @intCast(x);
}

fn ceil(n: usize, d: usize) u32 {
    return @intCast((n + d - 1) / d);
}

/// Pixels a GroupNorm statistics part sums, as the metal decoder's chunk.
pub const chunk = 256;

/// The chunks of `n` pixels a GroupNorm's statistics take.
pub fn chunks(n: usize) usize {
    return (n + chunk - 1) / chunk;
}

/// Whether the active context's device supports Hopper+ programmatic dependent launches (sm_90+).
pub fn dependentLaunches(d: *const cuda.Driver) bool {
    var dev: cuda.abi.Device = 0;
    var major: c_int = 0;
    if (d.api.cuCtxGetDevice(&dev) != cuda.abi.success) return false;
    return d.api.cuDeviceGetAttribute(&major, .compute_capability_major, dev) == cuda.abi.success and major >= 9;
}

pub const Kernels = struct {
    mod: cuda.Module,
    unpack: cuda.Function,
    gemm: cuda.Function,
    conv3x3: cuda.Function,
    group_part: cuda.Function,
    group_finish: cuda.Function,
    norm: cuda.Function,
    softmax: cuda.Function,
    pdl: bool = false,

    pub fn load(d: *const cuda.Driver) !Kernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(d, cuda.kernels.moss_image_decoder);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .unpack = try mod.function("tf_md_unpack"),
            .gemm = try mod.function("tf_md_gemm"),
            .conv3x3 = try mod.function("tf_md_conv3x3"),
            .group_part = try mod.function("tf_md_group_part"),
            .group_finish = try mod.function("tf_md_group_finish"),
            .norm = try mod.function("tf_md_norm"),
            .softmax = try mod.function("tf_md_softmax"),
            .pdl = dependentLaunches(d),
        };
    }

    pub fn unload(k: *Kernels) void {
        k.mod.unload();
    }
};

fn go(f: cuda.Function, s: cuda.Stream, grid: cuda.launch.Dim3, threads: u32, pdl: bool, a: *cuda.Args) !void {
    try cuda.launch.launch(f, .{ .grid = grid, .block = .{ .x = threads }, .pdl = pdl }, s, a);
}

/// z = the latents [rows, columns, 128] with the batch norm undone, each 2 x 2 patch unpacked: [2 rows, 2 columns, 32].
pub fn unpack(k: *const Kernels, s: cuda.Stream, x: u64, scale: u64, mean: u64, z: u64, rows: usize, columns: usize) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ x, scale, mean, z }) |v| a.add(v);
    for ([_]usize{ rows, columns }) |v| a.add(int(v));
    try go(k.unpack, s, .{ .x = ceil(rows * columns * 4, 8) }, 256, k.pdl, &a);
}

/// y [m, n] = x [m, k] . w + bias (+ r): w is [k, n] rows apart by `ldb`, or [n, k] when `transposed`.
pub fn gemm(k: *const Kernels, s: cuda.Stream, x: u64, w: u64, bias: u64, r: u64, y: u64, m: usize, n: usize, width: usize, lda: usize, ldb: usize, transposed: bool, add: bool) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ x, w, bias, r, y }) |v| a.add(v);
    for ([_]usize{ m, n, width, lda, ldb }) |v| a.add(int(v));
    a.add(@as(c_int, @intFromBool(transposed)));
    a.add(@as(c_int, @intFromBool(add)));
    try go(k.gemm, s, .{ .x = ceil(n, 64), .y = ceil(m, 64) }, 256, k.pdl, &a);
}

/// A 3x3 convolution's size: its output picture, its channels, and whether x is read nearest from half size.
pub const ConvShape = struct { rows: usize, cols: usize, cin: usize, cout: usize, up: bool = false };

/// y = conv3x3(x) + b (+ r) at shape.rows x shape.cols, u [9 taps][cin][cout], the taps row major.
pub fn conv3x3(k: *const Kernels, s: cuda.Stream, x: u64, u: u64, bias: u64, r: u64, y: u64, shape: ConvShape, add: bool) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ x, u, bias, r, y }) |v| a.add(v);
    for ([_]usize{ shape.rows, shape.cols, shape.cin, shape.cout }) |v| a.add(int(v));
    a.add(@as(c_int, @intFromBool(shape.up)));
    a.add(@as(c_int, @intFromBool(add)));
    try go(k.conv3x3, s, .{ .x = ceil(shape.cout, 32), .y = ceil(shape.rows, 8), .z = ceil(shape.cols, 16) }, 256, k.pdl, &a);
}

/// A chunk of pixels' sums of a GroupNorm's group, or of (x - mean)^2 when centered, into part [32, chunks].
pub fn groupPart(k: *const Kernels, s: cuda.Stream, x: u64, stats: u64, part: u64, pixels: usize, channels: usize, centered: bool) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ x, stats, part }) |v| a.add(v);
    for ([_]usize{ pixels, channels, chunk, chunks(pixels) }) |v| a.add(int(v));
    a.add(@as(c_int, @intFromBool(centered)));
    try go(k.group_part, s, .{ .x = @intCast(chunks(pixels)) }, @intCast(channels), k.pdl, &a);
}

/// stats' 32 means from part, or (centered) its 32 rstd: 1 / sqrt(var + eps).
pub fn groupFinish(k: *const Kernels, s: cuda.Stream, part: u64, stats: u64, pixels: usize, channels: usize, centered: bool, eps: f32) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ part, stats }) |v| a.add(v);
    for ([_]usize{ pixels, channels, chunks(pixels) }) |v| a.add(int(v));
    a.add(@as(c_int, @intFromBool(centered)));
    a.add(eps);
    try go(k.group_finish, s, .{ .x = 1 }, 1024, k.pdl, &a);
}

/// y = GroupNorm(x) by stats (mean, rstd a group) with g and beta, then SiLU when silu; x, y [pixels, channels].
pub fn norm(k: *const Kernels, s: cuda.Stream, x: u64, stats: u64, g: u64, beta: u64, y: u64, pixels: usize, channels: usize, silu: bool) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ x, stats, g, beta, y }) |v| a.add(v);
    a.add(int(channels));
    a.add(@as(c_int, @intFromBool(silu)));
    try go(k.norm, s, .{ .x = @intCast(pixels) }, @intCast(channels), k.pdl, &a);
}

/// scores [rows, rows] = softmax(scores * scale) of each row, in place.
pub fn softmax(k: *const Kernels, s: cuda.Stream, scores: u64, rows: usize, scale: f32) !void {
    var a: cuda.Args = .{};
    a.add(scores);
    a.add(int(rows));
    a.add(scale);
    try go(k.softmax, s, .{ .x = @intCast(rows) }, 256, k.pdl, &a);
}

test "launch geometry: the channels' tiles, the pixel chunks and the blocks a picture launches" {
    try std.testing.expectEqual(@as(u32, 18), ceil(1152, 64));
    try std.testing.expectEqual(@as(u32, 2), ceil(128, 64));
    try std.testing.expectEqual(@as(u32, 64), ceil(1024, 16));
    try std.testing.expectEqual(@as(u32, 128), ceil(1024, 8));
    try std.testing.expectEqual(@as(u32, 2048), ceil(64 * 64 * 4, 8));
    try std.testing.expectEqual(@as(usize, 4096), chunks(1024 * 1024));
    try std.testing.expectEqual(@as(usize, 64), chunks(16384));
    try std.testing.expectEqual(@as(usize, 1), chunks(1));
}

test "moss_image_decoder: Hopper+ PDL gate and launch attribute dispatch" {
    const abi = cuda.abi;
    const Mock = struct {
        var ctx_res: abi.Result = abi.success;
        var major: c_int = 8;
        var plain: usize = 0;
        var pdl_ex: usize = 0;
        fn ctxDev(dev: *abi.Device) callconv(.c) abi.Result {
            dev.* = 0;
            return ctx_res;
        }
        fn devAttr(out: *c_int, attr: abi.DeviceAttribute, _: abi.Device) callconv(.c) abi.Result {
            out.* = if (attr == .compute_capability_major) major else 0;
            return abi.success;
        }
        fn plainFn(_: abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            plain += 1;
            return abi.success;
        }
        fn exFn(cfg: *const abi.LaunchConfig, _: abi.Function, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            if (cfg.attrs) |attrs| for (attrs[0..cfg.num_attrs]) |at| {
                if (at.id == .programmatic_stream_serialization and at.value.int == 1) pdl_ex += 1;
            };
            return abi.success;
        }
    };
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuCtxGetDevice = Mock.ctxDev;
    d.api.cuDeviceGetAttribute = Mock.devAttr;
    d.api.cuLaunchKernel = Mock.plainFn;
    d.api.cuLaunchKernelEx = Mock.exFn;
    Mock.ctx_res = abi.success;
    Mock.major = 8;
    try std.testing.expect(!dependentLaunches(&d));
    Mock.major = 9;
    try std.testing.expect(dependentLaunches(&d));
    Mock.ctx_res = abi.error_not_ready;
    try std.testing.expect(!dependentLaunches(&d));

    const f: cuda.Function = .{ .d = &d, .handle = @ptrFromInt(1) };
    const s: cuda.Stream = .{ .d = &d, .handle = null };
    const shape: ConvShape = .{ .rows = 8, .cols = 16, .cin = 32, .cout = 32 };
    var k: Kernels = .{ .mod = .{ .d = &d, .handle = null }, .unpack = f, .gemm = f, .conv3x3 = f, .group_part = f, .group_finish = f, .norm = f, .softmax = f };
    try std.testing.expect(!k.pdl);
    Mock.plain = 0;
    Mock.pdl_ex = 0;
    for ([_]bool{ false, true }) |en| {
        k.pdl = en;
        try unpack(&k, s, 1, 2, 3, 4, 4, 4);
        try gemm(&k, s, 1, 2, 3, 4, 5, 64, 64, 32, 32, 64, false, false);
        try conv3x3(&k, s, 1, 2, 3, 4, 5, shape, false);
        try groupPart(&k, s, 1, 2, 3, 256, 128, false);
        try groupFinish(&k, s, 1, 2, 256, 128, true, 1e-6);
        try norm(&k, s, 1, 2, 3, 4, 5, 256, 128, true);
        try softmax(&k, s, 1, 64, 0.125);
    }
    try std.testing.expectEqual(@as(usize, 7), Mock.plain);
    try std.testing.expectEqual(@as(usize, 7), Mock.pdl_ex);
}
