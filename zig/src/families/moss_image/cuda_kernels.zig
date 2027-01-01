//! MOSS-Image's own CUDA kernels (moss_image.cu): the modulated norm, q/k with the rotary, situ and the gated add.
const std = @import("std");
const cuda = @import("cuda");

/// The image decoder's kernels (moss_image_decoder.cu), which the kernel contract's unpack suite launches.
pub const decoder = @import("cuda_decoder_kernels.zig");

/// The prompt encoder's kernels (moss_image_encoder.cu), which the kernel contract's encoder suites launch.
pub const encoder = @import("cuda_encoder_kernels.zig");

fn int(x: usize) c_int {
    return @intCast(x);
}

fn ceil(n: usize, d: usize) u32 {
    return @intCast((n + d - 1) / d);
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
    norm: cuda.Function,
    qk: cuda.Function,
    situ: cuda.Function,
    gate_add: cuda.Function,
    pdl: bool = false,

    pub fn load(d: *const cuda.Driver) !Kernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(d, cuda.kernels.moss_image);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .norm = try mod.function("tf_moss_norm"),
            .qk = try mod.function("tf_moss_qk"),
            .situ = try mod.function("tf_moss_situ"),
            .gate_add = try mod.function("tf_moss_gate_add"),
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

/// y = the RMSNorm of `rows` rows of x with weight w, then bf16(bf16(y s) + b) when `modulated`.
pub fn norm(k: *const Kernels, s: cuda.Stream, x: u64, w: u64, scale: u64, shift: u64, y: u64, rows: usize, width: usize, eps: f32, modulated: bool) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ x, w, scale, shift, y }) |v| a.add(v);
    a.add(int(width));
    a.add(eps);
    a.add(@as(c_int, @intFromBool(modulated)));
    try go(k.norm, s, .{ .x = @intCast(rows) }, 256, k.pdl, &a);
}

/// q, k heads normed and rotated, v copied: rows `stride` apart into packed q | k | v rows of 3 heads 128.
pub fn qk(k: *const Kernels, s: cuda.Stream, qr: u64, kr: u64, vr: u64, nq: u64, nk: u64, cos: u64, sin: u64, qkv: u64, rows: usize, heads: usize, stride: usize, eps: f32) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ qr, kr, vr, nq, nk, cos, sin, qkv }) |v| a.add(v);
    for ([_]usize{ rows, heads, stride }) |v| a.add(int(v));
    a.add(eps);
    try go(k.qk, s, .{ .x = @intCast(rows), .y = ceil(heads, 8) }, 256, k.pdl, &a);
}

/// o [rows][width] = situ(h, g), h and g rows `stride` apart.
pub fn situ(k: *const Kernels, s: cuda.Stream, h: u64, g: u64, o: u64, rows: usize, width: usize, stride: usize) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ h, g, o }) |v| a.add(v);
    for ([_]usize{ width, stride, rows }) |v| a.add(int(v));
    try go(k.situ, s, .{ .x = @intCast(rows), .y = ceil(width, 256) }, 256, k.pdl, &a);
}

/// x += y gated by the vector g by column.
pub fn gateAdd(k: *const Kernels, s: cuda.Stream, x: u64, y: u64, g: u64, rows: usize, width: usize) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ x, y, g }) |v| a.add(v);
    for ([_]usize{ width, rows }) |v| a.add(int(v));
    try go(k.gate_add, s, .{ .x = @intCast(rows), .y = ceil(width, 256) }, 256, k.pdl, &a);
}

test "launch geometry: rows on grid x (past y's 65,535), 256-column strips on y" {
    try std.testing.expectEqual(@as(u32, 12), ceil(3072, 256));
    try std.testing.expectEqual(@as(u32, 3), ceil(24, 8));
}

test "moss_image cuda_kernels: Hopper+ PDL gate and launch attribute dispatch" {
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
    Mock.major = 7;
    try std.testing.expect(!dependentLaunches(&d));
    Mock.major = 8;
    try std.testing.expect(!dependentLaunches(&d));
    Mock.major = 9;
    try std.testing.expect(dependentLaunches(&d));
    Mock.major = 12;
    try std.testing.expect(dependentLaunches(&d));
    Mock.ctx_res = abi.error_not_ready;
    try std.testing.expect(!dependentLaunches(&d));

    const f: cuda.Function = .{ .d = &d, .handle = @ptrFromInt(1) };
    const s: cuda.Stream = .{ .d = &d, .handle = null };
    var k: Kernels = .{ .mod = .{ .d = &d, .handle = null }, .norm = f, .qk = f, .situ = f, .gate_add = f };
    try std.testing.expect(!k.pdl);
    Mock.plain = 0;
    Mock.pdl_ex = 0;
    try norm(&k, s, 0x100, 0x200, 0x300, 0x400, 0x500, 4, 256, 1e-6, true);
    try qk(&k, s, 0x100, 0x200, 0x300, 0x400, 0x500, 0x600, 0x700, 0x800, 4, 8, 1024, 1e-6);
    try situ(&k, s, 0x100, 0x200, 0x300, 4, 256, 256);
    try gateAdd(&k, s, 0x100, 0x200, 0x300, 4, 256);
    try std.testing.expectEqual(@as(usize, 4), Mock.plain);
    try std.testing.expectEqual(@as(usize, 0), Mock.pdl_ex);

    k.pdl = true;
    try norm(&k, s, 0x100, 0x200, 0x300, 0x400, 0x500, 4, 256, 1e-6, false);
    try qk(&k, s, 0x100, 0x200, 0x300, 0x400, 0x500, 0x600, 0x700, 0x800, 4, 8, 1024, 1e-6);
    try situ(&k, s, 0x100, 0x200, 0x300, 4, 256, 256);
    try gateAdd(&k, s, 0x100, 0x200, 0x300, 4, 256);
    try std.testing.expectEqual(@as(usize, 4), Mock.plain);
    try std.testing.expectEqual(@as(usize, 4), Mock.pdl_ex);
}
