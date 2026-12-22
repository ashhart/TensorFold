// Host refusal tests proving malformed CUDA vision geometry performs zero GPU allocs, copies, or launches.
const std = @import("std");
const cuda = @import("cuda");
const config = @import("../config.zig");
const vision = @import("vision.zig");
const geom = @import("vision_geometry.zig");
const kernels = @import("kernels.zig");
const shards_mod = @import("shards.zig");
const wt = @import("weight_types.zig");

const FakeGpu = struct {
    var allocs: usize = 0;
    var host_allocs: usize = 0;
    var copies: usize = 0;
    var launches: usize = 0;

    fn reset() void {
        allocs = 0;
        host_allocs = 0;
        copies = 0;
        launches = 0;
    }

    fn total() usize {
        return allocs + host_allocs + copies + launches;
    }

    fn memAlloc(ptr: *cuda.abi.DevicePtr, _: usize) callconv(.c) cuda.abi.Result {
        allocs += 1;
        ptr.* = 0x10000;
        return cuda.abi.success;
    }

    fn memFree(_: cuda.abi.DevicePtr) callconv(.c) cuda.abi.Result {
        return cuda.abi.success;
    }

    fn hostAlloc(ptr: *?*anyopaque, _: usize, _: c_uint) callconv(.c) cuda.abi.Result {
        host_allocs += 1;
        ptr.* = null;
        return cuda.abi.success;
    }

    fn memcpyHtoD(_: cuda.abi.DevicePtr, _: ?*const anyopaque, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        copies += 1;
        return cuda.abi.success;
    }

    fn launchFn(
        _: cuda.abi.Function,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: cuda.abi.Stream,
        _: ?[*]?*anyopaque,
        _: ?[*]?*anyopaque,
    ) callconv(.c) cuda.abi.Result {
        launches += 1;
        return cuda.abi.success;
    }

    fn driver() cuda.Driver {
        var d: cuda.Driver = undefined;
        d.func_name = null;
        d.api.cuMemAlloc_v2 = memAlloc;
        d.api.cuMemFree_v2 = memFree;
        d.api.cuMemHostAlloc = hostAlloc;
        d.api.cuMemcpyHtoDAsync_v2 = memcpyHtoD;
        d.api.cuLaunchKernel = launchFn;
        return d;
    }
};

test "VisScratch.init and VisionRuntime.init refuse invalid geometry with zero GPU allocations" {
    const t = std.testing;
    const d = FakeGpu.driver();
    FakeGpu.reset();

    // Fixed-128 head overrun (hidden=2048, heads=32 -> head_dim=64), RMSNorm > 8192, patch!=14, merge!=2.
    const bad_vcs = [_]config.VisionConfig{
        .{ .hidden = 2048, .heads = 32, .head_dim = 64 },
        .{ .hidden = 2048, .heads = 32, .head_dim = 128 },
        .{ .hidden = 2050, .heads = 16, .head_dim = 128 },
        .{ .hidden = 8320, .heads = 65, .head_dim = 128 },
        .{ .patch = 16 },
        .{ .patch = 12 },
        .{ .merge = 1 },
        .{ .merge = 4 },
        .{ .intermediate = 6142 },
        .{ .intermediate = geom.vis_max_inter_dim + 8 },
    };
    for (bad_vcs) |vc| {
        try t.expectError(error.UnsupportedNemochonkVisionGeometry, vision.VisScratch.init(&d, &vc, 3072, 16));
    }
    const ok_vc = config.VisionConfig{};
    try t.expectError(error.UnsupportedNemochonkVisionGeometry, vision.VisScratch.init(&d, &ok_vc, 3074, 16));
    try t.expectError(error.UnsupportedNemochonkVisionGeometry, vision.VisScratch.init(&d, &ok_vc, geom.vis_max_decoder_hidden + 8, 16));
    try t.expectError(error.BadImagePatches, vision.VisScratch.init(&d, &ok_vc, 3072, vision.max_vis_patches + 1));

    // VisionRuntime.init refusals: 0 streams, >8 streams, misaligned/oversized hidden, 0 image_tokens.
    try t.expectError(error.UnsupportedNemochonkVisionGeometry, vision.VisionRuntime.init(t.allocator, &d, 0, 3072, 64));
    try t.expectError(error.UnsupportedNemochonkVisionGeometry, vision.VisionRuntime.init(t.allocator, &d, 9, 3072, 64));
    try t.expectError(error.UnsupportedNemochonkVisionGeometry, vision.VisionRuntime.init(t.allocator, &d, 1, 3076, 64));
    try t.expectError(error.UnsupportedNemochonkVisionGeometry, vision.VisionRuntime.init(t.allocator, &d, 1, geom.vis_max_decoder_hidden + 8, 64));
    try t.expectError(error.UnsupportedNemochonkVisionGeometry, vision.VisionRuntime.init(t.allocator, &d, 1, 3072, 0));
    try t.expectEqual(@as(usize, 0), FakeGpu.total());
}

test "loadWeights and encodeVisionImage refuse invalid geometry and bounds with zero GPU activity" {
    const t = std.testing;
    const d = FakeGpu.driver();
    const s = cuda.Stream{ .d = &d, .handle = @ptrFromInt(2) };
    FakeGpu.reset();

    // loadWeights fails before reading shards or allocating device buffers.
    const c = config.Config{};
    const bad_vc = config.VisionConfig{ .hidden = 2048, .heads = 32, .head_dim = 64 };
    var owned = wt.Owned{ .gpa = t.allocator, .d = &d };
    const dummy_shards: shards_mod.Shards = undefined;
    const dummy_stage = cuda.HostBuffer{ .d = &d, .bytes = &.{} };
    try t.expectError(
        error.UnsupportedNemochonkVisionGeometry,
        vision.loadWeights(t.allocator, &d, s, &c, &bad_vc, &dummy_shards, &owned, dummy_stage),
    );

    // encodeVisionImage refuses bad geometry, bad grid, short scratch, and short destination buffer.
    var dummy_layers: [30]vision.VisionLayerWeights = undefined;
    var vw: vision.VisionWeights = undefined;
    vw.layers = &dummy_layers;
    var k: kernels.Kernels = undefined;
    const ok_vc = config.VisionConfig{};
    const l = try geom.scratchLayout(&ok_vc, c.hidden, 4);
    var host_pix: [4 * geom.vis_patch_pad * 2]u8 align(16) = undefined;
    const mk = struct {
        fn buf(drv: *const cuda.Driver, sz: usize) cuda.DeviceBuffer {
            return .{ .d = drv, .ptr = 0x4000, .len = sz, .borrowed = true };
        }
    }.buf;
    var vs = vision.VisScratch{
        .d = &d,
        .cap_patches = 4,
        .slab = mk(&d, l.total),
        .pixels = mk(&d, l.specs[0]),
        .x = mk(&d, l.specs[1]),
        .norm = mk(&d, l.specs[2]),
        .qh = mk(&d, l.specs[3]),
        .kh = mk(&d, l.specs[4]),
        .vh = mk(&d, l.specs[5]),
        .ao = mk(&d, l.specs[6]),
        .work = mk(&d, l.specs[7]),
        .mid = mk(&d, l.specs[8]),
        .h_pixels = .{ .d = &d, .bytes = &host_pix },
        .bytes = l.total,
    };
    const dst_ok = mk(&d, 4 * @as(usize, c.hidden) * 2);
    const dst_short = mk(&d, @as(usize, c.hidden) * 2 - 2);
    const pixels = try t.allocator.alloc(f32, 4 * geom.vis_patch_raw);
    defer t.allocator.free(pixels);
    @memset(pixels, 0);

    try t.expectError(
        error.UnsupportedNemochonkVisionGeometry,
        vision.encodeVisionImage(s, &k, &c, &bad_vc, &vw, &vs, dst_ok, 0, pixels, 2, 2),
    );
    try t.expectError(
        error.BadImagePatches,
        vision.encodeVisionImage(s, &k, &c, &ok_vc, &vw, &vs, dst_ok, 0, pixels, 3, 2),
    );
    try t.expectError(
        error.ImageTokensExceeded,
        vision.encodeVisionImage(s, &k, &c, &ok_vc, &vw, &vs, dst_short, 0, pixels, 2, 2),
    );
    var short_vs = vs;
    short_vs.qh.len -= 2;
    try t.expectError(
        error.BadImagePatches,
        vision.encodeVisionImage(s, &k, &c, &ok_vc, &vw, &short_vs, dst_ok, 0, pixels, 2, 2),
    );
    try t.expectEqual(@as(usize, 0), FakeGpu.total());
}
