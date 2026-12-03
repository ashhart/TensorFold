//! Metal GPU check: the 2D-tiled and SLC EXL3 prefill decode gives mapped_state_u32's weights for K=2, 3 and 4.
const std = @import("std");
const mtl = @import("metal");
const src = @import("inkling2_exl3_metal");
const prefill_2d = @import("experts_exl3_prefill_2d.zig");

/// Runs the shipped exl3_2d_dec_init/pref1/unp1 per lane and the reference mapped-state decode on the same tile.
const probe =
    \\
    \\[[kernel, max_total_threads_per_threadgroup(32)]] void tf_exl3_2d_decode_probe(
    \\    device const uint* tile [[buffer(0)]], device const half* lut [[buffer(1)]],
    \\    device ushort* got [[buffer(2)]], device ushort* want [[buffer(3)]],
    \\    constant uint& halves [[buffer(4)]], uint lane [[thread_index_in_simdgroup]]) {
    \\  const short2 home = tfp::frag_home(ushort(lane));
    \\  Exl32dDec dec;
    \\  exl3_2d_dec_init(dec, halves, uint(home.y), lane);
    \\  Exl32dRaw1 raw;
    \\  exl3_2d_pref1(dec, tile, raw);
    \\  half w[8];
    \\  exl3_2d_unp1(dec, 0u, lut, raw, w);
    \\  uint maps[8];
    \\  exl3_units_maps(halves, ushort(lane), &maps[0]);
    \\  for (uint e = 0u; e < 8u; ++e) {
    \\    got[lane * 8u + e] = as_type<ushort>(w[e]);
    \\    want[lane * 8u + e] = as_type<ushort>(lut[tf_exl3_mapped_state_u32(tile, maps[e])]);
    \\  }
    \\}
    \\
;

/// One finite FP16 per 16-bit state, so a wrong state shows up as a different weight.
fn fillLut(lut: []align(1) u16) void {
    for (lut, 0..) |*h, s| {
        const bits: u16 = @intCast(s);
        h.* = if ((bits & 0x7c00) == 0x7c00) bits ^ 0x4000 else bits;
    }
}

fn runCase(gpa: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, lut: mtl.Buffer, tile: mtl.Buffer, halves: u8, specialized: bool) !void {
    const body = try std.fmt.allocPrint(gpa, "{s}{s}", .{ src.experts_exl3_units, probe });
    defer gpa.free(body);
    const source = try prefill_2d.prefill2dSource(gpa, if (specialized) halves else 0, body);
    defer gpa.free(source);
    const lib = try mtl.Library.fromSource(device, source, mtl.CompileOptions.mlx());
    defer lib.deinit();
    const pipe = try mtl.Pipeline.init(device, lib, "tf_exl3_2d_decode_probe", false);
    defer pipe.deinit();
    const got = try device.buffer(32 * 8 * 2, mtl.ResourceOptions.shared);
    defer got.deinit();
    const want = try device.buffer(32 * 8 * 2, mtl.ResourceOptions.shared);
    defer want.deinit();
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    e.setPipeline(pipe);
    e.setBuffer(tile, 0, 0);
    e.setBuffer(lut, 0, 1);
    e.setBuffer(got, 0, 2);
    e.setBuffer(want, 0, 3);
    e.setValue(@as(u32, halves), 4);
    e.dispatchGroups(.{ .width = 1 }, .{ .width = 32 });
    e.end();
    cb.commit();
    cb.wait();
    try std.testing.expect(cb.failure() == null);
    const g = std.mem.bytesAsSlice(u16, got.contents()[0 .. 32 * 8 * 2]);
    const w = std.mem.bytesAsSlice(u16, want.contents()[0 .. 32 * 8 * 2]);
    for (g, w, 0..) |gv, wv, i| {
        if (gv != wv) {
            std.debug.print("halves {d} specialized {} lane {d} slot {d}: got 0x{x:0>4} want 0x{x:0>4}\n", .{ halves, specialized, i / 8, i % 8, gv, wv });
            return error.TestExpectedEqual;
        }
    }
}

test "Inkling 2 EXL3 2D/SLC prefill decode matches mapped_state_u32 for K=2,3,4 (halves 4/6/8) on this GPU" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const gpa = std.testing.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    // The 2D and SLC prefill kernels only load on tensor-unit GPUs, and their source needs the tensor ops to compile.
    if (!device.tensorUnits()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();
    const lut = try device.buffer(65536 * 2, mtl.ResourceOptions.shared);
    defer lut.deinit();
    fillLut(std.mem.bytesAsSlice(u16, lut.contents()[0 .. 65536 * 2]));
    const tile = try device.buffer(32 * 4, mtl.ResourceOptions.shared);
    defer tile.deinit();
    var prng = std.Random.DefaultPrng.init(0x2d_de_c0_de);
    const words = std.mem.bytesAsSlice(u32, tile.contents()[0 .. 32 * 4]);
    for (0..8) |_| {
        for (words) |*x| x.* = prng.random().int(u32);
        for ([_]u8{ 4, 6, 8 }) |halves| {
            try runCase(gpa, device, queue, lut, tile, halves, true);
            try runCase(gpa, device, queue, lut, tile, halves, false);
        }
    }
}
