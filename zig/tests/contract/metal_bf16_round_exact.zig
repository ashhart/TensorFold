//! Bit-exactness and planted-control checks for the shared Metal NaN-quieting round-to-even BF16 helper.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const loop4hc = @import("qwen4_loop4hc");

const probe_src =
    \\
    \\kernel void tf_bf16_round_probe(const device uint* in [[buffer(0)]],
    \\                                device ushort* out [[buffer(1)]],
    \\                                uint gid [[thread_position_in_grid]]) {
    \\  out[gid] = tf_round_bf16(as_type<float>(in[gid]));
    \\}
    \\
;

const nan_old = "if ((u & 0x7fffffffu) > 0x7f800000u) return ushort((u >> 16u) | 0x40u);";
const nan_bad = "if ((u & 0x7fffffffu) > 0x7f800000u) return ushort(u >> 16u);";
const tie_old = "return ushort((u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u);";
const tie_bad = "return ushort((u + 0x7fffu) >> 16u);";

fn refRoundBf16(u: u32) u16 {
    if ((u & 0x7fff_ffff) > 0x7f80_0000) return @truncate((u >> 16) | 0x40);
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

fn buildInputs(a: std.mem.Allocator) ![]u32 {
    var list: std.ArrayList(u32) = .empty;
    errdefer list.deinit(a);
    const edges = [_]u32{
        0x0000_0000, 0x8000_0000, // +0.0, -0.0
        0x0000_0001, 0x0000_7fff, 0x0000_8000, 0x0000_8001, // tiny subnormals & tie
        0x0001_8000, 0x007f_ffff, 0x0080_0000, 0x8000_8000, // odd subnormal tie, normal boundary
        0x3f80_0000, 0x3f80_7fff, 0x3f80_8000, 0x3f80_8001, // 1.0 even tie (rounds down)
        0x3f81_7fff, 0x3f81_8000, 0x3f81_8001, // odd LSB tie (rounds up)
        0xbf80_8000, 0xbf81_8000, // negative even/odd ties
        0x7f7f_7fff, 0x7f7f_8000, 0x7f7f_ffff, // max finite -> +Inf overflow
        0xff7f_7fff, 0xff7f_8000, 0xff7f_ffff, // -max finite -> -Inf overflow
        0x7f80_0000, 0xff80_0000, // +Inf, -Inf
        0x7fc0_0000, 0xffc0_1234, // quiet NaNs
        0x7f80_0001, 0x7fbf_ffff, 0xff80_0001, // signaling NaNs
    };
    try list.appendSlice(a, &edges);
    var prng = std.Random.DefaultPrng.init(0x2251bf16);
    const rng = prng.random();
    for (0..4096) |_| try list.append(a, rng.int(u32));
    return list.toOwnedSlice(a);
}

fn runProbe(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, src: []const u8, inputs: []const u32, check_fn: ?[:0]const u8) ![]u16 {
    const full = try std.mem.concat(a, u8, &.{ src, probe_src });
    defer a.free(full);
    const lib = try mtl.Library.fromSource(device, full, mtl.CompileOptions.mlx());
    defer lib.deinit();
    if (check_fn) |name| {
        const real_pipe = try mtl.Pipeline.init(device, lib, name, false);
        real_pipe.deinit();
    }
    const pipe = try mtl.Pipeline.init(device, lib, "tf_bf16_round_probe", false);
    defer pipe.deinit();
    const b_in = try device.buffer(inputs.len * 4, mtl.ResourceOptions.shared);
    defer b_in.deinit();
    const b_out = try device.buffer(inputs.len * 2, mtl.ResourceOptions.shared);
    defer b_out.deinit();
    @memcpy(b_in.contents()[0 .. inputs.len * 4], std.mem.sliceAsBytes(inputs));
    @memset(std.mem.bytesAsSlice(u16, b_out.contents()[0 .. inputs.len * 2]), 0xa55a);
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    e.setPipeline(pipe);
    e.setBuffer(b_in, 0, 0);
    e.setBuffer(b_out, 0, 1);
    e.dispatchGroups(.{ .width = (inputs.len + 63) / 64 }, .{ .width = 64 });
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GpuFailed;
    const out = try a.alloc(u16, inputs.len);
    @memcpy(std.mem.sliceAsBytes(out), b_out.contents()[0 .. inputs.len * 2]);
    return out;
}

test "bf16 round exact: EXL3 fast, EXL3 decode, and Loop4-HC match bit-for-bit with failing controls" {
    const a = std.testing.allocator;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch |err| {
        if (err == error.NoDevice) return error.SkipZigTest;
        return err;
    };
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();

    const inputs = try buildInputs(a);
    defer a.free(inputs);
    const want = try a.alloc(u16, inputs.len);
    defer a.free(want);
    for (inputs, 0..) |u, i| want[i] = refRoundBf16(u);

    const targets = [_]struct { src: []const u8, fn_name: [:0]const u8 }{
        .{ .src = sources.core_exl3_fast, .fn_name = "tf_exl3_rot_combine" },
        .{ .src = sources.core_exl3_fast_decode, .fn_name = "tf_exl3_fast_decode_out_r1" },
        .{ .src = loop4hc.family.metal_loop4hc.source(), .fn_name = "qwen4_loop4hc_cd_hidden" },
    };
    for (targets) |tgt| {
        const got = try runProbe(a, device, queue, tgt.src, inputs, tgt.fn_name);
        defer a.free(got);
        try std.testing.expectEqualSlices(u16, want, got);
    }

    // Planted control A: dropping NaN quieting must turn sNaN 0x7f800001 into 0x7f80 instead of 0x7fc0.
    const base = sources.core_exl3_fast_decode;
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, base, nan_old));
    const bad_nan = try std.mem.replaceOwned(u8, a, base, nan_old, nan_bad);
    defer a.free(bad_nan);
    const got_nan = try runProbe(a, device, queue, bad_nan, inputs, null);
    defer a.free(got_nan);
    try std.testing.expect(!std.mem.eql(u16, want, got_nan));

    // Planted control B: dropping round-to-even tie bit must break odd-LSB midpoint ties.
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, base, tie_old));
    const bad_tie = try std.mem.replaceOwned(u8, a, base, tie_old, tie_bad);
    defer a.free(bad_tie);
    const got_tie = try runProbe(a, device, queue, bad_tie, inputs, null);
    defer a.free(got_tie);
    try std.testing.expect(!std.mem.eql(u16, want, got_tie));
}
