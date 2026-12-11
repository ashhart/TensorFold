//! Host checks for cuda_exl3_linear: the F16 -> BF16 router conversion and the padded-row slice descriptor.
const std = @import("std");
const cuda = @import("cuda");
const linear = @import("cuda_exl3_linear.zig");

fn h(bits: u16) [2]u8 {
    var b: [2]u8 = undefined;
    std.mem.writeInt(u16, &b, bits, .little);
    return b;
}

fn f16Of(bits: u16) f16 {
    return @bitCast(bits);
}

fn concat(comptime n: usize, parts: [n][2]u8) [2 * n]u8 {
    var out: [2 * n]u8 = undefined;
    for (parts, 0..) |p, i| out[i * 2 ..][0..2].* = p;
    return out;
}

test "exactRouterBits keeps exact normals, zeros and subnormals and refuses lossy or nonfinite values" {
    const t = std.testing;
    try t.expectEqual(@as(u16, 0x3F80), try linear.exactRouterBits(f16Of(0x3C00))); // 1
    try t.expectEqual(@as(u16, 0xBF80), try linear.exactRouterBits(f16Of(0xBC00))); // -1
    try t.expectEqual(@as(u16, 0x3FC0), try linear.exactRouterBits(f16Of(0x3E00))); // 1.5
    try t.expectEqual(@as(u16, 0x3F00), try linear.exactRouterBits(f16Of(0x3800))); // 0.5
    try t.expectEqual(@as(u16, 0x4000), try linear.exactRouterBits(f16Of(0x4000))); // 2
    try t.expectEqual(@as(u16, 0x0000), try linear.exactRouterBits(f16Of(0x0000))); // +0
    try t.expectEqual(@as(u16, 0x8000), try linear.exactRouterBits(f16Of(0x8000))); // -0 keeps its sign
    // f16 subnormals are normal in bf16: 2^-24, 2^-23 and 3*2^-24
    try t.expectEqual(@as(u16, 0x3380), try linear.exactRouterBits(f16Of(0x0001)));
    try t.expectEqual(@as(u16, 0x3400), try linear.exactRouterBits(f16Of(0x0002)));
    try t.expectEqual(@as(u16, 0x3440), try linear.exactRouterBits(f16Of(0x0003)));
    // 1+2^-10 sits below bf16's step, 1+2^-8 is the step's tie, and 1023*2^-24 needs ten bits
    try t.expectError(error.InexactHy4RouterWeight, linear.exactRouterBits(f16Of(0x3C01)));
    try t.expectError(error.InexactHy4RouterWeight, linear.exactRouterBits(f16Of(0x3C04)));
    try t.expectError(error.InexactHy4RouterWeight, linear.exactRouterBits(f16Of(0x3C05)));
    try t.expectError(error.InexactHy4RouterWeight, linear.exactRouterBits(f16Of(0x03FF)));
    try t.expectError(error.InexactHy4RouterWeight, linear.exactRouterBits(f16Of(0x7BFF))); // 65504
    try t.expectError(error.NonFiniteHy4RouterWeight, linear.exactRouterBits(f16Of(0x7C00)));
    try t.expectError(error.NonFiniteHy4RouterWeight, linear.exactRouterBits(f16Of(0xFC00)));
    try t.expectError(error.NonFiniteHy4RouterWeight, linear.exactRouterBits(f16Of(0x7E00)));
}

test "f16BytesToBf16 fills exact rows and leaves dst untouched when one word is inexact" {
    const t = std.testing;
    const src = concat(6, .{ h(0x3C00), h(0xBC00), h(0x0000), h(0x8000), h(0x0001), h(0x3E00) });
    var dst: [6]u16 = @splat(0xAAAA);
    try linear.f16BytesToBf16(&dst, &src);
    try t.expectEqualSlices(u16, &[_]u16{ 0x3F80, 0xBF80, 0x0000, 0x8000, 0x3380, 0x3FC0 }, &dst);

    const lossy = concat(3, .{ h(0x3C00), h(0x3C04), h(0x3C00) });
    var kept: [3]u16 = @splat(0xAAAA);
    try t.expectError(error.InexactHy4RouterWeight, linear.f16BytesToBf16(&kept, &lossy));
    try t.expectEqualSlices(u16, &[_]u16{ 0xAAAA, 0xAAAA, 0xAAAA }, &kept);

    const infinite = concat(2, .{ h(0x3C00), h(0x7C00) });
    var blocked: [2]u16 = @splat(0xAAAA);
    try t.expectError(error.NonFiniteHy4RouterWeight, linear.f16BytesToBf16(&blocked, &infinite));
    try t.expectEqualSlices(u16, &[_]u16{ 0xAAAA, 0xAAAA }, &blocked);

    const odd = [_]u8{ 0x00, 0x3C, 0x00 };
    var one: [1]u16 = undefined;
    try t.expectError(error.BadHy4RouterWeight, linear.f16BytesToBf16(&one, &odd));
    var short: [2]u16 = undefined;
    try t.expectError(error.BadHy4RouterWeight, linear.f16BytesToBf16(&short, &.{ 0x00, 0x3C }));
    var long: [1]u16 = undefined;
    try t.expectError(error.BadHy4RouterWeight, linear.f16BytesToBf16(&long, &src));
}

fn weight(k: u32, n: u32) cuda.exl3.Weight {
    const st = cuda.exl3.strides(k, n, 4, false);
    return .{
        .trellis = 0x1000,
        .suh = 0x2000,
        .svh = 0x3000,
        .k = k,
        .n = n,
        .halves = 4,
        .codebook = .mul1,
        .stride_k = st.k,
        .stride_nb = st.nb,
    };
}

test "paddedSlice dispatches on the stored width and refuses a mismatched shape" {
    const t = std.testing;
    const padded: linear.Linear = .{ .exl3 = .{ .weight = weight(2048, 640), .out_logical = 576, .out_padded = 640 } };
    try t.expect(try linear.paddedSlice(padded, 576, 2048));
    try t.expect(try padded.paddedSlice(576, 2048)); // the method spelling matches the module alias

    const exact: linear.Linear = .{ .exl3 = .{ .weight = weight(2048, 512), .out_logical = 512, .out_padded = 512 } };
    try t.expectEqual(false, try linear.paddedSlice(exact, 512, 2048));

    try t.expectEqual(false, try linear.paddedSlice(.{ .bf16 = 7 }, 576, 2048));

    try t.expectError(error.Exl3Shape, linear.paddedSlice(padded, 640, 2048)); // the logical width must match
    try t.expectError(error.Exl3Shape, linear.paddedSlice(padded, 576, 1024)); // and so must k
    const short: linear.Linear = .{ .exl3 = .{ .weight = weight(2048, 512), .out_logical = 576, .out_padded = 512 } };
    try t.expectError(error.Exl3Shape, linear.paddedSlice(short, 576, 2048)); // stored below logical
    const mismatched: linear.Linear = .{ .exl3 = .{ .weight = weight(2048, 640), .out_logical = 576, .out_padded = 768 } };
    try t.expectError(error.Exl3Shape, linear.paddedSlice(mismatched, 576, 2048)); // out_padded must equal weight.n
}

test "the kv_a padded row slice copies 576 of 640 columns per row" {
    const t = std.testing;
    const c = linear.sliceCopy(0x8000, 0x9000, 3, 576, 640, 2);
    try t.expectEqual(@as(u64, 0x8000), c.src);
    try t.expectEqual(@as(u64, 0x9000), c.dst);
    try t.expectEqual(@as(usize, 640 * 2), c.src_pitch); // rows sit 640 bf16 apart in the scratch
    try t.expectEqual(@as(usize, 576 * 2), c.dst_pitch); // and 576 apart in y
    try t.expectEqual(@as(usize, 576 * 2), c.width);
    try t.expectEqual(@as(usize, 3), c.height);
    try t.expectEqual(@as(c_int, 2), c.src_type);
    try t.expectEqual(@as(c_int, 2), c.dst_type);

    // an f32 output stretches every pitch and the row width by two
    const w = linear.sliceCopy(0x8000, 0x9000, 2, 576, 640, 4);
    try t.expectEqual(@as(usize, 640 * 4), w.src_pitch);
    try t.expectEqual(@as(usize, 576 * 4), w.dst_pitch);
    try t.expectEqual(@as(usize, 576 * 4), w.width);
    try t.expectEqual(@as(usize, 2), w.height);

    // with no pad, one row's pitch is its width: the copy is the whole row
    const one = linear.sliceCopy(1, 2, 1, 128, 128, 2);
    try t.expectEqual(one.width, one.src_pitch);
    try t.expectEqual(one.width, one.dst_pitch);
}
