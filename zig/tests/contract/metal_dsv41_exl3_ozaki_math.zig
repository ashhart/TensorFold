//! Exhaustive GPU proof of Metal mul1 ALU over all 65,536 states and int96 add/RNE boundary cases.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const sources = @import("kernel_sources");
const ref = @import("ozaki_ref.zig");
const rig_ = @import("rig.zig");
const x3 = tf.exl3_projection;

const test_kernels =
    \\struct Int96Case { long a, b, c; int exp_shift, _pad; };
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void tf_test_mul1_alu_all(
    \\    device int* out [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    \\  const uint s0 = gid * 2u;
    \\  if (s0 >= 65536u) return;
    \\  const int2 w = tf_ozaki_wint_alu(ushort(s0), ushort(s0 + 1u));
    \\  out[s0] = w.x;
    \\  out[s0 + 1u] = w.y;
    \\}
    \\[[kernel, max_total_threads_per_threadgroup(64)]] void tf_test_int96_cases(
    \\    const device Int96Case* cases [[buffer(0)]], device uint* out_bits [[buffer(1)]],
    \\    constant uint& count [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    \\  if (gid >= count) return;
    \\  uint lo = 0u, mid = 0u;
    \\  int hi = 0;
    \\  tf_ozaki_int96_add(lo, mid, hi, cases[gid].a);
    \\  tf_ozaki_int96_add(lo, mid, hi, cases[gid].b);
    \\  tf_ozaki_int96_add(lo, mid, hi, cases[gid].c);
    \\  out_bits[gid] = as_type<uint>(tf_ozaki_int96_to_f32_rne_exp(lo, mid, hi, cases[gid].exp_shift));
    \\}
    \\struct Int96Raw { uint lo, mid; int hi, exp_shift; };
    \\[[kernel, max_total_threads_per_threadgroup(64)]] void tf_test_int96_raw(
    \\    const device Int96Raw* cases [[buffer(0)]], device uint* out_bits [[buffer(1)]],
    \\    constant uint& count [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    \\  if (gid >= count) return;
    \\  const Int96Raw r = cases[gid];
    \\  out_bits[gid] = as_type<uint>(tf_ozaki_int96_to_f32_rne_exp(r.lo, r.mid, r.hi, r.exp_shift));
    \\}
;

const Int96Case = extern struct { a: i64, b: i64, c: i64, exp_shift: i32, pad: i32 = 0 };
const Int96Raw = extern struct { lo: u32, mid: u32, hi: i32, exp_shift: i32 };

fn packI128To96(v: i128, exp_shift: i32) Int96Raw {
    const u: u128 = @bitCast(v);
    return .{
        .lo = @truncate(u),
        .mid = @truncate(u >> 32),
        .hi = @bitCast(@as(u32, @truncate(u >> 64))),
        .exp_shift = exp_shift,
    };
}

pub fn runGpuMathProofs(a: std.mem.Allocator, device: mtl.Device, rig: *rig_.Rig) !void {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const src = sources.ozaki_int8 ++ test_kernels;
    const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
    defer lib.deinit();
    const p_alu = try mtl.Pipeline.init(device, lib, "tf_test_mul1_alu_all", false);
    defer p_alu.deinit();
    const p_add = try mtl.Pipeline.init(device, lib, "tf_test_int96_cases", false);
    defer p_add.deinit();
    const p_raw = try mtl.Pipeline.init(device, lib, "tf_test_int96_raw", false);
    defer p_raw.deinit();

    // 1. Exhaustive 65,536-state GPU ALU check against exl3_format.mul1WeightInt(s).
    const alu_out = try device.buffer(65536 * 4, mtl.ResourceOptions.shared);
    defer alu_out.deinit();
    {
        const pass = rig.begin();
        const e = pass.e;
        e.setPipeline(p_alu);
        e.setBuffer(alu_out, 0, 0);
        e.dispatchGroups(.{ .width = 32768 / 256 }, .{ .width = 256 });
        try rig.finish(pass);
    }
    const got_w = std.mem.bytesAsSlice(i32, alu_out.contents()[0 .. 65536 * 4]);
    var diffs: usize = 0;
    for (0..65536) |s| {
        const want = x3.format.mul1WeightInt(x3.format.mul1Sum(@intCast(s)));
        if (got_w[s] != want) diffs += 1;
    }
    try std.testing.expectEqual(@as(usize, 0), diffs);

    // 2. Signed 96-bit add/carry/sign-extension cases (incl. lo->mid->hi with mid==0xFFFFFFFF carry-out).
    const add_cases = [_]Int96Case{
        .{ .a = 0, .b = 0, .c = 0, .exp_shift = -41 },
        .{ .a = 1, .b = -1, .c = 0, .exp_shift = -41 },
        .{ .a = 0x7FFFFFFF_FFFFFFFF, .b = 1, .c = 0, .exp_shift = -41 }, // mid carry-out into hi
        .{ .a = 0x7FFFFFFF_FFFFFFFF, .b = 0x7FFFFFFF_FFFFFFFF, .c = 2, .exp_shift = -41 }, // mid==0xFFFFFFFF carry
        .{ .a = -0x7FFFFFFF_FFFFFFFF, .b = -1, .c = 0, .exp_shift = -41 }, // -2^63 -> hi=-1, mid=0x80000000
        .{ .a = -0x7FFFFFFF_FFFFFFFF, .b = -0x7FFFFFFF_FFFFFFFF, .c = -2, .exp_shift = -41 }, // -2^64 exact
        .{ .a = 0x00000000_FFFFFFFF, .b = 1, .c = -0x1_00000000, .exp_shift = -41 }, // lo->mid carry then exact 0
        .{ .a = 0x7FFFFFFF_FFFFFFFF, .b = 0x7FFFFFFF_FFFFFFFF, .c = -0x7FFFFFFF_FFFFFFFF, .exp_shift = -41 },
        .{ .a = -1, .b = -0xFFFFFFFF, .c = 0, .exp_shift = -41 }, // -2^32 exact (lo=0, mid=0xFFFFFFFF, hi=-1)
        .{ .a = -1, .b = 0, .c = 0, .exp_shift = -41 }, // -1 exact (lo=mid=0xFFFFFFFF, hi=-1)
        .{ .a = std.math.minInt(i64), .b = std.math.minInt(i64), .c = 0, .exp_shift = -41 }, // -2^64 minInt
        .{ .a = std.math.maxInt(i64), .b = std.math.minInt(i64), .c = 1, .exp_shift = -41 }, // exact +0.0f
    };
    const add_in = try device.buffer(@sizeOf(@TypeOf(add_cases)), mtl.ResourceOptions.shared);
    defer add_in.deinit();
    @memcpy(add_in.contents()[0..@sizeOf(@TypeOf(add_cases))], std.mem.sliceAsBytes(&add_cases));
    const add_out = try device.buffer(add_cases.len * 4, mtl.ResourceOptions.shared);
    defer add_out.deinit();
    {
        const pass = rig.begin();
        const e = pass.e;
        e.setPipeline(p_add);
        e.setBuffer(add_in, 0, 0);
        e.setBuffer(add_out, 0, 1);
        e.setValue(@as(u32, add_cases.len), 2);
        e.dispatchGroups(.{ .width = 1 }, .{ .width = 64 });
        try rig.finish(pass);
    }
    const add_got = std.mem.bytesAsSlice(u32, add_out.contents()[0 .. add_cases.len * 4]);
    for (add_cases, 0..) |tc, i| {
        const sum: i128 = @as(i128, tc.a) + @as(i128, tc.b) + @as(i128, tc.c);
        const want: u32 = @bitCast(ref.i128ToF32RneExp(sum, tc.exp_shift));
        try std.testing.expectEqual(want, add_got[i]);
    }

    // 3. Exhaustive int96_to_f32_rne_exp regimes: sh==0..>64, ties-to-even, sticky, exp carry, +/-, 0->+0.0f.
    var raws: std.ArrayList(Int96Raw) = .empty;
    defer raws.deinit(a);
    var raw_vals: std.ArrayList(i128) = .empty;
    defer raw_vals.deinit(a);
    const pushRaw = struct {
        fn go(alloc: std.mem.Allocator, rl: *std.ArrayList(Int96Raw), vl: *std.ArrayList(i128), v: i128, es: i32) !void {
            try rl.append(alloc, packI128To96(v, es));
            try vl.append(alloc, v);
        }
    }.go;
    try pushRaw(a, &raws, &raw_vals, 0, -41);
    try pushRaw(a, &raws, &raw_vals, 1, -41);
    try pushRaw(a, &raws, &raw_vals, -1, -41);
    try pushRaw(a, &raws, &raw_vals, (1 << 23) - 1, -23); // sh == 0 max
    try pushRaw(a, &raws, &raw_vals, -((1 << 23) - 1), -23);
    try pushRaw(a, &raws, &raw_vals, (1 << 24) - 1, -24); // msb == 23 (sh == 0)
    try pushRaw(a, &raws, &raw_vals, -(@as(i128, 1) << 32), -32);
    try pushRaw(a, &raws, &raw_vals, -(@as(i128, 1) << 64), -64);
    for ([_]u7{ 1, 2, 15, 31, 32, 33, 48, 63, 64, 65, 68 }) |sh| {
        const es: i32 = -@as(i32, sh);
        const half: u128 = @as(u128, 1) << (sh - 1);
        const even_tie: i128 = @intCast((@as(u128, 0x800000) << sh) + half);
        const odd_tie: i128 = @intCast((@as(u128, 0x800001) << sh) + half);
        const above_tie: i128 = @intCast((@as(u128, 0x800000) << sh) + half + 1);
        const carry_tie: i128 = @intCast((@as(u128, 0xFFFFFF) << sh) + half);
        for ([_]i128{ even_tie, -even_tie, odd_tie, -odd_tie, above_tie, -above_tie, carry_tie, -carry_tie }) |v| {
            try pushRaw(a, &raws, &raw_vals, v, es);
        }
    }
    const r_bytes = raws.items.len * @sizeOf(Int96Raw);
    const raw_in = try device.buffer(r_bytes, mtl.ResourceOptions.shared);
    defer raw_in.deinit();
    @memcpy(raw_in.contents()[0..r_bytes], std.mem.sliceAsBytes(raws.items));
    const raw_out = try device.buffer(raws.items.len * 4, mtl.ResourceOptions.shared);
    defer raw_out.deinit();
    {
        const pass = rig.begin();
        const e = pass.e;
        e.setPipeline(p_raw);
        e.setBuffer(raw_in, 0, 0);
        e.setBuffer(raw_out, 0, 1);
        e.setValue(@as(u32, @intCast(raws.items.len)), 2);
        e.dispatchGroups(.{ .width = (raws.items.len + 63) / 64 }, .{ .width = 64 });
        try rig.finish(pass);
    }
    const raw_got = std.mem.bytesAsSlice(u32, raw_out.contents()[0 .. raws.items.len * 4]);
    for (raws.items, 0..) |rc, i| {
        const want: u32 = @bitCast(ref.i128ToF32RneExp(raw_vals.items[i], rc.exp_shift));
        try std.testing.expectEqual(want, raw_got[i]);
    }
}
