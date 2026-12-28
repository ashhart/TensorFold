//! tf-cuda-test tfq6-project: a 6-bit matrix under A8, 1 to 8 rows a launch against one-row launches, and by ranks.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");

const N = 6144;
const K = 16384;
const heads = [_]usize{ 22, 21, 21 }; // full GLM's 64 over three ranks, 256 columns each
const rows = 40;
const block = 64 * 48 * 4; // a 128x128 block's bytes at 6 bits

/// Column blocks [lo, lo + n) of every row of `from`, `size` bytes each.
fn cut(a: std.mem.Allocator, from: []const u8, size: usize, lo: usize, n: usize) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    for (0..N / 128) |r| try out.appendSlice(a, from[(r * (K / 128) + lo) * size ..][0 .. n * size]);
    return out.items;
}

fn bf(v: f32) u16 {
    return @truncate(@as(u32, @bitCast(v)) >> 16);
}

const Rig = struct {
    gpu: check.Gpu,
    a: std.mem.Allocator,
    s: cuda.Stream,
    bufs: std.ArrayList(cuda.DeviceBuffer) = .empty,

    fn up(r: *Rig, v: anytype) !u64 {
        try r.bufs.ensureUnusedCapacity(r.a, 1);
        r.bufs.appendAssumeCapacity(try cuda.DeviceBuffer.fromHost(r.gpu.d, std.mem.sliceAsBytes(v)));
        return r.bufs.items[r.bufs.items.len - 1].ptr;
    }
    fn down(r: *Rig, p: u64, n: usize) ![]f32 {
        const out = try r.a.alloc(f32, n);
        try r.s.synchronize();
        try cuda.memory.download(r.gpu.d, p, std.mem.sliceAsBytes(out));
        return out;
    }
};

pub fn run(gpu: check.Gpu) !void {
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var k = try cuda.tfq6.Kernels.load(gpu.d);
    defer k.unload();
    try k.reserve(512 * K, 8 * N);
    var r: Rig = .{ .gpu = gpu, .a = a, .s = s };
    defer for (r.bufs.items) |*b| b.free();
    defer s.synchronize() catch {};
    var prng = std.Random.DefaultPrng.init(0x6f70726f6a);
    const rng = prng.random();
    const blocks = K / 128;
    const words = try a.alloc(u8, N / 128 * blocks * block);
    rng.bytes(words);
    const scales = try a.alloc(f16, N / 128 * blocks);
    for (scales) |*v| v.* = @floatCast(0.01 + 0.002 * rng.floatNorm(f32));
    const su = try a.alloc(f16, K);
    const sv = try a.alloc(f16, N);
    for ([_][]f16{ su, sv }) |vs| for (vs) |*v| {
        v.* = @floatCast((1 + 0.2 * rng.float(f32)) * @as(f32, if (rng.boolean()) 1 else -1));
    };
    const x = try a.alloc(u16, rows * K);
    for (x, 0..) |*v, i| v.* = if (i / K == 5) 0 else bf(rng.floatNorm(f32) * std.math.pow(f32, 2, @floatFromInt(i % 11))); // a row of zeros
    const flags = cuda.tfq3_format.tfq6.flag_a8_hadamard;
    const all: cuda.tfq6.DenseWeight = .{ .words = try r.up(words), .scales = try r.up(scales), .su = try r.up(su), .sv = try r.up(sv), .n = N, .k = K, .orig_n = N, .orig_k = K, .rate_x2 = 12, .flags = flags };
    const px = try r.up(x);
    const out = try r.up(try a.alloc(f32, rows * N));
    try k.denseA8(s, all, px, K, out, N, rows, false, true);
    const whole = try r.down(out, rows * N);
    const summed = try a.alloc(f64, rows * N);
    @memset(summed, 0);

    var lo: usize = 0;
    var red: usize = 0;
    for (heads) |h| {
        const c = h * 256;
        const w8 = try cut(a, words, block, lo / 128, c / 128);
        const s8 = try cut(a, std.mem.sliceAsBytes(scales), 2, lo / 128, c / 128);
        var part = all;
        part.words = try r.up(w8);
        part.scales = try r.up(s8);
        part.su = all.su + lo * 2;
        part.k = @intCast(c);
        part.orig_k = part.k;
        const xs = px + lo * 2; // rows K apart, this rank's columns
        for (0..8) |i| { // one row, its inputs in one slice: a split launch adds in another order
            try k.launchFwhtA8(s, xs + i * K * 2, part.su, k.x_i8.?.ptr, k.x_sc.?.ptr, part.k, part.orig_k, K, 1, false);
            try k.matvecDecodeA8FromQuant(s, part, k.x_i8.?.ptr, k.x_sc.?.ptr, out + i * N * 4, N, 1, 1, true);
        }
        const one = try r.down(out, 8 * N);
        for (1..9) |m| {
            try gpu.d.check(gpu.d.api.cuMemsetD8Async(out, 0xff, 8 * N * 4, s.handle), "cuMemsetD8Async");
            try k.projectA8(s, part, xs, K, out, N, m, false, true);
            const got = try r.down(out, m * N);
            try check.sameBytes("tfq6-project: rows in one launch versus one-row launches", std.mem.sliceAsBytes(got), std.mem.sliceAsBytes(one[0 .. m * N]));
        }
        w8[w8.len / 2] ^= 1; // a control: one bit of one word
        var hurt = part;
        hurt.words = try r.up(w8);
        try k.projectA8(s, hurt, xs, K, out, N, 8, false, true);
        if (!std.mem.eql(u8, std.mem.sliceAsBytes(try r.down(out, 8 * N)), std.mem.sliceAsBytes(one))) red += 1;
        try k.projectA8(s, part, xs, K, out, N, rows, false, true); // a prompt's rows
        const prompt = try r.down(out, rows * N);
        try check.sameBytes("tfq6-project: a prompt's rows versus one-row launches", std.mem.sliceAsBytes(prompt[0 .. 8 * N]), std.mem.sliceAsBytes(one));
        for (summed, prompt) |*v, p| v.* += p;
        lo += c;
    }
    try check.expect(red == heads.len, "tfq6-project: a changed word is seen on {d} of 3 ranks", .{red});
    var err: f64 = 0;
    var size: f64 = 0;
    for (summed, whole) |v, w| {
        err += (v - w) * (v - w);
        size += @as(f64, w) * w;
    }
    const apart = @sqrt(err / size);
    try check.expect(apart < 1e-6, "tfq6-project: the ranks' sum stands {e:.2} from the whole matrix", .{apart});
    check.pass("tfq6-project: 1 to 8 rows in one launch equal one-row launches on each of three ranks' columns, whose sum is {e:.2} from the whole matrix; a changed word is seen", .{apart});
}
