//! TF_DSV41_EXL3_ROUND's reference sum on the host, and load's check of this GPU's kernels against it.
const std = @import("std");
const mtl = @import("metal");
const x3 = @import("exl3_proj").exl3_projection;
const nax = @import("exl3_proj").exl3_nax;
const round = @import("exl3_round_dense.zig");
const Ref = @import("glue.zig").Ref;

/// The check's matrix: four 256-steps of K (the sums kernels' read-ahead runs), the narrowest N the lane takes.
const K = 1024;
const N = 128;
const rows_max = 16;
/// The words' byte of the check's third matrix: every weight near -1.93.
const one_byte = 0xaa;

/// rn(sum x w) of one row and column from the halves' and the weights' integers, as IEEE gives Inf and NaN.
pub fn rounded(x: []const u16, w: []const i16, n: usize, col: usize) u32 {
    var s: i128 = 0;
    var part: i64 = 0;
    var flags: u3 = 0;
    for (x, 0..) |h, kk| {
        const e: u6 = @intCast((h >> 10) & 31);
        const m: i64 = h & 1023;
        const wn: i64 = w[kk * n + col];
        const neg = (h >> 15) != 0;
        if (e == 31) {
            flags |= if (m != 0 or wn == 0) 1 else if (neg != (wn < 0)) 4 else 2;
            continue;
        }
        // a product is under 2^55, so 128 of them fit 64 bits before the wide sum takes them
        const mag: i64 = if (e != 0) (m | 1024) << (e - 1) else m;
        part += (if (neg) -mag else mag) * wn;
        if (kk % 128 == 127) {
            s += part;
            part = 0;
        }
    }
    s += part;
    if (flags & 1 != 0 or flags & 6 == 6) return 0x7fc00000;
    if (flags & 2 != 0) return 0x7f800000;
    if (flags & 4 != 0) return 0xff800000;
    if (s == 0) return 0;
    // i128 to fp32 rounds to nearest even once; 2^-37 then only moves the exponent
    return @bitCast(@as(f32, @floatFromInt(s)) * 0x1p-37);
}

/// The weights * 2^13 of a trellis's words, [k][n], as the kernels decode them.
pub fn integers(width: x3.format.Width, words: []const i16, k: usize, n: usize, wf: []f16, w: []i16) void {
    x3.format.unpack(width, .mcg, words, k / 16, n / 16, wf);
    for (w, wf) |*d, f| d.* = @intFromFloat(@as(f32, f) * 8192);
}

/// Halves over the whole range: plain, past the digits, Inf, NaN, both Infs, subnormals, each side of 127.5, the top.
fn fill(x: []u16, rng: std.Random) void {
    for (x, 0..) |*v, i| {
        const row = i / K;
        const col = i % K;
        const u: f16 = @floatCast(rng.float(f32) * 2 - 1);
        const plain: u16 = @bitCast(u);
        v.* = switch (row % 8) {
            1 => @bitCast(@as(f16, @floatCast(@as(f32, u) * 60000))),
            2 => if (col == 77) 0x7c00 else plain,
            3 => if (col == K - 3) 0x7e01 else plain,
            4 => if (col == 5) 0x7c00 else if (col == K / 2) 0xfc00 else plain,
            5 => if (col % 3 == 0) rng.int(u16) & 0x83ff else plain,
            // 127.4375 is the digits' last half; 127.5 is the wide kernel's first
            6 => if (col % 7 == 0) 0x57f7 else if (col % 7 == 1) 0xd7f7 else plain,
            7 => if (row >= 8) 0x7bff else if (col % 7 == 0) 0x57f8 else if (col % 7 == 1) 0xd7f8 else plain,
            else => plain,
        };
    }
}

/// One launch of `x`'s rows from the scratch's rotated slice: its sums that are not the reference's.
fn launch(l: *const round.Lane, queue: mtl.Queue, m: x3.Matrix, ent: round.Entry, scratch: mtl.Buffer, x: []const u16, w: []const i16, path: round.Path) !u64 {
    const rows: u32 = @intCast(x.len / K);
    @memcpy(scratch.slice(u16, x.len), x);
    const cb = queue.commandBuffer();
    const e = cb.compute(.concurrent);
    const v = l.sumsOf(e, m, ent, rows, .{ .buf = scratch }, path) catch |err| {
        e.end();
        return err;
    };
    e.end();
    cb.commit();
    cb.wait();
    if (cb.status() != .completed) return error.Exl3RoundSelfCheck;
    const got = @as([*]const u32, @ptrCast(@alignCast(scratch.contents() + v.sums)))[0 .. rows * N];
    var wrong: u64 = 0;
    for (0..rows) |row| for (0..N) |col| {
        wrong += @intFromBool(got[row * N + col] != rounded(x[row * K ..][0..K], w, N, col));
    };
    return wrong;
}

/// Raw bf16 rows: plain ones, two large enough for halves past 128, two with an infinity.
fn fillRaw(x: []u16, rng: std.Random) void {
    for (x, 0..) |*v, i| {
        const row = i / K;
        const f = (rng.float(f32) * 2 - 1) * @as(f32, if (row % 8 == 3) 4000 else 1);
        v.* = if (row % 8 == 5 and i % K == 300) 0x7f80 else @truncate(@as(u32, @bitCast(f)) >> 16);
    }
}

/// The one-row kernel's own rotate_in on `raw`'s rows, against the halves the default lane's rotate_in writes.
fn fused(l: *const round.Lane, base: *const x3.Pipelines, queue: mtl.Queue, m: x3.Matrix, scratch: mtl.Buffer, raw: mtl.Buffer, out: mtl.Buffer, w: []const i16) !u64 {
    const v = try round.Slices.of(K, N, 1);
    const stride = v.sums + N * 4;
    const cb = queue.commandBuffer();
    const e = cb.compute(.concurrent);
    encodeFused(l, base, e, m, scratch, raw, out, v, stride) catch |err| {
        e.end();
        return err;
    };
    e.end();
    cb.commit();
    cb.wait();
    if (cb.status() != .completed) return error.Exl3RoundSelfCheck;
    const halves = scratch.slice(u16, rows_max * K);
    var wrong: u64 = 0;
    for (0..rows_max) |row| {
        const got = @as([*]const u32, @ptrCast(@alignCast(out.contents() + row * stride + v.sums)))[0..N];
        for (got, 0..) |g, col| wrong += @intFromBool(g != rounded(halves[row * K ..][0..K], w, N, col));
    }
    return wrong;
}

fn encodeFused(l: *const round.Lane, base: *const x3.Pipelines, e: mtl.ComputeEncoder, m: x3.Matrix, scratch: mtl.Buffer, raw: mtl.Buffer, out: mtl.Buffer, v: round.Slices, stride: usize) !void {
    try nax.encodeRotateIn(base, e, m, .{ .buffer = raw }, .{ .buffer = scratch }, .{ .count = rows_max, .x_stride = K, .y_stride = N, .output = .f32 });
    for (0..rows_max) |row| {
        const s: Ref = .{ .buf = out, .off = row * stride };
        try l.row(e, .{ .m = m, .in = .{ .buf = raw, .off = row * K * 2 }, .out = s }, s, v, false);
    }
}

/// Every pipeline of `pipes` on a small matrix at 6 and 8 bits: the sums that are not the reference's (0: sound).
pub fn run(device: mtl.Device, pipes: *const round.Pipes, base: *const x3.Pipelines) !u64 {
    const a = std.heap.page_allocator;
    // a lane of its own over the same kernels, so load's lane starts with no copy and no allocator
    var own: round.Lane = .{ .pipes = pipes.*, .copies = try @import("exl3_exact_copies.zig").Copies.load(device) };
    defer own.copies.deinit();
    const l = &own;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const queue = try device.queue();
    defer queue.deinit();
    const span = try round.span(K, N, rows_max);
    const scratch = try device.buffer(span, mtl.ResourceOptions.shared);
    defer scratch.deinit();
    const su = try device.buffer(K * 2, mtl.ResourceOptions.shared);
    defer su.deinit();
    const sv = try device.buffer(N * 2, mtl.ResourceOptions.shared);
    defer sv.deinit();
    const raw = try device.buffer(rows_max * K * 2, mtl.ResourceOptions.shared);
    defer raw.deinit();
    const out = try device.buffer(rows_max * (K * 2 + N * 4), mtl.ResourceOptions.shared);
    defer out.deinit();
    @memset(sv.contents()[0 .. N * 2], 0);
    const wf = try a.alloc(f16, K * N);
    defer a.free(wf);
    const w = try a.alloc(i16, K * N);
    defer a.free(w);
    const x = try a.alloc(u16, rows_max * K);
    defer a.free(x);
    var prng = std.Random.DefaultPrng.init(0x726e64);
    const rng = prng.random();
    // scales of 0.5 to 1.5 with either sign; their first bits serve as the packed signs
    for (su.slice(u16, K)) |*h| h.* = @bitCast(@as(f16, @floatCast((rng.float(f32) + 0.5) * @as(f32, if (rng.boolean()) -1 else 1))));
    var wrong: u64 = 0;
    // random words at both widths, then one byte throughout: weights near -1.93, so the top row's sums pass 2^26
    for ([_]struct { u16, bool }{ .{ 12, true }, .{ 16, true }, .{ 12, false } }) |kind| {
        const halves = kind[0];
        var m: x3.Matrix = .{ .trellis = undefined, .suh = .{ .buffer = su }, .svh = .{ .buffer = sv }, .k = K, .n = N, .width = .{ .halves = halves }, .codebook = .mcg };
        const bytes = (K / 16) * (N / 16) * @as(usize, m.width.tileWords()) * 2;
        const tb = try device.buffer(bytes, mtl.ResourceOptions.shared);
        defer tb.deinit();
        if (kind[1]) rng.bytes(tb.contents()[0..bytes]) else @memset(tb.contents()[0..bytes], one_byte);
        m.trellis = .{ .buffer = tb };
        // a copy is known by its trellis's address, which the next width's buffer may take
        defer l.copies.clear();
        if (try l.repack(a, device, &.{m}) != 1) return error.Exl3RoundSelfCheck;
        const ent = l.find(m) orelse return error.Exl3RoundSelfCheck;
        integers(m.width, @as([*]const i16, @ptrCast(@alignCast(tb.contents())))[0 .. bytes / 2], K, N, wf, w);
        fill(x, rng);
        // 4, 8, 12 and 16 rows are the four tile sizes of the tensor kernels; then the wide kernel on its own grid
        for ([_]struct { u32, round.Path }{ .{ 4, .units }, .{ 8, .units }, .{ 12, .units }, .{ 16, .units }, .{ 16, .direct } }) |c| {
            wrong += try launch(l, queue, m, ent, scratch, x[0 .. c[0] * K], w, c[1]);
        }
        // the one-row kernel takes 6 bpw: each row alone, the plain ones in int64 and the rest in its wide arm
        if (halves != 12) continue;
        for (0..rows_max) |row| wrong += try launch(l, queue, m, ent, scratch, x[row * K ..][0..K], w, .row);
        // the kernel's rotate_in from raw rows, with the scales as f16 and as packed signs
        for ([_]x3.ScaleFormat{ .f16, .packed_signs }) |format| {
            fillRaw(raw.slice(u16, rows_max * K), rng);
            m.suh_format = format;
            wrong += try fused(l, base, queue, m, scratch, raw, out, w);
        }
    }
    return wrong;
}

test "dsv41 exl3 round host: the reference sum rounds once to nearest even and follows IEEE for Inf and NaN" {
    const t = std.testing;
    const one: u16 = 0x3c00;
    // 1 * 8192 / 2^13 = 1; a tie between two floats goes to the even one
    try t.expectEqual(@as(u32, @bitCast(@as(f32, 1))), rounded(&.{one}, &.{8192}, 1, 0));
    try t.expectEqual(@as(u32, 0), rounded(&.{ one, 0xbc00 }, &.{ 5, 5 }, 1, 0));
    try t.expectEqual(@as(u32, 0), rounded(&.{ 0x8000, 0x0000 }, &.{ -7, 9 }, 1, 0));
    // 16777217 units of 2^-37 is a tie that goes down to the even float, 16777219 one that goes up
    try t.expectEqual(@as(u32, @bitCast(@as(f32, 16777216.0 * 0x1p-37))), rounded(&.{ 0x0001, 0x0400 }, &.{ 1, 16384 }, 1, 0));
    try t.expectEqual(@as(u32, @bitCast(@as(f32, 16777220.0 * 0x1p-37))), rounded(&.{ 0x0003, 0x0400 }, &.{ 1, 16384 }, 1, 0));
    try t.expectEqual(@as(u32, 0x7f800000), rounded(&.{ 0x7c00, one }, &.{ 3, -9 }, 1, 0));
    try t.expectEqual(@as(u32, 0xff800000), rounded(&.{ 0x7c00, 0x7c00 }, &.{ -3, -9 }, 1, 0));
    try t.expectEqual(@as(u32, 0x7fc00000), rounded(&.{ 0x7c00, 0xfc00 }, &.{ 3, 9 }, 1, 0));
    try t.expectEqual(@as(u32, 0x7fc00000), rounded(&.{ 0x7c00, one }, &.{ 0, 9 }, 1, 0));
    try t.expectEqual(@as(u32, 0x7fc00000), rounded(&.{ 0x7e00, one }, &.{ 3, 9 }, 1, 0));
}

test "dsv41 exl3 round host: the load check's one-byte matrix puts the largest half's sums past 2^26, the wide sticky arm" {
    const a = std.testing.allocator;
    const words = try a.alloc(i16, (K / 16) * (N / 16) * @as(usize, (x3.format.Width{ .halves = 12 }).tileWords()));
    defer a.free(words);
    @memset(std.mem.sliceAsBytes(words), one_byte);
    const wf = try a.alloc(f16, K * N);
    defer a.free(wf);
    const w = try a.alloc(i16, K * N);
    defer a.free(w);
    integers(.{ .halves = 12 }, words, K, N, wf, w);
    const x = try a.alloc(u16, K);
    defer a.free(x);
    @memset(x, 0x7bff);
    var past: usize = 0;
    for (0..N) |col| {
        const y: f32 = @bitCast(rounded(x, w, N, col));
        past += @intFromBool(@abs(y) >= 0x1p26 and std.math.isFinite(y));
    }
    try std.testing.expect(past > 0);
}
