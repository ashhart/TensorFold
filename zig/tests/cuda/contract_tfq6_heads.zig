//! A 6-bit TFQ v6 matrix a head on FP16 inputs: each row as in its own launch, near float64, its neighbours untouched.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const f16_ = cuda.tfq6_f16;
const tfq6 = cuda.tfq6_format;

const heads = 3;
const most = 130;
/// kv_b's two halves as GLM-5.4 cuts them: a head's 192 key dims, padded, into the latent; the latent into 256 values.
const Form = struct { name: []const u8, n: u32, k: u32, orig_k: u32, x_head: usize, out_head: usize, su_head: u32, sv_head: u32 };
const forms = [_]Form{
    .{ .name = "keys", .n = 512, .k = 256, .orig_k = 192, .x_head = 256, .out_head = 576, .su_head = 256, .sv_head = 0 },
    .{ .name = "values", .n = 256, .k = 512, .orig_k = 512, .x_head = 512, .out_head = 256, .su_head = 0, .sv_head = 256 },
};
const stale: u16 = 0x7fc1; // a NaN wherever the kernel must not read or write

fn bf16(v: f32) u16 {
    return @truncate(@as(u32, @bitCast(v)) >> 16);
}

fn wide(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}

const Rig = struct {
    a: std.mem.Allocator,
    d: *const cuda.Driver,
    k: *cuda.tfq6.Kernels,
    s: cuda.Stream,
    f: Form,
    words: []u32,
    scales: []u16,
    su: []u16,
    sv: []u16,
    x: []u16,
    w: f16_.Heads,
    at: u64,
    out: cuda.DeviceBuffer,

    fn rowX(r: *const Rig) usize {
        return heads * r.f.x_head;
    }

    fn rowOut(r: *const Rig) usize {
        return heads * r.f.out_head;
    }

    /// Rows `first` on, `n` of them in one launch or one at a time, over fresh stale outputs.
    fn run(r: *Rig, n: usize, one: bool, w: f16_.Heads) ![]u16 {
        const got = try r.a.alloc(u16, n * r.rowOut());
        @memset(got, stale);
        try r.out.upload(0, std.mem.sliceAsBytes(got));
        const step = if (one) 1 else n;
        var i: usize = 0;
        while (i < n) : (i += step) try f16_.heads(r.k, r.s, w, .{ .at = r.at + i * r.rowX() * 2, .row = r.rowX(), .head = r.f.x_head }, .{ .at = r.out.ptr + i * r.rowOut() * 2, .row = r.rowOut(), .head = r.f.out_head }, step, heads);
        try r.s.synchronize();
        try r.out.download(0, std.mem.sliceAsBytes(got));
        return got;
    }

    /// `got`'s distance from row `row`'s outputs in float64, from inputs rounded to FP16 as the kernel rounds them.
    fn apart(r: *Rig, got: []const u16, row: usize) !f64 {
        const f = r.f;
        const each = f.n / 128 * (f.k / 128);
        const v = try r.a.alloc(f32, f.k);
        defer r.a.free(v);
        const y = try r.a.alloc(f64, f.n);
        defer r.a.free(y);
        var err: f64 = 0;
        var size: f64 = 0;
        for (0..heads) |h| {
            for (0..f.k / 128) |b| {
                var t: [128]f64 = undefined;
                for (&t, 0..) |*o, j| {
                    const c = b * 128 + j;
                    const e: f64 = if (c < f.orig_k) wide(r.x[row * r.rowX() + h * f.x_head + c]) else 0;
                    o.* = e * @as(f64, @floatCast(@as(f16, @bitCast(r.su[h * f.su_head + c]))));
                }
                tfq6.fwht128(&t);
                for (&t) |*o| o.* = @as(f16, @floatCast(o.*));
                tfq6.fwht128(&t); // its own inverse: matvecRef turns it back to these halves
                for (v[b * 128 ..][0..128], t) |*o, e| o.* = @floatCast(e);
            }
            try tfq6.matvecRef(r.words[h * each * 3072 ..][0 .. each * 3072], r.scales[h * each ..][0..each], f.n, f.k, 12, null, r.sv[h * f.sv_head ..][0..f.n], v, false, y);
            for (y, got[row * r.rowOut() + h * f.out_head ..][0..f.n]) |want, g| {
                const e = @as(f64, wide(g)) - want;
                err += e * e;
                size += want * want;
            }
        }
        return @sqrt(err / size);
    }
};

fn form(gpu: check.Gpu, k: *cuda.tfq6.Kernels, s: cuda.Stream, f: Form, t: *[2]usize) !void {
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x6ead + f.n);
    const rng = prng.random();
    const each = f.n / 128 * (f.k / 128);
    const words = try a.alloc(u32, (heads + 1) * each * 3072); // one head more, for the control
    for (words) |*v| v.* = rng.int(u32);
    const scales = try a.alloc(u16, heads * each);
    for (scales) |*v| v.* = @bitCast(@as(f16, @floatCast(0.002 + rng.float(f32) * 0.004)));
    const su = try a.alloc(u16, f.k * @as(usize, if (f.su_head == 0) 1 else heads));
    const sv = try a.alloc(u16, f.n * @as(usize, if (f.sv_head == 0) 1 else heads));
    for ([_][]u16{ su, sv }) |vec| for (vec) |*v| {
        v.* = @bitCast(@as(f16, @floatCast((0.75 + rng.float(f32) * 0.5) * @as(f32, if (rng.boolean()) 1 else -1))));
    };
    const x = try a.alloc(u16, most * heads * f.x_head);
    for (x, 0..) |*v, i| v.* = if (i % f.x_head < f.orig_k) bf16(rng.float(f32) * 2 - 1) else stale;
    x[2 * heads * f.x_head + 5] = 0x7f80; // row 2, head 0: an infinity
    @memset(x[4 * heads * f.x_head + f.x_head ..][0..128], 0x46ea); // row 4, head 1: finite, and past FP16 once turned
    var bufs: [5]cuda.DeviceBuffer = undefined;
    for (&bufs, [_][]const u8{ std.mem.sliceAsBytes(words), std.mem.sliceAsBytes(scales), std.mem.sliceAsBytes(su), std.mem.sliceAsBytes(sv), std.mem.sliceAsBytes(x) }) |*b, bytes| {
        b.* = try cuda.DeviceBuffer.alloc(gpu.d, bytes.len);
        try b.upload(0, bytes);
    }
    defer for (&bufs) |*b| b.free();
    var out = try cuda.DeviceBuffer.alloc(gpu.d, most * heads * f.out_head * 2);
    defer out.free();
    const w: f16_.Heads = .{ .words = bufs[0].ptr, .scales = bufs[1].ptr, .su = bufs[2].ptr, .sv = bufs[3].ptr, .n = f.n, .k = f.k, .orig_k = f.orig_k, .su_head = f.su_head, .sv_head = f.sv_head };
    var r: Rig = .{ .a = a, .d = gpu.d, .k = k, .s = s, .f = f, .words = words, .scales = scales, .su = su, .sv = sv, .x = x, .w = w, .at = bufs[4].ptr, .out = out };
    const alone = try r.run(most, true, w);
    for (0..most) |row| for (0..heads) |h| {
        const own = alone[row * r.rowOut() + h * f.out_head ..][0..f.out_head];
        const odd = row == 2 and h == 0 or row == 4 and h == 1;
        for (own[0..f.n]) |v| try check.expect(odd or std.math.isFinite(wide(v)), "tfq6-heads: {s}: row {d} head {d} is not finite", .{ f.name, row, h });
        for (own[f.n..]) |v| try check.expect(v == stale, "tfq6-heads: {s}: row {d} head {d} wrote past its columns", .{ f.name, row, h });
        if (odd) for (own[0..f.n]) |v| try check.expect(!std.math.isFinite(wide(v)), "tfq6-heads: {s}: row {d} head {d} lost its infinity", .{ f.name, row, h });
    };
    for ([_]usize{ 1, 3, 8, 9, 16, 17, 64, 65, most }) |rows| {
        for (0..5) |_| {
            const got = try r.run(rows, false, w);
            try check.expect(std.mem.eql(u16, got, alone[0..got.len]), "tfq6-heads: {s}: {d} rows differ from their one-row launches", .{ f.name, rows });
        }
        t[0] += 1;
        check.pass("tfq6-heads: {s}: {d} rows, five runs, equal their one-row launches", .{ f.name, rows });
    }
    const near = try r.apart(alone, 0);
    var other = w; // the control: every head by the next head's blocks
    other.words += each * 3072 * 4;
    const two = try r.run(1, false, other);
    const far = try r.apart(two, 0);
    try check.expect(near < 3e-3 and far > 0.1, "tfq6-heads: {s}: {e:.2} from float64, the next head's blocks {e:.2}", .{ f.name, near, far });
    t[1] += 1;
    check.pass("tfq6-heads: {s}: {e:.2} from float64 in bf16, and the next head's blocks {e:.2}, red as planted", .{ f.name, near, far });
}

/// `tf-cuda-test tfq6-heads`.
pub fn run(gpu: check.Gpu) !void {
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var k = try cuda.tfq6.Kernels.load(gpu.d);
    defer k.unload();
    var t: [2]usize = .{ 0, 0 };
    for (forms) |f| try form(gpu, &k, s, f, &t);
    std.debug.print("SUMMARY tfq6 heads: {d} shapes equal their one-row launches, 0 differ; {d} controls: {d} red as planted, 0 missed\n", .{ t[0], t[1], t[1] });
}
