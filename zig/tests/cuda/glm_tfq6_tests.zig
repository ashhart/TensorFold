//! GLM's TFQ v6 experts: `glm-synth`'s shard, and `glm-tfq6-width`: the ranks' width cuts summed against the whole.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const Gpu = check.Gpu;
const fmt = cuda.tfq3_format.tfq6;

const page = 16384;

/// A layer's shard: `experts` of gate and up [inter, dims] and down [dims, inter], random words at 2.5 to 4 bits.
pub fn write(gpa: std.mem.Allocator, io: std.Io, path: []const u8, experts: usize, dims: usize, inter: usize, rng: std.Random) !void {
    const n = experts * 3;
    const blocks = dims / 128 * (inter / 128);
    const meta_end = std.mem.alignForward(usize, 64 + n * @sizeOf(fmt.Tfp6TensorMeta), page);
    const susv_at = meta_end + std.mem.alignForward(usize, n * blocks * 2, page);
    const words_at = susv_at + std.mem.alignForward(usize, experts * (2 * dims + inter) * 2, page);
    var words: usize = 0;
    for (0..n) |t| words += blocks * 256 * rate(t);
    const out = try gpa.alloc(u8, std.mem.alignForward(usize, words_at + words * 4, page));
    defer gpa.free(out);
    @memset(out, 0);
    @memcpy(out[0..@sizeOf(fmt.Tfp6Header)], std.mem.asBytes(&fmt.Tfp6Header{
        .magic = fmt.magic_tfp6,
        .version = fmt.format_version,
        .num_tensors = @intCast(n),
        .flags = 0,
        .off_meta = 64,
        .off_scales = meta_end,
        .off_su_sv = susv_at,
        .off_weights = words_at,
        .total_scale_halfs = n * blocks,
        .total_weight_words = words,
    }));
    var su: usize = 0;
    var at: usize = 0;
    for (0..n) |t| {
        const down = t % 3 == 2;
        const r = if (down) dims else inter;
        const c = if (down) inter else dims;
        const count = blocks * 256 * rate(t);
        const w = out[words_at + at * 4 ..][0 .. count * 4];
        rng.bytes(w);
        var m = std.mem.zeroes(fmt.Tfp6TensorMeta);
        _ = try std.fmt.bufPrint(&m.name, "e{d:0>3}.{s}", .{ t / 3, ([_][]const u8{ "gate", "up", "down" })[t % 3] });
        m.r = @intCast(r);
        m.c = @intCast(c);
        m.orig_r = m.r;
        m.orig_c = m.c;
        m.rate_x2 = @intCast(rate(t));
        m.flags = 1; // S_u, no S_v
        m.sc_off = @intCast(t * blocks);
        m.su_off = @intCast(su);
        m.sv_off = fmt.no_vec;
        m.snr_db = 20;
        m.word_off = at;
        m.word_count = count;
        m.weight_xxh64 = std.hash.XxHash64.hash(0, w);
        @memcpy(out[64 + t * @sizeOf(fmt.Tfp6TensorMeta) ..][0..@sizeOf(fmt.Tfp6TensorMeta)], std.mem.asBytes(&m));
        for (0..blocks) |b| half(out[meta_end + (t * blocks + b) * 2 ..][0..2], 0.001 + 0.002 * rng.float(f32));
        for (0..c) |k| half(out[susv_at + (su + k) * 2 ..][0..2], 0.5 + rng.float(f32));
        su += c;
        at += count;
    }
    _ = try fmt.validateTfp6Shard(out);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = out });
}

fn rate(t: usize) usize {
    return 5 + t % 4;
}

fn half(to: []u8, v: f32) void {
    std.mem.writeInt(u16, to[0..2], @bitCast(@as(f16, @floatCast(v))), .little);
}

const slots = 9; // eight picks and the shared expert's

/// The routed experts' slot rows for `rows` rows, fp32 [rows][slots][dims], the shared slot left zero.
fn run(gpu: Gpu, a: std.mem.Allocator, k: *cuda.tfq6.Kernels, l: cuda.tfq6.MoeLayer, x: u64, picks: u64, rows: usize, limit: f32) ![]f32 {
    try k.reserveMoe(cuda.tfq6.moe_rt.default_batch_slots * l.inter);
    var stream = try cuda.Stream.init(gpu.d, false);
    defer stream.deinit();
    const out = try a.alloc(f32, rows * slots * l.dims);
    @memset(out, 0);
    var ey = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(out));
    defer ey.free();
    try k.moe(stream, l, x, l.dims, picks, slots, ey.ptr, slots, rows, slots - 1, limit, .swiglu_clamp, false, true);
    try stream.synchronize();
    try ey.download(0, std.mem.sliceAsBytes(out));
    return out;
}

/// The root of the summed squared difference over `want`'s own.
fn apart(got: []const f64, want: []const f32) f64 {
    var d: f64 = 0;
    var s: f64 = 0;
    for (got, want) |g, w| {
        d += (g - w) * (g - w);
        s += @as(f64, w) * w;
    }
    return @sqrt(d / s);
}

pub fn widthCheck(gpu: Gpu, checkpoint: []const u8) !void {
    const glm = @import("glm_cuda");
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const text = try std.Io.Dir.cwd().readFileAlloc(gpu.io, try std.fs.path.join(a, &.{ checkpoint, "config.json" }), a, .limited(1 << 24));
    var c = try glm.config.parse(a, text);
    try check.expect(glm.tfq6.has(a, gpu.io, checkpoint, &c), "no TFQ v6 shard in {s}", .{checkpoint});
    c.enableTfqAlign();
    const i = c.dense_layers;
    const path = (try cuda.tfq6.findMoeShard(a, gpu.io, checkpoint, i)).?;
    var k = try cuda.tfq6.Kernels.load(gpu.d);
    defer k.unload();
    const n: u32 = @intCast(c.experts);
    var whole = try cuda.tfq6.uploadMoePathSlice(gpu.gpa, gpu.io, gpu.d, path, n, c.hidden, c.moe_inter, 0, n);
    defer whole.free();
    const bytes = try std.Io.Dir.cwd().readFileAlloc(gpu.io, path, a, .unlimited);
    var prng = std.Random.DefaultPrng.init(11);
    var failed = false;
    for ([_]usize{ 1, 8, 600 }) |rows| { // a lone row, a verify window, and more than one launch's slots
        const x = try a.alloc(u16, rows * c.hidden);
        for (x) |*v| v.* = @truncate(@as(u32, @bitCast(prng.random().floatNorm(f32))) >> 16);
        const picks = try a.alloc(i32, rows * slots);
        for (0..rows) |r| for (0..slots) |s| {
            picks[r * slots + s] = if (s == slots - 1) @intCast(n) else @intCast((r * 5 + s * 3) % n);
        };
        var dx = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(x));
        defer dx.free();
        var dp = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(picks));
        defer dp.free();
        const want = try run(gpu, a, &k, whole.layer, dx.ptr, dp.ptr, rows, c.swiglu_limit);
        for ([_]usize{ 1, 2, 3 }) |world| {
            const sum = try a.alloc(f64, want.len);
            @memset(sum, 0);
            var short: []f64 = sum; // the sum without its last rank: the check's own control
            var same = true;
            for (0..world) |rank| {
                const cut = (try glm.shard.Share.of(&c, rank, world)).moe;
                var own = try cuda.tfq6.moe_width.upload(gpu.gpa, gpu.d, path, bytes, n, c.hidden, c.moe_inter, @intCast(cut.lo), @intCast(cut.len()));
                defer own.free();
                const part = try run(gpu, a, &k, own.layer, dx.ptr, dp.ptr, rows, c.swiglu_limit);
                if (rank + 1 == world) short = try a.dupe(f64, sum);
                same = same and std.mem.eql(u8, std.mem.sliceAsBytes(part), std.mem.sliceAsBytes(want));
                for (sum, part) |*s, v| s.* += v;
            }
            const off = apart(sum, want);
            const control = apart(short, want);
            std.debug.print("tfq6 width: {d} rows at TP={d}: apart {e:.2} of the whole, without the last rank {e:.2}\n", .{ rows, world, off, control });
            // fp32 sums in another order: a few hundred steps of 2^-24 at most, and a missing rank stands out
            if (!std.math.isFinite(off) or off > 1e-4 or control < 0.1 or (world == 1 and !same)) {
                std.debug.print("FAIL tfq6 width: {d} rows at TP={d}\n", .{ rows, world });
                failed = true;
            }
        }
    }
    if (failed) return error.TestFailed;
    check.pass("GLM TFQ v6 experts: TP=1 is the whole upload's bytes, TP=2 and 3 sum to it, at 1, 8 and 600 rows", .{});
}
