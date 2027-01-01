//! GLM's TFQ v6 experts: `glm-synth`'s shard, and `glm-tfq6-width`: the ranks' cuts against the whole, and their loads.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const Gpu = check.Gpu;
const fmt = cuda.tfq3_format.tfq6;

const page = 16384;

/// A layer's A8 shard: `experts` of gate and up [inter, dims] and down [dims, inter], random words at 2.5 to 4 bits.
pub fn write(gpa: std.mem.Allocator, io: std.Io, path: []const u8, experts: usize, dims: usize, inter: usize, rng: std.Random) !void {
    const n = experts * 3;
    const blocks = dims / 128 * (inter / 128);
    const meta_end = std.mem.alignForward(usize, 64 + n * @sizeOf(fmt.Tfp6TensorMeta), page);
    const susv_at = meta_end + std.mem.alignForward(usize, n * blocks * 2, page);
    const words_at = susv_at + std.mem.alignForward(usize, n * (dims + inter) * 2, page);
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
    var half_at: usize = 0;
    var gate_su: usize = 0;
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
        const signed = t / 3 % 2 == 1; // odd experts have an S_v
        const shared = t % 3 == 1 and t / 3 % 4 > 1; // half the experts share gate's S_u with up
        m.flags = fmt.flag_has_su | fmt.flag_a8_hadamard | (if (signed) fmt.flag_has_sv else 0);
        m.sc_off = @intCast(t * blocks);
        m.su_off = @intCast(if (shared) gate_su else half_at);
        if (t % 3 == 0) gate_su = half_at;
        const su = half_at;
        if (!shared) half_at += c;
        m.sv_off = if (signed) @intCast(half_at) else fmt.no_vec;
        if (signed) half_at += r;
        m.snr_db = 20;
        m.word_off = at;
        m.word_count = count;
        m.weight_xxh64 = std.hash.XxHash64.hash(0, w);
        @memcpy(out[64 + t * @sizeOf(fmt.Tfp6TensorMeta) ..][0..@sizeOf(fmt.Tfp6TensorMeta)], std.mem.asBytes(&m));
        for (0..blocks) |b| half(out[meta_end + (t * blocks + b) * 2 ..][0..2], 0.001 + 0.002 * rng.float(f32));
        for (su..half_at) |k| half(out[susv_at + k * 2 ..][0..2], 0.5 + rng.float(f32));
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

/// `rows` rows of bf16 noise, and each one's eight picks of `n` experts with the shared one's slot last.
fn inputs(gpu: Gpu, a: std.mem.Allocator, rng: std.Random, rows: usize, dims: usize, n: u32) ![2]cuda.DeviceBuffer {
    const x = try a.alloc(u16, rows * dims);
    for (x) |*v| v.* = @truncate(@as(u32, @bitCast(rng.floatNorm(f32))) >> 16);
    const picks = try a.alloc(i32, rows * slots);
    for (0..rows) |r| for (0..slots) |s| {
        picks[r * slots + s] = if (s == slots - 1) @intCast(n) else @intCast((r * 5 + s * 3) % n);
    };
    var dx = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(x));
    errdefer dx.free();
    return .{ dx, try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(picks)) };
}

/// A prompt chunk in the one launch a load's room gives, against launches of 512 rows.
fn chunkCheck(gpu: Gpu, c: anytype, path: []const u8, bytes: []const u8, rng: std.Random) !void {
    const glm = @import("glm_cuda");
    const few = cuda.tfq6.moe_rt.default_batch_slots;
    const n: u32 = @intCast(c.experts);
    const most = glm.forward.prefill_rows;
    var once = try glm.tfq6.kernels(gpu.d, .{ .width = c.moe_inter, .dims = c.hidden, .topk = c.topk });
    defer once.unload();
    var cut = try cuda.tfq6.Kernels.load(gpu.d);
    defer cut.unload();
    try cut.reserveMoe(cuda.tfq6.moe_plan.aheadBytes(few, c.moe_inter, c.hidden) / 4);
    try check.expect(once.moe_batch_slots == most * (slots - 1) and cut.moe_batch_slots == 512 * (slots - 1), "room for {d} slots, and {d} to cut a chunk", .{ once.moe_batch_slots, cut.moe_batch_slots });
    try check.expect(once.moe_act_floats * 4 >= cuda.tfq6.moe_plan.aheadBytes(most * c.topk, c.moe_inter, c.hidden), "room for {d} floats of scratch", .{once.moe_act_floats}); // run() only adds to it
    for ([_]usize{ 1, 3 }) |world| {
        const share = (try glm.shard.Share.of(c, 0, world)).moe;
        var own = try cuda.tfq6.moe_width.upload(gpu.gpa, gpu.d, path, bytes, n, c.hidden, c.moe_inter, @intCast(share.lo), @intCast(share.len()));
        defer own.free();
        for ([_]usize{ 513, 520, 528, 600, most }) |rows| { // the cut chunk's last launch: 1, 8, 16, 88 and 512 rows
            var arena = std.heap.ArenaAllocator.init(gpu.gpa);
            defer arena.deinit();
            const a = arena.allocator();
            var in = try inputs(gpu, a, rng, rows, c.hidden, n);
            defer for (&in) |*b| b.free();
            var wants: [2][]const u8 = undefined;
            for (&wants, [_]bool{ false, true }) |*want, a8| {
                var l = own.layer;
                l.prefers_a8 = a8;
                want.* = std.mem.sliceAsBytes(try run(gpu, a, &cut, l, in[0].ptr, in[1].ptr, rows, c.swiglu_limit));
                const got = try run(gpu, a, &once, l, in[0].ptr, in[1].ptr, rows, c.swiglu_limit);
                try check.expect(std.mem.eql(u8, std.mem.sliceAsBytes(got), want.*), "{d} rows at width {d}, A8 {}: one launch's bytes are not those of launches of 512", .{ rows, l.inter, a8 });
            }
            try check.expect(!std.mem.eql(u8, wants[0], wants[1]), "{d} rows: A8 inputs gave the bf16 inputs' bytes", .{rows});
        }
    }
    check.pass("GLM TFQ v6 experts: one launch gives two or four launches' bytes at 513, 520, 528, 600 and {d} rows, whole and at a third of the width, bf16 inputs and A8", .{most});
}

pub fn widthCheck(gpu: Gpu, checkpoint: []const u8, layers: u32) !void {
    const glm = @import("glm_cuda");
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const text = try std.Io.Dir.cwd().readFileAlloc(gpu.io, try std.fs.path.join(a, &.{ checkpoint, "config.json" }), a, .limited(1 << 24));
    var c = try glm.config_dsa.of(a, text);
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
        var in = try inputs(gpu, a, prng.random(), rows, c.hidden, n);
        defer for (&in) |*b| b.free();
        const want = try run(gpu, a, &k, whole.layer, in[0].ptr, in[1].ptr, rows, c.swiglu_limit);
        for ([_]usize{ 1, 2, 3 }) |world| {
            const sum = try a.alloc(f64, want.len);
            @memset(sum, 0);
            var short: []f64 = sum; // the sum without its last rank: the check's own control
            var same = true;
            for (0..world) |rank| {
                const cut = (try glm.shard.Share.of(&c, rank, world)).moe;
                var own = try cuda.tfq6.moe_width.upload(gpu.gpa, gpu.d, path, bytes, n, c.hidden, c.moe_inter, @intCast(cut.lo), @intCast(cut.len()));
                defer own.free();
                const part = try run(gpu, a, &k, own.layer, in[0].ptr, in[1].ptr, rows, c.swiglu_limit);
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
    try chunkCheck(gpu, &c, path, bytes, prng.random());
    try loadCheck(gpu, &c, checkpoint, layers);
}

fn since(gpu: Gpu, t0: i96) f64 {
    return @as(f64, @floatFromInt(std.Io.Clock.awake.now(gpu.io).toNanoseconds() - t0)) / 1e9;
}

/// A layer's four buffers read back.
fn held(a: std.mem.Allocator, own: *const cuda.tfq6.OwnedMoeLayer) ![4][]u8 {
    var out: [4][]u8 = undefined;
    for (&out, [_]?cuda.DeviceBuffer{ own.words, own.scales, own.metas, own.su_sv }) |*o, buffer| {
        o.* = try a.alloc(u8, if (buffer) |b| b.len else 0);
        if (buffer) |b| try b.download(0, o.*);
    }
    return out;
}

/// The first shards, `most` at most, each cut to a rank of three by 1, 8 and 16 threads: a map's bytes, and times.
fn loadCheck(gpu: Gpu, c: anytype, checkpoint: []const u8, most: u32) !void {
    const glm = @import("glm_cuda");
    const layers = @min(most, c.layers - c.dense_layers);
    try check.expect(layers > 0, "no layer to load", .{});
    for (c.dense_layers..c.dense_layers + layers) |i| {
        var arena = std.heap.ArenaAllocator.init(gpu.gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const path = try cuda.tfq6.findMoeShard(a, gpu.io, checkpoint, i) orelse return error.MissingTfq6Shard;
        const cut = try (try glm.shard.Share.of(c, i % 3, 3)).moeAt(c, i);
        const other = try (try glm.shard.Share.of(c, (i + 1) % 3, 3)).moeAt(c, i);
        const f = try std.Io.Dir.cwd().openFile(gpu.io, path, .{});
        defer f.close(gpu.io);
        const len: usize = @intCast((try f.stat(gpu.io)).size);
        _ = std.os.linux.fadvise(f.handle, 0, 0, std.os.linux.POSIX_FADV.DONTNEED); // the map reads from the disk too
        var t0 = std.Io.Clock.awake.now(gpu.io).toNanoseconds();
        var map = try std.Io.File.MemoryMap.create(gpu.io, f, .{ .len = len, .protection = .{ .read = true, .write = false }, .populate = false });
        defer map.destroy(gpu.io);
        var whole = try cuda.tfq6.moe_width.upload(gpu.gpa, gpu.d, path, map.memory, @intCast(c.experts), c.hidden, c.moe_inter, @intCast(cut.lo), @intCast(cut.len()));
        const mapped = since(gpu, t0);
        const want = held(a, &whole) catch |e| {
            whole.free();
            return e;
        };
        whole.free();
        var s: [3]f64 = undefined;
        for ([_]usize{ 1, 8, 16 }, &s) |threads, *took| {
            t0 = std.Io.Clock.awake.now(gpu.io).toNanoseconds();
            var own = try glm.tfq6.upload(gpu.gpa, gpu.io, gpu.d, path, c, cut, threads);
            took.* = since(gpu, t0);
            defer own.free();
            for (want, try held(a, &own), 0..) |w, got, part| try check.expect(std.mem.eql(u8, w, got), "layer {d}, {d} threads: buffer {d} is not the map's bytes", .{ i, threads, part });
        }
        var wrong = try glm.tfq6.upload(gpu.gpa, gpu.io, gpu.d, path, c, other, 16);
        defer wrong.free();
        try check.expect(!std.mem.eql(u8, want[0], (try held(a, &wrong))[0]), "layer {d}: another rank's words are the same", .{i});
        var sum = std.hash.XxHash64.init(0); // two builds' bytes compared by it
        for (want) |w| sum.update(w);
        std.debug.print("tfq6 load: layer {d}, {d:.2} GiB, {d} wide from {d}, bytes {x:0>16}: map {d:.2} s, file by 1, 8, 16 threads {d:.2} {d:.2} {d:.2} s\n", .{ i, @as(f64, @floatFromInt(len)) / (1 << 30), cut.len(), cut.lo, sum.final(), mapped, s[0], s[1], s[2] });
    }
    check.pass("GLM TFQ v6 load: {d} layers' bytes from the file by 1, 8 and 16 threads are the map's", .{layers});
}
