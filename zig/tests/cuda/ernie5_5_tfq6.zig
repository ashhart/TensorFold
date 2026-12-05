//! `ernie5_5-tfq6`: TFQ v6 routed experts at ERNIE 5.5's widths through `launchMoe`, the paths ERNIE's runs lean on.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");

const tfq6 = cuda.tfq6_format;
const moe = cuda.tfq6.moe_rt;

const dims = 2048; // the latent
const inter = 2048;
const experts = 512;
const topk = 8;
const rows = 256;
const rate_x2 = 8; // 4 bits a weight, as the uniform 4.0 builds
const beta = 4.0;
const lin = 25.0;

/// A shard of `experts` gated experts in random codes, its own su and sv per matrix, flagged A8 or not.
fn shard(a: std.mem.Allocator, a8: bool, seed: u64) ![]u8 {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const total = experts * 3;
    const metas = try a.alloc(tfq6.Tfp6TensorMeta, total);
    // every matrix is dims x inter: the same words, scales and su + sv for each
    const wc: usize = @intCast(try tfq6.tensorU32Words(dims, inter, rate_x2));
    const sc_n: usize = @intCast(tfq6.matScales(dims, inter));
    const words = try a.alloc(u32, total * wc);
    const scales = try a.alloc(u16, total * sc_n);
    const susv = try a.alloc(u16, total * (dims + inter));
    const flags = tfq6.flag_has_su | tfq6.flag_has_sv | (if (a8) tfq6.flag_a8_hadamard else 0);
    for (0..experts) |e| for ([3][]const u8{ "gate", "up", "down" }, 0..) |suffix, j| {
        const r: u32 = if (j == 2) dims else inter;
        const c: u32 = if (j == 2) inter else dims;
        const i = e * 3 + j;
        const w_off: u64 = i * wc;
        for (words[i * wc ..][0..wc]) |*v| v.* = rng.int(u32);
        const sc_off: u32 = @intCast(i * sc_n);
        for (scales[sc_off..][0..sc_n]) |*v| v.* = @bitCast(@as(f16, @floatCast(0.002 + rng.float(f32) * 0.004)));
        const su_off: u32 = @intCast(i * (dims + inter));
        const sv_off: u32 = su_off + c;
        for (susv[su_off..][0 .. dims + inter]) |*v| v.* = @bitCast(@as(f16, @floatCast(0.75 + rng.float(f32) * 0.5)));
        var m = std.mem.zeroes(tfq6.Tfp6TensorMeta);
        _ = std.fmt.bufPrint(&m.name, "e{d:0>3}.{s}", .{ e, suffix }) catch unreachable;
        m.r = r;
        m.c = c;
        m.orig_r = r;
        m.orig_c = c;
        m.rate_x2 = rate_x2;
        m.flags = flags;
        m.sc_off = sc_off;
        m.su_off = su_off;
        m.sv_off = sv_off;
        m.word_off = w_off;
        m.word_count = wc;
        m.weight_xxh64 = std.hash.XxHash64.hash(0, std.mem.sliceAsBytes(words[i * wc ..][0..wc]));
        metas[i] = m;
    };
    const off_meta: u64 = 64;
    const off_scales = tfq6.alignUp16k(off_meta + @as(u64, total) * 128);
    const off_su_sv = tfq6.alignUp16k(off_scales + @as(u64, scales.len) * 2);
    const off_weights = tfq6.alignUp16k(off_su_sv + @as(u64, susv.len) * 2);
    const buf = try a.alloc(u8, @intCast(tfq6.alignUp16k(off_weights + @as(u64, words.len) * 4)));
    @memset(buf, 0);
    const hdr: tfq6.Tfp6Header = .{
        .magic = tfq6.magic_tfp6,
        .version = tfq6.format_version,
        .num_tensors = total,
        .flags = if (a8) tfq6.flag_a8_hadamard else 0,
        .off_meta = off_meta,
        .off_scales = off_scales,
        .off_su_sv = off_su_sv,
        .off_weights = off_weights,
        .total_scale_halfs = scales.len,
        .total_weight_words = words.len,
    };
    @memcpy(buf[0..64], std.mem.asBytes(&hdr));
    @memcpy(buf[@intCast(off_meta)..][0 .. total * 128], std.mem.sliceAsBytes(metas));
    @memcpy(buf[@intCast(off_scales)..][0 .. scales.len * 2], std.mem.sliceAsBytes(scales));
    @memcpy(buf[@intCast(off_su_sv)..][0 .. susv.len * 2], std.mem.sliceAsBytes(susv));
    @memcpy(buf[@intCast(off_weights)..][0 .. words.len * 4], std.mem.sliceAsBytes(words));
    return buf;
}

/// Every expert of a shard on the device, as uploadMoePathSlice puts a file's.
fn upload(gpa: std.mem.Allocator, d: *const cuda.Driver, bytes: []const u8) !cuda.tfq6.OwnedMoeLayer {
    const parsed = try tfq6.validateTfp6Shard(bytes);
    var comp = try moe.compactMoeSlice(gpa, parsed, experts, dims, inter, 0, experts);
    defer comp.deinit(gpa);
    var w = try cuda.DeviceBuffer.fromHost(d, comp.words);
    errdefer w.free();
    var sc = try cuda.DeviceBuffer.fromHost(d, comp.scales);
    errdefer sc.free();
    var susv = try cuda.DeviceBuffer.fromHost(d, comp.su_sv);
    errdefer susv.free();
    const m = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(comp.metas));
    return .{
        .layer = .{ .words = w.ptr, .scales = sc.ptr, .su_sv = susv.ptr, .metas = m.ptr, .dims = dims, .inter = inter, .experts = experts, .total_experts = experts, .has_gate = comp.has_gate, .prefers_a8 = comp.prefers_a8 },
        .words = w,
        .scales = sc,
        .su_sv = susv,
        .metas = m,
        .bytes = w.len + sc.len + susv.len + m.len,
    };
}

/// Experts [first, first + count) of a whole layer: its metas from first on, ids 0 .. count - 1.
fn part(l: cuda.tfq6.MoeLayer, first: u32, count: u32) cuda.tfq6.MoeLayer {
    var v = l;
    v.metas = l.metas + @as(u64, first) * @sizeOf(tfq6.ExpertMeta);
    v.experts = count;
    return v;
}

const Bufs = struct { x: cuda.DeviceBuffer, picks: cuda.DeviceBuffer, ey: cuda.DeviceBuffer, act: cuda.DeviceBuffer };

/// `n` rows from `at` through `launchMoe` with SiTU (the softcap mode), `step` rows a call, into ey's rows.
fn runRows(k: *const cuda.tfq6.Kernels, s: cuda.Stream, l: cuda.tfq6.MoeLayer, b: Bufs, picks: u64, step: usize) !void {
    var at: usize = 0;
    while (at < rows) : (at += step) {
        const n = @min(step, rows - at);
        try moe.launchMoe(k, s, l, b.x.ptr + at * dims * 2, dims, picks + at * topk * 4, topk, b.ey.ptr + at * topk * dims * 4, topk, n, topk, .swiglu_softcap, beta, lin, false, true, .{ .ptr = b.act.ptr, .elements = rows * topk * inter, .fp32 = false });
    }
}

/// The ey rows of one run, ey cleared first.
fn outputs(a: std.mem.Allocator, k: *const cuda.tfq6.Kernels, s: cuda.Stream, l: cuda.tfq6.MoeLayer, b: Bufs, picks: u64, step: usize) ![]f32 {
    try b.ey.fill8(0, s.handle);
    try runRows(k, s, l, b, picks, step);
    try s.synchronize();
    const out = try a.alloc(f32, rows * topk * dims);
    try b.ey.download(0, std.mem.sliceAsBytes(out));
    return out;
}

fn differ(x: []const f32, y: []const f32) usize {
    var n: usize = 0;
    for (x, y) |p, q| n += @intFromBool(@as(u32, @bitCast(p)) != @as(u32, @bitCast(q)));
    return n;
}

/// One flag's paths: one call, steps of 4 (mid-M) and of 1 (solo at A16), each half on its own: the same bits.
fn paths(a: std.mem.Allocator, gpa: std.mem.Allocator, d: *const cuda.Driver, k: *const cuda.tfq6.Kernels, s: cuda.Stream, b: Bufs, a8: bool, ids: []const i32) ![]f32 {
    var owned = try upload(gpa, d, try shard(a, a8, 0x7466_7136));
    defer owned.deinit();
    const l = owned.layer;
    try check.expect(l.prefers_a8 == a8, "ernie5_5-tfq6: the layer's A8 is {}, the shard's flag {}", .{ l.prefers_a8, a8 });
    const whole = try outputs(a, k, s, l, b, b.picks.ptr, rows);
    const fours = try outputs(a, k, s, l, b, b.picks.ptr, 4);
    const ones = try outputs(a, k, s, l, b, b.picks.ptr, 1);
    // each half alone, its picks as its own ids and the others -1, every slot from the half that owns it
    var halves = try a.alloc(f32, rows * topk * dims);
    for (0..2) |h| {
        const first: i32 = @intCast(h * experts / 2);
        const own = try a.alloc(i32, ids.len);
        for (own, ids) |*o, id| o.* = if (id >= first and id < first + experts / 2) id - first else -1;
        try b.picks.upload(rows * topk * 4, std.mem.sliceAsBytes(own));
        const out = try outputs(a, k, s, part(l, @intCast(first), experts / 2), b, b.picks.ptr + rows * topk * 4, rows);
        for (own, 0..) |o, slot| if (o >= 0) @memcpy(halves[slot * dims ..][0..dims], out[slot * dims ..][0..dims]);
    }
    const name = if (a8) "A8" else "A16";
    try check.expect(differ(whole, fours) == 0 and differ(whole, ones) == 0 and differ(whole, halves) == 0, "ernie5_5-tfq6: {s}: against one call, steps of 4 differ in {d}, steps of 1 in {d}, the halves in {d} of {d} outputs", .{ name, differ(whole, fours), differ(whole, ones), differ(whole, halves), whole.len });
    var finite = true;
    for (whole) |v| finite = finite and std.math.isFinite(v);
    try check.expect(finite, "ernie5_5-tfq6: {s}: a non-finite output", .{name});
    check.pass("ernie5_5-tfq6: {s}: {d} rows x {d} picks of {d} experts ({d} x {d}, 4 bits): one call, steps of 4 and of 1, and each half of the experts on its own, byte-identical in {d} outputs", .{ name, rows, topk, experts, dims, inter, whole.len });
    return whole;
}

pub fn run(gpu: check.Gpu) !void {
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var k = try cuda.tfq6.Kernels.load(gpu.d);
    defer k.unload();
    try k.reserveMoeBatch(rows * topk);
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();

    var prng = std.Random.DefaultPrng.init(0x6572_6e69);
    const xs = try a.alloc(u16, rows * dims);
    for (xs) |*v| v.* = @truncate(@as(u32, @bitCast(prng.random().float(f32) * 2 - 1)) >> 16); // bf16 by truncation
    const ids = try a.alloc(i32, rows * topk);
    for (0..rows) |r| {
        var used: [experts]bool = @splat(false);
        for (ids[r * topk ..][0..topk]) |*id| {
            var e = prng.random().uintLessThan(u32, experts);
            while (used[e]) e = prng.random().uintLessThan(u32, experts);
            used[e] = true;
            id.* = @intCast(e);
        }
    }
    var b: Bufs = .{
        .x = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(xs)),
        .picks = try cuda.DeviceBuffer.alloc(gpu.d, 2 * rows * topk * 4),
        .ey = try cuda.DeviceBuffer.alloc(gpu.d, rows * topk * dims * 4),
        .act = try cuda.DeviceBuffer.alloc(gpu.d, rows * topk * inter * 2),
    };
    defer {
        b.x.free();
        b.picks.free();
        b.ey.free();
        b.act.free();
    }
    try b.picks.upload(0, std.mem.sliceAsBytes(ids));

    const a16 = try paths(a, gpu.gpa, gpu.d, &k, s, b, false, ids);
    try b.picks.upload(0, std.mem.sliceAsBytes(ids));
    const a8 = try paths(a, gpu.gpa, gpu.d, &k, s, b, true, ids);
    try check.expect(differ(a16, a8) > 0, "ernie5_5-tfq6: the A8 flag changes no output", .{});
    check.pass("ernie5_5-tfq6: the same codes flagged A8 take the int8 route: {d} of {d} outputs differ from A16", .{ differ(a16, a8), a16.len });
}
