//! `ernie5_5-tfq6`: TFQ v6 routed experts at ERNIE 5.5's widths through `launchMoe`, and a model folder that has them.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const aref = @import("core").act_ref;
const ernie = @import("ernie5_5");

const tfq6 = cuda.tfq6_format;
const moe = cuda.tfq6.moe_rt;

const dims = 2048; // the latent
const inter = 2048;
const experts = 512;
const topk = 10; // the release's picks a token
const rows = 256;
const rate_x2 = 8; // 4 bits a weight, as the uniform 4.0 builds
const beta = 4.0;
const lin = 25.0;

/// A shard of `count` gated experts in random codes, its own su and sv per matrix, flagged A8 or not.
fn shard(a: std.mem.Allocator, a8: bool, seed: u64, count: usize) ![]u8 {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const total = count * 3;
    const metas = try a.alloc(tfq6.Tfp6TensorMeta, total);
    // every matrix is dims x inter: the same words, scales and su + sv for each
    const wc: usize = @intCast(try tfq6.tensorU32Words(dims, inter, rate_x2));
    const sc_n: usize = @intCast(tfq6.matScales(dims, inter));
    const words = try a.alloc(u32, total * wc);
    const scales = try a.alloc(u16, total * sc_n);
    const susv = try a.alloc(u16, total * (dims + inter));
    const flags = tfq6.flag_has_su | tfq6.flag_has_sv | (if (a8) tfq6.flag_a8_hadamard else 0);
    for (0..count) |e| for ([3][]const u8{ "gate", "up", "down" }, 0..) |suffix, j| {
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
        .num_tensors = @intCast(total),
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

/// Every expert of a shard of `count` on the device, as uploadMoePathSlice puts a file's.
fn upload(gpa: std.mem.Allocator, d: *const cuda.Driver, bytes: []const u8, count: u32) !cuda.tfq6.OwnedMoeLayer {
    const parsed = try tfq6.validateTfp6Shard(bytes);
    var comp = try moe.compactMoeSlice(gpa, parsed, count, dims, inter, 0, count);
    defer comp.deinit(gpa);
    var w = try cuda.DeviceBuffer.fromHost(d, comp.words);
    errdefer w.free();
    var sc = try cuda.DeviceBuffer.fromHost(d, comp.scales);
    errdefer sc.free();
    var susv = try cuda.DeviceBuffer.fromHost(d, comp.su_sv);
    errdefer susv.free();
    const m = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(comp.metas));
    return .{
        .layer = .{ .words = w.ptr, .scales = sc.ptr, .su_sv = susv.ptr, .metas = m.ptr, .dims = dims, .inter = inter, .experts = count, .total_experts = count, .has_gate = comp.has_gate, .prefers_a8 = comp.prefers_a8 },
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

/// The rows through `launchMoe` in `mode` (SiTU is the softcap mode), `step` rows a call, into ey's rows.
fn runRows(k: *const cuda.tfq6.Kernels, s: cuda.Stream, l: cuda.tfq6.MoeLayer, b: Bufs, picks: u64, step: usize, mode: tfq6.MoeActMode) !void {
    var at: usize = 0;
    const p0: f32, const p1: f32 = if (mode == .swiglu_softcap) .{ beta, lin } else .{ 0, 0 };
    while (at < rows) : (at += step) {
        const n = @min(step, rows - at);
        try moe.launchMoe(k, s, l, b.x.ptr + at * dims * 2, dims, picks + at * topk * 4, topk, b.ey.ptr + at * topk * dims * 4, topk, n, topk, mode, p0, p1, false, true, .{ .ptr = b.act.ptr, .elements = rows * topk * inter, .fp32 = false });
    }
}

/// The ey rows of one run, ey cleared first.
fn outputs(a: std.mem.Allocator, k: *const cuda.tfq6.Kernels, s: cuda.Stream, l: cuda.tfq6.MoeLayer, b: Bufs, picks: u64, step: usize) ![]f32 {
    return outputsIn(a, k, s, l, b, picks, step, .swiglu_softcap);
}

fn outputsIn(a: std.mem.Allocator, k: *const cuda.tfq6.Kernels, s: cuda.Stream, l: cuda.tfq6.MoeLayer, b: Bufs, picks: u64, step: usize, mode: tfq6.MoeActMode) ![]f32 {
    try b.ey.fill8(0, s.handle);
    try runRows(k, s, l, b, picks, step, mode);
    try s.synchronize();
    const out = try a.alloc(f32, rows * topk * dims);
    try b.ey.download(0, std.mem.sliceAsBytes(out));
    return out;
}

/// The activation workspace's bf16 rows, as a run in one call leaves them (slot by slot).
fn acts(a: std.mem.Allocator, b: Bufs) ![]u16 {
    const out = try a.alloc(u16, rows * topk * inter);
    try b.act.download(0, std.mem.sliceAsBytes(out));
    return out;
}

fn bf(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}

/// x rounded to bf16 (to nearest, ties to even), as the kernels round g, u and the stored activations.
fn bfr(x: f64) f64 {
    const b: u32 = @bitCast(@as(f32, @floatCast(x)));
    return @as(f32, @bitCast((b +% 0x7fff +% ((b >> 16) & 1)) & 0xffff0000));
}

/// One matrix of the shard on x by float64 (tfq6_format.matvecRef, int8 rows at A8).
fn proj(p: tfq6.Tfp6Shard, e: usize, which: []const u8, x: []const f32, a8: bool, y: []f64) !void {
    var nb: [32]u8 = undefined;
    const m = p.find(try std.fmt.bufPrint(&nb, "e{d:0>3}.{s}", .{ e, which })) orelse return error.NoTensor;
    try tfq6.matvecRef(p.tensorWords(m), p.scales[m.sc_off..], m.r, m.c, m.rate_x2, p.su_sv[m.su_off..][0..m.c], p.su_sv[m.sv_off..][0..m.r], x, a8, y);
}

/// Expert e's activations on x by float64: gate and up, SiTU on their bf16, rounded to bf16; g keeps the gate's rows.
fn activations(p: tfq6.Tfp6Shard, e: usize, x: []const f32, a8: bool, g: []f64, u: []f64, out: []f64) !void {
    try proj(p, e, "gate", x, a8, g);
    try proj(p, e, "up", x, a8, u);
    for (out, g, u) |*o, gv, uv| o.* = bfr(aref.situ(bfr(gv), bfr(uv), beta, lin));
}

/// The root mean square of got - want over want's (one bf16 step on the largest element alone is 2^-8 of it).
fn gap(got: []const f32, want: []const f64) f64 {
    var d: f64 = 0;
    var r: f64 = 0;
    for (got, want) |o, v| {
        d += (@as(f64, o) - v) * (@as(f64, o) - v);
        r += v * v;
    }
    return @sqrt(d / r);
}

/// A route against float64 on the first rows' slots, by stage: the activations against SiTU on the reference's gate and
/// up (the image's fast-math tanh moves them), then down against matvecRef on the kernel's own activations, each with
/// the same use_a8; their controls (SwiGLU's activations, the next expert's codes) far off. Whether it held.
fn wiring(a: std.mem.Allocator, bytes: []const u8, xs: []const u16, ids: []const i32, ey: []const f32, act: []const u16, plain: []const u16, a8: bool) !bool {
    const p = try tfq6.validateTfp6Shard(bytes);
    const x = try a.alloc(f32, dims);
    const g = try a.alloc(f64, inter);
    const u = try a.alloc(f64, inter);
    const want = try a.alloc(f64, inter);
    const next = try a.alloc(f64, inter);
    const got = try a.alloc(f32, inter);
    const y = try a.alloc(f64, dims);
    var near_act: f64 = 0;
    var mode_far: f64 = std.math.inf(f64);
    var next_act: f64 = std.math.inf(f64);
    var near_down: f64 = 0;
    var next_down: f64 = std.math.inf(f64);
    var g_max: f64 = 0;
    for (0..4 * topk) |slot| {
        for (x, xs[slot / topk * dims ..][0..dims]) |*o, v| o.* = bf(v);
        const e: usize = @intCast(ids[slot]);
        const other = (e + 1) % experts;
        try activations(p, e, x, a8, g, u, want);
        for (g) |v| g_max = @max(g_max, @abs(v));
        try activations(p, other, x, a8, g, u, next);
        for (got, plain[slot * inter ..][0..inter]) |*o, v| o.* = bf(v);
        mode_far = @min(mode_far, gap(got, want));
        for (got, act[slot * inter ..][0..inter]) |*o, v| o.* = bf(v);
        near_act = @max(near_act, gap(got, want));
        next_act = @min(next_act, gap(got, next));
        const out = ey[slot * dims ..][0..dims];
        try proj(p, e, "down", got, a8, y);
        near_down = @max(near_down, gap(out, y));
        try proj(p, other, "down", got, a8, y);
        next_down = @min(next_down, gap(out, y));
    }
    const name = if (a8) "A8" else "A16";
    // a wiring check, not a bound: each stage's planted controls must sit at least 64 times further off
    const ok = near_act * 64 < @min(mode_far, next_act) and near_down * 64 < next_down;
    if (ok) {
        check.pass("ernie5_5-tfq6: {s}: against float64 on 4 rows' {d} slots (|g| up to {d:.2}), as rms over the reference's: SiTU's activations {e:.3} off (SwiGLU's {e:.3}, the next expert's {e:.3}), down on them {e:.3} (the next expert's {e:.3})", .{ name, 4 * topk, g_max, near_act, mode_far, next_act, near_down, next_down });
    } else check.expect(false, "ernie5_5-tfq6: {s}: against float64 (|g| up to {d:.2}): SiTU's activations {e:.3} off (SwiGLU's {e:.3}, the next expert's {e:.3}), down on them {e:.3} (the next expert's {e:.3})", .{ name, g_max, near_act, mode_far, next_act, near_down, next_down }) catch {};
    return ok;
}

fn differ(x: []const f32, y: []const f32) usize {
    var n: usize = 0;
    for (x, y) |p, q| n += @intFromBool(@as(u32, @bitCast(p)) != @as(u32, @bitCast(q)));
    return n;
}

/// Fewer experts than the slots ask for (64 for 2,560, three 16-row tiles an expert, as the model's folder): one call
/// twice, steps of 4 and of 1, the same bits. Whether they held; a FAIL line names the counts.
fn crowded(a: std.mem.Allocator, gpa: std.mem.Allocator, d: *const cuda.Driver, k: *const cuda.tfq6.Kernels, s: cuda.Stream, b: Bufs, a8: bool) !bool {
    const count = 64;
    var owned = try upload(gpa, d, try shard(a, a8, 0x6372_6f77, count), count);
    defer owned.deinit();
    var prng = std.Random.DefaultPrng.init(0x6372_6f77);
    const ids = try a.alloc(i32, rows * topk);
    for (0..rows) |r| {
        var used: [count]bool = @splat(false);
        for (ids[r * topk ..][0..topk]) |*id| {
            var e = prng.random().uintLessThan(u32, count);
            while (used[e]) e = prng.random().uintLessThan(u32, count);
            used[e] = true;
            id.* = @intCast(e);
        }
    }
    try b.picks.upload(0, std.mem.sliceAsBytes(ids));
    const l = owned.layer;
    const once = try outputs(a, k, s, l, b, b.picks.ptr, rows);
    const again = try outputs(a, k, s, l, b, b.picks.ptr, rows);
    const fours = try outputs(a, k, s, l, b, b.picks.ptr, 4);
    const ones = try outputs(a, k, s, l, b, b.picks.ptr, 1);
    const name = if (a8) "A8" else "A16";
    const n = [3]usize{ differ(once, again), differ(once, fours), differ(once, ones) };
    const ok = n[0] == 0 and n[1] == 0 and n[2] == 0;
    if (ok) {
        check.pass("ernie5_5-tfq6: {s}: {d} experts for {d} slots: one call twice, steps of 4 and of 1, byte-identical in {d} outputs", .{ name, count, rows * topk, once.len });
    } else check.expect(false, "ernie5_5-tfq6: {s}: {d} experts for {d} slots: against one call, the same call again differs in {d}, steps of 4 in {d}, steps of 1 in {d} of {d} outputs", .{ name, count, rows * topk, n[0], n[1], n[2], once.len }) catch {};
    return ok;
}

/// One flag's paths: one call, steps of 4 (mid-M) and of 1 (solo at A16), each half on its own: the same bits; and the
/// route against float64 (held in `wired`, so the model's runs still come).
fn paths(a: std.mem.Allocator, gpa: std.mem.Allocator, d: *const cuda.Driver, k: *const cuda.tfq6.Kernels, s: cuda.Stream, b: Bufs, a8: bool, xs: []const u16, ids: []const i32, wired: *bool) ![]f32 {
    const bytes = try shard(a, a8, 0x7466_7136, experts);
    var owned = try upload(gpa, d, bytes, experts);
    defer owned.deinit();
    const l = owned.layer;
    try check.expect(l.prefers_a8 == a8, "ernie5_5-tfq6: the layer's A8 is {}, the shard's flag {}", .{ l.prefers_a8, a8 });
    const whole = try outputs(a, k, s, l, b, b.picks.ptr, rows);
    const act = try acts(a, b);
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
    try b.picks.upload(0, std.mem.sliceAsBytes(ids));
    _ = try outputsIn(a, k, s, l, b, b.picks.ptr, rows, .swiglu_plain);
    const held = try wiring(a, bytes, xs, ids, whole, act, try acts(a, b), a8);
    wired.* = wired.* and held;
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
    // bf16 by truncation, within ±16: |g| reaches past SiTU's cap of 4, so SwiGLU's activations land far from SiTU's
    for (xs) |*v| v.* = @truncate(@as(u32, @bitCast(prng.random().float(f32) * 32 - 16)) >> 16);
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

    const cwd = std.Io.Dir.cwd();
    cwd.deleteTree(gpu.io, folder) catch {};
    defer cwd.deleteTree(gpu.io, folder) catch {};
    var dir = try cwd.createDirPathOpen(gpu.io, folder, .{});
    try ernie.load.fixture.write(gpu.gpa, gpu.io, dir, try ernie.load.config_edit.edited(a, &edits), true);
    dir.close(gpu.io);

    var wired = true;
    const a16 = try paths(a, gpu.gpa, gpu.d, &k, s, b, false, xs, ids, &wired);
    const a8 = try paths(a, gpu.gpa, gpu.d, &k, s, b, true, xs, ids, &wired);
    try check.expect(differ(a16, a8) > 0, "ernie5_5-tfq6: the A8 flag changes no output", .{});
    check.pass("ernie5_5-tfq6: the same codes flagged A8 take the int8 route: {d} of {d} outputs differ from A16", .{ differ(a16, a8), a16.len });
    var steady = try crowded(a, gpu.gpa, gpu.d, &k, s, b, false);
    steady = try crowded(a, gpu.gpa, gpu.d, &k, s, b, true) and steady;
    var held = true;
    const m16 = try model(gpu, a, false, &held);
    const m8 = try model(gpu, a, true, &held);
    try check.expect(!same(m16, m8), "ernie5_5-tfq6: the model's logits are the same at A8 and A16", .{});
    try check.expect(wired and steady and held, "ernie5_5-tfq6: against float64 {}, crowded experts {}, the model {} (FAIL lines above)", .{ wired, steady, held });
}

/// The model's folder: dense, then MoE with HCA and with DSA, 64 experts, vocab 2,048 (ernie5_5-model's, fewer experts).
const edits = [_]ernie.load.config_edit.Edit{
    .{ "num_hidden_layers", "3" },         .{ "compress_ratios", "[128, 128, -2]" },
    .{ "first_k_dense_replace", "1" },     .{ "vocab_size", "2048" },
    .{ "dspark_target_layer_ids", "[2]" }, .{ "n_routed_experts", "64" },
};
const folder = ".zig-cache/tmp/ernie5_5-tfq6";
const model_rows = 256;
const positions = 1024;
const prompt_len = 300;
const drawn = 8;
/// Chunks across one row (solo at A16), a mid-M call, then the rest.
const cuts = [_]usize{ 1, 7, 1, 127 };

const Run = struct { tokens: []u32, logits: []f32 };

fn argmax(xs: []const f32) u32 {
    var best: usize = 0;
    for (xs, 0..) |v, i| if (v > xs[best]) {
        best = i;
    };
    return @intCast(best);
}

/// The prompt fed in `cut` (the rest whole), then `drawn` greedy draws, each step's logits kept.
fn generate(a: std.mem.Allocator, m: *ernie.model.Model, ids: []const u32, cut: []const usize) !Run {
    var st = try m.openFor(ids.len + drawn);
    defer m.close(&st);
    var at: usize = 0;
    for (cut) |n| {
        try m.feed(&st, ids[at..][0..n]);
        at += n;
    }
    try m.feed(&st, ids[at..]);
    const v: usize = m.w.config.vocab;
    var r: Run = .{ .tokens = try a.alloc(u32, drawn), .logits = try a.alloc(f32, drawn * v) };
    for (r.tokens, 0..) |*tk, i| {
        const row = r.logits[i * v ..][0..v];
        try m.readLogits(row);
        tk.* = argmax(row);
        if (i + 1 < drawn) try m.feed(&st, &.{tk.*});
    }
    return r;
}

fn same(x: Run, y: Run) bool {
    return std.mem.eql(u32, x.tokens, y.tokens) and std.mem.eql(u8, std.mem.sliceAsBytes(x.logits), std.mem.sliceAsBytes(y.logits));
}

/// The first step whose logits differ (drawn if none) and how many of its logits do.
fn firstStep(x: Run, y: Run) [2]usize {
    const v = x.logits.len / drawn;
    for (0..drawn) |i| {
        const n = differ(x.logits[i * v ..][0..v], y.logits[i * v ..][0..v]);
        if (n > 0) return .{ i, n };
    }
    return .{ drawn, 0 };
}

/// The folder with TFQ v6 shards for both MoE layers, flagged A8 or not: refused without the module, then whole,
/// again, in chunks, on two virtual ranks and on shuffled pool pages, every step's logits byte-identical (else `held`
/// false and a FAIL line with each run's first step off the whole).
fn model(gpu: check.Gpu, a: std.mem.Allocator, a8: bool, held: *bool) !Run {
    const cwd = std.Io.Dir.cwd();
    var dir = try cwd.openDir(gpu.io, folder, .{});
    defer dir.close(gpu.io);
    for ([_][]const u8{ "moe_L01.tffp6", "moe_L02.tffp6" }, 0..) |name, i| {
        var arena = std.heap.ArenaAllocator.init(gpu.gpa);
        defer arena.deinit();
        try dir.writeFile(gpu.io, .{ .sub_path = name, .data = try shard(arena.allocator(), a8, 0x4c01 + i, 64) });
    }
    var w = try ernie.weights.load(gpu.gpa, gpu.io, gpu.d, folder, null);
    defer w.deinit();
    const name = if (a8) "A8" else "A16";
    try check.expect(w.tfq6Layers() == 2, "ernie5_5-tfq6: {s}: {d} MoE layers on TFQ v6, not both", .{ name, w.tfq6Layers() });
    var k = try ernie.model.Kernels.load(gpu.d, (try gpu.ctx.capability()) / 10);
    defer k.unload();
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    // planted: the kernels without TFQ v6's module refuse the model
    if (ernie.model.Model.init(gpu.gpa, gpu.d, s, &w, &k, model_rows, positions, false)) |bad| {
        var x = bad;
        x.deinit();
        try check.expect(false, "ernie5_5-tfq6: {s}: a model on TFQ v6 experts opened without the module", .{name});
    } else |e| try check.expect(e == error.Tfq6Kernels, "ernie5_5-tfq6: {s}: without the module: {s}", .{ name, @errorName(e) });
    try k.withTfq6(gpu.d, model_rows * w.config.moe.topk);
    var m = try ernie.model.Model.init(gpu.gpa, gpu.d, s, &w, &k, model_rows, positions, false);
    defer m.deinit();
    var mv = try ernie.model.Model.init(gpu.gpa, gpu.d, s, &w, &k, model_rows, positions, true);
    defer mv.deinit();
    var mp = try ernie.model.Model.init(gpu.gpa, gpu.d, s, &w, &k, model_rows, positions, false);
    defer mp.deinit();
    try mp.page(ernie.model.Paging.pages(positions) + 3);

    var prng = std.Random.DefaultPrng.init(0x7466_7136);
    const ids = try a.alloc(u32, prompt_len);
    for (ids) |*x| x.* = prng.random().uintLessThan(u32, w.config.vocab);
    const whole = try generate(a, &m, ids, &.{});
    const again = try generate(a, &m, ids, &.{});
    const cut = try generate(a, &m, ids, &cuts);
    const virt = try generate(a, &mv, ids, &.{});
    mp.shufflePages(1);
    const paged = try generate(a, &mp, ids, &.{});
    var finite = true;
    for (whole.logits) |v| finite = finite and std.math.isFinite(v);
    if (!(finite and same(whole, again) and same(whole, cut) and same(whole, virt) and same(whole, paged) and mp.paging.?.pool.idle())) {
        held.* = false;
        // each run's first step off the whole (8 = none) and how many logits of it, and the runs against each other
        const f = [4][2]usize{ firstStep(whole, again), firstStep(whole, cut), firstStep(whole, virt), firstStep(whole, paged) };
        check.expect(false, "ernie5_5-tfq6: {s}: the model: finite {}, idle {}; first step off the whole (of {d}, logits): again {any}, in chunks {any}, two virtual ranks {any}, on pages {any}; again = in chunks {}, = two virtual ranks {}, = on pages {}; tokens {any} again {any}", .{ name, finite, mp.paging.?.pool.idle(), drawn, f[0], f[1], f[2], f[3], same(again, cut), same(again, virt), same(again, paged), whole.tokens, again.tokens }) catch {};
        return whole;
    }
    check.pass("ernie5_5-tfq6: {s}: a folder with moe_L01 and moe_L02 (64 experts, 4 bits): refused without the module; a {d}-token prompt and {d} greedy draws {any}, every step's logits byte-identical whole, again, in chunks, on two virtual ranks and on shuffled pool pages", .{ name, prompt_len, drawn, whole.tokens });
    return whole;
}
