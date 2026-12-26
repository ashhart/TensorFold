//! One GPU as any rank: mHC's post side and the next pre side on all rows against each rank's own rows, byte for byte.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const fam = @import("ernie5_5");
const mh = fam.mhc_cuda.mhc;
const contract = @import("contract_ernie5_5_mhc.zig");
const check = @import("check.zig");
const Rig = @import("contract_rig.zig").Rig;
const bf = core.contract.spec.toBf16;
const row = mh.width * 2;
const streams_row = mh.wide * 2;
const post_row = mh.streams * 4;
const comb_row = mh.streams * mh.streams * 4;
const iterations = 12;

/// Rank's rows of n over world ranks: the first ranks take one row more when n does not divide.
const Rows = struct {
    first: usize,
    count: usize,

    fn of(n: usize, world: usize, rank: usize) Rows {
        const each = (n + world - 1) / world;
        const first = @min(rank * each, n);
        return .{ .first = first, .count = @min(each, n - first) };
    }
};

const Weights = struct { fnw: [2]u64, scale: u64, base: u64, norm: u64 };
const Out = struct { res: u64, post: u64, comb: u64, h: u64 };

const Bench = struct {
    rig: *Rig,
    m: *const fam.mhc_cuda.Mhc,
    w: Weights,
    n: usize,
    /// The finished sublayer output, the streams before it, and that layer's mixes.
    x: u64,
    res: u64,
    post: u64,
    comb: u64,

    /// The streams after the sublayer for `r`, then the next sublayer's mixes and input rows, all at r's rows of `o`.
    fn step(b: Bench, o: Out, r: Rows, mixes_first: usize) !void {
        const s = b.rig.s;
        const res = o.res + r.first * streams_row;
        const at = mixes_first;
        try b.m.postSide(s, b.x + r.first * row, b.res + r.first * streams_row, b.post + at * post_row, b.comb + at * comb_row, res, .{ .rows = r.count });
        try b.m.pre(s, res, b.w.fnw[1], b.w.scale, b.w.base, b.w.norm, o.post + r.first * post_row, o.comb + r.first * comb_row, o.h + r.first * row, .{ .rows = r.count }, contract.params);
    }

    fn same(b: Bench, name: []const u8, got: u64, want: u64, len: usize) !void {
        const a = b.rig.gpu.gpa;
        const expected = try a.dupe(u8, try b.rig.bytes(want, len));
        defer a.free(expected);
        try check.sameBytes(name, try b.rig.bytes(got, len), expected);
    }

    fn joined(b: Bench, o: Out, want: Out) !void {
        try b.same("streams", o.res, want.res, b.n * streams_row);
        try b.same("post", o.post, want.post, b.n * post_row);
        try b.same("comb", o.comb, want.comb, b.n * comb_row);
        try b.same("next input", o.h, want.h, b.n * row);
    }

    fn time(b: Bench, o: Out, r: Rows) !f64 {
        var start = try cuda.Event.init(b.rig.gpu.d, true);
        defer start.deinit();
        var end = try cuda.Event.init(b.rig.gpu.d, true);
        defer end.deinit();
        try start.record(b.rig.s);
        for (0..iterations) |_| try b.step(o, r, r.first);
        try end.record(b.rig.s);
        try end.synchronize();
        const ms = try start.elapsedMs(end);
        if (!std.math.isFinite(ms) or ms <= 0) return error.BadTiming;
        return @as(f64, ms) / iterations;
    }
};

fn outputs(r: *Rig, n: usize) !Out {
    return .{ .res = try r.output(n * streams_row), .post = try r.output(n * post_row), .comb = try r.output(n * comb_row), .h = try r.output(n * row) };
}

fn normal(rng: std.Random, a: std.mem.Allocator, n: usize, scale: f32) ![]u16 {
    const v = try a.alloc(u16, n);
    for (v) |*o| o.* = bf(rng.floatNorm(f32) * scale);
    return v;
}

fn runShape(gpu: check.Gpu, s: cuda.Stream, m: *const fam.mhc_cuda.Mhc, w: Weights, n: usize) !void {
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var rig: Rig = .{ .gpu = gpu, .s = s };
    defer rig.deinit();
    var prng = std.Random.DefaultPrng.init(0x6d48_4352 + n);
    const rng = prng.random();
    const x = try normal(rng, a, n * mh.width, 1);
    const res = try normal(rng, a, n * mh.wide, 1);
    for (0..n) |i| x[i * mh.width], res[i * mh.wide] = .{ 0x8000, 0x8000 };
    const post = try rig.scratch(n * post_row);
    const comb = try rig.scratch(n * comb_row);
    const before = try rig.scratch(n * row);
    const b: Bench = .{ .rig = &rig, .m = m, .w = w, .n = n, .x = try rig.input(std.mem.sliceAsBytes(x)), .res = try rig.input(std.mem.sliceAsBytes(res)), .post = post, .comb = comb };
    try m.pre(s, b.res, w.fnw[0], w.scale, w.base, w.norm, post, comb, before, .{ .rows = n }, contract.params);
    const all: Rows = .{ .first = 0, .count = n };
    const want = try outputs(&rig, n);
    const got = try outputs(&rig, n);
    try b.step(want, all, 0);
    for (try b.rig.bytes(want.h, n * row), 0..) |v, i| if (i % 2 == 1 and v & 0x7f == 0x7f) return error.NonFiniteOutput;
    for ([_]usize{ 2, 3, 4 }) |world| {
        for (0..world) |rank| {
            const r = Rows.of(n, world, rank);
            try b.step(got, r, r.first);
        }
        try b.joined(got, want);
    }
    // control: the second rank's rows with the first rank's mixes
    const second = Rows.of(n, 2, 1);
    try b.step(got, second, 0);
    const a_h = try a.dupe(u8, try rig.bytes(want.h + second.first * row, second.count * row));
    try check.expect(!std.mem.eql(u8, a_h, try rig.bytes(got.h + second.first * row, second.count * row)), "control first mixes missed", .{});
    for (0..5) |round| {
        var ms: [3]f64 = undefined;
        const parts = [_]Rows{ all, Rows.of(n, 2, 0), second };
        for (0..3) |i| {
            const at = if (round % 2 == 0) i else 2 - i;
            ms[at] = try b.time(got, parts[at]);
        }
        if (round == 0) continue;
        std.debug.print("RESULT ernie5_5-mhc-rows rows={d} own={d}+{d} round={d} reps={d} all_ms={d:.4} own0_ms={d:.4} own1_ms={d:.4} " ++
            "saved_ms={d:.4} bytes=equal controls=1/1\n", .{
            n, parts[1].count, second.count, round, iterations, ms[0], ms[1], ms[2], ms[0] - @max(ms[1], ms[2]),
        });
    }
    try b.joined(got, want);
    try check.expect(try rig.intact(), "mHC row guards overwritten", .{});
}

pub fn run(gpu: check.Gpu) !void {
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var m = try fam.mhc_cuda.Mhc.load(gpu.d);
    defer m.unload();
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var fixed: Rig = .{ .gpu = gpu, .s = s };
    defer fixed.deinit();
    var prng = std.Random.DefaultPrng.init(0x4552_4e49);
    const rng = prng.random();
    var w: Weights = undefined;
    for (&w.fnw) |*p| {
        const f = try a.alloc(f32, mh.mixes * mh.wide);
        for (f) |*v| v.* = rng.floatNorm(f32) / 128;
        p.* = try fixed.input(std.mem.sliceAsBytes(f));
    }
    w.scale = try fixed.input(std.mem.sliceAsBytes(&contract.scale));
    var base: [mh.mixes]f32 = undefined;
    for (&base) |*v| v.* = rng.floatNorm(f32) / 2;
    w.base = try fixed.input(std.mem.sliceAsBytes(&base));
    const norm = try a.alloc(u16, mh.width);
    for (norm) |*v| v.* = bf(1 + rng.floatNorm(f32) / 8);
    w.norm = try fixed.input(std.mem.sliceAsBytes(norm));
    const shapes = [_]usize{ 1024, 1280, 1856, 2000, 2001, 2048 };
    for (shapes) |n| try runShape(gpu, s, &m, w, n);
    check.pass("ernie5_5-mhc-rows: {d} row counts byte-identical over 2, 3 and 4 ranks, 1 control red at each", .{shapes.len});
}
