//! Raw-byte contracts of the actual coupled-verify Metal kernels run as host threadgroups, with planted faults.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const coupled = @import("metal_coupled_verify.zig");
const faults = @import("metal_coupled_faults.zig");

const MathFn = *const fn (f32) callconv(.c) f32;
const Words = [*]const u16;
const Lanes = [coupled.tg_size]f32;
pub extern fn tf_q4cv_math(e: MathFn, l: MathFn) void;
pub extern fn tf_q4cv_penalties(v: c_int, l: [*]u16, e: *const anyopaque, vocab: c_uint, n: c_uint, grid: c_uint) c_int;
pub extern fn tf_q4cv_sample(
    v: c_int,
    l: Words,
    r: *const anyopaque,
    out: [*]u32,
    vocab: c_uint,
    g: c_uint,
    tg: c_uint,
) c_int;
pub extern fn tf_q4cv_accept(
    v: c_int,
    s: [*]const u32,
    d: [*]const u32,
    w: *const anyopaque,
    res: *anyopaque,
    vocab: c_uint,
    g: c_uint,
    tg: c_uint,
) c_int;
extern fn tf_q4cv_group_sum(v: c_int, lanes: *const Lanes, out: *Lanes) c_int;
extern fn tf_q4cv_top_keys(v: c_int, l: Words, vocab: c_uint, inv_t: f32, want: c_uint, out: *[4]u32) c_int;
extern fn tf_q4cv_cut(
    v: c_int,
    l: Words,
    vocab: c_uint,
    inv_t: f32,
    m: f32,
    lo: f32,
    p: f32,
    k: c_uint,
    out: *[4]u32,
) c_int;

fn expF(x: f32) callconv(.c) f32 {
    @setFloatMode(.strict);
    return @exp(x);
}
fn logF(x: f32) callconv(.c) f32 {
    @setFloatMode(.strict);
    return @log(x);
}

/// The kernels' exp and log are the oracle's own, so a byte difference is the kernel's order or rounding.
pub fn sameMath() void {
    tf_q4cv_math(expF, logF);
}

fn word(x: f32) u16 {
    return coupled.f32ToBf16(x);
}

/// `vocab` words of tie-dense logits: `levels` distinct values near 0, a few runs of equal maxima.
fn logits(buf: []u16, seed: u64, levels: u32) void {
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    for (buf) |*w| w.* = word(@as(f32, @floatFromInt(r.uintLessThan(u32, levels))) * 0.375 - 3.0);
}

/// Penalty entries over distinct slots, each finite parameter set, including exact bfloat rounding ties.
fn penaltyCase(buf: []u16, entries: []coupled.PenaltyEntry, vocab: u32, seed: u64) void {
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    for (buf) |*w| w.* = word((r.float(f32) - 0.5) * 16.0);
    const special = [_]u16{ 0x7f81, 0xffc1, 0xff80, 0x7f80, 0x3f80, 0x3f80, 0x3f80, 0x4001, 0x0001, 0x8000 };
    for (entries, 0..) |*e, i| {
        const slot: u32 = @intCast(i * 7 % buf.len);
        e.* = .{
            .row = slot / vocab,
            .tok = slot % vocab,
            .count = r.uintLessThan(u32, 9),
            .presence = (r.float(f32) - 0.25) * 2.0,
            .frequency = r.float(f32) * 0.75,
            .repetition = if (r.boolean()) 1.0 else 1.0 + r.float(f32),
        };
        if (i < special.len) buf[slot] = special[i];
    }
    // 1.0 - 2^-9 is a bfloat tie whose lower neighbour is odd: nearest-even rounds up, truncation down
    entries[4] = .{ .row = entries[4].row, .tok = entries[4].tok, .count = 0, .presence = 1.0 / 512.0 };
    entries[5] = .{ .row = entries[5].row, .tok = entries[5].tok, .count = 4, .frequency = 1.0 / 2048.0 };
    // 1 - presence is an f32 tie and then a bfloat tie: (x - p) - f*c and x - (p + f*c) round to different words
    const p6 = 0x1p-9 + 0x1p-25;
    entries[6] = .{ .row = entries[6].row, .tok = entries[6].tok, .count = 1, .presence = p6, .frequency = 0x1p-26 };
    const r7: f32 = @bitCast(@as(u32, 0x3fee70bf));
    entries[7] = .{ .row = entries[7].row, .tok = entries[7].tok, .count = 0, .repetition = r7 };
}

fn penaltyMismatches(v: c_int) !usize {
    const vocab: u32 = 300;
    const buf = try a.alloc(u16, 3 * vocab);
    defer a.free(buf);
    const want = try a.alloc(u16, buf.len);
    defer a.free(want);
    var entries: [96]coupled.PenaltyEntry = undefined;
    var bad: usize = 0;
    for (0..6) |seed| {
        penaltyCase(buf, &entries, vocab, 0x51ed + seed);
        @memcpy(want, buf);
        coupled.applyPenaltiesBf16(want, vocab, &entries);
        // 37 threads past the entry count check the kernel's own bound
        try t.expectEqual(@as(c_int, 0), tf_q4cv_penalties(v, buf.ptr, &entries, vocab, entries.len, entries.len + 37));
        for (buf, want) |g, w| bad += @intFromBool(g != w);
    }
    return bad;
}

fn groupSumMismatches(v: c_int) !usize {
    var lanes: [coupled.tg_size]f32 = @splat(0.0);
    var out: [coupled.tg_size]f32 = undefined;
    var bad: usize = 0;
    var rng = std.Random.DefaultPrng.init(0x9a11);
    for (0..4) |round| {
        // round 0: 2^24 then seven 1.0 simdgroup totals, where any other order rounds to another float
        for (&lanes, 0..) |*x, i| {
            const scale = std.math.pow(f32, 10.0, @floatFromInt(i % 9));
            const spike: f32 = if (i == 0) 16777216.0 else if (i % 32 == 0) 1.0 else 0.0;
            x.* = if (round == 0) spike else (rng.random().float(f32) - 0.5) * scale;
        }
        try t.expectEqual(@as(c_int, 0), tf_q4cv_group_sum(v, &lanes, &out));
        const want: u32 = @bitCast(coupled.fixedGroupSum(&lanes));
        for (out) |x| bad += @intFromBool(@as(u32, @bitCast(x)) != want);
    }
    return bad;
}

const Row = struct { vocab: u32, seed: u64, levels: u32, cfg: coupled.RowParams };

fn rule(seed: u64, pos: u32, temperature: f64, top_k: u32, top_p: f64, min_p: f64) coupled.RowParams {
    return coupled.RowParams.fromRule(seed, 0x77, pos, temperature, top_k, top_p, min_p);
}

/// Rows across vocab sizes, tie densities and every mask: top-k inside ties, nucleus past 256, min-p, greedy.
const rows = [_]Row{
    .{ .vocab = 320, .seed = 1, .levels = 6, .cfg = rule(11, 5, 0.8, 16, 0.9, 0.05) },
    .{ .vocab = 320, .seed = 2, .levels = 3, .cfg = rule(12, 6, 1.0, 40, 1.0, 0.0) },
    .{ .vocab = 320, .seed = 3, .levels = 64, .cfg = rule(13, 7, 1.3, 0, 0.999, 0.0) },
    .{ .vocab = 320, .seed = 4, .levels = 2, .cfg = rule(14, 8, 0.7, 255, 0.5, 0.0) },
    .{ .vocab = 1000, .seed = 5, .levels = 9, .cfg = rule(15, 9, 0.9, 300, 0.97, 0.01) },
    .{ .vocab = 1000, .seed = 6, .levels = 1000, .cfg = rule(16, 10, 1.1, 0, 0.6, 0.0) },
    .{ .vocab = 64, .seed = 7, .levels = 4, .cfg = rule(17, 11, 0.5, 8, 0.8, 0.0) },
    .{ .vocab = 64, .seed = 8, .levels = 5, .cfg = rule(18, 12, 0.0, 0, 1.0, 0.0) },
};

/// The kernel's sort-free masks against a sorted oracle: Q4Top fields, the top-k mark and the top-p cut.
fn maskMismatches(v: c_int, buf: []const u16, cfg: coupled.RowParams) !usize {
    const vocab: u32 = @intCast(buf.len);
    var m: f32 = -std.math.inf(f32);
    for (buf) |w| m = @max(m, coupled.bf16ToF32(w) * cfg.inv_t);
    const want = try coupled.cutsOracle(a, buf, cfg, m);
    var bad: usize = 0;
    const sorted = try a.alloc(u32, buf.len);
    defer a.free(sorted);
    for (sorted, 0..) |*s, i| s.* = @intCast(i);
    const Order = struct {
        b: []const u16,
        inv_t: f32,
        fn before(o: @This(), x: u32, y: u32) bool {
            const kx = coupled.orderKey(coupled.bf16ToF32(o.b[x]) * o.inv_t);
            const ky = coupled.orderKey(coupled.bf16ToF32(o.b[y]) * o.inv_t);
            return kx > ky or (kx == ky and x < y);
        }
    };
    std.mem.sort(u32, sorted, Order{ .b = buf, .inv_t = cfg.inv_t }, Order.before);
    const key = struct {
        fn of(b: []const u16, inv_t: f32, i: u32) u32 {
            return coupled.orderKey(coupled.bf16ToF32(b[i]) * inv_t);
        }
    };
    for ([_]u32{ 1, 5, 16, 255, 256, @min(300, vocab) }) |k| {
        if (k > vocab) continue;
        var got: [4]u32 = undefined;
        try t.expectEqual(@as(c_int, 0), tf_q4cv_top_keys(v, buf.ptr, vocab, cfg.inv_t, k, &got));
        const kk = key.of(buf, cfg.inv_t, sorted[k - 1]);
        var above: u32 = 0;
        var ties: u32 = 0;
        for (0..vocab) |i| {
            const ki = key.of(buf, cfg.inv_t, @intCast(i));
            above += @intFromBool(ki > kk);
            ties += @intFromBool(ki == kk);
        }
        const need = k - above;
        const idcut: u32 = if (ties > need) sorted[k - 1] else 0xFFFF_FFFF;
        bad += @intFromBool(!std.mem.eql(u32, &got, &.{ kk, above, need, idcut }));
    }
    if (cfg.top_p > 0.0 and cfg.top_p < 1.0) {
        var got: [4]u32 = undefined;
        const rc = tf_q4cv_cut(v, buf.ptr, vocab, cfg.inv_t, m, want.lo, cfg.top_p, cfg.top_k, &got);
        try t.expectEqual(@as(c_int, 0), rc);
        bad += @intFromBool(got[2] != want.cut.key or got[3] != want.cut.id);
    }
    return bad;
}

fn sampleMismatches(v: c_int, tg: c_uint, masks: bool) !usize {
    return sampleRows(v, tg, masks, &rows);
}

fn sampleRows(v: c_int, tg: c_uint, masks: bool, set: []const Row) !usize {
    var bad: usize = 0;
    for (set) |row| {
        const buf = try a.alloc(u16, row.vocab);
        defer a.free(buf);
        logits(buf, row.seed, row.levels);
        var got: [1]u32 = undefined;
        try t.expectEqual(@as(c_int, 0), tf_q4cv_sample(v, buf.ptr, &row.cfg, &got, row.vocab, 1, tg));
        bad += @intFromBool(got[0] != try coupled.sampleRowOracle(a, buf, row.cfg));
        if (masks and row.cfg.is_greedy == 0) bad += try maskMismatches(v, buf, row.cfg);
    }
    return bad;
}

fn acceptMismatches(v: c_int, tg: c_uint) !usize {
    const vocab: u32 = 50;
    const sampled = [_]u32{ 3, 4, 5, 6, 7, 3, 9, 9, 1, 2, 60, 4, 4, 4 };
    const drafts = [_]u32{ 3, 4, 5, 6, 3, 8, 1, 4 } ++ @as([16]u32, @splat(4));
    const wins = [_]coupled.VerifyWindow{
        .{ .row_offset = 0, .draft_offset = 0, .draft_count = 4 },
        .{ .row_offset = 5, .draft_offset = 4, .draft_count = 2 },
        .{ .row_offset = 8, .draft_offset = 6, .draft_count = 0 },
        .{ .row_offset = 9, .draft_offset = 6, .draft_count = 1 },
        .{ .row_offset = 11, .draft_offset = 7, .draft_count = 1 },
        .{ .row_offset = 0, .draft_offset = 8, .draft_count = 16 },
    };
    var got: [wins.len]coupled.VerifyResult = undefined;
    @memset(std.mem.sliceAsBytes(&got), 0xA5);
    try t.expectEqual(@as(c_int, 0), tf_q4cv_accept(v, &sampled, &drafts, &wins, &got, vocab, wins.len, tg));
    var bad: usize = 0;
    for (wins, got) |w, g| {
        const rows_n = @min(w.draft_count + 1, sampled.len - w.row_offset);
        const mine = sampled[w.row_offset..][0..rows_n];
        const want = coupled.acceptWindowOracle(mine, drafts[w.draft_offset..][0..w.draft_count], vocab);
        bad += @intFromBool(!std.mem.eql(u8, std.mem.asBytes(&g), std.mem.asBytes(&want)));
    }
    return bad;
}

test "Qwen4 coupled verify contract: the three actual kernels match their oracles byte for byte" {
    sameMath();
    try t.expectEqual(@as(usize, 0), try penaltyMismatches(0));
    try t.expectEqual(@as(usize, 0), try groupSumMismatches(0));
    try t.expectEqual(@as(usize, 0), try sampleMismatches(0, coupled.tg_size, true));
    for ([_]c_uint{ 1, 32 }) |tg| try t.expectEqual(@as(usize, 0), try acceptMismatches(0, tg));
}

test "Qwen4 coupled verify contract: every planted fault in the Metal source is caught" {
    sameMath();
    for (faults.list, 1..) |f, i| {
        const v: c_int = @intCast(i);
        const sampled = try sampleMismatches(v, coupled.tg_size, true);
        const caught = try penaltyMismatches(v) + try groupSumMismatches(v) + sampled + try acceptMismatches(v, 32);
        if (caught == 0) std.debug.print("planted fault not caught: {s}\n", .{f.name});
        try t.expect(caught > 0);
    }
    const zero: Lanes = @splat(0);
    var out: Lanes = undefined;
    try t.expectEqual(@as(c_int, -1), tf_q4cv_group_sum(faults.variants, &zero, &out));
}

test "Qwen4 coupled verify contract: launch bounds are the declared ones, and other shapes are refused" {
    sameMath();
    try t.expectEqual(@as(?usize, 256), coupled.maxThreads(coupled.kernel_penalties));
    try t.expectEqual(@as(?usize, 256), coupled.maxThreads(coupled.kernel_sample));
    try t.expectEqual(@as(?usize, 32), coupled.maxThreads(coupled.kernel_accept));
    try t.expect(std.mem.indexOf(u8, coupled.source, "constant constexpr uint Q4_TG = 256u;") != null);
    // the sampler's strides assume a full 256-thread group: a smaller one reads unwritten slots and other tokens
    const plain = [_]Row{
        .{ .vocab = 320, .seed = 21, .levels = 1000, .cfg = rule(31, 1, 0.0, 0, 1.0, 0.0) },
        .{ .vocab = 320, .seed = 22, .levels = 1000, .cfg = rule(32, 2, 1.0, 0, 1.0, 0.0) },
        .{ .vocab = 1000, .seed = 23, .levels = 1000, .cfg = rule(33, 3, 0.0, 0, 1.0, 0.0) },
    };
    try t.expectEqual(@as(usize, 0), try sampleRows(0, coupled.tg_size, false, &plain));
    for ([_]c_uint{ 128, 224 }) |tg| try t.expect(try sampleRows(0, tg, false, &plain) > 0);
    const ok = [_]coupled.Launch{
        .{ .kernel = coupled.kernel_penalties, .groups = false, .grid = .{ 9, 1, 1 }, .tg = .{ 256, 1, 1 } },
        .{ .kernel = coupled.kernel_sample, .groups = true, .grid = .{ 9, 1, 1 }, .tg = .{ 256, 1, 1 } },
        .{ .kernel = coupled.kernel_accept, .groups = true, .grid = .{ 9, 1, 1 }, .tg = .{ 32, 1, 1 } },
    };
    for (ok) |l| try coupled.checkLaunch(l, 9);
    const refused = [_]coupled.Launch{
        .{ .kernel = coupled.kernel_penalties, .groups = false, .grid = .{ 9, 1, 1 }, .tg = .{ 512, 1, 1 } },
        .{ .kernel = coupled.kernel_penalties, .groups = true, .grid = .{ 9, 1, 1 }, .tg = .{ 256, 1, 1 } },
        .{ .kernel = coupled.kernel_sample, .groups = true, .grid = .{ 9, 1, 1 }, .tg = .{ 128, 1, 1 } },
        .{ .kernel = coupled.kernel_sample, .groups = true, .grid = .{ 8, 1, 1 }, .tg = .{ 256, 1, 1 } },
        .{ .kernel = coupled.kernel_sample, .groups = false, .grid = .{ 9, 1, 1 }, .tg = .{ 256, 1, 1 } },
        .{ .kernel = coupled.kernel_accept, .groups = true, .grid = .{ 9, 1, 1 }, .tg = .{ 64, 1, 1 } },
        .{ .kernel = coupled.kernel_accept, .groups = true, .grid = .{ 9, 2, 1 }, .tg = .{ 32, 1, 1 } },
        .{ .kernel = "tf_sample_full", .groups = true, .grid = .{ 9, 1, 1 }, .tg = .{ 32, 1, 1 } },
    };
    for (refused) |l| try t.expectError(error.Qwen4CoupledLaunch, coupled.checkLaunch(l, 9));
}

test "Qwen4 coupled verify contract: the opt-in path adds 148 B per row and nothing when off" {
    const draw = @import("metal_draw.zig");
    try t.expectEqual(@as(usize, 148), coupled.row_bytes);
    for ([_]usize{ 1, 16, 128 }) |n| {
        const off = try draw.drawBytes(151_936, n, 8);
        try t.expectEqual(off, try draw.drawBytesWith(151_936, n, 8, false));
        try t.expectEqual(off + 148 * n, try draw.drawBytesWith(151_936, n, 8, true));
    }
    const full = try draw.drawBytesWith(151_936, 128, 8, true);
    try t.expectEqual(@as(usize, 18_944), full - try draw.drawBytes(151_936, 128, 8));
    try t.expectEqual(@as(usize, 4 * (128 * (1 + 4748) + 128 + 8)), try draw.drawBytes(151_936, 128, 8));
}
