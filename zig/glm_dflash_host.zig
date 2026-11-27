//! DFlash allocation boundaries and the production loader's partial owner, without a GPU.
const std = @import("std");
const glm = @import("glm");
const registry = @import("core").contract.registry;
const cuda = @import("cuda");
const t = std.testing;

test "glm dflash: gather and read fit for every supported rank count" {
    for (1..17) |world| for ([_]usize{ 1, 8, glm.dflash.MAX_M }) |rows| {
        const n = glm.dflash_candidates.Layout.init(world, rows, glm.dflash.CW);
        const gathered = world * rows * glm.dflash.CW;
        try t.expect(gathered <= n.device);
        try t.expect(n.read <= n.host);
        try t.expectEqual(gathered, n.read);
    };
}

test "glm dflash: the raw scratch holds every 4-bit linear's words, scales and biases at every rank count" {
    const df = glm.dflash;
    var short: usize = 0;
    for (1..17) |world| for ([_]bool{ false, true }) |wide| {
        const ff = df.mlpSplit(world, wide).ff;
        // dflash_load's 4-bit linears, rows by columns: qkv, kv, o, gate and up, the kernel projections, fc
        const linears = [_][2]usize{ .{ df.QKV, df.D }, .{ 2 * df.KVW, df.D }, .{ df.D, df.D }, .{ 2 * ff, df.D }, .{ df.KVW, df.D }, .{ df.D, 5 * df.D } };
        for (linears) |shape| {
            const nk = shape[0] * shape[1];
            const need = std.mem.alignForward(usize, nk / 2, 256) + std.mem.alignForward(usize, nk / 32, 256) + nk / 32;
            if (need <= df.rawBytes(4, world, wide)) continue;
            std.debug.print("world {d}: a {d}x{d} linear needs {d} raw bytes, the scratch has {d}\n", .{ world, shape[0], shape[1], need, df.rawBytes(4, world, wide) });
            short += 1;
        }
    };
    try t.expectEqual(@as(usize, 0), short);
}

test "glm dflash: the MLP splits at two ranks as on main; three or more only with TF_ROCE=1" {
    const df = glm.dflash;
    const whole: df.MlpSplit = .{ .split = false, .ff = df.FF };
    try t.expectEqual(whole, df.mlpSplit(1, true));
    try t.expectEqual(df.MlpSplit{ .split = true, .ff = df.FF / 2 }, df.mlpSplit(2, false)); // 6144: main's split, no opt-in
    try t.expectEqual(df.MlpSplit{ .split = true, .ff = df.FF / 2 }, df.mlpSplit(2, true));
    for ([_]usize{ 3, 4, 6, 8 }) |world| try t.expectEqual(whole, df.mlpSplit(world, false)); // main's whole MLP on every rank
    try t.expectEqual(df.MlpSplit{ .split = true, .ff = df.FF / 4 }, df.mlpSplit(4, true)); // 3072 on four Sparks
    try t.expectEqual(df.MlpSplit{ .split = true, .ff = 4096 }, df.mlpSplit(3, true));
    try t.expectEqual(whole, df.mlpSplit(5, true)); // 12288 / 5 is no share
    try t.expectEqual(whole, df.mlpSplit(7, true));
    for (1..17) |world| for ([_]bool{ false, true }) |wide| {
        const m = df.mlpSplit(world, wide);
        try t.expect(m.ff % 256 == 0); // the q4 pack's rows, glm_mm's K tiles and df_swiglu's columns all fit
        if (m.split) {
            try t.expectEqual(df.FF, m.ff * world); // the shares are the whole width
            for (0..world) |rank| try t.expect(rank * m.ff + m.ff <= df.FF); // every rank's slice lies inside
        } else try t.expectEqual(df.FF, m.ff);
    };
}

const Resources = struct {
    pred: []u16 = &.{},
    succ: []u16 = &.{},
    scratch: []u8 = &.{},
    h_cpos: []i64 = &.{},
    h_crings: []u64 = &.{},
    cand: []i32 = &.{},
    gh: []f32 = &.{},
};
const Ops = struct {
    g: std.mem.Allocator,
    fail_read: ?usize = null,
    pub fn readBook(o: *Ops, i: usize, dst: []u16) !void {
        if (o.fail_read == i) return error.BadBook;
        @memset(dst, 7);
    }
    pub fn scratch(o: *Ops, r: *Resources) !void {
        r.scratch = try o.g.alloc(u8, 64);
    }
    pub fn freeScratch(o: *Ops, r: *Resources) void {
        o.g.free(r.scratch);
    }
};
fn release(g: std.mem.Allocator, r: Resources) void {
    g.free(r.pred);
    g.free(r.succ);
    g.free(r.scratch);
    g.free(r.h_cpos);
    g.free(r.h_crings);
    g.free(r.cand);
    g.free(r.gh);
}
fn attempt(fail_index: usize, fail_read: ?usize) !void {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var f = std.testing.FailingAllocator.init(arena.allocator(), .{ .fail_index = fail_index });
    const g = f.allocator();
    var r: Resources = .{};
    var o: Ops = .{ .g = g, .fail_read = fail_read };
    if (glm.dflash_load_owner.acquire(g, &r, &o, Ops, .{ .book = 16, .ctx = 8, .cand = 32, .hidden = 16 })) |_| {
        try t.expect(fail_index >= 7 and fail_read == null);
        try t.expect(f.allocated_bytes > f.freed_bytes);
        release(g, r);
    } else |err| {
        try t.expect(err == error.OutOfMemory or err == error.BadBook);
    }
    try t.expectEqual(f.allocated_bytes, f.freed_bytes);
}

test "glm dflash: every allocation failure releases earlier tail resources" {
    for (0..8) |i| try attempt(i, null);
}

test "glm dflash: either book read failure releases its allocated storage" {
    try attempt(99, 0);
    try attempt(99, 1);
}

test "glm dflash: every loaded symbol has a measured launch record" {
    inline for (@typeInfo(glm.dflash.Kernels).@"struct".field_names) |name| {
        const symbol = "df_" ++ name;
        var found = false;
        for (registry.all_cuda) |r| if (std.mem.eql(u8, symbol, r.launch.symbol)) {
            found = true;
            try t.expectEqualStrings("glm_dflash", r.launch.image);
            for (r.usage) |u| try t.expect(u.regs > 0);
        };
        try t.expect(found);
    }
}

// ---- the keyed draft pick, the chance temperature and the chain cut by stream count ----

const dfl = glm.dflash;
const draw = glm.dflash_draw;
const lanes = @import("lanes");
const Sampling = lanes.sampling.Sampling;
const Req = dfl.Req;

/// One stream's selector fixture: seven rows of sixteen candidates, and a codebook that is zero unless asked for.
const Fixture = struct {
    g: std.mem.Allocator,
    book: []u16,
    gh: []f32,
    cand: []i32,
    dr: dfl.Drafter,

    fn init(g: std.mem.Allocator, codebook: bool) !*Fixture {
        const f = try g.create(Fixture);
        f.* = .{ .g = g, .book = try g.alloc(u16, dfl.VOCAB * dfl.RANK), .gh = try g.alloc(f32, dfl.BLOCK * dfl.RANK), .cand = try g.alloc(i32, dfl.BLOCK * dfl.CW), .dr = undefined };
        @memset(f.book, 0);
        @memset(f.gh, 0);
        if (codebook) {
            // lane 0 only: a token's entry is a small multiple of a quarter, so a row's codebook term moves its winner
            for (0..dfl.VOCAB) |x| f.book[x * dfl.RANK] = bf16(@as(f32, @floatFromInt(@as(i32, @intCast(x * 7 % 13)) - 6)) * 0.5);
            for (0..dfl.BLOCK) |r| f.gh[r * dfl.RANK] = 1;
        }
        for (0..dfl.BLOCK) |r| {
            const blk = f.cand[r * dfl.CW ..][0..dfl.CW];
            for (0..dfl.TOPK) |j| {
                blk[j] = @intCast((r * 4099 + j * 9973 + 11) % dfl.VOCAB);
                // scores 2.4 apart from the top by 0.25 a step, bent so no two rows share an order
                blk[dfl.TOPK + j] = @bitCast(@as(f32, 3.0) - 0.25 * @as(f32, @floatFromInt(j)) + 0.07 * @as(f32, @floatFromInt((j * r) % 5)));
            }
        }
        f.dr = undefined;
        f.dr.world = 1;
        f.dr.temp = 1.0;
        f.dr.knobs = .{};
        f.dr.cand = f.cand;
        f.dr.gh = f.gh;
        f.dr.pred = f.book;
        f.dr.succ = f.book;
        return f;
    }

    fn deinit(f: *Fixture) void {
        const g = f.g;
        g.free(f.book);
        g.free(f.gh);
        g.free(f.cand);
        g.destroy(f);
    }

    fn score(f: *const Fixture, r: usize, j: usize) f32 {
        return @bitCast(f.cand[r * dfl.CW + dfl.TOPK + j]);
    }
    fn id(f: *const Fixture, r: usize, j: usize) u32 {
        return @intCast(f.cand[r * dfl.CW + j]);
    }
};

fn bf16(x: f32) u16 {
    return @intCast(@as(u32, @bitCast(x)) >> 16);
}

const Drafts = struct { out: [dfl.BLOCK - 1]u32, probs: [dfl.BLOCK - 1]f64 };

fn pick(f: *Fixture, pos: i64, sampling: ?Sampling) Drafts {
    var d: Drafts = undefined;
    glm.dflash_select.select(&f.dr, 0, dfl.BLOCK, .{ .slot = 0, .pos = pos, .n = 0, .anchor = 5, .out = &d.out, .probs = &d.probs, .sampling = sampling });
    return d;
}

/// main's selector before the knobs: greedy, the codebook term at weight 1, the chance at the selector's temperature.
fn mainSelect(dr: *const dfl.Drafter, i: usize, q: Req) Drafts {
    var d: Drafts = undefined;
    var prev: usize = q.anchor;
    for (1..dfl.BLOCK) |row| {
        const r = i * dfl.BLOCK + row;
        const blk = dr.cand[r * dfl.CW ..][0..dfl.CW];
        const g = dr.gh[r * dfl.RANK ..][0..dfl.RANK];
        const P = dr.pred[prev * dfl.RANK ..][0..dfl.RANK];
        var pg: [dfl.RANK]f32 = undefined;
        for (&pg, P, g) |*o, p, x| o.* = @as(f32, @bitCast(@as(u32, p) << 16)) * x;
        var best: usize = 0;
        var sc: [dfl.TOPK]f32 = undefined;
        for (0..dfl.TOPK) |m| {
            const Sc = dr.succ[@as(usize, @intCast(blk[m])) * dfl.RANK ..][0..dfl.RANK];
            var dot: f32 = 0;
            for (pg, Sc) |a, b| dot += a * @as(f32, @bitCast(@as(u32, b) << 16));
            sc[m] = @as(f32, @bitCast(blk[dfl.TOPK + m])) + dot;
            if (sc[m] > sc[best]) best = m;
        }
        var z: f64 = 0;
        for (sc[0..dfl.TOPK]) |x| z += @exp(@as(f64, x - sc[best]) / dr.temp);
        d.out[row - 1] = @intCast(blk[best]);
        d.probs[row - 1] = 1.0 / z;
        prev = @intCast(blk[best]);
    }
    return d;
}

fn expectSame(a: Drafts, b: Drafts) !void {
    try t.expectEqualSlices(u32, &a.out, &b.out);
    for (a.probs, b.probs) |x, y| try t.expectEqual(@as(u64, @bitCast(x)), @as(u64, @bitCast(y)));
}

/// The test's own Gumbel: -ln(-ln u) from the sampler's published, clamped uniform.
fn gumbelOf(seed: u64, position: u32, id: u32) f64 {
    const u: f64 = lanes.gpu_full.raceUniform(seed, position, id);
    return -@log(-@log(u));
}

/// The largest `score / T + w * g` among row `r`'s candidates, the earliest on a tie; positions from `landing`.
fn oraclePick(f: *const Fixture, r: usize, seed: u64, temp: f64, w: f64, position: u32) usize {
    var best: usize = 0;
    var top: f64 = undefined;
    for (0..dfl.TOPK) |j| {
        const key = @as(f64, f.score(r, j)) / @max(temp, 1e-6) + w * gumbelOf(seed, position, f.id(r, j));
        if (j == 0 or key > top) {
            top = key;
            best = j;
        }
    }
    return best;
}

const sampled: Sampling = .{ .seed = 7, .temperature = 1.0 };

test "glm dflash: every knob unset, the picks and chances are main's bit for bit, greedy and sampled" {
    for ([_]bool{ false, true }) |codebook| {
        const f = try Fixture.init(t.allocator, codebook);
        defer f.deinit();
        for ([_]?Sampling{ null, sampled, .{ .seed = 99, .temperature = 0.6 } }) |s| for (0..24) |p| {
            const want = mainSelect(&f.dr, 0, .{ .slot = 0, .pos = @intCast(p), .n = 0, .anchor = 5 });
            try expectSame(want, pick(f, @intCast(p), s));
        };
    }
}

test "glm dflash: the greatest weight leaves an unsampled stream, a temperature of 0 and a negative one on main's picks" {
    const f = try Fixture.init(t.allocator, true);
    defer f.deinit();
    f.dr.knobs.noise = 1e300;
    for ([_]?Sampling{ null, .{ .seed = 7, .temperature = 0 }, .{ .seed = 7, .temperature = -1.5 } }) |s| for (0..12) |p| {
        try expectSame(mainSelect(&f.dr, 0, .{ .slot = 0, .pos = @intCast(p), .n = 0, .anchor = 5 }), pick(f, @intCast(p), s));
    };
}

test "glm dflash: a weight of 0 on a sampled stream is main's pick" {
    const f = try Fixture.init(t.allocator, true);
    defer f.deinit();
    f.dr.knobs.noise = 0;
    for (0..12) |p| try expectSame(mainSelect(&f.dr, 0, .{ .slot = 0, .pos = @intCast(p), .n = 0, .anchor = 5 }), pick(f, @intCast(p), sampled));
}

test "glm dflash: the keyed pick is the largest of score over T plus the weight times the sampler's Gumbel, at each token's own position" {
    const f = try Fixture.init(t.allocator, false); // no codebook: a row's score is its logit, so rows are independent
    defer f.deinit();
    var overturned: usize = 0;
    var checked: usize = 0;
    for ([_]f64{ 1.0, 0.7, 1e-9 }) |temp| for ([_]f64{ 1.0, 2.5 }) |w| {
        f.dr.knobs.noise = w;
        for (0..30) |p| {
            const s: Sampling = .{ .seed = 7 + p, .temperature = temp };
            const d = pick(f, @intCast(p), s);
            for (1..dfl.BLOCK) |row| {
                const want = oraclePick(f, row, s.seed, temp, w, @intCast(p + row));
                try t.expectEqual(f.id(row, want), d.out[row - 1]);
                overturned += @intFromBool(want != 0);
                checked += 1;
            }
        }
    };
    try t.expect(checked > 0);
    try t.expect(overturned > 0); // not vacuous: the draw beat the greedy winner somewhere
}

test "glm dflash: a block at landing position p draws at p, p + 1, ... and not at the next positions" {
    const f = try Fixture.init(t.allocator, false);
    defer f.deinit();
    f.dr.knobs.noise = 1;
    var shifted_differs = false;
    for (0..40) |p| {
        const d = pick(f, @intCast(p), sampled); // pos is the cache length: the first draft lands at p + 1
        for (1..dfl.BLOCK) |row| {
            const here = oraclePick(f, row, sampled.seed, 1.0, 1.0, @intCast(p + row));
            const next = oraclePick(f, row, sampled.seed, 1.0, 1.0, @intCast(p + row + 1));
            try t.expectEqual(f.id(row, here), d.out[row - 1]);
            shifted_differs = shifted_differs or here != next;
        }
    }
    try t.expect(shifted_differs);
}

test "glm dflash: EDGE 1 is main's pick and chance, EDGE 0 drops the codebook term" {
    const f = try Fixture.init(t.allocator, true);
    defer f.deinit();
    f.dr.knobs.edge = 1;
    try expectSame(mainSelect(&f.dr, 0, .{ .slot = 0, .pos = 3, .n = 0, .anchor = 5 }), pick(f, 3, null));
    f.dr.knobs.edge = 0;
    const d = pick(f, 3, null);
    var moved = false;
    for (1..dfl.BLOCK) |row| {
        var best: usize = 0;
        for (0..dfl.TOPK) |j| if (f.score(row, j) > f.score(row, best)) {
            best = j;
        };
        try t.expectEqual(f.id(row, best), d.out[row - 1]);
        f.dr.knobs.edge = 1;
        moved = moved or pick(f, 3, null).out[row - 1] != d.out[row - 1];
        f.dr.knobs.edge = 0;
    }
    try t.expect(moved); // the term does decide a pick at weight 1, so the zero is not vacuous
}

fn softmaxAt(xs: []const f64, at: usize, temp: f64) f64 {
    var z: f64 = 0;
    for (xs) |x| z += @exp((x - xs[at]) / temp);
    return 1.0 / z;
}

test "glm dflash: BETA alone rescales the chance temperature; with the keyed pick the chance carries the draw" {
    const f = try Fixture.init(t.allocator, false);
    defer f.deinit();
    // BETA alone: the greedy pick, the chance softmax(score / beta)
    f.dr.knobs.beta = 2;
    const alone = pick(f, 4, sampled);
    const greedy = mainSelect(&f.dr, 0, .{ .slot = 0, .pos = 4, .n = 0, .anchor = 5 });
    try t.expectEqualSlices(u32, &greedy.out, &alone.out);
    for (1..dfl.BLOCK) |row| {
        var xs: [dfl.TOPK]f64 = undefined;
        for (&xs, 0..) |*x, j| x.* = f.score(row, j);
        var top: usize = 0;
        for (0..dfl.TOPK) |j| if (f.score(row, j) > f.score(row, top)) {
            top = j;
        };
        try t.expectApproxEqRel(softmaxAt(&xs, top, 2.0), alone.probs[row - 1], 1e-6); // main's f32 differences
    }
    // the measured configuration: T = 1, BETA = 2, weight 1: softmax((score + g) / 2)
    f.dr.knobs.noise = 1;
    const keyed = pick(f, 4, sampled);
    for (1..dfl.BLOCK) |row| {
        const won = oraclePick(f, row, sampled.seed, 1.0, 1.0, @intCast(4 + row));
        var xs: [dfl.TOPK]f64 = undefined;
        for (&xs, 0..) |*x, j| x.* = @as(f64, f.score(row, j)) + gumbelOf(sampled.seed, @intCast(4 + row), f.id(row, j));
        try t.expectEqual(f.id(row, won), keyed.out[row - 1]);
        try t.expectApproxEqRel(softmaxAt(&xs, won, 2.0), keyed.probs[row - 1], 1e-12);
        try t.expect(keyed.probs[row - 1] > 0 and keyed.probs[row - 1] <= 1);
    }
    // the keyed pick without BETA: softmax(score / T), no draw, at the stream's temperature
    f.dr.knobs.beta = null;
    const cold: Sampling = .{ .seed = 7, .temperature = 0.5 };
    const plain = pick(f, 4, cold);
    for (1..dfl.BLOCK) |row| {
        const won = oraclePick(f, row, cold.seed, 0.5, 1.0, @intCast(4 + row));
        var xs: [dfl.TOPK]f64 = undefined;
        for (&xs, 0..) |*x, j| x.* = @as(f64, f.score(row, j)) / 0.5;
        try t.expectApproxEqRel(softmaxAt(&xs, won, 1.0), plain.probs[row - 1], 1e-12);
    }
}

test "glm dflash: an empty candidate row keeps the anchor at chance 0 and draws nothing" {
    const f = try Fixture.init(t.allocator, false);
    defer f.deinit();
    f.dr.knobs.noise = 1;
    for (f.cand[3 * dfl.CW ..][0..dfl.TOPK]) |*c| c.* = 0x7fffffff;
    const d = pick(f, 9, sampled);
    for (3..dfl.BLOCK) |row| {
        try t.expectEqual(d.out[1], d.out[row - 1]); // the last pick repeated
        try t.expectEqual(@as(f64, 0), d.probs[row - 1]);
    }
}

test "glm dflash: CUTS accepts streams:cut pairs and refuses everything else, naming nothing it clamps" {
    var out: [draw.max_cuts]draw.Cut = undefined;
    try t.expectEqual(@as(usize, 1), try draw.parseCuts("1:0.3", &out));
    try t.expectEqual(@as(u32, 1), out[0].streams);
    try t.expectEqual(@as(f64, 0.3), out[0].cut);
    try t.expectEqual(@as(usize, 3), try draw.parseCuts(" 1 : 0.3 , 4:0.5 ,8 :1", &out));
    try t.expectEqual(@as(u32, 8), out[2].streams);
    try t.expectEqual(@as(f64, 1), out[2].cut);
    try t.expectEqual(@as(usize, 1), try draw.parseCuts("2:0", &out));
    var sixteen: [16 * 8]u8 = undefined;
    var w = std.Io.Writer.fixed(&sixteen);
    for (1..17) |i| try w.print("{d}:0.5{s}", .{ i, if (i == 16) "" else "," });
    try t.expectEqual(@as(usize, 16), try draw.parseCuts(w.buffered(), &out));
    for ([_][]const u8{ "", " ", ",", "1:0.3,", "1", "1:", ":0.3", "0:0.3", "-1:0.3", "1.5:0.3", "1:-0.1", "1:1.01", "1:nan", "1:inf", "1:abc", "a:0.3", "1:0.3,1:0.4", "1:0.3:0.4", "1:0.3 2:0.4", "1:0.3,2:0.4,3:0.5,4:0.5,5:0.5,6:0.5,7:0.5,8:0.5,9:0.5,10:0.5,11:0.5,12:0.5,13:0.5,14:0.5,15:0.5,16:0.5,17:0.5" }) |bad|
        try t.expectError(error.InvalidEnvironment, draw.parseCuts(bad, &out));
    // the knobs' own text checks: the shape at startup, the pairs at load
    try t.expectError(error.InvalidEnvironment, draw.Knobs.parse(null, null, null, "1:abc")); // the right shape, a bad pair
    try t.expectError(error.InvalidEnvironment, draw.Knobs.parse(null, null, null, "1-0.3"));
    try t.expectError(error.InvalidEnvironment, draw.Knobs.parse(null, null, null, ""));
    try t.expectError(error.InvalidEnvironment, draw.Knobs.parse("-0.1", null, null, null));
    try t.expectError(error.InvalidEnvironment, draw.Knobs.parse("nan", null, null, null));
    try t.expectError(error.InvalidEnvironment, draw.Knobs.parse(null, null, "0", null));
    try t.expectError(error.InvalidEnvironment, draw.Knobs.parse(null, null, "-2", null));
    try t.expectError(error.InvalidEnvironment, draw.Knobs.parse(null, "inf", null, null));
    const k = try draw.Knobs.parse("1", "-0.5", "2", "1:0.3,4:0.5");
    try t.expectEqual(@as(f64, 1), k.noise);
    try t.expectEqual(@as(f64, -0.5), k.edge);
    try t.expectEqual(@as(?f64, 2), k.beta);
    const unset = try draw.Knobs.parse(null, null, null, null);
    try t.expectEqual(@as(f64, 0), unset.noise);
    try t.expectEqual(@as(f64, 1), unset.edge);
    try t.expectEqual(@as(?f64, null), unset.beta);
    try t.expectEqual(@as(f64, 0.7), unset.cutFor(5, 0.7));
}

test "glm dflash: the cut is the largest configured stream count not above the pass's, else TF_GLM_DRAFT_CONFIDENCE" {
    const k = try draw.Knobs.parse(null, null, null, "4:0.5, 1:0.3 ,2:0.4");
    try t.expectEqual(@as(f64, 0.3), k.cutFor(1, 0.7));
    try t.expectEqual(@as(f64, 0.4), k.cutFor(2, 0.7));
    try t.expectEqual(@as(f64, 0.4), k.cutFor(3, 0.7));
    try t.expectEqual(@as(f64, 0.5), k.cutFor(4, 0.7));
    try t.expectEqual(@as(f64, 0.5), k.cutFor(16, 0.7));
    const only4 = try draw.Knobs.parse(null, null, null, "4:0.5");
    try t.expectEqual(@as(f64, 0.7), only4.cutFor(3, 0.7)); // none at most 3
    try t.expectEqual(@as(f64, 0.5), only4.cutFor(4, 0.7));
}

/// The held set by the spec's words: the running product reaches the cut; a drop or a zero chance restarts it at 0.
fn heldAt(chances: []const f64, cut: f64, held: []bool) void {
    var product: f64 = 1;
    for (chances, 0..) |c, j| {
        product *= c;
        held[j] = j == 0 or product >= cut;
        if (!held[j] or c == 0) product = 0;
    }
}

test "glm dflash: the chain holds the first draft and each later one whose running product reaches the cut" {
    const cases = [_][7]f64{
        .{ 0.9, 0.9, 0.9, 0.5, 0.9, 0.9, 0.9 },
        .{ 0.2, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9 },
        .{ 1, 1, 1, 1, 1, 1, 1 },
        .{ 0.6, 0.0, 0.9, 0.9, 0.9, 0.9, 0.9 },
        .{ 0.99, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7 },
    };
    for (cases) |base| for ([_]f64{ 0, 0.15, 0.3, 0.5, 0.7, 0.9, 1 }) |cut| {
        var c = base;
        draw.holdChain(&c, cut);
        var want: [7]bool = undefined;
        heldAt(&base, cut, &want);
        for (c, base, want) |got, before, keep| {
            try t.expect(got >= 0 and got <= 1);
            if (keep) try t.expectEqual(before, got) else try t.expectEqual(@as(f64, 0), got);
        }
        try t.expect(c[0] == base[0]); // the first draft is always held
    };
    var all = [_]f64{ 0.9, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5 };
    draw.holdChain(&all, 0);
    try t.expectEqualSlices(f64, &.{ 0.9, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5 }, &all); // cut 0 drops nothing
    var one = [_]f64{ 0.9, 0.99, 1, 1, 1, 1, 1 };
    draw.holdChain(&one, 1);
    try t.expectEqualSlices(f64, &.{ 0.9, 0, 0, 0, 0, 0, 0 }, &one); // cut 1 holds only the first where a later chance is below 1
}

test "glm dflash: the draft's uniform is the sampler's, bit for bit, and its Gumbel is finite at the clamped top value" {
    const triples = [_][3]u64{ .{ 7, 1, 0 }, .{ 7, 1, 154879 }, .{ 123456789, 5, 77 }, .{ 0, 0, 0 }, .{ 0x7fff_ffff_ffff_ffff, 4_000_000, 154000 }, .{ 7, 2_147_483_000, 12 } };
    for (triples) |tr| {
        const k: draw.Keyed = .{ .seed = tr[0], .temp = 1, .weight = 1 };
        const u = lanes.gpu_full.raceUniform(tr[0], @intCast(tr[1]), @intCast(tr[2]));
        try t.expectEqual(@as(u32, @bitCast(u)), @as(u32, @bitCast(@min(lanes.gpu_rule.uniform24(tr[0], @intCast(tr[1]), @intCast(tr[2])), @as(f32, @bitCast(@as(u32, 0x3F7F_FFFF)))))));
        const g = k.gumbel(@intCast(tr[1]), @intCast(tr[2]));
        try t.expect(std.math.isFinite(g));
        try t.expectEqual(-@log(-@log(@as(f64, u))), g);
    }
    // a draw whose 24 top bits are all ones rounds to 1.0 unclamped: found by search, its draft key stays finite
    const top = topValue();
    try t.expectEqual(@as(f32, 1.0), lanes.gpu_rule.uniform24(top[0], top[1], top[2]));
    const clamped = lanes.gpu_full.raceUniform(top[0], top[1], top[2]);
    try t.expect(clamped < 1.0);
    const k: draw.Keyed = .{ .seed = top[0], .temp = 1, .weight = 1 };
    try t.expect(std.math.isFinite(k.gumbel(top[1], top[2])));
}

/// A (seed, position, id) whose 24 top key bits are all ones: found by search, its unclamped uniform rounds to 1.0.
fn topValue() [3]u32 {
    return .{ 7, 1, 2449117 };
}

const Readback = struct {
    syncs: usize,
    copies: usize,
    cand: [8]i32,
    gh: [4]f32,
    operations: [4]Operation,
    operation_count: usize,
};

const Operation = enum { candidate_wait, candidate_copy, hidden_wait, hidden_copy };

const Recording = struct {
    var bytes: [256]u8 = undefined;
    var syncs: usize = 0;
    var copies: usize = 0;
    var operations: [4]Operation = undefined;
    var operation_count: usize = 0;
    var ready_to_read: bool = false;
    fn append(op: Operation) bool {
        if (operation_count == operations.len) return false;
        operations[operation_count] = op;
        operation_count += 1;
        return true;
    }
    fn wait(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        if (!append(if (syncs == 0) .candidate_wait else .hidden_wait)) return 1;
        syncs += 1;
        ready_to_read = true;
        return cuda.abi.success;
    }
    fn get(dst: ?*anyopaque, src: u64, n: usize) callconv(.c) cuda.abi.Result {
        if (!ready_to_read) return 1;
        if (!append(if (copies == 0) .candidate_copy else .hidden_copy)) return 1;
        const out: [*]u8 = @ptrCast(dst.?);
        const in: [*]const u8 = @ptrFromInt(src);
        @memcpy(out[0..n], in[0..n]);
        copies += 1;
        return cuda.abi.success;
    }
    fn errorText(_: cuda.abi.Result, out: *?[*:0]const u8) callconv(.c) cuda.abi.Result {
        out.* = "DFlash2 read before producer wait";
        return cuda.abi.success;
    }
    fn device(out: *cuda.abi.Device) callconv(.c) cuda.abi.Result {
        out.* = 0;
        return cuda.abi.success;
    }
    fn attribute(out: *c_int, _: cuda.abi.DeviceAttribute, _: cuda.abi.Device) callconv(.c) cuda.abi.Result {
        out.* = 0; // discrete: the actual wrapper takes its direct device-to-host branch
        return cuda.abi.success;
    }
};
fn recordReadback(one_sync: bool) !Readback {
    Recording.syncs = 0;
    Recording.copies = 0;
    Recording.operation_count = 0;
    Recording.ready_to_read = false;
    for (&Recording.bytes, 0..) |*b, i| b.* = @truncate(i);
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuMemcpyDtoH_v2 = Recording.get;
    d.api.cuGetErrorName = Recording.errorText;
    d.api.cuGetErrorString = Recording.errorText;
    d.api.cuStreamSynchronize = Recording.wait;
    d.api.cuCtxGetDevice = Recording.device;
    d.api.cuDeviceGetAttribute = Recording.attribute;
    d.func_name = null;
    cuda.download_stage.forget();
    defer cuda.download_stage.forget();
    var dr: glm.dflash.Drafter = undefined;
    const e = struct { d: *const cuda.Driver, stream: cuda.Stream, group: ?*cuda.tp_group.Group = null }{ .d = &d, .stream = .{ .d = &d, .handle = null } };
    var out: Readback = undefined;
    try glm.dflash_block.downloadResults(&dr, &e, std.mem.sliceAsBytes(&out.cand), @intFromPtr(&Recording.bytes), std.mem.sliceAsBytes(&out.gh), @intFromPtr(&Recording.bytes) + 64, one_sync);
    out.syncs = Recording.syncs;
    out.copies = Recording.copies;
    out.operations = Recording.operations;
    out.operation_count = Recording.operation_count;
    return out;
}

test "glm dflash: one rank-0 result readback sync preserves every host byte" {
    const before = try recordReadback(false);
    const after = try recordReadback(true);
    try t.expectEqualSlices(Operation, &.{ .candidate_wait, .candidate_copy, .hidden_wait, .hidden_copy }, before.operations[0..before.operation_count]);
    try t.expectEqualSlices(Operation, &.{ .candidate_wait, .candidate_copy, .hidden_copy }, after.operations[0..after.operation_count]);
    try t.expectEqual(@as(usize, 2), before.syncs);
    try t.expectEqual(@as(usize, 1), after.syncs);
    try t.expectEqual(@as(usize, 2), before.copies);
    try t.expectEqual(@as(usize, 2), after.copies);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&before.cand), std.mem.sliceAsBytes(&after.cand));
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&before.gh), std.mem.sliceAsBytes(&after.gh));
    try t.expectEqualSlices(u8, Recording.bytes[0..32], std.mem.sliceAsBytes(&after.cand));
    try t.expectEqualSlices(u8, Recording.bytes[64..80], std.mem.sliceAsBytes(&after.gh));
}

test "glm dflash: one-sync is strict 0 or 1 and every rank agrees" {
    const Reader = struct {
        var value: ?[]const u8 = null;
        fn get(name: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, name, "TF_GLM_DFLASH2_ONE_SYNC")) value else null;
        }
    };
    var problem: []const u8 = "";
    for ([_]?[]const u8{ null, "", "0" }) |value| {
        Reader.value = value;
        try t.expect(!(try glm.ranks.Settings.read(Reader.get, &problem)).dflash2_one_sync);
    }
    Reader.value = "1";
    const on = try glm.ranks.Settings.read(Reader.get, &problem);
    try t.expect(on.dflash2_one_sync);
    Reader.value = "2";
    try t.expectError(error.BadSetting, glm.ranks.Settings.read(Reader.get, &problem));
    try t.expectEqualStrings("TF_GLM_DFLASH2_ONE_SYNC: 0 or 1", problem);
    const different = [_]glm.ranks.Fingerprint{
        glm.ranks.Fingerprint.of(2, 0, on, 8192, true, @splat(0), @splat(0), @splat(0)),
        glm.ranks.Fingerprint.of(2, 1, .{}, 8192, true, @splat(0), @splat(0), @splat(0)),
    };
    try t.expectEqual(glm.ranks.Mismatch{ .field = .dflash2_one_sync, .rank = 1 }, glm.ranks.mismatch(&different).?);
    const same = [_]glm.ranks.Fingerprint{
        glm.ranks.Fingerprint.of(2, 0, on, 8192, true, @splat(0), @splat(0), @splat(0)),
        glm.ranks.Fingerprint.of(2, 1, on, 8192, true, @splat(0), @splat(0), @splat(0)),
    };
    try t.expect(glm.ranks.mismatch(&same) == null);
}
