//! glm-index-check (GPU): selectTokens with glm_index against tf_glm_scores and tf_glm_select_rows, byte for byte.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const glm = @import("glm_cuda");
const sp = glm.sparse;

const d = 128;
const page_bytes = 65536; // a page's stride: 128 pools of keys in its first half, as a page that also holds other rows
// TF_GLM_KV_SPLIT at GLM-5.3-Flash's 12 caches a page: the pooled region's stride, and the latent region's
const pooled_bytes = 12 * 128 * d * 2;
const latent_bytes = 12 * 512 * 512 * 2;

const Case = struct { cap: usize, pos: usize, rows: usize, heads: usize = 32, paged: bool = false, bits: bool = false, split: bool = false };
const cases = [_]Case{
    .{ .cap = 4096, .pos = 300, .rows = 512 }, // few visible pools: the rows select over their first 512
    .{ .cap = 1024, .pos = 4 * 1024 - 520, .rows = 512 },
    .{ .cap = 4096, .pos = 4 * 4096 - 520, .rows = 512, .bits = true }, // NaN and signed zeros in tied scores
    .{ .cap = 16384, .pos = 4 * 16384 - 520, .rows = 512 },
    .{ .cap = 16384, .pos = 4 * 16384 - 1130, .rows = 1100 }, // three score blocks, the later two from s.at
    .{ .cap = 16384, .pos = 4 * 16384 - 600, .rows = 512, .paged = true },
    .{ .cap = 16384, .pos = 4 * 16384 - 600, .rows = 512, .paged = true, .split = true }, // two regions, two tables
    .{ .cap = 4096, .pos = 4 * 4096 - 520, .rows = 512, .heads = 20 }, // fewer heads than a warp's 32 rows of q
    .{ .cap = 65536, .pos = 4 * 65536 - 520, .rows = 512 },
    .{ .cap = 147456, .pos = 4 * 147456 - 520, .rows = 512 }, // a cap off the power of two
    .{ .cap = 262144, .pos = 4 * 262144 - 520, .rows = 512 },
};

fn bf16(x: f32) u16 {
    const b: u32 = @bitCast(x);
    return @intCast((b + 0x7FFF + ((b >> 16) & 1)) >> 16);
}

const Bufs = std.ArrayList(cuda.DeviceBuffer);

/// n zeroed device bytes, freed with the case.
fn zeros(gpu: check.Gpu, bufs: *Bufs, n: usize) !u64 {
    var b = try cuda.DeviceBuffer.alloc(gpu.d, n);
    errdefer b.free();
    try b.fill8(0, null);
    try gpu.d.synchronize(); // before any launch on the non-blocking stream
    try bufs.append(gpu.gpa, b);
    return b.ptr;
}

fn fromHost(gpu: check.Gpu, bufs: *Bufs, bytes: []const u8) !u64 {
    var b = try cuda.DeviceBuffer.fromHost(gpu.d, bytes);
    errdefer b.free();
    try bufs.append(gpu.gpa, b);
    return b.ptr;
}

fn scratch(gpu: check.Gpu, bufs: *Bufs, rows: usize, np: usize) !sp.Scratch {
    const blk: usize = @min(rows, sp.select_rows);
    return .{ .scores = try zeros(gpu, bufs, blk * np * 4), .ls = try zeros(gpu, bufs, rows * sp.select_list * 4), .li = try zeros(gpu, bufs, rows * sp.select_list * 4), .pools = try zeros(gpu, bufs, rows * sp.topk_pools * 8), .at = try zeros(gpu, bufs, 4) };
}

fn ms(a: std.Io.Timestamp, b: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(a.durationTo(b).nanoseconds)) / 1e6;
}

/// One line before each step, so a failure names the case and step it died in.
fn step(c: Case, np: usize, what: []const u8) void {
    std.debug.print("  [np {d} rows {d} heads {d}{s}] {s}\n", .{ np, c.rows, c.heads, if (c.split) " split" else if (c.paged) " paged" else "", what });
}

/// How many rows took each path of glm_index_pools (whole row, candidates, whole row after the candidates missed).
var paths = [3]usize{ 0, 0, 0 };

pub fn run(gpu: check.Gpu) !void {
    const gpa = gpu.gpa;
    var s = try cuda.Stream.init(gpu.d, true);
    defer s.deinit();
    var glue_mod = try cuda.Module.load(gpu.d, cuda.kernels.glm_glue);
    defer glue_mod.unload();
    var ops = try cuda.Module.load(gpu.d, cuda.kernels.glm_ops);
    defer ops.unload();
    const ks = try glm.glue.Kernels.load(glue_mod);
    var idx = try glm.index.Kernels.load(gpu.d, cuda.kernels.glm_index, .both);
    defer idx.unload();
    var idx_scores = idx; // TF_GLM_INDEX_CUDA=scores: the kernels' scores, tf_glm_select_rows' pools
    idx_scores.select = false;
    const old: glm.glue.Set = .{ .glue = &ks };
    const new: glm.glue.Set = .{ .glue = &ks, .index = &idx };
    const half: glm.glue.Set = .{ .glue = &ks, .index = &idx_scores };
    var rng = std.Random.DefaultPrng.init(0x105);
    const rand = rng.random();
    var fails: usize = 0;
    for (cases) |c| {
        const np = sp.poolBucket(c.pos, c.rows, c.cap, .{});
        const qi = try gpa.alloc(u16, c.rows * c.heads * d);
        defer gpa.free(qi);
        for (qi) |*x| x.* = bf16(rand.floatNorm(f32));
        const wts = try gpa.alloc(u16, c.rows * c.heads);
        defer gpa.free(wts);
        for (wts) |*x| x.* = bf16(rand.floatNorm(f32));
        const pk = try gpa.alloc(u16, c.cap * d);
        defer gpa.free(pk);
        for (pk) |*x| x.* = bf16(rand.floatNorm(f32) * 2);
        var bufs: Bufs = .empty;
        defer {
            for (bufs.items) |*b| b.free();
            bufs.deinit(gpa);
        }
        step(c, np, "upload inputs");
        const dq = try fromHost(gpu, &bufs, std.mem.sliceAsBytes(qi));
        const dw = try fromHost(gpu, &bufs, std.mem.sliceAsBytes(wts));
        var table: glm.latent.Table = .{};
        var ltable: glm.latent.Table = .{}; // the token lists' latent rows: the keys' table, or the latent region's own
        var dk: u64 = undefined;
        if (c.paged) {
            // the keys on shuffled pages, the table long enough for the token lists' latent rows too
            const stride: usize = if (c.split) pooled_bytes else page_bytes;
            const page_rows = @as(usize, if (c.split) latent_bytes else page_bytes) / (512 * 2);
            const entries = @max((c.cap + 127) / 128, (4 * np + page_rows - 1) / page_rows + 8);
            const ids = try gpa.alloc(i32, entries);
            defer gpa.free(ids);
            for (ids, 0..) |*v, i| v.* = @intCast(i);
            rand.shuffle(i32, ids);
            const arena = try gpa.alloc(u8, entries * stride);
            defer gpa.free(arena);
            @memset(arena, 0);
            for (0..c.cap) |p| @memcpy(arena[@as(usize, @intCast(ids[p / 128])) * stride + (p % 128) * d * 2 ..][0 .. d * 2], std.mem.sliceAsBytes(pk[p * d ..][0..d]));
            dk = try fromHost(gpu, &bufs, arena);
            table = .{ .pt = try fromHost(gpu, &bufs, std.mem.sliceAsBytes(ids)), .ps = stride, .page_rows = page_rows };
            ltable = table;
            if (c.split) {
                rand.shuffle(i32, ids); // the latent region's own table over the same pages
                ltable = .{ .pt = try fromHost(gpu, &bufs, std.mem.sliceAsBytes(ids)), .ps = latent_bytes, .page_rows = page_rows };
            }
        } else dk = try fromHost(gpu, &bufs, std.mem.sliceAsBytes(pk));
        const p0: i32 = @intCast(c.pos);
        const dpos = try fromHost(gpu, &bufs, std.mem.asBytes(&p0));
        step(c, np, "allocate scratch");
        const sa = try scratch(gpu, &bufs, c.rows, np);
        const sb = try scratch(gpu, &bufs, c.rows, np);
        const sc = try scratch(gpu, &bufs, c.rows, np);
        const tok_bytes = c.rows * sp.width * 4;
        const ta = try zeros(gpu, &bufs, tok_bytes);
        const tb = try zeros(gpu, &bufs, tok_bytes);
        const tc = try zeros(gpu, &bufs, tok_bytes);
        const ca = try zeros(gpu, &bufs, c.rows * 4);
        const cb = try zeros(gpu, &bufs, c.rows * 4);
        const cc = try zeros(gpu, &bufs, c.rows * 4);
        step(c, np, "selectTokens old and new, timed");
        var ms_old: f64 = 0;
        var ms_new: f64 = 0;
        for (0..3) |rep| {
            const t0 = std.Io.Timestamp.now(gpu.io, .awake);
            try sp.selectTokensProfile(old, ops, s, dq, dw, c.heads, dk, table, ltable, dpos, c.pos, c.rows, c.heads, d, .{}, c.cap, sa, ta, ca, null, null);
            try s.synchronize();
            const t1 = std.Io.Timestamp.now(gpu.io, .awake);
            try sp.selectTokensProfile(new, ops, s, dq, dw, c.heads, dk, table, ltable, dpos, c.pos, c.rows, c.heads, d, .{}, c.cap, sb, tb, cb, null, null);
            try s.synchronize();
            const t2 = std.Io.Timestamp.now(gpu.io, .awake);
            if (rep > 0) {
                ms_old += ms(t0, t1) / 2;
                ms_new += ms(t1, t2) / 2;
            }
        }
        step(c, np, "selectTokens scores-only");
        try sp.selectTokensProfile(half, ops, s, dq, dw, c.heads, dk, table, ltable, dpos, c.pos, c.rows, c.heads, d, .{}, c.cap, sc, tc, cc, null, null);
        try s.synchronize();
        step(c, np, "compare scores, pools, tokens, scores-only");
        const blk: usize = @min(c.rows, sp.select_rows);
        fails += try same(gpu, "scores", sa.scores, sb.scores, blk * np * 4, np, c);
        fails += try same(gpu, "pools", sa.pools, sb.pools, c.rows * sp.topk_pools * 8, np, c);
        fails += try same(gpu, "tokens", ta, tb, tok_bytes, np, c);
        fails += try same(gpu, "scores-only scores", sa.scores, sc.scores, blk * np * 4, np, c);
        fails += try same(gpu, "scores-only pools", sa.pools, sc.pools, c.rows * sp.topk_pools * 8, np, c);
        fails += try same(gpu, "scores-only tokens", ta, tc, tok_bytes, np, c);
        std.debug.print("np {d} rows {d} heads {d}{s}: selectTokens {d:.2} ms, with glm_index {d:.2} ms\n", .{ np, c.rows, c.heads, if (c.split) " split" else if (c.paged) " paged" else "", ms_old, ms_new });
        step(c, np, "every score block");
        fails += try blocks(gpu, &bufs, old, &idx, s, dq, dw, dk, table, c, np);
        step(c, np, "tied, random and special scores through both selects");
        fails += try ties(gpu, &bufs, rand, old, &idx, s, sa, sb, dpos, np, c);
    }
    std.debug.print("glm_index_pools paths: whole row {d}, candidates {d}, whole row after the candidates missed {d}\n", .{ paths[0], paths[1], paths[2] });
    try check.expect(paths[0] > 0 and paths[1] > 0 and paths[2] > 0, "glm-index-check: the whole-row, candidate and retry paths must all occur", .{});
    fails += try long(gpu, s, ops, &ks, &idx, rand);
    fails += try decode(gpu, s, ops, &ks, &idx, rand);
    std.debug.print("decode select paths: whole row {d}, candidates {d}, whole row after the candidates missed {d}, ties at the floor {d}\n", .{ dpaths[0], dpaths[1], dpaths[2], dpaths[3] });
    try check.expect(dpaths[0] > 0 and dpaths[1] > 0 and dpaths[2] > 0 and dpaths[3] > 0, "glm-index-check: the decode select's four paths must all occur", .{});
    std.debug.print("decode scores on glm_index_scores: {d} of {d} windows\n", .{ dscored, dcases.len });
    try check.expect(dscored > 0, "glm-index-check: a decode window's scores must take glm_index_scores", .{});
    try check.expect(fails == 0, "glm-index-check: {d} buffers differ", .{fails});
    check.pass("glm-index-check: scores, pools and token lists byte-equal at {d} cases, tied scores through both selects; GLM-5.4's picks at {d} long chunks; the decode select at {d} windows", .{ cases.len, lcases.len, dcases.len });
}

/// A prompt chunk of GLM-5.4's (a key a position, 2,048 picks, roped) and the rows a launch takes of it.
const LCase = struct { pos: usize, rows: usize, block: usize };
const lcases = [_]LCase{
    .{ .pos = 262144 - 2048, .rows = 2047, .block = 512 }, // the last whose bucket is 262,144 keys
    .{ .pos = 300000, .rows = 2048, .block = 256 },
    .{ .pos = 700416, .rows = 2048, .block = 128 },
    .{ .pos = 900000, .rows = 513, .block = 128 }, // one row in the last block
    .{ .pos = (1 << 20) - 2048, .rows = 2048, .block = 64 }, // a 1M window's last chunk: every key it holds
};

/// GLM-5.4's index at long windows: the query rows, their weights beside a key as the engine lays them, and the keys.
const Long = struct {
    idx: *const glm.index.Kernels,
    s: cuda.Stream,
    q: u64,
    w: u64,
    keys: u64,
    ats: u64, // a position for every 64th row
    g: sp.Geometry,

    const heads = 32;
    const stride = d + heads;

    /// The picks of `c`'s rows, `block` of them a launch.
    fn picks(l: Long, c: LCase, np: usize, block: usize, scores: u64, out: u64) !void {
        const scale: f32 = @floatCast(std.math.pow(f64, d, -0.5));
        var a: usize = 0;
        while (a < c.rows) : (a += block) {
            const n = @min(block, c.rows - a);
            const at = l.ats + a / 64 * 4;
            const nb = (c.pos + a + n + 63) / 64; // every key its last row sees
            const w = l.w + (a * stride + d) * 2;
            try l.idx.scores(l.s, l.q + a * heads * d * 2, w, stride, l.keys, scores, at, n, np, nb, scale, sp.headScale(heads), heads, 0, 0, l.g);
            try l.idx.pools(l.s, scores, out + a * l.g.topk * 8, at, n, np, 0, l.g);
        }
        try l.s.synchronize();
    }
};

/// selectTokens' picks at long windows, in a score buffer of scoreRoom's size, against 512 rows a launch.
fn long(gpu: check.Gpu, s: cuda.Stream, ops: cuda.Module, ks: *const glm.glue.Kernels, idx: *const glm.index.Kernels, rand: std.Random) !usize {
    const gpa = gpu.gpa;
    const cap = (1 << 20) + 64; // a 1M window's keys and its verify rows
    const most = 2048;
    const guard = 4096;
    var bufs: Bufs = .empty;
    defer {
        for (bufs.items) |*b| b.free();
        bufs.deinit(gpa);
    }
    const inv = cuda.mla.ropeFreqs(8e6);
    var l: Long = .{ .idx = idx, .s = s, .q = undefined, .w = undefined, .keys = undefined, .ats = undefined, .g = .{ .pool = 1, .topk = 2048, .rope = cuda.mla.rope_width, .inv = try fromHost(gpu, &bufs, std.mem.sliceAsBytes(&inv)) } };
    inline for (.{ &l.q, &l.w, &l.keys }, .{ most * Long.heads * d, most * Long.stride, cap * d }) |to, n| {
        const x = try gpa.alloc(u16, n);
        defer gpa.free(x);
        for (x) |*v| v.* = bf16(rand.floatNorm(f32));
        to.* = try fromHost(gpu, &bufs, std.mem.sliceAsBytes(x));
    }
    const room = sp.scoreRoom(most, cap) * 4;
    const wide = try zeros(gpu, &bufs, sp.select_rows * cap * 4);
    const scr: sp.Scratch = .{ .scores = try zeros(gpu, &bufs, room + guard), .ls = try zeros(gpu, &bufs, most * sp.select_list * 4), .li = try zeros(gpu, &bufs, most * sp.select_list * 4), .pools = try zeros(gpu, &bufs, most * l.g.topk * 8), .at = try zeros(gpu, &bufs, 4) };
    const want = try zeros(gpu, &bufs, most * l.g.topk * 8);
    const tokens = try zeros(gpu, &bufs, most * l.g.width() * 4);
    const counts = try zeros(gpu, &bufs, most * 4);
    var fails: usize = 0;
    for (lcases) |c| {
        const np = sp.poolBucket(c.pos, c.rows, cap, l.g);
        try check.expect(sp.blockRows(np) == c.block, "{d} keys take {d} rows a launch, not {d}", .{ np, sp.blockRows(np), c.block });
        var ats: [most / 64]i32 = undefined;
        for (&ats, 0..) |*v, i| v.* = @intCast(c.pos + 64 * i);
        l.ats = try fromHost(gpu, &bufs, std.mem.sliceAsBytes(&ats));
        // high where a launch leaves the buffer as it was: a pick of such a key would show
        try (cuda.DeviceBuffer{ .d = gpu.d, .ptr = scr.scores, .len = room + guard, .borrowed = true }).fill8(0x7e, null);
        try gpu.d.synchronize();
        var took: [2]f64 = @splat(0);
        for (0..3) |rep| for ([_]usize{ sp.select_rows, c.block }, [_]u64{ wide, scr.scores }, [_]u64{ want, scr.pools }, &took) |block, scores, out, *t| {
            const t0 = std.Io.Timestamp.now(gpu.io, .awake);
            try l.picks(c, np, block, scores, out);
            if (rep > 0) t.* += ms(t0, std.Io.Timestamp.now(gpu.io, .awake)) / 2;
        };
        std.debug.print("keys {d} rows {d}: {d:.2} ms at {d} rows a launch, {d:.2} ms at {d}\n", .{ np, c.rows, took[0], sp.select_rows, took[1], c.block });
        const same_case: Case = .{ .cap = cap, .pos = c.pos, .rows = c.rows };
        fails += try same(gpu, "timed long picks", want, scr.pools, c.rows * l.g.topk * 8, np, same_case);
        const sets = [_]glm.glue.Set{ .{ .glue = ks, .index = idx }, .{ .glue = ks } };
        for (sets, [_][]const u8{ "long picks", "long picks without glm_index" }) |set, what| {
            try (cuda.DeviceBuffer{ .d = gpu.d, .ptr = scr.scores, .len = room, .borrowed = true }).fill8(0x7e, null);
            try (cuda.DeviceBuffer{ .d = gpu.d, .ptr = scr.pools, .len = most * l.g.topk * 8, .borrowed = true }).fill8(0xff, null);
            try gpu.d.synchronize();
            try sp.selectTokens(set, ops, s, l.q, l.w + d * 2, Long.stride, l.keys, .{}, l.ats, c.pos, c.rows, Long.heads, d, l.g, cap, scr, tokens, counts);
            try s.synchronize();
            fails += try same(gpu, what, want, scr.pools, c.rows * l.g.topk * 8, np, same_case);
        }
        var tail: [guard]u8 = undefined;
        try (cuda.DeviceBuffer{ .d = gpu.d, .ptr = scr.scores + room, .len = guard, .borrowed = true }).download(0, &tail);
        try check.expect(std.mem.allEqual(u8, &tail, 0x7e), "glm-index-check: {d} keys: a launch wrote past scoreRoom's bytes", .{np});
    }
    return fails;
}

/// A decode window at long buckets: its first position, rows, and the sequence's pool capacity (pk_rows - 2).
const DCase = struct { pos: usize, rows: usize, cap: usize };
const dcases = [_]DCase{
    .{ .pos = 4 * 4096 - 1, .rows = 1, .cap = 8192 }, // 4,096 pools: the merge takes the row whole
    .{ .pos = 4 * 4096 + 3, .rows = 2, .cap = 8192 }, // the first row whole, the second past the merge's candidates
    .{ .pos = 131072 - 1, .rows = 1, .cap = 216080 },
    .{ .pos = 131072 - 4, .rows = 4, .cap = 216080 },
    .{ .pos = 204800 - 16, .rows = 16, .cap = 216080 },
    .{ .pos = 864256 - 1, .rows = 1, .cap = 216080 },
    .{ .pos = 864256 - 16, .rows = 16, .cap = 216080 }, // the production context: a bucket clipped to the capacity
};

/// How many rows took each path of the decode select (whole row, candidates, whole row after them, ties at the floor).
var dpaths = [4]usize{ 0, 0, 0, 0 };

/// How many windows' decode scores took glm_index_scores (Kernels.takesDecode), so the byte checks are not vacuous.
var dscored: usize = 0;

/// The decode select (cuda_sparse.decodeSelect) against tf_glm_select_rows byte for byte: planted, then selectTokens.
fn decode(gpu: check.Gpu, s: cuda.Stream, ops: cuda.Module, ks: *const glm.glue.Kernels, idx: *const glm.index.Kernels, rand: std.Random) !usize {
    const gpa = gpu.gpa;
    const old: glm.glue.Set = .{ .glue = ks };
    const new: glm.glue.Set = .{ .glue = ks, .dsel = true, .dscore = idx }; // decode scores on glm_index_scores too
    const special = [_]f32{ std.math.nan(f32), -std.math.nan(f32), 0.0, -0.0, std.math.inf(f32), -std.math.inf(f32) };
    var fails: usize = 0;
    for (dcases) |c| {
        const np = sp.poolBucket(c.pos, c.rows, c.cap, .{});
        var bufs: Bufs = .empty;
        defer {
            for (bufs.items) |*b| b.free();
            bufs.deinit(gpa);
        }
        const p0: i32 = @intCast(c.pos);
        const dpos = try fromHost(gpu, &bufs, std.mem.asBytes(&p0));
        const scores = try zeros(gpu, &bufs, c.rows * np * 4);
        const pa = try zeros(gpu, &bufs, c.rows * sp.topk_pools * 8);
        const pb = try zeros(gpu, &bufs, c.rows * sp.topk_pools * 8);
        const bits = try zeros(gpu, &bufs, sp.bitsBytes(c.rows, np));
        const path = try zeros(gpu, &bufs, c.rows * 4);
        const host = try gpa.alloc(f32, c.rows * np);
        defer gpa.free(host);
        for (0..6) |kind| {
            for (0..c.rows) |r| {
                const vis = (c.pos + r + 1) / 4;
                const limit = @min(np, @max(vis, sp.topk_pools));
                const row = host[r * np ..][0..np];
                for (row, 0..) |*x, i| {
                    // past the limit: no select may read
                    x.* = if (i >= limit) 1e9 else if (i >= vis) -std.math.inf(f32) else switch (kind) {
                        0 => rand.floatNorm(f32),
                        // the top level crowds the floor
                        1 => @as(f32, @floatFromInt(rand.uintLessThan(u32, 16))) * 0.25,
                        2 => 0.0, // every visible pool tied
                        3 => if (rand.uintLessThan(u32, 8) == 0) special[rand.uintLessThan(usize, special.len)] else rand.floatNorm(f32),
                        4 => rand.floatNorm(f32),
                        else => if (i % 3 == 0) 1.0 else if (i % 997 == 0) 2.0 + rand.float(f32) else rand.floatNorm(f32) * 0.1,
                    };
                }
                if (kind == 4) { // every sampled run high: the floor overshoots and the candidates fall short of K
                    for (0..4096) |q| {
                        const j = (q / 8) * limit / 512 / 8 * 8 + q % 8;
                        if (j < vis) row[j] = 100.0 + @as(f32, @floatFromInt(q));
                    }
                }
            }
            step(.{ .cap = c.cap, .pos = c.pos, .rows = c.rows }, np, "decode select: planted scores");
            try (cuda.DeviceBuffer{ .d = gpu.d, .ptr = scores, .len = c.rows * np * 4, .borrowed = true }).upload(0, std.mem.sliceAsBytes(host));
            var sel: cuda.Args = .{};
            inline for (.{ scores, pa, @as(i64, @intCast(np)), dpos, @as(c_int, sp.topk_pools), @as(c_int, sp.pool) }) |v| sel.add(v);
            try cuda.launch.launch(old.glue.select_rows, .{ .grid = .{ .x = @intCast(c.rows) }, .block = .{ .x = 128 } }, s, &sel);
            try sp.decodeSelect(new, s, scores, pb, np, dpos, c.pos, c.rows, bits, path, .{});
            try s.synchronize();
            var taken: [16]i32 = undefined;
            try (cuda.DeviceBuffer{ .d = gpu.d, .ptr = path, .len = c.rows * 4, .borrowed = true }).download(0, std.mem.sliceAsBytes(taken[0..c.rows]));
            for (taken[0..c.rows], 0..) |q, r| {
                if (q < 0 or q > 3) {
                    std.debug.print("FAIL np {d} row {d} kind {d}: the decode select reported path {d}\n", .{ np, r, kind, q });
                    return error.TestFailed;
                }
                dpaths[@intCast(q)] += 1;
            }
            const f = try same(gpu, "decode select pools", pa, pb, c.rows * sp.topk_pools * 8, np, .{ .cap = c.cap, .pos = c.pos, .rows = c.rows });
            if (f != 0) std.debug.print("  (kind {d}, paths {any})\n", .{ kind, taken[0..c.rows] });
            fails += f;
        }
        // selectTokens: today's set against the decode select's and glm_index_scores', scores, pools and token lists
        const qi = try gpa.alloc(u16, c.rows * 32 * d);
        defer gpa.free(qi);
        for (qi) |*x| x.* = bf16(rand.floatNorm(f32));
        const wts = try gpa.alloc(u16, c.rows * 32);
        defer gpa.free(wts);
        for (wts) |*x| x.* = bf16(rand.floatNorm(f32));
        const pk = try gpa.alloc(u16, c.cap * d);
        defer gpa.free(pk);
        for (pk) |*x| x.* = bf16(rand.floatNorm(f32) * 2);
        step(.{ .cap = c.cap, .pos = c.pos, .rows = c.rows }, np, "decode select: selectTokens, both sets");
        const dq = try fromHost(gpu, &bufs, std.mem.sliceAsBytes(qi));
        const dw = try fromHost(gpu, &bufs, std.mem.sliceAsBytes(wts));
        const dk = try fromHost(gpu, &bufs, std.mem.sliceAsBytes(pk));
        const nb = (sp.scoreColumns(c.pos, c.rows, np, .{}) + 63) / 64; // selectTokens' blocks
        if (idx.takesDecode(c.rows, np, nb, dk, 0)) dscored += 1; // the latent table's default ps is 0
        var sa = try scratch(gpu, &bufs, c.rows, np);
        var sb = try scratch(gpu, &bufs, c.rows, np);
        sb.ls = try zeros(gpu, &bufs, sp.bitsBytes(c.rows, np));
        sb.bits_rows = c.rows;
        sa.bits_rows = c.rows; // today's set ignores it
        const tok_bytes = c.rows * sp.width * 4;
        const ta = try zeros(gpu, &bufs, tok_bytes);
        const tb = try zeros(gpu, &bufs, tok_bytes);
        const ca = try zeros(gpu, &bufs, c.rows * 4);
        const cb = try zeros(gpu, &bufs, c.rows * 4);
        var ms_old: f64 = 0;
        var ms_new: f64 = 0;
        for (0..4) |rep| {
            const t0 = std.Io.Timestamp.now(gpu.io, .awake);
            try sp.selectTokens(old, ops, s, dq, dw, 32, dk, .{}, dpos, c.pos, c.rows, 32, d, .{}, c.cap, sa, ta, ca);
            try s.synchronize();
            const t1 = std.Io.Timestamp.now(gpu.io, .awake);
            try sp.selectTokens(new, ops, s, dq, dw, 32, dk, .{}, dpos, c.pos, c.rows, 32, d, .{}, c.cap, sb, tb, cb);
            try s.synchronize();
            const t2 = std.Io.Timestamp.now(gpu.io, .awake);
            if (rep > 0) {
                ms_old += ms(t0, t1) / 3;
                ms_new += ms(t1, t2) / 3;
            }
        }
        const dc: Case = .{ .cap = c.cap, .pos = c.pos, .rows = c.rows };
        fails += try same(gpu, "decode scores", sa.scores, sb.scores, c.rows * np * 4, np, dc);
        fails += try same(gpu, "decode pools", sa.pools, sb.pools, c.rows * sp.topk_pools * 8, np, dc);
        fails += try same(gpu, "decode tokens", ta, tb, tok_bytes, np, dc);
        fails += try same(gpu, "decode counts", ca, cb, c.rows * 4, np, dc);
        std.debug.print("decode np {d} pos {d} rows {d}: selectTokens {d:.3} ms, with the decode select {d:.3} ms (host-timed, a launch each)\n", .{ np, c.pos, c.rows, ms_old, ms_new });
    }
    return fails;
}

/// Every 512-row block's scores from tf_glm_scores and from glm_index_scores, as selectTokens launches them.
fn blocks(gpu: check.Gpu, bufs: *Bufs, set: glm.glue.Set, idx: *const glm.index.Kernels, s: cuda.Stream, dq: u64, dw: u64, dk: u64, t: glm.latent.Table, c: Case, np: usize) !usize {
    const blk = sp.select_rows;
    const scale: f32 = @floatCast(std.math.pow(f64, d, -0.5));
    const loop: usize = if (c.rows >= sp.score_loop_from) sp.score_loop else 1;
    const first: usize = @min(c.rows, blk);
    const out_a = try zeros(gpu, bufs, first * np * 4);
    const out_b = try zeros(gpu, bufs, first * np * 4);
    var fails: usize = 0;
    var a: usize = 0;
    while (a < c.rows) : (a += blk) {
        const n: usize = @min(blk, c.rows - a);
        step(c, np, "block: upload its position, clear outputs");
        const at_v: i32 = @intCast(c.pos + a);
        const at = try fromHost(gpu, bufs, std.mem.asBytes(&at_v));
        const nb = (sp.scoreColumns(c.pos + a, n, np, .{}) + 63) / 64;
        try (cuda.DeviceBuffer{ .d = gpu.d, .ptr = out_a, .len = n * np * 4, .borrowed = true }).fill8(0, null);
        try (cuda.DeviceBuffer{ .d = gpu.d, .ptr = out_b, .len = n * np * 4, .borrowed = true }).fill8(0, null);
        try gpu.d.synchronize(); // the memsets run on the default stream, not on s
        step(c, np, "block: tf_glm_scores");
        var sa: cuda.Args = .{};
        inline for (.{ dq + a * c.heads * d * 2, dw + a * c.heads * 2, @as(i64, @intCast(c.heads)), dk, out_a, at, @as(i64, @intCast(np)), @as(i64, @intCast(nb)), scale, sp.headScale(c.heads), @as(i64, @intCast(c.heads)), @as(c_int, @intCast(loop)), t.pt, @as(i64, @intCast(t.ps)), @as(c_int, sp.pool), @as(c_int, 0), @as(u64, 0) }) |v| sa.add(v);
        try cuda.launch.launch(set.glue.scores, .{ .grid = .{ .x = @intCast(n), .y = @intCast((nb + loop - 1) / loop) }, .block = .{ .x = 128 } }, s, &sa);
        step(c, np, "block: tf_glm_index_scores");
        try idx.scores(s, dq + a * c.heads * d * 2, dw + a * c.heads * 2, c.heads, dk, out_b, at, n, np, nb, scale, sp.headScale(c.heads), c.heads, t.pt, t.ps, .{});
        try s.synchronize();
        step(c, np, "block: compare");
        fails += try same(gpu, "block scores", out_a, out_b, n * np * 4, np, c);
    }
    return fails;
}

/// Two device buffers of n bytes compared; 1 if any 4-byte word differs.
fn same(gpu: check.Gpu, what: []const u8, a: u64, b: u64, n: usize, np: usize, c: Case) !usize {
    const ha = try gpu.gpa.alloc(u8, n);
    defer gpu.gpa.free(ha);
    const hb = try gpu.gpa.alloc(u8, n);
    defer gpu.gpa.free(hb);
    std.debug.print("    {s}: read {d} bytes twice\n", .{ what, n });
    try (cuda.DeviceBuffer{ .d = gpu.d, .ptr = a, .len = n, .borrowed = true }).download(0, ha);
    try (cuda.DeviceBuffer{ .d = gpu.d, .ptr = b, .len = n, .borrowed = true }).download(0, hb);
    var diff: usize = 0;
    for (std.mem.bytesAsSlice(u32, ha), std.mem.bytesAsSlice(u32, hb)) |x, y| diff += @intFromBool(x != y);
    if (diff != 0) {
        std.debug.print("FAIL np {d} rows {d} {s}: {d} words differ\n", .{ np, c.rows, what, diff });
        var shown: usize = 0;
        for (std.mem.bytesAsSlice(u32, ha), std.mem.bytesAsSlice(u32, hb), 0..) |x, y, i| {
            if (x == y) continue;
            std.debug.print("    word {d} (row {d}, column {d} if np wide): {x:0>8} vs {x:0>8}\n", .{ i, i / np, i % np, x, y });
            shown += 1;
            if (shown == 6) break;
        }
    }
    return @intFromBool(diff != 0);
}

/// Tied and random scores (c.bits: with NaN, +-0, +-inf) through both selects, counting glm_index_pools' paths.
fn ties(gpu: check.Gpu, bufs: *Bufs, rand: std.Random, set: glm.glue.Set, idx: *const glm.index.Kernels, s: cuda.Stream, sa: sp.Scratch, sb: sp.Scratch, at: u64, np: usize, c: Case) !usize {
    const rows: usize = @min(c.rows, sp.select_rows);
    const host = try gpu.gpa.alloc(f32, rows * np);
    defer gpu.gpa.free(host);
    const path = try zeros(gpu, bufs, rows * 4);
    const special = [_]f32{ std.math.nan(f32), -std.math.nan(f32), 0.0, -0.0, std.math.inf(f32), -std.math.inf(f32) };
    var fails: usize = 0;
    for (0..2) |round| {
        for (0..rows) |r| {
            const vis = (c.pos + r + 1) / 4;
            for (host[r * np ..][0..np], 0..) |*x, i| {
                x.* = if (i >= vis) -std.math.inf(f32) else if (round == 0) @as(f32, @floatFromInt(rand.uintLessThan(u32, 16))) * 0.25 else rand.floatNorm(f32);
                if (c.bits and i < vis and rand.uintLessThan(u32, 8) == 0) x.* = special[rand.uintLessThan(usize, special.len)];
            }
        }
        step(c, np, "ties: upload scores");
        try (cuda.DeviceBuffer{ .d = gpu.d, .ptr = sa.scores, .len = rows * np * 4, .borrowed = true }).upload(0, std.mem.sliceAsBytes(host));
        step(c, np, "ties: tf_glm_select_rows");
        var sel: cuda.Args = .{};
        inline for (.{ sa.scores, sa.pools, @as(i64, @intCast(np)), at, @as(c_int, sp.topk_pools), @as(c_int, sp.pool) }) |v| sel.add(v);
        try cuda.launch.launch(set.glue.select_rows, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 128 } }, s, &sel);
        step(c, np, "ties: tf_glm_index_pools");
        try idx.pools(s, sa.scores, sb.pools, at, rows, np, path, .{});
        try s.synchronize();
        step(c, np, "ties: read the paths");
        var taken: [512]i32 = undefined;
        try (cuda.DeviceBuffer{ .d = gpu.d, .ptr = path, .len = rows * 4, .borrowed = true }).download(0, std.mem.sliceAsBytes(taken[0..rows]));
        step(c, np, "ties: count the paths");
        for (taken[0..rows], 0..) |p, r| {
            if (p < 0 or p > 2) {
                std.debug.print("FAIL np {d} row {d}: glm_index_pools reported path {d}\n", .{ np, r, p });
                return error.TestFailed;
            }
            paths[@intCast(p)] += 1;
        }
        step(c, np, "ties: compare pools");
        fails += try same(gpu, if (round == 0) "tied pools" else "random pools", sa.pools, sb.pools, rows * sp.topk_pools * 8, np, c);
    }
    return fails;
}
