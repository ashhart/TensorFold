//! `glm-kvt-rows`: TF_GLM_KV4's rows and index keys against the host's, and what reads them against bf16 kernels.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const glm = @import("glm_cuda");
const check = @import("check.zig");
const mla = cuda.mla;

const W = glm.kvt.width;
const row_bytes = glm.kvt.row_bytes;
const key_bytes = glm.config.kvt_key_bytes;
const reach = glm.kvt_ranks.reach;
const world = 3;
const keys = 1536;
const heads = 22;
const queries = 3;
const nch = keys / 512;
const scale: f32 = 1.0 / 16.0;

fn bf(v: f32) u16 {
    const u: u32 = @bitCast(v);
    return @truncate((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
fn wide(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

/// The host's int8 codes of `x` over the power of two their largest magnitude asks for, and that scale.
fn int8(x: []const f32, out: []u8) f32 {
    var top: f32 = 0;
    for (x) |v| top = @max(top, @abs(v));
    const parts = std.math.frexp(top); // top = significand 2^exponent, the significand in [0.5, 1)
    const s: f32 = if (top == 0) 2 else @max(0x1p-125, std.math.ldexp(@as(f32, 1), parts.exponent - @intFromBool(parts.significand == 0.5) - 7));
    for (x, out) |v, *o| {
        const q = v / s;
        const down = @floor(q);
        const even = @mod(down, 2) == 0;
        const near = if (q - down > 0.5 or (q - down == 0.5 and !even)) down + 1 else down;
        o.* = @bitCast(@as(i8, @intFromFloat(std.math.clamp(near, -127, 127))));
    }
    return s;
}

const Rig = struct {
    gpu: check.Gpu,
    a: std.mem.Allocator,
    s: cuda.Stream,
    bufs: std.ArrayList(cuda.DeviceBuffer) = .empty,

    fn alloc(r: *Rig, bytes: usize) !u64 {
        try r.bufs.ensureUnusedCapacity(r.a, 1);
        const b = try cuda.DeviceBuffer.alloc(r.gpu.d, bytes);
        r.bufs.appendAssumeCapacity(b);
        return b.ptr;
    }
    fn up(r: *Rig, v: anytype) !u64 {
        const bytes = std.mem.sliceAsBytes(v);
        const p = try r.alloc(bytes.len);
        try r.bufs.items[r.bufs.items.len - 1].upload(0, bytes);
        return p;
    }
    fn down(r: *Rig, comptime T: type, p: u64, n: usize) ![]T {
        const out = try r.a.alloc(T, n);
        try r.s.synchronize();
        try cuda.memory.download(r.gpu.d, p, std.mem.sliceAsBytes(out));
        return out;
    }
    fn normal(r: *Rig, rng: std.Random, n: usize) ![]u16 {
        const out = try r.a.alloc(u16, n);
        for (out) |*h| h.* = bf(rng.floatNorm(f32));
        return out;
    }
};

/// The checks of a cache over the ranks: its rows alone, or a checkpoint's logits with it.
pub fn dispatch(gpu: check.Gpu, cmd: []const u8, rest: []const [:0]const u8) !void {
    if (std.mem.eql(u8, cmd, "glm-kvt-rows")) return run(gpu);
    if (rest.len == 0) return error.MissingArgument;
    return @import("glm_kv_ranks_tests.zig").run(gpu, rest[0]);
}

pub fn run(gpu: check.Gpu) !void {
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var k = try glm.kvt.Kernels.load(gpu.d);
    defer k.unload();
    var m = try mla.Mla.load(gpu.d);
    defer m.unload();
    var r: Rig = .{ .gpu = gpu, .a = arena.allocator(), .s = s };
    defer for (r.bufs.items) |*b| b.free();
    defer s.synchronize() catch {};
    var prng = std.Random.DefaultPrng.init(0x4b5654);
    try rows(&r, &k, &m, prng.random());
    try nonfinite(&r, &k, prng.random());
    try apart(&r, &k);
    try indexKeys(&r, &k, &m, prng.random());
}

fn rows(r: *Rig, k: *const glm.kvt.Kernels, m: *const mla.Mla, rng: std.Random) !void {
    const a = r.a;
    const s = r.s;
    const x = try a.alloc(u16, keys * W);
    for (0..keys) |i| {
        const size = std.math.pow(f32, 2, @floatFromInt(rng.intRangeAtMost(i8, -8, 0)));
        for (x[i * W ..][0..W]) |*h| h.* = if (i == 9) 0 else bf(rng.floatNorm(f32) * size); // a zero row
    }

    // the rows whole; and as the ranks do, a third each from a ring, woven together
    const stored = try r.alloc(keys * row_bytes);
    try k.store(s, .{ .src = try r.up(x), .ring = keys, .first = 0, .step = 1, .each = keys }, 1, stored, 0, 0);
    const each = keys / world;
    const sent = try r.alloc(keys * row_bytes);
    const woven = try r.alloc(keys * row_bytes);
    const turned = 500; // the ring starts here
    const ring = try std.mem.concat(a, u16, &.{ x[x.len - turned * W ..], x[0 .. x.len - turned * W] });
    const both = try r.up(try std.mem.concat(a, u16, &.{ ring, ring }));
    for (0..world) |q| try k.store(s, .{ .src = both, .ring = keys, .first = turned + q, .step = world, .each = each }, 1, sent + q * each * row_bytes, 0, 0);
    try glm.kv_ranks.launch(k.weave, s, keys, 64, .{ sent, woven, glm.kv_ranks.cint(each), glm.kv_ranks.cint(world) });
    const caches = [_]u64{ try r.alloc((each + 7) * row_bytes), try r.alloc((each + 7) * row_bytes) }; // two sets of the third rank's, seven rows in
    try k.store(s, .{ .src = both, .ring = keys, .first = turned + 2, .step = world, .each = each }, 2, 0, try r.up(&caches), 7);
    const bytes = try r.down(u8, stored, keys * row_bytes);
    try check.sameBytes("glm-kvt-rows: rows stored by three ranks versus by one", try r.down(u8, woven, keys * row_bytes), bytes);
    for (caches) |c| try check.sameBytes("glm-kvt-rows: a layer's rows in its own cache", try r.down(u8, c + 7 * row_bytes, each * row_bytes), try r.down(u8, sent + 2 * each * row_bytes, each * row_bytes));

    // read back on the host: the latent by core's TFQ v6 decoder, the roped key its own int8 codes
    const back = try a.alloc(u16, x.len);
    var err: f64 = 0;
    var all: f64 = 0;
    for (0..keys) |i| {
        const row = bytes[i * row_bytes ..][0..row_bytes];
        const from = x[i * W ..][0..W];
        const out = back[i * W ..][0..W];
        const scales = std.mem.bytesToValue([2]f32, row[352..360]);
        for (0..2) |tile| {
            var v: [256]i8 = undefined;
            try core.tfq6_format.decodeTileI8(std.mem.bytesAsSlice(u32, row[tile * 144 ..][0..144]), 9, &v, null);
            for (v, out[tile * 256 ..][0..256], from[tile * 256 ..][0..256]) |c, *o, u| {
                o.* = bf(@as(f32, @floatFromInt(c)) * scales[0]);
                all += @as(f64, wide(u)) * wide(u);
                err += (@as(f64, wide(u)) - wide(o.*)) * (@as(f64, wide(u)) - wide(o.*));
            }
        }
        var key: [64]f32 = undefined;
        for (&key, from[512..]) |*f, h| f.* = wide(h);
        var codes: [64]u8 = undefined;
        const own = int8(&key, &codes);
        try check.expect(std.mem.eql(u8, row[288..352], &codes) and scales[1] == own, "glm-kvt-rows: row {d}'s roped key is not the host's", .{i});
        for (codes, out[512..]) |c, *o| o.* = bf(@as(f32, @floatFromInt(@as(i8, @bitCast(c)))) * own);
    }
    const db = 10 * std.math.log10(all / err);
    try check.expect(db > 25.7 and db < 26.0, "glm-kvt-rows: stored rows lie {d:.2} dB from theirs", .{db}); // where TFQ's own turbo search leaves normal values

    // attention: every key to a row's own position, then lists, then the newest alone
    const qa = try r.up(try r.normal(rng, queries * heads * W));
    const pos = try r.up(&[_]i32{keys - queries - 70});
    const picked = 1024;
    const list = try a.alloc(i32, queries * picked);
    for (0..queries) |i| {
        var order: [keys]i32 = undefined;
        for (&order, 0..) |*o, j| o.* = @intCast(j);
        rng.shuffle(i32, &order);
        std.mem.sortUnstable(i32, order[0..picked], {}, std.sort.asc(i32));
        @memcpy(list[i * picked ..][0..picked], order[0..picked]);
    }
    const lists: mla.On = .{ .tokens = try r.up(list), .counts = try r.up(&[_]i32{ picked, 700, 0 }), .w = picked, .sparse = true };
    const few = try a.alloc(i32, queries * reach);
    for (few) |*o| o.* = rng.intRangeLessThan(i32, 0, keys);
    const newest: mla.On = .{ .tokens = try r.up(few), .counts = try r.up(&[_]i32{ reach, 33, 1 }), .w = reach, .sparse = true };
    const plain = try r.up(back);
    const n = nch * queries * heads;
    const at = try r.alloc(n * 514 * 4);
    const p: mla.Partials = .{ .po = at, .pm = at + n * 512 * 4, .pl = at + n * 513 * 4 };
    var side: [2][3][2][]u8 = undefined; // bf16 softmax weights, then fp32 ones
    for (&side, [_]bool{ false, true }) |*form, fp32| for (form, 0..) |*two, what| for (two, 0..) |*out, bf16| {
        try r.gpu.d.check(r.gpu.d.api.cuMemsetD8Async(at, 0xff, n * 514 * 4, s.handle), "cuMemsetD8Async");
        var on: mla.On = switch (what) {
            0 => .{},
            1 => lists,
            else => newest,
        };
        on.fp32_weights = fp32;
        const chunks: usize = if (what == 2) 1 else nch;
        if (bf16 == 1) try m.chunksOn(s, qa, plain, pos, on, p, queries, heads, chunks, scale) else if (what == 2) try k.near(s, qa, plain, on, p, queries, heads, scale) else try k.chunks(s, qa, stored, pos, on, p, queries, heads, chunks, scale);
        out.* = try r.down(u8, at, n * 514 * 4);
    };
    for (side) |form| for (form, [_][]const u8{ "every key", "lists", "64 bf16 keys at most" }) |two, what|
        try check.expect(std.mem.eql(u8, two[0], two[1]), "glm-kvt-rows: attention over {s} is not the bf16 one over what the rows read back", .{what});
    for (side[0], side[1]) |a16, a32| try check.expect(!std.mem.eql(u8, a16[0], a32[0]), "glm-kvt-rows: fp32 softmax weights give the bf16 ones' sums", .{});
    for ([_]usize{ 11, 300 }) |byte| { // controls: one word, then one roped code, of every row
        const other = try a.dupe(u8, bytes);
        for (0..keys) |i| other[i * row_bytes + byte] ^= 4;
        try k.chunks(s, qa, try r.up(other), pos, lists, p, queries, heads, nch, scale);
        try check.expect(!std.mem.eql(u8, try r.down(u8, at, n * 514 * 4), side[0][1][1]), "glm-kvt-rows: a changed byte {d} passes unseen", .{byte});
    }
    // eight rows of 22 heads take one block of 24, not two of 16
    const wider = 8;
    const many = try r.up(try r.normal(rng, wider * heads * W));
    const parts = nch * wider * heads;
    const to = try r.alloc(parts * 514 * 4);
    const q: mla.Partials = .{ .po = to, .pm = to + parts * 512 * 4, .pl = to + parts * 513 * 4 };
    for ([_]bool{ false, true }) |fp32| {
        const on: mla.On = .{ .fp32_weights = fp32 };
        try k.chunks(s, many, stored, pos, on, q, wider, heads, nch, scale);
        const got = try r.down(u8, to, parts * 514 * 4);
        try m.chunksOn(s, many, plain, pos, on, q, wider, heads, nch, scale);
        try check.sameBytes("glm-kvt-rows: attention in blocks of 24 heads", got, try r.down(u8, to, parts * 514 * 4));
    }
    check.pass("glm-kvt-rows: {d} rows of 4.5 bits {d:.2} dB away, stored by three ranks as by one, their roped keys the host's; attention over them equals bf16's over what core's decoder reads back; a changed word and a changed key are seen", .{ keys, db });
}

/// Rows with a NaN or an infinity in their latent: zeros to the search, NaN read back, the other rows as without them.
fn nonfinite(r: *Rig, k: *const glm.kvt.Kernels, rng: std.Random) !void {
    const n = 12;
    const inf = std.math.inf(f32);
    const odd = [_]struct { usize, usize, f32 }{ .{ 2, 0, std.math.nan(f32) }, .{ 5, 300, inf }, .{ n - 1, 511, -inf } };
    const x = try r.normal(rng, n * W);
    var stored: [2][]u8 = undefined;
    for (&stored, 0..) |*out, bad| {
        if (bad == 1) for (odd) |o| {
            x[o[0] * W + o[1]] = bf(o[2]);
        };
        const src = try r.up(x);
        const to = try r.alloc(n * row_bytes);
        try k.store(r.s, .{ .src = src, .ring = n, .first = 0, .step = 1, .each = n }, 1, to, 0, 0);
        out.* = try r.down(u8, to, n * row_bytes);
        const tiles = try r.alloc(n * 512 * 4);
        const rms = try r.alloc(n * 4);
        try glm.kv_ranks.launch(k.unit, r.s, n, 128, .{ src, @as(i64, n), @as(i64, 0), @as(c_int, 1), @as(c_int, n), @as(i64, 0), tiles, rms });
        if (bad == 1) for (odd) |o| {
            for (try r.down(f32, tiles + o[0] * 512 * 4, 512)) |v| try check.expect(v == 0, "glm-kvt-rows: row {d} goes to the search with {d}", .{ o[0], v });
            const s = (try r.down(f32, rms + o[0] * 4, 1))[0];
            try check.expect(if (std.math.isNan(o[2])) std.math.isNan(s) else s == inf, "glm-kvt-rows: row {d}'s rms is {d}", .{ o[0], s });
        };
    }
    for (0..n) |i| {
        const row = stored[1][i * row_bytes ..][0..row_bytes];
        const before = stored[0][i * row_bytes ..][0..row_bytes];
        const bad = for (odd) |o| {
            if (o[0] == i) break true;
        } else false;
        if (!bad) {
            try check.sameBytes("glm-kvt-rows: a row beside one with a NaN", row, before);
            continue;
        }
        try check.expect(std.mem.eql(u8, row[288..352], before[288..352]) and std.mem.eql(u8, row[356..], before[356..]), "glm-kvt-rows: row {d}'s roped key changes with its latent", .{i});
        const size = std.mem.bytesToValue(f32, row[352..356]);
        for (0..2) |tile| {
            var v: [256]i8 = undefined;
            try core.tfq6_format.decodeTileI8(std.mem.bytesAsSlice(u32, row[tile * 144 ..][0..144]), 9, &v, null);
            for (v) |code| try check.expect(std.math.isNan(@as(f32, @floatFromInt(code)) * size), "glm-kvt-rows: row {d} reads back {d} over {d}", .{ i, code, size });
        }
    }
    check.pass("glm-kvt-rows: a row with a NaN or an infinity goes to the search as zeros and reads back as NaN, and the rows beside it keep their bytes", .{});
}

/// A list's keys apart at `reach`, and a dense row's.
fn apart(r: *Rig, k: *const glm.kvt.Kernels) !void {
    const w = 1024;
    const row0 = 900;
    const base = 800;
    const counts = [_]i32{ w, 700, 0 };
    const list = try r.a.alloc(i32, queries * w);
    for (list, 0..) |*o, i| o.* = @intCast(i % w * (i / w + 1) / 2); // ascending, some at every distance
    const tokens = try r.up(list);
    const counted = try r.up(&counts);
    const here = try r.up(&[_]i32{row0});
    const out = try r.alloc(queries * (2 + reach) * 4);
    for ([_]c_int{ 0, 96 }) |ring| for ([_]u64{ counted, 0 }) |c| {
        try glm.kv_ranks.launch(k.split, r.s, queries, 64, .{ tokens, c, here, @as(c_int, w), @as(c_int, reach), ring, @as(c_int, base), out, out + queries * 8, out + queries * 4 });
        const got = try r.down(i32, out, queries * (2 + reach));
        for (0..queries) |i| {
            const own: i32 = row0 + @as(i32, @intCast(i));
            var far: usize = 0;
            var some: usize = 0;
            const seen: usize = if (c == 0) row0 + i + 1 else @intCast(counts[i]);
            for (0..seen) |j| {
                const key: i32 = if (c == 0) @intCast(j) else list[i * w + j];
                if (key <= own - reach) {
                    far += 1;
                } else if (some < reach) {
                    try check.expect(got[queries * 2 + i * reach + some] == if (ring > 0) @mod(key, ring) else key - base, "glm-kvt-rows: key {d} of row {d} is not where its bf16 row lies", .{ key, i });
                    some += 1;
                }
            }
            try check.expect(got[queries + i] == some and (c == 0 or got[i] == far), "glm-kvt-rows: row {d} splits {d} and {d}, not {d} and {d}", .{ i, got[i], got[queries + i], far, some });
        }
    };
    check.pass("glm-kvt-rows: a list's keys and a dense row's part at {d} positions as the host parts them", .{reach});
}

/// Index keys as three ranks store them against the host's, and the lists picked from them against one bf16 cache's.
fn indexKeys(r: *Rig, k: *const glm.kvt.Kernels, m: *const mla.Mla, rng: std.Random) !void {
    const a = r.a;
    const s = r.s;
    const d = r.gpu.d;
    const D = 128;
    const most = 150; // rows: a prompt chunk's kernels, and more than are picked at once
    const topk = glm.kv_ranks.head;
    const held = 9000;
    const x = try a.alloc(u16, held * D);
    for (0..held) |i| for (x[i * D ..][0..D], 0..) |*h, j| {
        h.* = if (i == 9) 0 else bf(rng.floatNorm(f32) * @as(f32, if (j == 3) 20 else 1)); // a zero key, a loud column
    };
    const ones = try r.alloc(held * key_bytes + 16);
    try k.writeKeys(s, try r.up(x), ones, try r.up(&[_]i32{0}), held);
    const bytes = try r.down(u8, ones, held * key_bytes);
    const plain = try a.alloc(u16, held * D); // their values, turned
    const thirds = try a.alloc(u8, world * (held / world + 64) * key_bytes);
    @memset(thirds, 0);
    for (0..held) |i| {
        var y: [D]f32 = undefined;
        for (&y, x[i * D ..][0..D]) |*f, h| f.* = wide(h);
        var step: usize = 1;
        while (step < D) : (step *= 2) for (0..D) |j| if (j & step == 0) {
            const u = y[j];
            const v = y[j + step];
            y[j] = u + v;
            y[j + step] = u - v;
        };
        for (&y) |*f| f.* = wide(bf(f.* * 0x1.6a09e6p-4));
        var row: [key_bytes]u8 = undefined;
        const own = int8(&y, row[0..D]);
        row[D..].* = std.mem.toBytes(own);
        try check.expect(std.mem.eql(u8, bytes[i * key_bytes ..][0..key_bytes], &row), "glm-kvt-rows: index key {d} is not the host's", .{i});
        for (row[0..D], plain[i * D ..][0..D]) |c, *o| o.* = bf(@as(f32, @floatFromInt(@as(i8, @bitCast(c)))) * own);
        @memcpy(thirds[(i % world * (held / world + 64) + i / world) * key_bytes ..][0..key_bytes], &row);
    }

    var mods: [2]cuda.Module = undefined;
    mods[0] = try cuda.Module.load(d, cuda.kernels.glm_glue);
    defer mods[0].unload();
    mods[1] = try cuda.Module.load(d, cuda.kernels.glm_ops);
    defer mods[1].unload();
    const ks = try glm.glue.Kernels.load(mods[0]);
    var ix = try glm.index.Kernels.load(d, cuda.kernels.glm_index, .both);
    defer ix.unload();
    var kr = try glm.kv_ranks.Kernels.load(d, false);
    defer kr.unload();
    const kn: glm.dsa_block.Kernels = .{ .set = .{ .glue = &ks, .index = &ix, .mla = m, .kvt = k }, .ops = mods[1] };
    const inv = try r.up(&mla.ropeFreqs(8e6));
    var l: glm.dsa_block.Layer = undefined;
    l.index = .{ .kw = undefined, .gate = 0, .ln_w = 0, .ln_b = 0, .ape = 0, .qb = undefined, .heads = 32, .d = D, .geom = .{ .pool = 1, .topk = topk, .rope = 64, .inv = inv } };
    var v = std.mem.zeroes(glm.dsa_block.Scratch);
    v.ikr = try r.up(try r.normal(rng, most * (D + 32)));
    v.select = .{ .scores = try r.alloc(most * held * 4), .ls = try r.alloc(most * 1024 * 4), .li = try r.alloc(most * 1024 * 4), .pools = try r.alloc(most * topk * 8), .at = try r.alloc(4) };
    v.tokens = try r.alloc(most * topk * 4);
    v.counts = try r.alloc(most * 4);
    const q = try r.normal(rng, most * 32 * D);
    var turbo: glm.kvt_ranks.Room = undefined;
    turbo.keys = try .init(d, most, held, world);
    var room: glm.kv_ranks.Room = undefined;
    room.rows = most;
    room.kvt = turbo;
    defer turbo.keys.buf.free();
    var u: glm.kv_ranks.Use = undefined;
    u.k = &kr;
    u.room = &room;
    u.world = world;
    u.from = .local;
    const shared = try r.up(thirds);
    for (0..world) |rank| u.pk[rank] = shared + rank * (held / world + 64) * key_bytes;
    const one = try r.up(plain);
    for ([_][2]usize{ .{ 1, 2100 }, .{ 4, 5001 }, .{ 32, 8000 }, .{ most, 2100 }, .{ most, 8255 } }) |c| {
        const n = c[0];
        const pos = try r.up(&[_]i32{@intCast(c[1])});
        v.qi = try r.up(q);
        try k.turnQueries(s, v.qi, pos, n, 32, 64, inv);
        const cap = held - 2;
        try glm.sparse.selectTokens(kn.set, kn.ops, s, v.qi, v.ikr + D * 2, D + 32, one, .{}, pos, c[1], n, 32, D, .{ .pool = 1, .topk = topk }, cap, v.select, v.tokens, v.counts);
        const want = try r.down(i32, v.tokens, n * topk);
        const counted = try r.down(i32, v.counts, n);
        v.qi = try r.up(q);
        try d.check(d.api.cuMemsetD8Async(v.tokens, 0xff, n * topk * 4, s.handle), "cuMemsetD8Async");
        try glm.key_ranks.select(&u, kn, s, l, .{ .lc = 0, .ik = 0, .ig = 0, .pk = 0, .pk_rows = held / world + 2 }, v, pos, c[1], n);
        try check.expect(std.mem.eql(i32, try r.down(i32, v.counts, n), counted), "glm-kvt-rows: {d} rows at {d} count other keys over the ranks", .{ n, c[1] });
        try check.sameBytes("glm-kvt-rows: lists picked from three ranks' keys versus from one cache", std.mem.sliceAsBytes(try r.down(i32, v.tokens, n * topk)), std.mem.sliceAsBytes(want));
    }
    const pos = try r.up(&[_]i32{5001});
    var picked: [2][]i32 = undefined;
    for (&picked, 0..) |*out, over| { // a control, at one position: two ranks' keys changed over
        if (over == 1) std.mem.swap(u64, &u.pk[0], &u.pk[1]);
        v.qi = try r.up(q);
        try glm.key_ranks.select(&u, kn, s, l, .{ .lc = 0, .ik = 0, .ig = 0, .pk = 0, .pk_rows = held / world + 2 }, v, pos, 5001, 1);
        out.* = try r.down(i32, v.tokens, topk);
    }
    try check.expect(!std.mem.eql(i32, picked[0], picked[1]), "glm-kvt-rows: two ranks' index keys changed over pass unseen", .{});
    check.pass("glm-kvt-rows: {d} index keys equal the host's bytes; {d} keys a row, picked from three ranks' and picked from again, are those of one bf16 cache of their values, for 1 to {d} rows", .{ held, topk, most });
}
