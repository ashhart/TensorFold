//! The selection's shared bytes (sel.out): an owner's and a reader's seeded query rows over one key cache.
const std = @import("std");
const core = @import("core");
const toBf16 = @import("fixture.zig").toBf16;

const rule = core.index_rows;

pub const keys = 3072; // cache positions, linear
pub const heads = 12; // the scored query heads of 48: one KV group
pub const qs = 48 * 128;
pub const ks = 4 * 128; // a cache row: four key heads, head 0 scored
pub const topk = 2048;
pub const sink = 8;
pub const local = 128;
pub const cap = sink + topk + local;
pub const scale: f32 = 1.0 / 12.0;
pub const seed = 0x53454c;
/// Positions: the last every-key row, the first two selection rows, three between (bf16 keys flip two), the last.
pub const pos = [_]u32{ 2183, 2184, 2185, 2600, 2800, 3000, keys - 1 };
pub const rows = pos.len;
/// Query sets over one cache: an owner's, then a reader's (its own queries on the owner's keys).
pub const sets = 2;

/// The owner's last row: b < a tie at the 2,048th pick in head order (b wins); last to first, a is 4 ulps higher.
pub const tie_b = 1000;
pub const tie_a = 2000;

pub const Data = struct {
    q: []u16, // [sets][rows][qs]
    k: []u16, // [keys][ks]

    pub fn deinit(d: Data, a: std.mem.Allocator) void {
        a.free(d.q);
        a.free(d.k);
    }
};

/// The same bytes on every box: normal rows, then the owner's last row and its keys' first twelve values set up.
pub fn build(a: std.mem.Allocator) !Data {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    const q = try a.alloc(u16, sets * rows * qs);
    errdefer a.free(q);
    const k = try a.alloc(u16, keys * ks);
    for (q) |*v| v.* = toBf16(r.floatNorm(f32));
    for (k) |*v| v.* = toBf16(r.floatNorm(f32));
    // the tie row: head h reads key value h at 6 (NVFP4-exact), score 6 * (k[0] + .. + k[11]) / 12 in head order
    const row = q[(rows - 1) * qs ..][0 .. heads * 128];
    @memset(row, 0);
    for (0..heads) |h| row[h * 128 + h] = toBf16(6);
    const n = rule.count(pos[rows - 1], sink, local, keys);
    var above: usize = 0;
    for (0..n) |j| {
        const kr = k[(sink + j) * ks ..][0..heads];
        @memset(kr, 0);
        if (j == tie_a or j == tie_b) continue;
        const left = n - j - @intFromBool(j < tie_a) - @intFromBool(j < tie_b); // untied keys from j on
        const up = above < topk - 1 and r.uintLessThan(usize, left) < topk - 1 - above; // 2,047 of them, spread
        above += @intFromBool(up);
        kr[0] = toBf16(if (up) 1 + r.float(f32) else r.float(f32) / 4); // dots 6..12 above, under 1.5 below 3
    }
    for ([_]usize{ tie_a, tie_b }) |j| k[(sink + j) * ks] = toBf16(0.5); // dot 3: 2^-22 an ulp
    for (1..heads) |h| k[(sink + tie_a) * ks + h] = toBf16(std.math.ldexp(@as(f32, 1), -26)); // each 0.375 ulp of 3
    return .{ .q = q, .k = k };
}

/// sel.out's 4-byte words, each [sets][rows]: scores [keys], counts, picks [topk], counts, lists [cap], counts.
pub const Out = struct {
    pub const scores = 0;
    pub const counts = scores + sets * rows * keys;
    pub const top = counts + sets * rows;
    pub const picked = top + sets * rows * topk;
    pub const lists = picked + sets * rows;
    pub const lcounts = lists + sets * rows * cap;
    pub const words = lcounts + sets * rows;
};

/// Set s's row i: its scores (count of them returned), picks (count of them returned) and list under `r`.
pub fn reference(a: std.mem.Allocator, d: Data, s: usize, i: usize, r: rule.Rule, scores: []f32, top: []i32, list: []i32) !struct { n: usize, picked: usize, listed: usize } {
    const n = rule.count(pos[i], sink, local, keys);
    rule.scores(d.q[(s * rows + i) * qs ..][0..qs], heads, d.k, ks, sink, scale, r, scores[0..n]);
    const picked = try rule.topk(a, scores[0..n], topk, r, top[0..topk]);
    return .{ .n = n, .picked = picked, .listed = rule.list(pos[i], top[0..topk], picked, topk, sink, local, list[0..cap]) };
}

test "selection fixture: each planted rule flips a pick (Q, head order, tie ID, bf16 keys), the reader lists its own" {
    const a = std.testing.allocator;
    const d = try build(a);
    defer d.deinit(a);
    const sc = try a.alloc(f32, keys);
    defer a.free(sc);
    const top = try a.alloc(i32, sets * rows * topk);
    defer a.free(top);
    var other: [topk]i32 = undefined;
    var list: [cap]i32 = undefined;
    for (0..sets) |s| for (0..rows) |i| {
        const x = try reference(a, d, s, i, .exact, sc, top[(s * rows + i) * topk ..][0..topk], &list);
        try std.testing.expectEqual(@as(usize, if (i == 0) pos[0] + 1 else cap), x.listed); // dense, then the capacity
    };
    const last = top[(rows - 1) * topk ..][0..topk];
    try std.testing.expect(std.mem.indexOfScalar(i32, last, tie_b) != null and std.mem.indexOfScalar(i32, last, tie_a) == null);
    for ([_]rule.Rule{ .q_unrounded, .heads_reversed, .higher_id, .bf16_keys }) |r| {
        var flips: usize = 0;
        for (0..rows) |i| {
            _ = try reference(a, d, 0, i, r, sc, &other, &list);
            flips += @intFromBool(!std.mem.eql(i32, &other, top[i * topk ..][0..topk]));
        }
        if (flips == 0) std.debug.print("rule {t} flips no pick\n", .{r});
        try std.testing.expect(flips > 0);
    }
    var differ: usize = 0;
    for (1..rows) |i| differ += @intFromBool(!std.mem.eql(i32, top[i * topk ..][0..topk], top[(rows + i) * topk ..][0..topk]));
    try std.testing.expectEqual(@as(usize, rows - 1), differ); // past the capacity every reader row picks its own
}
