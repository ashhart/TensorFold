//! Kimi K3 routed experts on the host: whole row tiles skip the padding masks with equal bits; tails keep them.
const std = @import("std");
const contract = @import("kimi_xp_tiles_source.zig");

const K: u32 = 512;
const N: u32 = 3;
const topk: u32 = 2;
const guard_rows: u32 = 8;
const canary: u16 = 0x7FA5;
const poison: f32 = std.math.nan(f32);

/// A slot's walk: `split` the kernel's, `masked` the old one (every tile masked), `tail_full` a planted fault.
const Walk = enum { split, masked, tail_full };

const Slot = struct { first: u32, count: u32 };
const Tile = struct { slot: u32, r0: u32, full: bool };

/// One expert's columns, a round's pairs and its staging tile: the kernel's buffers, with bounds checked by name.
const Model = struct {
    gpa: std.mem.Allocator,
    nw: u32,
    rp: u32,
    x: []u16,
    pairs: []u32,
    wp: [2][]u8,
    ws: [2][]u8,
    out: []u16,
    /// The fp32 trees (gate then up) before bf16 rounding, so a 1-ULP change in a chain cannot round away.
    sums: []u32,
    xs: []f32,
    slots: []Slot,
    tiles: std.ArrayList(Tile) = .empty,

    fn init(gpa: std.mem.Allocator, seed: u64, nw: u32, rp: u32, counts: []const u32) !Model {
        var prng = std.Random.DefaultPrng.init(seed);
        const r = prng.random();
        var rows: u32 = 0;
        const slots = try gpa.alloc(Slot, counts.len);
        errdefer gpa.free(slots);
        for (counts, slots) |c, *s| {
            s.* = .{ .first = rows, .count = c };
            rows += c;
        }
        const xrows = @max(rows, 1);
        const x = try gpa.alloc(u16, @as(usize, xrows) * K);
        errdefer gpa.free(x);
        for (x) |*v| v.* = wide(r);
        const pairs = try gpa.alloc(u32, rows);
        errdefer gpa.free(pairs);
        for (pairs, 0..) |*p, i| p.* = if (nw == 2) r.uintLessThan(u32, xrows * topk) else @intCast(i);
        var m = Model{ .gpa = gpa, .nw = nw, .rp = rp, .x = x, .pairs = pairs, .wp = undefined, .ws = undefined, .out = undefined, .sums = undefined, .xs = undefined, .slots = slots };
        for (0..2) |v| {
            m.wp[v] = try gpa.alloc(u8, N * K / 2);
            r.bytes(m.wp[v]);
            m.ws[v] = try gpa.alloc(u8, N * K / 32);
            for (m.ws[v]) |*s| s.* = r.intRangeAtMost(u8, 112, 136);
        }
        m.out = try gpa.alloc(u16, @as(usize, rows + guard_rows) * N);
        @memset(m.out, canary);
        m.sums = try gpa.alloc(u32, m.out.len * 2);
        @memset(m.sums, 0);
        m.xs = try gpa.alloc(f32, @as(usize, rp) * K);
        @memset(m.xs, poison);
        return m;
    }

    fn deinit(m: *Model) void {
        for (0..2) |v| {
            m.gpa.free(m.wp[v]);
            m.gpa.free(m.ws[v]);
        }
        for ([_][]u16{ m.x, m.out }) |s| m.gpa.free(s);
        m.gpa.free(m.pairs);
        m.gpa.free(m.sums);
        m.gpa.free(m.xs);
        m.gpa.free(m.slots);
        m.tiles.deinit(m.gpa);
    }

    fn total(m: *const Model) u32 {
        return @intCast(m.pairs.len);
    }

    /// The kernel's slot loop: whole tiles `count / RP * RP` on the full path, then one masked tail if any.
    fn run(m: *Model, walk: Walk) !void {
        for (m.slots, 0..) |s, si| {
            const whole = s.count / m.rp * m.rp;
            if (walk == .masked) {
                var r0: u32 = 0;
                while (r0 < s.count) : (r0 += m.rp) try m.tile(@intCast(si), r0, false);
                continue;
            }
            var r0: u32 = 0;
            while (r0 < whole) : (r0 += m.rp) try m.tile(@intCast(si), r0, true);
            if (whole < s.count) try m.tile(@intCast(si), whole, walk == .tail_full);
        }
    }

    /// One tile as the kernel runs it: stage rn rows (RP when full), eight chains a column, the tree, stores.
    fn tile(m: *Model, si: u32, r0: u32, full: bool) !void {
        const s = m.slots[si];
        try m.tiles.append(m.gpa, .{ .slot = si, .r0 = r0, .full = full });
        const rn = if (full) m.rp else @min(m.rp, s.count - r0);
        for (0..rn) |r| {
            const at = s.first + r0 + @as(u32, @intCast(r));
            if (at >= m.pairs.len) return error.ReadPastPairs;
            const src = if (m.nw == 2) m.pairs[at] / topk else at;
            if ((src + 1) * K > m.x.len) return error.ReadPastActivations;
            for (0..K) |i| m.xs[r * K + i] = f32Of(m.x[src * K + i]);
        }
        for (0..N) |n| {
            var lanes: [2][8][4]f32 = undefined;
            for (0..8) |c| {
                var acc: [2][4]f32 = undefined;
                chains(m, &acc, @intCast(n), @intCast(c), rn, full);
                for (0..2) |v| lanes[v][c] = acc[v];
            }
            for (0..m.rp) |r| {
                const g = tree8(lanes[0], r);
                const u = tree8(lanes[1], r);
                if (!(full or r < rn)) continue;
                const row = s.first + r0 + @as(u32, @intCast(r));
                if (row < s.first or row >= s.first + s.count) return error.WriteOutsideSlot;
                m.store(row, @intCast(n), g, u);
            }
        }
    }

    /// Lane c's chain for column n: groups c, c + 8, ..., 32 codes from zero in order, then an fma by the scale.
    fn chains(m: *const Model, acc: *[2][4]f32, n: u32, c: u32, rn: u32, full: bool) void {
        acc.* = .{ .{ 0, 0, 0, 0 }, .{ 0, 0, 0, 0 } };
        var g: u32 = c;
        while (g < K / 32) : (g += 8) {
            var p: [2][4]f32 = .{ .{ 0, 0, 0, 0 }, .{ 0, 0, 0, 0 } };
            for (0..2) |h| {
                var w: [2][16]f32 = undefined;
                for (0..m.nw) |v| for (0..8) |b| {
                    const f = fp4Pair(m.wp[v][n * K / 2 + 16 * g + 8 * h + b]);
                    w[v][2 * b] = f[0];
                    w[v][2 * b + 1] = f[1];
                };
                for (0..m.rp) |r| {
                    if (!full and r >= rn) break;
                    const x = m.xs[r * K + 32 * g + 16 * h ..][0..16];
                    for (0..16) |j| for (0..m.nw) |v| {
                        p[v][r] = @mulAdd(f32, x[j], w[v][j], p[v][r]);
                    };
                }
            }
            for (0..m.nw) |v| {
                const sc = e8m0(m.ws[v][n * K / 32 + g]);
                for (0..m.rp) |r| acc[v][r] = @mulAdd(f32, p[v][r], sc, acc[v][r]);
            }
        }
    }

    fn store(m: *Model, row: u32, n: u32, g: f32, u: f32) void {
        const at = @as(usize, row) * N + n;
        m.out[at] = m.epilogue(g, u);
        m.sums[2 * at] = @bitCast(g);
        m.sums[2 * at + 1] = @bitCast(u);
    }

    /// Down stores bf16 of its tree; gate/up stores SiTU of the two bf16-rounded trees.
    fn epilogue(m: *const Model, g: f32, u: f32) u16 {
        if (m.nw == 1) return bf16(g);
        const gv = f32Of(bf16(g));
        const uv = f32Of(bf16(u));
        const beta: f32 = 2.5;
        const lin: f32 = 6.0;
        return bf16(beta * std.math.tanh(gv / beta) * (1.0 / (1.0 + @exp(-gv))) * (lin * std.math.tanh(uv / lin)));
    }

    /// Row-at-a-time reference without tiles or masks: each row's own chains read from the activations directly.
    fn reference(m: *const Model, gpa: std.mem.Allocator) !Model {
        var one = m.*;
        one.tiles = .empty;
        one.rp = 1;
        one.out = try gpa.dupe(u16, m.out);
        @memset(one.out, canary);
        one.sums = try gpa.dupe(u32, m.sums);
        @memset(one.sums, 0);
        one.xs = try gpa.alloc(f32, K);
        for (m.slots) |s| for (0..s.count) |r| {
            const at = s.first + @as(u32, @intCast(r));
            const src = if (m.nw == 2) m.pairs[at] / topk else at;
            for (0..K) |i| one.xs[i] = f32Of(m.x[src * K + i]);
            for (0..N) |n| {
                var lanes: [2][8][4]f32 = undefined;
                for (0..8) |c| {
                    var acc: [2][4]f32 = undefined;
                    chains(&one, &acc, @intCast(n), @intCast(c), 1, false);
                    for (0..2) |v| lanes[v][c] = acc[v];
                }
                one.store(at, @intCast(n), tree8(lanes[0], 0), tree8(lanes[1], 0));
            }
        };
        return one;
    }

    fn deinitReference(one: *Model, gpa: std.mem.Allocator) void {
        gpa.free(one.out);
        gpa.free(one.sums);
        gpa.free(one.xs);
    }
};

/// A bf16 activation of random sign and mantissa over 2^-24..2^8, so a changed summation order changes the bits.
fn wide(r: std.Random) u16 {
    const exp: u32 = r.intRangeAtMost(u32, 127 - 24, 127 + 8);
    return @intCast((@as(u32, r.int(u1)) << 15) | (exp << 7) | r.int(u7));
}

/// The xor-1, 2, 4 butterfly over the eight chain lanes of one output (every lane ends with these bits).
fn tree8(lanes: [8][4]f32, r: usize) f32 {
    var v: [8]f32 = undefined;
    for (0..8) |c| v[c] = lanes[c][r];
    for ([_]usize{ 1, 2, 4 }) |d| {
        var next: [8]f32 = undefined;
        for (0..8) |c| next[c] = v[c] + v[c ^ d];
        v = next;
    }
    return v[0];
}

/// Two E2M1 codes of a byte as half bits scaled by 2^-14, low nibble first: the Metal decode's bit arithmetic.
fn fp4Pair(b: u8) [2]f32 {
    const x: u32 = b;
    const mags = ((x & 0x77) *% 0x00200200) & 0x0E000E00;
    const signs = ((x & 0x88) *% 0x01001000) & 0x80008000;
    const h: [2]f16 = @bitCast(mags | signs);
    return .{ h[0], h[1] };
}

fn e8m0(e: u8) f32 {
    return @bitCast((@as(u32, e) + 14) << 23);
}

fn f32Of(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

/// bf16 rounded to nearest even, NaN kept quiet: what a Metal `bfloat(float)` conversion stores.
fn bf16(f: f32) u16 {
    const u: u32 = @bitCast(f);
    if (std.math.isNan(f)) return @intCast((u >> 16) | 0x40);
    return @intCast((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16);
}

const count_sets = [_][]const u32{
    &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9 },
    &.{ 13, 4, 11, 0, 16, 1 },
    &.{ 5, 3, 17 },
    &.{ 12, 8, 4 },
    &.{ 31, 1, 2 },
};

test "whole tiles without padding masks give the masked kernel's bits and the row reference's (0 ULP)" {
    const gpa = std.testing.allocator;
    var checked: usize = 0;
    for ([_]u32{ 1, 2 }) |nw| for ([_]u32{ 1, 4 }) |rp| for (count_sets, 0..) |counts, ci| {
        const seed = 0x6B33_5850 + 97 * ci + 7 * rp + nw;
        var fast = try Model.init(gpa, seed, nw, rp, counts);
        defer fast.deinit();
        var slow = try Model.init(gpa, seed, nw, rp, counts);
        defer slow.deinit();
        try fast.run(.split);
        try slow.run(.masked);
        try std.testing.expectEqualSlices(u16, slow.out, fast.out);
        try std.testing.expectEqualSlices(u32, slow.sums, fast.sums);
        var want = try fast.reference(gpa);
        defer want.deinitReference(gpa);
        try std.testing.expectEqualSlices(u16, want.out, fast.out);
        try std.testing.expectEqualSlices(u32, want.sums, fast.sums);
        for (fast.out[fast.total() * N ..]) |v| try std.testing.expectEqual(canary, v);
        for (fast.out[0 .. fast.total() * N]) |v| try std.testing.expect(v != canary);
        checked += fast.total() * N;
    };
    try std.testing.expect(checked > 1000);
}

test "only a slot's last tile can be partial, it stays masked, and one-row tiles never need a mask" {
    const gpa = std.testing.allocator;
    for ([_]u32{ 1, 4 }) |rp| for (count_sets) |counts| {
        var m = try Model.init(gpa, 11, 1, rp, counts);
        defer m.deinit();
        try m.run(.split);
        var full: [16]u32 = @splat(0);
        var tails: [16]u32 = @splat(0);
        for (m.tiles.items) |t| {
            const s = m.slots[t.slot];
            if (t.full) {
                try std.testing.expect(t.r0 + rp <= s.count);
                try std.testing.expectEqual(@as(u32, 0), tails[t.slot]);
                full[t.slot] += 1;
            } else {
                try std.testing.expectEqual(s.count / rp * rp, t.r0);
                try std.testing.expect(s.count - t.r0 > 0 and s.count - t.r0 < rp);
                tails[t.slot] += 1;
            }
        }
        for (m.slots, 0..) |s, i| {
            try std.testing.expectEqual(s.count / rp, full[i]);
            try std.testing.expectEqual(@intFromBool(s.count % rp != 0), tails[i]);
            if (rp == 1) try std.testing.expectEqual(@as(u32, 0), tails[i]);
        }
    };
}

test "planted fault: a tail run on the full path reads past its slot's pairs or writes into the next slot" {
    const gpa = std.testing.allocator;
    var caught: usize = 0;
    for ([_]u32{ 1, 2 }) |nw| for (count_sets) |counts| {
        var m = try Model.init(gpa, 23, nw, 4, counts);
        defer m.deinit();
        const any_tail = for (counts) |c| {
            if (c % 4 != 0) break true;
        } else false;
        if (!any_tail) {
            try m.run(.tail_full);
            continue;
        }
        const err = m.run(.tail_full);
        if (err) |_| return error.PlantedFaultMissed else |e| try std.testing.expect(e == error.WriteOutsideSlot or e == error.ReadPastPairs);
        caught += 1;
    };
    try std.testing.expect(caught >= 8);
    var last = try Model.init(gpa, 29, 1, 4, &.{ 8, 6 });
    defer last.deinit();
    try std.testing.expectError(error.ReadPastPairs, last.run(.tail_full));
    var middle = try Model.init(gpa, 31, 1, 4, &.{ 6, 8 });
    defer middle.deinit();
    try std.testing.expectError(error.WriteOutsideSlot, middle.run(.tail_full));
    var one_row = try Model.init(gpa, 37, 2, 1, &.{ 3, 1, 5 });
    defer one_row.deinit();
    try one_row.run(.tail_full);
}

test "masked tails over poisoned and stale staging rows keep the reference bits and store nothing past the slot" {
    const gpa = std.testing.allocator;
    for ([_]u32{ 1, 2 }) |nw| {
        var m = try Model.init(gpa, 41, nw, 4, &.{ 3, 2, 7, 1 });
        defer m.deinit();
        try m.run(.split);
        var want = try m.reference(gpa);
        defer want.deinitReference(gpa);
        try std.testing.expectEqualSlices(u16, want.out, m.out);
        try std.testing.expectEqualSlices(u32, want.sums, m.sums);
        for (m.out[0 .. m.total() * N]) |v| try std.testing.expect(!std.math.isNan(f32Of(v)));
        for (m.out[m.total() * N ..]) |v| try std.testing.expectEqual(canary, v);
    }
}

test "bf16 and fp4 helpers match their Metal definitions on fixed bits" {
    try std.testing.expectEqual(@as(u16, 0x3F80), bf16(1.0));
    try std.testing.expectEqual(@as(u16, 0x3F80), bf16(@bitCast(@as(u32, 0x3F808000))));
    try std.testing.expectEqual(@as(u16, 0x3F82), bf16(@bitCast(@as(u32, 0x3F818000))));
    const codes = [_]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };
    for (0..16) |lo| {
        const f = fp4Pair(@intCast(lo | 0x90));
        const mag = codes[lo & 7] / 16384.0;
        try std.testing.expectEqual(if (lo & 8 != 0) -mag else mag, f[0]);
        try std.testing.expectEqual(-codes[1] / 16384.0, f[1]);
    }
    try std.testing.expectEqual(@as(f32, 16384.0), e8m0(127));
}

test {
    _ = contract;
}
