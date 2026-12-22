//! Shared KV past 16 lanes: main's bytes kept at 1 to 16 lanes, and every lane equal to its solo run at 1 to 128.
const std = @import("std");
const kv = @import("shared_kv.zig");
const reads = @import("kv_reads.zig");
const digest = @import("shared_kv_digest.zig").digest;
const t = std.testing;

fn beginBools(c: *kv.Cache, gpa: std.mem.Allocator, bits: []const bool) anyerror!kv.Round {
    var m = try c.shape.mask(gpa, false);
    defer m.deinit(gpa);
    for (bits, 0..) |b, i| m.setValue(i, b);
    return c.begin(m);
}

/// SHA-256 of the seeded schedule in shared_kv_digest.zig, run on main (1ce28b9630b) with its u16 lane masks.
const pins = [_]struct { lanes: usize, seed: u64, hex: *const [64]u8 }{
    .{ .lanes = 1, .seed = 7, .hex = "341d71200790947cb44f63425a7a85e04fc845b9da19497636e2f8bea1c08e95" },
    .{ .lanes = 1, .seed = 1213, .hex = "8b96882892d043848516ff4801bce63afa04628c6a6fdeca6767661eb221f393" },
    .{ .lanes = 2, .seed = 7, .hex = "52d6e4ba581afa9fd7635a56f4f7ac7bacde6c679358a39e366fa85e5a4e516f" },
    .{ .lanes = 2, .seed = 1213, .hex = "ded1ccea2ccca5ebad877915d17614b92b609a3c6f490640827c586a95c68e04" },
    .{ .lanes = 3, .seed = 7, .hex = "b6100be1c206791c7797aedfe992d4f80c70a2de06ac3ea9ff5db2329ab497f8" },
    .{ .lanes = 3, .seed = 1213, .hex = "711a15c5c5914588cd36c1c2959eaaf4d381c94e8f2954f8cbb886335b89f45c" },
    .{ .lanes = 8, .seed = 7, .hex = "499996b3c849dbef434d6fd8e00598bd2fb6e4725b2e40dd35308a369d47c3a3" },
    .{ .lanes = 8, .seed = 1213, .hex = "aec97fb30bda9eb0fdc40ff7f17855fab86950b30602d739792218ddb1e70aaf" },
    .{ .lanes = 16, .seed = 7, .hex = "37b1c9d475f1f19cc1c01293512cf6a75ad199b964b40138b0a2ed30f9f650b2" },
    .{ .lanes = 16, .seed = 1213, .hex = "392211f11660d420ce5f099b7e70c6851dc5a5170c36774b61c5b3bf065ecf37" },
};

test "unbounded shared kv: 1 to 16 lanes reproduce main's storage, mask, position and attention bytes" {
    for (pins) |pin| {
        const got = try digest(t.allocator, beginBools, pin.lanes, 6, pin.seed);
        try t.expectEqualStrings(pin.hex, &std.fmt.bytesToHex(got, .lower));
    }
}

/// One read whose `@exp` arguments sit on every edge: a first slot (peak -inf), a tie, a zero decay and a new max.
const crafted = struct {
    const prompt_k: [8]u16 = @splat(0x4000); // +2 keys: dot 8 per query
    const prompt_v: [8]u16 = .{ 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x4000, 0x4000, 0x4000, 0x4000 }; // 1.0 then 2.0
    const ktab: [reads.cap]u16 = .{
        0x4000, 0x0000, 0xc000, 0xc080, 0x4080, 0xc100, 0x4100, 0x4180, // +2 0 -2 -4 +4 -8 +8 +16
        0x3f00, 0xbf80, 0xbf00, 0xc180, 0x3f80, 0x4000, 0xc000, 0x0000, // .5 -1 -.5 -16 +1 +2 -2 0
    };
    const vtab: [reads.cap]u16 = .{
        0x4040, 0x4080, 0x7f7f, 0x40a0, 0x40c0, 0x40e0, 0x4100, 0x7f7f, // 3 4 3.4e38 5 6 7 8 3.4e38
        0x0001, 0x3f80, 0xbf80, 0x4040, 0x4000, 0x4080, 0x3f00, 0xc000,
    };

    /// Prompt keys are +2 and every query is ones: two prompt scores tie at 8*scale, a lane's own is 4*ktab*scale.
    fn run(gpa: std.mem.Allocator, scale: f32, out: *[reads.cap * 4]f32) !void {
        var c = try kv.Cache.init(gpa, .{ .lanes = reads.cap, .prompt_capacity = 2, .round_capacity = 1, .kv_heads = 1, .head_dim = 4 });
        defer c.deinit();
        try c.appendPrompt(&.{ 1, 2 }, &prompt_k, &prompt_v);
        var m = try c.shape.mask(gpa, true);
        defer m.deinit(gpa);
        const r = try c.begin(m);
        for (0..reads.cap) |lane| {
            const k: [4]u16 = @splat(ktab[lane]);
            const v: [4]u16 = @splat(vtab[lane]);
            try c.put(r, lane, @intCast(10 + lane), &k, &v);
        }
        const view = try c.current(r);
        var slots: [reads.cap][3]u32 = undefined;
        var sel: [reads.cap]reads.Selection = undefined;
        for (0..reads.cap) |lane| {
            slots[lane] = .{ 0, 1, @intCast(2 + lane) };
            sel[lane] = .{ .lane = @intCast(lane), .slots = &slots[lane] };
        }
        const q: [reads.cap * 4]f32 = @splat(1);
        const got = try kv.attendShared(gpa, &c, view, 0, &q, &sel, scale);
        defer gpa.free(got.output);
        @memcpy(out, got.output);
    }

    /// Closed form for the three selected rows: their prompt numerator is exactly 3 and mass exactly 2.
    fn reference(scale: f32, out: *[reads.cap * 4]f32) void {
        @setFloatMode(.strict);
        for (ktab, vtab, 0..) |k, v, lane| {
            const key: f32 = @bitCast(@as(u32, k) << 16);
            const value: f32 = @bitCast(@as(u32, v) << 16);
            const peak: f32 = 8 * scale;
            const score: f32 = 4 * key * scale;
            const next = @max(peak, score);
            var args = [_]f32{ peak - next, score - next };
            std.mem.doNotOptimizeAway(&args); // use this runtime's expf, rather than a comptime-folded constant
            const decay = @exp(args[0]);
            const weight = @exp(args[1]);
            const mass: f32 = 2 * decay + weight;
            const numerator: f32 = 3 * decay + value * weight;
            @memset(out[lane * 4 ..][0..4], numerator / mass);
        }
    }
};

test "unbounded shared kv: first slot, tie and underflowed decay keep exact attention bits" {
    var out: [reads.cap * 4]f32 = undefined;
    const scale: f32 = 103.9 / @as(f32, 16); // -16*scale is subnormal; -24*scale underflows
    try crafted.run(t.allocator, scale, &out);
    // Lane 0 ties the peak: three weights of exactly 1.0, mass 3.0, so (1+2+3)/3 = 2.0.
    try t.expectEqual(@as(f32, 2), out[0]);
    // Lane 1 sits below the peak: a decay of exactly 1 and a weight under half an ulp of 3.0 keep the prompt mean.
    try t.expectEqual(@as(f32, 1.5), out[4]);
    // Lane 2 amplifies a subnormal: compare exact bytes with the active runtime's expf result.
    var expected: [reads.cap * 4]f32 = undefined;
    crafted.reference(scale, &expected);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(expected[8..12]), std.mem.sliceAsBytes(out[8..12]));
    // Lane 3 underflows its weight to zero: the prompt pair keeps its exact mean, (1+2)/2 = 1.5.
    try t.expectEqual(@as(f32, 1.5), out[12]);
    // Lane 4 becomes the new max: the decayed prompt mass rounds away and its own value survives.
    try t.expectEqual(@as(f32, 6), out[16]);
    // Lane 5's weight underflows: lane 3's mean again.
    try t.expectEqual(@as(f32, 1.5), out[20]);
    // Lane 6 raises the peak past the decay's range: only its own value is left.
    try t.expectEqual(@as(f32, 8), out[24]);
    // Lane 7 lifts the peak to 16*4*scale, discarding all earlier mass: the bf16 widens bit for bit.
    try t.expectEqual(@as(f32, @bitCast(@as(u32, 0x7f7f0000))), out[28]);
    for (0..4) |j| try t.expectEqual(out[0], out[j]); // one key per dim: lane 0's four dims agree
    // Every output byte agrees with an independent closed form, using the same runtime and precision.
    for ([_]f32{ 103.9 / @as(f32, 16), 87.4 / @as(f32, 16), 1, 0.0625, 1e-3 }) |s| {
        try crafted.run(t.allocator, s, &out);
        crafted.reference(s, &expected);
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&expected), std.mem.sliceAsBytes(&out));
    }
}

/// What a parity run records for one lane's participation in one round, before the round commits or aborts.
const Seen = struct { mask: []u8, out: []f32 };

pub const Run = struct {
    gpa: std.mem.Allocator,
    lanes: usize,
    rounds: usize,
    prompt: usize,
    seed: u64,
    seen: []std.ArrayList(Seen), // a lane's rounds in order

    pub fn init(gpa: std.mem.Allocator, lanes: usize, rounds: usize, seed: u64) !Run {
        const seen = try gpa.alloc(std.ArrayList(Seen), lanes);
        for (seen) |*s| s.* = .empty;
        return .{ .gpa = gpa, .lanes = lanes, .rounds = rounds, .prompt = 3 + lanes % 4, .seed = seed, .seen = seen };
    }
    pub fn deinit(r: *Run) void {
        for (r.seen) |*list| {
            for (list.items) |s| {
                r.gpa.free(s.mask);
                r.gpa.free(s.out);
            }
            list.deinit(r.gpa);
        }
        r.gpa.free(r.seen);
    }
    pub fn shape(r: Run, lanes: usize) kv.Shape {
        return .{ .lanes = lanes, .prompt_capacity = r.prompt, .round_capacity = r.rounds, .kv_heads = 1, .head_dim = 4 };
    }
    /// Whether `lane` takes part in schedule round `i`, and whether round `i` aborts: a pure function of the seed.
    pub fn active(r: Run, i: usize, lane: usize) bool {
        if (lane == i % r.lanes) return true; // never an empty round
        return mix(r.seed, i, lane, 1) % 4 != 0;
    }
    pub fn aborts(r: Run, i: usize) bool {
        return mix(r.seed, i, 0, 2) % 5 == 0;
    }
    /// The schedule's rounds, aborted ones included, until `rounds` commit (each round has an active lane).
    pub fn end(r: Run) usize {
        var commits: usize = 0;
        var i: usize = 0;
        while (commits < r.rounds) : (i += 1) commits += @intFromBool(!r.aborts(i));
        return i;
    }
    /// The rounds `lane` commits in.
    pub fn committedBy(r: Run, lane: usize) usize {
        var n: usize = 0;
        for (0..r.end()) |i| n += @intFromBool(r.active(i, lane) and !r.aborts(i));
        return n;
    }
};

fn mix(seed: u64, a: usize, b: usize, c: u64) u64 {
    var x = seed ^ (@as(u64, a) *% 0x9e3779b97f4a7c15) ^ (@as(u64, b) *% 0xc2b2ae3d27d4eb4f) ^ (c *% 0x165667b19e3779f9);
    x ^= x >> 31;
    x *%= 0xbf58476d1ce4e5b9;
    return x ^ (x >> 29);
}

/// A bf16 in [1, 2) for lane `lane`'s `nth` write (or prompt row when `lane` is maxInt), element `j`.
fn bf16(seed: u64, lane: usize, nth: usize, j: usize) u16 {
    return 0x3f80 | @as(u16, @truncate(mix(seed, lane *% 977 +% nth, j, 3) & 0x7f));
}

fn fillPrompt(c: *kv.Cache, r: Run) !void {
    const row = c.shape.rowElements();
    const ids = try r.gpa.alloc(u32, r.prompt);
    defer r.gpa.free(ids);
    const k = try r.gpa.alloc(u16, r.prompt * row);
    defer r.gpa.free(k);
    const v = try r.gpa.alloc(u16, r.prompt * row);
    defer r.gpa.free(v);
    for (ids, 0..) |*x, i| x.* = @intCast(500 + i);
    for (k, v, 0..) |*x, *y, i| {
        x.* = bf16(r.seed, std.math.maxInt(usize), i, 0);
        y.* = bf16(r.seed, std.math.maxInt(usize), i, 1);
    }
    try c.appendPrompt(ids, k, v);
}

/// The schedule on `c` (every lane, or the `solo` lane alone), recording `Seen`s; `plant` runs after the first commit.
pub fn play(c: *kv.Cache, r: *Run, solo: ?usize, plant: ?*const fn (*kv.Cache) void) !void {
    try fillPrompt(c, r.*);
    const row = c.shape.rowElements();
    const k = try r.gpa.alloc(u16, row);
    defer r.gpa.free(k);
    const v = try r.gpa.alloc(u16, row);
    defer r.gpa.free(v);
    const nth = try r.gpa.alloc(usize, r.lanes); // a lane's writes so far, aborted ones included
    defer r.gpa.free(nth);
    @memset(nth, 0);
    var m = try c.shape.mask(r.gpa, false);
    defer m.deinit(r.gpa);
    for (0..r.end()) |i| {
        var any = false;
        for (0..r.lanes) |lane| if (solo == null or solo.? == lane) {
            const on = r.active(i, lane);
            m.setValue(if (solo == null) lane else 0, on);
            any = any or on;
        };
        if (!any) continue;
        const round = try c.begin(m);
        for (0..r.lanes) |order| {
            const lane = (order * 7 + i) % r.lanes; // an interleaved write order
            if (solo != null and solo.? != lane) continue;
            const at = if (solo == null) lane else 0;
            if (!m.isSet(at)) continue;
            for (k, v, 0..) |*x, *y, j| {
                x.* = bf16(r.seed, lane, nth[lane], j);
                y.* = bf16(r.seed, lane, nth[lane], j + row);
            }
            try c.put(round, at, @intCast(10_000 + lane * 1000 + nth[lane]), k, v);
            nth[lane] += 1;
        }
        try observe(c, r, round, &m, solo);
        if (r.aborts(i)) try c.abort(round) else {
            try c.commit(round);
            if (plant) |p| if (c.rounds == 1) p(c);
        }
    }
}

/// Each active lane's visibility over the prompt and its own written slots, and its sparse read of them.
fn observe(c: *kv.Cache, r: *Run, round: kv.Round, m: *const kv.Mask, solo: ?usize) !void {
    const view = try c.current(round);
    const rows = c.shape.lanes;
    const full = try r.gpa.alloc(u8, rows * view.keys);
    defer r.gpa.free(full);
    try c.visibility(view, rows, full);
    var entries: std.ArrayList(reads.Selection) = .empty;
    defer entries.deinit(r.gpa);
    var owners: std.ArrayList(usize) = .empty;
    defer owners.deinit(r.gpa);
    var slots: std.ArrayList([]u32) = .empty;
    defer {
        for (slots.items) |s| r.gpa.free(s);
        slots.deinit(r.gpa);
    }
    var it = m.iterator(.{});
    while (it.next()) |at| {
        const lane = solo orelse at;
        var own: std.ArrayList(u32) = .empty;
        defer own.deinit(r.gpa);
        var mask: std.ArrayList(u8) = .empty;
        defer mask.deinit(r.gpa);
        for (0..view.keys) |slot| {
            const mine = slot < c.prompt_len or (slot - c.prompt_len) % rows == at;
            if (!mine) continue;
            const bit = full[at * view.keys + slot];
            if (slot >= c.prompt_len and bit == 0) continue; // a hole: the lane sat a round out
            try mask.append(r.gpa, bit);
            if (bit != 0) try own.append(r.gpa, @intCast(slot));
        }
        const s = try own.toOwnedSlice(r.gpa);
        try slots.append(r.gpa, s);
        try entries.append(r.gpa, .{ .lane = @intCast(at), .slots = s });
        try owners.append(r.gpa, lane);
        try r.seen[lane].append(r.gpa, .{ .mask = try mask.toOwnedSlice(r.gpa), .out = &.{} });
    }
    var start: usize = 0;
    while (start < entries.items.len) : (start += reads.cap) {
        const pass = entries.items[start..@min(entries.items.len, start + reads.cap)];
        const q = try r.gpa.alloc(f32, pass.len * c.shape.head_dim);
        defer r.gpa.free(q);
        for (pass, 0..) |_, p| for (0..c.shape.head_dim) |j| {
            const lane = owners.items[start + p];
            q[p * c.shape.head_dim + j] = @as(f32, @floatFromInt(mix(r.seed, lane, r.seen[lane].items.len, j) % 1000)) / 500 - 1;
        };
        const result = try kv.attendShared(r.gpa, c, view, 0, q, pass, 0.5);
        defer r.gpa.free(result.output);
        for (pass, 0..) |_, p| {
            const lane = owners.items[start + p];
            const last = &r.seen[lane].items[r.seen[lane].items.len - 1];
            last.out = try r.gpa.dupe(f32, result.output[p * c.shape.head_dim ..][0..c.shape.head_dim]);
        }
    }
}

pub const Mismatch = error{ RoundCount, VisibilityMismatch, AttentionMismatch, TokenMismatch, PositionMismatch, KvMismatch, ValidMismatch };

/// Lane `lane` of the shared run against its solo run: every round's view and read, then its committed rows.
pub fn compare(shared: *const kv.Cache, sr: *const Run, solo: *const kv.Cache, or_: *const Run, lane: usize) Mismatch!void {
    const a = sr.seen[lane].items;
    const b = or_.seen[lane].items;
    if (a.len != b.len) return error.RoundCount;
    for (a, b) |x, y| {
        if (!std.mem.eql(u8, x.mask, y.mask)) return error.VisibilityMismatch;
        if (!std.mem.eql(u8, std.mem.sliceAsBytes(x.out), std.mem.sliceAsBytes(y.out))) return error.AttentionMismatch;
    }
    const row = shared.shape.rowElements();
    var n: usize = 0;
    for (0..shared.committed().keys) |slot| {
        const mine = slot < shared.prompt_len or (slot - shared.prompt_len) % shared.shape.lanes == lane;
        if (!mine) continue;
        if (slot >= shared.prompt_len and shared.valid[slot] == 0) continue;
        if (n >= solo.committed().keys) return error.ValidMismatch;
        if (shared.valid[slot] != solo.valid[n]) return error.ValidMismatch;
        if (shared.tokens[slot] != solo.tokens[n]) return error.TokenMismatch;
        if (shared.positions[slot] != solo.positions[n]) return error.PositionMismatch;
        if (!std.mem.eql(u16, shared.k[slot * row ..][0..row], solo.k[n * row ..][0..row])) return error.KvMismatch;
        if (!std.mem.eql(u16, shared.v[slot * row ..][0..row], solo.v[n * row ..][0..row])) return error.KvMismatch;
        n += 1;
    }
    if (n != solo.committed().keys) return error.ValidMismatch;
    if ((shared.position(lane) catch return error.PositionMismatch) != (solo.position(0) catch return error.PositionMismatch)) return error.PositionMismatch;
}

/// A shared run of `lanes` lanes and every lane's solo run, compared; `plant` corrupts the shared cache first.
pub fn parity(gpa: std.mem.Allocator, lanes: usize, rounds: usize, seed: u64, plant: ?*const fn (*kv.Cache) void) Mismatch!void {
    return parityOr(gpa, lanes, rounds, seed, plant) catch |e| switch (e) {
        error.RoundCount, error.VisibilityMismatch, error.AttentionMismatch, error.TokenMismatch, error.PositionMismatch, error.KvMismatch, error.ValidMismatch => |m| m,
        else => @panic(@errorName(e)),
    };
}

fn parityOr(gpa: std.mem.Allocator, lanes: usize, rounds: usize, seed: u64, plant: ?*const fn (*kv.Cache) void) !void {
    var sr = try Run.init(gpa, lanes, rounds, seed);
    defer sr.deinit();
    var shared = try kv.Cache.init(gpa, sr.shape(lanes));
    defer shared.deinit();
    try play(&shared, &sr, null, plant);
    for (0..lanes) |lane| {
        var or_ = try Run.init(gpa, lanes, rounds, seed);
        defer or_.deinit();
        var one = or_.shape(1);
        one.round_capacity = @max(1, or_.committedBy(lane));
        var solo = try kv.Cache.init(gpa, one);
        defer solo.deinit();
        try play(&solo, &or_, lane, null);
        try compare(&shared, &sr, &solo, &or_, lane);
    }
}

test {
    _ = @import("shared_kv_scale_test.zig");
}
