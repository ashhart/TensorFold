//! Deterministic property testing: a seeded SplitMix64 generator, edge-biased values and greedy shrinking.
const std = @import("std");

/// SplitMix64: one 64-bit state word, so a printed seed replays the exact same draws on every target.
pub const Rng = struct {
    state: u64,

    pub fn init(seed: u64) Rng {
        return .{ .state = seed };
    }

    pub fn nextU64(self: *Rng) u64 {
        self.state +%= 0x9e37_79b9_7f4a_7c15;
        var z = self.state;
        z = (z ^ (z >> 30)) *% 0xbf58_476d_1ce4_e5b9;
        z = (z ^ (z >> 27)) *% 0x94d0_49bb_1331_11eb;
        return z ^ (z >> 31);
    }

    /// A uniform value in `[lo, hi]`; rejection keeps every value equally likely for any span.
    pub fn range(self: *Rng, comptime T: type, lo: T, hi: T) T {
        const U = Unsigned(T);
        std.debug.assert(lo <= hi);
        const span: u64 = @as(U, @bitCast(hi -% lo));
        if (span == std.math.maxInt(u64)) return @bitCast(@as(U, @truncate(self.nextU64())));
        const n = span + 1;
        const reject_below = (0 -% n) % n;
        while (true) {
            const x = self.nextU64();
            if (x >= reject_below) return lo +% @as(T, @bitCast(@as(U, @intCast(x % n))));
        }
    }

    pub fn boolChance(self: *Rng, num: u64, den: u64) bool {
        std.debug.assert(den > 0 and num <= den);
        return self.range(u64, 0, den - 1) < num;
    }

    pub fn fillBytes(self: *Rng, buf: []u8) void {
        var i: usize = 0;
        while (i < buf.len) : (i += 8) {
            const word: [8]u8 = @bitCast(std.mem.nativeToLittle(u64, self.nextU64()));
            @memcpy(buf[i..][0..@min(8, buf.len - i)], word[0..@min(8, buf.len - i)]);
        }
    }
};

fn Unsigned(comptime T: type) type {
    const bits = @typeInfo(T).int.bits;
    if (bits == 0 or bits > 64) @compileError("prop handles integers of 1 to 64 bits");
    return @Int(.unsigned, bits);
}

/// Boundaries (0, 1, -1, min, max), powers of two and their neighbours, or a uniform value, by one draw.
pub fn genInt(comptime T: type, rng: *Rng) T {
    const U = Unsigned(T);
    const bits = @typeInfo(T).int.bits;
    switch (rng.range(u8, 0, 7)) {
        0, 1 => {
            const edges = [_]U{ 0, 1, std.math.maxInt(U), @bitCast(@as(T, std.math.minInt(T))), @bitCast(@as(T, std.math.maxInt(T))) };
            return @bitCast(edges[rng.range(usize, 0, edges.len - 1)]);
        },
        2, 3 => {
            const shift: std.math.Log2Int(U) = @intCast(rng.range(u16, 0, bits - 1));
            const delta: U = @truncate(@as(u64, rng.range(u8, 0, 2)));
            return @bitCast((@as(U, 1) << shift) +% delta -% 1);
        },
        else => return @bitCast(@as(U, @truncate(rng.nextU64()))),
    }
}

/// IEEE-754 binary32 patterns a rounding, NaN or tie bug trips on; 2^-30 is 0x30800000, 1e-40 is 0x000116c2.
pub const f32_edges = [_]u32{
    0x0000_0000, 0x8000_0000, 0x7fc0_0000, 0xffc0_0000, 0x7fc0_0001, 0x7f80_0001, 0x7f80_0000, 0xff80_0000,
    0x0000_0001, 0x8000_0001, 0x007f_ffff, 0x0080_0000, 0x0000_8000, 0x3080_0000, 0x0001_16c2, 0x7f7f_ffff,
    0x3f80_8000, 0x3f81_8000, 0x3f80_8001, 0x3f80_7fff, 0x7f7f_8000, 0x7f7e_8000, 0x0000_8001, 0xc1b5_04f3,
};

pub fn genF32Edge(rng: *Rng) f32 {
    if (rng.boolChance(1, 2)) return @bitCast(f32_edges[rng.range(usize, 0, f32_edges.len - 1)]);
    const sign: u32 = @as(u32, @intFromBool(rng.boolChance(1, 2))) << 31;
    const exponent: u32 = @as(u32, rng.range(u8, 0, 254)) << 23;
    return @bitCast(sign | exponent | @as(u32, @truncate(rng.nextU64() & 0x7f_ffff)));
}

pub const bf16_edges = [_]u16{
    0x0000, 0x8000, 0x7f80, 0xff80, 0x7fc0, 0xffc0, 0x7f81, 0x0001,
    0x8001, 0x007f, 0x0080, 0x7f7f, 0xff7f, 0x3f80, 0x3080, 0x0100,
};

pub fn genBf16Bits(rng: *Rng) u16 {
    switch (rng.range(u8, 0, 3)) {
        0 => return bf16_edges[rng.range(usize, 0, bf16_edges.len - 1)],
        1 => {
            const exps = [_]u16{ 0x00, 0x01, 0x7e, 0x7f, 0x80, 0xfe, 0xff };
            const sign: u16 = @as(u16, @intFromBool(rng.boolChance(1, 2))) << 15;
            return sign | (exps[rng.range(usize, 0, exps.len - 1)] << 7) | rng.range(u16, 0, 0x7f);
        },
        else => return @truncate(rng.nextU64()),
    }
}

/// Binary search from `value` toward 0 for the smallest magnitude `pred.fails` still rejects; `value` must fail.
pub fn shrinkInt(comptime T: type, value: T, pred: anytype) struct { value: T, steps: usize } {
    const r = shrinkIntBounded(T, value, pred, std.math.maxInt(usize));
    return .{ .value = r.value, .steps = r.steps };
}

/// `shrinkInt` that stops after `max_steps` accepted reductions, returning the last still-failing value.
pub fn shrinkIntBounded(comptime T: type, value: T, pred: anytype, max_steps: usize) struct { value: T, steps: usize } {
    if (value == 0 or max_steps == 0) return .{ .value = value, .steps = 0 };
    if (pred.fails(@as(T, 0))) return .{ .value = 0, .steps = 1 };
    var pass: i128 = 0;
    var fail: i128 = value;
    var steps: usize = 0;
    while (@abs(fail - pass) > 1 and steps < max_steps) {
        const mid = pass + @divTrunc(fail - pass, 2);
        if (pred.fails(@as(T, @intCast(mid)))) {
            fail = mid;
            steps += 1;
        } else pass = mid;
    }
    return .{ .value = @intCast(fail), .steps = steps };
}

pub fn ShrunkSlice(comptime T: type) type {
    return struct {
        items: []T,
        steps: usize,

        pub fn deinit(self: @This(), gpa: std.mem.Allocator) void {
            gpa.free(self.items);
        }
    };
}

pub fn shrinkSlice(comptime T: type, gpa: std.mem.Allocator, input: []const T, pred: anytype) !ShrunkSlice(T) {
    return shrinkSliceBounded(T, gpa, input, pred, (Config{}).max_shrink_steps);
}

/// Halving deletion, adjacent merges, then per-element shrinking, until a fixpoint or `max_steps` accepted steps.
pub fn shrinkSliceBounded(comptime T: type, gpa: std.mem.Allocator, input: []const T, pred: anytype, max_steps: usize) !ShrunkSlice(T) {
    const cur = try gpa.dupe(T, input);
    defer gpa.free(cur);
    const scratch = try gpa.alloc(T, input.len);
    defer gpa.free(scratch);
    var len = input.len;
    var steps: usize = 0;
    var progress = true;
    while (progress and steps < max_steps) {
        progress = false;
        var chunk = len / 2;
        while (chunk >= 1 and steps < max_steps) {
            var removed = false;
            var start: usize = 0;
            while (start < len and steps < max_steps) {
                const end = @min(start + chunk, len);
                @memcpy(scratch[0..start], cur[0..start]);
                @memcpy(scratch[start .. len - (end - start)], cur[end..len]);
                const cand = scratch[0 .. len - (end - start)];
                if (pred.fails(@as([]const T, cand))) {
                    @memcpy(cur[0..cand.len], cand);
                    len = cand.len;
                    steps += 1;
                    removed = true;
                } else start += chunk;
            }
            if (removed) chunk = @min(chunk, len / 2) else chunk = if (chunk == 3) 2 else chunk / 2;
            progress = progress or removed;
        }
        var i: usize = 0;
        while (i + 1 < len and steps < max_steps) : (i += 1) {
            scratch[i] = std.math.add(T, cur[i], cur[i + 1]) catch continue;
            @memcpy(scratch[0..i], cur[0..i]);
            @memcpy(scratch[i + 1 .. len - 1], cur[i + 2 .. len]);
            if (!pred.fails(@as([]const T, scratch[0 .. len - 1]))) continue;
            @memcpy(cur[0 .. len - 1], scratch[0 .. len - 1]);
            len -= 1;
            steps += 1;
            progress = true;
        }
        for (0..len) |at| {
            if (steps >= max_steps) break;
            const elem: ElementPred(T, @TypeOf(pred)) = .{ .items = cur[0..len], .at = at, .pred = pred };
            const r = shrinkIntBounded(T, cur[at], elem, max_steps - steps);
            if (r.value == cur[at]) continue;
            cur[at] = r.value;
            steps += r.steps;
            progress = true;
        }
    }
    return .{ .items = try gpa.dupe(T, cur[0..len]), .steps = steps };
}

fn ElementPred(comptime T: type, comptime P: type) type {
    return struct {
        items: []T,
        at: usize,
        pred: P,

        pub fn fails(self: @This(), x: T) bool {
            const saved = self.items[self.at];
            defer self.items[self.at] = saved;
            self.items[self.at] = x;
            return self.pred.fails(@as([]const T, self.items));
        }
    };
}

pub const Config = struct { seed: u64 = 0x5446_5052_4f50_0001, cases: usize = 256, max_shrink_steps: usize = 256 };

/// `seed` is the failing case's own seed: `Rng.init(seed)` regenerates its input with no earlier cases.
pub const FailureReport = struct { seed: u64, case_index: usize, shrink_steps: usize };

pub fn formatFailure(buf: []u8, report: FailureReport) ![]const u8 {
    return std.fmt.bufPrint(buf, "prop: case {d} failed after {d} shrink steps; replay with .seed = 0x{x:0>16}", .{
        report.case_index, report.shrink_steps, report.seed,
    });
}

pub fn caseSeed(seed: u64, case_index: usize) u64 {
    var rng = Rng.init(seed ^ (@as(u64, case_index) *% 0xd1b5_4a32_d192_ed03));
    return rng.nextU64();
}

/// Runs `body.run(rng, case_index)` per case; the first error prints a replayable report and is returned.
pub fn check(config: Config, body: anytype) !void {
    for (0..config.cases) |i| {
        const case_seed = caseSeed(config.seed, i);
        var rng = Rng.init(case_seed);
        body.run(&rng, i) catch |err| {
            var buf: [160]u8 = undefined;
            const line = try formatFailure(&buf, .{ .seed = case_seed, .case_index = i, .shrink_steps = 0 });
            std.debug.print("{s} ({t})\n", .{ line, err });
            return err;
        };
    }
}

pub fn Failure(comptime T: type) type {
    return struct { report: FailureReport, minimal: ShrunkSlice(T) };
}

/// Slice properties: `gen.gen(rng, gpa)` makes an owned input, `pred.fails` flags a counterexample to shrink.
pub const Runner = struct {
    config: Config = .{},

    pub fn run(self: Runner, comptime T: type, gpa: std.mem.Allocator, gen: anytype, pred: anytype) !?Failure(T) {
        for (0..self.config.cases) |i| {
            if (try self.replay(T, gpa, caseSeed(self.config.seed, i), i, gen, pred)) |failure| return failure;
        }
        return null;
    }

    pub fn replay(self: Runner, comptime T: type, gpa: std.mem.Allocator, seed: u64, i: usize, gen: anytype, pred: anytype) !?Failure(T) {
        var rng = Rng.init(seed);
        const input: []T = try gen.gen(&rng, gpa);
        defer gpa.free(input);
        if (!pred.fails(@as([]const T, input))) return null;
        const shrunk = try shrinkSliceBounded(T, gpa, input, pred, self.config.max_shrink_steps);
        return .{ .report = .{ .seed = seed, .case_index = i, .shrink_steps = shrunk.steps }, .minimal = shrunk };
    }
};

test {
    _ = @import("kv_codec_prop_test.zig");
    _ = @import("numeric_prop_test.zig");
}

const t = std.testing;

test "prop: one seed draws a byte-identical sequence and every generator stays in its domain" {
    var a = Rng.init(0x1234);
    var b = Rng.init(0x1234);
    var bytes: [2][77]u8 = undefined;
    for (0..512) |_| {
        try t.expectEqual(a.nextU64(), b.nextU64());
        try t.expectEqual(genInt(i32, &a), genInt(i32, &b));
        try t.expectEqual(@as(u32, @bitCast(genF32Edge(&a))), @as(u32, @bitCast(genF32Edge(&b))));
        try t.expectEqual(genBf16Bits(&a), genBf16Bits(&b));
        const r = a.range(i8, -3, 5);
        try t.expect(r >= -3 and r <= 5 and r == b.range(i8, -3, 5) and a.boolChance(1, 3) == b.boolChance(1, 3));
    }
    a.fillBytes(&bytes[0]);
    b.fillBytes(&bytes[1]);
    try t.expectEqualSlices(u8, &bytes[0], &bytes[1]);
    var first = Rng.init(0);
    try t.expectEqual(@as(u64, 0xe220_a839_7b1d_cdaf), first.nextU64());
    var full = Rng.init(7);
    _ = full.range(u64, 0, std.math.maxInt(u64));
    try t.expectEqual(std.math.minInt(i64), full.range(i64, std.math.minInt(i64), std.math.minInt(i64)));
}

const PlantedSum = struct {
    pub fn fails(_: PlantedSum, items: []const u32) bool {
        var sum: u64 = 0;
        for (items) |x| sum += x;
        return items.len >= 3 and sum > 10;
    }
};

const Gen64 = struct {
    pub fn gen(_: Gen64, rng: *Rng, gpa: std.mem.Allocator) ![]u32 {
        const items = try gpa.alloc(u32, 64);
        for (items) |*x| x.* = rng.range(u32, 0, 15);
        return items;
    }
};

test "prop: a planted len >= 3 and sum > 10 bug shrinks from 64 elements to 3 summing to 11, replayably" {
    const runner: Runner = .{};
    const failure = (try runner.run(u32, t.allocator, Gen64{}, PlantedSum{})).?;
    defer failure.minimal.deinit(t.allocator);
    try t.expectEqual(@as(usize, 0), failure.report.case_index);
    try t.expectEqual(@as(usize, 3), failure.minimal.items.len);
    var sum: u64 = 0;
    for (failure.minimal.items) |x| sum += x;
    try t.expectEqual(@as(u64, 11), sum);
    try t.expect(failure.report.shrink_steps > 0 and failure.report.shrink_steps <= runner.config.max_shrink_steps);
    const again = (try runner.replay(u32, t.allocator, failure.report.seed, 0, Gen64{}, PlantedSum{})).?;
    defer again.minimal.deinit(t.allocator);
    try t.expectEqualSlices(u32, failure.minimal.items, again.minimal.items);
    try t.expectEqual(failure.report, again.report);
    var buf: [160]u8 = undefined;
    const line = try formatFailure(&buf, failure.report);
    var hex: [18]u8 = undefined;
    try t.expect(std.mem.endsWith(u8, line, try std.fmt.bufPrint(&hex, "0x{x:0>16}", .{failure.report.seed})));
    // No single deletion keeps [3, 3, 3, 3] failing: only the adjacent merge pass reaches 3 elements.
    const stuck = try shrinkSlice(u32, t.allocator, &.{ 3, 3, 3, 3 }, PlantedSum{});
    defer stuck.deinit(t.allocator);
    try t.expectEqualSlices(u32, &.{ 5, 3, 3 }, stuck.items);
}

const AtLeast = struct {
    floor: i64,
    pub fn fails(self: AtLeast, x: i64) bool {
        return if (self.floor >= 0) x >= self.floor else x <= self.floor;
    }
};

test "prop: shrinkInt finds the failure boundary nearest zero from either sign" {
    const up = shrinkInt(i64, std.math.maxInt(i64), AtLeast{ .floor = 1000 });
    try t.expectEqual(@as(i64, 1000), up.value);
    try t.expect(up.steps > 0);
    try t.expectEqual(@as(i64, -77), shrinkInt(i64, std.math.minInt(i64), AtLeast{ .floor = -77 }).value);
    try t.expectEqual(@as(i64, 0), shrinkInt(i64, 5, AtLeast{ .floor = 0 }).value);
}

const PositiveSingleton = struct {
    pub fn fails(_: PositiveSingleton, items: []const u32) bool {
        return items.len == 1 and items[0] >= 1;
    }
};

const GenSingleton = struct {
    pub fn gen(_: GenSingleton, rng: *Rng, gpa: std.mem.Allocator) ![]u32 {
        const items = try gpa.alloc(u32, 1);
        items[0] = rng.range(u32, 1024, 1 << 20);
        return items;
    }
};

test "prop: per-element shrinking stops at max_steps through shrinkSliceBounded, shrinkIntBounded and Runner" {
    const untouched = try shrinkSliceBounded(u32, t.allocator, &.{1024}, PositiveSingleton{}, 0);
    defer untouched.deinit(t.allocator);
    try t.expectEqual(@as(usize, 0), untouched.steps);
    try t.expectEqualSlices(u32, &.{1024}, untouched.items);
    for ([_]usize{ 1, 2, 3, 9 }) |budget| {
        const r = try shrinkSliceBounded(u32, t.allocator, &.{1024}, PositiveSingleton{}, budget);
        defer r.deinit(t.allocator);
        try t.expect(r.steps <= budget and r.steps > 0 and PositiveSingleton.fails(.{}, r.items) and r.items[0] < 1024);
    }
    const full = try shrinkSlice(u32, t.allocator, &.{1024}, PositiveSingleton{});
    defer full.deinit(t.allocator);
    try t.expectEqualSlices(u32, &.{1}, full.items);
    try t.expectEqual(@as(usize, 10), full.steps);
    try t.expectEqual(@as(i64, 5000), shrinkIntBounded(i64, 5000, AtLeast{ .floor = 1000 }, 0).value);
    const one = shrinkIntBounded(i64, std.math.maxInt(i64), AtLeast{ .floor = 1000 }, 1);
    try t.expect(one.steps == 1 and one.value >= 1000 and one.value < std.math.maxInt(i64));
    for ([_]usize{ 0, 1 }) |budget| {
        const runner: Runner = .{ .config = .{ .max_shrink_steps = budget } };
        const failure = (try runner.run(u32, t.allocator, GenSingleton{}, PositiveSingleton{})).?;
        defer failure.minimal.deinit(t.allocator);
        try t.expectEqual(budget, failure.report.shrink_steps);
        try t.expect(PositiveSingleton.fails(.{}, failure.minimal.items));
        var rng = Rng.init(failure.report.seed);
        const input = try GenSingleton.gen(.{}, &rng, t.allocator);
        defer t.allocator.free(input);
        try t.expectEqual(budget == 0, input[0] == failure.minimal.items[0]);
    }
}
