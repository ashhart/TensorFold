//! Host tests for the first-boot tuner: a scripted clock, and a small real kernel with planted faults.

const std = @import("std");
const t = std.testing;
const env = @import("../env_seam/root.zig");
const fp = @import("../autotune/fingerprint.zig");
const tuner = @import("instant_tune.zig");
const Schedule = tuner.Schedule;

const ms = std.time.ns_per_ms;
const full = tuner.hard_budget_ns;
const row4: Schedule = .{ .row_mult = 4 };
const row2: Schedule = .{ .row_mult = 2 };
const share4: Schedule = .{ .expert_rows = 4 };

/// A routed layer on an M3 Ultra; 36 schedules fit it.
const moe: tuner.Target = .{
    .chip = .{
        .identity = .{
            .backend = .metal,
            .device_name = "Apple M3 Ultra",
            .arch_tag = "apple9",
            .core_count = 80,
            .memory_gib = 512,
            .driver_tag = "macOS 27.2",
        },
        .max_group_threads = 1024,
        .group_memory_bytes = 32768,
    },
    .kernel = .{ .name = "moe_gate_up", .source_sha256 = @splat(0x5a), .group_threads = 128, .group_bytes = 2048 },
    .hidden = 4096,
    .ffn = 1536,
    .experts = 128,
};

const Bug = enum { none, one_ulp, unwritten, reordered, flat, unsupported };

/// How one schedule behaves; every schedule without a plant is correct and as fast as stock.
const Plant = struct {
    s: Schedule,
    ns: u64 = 4 * ms,
    /// Device time of the schedule's third launch, when it differs.
    third_ns: ?u64 = null,
    /// Wall time of a launch, when it is longer than its device time.
    wall_ns: u64 = 0,
    bug: Bug = .none,
    /// The schedule's first launch that shows the bug, counted from 0.
    from: usize = 0,
    seen: usize = 0,
};

const rows = 16;
const columns = 16;
/// The word the one-ULP and unwritten bugs damage.
const broken = 137;

/// A device that computes for real on the host and advances the clock by a script.
const Fake = struct {
    clock: env.FixedClock = .init(0),
    plants: []Plant = &.{},
    prepare_ns: u64 = 20 * ms,
    launch_ns: u64 = 4 * ms,
    /// Extra time the first launch takes; each later launch takes 1 ms less, as clocks ramp up.
    cold_ns: u64 = 0,
    input: f32 = 1,
    bf16: bool = false,
    wide: [rows * columns]u32 = undefined,
    half: [rows * columns]u16 = undefined,
    prepares: u64 = 0,
    launches: u64 = 0,
    ends: i96 = 0,
    misbudgeted: bool = false,

    fn probe(self: *Fake) tuner.Probe {
        const output: tuner.Output = if (self.bf16) .{ .bf16 = &self.half } else .{ .f32 = &self.wide };
        return .{ .ctx = self, .output = output, .vtable = &.{ .prepare = prepare, .run = run } };
    }

    fn prepare(ctx: *anyopaque, s: Schedule, budget_ns: u64) tuner.ProbeError!void {
        const self: *Fake = @ptrCast(@alignCast(ctx));
        self.note(budget_ns);
        self.prepares += 1;
        self.clock.advance(self.prepare_ns);
        if (self.planted(s)) |p| if (p.bug == .unsupported) return error.Unsupported;
    }

    fn run(ctx: *anyopaque, s: Schedule, budget_ns: u64) tuner.ProbeError!u64 {
        const self: *Fake = @ptrCast(@alignCast(ctx));
        self.note(budget_ns);
        var ns = self.launch_ns;
        var wall: u64 = 0;
        var bug: Bug = .none;
        if (self.planted(s)) |p| {
            ns = if (p.seen == 2) p.third_ns orelse p.ns else p.ns;
            wall = p.wall_ns;
            if (p.seen >= p.from) bug = p.bug;
            p.seen += 1;
        }
        self.walk(s, bug);
        ns += self.cold_ns -| self.launches * ms;
        self.launches += 1;
        self.clock.advance(@max(ns, wall));
        return ns;
    }

    /// Each call has to be handed exactly the time left before the start's deadline.
    fn note(self: *Fake, budget_ns: u64) void {
        if (self.ends - self.clock.now_ns != budget_ns) self.misbudgeted = true;
    }

    fn planted(self: *Fake, s: Schedule) ?*Plant {
        for (self.plants) |*p| if (std.meta.eql(p.s, s)) return p;
        return null;
    }

    /// Writes every word in the schedule's order, which changes no word because each one is its own sum.
    fn walk(self: *Fake, s: Schedule, bug: Bug) void {
        const high = 4 * @as(usize, s.row_mult);
        const across = 8 * @as(usize, s.tile_mult);
        var top: usize = 0;
        while (top < rows) : (top += high) {
            var side: usize = 0;
            while (side < columns) : (side += across) {
                for (top..top + high) |r| for (side..side + across) |c| {
                    const at = r * columns + c;
                    if (bug == .unwritten and at == broken) continue;
                    const value: f32 = if (bug == .flat) 1 else dot(self.input, r, c, bug == .reordered);
                    const bits: u32 = @bitCast(value);
                    self.wide[at] = bits;
                    self.half[at] = @intCast(bits >> 16);
                };
            }
        }
        if (bug == .one_ulp) {
            self.wide[broken] ^= 1;
            self.half[broken] ^= 1;
        }
    }
};

/// One output word: 16 quotients summed front to back, or back to front for the reordered bug.
fn dot(input: f32, r: usize, c: usize, backward: bool) f32 {
    var sum: f32 = 0;
    for (0..16) |i| {
        const k = if (backward) 15 - i else i;
        const x: f32 = @floatFromInt(r + k + 1);
        const y: f32 = @floatFromInt(c + 2 * k + 3);
        sum += input / x / y;
    }
    return sum;
}

/// One server start that tunes one kernel against the cache in `dir`.
fn start(dir: std.Io.Dir, target: tuner.Target, fake: *Fake, budget_ns: u64) tuner.Choice {
    fake.ends = fake.clock.now_ns + @min(budget_ns, full);
    const budget: tuner.Budget = .start(fake.clock.clock(), budget_ns);
    return tuner.boot(.{ .dir = dir, .io = t.io }, target, fake.probe(), budget);
}

fn tuned(choice: tuner.Choice) !tuner.Tuned {
    return if (choice == .tuned) choice.tuned else error.NotTuned;
}

fn cached(choice: tuner.Choice) !tuner.Record {
    return if (choice == .cached) choice.cached else error.NotCached;
}

/// The reason a start fell back to stock, as an error a test can expect.
fn proven(choice: tuner.Choice) tuner.Error!void {
    if (choice == .stock) return choice.stock;
}

fn recordName(target: tuner.Target) ![69]u8 {
    return fp.toHex(try target.digest()) ++ ".json".*;
}

/// What the cache holds for `target`, read the way a start reads it.
fn stored(dir: std.Io.Dir, target: tuner.Target) !?tuner.Record {
    var room: [tuner.max_candidates]Schedule = undefined;
    const store: tuner.Store = .{ .dir = dir, .io = t.io };
    return store.load(try target.digest(), tuner.candidates(target, &room));
}

test "instant tune: the candidate list is fixed by the target and holds only schedules that fit it" {
    var dense = moe;
    dense.experts = 0;
    dense.chip.max_group_threads = 256;
    dense.chip.group_memory_bytes = 8192;
    const want = [_]Schedule{
        row4,
        row2,
        .{ .tile_mult = 2 },
        .{ .row_mult = 4, .sg_m = 2 },
        .{ .row_mult = 2, .tile_mult = 2 },
        .{ .row_mult = 2, .sg_m = 2 },
        .{ .row_mult = 2, .tile_mult = 2, .sg_m = 2 },
    };
    var room: [tuner.max_candidates]Schedule = undefined;
    try t.expectEqualSlices(Schedule, &want, tuner.candidates(dense, &room));

    const list = tuner.candidates(moe, &room);
    try t.expectEqual(36, list.len);
    for (list, 0..) |s, i| {
        try t.expect(!std.meta.eql(s, Schedule{}));
        for (list[0..i]) |other| try t.expect(!std.meta.eql(s, other));
        try t.expectEqual(0, s.row_mult % s.sg_m);
        try t.expect(2048 * @as(u32, s.row_mult) * s.tile_mult * s.expert_rows <= 32768);
    }
    var again: [tuner.max_candidates]Schedule = undefined;
    try t.expectEqualSlices(Schedule, list, tuner.candidates(moe, &again));

    for ([_][2]u32{ .{ 4128, 1536 }, .{ 4096, 1568 } }) |shape| {
        var odd = moe;
        odd.hidden = shape[0];
        odd.ffn = shape[1];
        for (tuner.candidates(odd, &room)) |s| try t.expectEqual(1, s.tile_mult);
    }
}

test "instant tune: every part of the chip, the kernel and the shape changes the key" {
    var kinds: [15]tuner.Target = @splat(moe);
    kinds[1].chip.identity.device_name = "Apple M4 Max";
    kinds[2].chip.identity.arch_tag = "apple10";
    kinds[3].chip.identity.core_count = 60;
    kinds[4].chip.identity.memory_gib = 256;
    kinds[5].chip.identity.driver_tag = "macOS 27.3";
    kinds[6].chip.max_group_threads = 512;
    kinds[7].chip.group_memory_bytes = 65536;
    kinds[8].kernel.name = "moe_down";
    kinds[9].kernel.source_sha256[31] ^= 1;
    kinds[10].kernel.group_threads = 64;
    kinds[11].kernel.group_bytes = 1024;
    kinds[12].hidden = 2048;
    kinds[13].ffn = 3072;
    kinds[14].experts = 64;
    for (kinds, 0..) |a, i| for (kinds[0..i]) |b| {
        try t.expect(!std.mem.eql(u8, &(try a.digest()), &(try b.digest())));
    };
    var bad = moe;
    bad.hidden = 0;
    try t.expectError(error.ZeroCount, bad.digest());
    bad = moe;
    bad.kernel.name = "../moe";
    try t.expectError(error.BadFieldByte, bad.digest());
}

test "instant tune: the fastest candidate wins when exact and never when one ULP is off" {
    for ([_]bool{ false, true }) |bf16| for ([_]Bug{ .none, .one_ulp, .unwritten, .reordered }) |bug| for (0..3) |from| {
        // Summing backward changes 156 of the 256 f32 words here and none of their bf16 halves.
        if (bug == .reordered and bf16) continue;
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        var plants = [_]Plant{ .{ .s = row4, .ns = 1 * ms, .bug = bug, .from = from }, .{ .s = share4, .ns = 2 * ms } };
        var fake: Fake = .{ .plants = &plants, .bf16 = bf16 };
        const out = try tuned(start(tmp.dir, moe, &fake, full));
        const exact = bug == .none;
        try t.expectEqual(if (exact) row4 else share4, out.record.schedule);
        try t.expectEqual(@as(u32, if (exact) 7500 else 5000), out.record.gain_bps);
        try t.expectEqual(@as(usize, if (exact) 0 else 1), out.inexact);
        try t.expectEqual(36, out.record.tried);
        try t.expect(out.saved and !fake.misbudgeted);
    };
}

test "instant tune: a stock kernel that drifts, skips a word or gives one flat value stores nothing" {
    const faults = [_]Plant{
        .{ .s = .{}, .bug = .one_ulp, .from = 2 },
        .{ .s = .{}, .bug = .unwritten },
        .{ .s = .{}, .bug = .flat },
    };
    for ([_]bool{ false, true }) |bf16| for (faults) |fault| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        var plants = [_]Plant{ fault, .{ .s = row4, .ns = 1 * ms } };
        var fake: Fake = .{ .plants = &plants, .bf16 = bf16 };
        try t.expectError(error.BadOracle, proven(start(tmp.dir, moe, &fake, full)));
        try t.expectEqual(null, try stored(tmp.dir, moe));
    };
}

test "instant tune: probing stops inside the budget and no caller can raise it past two seconds" {
    const cases = [_]struct { ask: u64, tried: u32, spent: i96 }{
        .{ .ask = 10_000 * ms, .tried = 14, .spent = 1855 * ms },
        .{ .ask = full, .tried = 14, .spent = 1855 * ms },
        .{ .ask = 500 * ms, .tried = 2, .spent = 355 * ms },
        .{ .ask = 300 * ms, .tried = 0, .spent = 105 * ms },
    };
    for (cases) |case| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        var fake: Fake = .{ .prepare_ns = 100 * ms, .launch_ns = 5 * ms };
        const out = try tuned(start(tmp.dir, moe, &fake, case.ask));
        try t.expectEqual(case.tried, out.record.tried);
        try t.expectEqual(case.spent, fake.clock.now_ns);
        try t.expect(!fake.misbudgeted);
    }
    for ([_]u64{ 0, 100 * ms }) |ask| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        var fake: Fake = .{ .prepare_ns = 100 * ms };
        try t.expectError(error.TimedOut, proven(start(tmp.dir, moe, &fake, ask)));
        try t.expectEqual(@intFromBool(ask > 0), fake.prepares);
        try t.expectEqual(0, fake.launches);
        try t.expectEqual(null, try stored(tmp.dir, moe));
    }
}

test "instant tune: every kernel of one start draws on the same deadline" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var fake: Fake = .{ .ends = full };
    const store: tuner.Store = .{ .dir = tmp.dir, .io = t.io };
    const budget: tuner.Budget = .start(fake.clock.clock(), full);
    var down = moe;
    down.kernel.name = "moe_down";
    const one = try tuned(tuner.boot(store, moe, fake.probe(), budget));
    const two = try tuned(tuner.boot(store, down, fake.probe(), budget));
    try t.expectEqual(36, one.record.tried);
    try t.expectEqual(11, two.record.tried);
    try t.expectEqual(1928 * ms, fake.clock.now_ns);
    try t.expect(!fake.misbudgeted);
}

test "instant tune: a launch that overruns the deadline is dropped and the earlier winner stays" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var plants = [_]Plant{ .{ .s = row4, .ns = 3 * ms }, .{ .s = row2, .ns = 1 * ms, .wall_ns = 5_000 * ms } };
    var fake: Fake = .{ .plants = &plants };
    const out = try tuned(start(tmp.dir, moe, &fake, full));
    try t.expectEqual(row4, out.record.schedule);
    try t.expectEqual(2500, out.record.gain_bps);
    try t.expectEqual(2, out.record.tried);
    try t.expectEqual(1, out.refused);
    try t.expectEqual(3, fake.prepares);
    try t.expectEqual(7, fake.launches);
}

test "instant tune: a last launch that ends late neither locks a candidate nor proves a stored winner" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    // Stock's third launch is the last of the first candidate's five.
    var closing = [_]Plant{ .{ .s = .{}, .third_ns = 5_000 * ms }, .{ .s = row4, .ns = 1 * ms } };
    var late: Fake = .{ .plants = &closing };
    const none = try tuned(start(tmp.dir, moe, &late, full));
    try t.expectEqual(Schedule{}, none.record.schedule);
    try t.expectEqual(1, none.refused);
    try t.expectEqual(6, late.launches);

    var plants = [_]Plant{.{ .s = row2, .ns = 1 * ms }};
    var first: Fake = .{ .plants = &plants };
    const won = try tuned(start(tmp.dir, moe, &first, full));
    try t.expectEqual(row2, won.record.schedule);
    plants[0].wall_ns = 5_000 * ms;
    var second: Fake = .{ .plants = &plants };
    try t.expectError(error.TimedOut, proven(start(tmp.dir, moe, &second, full)));
    try t.expectEqual(won.record, (try stored(tmp.dir, moe)).?);
}

test "instant tune: a candidate that hangs costs one start, and the next start goes past it" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var plants = [_]Plant{ .{ .s = row4, .wall_ns = 5_000 * ms }, .{ .s = row2, .ns = 1 * ms } };
    var first: Fake = .{ .plants = &plants };
    const one = try tuned(start(tmp.dir, moe, &first, full));
    try t.expectEqual(Schedule{}, one.record.schedule);
    try t.expectEqual(1, one.record.tried);
    var second: Fake = .{ .plants = &plants };
    const two = try tuned(start(tmp.dir, moe, &second, full));
    try t.expectEqual(row2, two.record.schedule);
    try t.expectEqual(36, two.record.tried);
}

test "instant tune: a clock ramp, one lucky launch or a gain under two percent promotes nothing" {
    const cases = [_]struct { plant: Plant, cold_ns: u64 = 0, stock_ns: u64 = 4 * ms, wins: bool = false }{
        .{ .plant = .{ .s = row4 }, .cold_ns = 6 * ms },
        .{ .plant = .{ .s = row4, .ns = 1 * ms, .third_ns = 4 * ms } },
        .{ .plant = .{ .s = row4, .ns = 980_001 }, .stock_ns = 1_000_000 },
        .{ .plant = .{ .s = row4, .ns = 980_000 }, .stock_ns = 1_000_000, .wins = true },
    };
    for (cases) |case| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        var plants = [_]Plant{case.plant};
        var fake: Fake = .{ .plants = &plants, .cold_ns = case.cold_ns, .launch_ns = case.stock_ns };
        const out = try tuned(start(tmp.dir, moe, &fake, full));
        try t.expectEqual(if (case.wins) row4 else Schedule{}, out.record.schedule);
        try t.expectEqual(@as(u32, if (case.wins) tuner.min_gain_bps else 0), out.record.gain_bps);
    }
}

test "instant tune: the next start proves the stored winner in two launches, and a new kernel misses" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var plants = [_]Plant{.{ .s = row4, .ns = 1 * ms }};
    var first: Fake = .{ .plants = &plants };
    const out = try tuned(start(tmp.dir, moe, &first, full));
    try t.expectEqual(out.record, (try stored(tmp.dir, moe)).?);

    var second: Fake = .{ .plants = &plants };
    const choice = start(tmp.dir, moe, &second, full);
    try t.expectEqual(out.record, try cached(choice));
    try t.expectEqual(row4, choice.schedule());
    try t.expectEqual(2, second.prepares);
    try t.expectEqual(2, second.launches);

    var rebuilt = moe;
    rebuilt.kernel.source_sha256[0] ^= 1;
    var third: Fake = .{ .plants = &plants };
    _ = try tuned(start(tmp.dir, rebuilt, &third, full));
}

test "instant tune: a finished search without a winner is not repeated" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var first: Fake = .{};
    try t.expectEqual(36, (try tuned(start(tmp.dir, moe, &first, full))).record.tried);
    var second: Fake = .{};
    const choice = start(tmp.dir, moe, &second, full);
    _ = try cached(choice);
    try t.expectEqual(Schedule{}, choice.schedule());
    try t.expectEqual(0, second.prepares + second.launches);
}

test "instant tune: a search cut short without a winner goes on where it stopped" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var room: [tuner.max_candidates]Schedule = undefined;
    const late = tuner.candidates(moe, &room)[19];
    var plants = [_]Plant{.{ .s = late, .ns = 1 * ms }};
    const slow: Fake = .{ .plants = &plants, .prepare_ns = 100 * ms, .launch_ns = 5 * ms };
    var first = slow;
    const one = try tuned(start(tmp.dir, moe, &first, full));
    try t.expectEqual(Schedule{}, one.record.schedule);
    try t.expectEqual(14, one.record.tried);
    var second = slow;
    const two = try tuned(start(tmp.dir, moe, &second, full));
    try t.expectEqual(late, two.record.schedule);
    try t.expectEqual(28, two.record.tried);
    try t.expectEqual(15, second.prepares);
    var third = slow;
    try t.expectEqual(two.record, try cached(start(tmp.dir, moe, &third, full)));
}

test "instant tune: a stored winner that stops matching stock is dropped and replaced" {
    for ([_]bool{ false, true }) |new_input| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        var plants = [_]Plant{ .{ .s = row4, .ns = 1 * ms }, .{ .s = share4, .ns = 2 * ms } };
        var before: Fake = .{ .plants = &plants };
        const old = try tuned(start(tmp.dir, moe, &before, full));
        try t.expectEqual(row4, old.record.schedule);
        if (!new_input) plants[0].bug = .one_ulp;
        const changed: Fake = .{ .plants = &plants, .input = if (new_input) 3 else 1 };
        var after = changed;
        const new = try tuned(start(tmp.dir, moe, &after, full));
        try t.expectEqual(if (new_input) row4 else share4, new.record.schedule);
        try t.expectEqual(new_input, !std.mem.eql(u8, &old.record.oracle, &new.record.oracle));
        var last = changed;
        try t.expectEqual(new.record, try cached(start(tmp.dir, moe, &last, full)));
    }
}

test "instant tune: a damaged, forged or foreign record is a miss" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var plants = [_]Plant{.{ .s = row4, .ns = 1 * ms }};
    var fake: Fake = .{ .plants = &plants };
    _ = try tuned(start(tmp.dir, moe, &fake, full));
    const name = try recordName(moe);
    var buf: [1024]u8 = undefined;
    const good = try tmp.dir.readFile(t.io, &name, &buf);
    const swaps = [_][2][]const u8{
        .{ "\"schema\":1", "\"schema\":2" },
        .{ "\"row_mult\":4", "\"row_mult\":3" },
        .{ "\"row_mult\":4", "\"row_mult\":1" },
        .{ "\"row_mult\":4", "\"row_mult\":0" },
        .{ "\"row_mult\":4,", "" },
        .{ "\"sg_m\":1", "\"sg_m\":8" },
        .{ "\"gain_bps\":7500", "\"gain_bps\":0" },
        .{ "\"tried\":36", "\"tried\":37" },
        .{ "\"tried\":36", "\"tried\":0" },
        .{ "\"tried\":36", "\"tried\":-1" },
        .{ "\"tried\":36", "\"tried\": 36" },
        .{ "\"oracle\":\"", "\"oracle\":\"g" },
        .{ "}\n", "}" },
    };
    for (swaps) |swap| {
        const bad = try std.mem.replaceOwned(u8, t.allocator, good, swap[0], swap[1]);
        defer t.allocator.free(bad);
        try t.expect(!std.mem.eql(u8, good, bad));
        try tmp.dir.writeFile(t.io, .{ .sub_path = &name, .data = bad });
        try t.expectEqual(null, try stored(tmp.dir, moe));
    }
    for (0..good.len) |n| {
        try tmp.dir.writeFile(t.io, .{ .sub_path = &name, .data = good[0..n] });
        try t.expectEqual(null, try stored(tmp.dir, moe));
    }
    var long: [1024]u8 = @splat(' ');
    @memcpy(long[0..good.len], good);
    try tmp.dir.writeFile(t.io, .{ .sub_path = &name, .data = &long });
    try t.expectEqual(null, try stored(tmp.dir, moe));

    var other = moe;
    other.hidden = 2048;
    try tmp.dir.writeFile(t.io, .{ .sub_path = &(try recordName(other)), .data = good });
    try t.expectEqual(null, try stored(tmp.dir, other));
    try tmp.dir.writeFile(t.io, .{ .sub_path = &name, .data = good });
    try t.expectEqual(row4, (try stored(tmp.dir, moe)).?.schedule);
}

test "instant tune: a save that fails still serves the winner and leaves no partial file" {
    for ([_]bool{ false, true }) |blocked| {
        var tmp = t.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        if (blocked) try tmp.dir.createDirPath(t.io, &(try recordName(moe)));
        var plants = [_]Plant{.{ .s = row4, .ns = 1 * ms }};
        var fake: Fake = .{ .plants = &plants };
        const out = try tuned(start(tmp.dir, moe, &fake, full));
        try t.expectEqual(row4, out.record.schedule);
        try t.expectEqual(!blocked, out.saved);
        var entries: usize = 0;
        var it = tmp.dir.iterate();
        while (try it.next(t.io)) |_| entries += 1;
        try t.expectEqual(1, entries);
    }
}

test "instant tune: a schedule that will not build or reports no device time is refused" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var plants = [_]Plant{
        .{ .s = row4, .ns = 1 * ms, .bug = .unsupported },
        .{ .s = row2, .ns = 0, .wall_ns = 1 * ms },
        .{ .s = share4, .ns = 2 * ms },
    };
    var fake: Fake = .{ .plants = &plants };
    const out = try tuned(start(tmp.dir, moe, &fake, full));
    try t.expectEqual(share4, out.record.schedule);
    try t.expectEqual(2, out.refused);
    try t.expectEqual(0, out.inexact);
}
