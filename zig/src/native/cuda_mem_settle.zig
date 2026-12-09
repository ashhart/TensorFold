//! A unified-memory host's counts read until they settle, before a cold open budgets on them (#7189).
const std = @import("std");
const budget = @import("cuda_memory.zig");
const Allocator = std.mem.Allocator;

/// Between readings: a release slower than `tolerance` per interval reads as settled; a settled host waits this once.
pub const interval_ms: u64 = 500;
/// Two readings this close have settled: a small part of one stream, well above a resting host's drift.
pub const tolerance: u64 = 64 << 20;
/// The longest wait, after which the last reading stands: a restart's release outlasts 15 s, and a load far more.
pub const max_wait_ms: u64 = 30_000;

/// /proc/meminfo validated (`measured`), and the same counts with the per-CPU lists' parked pages (`counted`).
pub const Reading = struct { measured: budget.MemInfo, counted: budget.MemInfo };

pub const Error = error{HostMemoryUnavailable} || std.Io.Cancelable;

/// The production wait between readings; a fixture's `sleep` counts instead.
pub fn sleep(io: std.Io, ms: u64) std.Io.Cancelable!void {
    return std.Io.sleep(io, .fromMilliseconds(@intCast(ms)), .awake);
}

/// One reading through `Host.procText`; missing or malformed MemTotal and MemAvailable fail closed.
pub fn read(comptime Host: type, a: Allocator, io: std.Io) error{HostMemoryUnavailable}!Reading {
    const text = Host.procText(a, io, "/proc/meminfo");
    defer if (text) |bytes| a.free(bytes);
    // read after MemAvailable, which the lists drain into: a page moving in between is missed, not counted twice
    const zones = Host.procText(a, io, "/proc/zoneinfo");
    defer if (zones) |bytes| a.free(bytes);
    const measured = try budget.counts(true, .{ .total = 0, .available = 0 }, text);
    return .{ .measured = measured, .counted = budget.counting(measured, zones) };
}

/// Readings `interval_ms` apart (`Host.sleep`) until two agree within `tolerance` or `max_wait_ms` ends; the last one.
pub fn settled(comptime Host: type, a: Allocator, io: std.Io) Error!Reading {
    const first = try read(Host, a, io);
    var last = first;
    var waited: u64 = 0;
    while (waited < max_wait_ms) {
        try Host.sleep(io, interval_ms);
        waited += interval_ms;
        const now = try read(Host, a, io);
        const was = last.counted.available;
        last = now;
        const moved = @max(now.counted.available, was) - @min(now.counted.available, was);
        const way: []const u8 = if (now.counted.available >= was) "up" else "down";
        std.log.debug("unified memory after {d} ms: {d:.2} GiB available, {s} {d:.2} GiB", .{ waited, gib(now.counted.available), way, gib(moved) });
        if (moved <= tolerance) return noted(first, last, waited, true);
    }
    return noted(first, last, waited, false);
}

/// Says what a wait past the first pair of readings found; a host already settled stays quiet.
fn noted(first: Reading, last: Reading, waited: u64, steady: bool) Reading {
    if (steady and waited == interval_ms) return last;
    const from = gib(first.counted.available);
    const to = gib(last.counted.available);
    const s = @as(f64, @floatFromInt(waited)) / 1000;
    if (steady) {
        const line = "unified memory settled at {d:.2} GiB available after {d:.1} s (first reading {d:.2} GiB, as after a restart whose earlier process is still releasing); the CUDA memory budget uses the settled reading";
        std.log.info(line, .{ to, s, from });
    } else {
        const line = "unified memory was still moving after {d:.1} s ({d:.2} GiB available at first, {d:.2} GiB now); the CUDA memory budget uses the last reading";
        std.log.info(line, .{ s, from, to });
    }
    return last;
}

fn gib(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / @as(f64, 1 << 30);
}

const t = std.testing;
const cuda = @import("cuda");
const family_memory = @import("cuda_family_memory.zig");

/// A GB10's /proc and CUDA counts, scripted per reading: MemAvailable in kB as /proc prints it, the last repeating.
const Fake = struct {
    var script: []const u64 = &.{};
    var probes: usize = 0;
    var zone_probes: usize = 0;
    var sleeps: usize = 0;
    var slept_ms: u64 = 0;
    var broken_at: ?usize = null; // the reading whose MemTotal does not parse
    var gone_at: ?usize = null; // the reading /proc/meminfo cannot be opened for
    var integrated: c_int = 1;
    var host_counts: ?[:0]const u8 = null;
    const total_kib: u64 = 127535276; // a GB10's MemTotal
    const card: usize = 120 << 30; // cuMemGetInfo's free, above every host reading here

    fn reset(readings: []const u64) void {
        script = readings;
        probes = 0;
        zone_probes = 0;
        sleeps = 0;
        slept_ms = 0;
        broken_at = null;
        gone_at = null;
        integrated = 1;
        host_counts = null;
    }
    /// The kB of a reading given in hundredths of a GiB.
    fn kb(hundredths: u64) u64 {
        return hundredths * (1 << 20) / 100;
    }
    fn bytes(hundredths: u64) u64 {
        return kb(hundredths) * 1024;
    }
    pub fn procText(a: Allocator, _: std.Io, path: []const u8) ?[]u8 {
        if (std.mem.eql(u8, path, "/proc/zoneinfo")) {
            zone_probes += 1;
            return null;
        }
        const at = probes;
        probes += 1;
        if (gone_at == at) return null;
        if (broken_at == at) return a.dupe(u8, "MemTotal: broken\n") catch null;
        const text = "MemTotal: {d} kB\nMemAvailable: {d} kB\n";
        return std.fmt.allocPrint(a, text, .{ total_kib, script[@min(at, script.len - 1)] }) catch null;
    }
    pub fn sleep(_: std.Io, ms: u64) std.Io.Cancelable!void {
        sleeps += 1;
        slept_ms += ms;
    }
    pub fn env(name: [*:0]const u8) ?[:0]const u8 {
        const n = std.mem.span(name);
        if (std.mem.eql(u8, n, "TENSORFOLD_UNIFIED_HOST_COUNTS")) return host_counts;
        if (std.mem.eql(u8, n, "TENSORFOLD_MEMORY_RESERVE_GIB")) return "8";
        return null;
    }
    fn attribute(out: *c_int, _: cuda.abi.DeviceAttribute, _: c_int) callconv(.c) cuda.abi.Result {
        out.* = integrated;
        return 0;
    }
    fn memInfo(free: *usize, total: *usize) callconv(.c) cuda.abi.Result {
        total.* = 128 << 30;
        free.* = card;
        return 0;
    }
    fn driver() cuda.Driver {
        var d: cuda.Driver = undefined;
        d.api.cuDeviceGetAttribute = attribute;
        d.api.cuMemGetInfo_v2 = memInfo;
        return d;
    }
};

test "unified settle: a restart's rising MemAvailable settles and admits the --parallel 4 its first reading refuses" {
    const g: u64 = 1 << 30;
    const stream: u64 = 713 * g / 100; // 7.13 GiB a stream under an 8 GiB reserve
    const loaded: u64 = 36 * g; // the weights and startup costs this fixture loads before it counts streams
    var d = Fake.driver();
    const ctx: cuda.Context = .{ .d = &d, .device = 0, .handle = null };
    var problem: []const u8 = "";
    const rising = [_]u64{ Fake.kb(6263), Fake.kb(6710), Fake.kb(7380), Fake.kb(7380) };
    Fake.reset(&rising);
    const once = (try family_memory.poolFor(false, Fake, t.allocator, t.io, &ctx, &problem)).?; // the single reading
    try t.expectEqual(Fake.bytes(6263), once.free);
    try t.expectEqual(@as(usize, 0), Fake.sleeps);
    try t.expectError(error.TooMany, budget.admit(once.room(0) -| loaded, stream, 0, 4, true));
    Fake.reset(&rising);
    const pool = (try family_memory.poolSettledFor(false, Fake, t.allocator, t.io, &ctx, &problem)).?;
    try t.expectEqual(Fake.bytes(7380), pool.free);
    try t.expectEqual(@as(usize, 4), Fake.probes);
    try t.expectEqual(@as(usize, 4), Fake.zone_probes);
    try t.expectEqual(@as(usize, 3), Fake.sleeps);
    try t.expectEqual(3 * interval_ms, Fake.slept_ms);
    try t.expectEqual(@as(u32, 4), try budget.admit(pool.room(0) -| loaded, stream, 0, 4, true));
}

test "unified settle: a settled host takes two readings and one wait, at the tolerance and not a kB past it" {
    const rest = Fake.kb(7380);
    const edge = tolerance / 1024;
    Fake.reset(&.{ rest, rest + 4096 });
    const steady = try settled(Fake, t.allocator, t.io);
    try t.expectEqual((rest + 4096) * 1024, steady.counted.available);
    try t.expectEqual(@as(usize, 2), Fake.probes);
    try t.expectEqual(@as(usize, 1), Fake.sleeps);
    try t.expectEqual(interval_ms, Fake.slept_ms);
    Fake.reset(&.{ rest, rest + edge });
    _ = try settled(Fake, t.allocator, t.io);
    try t.expectEqual(@as(usize, 2), Fake.probes);
    Fake.reset(&.{ rest, rest + edge + 1, rest + edge + 1 });
    _ = try settled(Fake, t.allocator, t.io);
    try t.expectEqual(@as(usize, 3), Fake.probes);
    Fake.reset(&.{ rest, rest - edge - 1, rest - edge - 1 }); // a falling count is not settled either
    try t.expectEqual((rest - edge - 1) * 1024, (try settled(Fake, t.allocator, t.io)).counted.available);
    try t.expectEqual(@as(usize, 3), Fake.probes);
}

test "unified settle: readings that never agree stop at the bounded wait on the last one" {
    var swing: [64]u64 = undefined; // more readings than the wait takes, none within the tolerance
    for (&swing, 0..) |*kb, i| kb.* = Fake.kb(if (i % 2 == 0) 6000 else 7000);
    Fake.reset(&swing);
    const last = try settled(Fake, t.allocator, t.io);
    const waits: usize = @intCast(max_wait_ms / interval_ms);
    try t.expectEqual(waits, Fake.sleeps);
    try t.expectEqual(max_wait_ms, Fake.slept_ms);
    try t.expectEqual(waits + 1, Fake.probes);
    try t.expectEqual(swing[waits] * 1024, last.counted.available);
}

test "unified settle: an unreadable or malformed /proc/meminfo fails closed, at the first reading or a later one" {
    var d = Fake.driver();
    const ctx: cuda.Context = .{ .d = &d, .device = 0, .handle = null };
    const rising = [_]u64{ Fake.kb(6263), Fake.kb(6710), Fake.kb(7380), Fake.kb(7380) };
    for ([_]usize{ 0, 2 }) |at| {
        Fake.reset(&rising);
        Fake.broken_at = at;
        try t.expectError(error.HostMemoryUnavailable, settled(Fake, t.allocator, t.io));
        try t.expectEqual(at + 1, Fake.probes); // nothing is read past the failure
        Fake.reset(&rising);
        Fake.gone_at = at;
        try t.expectError(error.HostMemoryUnavailable, settled(Fake, t.allocator, t.io));
        Fake.reset(&rising);
        Fake.gone_at = at;
        var problem: []const u8 = "";
        try t.expect((try family_memory.poolSettledFor(false, Fake, t.allocator, t.io, &ctx, &problem)) == null);
        try t.expect(std.mem.indexOf(u8, problem, "refusing CUDA unified-memory admission") != null);
    }
}

test "unified settle: a discrete card, Windows and a WSL2 pool read CUDA's counts with no probe and no wait" {
    var d = Fake.driver();
    const ctx: cuda.Context = .{ .d = &d, .device = 0, .handle = null };
    var problem: []const u8 = "";
    Fake.reset(&.{Fake.kb(6263)});
    Fake.integrated = 0;
    inline for (.{ false, true }) |windows| {
        const pool = (try family_memory.poolSettledFor(windows, Fake, t.allocator, t.io, &ctx, &problem)).?;
        try t.expect(!pool.unified);
        try t.expectEqual(@as(u64, Fake.card), pool.free);
    }
    Fake.integrated = 1;
    try t.expectEqual(@as(u64, Fake.card), (try family_memory.poolSettledFor(true, Fake, t.allocator, t.io, &ctx, &problem)).?.free);
    Fake.host_counts = "0"; // the override WSL2 defaults to: the CUDA pool
    try t.expectEqual(@as(u64, Fake.card), (try family_memory.poolSettledFor(false, Fake, t.allocator, t.io, &ctx, &problem)).?.free);
    try t.expectEqual(@as(usize, 0), Fake.probes + Fake.zone_probes + Fake.sleeps);
}
