const std = @import("std");
const cuda = @import("cuda");
const poolFor = @import("cuda_family_memory.zig").poolFor;
const poolForCached = @import("cuda_family_memory.zig").poolForCached;
const poolSettledFor = @import("cuda_family_memory.zig").poolSettledFor;
const toGib = @import("cuda_family_memory.zig").toGib;
const cacheBytes = @import("cuda_memory.zig").cacheBytes;
const t = std.testing;
const Fake = struct {
    var integrated: c_int = 1;
    var card_free: usize = 40 << 30; // what cuMemGetInfo reports free
    var missing = false;
    var text: ?[]const u8 = null;
    var zones: ?[]const u8 = null;
    var probes: usize = 0;
    var zone_probes: usize = 0;
    var settles: usize = 0;
    var reserve: ?[:0]const u8 = null; // TENSORFOLD_MEMORY_RESERVE_GIB
    fn attribute(out: *c_int, _: cuda.abi.DeviceAttribute, _: c_int) callconv(.c) cuda.abi.Result {
        out.* = integrated;
        return 0;
    }
    fn memInfo(free: *usize, total: *usize) callconv(.c) cuda.abi.Result {
        if (missing) return cuda.abi.error_not_ready;
        total.* = 64 << 30;
        free.* = card_free;
        return 0;
    }
    var script: []const ?[]const u8 = &.{}; // when set, the next meminfo probes read these, then `text`
    pub fn settle(_: std.Io) void {
        settles += 1;
    }
    pub fn procText(a: std.mem.Allocator, _: std.Io, path: []const u8) ?[]u8 {
        if (std.mem.eql(u8, path, "/proc/zoneinfo")) {
            zone_probes += 1;
            return a.dupe(u8, zones orelse return null) catch null;
        }
        probes += 1;
        const body = if (probes <= script.len) script[probes - 1] else text;
        return a.dupe(u8, body orelse return null) catch null;
    }
    var host_counts: ?[:0]const u8 = null;
    var wsl_distro: ?[:0]const u8 = null;
    pub fn env(name: [*:0]const u8) ?[:0]const u8 {
        const n = std.mem.span(name);
        if (std.mem.eql(u8, n, "TENSORFOLD_UNIFIED_HOST_COUNTS")) return host_counts;
        if (std.mem.eql(u8, n, "WSL_DISTRO_NAME")) return wsl_distro;
        if (std.mem.eql(u8, n, "TENSORFOLD_MEMORY_RESERVE_GIB")) return reserve;
        return null;
    }
};
test "Windows pool: real CUDA counts, OS selection, unified reserves and missing sources" {
    var driver: cuda.Driver = undefined;
    driver.api.cuDeviceGetAttribute = Fake.attribute;
    driver.api.cuMemGetInfo_v2 = Fake.memInfo;
    const ctx: cuda.Context = .{ .d = &driver, .device = 0, .handle = null };
    var problem: []const u8 = "";
    Fake.missing = false;
    Fake.integrated = 1;
    Fake.probes = 0;
    Fake.text = null;
    const maybe_win = try poolFor(true, Fake, t.allocator, t.io, &ctx, &problem);
    try t.expect(maybe_win != null);
    const win = maybe_win.?;
    try t.expect(win.unified);
    try t.expectEqual(@as(u64, 64 << 30), win.total);
    try t.expectEqual(@as(u64, 40 << 30), win.free);
    try t.expectEqual(@as(u64, (64 << 30) / 10), win.reserve);
    try t.expectEqual(@as(usize, 0), Fake.probes);
    try t.expect((try poolFor(false, Fake, t.allocator, t.io, &ctx, &problem)) == null);
    Fake.text = "MemTotal: broken\n";
    try t.expect((try poolFor(false, Fake, t.allocator, t.io, &ctx, &problem)) == null);
    Fake.text = "MemTotal: 134217728 kB\nMemAvailable: 100663296 kB\n";
    Fake.card_free = 128 << 30; // a card with more free than the host counts: the host's figure stands
    const linux = (try poolFor(false, Fake, t.allocator, t.io, &ctx, &problem)).?;
    Fake.card_free = 40 << 30;
    try t.expect(linux.unified);
    try t.expectEqual(@as(u64, 128 << 30), linux.total);
    try t.expectEqual(@as(u64, 96 << 30), linux.free);
    try t.expectEqual(@as(usize, 3), Fake.probes);
    Fake.integrated = 0;
    inline for (.{ false, true }) |windows| {
        const discrete = (try poolFor(windows, Fake, t.allocator, t.io, &ctx, &problem)).?;
        try t.expect(!discrete.unified);
        try t.expectEqual(@as(u64, 64 << 30), discrete.total);
        try t.expectEqual(@as(u64, 2 << 30), discrete.reserve);
    }
    try t.expectEqual(@as(usize, 3), Fake.probes);
    Fake.missing = true;
    Fake.integrated = 1;
    try t.expectError(error.NotReady, poolFor(true, Fake, t.allocator, t.io, &ctx, &problem));
    try t.expectError(error.NotReady, poolFor(false, Fake, t.allocator, t.io, &ctx, &problem));
}

/// One zone whose CPU list holds `parked` bytes beyond its high_min, as kernel 6.7+ prints /proc/zoneinfo.
fn zoneinfo(a: std.mem.Allocator, parked: u64) ![]u8 {
    const hm = 2146;
    const fmt = "Node 0, zone   Normal\n  pages free     10\n  pagesets\n    cpu: 0\n              count:    {d}\n" ++
        "              high:     5000\n              batch:    63\n              high_min: {d}\n  vm stats threshold: 110\n" ++
        "  start_pfn:           4096\n";
    return std.fmt.allocPrint(a, fmt, .{ hm + parked / std.heap.pageSize(), hm });
}

test "a Linux unified pool counts the free pages parked on the per-CPU lists, at most MemTotal" {
    var driver: cuda.Driver = undefined;
    driver.api.cuDeviceGetAttribute = Fake.attribute;
    driver.api.cuMemGetInfo_v2 = Fake.memInfo;
    const ctx: cuda.Context = .{ .d = &driver, .device = 0, .handle = null };
    var problem: []const u8 = "";
    const g: u64 = 1 << 30;
    Fake.missing = false;
    Fake.integrated = 1;
    Fake.text = "MemTotal: 134217728 kB\nMemAvailable: 100663296 kB\n";
    defer Fake.zones = null;
    Fake.card_free = 128 << 30; // the host's counts stand below the card's free
    defer Fake.card_free = 40 << 30;
    const six = try zoneinfo(t.allocator, 6 * g);
    defer t.allocator.free(six);
    Fake.zones = six;
    try t.expectEqual(102 * g, (try poolFor(false, Fake, t.allocator, t.io, &ctx, &problem)).?.free);
    const forty = try zoneinfo(t.allocator, 40 * g);
    defer t.allocator.free(forty);
    Fake.zones = forty;
    try t.expectEqual(128 * g, (try poolFor(false, Fake, t.allocator, t.io, &ctx, &problem)).?.free); // MemTotal
    for ([_]?[]const u8{ null, "", "Node 0, zone Normal\n  pagesets\n    cpu: 0\n      count: x\n" }) |zones| {
        Fake.zones = zones;
        try t.expectEqual(96 * g, (try poolFor(false, Fake, t.allocator, t.io, &ctx, &problem)).?.free);
    }
    Fake.zones = six;
    Fake.zone_probes = 0;
    Fake.card_free = 40 << 30;
    const windows = (try poolFor(true, Fake, t.allocator, t.io, &ctx, &problem)).?;
    try t.expectEqual(@as(u64, 40 << 30), windows.free);
    Fake.integrated = 0;
    const card = (try poolFor(false, Fake, t.allocator, t.io, &ctx, &problem)).?;
    try t.expectEqual(@as(u64, 40 << 30), card.free);
    try t.expectEqual(@as(usize, 0), Fake.zone_probes);
}

test "the pool names the parked share it counted, for the debug log line" {
    var driver: cuda.Driver = undefined;
    driver.api.cuDeviceGetAttribute = Fake.attribute;
    driver.api.cuMemGetInfo_v2 = Fake.memInfo;
    const ctx: cuda.Context = .{ .d = &driver, .device = 0, .handle = null };
    var problem: []const u8 = "";
    const g: u64 = 1 << 30;
    Fake.missing = false;
    Fake.integrated = 1;
    Fake.text = "MemTotal: 134217728 kB\nMemAvailable: 130023424 kB\n";
    defer Fake.zones = null;
    Fake.card_free = 128 << 30;
    defer Fake.card_free = 40 << 30;
    const six = try zoneinfo(t.allocator, 6 * g);
    defer t.allocator.free(six);
    Fake.zones = six;
    try t.expectEqual(4 * g, (try poolFor(false, Fake, t.allocator, t.io, &ctx, &problem)).?.parked); // to MemTotal
    Fake.text = "MemTotal: 134217728 kB\nMemAvailable: 100663296 kB\n";
    try t.expectEqual(6 * g, (try poolFor(false, Fake, t.allocator, t.io, &ctx, &problem)).?.parked);
    Fake.card_free = 100 << 30; // CUDA free alone no longer caps the pool: a just-read checkpoint's clean pages count as room
    try t.expectEqual(6 * g, (try poolFor(false, Fake, t.allocator, t.io, &ctx, &problem)).?.parked);
    Fake.card_free = 90 << 30;
    try t.expectEqual(6 * g, (try poolFor(false, Fake, t.allocator, t.io, &ctx, &problem)).?.parked);
    Fake.card_free = 128 << 30;
    Fake.zones = null;
    try t.expectEqual(@as(u64, 0), (try poolFor(false, Fake, t.allocator, t.io, &ctx, &problem)).?.parked);
}

fn unifiedCtx(driver: *cuda.Driver) cuda.Context {
    driver.api.cuDeviceGetAttribute = Fake.attribute;
    driver.api.cuMemGetInfo_v2 = Fake.memInfo;
    return .{ .d = driver, .device = 0, .handle = null };
}

test "a GB10 after a 60 GB checkpoint read (6 Nov): clean checkpoint pages count as pool room" {
    var driver: cuda.Driver = undefined;
    const ctx = unifiedCtx(&driver);
    var problem: []const u8 = "";
    const g: u64 = 1 << 30;
    Fake.missing = false;
    Fake.integrated = 1;
    Fake.zones = null;
    defer Fake.card_free = 40 << 30;
    defer Fake.reserve = null;
    Fake.text = "MemTotal: 127535276 kB\nMemAvailable: 121477530 kB\n"; // a GB10's 121.63 GiB, 115.85 GiB available
    Fake.card_free = 6017 * g / 100; // CUDA's 60.17 GiB free
    Fake.reserve = "12.41"; // the reserve 6 Nov's 103.44 GiB grant implies
    const p = (try poolFor(false, Fake, t.allocator, t.io, &ctx, &problem)).?;
    const host: u64 = 121477530 * 1024;
    try t.expect(p.unified);
    try t.expectEqual(host, p.free);
    try t.expectApproxEqAbs(103.44, toGib(host - p.reserve), 0.005); // the grant MemAvailable alone gave
    try t.expectApproxEqAbs(55.68, toGib(p.free - @as(u64, Fake.card_free)), 0.005); // clean cached pages above CUDA's free
    try t.expectEqual(p.free - p.reserve, p.room(0)); // host free less the reserve: 103.44 GiB
    try t.expectApproxEqAbs(103.44, toGib(p.room(0)), 0.005);
}

test "a just-read 60 GB checkpoint keeps 1.3.2's budget without a pre-load page drop" {
    var driver: cuda.Driver = undefined;
    const ctx = unifiedCtx(&driver);
    var problem: []const u8 = "";
    const g: u64 = 1 << 30;
    Fake.missing = false;
    Fake.integrated = 1;
    Fake.zones = null;
    defer Fake.card_free = 40 << 30;
    defer Fake.reserve = null;
    Fake.text = "MemTotal: 127535276 kB\nMemAvailable: 121477530 kB\n"; // the 6 Nov GB10
    Fake.card_free = 6017 * g / 100; // CUDA's 60.17 GiB before the kernel reclaims the checkpoint's pages
    Fake.reserve = "12.41";
    const weights = 60 * g;
    const p = (try poolForCached(false, Fake, t.allocator, t.io, &ctx, weights, &problem)).?;
    const host: u64 = 121477530 * 1024;
    try t.expect(p.unified);
    try t.expectEqual(host, p.free); // the checkpoint's cached bytes are added back, not dropped
    try t.expectApproxEqAbs(103.44, toGib(p.room(0)), 0.005); // 1.3.2's grant; the weights fit
    try t.expect(p.room(0) > weights);
    const streams = 8 * (2 * g); // --parallel 8's rough stream reserve for this check
    try t.expectApproxEqAbs(43.72, toGib(cacheBytes(null, p.room(0), streams)), 0.01); // half the room, 16 GiB floor
}

test "a discrete card keeps its own counts: /proc is not read and its free is taken as reported" {
    var driver: cuda.Driver = undefined;
    const ctx = unifiedCtx(&driver);
    var problem: []const u8 = "";
    Fake.missing = false;
    Fake.integrated = 0;
    defer Fake.integrated = 1;
    defer Fake.card_free = 40 << 30;
    Fake.text = "MemTotal: 134217728 kB\nMemAvailable: 1048576 kB\n"; // a host figure far below: never read
    Fake.card_free = 30 << 30;
    Fake.probes = 0;
    inline for (.{ false, true }) |windows| {
        const p = (try poolFor(windows, Fake, t.allocator, t.io, &ctx, &problem)).?;
        try t.expect(!p.unified);
        try t.expectEqual(@as(u64, 30 << 30), p.free);
        try t.expectEqual(@as(u64, 64 << 30), p.total);
    }
    try t.expectEqual(@as(usize, 0), Fake.probes);
}

test "Windows pool: WSL2 reads it too, TENSORFOLD_UNIFIED_HOST_COUNTS takes only 0 or 1, and refuses a typo by name" {
    var driver: cuda.Driver = undefined;
    driver.api.cuDeviceGetAttribute = Fake.attribute;
    driver.api.cuMemGetInfo_v2 = Fake.memInfo;
    const ctx: cuda.Context = .{ .d = &driver, .device = 0, .handle = null };
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var problem: []const u8 = "";
    Fake.missing = false;
    Fake.integrated = 1;
    Fake.text = "MemTotal: 33554432 kB\nMemAvailable: 25165824 kB\n";
    Fake.zones = null;
    defer Fake.host_counts = null;
    defer Fake.wsl_distro = null;
    Fake.wsl_distro = "Ubuntu";
    Fake.probes = 0;
    const wsl = (try poolFor(false, Fake, arena.allocator(), t.io, &ctx, &problem)).?;
    try t.expectEqual(@as(u64, 40 << 30), wsl.free);
    try t.expectEqual(@as(usize, 0), Fake.probes);
    Fake.host_counts = "1";
    try t.expectEqual(@as(u64, 24 << 30), (try poolFor(false, Fake, arena.allocator(), t.io, &ctx, &problem)).?.free);
    Fake.wsl_distro = null;
    Fake.host_counts = "0";
    try t.expectEqual(@as(u64, 40 << 30), (try poolFor(false, Fake, arena.allocator(), t.io, &ctx, &problem)).?.free);
    for ([_][:0]const u8{ "2", "01", "true", "yes" }) |typo| {
        Fake.host_counts = typo;
        problem = "";
        try t.expect((try poolFor(false, Fake, arena.allocator(), t.io, &ctx, &problem)) == null);
        try t.expect(std.mem.startsWith(u8, problem, "TENSORFOLD_UNIFIED_HOST_COUNTS=\""));
    }
    Fake.host_counts = null;
    try t.expectEqual(@as(u64, 24 << 30), (try poolFor(false, Fake, arena.allocator(), t.io, &ctx, &problem)).?.free);
}

test "a vision tower's sizing refusal names the field, from the sizing path too" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const memory = @import("cuda_family_memory.zig");
    const api = @import("engine_api");
    const Tower = struct {
        pub fn textWeightBytes(_: std.mem.Allocator, _: std.Io, _: []const u8) !?u64 {
            return 0;
        }
        pub fn visionBytes(_: std.mem.Allocator, _: std.Io, _: []const u8, _: u32, _: u32) !u64 {
            return error.Hy4VisionRope2dPercent;
        }
        pub fn explain(_: ?*anyopaque, err: anyerror) ?[]const u8 {
            return switch (err) {
                error.Hy4VisionRope2dPercent => "--vision: vision_config.rope_2d_percent must be 1.0",
                else => null,
            };
        }
        pub const explains_open = true;
    };
    var problem: []const u8 = "";
    const o: api.Open = .{ .dir = "d", .model_type = "m", .vision = .{} };
    try t.expect((try memory.weights(Tower, arena.allocator(), t.io, o, &problem, .{})) == null);
    try t.expectEqualStrings("--vision: vision_config.rope_2d_percent must be 1.0", problem);
    // without the family's explanation the sizing path still names its own failure
    const Plain = struct {
        pub fn textWeightBytes(_: std.mem.Allocator, _: std.Io, _: []const u8) !?u64 {
            return 0;
        }
        pub fn visionBytes(_: std.mem.Allocator, _: std.Io, _: []const u8, _: u32, _: u32) !u64 {
            return error.Hy4VisionFullAttention;
        }
    };
    problem = "";
    try t.expect((try memory.weights(Plain, arena.allocator(), t.io, o, &problem, .{})) == null);
    try t.expectEqualStrings("cannot size the vision tower (Hy4VisionFullAttention)", problem);
}

test "Windows pool: only a cold open waits for a restart still releasing host memory" {
    var driver: cuda.Driver = undefined;
    const ctx = unifiedCtx(&driver);
    var problem: []const u8 = "";
    const g: u64 = 1 << 30;
    Fake.missing = false;
    Fake.integrated = 1;
    Fake.zones = null;
    Fake.card_free = 128 << 30;
    defer Fake.card_free = 40 << 30;
    Fake.probes = 0;
    Fake.settles = 0;
    defer Fake.script = &.{};
    Fake.script = &.{
        "MemTotal: 134217728 kB\nMemAvailable: 16777216 kB\n",
        "MemTotal: 134217728 kB\nMemAvailable: 25165824 kB\n",
        "MemTotal: 134217728 kB\nMemAvailable: 25165824 kB\n",
    };
    // post-load and live probes keep the immediate reading
    var pool = (try poolFor(false, Fake, t.allocator, t.io, &ctx, &problem)).?;
    try t.expectEqual(16 * g, pool.free);
    try t.expectEqual(@as(usize, 1), Fake.probes);
    try t.expectEqual(@as(usize, 0), Fake.settles);
    // the previous server's memory is still coming back: cold open reads again while the figure climbs
    Fake.probes = 0;
    pool = (try poolSettledFor(false, Fake, t.allocator, t.io, &ctx, &problem)).?;
    try t.expectEqual(24 * g, pool.free);
    try t.expectEqual(@as(usize, 3), Fake.probes);
    try t.expectEqual(@as(usize, 2), Fake.settles);
    // a figure that falls is not a release still landing: the lower reading stands without more waiting
    Fake.script = &.{
        "MemTotal: 134217728 kB\nMemAvailable: 25165824 kB\n",
        "MemTotal: 134217728 kB\nMemAvailable: 16777216 kB\n",
    };
    Fake.probes = 0;
    Fake.settles = 0;
    pool = (try poolSettledFor(false, Fake, t.allocator, t.io, &ctx, &problem)).?;
    try t.expectEqual(16 * g, pool.free);
    try t.expectEqual(@as(usize, 2), Fake.probes);
    try t.expectEqual(@as(usize, 1), Fake.settles);
}

test "Windows pool: a cold open whose free figure keeps climbing is bounded, and the latest reading stands" {
    var driver: cuda.Driver = undefined;
    const ctx = unifiedCtx(&driver);
    var problem: []const u8 = "";
    const g: u64 = 1 << 30;
    Fake.missing = false;
    Fake.integrated = 1;
    Fake.zones = null;
    Fake.card_free = 128 << 30;
    defer Fake.card_free = 40 << 30;
    Fake.probes = 0;
    Fake.settles = 0;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var texts: [16]?[]const u8 = undefined;
    for (&texts, 0..) |*body, i| body.* = try std.fmt.allocPrint(arena.allocator(), "MemTotal: 134217728 kB\nMemAvailable: {d} kB\n", .{(8 + i * 4) << 20});
    Fake.script = &texts;
    defer Fake.script = &.{};
    const pool = (try poolSettledFor(false, Fake, t.allocator, t.io, &ctx, &problem)).?;
    try t.expectEqual(68 * g, pool.free);
    try t.expectEqual(@as(usize, 16), Fake.probes);
    try t.expectEqual(@as(usize, 15), Fake.settles);
}
