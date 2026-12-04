const std = @import("std");
const cuda = @import("cuda");
const api = @import("engine_api");
const WeightPlacement = @import("cuda_family_memory.zig").WeightPlacement;
const placement = @import("cuda_family_memory.zig").placement;
const admit = @import("cuda_family_memory.zig").admit;
const poolFor = @import("cuda_family_memory.zig").poolFor;
const poolForCached = @import("cuda_family_memory.zig").poolForCached;
const toGib = @import("cuda_family_memory.zig").toGib;
const cacheBytes = @import("cuda_memory.zig").cacheBytes;
const t = std.testing;

test "pre-open admission uses explicit family placement and counts only startup staging transiently" {
    const AffineFamily = struct {
        pub fn weightPlacement(_: std.mem.Allocator, _: std.Io, o: api.Open, unified: bool) !?WeightPlacement {
            if (unified) return null;
            if ((o.embedding_residency orelse .auto) == .host) return .{ .device_resident = 900, .host_resident = 200, .host_startup_peak = 240, .host_serving = 220, .device_staging = 50 };
            return .{ .device_resident = 1050, .device_staging = 50 };
        }
    };
    var problem: []const u8 = "";
    const host = (try placement(AffineFamily, t.allocator, t.io, .{ .dir = "unused", .model_type = "test", .embedding_residency = .host }, false, &problem)).?;
    const device = (try placement(AffineFamily, t.allocator, t.io, .{ .dir = "unused", .model_type = "test", .embedding_residency = .device }, false, &problem)).?;
    try t.expect(!host.admitsStartup(949));
    try t.expect(host.admitsStartup(950));
    try t.expect(!device.admitsStartup(1000));
    const pool: @import("cuda_memory.zig").Pool = .{ .free = 1000, .total = 2000, .reserve = 0, .limit = null, .unified = false };
    try t.expect(try admit(t.allocator, host, pool, 0, &problem));
    try t.expect(!try admit(t.allocator, device, pool, 0, &problem));
    try t.expect(std.mem.indexOf(u8, problem, "startup device peak") != null);
    t.allocator.free(problem);
    problem = "";
    try t.expectEqual(@as(u64, 240), host.startupHost()); // startup dominates later host commitments
    const gibibyte: u64 = 1 << 30;
    const total = 32 * gibibyte;
    const available = 20 * gibibyte;
    const room = available - @import("cuda_memory.zig").hostReserveBytes(total);
    const exact_fit: WeightPlacement = .{ .device_resident = 1, .host_resident = room - 2, .host_startup_peak = room, .host_serving = room - 1 };
    try t.expectEqual(room, exact_fit.startupHost()); // the startup peak is the largest host phase
    try t.expect(try @import("cuda_family_memory.zig").admitHost(t.allocator, exact_fit, .{ .total = total, .available = available }, &problem));
    var one_byte_over = exact_fit;
    one_byte_over.host_startup_peak = room + 1;
    try t.expectEqual(room + 1, one_byte_over.startupHost());
    try t.expect(!try @import("cuda_family_memory.zig").admitHost(t.allocator, one_byte_over, .{ .total = total, .available = available }, &problem));
    try t.expect(std.mem.indexOf(u8, problem, "already pinned") != null);
    t.allocator.free(problem);
    problem = "";
    try t.expectEqual(@as(u64, 900), host.device_resident); // used by later pool accounting after staging is freed
    try t.expectEqual(@as(u64, 50), host.device_staging);
    try t.expectEqual(@as(u64, 200), host.host_resident); // host commitments do not consume the discrete GPU's room

    const sequential: WeightPlacement = .{ .device_resident = 1000, .device_staging = 50, .device_startup_peak = 1000 };
    try t.expectEqual(@as(u64, 1000), sequential.startupDevice()); // vision loads after the text staging buffer is released
    try t.expect(sequential.admitsStartup(1000));
    const future_host: WeightPlacement = .{ .device_resident = 1, .host_resident = 10, .host_serving = 12, .host_future_commitment = 6 };
    try t.expectEqual(@as(u64, 18), future_host.startupHost()); // on-demand serving allocations reserve future trainer pins too

    const LegacyFamily = struct {
        pub fn weightPlacement(_: std.mem.Allocator, _: std.Io, _: api.Open, _: bool) !?WeightPlacement {
            return null;
        }
        pub fn tensorWeightBytes(_: std.mem.Allocator, _: std.Io, _: []const u8, _: bool) !u64 {
            return 777;
        }
        pub fn futureHostCommitment(_: std.mem.Allocator, _: std.Io, o: api.Open) !u64 {
            return if (o.slide) 123 else 0;
        }
    };
    const legacy = (try placement(LegacyFamily, t.allocator, t.io, .{ .dir = "unused", .model_type = "test" }, false, &problem)).?;
    try t.expectEqual(@as(u64, 777), legacy.device_resident); // null custom placement retains the old estimate
    const future = (try placement(LegacyFamily, t.allocator, t.io, .{ .dir = "unused", .model_type = "test", .slide = true }, false, &problem)).?;
    try t.expectEqual(@as(u64, 777), future.device_resident);
    try t.expectEqual(@as(u64, 123), future.host_future_commitment); // future host buffers are budgeted without host embedding
    try t.expectEqual(@as(u64, 123), future.startupHost());
}

test "a placement hook failure preserves the family's refusal wording" {
    const Explains = struct {
        pub fn weightPlacement(_: std.mem.Allocator, _: std.Io, _: api.Open, _: bool) !?WeightPlacement {
            return error.FamilyPlacementRefused;
        }
        pub fn explain(_: ?*anyopaque, err: anyerror) ?[]const u8 {
            return if (err == error.FamilyPlacementRefused) "family-specific placement refusal" else null;
        }
    };
    var problem: []const u8 = "";
    try t.expect((try placement(Explains, t.allocator, t.io, .{ .dir = "unused", .model_type = "test" }, false, &problem)) == null);
    try t.expectEqualStrings("family-specific placement refusal", problem);
}

const Fake = struct {
    var integrated: c_int = 1;
    var card_free: usize = 40 << 30; // what cuMemGetInfo reports free
    var missing = false;
    var text: ?[]const u8 = null;
    var zones: ?[]const u8 = null;
    var probes: usize = 0;
    var zone_probes: usize = 0;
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
    pub fn procText(a: std.mem.Allocator, _: std.Io, path: []const u8) ?[]u8 {
        if (std.mem.eql(u8, path, "/proc/zoneinfo")) {
            zone_probes += 1;
            return a.dupe(u8, zones orelse return null) catch null;
        }
        probes += 1;
        return a.dupe(u8, text orelse return null) catch null;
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
    try t.expect((try memory.weights(Tower, arena.allocator(), t.io, o, &problem)) == null);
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
    try t.expect((try memory.weights(Plain, arena.allocator(), t.io, o, &problem)) == null);
    try t.expectEqualStrings("cannot size the vision tower (Hy4VisionFullAttention)", problem);
}
