//! CUDA VMM sleep/wake on an injected driver: same addresses and graphs every cycle, verified bytes, clean unwinds.
const std = @import("std");
const vmm = @import("cuda_vmm_sleep.zig");
const Fake = @import("cuda_vmm_sleep_fake.zig").Fake;
const t = std.testing;

const granularity: usize = 64 << 10;
const lens = [_]usize{ 100_003, 2 * granularity + 17, 4096 };
const kv_len: usize = 3 * 4096 + 5;

/// A checkpoint whose tensor bytes are a fixed function of index and offset, with planted source faults.
const Src = struct {
    corrupt: ?struct { index: usize, offset: usize } = null,
    short: ?usize = null,
    /// A region whose graph launches are tried from inside each read, while a wake is still streaming.
    probe: ?*vmm.Region = null,
    probed: usize = 0,
    admitted: usize = 0,

    fn byte(index: usize, offset: usize) u8 {
        const x: u64 = (@as(u64, index) << 40) ^ offset;
        return @truncate((x *% 0x9e3779b97f4a7c15) >> 56);
    }

    fn read(ctx: *anyopaque, index: usize, offset: usize, out: []u8) bool {
        const s: *Src = @ptrCast(@alignCast(ctx));
        if (s.short == index) return false;
        if (s.probe) |region| {
            s.probed += 1;
            if (region.admitLaunch(execs[0])) |_| {
                s.admitted += 1;
            } else |_| {}
        }
        for (out, 0..) |*b, i| b.* = byte(index, offset + i);
        if (s.corrupt) |c| if (c.index == index and c.offset >= offset and c.offset < offset + out.len) {
            out[c.offset - offset] ^= 0x80;
        };
        return true;
    }

    fn source(s: *Src) vmm.Source {
        return .{ .ctx = s, .read = read };
    }
};

const execs = [_]u64{ 0xA11CE, 0xB0B };

/// A loaded region: three tensors (one spans chunks), one KV range, two captured graph execs.
const Rig = struct {
    fake: Fake,
    region: vmm.Region,
    src: Src = .{},
    weights: [lens.len]u64 = undefined,
    kv: u64 = 0,

    fn setup(r: *Rig, staging: usize) !void {
        r.* = .{ .fake = .init(t.allocator), .region = undefined };
        errdefer r.fake.deinit();
        r.region = try vmm.Region.init(t.allocator, r.fake.driver(), .{ .bytes = 6 * granularity, .granularity = granularity, .staging = staging });
        errdefer r.region.deinit() catch {};
        for (lens, 0..) |len, i| r.weights[i] = try r.region.place("w", len, 256);
        r.kv = try r.region.placeKv(kv_len, 4096);
        try r.region.load(r.src.source());
        for (execs) |e| try r.region.capture(e);
    }

    fn deinit(r: *Rig) !void {
        defer r.fake.deinit();
        try r.region.deinit();
        try t.expectEqual(@as(usize, 0), r.fake.live());
        try t.expectEqual(@as(usize, 0), r.fake.maps.items.len);
        try t.expectEqual(@as(usize, 1), r.fake.reserves);
        try t.expectEqual(@as(usize, 1), r.fake.frees);
        try t.expect(!r.fake.misuse);
    }

    /// A graph exec's launch: admitted by the region, then reading every weight at its captured address.
    fn launch(r: *Rig, exec: u64) !void {
        try r.region.admitLaunch(exec);
        var buf: [4096]u8 = undefined;
        for (r.weights, lens, 0..) |va, len, index| {
            var off: usize = 0;
            while (off < len) : (off += buf.len) {
                const n = @min(buf.len, len - off);
                if (!r.fake.peek(va + off, buf[0..n])) return error.Unmapped;
                for (buf[0..n], 0..) |b, i| if (b != Src.byte(index, off + i)) return error.WrongWeights;
            }
        }
    }

    /// Asleep with nothing physical held and every launch refused.
    fn expectReleased(r: *Rig) !void {
        try t.expectEqual(vmm.State.asleep, r.region.state);
        try t.expectEqual(@as(usize, 0), r.region.residentBytes());
        try t.expectEqual(@as(usize, 0), r.fake.live());
        try t.expectEqual(@as(usize, 0), r.fake.maps.items.len);
        for (execs) |e| try t.expectError(error.GraphsBlocked, r.region.admitLaunch(e));
    }
};

fn kvPattern(cycle: usize, out: []u8) void {
    for (out, 0..) |*b, i| b.* = @truncate((cycle *% 131) ^ (i *% 7) ^ (i >> 8));
}

test "cuda vmm sleep: 200 sleep/wake cycles keep every address, graph exec and KV byte with no recapture" {
    var rig: Rig = undefined;
    try rig.setup(4093);
    const va = rig.region.va;
    const weights = rig.weights;
    const kv_va = rig.kv;
    var kv: [kv_len]u8 = undefined;
    var back: [kv_len]u8 = undefined;
    for (0..200) |cycle| {
        kvPattern(cycle, &kv);
        try t.expect(rig.fake.poke(kv_va, &kv));
        for (execs) |e| try rig.launch(e);
        try rig.region.sleep(0);
        try rig.expectReleased();
        try rig.region.wake(rig.src.source());
        try t.expectEqual(va, rig.region.va);
        try t.expectEqualSlices(u64, &weights, &rig.weights);
        try t.expectEqualSlices(u64, &execs, rig.region.graphs.items);
        try t.expectEqual(rig.region.len, rig.region.residentBytes());
        try t.expect(rig.fake.peek(kv_va, &back));
        try t.expectEqualSlices(u8, &kv, &back);
        for (execs) |e| try rig.launch(e);
    }
    try t.expectEqual(@as(u64, 200), rig.region.stats.sleeps);
    try t.expectEqual(@as(u64, 200), rig.region.stats.wakes);
    try t.expectEqual(@as(u64, execs.len), rig.region.stats.captures);
    try t.expectEqual(@as(u64, 1), rig.region.stats.reserves);
    try t.expectEqual(@as(usize, 1), rig.fake.reserves);
    try t.expectEqual(@as(usize, 0), rig.fake.frees);
    try rig.deinit();
}

test "cuda vmm sleep: an active lane refuses sleep and leaves every chunk mapped and launchable" {
    var rig: Rig = undefined;
    try rig.setup(1 << 20);
    try t.expectError(error.ActiveLanes, rig.region.sleep(1));
    try t.expectEqual(vmm.State.awake, rig.region.state);
    try t.expectEqual(rig.region.len, rig.region.residentBytes());
    try rig.launch(execs[0]);
    try t.expectError(error.NotAsleep, rig.region.wake(rig.src.source()));
    try t.expectError(error.UnknownGraph, rig.region.admitLaunch(0xDEAD));
    try rig.region.sleep(0);
    try t.expectError(error.NotAwake, rig.region.sleep(0));
    try rig.deinit();
}

const Phase = enum { sleep, wake };
const Planted = struct {
    name: []const u8,
    phase: Phase,
    err: anyerror,
    plant: *const fn (*Rig) void,
};

fn corruptSource(r: *Rig) void {
    r.src.corrupt = .{ .index = 1, .offset = granularity + 3 };
}
fn shortSource(r: *Rig) void {
    r.src.short = 2;
}
fn flipWeight(r: *Rig) void {
    r.fake.flip_write = r.weights[0] + 77;
}
fn flipKv(r: *Rig) void {
    r.fake.flip_write = r.kv + kv_len - 1;
}
fn oomThird(r: *Rig) void {
    r.fake.fail_create = r.fake.creates + 2;
}
fn mapFourth(r: *Rig) void {
    r.fake.fail_map = r.fake.maps_made + 3;
}
fn accessSecond(r: *Rig) void {
    r.fake.fail_access = r.fake.accesses + 1;
}
fn unmapSecond(r: *Rig) void {
    r.fake.fail_unmap = r.fake.unmaps + 1;
}
fn activeLane(_: *Rig) void {}

const planted = [_]Planted{
    .{ .name = "checkpoint byte changed on disk", .phase = .wake, .err = error.SourceHashMismatch, .plant = corruptSource },
    .{ .name = "checkpoint read cut short", .phase = .wake, .err = error.ShortSource, .plant = shortSource },
    .{ .name = "device write flips a weight bit", .phase = .wake, .err = error.WeightHashMismatch, .plant = flipWeight },
    .{ .name = "device write flips a restored KV bit", .phase = .wake, .err = error.KvMismatch, .plant = flipKv },
    .{ .name = "cuMemCreate out of memory on the third chunk", .phase = .wake, .err = error.OutOfMemory, .plant = oomThird },
    .{ .name = "cuMemMap fails on the fourth chunk", .phase = .wake, .err = error.MapFailed, .plant = mapFourth },
    .{ .name = "cuMemSetAccess fails on the second chunk", .phase = .wake, .err = error.AccessFailed, .plant = accessSecond },
    .{ .name = "cuMemUnmap fails on the second chunk", .phase = .sleep, .err = error.UnmapFailed, .plant = unmapSecond },
    .{ .name = "a lane still decoding", .phase = .sleep, .err = error.ActiveLanes, .plant = activeLane },
};

test "cuda vmm sleep: every planted fault is caught before any graph exec can launch" {
    for (planted) |p| {
        var rig: Rig = undefined;
        try rig.setup(4093);
        p.plant(&rig);
        switch (p.phase) {
            .sleep => {
                const lanes: usize = if (p.plant == &activeLane) 1 else 0;
                try t.expectError(p.err, rig.region.sleep(lanes));
                if (p.err == error.ActiveLanes) {
                    try rig.launch(execs[0]);
                } else {
                    try t.expectEqual(vmm.State.broken, rig.region.state);
                    for (execs) |e| try t.expectError(error.GraphsBlocked, rig.region.admitLaunch(e));
                    try t.expectError(error.Broken, rig.region.wake(rig.src.source()));
                }
            },
            .wake => {
                try rig.region.sleep(0);
                try t.expectError(p.err, rig.region.wake(rig.src.source()));
                rig.expectReleased() catch |err| {
                    std.debug.print("planted fault left state behind: {s}\n", .{p.name});
                    return err;
                };
                try t.expect(!rig.fake.misuse);
                rig.src = .{};
                try rig.region.wake(rig.src.source());
                for (execs) |e| try rig.launch(e);
            },
        }
        try rig.deinit();
    }
    try t.expect(planted.len >= 6);
}

test "cuda vmm sleep: graph execs stay refused while a wake has every chunk mapped but is still streaming" {
    var rig: Rig = undefined;
    try rig.setup(4093);
    try rig.region.sleep(0);
    rig.src.probe = &rig.region;
    try rig.region.wake(rig.src.source());
    try t.expect(rig.src.probed > lens.len);
    try t.expectEqual(@as(usize, 0), rig.src.admitted);
    rig.src.probe = null;
    try rig.launch(execs[1]);
    try rig.deinit();
}

test "cuda vmm sleep: a failed first load releases what it mapped and never opens the launch gate" {
    var fake = Fake.init(t.allocator);
    defer fake.deinit();
    var src: Src = .{ .short = 0 };
    var region = try vmm.Region.init(t.allocator, fake.driver(), .{ .bytes = 3 * granularity, .granularity = granularity });
    var open = true;
    defer if (open) region.deinit() catch {};
    _ = try region.place("w", 2 * granularity, 64);
    try region.capture(execs[0]);
    try t.expectError(error.ShortSource, region.load(src.source()));
    try t.expectEqual(@as(usize, 0), fake.live());
    try t.expectError(error.GraphsBlocked, region.admitLaunch(execs[0]));
    try t.expectError(error.NotAsleep, region.wake(src.source()));
    src.short = null;
    try region.load(src.source());
    try region.admitLaunch(execs[0]);
    try t.expectError(error.NotAsleep, region.place("late", 16, 16));
    open = false;
    try region.deinit();
    try t.expectEqual(@as(usize, 0), fake.live());
    try t.expect(!fake.misuse);
}

test "cuda vmm sleep: granularity, alignment and byte arithmetic are checked at every boundary" {
    const max = std.math.maxInt(usize);
    try t.expectError(error.BadGranularity, vmm.alignUp(1, 0));
    try t.expectError(error.BadGranularity, vmm.alignUp(1, 3 << 10));
    try t.expectError(error.Overflow, vmm.alignUp(max, 4096));
    try t.expectError(error.Overflow, vmm.alignUp(max - 4094, 4096));
    try t.expectEqual(@as(usize, max - 4095), try vmm.alignUp(max - 4095, 4096));
    try t.expectEqual(@as(usize, 0), try vmm.alignUp(0, 4096));
    try t.expectEqual(@as(usize, 8192), try vmm.alignUp(4097, 4096));
    var fake = Fake.init(t.allocator);
    defer fake.deinit();
    const d = fake.driver();
    try t.expectError(error.BadGranularity, vmm.Region.init(t.allocator, d, .{ .bytes = 1, .granularity = 0 }));
    try t.expectError(error.BadGranularity, vmm.Region.init(t.allocator, d, .{ .bytes = 1, .granularity = 3 << 16 }));
    try t.expectError(error.BadGranularity, vmm.Region.init(t.allocator, d, .{ .bytes = 1, .granularity = granularity, .chunk = granularity + 4096 }));
    try t.expectError(error.OutOfRange, vmm.Region.init(t.allocator, d, .{ .bytes = 0, .granularity = granularity }));
    try t.expectError(error.Overflow, vmm.Region.init(t.allocator, d, .{ .bytes = max - 10, .granularity = granularity }));
    try t.expectEqual(@as(usize, 0), fake.reserves);
    var region = try vmm.Region.init(t.allocator, d, .{ .bytes = granularity + 1, .granularity = granularity, .chunk = 2 * granularity });
    var open = true;
    defer if (open) region.deinit() catch {};
    try t.expectEqual(2 * granularity, region.len);
    try t.expectEqual(@as(usize, 1), region.handles.len);
    try t.expectEqual(@as(u64, 0), region.va % granularity);
    try t.expectError(error.OutOfRange, region.place("empty", 0, 64));
    try t.expectError(error.BadGranularity, region.place("odd", 16, 48));
    try t.expectError(error.OutOfRange, region.place("whole", max, 64));
    try t.expectError(error.OutOfRange, region.place("past", 2 * granularity + 1, 64));
    const first = try region.place("a", 100, 64);
    try t.expectEqual(region.va, first);
    try t.expectError(error.Overflow, region.place("huge", max, 64));
    try t.expectError(error.OutOfRange, region.place("far", 1, @as(usize, 1) << 63));
    try t.expectEqual(region.va + 128, try region.place("b", 2 * granularity - 128, 128));
    try t.expectError(error.OutOfRange, region.place("full", 1, 1));
    try t.expectError(error.OutOfRange, region.placeKv(1, 1));
    open = false;
    try region.deinit();
    try t.expect(!fake.misuse);
}

test "cuda vmm sleep: TF_CUDA_VMM_SLEEP_WAKE is strict, off by default and refused by name at both entrypoints" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const Env = struct {
        value: ?[]const u8,
        pub fn get(e: @This(), name: []const u8) ?[]const u8 {
            return if (std.mem.eql(u8, name, vmm.env_name)) e.value else null;
        }
    };
    const settings = @import("sys").environment;
    const sink = @import("sys").verify_sink;
    try t.expect(try vmm.refusal(a, Env{ .value = null }) == null);
    try t.expect(try vmm.refusal(a, Env{ .value = "0" }) == null);
    try t.expectEqualStrings(vmm.unwired, (try vmm.refusal(a, Env{ .value = "1" })).?);
    for ([_][]const u8{ "", " ", "2", "true", "on", "yes", "01x" }) |bad| {
        const why = (try vmm.refusal(a, Env{ .value = bad })) orelse return error.TestUnexpectedResult;
        try t.expect(std.mem.startsWith(u8, why, vmm.env_name ++ "="));
        try t.expect(!std.mem.eql(u8, why, vmm.unwired));
        const registry = (try settings.refusal(a, Env{ .value = bad }, .{ .cuda = true })) orelse return error.TestUnexpectedResult;
        try t.expectEqualStrings(why, registry);
        // the CLI's start admission (the registry, then the sink audit) refuses the same text by the same name
        const start = (try sink.startup(a, Env{ .value = bad }, .{ .cuda = true })) orelse return error.TestUnexpectedResult;
        try t.expectEqualStrings(why, start);
    }
    try t.expect(try settings.refusal(a, Env{ .value = "1" }, .{ .cuda = true }) == null);
    try t.expect(try sink.startup(a, Env{ .value = "1" }, .{ .cuda = true }) == null);
    try t.expect(try settings.refusal(a, Env{ .value = "2" }, .{ .metal = true }) == null);
    const native = @embedFile("../native/cuda.zig");
    const startup = try at(native, "if (try refusals.startup(a, o, problem)) return null;");
    const sleep_wake = try at(native, "cuda_vmm_sleep.refusal(a, platform.environment.Process{})");
    try t.expect(startup < sleep_wake);
    try t.expect(sleep_wake < try at(native, "@import(\"moss_image_host.zig\").open("));
    try t.expect(sleep_wake < try at(native, "@import(\"cuda_pipeline.zig\").admit("));
    const cli = @embedFile("../cli/cuda_main.zig");
    const settled = try at(cli, "if (try startRefusal(init.arena.allocator(), init.environ_map,");
    const strict = try at(cli, "fn startRefusal(");
    const parsed = try at(cli, "if (try @import(\"sys\").verify_sink.startup(a, environment, flags)) |why| return why;");
    const admission = @embedFile("../platform/environment_verify_sink.zig");
    const registry_first = try at(admission, "if (try environment.refusal(a, env, flags)) |why| return why;");
    try t.expect(try at(admission, "pub fn startup(") < registry_first);
    try t.expect(registry_first < try at(admission, "return unwired(a, env, false);"));
    try t.expect(strict < parsed and parsed < try at(cli, "return @import(\"native_engines\").decode_feedback.refusal();"));
    const direct = try at(cli, "if (try core.cuda_vmm_sleep.refusal(init.arena.allocator(), init.environ_map)) |why| {");
    try t.expect(settled < direct);
    try t.expect(direct < try at(cli, "var driver = try cuda.Driver.open();"));
    try t.expectEqual(@as(?usize, null), std.mem.indexOf(u8, cli[settled + 1 .. direct], "return 0;"));
}

fn at(src: []const u8, needle: []const u8) !usize {
    const i = std.mem.indexOf(u8, src, needle) orelse return error.TestUnexpectedResult;
    if (std.mem.indexOfPos(u8, src, i + 1, needle) != null) return error.TestUnexpectedResult;
    return i;
}

test "cuda vmm sleep: the CUDA adapter type-checks and fails closed without a driver" {
    const cuda_impl = @import("cuda_vmm_sleep_cuda.zig");
    t.refAllDecls(cuda_impl.Cuda);
    if (cuda_impl.Cuda.open(0)) |opened| {
        var c = opened;
        defer c.close();
        try t.expect(c.granularity >= 2 << 20 and std.math.isPowerOfTwo(c.granularity));
        _ = c.driver();
    } else |err| switch (err) {
        error.DriverUnavailable, error.MissingSymbol, error.Unsupported => {},
    }
}
