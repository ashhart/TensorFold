//! How many streams the CUDA host serves at load: the page plan's lanes, or the whole windows its room holds.
const std = @import("std");
const api = @import("engine_api");
const lanes = @import("lanes");
const kv_pool = @import("core").kv_pool;
const budget = @import("cuda_memory.zig");
const kv_pages = @import("cuda_kv_pool.zig");
const toGib = @import("cuda_family_memory.zig").toGib;
const ledger = @import("cuda_ledger.zig");
const Allocator = std.mem.Allocator;

/// The admit's refusals: no stream fits, or --parallel asks for more than the budget holds.
const no_stream = "the CUDA memory budget fits no stream: one at a {d}-token window takes {d:.2} GiB, " ++
    "and {d:.2} GiB is left after the model's {d:.2} GiB and the {d:.1} GiB reserve{s}; " ++
    "lower --context, or free device memory";
const too_many = "--parallel {d} needs {d:.2} GiB for its streams at a {d}-token window, " ++
    "and the CUDA memory budget leaves {d:.2} GiB{s}: serve --parallel {d}, or lower --context";

/// What load knows when it counts streams.
pub const Budget = struct {
    room: u64,
    model: u64,
    reserve: u64,
    low: []const u8, // names the rank whose room bounds the streams, when it is not this one
    window: i64, // the context window (cuda_window.zig)
    stream_bytes: u64,
    host_cache: bool,
    host_budget: u64, // a host prompt cache's bytes (0: none)
    share: bool, // TF_KV_SHARE: the prompt cache's kept states are pool pages
};

/// The streams served, the page plan and layout or the KV ledger plan, and TF_KV_SHARE's count when states take slots.
pub const Count = struct { streams: u32, paged: ?kv_pages.Plan, layout: ?kv_pool.Layout, ledger: ?ledger.Plan = null, slots: ?usize = null, planned: ?kv_pool.Budget = null, extra_device: u64 = 0 };

pub const CacheRoom = struct { room: u64, streams: u64 };

/// A host cache sits beside every admitted full window, including a request ledger's declared scratch.
pub fn cacheRoom(room: u64, stream_bytes: u64, free: u32, counted: Count) CacheRoom {
    if (counted.ledger) |p| return .{
        .room = room -| p.cost.each.scratch,
        .streams = p.one_full *| (counted.streams -| p.standing.streams),
    };
    return .{ .room = room -| counted.extra_device, .streams = stream_bytes *| (counted.streams -| free) };
}

/// TF_KV_SHARE: the cache's part made pool pages, all of it unless the family keeps its states' rest elsewhere (GLM).
pub fn keptPpm(comptime F: type, share: bool) u32 {
    if (!share) return 0;
    return if (@hasDecl(F, "share_kept_ppm")) F.share_kept_ppm else 1_000_000;
}

/// TF_KV_SHARE's store opens over a cache to make pages of, or for a family keeping copies (GLM) when it keeps any.
pub fn opensStore(comptime F: type, share: bool, cache: u64, limit: usize) bool {
    return share and if (keptPpm(F, true) == 0) limit > 0 else cache > 0;
}

/// TF_KV_SHARE's store at load: the states it holds (its slots', else TF_KV_SHARE's), or null where none opens.
pub fn shareStore(comptime F: type, share: bool, cache: u64, slots: ?usize, snaps: usize) !?usize {
    if (!share) return null;
    const limit = if (slots != null) snaps else try @import("core").kv_prompts.sharing();
    return if (opensStore(F, true, cache, limit)) limit else null;
}

/// TF_KV_SHARE's count when its states take the plan's slots: share on, a layout slot, and the cache on the device.
pub fn shareSlots(share: bool, snap_bytes: u64, host_cache: bool) !?usize {
    return if (share and snap_bytes > 0 and !host_cache) try @import("core").kv_prompts.sharing() else null;
}

/// A family's slot limit applies to the whole CUDA request, before any stream accounting.
fn admissionRequest(comptime F: type, o: api.Open) !api.Open {
    var request = o;
    if (comptime @hasDecl(F, "requestedLanes")) request.lanes = try F.requestedLanes(o.lanes, o.lanes_fixed);
    return request;
}

/// The family's streams in `b.room`; null with `problem` set when none fit or --parallel asks for more than fit.
pub fn count(comptime F: type, a: Allocator, loaded: anytype, o: api.Open, b: Budget, problem: *[]const u8) !?Count {
    var request = try admissionRequest(F, o);
    if (comptime @hasDecl(F, "allocatedLanes")) request.lanes = try F.allocatedLanes(request.lanes, request.lanes_fixed, loaded.free_streams);
    const free = loaded.free_streams;
    const preallocates_lanes = if (@hasDecl(F, "preallocates_lanes")) F.preallocates_lanes else @hasField(F.Options, "lanes");
    const grow = budget.growRoom(b.room, !preallocates_lanes);
    const wrapped = kv_pages.wrapped(F, loaded, free, b.stream_bytes, b.room);
    if (wrapped.layout) |l| {
        const slots = try shareSlots(b.share, l.snap_bytes, b.host_cache); // GLM: a slot a state
        const host = if (comptime @hasDecl(F, "kvHostRoom")) F.kvHostRoom(loaded.ctx) catch |err| {
            problem.* = if (comptime @hasDecl(F, "explain")) F.explain(null, err) orelse @errorName(err) else @errorName(err);
            return null;
        } else 0;
        const paged = if (host > 0)
            try @import("cuda_kv_host.zig").plan(a, l, wrapped.room, request, host, problem) orelse return null
        else
            try kv_pages.plan(F, a, l, wrapped.room, request, @intCast(b.window), problem, b.host_cache, kv_pages.enginePaged(loaded), keptPpm(F, b.share), slots) orelse return null;
        const planned = kv_pages.budgetOf(F, l, wrapped.room, request, @intCast(b.window), b.host_cache, kv_pages.enginePaged(loaded), keptPpm(F, b.share), slots);
        return .{ .streams = paged.lanes, .paged = paged, .layout = l, .slots = slots, .planned = if (slots != null) planned else null, .extra_device = if (host > 0) try @import("cuda_kv_host.zig").deviceBytes(l) else 0 };
    }
    // --parallel caps the streams; each request reserves its own bytes (a family that allocates per request)
    if (ledger.wanted(F, loaded, b.stream_bytes)) {
        var short: ?ledger.Short = null;
        const p = ledger.plan(F, loaded, request, .{ .room = b.room, .context = b.window, .host_budget = b.host_budget, .host_cache = b.host_cache }, &short) orelse {
            problem.* = try std.fmt.allocPrint(a, no_stream, .{ b.window, toGib(short.?.one_full +| short.?.scratch), toGib(b.room), toGib(b.model), toGib(b.reserve), b.low });
            return null;
        };
        return .{ .streams = request.lanes, .paged = null, .layout = null, .ledger = p };
    }
    const streams = budget.admit(grow, b.stream_bytes, free, request.lanes, request.lanes_fixed) catch |e| {
        problem.* = switch (e) {
            error.NoStream => try std.fmt.allocPrint(a, no_stream, .{
                b.window,
                toGib(b.stream_bytes),
                toGib(b.room),
                toGib(b.model),
                toGib(b.reserve),
                b.low,
            }),
            error.TooMany => try std.fmt.allocPrint(a, too_many, .{
                o.lanes,
                toGib(b.stream_bytes * (o.lanes -| free)),
                b.window,
                toGib(b.room),
                b.low,
                free + grow / b.stream_bytes,
            }),
        };
        return null;
    };
    return .{ .streams = streams, .paged = null, .layout = null };
}

test "CUDA cache default: Muse automatic admission and host lanes fit its 32 slots" {
    const F = @import("muse_spark").native;
    const loaded = .{ .free_streams = @as(u32, 32), .stream_bytes = @as(u64, 0) };
    const b: Budget = .{ .room = 0, .model = 0, .reserve = 0, .low = "", .window = 4096, .stream_bytes = 0, .host_cache = false, .host_budget = 0, .share = false };
    var problem: []const u8 = "";
    const automatic = (try count(F, std.testing.allocator, loaded, .{ .dir = "", .model_type = F.model_type, .lanes = 64 }, b, &problem)).?;
    try std.testing.expectEqual(@as(u32, 32), automatic.streams);
    const small = .{ .free_streams = @as(u32, 3), .stream_bytes = @as(u64, 0) };
    const fitted = (try count(F, std.testing.allocator, small, .{ .dir = "", .model_type = F.model_type, .lanes = 64 }, b, &problem)).?;
    try std.testing.expectEqual(@as(u32, 3), fitted.streams);
    var cfg = try lanes.Config.init(std.testing.allocator, .{ .exact_width = 8 }, 8, 7);
    defer cfg.deinit(std.testing.allocator);
    var target: lanes.fake.Fake = .{ .gpa = std.testing.allocator };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(std.testing.allocator, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var host = api.LaneHost.init(std.testing.allocator, std.testing.io, &core, .{ .lanes = automatic.streams });
    try std.testing.expectEqual(@as(u32, 32), host.engine().info().lanes);
    const explicit = (try count(F, std.testing.allocator, loaded, .{ .dir = "", .model_type = F.model_type, .lanes = 32, .lanes_fixed = true }, b, &problem)).?;
    try std.testing.expectEqual(@as(u32, 32), explicit.streams);
    try std.testing.expectError(error.Slots, count(F, std.testing.allocator, loaded, .{ .dir = "", .model_type = F.model_type, .lanes = 33, .lanes_fixed = true }, b, &problem));
}

test "TF_KV_SHARE makes the whole cache pool pages and opens on a cache, unless the family keeps copies in slots (GLM)" {
    const Paged = struct {};
    const Copies = struct {
        pub const share_kept_ppm: u32 = 0;
    };
    try std.testing.expectEqual(@as(u32, 1_000_000), keptPpm(Paged, true));
    try std.testing.expectEqual(@as(u32, 0), keptPpm(Copies, true));
    try std.testing.expectEqual(@as(u32, 0), keptPpm(Paged, false));
    try std.testing.expect(opensStore(Paged, true, 1, 0) and !opensStore(Paged, true, 0, 0) and !opensStore(Paged, false, 1, 0));
    try std.testing.expect(opensStore(Copies, true, 0, 1) and !opensStore(Copies, true, 1 << 30, 0) and !opensStore(Copies, false, 0, 1));
    // the store load opens, if any: none where no cache is planned, so the startup line names no prompt cache
    try std.testing.expectEqual(@as(?usize, null), try shareStore(Paged, true, 0, 4, 4));
    try std.testing.expectEqual(@as(?usize, 4), try shareStore(Paged, true, 1, 4, 4));
    try std.testing.expectEqual(@as(?usize, null), try shareStore(Paged, false, 1, 4, 4));
    try std.testing.expectEqual(@as(?usize, 3), try shareStore(Copies, true, 0, 3, 3));
}

test "TF_KV_SHARE's states take slots only with share on, a layout slot and the cache on the device" {
    try std.testing.expect(try shareSlots(true, 1, false) != null);
    try std.testing.expect(try shareSlots(false, 1, false) == null);
    try std.testing.expect(try shareSlots(true, 0, false) == null);
    try std.testing.expect(try shareSlots(true, 1, true) == null);
}

test "TF_KV_SHARE unset or empty plans as before: no slot, and GLM's copies take what the windows leave" {
    if (comptime @import("builtin").os.tag == .windows) return error.SkipZigTest;
    const env = @import("sys").env;
    const name = "TF_KV_SHARE";
    const before = if (std.c.getenv(name)) |v| try std.testing.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer {
        if (before) |v| {
            _ = env.setenv(name, v, 1);
            std.testing.allocator.free(v);
        } else _ = env.unsetenv(name);
    }
    const Glm = struct {
        pub const share_kept_ppm: u32 = 0;
        pub const window_rows = 8;
    };
    const mib: u64 = 1 << 20;
    // GLM at TP=3 without the share (327 MiB fixed, no slot), --parallel 8, a 1M window, Jammed XSFP4's 42.0 GiB
    const l: kv_pool.Layout = .{ .fixed_bytes = 327 * mib, .token_bytes = 13_056, .page_tokens = 512, .snap_bytes = 0 };
    const o: api.Open = .{ .dir = "", .model_type = "g", .lanes = 8, .lanes_fixed = true };
    for ([_]?[:0]const u8{ null, "", " " }) |v| {
        _ = if (v) |s| env.setenv(name, s, 1) else env.unsetenv(name);
        const share = try @import("core").kv_prompts.sharing() > 0;
        const slots = try shareSlots(share, l.snap_bytes, false);
        try std.testing.expectEqual(@as(?usize, null), slots);
        const b = kv_pages.budgetOf(Glm, l, (41 << 30) + 992 * mib, o, 1_048_576, false, true, keptPpm(Glm, share), slots);
        try std.testing.expect(!b.slots_only);
        try std.testing.expectEqual(kv_pool.Plan{ .lanes = 8, .snaps = 0, .copied = 1572732928, .pages = 6147 }, try kv_pool.plan(l, b));
    }
}

test "CUDA cache default uses the declared request ledger windows and scratch" {
    const GiB: u64 = 1 << 30;
    var counted: Count = .{ .streams = 8, .paged = null, .layout = null };
    const whole = cacheRoom(88 * GiB, 5 * GiB, 1, counted);
    try std.testing.expectEqual(@as(u64, 35 * GiB), whole.streams);
    counted.ledger = .{
        .total = 88 * GiB,
        .kept = .{ .snaps = 0, .copied = 0, .snap_bytes = 0 },
        .one_full = 6 * GiB,
        .standing = .{ .streams = 1, .each = 6 * GiB },
        .cost = .{ .context = 1, .each = .{ .layout = .{ .fixed_bytes = 0, .token_bytes = 1, .page_tokens = 1, .snap_bytes = 0 }, .scratch = 2 * GiB } },
    };
    const actual = cacheRoom(88 * GiB, 5 * GiB, 1, counted);
    try std.testing.expectEqual(@as(u64, 86 * GiB), actual.room);
    try std.testing.expectEqual(@as(u64, 42 * GiB), actual.streams);
    try std.testing.expectEqual(@as(u64, 22 * GiB), budget.hostCacheBudget(null, 96 * GiB, actual.room, actual.streams, true));
}

test "CUDA lifecycle: every admission mode receives the adapter's true slot cap" {
    inline for (.{ @import("dory").native, @import("hy4_flash_fp8").native, @import("inkling2").native }, .{ 8, 32, 16 }) |F, limit| {
        const request = try admissionRequest(F, .{ .dir = "", .model_type = F.model_type, .lanes = 64 });
        try std.testing.expectEqual(@as(u32, limit), request.lanes);
        const explicit = try admissionRequest(F, .{ .dir = "", .model_type = F.model_type, .lanes = limit, .lanes_fixed = true });
        try std.testing.expectEqual(@as(u32, limit), explicit.lanes);
    }
}
