//! The non-loading plan's shape (#4816): the domains the weights are charged against, and the checkpoint's own tower.
const std = @import("std");
const api = @import("engine_api");
const cuda = @import("cuda");
const budget = @import("cuda_memory.zig");
const Allocator = std.mem.Allocator;

/// A family's resolved placement and window, before any driver work.
pub const Resolved = struct { open: api.Open, window: i64 };

/// A family's placement plan and the memory pools it allocates into, with the host's own counters.
pub const Weighed = struct {
    weights: u64,
    pool: budget.Pool,
    held: u64,
    placement: ?family_memory.Placement = null,
    held_device: u64 = 0,
    held_host: u64 = 0,
    host: ?budget.MemInfo = null,
    host_room: ?u64 = null,
    unavailable: []const u8 = "",
};
const family_memory = @import("cuda_family_memory.zig");

/// The typed plan: placement, window, weights and the per-domain pool; loading still establishes the KV and staging.
pub fn shape(r: Resolved, w: Weighed) api.Plan {
    const usage = cuda.usage(false);
    const p = w.placement orelse .{ .device_weights = w.weights, .checkpoint_cache_bytes = w.weights };
    const device_peak = p.devicePeak();
    const device_need = if (device_peak) |peak|
        std.math.add(u64, peak, if (w.pool.unified) p.pinned_host else 0) catch std.math.maxInt(u64)
    else
        std.math.maxInt(u64);
    const placement_overflow = device_peak == null or device_need == std.math.maxInt(u64);
    const host_room_missing = p.pinned_host > 0 and !w.pool.unified and w.host_room == null;
    const unavailable = if (w.unavailable.len > 0)
        w.unavailable
    else if (placement_overflow)
        "the model's CUDA placement estimate overflows a 64-bit byte count"
    else if (host_room_missing)
        "cannot read physical host-memory availability or apply TENSORFOLD_MEMORY_RESERVE_GIB; refusing mapped embedding admission before loading"
    else
        "";
    return .{
        .open = r.open,
        .context = @intCast(@max(r.window, 0)),
        .weights = w.weights,
        .device_need = device_need, // weights, staging, and mapped bytes on unified memory
        .host_need = p.pinned_host,
        .device = .{ .capacity = w.pool.total, .available = w.pool.free, .owned = w.held, .limit = w.pool.limit, .reserve = w.pool.reserve },
        // the host's own counters (meminfo, or GlobalMemoryStatusEx) and the pinned bytes this process holds
        .host = .{
            .capacity = if (w.host) |h| h.total else null,
            .available = if (host_room_missing) null else if (w.host) |h| h.available else null,
            .owned = if (w.placement != null) w.held_host else usage.host,
            .reserve = if (w.host_room) |room| (if (w.host) |h| h.available -| room else 0) else 0,
        },
        .release = .cuda_process_ledger,
        .persistent = .{}, // the process ledger counts live buffers; a clean close returns them all
        // nothing is left unestablished: the cold path admits these weights against this pool, and load prices the rest
        .unavailable = unavailable,
    };
}

/// `--vision` against the checkpoint's own tower: a checkpoint that declares none resolves to text-only.
pub fn vision(a: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.VisionOpen {
    const bytes = (@import("checkpoint_config").read(a, io, o.dir, problem) catch return null) orelse return null;
    return if (api.visionDeclared(a, bytes)) o.vision else null;
}

/// The tower a plan's open carries: `--vision` on a checkpoint that declares none is text-only, never an abort.
pub fn resolvedVision(a: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.VisionOpen {
    if (o.vision == null) return null;
    return vision(a, io, o, problem);
}

test "plan shape: the device domain carries the pool's capacity, free bytes, limit and reserve" {
    const r: Resolved = .{ .open = .{ .dir = "x", .model_type = "stub" }, .window = 4096 };
    const w: Weighed = .{ .weights = 3 << 30, .held = 1 << 30, .pool = .{ .free = 20 << 30, .total = 24 << 30, .reserve = 2 << 30, .limit = 22 << 30, .unified = false } };
    const p = shape(r, w);
    try std.testing.expectEqual(@as(u64, 4096), p.context);
    try std.testing.expectEqual(@as(u64, 3 << 30), p.device_need);
    try std.testing.expectEqual(@as(?u64, 24 << 30), p.device.capacity);
    try std.testing.expectEqual(@as(?u64, 20 << 30), p.device.available);
    try std.testing.expectEqual(@as(?u64, 22 << 30), p.device.limit);
    try std.testing.expectEqual(@as(u64, 2 << 30), p.device.reserve);
    try std.testing.expectEqual(api.Release.cuda_process_ledger, p.release);
    try std.testing.expectEqual(api.Owned{}, p.persistent);
    // the cold path prices the weights against this pool, exactly as `cuda.open` admits them
    try std.testing.expectEqual(@as(?u64, 18 << 30), p.device.room());
    // and nothing is left unestablished: the switch admits on the same terms, crediting what A's close returns
    try std.testing.expectEqual(@as(usize, 0), p.unavailable.len);
    try std.testing.expectEqual(@as(u64, 1 << 30), p.device.owned);
    try std.testing.expect(p.device.roomAfter(p.device.owned).? > p.device.room().?);
}

test "plan shape: the host domain carries the host's own counters, and none when they cannot be read" {
    const r: Resolved = .{ .open = .{ .dir = "x", .model_type = "stub" }, .window = 4096 };
    const w: Weighed = .{ .weights = 1 << 30, .held = 0, .pool = .{ .free = 8 << 30, .total = 12 << 30, .reserve = 0, .limit = null, .unified = false }, .host = .{ .total = 64 << 30, .available = 20 << 30 } };
    const p = shape(r, w);
    try std.testing.expectEqual(@as(?u64, 64 << 30), p.host.capacity);
    try std.testing.expectEqual(@as(?u64, 20 << 30), p.host.available);
    const blind = shape(r, .{ .weights = 1 << 30, .held = 0, .pool = w.pool });
    try std.testing.expectEqual(@as(?u64, null), blind.host.capacity);
    try std.testing.expectEqual(@as(?u64, null), blind.host.available);
}

test "plan shape: placement carries staging and mapped bytes through both memory domains" {
    const r: Resolved = .{ .open = .{ .dir = "x", .model_type = "lfm2_moe" }, .window = 4096 };
    const placement: family_memory.Placement = .{ .device_weights = 700, .device_staging = 100, .pinned_host = 150, .checkpoint_cache_bytes = 900 };
    const host: budget.MemInfo = .{ .total = 2_000, .available = 700 };
    const discrete = shape(r, .{
        .weights = 900,
        .pool = .{ .free = 1_000, .total = 2_000, .reserve = 100, .limit = null, .unified = false },
        .held = 20,
        .placement = placement,
        .held_device = 20,
        .held_host = 10,
        .host = host,
        .host_room = 500,
    });
    try std.testing.expectEqual(@as(u64, 800), discrete.device_need);
    try std.testing.expectEqual(@as(u64, 150), discrete.host_need);
    try std.testing.expectEqual(@as(u64, 500), discrete.host.room().?);
    try std.testing.expectEqual(@as(u64, 10), discrete.host.owned);
    try std.testing.expectEqual(@as(usize, 0), discrete.unavailable.len);

    const unified = shape(r, .{
        .weights = 900,
        .pool = .{ .free = 1_000, .total = 2_000, .reserve = 100, .limit = null, .unified = true },
        .held = 30,
        .placement = placement,
        .held_device = 20,
        .held_host = 10,
        .host = host,
    });
    try std.testing.expectEqual(@as(u64, 950), unified.device_need);
    try std.testing.expectEqual(@as(u64, 150), unified.host_need);
}

test "plan shape: mapped host placement without a physical host reading is unavailable" {
    const r: Resolved = .{ .open = .{ .dir = "x", .model_type = "lfm2_moe" }, .window = 4096 };
    const p = shape(r, .{
        .weights = 900,
        .pool = .{ .free = 1_000, .total = 2_000, .reserve = 100, .limit = null, .unified = false },
        .held = 0,
        .placement = .{ .device_weights = 700, .pinned_host = 150, .checkpoint_cache_bytes = 900 },
    });
    try std.testing.expect(p.unavailable.len > 0);
    try std.testing.expectEqual(@as(?u64, null), p.host.available);
}

test "plan shape: a device plan past its room is visible before any teardown" {
    const r: Resolved = .{ .open = .{ .dir = "x", .model_type = "stub" }, .window = 4096 };
    const small: Weighed = .{ .weights = 5 << 30, .held = 0, .pool = .{ .free = 6 << 30, .total = 12 << 30, .reserve = 2 << 30, .limit = null, .unified = false } };
    const p = shape(r, small);
    try std.testing.expectEqual(@as(?u64, 4 << 30), p.device.room());
    try std.testing.expect(p.device_need > p.device.room().?); // 5 GiB of weights against 4 GiB of room is refused
}

test "plan vision: --vision counts only where the checkpoint declares a tower" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{ "tower", "none", "null" }) |name| try tmp.dir.createDirPath(io, name);
    try tmp.dir.writeFile(io, .{ .sub_path = "tower/config.json", .data = "{\"model_type\":\"stub\",\"vision_config\":{\"depth\":2}}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "none/config.json", .data = "{\"model_type\":\"stub\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "null/config.json", .data = "{\"model_type\":\"stub\",\"vision_config\":null}" });
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    const of = struct {
        fn f(ar: Allocator, r: []const u8, n: []const u8) ![]const u8 {
            return std.fs.path.join(ar, &.{ r, n });
        }
    }.f;
    var problem: []const u8 = "";
    var o: api.Open = .{ .dir = "", .model_type = "stub", .vision = .{} };
    o.dir = try of(a, root, "tower");
    try std.testing.expect((try vision(a, io, o, &problem)) != null); // a checkpoint with a tower resolves one
    o.dir = try of(a, root, "none");
    try std.testing.expectEqual(@as(?api.VisionOpen, null), try vision(a, io, o, &problem)); // text only
    o.dir = try of(a, root, "null");
    try std.testing.expectEqual(@as(?api.VisionOpen, null), try vision(a, io, o, &problem)); // an explicit null
    // and a text-only open never claims one
    var plain = o;
    plain.vision = null;
    try std.testing.expectEqual(@as(?api.VisionOpen, null), try vision(a, io, plain, &problem));
}

test "plan vision: --vision on a towerless checkpoint is text-only, never a plan abort" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try tmp.dir.createDirPath(io, "tower");
    try tmp.dir.createDirPath(io, "none");
    try tmp.dir.writeFile(io, .{ .sub_path = "tower/config.json", .data = "{\"model_type\":\"stub\",\"vision_config\":{\"depth\":2}}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "none/config.json", .data = "{\"model_type\":\"stub\"}" });
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    const of = struct {
        fn f(ar: Allocator, r: []const u8, n: []const u8) ![]const u8 {
            return std.fs.path.join(ar, &.{ r, n });
        }
    }.f;
    var problem: []const u8 = "";
    // the plan's open under --vision: a towerless checkpoint resolves to none (the switch's 400, not a 503 abort)
    const tower: api.Open = .{ .dir = try of(a, root, "tower"), .model_type = "stub", .vision = .{} };
    const none: api.Open = .{ .dir = try of(a, root, "none"), .model_type = "stub", .vision = .{} };
    try std.testing.expect((try resolvedVision(a, io, tower, &problem)) != null);
    try std.testing.expectEqual(@as(?api.VisionOpen, null), try resolvedVision(a, io, none, &problem));
    try std.testing.expectEqual(@as(usize, 0), problem.len);
    // no --vision at all: no tower, whatever the checkpoint declares
    const plain: api.Open = .{ .dir = tower.dir, .model_type = "stub" };
    try std.testing.expectEqual(@as(?api.VisionOpen, null), try resolvedVision(a, io, plain, &problem));
}
