//! The non-loading plan's shape (#4816): the domains the weights are charged against, and the checkpoint's own tower.
const std = @import("std");
const api = @import("engine_api");
const cuda = @import("cuda");
const budget = @import("cuda_memory.zig");
const Allocator = std.mem.Allocator;

/// A family's resolved placement and window, before any driver work.
pub const Resolved = struct { open: api.Open, window: i64 };

/// A family's weight plan and the device pool it would allocate into, with the host's own counters.
pub const Weighed = struct {
    weights: u64,
    load_stage: u64 = 0,
    device_need: ?u64 = null,
    host_plan: budget.HostEmbeddingPlan = .{},
    host_need: u64 = 0,
    pool: budget.Pool,
    held: u64,
    host: ?budget.MemInfo = null,
};

/// The typed plan: placement, window, load-time device and host commitments, and the per-domain pools.
pub fn shape(r: Resolved, w: Weighed) api.Plan {
    const usage = cuda.usage(false);
    return .{
        .open = r.open,
        .context = @intCast(@max(r.window, 0)),
        .weights = w.weights,
        .device_need = w.device_need orelse w.weights,
        .host_need = w.host_need,
        .device = .{ .capacity = w.pool.total, .available = w.pool.free, .owned = w.held, .limit = w.pool.limit, .reserve = w.pool.reserve },
        // the host's own counters (meminfo, or GlobalMemoryStatusEx) and the pinned bytes this process holds
        .host = .{
            .capacity = if (w.host) |h| h.total else null,
            .available = if (w.host) |h| h.available else null,
            .owned = usage.host,
            .reserve = if (w.host) |h| budget.hostReserveBytes(h.total) else 0,
        },
        .release = .cuda_process_ledger,
        .persistent = .{}, // the process ledger counts live buffers; a clean close returns them all
        // the switch preflights the same load-time bytes and fixed host commitments as the cold path
        .unavailable = "",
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
    try std.testing.expectEqual(@as(u64, 2 << 30), p.host.reserve);
    const blind = shape(r, .{ .weights = 1 << 30, .held = 0, .pool = w.pool });
    try std.testing.expectEqual(@as(?u64, null), blind.host.capacity);
    try std.testing.expectEqual(@as(?u64, null), blind.host.available);
    try std.testing.expectEqual(@as(u64, 0), blind.host.reserve);
}

test "plan shape: a device plan past its room is visible before any teardown" {
    const r: Resolved = .{ .open = .{ .dir = "x", .model_type = "stub" }, .window = 4096 };
    const small: Weighed = .{ .weights = 5 << 30, .held = 0, .pool = .{ .free = 6 << 30, .total = 12 << 30, .reserve = 2 << 30, .limit = null, .unified = false } };
    const p = shape(r, small);
    try std.testing.expectEqual(@as(?u64, 4 << 30), p.device.room());
    try std.testing.expect(p.device_need > p.device.room().?); // 5 GiB of weights against 4 GiB of room is refused
}

test "plan shape: CUDA load staging is included in the device startup commitment" {
    const r: Resolved = .{ .open = .{ .dir = "x", .model_type = "stub" }, .window = 4096 };
    const w: Weighed = .{ .weights = 3 << 30, .load_stage = 2 << 30, .device_need = 5 << 30, .held = 0, .pool = .{ .free = 20 << 30, .total = 24 << 30, .reserve = 2 << 30, .limit = null, .unified = false } };
    try std.testing.expectEqual(@as(u64, 5 << 30), shape(r, w).device_need);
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
