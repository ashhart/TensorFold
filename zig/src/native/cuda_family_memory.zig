//! Family-aware checkpoint and stream admission; rank coordination runs before the host admits any stream.
const std = @import("std");
const cuda = @import("cuda");
const api = @import("engine_api");
const budget = @import("cuda_memory.zig");
const getenv = @import("cuda_device.zig").getenv;
const Allocator = std.mem.Allocator;

/// The pool now, read on the thread whose context is current; `problem` names a bad variable.
pub fn pool(a: Allocator, io: std.Io, ctx: *const cuda.Context, problem: *[]const u8) !?budget.Pool {
    return poolCached(a, io, ctx, 0, problem);
}
/// The same pool, adding the checkpoint's cached bytes back to CUDA's free on unified Linux.
pub fn poolCached(a: Allocator, io: std.Io, ctx: *const cuda.Context, cached: u64, problem: *[]const u8) !?budget.Pool {
    return poolForCached(@import("sys").windows, Sources, a, io, ctx, cached, problem);
}
/// A cold open's pool before its load: unified Linux waits for an earlier process's release to settle (#7189).
pub fn poolSettled(a: Allocator, io: std.Io, ctx: *const cuda.Context, problem: *[]const u8) !?budget.Pool {
    return poolSettledFor(@import("sys").windows, Sources, a, io, ctx, problem);
}
const Sources = struct {
    pub const procText = budget.procText;
    pub const env = getenv;
    /// Between a pool's readings while its host's free figure still climbs.
    pub fn settle(io: std.Io) void {
        std.Io.sleep(io, .fromMilliseconds(settle_interval_ms), .awake) catch {};
    }
};
/// The served pool decision with only the OS and host probes supplied by a fixture.
pub fn poolFor(comptime windows: bool, comptime Host: type, a: Allocator, io: std.Io, ctx: *const cuda.Context, problem: *[]const u8) !?budget.Pool {
    return poolForCached(windows, Host, a, io, ctx, 0, problem);
}
pub fn poolForCached(comptime windows: bool, comptime Host: type, a: Allocator, io: std.Io, ctx: *const cuda.Context, cached: u64, problem: *[]const u8) !?budget.Pool {
    return poolWith(windows, Host, false, a, io, ctx, cached, problem);
}
/// `poolSettled` over a fixture, whose `settle` stands in for the wait between readings.
pub fn poolSettledFor(comptime windows: bool, comptime Host: type, a: Allocator, io: std.Io, ctx: *const cuda.Context, problem: *[]const u8) !?budget.Pool {
    return poolWith(windows, Host, true, a, io, ctx, 0, problem);
}
/// One reading, or with `wait` the settled one; only a unified Linux host that counts procfs probes or sleeps.
fn poolWith(comptime windows: bool, comptime Host: type, comptime wait: bool, a: Allocator, io: std.Io, ctx: *const cuda.Context, cached: u64, problem: *[]const u8) !?budget.Pool {
    const unified = (try ctx.attribute(.integrated)) != 0;
    var card = try ctx.memInfo();
    const counts_text = Host.env("TENSORFOLD_UNIFIED_HOST_COUNTS");
    const wsl_pool = budget.wslPool(counts_text, Host.env("WSL_DISTRO_NAME")) catch {
        problem.* = try @import("sys").environment.describe(a, "TENSORFOLD_UNIFIED_HOST_COUNTS", counts_text.?);
        return null;
    };
    const host_counts = budget.hostCounts(unified, windows, wsl_pool);
    var measured: budget.MemInfo = .{ .total = card.total, .available = card.free };
    var counted = measured;
    if (host_counts) {
        var host = hostCounted(Host, a, io, .{ .total = card.total, .available = card.free }) catch {
            problem.* = "cannot read or parse /proc/meminfo's MemTotal and MemAvailable; refusing CUDA unified-memory admission";
            return null;
        };
        if (wait) {
            std.log.info("the CUDA host reads {d:.2} GiB free", .{toGib(host.counted.available)});
            // a rising reading is the previous server still releasing its memory (#7189): wait for it to settle
            var waited: u64 = 0;
            while (waited < settle_ms) : (waited += settle_interval_ms) {
                Host.settle(io);
                card = try ctx.memInfo();
                const next = hostCounted(Host, a, io, .{ .total = card.total, .available = card.free }) catch {
                    problem.* = "cannot read or parse /proc/meminfo's MemTotal and MemAvailable; refusing CUDA unified-memory admission";
                    return null;
                };
                std.log.info("the CUDA host reads {d:.2} GiB free", .{toGib(next.counted.available)});
                if (next.counted.available <= host.counted.available +| settle_within) {
                    host = next;
                    break;
                }
                host = next;
            }
        }
        measured = host.measured;
        counted = host.counted;
    }
    const free = budget.boundFree(host_counts, counted.available, card.free, cached);
    const total = counted.total;
    const reserve = budget.reserveBytes(Host.env("TENSORFOLD_MEMORY_RESERVE_GIB"), total, unified) catch {
        problem.* = try std.fmt.allocPrint(a, "TENSORFOLD_MEMORY_RESERVE_GIB={s}: a number of GiB from {d} to the memory's size", .{ Host.env("TENSORFOLD_MEMORY_RESERVE_GIB").?, budget.floor(unified).least });
        return null;
    };
    const limit = budget.limitBytes(Host.env("TENSORFOLD_CUDA_MEMORY_LIMIT_GB")) catch {
        problem.* = try std.fmt.allocPrint(a, "TENSORFOLD_CUDA_MEMORY_LIMIT_GB={s}: a positive number of GiB whose byte count fits in a 64-bit size", .{Host.env("TENSORFOLD_CUDA_MEMORY_LIMIT_GB").?});
        return null;
    };
    return .{ .free = free, .total = total, .reserve = reserve, .limit = limit, .unified = unified, .parked = free -| measured.available };
}

// a restart's previous server returns memory over tens of seconds (#7189)
const settle_interval_ms: u64 = 2_000;
const settle_within: u64 = 512 << 20;
const settle_ms: u64 = 30_000;

/// The host's own counts, MemAvailable then its parked pages (a page moving in between is missed, not counted twice).
fn hostCounted(comptime Host: type, a: Allocator, io: std.Io, card: budget.MemInfo) error{HostMemoryUnavailable}!struct { measured: budget.MemInfo, counted: budget.MemInfo } {
    const text = Host.procText(a, io, "/proc/meminfo") orelse return error.HostMemoryUnavailable;
    defer a.free(text);
    const zones = Host.procText(a, io, "/proc/zoneinfo");
    defer if (zones) |bytes| a.free(bytes);
    const measured = try budget.counts(true, card, text);
    return .{ .measured = measured, .counted = budget.counting(measured, zones) };
}

/// A family's host placement and startup/serving commitments; absent hooks mean no host placement.
pub fn hostEmbeddingPlan(comptime F: type, a: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?budget.HostEmbeddingPlan {
    if (@hasDecl(F, "hostEmbeddingPlan")) {
        const p = F.hostEmbeddingPlan(a, io, o) catch |err| {
            problem.* = (if (@hasDecl(F, "explains_open")) F.explain(null, err) else null) orelse try std.fmt.allocPrint(a, "cannot plan mapped host embedding ({s})", .{@errorName(err)});
            return null;
        };
        const P = @TypeOf(p);
        return .{
            .persistent = p.persistent,
            .staging = p.staging,
            .host_startup_peak = if (@hasField(P, "host_startup_peak")) p.host_startup_peak else null,
            .host_serving = if (@hasField(P, "host_serving")) p.host_serving else 0,
            .host_future_commitment = if (@hasField(P, "host_future_commitment")) p.host_future_commitment else 0,
        };
    }
    const persistent = if (@hasDecl(F, "hostEmbeddingWeightBytes")) F.hostEmbeddingWeightBytes(a, io, o) catch |err| {
        problem.* = (if (@hasDecl(F, "explains_open")) F.explain(null, err) else null) orelse try std.fmt.allocPrint(a, "cannot size mapped host embedding ({s})", .{@errorName(err)});
        return null;
    } else 0;
    const staging = if (@hasDecl(F, "hostEmbeddingPinnedStageBytes")) F.hostEmbeddingPinnedStageBytes(a, io, o) catch |err| {
        problem.* = (if (@hasDecl(F, "explains_open")) F.explain(null, err) else null) orelse try std.fmt.allocPrint(a, "cannot size mapped host staging ({s})", .{@errorName(err)});
        return null;
    } else 0;
    return .{ .persistent = persistent, .staging = staging };
}

/// Shared arithmetic for mapped host allocations; this is a preflight, not a reservation of host RAM.
pub const admitHostEmbedding = budget.admitHostEmbedding;
pub const admitHostLoad = budget.admitHostLoad;

/// `F`'s weight bytes on this rank: tensors or files, a split's share, a tower beside; null if tensors are unreadable.
pub fn weights(comptime F: type, a: Allocator, io: std.Io, o: api.Open, problem: *[]const u8, host: budget.HostEmbeddingPlan) !?u64 {
    // Only the counts escape. Release index and shard metadata before loading, keeping diagnostics in the caller.
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const scratch = arena.allocator();
    // a family that counts some formats by tensor (`textWeightBytes`, null for the rest) before the files
    const counted: ?u64 = if (@hasDecl(F, "textWeightBytes")) F.textWeightBytes(scratch, io, o.dir) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "cannot read checkpoint tensor sizes ({s})", .{@errorName(err)});
        return null;
    } else null;
    const whole = if (counted) |t| t else if (@hasDecl(F, "tensorWeightBytes")) F.tensorWeightBytes(scratch, io, o.dir, o.vision != null) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "cannot read checkpoint tensor sizes ({s})", .{@errorName(err)});
        return null;
    } else budget.weightBytes(scratch, io, o.dir) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "cannot estimate checkpoint weight files ({s}); refusing CUDA admission", .{@errorName(err)});
        return null;
    };
    const takes_drafter = if (@hasDecl(F, "takes_drafter")) F.takes_drafter else false;
    const share_drafts = o.drafts and (!takes_drafter or o.drafter == null);
    const text = if (@hasDecl(F, "placementWeightBytes")) try F.placementWeightBytes(scratch, io, o.dir, o.tp, o.rank, o.drafts and (!@hasDecl(F, "drafterWeightBytes") or o.drafter == null)) else if (@hasDecl(F, "weightShare")) share(F, scratch, io, o.dir, whole, share_drafts, o.rank, o.tp) catch |err| {
        problem.* = (if (@hasDecl(F, "explains_open")) F.explain(null, err) else null) orelse try std.fmt.allocPrint(a, "cannot size this rank's weights ({s})", .{@errorName(err)});
        return null;
    } else whole;
    const adapter: u64 = if (@hasDecl(F, "adapterWeightBytes")) F.adapterWeightBytes(scratch, io, o) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "cannot size the loop adapter ({s}): give its .safetensors file with its .json beside it, and the base checkpoint's config.json", .{@errorName(err)});
        return null;
    } else 0;
    const drafter: u64 = if (@hasDecl(F, "drafterWeightBytes")) F.drafterWeightBytes(scratch, io, o) catch |err| {
        problem.* = (if (@hasDecl(F, "explains_open")) F.explain(null, err) else null) orelse try std.fmt.allocPrint(a, "cannot size the drafter ({s})", .{@errorName(err)});
        return null;
    } else 0;
    const tower = @import("cuda_vision_offer.zig").weightBytes(F, scratch, io, o) catch |err| {
        problem.* = (if (@hasDecl(F, "explains_open")) F.explain(null, err) else null) orelse try std.fmt.allocPrint(a, "cannot size the vision tower ({s})", .{@errorName(err)});
        return null;
    };
    const with_adapter = std.math.add(u64, text, adapter) catch return error.WeightSizeOverflow;
    const with_drafter = std.math.add(u64, with_adapter, drafter) catch {
        problem.* = "checkpoint device weight estimate overflows 64-bit byte accounting";
        return null;
    };
    const total = std.math.add(u64, with_drafter, tower) catch {
        problem.* = "checkpoint device weight estimate overflows 64-bit byte accounting";
        return null;
    };
    if (host.persistent > total) {
        problem.* = "mapped host embedding estimate exceeds total checkpoint weight estimate; refusing CUDA admission";
        return null;
    }
    return total - host.persistent;
}

/// The family-specific load-stage estimate participates in admission before any weights are loaded.
pub fn loadStageBytes(comptime F: type, a: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?u64 {
    if (!@hasDecl(F, "hostEmbeddingStageBytes")) return 0;
    return F.hostEmbeddingStageBytes(a, io, o) catch |err| {
        problem.* = (if (@hasDecl(F, "explains_open")) F.explain(null, err) else null) orelse try std.fmt.allocPrint(a, "cannot size the family load staging ({s})", .{@errorName(err)});
        return null;
    };
}

/// Refuse a checkpoint before loading if resident weights and their largest staging buffer exceed the pool.
pub fn admitLoad(a: Allocator, weight_bytes: u64, stage: u64, pool_: budget.Pool, held: u64, problem: *[]const u8) !bool {
    const total = std.math.add(u64, weight_bytes, stage) catch {
        problem.* = "checkpoint weights plus CUDA packing staging overflow byte accounting; refusing CUDA admission";
        return false;
    };
    const room_ = pool_.room(held);
    if (total <= room_) return true;
    problem.* = if (stage > 0)
        try std.fmt.allocPrint(a, "the checkpoint's {d:.1} GiB of resident weights plus {d:.2} GiB of packing staging need {d:.2} GiB during load, but the CUDA budget grants {d:.1} GiB ({d:.1} GiB free less a {d:.1} GiB reserve{s}); free device memory or adjust TENSORFOLD_MEMORY_RESERVE_GIB / TENSORFOLD_CUDA_MEMORY_LIMIT_GB", .{ toGib(weight_bytes), toGib(stage), toGib(total), toGib(room_), toGib(pool_.free), toGib(pool_.reserve), if (pool_.limit != null) ", under TENSORFOLD_CUDA_MEMORY_LIMIT_GB" else "" })
    else
        try std.fmt.allocPrint(a, "the checkpoint's {d:.1} GiB of weights do not fit the {d:.1} GiB the CUDA memory budget grants ({d:.1} GiB free less a {d:.1} GiB reserve{s}); free device memory or adjust TENSORFOLD_MEMORY_RESERVE_GIB / TENSORFOLD_CUDA_MEMORY_LIMIT_GB", .{ toGib(weight_bytes), toGib(room_), toGib(pool_.free), toGib(pool_.reserve), if (pool_.limit != null) ", under TENSORFOLD_CUDA_MEMORY_LIMIT_GB" else "" });
    return false;
}

test "CUDA load admission accepts exact fits and refuses every byte below them" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const p: budget.Pool = .{ .free = 120, .total = 120, .reserve = 0, .limit = null, .unified = false };
    const Case = struct { weights: u64, stage: u64, room: u64, accept: bool };
    for ([_]Case{
        .{ .weights = 100, .stage = 0, .room = 100, .accept = true },
        .{ .weights = 100, .stage = 0, .room = 99, .accept = false },
        .{ .weights = 100, .stage = 20, .room = 120, .accept = true },
        .{ .weights = 100, .stage = 20, .room = 119, .accept = false },
        .{ .weights = 80, .stage = 10, .room = 90, .accept = true },
        .{ .weights = 80, .stage = 10, .room = 89, .accept = false },
    }) |case| {
        var problem: []const u8 = "";
        var pool_ = p;
        pool_.free = case.room;
        try std.testing.expectEqual(case.accept, try admitLoad(arena.allocator(), case.weights, case.stage, pool_, 0, &problem));
    }
    var problem: []const u8 = "";
    try std.testing.expect(!(try admitLoad(arena.allocator(), std.math.maxInt(u64), 1, p, 0, &problem)));
    try std.testing.expect(std.mem.indexOf(u8, problem, "overflow") != null);
}

test "host placement hooks default to device, return pinned plan bytes, and explain format refusal" {
    const NoHooks = struct {};
    const Hooked = struct {
        pub fn hostEmbeddingWeightBytes(_: Allocator, _: std.Io, _: api.Open) !u64 {
            return 90;
        }
        pub fn hostEmbeddingPinnedStageBytes(_: Allocator, _: std.Io, _: api.Open) !u64 {
            return 10;
        }
        pub fn hostEmbeddingStageBytes(_: Allocator, _: std.Io, _: api.Open) !u64 {
            return 30;
        }
    };
    const Placement = struct {
        pub fn hostEmbeddingPlan(_: Allocator, _: std.Io, o: api.Open) !budget.HostEmbeddingPlan {
            return if (o.embedding_residency == .host) .{
                .persistent = 90,
                .staging = 10,
                .host_serving = 120,
                .host_future_commitment = 5,
            } else .{};
        }
    };
    const Unsupported = struct {
        pub const explains_open = true;
        pub fn hostEmbeddingPlan(_: Allocator, _: std.Io, _: api.Open) !budget.HostEmbeddingPlan {
            return error.UnsupportedHostFormat;
        }
        pub fn explain(_: ?[]const u8, err: anyerror) ?[]const u8 {
            return if (err == error.UnsupportedHostFormat) "host placement supports packed affine-4 only" else null;
        }
    };
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const o: api.Open = .{ .dir = "d", .model_type = "m" };
    var problem: []const u8 = "";
    try std.testing.expectEqual(@as(u64, 0), (try loadStageBytes(NoHooks, a, std.testing.io, o, &problem)).?);
    const empty = (try hostEmbeddingPlan(NoHooks, arena.allocator(), std.testing.io, o, &problem)).?;
    try std.testing.expectEqual(@as(u64, 0), try empty.peak());
    const hooked = (try hostEmbeddingPlan(Hooked, arena.allocator(), std.testing.io, o, &problem)).?;
    try std.testing.expectEqual(@as(u64, 90), hooked.persistent);
    try std.testing.expectEqual(@as(u64, 10), hooked.staging);
    try std.testing.expectEqual(@as(u64, 30), (try loadStageBytes(Hooked, arena.allocator(), std.testing.io, o, &problem)).?);
    const device = (try hostEmbeddingPlan(Placement, arena.allocator(), std.testing.io, o, &problem)).?;
    try std.testing.expectEqual(@as(u64, 0), try device.peak());
    const host_opt_in = (try hostEmbeddingPlan(Placement, arena.allocator(), std.testing.io, .{ .dir = "d", .model_type = "m", .embedding_residency = .host }, &problem)).?;
    try std.testing.expectEqual(@as(u64, 125), try host_opt_in.peak());
    try std.testing.expect(try admitHostLoad(a, std.testing.io, empty, false, &problem));
    problem = "";
    try std.testing.expect((try hostEmbeddingPlan(Unsupported, a, std.testing.io, o, &problem)) == null);
    try std.testing.expectEqualStrings("host placement supports packed affine-4 only", problem);
}

test "pinned host admission keeps the reserve, counts both buffers, and does not double-count current pins" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const g: u64 = 1 << 30;
    const host: budget.MemInfo = .{ .total = 32 * g, .available = 10 * g };
    const plan: budget.HostEmbeddingPlan = .{ .persistent = 8 * g, .staging = g };
    var problem: []const u8 = "";
    try std.testing.expect(try admitHostEmbedding(arena.allocator(), plan, host, 8 * g, false, &problem));
    try std.testing.expect(!(try admitHostEmbedding(arena.allocator(), .{ .persistent = 8 * g, .staging = g + 1 }, host, 8 * g, false, &problem)));
    try std.testing.expect(std.mem.indexOf(u8, problem, "already pinned") != null);
    try std.testing.expect(!(try admitHostEmbedding(arena.allocator(), plan, host, 0, true, &problem)));
    try std.testing.expect(std.mem.indexOf(u8, problem, "unified memory") != null);
    try std.testing.expect(!(try admitHostEmbedding(arena.allocator(), .{ .persistent = std.math.maxInt(u64), .staging = 1 }, host, 0, false, &problem)));
    try std.testing.expect(std.mem.indexOf(u8, problem, "overflows") != null);
}

test "host placement admission uses the larger load or serving commitment" {
    const g: u64 = 1 << 30;
    const host: budget.MemInfo = .{ .total = 32 * g, .available = 10 * g };
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var problem: []const u8 = "";
    const load_peak: budget.HostEmbeddingPlan = .{ .persistent = 8 * g, .staging = g };
    try std.testing.expect(try admitHostEmbedding(arena.allocator(), load_peak, host, 8 * g, false, &problem));
    const serving_peak: budget.HostEmbeddingPlan = .{
        .persistent = 6 * g,
        .staging = g,
        .host_serving = 8 * g,
        .host_future_commitment = g + 1,
    };
    try std.testing.expect(!(try admitHostEmbedding(arena.allocator(), serving_peak, host, 8 * g, false, &problem)));
    try std.testing.expect(std.mem.indexOf(u8, problem, "serving") != null);
    try std.testing.expectError(error.SizeOverflow, (budget.HostEmbeddingPlan{
        .persistent = 1,
        .host_serving = std.math.maxInt(u64),
        .host_future_commitment = 1,
    }).peak());
}

test "weight placement refuses a mapped table larger than all estimated checkpoint weights" {
    const TooSmall = struct {
        pub fn tensorWeightBytes(_: Allocator, _: std.Io, _: []const u8, _: bool) !u64 {
            return 50;
        }
    };
    var problem: []const u8 = "";
    const got = try weights(TooSmall, std.testing.allocator, std.testing.io, .{ .dir = "unused", .model_type = "test" }, &problem, .{ .persistent = 51 });
    try std.testing.expectEqual(@as(?u64, null), got);
    try std.testing.expect(std.mem.indexOf(u8, problem, "exceeds total checkpoint") != null);
}

/// `F.weightShare`, plain bytes or an error union (a family whose split settings can be refused).
fn share(comptime F: type, a: Allocator, io: std.Io, dir: []const u8, whole: u64, drafts: bool, rank: u32, tp: u32) anyerror!u64 {
    return F.weightShare(a, io, dir, whole, drafts, rank, tp);
}

/// Logs, from 0.25 GiB, the free pages on the per-CPU lists that a pool's reading counted.
pub fn noteParked(p: budget.Pool, what: []const u8) void {
    const line = "{s} counts the {d:.2} GiB free on the per-CPU page lists beyond their resting level (MemAvailable does not)";
    if (p.parked >= 1 << 28) std.log.debug(line, .{ what, toGib(p.parked) }); // debug: varies run to run
}

pub fn room(comptime F: type, ptr: *anyopaque, local: u64) !u64 {
    if (@hasDecl(F, "rankRoom")) return F.rankRoom(ptr, local);
    return local;
}

/// `o` with the family's own prompt-cache budget (`prompt_cache_gib`) when --prompt-cache-gib is not given.
pub fn familyOpen(comptime F: type, o: api.Open) api.Open {
    // A direct Open can bypass the CLI's zero budget. Disable copies as well as implicit pages before sizing.
    const sharing = @import("cuda_share_refusal.zig");
    if (sharing.plainConfidential(o) and sharing.eligible(o.model_type)) {
        var disabled = o;
        disabled.prompt_cache_gib = 0;
        disabled.keep = null;
        return disabled;
    }
    if (comptime !@hasDecl(F, "prompt_cache_gib")) return o;
    if (o.prompt_cache_gib != null) return o;
    var q = o;
    q.prompt_cache_gib = F.prompt_cache_gib;
    return q;
}

pub fn read(_: ?*anyopaque, reset_peak: bool) ?api.Memory {
    const u = cuda.usage(reset_peak);
    return .{ .active = u.device, .cache = 0, .peak = u.peak, .pinned = u.host };
}

pub fn learnBytes(loaded: anytype) u64 {
    return if (@hasField(@TypeOf(loaded), "learn_bytes")) loaded.learn_bytes else 0;
}

pub fn toGib(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / @as(f64, 1 << 30);
}

test "rank room is agreed before stream admission and preserves a single-rank family's pool" {
    const Single = struct {};
    const Pair = struct {
        pub fn rankRoom(_: *anyopaque, local: u64) !u64 {
            return @min(local, 19);
        }
    };
    var context: u8 = 0;
    try std.testing.expectEqual(@as(u64, 30), try room(Single, &context, 30));
    try std.testing.expectEqual(@as(u64, 19), try room(Pair, &context, 30));
    try std.testing.expectEqual(@as(u64, 7), try room(Pair, &context, 7));
}

test "a family's own prompt-cache budget applies only where the operator set none" {
    const Plain = struct {};
    const Own = struct {
        pub const prompt_cache_gib: f64 = 1;
    };
    const unset: api.Open = .{ .dir = "d", .model_type = "m" };
    try std.testing.expectEqual(@as(?f64, null), familyOpen(Plain, unset).prompt_cache_gib);
    try std.testing.expectEqual(@as(?f64, 1), familyOpen(Own, unset).prompt_cache_gib);
    const off: api.Open = .{ .dir = "d", .model_type = "m", .prompt_cache_gib = 0 };
    try std.testing.expectEqual(@as(?f64, 0), familyOpen(Own, off).prompt_cache_gib);
}

test {
    _ = @import("cuda_family_memory_test.zig");
}

test "weight-files admission: an unreadable named shard refuses before family loading" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data =
        \\{"weight_map":{"x":"missing.safetensors"}}
    });
    var path: [64]u8 = undefined;
    const dir = try std.fmt.bufPrint(&path, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    var problem: []const u8 = "";
    const got = try weights(struct {}, a, io, .{ .dir = dir, .model_type = "test" }, &problem, .{});
    defer if (problem.len > 0) a.free(problem);
    try std.testing.expectEqual(@as(?u64, null), got);
    try std.testing.expect(std.mem.indexOf(u8, problem, "refusing CUDA admission") != null);
}

const Counted = struct {
    pub fn tensorWeightBytes(_: Allocator, _: std.Io, _: []const u8, _: bool) !u64 {
        return 1000;
    }
};

test "adapter bytes: a family with no hook, or a request with no adapter, keeps its weight bytes" {
    const None = struct {
        pub const tensorWeightBytes = Counted.tensorWeightBytes;
        pub fn adapterWeightBytes(_: Allocator, _: std.Io, o: api.Open) !u64 {
            return if (o.loop_adapter) |_| 500 else 0;
        }
    };
    var problem: []const u8 = "";
    const open: api.Open = .{ .dir = "d", .model_type = "test" };
    try std.testing.expectEqual(@as(?u64, 1000), try weights(Counted, std.testing.allocator, std.testing.io, open, &problem, .{}));
    try std.testing.expectEqual(@as(?u64, 1000), try weights(None, std.testing.allocator, std.testing.io, open, &problem, .{}));
    var with = open;
    with.loop_adapter = "a.safetensors";
    try std.testing.expectEqual(@as(?u64, 1500), try weights(None, std.testing.allocator, std.testing.io, with, &problem, .{}));
}

test "adapter bytes: an adapter that cannot be sized refuses admission and names the problem" {
    const Broken = struct {
        pub const tensorWeightBytes = Counted.tensorWeightBytes;
        pub fn adapterWeightBytes(_: Allocator, _: std.Io, _: api.Open) !u64 {
            return error.FileNotFound;
        }
    };
    var problem: []const u8 = "";
    const got = try weights(Broken, std.testing.allocator, std.testing.io, .{ .dir = "d", .model_type = "test" }, &problem, .{});
    defer if (problem.len > 0) std.testing.allocator.free(problem);
    try std.testing.expectEqual(@as(?u64, null), got);
    try std.testing.expect(std.mem.indexOf(u8, problem, "cannot size the loop adapter (FileNotFound)") != null);
}

test "adapter bytes: base and adapter bytes whose sum overflows 64 bits are refused, not trapped" {
    const Huge = struct {
        pub fn tensorWeightBytes(_: Allocator, _: std.Io, _: []const u8, _: bool) !u64 {
            return std.math.maxInt(u64) - 499;
        }
        pub fn adapterWeightBytes(_: Allocator, _: std.Io, _: api.Open) !u64 {
            return 500;
        }
    };
    var problem: []const u8 = "";
    const open: api.Open = .{ .dir = "d", .model_type = "test" };
    try std.testing.expectError(error.WeightSizeOverflow, weights(Huge, std.testing.allocator, std.testing.io, open, &problem, .{}));
    const Fits = struct {
        pub const tensorWeightBytes = Huge.tensorWeightBytes;
        pub fn adapterWeightBytes(_: Allocator, _: std.Io, _: api.Open) !u64 {
            return 499;
        }
    };
    try std.testing.expectEqual(@as(?u64, std.math.maxInt(u64)), try weights(Fits, std.testing.allocator, std.testing.io, open, &problem, .{}));
}

test "drafter bytes: family drafterWeightBytes is included when --drafter is active" {
    const WithDraft = struct {
        pub fn tensorWeightBytes(_: Allocator, _: std.Io, _: []const u8, _: bool) !u64 {
            return 2000;
        }
        pub fn drafterWeightBytes(_: Allocator, _: std.Io, o: api.Open) !u64 {
            return if (o.drafts and o.drafter != null) 800 else 0;
        }
    };
    var problem: []const u8 = "";
    const plain: api.Open = .{ .dir = "d", .model_type = "test" };
    try std.testing.expectEqual(@as(?u64, 2000), try weights(WithDraft, std.testing.allocator, std.testing.io, plain, &problem, .{}));
    var drafted = plain;
    drafted.drafter = "df2";
    try std.testing.expectEqual(@as(?u64, 2800), try weights(WithDraft, std.testing.allocator, std.testing.io, drafted, &problem, .{}));
    drafted.drafts = false;
    try std.testing.expectEqual(@as(?u64, 2000), try weights(WithDraft, std.testing.allocator, std.testing.io, drafted, &problem, .{}));
}

test "weightShare: family with takes_drafter excludes MTP drafts when --drafter is active" {
    const GlmLike = struct {
        pub const takes_drafter = true;
        pub fn tensorWeightBytes(_: Allocator, _: std.Io, _: []const u8, _: bool) !u64 {
            return 4000;
        }
        pub fn weightShare(_: Allocator, _: std.Io, _: []const u8, total: u64, drafts: bool, _: u32, _: u32) u64 {
            return if (drafts) total else total - 600;
        }
    };
    var problem: []const u8 = "";
    const plain: api.Open = .{ .dir = "d", .model_type = "test" };
    try std.testing.expectEqual(@as(?u64, 4000), try weights(GlmLike, std.testing.allocator, std.testing.io, plain, &problem, .{}));
    var drafted = plain;
    drafted.drafter = "df2";
    try std.testing.expectEqual(@as(?u64, 3400), try weights(GlmLike, std.testing.allocator, std.testing.io, drafted, &problem, .{}));
    var no_drafts = plain;
    no_drafts.drafts = false;
    try std.testing.expectEqual(@as(?u64, 3400), try weights(GlmLike, std.testing.allocator, std.testing.io, no_drafts, &problem, .{}));
}
