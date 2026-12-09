//! Family-aware checkpoint and stream admission; rank coordination runs before the host admits any stream.
const std = @import("std");
const cuda = @import("cuda");
const api = @import("engine_api");
const budget = @import("cuda_memory.zig");
const getenv = @import("cuda_device.zig").getenv;
const Allocator = std.mem.Allocator;

/// Device and host placement before a family opens. Startup peaks are absolute phase totals.
pub const WeightPlacement = struct {
    device_resident: u64,
    host_resident: u64 = 0,
    host_startup_peak: ?u64 = null,
    /// Known fixed pinned buffers used while serving; host-KV and prompt-cache pools are admitted by later planners.
    host_serving: u64 = 0,
    /// Pinned host bytes reserved for a later optional phase, such as Qwen's on-demand learning trainer.
    host_future_commitment: u64 = 0,
    device_staging: u64 = 0,
    device_startup_peak: ?u64 = null,

    pub fn startupHost(self: WeightPlacement) u64 {
        const serving = @max(self.host_resident, self.host_serving);
        return @max(@max(serving, self.host_startup_peak orelse self.host_resident), serving +| self.host_future_commitment);
    }

    pub fn startupDevice(self: WeightPlacement) u64 {
        return @max(self.device_resident, self.device_startup_peak orelse self.device_resident +| self.device_staging);
    }

    pub fn admitsStartup(self: WeightPlacement, available_room: u64) bool {
        return self.startupDevice() <= available_room;
    }
};

pub const HostCacheCommitment = struct {
    staging_bytes: u64,
    future_bytes: u64,
    preserve_reserve: bool,
};

pub fn hostCacheCommitment(p: WeightPlacement, host_kv_bytes: u64) HostCacheCommitment {
    return .{
        .staging_bytes = host_kv_bytes +| p.host_future_commitment,
        .future_bytes = p.host_future_commitment,
        .preserve_reserve = p.startupHost() > 0 or host_kv_bytes > 0,
    };
}

/// The pool now, read on the thread whose context is current; `problem` names a bad variable.
pub fn pool(a: Allocator, io: std.Io, ctx: *const cuda.Context, problem: *[]const u8) !?budget.Pool {
    return poolCached(a, io, ctx, 0, problem);
}
/// The same pool, adding the checkpoint's cached bytes back to CUDA's free on unified Linux.
pub fn poolCached(a: Allocator, io: std.Io, ctx: *const cuda.Context, cached: u64, problem: *[]const u8) !?budget.Pool {
    return poolForCached(@import("sys").windows, Sources, a, io, ctx, cached, problem);
}
const Sources = struct {
    pub const procText = budget.procText;
    pub const env = getenv;
};
/// The served pool decision with only the OS and host probes supplied by a fixture.
pub fn poolFor(comptime windows: bool, comptime Host: type, a: Allocator, io: std.Io, ctx: *const cuda.Context, problem: *[]const u8) !?budget.Pool {
    return poolForCached(windows, Host, a, io, ctx, 0, problem);
}
pub fn poolForCached(comptime windows: bool, comptime Host: type, a: Allocator, io: std.Io, ctx: *const cuda.Context, cached: u64, problem: *[]const u8) !?budget.Pool {
    const unified = (try ctx.attribute(.integrated)) != 0;
    const card = try ctx.memInfo();
    const counts_text = Host.env("TENSORFOLD_UNIFIED_HOST_COUNTS");
    const wsl_pool = budget.wslPool(counts_text, Host.env("WSL_DISTRO_NAME")) catch {
        problem.* = try @import("sys").environment.describe(a, "TENSORFOLD_UNIFIED_HOST_COUNTS", counts_text.?);
        return null;
    };
    const host_counts = budget.hostCounts(unified, windows, wsl_pool);
    const text = if (host_counts) Host.procText(a, io, "/proc/meminfo") else null;
    defer if (text) |bytes| a.free(bytes);
    // read after MemAvailable, which the lists drain into: a page moving in between is missed, not counted twice
    const zones = if (host_counts) Host.procText(a, io, "/proc/zoneinfo") else null;
    defer if (zones) |bytes| a.free(bytes);
    const measured = budget.counts(host_counts, .{ .total = card.total, .available = card.free }, text) catch {
        problem.* = "cannot read or parse /proc/meminfo's MemTotal and MemAvailable; refusing CUDA unified-memory admission";
        return null;
    };
    const available = budget.counting(measured, zones);
    const free = budget.boundFree(host_counts, available.available, card.free, cached);
    const total = available.total;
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

/// `F`'s weight bytes on this rank: tensors or files, a split's share, a tower beside; null if tensors are unreadable.
pub fn weights(comptime F: type, a: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?u64 {
    // a family that counts some formats by tensor (`textWeightBytes`, null for the rest) before the files
    const counted: ?u64 = if (@hasDecl(F, "textWeightBytes")) F.textWeightBytes(a, io, o.dir) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "cannot read checkpoint tensor sizes ({s})", .{@errorName(err)});
        return null;
    } else null;
    const whole = if (counted) |t| t else if (@hasDecl(F, "tensorWeightBytes")) F.tensorWeightBytes(a, io, o.dir, o.vision != null) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "cannot read checkpoint tensor sizes ({s})", .{@errorName(err)});
        return null;
    } else budget.weightBytes(a, io, o.dir) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "cannot estimate checkpoint weight files ({s}); refusing CUDA admission", .{@errorName(err)});
        return null;
    };
    const text = if (@hasDecl(F, "placementWeightBytes")) try F.placementWeightBytes(a, io, o.dir, o.tp, o.rank, o.drafts) else if (@hasDecl(F, "weightShare")) share(F, a, io, o.dir, whole, o.drafts, o.rank, o.tp) catch |err| {
        problem.* = (if (@hasDecl(F, "explains_open")) F.explain(null, err) else null) orelse try std.fmt.allocPrint(a, "cannot size this rank's weights ({s})", .{@errorName(err)});
        return null;
    } else whole;
    const adapter: u64 = if (@hasDecl(F, "adapterWeightBytes")) F.adapterWeightBytes(a, io, o) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "cannot size the loop adapter ({s}): give its .safetensors file with its .json beside it, and the base checkpoint's config.json", .{@errorName(err)});
        return null;
    } else 0;
    const tower = @import("cuda_vision_offer.zig").weightBytes(F, a, io, o) catch |err| {
        problem.* = (if (@hasDecl(F, "explains_open")) F.explain(null, err) else null) orelse try std.fmt.allocPrint(a, "cannot size the vision tower ({s})", .{@errorName(err)});
        return null;
    };
    const with_adapter = std.math.add(u64, text, adapter) catch return error.WeightSizeOverflow;
    return std.math.add(u64, with_adapter, tower) catch return error.WeightSizeOverflow;
}

fn futureHostCommitment(comptime F: type, a: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?u64 {
    if (!@hasDecl(F, "futureHostCommitment")) return 0;
    return F.futureHostCommitment(a, io, o) catch |err| {
        problem.* = (if (@hasDecl(F, "explain")) F.explain(null, err) else null) orelse
            try std.fmt.allocPrint(a, "cannot plan future CUDA host-memory commitments ({s})", .{@errorName(err)});
        return null;
    };
}

pub fn hostKvCommitment(comptime F: type, loaded: anytype, future: u64, problem: *[]const u8) !?u64 {
    if (comptime @hasDecl(F, "kvHostRoom")) return F.kvHostRoom(loaded.ctx, future) catch |err| {
        problem.* = if (comptime @hasDecl(F, "explain")) F.explain(null, err) orelse @errorName(err) else @errorName(err);
        return null;
    };
    return 0;
}

/// A family's explicit placement when it can size its real residency; otherwise use the existing estimate.
pub fn placement(comptime F: type, a: Allocator, io: std.Io, o: api.Open, unified: bool, problem: *[]const u8) !?WeightPlacement {
    if (@hasDecl(F, "weightPlacement")) {
        const proposed = F.weightPlacement(a, io, o, unified) catch |err| {
            problem.* = (if (@hasDecl(F, "explain")) F.explain(null, err) else null) orelse
                try std.fmt.allocPrint(a, "cannot plan checkpoint CUDA memory placement ({s})", .{@errorName(err)});
            return null;
        };
        if (proposed) |p| {
            const future_host = (try futureHostCommitment(F, a, io, o, problem)) orelse return null;
            return .{
                .device_resident = @intCast(p.device_resident),
                .host_resident = @intCast(p.host_resident),
                .host_startup_peak = if (p.host_startup_peak) |peak| @intCast(peak) else null,
                .host_serving = @intCast(p.host_serving),
                .host_future_commitment = @max(@as(u64, @intCast(p.host_future_commitment)), future_host),
                .device_staging = @intCast(p.device_staging),
                .device_startup_peak = if (p.device_startup_peak) |peak| @intCast(peak) else null,
            };
        }
    }
    const resident = try weights(F, a, io, o, problem) orelse return null;
    const future_host = (try futureHostCommitment(F, a, io, o, problem)) orelse return null;
    return .{ .device_resident = resident, .host_future_commitment = future_host };
}

/// Admit the placement before `F.open`, reporting the startup peak that failed.
pub fn admit(a: Allocator, p: WeightPlacement, before: budget.Pool, held: u64, problem: *[]const u8) !bool {
    const available_room = before.room(held);
    if (p.admitsStartup(available_room)) return true;
    problem.* = if (p.device_staging == 0 and p.device_startup_peak == null)
        try std.fmt.allocPrint(a, "the checkpoint's {d:.1} GiB of weights do not fit the {d:.1} GiB the CUDA memory budget grants ({d:.1} GiB free less a {d:.1} GiB reserve{s}); free device memory or adjust TENSORFOLD_MEMORY_RESERVE_GIB / TENSORFOLD_CUDA_MEMORY_LIMIT_GB", .{ toGib(p.device_resident), toGib(available_room), toGib(before.free), toGib(before.reserve), if (before.limit != null) ", under TENSORFOLD_CUDA_MEMORY_LIMIT_GB" else "" })
    else
        try std.fmt.allocPrint(a, "the checkpoint's {d:.1} GiB startup device peak do not fit the {d:.1} GiB the CUDA memory budget grants ({d:.1} GiB free less a {d:.1} GiB reserve{s}); free device memory or adjust TENSORFOLD_MEMORY_RESERVE_GIB / TENSORFOLD_CUDA_MEMORY_LIMIT_GB", .{ toGib(p.startupDevice()), toGib(available_room), toGib(before.free), toGib(before.reserve), if (before.limit != null) ", under TENSORFOLD_CUDA_MEMORY_LIMIT_GB" else "" });
    return false;
}

/// Admit fixed pins: they reduce availability, so later planners subtract only future KV/cache commitments.
pub fn admitHost(a: Allocator, p: WeightPlacement, before: budget.MemInfo, problem: *[]const u8) !bool {
    const planned = p.startupHost();
    if (planned == 0) return true;
    return try cuda.host_memory.admitHostEmbedding(a, .{ .persistent = planned }, before, cuda.usage(false).host, false, problem);
}

/// Admit both resource classes before the family opens or allocates checkpoint weights.
pub fn admitPlacement(a: Allocator, io: std.Io, p: WeightPlacement, before: budget.Pool, held: u64, problem: *[]const u8) !bool {
    if (!try admit(a, p, before, held, problem)) return false;
    if (p.startupHost() == 0) return true;
    const host = budget.hostInfo(a, io) orelse {
        problem.* = "cannot read physical host memory; refusing mapped-host CUDA placement";
        return false;
    };
    return try admitHost(a, p, host, problem);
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
    const got = try weights(struct {}, a, io, .{ .dir = dir, .model_type = "test" }, &problem);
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
    try std.testing.expectEqual(@as(?u64, 1000), try weights(Counted, std.testing.allocator, std.testing.io, open, &problem));
    try std.testing.expectEqual(@as(?u64, 1000), try weights(None, std.testing.allocator, std.testing.io, open, &problem));
    var with = open;
    with.loop_adapter = "a.safetensors";
    try std.testing.expectEqual(@as(?u64, 1500), try weights(None, std.testing.allocator, std.testing.io, with, &problem));
}

test "adapter bytes: an adapter that cannot be sized refuses admission and names the problem" {
    const Broken = struct {
        pub const tensorWeightBytes = Counted.tensorWeightBytes;
        pub fn adapterWeightBytes(_: Allocator, _: std.Io, _: api.Open) !u64 {
            return error.FileNotFound;
        }
    };
    var problem: []const u8 = "";
    const got = try weights(Broken, std.testing.allocator, std.testing.io, .{ .dir = "d", .model_type = "test" }, &problem);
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
    try std.testing.expectError(error.WeightSizeOverflow, weights(Huge, std.testing.allocator, std.testing.io, open, &problem));
    const Fits = struct {
        pub const tensorWeightBytes = Huge.tensorWeightBytes;
        pub fn adapterWeightBytes(_: Allocator, _: std.Io, _: api.Open) !u64 {
            return 499;
        }
    };
    try std.testing.expectEqual(@as(?u64, std.math.maxInt(u64)), try weights(Fits, std.testing.allocator, std.testing.io, open, &problem));
}
