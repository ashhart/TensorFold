//! Family-aware checkpoint and stream admission; rank coordination runs before the host admits any stream.
const std = @import("std");
const cuda = @import("cuda");
const api = @import("engine_api");
const budget = @import("cuda_memory.zig");
const placement = @import("cuda_family_placement.zig");
const getenv = @import("cuda_device.zig").getenv;
const Allocator = std.mem.Allocator;

pub const Placement = placement.Placement;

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

pub const weights = placement.weights;
pub const estimate = placement.estimate;
pub const placementFits = placement.placementFits;
pub const effectiveHeld = placement.effectiveHeld;
pub const requiresDiscreteHostMapping = placement.requiresDiscreteHostMapping;
pub const pinnedResidentBytes = placement.pinnedResidentBytes;
pub const AdmissionRefusal = placement.AdmissionRefusal;
pub const admissionRefusal = placement.admissionRefusal;
pub const PlacementAdmission = placement.PlacementAdmission;
pub const placementAdmission = placement.placementAdmission;

/// The live family pool used while a loader is sizing its streams; current deltas include in-flight staging.
pub const RoomProbe = struct {
    a: Allocator,
    io: std.Io,
    ctx: *const cuda.Context,
    checkpoint_cache_bytes: u64,
    problem: *[]const u8,

    pub fn read(p: *anyopaque) ?u64 {
        const self: *RoomProbe = @ptrCast(@alignCast(p));
        const pool_now = (poolCached(self.a, self.io, self.ctx, self.checkpoint_cache_bytes, self.problem) catch return null) orelse return null;
        noteParked(pool_now, "the room this rank reports");
        const usage = cuda.usage(false);
        const held = effectiveHeld(usage.device, usage.host, pool_now.unified) orelse {
            self.problem.* = "the live CUDA and pinned-host allocations overflow memory admission";
            return null;
        };
        return pool_now.room(held);
    }
};

pub const Admission = struct { placement: Placement, probe: RoomProbe };

/// Estimates placement, checks both physical pools, and prepares the post-load room probe.
pub fn admitPlacement(
    comptime F: type,
    a: Allocator,
    io: std.Io,
    o: api.Open,
    ctx: *const cuda.Context,
    before: budget.Pool,
    held_device: u64,
    held_host: u64,
    problem: *[]const u8,
) !?Admission {
    const p = try estimate(F, a, io, o, problem) orelse return null;
    return admitPlacementEstimate(F, a, io, o, ctx, before, p, held_device, held_host, problem);
}

/// Applies cold-open admission to the exact placement already used to shape a non-loading plan.
pub fn admitPlacementEstimate(
    comptime F: type,
    a: Allocator,
    io: std.Io,
    o: api.Open,
    ctx: *const cuda.Context,
    before: budget.Pool,
    p: Placement,
    held_device: u64,
    held_host: u64,
    problem: *[]const u8,
) !?Admission {
    const device_peak = p.devicePeak() orelse {
        problem.* = "the model's CUDA placement estimate overflows a 64-bit byte count";
        return null;
    };
    if (before.unified and requiresDiscreteHostMapping(F, o.embedding_residency == .host) and p.pinned_host > 0) {
        problem.* = "host embedding offload requires a discrete CUDA GPU; use --embedding-residency device";
        return null;
    }
    const host_room = if (before.unified or p.pinned_host == 0) null else pinnedHostRoom(a, io);
    const admission = placementAdmission(p, before, held_device, held_host, host_room) orelse {
        problem.* = "existing CUDA and pinned-host allocations overflow unified memory admission";
        return null;
    };
    const device_room = admission.device_room;
    switch (admission.refusal orelse return .{
        .placement = p,
        .probe = .{
            .a = a,
            .io = io,
            .ctx = ctx,
            .checkpoint_cache_bytes = p.checkpoint_cache_bytes,
            .problem = problem,
        },
    }) {
        .device_peak_overflow => problem.* = "the model's CUDA placement estimate overflows a 64-bit byte count",
        .host_room_unavailable => problem.* = "cannot read physical host-memory availability or apply TENSORFOLD_MEMORY_RESERVE_GIB; refusing mapped embedding admission before loading",
        .unified_budget => {
            const combined = std.math.add(u64, device_peak, p.pinned_host) catch std.math.maxInt(u64);
            problem.* = try std.fmt.allocPrint(a, "the model's {d:.1} GiB combined device and pinned-host load peak do not fit the {d:.1} GiB unified CUDA memory budget grants ({d:.1} GiB free less a {d:.1} GiB reserve{s}); free memory or adjust TENSORFOLD_MEMORY_RESERVE_GIB / TENSORFOLD_CUDA_MEMORY_LIMIT_GB", .{ toGib(combined), toGib(device_room), toGib(before.free), toGib(before.reserve), if (before.limit != null) ", under TENSORFOLD_CUDA_MEMORY_LIMIT_GB" else "" });
        },
        .pinned_host_budget => problem.* = try std.fmt.allocPrint(a, "the model's {d:.1} GiB mapped embedding does not fit the {d:.1} GiB host-memory room after its reserve", .{ toGib(p.pinned_host), toGib(host_room.?) }),
        .device_budget => problem.* = try std.fmt.allocPrint(a, "the model's {d:.1} GiB device load peak does not fit the {d:.1} GiB the CUDA memory budget grants ({d:.1} GiB free less a {d:.1} GiB reserve{s}); free device memory or adjust TENSORFOLD_MEMORY_RESERVE_GIB / TENSORFOLD_CUDA_MEMORY_LIMIT_GB", .{ toGib(device_peak), toGib(device_room), toGib(before.free), toGib(before.reserve), if (before.limit != null) ", under TENSORFOLD_CUDA_MEMORY_LIMIT_GB" else "" }),
    }
    return null;
}

/// Separate system-memory room for mapped allocations on a discrete CUDA device.
pub fn pinnedHostRoom(a: Allocator, io: std.Io) ?u64 {
    return budget.hostPinnedRoom(a, io, Sources.env("TENSORFOLD_MEMORY_RESERVE_GIB"));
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

pub const toGib = placement.toGib;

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
    try std.testing.expectEqual(@as(?u64, 2000), try weights(WithDraft, std.testing.allocator, std.testing.io, plain, &problem));
    var drafted = plain;
    drafted.drafter = "df2";
    try std.testing.expectEqual(@as(?u64, 2800), try weights(WithDraft, std.testing.allocator, std.testing.io, drafted, &problem));
    drafted.drafts = false;
    try std.testing.expectEqual(@as(?u64, 2000), try weights(WithDraft, std.testing.allocator, std.testing.io, drafted, &problem));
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
    try std.testing.expectEqual(@as(?u64, 4000), try weights(GlmLike, std.testing.allocator, std.testing.io, plain, &problem));
    var drafted = plain;
    drafted.drafter = "df2";
    try std.testing.expectEqual(@as(?u64, 3400), try weights(GlmLike, std.testing.allocator, std.testing.io, drafted, &problem));
    var no_drafts = plain;
    no_drafts.drafts = false;
    try std.testing.expectEqual(@as(?u64, 3400), try weights(GlmLike, std.testing.allocator, std.testing.io, no_drafts, &problem));
}

test "placement-aware admission counts device staging and unified pinned memory" {
    const p: Placement = .{ .device_weights = 100, .device_staging = 20, .pinned_host = 30, .checkpoint_cache_bytes = 900 };
    try std.testing.expect(placementFits(p, 150, null, true));
    try std.testing.expect(!placementFits(p, 149, null, true));
    try std.testing.expect(placementFits(p, 120, 30, false));
    try std.testing.expect(!placementFits(p, 120, 29, false));
    try std.testing.expect(!placementFits(p, 119, 30, false));
}

test "unified mapped bytes stay charged to the CUDA cap after loading" {
    const p = budget.Pool{ .free = 1_000, .total = 1_000, .reserve = 0, .limit = 1_000, .unified = true };
    const unified_held = (effectiveHeld(100, 30, true)).?;
    const discrete_held = (effectiveHeld(100, 30, false)).?;
    try std.testing.expectEqual(@as(u64, 870), p.room(unified_held));
    try std.testing.expectEqual(@as(u64, 900), p.room(discrete_held));
    try std.testing.expectEqual(@as(?u64, null), effectiveHeld(std.math.maxInt(u64), 1, true));
}

test "placement admission reports each physical-pool refusal" {
    const p: Placement = .{ .device_weights = 100, .device_staging = 20, .pinned_host = 30, .checkpoint_cache_bytes = 900 };
    try std.testing.expectEqual(@as(?AdmissionRefusal, null), admissionRefusal(p, 120, 30, false));
    try std.testing.expectEqual(@as(?AdmissionRefusal, .host_room_unavailable), admissionRefusal(p, 120, null, false));
    try std.testing.expectEqual(@as(?AdmissionRefusal, .pinned_host_budget), admissionRefusal(p, 120, 29, false));
    try std.testing.expectEqual(@as(?AdmissionRefusal, .device_budget), admissionRefusal(p, 119, 30, false));
    try std.testing.expectEqual(@as(?AdmissionRefusal, .unified_budget), admissionRefusal(p, 149, null, true));
    const overflow: Placement = .{ .device_weights = std.math.maxInt(u64), .device_staging = 1, .checkpoint_cache_bytes = 0 };
    try std.testing.expectEqual(@as(?AdmissionRefusal, .device_peak_overflow), admissionRefusal(overflow, 0, null, true));
}

test "only families that require discrete devices refuse host mapping on unified memory" {
    const Lfm2Moe = struct {
        pub const hostMappingRequiresDiscreteDevice = true;
    };
    const Other = struct {};
    try std.testing.expect(requiresDiscreteHostMapping(Lfm2Moe, true));
    try std.testing.expect(!requiresDiscreteHostMapping(Lfm2Moe, false));
    try std.testing.expect(!requiresDiscreteHostMapping(Other, true));
}

test "family admission refuses discrete-only mapped embeddings before loading on unified memory" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "weights.safetensors", .data = "123456789" });
    var path: [64]u8 = undefined;
    const dir = try std.fmt.bufPrint(&path, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const Lfm2Moe = struct {
        pub const hostMappingRequiresDiscreteDevice = true;
        const Estimate = struct { device_weights: u64, device_staging: u64 = 0, pinned_host: u64 };
        pub fn cudaPlacement(_: Allocator, _: std.Io, o: api.Open, checkpoint: u64) !Estimate {
            return .{ .device_weights = checkpoint, .pinned_host = if (o.embedding_residency == .host) 2 else 0 };
        }
    };
    var ctx: cuda.Context = undefined;
    var problem: []const u8 = "";
    const got = try admitPlacement(
        Lfm2Moe,
        a,
        io,
        .{ .dir = dir, .model_type = "lfm2_moe", .embedding_residency = .host },
        &ctx,
        .{ .free = 1_000, .total = 1_000, .reserve = 0, .limit = null, .unified = true },
        0,
        0,
        &problem,
    );
    try std.testing.expect(got == null);
    try std.testing.expectEqualStrings("host embedding offload requires a discrete CUDA GPU; use --embedding-residency device", problem);
    problem = "";
    const automatic = try admitPlacement(
        Lfm2Moe,
        a,
        io,
        .{ .dir = dir, .model_type = "lfm2_moe", .embedding_residency = .auto },
        &ctx,
        .{ .free = 1_000, .total = 1_000, .reserve = 0, .limit = null, .unified = true },
        0,
        0,
        &problem,
    );
    try std.testing.expect(automatic != null);
    try std.testing.expectEqual(@as(u64, 0), automatic.?.placement.pinned_host);
}

test "unified admission counts pre-existing pinned allocations against an explicit cap" {
    const p: Placement = .{ .device_weights = 20, .pinned_host = 10, .checkpoint_cache_bytes = 1 };
    const pool_now: budget.Pool = .{ .free = 1_000, .total = 1_000, .reserve = 0, .limit = 150, .unified = true };
    const fits = placementAdmission(p, pool_now, 100, 0, null).?;
    try std.testing.expectEqual(@as(u64, 50), fits.device_room);
    try std.testing.expectEqual(@as(?AdmissionRefusal, null), fits.refusal);
    const refuses = placementAdmission(p, pool_now, 100, 30, null).?;
    try std.testing.expectEqual(@as(u64, 20), refuses.device_room);
    try std.testing.expectEqual(@as(?AdmissionRefusal, .unified_budget), refuses.refusal);
    try std.testing.expect(placementAdmission(p, pool_now, std.math.maxInt(u64), 1, null) == null);
}

test "resident pinned accounting prefers the family's measured allocation receipt" {
    const WithReceipt = struct {
        pub fn cudaPinnedResidentBytes(_: u8) u64 {
            return 17;
        }
    };
    try std.testing.expectEqual(@as(?u64, 17), pinnedResidentBytes(WithReceipt, 0, 100, 500));
    try std.testing.expectEqual(@as(?u64, 23), pinnedResidentBytes(struct {}, 0, 100, 123));
    try std.testing.expectEqual(@as(?u64, null), pinnedResidentBytes(struct {}, 0, 100, 90));
}

test "placement changes do not change the checkpoint page-cache credit" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "weights.safetensors", .data = "123456789" });
    var path: [64]u8 = undefined;
    const dir = try std.fmt.bufPrint(&path, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const TestFamily = struct {
        const Estimate = struct { device_weights: u64, device_staging: u64, pinned_host: u64 };
        pub fn cudaPlacement(_: Allocator, _: std.Io, o: api.Open, checkpoint: u64) !Estimate {
            return if (o.embedding_residency == .host)
                .{ .device_weights = checkpoint - 2, .device_staging = 4, .pinned_host = 2 }
            else
                .{ .device_weights = checkpoint + 3, .device_staging = 5, .pinned_host = 0 };
        }
    };
    var problem: []const u8 = "";
    const resident = (try estimate(TestFamily, a, io, .{ .dir = dir, .model_type = "test" }, &problem)).?;
    const host = (try estimate(TestFamily, a, io, .{ .dir = dir, .model_type = "test", .embedding_residency = .host }, &problem)).?;
    try std.testing.expectEqual(@as(u64, 9), resident.checkpoint_cache_bytes);
    try std.testing.expectEqual(resident.checkpoint_cache_bytes, host.checkpoint_cache_bytes);
    try std.testing.expectEqual(@as(?u64, 17), resident.devicePeak());
    try std.testing.expectEqual(@as(?u64, 11), host.devicePeak());
    try std.testing.expectEqual(@as(u64, 2), host.pinned_host);
}

test "placement errors preserve a family's specific refusal" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "weights.safetensors", .data = "123456789" });
    var path: [64]u8 = undefined;
    const dir = try std.fmt.bufPrint(&path, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const Family = struct {
        const Estimate = struct { device_weights: u64, device_staging: u64 = 0, pinned_host: u64 = 0 };
        pub fn cudaPlacement(_: Allocator, _: std.Io, _: api.Open, _: u64) anyerror!Estimate {
            return error.EmbeddingHostOffloadUnsupported;
        }
        pub fn explain(_: ?*anyopaque, err: anyerror) ?[]const u8 {
            return if (err == error.EmbeddingHostOffloadUnsupported) "use device residency for this embedding" else null;
        }
    };
    var problem: []const u8 = "";
    const got = try estimate(Family, a, io, .{ .dir = dir, .model_type = "test" }, &problem);
    try std.testing.expectEqual(@as(?Placement, null), got);
    try std.testing.expectEqualStrings("use device residency for this embedding", problem);
}
