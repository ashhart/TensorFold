//! Exact-S rung sets (32/64/128), strict outside_envelope refusal, and persistent-worker parallel_wavefront DAG.
const std = @import("std");
const ane = @import("ane.zig");
const Allocator = std.mem.Allocator;

/// Supported exact spatial rungs for compiled ANE bundles (no silent padding or approximation).
pub const exact_s_rungs = [_]u32{ 32, 64, 128 };
pub const max_wavefront_devices: u32 = 16;

pub const Rung = enum(u32) {
    s32 = 32,
    s64 = 64,
    s128 = 128,

    pub fn index(self: Rung) usize {
        return switch (self) {
            .s32 => 0,
            .s64 => 1,
            .s128 => 2,
        };
    }

    pub fn spatial(self: Rung) u32 {
        return @backingInt(self);
    }
};

/// Pre-compiled ANE bundle container formats.
pub const BundleKind = enum { anec, hwx, anep };

/// Immutable compiled program descriptor for one exact spatial rung.
pub const RungBundle = struct {
    rung: Rung,
    kind: BundleKind,
    digest: [32]u8,
    io_binds: u16,
    surface_bytes: u64,
};

/// Verified set of exact-S rung programs (`32`, `64`, `128`) targeting one negotiated ABI generation.
pub const RungProgramSet = struct {
    abi: ane.AbiGeneration,
    bundles: [exact_s_rungs.len]?RungBundle = .{ null, null, null },

    pub fn register(self: *RungProgramSet, bundle: RungBundle) void {
        self.bundles[bundle.rung.index()] = bundle;
    }

    pub fn forRung(self: *const RungProgramSet, rung: Rung) ?RungBundle {
        return self.bundles[rung.index()];
    }
};

/// Hardware and ABI admissibility envelope enforced before any ANE wavefront dispatch.
pub const Envelope = struct {
    min_abi: ane.AbiGeneration = .abi1_m1,
    max_abi: ane.AbiGeneration = .abi3_m4_m6,
    channel_align: u32 = 16,
    max_channels: u32 = 32768,
    max_io_binds: u16 = 16,
    max_surface_bytes: u64 = 64 << 20,
};

/// Explicit machine-readable refusal reason returned alongside `error.OutsideEnvelope`.
pub const RefusalReason = enum {
    non_rung_spatial,
    zero_dimension,
    unaligned_channels,
    channels_exceed_limit,
    abi_outside_envelope,
    io_binds_exceed_limit,
    surface_exceeds_limit,
    missing_rung_program,
    digest_mismatch,

    pub fn code(self: RefusalReason) []const u8 {
        return switch (self) {
            .non_rung_spatial => "outside_envelope:non_rung_spatial",
            .zero_dimension => "outside_envelope:zero_dimension",
            .unaligned_channels => "outside_envelope:unaligned_channels",
            .channels_exceed_limit => "outside_envelope:channels_exceed_limit",
            .abi_outside_envelope => "outside_envelope:abi_outside_envelope",
            .io_binds_exceed_limit => "outside_envelope:io_binds_exceed_limit",
            .surface_exceeds_limit => "outside_envelope:surface_exceeds_limit",
            .missing_rung_program => "outside_envelope:missing_rung_program",
            .digest_mismatch => "outside_envelope:digest_mismatch",
        };
    }
};

pub const EnvelopeError = error{OutsideEnvelope};

pub const ScheduleError = EnvelopeError || Allocator.Error || error{
    InvalidDeviceCount,
    DuplicateNodeId,
    UnknownDependency,
    CyclicDependency,
};

/// Shape and bundle expectations for one ANE DAG task.
pub const TaskSpec = struct {
    spatial: u32,
    channels: u32,
    io_binds: u16,
    surface_bytes: u64,
    expected_digest: ?[32]u8 = null,
};

/// One node in a parallel_wavefront execution DAG.
pub const DagNode = struct {
    id: u32,
    deps: []const u32 = &.{},
    spec: TaskSpec,
    payload: usize = 0,
};

/// Deterministically placed task inside a wavefront schedule.
pub const ScheduledItem = struct {
    node_index: usize,
    node_id: u32,
    wave: u32,
    device_index: u32,
    rung: Rung,
    bundle: RungBundle,
    payload: usize,
};

/// Layered wavefront schedule partitioned into wave barriers and deterministic per-device lanes.
pub const WavefrontPlan = struct {
    items: []ScheduledItem,
    wave_offsets: []usize,
    device_count: u32,

    pub fn waveCount(self: *const WavefrontPlan) usize {
        return if (self.wave_offsets.len > 0) self.wave_offsets.len - 1 else 0;
    }

    pub fn waveSlice(self: *const WavefrontPlan, wave_idx: usize) []const ScheduledItem {
        return self.items[self.wave_offsets[wave_idx]..self.wave_offsets[wave_idx + 1]];
    }

    pub fn deinit(self: *WavefrontPlan, a: Allocator) void {
        a.free(self.items);
        a.free(self.wave_offsets);
        self.* = undefined;
    }
};

/// Selects an exact spatial rung (`32`, `64`, or `128`), strictly refusing all other lengths.
pub fn selectExactRung(spatial: u32) EnvelopeError!Rung {
    return switch (spatial) {
        32 => .s32,
        64 => .s64,
        128 => .s128,
        else => error.OutsideEnvelope,
    };
}

/// Decomposes an exact multiple of 32 into descending exact rungs (`128`, `64`, `32`), refusing non-multiples.
pub fn planExactRungTiling(a: Allocator, total_spatial: u32) (EnvelopeError || Allocator.Error)![]Rung {
    if (total_spatial == 0 or total_spatial % 32 != 0) return error.OutsideEnvelope;
    var out: std.ArrayList(Rung) = .empty;
    errdefer out.deinit(a);
    var rem = total_spatial;
    while (rem >= 128) : (rem -= 128) try out.append(a, .s128);
    while (rem >= 64) : (rem -= 64) try out.append(a, .s64);
    while (rem >= 32) : (rem -= 32) try out.append(a, .s32);
    return out.toOwnedSlice(a);
}

fn refuse(out: ?*RefusalReason, why: RefusalReason) EnvelopeError {
    if (out) |dst| dst.* = why;
    return error.OutsideEnvelope;
}

/// Strictly validates a task against ABI, alignment, IO bind, surface byte, rung-presence, and digest rules.
pub fn validateTask(
    env: Envelope,
    abi: ane.AbiGeneration,
    set: *const RungProgramSet,
    spec: TaskSpec,
    refusal_out: ?*RefusalReason,
) EnvelopeError!RungBundle {
    if (@backingInt(abi) < @backingInt(env.min_abi) or @backingInt(abi) > @backingInt(env.max_abi)) {
        return refuse(refusal_out, .abi_outside_envelope);
    }
    if (set.abi != abi) return refuse(refusal_out, .abi_outside_envelope);
    if (spec.spatial == 0 or spec.channels == 0 or spec.surface_bytes == 0) {
        return refuse(refusal_out, .zero_dimension);
    }
    const rung = selectExactRung(spec.spatial) catch return refuse(refusal_out, .non_rung_spatial);
    if (env.channel_align == 0 or (spec.channels % env.channel_align) != 0) {
        return refuse(refusal_out, .unaligned_channels);
    }
    if (spec.channels > env.max_channels) return refuse(refusal_out, .channels_exceed_limit);
    if (spec.io_binds == 0 or spec.io_binds > env.max_io_binds) return refuse(refusal_out, .io_binds_exceed_limit);
    if (spec.surface_bytes > env.max_surface_bytes) return refuse(refusal_out, .surface_exceeds_limit);
    const bundle = set.forRung(rung) orelse return refuse(refusal_out, .missing_rung_program);
    if (bundle.io_binds > env.max_io_binds) return refuse(refusal_out, .io_binds_exceed_limit);
    if (bundle.surface_bytes > env.max_surface_bytes) return refuse(refusal_out, .surface_exceeds_limit);
    if (spec.expected_digest) |want| {
        if (!std.mem.eql(u8, &bundle.digest, &want)) return refuse(refusal_out, .digest_mismatch);
    }
    return bundle;
}

/// Builds a deterministic topological parallel_wavefront schedule across `device_count` ANE dies.
pub fn planWaves(
    a: Allocator,
    nodes: []const DagNode,
    device_count: u32,
    env: Envelope,
    abi: ane.AbiGeneration,
    set: *const RungProgramSet,
    refusal_out: ?*RefusalReason,
) ScheduleError!WavefrontPlan {
    if (device_count == 0 or device_count > max_wavefront_devices) return error.InvalidDeviceCount;
    const n = nodes.len;
    const bundles = try a.alloc(RungBundle, n);
    defer a.free(bundles);
    var id_to_idx: std.AutoHashMapUnmanaged(u32, usize) = .empty;
    defer id_to_idx.deinit(a);
    for (nodes, 0..) |node, i| {
        bundles[i] = try validateTask(env, abi, set, node.spec, refusal_out);
        const gop = try id_to_idx.getOrPut(a, node.id);
        if (gop.found_existing) return error.DuplicateNodeId;
        gop.value_ptr.* = i;
    }

    const indegree = try a.alloc(u32, n);
    defer a.free(indegree);
    @memset(indegree, 0);
    const adj = try a.alloc(std.ArrayList(usize), n);
    defer {
        for (adj) |*row| row.deinit(a);
        a.free(adj);
    }
    for (adj) |*row| row.* = .empty;

    for (nodes, 0..) |node, i| {
        for (node.deps) |dep_id| {
            const parent = id_to_idx.get(dep_id) orelse return error.UnknownDependency;
            try adj[parent].append(a, i);
            indegree[i] += 1;
        }
    }

    var ready: std.ArrayList(usize) = .empty;
    defer ready.deinit(a);
    for (0..n) |i| if (indegree[i] == 0) try ready.append(a, i);

    var items: std.ArrayList(ScheduledItem) = .empty;
    errdefer items.deinit(a);
    var offsets: std.ArrayList(usize) = .empty;
    errdefer offsets.deinit(a);
    try offsets.append(a, 0);

    var wave: u32 = 0;
    while (ready.items.len > 0) : (wave += 1) {
        const SortCtx = struct { nodes: []const DagNode };
        std.mem.sort(usize, ready.items, SortCtx{ .nodes = nodes }, struct {
            fn lt(ctx: SortCtx, lhs: usize, rhs: usize) bool {
                return ctx.nodes[lhs].id < ctx.nodes[rhs].id;
            }
        }.lt);
        var next_ready: std.ArrayList(usize) = .empty;
        defer next_ready.deinit(a);
        for (ready.items, 0..) |idx, lane| {
            const dev: u32 = @intCast(lane % device_count);
            try items.append(a, .{
                .node_index = idx,
                .node_id = nodes[idx].id,
                .wave = wave,
                .device_index = dev,
                .rung = bundles[idx].rung,
                .bundle = bundles[idx],
                .payload = nodes[idx].payload,
            });
            for (adj[idx].items) |child| {
                indegree[child] -= 1;
                if (indegree[child] == 0) try next_ready.append(a, child);
            }
        }
        try offsets.append(a, items.items.len);
        ready.clearRetainingCapacity();
        try ready.appendSlice(a, next_ready.items);
    }

    if (items.items.len != n) return error.CyclicDependency;
    const owned_items = try items.toOwnedSlice(a);
    errdefer a.free(owned_items);
    const owned_offsets = try offsets.toOwnedSlice(a);
    return .{
        .items = owned_items,
        .wave_offsets = owned_offsets,
        .device_count = device_count,
    };
}

/// Persistent worker-thread pool executing layered ANE wavefronts across 1..N devices with zero per-call spawn.
pub fn WavefrontExecutor(comptime Ctx: type) type {
    return struct {
        const Self = @This();
        pub const ExecFn = *const fn (ctx: Ctx, device_index: u32, item: ScheduledItem) anyerror!void;

        allocator: Allocator,
        io: std.Io,
        device_count: u32,
        ctx: Ctx,
        exec_fn: ExecFn,
        threads: []std.Thread,
        mutex: std.Io.Mutex = .init,
        work_cond: std.Io.Condition = .init,
        done_cond: std.Io.Condition = .init,
        stop: bool = false,
        epoch: u64 = 0,
        active_items: []const ScheduledItem = &.{},
        active_errors: []?anyerror = &.{},
        pending_workers: u32 = 0,
        spawn_count: u32 = 0,
        waves_executed: u64 = 0,
        runs_executed: u64 = 0,

        /// Spawns `device_count` persistent worker threads once; reuse across any number of `execute` calls.
        pub fn init(a: Allocator, io: std.Io, device_count: u32, ctx: Ctx, exec_fn: ExecFn) !*Self {
            if (device_count == 0 or device_count > max_wavefront_devices) return error.InvalidDeviceCount;
            const self = try a.create(Self);
            errdefer a.destroy(self);
            const threads = try a.alloc(std.Thread, device_count);
            errdefer a.free(threads);
            self.* = .{
                .allocator = a,
                .io = io,
                .device_count = device_count,
                .ctx = ctx,
                .exec_fn = exec_fn,
                .threads = threads,
            };
            var spawned: u32 = 0;
            errdefer {
                self.mutex.lockUncancelable(io);
                self.stop = true;
                self.work_cond.broadcast(io);
                self.mutex.unlock(io);
                for (self.threads[0..spawned]) |th| th.join();
            }
            for (0..device_count) |d| {
                self.threads[d] = try std.Thread.spawn(.{}, workerMain, .{ self, @as(u32, @intCast(d)) });
                spawned += 1;
            }
            self.spawn_count = spawned;
            return self;
        }

        pub fn deinit(self: *Self) void {
            self.mutex.lockUncancelable(self.io);
            self.stop = true;
            self.work_cond.broadcast(self.io);
            self.mutex.unlock(self.io);
            for (self.threads) |th| th.join();
            const a = self.allocator;
            a.free(self.threads);
            a.destroy(self);
        }

        /// Runs `plan` wave by wave across the persistent workers, propagating the lowest-index error on failure.
        pub fn execute(self: *Self, plan: *const WavefrontPlan) !void {
            if (plan.device_count > self.device_count) return error.InvalidDeviceCount;
            self.runs_executed += 1;
            for (0..plan.waveCount()) |w| {
                const slice = plan.waveSlice(w);
                if (slice.len == 0) continue;
                const errs = try self.allocator.alloc(?anyerror, slice.len);
                defer self.allocator.free(errs);
                @memset(errs, null);

                self.mutex.lockUncancelable(self.io);
                self.active_items = slice;
                self.active_errors = errs;
                self.pending_workers = self.device_count;
                self.epoch += 1;
                self.work_cond.broadcast(self.io);
                while (self.pending_workers > 0) self.done_cond.waitUncancelable(self.io, &self.mutex);
                self.active_items = &.{};
                self.active_errors = &.{};
                self.mutex.unlock(self.io);

                self.waves_executed += 1;
                for (errs) |maybe_err| if (maybe_err) |err| return err;
            }
        }

        fn workerMain(self: *Self, dev_idx: u32) void {
            var seen_epoch: u64 = 0;
            while (true) {
                self.mutex.lockUncancelable(self.io);
                while (!self.stop and self.epoch == seen_epoch) {
                    self.work_cond.waitUncancelable(self.io, &self.mutex);
                }
                if (self.stop) {
                    self.mutex.unlock(self.io);
                    return;
                }
                seen_epoch = self.epoch;
                const items = self.active_items;
                const errs = self.active_errors;
                self.mutex.unlock(self.io);

                for (items, 0..) |item, slot| {
                    if (item.device_index != dev_idx) continue;
                    self.exec_fn(self.ctx, dev_idx, item) catch |e| {
                        errs[slot] = e;
                    };
                }

                self.mutex.lockUncancelable(self.io);
                self.pending_workers -= 1;
                if (self.pending_workers == 0) self.done_cond.signal(self.io);
                self.mutex.unlock(self.io);
            }
        }
    };
}
