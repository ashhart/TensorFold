//! Unified-memory SSD routed-expert runtime: InclusiveCache, SlotSlab, io_uring reader, and indirect pointer tables.
const std = @import("std");
const quiet = @import("builtin").is_test;
const core = @import("core");
const espa = core.espa_expert_stream;
const config = @import("config.zig");
const pk = @import("pack.zig");
const reads = @import("pack_read.zig");
const plan = @import("plan.zig");
const ssd_pack = @import("ssd_expert_pack.zig");
const ssd_reader = @import("ssd_expert_reader.zig");

const Io = std.Io;
const log = std.log.scoped(.dsv41);

/// Canonical projection order inside a packed EXL3 row: gate (`w1`), up (`w3`), down (`w2`).
pub const proj_order = [_]usize{ 0, 2, 1 };

pub const RuntimeError = error{
    UnsupportedDevice,
    UnsupportedFormat,
    LayerNotInPack,
    PackPlanMismatch,
    PointerTableMissing,
    InsufficientTierCapacity,
    UnsupportedMode,
    UnexpectedReaderFormat,
};

/// Admission gate for unified-memory SSD routed-expert dispatch (GB10 `sm_121` ATS + EXL3 or release MXFP4).
pub fn admitDevice(sm: u32, ats_supported: bool, format: config.Format) RuntimeError!void {
    if (sm != 121 or !ats_supported) return error.UnsupportedDevice;
    switch (format) {
        .exl3, .release_fp8 => {},
        .oqh => return error.UnsupportedFormat,
    }
}

/// Minimum slab budget in bytes required to hold `slots` full routed-expert rows.
pub fn minBudgetBytes(slots: u32, stride_bytes: u64) u64 {
    return @as(u64, slots) *| stride_bytes;
}

pub const EnsureStats = struct {
    unique_routed: u32 = 0,
    hits: u32 = 0,
    misses: u32 = 0,
    evictions: u32 = 0,
    bytes_read: u64 = 0,
    dirty_layers: u32 = 0,
};

pub const CumulativeStats = struct {
    ensure_calls: u64 = 0,
    hits: u64 = 0,
    misses: u64 = 0,
    evictions: u64 = 0,
    bytes_read: u64 = 0,
};

/// Rank-local unified-memory SSD routed-expert residency runtime (zero hot-path allocations).
pub const Runtime = struct {
    allocator: std.mem.Allocator,
    reader: ssd_reader.Reader,
    slab: ssd_reader.SlotSlab,
    cache: espa.InclusiveCache,
    checkpoint_to_pack: std.AutoHashMapUnmanaged(u32, u16) = .empty,
    slot_owner: []?espa.ExpertId,
    tables: [][3][]u64,
    dirty_layers: []bool,
    pinned: []espa.ExpertId,
    pinned_len: usize = 0,
    scratch_seen: []bool,
    scratch_unique: []u16,
    scratch_tickets: []espa.TransferTicket,
    scratch_reads: []ssd_reader.SlotRead,
    stats: CumulativeStats = .{},

    /// Opens the rank's SSD expert pack from a filesystem path string.
    pub fn openPath(
        allocator: std.mem.Allocator,
        io: Io,
        dir_path: []const u8,
        rank: u32,
        world: u32,
        budget_bytes: u64,
        min_active_slots: u32,
        opts: ssd_reader.OpenOptions,
    ) !Runtime {
        var dir = try Io.Dir.cwd().openDir(io, dir_path, .{});
        defer dir.close(io);
        return open(allocator, io, dir, rank, world, budget_bytes, min_active_slots, opts);
    }

    /// Opens the rank's SSD expert pack, allocates the 4 KiB-aligned slot slab, and initializes `InclusiveCache`.
    pub fn open(
        allocator: std.mem.Allocator,
        io: Io,
        dir: Io.Dir,
        rank: u32,
        world: u32,
        budget_bytes: u64,
        min_active_slots: u32,
        opts: ssd_reader.OpenOptions,
    ) !Runtime {
        var reader = try ssd_reader.Reader.open(allocator, io, dir, rank, world, opts);
        errdefer reader.deinit();

        const lay = reader.layout();
        const table_count: usize = switch (lay.format) {
            .exl3 => if (lay.tensor_count == 3) 3 else return error.UnsupportedFormat,
            .mxfp4 => if (lay.tensor_count == 6) 1 else return error.UnsupportedFormat,
            else => return error.UnsupportedFormat,
        };

        const need_slots: u32 = if (min_active_slots > 0) min_active_slots else 1;
        const min_bytes = minBudgetBytes(need_slots, lay.stride_bytes);
        if (budget_bytes < min_bytes) {
            if (!quiet) {
                const gib: f64 = @as(f64, @floatFromInt(min_bytes)) / (1024.0 * 1024.0 * 1024.0);
                log.err(
                    "dsv41 ssd_experts: budget {d} B is below minimum {d} B ({d:.2} GiB for {d} active slots)",
                    .{ budget_bytes, min_bytes, gib, need_slots },
                );
            }
            return error.InsufficientTierCapacity;
        }
        const cache_cfg = try espa.CacheConfig.fromBudgets(
            lay.num_layers,
            lay.experts_per_layer,
            lay.stride_bytes,
            budget_bytes,
            budget_bytes,
            true,
        );
        if (min_active_slots > 0 and cache_cfg.gpu_slots < min_active_slots) {
            return error.InsufficientTierCapacity;
        }

        var cache = try espa.InclusiveCache.init(allocator, cache_cfg);
        errdefer cache.deinit();

        var slab = try ssd_reader.SlotSlab.initOwned(allocator, cache_cfg.gpu_slots, lay.stride_bytes);
        errdefer slab.deinit();

        var checkpoint_to_pack: std.AutoHashMapUnmanaged(u32, u16) = .empty;
        errdefer checkpoint_to_pack.deinit(allocator);
        try checkpoint_to_pack.ensureTotalCapacity(allocator, lay.num_layers);
        for (reader.loaded.layer_indices, 0..) |ckpt_layer, idx| {
            try checkpoint_to_pack.put(allocator, ckpt_layer, @intCast(idx));
        }

        const slot_owner = try allocator.alloc(?espa.ExpertId, cache_cfg.gpu_slots);
        errdefer allocator.free(slot_owner);
        @memset(slot_owner, null);

        const num_layers: usize = lay.num_layers;
        const epl: usize = lay.experts_per_layer;
        const tables = try allocator.alloc([3][]u64, num_layers);
        var built_layers: usize = 0;
        errdefer {
            for (tables[0..built_layers]) |row| {
                for (row) |slice| allocator.free(slice);
            }
            allocator.free(tables);
        }
        for (tables) |*row| {
            row.* = .{ &.{}, &.{}, &.{} };
            var built_proj: usize = 0;
            errdefer for (row[0..built_proj]) |slice| allocator.free(slice);
            for (0..table_count) |p| {
                row[p] = try allocator.alloc(u64, epl);
                @memset(row[p], 0);
                built_proj += 1;
            }
            built_layers += 1;
        }

        const dirty_layers = try allocator.alloc(bool, num_layers);
        errdefer allocator.free(dirty_layers);
        @memset(dirty_layers, false);

        const pinned = try allocator.alloc(espa.ExpertId, epl);
        errdefer allocator.free(pinned);

        const scratch_seen = try allocator.alloc(bool, epl);
        errdefer allocator.free(scratch_seen);
        @memset(scratch_seen, false);

        const scratch_unique = try allocator.alloc(u16, epl);
        errdefer allocator.free(scratch_unique);

        const scratch_tickets = try allocator.alloc(espa.TransferTicket, epl);
        errdefer allocator.free(scratch_tickets);

        const scratch_reads = try allocator.alloc(ssd_reader.SlotRead, epl);
        errdefer allocator.free(scratch_reads);

        return .{
            .allocator = allocator,
            .reader = reader,
            .slab = slab,
            .cache = cache,
            .checkpoint_to_pack = checkpoint_to_pack,
            .slot_owner = slot_owner,
            .tables = tables,
            .dirty_layers = dirty_layers,
            .pinned = pinned,
            .scratch_seen = scratch_seen,
            .scratch_unique = scratch_unique,
            .scratch_tickets = scratch_tickets,
            .scratch_reads = scratch_reads,
        };
    }

    pub fn deinit(self: *Runtime) void {
        self.allocator.free(self.scratch_reads);
        self.allocator.free(self.scratch_tickets);
        self.allocator.free(self.scratch_unique);
        self.allocator.free(self.scratch_seen);
        self.allocator.free(self.pinned);
        self.allocator.free(self.dirty_layers);
        for (self.tables) |row| {
            for (row) |slice| self.allocator.free(slice);
        }
        self.allocator.free(self.tables);
        self.allocator.free(self.slot_owner);
        self.checkpoint_to_pack.deinit(self.allocator);
        self.slab.deinit();
        self.cache.deinit();
        self.reader.deinit();
        self.* = undefined;
    }

    pub fn hasLayer(self: *const Runtime, checkpoint_layer: u32) bool {
        return self.checkpoint_to_pack.contains(checkpoint_layer);
    }

    pub fn slotCount(self: *const Runtime) u32 {
        return self.cache.config.gpu_slots;
    }

    pub fn weightFormat(self: *const Runtime) espa.WeightFormat {
        return self.reader.layout().format;
    }

    pub fn tableCount(self: *const Runtime) usize {
        return if (self.weightFormat() == .mxfp4) 1 else 3;
    }

    /// Validates that the open SSD pack matches `pl`'s rank, world, layer geometry, and per-tensor byte lengths.
    pub fn validateAgainstPlan(self: *const Runtime, pl: *const plan.Plan) RuntimeError!void {
        if (pl.rank != self.reader.loaded.rank or pl.world != self.reader.loaded.world) {
            return error.PackPlanMismatch;
        }
        const lay = self.reader.layout();
        const epl: usize = lay.experts_per_layer;

        for (self.reader.loaded.layer_indices, 0..) |ckpt_layer, li| {
            const lp = for (pl.layers) |*l| {
                if (l.index == ckpt_layer) break l;
            } else return error.PackPlanMismatch;
            if (lay.format == .exl3) {
                const meta = self.reader.loaded.exl3_meta orelse return error.PackPlanMismatch;
                for (proj_order, 0..) |pi, slot| {
                    const ex = switch (lp.experts[pi].form) {
                        .exl3 => |x| x,
                        else => return error.UnsupportedFormat,
                    };
                    if (ex.parts.len != epl) return error.PackPlanMismatch;
                    for (ex.parts, 0..) |part, e| {
                        const flat = lay.flatIndex(.{ .layer = @intCast(li), .expert = @intCast(e) }) catch {
                            return error.PackPlanMismatch;
                        };
                        const m = meta[flat][slot];
                        const want_k2: u16 = @intCast(part.group.k2());
                        const want_len: u64 = part.trellis.bytes();
                        if (m.k2 != want_k2 or m.byte_len != want_len) return error.PackPlanMismatch;
                        if (want_len > lay.tensor_spans[slot].byte_len) return error.PackPlanMismatch;
                    }
                }
            } else {
                for (proj_order, 0..) |pi, slot| {
                    const m = switch (lp.experts[pi].form) {
                        .mxfp4 => |x| x,
                        else => return error.UnsupportedFormat,
                    };
                    if (m.ids.len != epl) return error.PackPlanMismatch;
                    const one = @as(u64, m.rows.len) * m.cols.len;
                    if (lay.tensor_spans[slot * 2].byte_len != one / 2) return error.PackPlanMismatch;
                    if (lay.tensor_spans[slot * 2 + 1].byte_len != one / 32) return error.PackPlanMismatch;
                }
            }
        }
    }

    /// Spot-checks first and last packed rows against source checkpoint bytes via manifest SHA-256 digests.
    pub fn verifyCheckpointAnchors(self: *const Runtime, io: Io, pack: *const pk.Pack, pl: *const plan.Plan) !void {
        const lay = self.reader.layout();
        if (lay.num_layers == 0 or lay.experts_per_layer == 0) return error.PackPlanMismatch;
        const row_buf = try self.allocator.alloc(u8, @intCast(lay.stride_bytes));
        defer self.allocator.free(row_buf);
        var bufs: [6][]u8 = @splat(&.{});
        defer for (bufs) |b| if (b.len != 0) self.allocator.free(b);
        for (0..lay.tensor_count) |i| bufs[i] = try self.allocator.alloc(u8, @intCast(lay.tensor_spans[i].byte_len));
        var scratch: reads.Scratch = .{};
        defer scratch.deinit(self.allocator);

        const first: espa.ExpertId = .{ .layer = 0, .expert = 0 };
        const last: espa.ExpertId = .{ .layer = lay.num_layers - 1, .expert = lay.experts_per_layer - 1 };
        const anchors = [_]espa.ExpertId{ first, last };
        const count: usize = if (first.layer == last.layer and first.expert == last.expert) 1 else 2;
        for (anchors[0..count]) |id| {
            const ckpt_layer = self.reader.loaded.layer_indices[id.layer];
            const lp = for (pl.layers) |*l| {
                if (l.index == ckpt_layer) break l;
            } else return error.PackPlanMismatch;
            if (lay.format == .exl3) {
                const slices = try ssd_pack.readExl3Expert(self.allocator, io, pack, lp, id.expert, bufs[0..3], &scratch);
                _ = try lay.packRowPadded(row_buf, &slices);
            } else {
                const slices = try ssd_pack.readMxfp4Expert(self.allocator, io, pack, lp, id.expert, &bufs);
                _ = try lay.packRow(row_buf, &slices);
            }
            self.reader.loaded.pack_manifest.verifyExpertRow(id, row_buf) catch return error.PackPlanMismatch;
        }
    }

    /// Releases all currently pinned GPU slots; caller must synchronize the GPU stream first.
    pub fn releasePinned(self: *Runtime) !void {
        for (self.pinned[0..self.pinned_len]) |id| {
            try self.cache.unpinGpu(id);
        }
        self.pinned_len = 0;
    }

    /// Computes ATS pointers inside `slab` for `slot`: 3 trellis ptrs (EXL3) or row base in `[0]` (MXFP4).
    pub fn slotPointers(self: *const Runtime, slot: u32) [3]u64 {
        const lay = self.reader.layout();
        const base_addr = @intFromPtr(self.slab.base) + @as(u64, slot) * @as(u64, self.slab.stride_bytes);
        if (lay.format == .mxfp4) return .{ base_addr, 0, 0 };
        return .{
            base_addr + lay.tensor_spans[0].offset,
            base_addr + lay.tensor_spans[1].offset,
            base_addr + lay.tensor_spans[2].offset,
        };
    }

    /// Ensures routed experts in `raw_ids` for `checkpoint_layer` are resident and pinned (caller syncs stream first).
    pub fn ensureLayer(
        self: *Runtime,
        checkpoint_layer: u32,
        raw_ids: []const i32,
        writer: anytype,
    ) !EnsureStats {
        const pack_layer = self.checkpoint_to_pack.get(checkpoint_layer) orelse return .{};
        const lay = self.reader.layout();
        const epl_i32: i32 = @intCast(lay.experts_per_layer);

        // Deduplicate valid routed expert IDs (ignoring shared expert `== E` and negative/dropped sentinels).
        var unique_len: usize = 0;
        for (raw_ids) |raw| {
            if (raw < 0 or raw >= epl_i32) continue;
            const e: u16 = @intCast(raw);
            if (self.scratch_seen[e]) continue;
            self.scratch_seen[e] = true;
            self.scratch_unique[unique_len] = e;
            unique_len += 1;
        }
        for (self.scratch_unique[0..unique_len]) |e| self.scratch_seen[e] = false;

        if (unique_len > self.cache.config.gpu_slots) return error.InsufficientTierCapacity;

        try self.releasePinned();
        @memset(self.dirty_layers, false);

        var stats: EnsureStats = .{ .unique_routed = @intCast(unique_len) };
        var miss_count: usize = 0;

        // Pass 1: touch and pin all already-resident hits first so misses in this layer cannot evict them.
        for (self.scratch_unique[0..unique_len]) |e| {
            const id: espa.ExpertId = .{ .layer = pack_layer, .expert = e };
            if ((try self.cache.gpuSlotOf(id)) != null) {
                _ = try self.cache.touchGpu(id);
                _ = try self.cache.pinGpu(id);
                self.pinned[self.pinned_len] = id;
                self.pinned_len += 1;
                stats.hits += 1;
            }
        }

        // Pass 2: reserve slots for misses, clearing evicted experts' pointer tables to 0.
        var tickets_open: usize = 0;
        errdefer {
            for (self.scratch_tickets[0..tickets_open]) |t| {
                self.cache.abortSsdLoad(t) catch {};
            }
            self.releasePinned() catch {};
        }

        for (self.scratch_unique[0..unique_len]) |e| {
            const id: espa.ExpertId = .{ .layer = pack_layer, .expert = e };
            if ((try self.cache.gpuSlotOf(id)) != null) continue;
            const ticket = try self.cache.beginSsdLoad(id);
            if (self.slot_owner[ticket.gpu_slot]) |old_id| {
                for (0..self.tableCount()) |p| self.tables[old_id.layer][p][old_id.expert] = 0;
                self.dirty_layers[old_id.layer] = true;
                self.slot_owner[ticket.gpu_slot] = null;
                stats.evictions += 1;
            }
            self.scratch_tickets[tickets_open] = ticket;
            self.scratch_reads[tickets_open] = .{ .expert = id, .slot = ticket.gpu_slot };
            tickets_open += 1;
            miss_count += 1;
        }

        // Pass 3: batched io_uring/O_DIRECT read of all misses directly into the 4 KiB-aligned unified slab.
        if (miss_count > 0) {
            try self.reader.readBatchIntoSlab(&self.slab, self.scratch_reads[0..miss_count]);
            stats.misses = @intCast(miss_count);
            stats.bytes_read = @as(u64, miss_count) * lay.stride_bytes;

            const committed = tickets_open;
            tickets_open = 0;
            for (self.scratch_tickets[0..committed]) |ticket| {
                try self.cache.completeSsdLoad(ticket);
                _ = try self.cache.pinGpu(ticket.id);
                self.pinned[self.pinned_len] = ticket.id;
                self.pinned_len += 1;
                self.slot_owner[ticket.gpu_slot] = ticket.id;
                const ptrs = self.slotPointers(ticket.gpu_slot);
                for (0..self.tableCount()) |p| self.tables[pack_layer][p][ticket.id.expert] = ptrs[p];
                self.dirty_layers[pack_layer] = true;
            }
        }

        // Pass 4: upload only dirty layers' routed pointer tables (`0..E`, preserving shared expert `[E]`).
        for (self.dirty_layers, 0..) |dirty, li| {
            if (!dirty) continue;
            try writer.uploadLayer(
                self.reader.loaded.layer_indices[li],
                .{ self.tables[li][0], self.tables[li][1], self.tables[li][2] },
            );
            stats.dirty_layers += 1;
        }

        self.stats.ensure_calls += 1;
        self.stats.hits += stats.hits;
        self.stats.misses += stats.misses;
        self.stats.evictions += stats.evictions;
        self.stats.bytes_read += stats.bytes_read;
        return stats;
    }

    pub fn layerPointers(self: *const Runtime, checkpoint_layer: u32) ?[3][]const u64 {
        const li = self.checkpoint_to_pack.get(checkpoint_layer) orelse return null;
        return .{ self.tables[li][0], self.tables[li][1], self.tables[li][2] };
    }
};
