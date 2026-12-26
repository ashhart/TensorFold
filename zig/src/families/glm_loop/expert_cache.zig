//! Zero-copy mmap pinned loop-layer + multi-slab GPU LRU routed-expert cache for GLM-5.4.
const std = @import("std");
const builtin = @import("builtin");
const mtl = @import("metal");
const cfg = @import("config.zig");
const sh = @import("shards.zig");
pub const max_slabs: usize = 8;
const slot_align: usize = 64;
fn alignUp(v: usize, a: usize) usize {
    return (v + a - 1) & ~(a - 1);
}
fn hostRamBytes(fallback: u64) u64 {
    if (builtin.os.tag == .macos) {
        var ram: u64 = 0;
        var len: usize = @sizeOf(u64);
        if (std.c.sysctlbyname("hw.memsize", &ram, &len, null, 0) == 0 and ram > 0) return ram;
    }
    return fallback;
}
pub const ExpertLayout = struct {
    quant: cfg.QuantKind,
    hidden: u32,
    inter: u32,
    gate_w_off: u32,
    gate_s_off: u32,
    up_w_off: u32,
    up_s_off: u32,
    down_w_off: u32,
    down_s_off: u32,
    slot_bytes: u32,
    pub fn init(c: *const cfg.Config) !ExpertLayout {
        const h: usize = c.hidden;
        const inter: usize = c.moe_inter;
        if (c.quant == .mxfp8) {
            const w_bytes = inter * h;
            const s_gu = inter * (h / 32);
            const s_dn = h * (inter / 32);
            var cur: usize = 0;
            const gw = cur;
            cur = alignUp(cur + w_bytes, slot_align);
            const gs = cur;
            cur = alignUp(cur + s_gu, slot_align);
            const uw = cur;
            cur = alignUp(cur + w_bytes, slot_align);
            const us = cur;
            cur = alignUp(cur + s_gu, slot_align);
            const dw = cur;
            cur = alignUp(cur + w_bytes, slot_align);
            const ds = cur;
            cur = alignUp(cur + s_dn, slot_align);
            return .{
                .quant = .mxfp8,
                .hidden = c.hidden,
                .inter = c.moe_inter,
                .gate_w_off = std.math.cast(u32, gw) orelse return error.Overflow,
                .gate_s_off = std.math.cast(u32, gs) orelse return error.Overflow,
                .up_w_off = std.math.cast(u32, uw) orelse return error.Overflow,
                .up_s_off = std.math.cast(u32, us) orelse return error.Overflow,
                .down_w_off = std.math.cast(u32, dw) orelse return error.Overflow,
                .down_s_off = std.math.cast(u32, ds) orelse return error.Overflow,
                .slot_bytes = std.math.cast(u32, cur) orelse return error.Overflow,
            };
        }
        const w_bytes = inter * h * 2;
        var cur: usize = 0;
        const gw = cur;
        cur = alignUp(cur + w_bytes, slot_align);
        const uw = cur;
        cur = alignUp(cur + w_bytes, slot_align);
        const dw = cur;
        cur = alignUp(cur + w_bytes, slot_align);
        return .{
            .quant = .bf16,
            .hidden = c.hidden,
            .inter = c.moe_inter,
            .gate_w_off = std.math.cast(u32, gw) orelse return error.Overflow,
            .gate_s_off = 0,
            .up_w_off = std.math.cast(u32, uw) orelse return error.Overflow,
            .up_s_off = 0,
            .down_w_off = std.math.cast(u32, dw) orelse return error.Overflow,
            .down_s_off = 0,
            .slot_bytes = std.math.cast(u32, cur) orelse return error.Overflow,
        };
    }
    pub fn layerBytes(self: ExpertLayout, experts: u32) u64 {
        return @as(u64, self.slot_bytes) * @as(u64, experts);
    }
};
pub const ExpertLoc = struct {
    gate_w: sh.TensorLoc,
    gate_s: ?sh.TensorLoc = null,
    up_w: sh.TensorLoc,
    up_s: ?sh.TensorLoc = null,
    down_w: sh.TensorLoc,
    down_s: ?sh.TensorLoc = null,
};
pub const MoeJob = extern struct {
    pair_offset: u32 = 0,
    count: u32 = 0,
    slab_gw_uw: u32 = 0,
    slab_dw: u32 = 0,
    gate_w_off: u64 = 0,
    gate_s_off: u64 = 0,
    up_w_off: u64 = 0,
    up_s_off: u64 = 0,
    down_w_off: u64 = 0,
    down_s_off: u64 = 0,
};
/// Pure host LRU planner (tested without Metal device).
pub const LruTable = struct {
    gpa: std.mem.Allocator,
    num_slots: u32,
    slots_per_slab: u32,
    head: i32 = -1,
    tail: i32 = -1,
    prev: []i32,
    next: []i32,
    owner_layer: []i16,
    owner_expert: []i16,
    in_use: []bool,
    map: []i32,
    hits: u64 = 0,
    misses: u64 = 0,

    pub fn init(gpa: std.mem.Allocator, num_slots: u32, slots_per_slab: u32) !LruTable {
        if (num_slots == 0 or slots_per_slab == 0) return error.InvalidCacheSlots;
        const prev = try gpa.alloc(i32, num_slots);
        errdefer gpa.free(prev);
        const next = try gpa.alloc(i32, num_slots);
        errdefer gpa.free(next);
        const ol = try gpa.alloc(i16, num_slots);
        errdefer gpa.free(ol);
        const oe = try gpa.alloc(i16, num_slots);
        errdefer gpa.free(oe);
        const iu = try gpa.alloc(bool, num_slots);
        errdefer gpa.free(iu);
        const map = try gpa.alloc(i32, cfg.max_physical_layers * cfg.max_experts);
        errdefer gpa.free(map);

        for (0..num_slots) |i| {
            prev[i] = if (i == 0) -1 else @as(i32, @intCast(i - 1));
            next[i] = if (i + 1 == num_slots) -1 else @as(i32, @intCast(i + 1));
        }
        @memset(ol, -1);
        @memset(oe, -1);
        @memset(iu, false);
        @memset(map, -1);
        return .{
            .gpa = gpa,
            .num_slots = num_slots,
            .slots_per_slab = slots_per_slab,
            .head = 0,
            .tail = @as(i32, @intCast(num_slots - 1)),
            .prev = prev,
            .next = next,
            .owner_layer = ol,
            .owner_expert = oe,
            .in_use = iu,
            .map = map,
        };
    }
    pub fn deinit(self: *LruTable) void {
        self.gpa.free(self.map);
        self.gpa.free(self.in_use);
        self.gpa.free(self.owner_expert);
        self.gpa.free(self.owner_layer);
        self.gpa.free(self.next);
        self.gpa.free(self.prev);
    }
    fn moveToHead(self: *LruTable, slot: i32) void {
        if (self.head == slot) return;
        const s: usize = @intCast(slot);
        const p = self.prev[s];
        const n = self.next[s];
        if (p >= 0) self.next[@intCast(p)] = n;
        if (n >= 0) self.prev[@intCast(n)] = p else self.tail = p;
        self.prev[s] = -1;
        self.next[s] = self.head;
        if (self.head >= 0) self.prev[@intCast(self.head)] = slot;
        self.head = slot;
        if (self.tail < 0) self.tail = slot;
    }
    pub const Miss = struct { expert: u32, slot: u32 };
    pub fn prepareBatch(
        self: *LruTable,
        layer: u32,
        unique_experts: []const u32,
        out_slots: []u32,
        misses_out: []Miss,
    ) !usize {
        if (unique_experts.len > self.num_slots) return error.BatchExceedsCache;
        const base = @as(usize, layer) * cfg.max_experts;
        var pinned_slots: [cfg.max_experts]u32 = undefined;
        var n_pinned: usize = 0;
        for (unique_experts, 0..) |e, i| {
            const slot = self.map[base + e];
            if (slot >= 0) {
                const su: u32 = @intCast(slot);
                self.in_use[su] = true;
                self.moveToHead(slot);
                out_slots[i] = su;
                pinned_slots[n_pinned] = su;
                n_pinned += 1;
                self.hits += 1;
            } else {
                out_slots[i] = std.math.maxInt(u32);
            }
        }
        defer for (pinned_slots[0..n_pinned]) |su| {
            self.in_use[su] = false;
        };
        var n_misses: usize = 0;
        for (unique_experts, 0..) |e, i| {
            if (out_slots[i] != std.math.maxInt(u32)) continue;
            var cur = self.tail;
            while (cur >= 0 and self.in_use[@intCast(cur)]) cur = self.prev[@intCast(cur)];
            if (cur < 0) return error.CacheExhausted;
            const s: u32 = @intCast(cur);
            if (self.owner_layer[s] >= 0) {
                const old_l: usize = @intCast(self.owner_layer[s]);
                const old_e: usize = @intCast(self.owner_expert[s]);
                self.map[old_l * cfg.max_experts + old_e] = -1;
            }
            self.owner_layer[s] = @intCast(layer);
            self.owner_expert[s] = @intCast(e);
            self.map[base + e] = cur;
            self.in_use[s] = true;
            self.moveToHead(cur);
            out_slots[i] = s;
            pinned_slots[n_pinned] = s;
            n_pinned += 1;
            misses_out[n_misses] = .{ .expert = e, .slot = s };
            n_misses += 1;
            self.misses += 1;
        }
        return n_misses;
    }
};
pub const PinnedLayer = struct {
    bufs: [max_slabs]?mtl.Buffer = @splat(null),
    count: u8 = 0,
    jobs: []MoeJob = &.{},
    jobs_buf: ?mtl.Buffer = null,
};
pub const ExpertCache = struct {
    gpa: std.mem.Allocator,
    c: cfg.Config,
    layout: ExpertLayout,
    shards: *sh.Shards,
    locs: [cfg.max_physical_layers][]ExpertLoc = @splat(&.{}),
    pinned: [cfg.max_physical_layers]PinnedLayer = @splat(.{}),
    slabs: [max_slabs]?mtl.Buffer = @splat(null),
    slab_count: u32 = 0,
    lru: ?LruTable = null,
    total_gpu_bytes: u64 = 0,
    mmap_pinned_bytes: u64 = 0,
    pinned_layers_count: u32 = 0,
    bytes_streamed: u64 = 0,
    ep_owned: [cfg.max_physical_layers]std.StaticBitSet(cfg.max_experts) = @splat(.empty),
    cross_buf: ?mtl.Buffer = null,
    fn failFree(gpa: std.mem.Allocator, jobs: []MoeJob) bool {
        gpa.free(jobs);
        return false;
    }
    pub fn findOrAddShard(list: *[max_slabs]u16, count: *usize, fidx: u16) ?u8 {
        for (0..count.*) |i| if (list[i] == fidx) return @intCast(i);
        if (count.* >= max_slabs) return null;
        const idx: u8 = @intCast(count.*);
        list[count.*] = fidx;
        count.* += 1;
        return idx;
    }
    fn tryPinMmapLayer(self: *ExpertCache, device: mtl.Device, layer: u32) !bool {
        const arr = self.locs[layer];
        var shard_ids: [max_slabs]u16 = undefined;
        var n_shards: usize = 0;
        const jobs = try self.gpa.alloc(MoeJob, arr.len);
        errdefer self.gpa.free(jobs);

        for (arr, 0..) |loc, e| {
            if (self.c.quant == .bf16) {
                if ((loc.gate_w.file_offset | loc.up_w.file_offset | loc.down_w.file_offset) & 1 != 0) {
                    self.gpa.free(jobs);
                    return false;
                }
            }
            const sgw = findOrAddShard(&shard_ids, &n_shards, loc.gate_w.file_idx) orelse return failFree(self.gpa, jobs);
            const suw = findOrAddShard(&shard_ids, &n_shards, loc.up_w.file_idx) orelse return failFree(self.gpa, jobs);
            const sdw = findOrAddShard(&shard_ids, &n_shards, loc.down_w.file_idx) orelse return failFree(self.gpa, jobs);
            const sgs: u8 = if (loc.gate_s) |t| (findOrAddShard(&shard_ids, &n_shards, t.file_idx) orelse return failFree(self.gpa, jobs)) else 0;
            const sus: u8 = if (loc.up_s) |t| (findOrAddShard(&shard_ids, &n_shards, t.file_idx) orelse return failFree(self.gpa, jobs)) else 0;
            const sds: u8 = if (loc.down_s) |t| (findOrAddShard(&shard_ids, &n_shards, t.file_idx) orelse return failFree(self.gpa, jobs)) else 0;
            jobs[e] = .{
                .slab_gw_uw = @as(u32, sgw) | (@as(u32, sgs) << 8) | (@as(u32, suw) << 16) | (@as(u32, sus) << 24),
                .slab_dw = @as(u32, sdw) | (@as(u32, sds) << 8),
                .gate_w_off = loc.gate_w.file_offset,
                .gate_s_off = if (loc.gate_s) |t| t.file_offset else 0,
                .up_w_off = loc.up_w.file_offset,
                .up_s_off = if (loc.up_s) |t| t.file_offset else 0,
                .down_w_off = loc.down_w.file_offset,
                .down_s_off = if (loc.down_s) |t| t.file_offset else 0,
            };
        }
        const jb = try device.buffer(jobs.len * @sizeOf(MoeJob), mtl.ResourceOptions.shared);
        errdefer jb.deinit();
        @memcpy(jb.contents()[0 .. jobs.len * @sizeOf(MoeJob)], std.mem.sliceAsBytes(jobs));
        var pl: PinnedLayer = .{ .count = @intCast(n_shards), .jobs = jobs, .jobs_buf = jb };
        for (0..n_shards) |i| pl.bufs[i] = try self.shards.ensureMapped(device, shard_ids[i]);
        self.pinned[layer] = pl;
        self.pinned_layers_count += 1;
        return true;
    }
    pub const LayerRange = struct { lo: u32 = 0, hi: u32 = cfg.max_physical_layers };
    pub fn init(gpa: std.mem.Allocator, device: mtl.Device, shards: *sh.Shards, c: cfg.Config, lru_budget_bytes: u64) !ExpertCache {
        return initRange(gpa, device, shards, c, lru_budget_bytes, .{});
    }
    pub fn initRange(
        gpa: std.mem.Allocator,
        device: mtl.Device,
        shards: *sh.Shards,
        c: cfg.Config,
        lru_budget_bytes: u64,
        range: LayerRange,
    ) !ExpertCache {
        const layout = try ExpertLayout.init(&c);
        var ec: ExpertCache = .{ .gpa = gpa, .c = c, .layout = layout, .shards = shards };
        errdefer ec.deinit();

        const pfx = if (c.multimodal) "model.language_model.layers" else "model.layers";
        var max_l: u32 = c.layers;
        if (c.mtp > 0 and range.hi > c.layers) {
            var pb: [256]u8 = undefined;
            const probe = try std.fmt.bufPrint(&pb, "{s}.{d}.mlp.experts.0.gate_proj.weight", .{ pfx, c.layers });
            if (shards.lookup(probe) != null) max_l = c.layers + 1;
        }
        const lo: u32 = @max(c.dense_layers, range.lo);
        const hi: u32 = @min(max_l, range.hi);
        if (lo >= hi) return ec;
        const w_dt: @import("core_bridge").safetensors.DType = if (c.quant == .mxfp8) .f8_e4m3 else .bf16;
        for (lo..hi) |l_us| {
            const l: u32 = @intCast(l_us);
            const arr = try gpa.alloc(ExpertLoc, c.experts);
            ec.locs[l] = arr;
            var nb: [256]u8 = undefined;
            for (0..c.experts) |e| {
                const gw = try shards.get(try std.fmt.bufPrint(&nb, "{s}.{d}.mlp.experts.{d}.gate_proj.weight", .{ pfx, l, e }), w_dt, &.{ c.moe_inter, c.hidden });
                const uw = try shards.get(try std.fmt.bufPrint(&nb, "{s}.{d}.mlp.experts.{d}.up_proj.weight", .{ pfx, l, e }), w_dt, &.{ c.moe_inter, c.hidden });
                const dw = try shards.get(try std.fmt.bufPrint(&nb, "{s}.{d}.mlp.experts.{d}.down_proj.weight", .{ pfx, l, e }), w_dt, &.{ c.hidden, c.moe_inter });
                var loc: ExpertLoc = .{ .gate_w = gw, .up_w = uw, .down_w = dw };
                if (c.quant == .mxfp8) {
                    loc.gate_s = try shards.get(try std.fmt.bufPrint(&nb, "{s}.{d}.mlp.experts.{d}.gate_proj.weight_scale_inv", .{ pfx, l, e }), .u8, &.{ c.moe_inter, c.hidden / 32 });
                    loc.up_s = try shards.get(try std.fmt.bufPrint(&nb, "{s}.{d}.mlp.experts.{d}.up_proj.weight_scale_inv", .{ pfx, l, e }), .u8, &.{ c.moe_inter, c.hidden / 32 });
                    loc.down_s = try shards.get(try std.fmt.bufPrint(&nb, "{s}.{d}.mlp.experts.{d}.down_proj.weight_scale_inv", .{ pfx, l, e }), .u8, &.{ c.hidden, c.moe_inter / 32 });
                }
                arr[e] = loc;
            }
        }
        const lb = layout.layerBytes(c.experts);
        const total_moe_layers = hi - lo;
        const ram = hostRamBytes(device.maxWorkingSet());
        const min_lru_bytes: u64 = @as(u64, c.experts) * @as(u64, layout.slot_bytes);
        const tiny_test_mode = (lru_budget_bytes > 0) and (lru_budget_bytes < (@as(u64, 1) << 30)) and (lb * total_moe_layers > lru_budget_bytes);
        const is_split_rank = (range.lo > 0 or range.hi < c.layers);
        const mmap_cap: u64 = if (tiny_test_mode) lru_budget_bytes -| min_lru_bytes else if (is_split_rank) (ram * 80) / 100 else (ram * 55) / 100;
        // Zero-copy mmap pin all owned MoE layers if they fit, otherwise pin loop_layers first.
        var pinned_bytes: u64 = 0;
        if (!tiny_test_mode and lb * total_moe_layers <= mmap_cap) {
            for (lo..hi) |l| {
                if (try ec.tryPinMmapLayer(device, @intCast(l))) pinned_bytes += lb;
            }
        } else {
            const loop_lo = @max(lo, c.loop_prelude_layers);
            const loop_hi = @min(hi, c.firstLoopEnd());
            for (loop_lo..loop_hi) |l| {
                if (pinned_bytes + lb > mmap_cap) break;
                if (try ec.tryPinMmapLayer(device, @intCast(l))) pinned_bytes += lb;
            }
        }
        ec.mmap_pinned_bytes = pinned_bytes;

        const unpinned_layers = total_moe_layers - ec.pinned_layers_count;
        if (unpinned_layers > 0) {
            const avail_lru = if (tiny_test_mode) lru_budget_bytes -| pinned_bytes else lru_budget_bytes;
            const max_slots_fit: u64 = avail_lru / @as(u64, layout.slot_bytes);
            if (max_slots_fit < @max(@as(u64, c.experts), 1)) return error.InsufficientExpertCacheBudget;

            const total_slots_u64 = @min(max_slots_fit, @as(u64, unpinned_layers) * @as(u64, c.experts));
            const max_slab_bytes: u64 = @min(device.maxBufferLength(), @as(u64, 48) << 30);
            const per_slab_cap: u64 = @max(1, max_slab_bytes / @as(u64, layout.slot_bytes));
            const slabs_needed: u32 = @intCast(@min(@as(u64, max_slabs), (total_slots_u64 + per_slab_cap - 1) / per_slab_cap));
            const slots_per_slab: u32 = @intCast(@min(per_slab_cap, (total_slots_u64 + slabs_needed - 1) / slabs_needed));
            const actual_slots: u32 = @intCast(@min(total_slots_u64, @as(u64, slabs_needed) * @as(u64, slots_per_slab)));
            var rem_slots = actual_slots;
            var lru_bytes: u64 = 0;
            for (0..slabs_needed) |si| {
                const take = @min(rem_slots, slots_per_slab);
                const bytes = @as(usize, take) * @as(usize, layout.slot_bytes);
                ec.slabs[si] = try device.buffer(bytes, mtl.ResourceOptions.shared);
                lru_bytes += bytes;
                rem_slots -= take;
                ec.slab_count += 1;
            }
            ec.total_gpu_bytes = lru_bytes;
            ec.lru = try LruTable.init(gpa, actual_slots, slots_per_slab);
        }
        return ec;
    }
    pub fn deinit(self: *ExpertCache) void {
        if (self.cross_buf) |b| b.deinit();
        if (self.lru) |*l| l.deinit();
        for (&self.slabs) |*b| if (b.*) |buf| {
            buf.deinit();
            b.* = null;
        };
        for (&self.pinned) |*pl| {
            if (pl.jobs_buf) |b| b.deinit();
            if (pl.jobs.len > 0) self.gpa.free(pl.jobs);
            pl.* = .{};
        }
        for (&self.locs) |*arr| if (arr.len > 0) {
            self.gpa.free(arr.*);
            arr.* = &.{};
        };
    }
    pub fn loadExpertInto(self: *const ExpertCache, loc: ExpertLoc, dst_base: [*]u8) !void {
        const lay = self.layout;
        const w_len: usize = @intCast(loc.gate_w.byte_len);
        try self.shards.readExact(loc.gate_w, dst_base[lay.gate_w_off .. lay.gate_w_off + w_len]);
        try self.shards.readExact(loc.up_w, dst_base[lay.up_w_off .. lay.up_w_off + w_len]);
        try self.shards.readExact(loc.down_w, dst_base[lay.down_w_off .. lay.down_w_off + w_len]);
        if (lay.quant == .mxfp8) {
            const sg_len: usize = @intCast(loc.gate_s.?.byte_len);
            const sd_len: usize = @intCast(loc.down_s.?.byte_len);
            try self.shards.readExact(loc.gate_s.?, dst_base[lay.gate_s_off .. lay.gate_s_off + sg_len]);
            try self.shards.readExact(loc.up_s.?, dst_base[lay.up_s_off .. lay.up_s_off + sg_len]);
            try self.shards.readExact(loc.down_s.?, dst_base[lay.down_s_off .. lay.down_s_off + sd_len]);
        }
    }
    pub fn isPinned(self: *const ExpertCache, layer: u32) bool {
        return self.pinned[layer].count > 0;
    }
    pub fn pinnedJobsBuf(self: *const ExpertCache, layer: u32) ?mtl.Buffer {
        return self.pinned[layer].jobs_buf;
    }
    /// Ensure routed experts are GPU-resident and populate grouped jobs + pairs for Metal dispatch.
    pub fn prepareLayerJobs(
        self: *ExpertCache,
        layer: u32,
        pick: []const u32,
        rows: u32,
        jobs_out: []MoeJob,
        pairs_out: []u32,
    ) !u32 {
        const topk = self.c.topk;
        const total_pairs = @as(usize, rows) * @as(usize, topk);
        var counts: [cfg.max_experts]u32 = @splat(0);
        var unique_e: [cfg.max_experts]u32 = undefined;
        var nu: usize = 0;
        for (pick[0..total_pairs]) |e| {
            if (e >= self.c.experts) return error.InvalidExpertId;
            if (counts[e] == 0) {
                unique_e[nu] = e;
                nu += 1;
            }
            counts[e] += 1;
        }
        var offsets: [cfg.max_experts]u32 = undefined;
        var cur: u32 = 0;
        if (self.pinned[layer].count > 0) {
            const tmpl = self.pinned[layer].jobs;
            for (unique_e[0..nu], 0..) |e, ji| {
                offsets[e] = cur;
                var job = tmpl[e];
                job.pair_offset = cur;
                job.count = counts[e];
                jobs_out[ji] = job;
                cur += counts[e];
            }
        } else {
            const lru = &(self.lru orelse return error.MissingLruCache);
            var out_slots: [cfg.max_experts]u32 = undefined;
            var misses: [cfg.max_experts]LruTable.Miss = undefined;
            const n_miss = try lru.prepareBatch(layer, unique_e[0..nu], out_slots[0..nu], &misses);
            if (n_miss > 0) {
                try self.loadMissesParallel(layer, misses[0..n_miss]);
                self.bytes_streamed += @as(u64, n_miss) * @as(u64, self.layout.slot_bytes);
            }
            const lay = self.layout;
            for (unique_e[0..nu], 0..) |e, ji| {
                offsets[e] = cur;
                const slot = out_slots[ji];
                const slab: u32 = slot / lru.slots_per_slab;
                const base_off: u64 = @as(u64, slot % lru.slots_per_slab) * @as(u64, lay.slot_bytes);
                jobs_out[ji] = .{
                    .pair_offset = cur,
                    .count = counts[e],
                    .slab_gw_uw = slab | (slab << 8) | (slab << 16) | (slab << 24),
                    .slab_dw = slab | (slab << 8),
                    .gate_w_off = base_off + lay.gate_w_off,
                    .gate_s_off = base_off + lay.gate_s_off,
                    .up_w_off = base_off + lay.up_w_off,
                    .up_s_off = base_off + lay.up_s_off,
                    .down_w_off = base_off + lay.down_w_off,
                    .down_s_off = base_off + lay.down_s_off,
                };
                cur += counts[e];
            }
        }
        for (0..rows) |r| {
            for (0..topk) |k| {
                const pair_idx: u32 = @intCast(r * topk + k);
                const e = pick[pair_idx];
                const dst = offsets[e];
                offsets[e] += 1;
                pairs_out[dst] = (@as(u32, @intCast(r)) << 16) | (pair_idx & 0xFFFF);
            }
        }
        return @intCast(nu);
    }
    fn loadMissesParallel(self: *ExpertCache, layer: u32, misses: []const LruTable.Miss) !void {
        const lru = &self.lru.?;
        if (misses.len <= 1) {
            for (misses) |m| {
                const slab = m.slot / lru.slots_per_slab;
                const local = m.slot % lru.slots_per_slab;
                const dst = self.slabs[slab].?.contents() + @as(usize, local) * @as(usize, self.layout.slot_bytes);
                try self.loadExpertInto(self.locs[layer][m.expert], dst);
            }
            return;
        }
        var next_idx = std.atomic.Value(usize).init(0);
        var failed = std.atomic.Value(bool).init(false);
        const Ctx = struct {
            ec: *ExpertCache,
            layer: u32,
            misses: []const LruTable.Miss,
            sps: u32,
            next: *std.atomic.Value(usize),
            failed: *std.atomic.Value(bool),
            fn run(ctx: *@This()) void {
                while (!ctx.failed.load(.acquire)) {
                    const i = ctx.next.fetchAdd(1, .monotonic);
                    if (i >= ctx.misses.len) break;
                    const m = ctx.misses[i];
                    const slab = m.slot / ctx.sps;
                    const local = m.slot % ctx.sps;
                    const dst = ctx.ec.slabs[slab].?.contents() + @as(usize, local) * @as(usize, ctx.ec.layout.slot_bytes);
                    ctx.ec.loadExpertInto(ctx.ec.locs[ctx.layer][m.expert], dst) catch {
                        ctx.failed.store(true, .release);
                        return;
                    };
                }
            }
        };
        var ctx = Ctx{ .ec = self, .layer = layer, .misses = misses, .sps = lru.slots_per_slab, .next = &next_idx, .failed = &failed };
        const nw: usize = @min(@as(usize, 8), misses.len);
        var threads: [8]?std.Thread = @splat(null);
        for (0..nw) |wi| {
            threads[wi] = std.Thread.spawn(.{}, Ctx.run, .{&ctx}) catch null;
            if (threads[wi] == null) {
                Ctx.run(&ctx);
                break;
            }
        }
        for (threads[0..nw]) |mt| if (mt) |thr| thr.join();
        if (failed.load(.acquire)) return error.ColdExpertLoadFailed;
    }
    pub fn bindSlabs(self: *const ExpertCache, enc: mtl.ComputeEncoder, layer: u32) void {
        const pl = &self.pinned[layer];
        if (pl.count > 0) {
            const fallback = pl.bufs[0].?;
            for (0..max_slabs) |i| enc.setBuffer(pl.bufs[i] orelse fallback, 0, 8 + i);
            return;
        }
        const fallback = self.slabs[0].?;
        for (0..max_slabs) |i| enc.setBuffer(self.slabs[i] orelse fallback, 0, 8 + i);
    }
};
