//! Read-only safetensors Engram reader: RAM-pinned Layer-1, packed-FP8 cache, sorted coalesced pread.
const std = @import("std");
const c = std.c;
const host = @import("dsv41");
const eio = @import("w12a_engram_io.zig");
const plan = @import("engram_read_plan.zig");
const layers_ = @import("engram_safetensors_layers.zig");

const eh = host.engram_host;
const er = host.engram_rows;
const Pack = host.pack.Pack;
const Job = eio.Job;
const Ring = eio.Ring;
const SeenEntry = eio.SeenEntry;
const LayerReader = layers_.LayerReader;

pub const min_cache_slots: u32 = eio.min_cache_slots;
pub const default_cache_slots: u32 = 1 << 18;
pub const max_cache_slots: u32 = eio.max_cache_slots;
pub const max_workers: u32 = 48;
pub const resolvePinBudget = eio.resolvePinBudget;

const num_stripes: usize = 512;
const pop_batch: usize = plan.pop_batch;
const max_scan_slices: usize = 32;
const max_engram_layers: usize = eh.max_layers;

pub const Options = struct {
    /// Cache slots per non-pinned layer, clamped to a power of two in [min_cache_slots, max_cache_slots].
    cache_slots: u32 = default_cache_slots,
    /// Reader thread count (0: serial reads on caller; null: auto-sized up to max_workers).
    workers: ?u32 = null,
    /// Total RAM budget for preloaded scale tables across layers (0: pread scales on demand).
    max_ram_scale_bytes: usize = 0,
    /// Total RAM budget for the per-layer row caches; null (the default): `cache_slots` alone bounds them.
    max_ram_cache_bytes: ?u64 = null,
    /// Total RAM budget for pinning whole FP8 weight tables, mapped from their shards (0: stream via pread).
    max_ram_pin_bytes: usize = 0,
};

const ScanJob = struct {
    li: usize,
    dim: usize,
    idx: []const i64,
    out: []u16,
    slices: [max_scan_slices + 1]usize = @splat(0),
    next_slice: usize = 0,
    num_slices: usize = 0,
    inflight: usize = 0,
    counts: [max_scan_slices][2]u64 = @splat(.{ 0, 0 }),
};

/// Returns true iff `model.safetensors.index.json` lists weight and scale tensors for every layer in `layer_ids`.
pub fn hasIndexedEngram(pack: *const Pack, layer_ids: []const u32) bool {
    if (layer_ids.len == 0 or pack.owner.count() == 0) return false;
    var wb: [128]u8 = undefined;
    var sb: [128]u8 = undefined;
    for (layer_ids) |lid| {
        const wname = std.fmt.bufPrint(&wb, "layers.{d}.engram.embed.weight", .{lid}) catch return false;
        const sname = std.fmt.bufPrint(&sb, "layers.{d}.engram.embed.scale", .{lid}) catch return false;
        if (!pack.owner.contains(wname) or !pack.owner.contains(sname)) return false;
    }
    return true;
}
pub const SafetensorsRows = struct {
    gpa: std.mem.Allocator,
    layers: []LayerReader,
    lut: *[65536]u16,
    miss_bits: []u64,
    rows_buf: []Job,
    rows_tmp: []Job,
    issue_buf: []Job,
    issue_tmp: []Job,
    stats: er.Stats = .{},
    pread_calls: std.atomic.Value(u64) = .init(0),
    stripes: [num_stripes]c.pthread_mutex_t = @splat(.{}),
    issue_mutex: c.pthread_mutex_t = .{},
    q_mutex: c.pthread_mutex_t = .{},
    q_cond: c.pthread_cond_t = .{},
    done_cond: c.pthread_cond_t = .{},
    scan_cond: c.pthread_cond_t = .{},
    pref_rings: [max_engram_layers]Ring = @splat(.{}),
    urg_rings: [max_engram_layers]Ring = @splat(.{}),
    q_total: usize = 0,
    next_seq: u64 = 1,
    pause_pref_mask: u32 = 0,
    pref_active: [max_engram_layers]usize = @splat(0),
    urg_inflight: [max_engram_layers]usize = @splat(0),
    scan: ?*ScanJob = null,
    tickets: plan.PrefetchTickets = .{},
    inflight: plan.InFlightTable = .{},
    stop: bool = false,
    worker_count: usize = 0,
    workers: [max_workers]?std.Thread = @splat(null),

    /// Opens read-only positional readers for every Engram layer in `layer_ids` from `pack`.
    pub fn open(gpa: std.mem.Allocator, pack: *const Pack, layer_ids: []const u32, opts: Options) !*SafetensorsRows {
        if (layer_ids.len == 0 or layer_ids.len > max_engram_layers) return error.BadEngramLayers;
        if (pack.dir.len == 0 and pack.bound == null) return error.HeaderOnlyPack;
        const self = try gpa.create(SafetensorsRows);
        errdefer gpa.destroy(self);
        const layers = try gpa.alloc(LayerReader, layer_ids.len);
        errdefer gpa.free(layers);
        const lut = try gpa.create([65536]u16);
        errdefer gpa.destroy(lut);
        er.fillTable(lut);
        var made: usize = 0;
        errdefer for (layers[0..made]) |*lr| layers_.close(gpa, lr);
        var scale_budget: u64 = opts.max_ram_scale_bytes;
        var cache_budget: ?u64 = opts.max_ram_cache_bytes;
        var pin_budget: u64 = opts.max_ram_pin_bytes;
        const layers_left: u64 = @intCast(layer_ids.len);
        var max_urg: usize = eio.min_queue_cap;
        for (layer_ids, layers, 0..) |lid, *lr, i| {
            lr.* = try layers_.open(gpa, pack, lid, opts.cache_slots, layers_left - i, &scale_budget, &cache_budget, &pin_budget);
            made += 1;
            max_urg = @max(max_urg, eio.ringCap(lr.num_rows, eio.urg_max_cap));
        }
        var pref_rings: [max_engram_layers]Ring = @splat(.{});
        var urg_rings: [max_engram_layers]Ring = @splat(.{});
        var rings_made: usize = 0;
        errdefer for (0..rings_made) |li| {
            if (pref_rings[li].jobs.len > 0) gpa.free(pref_rings[li].jobs);
            if (urg_rings[li].jobs.len > 0) gpa.free(urg_rings[li].jobs);
        };
        for (0..layer_ids.len) |li| {
            if (layers[li].pinned.len == 0) {
                const pcap = eio.ringCap(layers[li].num_rows, eio.pref_max_cap);
                const ucap = eio.ringCap(layers[li].num_rows, eio.urg_max_cap);
                pref_rings[li] = .{ .jobs = try gpa.alloc(Job, pcap), .mask = pcap - 1 };
                errdefer gpa.free(pref_rings[li].jobs);
                urg_rings[li] = .{ .jobs = try gpa.alloc(Job, ucap), .mask = ucap - 1 };
            }
            rings_made += 1;
        }
        const miss_bits = try gpa.alloc(u64, max_urg / 64);
        errdefer gpa.free(miss_bits);
        const rows_buf = try gpa.alloc(Job, max_urg);
        errdefer gpa.free(rows_buf);
        const rows_tmp = try gpa.alloc(Job, max_urg);
        errdefer gpa.free(rows_tmp);
        const issue_buf = try gpa.alloc(Job, max_urg);
        errdefer gpa.free(issue_buf);
        const issue_tmp = try gpa.alloc(Job, max_urg);
        errdefer gpa.free(issue_tmp);
        self.* = .{
            .gpa = gpa,
            .layers = layers,
            .lut = lut,
            .miss_bits = miss_bits,
            .rows_buf = rows_buf,
            .rows_tmp = rows_tmp,
            .issue_buf = issue_buf,
            .issue_tmp = issue_tmp,
            .pref_rings = pref_rings,
            .urg_rings = urg_rings,
        };
        const cpus = std.Thread.getCpuCount() catch 4;
        const want = if (opts.workers) |n| @min(n, max_workers) else @min(@max(cpus / 2, 8), 16);
        for (0..want) |i| {
            if (std.Thread.spawn(.{ .stack_size = 512 * 1024 }, workerMain, .{self})) |th| {
                self.workers[i] = th;
                self.worker_count += 1;
            } else |_| break;
        }
        return self;
    }
    pub fn isPinned(self: *const SafetensorsRows, li: usize) bool {
        return li < self.layers.len and self.layers[li].pinned.len > 0;
    }
    pub fn cacheSlots(self: *const SafetensorsRows) usize {
        for (self.layers) |lr| if (lr.pinned.len == 0) return @as(usize, 1) << lr.cache_bits;
        return 0;
    }
    pub fn totalRamBytes(self: *const SafetensorsRows) u64 {
        var tot: u64 = 0;
        for (self.layers) |lr| tot += lr.scales.len + lr.pinned.len + lr.keys.len * @sizeOf(i64) + lr.packed_rows.len;
        return tot;
    }
    pub fn deinit(self: *SafetensorsRows) void {
        _ = c.pthread_mutex_lock(&self.q_mutex);
        self.stop = true;
        _ = c.pthread_cond_broadcast(&self.q_cond);
        _ = c.pthread_mutex_unlock(&self.q_mutex);
        for (&self.workers) |*w| if (w.*) |th| {
            th.join();
            w.* = null;
        };
        self.gpa.free(self.issue_tmp);
        self.gpa.free(self.issue_buf);
        self.gpa.free(self.rows_tmp);
        self.gpa.free(self.rows_buf);
        self.gpa.free(self.miss_bits);
        for (self.layers) |*lr| layers_.close(self.gpa, lr);
        for (0..self.layers.len) |li| {
            if (self.pref_rings[li].jobs.len > 0) self.gpa.free(self.pref_rings[li].jobs);
            if (self.urg_rings[li].jobs.len > 0) self.gpa.free(self.urg_rings[li].jobs);
        }
        self.gpa.free(self.layers);
        self.gpa.destroy(self.lut);
        self.gpa.destroy(self);
    }
    pub fn close(self: *SafetensorsRows) void {
        self.deinit();
    }
    fn vtableIssue(p: *anyopaque, li: usize, idx: []const i64) anyerror!void {
        return (@as(*SafetensorsRows, @ptrCast(@alignCast(p)))).issue(li, idx);
    }
    fn vtableRows(p: *anyopaque, li: usize, idx: []const i64, dim: usize, out: []u16) anyerror!void {
        return (@as(*SafetensorsRows, @ptrCast(@alignCast(p)))).rows(li, idx, dim, out);
    }
    const source_vtable: eh.Source.VTable = .{ .issue = vtableIssue, .rows = vtableRows };
    pub fn asSelf(s: ?eh.Source) ?*SafetensorsRows {
        const src = s orelse return null;
        return if (src.vtable == &source_vtable) @ptrCast(@alignCast(src.ptr)) else null;
    }
    pub fn isAsyncSafe(s: ?eh.Source) bool {
        return asSelf(s) != null;
    }
    pub fn isLayerPinned(s: ?eh.Source, li: usize) bool {
        return if (asSelf(s)) |self| self.isPinned(li) else false;
    }
    pub fn beginTicket(self: *SafetensorsRows) u64 {
        return self.tickets.acquire();
    }
    pub fn endTicket(self: *SafetensorsRows, ticket: u64) void {
        self.tickets.complete(ticket);
    }
    pub fn source(self: *SafetensorsRows) eh.Source {
        return .{ .ptr = self, .vtable = &source_vtable };
    }
    inline fn hashSlot(uid: u64, bits: u6) u32 {
        return @intCast((uid *% 0x9E3779B97F4A7C15) >> @intCast(64 - @as(u7, bits)));
    }
    inline fn nextSeenGen(cur: *u32, table: []SeenEntry) u32 {
        cur.* +%= 1;
        if (cur.* == 0) {
            for (table) |*e| e.gen = 0;
            cur.* = 1;
        }
        return cur.*;
    }
    fn executeBatch(self: *SafetensorsRows, jobs: []const Job) void {
        eio.executeCoalescedBatch(self.lut, self.layers, &self.stripes, &self.pread_calls, &self.tickets, &self.inflight, jobs);
    }
    fn popRingLocked(rg: *Ring, q_total: *usize, max_n: usize, out: *[pop_batch]Job) usize {
        const want = @min(rg.count, max_n);
        for (0..want) |k| {
            out[k] = rg.jobs[rg.head];
            rg.head = (rg.head + 1) & rg.mask;
        }
        rg.count -= want;
        q_total.* -= want;
        return want;
    }
    fn popBatchLocked(self: *SafetensorsRows, out: *[pop_batch]Job) ?struct { li: u8, n: usize, urgent: bool } {
        var best_li: ?usize = null;
        var best_seq: u64 = std.math.maxInt(u64);
        for (0..self.layers.len) |li| {
            const rg = &self.urg_rings[li];
            if (rg.count > 0 and rg.seq < best_seq) {
                best_li = li;
                best_seq = rg.seq;
            }
        }
        if (best_li) |li| {
            const rg = &self.urg_rings[li];
            const want: usize = if (rg.count >= self.worker_count * 4) pop_batch else @min(rg.count, 4);
            return .{ .li = @intCast(li), .n = popRingLocked(rg, &self.q_total, want, out), .urgent = true };
        }
        best_seq = std.math.maxInt(u64);
        for (0..self.layers.len) |li| {
            if ((self.pause_pref_mask & (@as(u32, 1) << @intCast(li))) != 0) continue;
            const rg = &self.pref_rings[li];
            if (rg.count > 0 and rg.seq < best_seq) {
                best_li = li;
                best_seq = rg.seq;
            }
        }
        const li = best_li orelse return null;
        const rg = &self.pref_rings[li];
        const want: usize = if (rg.count >= self.worker_count * 4) pop_batch else @min(rg.count, 4);
        const n = popRingLocked(rg, &self.q_total, want, out);
        self.pref_active[li] += 1;
        return .{ .li = @intCast(li), .n = n, .urgent = false };
    }
    fn hasWorkLocked(self: *const SafetensorsRows) bool {
        if (self.scan) |st| if (st.next_slice < st.num_slices) return true;
        for (0..self.layers.len) |li| {
            if (self.urg_rings[li].count > 0) return true;
            if ((self.pause_pref_mask & (@as(u32, 1) << @intCast(li))) == 0 and self.pref_rings[li].count > 0) return true;
        }
        return false;
    }
    fn scanSlice(self: *SafetensorsRows, st: *ScanJob, si: usize) void {
        const lr = &self.layers[st.li];
        const dim = st.dim;
        const s0 = st.slices[si];
        const s1 = st.slices[si + 1];
        @memset(self.miss_bits[s0 >> 6 .. (s1 + 63) >> 6], 0);
        var hits: u64 = 0;
        var misses: u64 = 0;
        for (s0..s1) |k| {
            if (k + 4 < s1) {
                const ps = hashSlot(@intCast(st.idx[k + 4]), lr.cache_bits);
                @prefetch(&lr.keys[ps], .{ .rw = .read, .locality = 1, .cache = .data });
                @prefetch(lr.packed_rows.ptr + @as(usize, ps) * er.row_bytes, .{ .rw = .read, .locality = 1, .cache = .data });
            }
            const raw_id = st.idx[k];
            const slot = hashSlot(@intCast(raw_id), lr.cache_bits);
            if (lr.keys[slot] == raw_id) {
                const pr = lr.packed_rows.ptr + @as(usize, slot) * er.row_bytes;
                eio.dequantRow(self.lut, pr, pr + er.values, dim, st.out.ptr + k * dim);
                hits += 1;
            } else {
                self.miss_bits[k >> 6] |= @as(u64, 1) << @intCast(k & 63);
                misses += 1;
            }
        }
        st.counts[si] = .{ hits, misses };
    }
    fn workerMain(self: *SafetensorsRows) void {
        while (true) {
            _ = c.pthread_mutex_lock(&self.q_mutex);
            while (!self.stop and !self.hasWorkLocked()) {
                _ = c.pthread_cond_wait(&self.q_cond, &self.q_mutex);
            }
            if (self.stop) {
                _ = c.pthread_mutex_unlock(&self.q_mutex);
                return;
            }
            if (self.scan) |st| if (st.next_slice < st.num_slices) {
                const si = st.next_slice;
                st.next_slice += 1;
                st.inflight += 1;
                _ = c.pthread_mutex_unlock(&self.q_mutex);
                self.scanSlice(st, si);
                _ = c.pthread_mutex_lock(&self.q_mutex);
                st.inflight -= 1;
                if (st.inflight == 0 and st.next_slice >= st.num_slices) _ = c.pthread_cond_signal(&self.scan_cond);
                _ = c.pthread_mutex_unlock(&self.q_mutex);
                continue;
            };
            var batch: [pop_batch]Job = undefined;
            const got = self.popBatchLocked(&batch) orelse {
                _ = c.pthread_mutex_unlock(&self.q_mutex);
                continue;
            };
            _ = c.pthread_mutex_unlock(&self.q_mutex);
            self.executeBatch(batch[0..got.n]);
            _ = c.pthread_mutex_lock(&self.q_mutex);
            if (got.urgent) {
                self.urg_inflight[got.li] -= got.n;
                if (self.urg_inflight[got.li] == 0) _ = c.pthread_cond_broadcast(&self.done_cond);
            } else {
                self.pref_active[got.li] -= 1;
                if (self.pref_active[got.li] == 0) _ = c.pthread_cond_broadcast(&self.done_cond);
            }
            _ = c.pthread_mutex_unlock(&self.q_mutex);
        }
    }
    fn pausePrefetch(self: *SafetensorsRows, li: usize) void {
        const bit: u32 = @as(u32, 1) << @intCast(li);
        _ = c.pthread_mutex_lock(&self.q_mutex);
        self.pause_pref_mask |= bit;
        while (self.pref_active[li] > 0 or self.urg_inflight[li] > 0) _ = c.pthread_cond_wait(&self.done_cond, &self.q_mutex);
        _ = c.pthread_mutex_unlock(&self.q_mutex);
    }
    fn resumePrefetch(self: *SafetensorsRows, li: usize) void {
        const bit: u32 = @as(u32, 1) << @intCast(li);
        _ = c.pthread_mutex_lock(&self.q_mutex);
        self.pause_pref_mask &= ~bit;
        if (self.pref_rings[li].count > 0) _ = c.pthread_cond_broadcast(&self.q_cond);
        _ = c.pthread_mutex_unlock(&self.q_mutex);
    }
    fn drainUrgent(self: *SafetensorsRows, li: usize) void {
        _ = c.pthread_mutex_lock(&self.q_mutex);
        while (self.urg_inflight[li] > 0) {
            const rg = &self.urg_rings[li];
            if (rg.count > 0) {
                var batch: [pop_batch]Job = undefined;
                const n = popRingLocked(rg, &self.q_total, @min(rg.count, pop_batch), &batch);
                _ = c.pthread_mutex_unlock(&self.q_mutex);
                self.executeBatch(batch[0..n]);
                _ = c.pthread_mutex_lock(&self.q_mutex);
                self.urg_inflight[li] -= n;
                if (self.urg_inflight[li] == 0) _ = c.pthread_cond_broadcast(&self.done_cond);
                continue;
            }
            _ = c.pthread_cond_wait(&self.done_cond, &self.q_mutex);
        }
        _ = c.pthread_mutex_unlock(&self.q_mutex);
    }
    fn enqueueInto(self: *SafetensorsRows, li: usize, urgent: bool, batch: []const Job) usize {
        _ = c.pthread_mutex_lock(&self.q_mutex);
        const rg = if (urgent) &self.urg_rings[li] else &self.pref_rings[li];
        const was_empty = rg.count == 0;
        var added: usize = 0;
        for (batch) |j| {
            if (rg.count >= rg.jobs.len) break;
            rg.jobs[rg.tail] = j;
            rg.tail = (rg.tail + 1) & rg.mask;
            rg.count += 1;
            self.q_total += 1;
            added += 1;
        }
        if (added > 0) {
            if (was_empty) {
                rg.seq = self.next_seq;
                self.next_seq += 1;
            }
            if (urgent) {
                self.urg_inflight[li] += added;
                if (added == 1) _ = c.pthread_cond_signal(&self.q_cond) else _ = c.pthread_cond_broadcast(&self.q_cond);
            } else {
                self.stats.issued += added;
                self.stats.reads += added;
                self.stats.bytes += er.row_bytes * added;
                if ((self.pause_pref_mask & (@as(u32, 1) << @intCast(li))) == 0) {
                    if (added == 1) _ = c.pthread_cond_signal(&self.q_cond) else _ = c.pthread_cond_broadcast(&self.q_cond);
                }
            }
        }
        _ = c.pthread_mutex_unlock(&self.q_mutex);
        return added;
    }
    pub fn issue(self: *SafetensorsRows, li: usize, idx: []const i64) !void {
        return self.issueWithTicket(0, li, idx);
    }
    pub fn issueWithTicket(self: *SafetensorsRows, ticket: u64, li: usize, idx: []const i64) !void {
        if (li >= self.layers.len) return error.BadEngramRows;
        const lr = &self.layers[li];
        for (idx) |raw_id| if (raw_id < 0 or @as(u64, @intCast(raw_id)) >= lr.num_rows) return error.EngramRowOutsideShard;
        if (idx.len == 0 or lr.pinned.len > 0 or self.worker_count == 0) return;
        _ = c.pthread_mutex_lock(&self.issue_mutex);
        defer _ = c.pthread_mutex_unlock(&self.issue_mutex);
        if (ticket == 0) lr.issue_gen +%= 1;
        const igen = lr.issue_gen;
        const gen = nextSeenGen(&lr.issue_seen_cur, lr.issue_seen);
        var off: usize = 0;
        while (off < idx.len) {
            const end = @min(idx.len, off + self.issue_buf.len);
            var n_jobs: usize = 0;
            for (idx[off..end]) |raw_id| {
                const uid: u64 = @intCast(raw_id);
                const slot = hashSlot(uid, lr.cache_bits);
                if (@atomicLoad(i64, &lr.keys[slot], .monotonic) == raw_id) continue;
                const se = &lr.issue_seen[hashSlot(uid, lr.seen_bits)];
                if (se.gen == gen and se.key == raw_id) continue;
                se.* = .{ .key = raw_id, .gen = gen, .first = 0 };
                self.issue_buf[n_jobs] = .{ .li = @intCast(li), .dim = er.values, .slot = slot, .gen = igen, .raw_id = raw_id, .out_ptr = null, .err_flag = null, .ticket = ticket };
                n_jobs += 1;
            }
            if (n_jobs > 0) {
                eio.sortJobsByRawId(self.issue_buf[0..n_jobs], self.issue_tmp);
                if (self.enqueueInto(li, false, self.issue_buf[0..n_jobs]) < n_jobs) return;
            }
            off = end;
        }
    }
    /// Decodes `idx` using a whole-prompt unique-row coalesced plan (bit-exact with `rows`).
    pub fn rowsPlanned(self: *SafetensorsRows, li: usize, idx: []const i64, dim: usize, out: []u16) !void {
        if (li >= self.layers.len or dim == 0 or dim > er.values or dim % 32 != 0) return error.BadEngramRows;
        var rp = try plan.WholePromptPlan.build(self.gpa, idx, self.layers[li].num_rows, plan.max_run_rows);
        defer rp.deinit(self.gpa);
        const urows = try self.gpa.alloc(u16, try std.math.mul(usize, rp.unique_ids.len, dim));
        defer self.gpa.free(urows);
        for (rp.extents) |ext| {
            const lo: usize = ext.first_unique;
            const n: usize = ext.count;
            try self.rows(li, rp.unique_ids[lo..][0..n], dim, urows[lo * dim ..][0 .. n * dim]);
        }
        try rp.gatherRows(urows, dim, out);
    }
    fn runScan(self: *SafetensorsRows, li: usize, idx: []const i64, dim: usize, out: []u16) [2]u64 {
        const ns: usize = if (idx.len >= 2048 and self.worker_count >= 2) @min(max_scan_slices, @max(2, idx.len / 2048)) else 1;
        var st = ScanJob{ .li = li, .dim = dim, .idx = idx, .out = out, .num_slices = ns };
        for (1..ns) |i| st.slices[i] = @min(idx.len, ((idx.len * i / ns) + 63) & ~@as(usize, 63));
        st.slices[ns] = idx.len;
        if (ns == 1) {
            self.scanSlice(&st, 0);
            return st.counts[0];
        }
        _ = c.pthread_mutex_lock(&self.q_mutex);
        self.scan = &st;
        _ = c.pthread_cond_broadcast(&self.q_cond);
        while (st.next_slice < st.num_slices) {
            const si = st.next_slice;
            st.next_slice += 1;
            _ = c.pthread_mutex_unlock(&self.q_mutex);
            self.scanSlice(&st, si);
            _ = c.pthread_mutex_lock(&self.q_mutex);
        }
        while (st.inflight > 0) _ = c.pthread_cond_wait(&self.scan_cond, &self.q_mutex);
        self.scan = null;
        _ = c.pthread_mutex_unlock(&self.q_mutex);
        var tot = [2]u64{ 0, 0 };
        for (0..ns) |i| {
            tot[0] += st.counts[i][0];
            tot[1] += st.counts[i][1];
        }
        return tot;
    }
    pub fn rows(self: *SafetensorsRows, li: usize, idx: []const i64, dim: usize, out: []u16) !void {
        if (li >= self.layers.len or dim == 0 or dim > er.values or dim % 32 != 0) return error.BadEngramRows;
        if (out.len != (std.math.mul(usize, idx.len, dim) catch return error.BadEngramRows)) return error.BadEngramRows;
        const lr = &self.layers[li];
        for (idx) |raw_id| if (raw_id < 0 or @as(u64, @intCast(raw_id)) >= lr.num_rows) return error.EngramRowOutsideShard;
        if (idx.len == 0) return;
        if (lr.pinned.len > 0) {
            self.stats.hits += eio.dequantPinnedParallel(self.lut, lr, idx, dim, out);
            return;
        }
        self.pausePrefetch(li);
        defer self.resumePrefetch(li);
        var err_flag = std.atomic.Value(bool).init(false);
        const step = self.miss_bits.len * 64;
        var off: usize = 0;
        while (off < idx.len) : (off += step) {
            const end = @min(idx.len, off + step);
            self.rowsChunk(li, idx[off..end], dim, out[off * dim .. end * dim], &err_flag);
        }
        _ = c.pthread_mutex_lock(&self.issue_mutex);
        const cur_done = lr.done_gen.load(.monotonic);
        if (cur_done < lr.issue_gen) lr.done_gen.store(cur_done + 1, .release);
        _ = c.pthread_mutex_unlock(&self.issue_mutex);
        if (err_flag.load(.acquire)) return error.EngramReadFailed;
    }
    fn rowsChunk(self: *SafetensorsRows, li: usize, idx: []const i64, dim: usize, out: []u16, err_flag: *std.atomic.Value(bool)) void {
        const lr = &self.layers[li];
        const scanned = self.runScan(li, idx, dim, out);
        self.stats.hits += scanned[0];
        self.stats.misses += scanned[1];
        if (scanned[1] == 0) return;
        const gen = nextSeenGen(&lr.seen_cur, lr.seen);
        var n_jobs: usize = 0;
        var has_dups = false;
        const words = (idx.len + 63) >> 6;
        for (0..words) |wi| {
            var w = self.miss_bits[wi];
            var dup_mask: u64 = 0;
            while (w != 0) {
                const bit: u6 = @intCast(@ctz(w));
                w &= w - 1;
                const k = (wi << 6) | bit;
                const raw_id = idx[k];
                const uid: u64 = @intCast(raw_id);
                const se = &lr.seen[hashSlot(uid, lr.seen_bits)];
                if (se.gen == gen and se.key == raw_id) {
                    dup_mask |= @as(u64, 1) << bit;
                    has_dups = true;
                    continue;
                }
                se.* = .{ .key = raw_id, .gen = gen, .first = @intCast(k) };
                self.rows_buf[n_jobs] = .{ .li = @intCast(li), .dim = @intCast(dim), .slot = hashSlot(uid, lr.cache_bits), .gen = 0, .raw_id = raw_id, .out_ptr = out[k * dim ..].ptr, .err_flag = err_flag };
                n_jobs += 1;
            }
            self.miss_bits[wi] = dup_mask;
        }
        _ = c.pthread_mutex_lock(&self.q_mutex); // a prompt's pre-issue thread counts its prefetches beside this
        self.stats.reads += n_jobs;
        self.stats.bytes += er.row_bytes * n_jobs;
        _ = c.pthread_mutex_unlock(&self.q_mutex);
        if (n_jobs > 0) {
            eio.sortJobsByRawId(self.rows_buf[0..n_jobs], self.rows_tmp);
            if (self.worker_count == 0) {
                self.executeBatch(self.rows_buf[0..n_jobs]);
            } else {
                const added = self.enqueueInto(li, true, self.rows_buf[0..n_jobs]);
                if (added < n_jobs) self.executeBatch(self.rows_buf[added..n_jobs]);
                self.drainUrgent(li);
            }
        }
        if (!has_dups) return;
        for (0..words) |wi| {
            var w = self.miss_bits[wi];
            while (w != 0) {
                const k = (wi << 6) | @as(u6, @intCast(@ctz(w)));
                w &= w - 1;
                const raw_id = idx[k];
                const uid: u64 = @intCast(raw_id);
                const dst = out[k * dim ..][0..dim];
                const se = &lr.seen[hashSlot(uid, lr.seen_bits)];
                const slot = hashSlot(uid, lr.cache_bits);
                if (se.gen == gen and se.key == raw_id) {
                    @memcpy(dst, out[@as(usize, se.first) * dim ..][0..dim]);
                } else if (lr.keys[slot] == raw_id) {
                    const pr = lr.packed_rows.ptr + @as(usize, slot) * er.row_bytes;
                    eio.dequantRow(self.lut, pr, pr + er.values, dim, dst.ptr);
                } else {
                    const one = [1]Job{.{ .li = @intCast(li), .dim = @intCast(dim), .slot = slot, .gen = 0, .raw_id = raw_id, .out_ptr = dst.ptr, .err_flag = err_flag }};
                    self.executeBatch(&one);
                }
            }
        }
    }
};
