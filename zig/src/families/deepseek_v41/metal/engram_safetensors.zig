//! Direct read-only safetensors Engram row reader via positional pread with bounded cache and priority workers.
const std = @import("std");
const builtin = @import("builtin");
const c = std.c;
const posix = std.posix;
const host = @import("dsv41");

const eh = host.engram_host;
const layers_ = @import("engram_safetensors_layers.zig");
const er = host.engram_rows;
const Pack = host.pack.Pack;

pub const min_cache_slots: u32 = 64;
pub const default_cache_slots: u32 = 1 << 18;
pub const max_cache_slots: u32 = 1 << 24;
pub const max_workers: u32 = 48;

pub const empty_key: i64 = -1;
const num_stripes: usize = 512;
const min_queue_cap: usize = 4096;
const max_queue_cap: usize = 524288;
const pop_batch: usize = 4;
const max_scan_slices: usize = 32;
const max_engram_layers: usize = eh.max_layers;
const max_pread_chunk: usize = 32 << 20;
const max_safetensors_header: u64 = 100 << 20;

pub const Options = struct {
    /// Cache slots per layer, clamped to a power of two in [min_cache_slots, max_cache_slots].
    cache_slots: u32 = default_cache_slots,
    /// Reader thread count (0: serial reads on caller; null: auto-sized up to max_workers).
    workers: ?u32 = null,
    /// Total RAM budget for preloaded scale tables across layers (0: pread scales on demand).
    max_ram_scale_bytes: usize = 0,
    /// Total RAM budget for the per-layer row caches; null (the default): `cache_slots` alone bounds them.
    max_ram_cache_bytes: ?u64 = null,
};

pub const OpenedShard = struct { fd: posix.fd_t, file_size: u64, data_start: u64 };
pub const SeenEntry = struct { key: i64, gen: u32, first: u32 };
const Job = struct { li: u8, dim: u16, slot: u32, raw_id: i64, out_ptr: ?[*]u16, err_flag: ?*std.atomic.Value(bool) };
const Ring = struct { jobs: []Job = &.{}, mask: usize = 0, head: usize = 0, tail: usize = 0, count: usize = 0, seq: u64 = 0 };
const LayerReader = layers_.LayerReader;
const ScanJob = struct { li: usize, dim: usize, idx: []const i64, out: []u16, slices: [max_scan_slices + 1]usize = @splat(0), next_slice: usize = 0, num_slices: usize = 0, inflight: usize = 0, counts: [max_scan_slices][2]u64 = @splat(.{ 0, 0 }) };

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
pub fn resolveCacheBits(requested: u32, num_rows: u64) u6 {
    const clamped: u32 = std.math.clamp(requested, min_cache_slots, max_cache_slots);
    const bounded: u32 = if (num_rows < clamped) @min(std.math.ceilPowerOfTwo(u32, @intCast(@max(num_rows, min_cache_slots))) catch clamped, clamped) else clamped;
    return @intCast(@ctz(std.math.clamp(@as(u32, 1) << @intCast(31 - @clz(bounded)), min_cache_slots, max_cache_slots)));
}
pub fn ringCap(num_rows: u64) usize {
    return std.math.ceilPowerOfTwo(usize, @intCast(@min(@max(num_rows, min_queue_cap), max_queue_cap))) catch max_queue_cap;
}
pub fn preadExact(fd: posix.fd_t, dst: []u8, off: u64) bool {
    var done: usize = 0;
    while (done < dst.len) {
        const c_off = std.math.cast(c.off_t, std.math.add(u64, off, done) catch return false) orelse return false;
        const rc = c.pread(fd, dst.ptr + done, @min(dst.len - done, max_pread_chunk), c_off);
        if (rc < 0) {
            if (c.errno(rc) == .INTR) continue;
            return false;
        } else if (rc == 0) return false;
        done += @intCast(rc);
    }
    return true;
}
pub fn openShard(pack: *const Pack, file_idx: u32) !OpenedShard {
    if (file_idx >= pack.files.items.len) return error.BadSafetensors;
    const fd: posix.fd_t = if (pack.bound) |bn| blk: {
        if (file_idx >= pack.bound_indices.items.len) return error.BadSafetensors;
        break :blk (try bn.dupShard(pack.bound_indices.items[file_idx])).handle;
    } else blk: {
        if (pack.dir.len == 0) return error.HeaderOnlyPack;
        var pb: [std.fs.max_path_bytes + 1]u8 = undefined;
        const raw = try std.fmt.bufPrint(pb[0 .. pb.len - 1], "{s}/{s}", .{ pack.dir, pack.files.items[file_idx] });
        pb[raw.len] = 0;
        const opened = c.open(pb[0..raw.len :0].ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, @as(c.mode_t, 0));
        if (opened < 0) return error.EngramOpenFailed;
        break :blk opened;
    };
    errdefer _ = c.close(fd);
    if (builtin.os.tag == .macos) {
        _ = c.fcntl(fd, 48, @as(i32, 1)); // F_NOCACHE
        _ = c.fcntl(fd, 45, @as(i32, 0)); // F_RDAHEAD
    }
    const fsize: u64 = if (builtin.os.tag == .linux) blk: {
        var sx: std.os.linux.Statx = undefined;
        if (c.statx(fd, "", 0x1000, .{ .SIZE = true }, &sx) != 0) return error.StatFailed;
        break :blk sx.size;
    } else blk: {
        var st: c.Stat = undefined;
        if (c.fstat(fd, &st) != 0 or st.size < 0) return error.StatFailed;
        break :blk @intCast(st.size);
    };
    if (fsize < 8) return error.TruncatedEngramShard;
    var hdr_buf: [8]u8 = undefined;
    if (!preadExact(fd, &hdr_buf, 0)) return error.TruncatedEngramShard;
    const hdr_len = std.mem.readInt(u64, &hdr_buf, .little);
    if (hdr_len == 0 or hdr_len > max_safetensors_header) return error.BadSafetensors;
    const data_start = std.math.add(u64, 8, hdr_len) catch return error.BadSafetensors;
    if (data_start > fsize) return error.TruncatedEngramShard;
    return .{ .fd = fd, .file_size = fsize, .data_start = data_start };
}
pub fn validateTensorRange(start: u64, nbytes: u64, shard: OpenedShard) !void {
    const end = std.math.add(u64, start, nbytes) catch return error.BadSafetensors;
    if (start < shard.data_start or std.math.cast(c.off_t, end) == null) return error.BadSafetensors;
    if (end > shard.file_size) return error.TruncatedEngramShard;
}

pub const SafetensorsRows = struct {
    gpa: std.mem.Allocator,
    layers: []LayerReader,
    lut: *[65536]u16,
    miss_bits: []u64,
    stats: er.Stats = .{},
    stripes: [num_stripes]c.pthread_mutex_t = @splat(.{}),
    q_mutex: c.pthread_mutex_t = .{},
    q_cond: c.pthread_cond_t = .{},
    done_cond: c.pthread_cond_t = .{},
    scan_cond: c.pthread_cond_t = .{},
    rings: [max_engram_layers]Ring = @splat(.{}),
    q_total: usize = 0,
    next_seq: u64 = 1,
    urgent_mask: u32 = 0,
    inflight: [max_engram_layers]usize = @splat(0),
    scan: ?*ScanJob = null,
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
        const layers_left: u64 = @intCast(layer_ids.len);
        var max_rcap: usize = min_queue_cap;
        for (layer_ids, layers, 0..) |lid, *lr, i| {
            lr.* = try layers_.open(gpa, pack, lid, opts.cache_slots, layers_left - i, &scale_budget, &cache_budget);
            made += 1;
            max_rcap = @max(max_rcap, ringCap(lr.num_rows));
        }
        var rings: [max_engram_layers]Ring = @splat(.{});
        var rings_made: usize = 0;
        errdefer for (rings[0..rings_made]) |rg| gpa.free(rg.jobs);
        for (0..layer_ids.len) |li| {
            const rcap = ringCap(layers[li].num_rows);
            rings[li] = .{ .jobs = try gpa.alloc(Job, rcap), .mask = rcap - 1 };
            rings_made += 1;
        }
        const miss_bits = try gpa.alloc(u64, max_rcap / 64);
        errdefer gpa.free(miss_bits);
        self.* = .{ .gpa = gpa, .layers = layers, .lut = lut, .miss_bits = miss_bits, .rings = rings };
        const cpus = std.Thread.getCpuCount() catch 4;
        const want = if (opts.workers) |n| @min(n, max_workers) else @min(@max(if (cpus >= 16) cpus + cpus / 2 else cpus, 1), max_workers);
        for (0..want) |i| {
            if (std.Thread.spawn(.{ .stack_size = 512 * 1024 }, workerMain, .{self})) |th| {
                self.workers[i] = th;
                self.worker_count += 1;
            } else |_| break;
        }
        return self;
    }
    pub fn cacheSlots(self: *const SafetensorsRows) usize {
        return if (self.layers.len == 0) 0 else @as(usize, 1) << self.layers[0].cache_bits;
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
        self.gpa.free(self.miss_bits);
        for (self.layers) |*lr| layers_.close(self.gpa, lr);
        for (0..self.layers.len) |li| self.gpa.free(self.rings[li].jobs);
        self.gpa.free(self.layers);
        self.gpa.destroy(self.lut);
        self.gpa.destroy(self);
    }
    pub fn close(self: *SafetensorsRows) void {
        self.deinit();
    }

    pub fn source(self: *SafetensorsRows) eh.Source {
        const V = struct {
            fn iss(p: *anyopaque, li: usize, idx: []const i64) anyerror!void {
                return (@as(*SafetensorsRows, @ptrCast(@alignCast(p)))).issue(li, idx);
            }
            fn rws(p: *anyopaque, li: usize, idx: []const i64, dim: usize, out: []u16) anyerror!void {
                return (@as(*SafetensorsRows, @ptrCast(@alignCast(p)))).rows(li, idx, dim, out);
            }
        };
        return .{ .ptr = self, .vtable = &.{ .issue = V.iss, .rows = V.rws } };
    }
    inline fn hashSlot(uid: u64, bits: u6) u32 {
        return @intCast((uid *% 0x9E3779B97F4A7C15) >> @intCast(64 - @as(u7, bits)));
    }
    inline fn nextSeenGen(lr: *LayerReader) u32 {
        lr.seen_cur +%= 1;
        if (lr.seen_cur == 0) {
            for (lr.seen) |*e| e.gen = 0;
            lr.seen_cur = 1;
        }
        return lr.seen_cur;
    }
    fn executeJob(self: *SafetensorsRows, job: Job) void {
        const lr = &self.layers[job.li];
        const stripe = &self.stripes[job.slot & (num_stripes - 1)];
        _ = c.pthread_mutex_lock(stripe);
        if (lr.keys[job.slot] == job.raw_id) {
            if (job.out_ptr) |dst| @memcpy(dst[0..job.dim], lr.vals[@as(usize, job.slot) * er.values ..][0..job.dim]);
            _ = c.pthread_mutex_unlock(stripe);
            return;
        }
        _ = c.pthread_mutex_unlock(stripe);
        const uid: u64 = @intCast(job.raw_id);
        var wbuf: [er.values]u8 = undefined;
        var sbuf: [8]u8 = undefined;
        if (!preadExact(lr.w_fd, &wbuf, lr.w_start + uid * er.values)) {
            if (job.err_flag) |ef| ef.store(true, .release);
            return;
        }
        if (lr.scales.len > 0) @memcpy(&sbuf, lr.scales[@as(usize, @intCast(uid)) * 8 ..][0..8]) else if (!preadExact(lr.s_fd, &sbuf, lr.s_start + uid * 8)) {
            if (job.err_flag) |ef| ef.store(true, .release);
            return;
        }
        var decoded: [er.values]u16 = undefined;
        for (0..8) |b| {
            const sc: usize = @as(usize, sbuf[b]) << 8;
            for (0..32) |j| decoded[b * 32 + j] = self.lut[sc | wbuf[b * 32 + j]];
        }
        if (job.out_ptr) |dst| @memcpy(dst[0..job.dim], decoded[0..job.dim]);
        _ = c.pthread_mutex_lock(stripe);
        @memcpy(lr.vals[@as(usize, job.slot) * er.values ..][0..er.values], &decoded);
        @atomicStore(i64, &lr.keys[job.slot], job.raw_id, .release);
        _ = c.pthread_mutex_unlock(stripe);
    }
    fn popBatchLocked(self: *SafetensorsRows, out: *[pop_batch]Job) ?struct { li: u8, n: usize } {
        var best_li: ?usize = null;
        var best_urg = false;
        var best_seq: u64 = std.math.maxInt(u64);
        for (0..self.layers.len) |li| {
            const rg = &self.rings[li];
            if (rg.count == 0) continue;
            const urg = (self.urgent_mask & (@as(u32, 1) << @intCast(li))) != 0;
            if (best_li == null or (urg and !best_urg) or (urg == best_urg and rg.seq < best_seq)) {
                best_li = li;
                best_urg = urg;
                best_seq = rg.seq;
            }
        }
        const li = best_li orelse return null;
        const rg = &self.rings[li];
        const want: usize = if (rg.count >= self.worker_count * 4) @min(rg.count, pop_batch) else 1;
        for (0..want) |i| {
            out[i] = rg.jobs[rg.head];
            rg.head = (rg.head + 1) & rg.mask;
        }
        rg.count -= want;
        self.q_total -= want;
        return .{ .li = @intCast(li), .n = want };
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
                @prefetch(&lr.vals[@as(usize, ps) * er.values], .{ .rw = .read, .locality = 1, .cache = .data });
            }
            const raw_id = st.idx[k];
            const slot = hashSlot(@intCast(raw_id), lr.cache_bits);
            if (lr.keys[slot] == raw_id) {
                @memcpy(st.out[k * dim ..][0..dim], lr.vals[@as(usize, slot) * er.values ..][0..dim]);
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
            while (!self.stop and self.q_total == 0 and (self.scan == null or self.scan.?.next_slice >= self.scan.?.num_slices)) {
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
            for (batch[0..got.n]) |job| self.executeJob(job);
            _ = c.pthread_mutex_lock(&self.q_mutex);
            self.inflight[got.li] -= got.n;
            if (self.inflight[got.li] == 0) _ = c.pthread_cond_broadcast(&self.done_cond);
            _ = c.pthread_mutex_unlock(&self.q_mutex);
        }
    }
    fn drainLayer(self: *SafetensorsRows, li: usize) void {
        const bit: u32 = @as(u32, 1) << @intCast(li);
        _ = c.pthread_mutex_lock(&self.q_mutex);
        self.urgent_mask |= bit;
        while (self.inflight[li] > 0) {
            const rg = &self.rings[li];
            if (rg.count > 0) {
                const job = rg.jobs[rg.head];
                rg.head = (rg.head + 1) & rg.mask;
                rg.count -= 1;
                self.q_total -= 1;
                _ = c.pthread_mutex_unlock(&self.q_mutex);
                self.executeJob(job);
                _ = c.pthread_mutex_lock(&self.q_mutex);
                self.inflight[li] -= 1;
                if (self.inflight[li] == 0) _ = c.pthread_cond_broadcast(&self.done_cond);
                continue;
            }
            _ = c.pthread_cond_wait(&self.done_cond, &self.q_mutex);
        }
        self.urgent_mask &= ~bit;
        _ = c.pthread_mutex_unlock(&self.q_mutex);
    }
    fn enqueueBatch(self: *SafetensorsRows, li: usize, batch: []const Job) usize {
        _ = c.pthread_mutex_lock(&self.q_mutex);
        const rg = &self.rings[li];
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
            self.inflight[li] += added;
            if (added == 1) _ = c.pthread_cond_signal(&self.q_cond) else _ = c.pthread_cond_broadcast(&self.q_cond);
        }
        _ = c.pthread_mutex_unlock(&self.q_mutex);
        return added;
    }

    pub fn issue(self: *SafetensorsRows, li: usize, idx: []const i64) !void {
        if (li >= self.layers.len) return error.BadEngramRows;
        const lr = &self.layers[li];
        for (idx) |raw_id| if (raw_id < 0 or @as(u64, @intCast(raw_id)) >= lr.num_rows) return error.EngramRowOutsideShard;
        if (idx.len == 0 or self.worker_count == 0) return;
        const gen = nextSeenGen(lr);
        var stack_jobs: [512]Job = undefined;
        var n_jobs: usize = 0;
        for (idx) |raw_id| {
            const uid: u64 = @intCast(raw_id);
            const slot = hashSlot(uid, lr.cache_bits);
            if (@atomicLoad(i64, &lr.keys[slot], .monotonic) == raw_id) continue;
            const se = &lr.seen[hashSlot(uid, lr.seen_bits)];
            if (se.gen == gen and se.key == raw_id) continue;
            se.* = .{ .key = raw_id, .gen = gen, .first = 0 };
            stack_jobs[n_jobs] = .{ .li = @intCast(li), .dim = er.values, .slot = slot, .raw_id = raw_id, .out_ptr = null, .err_flag = null };
            n_jobs += 1;
            if (n_jobs == stack_jobs.len) {
                if (self.issueFlush(li, stack_jobs[0..n_jobs]) < n_jobs) return;
                n_jobs = 0;
            }
        }
        if (n_jobs > 0) _ = self.issueFlush(li, stack_jobs[0..n_jobs]);
    }
    fn flushRows(self: *SafetensorsRows, li: usize, batch: []const Job) void {
        const added = self.enqueueBatch(li, batch);
        for (batch[added..]) |j| self.executeJob(j);
    }
    fn issueFlush(self: *SafetensorsRows, li: usize, batch: []const Job) usize {
        const added = self.enqueueBatch(li, batch);
        self.stats.issued += added;
        self.stats.reads += added;
        self.stats.bytes += er.row_bytes * added;
        return added;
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
        self.drainLayer(li);
        var err_flag = std.atomic.Value(bool).init(false);
        const step = self.miss_bits.len * 64;
        var off: usize = 0;
        while (off < idx.len) : (off += step) {
            const end = @min(idx.len, off + step);
            self.rowsChunk(li, idx[off..end], dim, out[off * dim .. end * dim], &err_flag);
        }
        if (err_flag.load(.acquire)) return error.EngramReadFailed;
    }
    fn rowsChunk(self: *SafetensorsRows, li: usize, idx: []const i64, dim: usize, out: []u16, err_flag: *std.atomic.Value(bool)) void {
        const lr = &self.layers[li];
        const scanned = self.runScan(li, idx, dim, out);
        self.stats.hits += scanned[0];
        self.stats.misses += scanned[1];
        if (scanned[1] == 0) return;
        const gen = nextSeenGen(lr);
        var stack_jobs: [512]Job = undefined;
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
                const job: Job = .{ .li = @intCast(li), .dim = @intCast(dim), .slot = hashSlot(uid, lr.cache_bits), .raw_id = raw_id, .out_ptr = out[k * dim ..].ptr, .err_flag = err_flag };
                self.stats.reads += 1;
                self.stats.bytes += er.row_bytes;
                if (self.worker_count == 0) {
                    self.executeJob(job);
                    continue;
                }
                stack_jobs[n_jobs] = job;
                n_jobs += 1;
                if (n_jobs == stack_jobs.len) {
                    self.flushRows(li, stack_jobs[0..n_jobs]);
                    n_jobs = 0;
                }
            }
            self.miss_bits[wi] = dup_mask;
        }
        if (n_jobs > 0) self.flushRows(li, stack_jobs[0..n_jobs]);
        self.drainLayer(li);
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
                if (se.gen == gen and se.key == raw_id) @memcpy(dst, out[@as(usize, se.first) * dim ..][0..dim]) else if (lr.keys[slot] == raw_id) @memcpy(dst, lr.vals[@as(usize, slot) * er.values ..][0..dim]) else self.executeJob(.{ .li = @intCast(li), .dim = @intCast(dim), .slot = slot, .raw_id = raw_id, .out_ptr = dst.ptr, .err_flag = err_flag });
            }
        }
    }
};
