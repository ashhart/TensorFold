//! Direct read-only safetensors Engram row reader via positional pread with bounded cache and priority workers.
const std = @import("std");
const builtin = @import("builtin");
const c = std.c;
const posix = std.posix;
const host = @import("dsv41");

const eh = host.engram_host;
const er = host.engram_rows;
const Pack = host.pack.Pack;

pub const min_cache_slots: u32 = 64;
pub const default_cache_slots: u32 = 1 << 18;
pub const max_cache_slots: u32 = 1 << 20;
pub const max_workers: u32 = 16;

const empty_key: i64 = -1;
const num_stripes: usize = 512;
const queue_cap: usize = 4096;
const queue_mask: usize = queue_cap - 1;
const max_engram_layers: usize = eh.max_layers;
const max_pread_chunk: usize = 32 * 1024 * 1024;
const max_safetensors_header: u64 = 100 * 1024 * 1024;

pub const Options = struct {
    /// Cache slots per layer, clamped to a power of two in [min_cache_slots, max_cache_slots].
    cache_slots: u32 = default_cache_slots,
    /// Reader thread count (0: serial reads on caller; null: auto-sized up to max_workers).
    workers: ?u32 = null,
    /// Total RAM budget for preloaded scale tables across layers (0: pread scales on demand).
    max_ram_scale_bytes: usize = 0,
};

const OpenedShard = struct {
    fd: posix.fd_t,
    file_size: u64,
    data_start: u64,
};

const LayerReader = struct {
    w_fd: posix.fd_t,
    s_fd: posix.fd_t,
    owns_s_fd: bool,
    w_start: u64,
    s_start: u64,
    num_rows: u64,
    cache_bits: u6,
    scales: []u8,
    keys: []i64,
    vals: []u16,
};

const Job = struct {
    li: u8,
    dim: u16,
    raw_id: i64,
    uid: u64,
    slot: u32,
    out_ptr: ?[*]u16,
    err_flag: ?*std.atomic.Value(bool),
};

const Ring = struct {
    jobs: []Job = &.{},
    head: usize = 0,
    tail: usize = 0,
    count: usize = 0,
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

fn resolveCacheBits(requested: u32, num_rows: u64) u6 {
    const clamped: u32 = std.math.clamp(requested, min_cache_slots, max_cache_slots);
    const bounded: u32 = if (num_rows < clamped) blk: {
        const rows_u32: u32 = @intCast(@max(num_rows, min_cache_slots));
        const pow2 = std.math.ceilPowerOfTwo(u32, rows_u32) catch clamped;
        break :blk @min(pow2, clamped);
    } else clamped;
    const floor_pow2: u32 = @as(u32, 1) << @intCast(31 - @clz(bounded));
    const final_slots: u32 = std.math.clamp(floor_pow2, min_cache_slots, max_cache_slots);
    return @intCast(@ctz(final_slots));
}

fn resolveWorkers(requested: ?u32) usize {
    if (requested) |n| return @min(n, max_workers);
    const cpus = std.Thread.getCpuCount() catch 4;
    return @min(@max(cpus, 1), max_workers);
}

fn fileSize(fd: posix.fd_t) !u64 {
    if (builtin.os.tag == .linux) {
        var sx: std.os.linux.Statx = undefined;
        if (c.statx(fd, "", 0x1000, .{ .SIZE = true }, &sx) != 0) return error.StatFailed;
        return sx.size;
    }
    var st: c.Stat = undefined;
    if (c.fstat(fd, &st) != 0 or st.size < 0) return error.StatFailed;
    return @intCast(st.size);
}

fn preadExact(fd: posix.fd_t, dst: []u8, off: u64) bool {
    var done: usize = 0;
    while (done < dst.len) {
        const pos = std.math.add(u64, off, done) catch return false;
        const c_off = std.math.cast(c.off_t, pos) orelse return false;
        const want = @min(dst.len - done, max_pread_chunk);
        const rc = c.pread(fd, dst.ptr + done, want, c_off);
        if (rc < 0) {
            if (c.errno(rc) == .INTR) continue;
            return false;
        }
        if (rc == 0) return false;
        done += @intCast(rc);
    }
    return true;
}

fn openShard(pack: *const Pack, file_idx: u32) !OpenedShard {
    if (file_idx >= pack.files.items.len) return error.BadSafetensors;
    const fd: posix.fd_t = if (pack.bound) |bn| blk: {
        if (file_idx >= pack.bound_indices.items.len) return error.BadSafetensors;
        const f = try bn.dupShard(pack.bound_indices.items[file_idx]);
        break :blk f.handle;
    } else blk: {
        if (pack.dir.len == 0) return error.HeaderOnlyPack;
        var pb: [std.fs.max_path_bytes + 1]u8 = undefined;
        const raw_path = try std.fmt.bufPrint(pb[0 .. pb.len - 1], "{s}/{s}", .{ pack.dir, pack.files.items[file_idx] });
        pb[raw_path.len] = 0;
        const path: [:0]const u8 = pb[0..raw_path.len :0];
        const opened = c.open(path.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, @as(c.mode_t, 0));
        if (opened < 0) return error.EngramOpenFailed;
        break :blk opened;
    };
    errdefer _ = c.close(fd);
    if (builtin.os.tag == .macos) {
        _ = c.fcntl(fd, 48, @as(i32, 1)); // F_NOCACHE
        _ = c.fcntl(fd, 45, @as(i32, 0)); // F_RDAHEAD
    }
    const fsize = try fileSize(fd);
    if (fsize < 8) return error.TruncatedEngramShard;
    var hdr_buf: [8]u8 = undefined;
    if (!preadExact(fd, &hdr_buf, 0)) return error.TruncatedEngramShard;
    const hdr_len = std.mem.readInt(u64, &hdr_buf, .little);
    if (hdr_len == 0 or hdr_len > max_safetensors_header) return error.BadSafetensors;
    const data_start = std.math.add(u64, 8, hdr_len) catch return error.BadSafetensors;
    if (data_start > fsize) return error.TruncatedEngramShard;
    return .{ .fd = fd, .file_size = fsize, .data_start = data_start };
}

fn validateTensorRange(start: u64, nbytes: u64, shard: OpenedShard) !void {
    if (start < shard.data_start) return error.BadSafetensors;
    const end = std.math.add(u64, start, nbytes) catch return error.BadSafetensors;
    if (std.math.cast(c.off_t, end) == null) return error.BadSafetensors;
    if (end > shard.file_size) return error.TruncatedEngramShard;
}

pub const SafetensorsRows = struct {
    gpa: std.mem.Allocator,
    layers: []LayerReader,
    lut: *[65536]u16,
    stats: er.Stats = .{},

    stripes: [num_stripes]c.pthread_mutex_t = @splat(.{}),
    q_mutex: c.pthread_mutex_t = .{},
    q_cond: c.pthread_cond_t = .{},
    done_cond: c.pthread_cond_t = .{},
    rings: [max_engram_layers]Ring = @splat(.{}),
    q_total: usize = 0,
    inflight: [max_engram_layers]usize = @splat(0),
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

        var rings: [max_engram_layers]Ring = @splat(.{});
        var rings_made: usize = 0;
        errdefer for (rings[0..rings_made]) |rg| gpa.free(rg.jobs);
        for (0..layer_ids.len) |li| {
            rings[li].jobs = try gpa.alloc(Job, queue_cap);
            rings_made += 1;
        }

        var made: usize = 0;
        errdefer for (layers[0..made]) |*lr| closeLayer(gpa, lr);
        var scale_budget = opts.max_ram_scale_bytes;
        for (layer_ids, layers) |lid, *lr| {
            lr.* = try openLayer(gpa, pack, lid, opts.cache_slots, &scale_budget);
            made += 1;
        }

        self.* = .{
            .gpa = gpa,
            .layers = layers,
            .lut = lut,
            .rings = rings,
        };
        const want_workers = resolveWorkers(opts.workers);
        for (0..want_workers) |i| {
            if (std.Thread.spawn(.{ .stack_size = 512 * 1024 }, workerMain, .{self})) |th| {
                self.workers[i] = th;
                self.worker_count += 1;
            } else |_| break;
        }
        return self;
    }

    fn openLayer(gpa: std.mem.Allocator, pack: *const Pack, lid: u32, requested_cache: u32, scale_budget: *usize) !LayerReader {
        var wb: [128]u8 = undefined;
        var sb: [128]u8 = undefined;
        const wname = try std.fmt.bufPrint(&wb, "layers.{d}.engram.embed.weight", .{lid});
        const sname = try std.fmt.bufPrint(&sb, "layers.{d}.engram.embed.scale", .{lid});
        const wi = try pack.need(wname);
        const si = try pack.need(sname);
        if (wi.dtype != .f8_e4m3 or wi.rank != 2 or wi.shape[0] == 0 or wi.shape[1] != er.values) return error.BadEngramShape;
        if (si.dtype != .f8_e8m0 or si.rank != 2 or si.shape[0] != wi.shape[0] or si.shape[1] != 8) return error.BadEngramShape;
        const num_rows: u64 = wi.shape[0];
        const w_bytes = std.math.mul(u64, num_rows, er.values) catch return error.BadEngramShape;
        const s_bytes = std.math.mul(u64, num_rows, 8) catch return error.BadEngramShape;
        if (wi.nbytes != w_bytes or si.nbytes != s_bytes) return error.BadEngramShape;

        const w_shard = try openShard(pack, wi.file);
        errdefer _ = c.close(w_shard.fd);
        try validateTensorRange(wi.start, wi.nbytes, w_shard);

        const owns_s_fd = si.file != wi.file;
        const s_shard = if (owns_s_fd) try openShard(pack, si.file) else w_shard;
        errdefer if (owns_s_fd) {
            _ = c.close(s_shard.fd);
        };
        try validateTensorRange(si.start, si.nbytes, s_shard);

        var scales: []u8 = &.{};
        if (s_bytes <= scale_budget.*) {
            const slen: usize = @intCast(s_bytes);
            const buf = try gpa.alloc(u8, slen);
            errdefer gpa.free(buf);
            if (!preadExact(s_shard.fd, buf, si.start)) return error.EngramReadFailed;
            scales = buf;
            scale_budget.* -= slen;
        }
        errdefer if (scales.len > 0) gpa.free(scales);

        const cache_bits = resolveCacheBits(requested_cache, num_rows);
        const slots: usize = @as(usize, 1) << cache_bits;
        const keys = try gpa.alloc(i64, slots);
        errdefer gpa.free(keys);
        @memset(keys, empty_key);
        const vals = try gpa.alloc(u16, slots * er.values);
        errdefer gpa.free(vals);

        return .{
            .w_fd = w_shard.fd,
            .s_fd = s_shard.fd,
            .owns_s_fd = owns_s_fd,
            .w_start = wi.start,
            .s_start = si.start,
            .num_rows = num_rows,
            .cache_bits = cache_bits,
            .scales = scales,
            .keys = keys,
            .vals = vals,
        };
    }

    fn closeLayer(gpa: std.mem.Allocator, lr: *LayerReader) void {
        _ = c.close(lr.w_fd);
        if (lr.owns_s_fd) _ = c.close(lr.s_fd);
        if (lr.scales.len > 0) gpa.free(lr.scales);
        gpa.free(lr.keys);
        gpa.free(lr.vals);
    }

    pub fn cacheSlots(self: *const SafetensorsRows) usize {
        if (self.layers.len == 0) return 0;
        return @as(usize, 1) << self.layers[0].cache_bits;
    }

    pub fn deinit(self: *SafetensorsRows) void {
        _ = c.pthread_mutex_lock(&self.q_mutex);
        self.stop = true;
        _ = c.pthread_cond_broadcast(&self.q_cond);
        _ = c.pthread_mutex_unlock(&self.q_mutex);
        for (&self.workers) |*w| {
            if (w.*) |th| {
                th.join();
                w.* = null;
            }
        }
        for (self.layers) |*lr| closeLayer(self.gpa, lr);
        for (0..self.layers.len) |li| self.gpa.free(self.rings[li].jobs);
        self.gpa.free(self.layers);
        self.gpa.destroy(self.lut);
        self.gpa.destroy(self);
    }

    pub fn close(self: *SafetensorsRows) void {
        self.deinit();
    }

    pub fn source(self: *SafetensorsRows) eh.Source {
        return .{ .ptr = self, .vtable = &vtable };
    }

    const vtable: eh.Source.VTable = .{
        .issue = issueFn,
        .rows = rowsFn,
    };

    inline fn hashSlot(uid: u64, cache_bits: u6) u32 {
        const shift: u6 = @intCast(64 - @as(u7, cache_bits));
        return @intCast((uid *% 0x9E3779B97F4A7C15) >> shift);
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

        var wbuf: [er.values]u8 = undefined;
        var sbuf: [8]u8 = undefined;
        if (!preadExact(lr.w_fd, &wbuf, lr.w_start + job.uid * er.values)) {
            if (job.err_flag) |ef| ef.store(true, .release);
            return;
        }
        if (lr.scales.len > 0) {
            @memcpy(&sbuf, lr.scales[@as(usize, @intCast(job.uid)) * 8 ..][0..8]);
        } else if (!preadExact(lr.s_fd, &sbuf, lr.s_start + job.uid * 8)) {
            if (job.err_flag) |ef| ef.store(true, .release);
            return;
        }

        var decoded: [er.values]u16 = undefined;
        for (0..8) |b| {
            const sc: usize = @as(usize, sbuf[b]) << 8;
            const base = b * 32;
            for (0..32) |j| decoded[base + j] = self.lut[sc | wbuf[base + j]];
        }
        if (job.out_ptr) |dst| @memcpy(dst[0..job.dim], decoded[0..job.dim]);

        _ = c.pthread_mutex_lock(stripe);
        lr.keys[job.slot] = job.raw_id;
        @memcpy(lr.vals[@as(usize, job.slot) * er.values ..][0..er.values], &decoded);
        _ = c.pthread_mutex_unlock(stripe);
    }

    fn finishJob(self: *SafetensorsRows, li: u8) void {
        _ = c.pthread_mutex_lock(&self.q_mutex);
        self.inflight[li] -= 1;
        if (self.inflight[li] == 0) _ = c.pthread_cond_broadcast(&self.done_cond);
        _ = c.pthread_mutex_unlock(&self.q_mutex);
    }

    fn popHighestPriorityLocked(self: *SafetensorsRows) ?Job {
        for (0..self.layers.len) |li| {
            const rg = &self.rings[li];
            if (rg.count > 0) {
                const job = rg.jobs[rg.head];
                rg.head = (rg.head + 1) & queue_mask;
                rg.count -= 1;
                self.q_total -= 1;
                return job;
            }
        }
        return null;
    }

    fn workerMain(self: *SafetensorsRows) void {
        while (true) {
            _ = c.pthread_mutex_lock(&self.q_mutex);
            while (self.q_total == 0 and !self.stop) _ = c.pthread_cond_wait(&self.q_cond, &self.q_mutex);
            if (self.stop) {
                _ = c.pthread_mutex_unlock(&self.q_mutex);
                return;
            }
            const job = self.popHighestPriorityLocked().?;
            _ = c.pthread_mutex_unlock(&self.q_mutex);
            self.executeJob(job);
            self.finishJob(job.li);
        }
    }

    fn drainLayer(self: *SafetensorsRows, li: usize) void {
        while (true) {
            _ = c.pthread_mutex_lock(&self.q_mutex);
            if (self.inflight[li] == 0) {
                _ = c.pthread_mutex_unlock(&self.q_mutex);
                return;
            }
            const rg = &self.rings[li];
            if (rg.count > 0) {
                const job = rg.jobs[rg.head];
                rg.head = (rg.head + 1) & queue_mask;
                rg.count -= 1;
                self.q_total -= 1;
                _ = c.pthread_mutex_unlock(&self.q_mutex);
                self.executeJob(job);
                self.finishJob(job.li);
                continue;
            }
            _ = c.pthread_cond_wait(&self.done_cond, &self.q_mutex);
            _ = c.pthread_mutex_unlock(&self.q_mutex);
        }
    }

    fn enqueueBatch(self: *SafetensorsRows, li: usize, batch: []const Job) usize {
        _ = c.pthread_mutex_lock(&self.q_mutex);
        const rg = &self.rings[li];
        var added: usize = 0;
        for (batch) |j| {
            if (rg.count >= queue_cap) break;
            rg.jobs[rg.tail] = j;
            rg.tail = (rg.tail + 1) & queue_mask;
            rg.count += 1;
            self.q_total += 1;
            added += 1;
        }
        if (added > 0) {
            self.inflight[li] += added;
            if (added == 1) {
                _ = c.pthread_cond_signal(&self.q_cond);
            } else {
                _ = c.pthread_cond_broadcast(&self.q_cond);
            }
        }
        _ = c.pthread_mutex_unlock(&self.q_mutex);
        return added;
    }

    pub fn issue(self: *SafetensorsRows, li: usize, idx: []const i64) !void {
        if (li >= self.layers.len) return error.BadEngramRows;
        const lr = &self.layers[li];
        for (idx) |raw_id| {
            if (raw_id < 0 or @as(u64, @intCast(raw_id)) >= lr.num_rows) return error.EngramRowOutsideShard;
        }
        if (idx.len == 0 or self.worker_count == 0) return;

        var stack_jobs: [256]Job = undefined;
        var n_jobs: usize = 0;
        for (idx) |raw_id| {
            const uid: u64 = @intCast(raw_id);
            const slot = hashSlot(uid, lr.cache_bits);
            const stripe = &self.stripes[slot & (num_stripes - 1)];
            _ = c.pthread_mutex_lock(stripe);
            const hit = lr.keys[slot] == raw_id;
            _ = c.pthread_mutex_unlock(stripe);
            if (hit) continue;

            var dup = false;
            for (stack_jobs[0..n_jobs]) |j| if (j.raw_id == raw_id) {
                dup = true;
                break;
            };
            if (dup) continue;

            stack_jobs[n_jobs] = .{ .li = @intCast(li), .dim = er.values, .raw_id = raw_id, .uid = uid, .slot = slot, .out_ptr = null, .err_flag = null };
            n_jobs += 1;
            if (n_jobs == stack_jobs.len) {
                const added = self.enqueueBatch(li, stack_jobs[0..n_jobs]);
                self.stats.issued += added;
                self.stats.reads += added;
                self.stats.bytes += er.row_bytes * added;
                n_jobs = 0;
            }
        }
        if (n_jobs > 0) {
            const added = self.enqueueBatch(li, stack_jobs[0..n_jobs]);
            self.stats.issued += added;
            self.stats.reads += added;
            self.stats.bytes += er.row_bytes * added;
        }
    }

    pub fn rows(self: *SafetensorsRows, li: usize, idx: []const i64, dim: usize, out: []u16) !void {
        if (li >= self.layers.len or dim == 0 or dim > er.values or dim % 32 != 0) return error.BadEngramRows;
        const need_out = std.math.mul(usize, idx.len, dim) catch return error.BadEngramRows;
        if (out.len != need_out) return error.BadEngramRows;
        const lr = &self.layers[li];
        for (idx) |raw_id| {
            if (raw_id < 0 or @as(u64, @intCast(raw_id)) >= lr.num_rows) return error.EngramRowOutsideShard;
        }
        if (idx.len == 0) return;

        self.drainLayer(li);

        var err_flag = std.atomic.Value(bool).init(false);
        var stack_jobs: [256]Job = undefined;
        var n_jobs: usize = 0;

        for (idx, 0..) |raw_id, k| {
            const dst = out[k * dim ..][0..dim];
            const uid: u64 = @intCast(raw_id);
            const slot = hashSlot(uid, lr.cache_bits);
            const stripe = &self.stripes[slot & (num_stripes - 1)];
            _ = c.pthread_mutex_lock(stripe);
            if (lr.keys[slot] == raw_id) {
                @memcpy(dst, lr.vals[@as(usize, slot) * er.values ..][0..dim]);
                _ = c.pthread_mutex_unlock(stripe);
                self.stats.hits += 1;
                continue;
            }
            _ = c.pthread_mutex_unlock(stripe);

            const job: Job = .{
                .li = @intCast(li),
                .dim = @intCast(dim),
                .raw_id = raw_id,
                .uid = uid,
                .slot = slot,
                .out_ptr = dst.ptr,
                .err_flag = &err_flag,
            };
            self.stats.misses += 1;
            self.stats.reads += 1;
            self.stats.bytes += er.row_bytes;
            if (self.worker_count == 0) {
                self.executeJob(job);
                continue;
            }
            stack_jobs[n_jobs] = job;
            n_jobs += 1;
            if (n_jobs == stack_jobs.len) {
                self.dispatchRowsBatch(li, stack_jobs[0..n_jobs]);
                n_jobs = 0;
            }
        }
        if (n_jobs > 0) self.dispatchRowsBatch(li, stack_jobs[0..n_jobs]);
        if (err_flag.load(.acquire)) return error.EngramReadFailed;
    }

    fn dispatchRowsBatch(self: *SafetensorsRows, li: usize, batch: []const Job) void {
        const added = self.enqueueBatch(li, batch);
        for (batch[added..]) |j| self.executeJob(j);
        self.drainLayer(li);
    }

    fn issueFn(ptr: *anyopaque, li: usize, idx: []const i64) anyerror!void {
        const self: *SafetensorsRows = @ptrCast(@alignCast(ptr));
        return self.issue(li, idx);
    }

    fn rowsFn(ptr: *anyopaque, li: usize, idx: []const i64, dim: usize, out: []u16) anyerror!void {
        const self: *SafetensorsRows = @ptrCast(@alignCast(ptr));
        return self.rows(li, idx, dim, out);
    }
};
