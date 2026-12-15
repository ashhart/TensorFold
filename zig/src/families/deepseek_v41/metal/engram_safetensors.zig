//! Direct safetensors Engram row reader: RAM-resident scale tables, per-layer priority rings and 24 workers.
const std = @import("std");
const posix = std.posix;
const host = @import("dsv41");

const eh = host.engram_host;
const er = host.engram_rows;
const Pack = host.pack.Pack;

const cache_bits = 21; // 2,097,152 cached rows per layer (~1 GiB per layer, O(1) lookup)
const cache_size: usize = 1 << cache_bits;
const empty_key: i64 = -1;
const num_workers: usize = 24;
const num_stripes: usize = 512;
const queue_cap: usize = 8192; // power of 2 per layer
const queue_mask: usize = queue_cap - 1;
const max_engram_layers: usize = 4;

extern "c" fn pthread_cond_init(cond: *std.c.pthread_cond_t, attr: ?*const anyopaque) c_int;
extern "c" fn pthread_cond_destroy(cond: *std.c.pthread_cond_t) c_int;
extern "c" fn pthread_cond_wait(cond: *std.c.pthread_cond_t, mutex: *std.c.pthread_mutex_t) c_int;
extern "c" fn pthread_cond_signal(cond: *std.c.pthread_cond_t) c_int;
extern "c" fn pthread_cond_broadcast(cond: *std.c.pthread_cond_t) c_int;

const LayerReader = struct {
    fd: posix.fd_t,
    w_start: u64,
    s_start: u64,
    num_rows: u64,
    scales: []u8, // RAM-resident scale table: num_rows * 8 bytes (eliminates 50% of NVMe random IOPS!)
    keys: []i64,
    vals: []u16, // cache_size * 256 bf16 elements
};

const Job = struct {
    li: u8,
    raw_id: i64,
    uid: u64,
    slot: u32,
    out_ptr: ?[*]u16, // non-null for synchronous direct-out fill; null for background prefetch
    err_flag: ?*std.atomic.Value(bool),
};

const Ring = struct {
    jobs: []Job = &.{},
    head: usize = 0,
    tail: usize = 0,
    count: usize = 0,
};

pub const SafetensorsRows = struct {
    gpa: std.mem.Allocator,
    layers: []LayerReader,
    lut: *[65536]u16,
    stats: er.Stats = .{},

    stripes: [num_stripes]std.c.pthread_mutex_t = @splat(.{}),
    q_mutex: std.c.pthread_mutex_t = .{},
    q_cond: std.c.pthread_cond_t = undefined,
    done_cond: std.c.pthread_cond_t = undefined,
    rings: [max_engram_layers]Ring = @splat(.{}),
    q_total: usize = 0,
    inflight: [max_engram_layers]usize = @splat(0),
    stop: bool = false,
    workers: [num_workers]?std.Thread = @splat(null),

    fn preadExact(fd: posix.fd_t, dst: []u8, off: u64) bool {
        var done: usize = 0;
        while (done < dst.len) {
            const want = @min(dst.len - done, 32 * 1024 * 1024);
            const rc = std.c.pread(fd, dst.ptr + done, want, @intCast(off + done));
            if (rc <= 0) return false;
            done += @intCast(rc);
        }
        return true;
    }

    pub fn open(gpa: std.mem.Allocator, pack: *const Pack, layer_ids: []const u32) !*SafetensorsRows {
        if (layer_ids.len > max_engram_layers) return error.TooManyEngramLayers;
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
        errdefer {
            for (layers[0..made]) |*lr| {
                _ = std.c.close(lr.fd);
                if (lr.scales.len > 0) gpa.free(lr.scales);
                gpa.free(lr.keys);
                gpa.free(lr.vals);
            }
        }

        var total_scale_bytes: usize = 0;
        for (layer_ids, layers) |lid, *lr| {
            var wb: [128]u8 = undefined;
            var sb: [128]u8 = undefined;
            const wname = try std.fmt.bufPrint(&wb, "layers.{d}.engram.embed.weight", .{lid});
            const sname = try std.fmt.bufPrint(&sb, "layers.{d}.engram.embed.scale", .{lid});
            const wi = try pack.need(wname);
            const si = try pack.need(sname);
            if (wi.file != si.file) return error.EngramShardSplit;
            if (wi.rank != 2 or wi.shape[1] != 256) return error.BadEngramShape;
            if (si.rank != 2 or si.shape[0] != wi.shape[0] or si.shape[1] != 8) return error.BadEngramShape;

            var pb: [4096]u8 = undefined;
            const raw_path = try std.fmt.bufPrint(pb[0 .. pb.len - 1], "{s}/{s}", .{ pack.dir, pack.files.items[wi.file] });
            pb[raw_path.len] = 0;
            const path: [:0]const u8 = pb[0..raw_path.len :0];
            const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
            if (fd < 0) return error.EngramOpenFailed;
            errdefer _ = std.c.close(fd);

            // Sequentially load scale table into RAM (3.072 GB/layer -> 1 random NVMe read per hash instead of 2!)
            const scale_len: usize = @intCast(wi.shape[0] * 8);
            var scales: []u8 = &.{};
            if (gpa.alloc(u8, scale_len)) |buf| {
                if (preadExact(fd, buf, si.start)) {
                    scales = buf;
                    total_scale_bytes += scale_len;
                } else {
                    gpa.free(buf);
                }
            } else |_| {}
            errdefer if (scales.len > 0) gpa.free(scales);

            const keys = try gpa.alloc(i64, cache_size);
            errdefer gpa.free(keys);
            @memset(keys, empty_key);
            const vals = try gpa.alloc(u16, cache_size * 256);
            errdefer gpa.free(vals);

            lr.* = .{
                .fd = fd,
                .w_start = wi.start,
                .s_start = si.start,
                .num_rows = wi.shape[0],
                .scales = scales,
                .keys = keys,
                .vals = vals,
            };
            made += 1;
        }
        std.log.info("dsv41 engram: RAM-resident scale tables {d} MiB + {d} priority workers + {d}K-row cache/layer", .{
            total_scale_bytes >> 20, num_workers, cache_size >> 10,
        });

        self.* = .{
            .gpa = gpa,
            .layers = layers,
            .lut = lut,
            .rings = rings,
        };
        _ = pthread_cond_init(&self.q_cond, null);
        _ = pthread_cond_init(&self.done_cond, null);

        for (0..num_workers) |i| {
            self.workers[i] = std.Thread.spawn(.{ .stack_size = 512 * 1024 }, workerMain, .{self}) catch null;
        }
        return self;
    }

    pub fn close(self: *SafetensorsRows) void {
        _ = std.c.pthread_mutex_lock(&self.q_mutex);
        self.stop = true;
        _ = pthread_cond_broadcast(&self.q_cond);
        _ = std.c.pthread_mutex_unlock(&self.q_mutex);
        for (&self.workers) |*w| {
            if (w.*) |th| {
                th.join();
                w.* = null;
            }
        }
        _ = pthread_cond_destroy(&self.q_cond);
        _ = pthread_cond_destroy(&self.done_cond);
        for (self.layers) |*lr| {
            _ = std.c.close(lr.fd);
            if (lr.scales.len > 0) self.gpa.free(lr.scales);
            self.gpa.free(lr.keys);
            self.gpa.free(lr.vals);
        }
        for (0..self.layers.len) |li| {
            self.gpa.free(self.rings[li].jobs);
        }
        self.gpa.free(self.layers);
        self.gpa.destroy(self.lut);
        self.gpa.destroy(self);
    }

    pub fn source(self: *SafetensorsRows) eh.Source {
        return .{ .ptr = self, .vtable = &vtable };
    }

    const vtable: eh.Source.VTable = .{
        .issue = issueFn,
        .rows = rowsFn,
    };

    inline fn hashSlot(uid: u64) u32 {
        return @intCast((uid *% 0x9E3779B97F4A7C15) >> (64 - cache_bits));
    }

    fn executeJob(self: *SafetensorsRows, job: Job) void {
        const lr = &self.layers[job.li];
        const stripe = &self.stripes[job.slot & (num_stripes - 1)];

        _ = std.c.pthread_mutex_lock(stripe);
        if (lr.keys[job.slot] == job.raw_id) {
            if (job.out_ptr) |dst| @memcpy(dst[0..256], lr.vals[@as(usize, job.slot) * 256 ..][0..256]);
            _ = std.c.pthread_mutex_unlock(stripe);
            return;
        }
        _ = std.c.pthread_mutex_unlock(stripe);

        var wbuf: [256]u8 = undefined;
        var sbuf: [8]u8 = undefined;
        if (!preadExact(lr.fd, &wbuf, lr.w_start + job.uid * 256)) {
            if (job.err_flag) |ef| ef.store(true, .release);
            return;
        }
        if (lr.scales.len > 0) {
            @memcpy(&sbuf, lr.scales[@as(usize, @intCast(job.uid)) * 8 ..][0..8]);
        } else if (!preadExact(lr.fd, &sbuf, lr.s_start + job.uid * 8)) {
            if (job.err_flag) |ef| ef.store(true, .release);
            return;
        }

        var decoded: [256]u16 = undefined;
        for (0..8) |b| {
            const sc: usize = @as(usize, sbuf[b]) << 8;
            const base = b * 32;
            for (0..32) |j| {
                decoded[base + j] = self.lut[sc | wbuf[base + j]];
            }
        }

        if (job.out_ptr) |dst| {
            @memcpy(dst[0..256], &decoded);
        }

        _ = std.c.pthread_mutex_lock(stripe);
        lr.keys[job.slot] = job.raw_id;
        @memcpy(lr.vals[@as(usize, job.slot) * 256 ..][0..256], &decoded);
        _ = std.c.pthread_mutex_unlock(stripe);
    }

    fn finishJob(self: *SafetensorsRows, li: u8) void {
        _ = std.c.pthread_mutex_lock(&self.q_mutex);
        self.inflight[li] -= 1;
        if (self.inflight[li] == 0) {
            _ = pthread_cond_broadcast(&self.done_cond);
        }
        _ = std.c.pthread_mutex_unlock(&self.q_mutex);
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
            _ = std.c.pthread_mutex_lock(&self.q_mutex);
            while (self.q_total == 0 and !self.stop) {
                _ = pthread_cond_wait(&self.q_cond, &self.q_mutex);
            }
            if (self.q_total == 0 and self.stop) {
                _ = std.c.pthread_mutex_unlock(&self.q_mutex);
                return;
            }
            const job = self.popHighestPriorityLocked().?;
            _ = std.c.pthread_mutex_unlock(&self.q_mutex);

            self.executeJob(job);
            self.finishJob(job.li);
        }
    }

    /// Waits for layer `li`'s in-flight jobs, helping only with that layer's jobs (never a later layer's).
    fn drainLayer(self: *SafetensorsRows, li: usize) void {
        while (true) {
            _ = std.c.pthread_mutex_lock(&self.q_mutex);
            if (self.inflight[li] == 0) {
                _ = std.c.pthread_mutex_unlock(&self.q_mutex);
                return;
            }
            const rg = &self.rings[li];
            if (rg.count > 0) {
                const job = rg.jobs[rg.head];
                rg.head = (rg.head + 1) & queue_mask;
                rg.count -= 1;
                self.q_total -= 1;
                _ = std.c.pthread_mutex_unlock(&self.q_mutex);
                self.executeJob(job);
                self.finishJob(job.li);
                continue;
            }
            _ = pthread_cond_wait(&self.done_cond, &self.q_mutex);
            _ = std.c.pthread_mutex_unlock(&self.q_mutex);
        }
    }

    fn issueFn(ptr: *anyopaque, li: usize, idx: []const i64) anyerror!void {
        const self: *SafetensorsRows = @ptrCast(@alignCast(ptr));
        if (li >= self.layers.len or idx.len == 0) return;
        const lr = &self.layers[li];

        var stack_jobs: [256]Job = undefined;
        var n_jobs: usize = 0;

        for (idx) |raw_id| {
            if (raw_id < 0 or @as(u64, @intCast(raw_id)) >= lr.num_rows) continue;
            const uid: u64 = @intCast(raw_id);
            const slot = hashSlot(uid);
            const stripe = &self.stripes[slot & (num_stripes - 1)];
            _ = std.c.pthread_mutex_lock(stripe);
            const hit = (lr.keys[slot] == raw_id);
            _ = std.c.pthread_mutex_unlock(stripe);
            if (hit) continue;

            var dup = false;
            for (stack_jobs[0..n_jobs]) |j| {
                if (j.raw_id == raw_id) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;

            stack_jobs[n_jobs] = .{
                .li = @intCast(li),
                .raw_id = raw_id,
                .uid = uid,
                .slot = slot,
                .out_ptr = null,
                .err_flag = null,
            };
            n_jobs += 1;
            if (n_jobs == stack_jobs.len) {
                self.enqueueBatch(li, stack_jobs[0..n_jobs]);
                n_jobs = 0;
            }
        }
        if (n_jobs > 0) {
            self.enqueueBatch(li, stack_jobs[0..n_jobs]);
        }
    }

    fn enqueueBatch(self: *SafetensorsRows, li: usize, batch: []const Job) void {
        _ = std.c.pthread_mutex_lock(&self.q_mutex);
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
            self.stats.misses += added;
            self.stats.reads += added;
            self.stats.bytes += 256 * added;
            if (added == 1) {
                _ = pthread_cond_signal(&self.q_cond);
            } else {
                _ = pthread_cond_broadcast(&self.q_cond);
            }
        }
        _ = std.c.pthread_mutex_unlock(&self.q_mutex);
    }

    fn rowsFn(ptr: *anyopaque, li: usize, idx: []const i64, dim: usize, out: []u16) anyerror!void {
        const self: *SafetensorsRows = @ptrCast(@alignCast(ptr));
        if (li >= self.layers.len or dim != 256 or out.len < idx.len * 256) return error.BadEngramRequest;
        const lr = &self.layers[li];

        self.drainLayer(li);

        var err_flag = std.atomic.Value(bool).init(false);
        var stack_jobs: [256]Job = undefined;
        var n_jobs: usize = 0;

        for (idx, 0..) |raw_id, k| {
            const dst = out[k * 256 ..][0..256];
            if (raw_id < 0 or @as(u64, @intCast(raw_id)) >= lr.num_rows) {
                @memset(dst, 0);
                continue;
            }
            const uid: u64 = @intCast(raw_id);
            const slot = hashSlot(uid);
            const stripe = &self.stripes[slot & (num_stripes - 1)];
            _ = std.c.pthread_mutex_lock(stripe);
            if (lr.keys[slot] == raw_id) {
                @memcpy(dst, lr.vals[@as(usize, slot) * 256 ..][0..256]);
                _ = std.c.pthread_mutex_unlock(stripe);
                self.stats.hits += 1;
            } else {
                _ = std.c.pthread_mutex_unlock(stripe);
                stack_jobs[n_jobs] = .{
                    .li = @intCast(li),
                    .raw_id = raw_id,
                    .uid = uid,
                    .slot = slot,
                    .out_ptr = dst.ptr,
                    .err_flag = &err_flag,
                };
                n_jobs += 1;
                if (n_jobs == stack_jobs.len) {
                    self.enqueueBatch(li, stack_jobs[0..n_jobs]);
                    self.drainLayer(li);
                    n_jobs = 0;
                }
            }
        }
        if (n_jobs > 0) {
            self.enqueueBatch(li, stack_jobs[0..n_jobs]);
            self.drainLayer(li);
        }
        if (err_flag.load(.acquire)) return error.EngramPreadFailed;
    }
};
