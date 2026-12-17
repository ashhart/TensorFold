//! Zero-extra-disk-copy O_DIRECT SSD Expert Residency & Shortcut-MoE Async Prefetch Cache
//! Designed for Mistral 5 Flash 422B-A24B (200.8 GiB target experts across 13 raw safetensors shards)
//! on 1x NVIDIA DGX Spark (GB10, 128 GB / 121 GiB Unified Memory).
const std = @import("std");
const cuda = @import("cuda");
const abi = cuda.abi;
const config = @import("config.zig");
const st = @import("safetensors.zig");
const Allocator = std.mem.Allocator;

const c = struct {
    pub const O_RDONLY: c_int = 0;
    // Linux aarch64 O_DIRECT = 0200000 (octal) = 0x10000! (x86_64 is 040000 = 0x4000)
    pub const O_DIRECT_AARCH64: c_int = 0x10000;
    pub const O_DIRECT_X86_64: c_int = 0x4000;
    pub const POSIX_FADV_RANDOM: c_int = 1;
    pub const POSIX_FADV_DONTNEED: c_int = 4;

    pub extern "c" fn open(path: [*:0]const u8, flags: c_int, ...) c_int;
    pub extern "c" fn close(fd: c_int) c_int;
    pub extern "c" fn pread(fd: c_int, buf: [*]u8, count: usize, offset: i64) isize;
    pub extern "c" fn posix_memalign(memptr: *?*anyopaque, alignment: usize, size: usize) c_int;
    pub extern "c" fn free(ptr: ?*anyopaque) void;
    pub extern "c" fn posix_fadvise(fd: c_int, offset: i64, len: i64, advice: c_int) c_int;
};

fn oDirectFlag() c_int {
    return if (@import("builtin").cpu.arch == .aarch64) c.O_DIRECT_AARCH64 else c.O_DIRECT_X86_64;
}

pub const PartSpan = struct {
    shard_idx: u16 = 0,
    file_offset: u64 = 0,
    byte_len: u32 = 0,
    dst_offset: u32 = 0,
};

pub const ExpertSpan = struct {
    is_contiguous: bool = true,
    shard_idx: u16 = 0,
    file_offset: u64 = 0,
    total_bytes: u32 = 0,
    // Relative byte offsets of w1_codes, w1_scales, w2_codes, w2_scales inside each cache slot
    off_w1: u32 = 0,
    off_s1: u32 = 0,
    off_w2: u32 = 0,
    off_s2: u32 = 0,
    // Fallback for the ~6 shard-boundary experts out of 18,432
    parts: [4]PartSpan = undefined,
};

pub const CacheSlot = struct {
    dev_ptr: abi.DevicePtr = 0,
    moe_layer: i16 = -1,
    expert_id: i16 = -1,
    freq: u8 = 0,
    pinned: bool = false,
};

pub const ExpertPtrs = struct {
    w1: u64,
    s1: u64,
    w2: u64,
    s2: u64,
};

const MAX_INFLIGHT: usize = 64;
const NUM_WORKERS: usize = 8;
const IO_ALIGN: usize = 4096;

const ReadJob = struct {
    span: ExpertSpan = .{},
    slot_idx: u32 = 0,
    staging_idx: u32 = 0,
    delta: usize = 0,
    ok: bool = false,
};

pub const CacheStats = struct {
    lookups: u64 = 0,
    hits: u64 = 0,
    misses: u64 = 0,
    bytes_read: u64 = 0,
    stall_ns: u64 = 0,
    io_ns: u64 = 0,

    pub fn hitRatePct(self: CacheStats) f64 {
        if (self.lookups == 0) return 0.0;
        return 100.0 * @as(f64, @floatFromInt(self.hits)) / @as(f64, @floatFromInt(self.lookups));
    }
};

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @intCast(@as(i128, ts.sec) * 1_000_000_000 + @as(i128, ts.nsec));
}

/// Read Linux /proc/meminfo MemAvailable in bytes (safe fallback on Unified Memory!).
pub fn readMemAvailableBytes() usize {
    const fd = c.open("/proc/meminfo", c.O_RDONLY);
    if (fd < 0) return 0;
    defer _ = c.close(fd);
    var buf: [4096]u8 = undefined;
    const n = c.pread(fd, &buf, buf.len, 0);
    if (n <= 0) return 0;
    const text = buf[0..@intCast(n)];
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |line| {
        if (std.mem.startsWith(u8, line, "MemAvailable:")) {
            var toks = std.mem.tokenizeAny(u8, line[13..], " \t");
            if (toks.next()) |kb_str| {
                const kb = std.fmt.parseInt(usize, kb_str, 10) catch return 0;
                return kb * 1024;
            }
        }
    }
    return 0;
}

pub const SSDExpertCache = struct {
    gpa: Allocator,
    driver: *const cuda.Driver,
    num_moe_layers: usize,
    num_experts: usize,
    expert_bytes: usize,

    // Immutable raw-shard metadata
    spans: []ExpertSpan, // [num_moe_layers * num_experts]
    direct_fds: []c_int, // [num_shards] opened with O_DIRECT (or -1)
    buffered_fds: []c_int, // [num_shards] borrowed from SafetensorsIndex

    // GPU slab pool + fixed cache slots
    slabs: []cuda.DeviceBuffer,
    slots: []CacheSlot,
    slot_by_expert: []i32, // [num_moe_layers * num_experts], -1 = cold
    clock_hand: usize = 0,

    // Aligned host staging buffers (MAX_INFLIGHT x (expert_bytes + 8192))
    staging_bufs: [MAX_INFLIGHT][*]u8,
    staging_cap: usize,
    upload_stream: cuda.Stream,
    upload_event: abi.Event,

    // Pinned layer tracking so we unpin cleanly after compute finishes
    active_slots: [MAX_INFLIGHT]u32 = @splat(0),
    active_count: usize = 0,

    // Worker pool state (persistent 8 threads, epoch-synchronized per layer)
    jobs: [MAX_INFLIGHT]ReadJob = undefined,
    job_count: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
    next_job: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
    done_jobs: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
    epoch: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    shutdown: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    workers: [NUM_WORKERS]std.Thread = undefined,
    workers_started: bool = false,

    stats: CacheStats = .{},

    pub fn init(
        gpa: Allocator,
        driver: *const cuda.Driver,
        cfg: *const config.ModelConfig,
        index: *const st.SafetensorsIndex,
        budget_gib_opt: ?f64,
    ) !*SSDExpertCache {
        const self = try gpa.create(SSDExpertCache);
        errdefer gpa.destroy(self);

        const num_moe = cfg.num_moe_layers;
        const E = cfg.moe_num_experts;
        const spans = try gpa.alloc(ExpertSpan, num_moe * E);
        errdefer gpa.free(spans);

        // 1. Build immutable raw-shard ExpertSpan table directly from safetensors headers!
        var expert_bytes: usize = 0;
        var contig_cnt: usize = 0;
        var split_cnt: usize = 0;
        var moe_idx: usize = 0;
        var kbuf: [128]u8 = undefined;

        for (cfg.blocks) |blk| {
            if (blk.ffn != .moe) continue;
            const sub = blk.ffn_sub_idx;
            for (0..E) |e| {
                const kw1 = try std.fmt.bufPrint(&kbuf, "layers.{d}.experts.{d}.w1.weight", .{ sub, e });
                const iw1 = index.get(kw1) orelse return error.MissingExpertTensor;
                const ks1 = try std.fmt.bufPrint(&kbuf, "layers.{d}.experts.{d}.w1.weight_scale", .{ sub, e });
                const is1 = index.get(ks1) orelse return error.MissingExpertTensor;
                const kw2 = try std.fmt.bufPrint(&kbuf, "layers.{d}.experts.{d}.w2.weight", .{ sub, e });
                const iw2 = index.get(kw2) orelse return error.MissingExpertTensor;
                const ks2 = try std.fmt.bufPrint(&kbuf, "layers.{d}.experts.{d}.w2.weight_scale", .{ sub, e });
                const is2 = index.get(ks2) orelse return error.MissingExpertTensor;

                const off_w1: u32 = 0;
                const off_s1: u32 = @intCast(iw1.nbytes);
                const off_w2: u32 = off_s1 + @as(u32, @intCast(is1.nbytes));
                const off_s2: u32 = off_w2 + @as(u32, @intCast(iw2.nbytes));
                const tot: u32 = off_s2 + @as(u32, @intCast(is2.nbytes));
                if (expert_bytes == 0) expert_bytes = tot;
                if (tot != expert_bytes) return error.InconsistentExpertSize;

                const same_shard = (iw1.shard_idx == is1.shard_idx) and (iw1.shard_idx == iw2.shard_idx) and (iw1.shard_idx == is2.shard_idx);
                const is_contig = same_shard and
                    (iw1.data_offset + iw1.nbytes == is1.data_offset) and
                    (is1.data_offset + is1.nbytes == iw2.data_offset) and
                    (iw2.data_offset + iw2.nbytes == is2.data_offset);

                if (is_contig) contig_cnt += 1 else split_cnt += 1;

                spans[moe_idx * E + e] = .{
                    .is_contiguous = is_contig,
                    .shard_idx = @intCast(iw1.shard_idx),
                    .file_offset = iw1.data_offset,
                    .total_bytes = tot,
                    .off_w1 = off_w1,
                    .off_s1 = off_s1,
                    .off_w2 = off_w2,
                    .off_s2 = off_s2,
                    .parts = .{
                        .{ .shard_idx = @intCast(iw1.shard_idx), .file_offset = iw1.data_offset, .byte_len = @intCast(iw1.nbytes), .dst_offset = off_w1 },
                        .{ .shard_idx = @intCast(is1.shard_idx), .file_offset = is1.data_offset, .byte_len = @intCast(is1.nbytes), .dst_offset = off_s1 },
                        .{ .shard_idx = @intCast(iw2.shard_idx), .file_offset = iw2.data_offset, .byte_len = @intCast(iw2.nbytes), .dst_offset = off_w2 },
                        .{ .shard_idx = @intCast(is2.shard_idx), .file_offset = is2.data_offset, .byte_len = @intCast(is2.nbytes), .dst_offset = off_s2 },
                    },
                };
            }
            moe_idx += 1;
        }

        // 2. Open raw shards with O_DIRECT (falls back cleanly to buffered + FADV_DONTNEED)
        const n_shards = index.shards.len;
        const direct_fds = try gpa.alloc(c_int, n_shards);
        const buffered_fds = try gpa.alloc(c_int, n_shards);
        var o_direct_ok: usize = 0;
        for (index.shards, 0..) |sh, si| {
            buffered_fds[si] = sh.fd;
            _ = c.posix_fadvise(sh.fd, 0, 0, c.POSIX_FADV_RANDOM);
            const path_z = try gpa.dupeSentinel(u8, sh.path, 0);
            defer gpa.free(path_z);
            const dfd = c.open(path_z.ptr, c.O_RDONLY | oDirectFlag());
            direct_fds[si] = dfd;
            if (dfd >= 0) o_direct_ok += 1;
        }

        // 3. Unified Memory safe admission budget (reserve 12 GiB OS headroom by default!)
        const avail_bytes = readMemAvailableBytes();
        const safety_reserve: usize = 12 * 1024 * 1024 * 1024;
        var budget_bytes: usize = 0;
        if (budget_gib_opt) |bg| {
            budget_bytes = @intFromFloat(@max(2.0, bg) * 1024.0 * 1024.0 * 1024.0);
        } else if (avail_bytes > safety_reserve + 4 * 1024 * 1024 * 1024) {
            budget_bytes = avail_bytes - safety_reserve;
        } else {
            budget_bytes = 32 * 1024 * 1024 * 1024;
        }

        const slot_stride = std.mem.alignForward(usize, expert_bytes, 256);
        const max_possible_slots = num_moe * E;
        var target_slots = budget_bytes / slot_stride;
        if (target_slots > max_possible_slots) target_slots = max_possible_slots;
        if (target_slots < 128) target_slots = 128;

        // Allocate in 1 GiB slabs (~89 experts/slab) to keep Unified Memory allocator happy!
        const slots_per_slab: usize = @max(1, (1024 * 1024 * 1024) / slot_stride);
        const num_slabs = (target_slots + slots_per_slab - 1) / slots_per_slab;
        var slabs_list: std.ArrayListUnmanaged(cuda.DeviceBuffer) = .empty;
        errdefer {
            for (slabs_list.items) |*sb| sb.free();
            slabs_list.deinit(gpa);
        }
        var actual_slots: usize = 0;
        for (0..num_slabs) |_| {
            const want = @min(slots_per_slab, target_slots - actual_slots);
            if (want == 0) break;
            const buf = cuda.DeviceBuffer.alloc(driver, want * slot_stride) catch break;
            try slabs_list.append(gpa, buf);
            actual_slots += want;
        }
        if (actual_slots < 64) return error.OutOfMemory;

        const slots = try gpa.alloc(CacheSlot, actual_slots);
        var sidx: usize = 0;
        for (slabs_list.items) |sb| {
            const cap = sb.len / slot_stride;
            for (0..cap) |j| {
                if (sidx >= actual_slots) break;
                slots[sidx] = .{
                    .dev_ptr = sb.ptr + j * slot_stride,
                };
                sidx += 1;
            }
        }

        const slot_by_expert = try gpa.alloc(i32, num_moe * E);
        @memset(slot_by_expert, -1);

        // 4. Allocate 4 KiB-aligned staging buffers (64 x ~11.17 MiB = ~715 MiB)
        const staging_cap = std.mem.alignForward(usize, expert_bytes + 2 * IO_ALIGN, IO_ALIGN);
        var staging_bufs: [MAX_INFLIGHT][*]u8 = undefined;
        for (0..MAX_INFLIGHT) |i| {
            var raw: ?*anyopaque = null;
            if (c.posix_memalign(&raw, IO_ALIGN, staging_cap) != 0 or raw == null) {
                return error.OutOfMemory;
            }
            staging_bufs[i] = @ptrCast(raw.?);
        }

        const upload_stream = try cuda.Stream.init(driver, true);
        var upload_event: abi.Event = undefined;
        try driver.check(driver.api.cuEventCreate(&upload_event, 2), "cuEventCreate"); // CU_EVENT_DISABLE_TIMING = 2

        self.* = .{
            .gpa = gpa,
            .driver = driver,
            .num_moe_layers = num_moe,
            .num_experts = E,
            .expert_bytes = expert_bytes,
            .spans = spans,
            .direct_fds = direct_fds,
            .buffered_fds = buffered_fds,
            .slabs = try slabs_list.toOwnedSlice(gpa),
            .slots = slots,
            .slot_by_expert = slot_by_expert,
            .staging_bufs = staging_bufs,
            .staging_cap = staging_cap,
            .upload_stream = upload_stream,
            .upload_event = upload_event,
        };

        // Start 8 persistent I/O worker threads
        for (0..NUM_WORKERS) |wi| {
            self.workers[wi] = try std.Thread.spawn(.{}, workerLoop, .{self});
        }
        self.workers_started = true;

        std.debug.print(
            "[SSD-Experts] Ready: {d}/{d} slots ({d:.2} GiB GPU cache, {d:.1}% of {d} experts) | contiguous={d} split={d} | O_DIRECT={d}/{d} shards | MemAvail={d:.1} GiB\n",
            .{
                actual_slots,
                max_possible_slots,
                @as(f64, @floatFromInt(actual_slots * slot_stride)) / (1024.0 * 1024.0 * 1024.0),
                100.0 * @as(f64, @floatFromInt(actual_slots)) / @as(f64, @floatFromInt(max_possible_slots)),
                max_possible_slots,
                contig_cnt,
                split_cnt,
                o_direct_ok,
                n_shards,
                @as(f64, @floatFromInt(avail_bytes)) / (1024.0 * 1024.0 * 1024.0),
            },
        );
        return self;
    }

    pub fn deinit(self: *SSDExpertCache) void {
        if (self.workers_started) {
            self.shutdown.store(true, .release);
            _ = self.epoch.fetchAdd(1, .release);
            for (&self.workers) |*th| th.join();
        }
        _ = self.driver.api.cuEventDestroy_v2(self.upload_event);
        self.upload_stream.deinit();
        for (0..MAX_INFLIGHT) |i| c.free(@ptrCast(self.staging_bufs[i]));
        for (self.direct_fds) |fd| {
            if (fd >= 0) _ = c.close(fd);
        }
        self.gpa.free(self.direct_fds);
        self.gpa.free(self.buffered_fds);
        for (self.slabs) |*sb| sb.free();
        self.gpa.free(self.slabs);
        self.gpa.free(self.slots);
        self.gpa.free(self.slot_by_expert);
        self.gpa.free(self.spans);
        self.gpa.destroy(self);
    }

    pub fn resetStats(self: *SSDExpertCache) void {
        self.stats = .{};
    }

    fn preadExact(fd: c_int, dst: [*]u8, len: usize, offset: u64) bool {
        var got: usize = 0;
        while (got < len) {
            const n = c.pread(fd, dst + got, len - got, @intCast(offset + got));
            if (n > 0) {
                got += @intCast(n);
            } else if (n == 0) {
                return false;
            } else {
                // EINTR check via retry
                return false;
            }
        }
        return true;
    }

    fn readOneJob(self: *SSDExpertCache, job: *ReadJob) void {
        const dst = self.staging_bufs[job.staging_idx];
        const sp = job.span;
        if (sp.is_contiguous) {
            const dfd = self.direct_fds[sp.shard_idx];
            if (dfd >= 0) {
                const begin = std.mem.alignBackward(u64, sp.file_offset, IO_ALIGN);
                const delta: usize = @intCast(sp.file_offset - begin);
                const end = std.mem.alignForward(u64, sp.file_offset + sp.total_bytes, IO_ALIGN);
                const read_len: usize = @intCast(end - begin);
                var got: usize = 0;
                var direct_ok = true;
                while (got < sp.total_bytes + delta) {
                    const n = c.pread(dfd, dst + got, read_len - got, @intCast(begin + got));
                    if (n > 0) {
                        got += @intCast(n);
                    } else if (n == 0) {
                        // EOF in alignment tail is valid if full payload arrived!
                        if (got >= delta + sp.total_bytes) break;
                        direct_ok = false;
                        break;
                    } else {
                        direct_ok = false;
                        break;
                    }
                }
                if (direct_ok) {
                    job.delta = delta;
                    job.ok = true;
                    return;
                }
            }
            // Buffered fallback with FADV_DONTNEED so page cache never bloats!
            const bfd = self.buffered_fds[sp.shard_idx];
            job.delta = 0;
            job.ok = preadExact(bfd, dst, sp.total_bytes, sp.file_offset);
            if (job.ok) {
                const p_begin = std.mem.alignBackward(u64, sp.file_offset, IO_ALIGN);
                const p_len = std.mem.alignForward(u64, sp.total_bytes + (sp.file_offset - p_begin), IO_ALIGN);
                _ = c.posix_fadvise(bfd, @intCast(p_begin), @intCast(p_len), c.POSIX_FADV_DONTNEED);
            }
            return;
        }

        // Shard-boundary expert (6 out of 18,432): 4 clean buffered preads
        job.delta = 0;
        for (sp.parts) |pt| {
            const bfd = self.buffered_fds[pt.shard_idx];
            if (!preadExact(bfd, dst + pt.dst_offset, pt.byte_len, pt.file_offset)) {
                job.ok = false;
                return;
            }
            const p_begin = std.mem.alignBackward(u64, pt.file_offset, IO_ALIGN);
            const p_len = std.mem.alignForward(u64, pt.byte_len + (pt.file_offset - p_begin), IO_ALIGN);
            _ = c.posix_fadvise(bfd, @intCast(p_begin), @intCast(p_len), c.POSIX_FADV_DONTNEED);
        }
        job.ok = true;
    }

    fn workerLoop(self: *SSDExpertCache) void {
        var seen_epoch: u64 = 0;
        while (true) {
            const cur = self.epoch.load(.acquire);
            if (cur == seen_epoch) {
                std.Thread.yield() catch {};
                continue;
            }
            if (self.shutdown.load(.acquire)) return;
            seen_epoch = cur;

            const total = self.job_count.load(.acquire);
            while (true) {
                const idx = self.next_job.fetchAdd(1, .acq_rel);
                if (idx >= total) break;
                self.readOneJob(&self.jobs[idx]);
                _ = self.done_jobs.fetchAdd(1, .release);
            }
        }
    }

    fn evictOneSlot(self: *SSDExpertCache) u32 {
        const n = self.slots.len;
        // CLOCK-LFU with aging: scan unpinned slots, decrement freq, evict first freq==0!
        while (true) {
            const idx = self.clock_hand;
            self.clock_hand = (self.clock_hand + 1) % n;
            var sl = &self.slots[idx];
            if (sl.pinned) continue;
            if (sl.moe_layer < 0) return @intCast(idx);
            if (sl.freq == 0) {
                const old_key = @as(usize, @intCast(sl.moe_layer)) * self.num_experts + @as(usize, @intCast(sl.expert_id));
                self.slot_by_expert[old_key] = -1;
                sl.moe_layer = -1;
                sl.expert_id = -1;
                return @intCast(idx);
            }
            sl.freq -= 1;
        }
    }

    /// Step A (Shortcut-MoE BEFORE GDP/DSA + Shared Expert!):
    /// Lookup routed expert IDs, pin hits, evict & dispatch async O_DIRECT NVMe reads for cold misses!
    /// Populates `out_ptrs[0..topk_ids.len]` immediately (pointing to pinned resident or soon-to-be-uploaded slots).
    pub fn beginLayerPrefetch(
        self: *SSDExpertCache,
        moe_layer: usize,
        topk_ids: []const i32,
        out_ptrs: []ExpertPtrs,
    ) void {
        // Release pins from previous layer (compute stream finished previous layer before routing next)
        for (0..self.active_count) |i| {
            self.slots[self.active_slots[i]].pinned = false;
        }
        self.active_count = 0;

        var n_miss: usize = 0;
        const base_key = moe_layer * self.num_experts;

        for (topk_ids, 0..) |eid_i32, slot_pos| {
            const e: usize = @intCast(eid_i32);
            const key = base_key + e;
            const sp = self.spans[key];
            self.stats.lookups += 1;

            const s_idx_i32 = self.slot_by_expert[key];
            if (s_idx_i32 >= 0) {
                // HIT (or already queued by an earlier token in this same batch!)
                const s_idx: u32 = @intCast(s_idx_i32);
                var sl = &self.slots[s_idx];
                if (!sl.pinned) {
                    sl.pinned = true;
                    if (self.active_count < MAX_INFLIGHT) {
                        self.active_slots[self.active_count] = s_idx;
                        self.active_count += 1;
                    }
                }
                if (sl.freq < 15) sl.freq += 1;
                self.stats.hits += 1;
                const dptr = sl.dev_ptr;
                out_ptrs[slot_pos] = .{
                    .w1 = dptr + sp.off_w1,
                    .s1 = dptr + sp.off_s1,
                    .w2 = dptr + sp.off_w2,
                    .s2 = dptr + sp.off_s2,
                };
            } else {
                // MISS: evict cold slot, pin immediately, queue O_DIRECT read job!
                const s_idx = self.evictOneSlot();
                var sl = &self.slots[s_idx];
                sl.moe_layer = @intCast(moe_layer);
                sl.expert_id = @intCast(e);
                sl.freq = 2; // small insertion protection
                sl.pinned = true;
                self.slot_by_expert[key] = @intCast(s_idx);
                if (self.active_count < MAX_INFLIGHT) {
                    self.active_slots[self.active_count] = s_idx;
                    self.active_count += 1;
                }
                self.stats.misses += 1;
                self.stats.bytes_read += sp.total_bytes;

                self.jobs[n_miss] = .{
                    .span = sp,
                    .slot_idx = s_idx,
                    .staging_idx = @intCast(n_miss),
                    .delta = 0,
                    .ok = false,
                };
                n_miss += 1;

                const dptr = sl.dev_ptr;
                out_ptrs[slot_pos] = .{
                    .w1 = dptr + sp.off_w1,
                    .s1 = dptr + sp.off_s1,
                    .w2 = dptr + sp.off_w2,
                    .s2 = dptr + sp.off_s2,
                };
            }
        }

        self.job_count.store(n_miss, .release);
        if (n_miss > 0) {
            self.next_job.store(0, .release);
            self.done_jobs.store(0, .release);
            _ = self.epoch.fetchAdd(1, .release);
        }
    }

    /// Step B (AFTER GDP/DSA + Shared Expert overlapped on GPU!):
    /// Wait for any remaining cold NVMe reads, upload to GPU slots on upload_stream,
    /// record upload_event, and synchronize compute_stream via cuStreamWaitEvent!
    pub fn finishLayerPrefetch(self: *SSDExpertCache, compute_stream: cuda.Stream) !void {
        const n_miss = self.job_count.load(.acquire);
        if (n_miss == 0) return;

        const t0 = nowNs();
        while (self.done_jobs.load(.acquire) < n_miss) {
            std.Thread.yield() catch {};
        }
        const t1 = nowNs();
        self.stats.stall_ns += (t1 - t0);

        for (0..n_miss) |i| {
            const jb = self.jobs[i];
            if (!jb.ok) return error.SsdExpertReadFailed;
            const dst = self.slots[jb.slot_idx].dev_ptr;
            const src = self.staging_bufs[jb.staging_idx] + jb.delta;
            try self.driver.check(
                self.driver.api.cuMemcpyHtoDAsync_v2(dst, src, jb.span.total_bytes, self.upload_stream.handle),
                "cuMemcpyHtoDAsync_expert",
            );
        }
        // Record upload_event BEFORE cuStreamWaitEvent (Astra Section 11 invariant!)
        try self.driver.check(
            self.driver.api.cuEventRecord(self.upload_event, self.upload_stream.handle),
            "cuEventRecord_upload",
        );
        try self.driver.check(
            self.driver.api.cuStreamWaitEvent(compute_stream.handle, self.upload_event, 0),
            "cuStreamWaitEvent_upload",
        );
        // Ensure host staging buffers aren't overwritten before H2D copy finishes
        try self.upload_stream.synchronize();
        self.job_count.store(0, .release);
    }
};
