//! Zero-page-cache-bloat async O_DIRECT Linux AIO reader for NVMe-backed PLE / N-gram tables,
//! paired with a strictly bounded in-process direct-mapped row cache (default 64 MiB static RAM,
//! 0 bytes OS page-cache growth forever).
//!
//! Policy:
//!   - TF_THOR_PLE_ODIRECT=0    -> disabled (reverts cleanly to buffered positional pread)
//!   - TF_THOR_PLE_ODIRECT=1    -> forced ON (when Linux, modelopt .fp8/.nvfp4, read_mode == .pread)
//!   - Unset                    -> default ON on Linux when TF_FLASHNEXT_TABLE_WARM is OFF (0/unset) and read_mode == .pread.
//!                                 When TF_FLASHNEXT_TABLE_WARM=1, stays OFF so hot page-cache RAM is used directly.
//!   - TF_THOR_PLE_CACHE_MB=<N> -> bounded in-process raw-row cache in MiB (default 64, 0 disables; never grows past N MiB).
//!   - Automatic fallback       -> probes O_DIRECT open + io_setup + 1 aligned 4 KiB AIO read at init; if the host
//!                                 filesystem or bind-mount rejects O_DIRECT/AIO (e.g. tmpfs/9p/EINVAL), returns null
//!                                 cleanly and falls back to buffered pread.
const std = @import("std");
const builtin = @import("builtin");
const core = @import("core");
const platform = @import("sys");
const ple_fp8 = @import("cuda_ple_fp8.zig");
const ple_reader = @import("cuda_ple_reader.zig");

pub const env = "TF_THOR_PLE_ODIRECT";
pub const cache_env = "TF_THOR_PLE_CACHE_MB";
pub const default_cache_mb: usize = 512;
pub const block_align: u64 = 4096;
/// 8 KiB per DMA slot handles any <= 4096-byte row span even when straddling a 4 KiB page boundary.
pub const slot_bytes: usize = 8192;
/// Up to 2048 unique 4 KiB-aligned NVMe pages in a single io_submit (eliminates multi-trip NVMe latency at C32/C64; 16 MiB DMA buffer).
pub const default_max_batch: usize = 2048;
const max_shards: usize = 128;

fn isTrue(v: ?[]const u8) bool {
    const s = v orelse return false;
    return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
}

fn isFalse(v: ?[]const u8) bool {
    const s = v orelse return false;
    return std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false");
}

fn envSlice(name: [*:0]const u8) ?[]const u8 {
    return if (std.c.getenv(name)) |v| std.mem.span(v) else null;
}

/// Policy: explicit TF_THOR_PLE_ODIRECT wins; unset defaults ON iff TABLE_WARM is OFF.
pub fn wanted(explicit: ?[]const u8, table_warm: bool) bool {
    if (isFalse(explicit)) return false;
    if (isTrue(explicit)) return true;
    return !table_warm;
}

pub fn wantedEnv() bool {
    const warm = platform.environment.read(bool, "TF_FLASHNEXT_TABLE_WARM", false) catch false;
    return wanted(envSlice(env), warm);
}

pub fn cacheMbFrom(raw: ?[]const u8) usize {
    const s = raw orelse return default_cache_mb;
    const v = std.fmt.parseInt(usize, s, 10) catch return default_cache_mb;
    return @min(v, 512);
}

inline fn cacheSlot(row_id: i64, mask: usize) usize {
    var x: u64 = @bitCast(row_id);
    x ^= x >> 30;
    x *%= 0xbf58476d1ce4e5b9;
    x ^= x >> 27;
    x *%= 0x94d049bb133111eb;
    x ^= x >> 31;
    return @intCast(x & mask);
}

/// Linux kernel ABI `struct iocb` (<linux/aio_abi.h>, 64 bytes on 64-bit LE).
const IoCb = extern struct {
    aio_data: u64 = 0,
    aio_key: u32 = 0,
    aio_rw_flags: u32 = 0,
    aio_lio_opcode: u16 = 0, // IOCB_CMD_PREAD = 0
    aio_reqprio: i16 = 0,
    aio_fildes: u32 = 0,
    aio_buf: u64 = 0,
    aio_nbytes: u64 = 0,
    aio_offset: i64 = 0,
    aio_reserved2: u64 = 0,
    aio_flags: u32 = 0,
    aio_resfd: u32 = 0,
};

/// Linux kernel ABI `struct io_event` (<linux/aio_abi.h>, 32 bytes).
const IoEvent = extern struct {
    data: u64 = 0,
    obj: u64 = 0,
    res: i64 = 0,
    res2: i64 = 0,
};

comptime {
    std.debug.assert(@sizeOf(IoCb) == 64 and @sizeOf(IoEvent) == 32);
}

const PageReq = struct {
    fd: u32,
    aligned_off: u64,
    aligned_len: u32,
    got: usize = 0,
};

const SpanRef = struct {
    page_idx: u16 = 0,
    lead: u16 = 0,
    len: u16 = 0,
};

const RowJob = struct {
    out_idx: usize,
    row_id: i64,
    shard: u16,
    local: usize,
    codes: SpanRef,
    scales: SpanRef = .{},
    has_scales: bool = false,
};

pub const DirectAio = struct {
    gpa: std.mem.Allocator,
    mutex: std.atomic.Mutex = .unlocked,
    ctx_id: usize = 0,
    max_batch: usize = 0,
    fds: []std.c.fd_t = &.{},
    shard_fd: [max_shards]u32 = @splat(0),
    dma: []align(block_align) u8 = &.{},
    iocbs: []IoCb = &.{},
    iocb_ptrs: []*IoCb = &.{},
    events: []IoEvent = &.{},
    pages: []PageReq = &.{},
    jobs: []RowJob = &.{},
    // Strictly bounded direct-mapped in-process raw-row cache (allocated once, 0 OS page-cache bloat).
    cache_tags: []i64 = &.{},
    cache_data: []u8 = &.{},
    cache_mask: usize = 0,
    cache_codes_len: usize = 0,
    cache_scales_len: usize = 0,
    cache_stride: usize = 0,
    evict_way: u64 = 0,
    /// Monotonic stats for diagnostics / testing.
    batches: std.atomic.Value(u64) = .init(0),
    pages_read: std.atomic.Value(u64) = .init(0),
    pages_deduped: std.atomic.Value(u64) = .init(0),
    cache_hits: std.atomic.Value(u64) = .init(0),
    cache_misses: std.atomic.Value(u64) = .init(0),
    // Persistent worker state (eliminates per-round pthread_create and enables async background prefetch).
    worker_mu: std.Io.Mutex = .init,
    worker_cv: std.Io.Condition = .init,
    worker_thread: ?std.Thread = null,
    worker_stop: bool = false,
    gather_ctx: ?*anyopaque = null,
    gather_fn: ?*const fn (*anyopaque) void = null,
    gather_done: bool = true,
    warm_g: ?*const anyopaque = null,
    warm_fn: ?*const fn (*DirectAio, *const anyopaque, []const i64) void = null,
    warm_n: usize = 0,
    warm_ids: [default_max_batch]i64 = undefined,

    /// Initialize O_DIRECT Linux AIO over `g.files` when eligible and supported by the host filesystem; else null.
    pub fn init(gpa: std.mem.Allocator, g: anytype) ?*DirectAio {
        if (comptime builtin.os.tag != .linux) return null;
        if (!wantedEnv()) return null;
        if (g.format == .mlx or g.read_mode != .pread) return null;
        if (g.files.items.len == 0 or g.hash.shards == 0) return null;

        const self = gpa.create(DirectAio) catch return null;
        self.* = .{ .gpa = gpa };
        if (!self.setupLinux(g)) {
            self.destroy();
            return null;
        }
        const cache_mib = (self.cache_data.len + self.cache_tags.len * @sizeOf(i64)) >> 20;
        std.log.info("n-gram table: O_DIRECT Linux AIO active ({d} files, qd={d}, bounded row cache {d} MiB, zero page-cache bloat; {s}=0 disables)", .{ self.fds.len, self.max_batch, cache_mib, env });
        return self;
    }

    fn setupLinux(self: *DirectAio, g: anytype) bool {
        if (comptime builtin.os.tag != .linux) return false;
        const linux = std.os.linux;

        // 1. Open every unique safetensors shard file with O_RDONLY | O_CLOEXEC | O_DIRECT.
        self.fds = self.gpa.alloc(std.c.fd_t, g.files.items.len) catch return false;
        @memset(self.fds, -1);
        for (g.files.items, 0..) |*o, fi| {
            const path_z = self.gpa.dupeSentinel(u8, o.file.path, 0) catch return false;
            defer self.gpa.free(path_z);
            const fd = platform.c.open(path_z, .{ .ACCMODE = .RDONLY, .CLOEXEC = true, .DIRECT = true });
            if (fd < 0) return false;
            self.fds[fi] = fd;
        }

        // 2. Map each logical shard [0..g.hash.shards) to its O_DIRECT fd.
        for (0..g.hash.shards) |shard| {
            const handle = g.readers[shard].file.handle;
            var found = false;
            for (g.files.items, 0..) |*o, fi| {
                if (o.file.file.handle == handle) {
                    self.shard_fd[shard] = @intCast(self.fds[fi]);
                    found = true;
                    break;
                }
            }
            if (!found) return false;
        }

        // 3. Create kernel AIO context (try 2048, gracefully fall back if aio-max-nr is tight).
        var qd: usize = 0;
        for ([_]usize{ default_max_batch, 1024, 512, 256, 128 }) |cand| {
            var ctx: usize = 0;
            const rc: isize = @bitCast(linux.syscall2(.io_setup, cand, @intFromPtr(&ctx)));
            if (rc == 0) {
                self.ctx_id = ctx;
                qd = cand;
                break;
            }
        }
        if (qd == 0) return false;
        self.max_batch = qd;

        // 4. Allocate 4 KiB-aligned DMA bounce buffer + reusable AIO scratch arrays.
        self.dma = self.gpa.alignedAlloc(u8, .fromByteUnits(block_align), qd * slot_bytes) catch return false;
        self.iocbs = self.gpa.alloc(IoCb, qd) catch return false;
        self.iocb_ptrs = self.gpa.alloc(*IoCb, qd) catch return false;
        self.events = self.gpa.alloc(IoEvent, qd) catch return false;
        self.pages = self.gpa.alloc(PageReq, qd) catch return false;
        self.jobs = self.gpa.alloc(RowJob, qd) catch return false;

        // 5. Probe 1 aligned 4 KiB O_DIRECT AIO read on fd[0] at offset 0 (catches tmpfs/9p/overlay EINVAL).
        self.iocbs[0] = .{
            .aio_data = 0,
            .aio_lio_opcode = 0,
            .aio_fildes = @intCast(self.fds[0]),
            .aio_buf = @intFromPtr(self.dma.ptr),
            .aio_nbytes = block_align,
            .aio_offset = 0,
        };
        self.iocb_ptrs[0] = &self.iocbs[0];
        const sub: isize = @bitCast(linux.syscall3(.io_submit, self.ctx_id, 1, @intFromPtr(self.iocb_ptrs.ptr)));
        if (sub != 1) return false;
        while (true) {
            const got: isize = @bitCast(linux.syscall5(.io_getevents, self.ctx_id, 1, 1, @intFromPtr(self.events.ptr), 0));
            if (got == -@as(isize, @intFromEnum(linux.E.INTR))) continue;
            if (got != 1 or self.events[0].res < 0) return false;
            break;
        }

        // 6. Initialize strictly bounded in-process direct-mapped row cache (optional; OOM degrades gracefully to uncached).
        const cache_mb = cacheMbFrom(envSlice(cache_env));
        const sp0 = g.readers[0].spans(0);
        const c_len: usize = @intCast(sp0[0].len);
        const s_len: usize = @intCast(sp0[1].len);
        const stride = c_len + s_len;
        if (cache_mb > 0 and stride > 0 and stride <= 1024) {
            const target_slots = (cache_mb << 20) / stride;
            var slots: usize = 1024;
            while (slots * 2 <= target_slots) slots *= 2;
            if (slots >= 1024) {
                if (self.gpa.alloc(i64, slots)) |tags| {
                    if (self.gpa.alloc(u8, slots * stride)) |data| {
                        @memset(tags, -1);
                        self.cache_tags = tags;
                        self.cache_data = data;
                        self.cache_mask = slots - 1;
                        self.cache_codes_len = c_len;
                        self.cache_scales_len = s_len;
                        self.cache_stride = stride;
                    } else |_| self.gpa.free(tags);
                } else |_| {}
            }
        }
        return true;
    }

    pub fn destroy(self: *DirectAio) void {
        self.stopWorker();
        if (comptime builtin.os.tag == .linux) {
            if (self.ctx_id != 0) _ = std.os.linux.syscall1(.io_destroy, self.ctx_id);
        }
        for (self.fds) |fd| if (fd >= 0) {
            _ = platform.c.close(fd);
        };
        if (self.cache_data.len != 0) self.gpa.free(self.cache_data);
        if (self.cache_tags.len != 0) self.gpa.free(self.cache_tags);
        if (self.fds.len != 0) self.gpa.free(self.fds);
        if (self.dma.len != 0) self.gpa.free(self.dma);
        if (self.iocbs.len != 0) self.gpa.free(self.iocbs);
        if (self.iocb_ptrs.len != 0) self.gpa.free(self.iocb_ptrs);
        if (self.events.len != 0) self.gpa.free(self.events);
        if (self.pages.len != 0) self.gpa.free(self.pages);
        if (self.jobs.len != 0) self.gpa.free(self.jobs);
        self.gpa.destroy(self);
    }

    /// Gather all distinct rows `heads` of `ids` into `out` via bounded row cache + batched O_DIRECT Linux AIO (bit-exact vs pread/mmap).
    pub fn gather(self: *DirectAio, g: anytype, ids: []const i64, heads: []const usize, out: []u16) !void {
        if (comptime builtin.os.tag != .linux) return error.Unsupported;
        if (heads.len == 0) return;

        while (!self.mutex.tryLock()) std.atomic.spinLoopHint();
        defer self.mutex.unlock();

        const dh = g.hash.dh;
        const has_cache = self.cache_tags.len != 0;
        var n_pages: usize = 0;
        var n_jobs: usize = 0;
        var hits: u64 = 0;
        var misses: u64 = 0;

        for (heads) |out_idx| {
            const row_id = ids[out_idx];
            const loc = try g.hash.locate(row_id);
            const r = g.readers[loc.shard];
            const row_out = out[out_idx * dh ..][0..dh];
            // Validate bounds and aliasing identically to ple_reader.Reader.read.
            try validateRow(r, loc.local, row_out);

            // Fast path: 2-way set-associative in-process raw-row cache (0 OS page-cache bloat, bit-exact!).
            if (has_cache) {
                const slot0 = cacheSlot(row_id, self.cache_mask) & ~@as(usize, 1);
                const hit_slot: ?usize = if (self.cache_tags[slot0] == row_id) slot0 else if (self.cache_tags[slot0 + 1] == row_id) slot0 + 1 else null;
                if (hit_slot) |slot| {
                    const entry = self.cache_data[slot * self.cache_stride ..][0..self.cache_stride];
                    const codes = entry[0..self.cache_codes_len];
                    switch (r.table) {
                        .fp8 => |t| ple_fp8.decodeRow(t.lut, codes, row_out),
                        .nvfp4 => |t| {
                            const scales = entry[self.cache_codes_len..][0..self.cache_scales_len];
                            const local: core.nvfp4_rows.Table = .{ .codes = codes, .scales = scales, .width = t.width, .rows = 1, .global = t.global };
                            try local.gather(&.{0}, row_out);
                        },
                    }
                    hits += 1;
                    continue;
                }
            }
            misses += 1;

            const spans = r.spans(loc.local);
            const has_scales = spans[1].len != 0;
            const c_span = alignSpan(spans[0].at, spans[0].len);
            const s_span = if (has_scales) alignSpan(spans[1].at, spans[1].len) else AlignedSpan{};

            // Guard extreme synthetic widths (> 4096 B) via exact positional fallback.
            if (c_span.aligned_len > slot_bytes or (has_scales and s_span.aligned_len > slot_bytes)) {
                if (n_jobs > 0) {
                    try self.flushBatch(g, n_pages, n_jobs, out);
                    n_pages = 0;
                    n_jobs = 0;
                }
                try r.read(g.gpa, loc.local, row_out);
                continue;
            }

            const need_pages: usize = if (has_scales) 2 else 1;
            if (n_pages + need_pages > self.max_batch or n_jobs + 1 > self.jobs.len) {
                try self.flushBatch(g, n_pages, n_jobs, out);
                n_pages = 0;
                n_jobs = 0;
            }

            const fd = self.shard_fd[loc.shard];
            const codes_ref = self.addPage(&n_pages, fd, spans[0].at, @intCast(spans[0].len), c_span);
            var scales_ref: SpanRef = .{};
            if (has_scales) {
                scales_ref = self.addPage(&n_pages, fd, spans[1].at, @intCast(spans[1].len), s_span);
            }
            self.jobs[n_jobs] = .{
                .out_idx = out_idx,
                .row_id = row_id,
                .shard = @intCast(loc.shard),
                .local = loc.local,
                .codes = codes_ref,
                .scales = scales_ref,
                .has_scales = has_scales,
            };
            n_jobs += 1;
        }
        if (n_jobs > 0) try self.flushBatch(g, n_pages, n_jobs, out);
        if (hits > 0) _ = self.cache_hits.fetchAdd(hits, .monotonic);
        if (misses > 0) _ = self.cache_misses.fetchAdd(misses, .monotonic);
    }

    pub const AlignedSpan = struct { aligned_off: u64 = 0, aligned_len: u32 = 0 };

    pub inline fn alignSpan(at: u64, len: u64) AlignedSpan {
        const lo = at & ~(block_align - 1);
        const hi = std.mem.alignForward(u64, at + len, block_align);
        return .{ .aligned_off = lo, .aligned_len = @intCast(hi - lo) };
    }

    /// Coalesce adjacent sorted rows that fall inside an already-queued 4 KiB/8 KiB DMA page.
    fn addPage(self: *DirectAio, n_pages: *usize, fd: u32, at: u64, len: u16, sp: AlignedSpan) SpanRef {
        const lookback = @min(n_pages.*, 8);
        var k: usize = 0;
        while (k < lookback) : (k += 1) {
            const idx = n_pages.* - 1 - k;
            const p = self.pages[idx];
            if (p.fd == fd and at >= p.aligned_off and at + len <= p.aligned_off + p.aligned_len) {
                _ = self.pages_deduped.fetchAdd(1, .monotonic);
                return .{ .page_idx = @intCast(idx), .lead = @intCast(at - p.aligned_off), .len = len };
            }
        }
        const idx = n_pages.*;
        self.pages[idx] = .{ .fd = fd, .aligned_off = sp.aligned_off, .aligned_len = sp.aligned_len };
        n_pages.* = idx + 1;
        return .{ .page_idx = @intCast(idx), .lead = @intCast(at - sp.aligned_off), .len = len };
    }

    fn flushBatch(self: *DirectAio, g: anytype, n_pages: usize, n_jobs: usize, out: []u16) !void {
        if (comptime builtin.os.tag != .linux) return error.Unsupported;
        const linux = std.os.linux;

        for (0..n_pages) |i| {
            const p = self.pages[i];
            self.iocbs[i] = .{
                .aio_data = i,
                .aio_lio_opcode = 0,
                .aio_fildes = p.fd,
                .aio_buf = @intFromPtr(self.dma.ptr + i * slot_bytes),
                .aio_nbytes = p.aligned_len,
                .aio_offset = @intCast(p.aligned_off),
            };
            self.iocb_ptrs[i] = &self.iocbs[i];
        }

        // Submit all n_pages in parallel (handling partial submission or EINTR/EAGAIN cleanly).
        var submitted: usize = 0;
        var reaped: usize = 0;
        while (submitted < n_pages) {
            const rem = n_pages - submitted;
            const rc: isize = @bitCast(linux.syscall3(.io_submit, self.ctx_id, rem, @intFromPtr(self.iocb_ptrs.ptr + submitted)));
            if (rc > 0) {
                submitted += @intCast(rc);
                continue;
            }
            if (rc == -@as(isize, @intFromEnum(linux.E.INTR))) continue;
            if (rc == -@as(isize, @intFromEnum(linux.E.AGAIN)) and submitted > reaped) {
                try self.reap(submitted - reaped, &reaped);
                continue;
            }
            // Wait out any already-submitted requests before falling back to buffered pread.
            if (submitted > reaped) self.reap(submitted - reaped, &reaped) catch {};
            return self.fallbackDecode(g, n_jobs, out);
        }

        while (reaped < n_pages) {
            self.reap(n_pages - reaped, &reaped) catch {
                return self.fallbackDecode(g, n_jobs, out);
            };
        }

        _ = self.batches.fetchAdd(1, .monotonic);
        _ = self.pages_read.fetchAdd(n_pages, .monotonic);

        // Decode every row bit-identically to ple_reader.Reader.read and populate bounded row cache.
        const dh = g.hash.dh;
        const has_cache = self.cache_tags.len != 0;
        for (self.jobs[0..n_jobs]) |job| {
            const r = g.readers[job.shard];
            const row_out = out[job.out_idx * dh ..][0..dh];
            const cp = self.pages[job.codes.page_idx];
            if (@as(usize, job.codes.lead) + job.codes.len > cp.got) return error.PleShortRead;
            const codes = self.dma[@as(usize, job.codes.page_idx) * slot_bytes + job.codes.lead ..][0..job.codes.len];
            switch (r.table) {
                .fp8 => |t| {
                    if (has_cache and codes.len == self.cache_codes_len) {
                        const slot0 = cacheSlot(job.row_id, self.cache_mask) & ~@as(usize, 1);
                        const slot = if (self.cache_tags[slot0] < 0) slot0 else if (self.cache_tags[slot0 + 1] < 0) slot0 + 1 else blk: {
                            self.evict_way +%= 1;
                            break :blk slot0 + @as(usize, @intCast(self.evict_way & 1));
                        };
                        @memcpy(self.cache_data[slot * self.cache_stride ..][0..codes.len], codes);
                        self.cache_tags[slot] = job.row_id;
                    }
                    ple_fp8.decodeRow(t.lut, codes, row_out);
                },
                .nvfp4 => |t| {
                    const sp = self.pages[job.scales.page_idx];
                    if (@as(usize, job.scales.lead) + job.scales.len > sp.got) return error.PleShortRead;
                    const scales = self.dma[@as(usize, job.scales.page_idx) * slot_bytes + job.scales.lead ..][0..job.scales.len];
                    if (has_cache and codes.len == self.cache_codes_len and scales.len == self.cache_scales_len) {
                        const slot0 = cacheSlot(job.row_id, self.cache_mask) & ~@as(usize, 1);
                        const slot = if (self.cache_tags[slot0] < 0) slot0 else if (self.cache_tags[slot0 + 1] < 0) slot0 + 1 else blk: {
                            self.evict_way +%= 1;
                            break :blk slot0 + @as(usize, @intCast(self.evict_way & 1));
                        };
                        const dst = self.cache_data[slot * self.cache_stride ..][0..self.cache_stride];
                        @memcpy(dst[0..codes.len], codes);
                        @memcpy(dst[codes.len..][0..scales.len], scales);
                        self.cache_tags[slot] = job.row_id;
                    }
                    const local: core.nvfp4_rows.Table = .{ .codes = codes, .scales = scales, .width = t.width, .rows = 1, .global = t.global };
                    try local.gather(&.{0}, row_out);
                },
            }
        }
    }

    fn reap(self: *DirectAio, need: usize, reaped: *usize) !void {
        if (comptime builtin.os.tag != .linux) return error.Unsupported;
        const linux = std.os.linux;
        var done: usize = 0;
        while (done < need) {
            const rem = need - done;
            const rc: isize = @bitCast(linux.syscall5(.io_getevents, self.ctx_id, rem, rem, @intFromPtr(self.events.ptr), 0));
            if (rc == -@as(isize, @intFromEnum(linux.E.INTR))) continue;
            if (rc <= 0) return error.AioFailed;
            const count: usize = @intCast(rc);
            for (self.events[0..count]) |ev| {
                if (ev.res < 0) return error.AioFailed;
                const idx: usize = @intCast(ev.data);
                self.pages[idx].got = @intCast(ev.res);
            }
            done += count;
            reaped.* += count;
        }
    }

    fn fallbackDecode(self: *DirectAio, g: anytype, n_jobs: usize, out: []u16) !void {
        const dh = g.hash.dh;
        for (self.jobs[0..n_jobs]) |job| {
            try g.readers[job.shard].read(g.gpa, job.local, out[job.out_idx * dh ..][0..dh]);
        }
    }

    var sync_io: std.Io.Threaded = .init_single_threaded;

    fn stopWorker(self: *DirectAio) void {
        self.worker_mu.lockUncancelable(sync_io.io());
        self.worker_stop = true;
        self.warm_n = 0;
        self.worker_cv.broadcast(sync_io.io());
        const th = self.worker_thread;
        self.worker_thread = null;
        self.worker_mu.unlock(sync_io.io());
        if (th) |t| t.join();
    }

    fn workerLoop(self: *DirectAio) void {
        while (true) {
            self.worker_mu.lockUncancelable(sync_io.io());
            while (self.gather_done and self.warm_n == 0 and !self.worker_stop) {
                self.worker_cv.waitUncancelable(sync_io.io(), &self.worker_mu);
            }
            if (!self.gather_done) {
                const ctx = self.gather_ctx.?;
                const run_fn = self.gather_fn.?;
                self.worker_mu.unlock(sync_io.io());
                run_fn(ctx);
                self.worker_mu.lockUncancelable(sync_io.io());
                self.gather_done = true;
                self.gather_ctx = null;
                self.gather_fn = null;
                self.worker_cv.broadcast(sync_io.io());
                self.worker_mu.unlock(sync_io.io());
                continue;
            }
            if (self.worker_stop) {
                self.worker_mu.unlock(sync_io.io());
                return;
            }
            if (self.warm_n > 0) {
                const n = self.warm_n;
                var local: [default_max_batch]i64 = undefined;
                @memcpy(local[0..n], self.warm_ids[0..n]);
                const wg = self.warm_g.?;
                const wf = self.warm_fn.?;
                self.warm_n = 0;
                self.worker_mu.unlock(sync_io.io());
                wf(self, wg, local[0..n]);
                continue;
            }
            self.worker_mu.unlock(sync_io.io());
        }
    }

    pub fn submitGather(self: *DirectAio, ctx: *anyopaque, run_fn: *const fn (*anyopaque) void) bool {
        self.worker_mu.lockUncancelable(sync_io.io());
        if (self.worker_stop) {
            self.worker_mu.unlock(sync_io.io());
            return false;
        }
        if (self.worker_thread == null) {
            self.worker_thread = std.Thread.spawn(.{}, workerLoop, .{self}) catch {
                self.worker_mu.unlock(sync_io.io());
                return false;
            };
        }
        while (!self.gather_done) {
            self.worker_cv.waitUncancelable(sync_io.io(), &self.worker_mu);
        }
        self.warm_n = 0;
        self.gather_ctx = ctx;
        self.gather_fn = run_fn;
        self.gather_done = false;
        self.worker_cv.signal(sync_io.io());
        self.worker_mu.unlock(sync_io.io());
        return true;
    }

    pub fn joinGather(self: *DirectAio) void {
        self.worker_mu.lockUncancelable(sync_io.io());
        while (!self.gather_done) {
            self.worker_cv.waitUncancelable(sync_io.io(), &self.worker_mu);
        }
        self.worker_mu.unlock(sync_io.io());
    }

    pub fn enqueueWarm(self: *DirectAio, g: anytype, row_ids: []const i64) void {
        if (comptime builtin.os.tag != .linux) return;
        if (self.cache_tags.len == 0 or row_ids.len == 0) return;
        const Runner = struct {
            fn call(d: *DirectAio, gp: *const anyopaque, ids: []const i64) void {
                const ng: *const @TypeOf(g.*) = @ptrCast(@alignCast(gp));
                d.prefetchIds(ng, ids);
            }
        };
        const count = @min(row_ids.len, self.warm_ids.len);
        self.worker_mu.lockUncancelable(sync_io.io());
        if (self.worker_stop or !self.gather_done) {
            self.worker_mu.unlock(sync_io.io());
            return;
        }
        if (self.worker_thread == null) {
            self.worker_thread = std.Thread.spawn(.{}, workerLoop, .{self}) catch {
                self.worker_mu.unlock(sync_io.io());
                return;
            };
        }
        @memcpy(self.warm_ids[0..count], row_ids[0..count]);
        self.warm_n = count;
        self.warm_g = @ptrCast(g);
        self.warm_fn = Runner.call;
        self.worker_cv.signal(sync_io.io());
        self.worker_mu.unlock(sync_io.io());
    }

    fn prefetchIds(self: *DirectAio, g: anytype, raw_ids: []const i64) void {
        if (comptime builtin.os.tag != .linux) return;
        if (self.cache_tags.len == 0 or raw_ids.len == 0) return;
        var sorted: [default_max_batch]i64 = undefined;
        const n = @min(raw_ids.len, sorted.len);
        @memcpy(sorted[0..n], raw_ids[0..n]);
        std.sort.pdq(i64, sorted[0..n], {}, std.sort.asc(i64));

        while (!self.mutex.tryLock()) std.atomic.spinLoopHint();
        defer self.mutex.unlock();

        var n_pages: usize = 0;
        var n_jobs: usize = 0;
        var prev_id: i64 = -1;
        for (sorted[0..n], 0..) |row_id, idx| {
            if (idx > 0 and row_id == prev_id) continue;
            prev_id = row_id;
            const slot0 = cacheSlot(row_id, self.cache_mask) & ~@as(usize, 1);
            if (self.cache_tags[slot0] == row_id or self.cache_tags[slot0 + 1] == row_id) continue;

            const loc = g.hash.locate(row_id) catch continue;
            const r = g.readers[loc.shard];
            const spans = r.spans(loc.local);
            const has_scales = spans[1].len != 0;
            const c_span = alignSpan(spans[0].at, spans[0].len);
            const s_span = if (has_scales) alignSpan(spans[1].at, spans[1].len) else AlignedSpan{};
            if (c_span.aligned_len > slot_bytes or (has_scales and s_span.aligned_len > slot_bytes)) continue;

            const need_pages: usize = if (has_scales) 2 else 1;
            if (n_pages + need_pages > self.max_batch or n_jobs + 1 > self.jobs.len) {
                self.flushPrefetch(g, n_pages, n_jobs);
                n_pages = 0;
                n_jobs = 0;
            }
            const fd = self.shard_fd[loc.shard];
            const codes_ref = self.addPage(&n_pages, fd, spans[0].at, @intCast(spans[0].len), c_span);
            var scales_ref: SpanRef = .{};
            if (has_scales) scales_ref = self.addPage(&n_pages, fd, spans[1].at, @intCast(spans[1].len), s_span);
            self.jobs[n_jobs] = .{
                .out_idx = 0,
                .row_id = row_id,
                .shard = @intCast(loc.shard),
                .local = loc.local,
                .codes = codes_ref,
                .scales = scales_ref,
                .has_scales = has_scales,
            };
            n_jobs += 1;
        }
        if (n_jobs > 0) self.flushPrefetch(g, n_pages, n_jobs);
    }

    fn flushPrefetch(self: *DirectAio, g: anytype, n_pages: usize, n_jobs: usize) void {
        if (comptime builtin.os.tag != .linux) return;
        const linux = std.os.linux;
        for (0..n_pages) |i| {
            const p = self.pages[i];
            self.iocbs[i] = .{
                .aio_data = i,
                .aio_lio_opcode = 0,
                .aio_fildes = p.fd,
                .aio_buf = @intFromPtr(self.dma.ptr + i * slot_bytes),
                .aio_nbytes = p.aligned_len,
                .aio_offset = @intCast(p.aligned_off),
            };
            self.iocb_ptrs[i] = &self.iocbs[i];
        }
        var submitted: usize = 0;
        var reaped: usize = 0;
        while (submitted < n_pages) {
            const rem = n_pages - submitted;
            const rc: isize = @bitCast(linux.syscall3(.io_submit, self.ctx_id, rem, @intFromPtr(self.iocb_ptrs.ptr + submitted)));
            if (rc > 0) {
                submitted += @intCast(rc);
                continue;
            }
            if (rc == -@as(isize, @intFromEnum(linux.E.INTR))) continue;
            if (rc == -@as(isize, @intFromEnum(linux.E.AGAIN)) and submitted > reaped) {
                self.reap(submitted - reaped, &reaped) catch return;
                continue;
            }
            if (submitted > reaped) self.reap(submitted - reaped, &reaped) catch {};
            return;
        }
        while (reaped < n_pages) {
            self.reap(n_pages - reaped, &reaped) catch return;
        }
        _ = self.batches.fetchAdd(1, .monotonic);
        _ = self.pages_read.fetchAdd(n_pages, .monotonic);
        for (self.jobs[0..n_jobs]) |job| {
            const r = g.readers[job.shard];
            const cp = self.pages[job.codes.page_idx];
            if (@as(usize, job.codes.lead) + job.codes.len > cp.got) continue;
            const codes = self.dma[@as(usize, job.codes.page_idx) * slot_bytes + job.codes.lead ..][0..job.codes.len];
            switch (r.table) {
                .fp8 => {
                    if (codes.len != self.cache_codes_len) continue;
                    const slot0 = cacheSlot(job.row_id, self.cache_mask) & ~@as(usize, 1);
                    const slot = if (self.cache_tags[slot0] < 0) slot0 else if (self.cache_tags[slot0 + 1] < 0) slot0 + 1 else blk: {
                        self.evict_way +%= 1;
                        break :blk slot0 + @as(usize, @intCast(self.evict_way & 1));
                    };
                    @memcpy(self.cache_data[slot * self.cache_stride ..][0..codes.len], codes);
                    self.cache_tags[slot] = job.row_id;
                },
                .nvfp4 => {
                    const sp = self.pages[job.scales.page_idx];
                    if (@as(usize, job.scales.lead) + job.scales.len > sp.got) continue;
                    const scales = self.dma[@as(usize, job.scales.page_idx) * slot_bytes + job.scales.lead ..][0..job.scales.len];
                    if (codes.len != self.cache_codes_len or scales.len != self.cache_scales_len) continue;
                    const slot0 = cacheSlot(job.row_id, self.cache_mask) & ~@as(usize, 1);
                    const slot = if (self.cache_tags[slot0] < 0) slot0 else if (self.cache_tags[slot0 + 1] < 0) slot0 + 1 else blk: {
                        self.evict_way +%= 1;
                        break :blk slot0 + @as(usize, @intCast(self.evict_way & 1));
                    };
                    const dst = self.cache_data[slot * self.cache_stride ..][0..self.cache_stride];
                    @memcpy(dst[0..codes.len], codes);
                    @memcpy(dst[codes.len..][0..scales.len], scales);
                    self.cache_tags[slot] = job.row_id;
                },
            }
        }
    }
};

fn overlap(a: []const u8, b: []const u8) bool {
    if (a.len == 0 or b.len == 0) return false;
    const x = @intFromPtr(a.ptr);
    const y = @intFromPtr(b.ptr);
    return if (x <= y) y - x < a.len else x - y < b.len;
}

fn validateRow(r: ple_reader.Reader, row: usize, out: []u16) !void {
    const dest = std.mem.sliceAsBytes(out);
    switch (r.table) {
        .nvfp4 => |t| {
            if (row >= t.rows or out.len != t.width) return error.BadNvfp4Rows;
            if (overlap(dest, t.codes) or overlap(dest, t.scales)) return error.AliasedNvfp4Rows;
        },
        .fp8 => |t| {
            if (row >= t.rows or out.len != t.width) return error.BadFp8Rows;
            if (overlap(dest, t.codes) or overlap(dest, std.mem.asBytes(t.lut))) return error.AliasedFp8Rows;
        },
    }
}

test {
    _ = @import("ple_odirect_test.zig");
}
