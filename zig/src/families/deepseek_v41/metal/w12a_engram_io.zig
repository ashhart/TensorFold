//! Engram safetensors shards, parallel preloads, bit-exact FP8 dequant, radix job sort and coalesced reads.
const std = @import("std");
const builtin = @import("builtin");
const c = std.c;
const posix = std.posix;
const host = @import("dsv41");

const er = host.engram_rows;
const Pack = host.pack.Pack;
const LayerReader = @import("engram_safetensors_layers.zig").LayerReader;

pub const min_cache_slots: u32 = 64;
pub const max_cache_slots: u32 = 1 << 24;
pub const empty_key: i64 = -1;
pub const min_queue_cap: usize = 4096;
pub const urg_max_cap: usize = 524288;
pub const pref_max_cap: usize = 1 << 20;
pub const max_pread_chunk: usize = 32 << 20;
pub const max_safetensors_header: u64 = 100 << 20;
pub const coalesce_max_rows: u64 = 64;
pub const coalesce_w_bytes: usize = @as(usize, @intCast(coalesce_max_rows)) * er.values;
pub const coalesce_s_bytes: usize = @as(usize, @intCast(coalesce_max_rows)) * 8;

comptime {
    std.debug.assert(er.values == 256);
    std.debug.assert(er.row_bytes == 264);
}

pub const OpenedShard = struct { fd: posix.fd_t, file_size: u64, data_start: u64 };
pub const SeenEntry = struct { key: i64, gen: u32, first: u32 };
pub const Job = struct { li: u8, dim: u16, slot: u32, gen: u32, raw_id: i64, out_ptr: ?[*]u16, err_flag: ?*std.atomic.Value(bool) };
pub const Ring = struct { jobs: []Job = &.{}, mask: usize = 0, head: usize = 0, tail: usize = 0, count: usize = 0, seq: u64 = 0 };

pub fn resolveCacheBits(requested: u32, num_rows: u64) u6 {
    const clamped: u32 = std.math.clamp(requested, min_cache_slots, max_cache_slots);
    const bounded: u32 = if (num_rows < clamped) @min(std.math.ceilPowerOfTwo(u32, @intCast(@max(num_rows, min_cache_slots))) catch clamped, clamped) else clamped;
    return @intCast(@ctz(std.math.clamp(@as(u32, 1) << @intCast(31 - @clz(bounded)), min_cache_slots, max_cache_slots)));
}

pub fn ringCap(num_rows: u64, max_cap: usize) usize {
    return std.math.ceilPowerOfTwo(usize, @intCast(@min(@max(num_rows, min_queue_cap), max_cap))) catch max_cap;
}

pub fn freeRings(gpa: std.mem.Allocator, pref: []Ring, urg: []Ring) void {
    for (pref, urg) |*p, *u| {
        if (p.jobs.len > 0) gpa.free(p.jobs);
        if (u.jobs.len > 0) gpa.free(u.jobs);
        p.* = .{};
        u.* = .{};
    }
}

pub fn initRings(gpa: std.mem.Allocator, layers: []const LayerReader, pref: []Ring, urg: []Ring) !void {
    errdefer freeRings(gpa, pref[0..layers.len], urg[0..layers.len]);
    for (layers, 0..) |lr, li| {
        if (lr.pinned.len != 0) continue;
        const pcap = ringCap(lr.num_rows, pref_max_cap);
        const ucap = ringCap(lr.num_rows, urg_max_cap);
        pref[li] = .{ .jobs = try gpa.alloc(Job, pcap), .mask = pcap - 1 };
        urg[li] = .{ .jobs = try gpa.alloc(Job, ucap), .mask = ucap - 1 };
    }
}

/// Safe Layer-1 RAM-pin budget: 96 GiB ONLY on >= 480 GiB Macs with >= 100 GiB headroom past GPU + KV + caches.
pub fn resolvePinBudget(total_ram: u64, gpu_alloc: u64, kv_reserve: u64) usize {
    const min_mac: u64 = 480 << 30;
    const pin_cap: u64 = 96 << 30;
    const margin: u64 = 40 << 30;
    if (total_ram < min_mac) return 0;
    const needed = gpu_alloc +| kv_reserve +| margin +| (100 << 30);
    if (total_ram < needed) return 0;
    return @intCast(pin_cap);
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

/// Multi-threaded sequential 32 MiB chunk pread (fills 91.55 GiB in ~7.5 s at 13 GB/s on M5 Ultra).
pub fn preadParallel(fd: posix.fd_t, dst: []u8, start_off: u64, max_threads: usize) bool {
    const chunk: usize = max_pread_chunk;
    if (dst.len < chunk * 2 or max_threads <= 1) return preadExact(fd, dst, start_off);
    const total_chunks = (dst.len + chunk - 1) / chunk;
    const n_threads = @min(@min(max_threads, 8), total_chunks);
    const State = struct {
        fd: posix.fd_t,
        dst: []u8,
        start_off: u64,
        total_chunks: usize,
        next: std.atomic.Value(usize) = .init(0),
        failed: std.atomic.Value(bool) = .init(false),

        fn run(st: *@This()) void {
            while (!st.failed.load(.monotonic)) {
                const ci = st.next.fetchAdd(1, .monotonic);
                if (ci >= st.total_chunks) return;
                const off_b = ci * chunk;
                const len = @min(chunk, st.dst.len - off_b);
                if (!preadExact(st.fd, st.dst[off_b..][0..len], st.start_off + off_b)) {
                    st.failed.store(true, .release);
                    return;
                }
            }
        }
    };
    var st = State{ .fd = fd, .dst = dst, .start_off = start_off, .total_chunks = total_chunks };
    var threads: [8]?std.Thread = @splat(null);
    for (0..n_threads - 1) |i| {
        threads[i] = std.Thread.spawn(.{ .stack_size = 256 * 1024 }, State.run, .{&st}) catch null;
    }
    st.run();
    for (&threads) |*t| if (t.*) |th| {
        th.join();
        t.* = null;
    };
    return !st.failed.load(.acquire);
}

/// Streams [start_off, start_off + total_bytes) through a small scratch buffer to fill the OS page cache.
pub fn preadWarm(fd: posix.fd_t, start_off: u64, total_bytes: u64, max_threads: usize) bool {
    if (total_bytes == 0) return true;
    const chunk: usize = 4 << 20;
    const total_chunks: usize = @intCast((total_bytes + chunk - 1) / chunk);
    const n_threads: usize = @max(1, @min(@min(max_threads, 8), total_chunks));
    const State = struct {
        fd: posix.fd_t,
        start_off: u64,
        total_bytes: u64,
        total_chunks: usize,
        next: std.atomic.Value(usize) = .init(0),
        failed: std.atomic.Value(bool) = .init(false),
        fn run(st: *@This()) void {
            const buf = std.heap.page_allocator.alloc(u8, chunk) catch {
                st.failed.store(true, .release);
                return;
            };
            defer std.heap.page_allocator.free(buf);
            while (!st.failed.load(.monotonic)) {
                const ci = st.next.fetchAdd(1, .monotonic);
                if (ci >= st.total_chunks) return;
                const off: u64 = @as(u64, ci) * chunk;
                const len: usize = @intCast(@min(@as(u64, chunk), st.total_bytes - off));
                if (!preadExact(st.fd, buf[0..len], st.start_off + off)) {
                    st.failed.store(true, .release);
                    return;
                }
            }
        }
    };
    var st = State{ .fd = fd, .start_off = start_off, .total_bytes = total_bytes, .total_chunks = total_chunks };
    var threads: [8]?std.Thread = @splat(null);
    for (0..n_threads - 1) |i| {
        threads[i] = std.Thread.spawn(.{ .stack_size = 256 * 1024 }, State.run, .{&st}) catch null;
    }
    st.run();
    for (&threads) |*t| if (t.*) |th| {
        th.join();
        t.* = null;
    };
    return !st.failed.load(.acquire);
}

/// Faults one byte per OS page across [0, slice.len) in parallel to pre-populate process PTEs after UBC warm-up.
pub fn touchPages(slice: []const u8, max_threads: usize) void {
    const pg = std.heap.pageSize();
    const npages = (slice.len + pg - 1) / pg;
    if (npages == 0) return;
    const n_threads: usize = @max(1, @min(@min(max_threads, 16), npages / 256 + 1));
    const State = struct {
        ptr: [*]const u8,
        len: usize,
        pg: usize,
        npages: usize,
        n_threads: usize,
        sink: std.atomic.Value(u64) = .init(0),
        fn run(st: *@This(), tid: usize) void {
            const p0 = (st.npages * tid) / st.n_threads;
            const p1 = (st.npages * (tid + 1)) / st.n_threads;
            var acc: u64 = 0;
            var p = p0;
            while (p < p1) : (p += 1) {
                const off = p * st.pg;
                if (off < st.len) acc +%= st.ptr[off];
            }
            _ = st.sink.fetchAdd(acc, .monotonic);
        }
    };
    var st = State{ .ptr = slice.ptr, .len = slice.len, .pg = pg, .npages = npages, .n_threads = n_threads };
    var threads: [16]?std.Thread = @splat(null);
    for (0..n_threads - 1) |i| {
        threads[i] = std.Thread.spawn(.{ .stack_size = 128 * 1024 }, State.run, .{ &st, i + 1 }) catch null;
    }
    st.run(0);
    for (&threads) |*t| if (t.*) |th| {
        th.join();
        t.* = null;
    };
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

/// Bit-exact E4M3 + E8M0 -> BF16 dequant matching `er.fillTable` and `er.Table.row`.
pub inline fn dequantRow(lut: *const [65536]u16, codes: [*]const u8, scales: [*]const u8, dim: usize, dst: [*]u16) void {
    const blocks = dim >> 5;
    for (0..blocks) |b| {
        const sc: usize = @as(usize, scales[b]) << 8;
        const cp = codes + b * 32;
        const dp = dst + b * 32;
        for (0..32) |j| dp[j] = lut[sc | cp[j]];
    }
}

/// Sorts jobs by ascending `raw_id` (comparison sort for small batches, 4-pass 8-bit radix sort for large).
pub fn sortJobsByRawId(jobs: []Job, scratch: []Job) void {
    if (jobs.len <= 1) return;
    if (jobs.len < 256 or scratch.len < jobs.len) {
        std.mem.sortUnstable(Job, jobs, {}, struct {
            fn less(_: void, a: Job, b: Job) bool {
                return a.raw_id < b.raw_id;
            }
        }.less);
        return;
    }
    var max_id: u64 = 0;
    for (jobs) |j| max_id |= @as(u64, @intCast(j.raw_id));
    if ((max_id >> 32) != 0) {
        std.mem.sortUnstable(Job, jobs, {}, struct {
            fn less(_: void, a: Job, b: Job) bool {
                return a.raw_id < b.raw_id;
            }
        }.less);
        return;
    }
    var src = jobs;
    var dst = scratch[0..jobs.len];
    var shift: u5 = 0;
    inline for (0..4) |_| {
        var counts: [256]u32 = @splat(0);
        for (src) |j| counts[@as(u8, @truncate(@as(u32, @intCast(j.raw_id)) >> shift))] += 1;
        var sum: u32 = 0;
        for (&counts) |*cnt| {
            const v = cnt.*;
            cnt.* = sum;
            sum += v;
        }
        for (src) |j| {
            const b = @as(u8, @truncate(@as(u32, @intCast(j.raw_id)) >> shift));
            dst[counts[b]] = j;
            counts[b] += 1;
        }
        const tmp = src;
        src = dst;
        dst = tmp;
        shift +%= 8;
    }
}

pub fn tryCacheHit(lut: *const [65536]u16, stripes: []c.pthread_mutex_t, lr: *LayerReader, jb: Job) bool {
    const stp = &stripes[jb.slot & (stripes.len - 1)];
    _ = c.pthread_mutex_lock(stp);
    const hit = lr.keys[jb.slot] == jb.raw_id;
    if (hit) if (jb.out_ptr) |dst| {
        const pr = lr.packed_rows.ptr + @as(usize, jb.slot) * er.row_bytes;
        dequantRow(lut, pr, pr + er.values, jb.dim, dst);
    };
    _ = c.pthread_mutex_unlock(stp);
    return hit;
}

/// Executes a sorted batch of jobs, coalescing nearby misses (within 16 KiB) into one positional pread.
pub fn executeCoalescedBatch(
    lut: *const [65536]u16,
    layers: []LayerReader,
    stripes: []c.pthread_mutex_t,
    pread_calls: *std.atomic.Value(u64),
    jobs: []const Job,
) void {
    var w_span: [coalesce_w_bytes]u8 = undefined;
    var s_span: [coalesce_s_bytes]u8 = undefined;
    var active: [coalesce_max_rows]Job = undefined;
    var i: usize = 0;
    while (i < jobs.len) {
        const first = jobs[i];
        const lr = &layers[first.li];
        const done_gen = lr.done_gen.load(.monotonic);
        if ((first.out_ptr == null and first.gen <= done_gen) or tryCacheHit(lut, stripes, lr, first)) {
            i += 1;
            continue;
        }
        const uid0: u64 = @intCast(first.raw_id);
        var max_uid: u64 = uid0;
        active[0] = first;
        var n_act: usize = 1;
        var j = i + 1;
        while (j < jobs.len and n_act < active.len) : (j += 1) {
            const jb = jobs[j];
            if (jb.li != first.li) break;
            if (jb.out_ptr == null and jb.gen <= done_gen) continue;
            const uid: u64 = @intCast(jb.raw_id);
            if (uid < uid0 or uid - uid0 >= coalesce_max_rows) break;
            if (tryCacheHit(lut, stripes, lr, jb)) continue;
            active[n_act] = jb;
            n_act += 1;
            if (uid > max_uid) max_uid = uid;
        }
        i = j;
        const span_rows: usize = @intCast(max_uid - uid0 + 1);
        _ = pread_calls.fetchAdd(1, .monotonic);
        const w_ok = preadExact(lr.w_fd, w_span[0 .. span_rows * er.values], lr.w_start + uid0 * er.values);
        const s_ok = w_ok and (lr.scales.len > 0 or preadExact(lr.s_fd, s_span[0 .. span_rows * 8], lr.s_start + uid0 * 8));
        if (!s_ok) {
            for (active[0..n_act]) |jb| if (jb.err_flag) |ef| ef.store(true, .release);
            continue;
        }
        for (active[0..n_act]) |jb| {
            const uid: u64 = @intCast(jb.raw_id);
            const rel: usize = @intCast(uid - uid0);
            const wp = w_span[rel * er.values ..][0..er.values];
            const sp = if (lr.scales.len > 0) lr.scales[@as(usize, @intCast(uid)) * 8 ..][0..8] else s_span[rel * 8 ..][0..8];
            if (jb.out_ptr) |dst| dequantRow(lut, wp.ptr, sp.ptr, jb.dim, dst);
            const stp = &stripes[jb.slot & (stripes.len - 1)];
            _ = c.pthread_mutex_lock(stp);
            const dst_row = lr.packed_rows[@as(usize, jb.slot) * er.row_bytes ..][0..er.row_bytes];
            @memcpy(dst_row[0..er.values], wp);
            @memcpy(dst_row[er.values..er.row_bytes], sp);
            @atomicStore(i64, &lr.keys[jb.slot], jb.raw_id, .release);
            _ = c.pthread_mutex_unlock(stp);
        }
    }
}

/// Lock-free 16-thread parallel dequant from RAM-pinned Layer-1 mmap (k+16 prefetch, zero IO-worker contention).
pub fn dequantPinnedParallel(lut: *const [65536]u16, lr: *const LayerReader, idx: []const i64, dim: usize, out: []u16) u64 {
    const State = struct {
        lut: *const [65536]u16,
        pinned: [*]const u8,
        scales: [*]const u8,
        idx: []const i64,
        out: [*]u16,
        dim: usize,
        nth: usize,
        fn run(st: *@This(), tid: usize) void {
            const s0 = (st.idx.len * tid) / st.nth;
            const s1 = (st.idx.len * (tid + 1)) / st.nth;
            for (s0..s1) |k| {
                if (k + 16 < s1) {
                    const puid: usize = @intCast(st.idx[k + 16]);
                    @prefetch(st.pinned + puid * er.values, .{ .rw = .read, .locality = 0, .cache = .data });
                    @prefetch(st.scales + puid * 8, .{ .rw = .read, .locality = 1, .cache = .data });
                }
                const uid: usize = @intCast(st.idx[k]);
                dequantRow(st.lut, st.pinned + uid * er.values, st.scales + uid * 8, st.dim, st.out + k * st.dim);
            }
        }
    };
    const nth: usize = if (idx.len >= 4096) @min(@as(usize, 16), @max(@as(usize, 2), idx.len / 2048)) else 1;
    var st = State{ .lut = lut, .pinned = lr.pinned.ptr, .scales = lr.scales.ptr, .idx = idx, .out = out.ptr, .dim = dim, .nth = nth };
    if (nth == 1) {
        st.run(0);
        return idx.len;
    }
    var ths: [16]?std.Thread = @splat(null);
    for (0..nth - 1) |i| {
        ths[i] = std.Thread.spawn(.{ .stack_size = 128 * 1024 }, State.run, .{ &st, i + 1 }) catch null;
        if (ths[i] == null) st.run(i + 1);
    }
    st.run(0);
    for (&ths) |*t| if (t.*) |th| {
        th.join();
        t.* = null;
    };
    return idx.len;
}

/// Re-touches pinned scale PTEs after Metal residency wiring without evicting Layer-1 UBC weight pages.
pub fn rewarmPinnedLayers(layers: []const LayerReader) void {
    for (layers) |*lr| {
        if (lr.pinned.len > 0 and !lr.scales_owned and lr.scales.len > 0) touchPages(lr.scales, 8);
    }
}

/// Software-prefetches pinned Layer-1 weight and scale lines into L2 cache ahead of `rows`.
pub fn prefetchPinned(lr: *const LayerReader, idx: []const i64) void {
    for (idx) |raw_id| {
        const uid: usize = @intCast(raw_id);
        @prefetch(lr.pinned.ptr + uid * er.values, .{ .rw = .read, .locality = 1, .cache = .data });
        @prefetch(lr.scales.ptr + uid * 8, .{ .rw = .read, .locality = 1, .cache = .data });
    }
}

/// Dequantizes slice `[s0, s1)` of a RAM-pinned Layer-1 lookup on the persistent worker pool.
pub fn dequantPinnedSlice(lut: *const [65536]u16, lr: *const LayerReader, idx: []const i64, dim: usize, out: [*]u16, s0: usize, s1: usize) [2]u64 {
    for (s0..s1) |k| {
        if (k + 8 < s1) {
            const puid: usize = @intCast(idx[k + 8]);
            @prefetch(lr.pinned.ptr + puid * er.values, .{ .rw = .read, .locality = 0, .cache = .data });
            @prefetch(lr.scales.ptr + puid * 8, .{ .rw = .read, .locality = 1, .cache = .data });
        }
        const uid: usize = @intCast(idx[k]);
        dequantRow(lut, lr.pinned.ptr + uid * er.values, lr.scales.ptr + uid * 8, dim, out + k * dim);
    }
    return .{ s1 - s0, 0 };
}

/// Partitions `len` Engram lookups across at most `max_slices` persistent workers (64-aligned for miss bitsets).
pub fn scanSlices(len: usize, workers: usize, max_slices: usize, pinned: bool, slices: []usize) usize {
    const ns: usize = if (pinned)
        (if (len < 48 or workers < 2) 1 else if (len <= 768) @min(@as(usize, 8), @min(workers + 1, (len + 23) / 24)) else @min(max_slices, @min(workers + 1, (len + 255) / 256)))
    else
        (if (len >= 2048 and workers >= 2) @min(max_slices, @max(2, len / 2048)) else 1);
    for (1..ns) |i| slices[i] = if (pinned) (len * i) / ns else @min(len, ((len * i / ns) + 63) & ~@as(usize, 63));
    slices[ns] = len;
    return ns;
}
