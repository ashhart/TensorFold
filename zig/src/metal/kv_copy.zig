//! Parallel CPU KV snapshot copy, clear, tail-clear, and recycled host buffer pool for Metal families.
const std = @import("std");

/// Minimum total work bytes before spawning worker threads (smaller payloads run inline).
pub const parallel_threshold: usize = 8 * 1024 * 1024;
/// Maximum worker threads used for parallel snapshot copy and clear operations.
pub const parallel_workers: usize = 8;
const min_worker_bytes: usize = 1024 * 1024;

/// Mutable byte run pointing into a shared Metal buffer or host slice.
pub const Run = struct {
    ptr: [*]u8,
    len: usize,

    pub fn bytes(r: Run) []u8 {
        return r.ptr[0..r.len];
    }

    pub fn fromSlice(s: []u8) Run {
        return .{ .ptr = s.ptr, .len = s.len };
    }
};

/// Read-only byte run for const-clean snapshot saves into a flat host buffer.
pub const ConstRun = struct {
    ptr: [*]const u8,
    len: usize,

    pub fn bytes(r: ConstRun) []const u8 {
        return r.ptr[0..r.len];
    }

    pub fn fromSlice(s: []const u8) ConstRun {
        return .{ .ptr = s.ptr, .len = s.len };
    }
};

/// Matched live and saved byte spans for multi-buffer parallel snapshot save or restore.
pub const Pair = struct {
    live: [*]u8,
    saved: [*]u8,
    len: usize,
};

/// Operation selector for `copyRunsParallel`.
pub const CopyOp = enum { save, restore, clear };

/// Worker count chosen for `total` bytes: 1 below `parallel_threshold`, else up to `parallel_workers`.
pub fn workerCount(total: usize) usize {
    if (total < parallel_threshold) return 1;
    const by_bytes = total / min_worker_bytes;
    const cpus = std.Thread.getCpuCount() catch parallel_workers;
    return @max(@as(usize, 1), @min(parallel_workers, @min(cpus, by_bytes)));
}

fn dispatchByteRange(total: usize, ctx: anytype, comptime workerFn: fn (@TypeOf(ctx), usize, usize) void) void {
    if (total == 0) return;
    const w = workerCount(total);
    if (w <= 1) {
        workerFn(ctx, 0, total);
        return;
    }
    const base = total / w;
    const rem = total % w;
    var threads: [parallel_workers]std.Thread = undefined;
    var spawned: usize = 0;
    for (0..w - 1) |k| {
        const lo = base * k + @min(k, rem);
        const hi = base * (k + 1) + @min(k + 1, rem);
        if (lo >= hi) continue;
        threads[spawned] = std.Thread.spawn(.{}, workerFn, .{ ctx, lo, hi }) catch {
            workerFn(ctx, lo, hi);
            continue;
        };
        spawned += 1;
    }
    const last_lo = base * (w - 1) + @min(w - 1, rem);
    if (last_lo < total) workerFn(ctx, last_lo, total);
    for (threads[0..spawned]) |th| th.join();
}

/// Save runs into flat `buf`, restore `buf` into runs (with optional tail zeroing via `hrs`), or zero `ers`.
pub fn copyRunsParallel(op: CopyOp, ers: []const Run, hrs: []const Run, buf: []u8) void {
    switch (op) {
        .save => saveRuns(ers, buf),
        .restore => restoreRuns(ers, hrs, buf),
        .clear => clearRuns(ers),
    }
}

/// Pack `ers` contiguously into `buf` in parallel when total bytes reach `parallel_threshold`.
pub fn saveRuns(ers: []const Run, buf: []u8) void {
    var total: usize = 0;
    for (ers) |r| total += r.len;
    std.debug.assert(buf.len >= total);
    const Ctx = struct { ers: []const Run, buf: []u8 };
    dispatchByteRange(total, Ctx{ .ers = ers, .buf = buf }, struct {
        fn run(ctx: Ctx, lo: usize, hi: usize) void {
            var off: usize = 0;
            for (ctx.ers) |r| {
                const end = off + r.len;
                if (end > lo and off < hi) {
                    const s = @max(off, lo) - off;
                    const e = @min(end, hi) - off;
                    @memcpy(ctx.buf[off + s .. off + e], r.ptr[s..e]);
                }
                off = end;
                if (off >= hi) break;
            }
        }
    }.run);
}

/// Pack read-only `ers` contiguously into `buf` in parallel when total bytes reach `parallel_threshold`.
pub fn saveConstRuns(ers: []const ConstRun, buf: []u8) void {
    var total: usize = 0;
    for (ers) |r| total += r.len;
    std.debug.assert(buf.len >= total);
    const Ctx = struct { ers: []const ConstRun, buf: []u8 };
    dispatchByteRange(total, Ctx{ .ers = ers, .buf = buf }, struct {
        fn run(ctx: Ctx, lo: usize, hi: usize) void {
            var off: usize = 0;
            for (ctx.ers) |r| {
                const end = off + r.len;
                if (end > lo and off < hi) {
                    const s = @max(off, lo) - off;
                    const e = @min(end, hi) - off;
                    @memcpy(ctx.buf[off + s .. off + e], r.ptr[s..e]);
                }
                off = end;
                if (off >= hi) break;
            }
        }
    }.run);
}

/// Restore `ers` from flat `buf`, zeroing any tail `hrs[i].len > ers[i].len` when `hrs` is non-empty.
pub fn restoreRuns(ers: []const Run, hrs: []const Run, buf: []const u8) void {
    const has_hrs = hrs.len > 0;
    if (has_hrs) std.debug.assert(hrs.len == ers.len);
    var total_work: usize = 0;
    var total_src: usize = 0;
    for (ers, 0..) |er, i| {
        total_src += er.len;
        total_work += if (has_hrs) @max(er.len, hrs[i].len) else er.len;
    }
    std.debug.assert(buf.len >= total_src);
    const Ctx = struct { ers: []const Run, hrs: []const Run, buf: []const u8 };
    dispatchByteRange(total_work, Ctx{ .ers = ers, .hrs = hrs, .buf = buf }, struct {
        fn run(ctx: Ctx, lo: usize, hi: usize) void {
            var work_off: usize = 0;
            var src_off: usize = 0;
            for (ctx.ers, 0..) |er, i| {
                const hr_len = if (ctx.hrs.len > 0) ctx.hrs[i].len else er.len;
                const wlen = @max(er.len, hr_len);
                const wend = work_off + wlen;
                if (wend > lo and work_off < hi) {
                    const s = @max(work_off, lo) - work_off;
                    const e = @min(wend, hi) - work_off;
                    const copy_end = @min(e, er.len);
                    if (s < copy_end) @memcpy(er.ptr[s..copy_end], ctx.buf[src_off + s .. src_off + copy_end]);
                    if (ctx.hrs.len > 0 and hr_len > er.len and e > er.len) {
                        const z0 = @max(s, er.len);
                        @memset(ctx.hrs[i].ptr[z0..e], 0);
                    }
                }
                work_off = wend;
                src_off += er.len;
                if (work_off >= hi) break;
            }
        }
    }.run);
}

/// Zero every byte in `rs` in parallel when total bytes reach `parallel_threshold`.
pub fn clearRuns(rs: []const Run) void {
    var total: usize = 0;
    for (rs) |r| total += r.len;
    const Ctx = struct { rs: []const Run };
    dispatchByteRange(total, Ctx{ .rs = rs }, struct {
        fn run(ctx: Ctx, lo: usize, hi: usize) void {
            var off: usize = 0;
            for (ctx.rs) |r| {
                const end = off + r.len;
                if (end > lo and off < hi) {
                    const s = @max(off, lo) - off;
                    const e = @min(end, hi) - off;
                    @memset(r.ptr[s..e], 0);
                }
                off = end;
                if (off >= hi) break;
            }
        }
    }.run);
}

/// Zero one contiguous slice in parallel when its length reaches `parallel_threshold`.
pub fn clearBytes(bytes: []u8) void {
    const r = [_]Run{Run.fromSlice(bytes)};
    clearRuns(&r);
}

/// Zero only tail bytes `[ers[i].len .. hrs[i].len)` for zero-copy in-place slot reuse.
pub fn clearTail(ers: []const Run, hrs: []const Run) void {
    std.debug.assert(ers.len == hrs.len);
    var total: usize = 0;
    for (ers, hrs) |er, hr| total += hr.len -| er.len;
    const Ctx = struct { ers: []const Run, hrs: []const Run };
    dispatchByteRange(total, Ctx{ .ers = ers, .hrs = hrs }, struct {
        fn run(ctx: Ctx, lo: usize, hi: usize) void {
            var off: usize = 0;
            for (ctx.ers, ctx.hrs) |er, hr| {
                const tlen = hr.len -| er.len;
                const end = off + tlen;
                if (end > lo and off < hi) {
                    const s = @max(off, lo) - off;
                    const e = @min(end, hi) - off;
                    @memset(hr.ptr[er.len + s .. er.len + e], 0);
                }
                off = end;
                if (off >= hi) break;
            }
        }
    }.run);
}

/// Copy disjoint `(live, saved)` byte pairs in one parallel pass (`to_saved`: live->saved, else saved->live).
pub fn copyPairsParallel(pairs: []const Pair, to_saved: bool) void {
    var total: usize = 0;
    for (pairs) |p| total += p.len;
    const Ctx = struct { pairs: []const Pair, to_saved: bool };
    dispatchByteRange(total, Ctx{ .pairs = pairs, .to_saved = to_saved }, struct {
        fn run(ctx: Ctx, lo: usize, hi: usize) void {
            var off: usize = 0;
            for (ctx.pairs) |p| {
                const end = off + p.len;
                if (end > lo and off < hi) {
                    const s = @max(off, lo) - off;
                    const e = @min(end, hi) - off;
                    if (ctx.to_saved) @memcpy(p.saved[s..e], p.live[s..e]) else @memcpy(p.live[s..e], p.saved[s..e]);
                }
                off = end;
                if (off >= hi) break;
            }
        }
    }.run);
}

/// Upper capacity bound acceptable for reusing a backing allocation for `want` bytes within `cap_room`.
pub fn reuseMax(want: usize, cap_room: usize) usize {
    return @min(want +| @max(want / 4, 65536), cap_room);
}

/// Whether a recycled backing capacity `cap` fits `[want_min, want_max]`.
pub fn fitsReuse(cap: usize, want_min: usize, want_max: usize) bool {
    return want_min > 0 and cap >= want_min and cap <= want_max;
}

/// Return `backing` when it fits `[want_min, want_max]` for zero-fault reuse; otherwise free it and return null.
pub fn evictMaybe(a: std.mem.Allocator, backing: []u8, want_min: usize, want_max: usize) ?[]u8 {
    if (fitsReuse(backing.len, want_min, want_max)) return backing;
    a.free(backing);
    return null;
}

/// Bounded pool of recycled host byte allocations that avoids OS page-fault storms across snapshot evictions.
pub const BufferPool = struct {
    pub const max_slots: usize = 4;

    bufs: [max_slots]?[]u8 = @splat(null),
    held_bytes: usize = 0,
    max_bytes: usize = 0,

    pub fn spare(p: *const BufferPool) u64 {
        return p.held_bytes;
    }

    fn findFitting(p: *const BufferPool, want: usize, want_max: usize) ?usize {
        var best: ?usize = null;
        for (p.bufs, 0..) |ob, i| if (ob) |b| {
            if (b.len >= want and b.len <= want_max and (best == null or b.len < p.bufs[best.?].?.len)) {
                best = i;
            }
        };
        return best;
    }

    /// Whether a pooled allocation fits `[want, want_max]` without hitting the OS allocator.
    pub fn fits(p: *const BufferPool, want: usize, want_max: usize) bool {
        return want > 0 and p.findFitting(want, want_max) != null;
    }

    /// Whether a pooled allocation fits `want` using the standard 25% / 64 KiB reuse window.
    pub fn fitsReuse(p: *const BufferPool, want: usize) bool {
        return p.fits(want, reuseMax(want, std.math.maxInt(usize)));
    }

    /// Reuse transfers backing out of spare; fresh metadata still needs room alongside all retained backing.
    pub fn fitsSave(p: *const BufferPool, want_min: usize, want_max: usize, fresh: u64, room: u64) bool {
        return p.spare() +| fresh <= room and p.fits(want_max, reuseMax(want_min, std.math.maxInt(usize)));
    }

    /// Take the smallest pooled allocation in `[want, want_max]`, else allocate `want` fresh bytes.
    pub fn take(p: *BufferPool, a: std.mem.Allocator, want: usize, want_max: usize) ![]u8 {
        if (want == 0) return a.alloc(u8, 0);
        if (p.findFitting(want, want_max)) |i| {
            const b = p.bufs[i].?;
            p.bufs[i] = null;
            p.held_bytes -= b.len;
            return b;
        }
        return a.alloc(u8, want);
    }

    /// Take a pooled allocation matching `reuseMax(want, maxInt)`, else allocate `want` bytes.
    pub fn takeReuse(p: *BufferPool, a: std.mem.Allocator, want: usize) ![]u8 {
        return p.take(a, want, reuseMax(want, std.math.maxInt(usize)));
    }

    /// Return a backing allocation to the pool, evicting the smallest slot or freeing if oversized.
    pub fn give(p: *BufferPool, a: std.mem.Allocator, buf: []u8) void {
        if (buf.len == 0) {
            a.free(buf);
            return;
        }
        if (p.max_bytes > 0) {
            if (buf.len > p.max_bytes) {
                a.free(buf);
                return;
            }
            p.trim(a, p.max_bytes - buf.len);
        }
        var target: ?usize = null;
        var small_idx: usize = 0;
        var small_len: usize = std.math.maxInt(usize);
        for (p.bufs, 0..) |ob, i| {
            if (ob == null) {
                target = i;
                break;
            }
            if (ob.?.len < small_len) {
                small_len = ob.?.len;
                small_idx = i;
            }
        }
        if (target) |slot| {
            p.bufs[slot] = buf;
            p.held_bytes += buf.len;
            return;
        }
        if (small_len >= buf.len) {
            a.free(buf);
            return;
        }
        const old = p.bufs[small_idx].?;
        p.held_bytes -= old.len;
        a.free(old);
        p.bufs[small_idx] = buf;
        p.held_bytes += buf.len;
    }

    /// Free the largest pooled allocations until `held_bytes <= room`.
    pub fn trim(p: *BufferPool, a: std.mem.Allocator, room: usize) void {
        while (p.held_bytes > room) {
            var big: ?usize = null;
            for (p.bufs, 0..) |ob, i| if (ob) |b| {
                if (big == null or b.len > p.bufs[big.?].?.len) big = i;
            };
            const idx = big orelse break;
            const old = p.bufs[idx].?;
            p.bufs[idx] = null;
            p.held_bytes -= old.len;
            a.free(old);
        }
    }

    pub fn deinit(p: *BufferPool, a: std.mem.Allocator) void {
        p.trim(a, 0);
    }
};

fn fillPattern(buf: []u8, seed: u8) void {
    for (buf, 0..) |*b, i| b.* = @truncate((i *% 131 +% @as(usize, seed) *% 17) ^ (i >> 8));
}

test "kv_copy: small single-thread save, restore with tail zero, clearTail, and clear are bit-exact" {
    const a = std.testing.allocator;
    const lens = [_]usize{ 0, 17, 4096, 333, 8192 };
    const high_lens = [_]usize{ 12, 17, 5000, 100, 12000 };
    var slots: [lens.len][]u8 = undefined;
    var ers: [lens.len]Run = undefined;
    var hrs: [lens.len]Run = undefined;
    var total: usize = 0;
    for (lens, high_lens, 0..) |el, hl, i| {
        const cap = @max(el, hl) + 64;
        slots[i] = try a.alloc(u8, cap);
        fillPattern(slots[i], @intCast(i + 1));
        ers[i] = .{ .ptr = slots[i].ptr, .len = el };
        hrs[i] = .{ .ptr = slots[i].ptr, .len = hl };
        total += el;
    }
    defer for (slots) |s| a.free(s);

    const flat = try a.alloc(u8, total);
    defer a.free(flat);
    copyRunsParallel(.save, &ers, &.{}, flat);

    var off: usize = 0;
    for (lens, 0..) |el, i| {
        try std.testing.expectEqualSlices(u8, slots[i][0..el], flat[off..][0..el]);
        off += el;
    }

    for (slots) |s| @memset(s, 0xA5);
    copyRunsParallel(.restore, &ers, &hrs, flat);
    off = 0;
    for (lens, high_lens, 0..) |el, hl, i| {
        try std.testing.expectEqualSlices(u8, flat[off..][0..el], slots[i][0..el]);
        if (hl > el) for (slots[i][el..hl]) |b| try std.testing.expectEqual(@as(u8, 0), b);
        const guard = @max(el, hl);
        for (slots[i][guard..]) |b| try std.testing.expectEqual(@as(u8, 0xA5), b);
        off += el;
    }

    for (slots, lens, high_lens) |s, el, hl| {
        if (hl > el) @memset(s[el..hl], 0x5C);
    }
    clearTail(&ers, &hrs);
    off = 0;
    for (lens, high_lens, 0..) |el, hl, i| {
        try std.testing.expectEqualSlices(u8, flat[off..][0..el], slots[i][0..el]);
        if (hl > el) for (slots[i][el..hl]) |b| try std.testing.expectEqual(@as(u8, 0), b);
        off += el;
    }

    copyRunsParallel(.clear, &hrs, &.{}, &.{});
    for (high_lens, 0..) |hl, i| {
        for (slots[i][0..hl]) |b| try std.testing.expectEqual(@as(u8, 0), b);
    }
}

test "kv_copy: >= 8 MiB multi-thread save, restore with tail zero, clearTail, clear, and pairs are bit-exact" {
    const a = std.testing.allocator;
    const lens = [_]usize{ 3_000_003, 1_500_000, 0, 2_750_011, 2_250_007 };
    const high_lens = [_]usize{ 3_500_000, 1_500_000, 65_536, 4_000_000, 2_250_007 };
    var slots: [lens.len][]u8 = undefined;
    var ers: [lens.len]Run = undefined;
    var hrs: [lens.len]Run = undefined;
    var total: usize = 0;
    for (lens, high_lens, 0..) |el, hl, i| {
        const cap = @max(el, hl) + 128;
        slots[i] = try a.alloc(u8, cap);
        fillPattern(slots[i], @intCast(i + 11));
        ers[i] = .{ .ptr = slots[i].ptr, .len = el };
        hrs[i] = .{ .ptr = slots[i].ptr, .len = hl };
        total += el;
    }
    defer for (slots) |s| a.free(s);
    try std.testing.expect(total >= parallel_threshold);

    const flat = try a.alloc(u8, total);
    defer a.free(flat);
    saveRuns(&ers, flat);

    var off: usize = 0;
    for (lens, 0..) |el, i| {
        try std.testing.expectEqualSlices(u8, slots[i][0..el], flat[off..][0..el]);
        off += el;
    }

    for (slots) |s| @memset(s, 0xCC);
    restoreRuns(&ers, &hrs, flat);
    off = 0;
    for (lens, high_lens, 0..) |el, hl, i| {
        try std.testing.expectEqualSlices(u8, flat[off..][0..el], slots[i][0..el]);
        if (hl > el) for (slots[i][el..hl]) |b| try std.testing.expectEqual(@as(u8, 0), b);
        const guard = @max(el, hl);
        for (slots[i][guard..]) |b| try std.testing.expectEqual(@as(u8, 0xCC), b);
        off += el;
    }

    // Exercise parallel clearTail across a >= 8 MiB tail on a single large run as well.
    const big = try a.alloc(u8, 9 * 1024 * 1024);
    defer a.free(big);
    fillPattern(big, 0x33);
    const keep_n: usize = 512 * 1024;
    const saved_prefix = try a.dupe(u8, big[0..keep_n]);
    defer a.free(saved_prefix);
    clearTail(&.{.{ .ptr = big.ptr, .len = keep_n }}, &.{.{ .ptr = big.ptr, .len = big.len }});
    try std.testing.expectEqualSlices(u8, saved_prefix, big[0..keep_n]);
    for (big[keep_n..]) |b| try std.testing.expectEqual(@as(u8, 0), b);

    // Exercise multi-thread clearBytes and copyPairsParallel on >= 8 MiB payloads.
    const dst = try a.alloc(u8, big.len);
    defer a.free(dst);
    fillPattern(big, 0x77);
    const pairs = [_]Pair{
        .{ .live = big.ptr, .saved = dst.ptr, .len = 4_500_001 },
        .{ .live = big.ptr + 4_500_001, .saved = dst.ptr + 4_500_001, .len = big.len - 4_500_001 },
    };
    copyPairsParallel(&pairs, true);
    try std.testing.expectEqualSlices(u8, big, dst);
    clearBytes(big);
    for (big) |b| try std.testing.expectEqual(@as(u8, 0), b);
    copyPairsParallel(&pairs, false);
    try std.testing.expectEqualSlices(u8, dst, big);
}

test "kv_copy: BufferPool and evictMaybe recycle matching allocations and free mismatches with zero leaks" {
    const a = std.testing.allocator;
    var pool: BufferPool = .{};
    defer pool.deinit(a);

    const b1 = try pool.takeReuse(a, 1024);
    const b1_ptr = b1.ptr;
    pool.give(a, b1);
    try std.testing.expectEqual(@as(u64, 1024), pool.spare());
    try std.testing.expect(pool.fitsReuse(900));
    try std.testing.expect(!pool.fitsReuse(2048));

    const b1_again = try pool.takeReuse(a, 900);
    try std.testing.expectEqual(b1_ptr, b1_again.ptr);
    try std.testing.expectEqual(@as(usize, 1024), b1_again.len);
    try std.testing.expectEqual(@as(u64, 0), pool.spare());

    const kept = evictMaybe(a, b1_again, 800, reuseMax(800, 1 << 20));
    try std.testing.expect(kept != null);
    try std.testing.expectEqual(b1_ptr, kept.?.ptr);
    try std.testing.expect(evictMaybe(a, kept.?, 2000, 4000) == null);

    // Trim frees the largest buffers first and obeys room.
    pool.give(a, try a.alloc(u8, 4096));
    pool.give(a, try a.alloc(u8, 16384));
    pool.give(a, try a.alloc(u8, 8192));
    try std.testing.expectEqual(@as(u64, 28672), pool.spare());
    pool.trim(a, 13000);
    try std.testing.expectEqual(@as(u64, 12288), pool.spare());
    pool.deinit(a);
    try std.testing.expectEqual(@as(u64, 0), pool.spare());
}
