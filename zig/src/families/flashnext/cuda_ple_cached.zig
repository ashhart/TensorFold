//! Raw NVFP4 PLE row cache with asynchronous direct-I/O read-ahead.
const std = @import("std");
const core = @import("core");
const direct_io = core.direct_io;

/// Bytes of a row's codes and scales a cache slot holds (dh / 2 + dh / 16 of a 160-wide head: 90).
pub const max_row = 96;
const words = max_row / 8;
/// Set in a slot's tag while its row is being written: the row's id + 1 is the rest.
const busy: u64 = 1 << 63;
const batch_ring = 16;
pub const max_workers = 128;
/// Most ids a worker claims at once (fewer when a batch is small, so that it spreads over the workers).
const claim_ids = 8;
/// A reader that finds its row busy waits for it this long, then reads the row itself.
const wait_spins = 20_000;

/// Where one shard's two arrays sit: file index, and byte offsets of the codes and scales.
pub const Shard = struct { file: u16, codes_at: u64, scales_at: u64 };

/// The busy tag owns every data access; its release/acquire pair publishes the complete raw row.
const Slot = extern struct { tag: u64, data: [words]u64 };

/// Reads of the last report period (TF_FLASHNEXT_GATHER_LOG=1).
pub const Stats = struct {
    hits: std.atomic.Value(u64) = .init(0),
    waited: std.atomic.Value(u64) = .init(0),
    own_reads: std.atomic.Value(u64) = .init(0),
    ahead_reads: std.atomic.Value(u64) = .init(0),
    ahead_skipped: std.atomic.Value(u64) = .init(0),
    ahead_rows: std.atomic.Value(u64) = .init(0),
};

const Batch = struct {
    ids: []i64 = &.{},
    grain: usize = 1,
    claimed: std.atomic.Value(usize) = .init(0),
    finished: std.atomic.Value(usize) = .init(0),
    done: bool = true,
};

pub const Reader = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    files: []direct_io.File,
    shards: []Shard,
    /// first row of each shard, and the row count at the end
    starts: []i64,
    row_codes: usize,
    row_scales: usize,
    slots: []Slot,
    shift: u6,
    stats: Stats = .{},
    // the read-ahead queue
    mutex: std.Io.Mutex = .init,
    batches: [batch_ring]Batch = @splat(.{}),
    head: usize = 0,
    tail: usize = 0,
    go: std.atomic.Value(u32) = .init(0),
    stopping: std.atomic.Value(bool) = .init(false),
    threads: [max_workers]std.Thread = undefined,
    spawned: usize = 0,
    want_workers: usize,

    /// `paths` are opened for reading; `slot_count` is a power of two. The reader owns nothing the arguments pass.
    pub fn create(gpa: std.mem.Allocator, io: std.Io, paths: []const [:0]const u8, shards: []const Shard, starts: []const i64, row_codes: usize, row_scales: usize, slot_count: usize, n_workers: usize) !*Reader {
        if (row_codes == 0 or row_codes + row_scales > max_row or slot_count < 2 or !std.math.isPowerOfTwo(slot_count) or shards.len + 1 != starts.len) return error.UnexpectedTensor;
        const r = try gpa.create(Reader);
        errdefer gpa.destroy(r);
        const files = try gpa.alloc(direct_io.File, paths.len);
        errdefer gpa.free(files);
        var opened: usize = 0;
        errdefer for (files[0..opened]) |*f| f.close();
        for (paths, files) |p, *f| {
            f.* = try direct_io.File.open(p);
            opened += 1;
        }
        const own_shards = try gpa.dupe(Shard, shards);
        errdefer gpa.free(own_shards);
        const own_starts = try gpa.dupe(i64, starts);
        errdefer gpa.free(own_starts);
        // anonymous memory, zero until a slot is written: only the slots in use are resident
        const mem = try std.posix.mmap(null, slot_count * @sizeOf(Slot), .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
        // Commit the bounded cache once at load so prompt reads never pay first-touch page faults.
        @memset(mem, 0);
        r.* = .{
            .gpa = gpa,
            .io = io,
            .files = files,
            .shards = own_shards,
            .starts = own_starts,
            .row_codes = row_codes,
            .row_scales = row_scales,
            .slots = @as([*]Slot, @ptrCast(mem.ptr))[0..slot_count],
            .shift = @intCast(@as(u32, 64) - std.math.log2_int(usize, slot_count)),
            .want_workers = @min(n_workers, max_workers),
        };
        _ = r.startWorkers();
        return r;
    }

    /// Stops the workers and releases the files and the cache.
    pub fn destroy(r: *Reader) void {
        r.stopping.store(true, .release);
        _ = r.go.fetchAdd(1, .release);
        r.io.futexWake(u32, &r.go.raw, std.math.maxInt(u32));
        for (r.threads[0..r.spawned]) |th| th.join();
        for (&r.batches) |*b| if (!b.done) r.gpa.free(b.ids);
        for (r.files) |*f| f.close();
        std.posix.munmap(@as([*]align(std.heap.page_size_min) u8, @ptrCast(@alignCast(r.slots.ptr)))[0 .. r.slots.len * @sizeOf(Slot)]);
        r.gpa.free(r.files);
        r.gpa.free(r.shards);
        r.gpa.free(r.starts);
        r.gpa.destroy(r);
    }

    fn slotOf(r: *const Reader, id: u64) *Slot {
        return &r.slots[(id *% 0x9E3779B97F4A7C15) >> r.shift];
    }

    fn locate(r: *const Reader, id: i64) ?struct { shard: usize, local: u64 } {
        const n = r.shards.len;
        if (id < 0 or id >= r.starts[n]) return null;
        var lo: usize = 0;
        var hi = n;
        while (lo + 1 < hi) {
            const mid = (lo + hi) / 2;
            if (r.starts[mid] <= id) lo = mid else hi = mid;
        }
        return .{ .shard = lo, .local = @intCast(id - r.starts[lo]) };
    }

    /// The row's codes then scales from the file, ahead of nothing: two positional reads.
    fn readRaw(r: *const Reader, shard: usize, local: u64, out: *[max_row]u8) !void {
        var buf: [2 * direct_io.alignment]u8 align(direct_io.alignment) = undefined;
        @memset(out, 0);
        const s = r.shards[shard];
        const f = r.files[s.file];
        const codes = f.read(&buf, s.codes_at + local * r.row_codes, r.row_codes) catch |err| return if (err == error.EndOfFile) error.PleShortRead else err;
        @memcpy(out[0..r.row_codes], codes);
        const scales = f.read(&buf, s.scales_at + local * r.row_scales, r.row_scales) catch |err| return if (err == error.EndOfFile) error.PleShortRead else err;
        @memcpy(out[r.row_codes..][0..r.row_scales], scales);
    }

    fn store(slot: *Slot, raw: *const [max_row]u8) void {
        @memcpy(std.mem.asBytes(&slot.data), raw);
    }

    fn load(slot: *const Slot, raw: *[max_row]u8) void {
        @memcpy(raw, std.mem.asBytes(&slot.data));
    }

    /// Row `id`'s codes and scales, from the cache or the file.
    pub fn get(r: *Reader, id: i64, out: *[max_row]u8) !void {
        const loc = r.locate(id) orelse return error.UnexpectedTensor;
        const want: u64 = @as(u64, @intCast(id)) + 1;
        const slot = r.slotOf(want);
        var spins: u32 = 0;
        var waited = false;
        while (true) {
            const t = @atomicLoad(u64, &slot.tag, .acquire);
            if (t == want) {
                // Claim a cache hit too: a tag can return to want after two colliding writers (ABA).
                if (@cmpxchgStrong(u64, &slot.tag, want, want | busy, .acq_rel, .monotonic) != null) continue;
                load(slot, out);
                @atomicStore(u64, &slot.tag, want, .release);
                _ = r.stats.hits.fetchAdd(1, .monotonic);
                if (waited) _ = r.stats.waited.fetchAdd(1, .monotonic);
                return;
            }
            if (t == (want | busy) and spins < wait_spins) {
                spins += 1;
                waited = true;
                if (spins % 64 == 0) std.Thread.yield() catch {} else std.atomic.spinLoopHint();
                continue;
            }
            if (t & busy == 0 and @cmpxchgStrong(u64, &slot.tag, t, want | busy, .acq_rel, .monotonic) == null) {
                r.readRaw(loc.shard, loc.local, out) catch |err| {
                    @atomicStore(u64, &slot.tag, 0, .release);
                    return err;
                };
                store(slot, out);
                @atomicStore(u64, &slot.tag, want, .release);
                _ = r.stats.own_reads.fetchAdd(1, .monotonic);
                return;
            }
            // the slot is another row's in the middle of a write: read without keeping the row
            try r.readRaw(loc.shard, loc.local, out);
            _ = r.stats.own_reads.fetchAdd(1, .monotonic);
            return;
        }
    }

    /// Reads row `id` into the cache unless it is there or under way.
    fn fetch(r: *Reader, id: i64) void {
        const loc = r.locate(id) orelse return;
        const want: u64 = @as(u64, @intCast(id)) + 1;
        const slot = r.slotOf(want);
        const t = @atomicLoad(u64, &slot.tag, .acquire);
        if (t == want or t == (want | busy) or t & busy != 0 or @cmpxchgStrong(u64, &slot.tag, t, want | busy, .acq_rel, .monotonic) != null) {
            _ = r.stats.ahead_skipped.fetchAdd(1, .monotonic);
            return;
        }
        var raw: [max_row]u8 = @splat(0);
        r.readRaw(loc.shard, loc.local, &raw) catch {
            @atomicStore(u64, &slot.tag, 0, .release);
            return;
        };
        store(slot, &raw);
        @atomicStore(u64, &slot.tag, want, .release);
        _ = r.stats.ahead_reads.fetchAdd(1, .monotonic);
    }

    /// Copies global row ids into the read-ahead queue; a full queue drops the hint.
    pub fn prefetch(r: *Reader, ids: []const i64) void {
        if (ids.len == 0 or r.want_workers == 0) return;
        const own = r.gpa.dupe(i64, ids) catch return;
        r.mutex.lockUncancelable(r.io);
        if (r.tail - r.head == batch_ring or r.startWorkers() == 0) {
            r.mutex.unlock(r.io);
            r.gpa.free(own);
            return;
        }
        const b = &r.batches[r.tail % batch_ring];
        b.ids = own;
        b.grain = std.math.clamp((ids.len + r.want_workers - 1) / r.want_workers, 1, claim_ids);
        b.claimed.store(0, .monotonic);
        b.finished.store(0, .monotonic);
        b.done = false;
        r.tail += 1;
        const wake = @min(r.spawned, (ids.len + b.grain - 1) / b.grain);
        r.mutex.unlock(r.io);
        _ = r.stats.ahead_rows.fetchAdd(ids.len, .monotonic);
        _ = r.go.fetchAdd(1, .release);
        r.io.futexWake(u32, &r.go.raw, @intCast(wake));
    }

    /// Workers up to the wanted count (the mutex held); how many there are.
    fn startWorkers(r: *Reader) usize {
        while (r.spawned < r.want_workers) {
            r.threads[r.spawned] = std.Thread.spawn(.{}, work, .{r}) catch break;
            r.spawned += 1;
        }
        return r.spawned;
    }

    /// A slice of the newest batch with unclaimed ids (null: none), and its batch.
    fn claim(r: *Reader) ?struct { ids: []const i64, batch: *Batch } {
        r.mutex.lockUncancelable(r.io);
        defer r.mutex.unlock(r.io);
        // Newer drafts need their few rows sooner than a prompt chunk needs its many rows.
        var i = r.tail;
        while (i > r.head) {
            i -= 1;
            const b = &r.batches[i % batch_ring];
            const at = b.claimed.load(.monotonic);
            if (at >= b.ids.len) continue;
            const n = @min(b.grain, b.ids.len - at);
            b.claimed.store(at + n, .monotonic);
            return .{ .ids = b.ids[at..][0..n], .batch = b };
        }
        return null;
    }

    fn finish(r: *Reader, b: *Batch, n: usize) void {
        // the length before the count: the last finisher frees the ids
        const len = b.ids.len;
        if (b.finished.fetchAdd(n, .acq_rel) + n != len) return;
        r.mutex.lockUncancelable(r.io);
        defer r.mutex.unlock(r.io);
        r.gpa.free(b.ids);
        b.ids = &.{};
        b.done = true;
        while (r.head < r.tail and r.batches[r.head % batch_ring].done) r.head += 1;
    }

    fn work(r: *Reader) void {
        while (true) {
            const seen = r.go.load(.acquire);
            if (r.stopping.load(.acquire)) return;
            if (r.claim()) |c| {
                for (c.ids) |id| r.fetch(id);
                r.finish(c.batch, c.ids.len);
                continue;
            }
            r.io.futexWaitUncancelable(u32, &r.go.raw, seen);
        }
    }

    /// Returns once every asked-for row has been read (tests, and a clean stop).
    pub fn drain(r: *Reader) void {
        while (true) {
            r.mutex.lockUncancelable(r.io);
            const idle = r.head == r.tail;
            r.mutex.unlock(r.io);
            if (idle) return;
            std.Thread.yield() catch {};
        }
    }

    /// Takes the counters since the last call.
    pub fn take(r: *Reader) struct { hits: u64, waited: u64, own: u64, ahead: u64, skipped: u64, rows: u64 } {
        return .{
            .hits = r.stats.hits.swap(0, .monotonic),
            .waited = r.stats.waited.swap(0, .monotonic),
            .own = r.stats.own_reads.swap(0, .monotonic),
            .ahead = r.stats.ahead_reads.swap(0, .monotonic),
            .skipped = r.stats.ahead_skipped.swap(0, .monotonic),
            .rows = r.stats.ahead_rows.swap(0, .monotonic),
        };
    }
};

/// TF_FLASHNEXT_GATHER_READ=pread (or unset) enables the direct-I/O NVFP4 row cache.
pub fn preadOn() bool {
    return (@import("sys").environment.read(u8, "TF_FLASHNEXT_GATHER_READ", 0) catch 0) == 0;
}

/// TF_FLASHNEXT_GATHER_CACHE_MIB sizes the raw row cache (default 256 MiB; only used slots are resident).
pub fn cacheSlots() usize {
    const mib = @import("sys").environment.read(usize, "TF_FLASHNEXT_GATHER_CACHE_MIB", 256) catch 256;
    const bytes = std.math.mul(usize, mib, 1 << 20) catch (256 << 20);
    return @max(2, std.math.floorPowerOfTwo(usize, @max(@sizeOf(Slot), bytes) / @sizeOf(Slot)));
}

/// TF_FLASHNEXT_GATHER_THREADS: read-ahead threads (default 128, at most 128; 0 leaves reads to the gather).
pub fn workers() usize {
    return @import("sys").environment.read(usize, "TF_FLASHNEXT_GATHER_THREADS", 128) catch 128;
}

/// TF_FLASHNEXT_DRAFT_AHEAD=1 (default) reads a drafted token's rows while the head drafts the next.
pub fn draftAhead() bool {
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_DRAFT_AHEAD", true) catch true;
}

/// TF_FLASHNEXT_GATHER_READ=mmap explicitly selects mapped rows instead of positional reads.
pub fn mappedOn() bool {
    return (@import("sys").environment.read(u8, "TF_FLASHNEXT_GATHER_READ", 0) catch 0) == 1;
}
