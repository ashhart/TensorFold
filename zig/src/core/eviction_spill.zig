//! Opt-in eviction images: background write and read workers own all disk I/O off the engine thread.
const std = @import("std");
const platform = @import("sys");
pub const data = @import("eviction_spill_data.zig");
const expiry = @import("rows_expiry.zig");
const file = @import("rows_file.zig");
const a = data.a;
pub const lifetime_s: i64 = 6 * 60 * 60;
pub const slots = 8;
const max_records = 128;
extern "c" fn flock(fd: c_int, operation: c_int) c_int;

pub const Options = struct {
    io: file.IO = .{},
    ctx: ?*anyopaque = null,
    free: *const fn (?*anyopaque, [:0]const u8) ?u64 = freeDefault,
    clock: *const fn () ?i64 = expiry.wallSeconds,
    load: *const fn (?*anyopaque, []const u8, data.Name, u64) anyerror!*data.Blob = loadDefault,
    staging_limit: ?u64 = null,
    ttl_s: u32 = @intCast(lifetime_s),
    /// For tests that ask once: offer, plan and recall wait for the worker's lock. Serving leaves it off.
    wait_lock: bool = false,
    fn loadDefault(_: ?*anyopaque, dir: []const u8, name: data.Name, cap: u64) !*data.Blob {
        return data.load(dir, name, cap);
    }
    fn freeDefault(_: ?*anyopaque, dir: [:0]const u8) ?u64 {
        return @import("lanes").learned_disk.available(dir);
    }
};
const Record = struct {
    arena: std.heap.ArenaAllocator,
    meta: data.Meta,
    bytes: u64,
    used_s: i64,
    generation: u64,
    order: u64,
    unreadable: bool = false,
    fn deinit(r: *Record) void {
        r.arena.deinit();
    }
};
pub const Snapshot = struct { held: u64, staged: u64, written: u64, read: u64, failed: u64, skipped: u64, records: usize };
pub const Store = struct {
    dir: [:0]u8,
    budget_root: [:0]u8,
    o: Options,
    cap: u64,
    floor: u64,
    daily: u64,
    limit: u64,
    mutex: std.atomic.Mutex = .unlocked,
    queue: [slots]?*data.Blob = @splat(null),
    records: [max_records]?Record = @splat(null),
    wanted: ?data.Name = null,
    flight: ?data.Name = null,
    ready: ?*data.Blob = null,
    reading: bool = false, // read worker owns a read and its error cleanup, independent of the waiter
    reading_name: ?data.Name = null, // pinned against writer prune/evict while read worker accesses its file
    has_wanted: std.atomic.Value(bool) = .init(false),
    staged: std.atomic.Value(u64) = .init(0),
    held: std.atomic.Value(u64) = .init(0),
    written: std.atomic.Value(u64) = .init(0),
    read: std.atomic.Value(u64) = .init(0),
    failed: std.atomic.Value(u64) = .init(0),
    skipped: std.atomic.Value(u64) = .init(0),
    generation: std.atomic.Value(u64) = .init(1),
    clear_pending: std.atomic.Value(bool) = .init(false),
    disabled: std.atomic.Value(bool) = .init(false),
    closing: std.atomic.Value(bool) = .init(false),
    initialized: std.atomic.Value(bool) = .init(false),
    thread: std.Thread,
    read_thread: std.Thread,
    sequence: u64 = 0,
    last_order: u64 = 0,
    lock_fd: c_int = -1,

    pub fn open(parent: []const u8, cap: u64, floor: u64, daily: u64, staging: u64, o: Options) !*Store {
        if (comptime @import("builtin").os.tag == .windows) return error.SpillPlatform;
        if (cap == 0 or (o.staging_limit orelse staging) == 0 or o.ttl_s == 0 or o.ttl_s > lifetime_s) return error.SpillCapacity;
        const s = try a.create(Store);
        errdefer a.destroy(s);
        const dir = try std.fmt.allocPrintSentinel(a, "{s}/eviction-v1", .{parent}, 0);
        errdefer a.free(dir);
        const budget_root = try a.dupeSentinel(u8, std.fs.path.dirname(parent) orelse ".", 0);
        errdefer a.free(budget_root);
        s.* = .{ .dir = dir, .budget_root = budget_root, .o = o, .cap = cap, .floor = floor, .daily = daily, .limit = o.staging_limit orelse staging, .thread = undefined, .read_thread = undefined };
        s.thread = try std.Thread.spawn(.{}, run, .{s});
        s.read_thread = std.Thread.spawn(.{}, runReader, .{s}) catch |err| {
            s.disable();
            s.closing.store(true, .release);
            s.thread.join();
            if (s.lock_fd >= 0) {
                _ = platform.c.close(s.lock_fd);
                s.lock_fd = -1;
            }
            return err;
        };
        return s;
    }
    fn lock(s: *Store) void {
        while (!s.mutex.tryLock()) std.Thread.yield() catch {};
    }
    fn enter(s: *Store) bool {
        if (!s.o.wait_lock) return s.mutex.tryLock();
        s.lock();
        return true;
    }
    pub fn now(s: *const Store) ?i64 {
        return s.o.clock();
    }
    pub fn reserve(s: *Store, bytes: u64) bool {
        if (s.disabled.load(.acquire) or bytes > s.limit) return false;
        var old = s.staged.load(.acquire);
        while (old <= s.limit - bytes) {
            old = s.staged.cmpxchgWeak(old, old + bytes, .acq_rel, .acquire) orelse return true;
        }
        _ = s.skipped.fetchAdd(1, .monotonic);
        return false;
    }
    pub fn release(s: *Store, bytes: u64) void {
        const old = s.staged.fetchSub(bytes, .acq_rel);
        std.debug.assert(old >= bytes);
    }
    pub fn drop(s: *Store, b: *data.Blob) void {
        s.release(b.charge);
        b.destroy();
    }
    pub fn offer(s: *Store, b: *data.Blob) bool {
        if (!s.enter()) return false;
        defer s.mutex.unlock();
        if (s.disabled.load(.acquire)) return false;
        for (&s.queue) |*slot| if (slot.* == null) {
            b.generation = s.generation.load(.acquire);
            slot.* = b;
            return true;
        };
        _ = s.skipped.fetchAdd(1, .monotonic);
        return false;
    }
    fn choose(s: *Store, ctx: anytype, comptime matches: fn (@TypeOf(ctx), data.Meta) bool, longer: u32) ?data.Name {
        const now_s = s.now() orelse return null;
        const generation = s.generation.load(.acquire);
        var best: ?data.Name = null;
        var at = longer;
        for (s.records) |record| if (record) |r| {
            if (r.unreadable or r.generation != generation or s.dead(r.used_s, now_s) or r.meta.at <= at or !matches(ctx, r.meta)) continue;
            best = r.meta.name;
            at = r.meta.at;
        };
        return best;
    }
    fn request(s: *Store, name: data.Name) bool {
        if (s.flight) |flight| return std.mem.eql(u8, &flight, &name);
        s.flight = name;
        s.wanted = name;
        s.has_wanted.store(true, .release);
        return true;
    }
    /// One bounded read may be joined; another request can run cold rather than displace its waiter.
    pub fn plan(s: *Store, ctx: anytype, comptime matches: fn (@TypeOf(ctx), data.Meta) bool, longer: u32) ?data.Name {
        if (s.disabled.load(.acquire) or !s.enter()) return null;
        defer s.mutex.unlock();
        const name = s.choose(ctx, matches, longer) orelse return null;
        return if (s.request(name)) name else null;
    }
    pub fn pending(s: *Store, name: data.Name) bool {
        if (s.disabled.load(.acquire)) return false;
        if (!s.mutex.tryLock()) return true;
        defer s.mutex.unlock();
        const flight = s.flight orelse return false;
        return std.mem.eql(u8, &flight, &name) and s.ready == null;
    }
    /// Whether any staged blob, queued write, or in-flight spill I/O is still pending.
    pub fn hasPending(s: *Store) bool {
        if (s.staged.load(.acquire) > 0) return true;
        if (!s.mutex.tryLock()) return true;
        defer s.mutex.unlock();
        if (s.reading) return true;
        if (s.disabled.load(.acquire)) return false;
        if (s.flight != null or s.wanted != null or s.ready != null) return true;
        for (s.queue) |slot| if (slot != null) return true;
        return false;
    }
    /// Cancelled or admitted waiters release their ready buffer without any filesystem operation.
    pub fn sweep(s: *Store, ctx: anytype, comptime named: fn (@TypeOf(ctx), data.Name) bool) void {
        if (!s.mutex.tryLock()) return;
        const flight = s.flight orelse {
            s.mutex.unlock();
            return;
        };
        if (named(ctx, flight)) {
            s.mutex.unlock();
            return;
        }
        s.flight = null;
        s.wanted = null;
        const old = s.ready;
        s.ready = null;
        s.mutex.unlock();
        if (old) |b| s.drop(b);
    }
    /// No disk wait or worker lock wait: queued admission may wait for plan(), direct callers may run cold.
    pub fn recall(s: *Store, ctx: anytype, comptime matches: fn (@TypeOf(ctx), data.Meta) bool, longer: u32) ?*data.Blob {
        if (s.disabled.load(.acquire) or !s.enter()) return null;
        defer s.mutex.unlock();
        const name = s.choose(ctx, matches, longer) orelse return null;
        if (s.ready) |b| if (b.generation == s.generation.load(.acquire) and std.mem.eql(u8, &b.meta.name, &name) and matches(ctx, b.meta)) {
            s.ready = null;
            s.flight = null;
            return b;
        };
        _ = s.request(name);
        return null;
    }
    pub fn snapshot(s: *Store) Snapshot {
        var count: usize = 0;
        if (s.mutex.tryLock()) {
            for (s.records) |record| {
                if (record != null) count += 1;
            }
            s.mutex.unlock();
        }
        return .{ .held = s.held.load(.acquire), .staged = s.staged.load(.acquire), .written = s.written.load(.acquire), .read = s.read.load(.acquire), .failed = s.failed.load(.acquire), .skipped = s.skipped.load(.acquire), .records = count };
    }
    pub fn forget(s: *Store) u64 {
        _ = s.generation.fetchAdd(1, .acq_rel);
        s.clear_pending.store(true, .release);
        return s.held.load(.acquire);
    }
    pub fn disable(s: *Store) void {
        s.disabled.store(true, .release);
    }
    /// Teardown joins outside the serving loop; cache-pressure transitions never join or fence these workers.
    pub fn close(s: *Store) void {
        s.disable();
        s.closing.store(true, .release);
        s.read_thread.join();
        s.thread.join();
        if (s.lock_fd >= 0) _ = platform.c.close(s.lock_fd);
        for (&s.records) |*r| if (r.*) |*record| record.deinit();
        if (s.ready) |b| s.drop(b);
        for (s.queue) |slot| if (slot) |b| s.drop(b);
        a.free(s.dir);
        a.free(s.budget_root);
        a.destroy(s);
    }
    fn dead(s: *const Store, used: i64, now_s: i64) bool {
        return used <= now_s and now_s - used >= s.o.ttl_s;
    }
    fn indexLocked(s: *const Store, name: data.Name) ?usize {
        for (s.records, 0..) |record, i| if (record) |r| if (std.mem.eql(u8, &r.meta.name, &name)) return i;
        return null;
    }
    fn isReadingLocked(s: *const Store, name: data.Name) bool {
        return if (s.reading_name) |active| std.mem.eql(u8, &active, &name) else false;
    }
    fn remove(s: *Store, i: usize, allow_reading: bool) bool {
        s.lock();
        const old = s.records[i] orelse {
            s.mutex.unlock();
            return true;
        };
        if (!allow_reading and s.isReadingLocked(old.meta.name)) {
            s.mutex.unlock();
            return false;
        }
        const name = old.meta.name;
        s.mutex.unlock();
        data.unlink(s.dir, name, s.o.io) catch return false;
        s.lock();
        const cur = s.records[i] orelse {
            s.mutex.unlock();
            return true;
        };
        if (!std.mem.eql(u8, &cur.meta.name, &name)) {
            s.mutex.unlock();
            return true;
        }
        var removed = cur;
        s.records[i] = null;
        s.mutex.unlock();
        _ = s.held.fetchSub(removed.bytes, .acq_rel);
        removed.deinit();
        return true;
    }
    fn dropStaleReadyLocked(s: *Store) ?*data.Blob {
        const stale = if (s.ready) |b| b.generation != s.generation.load(.acquire) or s.indexLocked(b.meta.name) == null else false;
        if (!stale) return null;
        const old = s.ready;
        s.ready = null;
        if (!s.reading) {
            s.flight = null;
            s.wanted = null;
        }
        return old;
    }
    fn prune(s: *Store, now_s: i64) void {
        const gen = s.generation.load(.acquire);
        var stale_idx: [max_records]u8 = undefined;
        var stale_n: usize = 0;
        var old_ready: ?*data.Blob = null;
        const has_records = s.held.load(.acquire) > 0;
        s.lock();
        if (has_records) {
            for (s.records, 0..) |record, i| if (record) |r| {
                if (!s.isReadingLocked(r.meta.name) and (r.generation != gen or s.dead(r.used_s, now_s))) {
                    stale_idx[stale_n] = @intCast(i);
                    stale_n += 1;
                }
            };
        }
        if (stale_n == 0) old_ready = s.dropStaleReadyLocked();
        s.mutex.unlock();
        if (stale_n > 0) {
            for (stale_idx[0..stale_n]) |i| _ = s.remove(i, false);
            s.lock();
            old_ready = s.dropStaleReadyLocked();
            s.mutex.unlock();
        }
        if (old_ready) |b| s.drop(b);
    }
    fn census(s: *Store) !u64 {
        const dir = platform.c.opendir(s.dir) orelse return error.SpillDirectory;
        defer _ = platform.c.closedir(dir);
        var total: u64 = 0;
        while (platform.c.readdir(dir)) |ent| {
            const name = std.mem.sliceTo(&ent.name, 0);
            if (!std.mem.endsWith(u8, name, ".ev") and !std.mem.endsWith(u8, name, ".part")) continue;
            var buf: [1200]u8 = undefined;
            const path = try std.fmt.bufPrintSentinel(&buf, "{s}/{s}", .{ s.dir, name }, 0);
            var known = false;
            if (name.len == 67 and std.mem.endsWith(u8, name, ".ev")) {
                var key: data.Name = undefined;
                _ = std.fmt.hexToBytes(&key, name[0..64]) catch return error.SpillName;
                s.lock();
                known = s.indexLocked(key) != null or s.isReadingLocked(key);
                s.mutex.unlock();
            }
            if (!known) {
                if (s.o.io.unlink(s.o.io.ctx, path)) |_| continue else |_| {}
            }
            total = try std.math.add(u64, total, try @import("lanes").learned_dirs.fileBytes(path));
        }
        return total;
    }
    fn room(s: *Store, bytes: u64, meta: usize, disk_census: bool, incoming_order: ?u64) bool {
        if (bytes > s.cap or meta > @min(s.cap, 16 << 20)) return false;
        while (true) {
            var oldest: ?usize = null;
            var oldest_order: u64 = 0;
            var count: usize = 0;
            var metadata: u64 = 0;
            s.lock();
            for (s.records, 0..) |record, i| if (record) |r| {
                count += 1;
                metadata += r.meta.bytes();
                if (!s.isReadingLocked(r.meta.name) and (oldest == null or r.order < oldest_order)) {
                    oldest = i;
                    oldest_order = r.order;
                }
            };
            s.mutex.unlock();
            const disk = if (disk_census) s.census() catch return false else s.held.load(.acquire);
            if (count < max_records and metadata + meta <= @min(s.cap, 16 << 20) and disk <= s.cap - bytes) return true;
            if (oldest == null) return false;
            if (incoming_order) |order| if (order <= oldest_order) return false;
            if (!s.remove(oldest.?, false)) return false;
        }
    }
    fn install(s: *Store, b: *data.Blob, bytes: u64, used: i64, recovered: bool) !void {
        s.lock();
        defer s.mutex.unlock();
        const i = for (s.records, 0..) |r, idx| {
            if (r == null) break idx;
        } else return error.SpillCapacity;
        const order: u64 = if (recovered) @intCast(@max(used, 0)) else s.last_order +| 1;
        s.last_order = @max(s.last_order, order);
        s.records[i] = .{ .arena = b.arena, .meta = b.meta, .bytes = bytes, .used_s = used, .generation = b.generation, .order = order };
        b.arena = .init(a);
        _ = s.held.fetchAdd(bytes, .release);
    }
    fn save(s: *Store, b: *data.Blob) !void {
        defer s.drop(b);
        if (b.generation != s.generation.load(.acquire)) return;
        const now_s = s.now() orelse return error.SpillClock;
        if (s.dead(b.meta.evicted_s, now_s)) return;
        const bytes = b.length + b.meta.bytes() + @sizeOf(file.Trailer);
        const available = s.o.free(s.o.ctx, s.dir) orelse return error.SpillUnavailable;
        if (available < s.floor or bytes > available - s.floor) return error.SpillFloor;
        s.lock();
        const existing = s.indexLocked(b.meta.name);
        s.mutex.unlock();
        if (existing) |i| if (!s.remove(i, false)) return error.SpillDelete;
        if (!s.room(bytes, b.meta.bytes(), true, null)) return error.SpillCapacity;
        const permit = try @import("eviction_spill_budget.zig").reserve(s.budget_root, s.daily, bytes, now_s, s.o.io);
        defer _ = platform.c.close(permit);
        s.sequence +%= 1;
        const written = try data.write(s.dir, b, s.o.io, s.sequence);
        errdefer data.unlink(s.dir, b.meta.name, s.o.io) catch {};
        try data.touch(s.dir, b.meta.name, b.meta.evicted_s);
        try data.syncDir(s.dir);
        if (b.generation != s.generation.load(.acquire)) {
            try data.unlink(s.dir, b.meta.name, s.o.io);
            return;
        }
        try s.install(b, written, b.meta.evicted_s, false);
        _ = s.written.fetchAdd(1, .release);
    }
    fn readOne(s: *Store, name: data.Name) !void {
        s.lock();
        const i = s.indexLocked(name) orelse {
            s.mutex.unlock();
            return;
        };
        const record = s.records[i].?;
        if (record.unreadable) {
            s.mutex.unlock();
            return;
        }
        const rec_bytes = record.bytes;
        const rec_used = record.used_s;
        const rec_gen = record.generation;
        const old_ready = s.ready;
        s.ready = null;
        s.mutex.unlock();
        if (old_ready) |old| s.drop(old);
        const now_s = s.now() orelse return error.SpillClock;
        if (s.dead(rec_used, now_s)) return;
        const charge = rec_bytes * 2 + @import("rows_file.zig").alignment + @sizeOf(data.Blob);
        if (!s.reserve(charge)) return;
        var reserved = true;
        defer if (reserved) s.release(charge);
        const b = try s.o.load(s.o.ctx, s.dir, name, s.cap);
        errdefer b.destroy();
        b.charge = charge;
        b.generation = rec_gen;
        try data.touch(s.dir, name, now_s);
        if (rec_gen != s.generation.load(.acquire)) {
            b.destroy();
            return;
        }
        s.lock();
        if (s.flight == null or !std.mem.eql(u8, &s.flight.?, &name)) {
            s.mutex.unlock();
            b.destroy();
            return;
        }
        const cur_i = s.indexLocked(name) orelse {
            s.mutex.unlock();
            b.destroy();
            return;
        };
        const old = s.ready;
        s.ready = b;
        s.records[cur_i].?.used_s = now_s;
        s.last_order +|= 1;
        s.records[cur_i].?.order = s.last_order;
        s.mutex.unlock();
        if (old) |previous| s.drop(previous);
        reserved = false;
        _ = s.read.fetchAdd(1, .release);
    }
    fn scan(s: *Store) !void {
        try expiry.makePath(a, s.dir);
        var lock_path: [1200]u8 = undefined;
        const lock_name = try std.fmt.bufPrintSentinel(&lock_path, "{s}/.owner", .{s.dir}, 0);
        s.lock_fd = platform.c.open(lock_name, .{ .ACCMODE = .RDWR, .CREAT = true, .NOFOLLOW = true, .CLOEXEC = true }, @as(platform.c.mode_t, 0o600));
        if (s.lock_fd < 0 or flock(s.lock_fd, 2 | 4) != 0) return error.SpillOwnerBusy;
        const dir = platform.c.opendir(s.dir) orelse return error.SpillDirectory;
        defer _ = platform.c.closedir(dir);
        while (platform.c.readdir(dir)) |ent| {
            const name = std.mem.sliceTo(&ent.name, 0);
            var buf: [1200]u8 = undefined;
            const path = std.fmt.bufPrintSentinel(&buf, "{s}/{s}", .{ s.dir, name }, 0) catch continue;
            if (std.mem.endsWith(u8, name, ".part")) {
                s.o.io.unlink(s.o.io.ctx, path) catch {};
                continue;
            }
            if (name.len != 67 or !std.mem.endsWith(u8, name, ".ev")) continue;
            var key: data.Name = undefined;
            _ = std.fmt.hexToBytes(&key, name[0..64]) catch continue;
            var o = data.open(s.dir, key, s.cap) catch {
                s.o.io.unlink(s.o.io.ctx, path) catch {};
                continue;
            };
            defer o.close();
            const b = try a.create(data.Blob);
            b.* = .{ .arena = .init(a), .meta = undefined, .payload = &.{} };
            defer b.destroy();
            b.meta = data.decode(&o, b.arena.allocator()) catch continue;
            const used = expiry.modified(path, false) orelse b.meta.evicted_s;
            const now_s = s.now() orelse continue;
            if (s.dead(used, now_s)) {
                s.o.io.unlink(s.o.io.ctx, path) catch {};
                continue;
            }
            const bytes = o.trailer.payload + o.trailer.meta + @sizeOf(file.Trailer);
            if (!s.room(bytes, b.meta.bytes(), false, @intCast(@max(used, 0)))) {
                s.o.io.unlink(s.o.io.ctx, path) catch {};
                continue;
            }
            b.generation = s.generation.load(.acquire);
            try s.install(b, bytes, used, true);
        }
    }
    fn run(s: *Store) void {
        s.scan() catch {
            if (s.lock_fd >= 0) {
                _ = platform.c.close(s.lock_fd);
                s.lock_fd = -1;
            }
            s.disable();
            _ = s.failed.fetchAdd(1, .monotonic);
            s.lock();
            const abandoned = s.queue;
            s.queue = @splat(null);
            s.mutex.unlock();
            for (abandoned) |slot| if (slot) |b| s.drop(b);
            s.initialized.store(true, .release);
            return;
        };
        s.initialized.store(true, .release);
        while (true) {
            _ = s.clear_pending.swap(false, .acq_rel);
            if (s.now()) |now_s| s.prune(now_s);
            s.lock();
            var job: ?*data.Blob = null;
            for (&s.queue) |*slot| if (slot.* != null) {
                job = slot.*;
                slot.* = null;
                break;
            };
            s.mutex.unlock();
            if (job) |b| {
                s.save(b) catch {
                    _ = s.failed.fetchAdd(1, .release);
                };
                continue;
            }
            if (s.closing.load(.acquire)) return;
            @import("rows_io.zig").nap();
        }
    }
    fn runReader(s: *Store) void {
        while (!s.initialized.load(.acquire)) {
            if (s.closing.load(.acquire)) return;
            @import("rows_io.zig").nap();
        }
        while (true) {
            if (s.has_wanted.load(.acquire)) {
                s.lock();
                const wanted = s.wanted;
                if (wanted) |name| {
                    s.wanted = null;
                    s.reading = true;
                    s.reading_name = name;
                }
                s.has_wanted.store(false, .release);
                s.mutex.unlock();
                if (wanted) |name| {
                    s.readOne(name) catch {
                        _ = s.failed.fetchAdd(1, .release);
                        s.lock();
                        const idx = s.indexLocked(name);
                        if (idx) |i| s.records[i].?.unreadable = true;
                        s.mutex.unlock();
                        if (idx) |i| _ = s.remove(i, true);
                    };
                    s.lock();
                    s.reading = false;
                    s.reading_name = null;
                    if (s.ready == null and s.flight != null and std.mem.eql(u8, &s.flight.?, &name)) s.flight = null;
                    s.mutex.unlock();
                    continue;
                }
            }
            if (s.closing.load(.acquire)) return;
            @import("rows_io.zig").nap();
        }
    }
};
