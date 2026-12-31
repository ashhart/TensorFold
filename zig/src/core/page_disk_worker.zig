//! File-only worker: bounded private payloads and read-ahead results; no tree, family, device or request pointers.
const std = @import("std");
const chain = @import("rows_chain.zig");
const file = @import("rows_file.zig");
pub const fs = @import("page_disk_files.zig");
const clock = @import("rows_io.zig");
const a = fs.a;
const Ref = @import("page_disk_manifest.zig").Ref;
pub const Candidate = struct { name: chain.Name, at: u32, pages: usize };
pub const Bundle = struct {
    state: fs.Data,
    pages: []fs.Data,
    fn deinit(b: *Bundle) void {
        b.state.deinit();
        for (b.pages) |*p| p.deinit();
        a.free(b.pages);
    }
};
pub const Job = struct {
    tag: enum { write, read },
    name: chain.Name,
    kind: file.Kind = .block,
    at: u32 = 0,
    payload: []u8 = &.{},
    meta: []u8 = &.{},
    candidates: []Candidate = &.{},
    bundle: ?Bundle = null,
    done: std.atomic.Value(bool) = .init(false),
    taken: bool = false,
    discard: bool = false,
    failure: ?fs.Reason = null,
    charge: u64 = 0,
    read_epoch: u64 = 0,
    fn deinit(j: *Job) void {
        a.free(j.payload);
        a.free(j.meta);
        a.free(j.candidates);
        if (j.bundle) |*b| b.deinit();
        a.destroy(j);
    }
};
pub const ReadGate = struct { entered: std.atomic.Value(bool) = .init(false), proceed: std.atomic.Value(bool) = .init(false) };
pub const Worker = struct {
    read_gate: if (@import("builtin").is_test) ?*ReadGate else void = if (@import("builtin").is_test) null else {},
    forget_gate: if (@import("builtin").is_test) ?*ReadGate else void = if (@import("builtin").is_test) null else {},
    owner: std.mem.Allocator = a,
    root: [:0]u8,
    dir: [:0]u8,
    limits: fs.Limits,
    page: u32,
    page_bytes: u64,
    mutex: std.atomic.Mutex = .unlocked,
    slots: [128]?*Job = @splat(null),
    known: std.AutoHashMapUnmanaged(chain.Name, u64) = .empty,
    known_epoch: u64 = 0,
    used: u64 = 0,
    read_used: u64 = 0,
    stopping: std.atomic.Value(bool) = .init(false),
    exited: std.atomic.Value(bool) = .init(false),
    read_exited: std.atomic.Value(bool) = .init(false),
    ready: std.atomic.Value(bool) = .init(false),
    refs: std.atomic.Value(u32) = .init(3),
    thread: std.Thread,
    read_thread: std.Thread,
    io_thread: std.Thread.Id = 0,
    read_io_thread: std.Thread.Id = 0,
    writes: std.atomic.Value(u64) = .init(0),
    failure: ?anyerror = null,
    nonce: u64,
    pub fn open(root: []const u8, dir: []const u8, limits: fs.Limits, page: u32, page_bytes: u64) !*Worker {
        return openOwned(a, root, dir, limits, page, page_bytes);
    }
    fn openOwned(owner: std.mem.Allocator, root: []const u8, dir: []const u8, limits: fs.Limits, page: u32, page_bytes: u64) !*Worker {
        const w = spawned: {
            const w = try owner.create(Worker);
            errdefer owner.destroy(w);
            const r = try owner.dupeSentinel(u8, root, 0);
            errdefer owner.free(r);
            const d = try owner.dupeSentinel(u8, dir, 0);
            errdefer owner.free(d);
            w.* = .{ .owner = owner, .root = r, .dir = d, .limits = limits, .page = page, .page_bytes = page_bytes, .thread = undefined, .read_thread = undefined, .nonce = @truncate(@as(u128, @intCast(clock.nowNs()))) };
            w.thread = try std.Thread.spawn(.{}, runWrite, .{w});
            w.read_thread = std.Thread.spawn(.{}, runRead, .{w}) catch |err| {
                w.stopping.store(true, .release);
                while (!w.exited.load(.acquire)) clock.nap();
                w.thread.join();
                return err;
            };
            break :spawned w;
        };
        while (!w.ready.load(.acquire)) clock.nap();
        if (w.failure) |err| {
            w.close();
            return err;
        }
        return w;
    }
    fn lock(w: *Worker) void {
        while (!w.mutex.tryLock()) std.Thread.yield() catch {};
    }
    pub fn has(w: *Worker, name: chain.Name) bool {
        w.lock();
        defer w.mutex.unlock();
        if (w.known.contains(name)) return true;
        for (w.slots) |j_| if (j_) |j| if (j.tag == .write and std.mem.eql(u8, &name, &j.name) and (!j.done.load(.acquire) or j.failure == null)) return true;
        return false;
    }
    pub fn fits(w: *Worker, bytes: u64) bool {
        w.lock();
        defer w.mutex.unlock();
        if (w.stopping.load(.acquire) or bytes > w.limits.staging -| w.used) return false;
        for (w.slots) |j| if (j == null) return true;
        return false;
    }
    pub fn submit(w: *Worker, j: *Job) bool {
        w.lock();
        defer w.mutex.unlock();
        if (w.stopping.load(.acquire)) return false;
        if (j.tag == .write and j.payload.len + j.meta.len > w.limits.staging -| w.used) return false;
        for (&w.slots) |*slot| if (slot.* == null) {
            slot.* = j;
            if (j.tag == .write) w.used += j.payload.len + j.meta.len;
            return true;
        };
        return false;
    }
    pub fn readJob(w: *Worker, name: chain.Name) ?*Job {
        w.lock();
        defer w.mutex.unlock();
        for (w.slots) |j_| if (j_) |j| if (j.tag == .read and !j.discard and std.mem.eql(u8, &j.name, &name)) return j;
        return null;
    }
    pub fn remove(w: *Worker, j: *Job) void {
        w.lock();
        defer w.mutex.unlock();
        for (&w.slots) |*slot| if (slot.* == j) {
            slot.* = null;
            if (j.tag == .write) w.used -= j.payload.len + j.meta.len else w.read_used -= j.charge;
            j.deinit();
            return;
        };
        unreachable;
    }
    pub fn reap(w: *Worker) [5]u64 {
        var failures: [5]u64 = @splat(0);
        // Only the engine removes jobs; the worker never touches a published completed payload again.
        for (0..w.slots.len) |i| {
            w.lock();
            const j = w.slots[i];
            w.mutex.unlock();
            if (j) |x| if (x.tag == .write and x.done.load(.acquire)) {
                if (x.failure) |why| failures[@backingInt(why)] += 1;
                w.remove(x);
            };
        }
        return failures;
    }
    /// Dropped requests release completed buffers now; an active read releases them on completion.
    pub fn sweep(w: *Worker, ctx: *anyopaque, named: *const fn (*anyopaque, chain.Name) bool) void {
        w.lock();
        defer w.mutex.unlock();
        for (&w.slots) |*slot| if (slot.*) |j| {
            if (j.tag != .read or (!j.discard and named(ctx, j.name))) continue;
            j.discard = true;
            if (j.done.load(.acquire)) {
                w.read_used -= j.charge;
                j.deinit();
                slot.* = null;
            }
        };
    }
    fn writing(w: *const Worker, name: chain.Name) bool {
        for (w.slots) |slot| if (slot) |j| {
            if (j.tag == .write and !j.done.load(.acquire) and std.mem.eql(u8, &j.name, &name)) return true;
        };
        return false;
    }
    fn runnable(w: *const Worker, j: *const Job) bool {
        if (j.tag == .read) {
            if (j.discard) return true;
            for (j.candidates) |c| if (w.writing(c.name)) return false;
        } else if (j.kind == .state) {
            var i: usize = 0;
            while (i < j.meta.len / @sizeOf(Ref)) : (i += 1) {
                const ref = std.mem.bytesToValue(Ref, j.meta[i * @sizeOf(Ref) ..][0..@sizeOf(Ref)]);
                if (w.writing(ref.name)) return false;
            }
        }
        return true;
    }
    fn completeCut(w: *Worker, j: *const Job) bool {
        w.lock();
        defer w.mutex.unlock();
        var i: usize = 0;
        while (i < j.meta.len / @sizeOf(Ref)) : (i += 1) {
            const ref = std.mem.bytesToValue(Ref, j.meta[i * @sizeOf(Ref) ..][0..@sizeOf(Ref)]);
            if (!w.known.contains(ref.name)) return false;
        }
        return true;
    }
    fn nextTag(w: *Worker, tag: @FieldType(Job, "tag")) ?*Job {
        w.lock();
        defer w.mutex.unlock();
        for (w.slots) |j_| if (j_) |j| if (!j.taken and j.tag == tag and w.runnable(j)) {
            j.taken = true;
            return j;
        };
        return null;
    }
    fn next(w: *Worker) ?*Job {
        // Read-ahead is latency-sensitive; do not put it behind a long queue of writes.
        return w.nextTag(.read) orelse w.nextTag(.write);
    }
    fn runWrite(w: *Worker) void {
        w.io_thread = std.Thread.getCurrentId();
        fs.mkdir(w.dir) catch |err| {
            w.failure = err;
        };
        w.ready.store(true, .release);
        while (!w.stopping.load(.acquire)) {
            const j = w.nextTag(.write) orelse {
                clock.nap();
                continue;
            };
            _ = w.writes.fetchAdd(1, .monotonic);
            if (j.kind == .state and !w.completeCut(j)) {
                j.failure = .budget;
            } else fs.write(w.root, w.dir, w.limits, j.name, j.kind, w.page, j.at, j.payload, j.meta, w.nonce) catch |err| {
                j.failure = fs.reason(err);
            };
            w.nonce +%= 1;
            if (j.failure == null) {
                w.lock();
                w.known_epoch += 1;
                w.known.put(a, j.name, w.known_epoch) catch {};
                w.mutex.unlock();
            }
            w.lock();
            j.done.store(true, .release);
            w.mutex.unlock();
        }
        w.exited.store(true, .release);
        w.release();
    }
    fn runRead(w: *Worker) void {
        w.read_io_thread = std.Thread.getCurrentId();
        while (!w.ready.load(.acquire) and !w.stopping.load(.acquire)) clock.nap();
        while (w.failure == null and !w.stopping.load(.acquire)) {
            const j = w.nextTag(.read) orelse {
                clock.nap();
                continue;
            };
            w.lock();
            const skip = j.discard;
            w.mutex.unlock();
            if (comptime @import("builtin").is_test) if (w.read_gate) |g| {
                g.entered.store(true, .release);
                while (!g.proceed.load(.acquire)) clock.nap();
            };
            if (!skip) w.read(j);
            w.lock();
            if (j.discard) {
                if (j.bundle) |*b| b.deinit();
                j.bundle = null;
                w.read_used -= j.charge;
                j.charge = 0;
            }
            j.done.store(true, .release);
            w.mutex.unlock();
        }
        w.read_exited.store(true, .release);
        w.release();
    }
    fn read(w: *Worker, j: *Job) void {
        var failure: fs.Reason = .no_page;
        for (j.candidates) |c| {
            const seen = w.epoch();
            const b = w.load(c, seen) catch |err| {
                w.forgetAt(c.name, seen);
                if (failure == .no_page) failure = fs.reason(err);
                continue;
            };
            j.at = c.at;
            j.read_epoch = seen;
            j.bundle = b;
            j.charge = b.state.bytes.len + b.state.meta.len;
            for (b.pages) |p| j.charge += p.bytes.len + p.meta.len;
            w.lock();
            w.read_used += j.charge;
            w.mutex.unlock();
            return;
        }
        j.failure = failure;
    }
    fn load(w: *Worker, c: Candidate, state_epoch: u64) !Bundle {
        w.lock();
        const available = w.limits.reads -| w.read_used;
        w.mutex.unlock();
        var state = fs.read(w.dir, c.name, .state, w.page, available) catch |err| {
            w.forgetAt(c.name, state_epoch);
            return err;
        };
        errdefer state.deinit();
        if (state.at != c.at or state.meta.len % @sizeOf(Ref) != 0 or state.meta.len / @sizeOf(Ref) < c.pages) return error.Corrupt;
        const n = state.meta.len / @sizeOf(Ref);
        const total = try std.math.add(u64, state.bytes.len + state.meta.len, try std.math.mul(u64, n, std.mem.alignForward(u64, w.page_bytes, file.alignment)));
        if (total > available) return error.Budget;
        const pages = try a.alloc(fs.Data, n);
        errdefer a.free(pages);
        var done: usize = 0;
        errdefer for (pages[0..done]) |*p| p.deinit();
        for (pages, 0..) |*p, i| {
            const ref = std.mem.bytesToValue(Ref, state.meta[i * @sizeOf(Ref) ..][0..@sizeOf(Ref)]);
            const name = ref.name;
            if (ref.bytes == 0 or ref.bytes > w.page_bytes) return error.Corrupt;
            const block_epoch = w.epoch();
            p.* = fs.read(w.dir, name, .block, w.page, w.page_bytes) catch |err| {
                if (comptime @import("builtin").is_test) if (w.forget_gate) |g| {
                    g.entered.store(true, .release);
                    while (!g.proceed.load(.acquire)) clock.nap();
                };
                w.forgetAt(name, block_epoch);
                return err;
            };
            done += 1;
            if (p.len != ref.bytes or p.meta.len != 0 or p.at != 0) {
                w.forgetAt(name, block_epoch);
                return error.Corrupt;
            }
            w.lock();
            if (w.known.getOrPut(a, name)) |gop| {
                if (!gop.found_existing) gop.value_ptr.* = 0;
            } else |_| {}
            w.mutex.unlock();
        }
        return .{ .state = state, .pages = pages };
    }
    pub fn reject(w: *Worker, j: *const Job) void {
        if (j.bundle) |b| {
            const refs = b.state.meta;
            var i: usize = 0;
            while (i < refs.len / @sizeOf(Ref)) : (i += 1) {
                w.forgetAt(std.mem.bytesToValue(Ref, refs[i * @sizeOf(Ref) ..][0..@sizeOf(Ref)]).name, j.read_epoch);
            }
        }
        for (j.candidates) |c| if (c.at == j.at) w.forgetAt(c.name, j.read_epoch);
    }
    fn epoch(w: *Worker) u64 {
        w.lock();
        defer w.mutex.unlock();
        return w.known_epoch;
    }
    fn forgetAt(w: *Worker, name: chain.Name, seen: u64) void {
        w.lock();
        defer w.mutex.unlock();
        if (w.known.get(name)) |gen| {
            if (gen <= seen) _ = w.known.remove(name);
        }
    }
    pub fn idle(w: *Worker) bool {
        w.lock();
        defer w.mutex.unlock();
        for (w.slots) |j_| if (j_) |j| if (!j.done.load(.acquire)) return false;
        return true;
    }
    pub fn close(w: *Worker) void {
        const drain = clock.nowNs() + 5 * std.time.ns_per_s;
        while (!w.idle() and clock.nowNs() < drain) clock.nap();
        w.stopping.store(true, .release);
        const until = clock.nowNs() + 5 * std.time.ns_per_s;
        while ((!w.exited.load(.acquire) or !w.read_exited.load(.acquire)) and clock.nowNs() < until) clock.nap();
        if (w.exited.load(.acquire)) w.thread.join() else w.thread.detach();
        if (w.read_exited.load(.acquire)) w.read_thread.join() else w.read_thread.detach();
        w.release();
    }
    fn release(w: *Worker) void {
        if (w.refs.fetchSub(1, .acq_rel) == 1) {
            for (w.slots) |j| if (j) |p| p.deinit();
            w.known.deinit(a);
            const owner = w.owner;
            owner.free(w.root);
            owner.free(w.dir);
            owner.destroy(w);
        }
    }
};

const TrackedOwner = struct {
    const Entry = struct { bytes: []u8, alignment: std.mem.Alignment, frees: usize = 0 };
    entries: [3]Entry = undefined,
    count: usize = 0,
    fn allocator(o: *TrackedOwner) std.mem.Allocator {
        return .{ .ptr = o, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }
    fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ra: usize) ?[*]u8 {
        const o: *TrackedOwner = @ptrCast(@alignCast(ctx));
        const ptr = std.testing.allocator.rawAlloc(len, alignment, ra) orelse return null;
        o.entries[o.count] = .{ .bytes = ptr[0..len], .alignment = alignment };
        o.count += 1;
        return ptr;
    }
    fn resize(_: *anyopaque, _: []u8, _: std.mem.Alignment, _: usize, _: usize) bool {
        return false;
    }
    fn remap(_: *anyopaque, _: []u8, _: std.mem.Alignment, _: usize, _: usize) ?[*]u8 {
        return null;
    }
    fn free(ctx: *anyopaque, memory: []u8, _: std.mem.Alignment, _: usize) void {
        const o: *TrackedOwner = @ptrCast(@alignCast(ctx));
        for (o.entries[0..o.count]) |*entry| if (entry.bytes.ptr == memory.ptr) {
            entry.frees += 1;
            return;
        };
        unreachable;
    }
    fn deinit(o: *TrackedOwner) void {
        for (o.entries[0..o.count]) |entry| std.testing.allocator.rawFree(entry.bytes, entry.alignment, @returnAddress());
    }
};

test "page disk: post-spawn invalid root releases each worker allocation exactly once" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // the page tier is refused on Windows
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "regular-file", .data = "keep" });
    const root = try tmp.dir.realPathFileAlloc(t.io, "regular-file", t.allocator);
    defer t.allocator.free(root);
    const dir = try std.fmt.allocPrint(t.allocator, "{s}/identity", .{root});
    defer t.allocator.free(dir);
    var owner: TrackedOwner = .{};
    defer owner.deinit();
    try t.expectError(error.PageDiskDirectory, Worker.openOwned(owner.allocator(), root, dir, .{ .cap = 1 << 20, .daily = 1 << 20, .floor = 0 }, 4, 16));
    try t.expectEqual(@as(usize, 3), owner.count);
    for (owner.entries[0..owner.count]) |entry| try t.expectEqual(@as(usize, 1), entry.frees);
}

test "page disk: worker publishes dependencies before the manifest and reads after pending publication" {
    const t = std.testing;
    var w: Worker = undefined;
    w.slots = @splat(null);
    w.mutex = .unlocked;
    w.known = .empty;
    w.known_epoch = 0;
    defer w.known.deinit(t.allocator);
    var ref: Ref = .{ .name = @splat(1), .bytes = 16 };
    var block: Job = .{ .tag = .write, .name = ref.name };
    var state: Job = .{ .tag = .write, .name = @splat(2), .kind = .state, .meta = std.mem.asBytes(&ref) };
    var candidate = [_]Candidate{.{ .name = state.name, .at = 4, .pages = 1 }};
    var read: Job = .{ .tag = .read, .name = @splat(3), .candidates = &candidate };
    // Reused front slots put the newest manifest ahead of the older page writes.
    w.slots[0] = &state;
    w.slots[1] = &read;
    w.slots[2] = &block;
    try t.expect(w.next().? == &block);
    try t.expect(w.next() == null);
    block.done.store(true, .release);
    try w.known.put(t.allocator, block.name, 1);
    try t.expect(w.next().? == &state);
    try t.expect(w.completeCut(&state));
    try t.expect(w.next() == null);
    state.done.store(true, .release);
    try t.expect(w.next().? == &read);
    _ = w.known.remove(block.name);
    try t.expect(!w.completeCut(&state));
}

test "page disk: read-ahead completes on dedicated read lane while a write is blocked" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(root);
    const rz = try t.allocator.dupeSentinel(u8, root, 0);
    defer t.allocator.free(rz);
    const dir = try std.fmt.allocPrintSentinel(t.allocator, "{s}/0123456789abcdef", .{root}, 0);
    defer t.allocator.free(dir);
    try fs.mkdir(dir);
    const lim: fs.Limits = .{ .cap = 1 << 20, .daily = 1 << 20, .floor = 0, .staging = 1 << 20, .reads = 1 << 20 };

    const blk_name: chain.Name = @splat(0x11);
    const st_name: chain.Name = @splat(0x22);
    const blk_data: [16]u8 = @splat(0x5a);
    const st_data: [16]u8 = @splat(0x3c);
    var ref: Ref = .{ .name = blk_name, .bytes = blk_data.len };
    try fs.write(rz, dir, lim, blk_name, .block, 4, 0, &blk_data, &.{}, 1);
    try fs.write(rz, dir, lim, st_name, .state, 4, 4, &st_data, std.mem.asBytes(&ref), 2);

    const w = try Worker.open(root, dir, lim, 4, 16);
    defer w.close();

    const lock_fd = try fs.rootLock(rz);
    var locked = true;
    defer if (locked) fs.unlock(lock_fd);

    const wj = try a.create(Job);
    wj.* = .{ .tag = .write, .name = @splat(0x99), .kind = .block, .payload = try a.dupe(u8, &blk_data) };
    try t.expect(w.submit(wj));
    const wait_write = clock.nowNs() + 2 * std.time.ns_per_s;
    while (w.writes.load(.acquire) == 0 and clock.nowNs() < wait_write) clock.nap();
    try t.expectEqual(@as(u64, 1), w.writes.load(.acquire));

    const cands = try a.dupe(Candidate, &.{.{ .name = st_name, .at = 4, .pages = 1 }});
    const rj = try a.create(Job);
    rj.* = .{ .tag = .read, .name = @splat(0x77), .candidates = cands };
    try t.expect(w.submit(rj));

    const read_deadline = clock.nowNs() + 300 * std.time.ns_per_ms;
    while (!rj.done.load(.acquire) and clock.nowNs() < read_deadline) clock.nap();
    const read_finished_during_write = rj.done.load(.acquire);
    const write_still_blocked = !wj.done.load(.acquire);

    fs.unlock(lock_fd);
    locked = false;
    const drain_deadline = clock.nowNs() + 2 * std.time.ns_per_s;
    while ((!wj.done.load(.acquire) or !rj.done.load(.acquire)) and clock.nowNs() < drain_deadline) clock.nap();
    try t.expect(wj.done.load(.acquire));
    try t.expect(rj.done.load(.acquire));
    const read_ok = rj.failure == null and rj.bundle != null and
        std.mem.eql(u8, rj.bundle.?.state.bytes[0..rj.bundle.?.state.len], &st_data) and
        rj.bundle.?.pages.len == 1 and
        std.mem.eql(u8, rj.bundle.?.pages[0].bytes[0..rj.bundle.?.pages[0].len], &blk_data);
    w.remove(rj);
    _ = w.reap();

    try t.expect(read_finished_during_write);
    try t.expect(write_still_blocked);
    try t.expect(read_ok);
    try t.expect(w.read_io_thread != 0 and w.read_io_thread != w.io_thread and w.read_io_thread != std.Thread.getCurrentId());
}

test "page disk: stale read miss does not erase a newer writer dependency record" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(root);
    const rz = try t.allocator.dupeSentinel(u8, root, 0);
    defer t.allocator.free(rz);
    const dir = try std.fmt.allocPrintSentinel(t.allocator, "{s}/0123456789abcdef", .{root}, 0);
    defer t.allocator.free(dir);
    try fs.mkdir(dir);
    const lim: fs.Limits = .{ .cap = 1 << 20, .daily = 1 << 20, .floor = 0, .staging = 1 << 20, .reads = 1 << 20 };

    const blk_name: chain.Name = @splat(0x31);
    const st_name: chain.Name = @splat(0x32);
    const blk_data: [16]u8 = @splat(0x6b);
    const st_data: [16]u8 = @splat(0x4d);
    var ref: Ref = .{ .name = blk_name, .bytes = blk_data.len };
    try fs.write(rz, dir, lim, st_name, .state, 4, 4, &st_data, std.mem.asBytes(&ref), 1);

    var gate: ReadGate = .{};
    const w = try Worker.open(root, dir, lim, 4, 16);
    defer w.close();
    w.forget_gate = &gate;
    defer gate.proceed.store(true, .release);

    const rj = try a.create(Job);
    rj.* = .{ .tag = .read, .name = @splat(0x33), .candidates = try a.dupe(Candidate, &.{.{ .name = st_name, .at = 4, .pages = 1 }}) };
    try t.expect(w.submit(rj));
    const gate_deadline = clock.nowNs() + 2 * std.time.ns_per_s;
    while (!gate.entered.load(.acquire) and clock.nowNs() < gate_deadline) clock.nap();
    try t.expect(gate.entered.load(.acquire));

    const wj = try a.create(Job);
    wj.* = .{ .tag = .write, .name = blk_name, .kind = .block, .payload = try a.dupe(u8, &blk_data) };
    try t.expect(w.submit(wj));
    const write_deadline = clock.nowNs() + 2 * std.time.ns_per_s;
    while (!wj.done.load(.acquire) and clock.nowNs() < write_deadline) clock.nap();
    try t.expect(wj.done.load(.acquire));
    try t.expectEqual(@as(?fs.Reason, null), wj.failure);
    _ = w.reap();

    gate.proceed.store(true, .release);
    const read_deadline = clock.nowNs() + 2 * std.time.ns_per_s;
    while (!rj.done.load(.acquire) and clock.nowNs() < read_deadline) clock.nap();
    try t.expect(rj.done.load(.acquire));
    try t.expectEqual(@as(?fs.Reason, .no_page), rj.failure);
    w.remove(rj);

    var next_cut: Job = .{ .tag = .write, .name = @splat(0x34), .kind = .state, .meta = std.mem.asBytes(&ref) };
    try t.expect(w.completeCut(&next_cut));
    var back = try fs.read(dir, blk_name, .block, 4, blk_data.len);
    defer back.deinit();
    try t.expectEqualSlices(u8, &blk_data, back.bytes[0..back.len]);

    // A non-stale miss after the last publication still forgets the entry.
    w.forgetAt(blk_name, w.epoch());
    try t.expect(!w.completeCut(&next_cut));
}
