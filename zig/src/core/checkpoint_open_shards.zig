//! Bounded-worker parallel safetensors shard opener with deterministic order and error precedence.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const st = @import("safetensors.zig");

pub const Mode = enum { mapped, lazy };

/// Upper bound on concurrent shard-open workers so startup I/O scales without FD/RSS spikes.
pub const max_workers: usize = 8;

/// Bounded worker count for opening `shards` files on `cpus` logical cores.
pub fn workerCount(cpus: usize, shards: usize) usize {
    if (shards <= 1) return 1;
    return @min(shards, max_workers, @max(@as(usize, 1), cpus));
}

/// Opens `paths` in exact byte order into `out` with bounded workers, matching serial results and error precedence.
pub fn openAll(
    gpa: Allocator,
    io: Io,
    paths: []const [:0]const u8,
    prefixes: []const []const u8,
    mode: Mode,
    out: *std.ArrayList(st.File),
) !void {
    const cpus = std.Thread.getCpuCount() catch 1;
    return openAllWithWorkers(gpa, io, paths, prefixes, mode, out, workerCount(cpus, paths.len));
}

/// Same as `openAll`, with an explicit worker ceiling (1 runs purely serially with zero thread spawns).
pub fn openAllWithWorkers(
    gpa: Allocator,
    io: Io,
    paths: []const [:0]const u8,
    prefixes: []const []const u8,
    mode: Mode,
    out: *std.ArrayList(st.File),
    max_threads: usize,
) !void {
    if (mode == .lazy and comptime !st.File.Lazy.supported) return error.LazyMapsUnsupported;
    if (paths.len == 0) return;
    try out.ensureUnusedCapacity(gpa, paths.len);

    const workers = @min(paths.len, max_workers, @max(@as(usize, 1), max_threads));
    if (workers <= 1) {
        try openSerial(gpa, io, paths, prefixes, mode, out);
        return;
    }

    // Fall back gracefully to serial if the small slot table itself cannot be allocated.
    const slots = gpa.alloc(Slot, paths.len) catch {
        try openSerial(gpa, io, paths, prefixes, mode, out);
        return;
    };
    defer gpa.free(slots);
    @memset(slots, .{});

    var state: State = .{
        .locked = .{ .inner = gpa },
        .io = io,
        .paths = paths,
        .prefixes = prefixes,
        .mode = mode,
        .slots = slots,
        .first_err_idx = .init(paths.len),
    };

    var threads: [max_workers - 1]?std.Thread = @splat(null);
    for (threads[0 .. workers - 1]) |*th| {
        th.* = std.Thread.spawn(.{}, State.run, .{&state}) catch null;
    }
    state.run();
    for (threads[0 .. workers - 1]) |th| if (th) |t| t.join();

    // All workers have joined; rebind every opened arena directly to the caller allocator.
    for (slots) |*slot| {
        if (slot.file) |*f| f.arena.child_allocator = gpa;
    }

    const fail_at = state.first_err_idx.load(.acquire);
    if (fail_at < paths.len) {
        for (slots) |*slot| {
            if (slot.file) |*f| f.close(io);
        }
        return slots[fail_at].err.?;
    }

    for (slots) |slot| out.appendAssumeCapacity(slot.file.?);
}

fn openSerial(
    gpa: Allocator,
    io: Io,
    paths: []const [:0]const u8,
    prefixes: []const []const u8,
    mode: Mode,
    out: *std.ArrayList(st.File),
) !void {
    const start = out.items.len;
    errdefer {
        for (out.items[start..]) |*f| f.close(io);
        out.items.len = start;
    }
    for (paths) |p| out.appendAssumeCapacity(try openOne(gpa, io, p, prefixes, mode));
}

fn openOne(gpa: Allocator, io: Io, path: [:0]const u8, prefixes: []const []const u8, mode: Mode) !st.File {
    return switch (mode) {
        .mapped => st.File.openPrefixes(gpa, io, path, prefixes),
        .lazy => st.File.openLazyPrefixes(gpa, io, path, prefixes),
    };
}

const Slot = struct {
    file: ?st.File = null,
    err: ?anyerror = null,
};

const State = struct {
    locked: LockedAllocator,
    io: Io,
    paths: []const [:0]const u8,
    prefixes: []const []const u8,
    mode: Mode,
    slots: []Slot,
    next: std.atomic.Value(usize) = .init(0),
    first_err_idx: std.atomic.Value(usize),

    fn run(self: *State) void {
        const worker_gpa = self.locked.allocator();
        while (true) {
            const i = self.next.fetchAdd(1, .monotonic);
            if (i >= self.paths.len) return;
            // Shards above an already-failed lower index cannot change the returned error.
            if (i >= self.first_err_idx.load(.acquire)) return;
            if (openOne(worker_gpa, self.io, self.paths[i], self.prefixes, self.mode)) |file| {
                self.slots[i].file = file;
            } else |err| {
                self.slots[i].err = err;
                _ = self.first_err_idx.fetchMin(i, .acq_rel);
            }
        }
    }
};

/// Serializes raw allocator calls while workers run so non-thread-safe allocators stay safe.
const LockedAllocator = struct {
    locked: std.atomic.Value(bool) = .init(false),
    inner: Allocator,

    fn allocator(self: *LockedAllocator) Allocator {
        return .{
            .ptr = self,
            .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free },
        };
    }

    fn lock(self: *LockedAllocator) void {
        while (self.locked.swap(true, .acquire)) std.atomic.spinLoopHint();
    }

    fn unlock(self: *LockedAllocator) void {
        self.locked.store(false, .release);
    }

    fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const self: *LockedAllocator = @ptrCast(@alignCast(ctx));
        self.lock();
        defer self.unlock();
        return self.inner.rawAlloc(len, alignment, ret_addr);
    }

    fn resize(ctx: *anyopaque, buf: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *LockedAllocator = @ptrCast(@alignCast(ctx));
        self.lock();
        defer self.unlock();
        return self.inner.rawResize(buf, alignment, new_len, ret_addr);
    }

    fn remap(ctx: *anyopaque, buf: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *LockedAllocator = @ptrCast(@alignCast(ctx));
        self.lock();
        defer self.unlock();
        return self.inner.rawRemap(buf, alignment, new_len, ret_addr);
    }

    fn free(ctx: *anyopaque, buf: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        const self: *LockedAllocator = @ptrCast(@alignCast(ctx));
        self.lock();
        defer self.unlock();
        self.inner.rawFree(buf, alignment, ret_addr);
    }
};
