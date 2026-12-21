//! Test fixtures for rows_compress_bounds_test.zig (noise generator, bounded allocator, counting I/O).
const std = @import("std");
const platform = @import("sys");
const pc = @import("prompt_cache.zig");
const rows = @import("rows_store.zig");
const image = rows.image;
const file = rows.file;
const t = std.testing;

pub const Rng = struct {
    state: u64,
    pub fn next(self: *Rng) u64 {
        var s = self.state;
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        self.state = s;
        return s;
    }
    pub fn gaussian(self: *Rng) f64 {
        var sum: f64 = 0;
        for (0..12) |_| sum += @as(f64, @floatFromInt(self.next() >> 11)) * (1.0 / 9007199254740992.0);
        return sum - 6.0;
    }
};

pub const NoiseFake = struct {
    pub const row_bytes: usize = 16;
    const Kept = struct { at: u32, img: []u8 };

    gpa: std.mem.Allocator,
    prompt: []const u32 = &.{},
    compressible: bool = false,
    with_header: bool = false,
    restored_ok: bool = true,

    const plain_img: rows.Image = .{ .parts = partsFn, .gather = gatherFn, .blank = blankFn, .scatter = scatterFn };
    const header_img: rows.Image = .{
        .parts = partsFn,
        .gather = gatherFn,
        .blank = blankFn,
        .scatter = scatterFn,
        .header = .{ .bytes = 16, .check = checkHeader },
    };
    const plain_vtable: pc.Snapshots.VTable = .{
        .bytes = bytesFn,
        .save = saveFn,
        .restore = restoreFn,
        .drop = dropFn,
        .rows = &plain_img,
    };
    const header_vtable: pc.Snapshots.VTable = .{
        .bytes = bytesFn,
        .save = saveFn,
        .restore = restoreFn,
        .drop = dropFn,
        .rows = &header_img,
    };

    pub fn snapshots(self: *NoiseFake) pc.Snapshots {
        return .{ .ptr = self, .vtable = if (self.with_header) &header_vtable else &plain_vtable };
    }

    fn of(ptr: *anyopaque) *NoiseFake {
        return @ptrCast(@alignCast(ptr));
    }

    fn checkHeader(bytes: []const u8) anyerror!void {
        if (bytes.len != 16 or std.mem.readInt(u64, bytes[0..8], .little) != 0x5446_4844_5231_0001) return error.DiskWords;
    }

    fn imgLen(at: u32) usize {
        return 16 + @as(usize, at) * row_bytes;
    }

    fn build(self: *const NoiseFake, at: u32, out: []u8) void {
        std.mem.writeInt(u64, out[0..8], 0x5446_4844_5231_0001, .little);
        std.mem.writeInt(u64, out[8..16], at, .little);
        var rng: Rng = .{ .state = @as(u64, 0xdead_beef_1234_5678) ^ @as(u64, at) };
        if (self.compressible) {
            var off: usize = 16;
            while (off + 2 <= out.len) : (off += 2) {
                const v: f32 = @floatCast(rng.gaussian() * 0.5);
                const w: u16 = @truncate(@as(u32, @bitCast(v)) >> 16);
                std.mem.writeInt(u16, out[off..][0..2], w, .little);
            }
        } else {
            for (out[16..]) |*b| b.* = @truncate(rng.next());
        }
    }

    fn bytesFn(_: *anyopaque, at: u32) u64 {
        return imgLen(at);
    }
    fn saveFn(ptr: *anyopaque, _: ?*anyopaque, at: u32) anyerror!pc.Saved {
        const self = of(ptr);
        const k = try self.gpa.create(Kept);
        errdefer self.gpa.destroy(k);
        k.* = .{ .at = at, .img = try self.gpa.alloc(u8, imgLen(at)) };
        self.build(at, k.img);
        return k;
    }
    fn restoreFn(ptr: *anyopaque, _: ?*anyopaque, saved: pc.Saved) anyerror!void {
        const self = of(ptr);
        const k: *const Kept = @ptrCast(@alignCast(saved));
        const want = try self.gpa.alloc(u8, imgLen(k.at));
        defer self.gpa.free(want);
        self.build(k.at, want);
        self.restored_ok = self.restored_ok and std.mem.eql(u8, want, k.img);
    }
    fn dropFn(ptr: *anyopaque, saved: pc.Saved) void {
        const self = of(ptr);
        const k: *Kept = @ptrCast(@alignCast(saved));
        self.gpa.free(k.img);
        self.gpa.destroy(k);
    }
    fn partsFn(_: *anyopaque, at: u32, out: *std.ArrayList(image.Part), a: std.mem.Allocator) anyerror!void {
        try out.append(a, .{ .bytes = 16 });
        try out.append(a, .{ .bytes = @as(u64, at) * row_bytes, .row = row_bytes });
    }
    fn gatherFn(_: *anyopaque, saved: pc.Saved, ranges: []const image.Range, out: []u8) anyerror!void {
        const k: *const Kept = @ptrCast(@alignCast(saved));
        var pos: usize = 0;
        for (ranges) |r| {
            @memcpy(out[pos..][0..@intCast(r.len)], k.img[@intCast(r.off)..][0..@intCast(r.len)]);
            pos += @intCast(r.len);
        }
    }
    fn blankFn(ptr: *anyopaque, at: u32) anyerror!pc.Saved {
        const self = of(ptr);
        const k = try self.gpa.create(Kept);
        errdefer self.gpa.destroy(k);
        k.* = .{ .at = at, .img = try self.gpa.alloc(u8, imgLen(at)) };
        @memset(k.img, 0);
        return k;
    }
    fn scatterFn(_: *anyopaque, saved: pc.Saved, ranges: []const image.Range, in: []const u8) anyerror!void {
        const k: *Kept = @ptrCast(@alignCast(saved));
        var pos: usize = 0;
        for (ranges) |r| {
            @memcpy(k.img[@intCast(r.off)..][0..@intCast(r.len)], in[pos..][0..@intCast(r.len)]);
            pos += @intCast(r.len);
        }
    }
};

pub const CappedAllocator = struct {
    child: std.mem.Allocator,
    limit: usize,
    mutex: std.atomic.Mutex = .unlocked,
    live: usize = 0,
    peak: usize = 0,

    pub fn allocator(self: *CappedAllocator) std.mem.Allocator {
        return .{ .ptr = self, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }
    fn of(ctx: *anyopaque) *CappedAllocator {
        return @ptrCast(@alignCast(ctx));
    }
    fn lock(self: *CappedAllocator) void {
        while (!self.mutex.tryLock()) std.Thread.yield() catch {};
    }
    fn alloc(ctx: *anyopaque, n: usize, alignment: std.mem.Alignment, ra: usize) ?[*]u8 {
        const self = of(ctx);
        self.lock();
        if (self.live + n > self.limit) {
            self.mutex.unlock();
            return null;
        }
        self.live += n;
        self.peak = @max(self.peak, self.live);
        self.mutex.unlock();
        const out = self.child.rawAlloc(n, alignment, ra) orelse {
            self.lock();
            self.live -= n;
            self.mutex.unlock();
            return null;
        };
        return out;
    }
    fn resize(ctx: *anyopaque, old: []u8, alignment: std.mem.Alignment, n: usize, ra: usize) bool {
        const self = of(ctx);
        self.lock();
        defer self.mutex.unlock();
        if (n > old.len and self.live - old.len + n > self.limit) return false;
        const ok = self.child.rawResize(old, alignment, n, ra);
        if (ok) {
            self.live = self.live - old.len + n;
            self.peak = @max(self.peak, self.live);
        }
        return ok;
    }
    fn remap(ctx: *anyopaque, old: []u8, alignment: std.mem.Alignment, n: usize, ra: usize) ?[*]u8 {
        const self = of(ctx);
        self.lock();
        if (n > old.len and self.live - old.len + n > self.limit) {
            self.mutex.unlock();
            return null;
        }
        self.mutex.unlock();
        const out = self.child.rawRemap(old, alignment, n, ra) orelse return null;
        self.lock();
        self.live = self.live - old.len + n;
        self.peak = @max(self.peak, self.live);
        self.mutex.unlock();
        return out;
    }
    fn free(ctx: *anyopaque, old: []u8, alignment: std.mem.Alignment, ra: usize) void {
        const self = of(ctx);
        self.child.rawFree(old, alignment, ra);
        self.lock();
        self.live -= old.len;
        self.mutex.unlock();
    }
};

pub const CountingIO = struct {
    written: std.atomic.Value(u64) = .init(0),
    pub fn io(self: *CountingIO) file.IO {
        return .{ .ctx = self, .write = writeFn, .sync = syncFn };
    }
    fn writeFn(ctx: ?*anyopaque, fd: c_int, bytes: []const u8) !usize {
        const self: *CountingIO = @ptrCast(@alignCast(ctx.?));
        const n = platform.c.write(fd, bytes.ptr, bytes.len);
        if (n < 0) return error.RowsWrite;
        const got: usize = @intCast(n);
        _ = self.written.fetchAdd(got, .acq_rel);
        return got;
    }
    fn syncFn(_: ?*anyopaque, fd: c_int) !void {
        if (platform.c.fsync(fd) != 0) return error.RowsWrite;
    }
    pub fn total(self: *const CountingIO) u64 {
        return self.written.load(.acquire);
    }
};

pub const FailFirstCountingIO = struct {
    entered: std.atomic.Value(bool) = .init(false),
    release: std.atomic.Value(bool) = .init(false),
    calls: std.atomic.Value(usize) = .init(0),
    written: std.atomic.Value(u64) = .init(0),

    pub fn io(self: *FailFirstCountingIO) file.IO {
        return .{ .ctx = self, .write = writeFn, .sync = syncFn };
    }
    fn writeFn(ctx: ?*anyopaque, fd: c_int, bytes: []const u8) !usize {
        const self: *FailFirstCountingIO = @ptrCast(@alignCast(ctx.?));
        self.entered.store(true, .release);
        const end = @import("rows_test_wait.zig").deadline();
        while (!self.release.load(.acquire)) {
            if (rows.write.nowNs() >= end) return error.GateTimedOut;
            rows.write.io.nap();
        }
        if (self.calls.fetchAdd(1, .acq_rel) == 0) return error.NoSpaceLeft;
        const n = platform.c.write(fd, bytes.ptr, bytes.len);
        if (n < 0) return error.RowsWrite;
        const got: usize = @intCast(n);
        _ = self.written.fetchAdd(got, .acq_rel);
        return got;
    }
    fn syncFn(_: ?*anyopaque, fd: c_int) !void {
        if (platform.c.fsync(fd) != 0) return error.RowsWrite;
    }
    pub fn total(self: *const FailFirstCountingIO) u64 {
        return self.written.load(.acquire);
    }
};

pub fn openCounting(a: std.mem.Allocator, f: *NoiseFake, root: []const u8, id: u64, cap: u64, daily: u64, c: *CountingIO) !*rows.Rows {
    const r = try rows.Rows.open(a, f.snapshots(), .{
        .root = root,
        .identity = id,
        .cap = cap,
        .floor = 0,
        .daily = daily,
        .sync_writes = false,
        .compress = true,
    });
    r.file_io = c.io();
    return r;
}

pub fn drainAsync(r: *rows.Rows) !void {
    const deadline = @import("rows_test_wait.zig").deadline();
    while (rows.write.pending(r)) {
        if (rows.write.nowNs() >= deadline) return error.WriterTimedOut;
        _ = rows.write.step(r);
        try t.expect(r.held() <= r.cap);
        if (!rows.write.ready(r)) rows.write.io.nap();
    }
}
