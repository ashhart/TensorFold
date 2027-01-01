//! Borrowed views into mapped files read again past the page cache, by threads, and pointed at the copies.

const std = @import("std");
const direct_io = @import("direct_io.zig");

/// The bytes of one reader's read: direct_io's staging chunk.
pub const chunk = direct_io.chunk;
pub const max_readers = 16;
/// Files one read may draw on (a loader's held shards).
pub const max_sources = 64;
/// Ranges closer than this in one file are read as one: the gap costs less than another request.
pub const join_gap = 1 << 20;

/// One mapped file: its path and the mapping its views point into.
pub const Source = struct { path: [:0]const u8, memory: []const u8 };

/// A piece: `len` bytes at file offset `lo` (4 KiB-aligned) of `file`, read to `dst` within the arena.
const Piece = struct { file: usize, lo: u64, len: usize, dst: usize };
const Range = struct { file: usize, lo: u64, hi: u64 };
const ViewLoc = struct { file: usize, lo: u64 };

fn StackList(comptime T: type, comptime N: usize) type {
    return struct {
        const Self = @This();
        stack: [N]T = undefined,
        stack_len: usize = 0,
        heap: std.ArrayList(T) = .empty,

        fn deinit(s: *Self, gpa: std.mem.Allocator) void {
            s.heap.deinit(gpa);
        }

        fn items(s: *Self) []T {
            return if (s.heap.items.len != 0) s.heap.items else s.stack[0..s.stack_len];
        }

        fn append(s: *Self, gpa: std.mem.Allocator, val: T) !void {
            if (s.heap.items.len == 0 and s.stack_len < N) {
                s.stack[s.stack_len] = val;
                s.stack_len += 1;
                return;
            }
            if (s.heap.items.len == 0) {
                try s.heap.ensureTotalCapacity(gpa, N * 2);
                s.heap.appendSliceAssumeCapacity(s.stack[0..s.stack_len]);
            }
            try s.heap.append(gpa, val);
        }
    };
}

/// TF_LOAD_DIRECT=0 leaves loaders on their mappings; direct_io owns the switch.
pub const enabled = direct_io.enabled;

pub const Gather = struct {
    gpa: std.mem.Allocator,
    readers: usize,
    arena: []align(direct_io.alignment) u8 = &.{},

    pub fn init(gpa: std.mem.Allocator, readers: usize) Gather {
        return .{ .gpa = gpa, .readers = @max(1, @min(readers, max_readers)) };
    }

    pub fn deinit(g: *Gather) void {
        if (g.arena.len != 0) g.gpa.free(g.arena);
        g.arena = &.{};
    }

    /// Each non-empty view re-read from its source's file into the arena and pointed there, until the next read.
    pub fn read(g: *Gather, sources: []const Source, views: []const *[]const u8) !void {
        if (sources.len > max_sources) return error.TooManySources;
        var ranges: StackList(Range, 64) = .{};
        defer ranges.deinit(g.gpa);
        var locs: StackList(ViewLoc, 64) = .{};
        defer locs.deinit(g.gpa);
        for (views) |v| {
            if (v.len == 0) continue;
            const file = locate(sources, v.*) orelse return error.UnmappedView;
            const lo: u64 = @intFromPtr(v.ptr) - @intFromPtr(sources[file].memory.ptr);
            try ranges.append(g.gpa, .{ .file = file, .lo = lo, .hi = lo + v.len });
            try locs.append(g.gpa, .{ .file = file, .lo = lo });
        }
        const range_items = ranges.items();
        if (range_items.len == 0) return;
        std.mem.sort(Range, range_items, {}, lower);
        // joined ranges, each laid out in the arena from its 4 KiB-aligned start so a view keeps its offset in it
        var joined: StackList(Range, 32) = .{};
        defer joined.deinit(g.gpa);
        for (range_items) |r| {
            const j_items = joined.items();
            if (j_items.len > 0) {
                const last = &j_items[j_items.len - 1];
                if (last.file == r.file and r.lo <= last.hi + join_gap) {
                    last.hi = @max(last.hi, r.hi);
                    continue;
                }
            }
            try joined.append(g.gpa, .{ .file = r.file, .lo = std.mem.alignBackward(u64, r.lo, direct_io.alignment), .hi = r.hi });
        }
        const joined_items = joined.items();
        var pieces: StackList(Piece, 64) = .{};
        defer pieces.deinit(g.gpa);
        var bases_stack: [32]usize = undefined;
        const bases_heap: ?[]usize = if (joined_items.len <= bases_stack.len) null else try g.gpa.alloc(usize, joined_items.len);
        defer if (bases_heap) |h| g.gpa.free(h);
        const bases = if (bases_heap) |h| h else bases_stack[0..joined_items.len];
        var at: usize = 0;
        for (joined_items, 0..) |j, k| {
            bases[k] = at;
            var lo = j.lo;
            while (lo < j.hi) : (lo = @min(lo + chunk, j.hi)) {
                const len: usize = @intCast(@min(lo + chunk, j.hi) - lo);
                try pieces.append(g.gpa, .{ .file = j.file, .lo = lo, .len = len, .dst = at + @as(usize, @intCast(lo - j.lo)) });
            }
            at += direct_io.span(j.lo, @intCast(j.hi - j.lo));
        }
        if (g.arena.len < at) {
            if (g.arena.len != 0) g.gpa.free(g.arena);
            g.arena = &.{};
            g.arena = try g.gpa.alignedAlloc(u8, .fromByteUnits(direct_io.alignment), at);
        }
        try readAll(g, sources, pieces.items());
        // every view into its joined range's copy: joined ranges are sorted like the views' ranges
        const loc_items = locs.items();
        var loc_i: usize = 0;
        for (views) |v| {
            if (v.len == 0) continue;
            const loc = loc_items[loc_i];
            loc_i += 1;
            const k = find(joined_items, loc.file, loc.lo);
            const off = bases[k] + @as(usize, @intCast(loc.lo - joined_items[k].lo));
            v.* = g.arena[off..][0..v.len];
        }
    }
};

pub const Error = @typeInfo(@typeInfo(@TypeOf(Gather.read)).@"fn".return_type.?).error_union.error_set;

/// A loader's hook, run on the reading thread just before a read `Pair.start` began.
pub const Hook = struct { ctx: *anyopaque, run: *const fn (*anyopaque) void };

/// Two arenas: the views one read pointed at stay valid while the next read fills the other, on its own thread.
pub const Pair = struct {
    gathers: [2]Gather,
    at: usize = 0, // the arena the next read fills
    thread: ?std.Thread = null,
    sources: []const Source = &.{},
    views: []const *[]const u8 = &.{},
    hook: ?Hook = null,
    failed: ?Error = null,

    pub fn init(gpa: std.mem.Allocator, readers: usize) Pair {
        return .{ .gathers = .{ .init(gpa, readers), .init(gpa, readers) } };
    }

    pub fn deinit(p: *Pair) void {
        p.wait() catch {};
        for (&p.gathers) |*g| g.deinit();
    }

    /// `views` read now (after any read in flight), into the arena the read before last used.
    pub fn read(p: *Pair, sources: []const Source, views: []const *[]const u8) Error!void {
        try p.wait();
        const g = &p.gathers[p.at];
        p.at = 1 - p.at;
        try g.read(sources, views);
    }

    /// `views` read on a thread of its own (inline if none starts) until `wait`; they must stay put until then.
    pub fn start(p: *Pair, sources: []const Source, views: []const *[]const u8, hook: ?Hook) Error!void {
        try p.wait();
        p.sources = sources;
        p.views = views;
        p.hook = hook;
        p.thread = std.Thread.spawn(.{}, readAhead, .{p}) catch blk: {
            readAhead(p);
            break :blk null;
        };
    }

    /// The read `start` began joined (idempotent), then its error if it failed.
    pub fn wait(p: *Pair) Error!void {
        if (p.thread) |t| t.join();
        p.thread = null;
        const failed = p.failed;
        p.failed = null;
        if (failed) |err| return err;
    }

    fn readAhead(p: *Pair) void {
        if (p.hook) |h| h.run(h.ctx);
        const g = &p.gathers[p.at];
        p.at = 1 - p.at;
        g.read(p.sources, p.views) catch |err| {
            p.failed = err;
        };
    }
};

fn lower(_: void, x: Range, y: Range) bool {
    return if (x.file != y.file) x.file < y.file else x.lo < y.lo;
}

fn locate(sources: []const Source, v: []const u8) ?usize {
    const p = @intFromPtr(v.ptr);
    for (sources, 0..) |s, i| {
        const b = @intFromPtr(s.memory.ptr);
        if (p >= b and p + v.len <= b + s.memory.len) return i;
    }
    return null;
}

/// The joined range of `file` that holds offset `lo` (one exists: every view's range was joined into one).
fn find(joined: []const Range, file: usize, lo: u64) usize {
    var a: usize = 0;
    var b: usize = joined.len;
    while (b - a > 1) {
        const m = (a + b) / 2;
        const j = joined[m];
        if (j.file < file or (j.file == file and j.lo <= lo)) a = m else b = m;
    }
    return a;
}

fn ErrorOf(comptime f: anytype) type {
    return @typeInfo(@typeInfo(@TypeOf(f)).@"fn".return_type.?).error_union.error_set;
}

/// What a reader's open or read of a piece fails with.
const Failure = ErrorOf(direct_io.File.open) || ErrorOf(direct_io.File.read);

const Work = struct {
    sources: []const Source,
    pieces: []const Piece,
    arena: []align(direct_io.alignment) u8,
    next: std.atomic.Value(usize) = .init(0),
    failed: std.atomic.Value(bool) = .init(false),
    first: Failure = error.ReadFailed, // written once, by the reader that set `failed`

    fn fail(w: *Work, err: Failure) void {
        if (w.failed.cmpxchgStrong(false, true, .monotonic, .monotonic) == null) w.first = err;
    }
};

fn readAll(g: *Gather, sources: []const Source, pieces: []const Piece) !void {
    var w: Work = .{ .sources = sources, .pieces = pieces, .arena = g.arena };
    var threads: [max_readers]?std.Thread = @splat(null);
    const n = @min(g.readers, pieces.len);
    for (threads[1..n]) |*t| t.* = std.Thread.spawn(.{}, run, .{&w}) catch null;
    run(&w);
    for (threads[1..n]) |t| if (t) |th| th.join();
    // the joins order every reader's writes before this read
    if (w.failed.load(.monotonic)) return w.first;
}

/// One reader: pieces off the shared cursor, each file opened once by this reader (direct where it is allowed).
fn run(w: *Work) void {
    var files: [max_sources]?direct_io.File = @splat(null);
    defer for (&files) |*f| if (f.*) |*file| file.close();
    while (!w.failed.load(.monotonic)) {
        const i = w.next.fetchAdd(1, .monotonic);
        if (i >= w.pieces.len) return;
        const p = w.pieces[i];
        if (files[p.file] == null) files[p.file] = direct_io.File.open(w.sources[p.file].path) catch |err| return w.fail(err);
        const dst: direct_io.Buffer = @alignCast(w.arena[p.dst..][0..direct_io.span(p.lo, p.len)]);
        _ = files[p.file].?.read(dst, p.lo, p.len) catch |err| return w.fail(err);
    }
}

test "views read past the page cache hold their mapped bytes, joined, cut and in any order" {
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    const n = 3 * chunk + 12345;
    const bytes = try gpa.alloc(u8, n);
    defer gpa.free(bytes);
    var prng = std.Random.DefaultPrng.init(7);
    prng.random().bytes(bytes);
    try tmp.dir.writeFile(io, .{ .sub_path = "a.bin", .data = bytes });
    const real = try tmp.dir.realPathFileAlloc(io, "a.bin", gpa);
    defer gpa.free(real);
    const path = try gpa.dupeSentinel(u8, real, 0);
    defer gpa.free(path);
    const sources = [_]Source{.{ .path = path, .memory = bytes }};
    // spans across pieces, a 1-byte view, an unaligned tail, two views far apart, and an empty one
    var views = [_][]const u8{ bytes[5 .. 2 * chunk + 9], bytes[n - 1 ..], bytes[chunk + 3 ..][0..1], bytes[3 * chunk ..][0..77], &.{} };
    var ptrs: [views.len]*[]const u8 = undefined;
    for (&views, 0..) |*v, i| ptrs[i] = v;
    var g = Gather.init(gpa, 4);
    defer g.deinit();
    try g.read(&sources, &ptrs);
    try std.testing.expectEqualSlices(u8, bytes[5 .. 2 * chunk + 9], views[0]);
    try std.testing.expectEqualSlices(u8, bytes[n - 1 ..], views[1]);
    try std.testing.expectEqualSlices(u8, bytes[chunk + 3 ..][0..1], views[2]);
    try std.testing.expectEqualSlices(u8, bytes[3 * chunk ..][0..77], views[3]);
    try std.testing.expectEqual(@as(usize, 0), views[4].len);
    for (views[0..4]) |v| {
        const p = @intFromPtr(v.ptr);
        try std.testing.expect(p >= @intFromPtr(g.arena.ptr) and p + v.len <= @intFromPtr(g.arena.ptr) + g.arena.len);
    }
}

test "a pair reads ahead into one arena while the other's views stay readable" {
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    const bytes = try gpa.alloc(u8, 2 * chunk + 4096);
    defer gpa.free(bytes);
    var prng = std.Random.DefaultPrng.init(11);
    prng.random().bytes(bytes);
    try tmp.dir.writeFile(io, .{ .sub_path = "p.bin", .data = bytes });
    const real = try tmp.dir.realPathFileAlloc(io, "p.bin", gpa);
    defer gpa.free(real);
    const path = try gpa.dupeSentinel(u8, real, 0);
    defer gpa.free(path);
    const sources = [_]Source{.{ .path = path, .memory = bytes }};
    var p = Pair.init(gpa, 2);
    defer p.deinit();
    var a: []const u8 = bytes[3..][0..chunk];
    var b: []const u8 = bytes[chunk + 5 ..][0..chunk];
    var c: []const u8 = bytes[7..][0..100];
    try p.read(&sources, &.{&a});
    const Count = struct {
        n: usize = 0,
        fn bump(ctx: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.n += 1;
        }
    };
    var count: Count = .{};
    try p.start(&sources, &.{&b}, .{ .ctx = &count, .run = Count.bump });
    try std.testing.expectEqualSlices(u8, bytes[3..][0..chunk], a); // a's arena is not the one being filled
    try p.wait();
    try std.testing.expectEqualSlices(u8, bytes[chunk + 5 ..][0..chunk], b);
    try std.testing.expectEqual(@as(usize, 1), count.n);
    // the third read takes a's arena again: b's views stay where they were
    try p.read(&sources, &.{&c});
    try std.testing.expectEqualSlices(u8, bytes[7..][0..100], c);
    try std.testing.expectEqualSlices(u8, bytes[chunk + 5 ..][0..chunk], b);
    try std.testing.expect(@intFromPtr(c.ptr) >= @intFromPtr(p.gathers[0].arena.ptr));
    try std.testing.expect(@intFromPtr(c.ptr) < @intFromPtr(p.gathers[0].arena.ptr) + p.gathers[0].arena.len);
}

test "a reader's error reaches the caller by name: a file shortened after it was mapped, or gone" {
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    const n = 3 * chunk + 12345;
    const bytes = try gpa.alloc(u8, n);
    defer gpa.free(bytes);
    var prng = std.Random.DefaultPrng.init(13);
    prng.random().bytes(bytes);
    try tmp.dir.writeFile(io, .{ .sub_path = "s.bin", .data = bytes });
    const real = try tmp.dir.realPathFileAlloc(io, "s.bin", gpa);
    defer gpa.free(real);
    const path = try gpa.dupeSentinel(u8, real, 0);
    defer gpa.free(path);
    const sources = [_]Source{.{ .path = path, .memory = bytes }};
    const buf = try gpa.alignedAlloc(u8, .fromByteUnits(direct_io.alignment), direct_io.span(3 * chunk, n - 3 * chunk));
    defer gpa.free(buf);
    var g = Gather.init(gpa, 4);
    defer g.deinit();
    var p = Pair.init(gpa, 4);
    defer p.deinit();
    // one view, four pieces on four readers; the file ends inside the last piece, on and off a 4 KiB boundary
    for ([_]u64{ 3 * chunk + 4096, 3 * chunk + 4096 + 77 }) |cut| {
        try tmp.dir.writeFile(io, .{ .sub_path = "s.bin", .data = bytes });
        {
            const file = try tmp.dir.openFile(io, "s.bin", .{ .mode = .read_write });
            defer file.close(io);
            try file.setLength(io, cut);
        }
        // direct_io's own answer for the last piece: EndOfFile, but O_DIRECT off a boundary follows direct_io's rule
        var f = try direct_io.File.open(path);
        defer f.close();
        const want: anyerror = if (f.read(buf, 3 * chunk, n - 3 * chunk)) |_| return error.TestUnexpectedResult else |err| err;
        if (cut % direct_io.alignment == 0 or !f.direct) try std.testing.expectEqual(error.EndOfFile, want);
        var view: []const u8 = bytes[5..];
        try std.testing.expectError(want, g.read(&sources, &.{&view}));
        try std.testing.expectEqual(bytes[5..].ptr, view.ptr); // not pointed at a partial copy
        try p.start(&sources, &.{&view}, null);
        try std.testing.expectError(want, p.wait());
    }
    try tmp.dir.deleteFile(io, "s.bin");
    var gone: []const u8 = bytes[5..][0..10];
    try std.testing.expectError(error.FileNotFound, g.read(&sources, &.{&gone}));
    try std.testing.expectEqual(bytes[5..].ptr, gone.ptr);
}

test "a view outside every mapping is refused" {
    const gpa = std.testing.allocator;
    const a: [16]u8 = @splat(1);
    const b: [16]u8 = @splat(2);
    const sources = [_]Source{.{ .path = "/nonexistent", .memory = &a }};
    var v: []const u8 = b[0..4];
    var g = Gather.init(gpa, 2);
    defer g.deinit();
    try std.testing.expectError(error.UnmappedView, g.read(&sources, &.{&v}));
}

test "steady-state Gather.read allocates zero temporary buffers and >64 views spill cleanly" {
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    const n = 256 * 1024;
    const bytes = try gpa.alloc(u8, n);
    defer gpa.free(bytes);
    for (bytes, 0..) |*b, i| b.* = @truncate(i * 31 + 7);
    try tmp.dir.writeFile(io, .{ .sub_path = "many.bin", .data = bytes });
    const real = try tmp.dir.realPathFileAlloc(io, "many.bin", gpa);
    defer gpa.free(real);
    const path = try gpa.dupeSentinel(u8, real, 0);
    defer gpa.free(path);
    const sources = [_]Source{.{ .path = path, .memory = bytes }};

    // Steady-state small gather uses zero heap allocations once arena is warm.
    var g = Gather.init(gpa, 2);
    defer g.deinit();
    var v0: []const u8 = bytes[13..1024];
    try g.read(&sources, &.{&v0});
    try std.testing.expectEqualSlices(u8, bytes[13..1024], v0);
    {
        var zero = std.testing.FailingAllocator.init(gpa, .{ .fail_index = 0 });
        g.gpa = zero.allocator();
        defer g.gpa = gpa;
        var v1: []const u8 = bytes[100..900];
        try g.read(&sources, &.{&v1});
        try std.testing.expectEqual(@as(usize, 0), zero.alloc_index);
        try std.testing.expectEqualSlices(u8, bytes[100..900], v1);
    }

    // >64 views spill StackList(Range/ViewLoc, 64) to heap cleanly.
    var views: [70][]const u8 = undefined;
    var ptrs: [70]*[]const u8 = undefined;
    for (&views, &ptrs, 0..) |*vw, *pt, i| {
        const rev = 69 - i;
        vw.* = bytes[rev * 2048 + 3 ..][0..512];
        pt.* = vw;
    }
    try g.read(&sources, &ptrs);
    for (views, 0..) |vw, i| {
        const rev = 69 - i;
        try std.testing.expectEqualSlices(u8, bytes[rev * 2048 + 3 ..][0..512], vw);
    }
}
