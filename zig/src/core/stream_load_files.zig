//! stream_load over shard files: each chunk read past the page cache (direct_io) into its unit's buffer.
const std = @import("std");
const direct_io = @import("direct_io.zig");
const stream_load = @import("stream_load/root.zig");

comptime {
    if (stream_load.alignment != direct_io.alignment) @compileError("stream_load plans reads direct_io cannot take");
}

/// A plan's files by index, each opened once: the readers share it, since a positional read moves no offset.
pub const Files = struct {
    gpa: std.mem.Allocator,
    files: []direct_io.File,
    live_direct: []std.atomic.Value(bool),

    pub fn open(gpa: std.mem.Allocator, paths: []const [:0]const u8) !Files {
        return openMode(gpa, paths, true);
    }

    /// Plain page-cache open for every shard: automatic fallback when direct I/O is disabled or unsupported.
    pub fn openBuffered(gpa: std.mem.Allocator, paths: []const [:0]const u8) !Files {
        return openMode(gpa, paths, false);
    }

    fn openMode(gpa: std.mem.Allocator, paths: []const [:0]const u8, try_direct: bool) !Files {
        const files = try gpa.alloc(direct_io.File, paths.len);
        errdefer gpa.free(files);
        const live_direct = try gpa.alloc(std.atomic.Value(bool), paths.len);
        errdefer gpa.free(live_direct);
        var opened: usize = 0;
        errdefer for (files[0..opened]) |*f| f.close();
        for (files, live_direct, paths) |*f, *d, path| {
            f.* = if (try_direct) try direct_io.File.open(path) else try direct_io.File.openBuffered(path);
            d.* = .init(f.direct);
            opened += 1;
        }
        return .{ .gpa = gpa, .files = files, .live_direct = live_direct };
    }

    /// Shards currently reading with O_DIRECT or F_NOCACHE (drops automatically after an EINVAL fallback).
    pub fn directCount(f: *const Files) usize {
        var n: usize = 0;
        for (f.files, f.live_direct) |file, *live| {
            if (live.load(.acquire) or file.nocache) n += 1;
        }
        return n;
    }

    /// Only after the load that reads through `source` has returned.
    pub fn close(f: *Files) void {
        for (f.files) |*file| file.close();
        f.gpa.free(f.files);
        f.gpa.free(f.live_direct);
        f.* = undefined;
    }

    pub fn source(f: *Files) stream_load.Source {
        return .{ .ptr = f, .read = read };
    }

    fn read(ptr: *anyopaque, chunk: stream_load.Chunk, dst: stream_load.Buffer) anyerror!void {
        const f: *Files = @ptrCast(@alignCast(ptr));
        var file = f.files[chunk.file];
        file.direct = f.live_direct[chunk.file].load(.acquire);
        var fell_back = false;
        _ = try file.readChecked(dst, chunk.offset, chunk.len, &fell_back);
        if (fell_back) f.live_direct[chunk.file].store(false, .release);
    }
};

const t = std.testing;
const block = stream_load.alignment;

/// Two shard files on disk, a unit reading from both, and a buffer a unit that is its weights' last home.
const Fixture = struct {
    tmp: std.testing.TmpDir,
    data: [2][]u8,
    paths: [2][:0]u8,
    plan: stream_load.Plan,
    homes: [2]stream_load.Buffer,

    const names = [_][]const u8{ "a.bin", "b.bin" };
    const extents = [_]stream_load.Extent{
        .{ .unit = 0, .file = 0, .offset = 5, .len = 3 * block + 1 },
        .{ .unit = 0, .file = 1, .offset = 4 * block + 9, .len = 2 * block },
        .{ .unit = 1, .file = 1, .offset = 11, .len = 100 },
        .{ .unit = 1, .file = 0, .offset = 6 * block - 3, .len = 20 }, // the file's last bytes, off a block's end
    };

    fn init() !Fixture {
        var f: Fixture = undefined;
        f.tmp = t.tmpDir(.{});
        var prng = std.Random.DefaultPrng.init(9);
        for (&f.data, &f.paths, names) |*data, *path, name| {
            data.* = try t.allocator.alloc(u8, 6 * block + 17);
            prng.random().bytes(data.*);
            try f.tmp.dir.writeFile(t.io, .{ .sub_path = name, .data = data.* });
            const real = try f.tmp.dir.realPathFileAlloc(t.io, name, t.allocator);
            defer t.allocator.free(real);
            path.* = try t.allocator.dupeSentinel(u8, real, 0);
        }
        f.plan = try stream_load.Plan.init(t.allocator, 2, &extents, .{ .chunk_bytes = block, .join_gap = 0 });
        for (&f.homes, f.plan.bytes) |*home, len| home.* = try t.allocator.alignedAlloc(u8, .fromByteUnits(block), len);
        return f;
    }

    fn deinit(f: *Fixture) void {
        for (f.homes) |home| t.allocator.free(home);
        f.plan.deinit();
        for (f.data, f.paths) |data, path| {
            t.allocator.free(data);
            t.allocator.free(path);
        }
        f.tmp.cleanup();
    }

    /// Unified memory's sink: a unit is read straight to where its weights stay, so its commit copies nothing.
    fn sink(f: *Fixture) stream_load.Sink {
        return .{ .ptr = f, .buffer = buffer, .commit = commit };
    }

    fn buffer(ptr: *anyopaque, unit: u32, len: usize) anyerror!stream_load.Buffer {
        const f: *Fixture = @ptrCast(@alignCast(ptr));
        return f.homes[unit][0..len];
    }

    fn commit(_: *anyopaque, _: u32, _: []const u8) anyerror!void {}
};

test "stream load files: shards read past the page cache leave every tensor's bytes in its unit's own memory" {
    var f = try Fixture.init();
    defer f.deinit();
    var files = try Files.open(t.allocator, &.{ f.paths[0], f.paths[1] });
    defer files.close();
    for ([_]usize{ 0, 3 }) |readers| {
        for (f.homes) |home| @memset(home, 0xee);
        var barrier = stream_load.Barrier.init(t.io, 2);
        const options: stream_load.Options = .{ .readers = readers };
        var pipeline = try stream_load.Pipeline.init(&f.plan, files.source(), f.sink(), &barrier, options);
        try pipeline.run();
        try t.expect(barrier.complete());
        for (Fixture.extents, f.plan.at) |e, at| {
            const want = f.data[e.file][@intCast(e.offset)..][0..@intCast(e.len)];
            try t.expectEqualSlices(u8, want, f.homes[e.unit][at..][0..want.len]);
        }
    }
}

test "stream load files: buffered fallback leaves directCount at zero and produces identical tensor bytes" {
    var f = try Fixture.init();
    defer f.deinit();
    var files = try Files.openBuffered(t.allocator, &.{ f.paths[0], f.paths[1] });
    defer files.close();
    try t.expectEqual(@as(usize, 0), files.directCount());
    for (f.homes) |home| @memset(home, 0xee);
    var barrier = stream_load.Barrier.init(t.io, 2);
    var pipeline = try stream_load.Pipeline.init(&f.plan, files.source(), f.sink(), &barrier, .{ .readers = 2 });
    try pipeline.run();
    try t.expect(barrier.complete());
    for (Fixture.extents, f.plan.at) |e, at| {
        const want = f.data[e.file][@intCast(e.offset)..][0..@intCast(e.len)];
        try t.expectEqualSlices(u8, want, f.homes[e.unit][at..][0..want.len]);
    }
}

test "stream load files: a shard cut short after the plan stops the load with EndOfFile; a missing one is refused" {
    var f = try Fixture.init();
    defer f.deinit();
    {
        const file = try f.tmp.dir.openFile(t.io, "a.bin", .{ .mode = .read_write });
        defer file.close(t.io);
        try file.setLength(t.io, 5 * block); // unit 0's part of it stays whole
    }
    var files = try Files.open(t.allocator, &.{ f.paths[0], f.paths[1] });
    defer files.close();
    var barrier = stream_load.Barrier.init(t.io, 2);
    var pipeline = try stream_load.Pipeline.init(&f.plan, files.source(), f.sink(), &barrier, .{ .readers = 0 });
    try t.expectError(error.EndOfFile, pipeline.run());
    try barrier.wait(0);
    try t.expectError(error.EndOfFile, barrier.wait(1));
    try f.tmp.dir.deleteFile(t.io, "b.bin");
    try t.expectError(error.FileNotFound, Files.open(t.allocator, &.{ f.paths[0], f.paths[1] }));
}

test {
    _ = stream_load;
}
