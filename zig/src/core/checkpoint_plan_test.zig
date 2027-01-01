//! Checkpoint admission counted at the Io: one index read, one open a shard, refusals from those bytes alone.
const std = @import("std");
const Io = std.Io;
const t = std.testing;
const fixture = @import("checkpoint_fixture.zig");
const identity = @import("checkpoint_identity.zig");
const disk = @import("disk_checkpoint_identity.zig");
const fit = @import("fit_checkpoint.zig");
const st = @import("safetensors.zig");
const Checkpoint = @import("checkpoint.zig").Checkpoint;

const index_name = "model.safetensors.index.json";
const one = "model-00001-of-00002.safetensors";
const two = "model-00002-of-00002.safetensors";
const config = "{\"model_type\":\"mock\"}";
const index = "{\"weight_map\":{\"a\":\"" ++ two ++ "\",\"b\":\"" ++ one ++ "\",\"c\":\"" ++ two ++ "\"}}";
/// The index with tensor a in the wrong shard.
const moved = "{\"weight_map\":{\"a\":\"" ++ one ++ "\",\"b\":\"" ++ one ++ "\",\"c\":\"" ++ two ++ "\"}}";

/// A folder with a config, an index, its two shards (b, then a and c) and a safetensors file no loader opens.
const Case = struct {
    tmp: t.TmpDir,
    arena: std.heap.ArenaAllocator,
    dir: []const u8,

    fn init() !Case {
        var tmp = t.tmpDir(.{});
        errdefer tmp.cleanup();
        var arena: std.heap.ArenaAllocator = .init(t.allocator);
        errdefer arena.deinit();
        const dir = try tmp.dir.realPathFileAlloc(t.io, ".", arena.allocator());
        const c: Case = .{ .tmp = tmp, .arena = arena, .dir = dir };
        try c.write("config.json", config);
        try c.write(index_name, index);
        try c.write("notes.safetensors", "not a shard");
        try fixture.write(t.allocator, t.io, tmp.dir, one, &.{.{ .name = "b", .shape = &.{4}, .bytes = "bbbb" }});
        try c.shardTwo();
        return c;
    }

    fn deinit(c: *Case) void {
        c.tmp.cleanup();
        c.arena.deinit();
    }

    fn write(c: *const Case, name: []const u8, bytes: []const u8) !void {
        try c.tmp.dir.writeFile(t.io, .{ .sub_path = name, .data = bytes });
    }

    fn shardTwo(c: *const Case) !void {
        try fixture.write(t.allocator, t.io, c.tmp.dir, two, &.{
            .{ .name = "a", .shape = &.{4}, .bytes = "aaaa" },
            .{ .name = "c", .shape = &.{4}, .bytes = "cccc" },
        });
    }
};

/// The test Io, counting the files opened through it by name, the lengths asked and the maps made.
const Count = struct {
    vtable: Io.VTable = undefined,
    lock: std.atomic.Value(bool) = .init(false),
    config: usize = 0,
    index: usize = 0,
    shards: usize = 0,
    lengths: usize = 0,
    maps: usize = 0,
    /// Written over the index as the first shard opens, as a save landing in the middle of an open would.
    replace: ?struct { dir: Io.Dir, text: []const u8 } = null,

    /// `c` counts across the calling and shard-opener threads until `stop` clears `counting`.
    fn start(c: *Count) Io {
        c.vtable = t.io.vtable.*;
        c.vtable.dirOpenFile = openFile;
        c.vtable.fileLength = fileLength;
        c.vtable.fileMemoryMapCreate = mapCreate;
        counting.store(c, .release);
        return .{ .userdata = t.io.userdata, .vtable = &c.vtable };
    }

    fn stop(_: *Count) void {
        counting.store(null, .release);
    }

    fn acquire(c: *Count) void {
        while (c.lock.swap(true, .acquire)) std.atomic.spinLoopHint();
    }

    fn release(c: *Count) void {
        c.lock.store(false, .release);
    }

    fn openFile(ctx: ?*anyopaque, dir: Io.Dir, path: []const u8, options: Io.Dir.OpenFileOptions) Io.File.OpenError!Io.File {
        const c = counting.load(.acquire).?;
        const name = std.fs.path.basename(path);
        var replace_now: @TypeOf(c.replace) = null;
        c.acquire();
        if (std.mem.eql(u8, name, "config.json")) c.config += 1;
        if (std.mem.eql(u8, name, index_name)) c.index += 1;
        if (std.mem.endsWith(u8, name, ".safetensors")) {
            c.shards += 1;
            if (c.replace) |r| {
                c.replace = null;
                replace_now = r;
            }
        }
        c.release();
        if (replace_now) |r| {
            r.dir.writeFile(t.io, .{ .sub_path = index_name, .data = r.text }) catch @panic("the index was not replaced");
        }
        return t.io.vtable.dirOpenFile(ctx, dir, path, options);
    }

    fn fileLength(ctx: ?*anyopaque, file: Io.File) Io.File.LengthError!u64 {
        const c = counting.load(.acquire).?;
        c.acquire();
        c.lengths += 1;
        c.release();
        return t.io.vtable.fileLength(ctx, file);
    }

    fn mapCreate(ctx: ?*anyopaque, file: Io.File, options: Io.File.MemoryMap.CreateOptions) Io.File.MemoryMap.CreateError!Io.File.MemoryMap {
        const c = counting.load(.acquire).?;
        c.acquire();
        c.maps += 1;
        c.release();
        return t.io.vtable.fileMemoryMapCreate(ctx, file, options);
    }
};
var counting: std.atomic.Value(?*Count) = .init(null);

/// The ways a folder opens: each shard mapped, only names under "a" indexed, or no shard mapped whole.
const Open = enum { whole, prefix, lazy };
const opens: []const Open = if (st.File.Lazy.supported) &.{ .whole, .prefix, .lazy } else &.{ .whole, .prefix };

fn open(how: Open, gpa: std.mem.Allocator, io: Io, dir: []const u8) !Checkpoint {
    return switch (how) {
        .whole => try Checkpoint.openModel(gpa, io, dir),
        .prefix => try Checkpoint.openModelPrefix(gpa, io, dir, "a"),
        .lazy => try Checkpoint.openModelLazy(gpa, io, dir),
    };
}

test "checkpoint admission: an open reads the index once and opens, measures and maps each shard once" {
    var c = try Case.init();
    defer c.deinit();
    for (opens) |how| {
        var count: Count = .{};
        const io = count.start();
        defer count.stop();
        var ck = try open(how, t.allocator, io, c.dir);
        defer ck.close();
        try t.expectEqual(@as(usize, 1), count.index);
        try t.expectEqual(@as(usize, 2), count.shards);
        try t.expectEqual(@as(usize, 2), count.lengths);
        try t.expectEqual(@as(usize, if (how == .lazy) 0 else 2), count.maps);
        try t.expectEqualStrings("aaaa", (try ck.get("a")).bytes);
    }
}

test "checkpoint admission: shards bind to the index that listed them, whatever replaces it as they open" {
    for (opens) |how| {
        var c = try Case.init();
        defer c.deinit();
        var count: Count = .{ .replace = .{ .dir = c.tmp.dir, .text = "[]" } };
        const io = count.start();
        defer count.stop();
        var ck = try open(how, t.allocator, io, c.dir);
        defer ck.close();
        try t.expectEqualStrings("aaaa", (try ck.get("a")).bytes);
        try t.expectError(error.BadIndex, open(how, t.allocator, t.io, c.dir));
    }
}

test "checkpoint admission: a tensor moved, only named or left out by the index refuses every open that selects it" {
    var c = try Case.init();
    defer c.deinit();
    const named = "{\"weight_map\":{\"a\":\"" ++ two ++ "\",\"a.x\":\"" ++ one ++ "\",\"b\":\"" ++ one ++ "\",\"c\":\"" ++ two ++ "\"}}";
    const left_out = "{\"weight_map\":{\"b\":\"" ++ one ++ "\",\"c\":\"" ++ two ++ "\"}}";
    for ([_][]const u8{ moved, named, left_out }) |text| {
        try c.write(index_name, text);
        for (opens) |how| try t.expectError(error.IndexTensorShardMismatch, open(how, t.allocator, t.io, c.dir));
        var ck = try Checkpoint.openModelPrefix(t.allocator, t.io, c.dir, "b");
        defer ck.close();
        try t.expectEqualStrings("bbbb", (try ck.get("b")).bytes);
    }
}

test "checkpoint admission: each failed allocation of an indexed open gives back every byte" {
    var c = try Case.init();
    defer c.deinit();
    for (opens) |how| {
        var i: usize = 0;
        while (true) : (i += 1) {
            var failing = t.FailingAllocator.init(t.allocator, .{ .fail_index = i, .resize_fail_index = 0 });
            const gpa = @import("checkpoint_oom_test.zig").allocator(&failing);
            if (open(how, gpa, t.io, c.dir)) |opened| {
                var ck = opened;
                ck.close();
            } else |err| if (!failing.has_induced_failure) return err;
            try t.expectEqual(failing.allocated_bytes, failing.freed_bytes);
            if (!failing.has_induced_failure) break;
        }
    }
}

test "checkpoint admission: a fit prices each file and names the checkpoint from one read of it" {
    var c = try Case.init();
    defer c.deinit();
    const a = c.arena.allocator();
    var count: Count = .{};
    const io = count.start();
    defer count.stop();
    var problem: fit.Problem = undefined;
    const meta = (try fit.read(a, io, c.dir, &problem)).?;
    try t.expectEqual(@as(usize, 1), count.config);
    try t.expectEqual(@as(usize, 1), count.index);
    try t.expectEqual(@as(usize, 2), count.shards);
    try t.expectEqual(@as(usize, 2), count.lengths);
    try t.expectEqual(@as(usize, 0), count.maps);
    try t.expectEqual(@as(u64, 12), meta.weight_bytes);
    const want = try identity.identity(t.allocator, t.io, c.dir);
    try t.expectEqualSlices(u8, &want, &meta.identity);
    // a config nested past the digest's depth is refused last: a damaged shard is still named before it
    const opening: [65]u8 = @splat('[');
    const closing: [65]u8 = @splat(']');
    try c.write("config.json", try std.mem.concat(a, u8, &.{ "{\"model_type\":\"mock\",\"deep\":", &opening, &closing, "}" }));
    try c.write(two, "short");
    try t.expect((try fit.read(a, t.io, c.dir, &problem)) == null);
    try t.expectEqualStrings(two, problem.detail);
    try c.shardTwo();
    try t.expect((try fit.read(a, t.io, c.dir, &problem)) == null);
    try t.expectEqualStrings("its identity cannot be read", problem.detail);
}

/// Takes a hasher's place and keeps what it is fed.
const Fed = struct {
    a: std.mem.Allocator,
    bytes: std.ArrayList(u8) = .empty,

    pub fn update(f: *Fed, bytes: []const u8) void {
        f.bytes.appendSlice(f.a, bytes) catch @panic("out of memory");
    }
};

test "checkpoint admission: a loader identity stamps the shards of the one index it hashed" {
    var c = try Case.init();
    defer c.deinit();
    const a = c.arena.allocator();
    for ([_]bool{ true, false }) |has_index| {
        if (!has_index) try c.tmp.dir.deleteFile(t.io, index_name);
        var count: Count = .{};
        const io = count.start();
        defer count.stop();
        var fed: Fed = .{ .a = a };
        try disk.forLoader(&fed, t.allocator, io, c.dir);
        try t.expectEqual(@as(usize, 1), count.index);
        var want: Fed = .{ .a = a };
        for ([_][]const u8{ "config.json", config }) |bytes| want.update(bytes);
        if (has_index) for ([_][]const u8{ index_name, index }) |bytes| want.update(bytes);
        for ([_][]const u8{ one, two }) |name| {
            const info = try c.tmp.dir.statFile(t.io, name, .{});
            const stamp = [4]i128{ info.size, info.inode, info.mtime.nanoseconds, info.ctime.nanoseconds };
            want.update(name);
            want.update(std.mem.sliceAsBytes(&stamp));
        }
        try t.expectEqualSlices(u8, want.bytes.items, fed.bytes.items);
    }
    try c.write(index_name, "{\"weight_map\":{}}");
    var none: Fed = .{ .a = a };
    try t.expectError(error.NoSafetensors, disk.forLoader(&none, t.allocator, t.io, c.dir));
}

test "checkpoint admission: a bound open checks every path once before its load and once after" {
    var c = try Case.init();
    defer c.deinit();
    var count: Count = .{};
    const io = count.start();
    defer count.stop();
    var bound = try identity.Bound.stamp(t.allocator, io, c.dir);
    defer bound.deinit();
    const stamped = .{ .index = count.index, .shards = count.shards };
    {
        var ck = try Checkpoint.openModelBound(t.allocator, io, &bound);
        defer ck.close();
        try t.expectEqual(@as(usize, 2), count.index - stamped.index);
        try t.expectEqual(@as(usize, 4), count.shards - stamped.shards);
        try t.expectEqualStrings("aaaa", (try ck.get("a")).bytes);
    }
    // the index it stamped still binds: one that puts a in the wrong shard refuses
    try c.write(index_name, moved);
    var wrong = try identity.Bound.stamp(t.allocator, t.io, c.dir);
    defer wrong.deinit();
    try t.expectError(error.IndexTensorShardMismatch, Checkpoint.openModelBound(t.allocator, t.io, &wrong));
}
