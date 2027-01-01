//! Lazy safetensors opens answer the same bytes as whole-file maps, map one tensor at a time and drop maps by age.
const std = @import("std");
const st = @import("safetensors.zig");
const checkpoint = @import("checkpoint.zig");

const sizes = [_]usize{ 5, 40_003, 0, 70_001 };
const names = [_][]const u8{ "a", "b", "c", "d" };

/// A safetensors image of U8 tensors a to d (`sizes` bytes, c empty), every byte a function of `salt` and its offset.
fn image(a: std.mem.Allocator, salt: u8) ![]u8 {
    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(a);
    var at: usize = 0;
    try header.append(a, '{');
    for (names, sizes, 0..) |name, n, i| {
        const comma: []const u8 = if (i == 0) "" else ",";
        const entry = try std.fmt.allocPrint(a, "{s}\"{s}\":{{\"dtype\":\"U8\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}", .{ comma, name, n, at, at + n });
        defer a.free(entry);
        try header.appendSlice(a, entry);
        at += n;
    }
    try header.append(a, '}');
    const out = try a.alloc(u8, 8 + header.items.len + at);
    std.mem.writeInt(u64, out[0..8], header.items.len, .little);
    @memcpy(out[8..][0..header.items.len], header.items);
    for (out[8 + header.items.len ..], 0..) |*v, i| v.* = @truncate(i *% 131 +% salt);
    return out;
}

fn folder(tmp: std.testing.TmpDir, buf: []u8, files: []const []const u8) ![]const u8 {
    const a = std.testing.allocator;
    for (files, 0..) |file, i| {
        const bytes = try image(a, @intCast(i * 7 + 1));
        defer a.free(bytes);
        try tmp.dir.writeFile(std.testing.io, .{ .sub_path = file, .data = bytes });
    }
    return std.fmt.bufPrint(buf, ".zig-cache/tmp/{s}", .{tmp.sub_path});
}

test "lazy safetensors: every tensor equals the whole-file map's, with no file mapped whole" {
    if (comptime !st.File.Lazy.supported) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [2][96]u8 = undefined;
    const dir = try folder(tmp, &buf[0], &.{"model.safetensors"});
    const path = try std.fmt.bufPrint(&buf[1], "{s}/model.safetensors", .{dir});
    var whole = try st.File.open(a, io, path);
    defer whole.close(io);
    var lazy = try st.File.openLazy(a, io, path);
    defer lazy.close(io);
    try std.testing.expectEqual(@as(usize, 0), lazy.map.memory.len);
    try std.testing.expectEqual(whole.names.count(), lazy.names.count());
    for (names) |name| {
        const want = whole.get(name).?;
        const got = lazy.get(name).?;
        try std.testing.expectEqual(want.dtype, got.dtype);
        try std.testing.expectEqualSlices(usize, want.shape[0..want.rank], got.shape[0..got.rank]);
        try std.testing.expectEqualSlices(u8, want.bytes, got.bytes);
    }
    try std.testing.expect(lazy.get("missing") == null);
    // an empty tensor maps nothing; the other three are mapped once each, however often they are asked for
    try std.testing.expectEqual(@as(usize, 3), lazy.lazy.?.views.count());
    try std.testing.expectEqual(lazy.get("d").?.bytes.ptr, lazy.get("d").?.bytes.ptr);
    try std.testing.expectEqual(@as(usize, 3), lazy.lazy.?.views.count());
    // a part of a tensor is read without a map, and a range past the tensor is refused
    var part: [300]u8 = undefined;
    try std.testing.expect(try lazy.readAt(io, "d", 4096 * 9 + 5, &part));
    try std.testing.expectEqualSlices(u8, whole.get("d").?.bytes[4096 * 9 + 5 ..][0..part.len], &part);
    try std.testing.expect(try whole.readAt(io, "b", 40_003 - part.len, &part));
    try std.testing.expectEqualSlices(u8, whole.get("b").?.bytes[40_003 - part.len ..], &part);
    try std.testing.expect(!try lazy.readAt(io, "missing", 0, &part));
    try std.testing.expectError(error.ShortRead, lazy.readAt(io, "a", 0, &part));
    try std.testing.expectError(error.ShortRead, lazy.readAt(io, "b", 40_003 - part.len + 1, &part));
    try std.testing.expectEqual(@as(usize, 3), lazy.lazy.?.views.count());
    // a snapshot keeps the file's bytes and no descriptor: the same range comes from its buffer
    var snap = try st.File.openHandleSnapshot(a, io, try std.Io.Dir.cwd().openFile(io, path, .{}), path, &.{});
    defer snap.close(io);
    try std.testing.expect(try snap.readAt(io, "d", 4096 * 9 + 5, &part));
    try std.testing.expectEqualSlices(u8, whole.get("d").?.bytes[4096 * 9 + 5 ..][0..part.len], &part);
    try std.testing.expectError(error.ShortRead, snap.readAt(io, "a", 0, &part));
}

test "lazy safetensors: unmapping drops the maps made since a mark and a later get maps them again" {
    if (comptime !st.File.Lazy.supported) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [96]u8 = undefined;
    const dir = try folder(tmp, &buf, &.{ "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors" });
    var whole = try checkpoint.Checkpoint.openModel(a, io, dir);
    defer whole.close();
    var ck = try checkpoint.Checkpoint.openModelLazy(a, io, dir);
    defer ck.close();
    try std.testing.expect(ck.isLazy() and !whole.isLazy());
    try std.testing.expectEqual(@as(u64, 0), whole.lazyMark());
    const views = [_]*st.File.Lazy{ ck.files.items[0].lazy.?, ck.files.items[1].lazy.? };
    // a name both shards hold is the first shard's, as with whole-file maps; has and readAt map nothing
    try std.testing.expect(ck.has("d") and !ck.has("missing"));
    var part: [64]u8 = undefined;
    try ck.readAt("b", 4090, &part);
    try std.testing.expectEqualSlices(u8, (try whole.get("b")).bytes[4090..][0..part.len], &part);
    try std.testing.expectEqual(@as(usize, 0), views[0].views.count() + views[1].views.count());
    try std.testing.expectEqual(@as(u64, 0), ck.lazyMark());
    // one count of maps for the checkpoint: the second shard's later map is dropped, the first shard's earlier one kept
    const kept = (try ck.get("b")).bytes;
    const mark = ck.lazyMark();
    try std.testing.expectEqual(@as(u64, 1), mark);
    const second = ck.files.items[1].get("d").?.bytes;
    try std.testing.expectEqualSlices(u8, whole.files.items[1].get("d").?.bytes, second);
    _ = try ck.get("a");
    try std.testing.expectEqual(@as(usize, 2), views[0].views.count());
    try std.testing.expectEqual(@as(usize, 1), views[1].views.count());
    ck.unmapLazy(mark);
    try std.testing.expectEqual(@as(usize, 1), views[0].views.count());
    try std.testing.expectEqual(@as(usize, 0), views[1].views.count());
    try std.testing.expectEqual(kept.ptr, (try ck.get("b")).bytes.ptr);
    try std.testing.expectEqualSlices(u8, (try whole.get("b")).bytes, kept);
    try std.testing.expectEqualSlices(u8, whole.files.items[1].get("d").?.bytes, ck.files.items[1].get("d").?.bytes);
    ck.unmapLazy(0);
    try std.testing.expectEqual(@as(usize, 0), views[0].views.count() + views[1].views.count());
    for (names) |name| try std.testing.expectEqualSlices(u8, (try whole.get(name)).bytes, (try ck.get(name)).bytes);
    // unmapping a checkpoint of whole-file maps does nothing
    whole.unmapLazy(0);
    try std.testing.expectEqualSlices(u8, (try ck.get("d")).bytes, (try whole.get("d")).bytes);
}

fn openLazily(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !void {
    var ck = try checkpoint.Checkpoint.openModelLazy(gpa, io, dir);
    defer ck.close();
    _ = try ck.get("b");
    _ = try ck.get("d");
}

test "lazy safetensors: a failed allocation while a checkpoint opens or maps leaves nothing behind" {
    if (comptime !st.File.Lazy.supported) return error.SkipZigTest;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [96]u8 = undefined;
    const dir = try folder(tmp, &buf, &.{ "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors" });
    var i: usize = 0;
    while (true) : (i += 1) {
        var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = i, .resize_fail_index = 0 });
        const gpa = @import("checkpoint_oom_test.zig").allocator(&failing);
        openLazily(gpa, std.testing.io, dir) catch |err| if (!failing.has_induced_failure) return err;
        try std.testing.expectEqual(failing.allocated_bytes, failing.freed_bytes);
        if (!failing.has_induced_failure) break;
    }
    try std.testing.expect(i > 4);
}
