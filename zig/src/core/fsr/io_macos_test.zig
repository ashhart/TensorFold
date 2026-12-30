const std = @import("std");
const io = @import("io_macos.zig");
const reader = @import("reader.zig");
extern "c" fn tf_fsr_aio_abi(c_uint) u64;

test "FSR macOS asynchronous IO ABI matches the actual system headers" {
    if (@import("builtin").os.tag != .macos) return error.SkipZigTest;
    const C = io.Darwin.Control;
    const values = [_]u64{ @sizeOf(C), @alignOf(C), @offsetOf(C, "fd"), @offsetOf(C, "offset"), @offsetOf(C, "buffer"), @offsetOf(C, "bytes"), @offsetOf(C, "priority"), @offsetOf(C, "event"), @offsetOf(C, "opcode"), @sizeOf(io.Darwin.Event), 0 };
    for (values, 0..) |expected, field| try std.testing.expectEqual(expected, tf_fsr_aio_abi(@intCast(field)));
}
const Mock = struct {
    pub const Control = struct { request: reader.Request, id: usize, ready: bool = false };
    var prepared: usize = 0;
    var submitted: usize = 0;
    var finished: usize = 0;
    var fallback: usize = 0;
    var active: usize = 0;
    var peak: usize = 0;
    var first_finished: bool = false;
    var refilled_before_first: bool = false;
    var reverse_completion: bool = false;
    var fail_submit: usize = 99;
    var fail_result: usize = 99;
    var short_first: bool = false;
    var require_drained: bool = false;
    var all_queued_before_wait: bool = true;
    const data = "abcdefghijklmnopqrstuvwxyz0123456789";

    fn reset() void {
        prepared = 0;
        submitted = 0;
        finished = 0;
        fallback = 0;
        active = 0;
        peak = 0;
        first_finished = false;
        refilled_before_first = false;
        reverse_completion = false;
        fail_submit = 99;
        fail_result = 99;
        short_first = false;
        require_drained = false;
        all_queued_before_wait = true;
    }
    pub fn prepare(c: *Control, fd: c_int, request: reader.Request) void {
        std.debug.assert(fd == 7);
        c.* = .{ .request = request, .id = prepared };
        prepared += 1;
    }
    pub fn submit(_: *Control) bool {
        if (submitted == fail_submit) return false;
        if (submitted >= reader.width and !first_finished) refilled_before_first = true;
        submitted += 1;
        active += 1;
        peak = @max(peak, active);
        return true;
    }
    pub fn status(c: *Control) c_int {
        if (!c.ready) return @backingInt(std.posix.E.INPROGRESS);
        return if (c.id == fail_result) @backingInt(std.posix.E.IO) else 0;
    }
    pub fn wait(list: []const ?*const Control) void {
        if (submitted < @min(9, fail_submit)) all_queued_before_wait = false;
        for (0..list.len) |j| if (list[if (reverse_completion) list.len - 1 - j else j]) |c| {
            @constCast(c).ready = true;
            break;
        };
    }
    pub fn result(c: *Control) isize {
        std.debug.assert(c.ready);
        finished += 1;
        active -= 1;
        if (c.id == 0) first_finished = true;
        if (c.id == fail_result) return -1;
        const n = c.request.destination.len - @as(usize, if (short_first and c.id == 0) 2 else 0);
        const at: usize = @intCast(c.request.span.offset);
        @memcpy(c.request.destination[0..n], data[at..][0..n]);
        return @intCast(n);
    }
    pub const File = struct {
        fd: c_int = 7,
        pub fn readAt(_: @This(), _: usize, dst: []u8, offset: u64) !usize {
            if (require_drained and finished != submitted) return error.FallbackBeforeDrain;
            fallback += 1;
            @memcpy(dst, data[@intCast(offset)..][0..dst.len]);
            return dst.len;
        }
    };
};

fn requests(memory: *[9][4]u8) [9]reader.Request {
    var out: [9]reader.Request = undefined;
    for (&out, memory, 0..) |*request, *dst, i|
        request.* = .{ .span = .{ .file = 0, .offset = i * 4, .length = 4 }, .destination = dst };
    return out;
}

test "FSR IO queues the bounded component group before waiting and restores short reads" {
    Mock.reset();
    Mock.short_first = true;
    var memory: [9][4]u8 = undefined;
    const work = requests(&memory);
    var stats: reader.Stats = .{};
    try io.group(Mock, @as([]const Mock.File, &.{Mock.File{}}), &work, &stats);
    try std.testing.expect(Mock.all_queued_before_wait);
    try std.testing.expectEqual(@as(usize, 9), Mock.finished);
    try std.testing.expectEqual(@as(usize, 1), Mock.fallback);
    try std.testing.expectEqual(@as(u64, 10), stats.calls);
    try std.testing.expectEqual(@as(u64, 36), stats.bytes);
    for (memory, 0..) |bytes, i| try std.testing.expectEqualStrings(Mock.data[i * 4 ..][0..4], &bytes);
}

test "FSR IO resource fallback and failures drain every submitted read before return" {
    var memory: [9][4]u8 = undefined;
    const work = requests(&memory);
    Mock.reset();
    Mock.fail_submit = 2;
    Mock.require_drained = true;
    var stats: reader.Stats = .{};
    try io.group(Mock, @as([]const Mock.File, &.{Mock.File{}}), &work, &stats);
    try std.testing.expectEqual(@as(usize, 2), Mock.finished);
    try std.testing.expectEqual(@as(usize, 7), Mock.fallback);
    for (memory, 0..) |bytes, i| try std.testing.expectEqualStrings(Mock.data[i * 4 ..][0..4], &bytes);
    Mock.reset();
    Mock.fail_result = 0;
    stats = .{};
    try std.testing.expectError(error.ReadFailed, io.group(Mock, @as([]const Mock.File, &.{Mock.File{}}), &work, &stats));
    try std.testing.expectEqual(@as(usize, 9), Mock.finished);
    try std.testing.expectEqual(@as(usize, 0), Mock.fallback);
}

test "FSR IO validates the entire group before submitting its first read" {
    Mock.reset();
    var memory: [9][4]u8 = undefined;
    var work = requests(&memory);
    work[8].span.file = 1;
    var stats: reader.Stats = .{};
    try std.testing.expectError(error.NoFile, io.group(Mock, @as([]const Mock.File, &.{Mock.File{}}), &work, &stats));
    try std.testing.expectEqual(@as(usize, 0), Mock.submitted);
}

test "FSR IO refills completed slots while an earlier request remains in flight" {
    Mock.reset();
    Mock.reverse_completion = true;
    var memory: [reader.batch_width][4]u8 = undefined;
    var work: [reader.batch_width]reader.Request = undefined;
    for (&work, &memory, 0..) |*request, *dst, i|
        request.* = .{ .span = .{ .file = 0, .offset = (i % 9) * 4, .length = 4 }, .destination = dst };
    var stats: reader.Stats = .{};
    try io.group(Mock, @as([]const Mock.File, &.{Mock.File{}}), &work, &stats);
    try std.testing.expect(Mock.refilled_before_first);
    try std.testing.expectEqual(reader.width, Mock.peak);
    try std.testing.expectEqual(work.len, Mock.finished);
    try std.testing.expectEqual(@as(usize, 0), Mock.active);
    try std.testing.expectEqual(@as(u64, work.len), stats.calls);
    try std.testing.expectEqual(@as(u64, work.len * 4), stats.bytes);
    for (memory, 0..) |bytes, i| try std.testing.expectEqualStrings(Mock.data[(i % 9) * 4 ..][0..4], &bytes);
}

test "FSR rolling IO drains active reads after later submission and completion failures" {
    var memory: [reader.batch_width][4]u8 = undefined;
    var work: [reader.batch_width]reader.Request = undefined;
    for (&work, &memory, 0..) |*request, *dst, i|
        request.* = .{ .span = .{ .file = 0, .offset = (i % 9) * 4, .length = 4 }, .destination = dst };
    Mock.reset();
    Mock.reverse_completion = true;
    Mock.fail_submit = 12;
    Mock.require_drained = true;
    var stats: reader.Stats = .{};
    try io.group(Mock, @as([]const Mock.File, &.{Mock.File{}}), &work, &stats);
    try std.testing.expectEqual(@as(usize, 12), Mock.finished);
    try std.testing.expectEqual(work.len - 12, Mock.fallback);
    try std.testing.expectEqual(@as(usize, 0), Mock.active);
    for (memory, 0..) |bytes, i| try std.testing.expectEqualStrings(Mock.data[(i % 9) * 4 ..][0..4], &bytes);

    Mock.reset();
    Mock.reverse_completion = true;
    Mock.fail_result = 12;
    stats = .{};
    try std.testing.expectError(error.ReadFailed, io.group(Mock, @as([]const Mock.File, &.{Mock.File{}}), &work, &stats));
    try std.testing.expect(Mock.submitted > reader.width and Mock.submitted < work.len);
    try std.testing.expectEqual(Mock.submitted, Mock.finished);
    try std.testing.expectEqual(@as(usize, 0), Mock.active);
}

test "FSR rolling IO reads exact fixture bytes through uncached descriptors" {
    if (comptime !@import("file.zig").supported) return error.SkipZigTest;
    const File = @import("file.zig").File;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "weights", .data = Mock.data });
    const path = try tmp.dir.realPathFileAlloc(std.testing.io, "weights", std.testing.allocator);
    defer std.testing.allocator.free(path);
    const z = try std.fmt.allocPrintSentinel(std.testing.allocator, "{s}", .{path}, 0);
    defer std.testing.allocator.free(z);
    try @import("direct_test_support.zig").needDirect(z);
    const file = try File.open(z);
    defer file.close();
    var memory: [18][4]u8 = undefined;
    var work: [18]reader.Request = undefined;
    for (&work, &memory, 0..) |*request, *dst, i|
        request.* = .{ .span = .{ .file = 0, .offset = (i % 9) * 4, .length = 4 }, .destination = dst };
    var stats: reader.Stats = .{};
    try io.readMany(@as([]const File, &.{file}), &work, &stats);
    try std.testing.expectEqual(@as(u64, 72), stats.bytes);
    for (memory, 0..) |bytes, i| try std.testing.expectEqualStrings(Mock.data[(i % 9) * 4 ..][0..4], &bytes);
}

fn spread(comptime n: usize, memory: *[n][4]u8) [n]reader.Request {
    var out: [n]reader.Request = undefined;
    for (&out, memory, 0..) |*request, *dst, i|
        request.* = .{ .span = .{ .file = 0, .offset = (i % 9) * 4, .length = 4 }, .destination = dst };
    return out;
}

test "FSR wide IO keeps its own width in flight where group keeps reader.width, with the same reads and bytes" {
    const files = @as([]const Mock.File, &.{Mock.File{}});
    var memory: [64][4]u8 = undefined;
    const work = spread(64, &memory);
    Mock.reset();
    var narrow: reader.Stats = .{};
    try io.group(Mock, files, &work, &narrow);
    try std.testing.expectEqual(reader.width, Mock.peak);
    @memset(std.mem.sliceAsBytes(&memory), 0);
    Mock.reset();
    Mock.reverse_completion = true;
    var stats: reader.Stats = .{};
    try io.groupOf(Mock, 64, files, &work, &stats);
    try std.testing.expectEqual(@as(usize, 64), Mock.peak);
    try std.testing.expectEqual(work.len, Mock.finished);
    try std.testing.expectEqual(@as(usize, 0), Mock.active);
    try std.testing.expectEqual(narrow.calls, stats.calls);
    try std.testing.expectEqual(narrow.bytes, stats.bytes);
    for (memory, 0..) |bytes, i| try std.testing.expectEqualStrings(Mock.data[(i % 9) * 4 ..][0..4], &bytes);
}

test "FSR wide IO takes up to the larger of its width and the batch width, and refuses more before any read" {
    const files = @as([]const Mock.File, &.{Mock.File{}});
    var memory: [reader.batch_width + 24][4]u8 = undefined;
    const work = spread(memory.len, &memory);
    Mock.reset();
    var stats: reader.Stats = .{};
    try std.testing.expectError(error.InvalidExpertComponents, io.groupOf(Mock, 64, files, work[0 .. reader.batch_width + 1], &stats));
    try std.testing.expectError(error.InvalidExpertComponents, io.group(Mock, files, work[0 .. reader.batch_width + 1], &stats));
    try std.testing.expectEqual(@as(usize, 0), Mock.submitted);
    try io.groupOf(Mock, reader.batch_width + 24, files, &work, &stats);
    try std.testing.expectEqual(work.len, Mock.peak);
    try std.testing.expectEqual(@as(u64, work.len * 4), stats.bytes);
}

test "FSR wide IO drains every submitted read before its fallback or failure returns" {
    const files = @as([]const Mock.File, &.{Mock.File{}});
    var memory: [64][4]u8 = undefined;
    const work = spread(64, &memory);
    Mock.reset();
    Mock.fail_submit = 20; // the system refuses the 21st queued read
    Mock.require_drained = true;
    var stats: reader.Stats = .{};
    try io.groupOf(Mock, 64, files, &work, &stats);
    try std.testing.expectEqual(@as(usize, 20), Mock.finished);
    try std.testing.expectEqual(@as(usize, 44), Mock.fallback);
    try std.testing.expectEqual(@as(u64, 64 * 4), stats.bytes);
    for (memory, 0..) |bytes, i| try std.testing.expectEqualStrings(Mock.data[(i % 9) * 4 ..][0..4], &bytes);
    Mock.reset();
    Mock.reverse_completion = true;
    Mock.fail_result = 12;
    stats = .{};
    try std.testing.expectError(error.ReadFailed, io.groupOf(Mock, 64, files, &work, &stats));
    try std.testing.expectEqual(Mock.submitted, Mock.finished);
    try std.testing.expectEqual(@as(usize, 0), Mock.active);
}

test "FSR wide IO reads exact fixture bytes through uncached descriptors" {
    if (comptime !@import("file.zig").supported) return error.SkipZigTest;
    const File = @import("file.zig").File;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "weights", .data = Mock.data });
    const path = try tmp.dir.realPathFileAlloc(std.testing.io, "weights", std.testing.allocator);
    defer std.testing.allocator.free(path);
    const z = try std.fmt.allocPrintSentinel(std.testing.allocator, "{s}", .{path}, 0);
    defer std.testing.allocator.free(z);
    try @import("direct_test_support.zig").needDirect(z);
    const file = try File.open(z);
    defer file.close();
    var memory: [64][4]u8 = undefined;
    const work = spread(64, &memory);
    var stats: reader.Stats = .{};
    try io.readManyWide(64, @as([]const File, &.{file}), &work, &stats);
    try std.testing.expectEqual(@as(u64, 64 * 4), stats.bytes);
    for (memory, 0..) |bytes, i| try std.testing.expectEqualStrings(Mock.data[(i % 9) * 4 ..][0..4], &bytes);
}
