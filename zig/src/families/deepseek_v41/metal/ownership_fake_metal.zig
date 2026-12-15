//! Counting Metal resources for production loader failure tests; no device calls.
const std = @import("std");

pub var libraries: usize = 0;
pub var pipeline_count: usize = 0;
pub var pipeline_releases: [64]usize = @splat(0);
pub var fail_pipeline: ?[]const u8 = null;
pub var buffer_count: usize = 0;
pub var fail_buffer: ?usize = null;
pub var map_count: usize = 0;
pub var map_releases: usize = 0;
pub var early_unmap: bool = false;
var mapping: ?[]u8 = null;
const Storage = struct { bytes: []align(16) u8, releases: usize = 0 };
var storage: [16]Storage = undefined;
pub var nocopy_releases: usize = 0;
pub var nocopy_count: usize = 0;

pub fn reset() void {
    for (storage[0..buffer_count]) |s| std.testing.allocator.free(s.bytes);
    if (mapping) |bytes| std.testing.allocator.free(bytes);
    libraries = 0;
    pipeline_count = 0;
    pipeline_releases = @splat(0);
    fail_pipeline = null;
    buffer_count = 0;
    fail_buffer = null;
    map_count = 0;
    map_releases = 0;
    early_unmap = false;
    mapping = null;
    nocopy_releases = 0;
    nocopy_count = 0;
}

pub fn expectReleased() !void {
    try std.testing.expectEqual(@as(usize, 0), libraries);
    for (pipeline_releases[0..pipeline_count]) |n| try std.testing.expectEqual(@as(usize, 1), n);
    for (storage[0..buffer_count]) |s| try std.testing.expectEqual(@as(usize, 1), s.releases);
    try std.testing.expectEqual(nocopy_count, nocopy_releases);
    try std.testing.expectEqual(map_count, map_releases);
    try std.testing.expect(!early_unmap);
}

pub const Device = struct {
    pub fn buffer(_: Device, len: usize, _: usize) !Buffer {
        if (fail_buffer == buffer_count) return error.OutOfMemory;
        const bytes = try std.testing.allocator.alignedAlloc(u8, .@"16", len);
        @memset(bytes, 0);
        const id = buffer_count;
        storage[id] = .{ .bytes = bytes };
        buffer_count += 1;
        return .{ .id = id };
    }

    pub fn bufferNoCopy(_: Device, bytes: [*]u8, len: usize, _: usize) !Buffer {
        std.debug.assert(bytes == mapping.?.ptr and len == mapping.?.len);
        nocopy_count += 1;
        return .{ .id = 16 };
    }
};

pub const ResourceOptions = struct {
    pub const shared = 0;
    pub const untracked = 1;
};

pub const Buffer = struct {
    id: usize,

    pub fn contents(b: Buffer) [*]u8 {
        return if (b.id == 16) mapping.?.ptr else storage[b.id].bytes.ptr;
    }

    pub fn slice(b: Buffer, comptime T: type, n: usize) []T {
        return @as([*]T, @ptrCast(@alignCast(b.contents())))[0..n];
    }

    pub fn length(b: Buffer) usize {
        return if (b.id == 16) mapping.?.len else storage[b.id].bytes.len;
    }

    pub fn gpuAddress(b: Buffer) u64 {
        return @intFromPtr(b.contents());
    }

    pub fn deinit(b: Buffer) void {
        if (b.id == 16) nocopy_releases += 1 else storage[b.id].releases += 1;
    }
};

pub const MappedFile = struct {
    bytes: []u8,
    size: usize,

    pub fn open(path: [*:0]const u8) !MappedFile {
        std.debug.assert(mapping == null);
        const bytes = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, std.mem.span(path), std.testing.allocator, .limited(1 << 20));
        mapping = bytes;
        map_count += 1;
        return .{ .bytes = bytes, .size = bytes.len };
    }

    pub fn deinit(_: MappedFile) void {
        if (nocopy_count != nocopy_releases) early_unmap = true;
        map_releases += 1;
    }
};

pub const CompileOptions = struct {
    pub fn mlx() CompileOptions {
        return .{};
    }
};

pub const Library = struct {
    pub fn fromSource(_: Device, _: []const u8, _: CompileOptions) !Library {
        libraries += 1;
        return .{};
    }

    pub fn deinit(_: Library) void {
        libraries -= 1;
    }
};

pub const Pipeline = struct {
    id: usize,

    pub fn init(_: Device, _: Library, name: []const u8, _: bool) !Pipeline {
        if (fail_pipeline) |bad| if (std.mem.eql(u8, name, bad)) return error.PipelineFailed;
        const id = pipeline_count;
        pipeline_count += 1;
        return .{ .id = id };
    }

    pub fn deinit(p: Pipeline) void {
        pipeline_releases[p.id] += 1;
    }
};
