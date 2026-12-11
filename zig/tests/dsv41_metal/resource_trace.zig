//! Host-only Metal resource trace for the real index, compression and slot constructors.
const std = @import("std");
const t = std.testing;
pub var names: [512][]const u8 = undefined;
pub var hashes: [128][32]u8 = undefined;
pub var created: usize = 0;
pub var libraries: usize = 0;
pub var live_pipelines: usize = 0;
pub var live_libraries: usize = 0;
pub var live_buffers: usize = 0;
pub var fail_pipeline: ?usize = null;
pub var fail_library: ?usize = null;
pub var selected: ?Pipeline = null;

pub fn reset() void {
    std.debug.assert(live_pipelines == 0 and live_libraries == 0 and live_buffers == 0);
    created = 0;
    libraries = 0;
    fail_pipeline = null;
    selected = null;
    fail_library = null;
}

pub const ResourceOptions = struct {
    pub const shared: u64 = 0;
};
pub const Device = struct {
    pub fn buffer(_: Device, len: usize, _: u64) !Buffer {
        const bytes = try t.allocator.alignedAlloc(u8, .@"16", len);
        live_buffers += 1;
        return .{ .bytes = bytes };
    }
};
pub const Buffer = struct {
    bytes: []align(16) u8,
    pub fn contents(b: Buffer) [*]u8 {
        return b.bytes.ptr;
    }
    pub fn length(b: Buffer) usize {
        return b.bytes.len;
    }
    pub fn slice(b: Buffer, comptime T: type, n: usize) []T {
        return @as([*]T, @ptrCast(@alignCast(b.bytes.ptr)))[0..n];
    }
    pub fn deinit(b: Buffer) void {
        t.allocator.free(b.bytes);
        live_buffers -= 1;
    }
};
pub const CompileOptions = struct {
    pub fn mlx() CompileOptions {
        return .{};
    }
};
pub const Library = struct {
    pub fn fromSource(_: Device, source: []const u8, _: CompileOptions) !Library {
        if (fail_library == libraries) return error.PlantedLibraryFailure;
        hashes[libraries] = blk: {
            var h: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(source, &h, .{});
            break :blk h;
        };
        libraries += 1;
        live_libraries += 1;
        return .{};
    }
    pub fn deinit(_: Library) void {
        live_libraries -= 1;
    }
};
pub const Pipeline = struct {
    id: usize,
    pub fn init(_: Device, _: Library, name: []const u8, _: bool) !Pipeline {
        if (fail_pipeline == created) return error.PlantedPipelineFailure;
        names[created] = name;
        created += 1;
        live_pipelines += 1;
        return .{ .id = created };
    }
    pub fn deinit(_: Pipeline) void {
        live_pipelines -= 1;
    }
};
pub const Size = struct {
    pub fn of(_: usize, _: usize, _: usize) Size {
        return .{};
    }
};
pub const ComputeEncoder = struct {
    pub fn setPipeline(_: ComputeEncoder, p: Pipeline) void {
        selected = p;
    }
    pub fn setBuffer(_: ComputeEncoder, _: Buffer, _: usize, _: usize) void {}
    pub fn setValue(_: ComputeEncoder, _: anytype, _: usize) void {}
    pub fn dispatchGroups(_: ComputeEncoder, _: Size, _: Size) void {}
    pub fn dispatchThreads(_: ComputeEncoder, _: Size, _: Size) void {}
};
