//! Recording stand-in for the `metal` module: Q4_K dispatch is checked call by call on a host without Metal.
const std = @import("std");

pub const Size = struct {
    width: usize,
    height: usize = 1,
    depth: usize = 1,
    pub fn of(w: usize, h: usize, d: usize) Size {
        return .{ .width = w, .height = h, .depth = d };
    }
};
pub const DispatchType = enum { serial, concurrent };
pub const Device = struct {};
pub const Library = struct {};
pub const Buffer = struct {
    id: u32,
    len: usize,
    pub fn length(b: Buffer) usize {
        return b.len;
    }
    pub fn gpuAddress(b: Buffer) u64 {
        return @as(u64, b.id) << 32;
    }
};
pub const Pipeline = struct {
    name: []const u8,
    threads: usize = 1024,
    pub var limit: usize = 1024;
    pub fn init(_: Device, _: Library, name: []const u8, _: bool) !Pipeline {
        return .{ .name = name, .threads = limit };
    }
    pub fn maxThreads(p: Pipeline) usize {
        return p.threads;
    }
    pub fn deinit(_: Pipeline) void {}
};

pub const Call = union(enum) {
    pipeline: []const u8,
    buffer: struct { id: u32, off: usize, slot: usize },
    value: struct { bytes: [32]u8, len: usize, slot: usize },
    dispatch: struct { groups: Size, threads: Size },
    barrier,
};

pub const ComputeEncoder = struct {
    calls: *std.ArrayList(Call),
    kind: DispatchType = .concurrent,
    fn put(e: ComputeEncoder, c: Call) void {
        e.calls.append(std.testing.allocator, c) catch @panic("stub log");
    }
    pub fn dispatchType(e: ComputeEncoder) DispatchType {
        return e.kind;
    }
    pub fn setPipeline(e: ComputeEncoder, p: Pipeline) void {
        e.put(.{ .pipeline = p.name });
    }
    pub fn setBuffer(e: ComputeEncoder, b: Buffer, off: usize, slot: usize) void {
        e.put(.{ .buffer = .{ .id = b.id, .off = off, .slot = slot } });
    }
    pub fn setValue(e: ComputeEncoder, v: anytype, slot: usize) void {
        var c: Call = .{ .value = .{ .bytes = @splat(0), .len = @sizeOf(@TypeOf(v)), .slot = slot } };
        @memcpy(c.value.bytes[0..@sizeOf(@TypeOf(v))], std.mem.asBytes(&v));
        e.put(c);
    }
    pub fn dispatchGroups(e: ComputeEncoder, g: Size, th: Size) void {
        e.put(.{ .dispatch = .{ .groups = g, .threads = th } });
    }
    pub fn barrier(e: ComputeEncoder) void {
        e.put(.barrier);
    }
};

/// Host file mapping follows the production admission lifetime without a Metal device.
pub const MappedFile = struct {
    bytes: []align(std.heap.page_size_min) u8,
    size: usize,
    pub var closed: usize = 0;
    pub fn open(path: [*:0]const u8) !MappedFile {
        const file = try std.Io.Dir.cwd().openFile(std.testing.io, std.mem.span(path), .{});
        defer file.close(std.testing.io);
        const size = try file.length(std.testing.io);
        if (size == 0) return error.EmptyFile;
        const len = std.mem.alignForward(usize, @intCast(size), std.heap.pageSize());
        const bytes = try std.posix.mmap(null, len, .{ .READ = true }, .{ .TYPE = .SHARED }, file.handle, 0);
        return .{ .bytes = bytes, .size = @intCast(size) };
    }
    pub fn deinit(map: MappedFile) void {
        std.posix.munmap(map.bytes);
        closed += 1;
    }
};
