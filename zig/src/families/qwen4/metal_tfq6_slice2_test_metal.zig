//! Recording facade for actual Slice 2 allocation and launch code; never executes a shader.
const std = @import("std");
const t = std.testing;
pub const Size = struct { width: usize = 1, height: usize = 1, depth: usize = 1 };
pub var live_buffers: usize = 0;
pub var live_pipes: usize = 0;
pub var fail_pipe: ?usize = null;
pub var short_pipe: ?usize = null;
pub const Buffer = struct {
    bytes: []u8,
    pub fn length(b: Buffer) usize {
        return b.bytes.len;
    }
    pub fn contents(b: Buffer) []u8 {
        return b.bytes;
    }
    pub fn deinit(b: Buffer) void {
        t.allocator.free(b.bytes);
        live_buffers -= 1;
    }
};
pub const Device = struct {};
pub const CompileOptions = struct {
    pub fn mlx() @This() {
        return .{};
    }
};
pub const Library = struct {
    text: []const u8,
    pub fn fromSource(_: Device, source: []const u8, _: CompileOptions) !Library {
        return .{ .text = source };
    }
    pub fn deinit(_: Library) void {}
};
pub const Pipeline = struct {
    id: usize,
    pub fn init(_: Device, lib: Library, name: []const u8, _: bool) !Pipeline {
        const names = @import("metal_tfq6_slice2.zig").State(metal()).names;
        for (names, 0..) |known, i| if (std.mem.eql(u8, name, known)) {
            if (fail_pipe == i) return error.PlantedPipelineFailure;
            if (std.mem.indexOf(u8, lib.text, name) == null) return error.MissingKernel;
            live_pipes += 1;
            return .{ .id = i };
        };
        return error.MissingKernel;
    }
    pub fn maxThreads(p: Pipeline) usize {
        return if (short_pipe == p.id) 16 else 1024;
    }
    pub fn simdWidth(_: Pipeline) usize {
        return 32;
    }
    pub fn deinit(_: Pipeline) void {
        live_pipes -= 1;
    }
};
fn metal() type {
    return @import("metal_tfq6_slice2_test_metal.zig");
}
pub const Backend = struct {
    device: Device = .{},
    fail_at: ?usize = null,
    allocations: usize = 0,
    bytes: usize = 0,
    pub fn allocate(b: *Backend, n: usize) !Buffer {
        const i = b.allocations;
        b.allocations += 1;
        if (b.fail_at == i) return error.PlantedAllocationFailure;
        const memory = try t.allocator.alloc(u8, n);
        @memset(memory, 0xcc);
        b.bytes += n;
        live_buffers += 1;
        return .{ .bytes = memory };
    }
};
pub const View = struct { offset: usize = 0, length: usize = 0, ptr: usize = 0 };
pub const Pass = struct {
    pipe: usize,
    grid: Size,
    threads: Size,
    bindings: [15]View,
    data: [32]u8,
    data_index: usize,
    indirect_offset: ?usize = null,
    barrier: usize,
};
pub const Record = struct { passes: [32]Pass = undefined, count: usize = 0, barriers: usize = 0 };
pub const ComputeEncoder = struct {
    record: *Record,
    pub var pipe: usize = 0;
    pub var bindings: [15]View = @splat(.{});
    pub var data: [32]u8 = @splat(0);
    pub var data_index: usize = 0;
    pub fn setPipeline(_: ComputeEncoder, p: Pipeline) void {
        pipe = p.id;
    }
    pub fn setBuffer(_: ComputeEncoder, b: Buffer, offset: usize, i: usize) void {
        std.debug.assert(offset <= b.length());
        bindings[i] = .{ .offset = offset, .length = b.length(), .ptr = @intFromPtr(b.bytes.ptr) };
    }
    pub fn setBytes(_: ComputeEncoder, bytes: []const u8, i: usize) void {
        data = @splat(0);
        @memcpy(data[0..bytes.len], bytes);
        data_index = i;
    }
    fn add(e: ComputeEncoder, grid: Size, threads: Size, offset: ?usize) void {
        e.record.passes[e.record.count] = .{ .pipe = pipe, .grid = grid, .threads = threads, .bindings = bindings, .data = data, .data_index = data_index, .indirect_offset = offset, .barrier = e.record.barriers };
        e.record.count += 1;
    }
    pub fn dispatchGroups(e: ComputeEncoder, grid: Size, threads: Size) void {
        e.add(grid, threads, null);
    }
    pub fn dispatchThreads(e: ComputeEncoder, grid: Size, threads: Size) void {
        e.add(grid, threads, null);
    }
    pub fn dispatchIndirect(e: ComputeEncoder, b: Buffer, at: usize, threads: Size) void {
        std.debug.assert(at + 12 <= b.length());
        e.add(.{}, threads, at);
    }
    pub fn barrier(e: ComputeEncoder) void {
        e.record.barriers += 1;
    }
};
pub const Session = struct {
    record: *Record,
    pub fn encoder(s: *Session) !ComputeEncoder {
        return .{ .record = s.record };
    }
};
