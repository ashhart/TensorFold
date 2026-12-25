//! Recording resources for the actual EXL3 core and DeepSeek loaders; no shader arithmetic executes.
const std = @import("std");
pub const State = struct {
    libraries: usize = 0,
    walk_libraries: usize = 0,
    walk_pipes: usize = 0,
    live_libs: usize = 0,
    live_pipes: usize = 0,
    live_buffers: usize = 0,
    poison_walk: bool = false,
    fail_walk: bool = false,
    fail_small_library: bool = false,
    fail_small_pipeline: bool = false,
    fail_pipe: bool = false,
    fail_buffer: bool = false,
    walk_threads: usize = 1024,
    hashes: [8][32]u8 = undefined,
    buffer_attempts: usize = 0,
    fail_buffer_at: ?usize = null,
};
pub var state: State = .{};
pub const objc = struct {
    pub const Pool = struct {
        pub fn push() @This() {
            return .{};
        }
        pub fn pop(_: @This()) void {}
    };
};
pub const ResourceOptions = struct {
    pub const shared: usize = 0;
    pub const private_untracked: usize = 0;
};
pub const CompileOptions = struct {
    pub fn mlx() @This() {
        return .{};
    }
};
pub const Size = struct {
    width: usize,
    height: usize = 1,
    depth: usize = 1,
    pub fn of(w: usize, h: usize, d: usize) @This() {
        return .{ .width = w, .height = h, .depth = d };
    }
};
pub const Device = struct {
    pub fn tensorUnits(_: @This()) bool {
        return false;
    }
    pub fn buffer(_: @This(), bytes: usize, _: usize) !Buffer {
        const at = state.buffer_attempts;
        state.buffer_attempts += 1;
        if (state.fail_buffer or state.fail_buffer_at == at) return error.InjectedBufferFailure;
        const data = try std.testing.allocator.alignedAlloc(u8, .fromByteUnits(16), bytes);
        state.live_buffers += 1;
        return .{ .data = data, .id = @intFromPtr(data.ptr) };
    }
    pub fn queue(_: @This()) !Queue {
        return error.RecordingDeviceHasNoQueue;
    }
    pub fn name(_: @This()) [*:0]const u8 {
        return "recording";
    }
    pub fn generation(_: @This()) u32 {
        return 15;
    }
};
/// No command runs here: a queue is refused, so load's GPU checks compile and can never pass.
pub const Queue = struct {
    pub fn commandBuffer(_: @This()) CommandBuffer {
        return .{};
    }
    pub fn deinit(_: @This()) void {}
};
pub const CommandBuffer = struct {
    pub fn compute(_: @This(), _: enum { serial, concurrent }) ComputeEncoder {
        return .{};
    }
    pub fn commit(_: @This()) void {}
    pub fn wait(_: @This()) void {}
    pub fn status(_: @This()) enum { completed, @"error" } {
        return .@"error";
    }
};
pub const Buffer = struct {
    data: []align(16) u8,
    id: usize,
    pub fn contents(b: @This()) [*]u8 {
        return b.data.ptr;
    }
    pub fn length(b: @This()) usize {
        return b.data.len;
    }
    pub fn gpuAddress(b: @This()) u64 {
        return b.id;
    }
    pub fn slice(b: @This(), comptime T: type, n: usize) []T {
        return @as([*]T, @ptrCast(@alignCast(b.data.ptr)))[0..n];
    }
    pub fn deinit(b: @This()) void {
        state.live_buffers -= 1;
        std.testing.allocator.free(b.data);
    }
};
pub const Library = struct {
    walk: bool,
    pub fn fromSource(_: Device, text: []const u8, _: CompileOptions) !@This() {
        const walk = std.mem.indexOf(u8, text, "tf_exl3_matmul_row_walk") != null;
        if (state.fail_small_library and std.mem.indexOf(u8, text, "TF_EXL3_ROWS(4, 8)") != null) return error.InjectedSmallLibraryFailure;
        std.crypto.hash.sha2.Sha256.hash(text, &state.hashes[state.libraries], .{});
        state.libraries += 1;
        if (walk) {
            state.walk_libraries += 1;
            if (state.poison_walk) return error.WalkLibraryPoison;
            if (state.fail_walk) return error.InjectedWalkLibraryFailure;
        }
        state.live_libs += 1;
        return .{ .walk = walk };
    }
    pub fn fromSourceNoLog(d: Device, text: []const u8, o: CompileOptions) !@This() {
        return fromSource(d, text, o);
    }
    pub fn deinit(_: @This()) void {
        state.live_libs -= 1;
    }
};
pub const Pipeline = struct {
    id: usize,
    threads: usize = 1024,
    pub fn init(_: Device, lib: Library, name: []const u8, _: bool) !@This() {
        const walk = std.mem.indexOf(u8, name, "_walk") != null;
        if (state.fail_small_pipeline and std.mem.eql(u8, name, "tf_exl3_matmul_rows4x8")) return error.InjectedSmallPipelineFailure;
        if (walk) {
            state.walk_pipes += 1;
            if (!lib.walk or state.fail_pipe) return error.InjectedWalkPipelineFailure;
        }
        state.live_pipes += 1;
        return .{ .id = state.live_pipes, .threads = if (walk) state.walk_threads else 1024 };
    }
    pub fn maxThreads(p: @This()) usize {
        return p.threads;
    }
    pub fn simdWidth(_: @This()) usize {
        return 32;
    }
    pub fn deinit(_: @This()) void {
        state.live_pipes -= 1;
    }
};
pub const ComputeEncoder = struct {
    pub fn setPipeline(_: @This(), _: Pipeline) void {}
    pub fn setBuffer(_: @This(), _: Buffer, _: usize, _: usize) void {}
    pub fn setValue(_: @This(), _: anytype, _: usize) void {}
    pub fn dispatchGroups(_: @This(), _: Size, _: Size) void {}
    pub fn dispatchIndirect(_: @This(), _: Buffer, _: usize, _: Size) void {}
    pub fn barrier(_: @This()) void {}
    pub fn end(_: @This()) void {}
};
