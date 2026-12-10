//! MR acquisition faults exercise the real optional-return loader without a device or shader compiler.
const R = @import("nax_recording.zig");
pub const Buffer = R.Buffer;
pub const Device = R.Device;
pub var pipe_calls: usize = 0;
pub var fail_pipe: ?usize = null;
pub var fail_library: bool = false;
pub var bad_simd: ?usize = null;
pub var charged: usize = 0;
pub const types = struct {
    pub fn languageVersion(_: u32, _: u32) u32 {
        return 31;
    }
};
pub const CompileOptions = struct {
    language: u32 = 0,
    pub fn mlx() @This() {
        return .{};
    }
};
pub const Library = struct {
    pub fn fromSourceNoLog(_: Device, _: []const u8, _: CompileOptions) !@This() {
        if (fail_library and pipe_calls == 9) return error.PlantedLibrary;
        return .{};
    }
    pub fn deinit(_: @This()) void {}
};
pub const Pipeline = struct {
    index: usize,
    pub fn initOptional(_: Device, _: Library, _: []const u8, _: bool) !@This() {
        const at = pipe_calls;
        pipe_calls += 1;
        if (fail_pipe == at) return error.PlantedPipeline;
        R.pipelines += 1;
        return .{ .index = at };
    }
    pub fn maxThreads(_: @This()) usize {
        return 1024;
    }
    pub fn simdWidth(p: @This()) usize {
        return if (bad_simd == p.index) 16 else 32;
    }
    pub fn deinit(_: @This()) void {
        R.pipelines -= 1;
    }
};
pub const ComputeEncoder = struct {
    pub fn dispatchIndirect(_: @This()) void {}
};
pub const Backend = struct {
    device: Device = .{},
    pub fn allocate(b: *@This(), n: usize) !Buffer {
        charged += n;
        return b.device.buffer(n, 0);
    }
};
