// Metal acquisition and encode records for host-only tests of the real prefill launchers.
pub var acquisitions: usize = 0;
pub var releases: usize = 0;
pub var fail_at: usize = 0;
pub var commands: usize = 0;
pub var library_releases: usize = 0;
pub var last_grid: Size = .{};
pub fn reset() void {
    acquisitions = 0;
    releases = 0;
    fail_at = 0;
    commands = 0;
    library_releases = 0;
}
pub const objc = struct {
    pub fn osVersion() struct { major: u32 } {
        return .{ .major = 26 };
    }
};
pub const Device = struct {
    units: bool = false,
    pub fn tensorUnits(d: Device) bool {
        return d.units;
    }
};
pub const CompileOptions = struct {
    pub fn mlx() CompileOptions {
        return .{};
    }
};
pub const Library = struct {
    pub fn fromSource(_: Device, _: []const u8, _: CompileOptions) !Library {
        return .{};
    }
    pub fn deinit(_: Library) void {
        library_releases += 1;
    }
};
pub const Pipeline = struct {
    id: usize = 0,
    pub fn init(_: Device, _: Library, _: [:0]const u8, _: bool) !Pipeline {
        acquisitions += 1;
        if (acquisitions == fail_at) return error.PlantedPipelineFailure;
        return .{ .id = acquisitions };
    }
    pub fn initOptional(_: Device, _: Library, _: []const u8, _: bool) !Pipeline {
        acquisitions += 1;
        if (acquisitions == fail_at) return error.PlantedPipelineFailure;
        return .{ .id = acquisitions };
    }
    pub fn deinit(_: Pipeline) void {
        releases += 1;
    }
};
pub const Buffer = struct {
    id: usize,
    bytes: usize,
    pub fn length(b: Buffer) usize {
        return b.bytes;
    }
};
pub const Size = struct {
    x: usize = 0,
    y: usize = 0,
    z: usize = 0,
    pub fn of(x: usize, y: usize, z: usize) Size {
        return .{ .x = x, .y = y, .z = z };
    }
};
pub const ComputeEncoder = struct {
    pub fn setPipeline(_: ComputeEncoder, _: Pipeline) void {
        commands += 1;
    }
    pub fn setBuffer(_: ComputeEncoder, _: Buffer, _: usize, _: usize) void {
        commands += 1;
    }
    pub fn setValue(_: ComputeEncoder, _: anytype, _: usize) void {
        commands += 1;
    }
    pub fn dispatchGroups(_: ComputeEncoder, groups: Size, _: Size) void {
        commands += 1;
        last_grid = groups;
    }
};
