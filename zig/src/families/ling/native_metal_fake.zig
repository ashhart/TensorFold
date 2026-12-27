//! Counting fake Metal module for host-side pipeline ownership and partial-failure tests.
const std = @import("std");

pub var live_pools: usize = 0;
pub var live_libs: usize = 0;
pub var live_pipes: usize = 0;
pub var double_frees: usize = 0;
pub var lib_calls: usize = 0;
pub var pipe_calls: usize = 0;
pub var opt_calls: usize = 0;
pub var fail_lib_at: ?usize = null;
pub var fail_pipe_at: ?usize = null;
pub var fail_opt_at: ?usize = null;
pub var has_tensor_units: bool = true;

pub fn reset(tensor_units: bool) void {
    live_pools = 0;
    live_libs = 0;
    live_pipes = 0;
    double_frees = 0;
    lib_calls = 0;
    pipe_calls = 0;
    opt_calls = 0;
    fail_lib_at = null;
    fail_pipe_at = null;
    fail_opt_at = null;
    has_tensor_units = tensor_units;
}

pub const objc = struct {
    pub const Pool = struct {
        pub fn push() Pool {
            live_pools += 1;
            return .{};
        }
        pub fn pop(_: Pool) void {
            if (live_pools == 0) {
                double_frees += 1;
                return;
            }
            live_pools -= 1;
        }
    };
};

pub const CompileOptions = struct {
    pub fn mlx() CompileOptions {
        return .{};
    }
};

pub const Device = struct {
    pub fn tensorUnits(_: Device) bool {
        return has_tensor_units;
    }
};

pub const Buffer = struct {
    pub fn gpuAddress(_: Buffer) u64 {
        return 0;
    }
};

pub const Library = struct {
    alive: *bool,

    fn open() !Library {
        const idx = lib_calls;
        lib_calls += 1;
        if (fail_lib_at == idx) return error.LibraryFailed;
        const alive = try std.testing.allocator.create(bool);
        alive.* = true;
        live_libs += 1;
        return .{ .alive = alive };
    }

    pub fn fromSource(_: Device, _: []const u8, _: CompileOptions) !Library {
        return open();
    }

    pub fn fromSourceNoLog(_: Device, _: []const u8, _: CompileOptions) !Library {
        return open();
    }

    pub fn deinit(l: Library) void {
        if (!l.alive.*) {
            double_frees += 1;
            return;
        }
        l.alive.* = false;
        std.testing.allocator.destroy(l.alive);
        live_libs -= 1;
    }
};

pub const Pipeline = struct {
    alive: *bool,

    pub fn init(_: Device, _: Library, _: []const u8, _: bool) !Pipeline {
        const idx = pipe_calls;
        pipe_calls += 1;
        if (fail_pipe_at == idx) return error.PipelineFailed;
        const alive = try std.testing.allocator.create(bool);
        alive.* = true;
        live_pipes += 1;
        return .{ .alive = alive };
    }

    pub fn initOptional(_: Device, _: Library, _: []const u8, _: bool) !Pipeline {
        const idx = opt_calls;
        opt_calls += 1;
        if (fail_opt_at == idx) return error.PipelineMissing;
        const alive = try std.testing.allocator.create(bool);
        alive.* = true;
        live_pipes += 1;
        return .{ .alive = alive };
    }

    pub fn deinit(p: Pipeline) void {
        if (!p.alive.*) {
            double_frees += 1;
            return;
        }
        p.alive.* = false;
        std.testing.allocator.destroy(p.alive);
        live_pipes -= 1;
    }
};
