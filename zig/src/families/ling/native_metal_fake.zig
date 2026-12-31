//! Counting fake Metal module with fixed-table liveness tracking for host pipeline ownership tests.
const std = @import("std");

const max_libs: usize = 64;
const max_pipes: usize = 256;

var lib_alive: [max_libs]bool = @splat(false);
var pipe_alive: [max_pipes]bool = @splat(false);
var next_lib_slot: usize = 0;
var next_pipe_slot: usize = 0;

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
/// When set, `Device.buffer` hands out counted scratch buffers instead of failing.
pub var buffers_ok: bool = false;
pub var live_buffers: usize = 0;

pub fn reset(tensor_units: bool) void {
    lib_alive = @splat(false);
    pipe_alive = @splat(false);
    next_lib_slot = 0;
    next_pipe_slot = 0;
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
    buffers_ok = false;
    live_buffers = 0;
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

pub const ResourceOptions = struct {
    pub const shared: u32 = 1;
    pub const untracked: u32 = 2;
    pub const private: u32 = 4;
};

pub const ResourceUsage = struct {
    pub const read: u32 = 1;
    pub const write: u32 = 2;
};

pub const CompileOptions = struct {
    pub fn mlx() CompileOptions {
        return .{};
    }
};

pub const Size = struct {
    width: usize = 1,
    height: usize = 1,
    depth: usize = 1,

    pub fn of(w: usize, h: usize, d: usize) Size {
        return .{ .width = w, .height = h, .depth = d };
    }
};

pub const ComputeEncoder = struct {};

pub const MappedFile = struct {
    bytes: []u8 = &.{},
    pub fn open(_: [*:0]const u8) !MappedFile {
        return error.Unsupported;
    }
    pub fn deinit(_: MappedFile) void {}
};

pub const Device = struct {
    pub fn init() !Device {
        return error.Unsupported;
    }
    pub fn deinit(_: Device) void {}
    pub fn tensorUnits(_: Device) bool {
        return has_tensor_units;
    }
    pub fn buffer(_: Device, _: usize, _: u32) !Buffer {
        if (!buffers_ok) return error.Unsupported;
        live_buffers += 1;
        return .{};
    }
    pub fn bufferNoCopy(_: Device, _: [*]u8, _: usize, _: u32) !Buffer {
        return error.Unsupported;
    }
};

pub const Buffer = struct {
    pub fn contents(_: Buffer) [*]u8 {
        return undefined;
    }
    pub fn gpuAddress(_: Buffer) u64 {
        return 0;
    }
    pub fn length(_: Buffer) usize {
        return 0;
    }
    pub fn deinit(_: Buffer) void {
        if (live_buffers == 0) {
            double_frees += 1;
            return;
        }
        live_buffers -= 1;
    }
};

pub const Library = struct {
    slot: usize,

    fn open() !Library {
        const idx = lib_calls;
        lib_calls += 1;
        if (fail_lib_at == idx) return error.LibraryFailed;
        std.debug.assert(next_lib_slot < max_libs);
        const slot = next_lib_slot;
        next_lib_slot += 1;
        lib_alive[slot] = true;
        live_libs += 1;
        return .{ .slot = slot };
    }

    pub fn fromSource(_: Device, _: []const u8, _: CompileOptions) !Library {
        return open();
    }

    pub fn fromSourceNoLog(_: Device, _: []const u8, _: CompileOptions) !Library {
        return open();
    }

    pub fn deinit(l: Library) void {
        if (l.slot >= max_libs or !lib_alive[l.slot]) {
            double_frees += 1;
            return;
        }
        lib_alive[l.slot] = false;
        live_libs -= 1;
    }
};

pub const Pipeline = struct {
    slot: usize,

    fn allocPipe() Pipeline {
        std.debug.assert(next_pipe_slot < max_pipes);
        const slot = next_pipe_slot;
        next_pipe_slot += 1;
        pipe_alive[slot] = true;
        live_pipes += 1;
        return .{ .slot = slot };
    }

    pub fn init(_: Device, _: Library, _: []const u8, _: bool) !Pipeline {
        const idx = pipe_calls;
        pipe_calls += 1;
        if (fail_pipe_at == idx) return error.PipelineFailed;
        return allocPipe();
    }

    pub fn initOptional(_: Device, _: Library, _: []const u8, _: bool) !Pipeline {
        const idx = opt_calls;
        opt_calls += 1;
        if (fail_opt_at == idx) return error.PipelineMissing;
        return allocPipe();
    }

    pub fn maxThreads(_: Pipeline) usize {
        return 1024;
    }

    pub fn deinit(p: Pipeline) void {
        if (p.slot >= max_pipes or !pipe_alive[p.slot]) {
            double_frees += 1;
            return;
        }
        pipe_alive[p.slot] = false;
        live_pipes -= 1;
    }
};
