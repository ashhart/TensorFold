//! Counting fake Metal module with fixed-table liveness tracking for EXL3 NAX and FITQ 2.0 ownership tests.
const std = @import("std");

const max_libs: usize = 64;
const max_pipes: usize = 256;
const max_bufs: usize = 64;
const max_maps: usize = 64;

const BufSlot = struct {
    alive: bool = false,
    storage: ?[]u8 = null,
    ptr: [*]u8 = undefined,
    len: usize = 0,
};

const MapSlot = struct {
    alive: bool = false,
    mem: []u8 = &.{},
};

var lib_alive: [max_libs]bool = @splat(false);
var pipe_alive: [max_pipes]bool = @splat(false);
var buf_slots: [max_bufs]BufSlot = @splat(.{});
var map_slots: [max_maps]MapSlot = @splat(.{});
var next_lib_slot: usize = 0;
var next_pipe_slot: usize = 0;
var next_buf_slot: usize = 0;
var next_map_slot: usize = 0;

pub var live_libs: usize = 0;
pub var live_pipes: usize = 0;
pub var live_bufs: usize = 0;
pub var live_maps: usize = 0;
pub var double_frees: usize = 0;
pub var lib_calls: usize = 0;
pub var pipe_calls: usize = 0;
pub var opt_calls: usize = 0;
pub var buf_calls: usize = 0;
pub var nocopy_calls: usize = 0;
pub var map_calls: usize = 0;
pub var fail_lib_at: ?usize = null;
pub var fail_pipe_at: ?usize = null;
pub var fail_opt_at: ?usize = null;
pub var narrow_pipe_at: ?usize = null;
pub var narrow_opt_at: ?usize = null;
pub var narrow_threads: usize = 64;
pub var fail_buf_at: ?usize = null;
pub var fail_nocopy_at: ?usize = null;
pub var fail_map_at: ?usize = null;
pub var has_tensor_units: bool = true;

pub fn reset(tensor_units: bool) void {
    lib_alive = @splat(false);
    pipe_alive = @splat(false);
    buf_slots = @splat(.{});
    map_slots = @splat(.{});
    next_lib_slot = 0;
    next_pipe_slot = 0;
    next_buf_slot = 0;
    next_map_slot = 0;
    live_libs = 0;
    live_pipes = 0;
    live_bufs = 0;
    live_maps = 0;
    double_frees = 0;
    lib_calls = 0;
    pipe_calls = 0;
    opt_calls = 0;
    buf_calls = 0;
    nocopy_calls = 0;
    map_calls = 0;
    fail_lib_at = null;
    fail_pipe_at = null;
    fail_opt_at = null;
    narrow_pipe_at = null;
    narrow_opt_at = null;
    narrow_threads = 64;
    fail_buf_at = null;
    fail_nocopy_at = null;
    fail_map_at = null;
    has_tensor_units = tensor_units;
}

pub const ResourceOptions = struct {
    pub const shared: u32 = 1;
    pub const untracked: u32 = 2;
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

pub const Device = struct {
    pub fn init() !Device {
        return .{};
    }

    pub fn deinit(_: Device) void {}

    pub fn tensorUnits(_: Device) bool {
        return has_tensor_units;
    }

    pub fn buffer(_: Device, len: usize, _: u32) !Buffer {
        const idx = buf_calls;
        buf_calls += 1;
        if (fail_buf_at == idx) return error.MetalBufferFailed;
        return Buffer.createOwned(len);
    }

    pub fn bufferNoCopy(_: Device, ptr: [*]u8, len: usize, _: u32) !Buffer {
        const idx = nocopy_calls;
        nocopy_calls += 1;
        if (fail_nocopy_at == idx) return error.MetalNoCopyFailed;
        return Buffer.createNoCopy(ptr, len);
    }
};

pub const Buffer = struct {
    slot: usize,

    fn createOwned(len: usize) !Buffer {
        std.debug.assert(next_buf_slot < max_bufs);
        const mem = try std.testing.allocator.alloc(u8, @max(len, 16));
        const slot = next_buf_slot;
        next_buf_slot += 1;
        buf_slots[slot] = .{ .alive = true, .storage = mem, .ptr = mem.ptr, .len = len };
        live_bufs += 1;
        return .{ .slot = slot };
    }

    fn createNoCopy(ptr: [*]u8, len: usize) !Buffer {
        std.debug.assert(next_buf_slot < max_bufs);
        const slot = next_buf_slot;
        next_buf_slot += 1;
        buf_slots[slot] = .{ .alive = true, .storage = null, .ptr = ptr, .len = len };
        live_bufs += 1;
        return .{ .slot = slot };
    }

    pub fn contents(b: Buffer) [*]u8 {
        return buf_slots[b.slot].ptr;
    }

    pub fn gpuAddress(b: Buffer) u64 {
        return @intFromPtr(buf_slots[b.slot].ptr);
    }

    pub fn length(b: Buffer) usize {
        return buf_slots[b.slot].len;
    }

    pub fn deinit(b: Buffer) void {
        if (b.slot >= max_bufs or !buf_slots[b.slot].alive) {
            double_frees += 1;
            return;
        }
        buf_slots[b.slot].alive = false;
        if (buf_slots[b.slot].storage) |mem| {
            std.testing.allocator.free(mem);
            buf_slots[b.slot].storage = null;
        }
        live_bufs -= 1;
    }
};

pub const MappedFile = struct {
    bytes: []u8,
    slot: usize,

    pub fn open(_: [*:0]const u8) !MappedFile {
        const idx = map_calls;
        map_calls += 1;
        if (fail_map_at == idx) return error.MappedFileFailed;
        std.debug.assert(next_map_slot < max_maps);
        const mem = try std.testing.allocator.alloc(u8, 64);
        const slot = next_map_slot;
        next_map_slot += 1;
        map_slots[slot] = .{ .alive = true, .mem = mem };
        live_maps += 1;
        return .{ .bytes = mem, .slot = slot };
    }

    pub fn deinit(m: MappedFile) void {
        if (m.slot >= max_maps or !map_slots[m.slot].alive) {
            double_frees += 1;
            return;
        }
        map_slots[m.slot].alive = false;
        std.testing.allocator.free(map_slots[m.slot].mem);
        map_slots[m.slot].mem = &.{};
        live_maps -= 1;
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
    threads: usize,

    fn allocPipe(threads: usize) Pipeline {
        std.debug.assert(next_pipe_slot < max_pipes);
        const slot = next_pipe_slot;
        next_pipe_slot += 1;
        pipe_alive[slot] = true;
        live_pipes += 1;
        return .{ .slot = slot, .threads = threads };
    }

    pub fn init(_: Device, _: Library, _: []const u8, _: bool) !Pipeline {
        const idx = pipe_calls;
        pipe_calls += 1;
        if (fail_pipe_at == idx) return error.PipelineFailed;
        return allocPipe(if (narrow_pipe_at == idx) narrow_threads else 1024);
    }

    pub fn initOptional(_: Device, _: Library, _: []const u8, _: bool) !Pipeline {
        const idx = opt_calls;
        opt_calls += 1;
        if (fail_opt_at == idx) return error.PipelineMissing;
        return allocPipe(if (narrow_opt_at == idx) narrow_threads else 1024);
    }

    pub fn maxThreads(p: Pipeline) usize {
        return p.threads;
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
