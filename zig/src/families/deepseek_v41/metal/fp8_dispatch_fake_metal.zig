//! The Metal calls fp8_nax_dec.zig's loader and encoder make, recorded: each pipeline keeps its kernel name.
const std = @import("std");

pub const Device = struct {};
pub const Buffer = struct { id: usize };

pub const Size = struct {
    width: usize,
    height: usize = 1,
    depth: usize = 1,

    pub fn of(w: usize, h: usize, d: usize) Size {
        return .{ .width = w, .height = h, .depth = d };
    }
};

pub const CompileOptions = struct {
    pub fn mlx() CompileOptions {
        return .{};
    }
};

/// Libraries built, and the source text whose build fails (null: none).
pub var libraries: usize = 0;
pub var fail_text: ?[]const u8 = null;
pub var live: usize = 0;

pub const Library = struct {
    pub fn fromSource(_: Device, text: []const u8, _: CompileOptions) !Library {
        if (fail_text) |t| if (std.mem.eql(u8, t, text)) return error.LibraryFailed;
        libraries += 1;
        return .{};
    }

    pub fn deinit(_: Library) void {
        libraries -= 1;
    }
};

pub const Pipeline = struct {
    name: []const u8,

    pub fn init(_: Device, _: Library, name: []const u8, _: bool) !Pipeline {
        live += 1;
        return .{ .name = name };
    }

    pub fn deinit(_: Pipeline) void {
        live -= 1;
    }
};

pub const Entry = struct { pipeline: []const u8, buffers: [4]usize, args: [48]u8, groups: Size, threads: Size };

/// Every dispatch since `reset`, with the pipeline, buffers and constants bound before it.
pub var log: [8]Entry = undefined;
pub var dispatches: usize = 0;
var pending: Entry = undefined;

pub fn reset() void {
    dispatches = 0;
    pending = .{ .pipeline = "", .buffers = @splat(0), .args = @splat(0), .groups = .of(0, 0, 0), .threads = .of(0, 0, 0) };
}

pub const ComputeEncoder = struct {
    pub fn setPipeline(_: ComputeEncoder, p: Pipeline) void {
        pending.pipeline = p.name;
    }

    pub fn setBuffer(_: ComputeEncoder, b: Buffer, off: usize, index: usize) void {
        pending.buffers[index] = b.id + off;
    }

    pub fn setValue(_: ComputeEncoder, value: anytype, index: usize) void {
        std.debug.assert(index == 4);
        const bytes = std.mem.asBytes(&value);
        @memcpy(pending.args[0..bytes.len], bytes);
    }

    pub fn dispatchGroups(_: ComputeEncoder, groups: Size, threads: Size) void {
        pending.groups = groups;
        pending.threads = threads;
        log[dispatches] = pending;
        dispatches += 1;
    }
};
