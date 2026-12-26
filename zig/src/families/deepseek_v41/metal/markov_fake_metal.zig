//! The Metal calls markov.zig's encoders make, recorded: each launch's kernel, bindings, constants and barriers.
const std = @import("std");

pub const Buffer = struct { id: usize };
pub const Pipeline = struct { name: []const u8 };

pub const Size = struct {
    width: usize,
    height: usize = 1,
    depth: usize = 1,

    pub fn of(w: usize, h: usize, d: usize) Size {
        return .{ .width = w, .height = h, .depth = d };
    }
};

/// A launch: its kernel, the buffers bound since its `setPipeline`, its constants, grid, and barriers before it.
pub const Entry = struct { pipeline: []const u8, buffers: [12]usize, args: [32]u8, groups: Size, threads: Size, barriers: usize };

/// Every launch since `reset`.
pub var log: [96]Entry = undefined;
pub var dispatches: usize = 0;
var barriers: usize = 0;
var pending: Entry = undefined;

pub fn reset() void {
    dispatches = 0;
    barriers = 0;
    pending = .{ .pipeline = "", .buffers = @splat(0), .args = @splat(0), .groups = .of(0, 0, 0), .threads = .of(0, 0, 0), .barriers = 0 };
}

pub const ComputeEncoder = struct {
    pub fn setPipeline(_: ComputeEncoder, p: Pipeline) void {
        pending.pipeline = p.name;
        pending.buffers = @splat(0);
        pending.args = @splat(0);
    }

    pub fn setBuffer(_: ComputeEncoder, b: Buffer, off: usize, index: usize) void {
        pending.buffers[index] = b.id + off;
    }

    pub fn setValue(_: ComputeEncoder, value: anytype, index: usize) void {
        std.debug.assert(index == 0);
        const bytes = std.mem.asBytes(&value);
        @memcpy(pending.args[0..bytes.len], bytes);
    }

    pub fn dispatchGroups(_: ComputeEncoder, groups: Size, threads: Size) void {
        pending.groups = groups;
        pending.threads = threads;
        pending.barriers = barriers;
        log[dispatches] = pending;
        dispatches += 1;
    }

    pub fn barrier(_: ComputeEncoder) void {
        barriers += 1;
    }
};
