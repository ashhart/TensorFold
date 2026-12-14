//! No stage ring on this target (its sockets do not build): TF_STAGE_* is refused by name, the lanes run as before.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const be = @import("lanes").backend;
const E = @import("cuda_engine.zig");

pub const Ask = @import("stage").served.Ask;
pub const Fit = @import("cuda_host_embed.zig").Fit;
pub const explain = @import("stage").served.explain;

pub const Ring = struct {
    pub fn deinit(_: *Ring, _: std.mem.Allocator) void {}
};

pub const Start = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    ctx: *const cuda.Context,
    dir: []const u8,
    kv8: bool,
    fit: Fit,
    lanes: u32,
    context: u32,
    loops: ?u32 = null,
    variant: ?[]const u8 = null,
    bound: ?*const core.checkpoint_identity.Bound = null,
    e: ?*E.Engine = null,
    ring: ?*Ring = null,

    pub fn lead(_: *Start, _: Ask) !void {
        return error.StageRingUnsupported;
    }

    pub fn follow(_: *Start, _: Ask) !void {
        return error.StageRingUnsupported;
    }
};

pub fn wanted() bool {
    return @import("sys").environment.rawText("TF_STAGE_RANK") != null;
}

pub fn kvPages() bool {
    return false;
}

pub fn forward(self: anytype, cache: anytype, rows: usize, images: anytype, undo: bool, ids: []const u32, keep: E.Keep) !void {
    return self.e.forward(&.{.{ .cache = cache, .rows = rows, .images = images, .undo = undo }}, ids, keep);
}

pub fn verify(_: anytype, _: *Ring, _: []const be.Window, _: []be.Verified) !void {
    return error.StageRingUnsupported;
}

pub fn kept(_: anytype, _: []const be.Window, _: []const []const u32, _: bool) !void {}

pub fn reserve(_: anytype, _: *Ring, _: u32) !void {
    return error.StageRingUnsupported;
}

pub fn healthy(_: anytype) bool {
    return true;
}

pub fn open(_: *Ring) !*E.Cache {
    return error.StageRingUnsupported;
}

pub fn close(_: *Ring, _: *E.Cache) void {}

pub fn keptRows(_: *Ring, _: *E.Cache, _: u32) !void {
    return error.StageRingUnsupported;
}

pub fn slots(_: *const Ring) u32 {
    return 0;
}
