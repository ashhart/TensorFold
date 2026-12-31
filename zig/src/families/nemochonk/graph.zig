//! Resident NemoChonk model graph: config + exact BF16 dense buffers + native MXFP4 expert tables.
const std = @import("std");
const mtl = @import("metal");
const config = @import("config.zig");
const store = @import("store.zig");
const weights = @import("weights.zig");

pub const Graph = struct {
    c: config.Config,
    model: weights.Model,

    pub fn load(
        gpa: std.mem.Allocator,
        io: std.Io,
        dir: []const u8,
        device: mtl.Device,
        queue: mtl.Queue,
        src: store.Source,
        opts: weights.LoadOptions,
    ) !Graph {
        const c = try config.Config.loadFromDir(gpa, io, dir);
        var o = opts;
        o.dir = dir;
        o.io = io;
        const model = try weights.Model.load(gpa, device, queue, c, src, o);
        return .{ .c = c, .model = model };
    }

    pub fn loadFitq2(
        gpa: std.mem.Allocator,
        io: std.Io,
        dir: []const u8,
        device: mtl.Device,
        queue: mtl.Queue,
        lib: mtl.Library,
        opts: weights.LoadOptions,
    ) !Graph {
        const c = try config.Config.loadFromDir(gpa, io, dir);
        var o = opts;
        o.dir = dir;
        o.io = io;
        const model = try @import("weights_fitq2.zig").load(gpa, io, dir, device, queue, lib, c, o);
        return .{ .c = c, .model = model };
    }

    pub fn buffers(g: *const Graph, out: *std.ArrayList(mtl.Buffer), a: std.mem.Allocator) !void {
        try g.model.buffers(out, a);
    }

    pub fn deinit(g: *Graph) void {
        g.model.deinit();
    }
};
