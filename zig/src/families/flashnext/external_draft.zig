//! Completed Flash Next layer outputs for an external drafter and the target's accepted-row boundary.
const std = @import("std");
const mtl = @import("metal");
const Buf = @import("replay.zig").Buf;

pub fn loadPipeline(device: mtl.Device) !mtl.Pipeline {
    const lib = try mtl.Library.fromSource(device, @import("kernel_sources").glm_glue, mtl.CompileOptions.mlx());
    defer lib.deinit();
    return mtl.Pipeline.init(device, lib, "glm_tap_mean_ring", false);
}

pub const Draft = struct {
    ctx: *anyopaque,
    depth: usize,
    begin: *const fn (*anyopaque, usize) anyerror!Taps,
    decode: *const fn (*anyopaque, usize) Taps,
    propose: *const fn (*anyopaque, u32, []u32) anyerror!void,
    keep: *const fn (*anyopaque, u32) anyerror!void,
};

pub const Taps = struct {
    pipe: mtl.Pipeline,
    buffer: mtl.Buffer,
    layers: []const u32,
    hidden: u32,
    window: u32,
    first: usize = 0,

    const Args = extern struct {
        hidden: u32,
        rows: u32,
        skip: u32,
        pos: u32,
        window: u32,
        plane_off: u32,
        ring_stride: u32,
    };

    pub fn capture(t: Taps, enc: mtl.ComputeEncoder, serial: bool, layer: usize, x: Buf, pos: usize, rows: usize) void {
        const skip = t.first -| pos;
        if (skip >= rows) return;
        const plane = std.mem.indexOfScalar(u32, t.layers, @intCast(layer)) orelse return;
        const args: Args = .{
            .hidden = t.hidden,
            .rows = @intCast(rows - skip),
            .skip = @intCast(skip),
            .pos = @intCast(pos),
            .window = t.window,
            .plane_off = @as(u32, @intCast(plane)) * t.hidden,
            .ring_stride = @as(u32, @intCast(t.layers.len)) * t.hidden,
        };
        enc.setPipeline(t.pipe);
        enc.setBuffer(x.b, x.off, 0);
        enc.setBuffer(t.buffer, 0, 1);
        enc.setValue(args, 2);
        enc.dispatchThreads(mtl.Size.of(t.hidden, args.rows, 1), mtl.Size.of(256, 1, 1));
        if (!serial) enc.barrier();
    }
};
