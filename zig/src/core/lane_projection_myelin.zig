//! A Myelin reg kernel on the lane projection's buffer ABI, with its own schedule and its compiler's error text.
const std = @import("std");
const mtl = @import("metal");
const lane = @import("lane_projection.zig");
const compile = @import("lane_compile.zig");

/// A synthesized reg kernel at `sched`, capacity `l.rows`; `log`, if given, receives a failed compile's message.
pub fn init(a: std.mem.Allocator, device: mtl.Device, l: lane.Layout, text: []const u8, sched: compile.Schedule, log: ?compile.Capture) !lane.Projection {
    if (log) |c| c.len.* = 0;
    try l.validate();
    if (!device.tensorUnits() or !l.reg) return error.TensorUnitsRequired;
    if (sched.row_mult == 0 or sched.tile_mult == 0 or sched.sg_m == 0) return error.InvalidSchedule;
    return compile.projection(a, device, l, text, l.rows, sched, log);
}
