//! Gate 5's records of NemoChonk's own kernels (nemochonk/nemochonk.hip), after the other HIP extensions.
const limits = @import("limits.zig");
const Record = @import("hip_records.zig").Record;

/// A 256-thread nemochonk.hip launch, no dynamic LDS: (VGPRs, SGPRs, LDS bytes) on each chip, wave32, no scratch.
fn launch(comptime symbol: []const u8, u: [limits.rdna.len][3]u32) Record {
    var usage: [limits.rdna.len]limits.HipUsage = undefined;
    for (&usage, u) |*x, v| x.* = .{ .vgprs = v[0], .sgprs = v[1], .lds = v[2], .bound = 256 };
    return .{ .launch = .{ .name = "nemochonk " ++ symbol, .symbol = symbol, .image = "nemochonk", .threads = 256 }, .usage = usage };
}

pub const records = [_]Record{
    launch("tf_nc_wide_read", .{ .{ 8, 17, 0 }, .{ 8, 18, 0 }, .{ 8, 17, 0 }, .{ 8, 20, 0 } }),
    launch("tf_nc_wide_write", .{ .{ 6, 20, 0 }, .{ 7, 19, 0 }, .{ 6, 20, 0 }, .{ 6, 20, 0 } }),
    launch("tf_nc_relu2", .{ .{ 10, 9, 0 }, .{ 10, 18, 0 }, .{ 10, 9, 0 }, .{ 10, 9, 0 } }),
    launch("tf_nc_route", .{ .{ 30, 25, 10304 }, .{ 30, 30, 10304 }, .{ 30, 25, 10304 }, .{ 30, 26, 10304 } }),
};
