//! Gate 5's records of NemoChonk's own kernels (nemochonk/nemochonk.hip), after the other HIP extensions.
const limits = @import("limits.zig");
const Record = @import("hip_records.zig").Record;

/// A `threads`-wide nemochonk.hip launch, no dynamic LDS: (VGPRs, SGPRs, LDS bytes) on each chip, wave32, no scratch.
fn launchAt(comptime symbol: []const u8, comptime threads: u32, u: [limits.rdna.len][3]u32) Record {
    var usage: [limits.rdna.len]limits.HipUsage = undefined;
    for (&usage, u) |*x, v| x.* = .{ .vgprs = v[0], .sgprs = v[1], .lds = v[2], .bound = threads };
    return .{ .launch = .{ .name = "nemochonk " ++ symbol, .symbol = symbol, .image = "nemochonk", .threads = threads }, .usage = usage };
}

fn launch(comptime symbol: []const u8, u: [limits.rdna.len][3]u32) Record {
    return launchAt(symbol, 256, u);
}

pub const records = [_]Record{
    launch("tf_nc_wide_read", .{ .{ 9, 17, 0 }, .{ 9, 18, 0 }, .{ 9, 17, 0 }, .{ 9, 18, 0 } }),
    launch("tf_nc_wide_write", .{ .{ 10, 19, 0 }, .{ 9, 19, 0 }, .{ 9, 19, 0 }, .{ 9, 20, 0 } }),
    launch("tf_nc_relu2", .{ .{ 10, 9, 0 }, .{ 10, 18, 0 }, .{ 10, 9, 0 }, .{ 10, 9, 0 } }),
    launch("tf_nc_route", .{ .{ 30, 25, 10304 }, .{ 30, 30, 10304 }, .{ 30, 25, 10304 }, .{ 30, 26, 10304 } }),
    launchAt("tf_nc_gdp_prep", 128, .{ .{ 27, 48, 512 }, .{ 27, 48, 512 }, .{ 19, 48, 512 }, .{ 18, 46, 512 } }),
    launchAt("tf_nc_gdp_out", 64, .{ .{ 14, 19, 256 }, .{ 14, 19, 256 }, .{ 14, 19, 256 }, .{ 14, 20, 256 } }),
    launch("tf_nc_layernorm", .{ .{ 16, 19, 17408 }, .{ 15, 22, 17408 }, .{ 15, 20, 17408 }, .{ 14, 19, 17408 } }),
    launch("tf_nc_kv_put", .{ .{ 9, 16, 1024 }, .{ 9, 18, 1024 }, .{ 9, 16, 1024 }, .{ 9, 16, 1024 } }),
    launch("tf_nc_index_score", .{ .{ 27, 15, 2064 }, .{ 27, 18, 2064 }, .{ 27, 15, 2064 }, .{ 27, 14, 2064 } }),
    launchAt("tf_nc_select", 1024, .{ .{ 16, 28, 9224 }, .{ 16, 28, 9224 }, .{ 16, 28, 9224 }, .{ 16, 26, 9224 } }),
    launch("tf_nc_attend", .{ .{ 38, 29, 10240 }, .{ 38, 29, 10240 }, .{ 38, 29, 10240 }, .{ 38, 29, 10240 } }),
};
