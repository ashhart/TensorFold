//! Gate 5's records of the 64-row prompt attention tiles (prefill.hip's tf_fa_wide_* and tf_fa_paged_*).
const limits = @import("limits.zig");
const Record = @import("hip_records.zig").Record;

const U = limits.HipUsage;

/// The 64-row prompt attention tile (prefill.hip), flat or over pages, at 256 threads and no dynamic LDS.
fn promptTile(comptime symbol: []const u8, usage: [limits.rdna.len]U) Record {
    const name = "prompt attention " ++ symbol;
    return .{ .launch = .{ .name = name, .symbol = symbol, .image = "prefill", .threads = 256 }, .usage = usage };
}

// Fresh hipcc usage is pending after the nonfinite fallback; VGPRs = 0 is unmeasured, served = false is unlaunched.
pub const records = [8]Record{
    promptTile("tf_fa_wide_f16", .{
        .{ .vgprs = 0 },
        .{ .vgprs = 0 },
        .{ .vgprs = 0 },
        .{ .vgprs = 0 },
    }),
    promptTile("tf_fa_wide_bf16", .{
        .{ .vgprs = 0 },
        .{ .vgprs = 0 },
        .{ .vgprs = 0 },
        .{ .vgprs = 0 },
    }),
    promptTile("tf_fa_paged_f16", .{
        .{ .vgprs = 0 },
        .{ .vgprs = 0 },
        .{ .vgprs = 0 },
        .{ .vgprs = 0 },
    }),
    promptTile("tf_fa_paged_bf16", .{
        .{ .vgprs = 0 },
        .{ .vgprs = 0 },
        .{ .vgprs = 0 },
        .{ .vgprs = 0 },
    }),
    promptTile("tf_fa_wide_edge_f16", .{
        .{ .vgprs = 0 },
        .{ .vgprs = 0 },
        .{ .vgprs = 0, .served = false },
        .{ .vgprs = 0 },
    }),
    promptTile("tf_fa_wide_edge_bf16", .{
        .{ .vgprs = 0 },
        .{ .vgprs = 0 },
        .{ .vgprs = 0, .served = false },
        .{ .vgprs = 0 },
    }),
    promptTile("tf_fa_paged_edge_f16", .{
        .{ .vgprs = 0 },
        .{ .vgprs = 0 },
        .{ .vgprs = 0, .served = false },
        .{ .vgprs = 0 },
    }),
    promptTile("tf_fa_paged_edge_bf16", .{
        .{ .vgprs = 0 },
        .{ .vgprs = 0 },
        .{ .vgprs = 0, .served = false },
        .{ .vgprs = 0 },
    }),
};
