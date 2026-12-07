//! The HIP prompt-attention launches gate 5 checks on every RDNA chip we serve.
const std = @import("std");
const limits = @import("limits.zig");
const Record = @import("hip_records.zig").Record;

const U = limits.HipUsage;

fn promptTile(comptime symbol: []const u8, usage: [limits.rdna.len]U) Record {
    const name = std.fmt.comptimePrint("prompt attention {s}", .{symbol});
    return .{ .launch = .{ .name = name, .symbol = symbol, .image = "prefill", .threads = 256 }, .usage = usage };
}

pub const records = [8]Record{
    promptTile("tf_fa_wide_f16", .{
        .{ .vgprs = 254, .sgprs = 65, .lds = 40960, .private = 456, .bound = 256, .wave = 32 },
        .{ .vgprs = 248, .sgprs = 61, .lds = 40960, .private = 400, .bound = 256, .wave = 32 },
        .{ .vgprs = 256, .sgprs = 61, .lds = 40960, .private = 520, .bound = 256, .wave = 32 },
        .{ .vgprs = 248, .sgprs = 61, .lds = 40960, .private = 408, .bound = 256, .wave = 32 },
    }),
    promptTile("tf_fa_wide_bf16", .{
        .{ .vgprs = 253, .sgprs = 65, .lds = 40960, .private = 456, .bound = 256, .wave = 32 },
        .{ .vgprs = 248, .sgprs = 61, .lds = 40960, .private = 408, .bound = 256, .wave = 32 },
        .{ .vgprs = 256, .sgprs = 61, .lds = 40960, .private = 512, .bound = 256, .wave = 32 },
        .{ .vgprs = 248, .sgprs = 61, .lds = 40960, .private = 408, .bound = 256, .wave = 32 },
    }),
    promptTile("tf_fa_paged_f16", .{
        .{ .vgprs = 246, .sgprs = 78, .lds = 40960, .private = 16, .bound = 256, .wave = 32 },
        .{ .vgprs = 234, .sgprs = 74, .lds = 40960, .private = 16, .bound = 256, .wave = 32 },
        .{ .vgprs = 256, .sgprs = 74, .lds = 40960, .private = 64, .bound = 256, .wave = 32 },
        .{ .vgprs = 234, .sgprs = 74, .lds = 40960, .private = 16, .bound = 256, .wave = 32 },
    }),
    promptTile("tf_fa_paged_bf16", .{
        .{ .vgprs = 256, .sgprs = 78, .lds = 40960, .private = 16, .bound = 256, .wave = 32 },
        .{ .vgprs = 234, .sgprs = 74, .lds = 40960, .private = 16, .bound = 256, .wave = 32 },
        .{ .vgprs = 256, .sgprs = 74, .lds = 40960, .private = 64, .bound = 256, .wave = 32 },
        .{ .vgprs = 234, .sgprs = 74, .lds = 40960, .private = 16, .bound = 256, .wave = 32 },
    }),
    promptTile("tf_fa_wide_edge_f16", .{
        .{ .vgprs = 254, .sgprs = 65, .lds = 41216, .private = 456, .bound = 256, .wave = 32 },
        .{ .vgprs = 256, .sgprs = 61, .lds = 41216, .private = 504, .bound = 256, .wave = 32 },
        .{ .vgprs = 0, .served = false },
        .{ .vgprs = 256, .sgprs = 61, .lds = 41216, .private = 504, .bound = 256, .wave = 32 },
    }),
    promptTile("tf_fa_wide_edge_bf16", .{
        .{ .vgprs = 253, .sgprs = 65, .lds = 41216, .private = 512, .bound = 256, .wave = 32 },
        .{ .vgprs = 256, .sgprs = 61, .lds = 41216, .private = 504, .bound = 256, .wave = 32 },
        .{ .vgprs = 0, .served = false },
        .{ .vgprs = 256, .sgprs = 61, .lds = 41216, .private = 504, .bound = 256, .wave = 32 },
    }),
    promptTile("tf_fa_paged_edge_f16", .{
        .{ .vgprs = 247, .sgprs = 78, .lds = 41216, .private = 16, .bound = 256, .wave = 32 },
        .{ .vgprs = 256, .sgprs = 74, .lds = 41216, .private = 56, .bound = 256, .wave = 32 },
        .{ .vgprs = 0, .served = false },
        .{ .vgprs = 256, .sgprs = 74, .lds = 41216, .private = 56, .bound = 256, .wave = 32 },
    }),
    promptTile("tf_fa_paged_edge_bf16", .{
        .{ .vgprs = 256, .sgprs = 78, .lds = 41216, .private = 352, .bound = 256, .wave = 32 },
        .{ .vgprs = 256, .sgprs = 74, .lds = 41216, .private = 56, .bound = 256, .wave = 32 },
        .{ .vgprs = 0, .served = false },
        .{ .vgprs = 256, .sgprs = 74, .lds = 41216, .private = 56, .bound = 256, .wave = 32 },
    }),
};
