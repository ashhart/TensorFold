//! Column-batched dense-row replacements and controls await five-SM compiler receipts; no counts are inherited.
const std = @import("std");
const registry = @import("registry.zig");

fn record(comptime symbol: []const u8, comptime image: []const u8) registry.CudaRecord {
    return .{
        .launch = .{ .name = "dense rows " ++ symbol, .symbol = symbol, .image = image, .threads = 256 },
        .usage = registry.none,
        .later_pending = true,
    };
}

pub const records = blk: {
    var out: [16]registry.CudaRecord = undefined;
    var at = 0;
    for (.{ 4, 4, 4, 2 }, .{ 1, 4, 16, 32 }) |cols, rt| {
        for (.{ false, true }) |scaled| {
            const middle = if (scaled) "scaled_c" else "c";
            const suffix = std.fmt.comptimePrint("{d}_{d}", .{ cols, rt });
            out[at] = record("tf_dense_rows_" ++ middle ++ suffix, "dense_rows");
            at += 1;
            out[at] = record("tf_ctl_dense_rows_" ++ middle ++ suffix, "contract_controls");
            at += 1;
        }
    }
    break :blk out;
};
