//! Column-batched dense-row replacements and controls: nvcc 13.5.37 receipts cover all five SMs; later compilers stay unmeasured.
const std = @import("std");
const registry = @import("registry.zig");

fn record(comptime symbol: []const u8, comptime image: []const u8, comptime regs: [5]u32, comptime local: [5]u32) registry.CudaRecord {
    var usage: @TypeOf(registry.none) = undefined;
    for (&usage, regs, local) |*u, r, l| u.* = .{ .regs = r, .static = 0, .bound = 256, .local = l };
    return .{
        .launch = .{ .name = "dense rows " ++ symbol, .symbol = symbol, .image = image, .threads = 256 },
        .usage = usage,
        .later_pending = true,
    };
}

pub const records = blk: {
    var out: [16]registry.CudaRecord = undefined;
    var at = 0;
    const table = .{
        .{ 4, 1, [5]u32{ 63, 64, 64, 64, 64 }, [5]u32{ 0, 0, 0, 0, 0 } },
        .{ 4, 4, [5]u32{ 80, 80, 80, 80, 80 }, [5]u32{ 0, 0, 0, 0, 0 } },
        .{ 4, 16, [5]u32{ 128, 128, 128, 128, 128 }, [5]u32{ 0, 0, 0, 32, 32 } },
        .{ 2, 32, [5]u32{ 128, 128, 128, 128, 128 }, [5]u32{ 8, 8, 8, 48, 48 } },
    };
    for (table) |row| {
        const cols, const rt, const regs, const local = row;
        for (.{ false, true }) |scaled| {
            const middle = if (scaled) "scaled_c" else "c";
            const suffix = std.fmt.comptimePrint("{d}_{d}", .{ cols, rt });
            out[at] = record("tf_dense_rows_" ++ middle ++ suffix, "dense_rows", regs, local);
            at += 1;
            out[at] = record("tf_ctl_dense_rows_" ++ middle ++ suffix, "contract_controls", regs, local);
            at += 1;
        }
    }
    break :blk out;
};
