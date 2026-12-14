//! Dense rows nvcc 13.0.88 five-SM records (13.2-13.4 pending); cuda_135 holds nvcc 13.5.37 usage.
const std = @import("std");
const registry = @import("registry.zig");
const limits = @import("limits.zig");

fn record(comptime symbol: []const u8, comptime image: []const u8, regs: [limits.sms.len]u32) registry.CudaRecord {
    var usage: [limits.sms.len]limits.Usage = undefined;
    for (&usage, regs) |*u, r| u.* = .{ .regs = r, .static = 0, .bound = 256, .local = 0 };
    return .{
        .launch = .{ .name = "dense rows " ++ symbol, .symbol = symbol, .image = image, .threads = 256 },
        .usage = usage,
        .later_pending = true,
    };
}

/// Measured by nvcc 13.0.88 on sm_80/86/89/120/121 (c2_32 frame stack 8/8/8/0/0 bytes; cubin Usage.local = 0).
pub const records = blk: {
    var out: [16]registry.CudaRecord = undefined;
    var at = 0;
    const table = .{
        .{ "c4_1", [5]u32{ 63, 64, 64, 64, 64 }, [5]u32{ 63, 64, 64, 69, 69 } },
        .{ "c4_4", [5]u32{ 80, 80, 80, 84, 84 }, [5]u32{ 80, 80, 80, 84, 84 } },
        .{ "c4_16", [5]u32{ 128, 128, 128, 127, 127 }, [5]u32{ 128, 128, 128, 127, 127 } },
        .{ "c2_32", [5]u32{ 128, 128, 128, 128, 128 }, [5]u32{ 128, 128, 128, 128, 128 } },
    };
    for (table) |row| {
        const suffix, const unscaled_regs, const scaled_regs = row;
        for (.{ .{ "", unscaled_regs }, .{ "scaled_", scaled_regs } }) |pair| {
            const scaled, const regs = pair;
            out[at] = record("tf_dense_rows_" ++ scaled ++ suffix, "dense_rows", regs);
            at += 1;
            out[at] = record("tf_ctl_dense_rows_" ++ scaled ++ suffix, "contract_controls", regs);
            at += 1;
        }
    }
    break :blk out;
};
/// Measured by nvcc 13.5.37 on sm_80/86/89/120/121; selected from 13.5 as the newest measured set at or below nvcc.
pub const cuda_135 = blk: {
    var out: [20]registry.Override = undefined;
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
            for (.{ "tf_dense_rows_", "tf_ctl_dense_rows_" }) |stem| {
                var usage: [5]limits.Usage = undefined;
                for (&usage, regs, local) |*u, r, l| u.* = .{ .regs = r, .static = 0, .bound = 256, .local = l };
                out[at] = .{ .name = "dense rows " ++ stem ++ middle ++ suffix, .usage = usage };
                at += 1;
            }
        }
    }
    for (.{
        .{ "tf_dense_rows_scaled_1", [5]u32{ 30, 40, 40, 38, 38 } },
        .{ "tf_dense_rows_scaled_4", [5]u32{ 38, 38, 38, 40, 40 } },
        .{ "tf_dense_rows_scaled_16", [5]u32{ 79, 79, 79, 96, 96 } },
        .{ "tf_dense_rows_scaled_32", [5]u32{ 127, 127, 127, 180, 180 } },
    }) |row| {
        const name, const regs = row;
        var usage: [5]limits.Usage = undefined;
        for (&usage, regs) |*u, r| u.* = .{ .regs = r, .static = 0, .bound = 256 };
        out[at] = .{ .name = "dense rows " ++ name, .usage = usage };
        at += 1;
    }
    break :blk out;
};
