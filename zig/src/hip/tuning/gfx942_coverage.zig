//! Mandatory portable choices cannot disappear behind the registry's family-only verifier.
const std = @import("std");
const registry = @import("core").registry;
const tuning = @import("tuning.zig");
const affine = @import("../launches/affine.zig");
const entries = @import("../launches/mlx_entries.zig");

pub fn require(r: anytype) error{MissingPortableChoice}!void {
    for ([_]bool{ false, true }) |stream| for ([_]bool{ false, true }) |gemm| {
        const env: registry.Env = .{ .bf16 = true, .matrix = false, .matrix_item = false, .matrix_on = false, .stream_on = stream, .gemm_on = gemm };
        for (registry.widths) |bits| for ([_]u16{ 32, 64, 128 }) |group| {
            for ([_]u32{ 1, 2, 3, 7, 8, 9, 16, 17, 31, 32, 33, 64, 128, 257 }) |m| {
                for ([_]registry.Op{ .project, .group, .routed, .routed_act }) |op| {
                    for ([_]registry.Path{ .decode, .prefill }) |path| {
                        if ((op == .group or op == .routed_act) and (!stream or path == .prefill)) continue;
                        const routed = op == .routed or op == .routed_act;
                        const shape: registry.Shape = .{ .m = m, .n = 128, .k = 4096, .bits = bits, .group = group, .fp16 = false, .tables = .bf16, .items = if (routed) 64 else 0, .pairs = op == .routed_act, .round = path == .decode and op == .project };
                        _ = r.select(env, .mlx, op, path, shape) orelse return error.MissingPortableChoice;
                    }
                }
            }
        };
    };
}

test "gfx942 portable choices cover supported operations and refuse empty or incomplete tables" {
    const full = affine.Registry.init(&tuning.gfx942, &entries.all);
    try require(&full);
    try full.verify(entries.envOn("gfx942", true, true, false), .mlx);
    const empty: tuning.Table = .{ .gfx = "gfx942", .rows = &.{} };
    const none = affine.Registry.init(&empty, &entries.all);
    try std.testing.expectError(error.MissingPortableChoice, require(&none));
    for ([_][]const u8{ "mlx.project.decode.block", "mlx.routed.prefill.block" }) |drop| {
        var rows: [registry.max_entries]tuning.Row = undefined;
        var used: usize = 0;
        for (tuning.gfx942.rows) |row| if (!std.mem.eql(u8, drop, row.id)) {
            rows[used] = row;
            used += 1;
        };
        const incomplete: tuning.Table = .{ .gfx = "gfx942", .rows = rows[0..used] };
        const missing = affine.Registry.init(&incomplete, &entries.all);
        try std.testing.expectError(error.MissingPortableChoice, require(&missing));
    }
}

test "gfx942 routed tuning bounds actual item and pair counts, including both boundary sides" {
    const full = affine.Registry.init(&tuning.gfx942, &entries.all);
    const env = entries.envOn("gfx942", true, true, false);
    for ([_]struct { u32, u32, []const u8 }{
        .{ 1024, 4096, "kp3" },  .{ 1025, 4100, "kp1" },
        .{ 1024, 4097, "kp1" },  .{ 1024, 6144, "kp1" },
        .{ 1024, 6145, "gemm" },
    }) |case| {
        const shape: registry.Shape = .{ .m = 8, .n = 1024, .k = 2048, .bits = 4, .group = 64, .fp16 = false, .items = case[0], .plan_pairs = case[1] };
        const pick = full.select(env, .mlx, .routed, .prefill, shape) orelse return error.MissingPortableChoice;
        try std.testing.expect(std.mem.endsWith(u8, pick.id, case[2]));
    }
}
