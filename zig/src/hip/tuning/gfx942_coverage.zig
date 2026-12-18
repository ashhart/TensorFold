//! Mandatory portable choices cannot disappear behind the registry's family-only verifier.
const std = @import("std");
const registry = @import("core").registry;
const tuning = @import("tuning.zig");
const affine = @import("../launches/affine.zig");
const entries = @import("../launches/mlx_entries.zig");
const dense = @import("../launches/dense.zig");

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

test "gfx942 BF16 project choices take the supported mid-row tier at the measured products" {
    const full = affine.Registry.init(&tuning.gfx942, &entries.all);
    var old_rows: [registry.max_entries]tuning.Row = undefined;
    var used: usize = 0;
    for (tuning.gfx942.rows) |row| if (!std.mem.eql(u8, row.id, "mlx.project.prefill.kp2")) {
        old_rows[used] = row;
        used += 1;
    };
    const old_table: tuning.Table = .{ .gfx = "gfx942", .rows = old_rows[0..used] };
    const before = affine.Registry.init(&old_table, &entries.all);
    const env = entries.envOn("gfx942", true, true, false);
    const products = [_]struct { u32, u32, u8, u16 }{
        .{ 1001, 2112, 4, 64 },  .{ 1024, 2048, 4, 64 },  .{ 2048, 512, 4, 64 },
        .{ 2048, 4096, 4, 64 },  .{ 4096, 2048, 3, 64 },  .{ 4096, 2048, 4, 32 },
        .{ 4096, 2048, 4, 128 }, .{ 4096, 2048, 6, 64 },  .{ 4096, 2048, 8, 64 },
        .{ 4096, 12288, 4, 64 }, .{ 5120, 17408, 4, 64 }, .{ 8192, 2048, 4, 64 },
        .{ 8192, 4096, 4, 64 },  .{ 12288, 4096, 4, 64 }, .{ 12288, 5120, 4, 64 },
        .{ 17408, 5120, 4, 64 }, .{ 24576, 4096, 4, 64 }, .{ 248320, 2048, 4, 64 },
    };
    for (products) |p| for ([_]u32{ 24, 32 }) |m| {
        const shape: registry.Shape = .{ .m = m, .n = p[0], .k = p[1], .bits = p[2], .group = p[3], .fp16 = false, .tables = .bf16 };
        try std.testing.expectEqualStrings("mlx.project.prefill.kp1", before.select(env, .mlx, .project, .prefill, shape).?.id);
        try std.testing.expectEqualStrings("mlx.project.prefill.kp2", full.select(env, .mlx, .project, .prefill, shape).?.id);
    };
    for ([_]u32{ 23, 33, 128 }) |m| {
        const shape: registry.Shape = .{ .m = m, .n = 8192, .k = 2048, .bits = 4, .group = 64, .fp16 = false, .tables = .bf16 };
        try std.testing.expectEqualStrings("mlx.project.prefill.kp1", full.select(env, .mlx, .project, .prefill, shape).?.id);
    }
}

test "gfx942 dense policy takes every supplied winner and keeps nonmatching products and other chips unchanged" {
    const t = std.testing;
    var k: dense.Kernels = .{ .fns = undefined, .silu = undefined, .bf16 = true, .wmma12 = false, .dot2_shapes = tuning.denseDot2Shapes("gfx942") };
    const before: dense.Kernels = .{ .fns = undefined, .silu = undefined, .bf16 = true, .wmma12 = false };
    var rows = std.mem.splitScalar(u8, @embedFile("gfx942_dense_winners.tsv"), '\n');
    var checked: usize = 0;
    var changed: usize = 0;
    while (rows.next()) |line| {
        if (line.len == 0 or line[0] == '#') continue;
        var fields = std.mem.splitScalar(u8, line, '\t');
        const m = try std.fmt.parseInt(c_int, fields.next().?, 10);
        const n = try std.fmt.parseInt(c_int, fields.next().?, 10);
        const kk = try std.fmt.parseInt(c_int, fields.next().?, 10);
        const want = std.meta.stringToEnum(dense.Shape, fields.next().?) orelse return error.UnknownDenseWinner;
        try t.expect(fields.next() == null);
        try t.expectEqual(want, k.selectedShape(.dot2, m, n, kk));
        if (before.selectedShape(.dot2, m, n, kk) != want) changed += 1;
        checked += 1;
    }
    try t.expectEqual(@as(usize, 102), checked);
    try t.expectEqual(@as(usize, 2), changed);
    try t.expectEqual(@as(usize, 2), tuning.denseDot2Shapes("gfx942:sramecc+:xnack-").len);
    for ([_][3]c_int{ .{ 3, 12288, 4096 }, .{ 2, 12288, 8192 }, .{ 2, 12289, 4096 } }) |p|
        try t.expectEqual(before.selectedShape(.dot2, p[0], p[1], p[2]), k.selectedShape(.dot2, p[0], p[1], p[2]));
    for ([_][]const u8{ "gfx1030", "gfx1100", "gfx1151", "gfx1201", "gfx943", "gfx942:", "" }) |chip| {
        k.dot2_shapes = tuning.denseDot2Shapes(chip);
        try t.expectEqual(@as(usize, 0), k.dot2_shapes.len);
        try t.expectEqual(dense.Shape.dot2_dec4, k.selectedShape(.dot2, 2, 12288, 4096));
    }
}
