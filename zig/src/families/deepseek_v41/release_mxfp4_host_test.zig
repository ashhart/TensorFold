//! Host-only tests for release MXFP4 dense/grouped launch bounds and grouped decode emission.
const std = @import("std");
const testing = std.testing;
const Config = @import("config.zig").Config;
const block = @import("block.zig");
const rd = @import("release_dense.zig");
const kr = @import("dsv41_kernels").release;

test "DeepSeek MXFP4: release tile SMEM, ProjGrp ABI, and checkProj bounds hold" {
    try testing.expectEqual(@as(usize, 448), @sizeOf(kr.ProjGrp));
    try testing.expectEqual(@as(u32, 38784), kr.tile(.mxfp4, .decode).smem);
    try testing.expectEqual(@as(u32, 38400), kr.tile(.mxfp4, .mid).smem);
    try testing.expectEqual(@as(u32, 76800), kr.tile(.mxfp4, .prompt).smem);
    for ([_]kr.Size{ .decode, .mid, .prompt }) |sz| try testing.expect(kr.tile(.mxfp4, sz).smem <= 101376);

    const ok: kr.Proj = .{ .a = 64, .a_ld = 5120, .sa = 8, .sa_ld = 160, .w = 64, .ws = 8, .y = 64, .y_ld = 2048, .m = 4, .n = 2048, .k = 5120 };
    try kr.checkProj(ok, .mxfp4);
    var bad = ok;
    bad.sa = 0;
    try testing.expectError(error.Shape, kr.checkProj(bad, .mxfp4));
    bad = ok;
    bad.ws = 0;
    try testing.expectError(error.Shape, kr.checkProj(bad, .mxfp4));
}

test "DeepSeek MXFP4: release_dense emits mxfp4_grp on eligible decode groups and mxfp4 on prompt" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{ .format = .release_fp8 };
    var w: block.Widths = .{};
    try w.release.put(a, "L0.moe.shared.0.w1", .mxfp4);
    try w.release.put(a, "L0.moe.shared.0.w3", .mxfp4);

    // Decode m=4, g=2, n=2048 -> ((2048+63)/64)*2 = 64 >= 48 emits 1 actq + 1 mxfp4_grp.
    var ed: block.Emitter = .{ .a = a, .cfg = &cfg, .w = &w, .o = .{ .format = .release_fp8, .world = 1 }, .n = 4, .start = 0 };
    const x = try ed.buf("L.x", .{}, .bf16, &.{ 4, cfg.hidden });
    const g = try ed.buf("L.sg", .{}, .bf16, &.{ 4, 2048 });
    const u = try ed.buf("L.su", .{}, .bf16, &.{ 4, 2048 });
    try rd.fused(&ed, "moe", &.{
        .{ .w = "L0.moe.shared.0.w1", .x = x, .y = g, .k = cfg.hidden, .n = 2048 },
        .{ .w = "L0.moe.shared.0.w3", .x = x, .y = u, .k = cfg.hidden, .n = 2048 },
    });
    try testing.expectEqual(@as(usize, 2), ed.out.items.len);
    try testing.expectEqualStrings(rd.ext ++ ".actq", ed.out.items[0].name);
    try testing.expectEqualStrings(rd.ext ++ ".mxfp4_grp", ed.out.items[1].name);

    // Prompt m=32 (> 16) falls back to individual mxfp4 launches sharing one actq.
    var ep: block.Emitter = .{ .a = a, .cfg = &cfg, .w = &w, .o = .{ .format = .release_fp8, .world = 1 }, .n = 32, .start = 0 };
    const xp = try ep.buf("L.x", .{}, .bf16, &.{ 32, cfg.hidden });
    const gp = try ep.buf("L.sg", .{}, .bf16, &.{ 32, 2048 });
    const up = try ep.buf("L.su", .{}, .bf16, &.{ 32, 2048 });
    try rd.fused(&ep, "moe", &.{
        .{ .w = "L0.moe.shared.0.w1", .x = xp, .y = gp, .k = cfg.hidden, .n = 2048 },
        .{ .w = "L0.moe.shared.0.w3", .x = xp, .y = up, .k = cfg.hidden, .n = 2048 },
    });
    try testing.expectEqual(@as(usize, 3), ep.out.items.len);
    try testing.expectEqualStrings(rd.ext ++ ".actq", ep.out.items[0].name);
    try testing.expectEqualStrings(rd.ext ++ ".mxfp4", ep.out.items[1].name);
    try testing.expectEqualStrings(rd.ext ++ ".mxfp4", ep.out.items[2].name);
}

test "DeepSeek MXFP4: default FP8 wo_a.0..7 decode keeps individual split-K launches unless opted in" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{ .format = .release_fp8 };
    var w: block.Widths = .{};
    var w_names: [8][]const u8 = undefined;
    for (0..8) |i| {
        w_names[i] = try std.fmt.allocPrint(a, "L0.attn.wo_a.{d}", .{i});
        try w.release.put(a, w_names[i], .fp8);
    }

    // World=1 wo_a.0..7 (g=8, K=4096, N=1024, m=4) stays split FP8 when default-off.
    var ed: block.Emitter = .{ .a = a, .cfg = &cfg, .w = &w, .o = .{ .format = .release_fp8, .world = 1 }, .n = 4, .start = 0 };
    const full_k: i64 = 8 * 4096;
    var ps_def: [8]block.Emitter.Proj = undefined;
    for (0..8) |i| {
        const xi = try ed.view(.{ .buf = "L.o" }, .bf16, &.{ 4, 4096 }, &.{ full_k, 1 }, @intCast(i * 4096 * 2));
        const yi = try ed.view(.{ .buf = "L.oa" }, .bf16, &.{ 4, 1024 }, &.{ 8 * 1024, 1 }, @intCast(i * 1024 * 2));
        ps_def[i] = .{ .w = w_names[i], .x = xi, .y = yi, .k = 4096, .n = 1024 };
    }
    try rd.fused(&ed, "o", &ps_def);
    try testing.expectEqual(@as(usize, 16), ed.out.items.len);
    for (0..8) |i| {
        try testing.expectEqualStrings(rd.ext ++ ".actq", ed.out.items[i].name);
        const fp8_call = ed.out.items[8 + i];
        try testing.expectEqualStrings(rd.ext ++ ".fp8", fp8_call.name);
        try testing.expectEqualStrings("L.rel.part", fp8_call.args[6].arg.t.role.buf);
    }

    // Explicit opt-in enables grouped FP8 decode (1 actq + 1 fp8_grp).
    var eo: block.Emitter = .{ .a = a, .cfg = &cfg, .w = &w, .o = .{ .format = .release_fp8, .world = 1 }, .n = 4, .start = 0 };
    var ps_opt: [8]block.Emitter.Proj = undefined;
    for (0..8) |i| {
        const xi = try eo.view(.{ .buf = "L.o" }, .bf16, &.{ 4, 4096 }, &.{ full_k, 1 }, @intCast(i * 4096 * 2));
        const yi = try eo.view(.{ .buf = "L.oa" }, .bf16, &.{ 4, 1024 }, &.{ 8 * 1024, 1 }, @intCast(i * 1024 * 2));
        ps_opt[i] = .{ .w = w_names[i], .x = xi, .y = yi, .k = 4096, .n = 1024 };
    }
    try rd.fusedWith(&eo, "o", &ps_opt, true);
    try testing.expectEqual(@as(usize, 2), eo.out.items.len);
    try testing.expectEqualStrings(rd.ext ++ ".actq", eo.out.items[0].name);
    try testing.expectEqualStrings(rd.ext ++ ".fp8_grp", eo.out.items[1].name);
}
