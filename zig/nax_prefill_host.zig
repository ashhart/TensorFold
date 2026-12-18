// Real FP8 and W4A8 launchers over recording Metal, including capacity and cleanup fault controls.
const std = @import("std");
const t = std.testing;
const mtl = @import("metal");
const fp8 = @import("src/families/deepseek_v41/metal/fp8_mma.zig");
const shape = fp8.shape;
test {
    _ = @import("src/core/w4a8_nax.zig");
}
test "NAX host: FP8 default qualification remains off and explicit legacy source wins" {
    try t.expect(!shape.qualified(@import("kernel_sources").dsv41.fp8_mma));
    try t.expect(shape.qualified("#define TF_DSV41_NAX_QUALIFIED 1\n"));
    try t.expect(!shape.qualified("#define TF_DSV41_NAX_QUALIFIED 1\n#define TF_SIMD_FRAGS 1\n"));
    mtl.reset();
    var p = try fp8.Pipelines.load(.{ .units = true });
    defer p.deinit();
    try t.expect(!p.units);
}
test "NAX host: FP8 second acquisition fault releases its first pipeline and library" {
    for (1..3) |fail| {
        mtl.reset();
        mtl.fail_at = fail;
        try t.expectError(error.PlantedPipelineFailure, fp8.Pipelines.load(.{}));
        try t.expectEqual(fail - 1, mtl.releases);
        try t.expectEqual(@as(usize, 1), mtl.library_releases);
    }
}
test "NAX host: FP8 tree covers every admitted K, ceil is safe, spans refuse before encoding" {
    const source = @import("kernel_sources").dsv41.fp8_mma;
    try t.expect(std.mem.indexOf(u8, source, "#define TF_LV 12") != null);
    for (1..2049) |groups| {
        const levels = std.math.log2_int_ceil(usize, groups);
        try t.expect(levels < shape.tree_levels);
    }
    try fp8.check(.{ .k = 12288, .n = 96, .rows = 65 });
    try t.expectError(error.BadFp8Shape, fp8.check(.{ .k = shape.max_k + 32, .n = 32, .rows = 1 }));
    try t.expectError(error.BadFp8Shape, fp8.check(.{ .k = 32, .n = 32, .rows = 0xffffffff }));
    const l = try shape.Layout.init(32, 96, 65, false, true);
    try t.expectEqual(@as(u32, 2), l.gx);
    try t.expectEqual(@as(u32, 2), l.gy);
    const p: fp8.Pipelines = .{ .f32 = .{}, .bf16 = .{}, .units = true };
    const x: fp8.Ref = .{ .buf = .{ .id = 1, .bytes = l.x } };
    const w: fp8.Ref = .{ .buf = .{ .id = 2, .bytes = l.w } };
    const s: fp8.Ref = .{ .buf = .{ .id = 3, .bytes = l.s } };
    var y: fp8.Ref = .{ .buf = .{ .id = 4, .bytes = l.y - 1 } };
    mtl.reset();
    try t.expectError(error.BadFp8Span, fp8.encode(&p, .{}, x, w, s, y, .{ .k = 32, .n = 96, .rows = 65 }));
    try t.expectEqual(@as(usize, 0), mtl.commands);
    y.buf.bytes = l.y;
    try fp8.encode(&p, .{}, x, w, s, y, .{ .k = 32, .n = 96, .rows = 65 });
    try t.expectEqual(@as(usize, 2), mtl.last_grid.x);
    try t.expectEqual(@as(usize, 2), mtl.last_grid.y);
}
