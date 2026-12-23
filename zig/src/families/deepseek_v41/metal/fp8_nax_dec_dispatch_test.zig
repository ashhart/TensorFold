//! fp8_nax_dec.zig's real loader and encoder over a recording Metal: what a 1-row K=4096 batch dispatches.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const dec = @import("fp8_nax_dec.zig");

const Args = extern struct { K: u32, N: u32, R: u32, xs: i64, ws: i64, ss: i64, ys: i64 };

fn ref(id: usize) dec.Ref {
    return .{ .buf = .{ .id = id } };
}

test "fp8_nax_dec dispatch: a 1-row K=4096 N=512 batch runs main's fast1 pair-tree, never a turbo kernel (#11182)" {
    mtl.fail_text = null;
    var p = try dec.Pipelines.loadSource(.{}, sources.dsv41.fp8_nax_dec, sources.dsv41.fp8_dec_turbo);
    defer p.deinit();
    try std.testing.expect(p.nax32 != null);
    for ([_]dec.Out{ .f32, .bf16 }) |out| {
        const c: dec.Call = .{ .k = 4096, .n = 512, .rows = 1, .out = out };
        const b: dec.Batch = .{ .n = 8, .xs = 8192, .ws = 4096 * 512, .ss = 2048, .ys = 1024 };
        try std.testing.expect(dec.fits(c, b.n));
        mtl.reset();
        try dec.encode(&p, .{}, ref(0x1000), ref(0x2000), ref(0x3000), ref(0x4000), c, b);
        try std.testing.expectEqual(@as(usize, 1), mtl.dispatches);
        const d = mtl.log[0];
        const want = if (out == .f32) "tf_dsv41_fp8_fast1_f32" else "tf_dsv41_fp8_fast1_bf16";
        try std.testing.expectEqualStrings(want, d.pipeline);
        try std.testing.expectEqualSlices(usize, &.{ 0x1000, 0x2000, 0x3000, 0x4000 }, &d.buffers);
        const a = std.mem.bytesToValue(Args, d.args[0..@sizeOf(Args)]);
        try std.testing.expectEqual(Args{ .K = 4096, .N = 512, .R = 1, .xs = 8192, .ws = 4096 * 512, .ss = 2048, .ys = 1024 }, a);
        try std.testing.expectEqual(mtl.Size.of(128, 8, 1), d.groups);
        try std.testing.expectEqual(mtl.Size.of(128, 1, 1), d.threads);
    }
}

test "fp8_nax_dec dispatch: shapes fast1 does not fit are refused, never sent to another kernel" {
    var p = try dec.Pipelines.loadSource(.{}, sources.dsv41.fp8_nax_dec, sources.dsv41.fp8_dec_turbo);
    defer p.deinit();
    mtl.reset();
    const r = ref(0x1000);
    for ([_]dec.Call{
        .{ .k = 4096, .n = 512, .rows = 2, .out = .bf16 },
        .{ .k = 2048, .n = 512, .rows = 1, .out = .bf16 },
        .{ .k = 4096, .n = 48, .rows = 1, .out = .bf16 },
    }) |c| try std.testing.expectError(error.BadFp8Shape, dec.encode(&p, .{}, r, r, r, r, c, .{ .n = 8 }));
    try std.testing.expectError(error.BadFp8Shape, dec.encode(&p, .{}, r, r, r, r, .{ .k = 4096, .n = 512, .rows = 1 }, .{}));
    try std.testing.expectEqual(@as(usize, 0), mtl.dispatches);
}

test "fp8_nax_dec dispatch: fast1 loads from fp8_nax_dec.metal alone, whether or not the drafter's NAX32 library builds" {
    mtl.fail_text = sources.dsv41.fp8_dec_turbo;
    defer mtl.fail_text = null;
    var p = try dec.Pipelines.loadSource(.{}, sources.dsv41.fp8_nax_dec, sources.dsv41.fp8_dec_turbo);
    try std.testing.expect(p.nax32 == null);
    try std.testing.expectEqualStrings("tf_dsv41_fp8_fast1_f32", p.fast1[0].name);
    try std.testing.expectEqualStrings("tf_dsv41_fp8_fast1_bf16", p.fast1[1].name);
    try std.testing.expectEqual(@as(usize, 2), mtl.live);
    p.deinit();
    try std.testing.expectEqual(@as(usize, 0), mtl.live);
    try std.testing.expectEqual(@as(usize, 0), mtl.libraries);
}
