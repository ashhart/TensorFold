//! Fault injection through the production CSA2 pipeline and layer loaders, without Metal.
const std = @import("std");
const mtl = @import("metal");
const csa2 = @import("metal/csa2_attn.zig");
const weights = @import("metal/weights.zig");
const fixture = @import("metal/ownership_fixture.zig");
const host = @import("dsv41");

test "dsv41 ownership: second DSpark pipeline failure releases each created handle once" {
    for ([_]bool{ false, true }) |turbo| {
        mtl.reset();
        defer mtl.reset();
        mtl.fail_pipeline = "tf_dsv41_attn_dspark_sk8_bf16";
        try std.testing.expectError(error.PipelineFailed, csa2.Pipelines.loadWith(.{}, true, turbo));
        try std.testing.expectEqual(@as(usize, if (turbo) 19 else 17), mtl.pipeline_count);
        try mtl.expectReleased();
    }
}

test "dsv41 ownership: successful CSA2 close releases each handle once with and without DSpark" {
    for ([_]bool{ false, true }) |turbo| for ([_]bool{ false, true }) |dspark| {
        mtl.reset();
        defer mtl.reset();
        var p = try csa2.Pipelines.loadWith(.{}, dspark, turbo);
        try std.testing.expectEqual(dspark, p.dspark != null);
        try std.testing.expectEqual(dspark, p.dspark_sk8 != null);
        p.deinit();
        try mtl.expectReleased();
    };
}

test "dsv41 ownership: TFQ acquired before Q5 allocation failure and transferred on normal close" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const c = fixture.config();
    try fixture.write(tmp.dir, &c);
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    var pack = try host.pack.Pack.open(a, io, dir);
    defer pack.deinit();
    for ([_]?usize{ 3, null }) |fail| {
        mtl.reset();
        defer mtl.reset();
        mtl.fail_buffer = fail;
        if (fail != null) {
            try std.testing.expectError(error.OutOfMemory, weights.load(a, io, .{}, &pack, &c, 0));
            try std.testing.expectEqual(@as(usize, 3), mtl.buffer_count);
        } else {
            var w = try weights.load(a, io, .{}, &pack, &c, 0);
            try std.testing.expect(w.tfq6 != null and w.q5 != null);
            try std.testing.expectEqual(@as(usize, 0), mtl.map_releases);
            w.deinit();
        }
        try std.testing.expectEqual(@as(usize, 1), mtl.map_count);
        try std.testing.expectEqual(@as(usize, 1), mtl.nocopy_count);
        try mtl.expectReleased();
    }
}
