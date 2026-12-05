//! The published configs exercise the CUDA loader parser and the producer's real startup geometry predicate.
const std = @import("std");
const q = @import("qwen35");
const produce = @import("src/native/cuda_produce.zig");
const fixtures = @import("handoff_checkpoints.zig");

test "handoff geometry: CUDA accepts published 27B and excludes published 9B" {
    for (fixtures.checkpoints) |fixture| {
        try fixtures.validate(fixture);
        var engine: q.Engine = undefined;
        engine.g = try q.geometry.parse(std.testing.allocator, fixture.config);
        engine.kv8 = false;
        try std.testing.expectEqual(fixture.accepted, produce.fits(&engine));
        try std.testing.expectEqual(@as(usize, if (fixture.accepted) 64 else 32), engine.g.layers);
        try std.testing.expectEqual(@as(usize, if (fixture.accepted) 48 else 32), engine.g.v_heads);
    }
}
