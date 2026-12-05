//! Handoff comparison regressions execute the production verdict without a GPU.
test {
    _ = @import("tests/qwen27/import.zig");
    _ = @import("tests/qwen27/import_agree.zig");
    _ = @import("tests/qwen27/exact_compare.zig");
}

const std = @import("std");
const q = @import("tensorfold").qwen27;
const remote = @import("qwen27_served").remote;
const fixtures = @import("handoff_checkpoints.zig");

test "handoff comparison: Metal startup accepts published 27B and excludes published 9B" {
    for (fixtures.checkpoints) |fixture| {
        try fixtures.validate(fixture);
        var model: q.model.Model = undefined;
        model.config = try q.config.parse(std.testing.allocator, fixture.config, null);
        const cfg = model.config;
        var attention: usize = 0;
        for (cfg.kinds[0..cfg.layers]) |kind| attention += @intFromBool(kind == .attention);
        var caches: [128]std.meta.Child(@FieldType(q.decode_round.Runner, "caches")) = undefined;
        var runner: q.decode_round.Runner = undefined;
        runner.model = &model;
        runner.slots = 1;
        runner.caches = caches[0..attention];
        runner.gdn.budget.layers = cfg.layers - attention;
        runner.gdn.budget.shape = try q.gdn_contract.Shape.init(cfg);
        try std.testing.expectEqual(fixture.accepted, remote.fits(&runner));
        try std.testing.expectEqual(@as(usize, if (fixture.accepted) 16 else 8), attention);
        if (!fixture.accepted) {
            try std.testing.expectError(error.HybridGeometryDiffers, remote.Link.start(std.testing.allocator, std.testing.io, &runner, .{}, fixture.repository));
        }
    }
}
