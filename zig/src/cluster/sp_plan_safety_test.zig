// Bad profiles refuse before float-to-int conversion; valid estimation is deterministic and preserves totals.
const std = @import("std");
const t = std.testing;
const p = @import("sp_plan.zig");
const types = @import("sp_types.zig");
test "SP safety: malformed cluster, profile, model and empty candidate set refuse" {
    const m = p.ModelSpec.flashNext();
    try t.expectError(error.InvalidCluster, p.planPrefill(.{ .nodes = &.{}, .link = p.LinkSpec.tb5() }, m, .{}));
    var nodes = [_]p.NodeSpec{p.NodeSpec.dgxSparkGb10()};
    var cl: p.ClusterSpec = .{ .nodes = &nodes, .link = p.LinkSpec.tb5() };
    nodes[0].tflops_fp4 = std.math.nan(f64);
    try t.expectError(error.InvalidProfile, p.planPrefill(cl, m, .{}));
    nodes[0] = p.NodeSpec.dgxSparkGb10();
    cl.link.bw_bps = 0;
    try t.expectError(error.InvalidProfile, p.planPrefill(cl, m, .{}));
    cl.link = p.LinkSpec.tb5();
    try t.expectError(error.NoCandidate, p.planPrefill(cl, m, .{ .min_chunk = 129, .max_chunk = 130 }));
    try t.expectError(error.InvalidPlan, p.planPrefill(cl, m, .{ .min_chunk = 0 }));
    var bad = m;
    bad.moe_layers = bad.layers + 1;
    try t.expectError(error.InvalidModel, p.planPrefill(cl, bad, .{}));
    bad = m;
    bad.hidden = 0;
    try t.expectError(error.InvalidModel, p.planPrefill(cl, bad, .{}));
    var many: [17]p.NodeSpec = @splat(nodes[0]);
    try t.expectError(error.InvalidCluster, p.assignRowShards(.{ .nodes = &many, .link = p.LinkSpec.tb5() }, m, 1));
}
test "SP safety: checked model products and float byte conversion reject overflow" {
    var m = p.ModelSpec.flashNext();
    m.latent = 0xffffffff;
    m.moe_inter = 0xffffffff;
    m.expert_matrices = 0xffffffff;
    try t.expectError(error.Overflow, m.expertParams());
    try t.expectError(error.TooLarge, types.bytes(0x1p64));
    try t.expectError(error.TooLarge, types.bytes(std.math.nan(f64)));
    try t.expectError(error.TooLarge, types.bytes(-1));
    const nodes = [_]p.NodeSpec{p.NodeSpec.macStudioM3Ultra()};
    m = p.ModelSpec.flashNext();
    m.kv_bytes_per_tok_layer = 0xffffffff;
    m.layers = 0xffffffff;
    try t.expectError(error.Overflow, p.evaluateMode(.{ .nodes = &nodes, .link = p.LinkSpec.tb5() }, m, .solo, 128, .{ .context_tokens = 0xffffffff }));
}
test "SP safety: repeat plans agree field by field and extreme finite weighting conserves experts" {
    var nodes = [_]p.NodeSpec{ p.NodeSpec.macStudioM3Ultra(), p.NodeSpec.dgxSparkGb10() };
    const cl: p.ClusterSpec = .{ .nodes = &nodes, .link = p.LinkSpec.tb5() };
    const m = p.ModelSpec.flashNext();
    const first = try p.planPrefill(cl, m, .{});
    for (0..5) |_| try t.expect(std.meta.eql(first, try p.planPrefill(cl, m, .{})));
    for (&nodes) |*n| {
        n.tflops_bf16 = 1e300;
        n.tflops_fp8 = 1e300;
        n.tflops_fp4 = 1e300;
    }
    const shards = try p.assignRowShards(cl, m, 0xffffffff);
    try t.expectEqual(@as(u64, 0xffffffff), @as(u64, shards[0]) + shards[1]);
    var extreme = m;
    extreme.experts = 0xffffffff;
    const experts = try p.assignExperts(cl, extreme);
    try t.expectEqual(@as(u64, 0xffffffff), @as(u64, experts[0]) + experts[1]);
}
