//! Shared verification sees nonzero model logits through the actual native adapter; the drawer is a CPU instrument.
const std = @import("std");
const n = @import("../../../tests/qwen4/numeric_gpu.zig");
const m = @import("../../../tests/qwen4/math.zig");
const E = @import("engine.zig").Engine(n.G);
const L = @import("core").lanes;
const t = std.testing;
const a = t.allocator;
pub const D = struct {
    rows: usize = 128,
    out: [256]u32 align(16) = @splat(0),
    draws: usize = 0,
    output: n.B.Buffer = &.{},
    pub fn draw(d: *D, x: E.Tensor, offset: usize, positions: []const u64, sampling: ?L.Sampling, mask: []const u32) !void {
        try @import("draw_inputs.zig").check(x.width, positions, sampling, mask);
        if (sampling != null) return error.NumericInstrumentGreedyOnly;
        const words = (x.width + 31) / 32;
        for (0..x.rows) |r| {
            var best: f32 = -std.math.inf(f32);
            var picked: u32 = 0;
            for (n.row(x, r), 0..) |v, i| {
                if (mask.len != 0 and mask[r * words + i / 32] & (@as(u32, 1) << @intCast(i % 32)) == 0) continue;
                if (m.f(v) > best) {
                    best = m.f(v);
                    picked = @intCast(i);
                }
            }
            d.out[offset / 4 + r] = picked;
        }
        d.draws += x.rows;
    }
    pub fn read(d: *D, offset: usize, out: []u32) !void {
        @memcpy(out, d.out[offset / 4 ..][0..out.len]);
    }
};
fn sharedRun(fused: bool) ![16]u32 {
    var f = try @import("numeric_engine_test.zig").Fixture.open();
    defer f.deinit();
    f.e.gpu.fused_argmax = fused;
    var drawer: D = .{};
    drawer.output = std.mem.sliceAsBytes(&drawer.out);
    const A = @import("lanes_adapter.zig").Adapter(E, D, L);
    var adapter = try A.init(a, f.e, &drawer);
    defer adapter.deinitDrained();
    var config = try L.Config.init(a, adapter.facts(), 4, 3);
    defer config.deinit(a);
    config.timed = false;
    var clock: L.backend.WallClock = .{ .io = std.testing.io };
    var core = L.Engine.init(a, &config, adapter.backend(), clock.clock());
    defer core.deinit();
    const Proposal = struct {
        fn give(_: *anyopaque, _: []const u32, max: i64) ![]const u32 {
            const ids = &[_]u32{ 0, 7, 0 };
            return ids[0..@intCast(@max(0, @min(max, ids.len)))];
        }
        fn matched(_: *anyopaque) i64 {
            return 32;
        }
    };
    var id: u8 = 0;
    const proposer: L.proposer.Proposer = .{ .ptr = &id, .vtable = &.{ .propose = Proposal.give, .last_match = Proposal.matched, .priced = true } };
    var drafted = try L.Stream.init(a, .{ .id = "drafted", .prompt = f.doc.value.tokens, .max_new = 8, .drafts = true, .proposer = proposer });
    defer drafted.deinit(a);
    var plain = try L.Stream.init(a, .{ .id = "plain", .prompt = f.doc.value.tokens, .max_new = 8, .drafts = false });
    defer plain.deinit(a);
    try core.addStream(&drafted);
    try core.addStream(&plain);
    var steps: usize = 0;
    while (core.activeCount() > 0) {
        try t.expect(steps < 32);
        try core.step();
        steps += 1;
    }
    try t.expectEqualSlices(u32, plain.emitted(), drafted.emitted());
    try t.expectEqual(@as(usize, 8), plain.emitted().len);
    try t.expect(drafted.drafted > 0);
    if (fused) try t.expect(f.e.gpu.fused_calls > 0) else try t.expect(drawer.draws > plain.emitted().len + drafted.emitted().len);
    var nonzero = false;
    for (plain.emitted()) |idv| nonzero = nonzero or idv != 0;
    try t.expect(nonzero);
    var result: [16]u32 = undefined;
    @memcpy(result[0..8], plain.emitted());
    @memcpy(result[8..16], drafted.emitted());
    return result;
}
test "Qwen4 native numeric: real shared core copied drafts equal plain with nonzero weights" {
    _ = try sharedRun(false);
}
test "Qwen4 fused greedy: native owner and concurrent copied-draft streams equal materialized logits" {
    const baseline = try sharedRun(false);
    const fused = try sharedRun(true);
    try t.expectEqualSlices(u32, &baseline, &fused);
}
test "Qwen4 fused greedy: a kept feature ring holds the rows of a greedy forward" {
    var f = try @import("numeric_engine_test.zig").Fixture.open();
    defer f.deinit();
    f.e.gpu.fused_argmax = true;
    try f.e.keepFeatures(&.{});
    const slot = try f.e.lease();
    const tokens = f.doc.value.tokens;
    const out = try a.alignedAlloc(u32, .@"16", tokens.len);
    defer a.free(out);
    var p: @import("config.zig").Problem = .{};
    try f.e.forwardGreedy(&.{.{ .state = &slot.state, .tokens = tokens }}, std.mem.sliceAsBytes(out), 0, &p);
    try t.expect(f.e.gpu.fused_calls > 0);
    for (tokens.len - @min(tokens.len, f.e.featureRows())..tokens.len) |pos| _ = try f.e.featureRow(slot, pos);
}
