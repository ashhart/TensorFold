//! Normal native SoloSpec attachment through Generation with a recording Metal device.
const std = @import("std");
const mtl = @import("metal");
const q = @import("tensorfold").qwen27;
const Draft = @import("qwen27_draft.zig").Draft;
const t = std.testing;

test "SoloSpec Metal native R3 R11: Draft.attach binds zero-tap model and refuses paged Runner" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try q.solospec.TestSupport.writeFixture(t.allocator, t.io, tmp.dir, 0.2, 0.3);
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(root);
    var rec: mtl.Record = .{ .gpa = t.allocator };
    defer rec.deinit();
    var target = q.solospec.TestSupport.makeTarget(rec.device());
    const model = try q.solospec.Model.load(t.allocator, t.io, &target, root);
    defer model.deinit();
    var runner: q.decode_round.Runner = undefined;
    runner.model = &target;
    runner.kv = null;
    runner.capture_taps = false;
    runner.trace = null;
    runner.taps = try q.taps.Taps.init(target.device, 16, 4);
    defer runner.taps.deinit();
    const draft = try Draft.attach(t.allocator, &runner, .{ .solospec = model }, false);
    try t.expect(model.runner == &runner);
    try t.expectEqual(@as(usize, 0), runner.taps.count);
    try t.expect(runner.taps.solospec_zero);
    try t.expect(!runner.capture_taps);
    try runner.taps.complete();
    draft.deinit();
    try t.expectEqual(q.taps.layers.len, runner.taps.count);
    try t.expect(!runner.taps.solospec_zero);
    const pages: q.decode_round.KvPages = .{ .pages = undefined, .arena = model.ring_buf, .tables = model.ring_buf };
    runner.kv = pages;
    if (Draft.attach(t.allocator, &runner, .{ .solospec = model }, false)) |unexpected| {
        unexpected.deinit();
        return error.ExpectedPagedAttentionRefusal;
    } else |err| try t.expectEqual(error.SoloSpecPagedAttentionUnsupported, err);
}
