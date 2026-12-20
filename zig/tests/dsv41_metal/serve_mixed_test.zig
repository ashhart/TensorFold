//! An EXL3 target served with a release-format drafter: drafted replies equal the target's own serial decode.
const std = @import("std");
const testing = std.testing;
const fs = @import("fixture_serve.zig");
const shared = @import("serve_test.zig");
const Ask = shared.Ask;
const Served = shared.Served;
const gpa = shared.gpa;
const io = shared.io;
const seed = shared.seed;

test "dsv41 metal serve: an EXL3 target with a release-format drafter, drafted == draft:false == serial" {
    const p0 = try shared.ids(150, 1);
    defer gpa.free(p0);
    const p1 = try shared.ids(620, 2);
    defer gpa.free(p1);
    const asks = [_]Ask{ .{ .prompt = p0 }, .{ .prompt = p1 } };
    var want: [2][]u32 = undefined;
    {
        // the reference: the same EXL3 target alone, no drafter loaded, one row a step
        const r = try fs.open(gpa, io, seed, .{ .mixed = true, .slots = 1, .drafts = false });
        defer fs.close(r);
        for (asks, &want) |k, *o| o.* = try r.t.serial(0, k.prompt, k.max, k.sampling);
    }
    defer shared.freeAll(&want);
    const m = try fs.open(gpa, io, seed, .{ .mixed = true });
    // Served.open takes the model; until then a failed check closes it here
    var m_owned = true;
    errdefer if (m_owned) fs.close(m);
    // the target reads trellis groups while every stage of the drafter and its main_proj read the release's formats
    for (m.parts.env.model.layers) |*w| try testing.expect(w.x3 != null);
    for (m.parts.dspark.?.stages) |*w| try testing.expect(w.x3 == null);
    try testing.expect(m.parts.dspark.?.main_proj_x3 == null and m.parts.top.head_x3 != null);
    const s = try Served.open(gpa, io, m.model(), ".", null);
    m_owned = false;
    defer Served.close(s);
    const e = s.engine();
    var drafted: u64 = 0;
    var solo: [2][]u32 = undefined;
    try shared.serve(e, &asks, false, &solo, &drafted);
    defer shared.freeAll(&solo);
    var both: [2][]u32 = undefined;
    try shared.serve(e, &asks, true, &both, &drafted);
    defer shared.freeAll(&both);
    const plain_asks = [_]Ask{ .{ .prompt = p0, .drafts = false }, .{ .prompt = p1, .drafts = false } };
    var plain_drafted: u64 = 0;
    var plain: [2][]u32 = undefined;
    try shared.serve(e, &plain_asks, true, &plain, &plain_drafted);
    defer shared.freeAll(&plain);
    const bad = [3]usize{ shared.same(&want, &solo), shared.same(&want, &both), shared.same(&want, &plain) };
    shared.say(bad[0] == 0 and bad[1] == 0, "mixed pack drafted vs serial: {d} solo and {d} together of 2 replies differ", .{ bad[0], bad[1] });
    shared.say(bad[2] == 0 and drafted > 0 and plain_drafted == 0, "mixed pack draft:false vs serial: {d} differ; drafted rows {d} (on), {d} (off), {d} pass launches", .{ bad[2], drafted, plain_drafted, m.ad.passes });
    try testing.expectEqual([3]usize{ 0, 0, 0 }, bad);
    try testing.expect(drafted > 0 and m.ad.passes > 0);
    try testing.expectEqual(@as(u64, 0), plain_drafted);
}
