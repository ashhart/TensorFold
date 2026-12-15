//! Qwen4 MTP drafts under sampling: each held draft is the stream's keyed draw at the position its verify row draws.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const L = @import("core").lanes;
const cfg = @import("config.zig");
const fx = @import("mtp_drafter_test.zig");

/// Prefill a prompt, absorb its last row, then hold `out.len` drafts after the token at position 12 under `sampling`.
fn drafts(sampling: ?L.Sampling, out: []u32) !usize {
    var pack = try fx.Pack.open("\"mtp_num_hidden_layers\": 1", true);
    defer pack.close();
    var p: cfg.Problem = .{};
    var b: fx.support.B = .{};
    const e = try fx.E.open(a, t.io, pack.path, &b, .{ .capacity = 64, .window = 8, .streams = 1, .budget = std.math.maxInt(u64) }, &p, fx.support.Loader{});
    defer e.close() catch unreachable;
    var d: fx.D = .{};
    var adapter = try fx.A.init(a, e, &d);
    defer adapter.deinitDrained();
    const head = try fx.M.load(a, e, &adapter, @intCast(out.len), e.o.window, std.math.maxInt(u64), &p);
    defer head.deinitDrained();
    const target = adapter.backend();
    const dv = head.drafter();
    try target.vtable.prepare_features.?(target.ptr, dv.vtable.taps(dv.ptr));
    var s = try L.Stream.init(a, .{ .id = "s", .prompt = &.{ 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 }, .max_new = 4 });
    defer s.deinit(a);
    while (!try target.vtable.prefill_step.?(target.ptr, &s, 0)) {}
    try dv.vtable.open(dv.ptr, &s);
    var sampled = [_]u32{0};
    const w = [_]L.backend.Window{.{ .stream = &s, .pending = 0, .held = 0, .tokens = &.{}, .parents = null, .positions = &.{12} }};
    var verified = [_]L.backend.Verified{.{ .sampled = &sampled, .drafts = &.{} }};
    try target.verify(&w, &verified);
    try target.keep(&w, &.{&.{0}});
    const feat = try target.features(&s, dv.vtable.taps(dv.ptr), 11, 1);
    try dv.vtable.absorb(dv.ptr, &.{.{ .stream = &s, .features = feat, .start = 11, .follow = &.{sampled[0]}, .prompt = false, .propose = true }});
    try dv.vtable.hold(dv.ptr, &.{.{ .stream = &s, .pending = sampled[0], .position = 12, .depth = @intCast(out.len), .sampling = sampling }});
    try dv.vtable.held(dv.ptr, &.{&s}, &.{out});
    target.release(&s);
    return e.c.vocab;
}

test "Qwen4 MTP sampled drafts: draft j is the stream's keyed draw at position + j; greedy streams keep the argmax" {
    var greedy: [4]u32 = undefined;
    _ = try drafts(null, &greedy);
    try t.expectEqualSlices(u32, &.{ 0, 0, 0, 0 }, &greedy);
    _ = try drafts(.{ .seed = 7, .temperature = 0 }, &greedy);
    try t.expectEqualSlices(u32, &.{ 0, 0, 0, 0 }, &greedy);
    const s: L.Sampling = .{ .seed = 7, .temperature = 0.8, .top_k = 0, .top_p = 1.0 };
    var got: [4]u32 = undefined;
    const vocab = try drafts(s, &got);
    // Recorded zero arithmetic leaves the head's logits row all zeros, so the draw is the keyed noise alone.
    const row = try a.alloc(u16, vocab);
    defer a.free(row);
    @memset(row, 0);
    var moved = false;
    for (got, 0..) |token, j| {
        try t.expectEqual(try L.sampling_row.draw(a, row, s, 12 + j, &.{}), token);
        moved = moved or try L.sampling_row.draw(a, row, s, 13 + j, &.{}) != token;
    }
    try t.expect(moved);
}
