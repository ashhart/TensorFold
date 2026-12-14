//! Real Qwen4 DFlash2 numeric-lanes test proving opt-in sliced draft head equals plain full-vocab decode.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const L = @import("core").lanes;
const vs = @import("core").drafter_vocab_slice;
const fixtures = @import("qwen27_dflash").fixtures;
const lt = @import("dflash2_lanes_test.zig");
const n = @import("../../../tests/qwen4/numeric_gpu.zig");
const D = @import("numeric_lanes_test.zig").D;
const A = @import("lanes_adapter.zig").Adapter(@import("engine.zig").Engine(n.G), D, L);

test "DFlash2 vocab slice: default off unchanged, opt-in sliced draft head stays bit-exact with plain full-vocab decode" {
    var f = try lt.Fx.open(1);
    defer f.deinit();
    var none: lt.Taps = .{ .adapter = undefined };
    defer none.deinit();
    const plain = try lt.replies(&f, 1, .{}, &none);
    defer lt.free(plain);

    var store = try fixtures.Store.initConfig(a, lt.draftConfig());
    defer store.deinit();
    lt.seed(&store);
    var graph = try store.graph(a);
    defer graph.deinit();

    var drawer: D = .{};
    var adapter = try A.init(a, f.e, &drawer);
    defer adapter.deinitDrained();
    var platform: lt.Platform = .{ .b = f.b };
    const serve = try lt.Serve.open(a, &platform, f.e, &adapter, &graph, 7, 0.01);
    defer serve.deinit();
    try t.expect(serve.o.vocab_slice == null);
    try t.expect(serve.o.sliced_head == null);

    var bad_slice = try vs.fromIds(a, @intCast(f.e.c.vocab + 4), &.{ 0, 1, 2, 3 });
    defer bad_slice.deinit();
    try t.expectError(error.VocabSizeMismatch, serve.o.attachVocabSlice(&bad_slice));

    const vocab: u32 = @intCast(f.e.c.vocab);
    const keep_n: usize = @max(@as(usize, graph.config.topk), @as(usize, vocab / 2));
    const ids = try a.alloc(u32, keep_n);
    defer a.free(ids);
    for (ids, 0..) |*slot, i| slot.* = @intCast((i * 7 + 3) % vocab);
    var slice = try vs.fromIds(a, vocab, ids);
    defer slice.deinit();
    try serve.o.attachVocabSlice(&slice);
    try t.expect(serve.o.vocab_slice != null);
    try t.expectEqual(@as(c_int, @intCast(slice.len())), serve.o.sliced_head.?.params.n);
    try t.expectEqual(@as(c_int, @intCast(vocab)), f.e.model.head.params.n);

    var wrap = try L.drafted.Drafted.init(a, adapter.backend(), serve.drafter.drafter());
    defer wrap.deinit();
    var facts = wrap.facts(adapter.facts());
    facts.copy_drafts = false;
    var cfg = try L.Config.init(a, facts, 8, 7);
    defer cfg.deinit(a);
    cfg.timed = false;
    var clock: L.backend.WallClock = .{ .io = t.io };
    var core = L.Engine.init(a, &cfg, wrap.backend(), clock.clock());
    defer core.deinit();
    const prompt = [_]u32{ 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
    var stream = try L.Stream.init(a, .{ .id = "s", .prompt = &prompt, .max_new = 20, .drafts = true });
    defer stream.deinit(a);
    try core.addStream(&stream);
    var steps: usize = 0;
    while (core.activeCount() > 0) : (steps += 1) {
        try t.expect(steps < 200);
        try core.step();
    }
    try t.expectEqualSlices(u32, plain[0][0..20], stream.emitted());
}
