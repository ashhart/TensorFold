//! Descriptor ownership across every bind allocation failure and errors after each allocation.
const std = @import("std");
const weights = @import("weights.zig");
const layout = @import("layout.zig");
const fixture = @import("fixture.zig");
const Config = @import("config.zig").Config;
const t = std.testing;

fn success(a: std.mem.Allocator, c: Config, s: *const weights.Store) !void {
    const w = try weights.bind(a, c, s);
    defer weights.unbind(a, w);
    try t.expectEqual(c.encoder.layers, w.encoder.len);
    try t.expectEqual(c.decoder.layers, w.decoder.len);
    try t.expect(w.embed.ptr == (try s.get("model.decoder.embed_tokens.weight")).ptr);
}

fn failure(a: std.mem.Allocator, c: Config, s: *const weights.Store, expected: anyerror) !void {
    const w = weights.bind(a, c, s) catch |err| {
        if (err == error.OutOfMemory) return err;
        try t.expectEqual(expected, err);
        return;
    };
    weights.unbind(a, w);
    return error.TestUnexpectedResult;
}

test "Cohere bind: general allocator unwinds both descriptors under allocation and late errors" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c = try fixture.parse(fixture.tiny);
    var s: weights.Store = .{};
    for (try layout.specs(a, c)) |spec| try s.put(a, spec.name, &.{1});
    try t.checkAllAllocationFailures(t.allocator, success, .{ c, &s });
    const missing = [_][]const u8{
        "model.encoder.layers.1.norm_feed_forward2.weight",
        "model.decoder.layers.1.final_layernorm.weight",
        "alignment_head.word_boundary_head.blocks.1.pointwise_conv.bias",
    };
    for (missing) |name| {
        const removed = s.map.fetchRemove(name) orelse return error.TestUnexpectedResult;
        defer s.put(a, removed.key, removed.value) catch unreachable;
        try t.checkAllAllocationFailures(t.allocator, failure, .{ c, &s, @as(anyerror, error.MissingTensor) });
    }
    try s.put(a, "proj_out.weight", &.{2});
    try t.checkAllAllocationFailures(t.allocator, failure, .{ c, &s, @as(anyerror, error.UntiedHead) });
}
