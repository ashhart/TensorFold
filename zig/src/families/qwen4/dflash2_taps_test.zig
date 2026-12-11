//! DFlash2 tap ids name layer outputs (`target_layer_ids`, as qwen27's post-block taps read them), on a real forward.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const lt = @import("dflash2_lanes_test.zig");
const n = @import("../../../tests/qwen4/numeric_gpu.zig");
const E = @import("engine.zig").Engine(n.G);
const Kind = @import("node_trace.zig").Kind;

/// Every whole-pass hyper-connection mix by name, copied when it is made (the scratch is reused after each layer).
const Mixes = struct {
    rows: usize,
    got: std.StringHashMapUnmanaged([]u8) = .empty,
    fn emit(p: *anyopaque, name: []const u8, buffer: n.B.Buffer, offset: usize, rows: usize, width: usize, kind: Kind, first: usize) !void {
        const x: *Mixes = @ptrCast(@alignCast(p));
        if (rows != x.rows or first != 0 or kind != .bf16 or !std.mem.endsWith(u8, name, ".mix")) return;
        const bytes = try a.dupe(u8, buffer[offset..][0 .. rows * width * 2]);
        errdefer a.free(bytes);
        const key = try a.dupe(u8, name);
        errdefer a.free(key);
        if (x.got.contains(key)) return error.TestUnexpectedResult;
        try x.got.put(a, key, bytes);
    }
    fn deinit(x: *Mixes) void {
        var it = x.got.iterator();
        while (it.next()) |e| {
            a.free(e.key_ptr.*);
            a.free(e.value_ptr.*);
        }
        x.got.deinit(a);
    }
};

test "Qwen4 DFlash2 taps: id L keeps layer L's output, the mix entering layer L + 1 (past the last layer, the readout's)" {
    var f = try lt.Fx.open(1);
    defer f.deinit();
    try t.expect(f.e.c.layers == 2);
    try f.e.keepFeatures(&.{ 0, 1 });
    const tokens = [_]u32{ 5, 6, 7, 8, 9 };
    var mixes: Mixes = .{ .rows = tokens.len };
    defer mixes.deinit();
    const slot = try f.e.lease();
    var p: @import("config.zig").Problem = .{};
    f.e.trace = .{ .ctx = &mixes, .emit = Mixes.emit };
    try f.e.forward(&.{.{ .state = &slot.state, .tokens = &tokens }}, E.NoDraw{}, &p);
    f.e.trace = null;
    const row = f.e.c.hidden * 2;
    const kept = try f.b.allocate(tokens.len * f.e.featureRowBytes());
    defer f.b.release(kept);
    try f.e.copyTaps(slot, 0, tokens.len, kept, 0);
    const own = mixes.got.get("model.layers.0.attn_hyper_connection.mix") orelse return error.TestUnexpectedResult;
    const names = [_][]const u8{ "model.layers.1.attn_hyper_connection.mix", "model.hyper_connection_mixer.mix" };
    for (names, 0..) |name, k| {
        const want = mixes.got.get(name) orelse return error.TestUnexpectedResult;
        // the layers differ, so a tap one layer early (its own attention input) cannot pass
        try t.expect(!std.mem.eql(u8, own, want));
        for (0..tokens.len) |i| try t.expectEqualSlices(u8, want[i * row ..][0..row], kept[(i * 2 + k) * row ..][0..row]);
    }
    try f.e.release(slot);
}
