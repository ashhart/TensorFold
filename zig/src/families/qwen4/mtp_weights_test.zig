//! The MTP head's tensors are admitted and placed in their stored formats; each expert keeps its own stored bytes.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const cfg = @import("config.zig");
const weights = @import("weights.zig");
const st = @import("core").safetensors;
const fake = @import("engine_test.zig");

fn entry(dtype: st.DType, dims: []const usize) st.Entry {
    var e: st.Entry = .{ .dtype = dtype, .rank = @intCast(dims.len), .shape = @splat(1), .begin = 0, .end = dtype.size() };
    for (dims, 0..) |d, i| {
        e.shape[i] = d;
        e.end *= d;
    }
    return e;
}
const Sink = struct {
    a: std.mem.Allocator,
    map: st.Header = .empty,
    pub fn take(s: *@This(), name: []const u8, w: weights.Want) !void {
        const matrix = w.role == .matrix or w.role == .embedding;
        const key = try std.fmt.allocPrint(s.a, "{s}{s}", .{ name, if (matrix) ".weight" else "" });
        try s.map.put(s.a, key, entry(.bf16, w.shape.dims[0..w.shape.rank]));
    }
};
fn routed() !cfg.Config {
    const text = try @import("mtp_fixture.zig").config(a, "\"mtp_num_hidden_layers\": 1");
    defer a.free(text);
    var p: cfg.Problem = .{};
    return cfg.parse(a, text, &p);
}

test "Qwen4 MTP weights: the head's 31 tensors are admitted; a missing or re-encoded one is named" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    var c = try routed();
    defer c.deinit();
    var sink: Sink = .{ .a = arena.allocator() };
    var p: cfg.Problem = .{};
    try weights.walkMtp(&c, &sink, &p);
    try t.expectEqual(@as(usize, 31), sink.map.count());
    try weights.admitMtp(a, &c, sink.map, &p);
    var missing = try sink.map.clone(arena.allocator());
    _ = missing.swapRemove("mtp.fc_hidden.weight");
    try t.expectError(error.UnsupportedQwen4, weights.admitMtp(a, &c, missing, &p));
    try t.expectEqualStrings("mtp.fc_hidden.weight", p.name());
    const stack = "mtp.layers.0.mlp.experts.gate_up_proj";
    var wide = try sink.map.clone(arena.allocator());
    try wide.put(arena.allocator(), stack, entry(.f32, &.{ c.experts, 2 * c.intermediate, c.hidden }));
    try t.expectError(error.UnsupportedQwen4, weights.admitMtp(a, &c, wide, &p));
    try t.expectEqualStrings(stack, p.name());
    var flipped = try sink.map.clone(arena.allocator());
    try flipped.put(arena.allocator(), stack, entry(.bf16, &.{ c.experts, c.hidden, 2 * c.intermediate }));
    try t.expectError(error.UnsupportedQwen4, weights.admitMtp(a, &c, flipped, &p));
    try t.expectEqualStrings(stack, p.name());
}

test "Qwen4 MTP weights: placement keeps every expert's gate, up and down bytes and the host embedding norm" {
    try checkPlacement(false);
}

test "Qwen4 EXL3 MTP weights: the host widens the FP16 hidden norm and applies gamma once" {
    try checkPlacement(true);
}

fn checkPlacement(half_hidden: bool) !void {
    var c = try routed();
    defer c.deinit();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    try @import("reader_fixture.zig").writeMtp(tmp.dir, t.io, arena.allocator(), &c, half_hidden);
    const path = try std.fmt.allocPrint(arena.allocator(), ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const ck = try @import("core").checkpoint.Checkpoint.openModel(a, t.io, path);
    var r: @import("reader.zig").Reader = .{ .a = a, .checkpoint = ck, .header = .empty, .namespace = .causal, .stats = .{} };
    defer r.close();
    const P = @import("device_weights.zig").Placed(fake.B);
    var p: cfg.Problem = .{};
    const bytes = try P.measurePart(a, &r, &c, .mtp, &p);
    var b: fake.B = .{};
    try t.expectError(error.Qwen4WeightsDoNotFit, P.openPart(a, &b, &r, &c, .mtp, bytes - 1, &p));
    try t.expectEqual(@as(usize, 0), b.held);
    var w = try P.openPart(a, &b, &r, &c, .mtp, bytes, &p);
    defer w.deinitDrained();
    var m = try @import("model.zig").Model(fake.B).mtp(a, &w, &p);
    defer m.deinit();
    try t.expectEqual(c.experts, m.experts.len);
    const per = c.intermediate * c.hidden * 2;
    const gate_up = (try r.get("mtp.layers.0.mlp.experts.gate_up_proj")).bytes;
    const down = (try r.get("mtp.layers.0.mlp.experts.down_proj")).bytes;
    for ([_]usize{ 0, 3, c.experts - 1 }) |e| {
        const x = m.experts[e];
        try t.expectEqualSlices(u8, gate_up[2 * e * per ..][0..per], x.gate.weight);
        try t.expectEqualSlices(u8, gate_up[(2 * e + 1) * per ..][0..per], x.up.weight);
        try t.expectEqualSlices(u8, down[e * per ..][0..per], x.down.weight);
        try t.expectEqual(@as(c_int, @intCast(c.intermediate)), x.gate.params.n);
        try t.expectEqual(@as(c_int, @intCast(c.hidden)), x.down.params.n);
    }
    const norm = (try r.get("mtp.pre_fc_norm_embedding.weight")).bytes;
    for (m.embedding_norm, 0..) |v, i| {
        const stored: f32 = @bitCast(@as(u32, std.mem.readInt(u16, norm[2 * i ..][0..2], .little)) << 16);
        try t.expectEqual(1 + stored, v);
    }
    if (half_hidden) {
        try t.expectEqual(c.wide(), m.hidden_norm_host.len);
        for (m.hidden_norm_host, 0..) |v, i| try t.expectEqual(@as(f32, if (i % 2 == 0) 0.5 else 1.25), v);
    }
    try t.expect(m.hidden_norm.centered and m.readout.inject == null and m.layer.attention.inject != null);
}

test "Qwen4 EXL3 MTP weights: split experts require all three matrices at their stored shapes" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    var c = try routed();
    defer c.deinit();
    var sink: Sink = .{ .a = arena.allocator() };
    var p: cfg.Problem = .{};
    const pre = "mtp.layers.0.mlp.experts.";
    try weights.walkMtp(&c, &sink, &p);
    try t.expect(sink.map.swapRemove(pre ++ "gate_up_proj"));
    try t.expect(sink.map.swapRemove(pre ++ "down_proj"));
    const alloc = arena.allocator();
    for (0..c.experts) |id| {
        for ([_][]const u8{ "gate", "up", "down" }, 0..) |proj, i| {
            const name = try std.fmt.allocPrint(alloc, pre ++ "{d}.{s}_proj.weight", .{ id, proj });
            const dims: [2]usize = if (i == 2) .{ c.hidden, c.intermediate } else .{ c.intermediate, c.hidden };
            try sink.map.put(alloc, name, entry(.f16, &dims));
        }
    }
    try t.expect(!weights.mtpSplit(&c, sink.map));
    c.quant.mode = .exl3;
    try weights.admitMtp(a, &c, sink.map, &p);
    const bad = pre ++ "3.down_proj.weight";
    try t.expect(sink.map.swapRemove(bad));
    try t.expectError(error.UnsupportedQwen4, weights.admitMtp(a, &c, sink.map, &p));
    try t.expectEqualStrings(bad, p.name());
    try sink.map.put(alloc, bad, entry(.f16, &.{ c.hidden, c.intermediate + 1 }));
    try t.expectError(error.UnsupportedQwen4, weights.admitMtp(a, &c, sink.map, &p));
    try t.expectEqualStrings(bad, p.name());
}
