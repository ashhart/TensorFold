//! The weight map against the pinned pack's folded headers and edited copies: each refusal names its tensors.
const std = @import("std");
const st = @import("../../core/safetensors.zig");
const cfg = @import("config.zig");
const map = @import("map.zig");
const fx = @import("fixtures.zig");

const t = std.testing;
const up = "model.layers.5.mlp.switch_mlp.up_proj";

fn shaped(e: *st.Entry, dims: []const usize) void {
    e.rank = @intCast(dims.len);
    e.end = e.dtype.size();
    for (dims, 0..) |d, i| {
        e.shape[i] = d;
        e.end *= d;
    }
}

test "glm_ax: the map takes every tensor of the pinned pack and its MTP head, and nothing is left" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c = try cfg.parse(a, fx.config);
    const table = try fx.unfold(a);
    const r = try map.check(a, &c, table, .{});
    try t.expectEqual(@as(?map.Refusal, null), r.refusal(.{}));
    try t.expect(r.head);
    try t.expectEqual(@as(usize, fx.tensors), r.expected);
    try t.expectEqual(table.count(), r.expected);
    try t.expectEqual(@as(u64, fx.bytes), r.bytes);
    try t.expectEqual(@as(usize, 0), r.width.items.len + r.missing.items.len + r.wrong.items.len + r.unknown.items.len);
}

test "glm_ax: without the head, drafts on is refused as GlmMtpHeadMissing; drafts off leaves the head's tensors out" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c = try cfg.parse(a, fx.config);
    const whole = try fx.unfold(a);
    const bare = try fx.without(a, whole, map.head);
    try t.expectEqual(@as(usize, fx.tensors - fx.head_tensors), bare.count());
    const on = try map.check(a, &c, bare, .{});
    try t.expect(!on.head);
    try t.expectEqual(@as(?map.Refusal, error.GlmMtpHeadMissing), on.refusal(.{}));
    try t.expectEqual(@as(usize, 0), on.names(error.GlmMtpHeadMissing).len);
    for ([_]st.Header{ bare, whole }) |table| {
        const off = try map.check(a, &c, table, .{ .drafts = false });
        try t.expect(!off.head);
        try t.expectEqual(@as(?map.Refusal, null), off.refusal(.{ .drafts = false }));
        try t.expectEqual(@as(usize, fx.tensors - fx.head_tensors), off.expected);
        try t.expectEqual(@as(u64, fx.bytes - fx.head_bytes), off.bytes);
    }
}

test "glm_ax: a missing, retyped, reshaped or unknown tensor is refused by name" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c = try cfg.parse(a, fx.config);
    var table = try fx.unfold(a);
    try t.expect(table.orderedRemove("model.layers.3.self_attn.o_proj.scales"));
    table.getPtr("model.norm.weight").?.dtype = .f32;
    shaped(table.getPtr("model.layers.7.self_attn.kv_a_layernorm.weight").?, &.{576});
    shaped(table.getPtr("model.layers.9.self_attn.q_b_proj.biases").?, &.{ 16384, 16 });
    try table.put(a, "model.layers.3.self_attn.kv_b_proj.weight", table.get("lm_head.weight").?);
    const r = try map.check(a, &c, table, .{});
    try t.expectEqual(@as(?map.Refusal, error.MissingGlmTensor), r.refusal(.{}));
    try t.expectEqual(@as(usize, 1), r.missing.items.len);
    try t.expectEqualStrings("model.layers.3.self_attn.o_proj.scales", r.names(error.MissingGlmTensor)[0]);
    try t.expectEqual(@as(usize, 3), r.wrong.items.len);
    try t.expectEqualStrings("model.layers.7.self_attn.kv_a_layernorm.weight", r.wrong.items[0]);
    try t.expectEqualStrings("model.layers.9.self_attn.q_b_proj", r.wrong.items[1]);
    try t.expectEqualStrings("model.norm.weight", r.wrong.items[2]);
    try t.expectEqual(@as(usize, 1), r.unknown.items.len);
    try t.expectEqualStrings("model.layers.3.self_attn.kv_b_proj.weight", r.names(error.UnknownGlmTensor)[0]);
    try t.expectEqual(@as(usize, fx.tensors), r.expected);
}

test "glm_ax: an 8-bit or group-32 projection is refused as another width, by module" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c = try cfg.parse(a, fx.config);
    var table = try fx.unfold(a);
    shaped(table.getPtr(up ++ ".weight").?, &.{ 256, 2048, 1536 });
    shaped(table.getPtr("lm_head.scales").?, &.{ 154880, 192 });
    shaped(table.getPtr("lm_head.biases").?, &.{ 154880, 192 });
    const r = try map.check(a, &c, table, .{});
    try t.expectEqual(@as(?map.Refusal, error.UnsupportedGlmQuantization), r.refusal(.{}));
    try t.expectEqual(@as(usize, 2), r.width.items.len);
    try t.expectEqualStrings(up ++ " (8-bit, groups of 64)", r.width.items[0]);
    try t.expectEqualStrings("lm_head (4-bit, groups of 32)", r.width.items[1]);
    try t.expectEqual(@as(usize, 0), r.wrong.items.len);
}

test "glm_ax: the selection bias is fp32 or bf16 and no other type; a head missing a tensor is refused" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c = try cfg.parse(a, fx.config);
    var table = try fx.unfold(a);
    const bias = "mlp.gate.e_score_correction_bias";
    try t.expectEqual(st.DType.f32, table.get("model.layers.3." ++ bias).?.dtype);
    try t.expectEqual(st.DType.bf16, table.get("mtp." ++ bias).?.dtype);
    table.getPtr("model.layers.3." ++ bias).?.* = table.get("mtp." ++ bias).?;
    try t.expectEqual(@as(?map.Refusal, null), (try map.check(a, &c, table, .{})).refusal(.{}));
    const half = table.getPtr("model.layers.4." ++ bias).?;
    half.dtype = .f16;
    half.end = 512;
    const r = try map.check(a, &c, table, .{});
    try t.expectEqual(@as(?map.Refusal, error.UnexpectedGlmTensor), r.refusal(.{}));
    try t.expectEqualStrings("model.layers.4." ++ bias, r.names(error.UnexpectedGlmTensor)[0]);
    half.* = table.get("mtp." ++ bias).?;
    try t.expect(table.orderedRemove("mtp.shared_head_norm.weight"));
    const cut = try map.check(a, &c, table, .{});
    try t.expectEqual(@as(?map.Refusal, error.MissingGlmTensor), cut.refusal(.{}));
    try t.expectEqualStrings("mtp.shared_head_norm.weight", cut.missing.items[0]);
    try t.expect(table.orderedRemove(map.head_mark));
    const stray = try map.check(a, &c, table, .{});
    try t.expectEqual(@as(?map.Refusal, error.UnknownGlmTensor), stray.refusal(.{}));
    try t.expectEqual(@as(usize, fx.head_tensors - 2), stray.unknown.items.len);
}
