//! The XPU checkpoint check on a sparse copy of the published Qwen4-35B-A3B FP8 layout: it passes, and each refusal.
const std = @import("std");
const checkpoint = @import("xpu_checkpoint.zig");
const ple = @import("xpu_ple.zig");
const Fixture = @import("xpu_checkpoint_fixture.zig").Fixture;
const Edit = @import("xpu_checkpoint_fixture.zig").Edit;
const t = std.testing;
const a = t.allocator;
const ngram = "model.language_model.layers.1.ple.ple_embedding.";

fn run(e: Edit, why: *checkpoint.Why) !checkpoint.Report {
    var f = try Fixture.init(a, e);
    defer f.deinit(a);
    return checkpoint.check(a, t.io, f.root, why);
}

fn refuses(want: anyerror, e: Edit) !void {
    var why: checkpoint.Why = .{};
    try t.expectError(want, run(e, &why));
}

test "XPU checkpoint check: the published Qwen4 FP8 layout passes, whole PLE rows equal to every chunking" {
    var why: checkpoint.Why = .{};
    const r = try run(.{}, &why);
    try t.expectEqual(@as(usize, 40 * 256 * 3), r.experts);
    try t.expectEqual(@as(usize, 128), r.ple_shards);
    try t.expectEqual(@as(usize, 128 * 1250028 * 128), r.ple_bytes);
    try t.expectEqual(@as(usize, 2048), r.width);
    try t.expectEqual(@as(usize, 32), r.splits); // 2^5 splits of 6 tokens: seams 1..5, the EOS seam (3) among them
}

test "XPU checkpoint check: an expert matrix missing, of another dtype or shape is refused by name" {
    const gate = "model.language_model.layers.39.mlp.experts.255.gate_proj.weight";
    var why: checkpoint.Why = .{};
    try t.expectError(error.MissingTensor, run(.{ .drop = gate }, &why));
    try t.expect(std.mem.indexOf(u8, why.text(), "layers.39.mlp.experts.255.gate_proj") != null);
    why = .{};
    try t.expectError(error.UnexpectedTensor, run(.{ .dtype = .{ .name = gate, .dtype = "BF16" } }, &why));
    try t.expect(std.mem.indexOf(u8, why.text(), "gate_proj.weight") != null);
    why = .{};
    try t.expectError(error.UnexpectedTensor, run(.{ .shape = .{ .name = "model.language_model.layers.0.mlp.experts.0.down_proj.weight_scale_inv", .shape = &.{ 16, 8 } } }, &why));
    try t.expect(std.mem.indexOf(u8, why.text(), "down_proj.weight_scale_inv") != null);
}

test "XPU checkpoint check: the PLE scale and hash vectors are refused when missing or of another shape" {
    try refuses(error.MissingTensor, .{ .drop = ngram ++ "ngram_embedding.weight_scale" });
    try refuses(error.MissingTensor, .{ .drop = ngram ++ "layer_multipliers" });
    try refuses(error.UnexpectedTensor, .{ .shape = .{ .name = ngram ++ "ngram_heads_offsets", .shape = &.{15} } });
    try refuses(error.UnexpectedTensor, .{ .shape = .{ .name = ngram ++ "ngram_embedding.shard_7.weight", .shape = &.{ 1250027, 128 } } });
}

test "XPU checkpoint check: an empty head, a gap between heads, a table too short or a bad scale is refused" {
    try refuses(error.UnexpectedTensor, .{ .size = .{ .head = 15, .value = 0 } }); // the last head: no offset after it
    try refuses(error.UnexpectedTensor, .{ .offset = .{ .head = 5, .value = 1 } });
    // the heads sum to 160003086 rows of the table's 160003584: 499 more is one row past its end
    try refuses(error.UnexpectedTensor, .{ .grow = .{ .head = 15, .by = 499 } });
    for ([_]u16{ 0x7fc0, 0x0000, 0xbf80 }) |bits| try refuses(error.UnexpectedTensor, .{ .scale = bits }); // NaN, 0, -1
}

test "XPU checkpoint check: all-zero gathered rows and a refused geometry stop the check" {
    try refuses(error.EmptyPleRows, .{ .rows = false });
    const config = @import("xpu_checkpoint_fixture.zig").config;
    const at = std.mem.indexOf(u8, config, "\"vocab_size\": 248320").?;
    const off_by_one = try std.mem.concat(a, u8, &.{ config[0..at], "\"vocab_size\": 248321", config[at + 20 ..] });
    defer a.free(off_by_one);
    try refuses(error.UnsupportedXpuFlashNextShape, .{ .config = off_by_one });
}

test "XPU checkpoint check: PLE rows in every chunking equal one whole call, ordinary seams and the EOS seam" {
    var f = try Fixture.init(a, .{});
    defer f.deinit(a);
    var g = try ple.Ngram.initWithFormat(a, t.io, f.root, true);
    defer g.deinit();
    const ids = checkpoint.tokens(g.hash.eos);
    const whole = try a.alloc(u16, ids.len * g.width());
    defer a.free(whole);
    var history = [_]i64{ g.hash.eos, g.hash.eos };
    try g.rows(&history, &ids, whole);
    try t.expect(!std.mem.allEqual(u16, whole, 0));
    try t.expectEqual(@as(usize, 32), try checkpoint.seams(a, &g, &ids, whole, history));
}
