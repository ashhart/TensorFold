//! The tensor map against the Hub's parameter totals of both releases, and header refusals by tensor name.
const std = @import("std");
const cfg = @import("config.zig");
const layout = @import("layout.zig");
const weights = @import("weights.zig");
const fixture = @import("fixture.zig");
const t = std.testing;

/// The NeMo featurizer the releases also store: a [1, 128, 257] filterbank and a 400-sample window.
const featurizer = 128 * 257 + 400;

fn params(json: []const u8) !u64 {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const c = try fixture.parse(json);
    return layout.params(try layout.specs(arena.allocator(), c));
}

test "the map's parameters plus the featurizer's are the Hub's BF16 totals of both releases" {
    // the Hub's safetensors metadata: 2,147,302,279 and 456,018,823 BF16 parameters, nothing in another dtype
    try t.expectEqual(@as(u64, 2_147_302_279), try params(@embedFile("fixtures/transcribe-2.0.config.json")) + featurizer);
    try t.expectEqual(@as(u64, 456_018_823), try params(@embedFile("fixtures/transcribe-2.0-nano.config.json")) + featurizer);
}

test "the map names the reference's modules with their shapes" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const c = try fixture.parse(@embedFile("fixtures/transcribe-2.0.config.json"));
    const list = try layout.specs(arena.allocator(), c);
    const cases = [_]struct { []const u8, []const usize }{
        .{ "model.encoder.subsampler.layers.0.weight", &.{ 256, 1, 3, 3 } },
        .{ "model.encoder.subsampler.layers.5.weight", &.{ 256, 1, 3, 3 } },
        .{ "model.encoder.subsampler.layers.6.weight", &.{ 256, 256, 1, 1 } },
        .{ "model.encoder.subsampler.linear.weight", &.{ 1280, 4096 } },
        .{ "model.encoder.layers.47.self_attn.o_proj.bias", &.{1280} },
        .{ "model.encoder.layers.0.self_attn.q_norm.weight", &.{160} },
        .{ "model.encoder.layers.0.conv.pointwise_conv1.weight", &.{ 2560, 1280, 1 } },
        .{ "model.encoder.layers.0.conv.depthwise_conv.weight", &.{ 1280, 1, 9 } },
        .{ "model.encoder.layers.0.conv.norm.running_var", &.{1280} },
        .{ "model.encoder.layers.0.feed_forward2.down_proj.bias", &.{1280} },
        .{ "model.decoder.layers.7.self_attn.k_proj.weight", &.{ 512, 1024 } },
        .{ "model.decoder.layers.7.encoder_attn.k_proj.weight", &.{ 1024, 1024 } },
        .{ "model.multi_modal_projector.linear.weight", &.{ 1024, 1280 } },
        .{ "alignment_head.word_timestamp_head.8.weight", &.{ 14965, 1280, 1 } },
        .{ "alignment_head.projector.subframe_embeddings", &.{ 8, 256 } },
        .{ "alignment_head.projector.mel_projection.weight", &.{ 256, 128, 5 } },
        .{ "alignment_head.word_boundary_head.blocks.3.conv.weight", &.{ 256, 256, 5 } },
        .{ "alignment_head.word_boundary_head.classifier.weight", &.{ 2, 256, 1 } },
    };
    for (cases) |cs| {
        const s = layout.find(list, cs[0]) orelse {
            std.debug.print("missing {s}\n", .{cs[0]});
            return error.Missing;
        };
        try t.expectEqualSlices(usize, cs[1], s.shape[0..s.rank]);
    }
    for ([_][]const u8{ "proj_out.weight", "model.encoder.layers.0.self_attn.q_proj.bias", "model.decoder.layers.0.mlp.up_proj.bias", "model.decoder.layers.0.self_attn.o_proj.bias" }) |absent|
        try t.expect(layout.find(list, absent) == null);
}

fn loadRefusal(c: cfg.Config, image: []const u8) ![]const u8 {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var store: weights.Store = .{};
    var p: layout.Problem = .{};
    if (weights.load(arena.allocator(), c, image, &store, &p)) |_| return error.Admitted else |_| {}
    return t.allocator.dupe(u8, p.text());
}

fn expectImageRefused(c: cfg.Config, image: []const u8, part: []const u8) !void {
    const why = try loadRefusal(c, image);
    defer t.allocator.free(why);
    if (std.mem.indexOf(u8, why, part) == null) {
        std.debug.print("refusal \"{s}\" does not name \"{s}\"\n", .{ why, part });
        return error.WrongRefusal;
    }
}

/// The image with the first `from` in its header replaced by `to` (same length, so offsets stay valid).
fn patched(image: []const u8, from: []const u8, to: []const u8) ![]u8 {
    std.debug.assert(from.len == to.len);
    const out = try t.allocator.dupe(u8, image);
    const hlen: usize = @intCast(std.mem.readInt(u64, image[0..8], .little));
    const at = std.mem.indexOf(u8, out[8..][0..hlen], from) orelse return error.NoSuchText;
    @memcpy(out[8 + at ..][0..to.len], to);
    return out;
}

test "a header is refused naming the tensor that is missing, extra, reshaped or retyped" {
    const c = try fixture.parse(fixture.tiny);
    const image = try fixture.image(t.allocator, c, 1, .{});
    defer t.allocator.free(image);
    const cases = [_][3][]const u8{
        .{ "\"model.encoder.out_norm.weight\"", "\"model.encoder.out_norm.weighx\"", "model.encoder.out_norm.weighx" },
        .{ "\"model.decoder.norm.weight\":{\"dtype\":\"BF16\"", "\"model.decoder.norm.weight\":{\"dtype\":\"F16\" ", "model.decoder.norm.weight: stored in another dtype" },
        .{ "\"model.decoder.norm.weight\":{\"dtype\":\"BF16\",\"shape\":[16]", "\"model.decoder.norm.weight\":{\"dtype\":\"BF16\",\"shape\":[ 8]", "model.decoder.norm.weight" },
        .{ "\"alignment_head.projector.subframe_embeddings\"", "\"alignment_head.projector.subframe_embeddingz\"", "subframe_embeddingz: not a tensor" },
    };
    for (cases) |cs| {
        const bad = try patched(image, cs[0], cs[1]);
        defer t.allocator.free(bad);
        // the reshaped norm no longer spans its bytes: the safetensors parser refuses it before the layout does
        if (std.mem.indexOf(u8, cs[1], "[ 8]") != null) {
            var arena: std.heap.ArenaAllocator = .init(t.allocator);
            defer arena.deinit();
            var store: weights.Store = .{};
            var p: layout.Problem = .{};
            try t.expectError(error.BadSafetensors, weights.load(arena.allocator(), c, bad, &store, &p));
            continue;
        }
        try expectImageRefused(c, bad, cs[2]);
    }
}

test "a reshaped tensor of the same size is refused by the layout, naming both shapes" {
    const c = try fixture.parse(fixture.tiny);
    const image = try fixture.image(t.allocator, c, 2, .{});
    defer t.allocator.free(image);
    // [24, 16] -> [16, 24]: the same bytes, the wrong layout
    const bad = try patched(image, "\"model.encoder.layers.0.feed_forward1.gate_proj.weight\":{\"dtype\":\"BF16\",\"shape\":[24,16]", "\"model.encoder.layers.0.feed_forward1.gate_proj.weight\":{\"dtype\":\"BF16\",\"shape\":[16,24]");
    defer t.allocator.free(bad);
    try expectImageRefused(c, bad, "gate_proj.weight: shape { 16, 24 }, the config implies { 24, 16 }");
}

test "featurizer tensors and BatchNorm step counters are dropped; a tied head must equal the embedding" {
    const c = try fixture.parse(fixture.tiny);
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]fixture.Extra{ .{}, .{ .counters = true }, .{ .stored_head = .equal } }) |extra| {
        const image = try fixture.image(a, c, 3, extra);
        var store: weights.Store = .{};
        var p: layout.Problem = .{};
        try weights.load(a, c, image, &store, &p);
        try t.expect(store.map.get("preprocessor.featurizer.fb") == null);
        const w = try weights.bind(a, c, &store);
        try t.expectEqual(w.embed.ptr, w.head.ptr);
    }
    const image = try fixture.image(a, c, 3, .{ .stored_head = .different });
    var store: weights.Store = .{};
    var p: layout.Problem = .{};
    try weights.load(a, c, image, &store, &p);
    try t.expectError(error.UntiedHead, weights.bind(a, c, &store));
}

test "an untied config needs its own proj_out" {
    const c = try fixture.parse(fixture.flipped);
    const image = try fixture.image(t.allocator, c, 4, .{});
    defer t.allocator.free(image);
    const bad = try patched(image, "\"proj_out.weight\"", "\"proj_out.weighx\"");
    defer t.allocator.free(bad);
    try expectImageRefused(c, bad, "proj_out.weighx: not a tensor");
}
