//! model.safetensors.index.json against the tensor map: the release map admitted, every wrong map refused by name.
const std = @import("std");
const cfg = @import("config.zig");
const layout = @import("layout.zig");
const index = @import("index.zig");
const fixture = @import("fixture.zig");
const t = std.testing;

const Map = struct {
    /// Names added after the specs, each in the first shard.
    extra: []const []const u8 = &.{},
    /// A spec left out by name.
    drop: ?[]const u8 = null,
    /// The metadata object's text, or none.
    metadata: ?[]const u8 = null,
    /// The shard file the second half of the specs goes to.
    second: []const u8 = "model-00002-of-00002.safetensors",
};

/// An index over `list`: the first half of the specs in one shard, the rest in another, then `m.extra`.
fn indexJson(a: std.mem.Allocator, list: []const layout.Spec, m: Map) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(a);
    defer out.deinit();
    const w = &out.writer;
    try w.writeAll("{");
    if (m.metadata) |text| try w.print("\"metadata\": {s}, ", .{text});
    try w.writeAll("\"weight_map\": {");
    var first = true;
    for (list, 0..) |s, i| {
        if (m.drop) |d| if (std.mem.eql(u8, d, s.name)) continue;
        const file = if (i < list.len / 2) "model-00001-of-00002.safetensors" else m.second;
        try w.print("{s}\"{s}\": \"{s}\"", .{ if (first) "" else ", ", s.name, file });
        first = false;
    }
    for (m.extra) |name| try w.print(", \"{s}\": \"model-00001-of-00002.safetensors\"", .{name});
    try w.writeAll("}}");
    return out.toOwnedSlice();
}

fn release(a: std.mem.Allocator, json: []const u8) !struct { cfg.Config, []layout.Spec } {
    const c = try fixture.parse(json);
    return .{ c, try layout.specs(a, c) };
}

fn expectRefused(list: []const layout.Spec, c: cfg.Config, json: []const u8, want: anyerror, part: []const u8) !void {
    var p: index.Problem = .{};
    if (index.check(t.allocator, list, c, json, &p)) |_| return error.Admitted else |e| {
        if (e != want or std.mem.indexOf(u8, p.text(), part) == null) {
            std.debug.print("got {s} \"{s}\", want {s} naming \"{s}\"\n", .{ @errorName(e), p.text(), @errorName(want), part });
            return error.WrongRefusal;
        }
    }
}

const featurizer = [_][]const u8{ "preprocessor.featurizer.fb", "preprocessor.featurizer.window" };

test "both releases' maps are admitted; total_size may not undercut the map's BF16 bytes" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // the Hub's BF16 parameter totals, featurizer included (layout_test ties them to the specs)
    for ([_]struct { []const u8, u64 }{
        .{ @embedFile("fixtures/transcribe-2.0.config.json"), 2_147_302_279 },
        .{ @embedFile("fixtures/transcribe-2.0-nano.config.json"), 456_018_823 },
    }) |r| {
        const c, const list = try release(a, r[0]);
        const model = 2 * (r[1] - (128 * 257 + 400));
        var p: index.Problem = .{};
        for ([_]?[]const u8{ null, "{}", try std.fmt.allocPrint(a, "{{\"total_size\": {d}}}", .{2 * r[1]}) }) |meta| {
            const s = try index.check(t.allocator, list, c, try indexJson(a, list, .{ .extra = &featurizer, .metadata = meta }), &p);
            try t.expectEqual(index.Shards{ .files = 2, .model_bytes = model }, s);
        }
        const exact = try std.fmt.allocPrint(a, "{{\"total_size\": {d}}}", .{model});
        _ = try index.check(t.allocator, list, c, try indexJson(a, list, .{ .metadata = exact }), &p);
        const short = try std.fmt.allocPrint(a, "{{\"total_size\": {d}}}", .{model - 1});
        try expectRefused(list, c, try indexJson(a, list, .{ .metadata = short }), error.BadIndex, "is below the");
        const one = try index.check(t.allocator, list, c, try indexJson(a, list, .{ .second = "model-00001-of-00002.safetensors" }), &p);
        try t.expectEqual(@as(usize, 1), one.files);
    }
}

test "a missing or extra tensor is refused by name; featurizer, step counters and a tied head are not extra" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c, const list = try release(a, fixture.tiny);
    var p: index.Problem = .{};
    const skipped = featurizer ++ [_][]const u8{ "model.encoder.layers.0.conv.norm.num_batches_tracked", "proj_out.weight" };
    _ = try index.check(t.allocator, list, c, try indexJson(a, list, .{ .extra = &skipped }), &p);
    try expectRefused(list, c, try indexJson(a, list, .{ .drop = "model.decoder.norm.weight" }), error.MissingTensor, "model.decoder.norm.weight: missing");
    try expectRefused(list, c, try indexJson(a, list, .{ .drop = list[0].name }), error.MissingTensor, list[0].name);
    for ([_][]const u8{ "model.decoder.norm.bias", "model.encoder.layers.0.feed_forward1.gate_proj.num_batches_tracked", "lm_head.weight" }) |extra| {
        try expectRefused(list, c, try indexJson(a, list, .{ .extra = &.{extra} }), error.ExtraTensor, extra);
    }
    // an untied head is a spec: missing from the map it is refused, and the flipped config has one
    const cu, const lu = try release(a, fixture.flipped);
    try t.expect(layout.find(lu, "proj_out.weight") != null);
    try expectRefused(lu, cu, try indexJson(a, lu, .{ .drop = "proj_out.weight" }), error.MissingTensor, "proj_out.weight");
}

test "shard names must be one .safetensors file beside the index" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c, const list = try release(a, fixture.tiny);
    const bad = [_][]const u8{
        "../model.safetensors",   "shards/model.safetensors", "C:model.safetensors", "..\\\\model.safetensors",
        ".safetensors",           ".hidden.safetensors",      "model.bin",           "",
        "model.safetensors.part", "model\\u0000.safetensors",
    };
    for (bad) |file| {
        const second = try std.fmt.allocPrint(a, "{s}", .{file});
        try expectRefused(list, c, try indexJson(a, list, .{ .second = second }), error.BadIndex, "is not one .safetensors file");
    }
    try t.expect(index.plainFile("model-00001-of-00002.safetensors"));
    try t.expect(index.plainFile("m.safetensors"));
    const long: [244]u8 = @splat('a');
    try t.expect(!index.plainFile(try std.mem.concat(a, u8, &.{ &long, ".safetensors" })));
    try t.expect(index.plainFile(try std.mem.concat(a, u8, &.{ long[1..], ".safetensors" })));
}

test "a map that is not one is refused, naming what is wrong" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c, const list = try release(a, fixture.tiny);
    const name = list[0].name;
    const cases = [_]struct { []const u8, []const u8 }{
        .{ "{\"weight_map\": ", "not JSON" },
        .{ "[]", "not an object" },
        .{ "{}", "weight_map is missing" },
        .{ "{\"weight_map\": []}", "weight_map is not an object" },
        .{ try std.fmt.allocPrint(a, "{{\"weight_map\": {{\"{s}\": 7}}}}", .{name}), "is not one .safetensors file" },
        .{ try std.fmt.allocPrint(a, "{{\"weight_map\": {{\"{s}\": \"a.safetensors\", \"{s}\": \"b.safetensors\"}}}}", .{ name, name }), "DuplicateField" },
    };
    for (cases) |cs| try expectRefused(list, c, cs[0], error.BadIndex, cs[1]);
    for ([_][]const u8{ "[]", "{\"total_size\": -1}", "{\"total_size\": 1.5}", "{\"total_size\": \"9\"}" }) |meta| {
        try expectRefused(list, c, try indexJson(a, list, .{ .metadata = meta }), error.BadIndex, "metadata");
    }
}

test "the index check never leaks when allocation fails" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c, const list = try release(a, fixture.tiny);
    const json = try indexJson(a, list, .{ .extra = &featurizer });
    try t.checkAllAllocationFailures(t.allocator, struct {
        fn run(gpa: std.mem.Allocator, l: []const layout.Spec, cc: cfg.Config, j: []const u8) !void {
            var p: index.Problem = .{};
            _ = try index.check(gpa, l, cc, j, &p);
        }
    }.run, .{ list, c, json });
}
