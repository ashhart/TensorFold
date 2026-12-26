//! Hybrid sliding-window plans: transformers' config.json rules, layer masks and the first key a row reads.
const std = @import("std");
const swa = @import("swa_layers.zig");
const t = std.testing;

fn plan(json: []const u8, layers: usize, context: u64) swa.Error!?swa.Plan {
    const parsed = std.json.parseFromSlice(std.json.Value, t.allocator, json, .{}) catch unreachable;
    defer parsed.deinit();
    return swa.fromConfig(swa.Fields.of(parsed.value.object), layers, context);
}

fn bits(p: swa.Plan) u8 {
    var out: u8 = 0;
    for (0..p.layers) |i| if (p.sliding.isSet(i)) {
        out |= @as(u8, 1) << @intCast(i);
    };
    return out;
}

const hybrid4 =
    \\{"sliding_window": 4, "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]}
;

test "swa: layer_types picks the sliding layers exactly and a window shorter than the context is kept" {
    const p = (try plan(hybrid4, 4, 64)).?;
    try t.expectEqual(@as(u32, 4), p.window);
    try t.expectEqual(@as(u8, 0b0111), bits(p));
    try t.expect(p.hybrid());
    try t.expectEqual(@as(usize, 1), p.full().count());
    try t.expect(p.full().isSet(3));
    const mistral = (try plan("{\"sliding_window\": 4}", 4, 64)).?;
    try t.expectEqual(@as(u8, 0b1111), bits(mistral));
    try t.expect(!mistral.hybrid());
    try t.expectEqual(@as(usize, 0), mistral.full().count());
    const unset = (try plan("{\"sliding_window\": 4, \"layer_types\": null}", 4, 64)).?;
    try t.expectEqual(@as(u8, 0b1111), bits(unset));
}

test "swa: configs that hide no key give no plan" {
    const cases = [_][]const u8{
        "{}",
        "{\"sliding_window\": null}",
        "{\"sliding_window\": 4, \"use_sliding_window\": false}",
        "{\"sliding_window\": 4, \"use_sliding_window\": false, \"max_window_layers\": 2}",
        "{\"sliding_window\": 0, \"use_sliding_window\": false, \"max_window_layers\": 2}",
        "{\"sliding_window\": 64}",
        "{\"sliding_window\": 65, \"layer_types\": [\"sliding_attention\", \"full_attention\", \"full_attention\", \"full_attention\"]}",
        "{\"sliding_window\": 4, \"layer_types\": [\"full_attention\", \"full_attention\", \"full_attention\", \"full_attention\"]}",
        "{\"layer_types\": [\"full_attention\", \"full_attention\", \"full_attention\", \"full_attention\"]}",
    };
    for (cases) |json| try t.expectEqual(@as(?swa.Plan, null), try plan(json, 4, 64));
    const longest = (try plan("{\"sliding_window\": 63}", 4, 64)).?;
    try t.expectEqual(@as(u32, 63), longest.window);
}

test "swa: malformed, unknown or contradictory window fields are refused by name" {
    const Case = struct { json: []const u8, err: swa.Error };
    const sliding_only = "\"layer_types\": [\"sliding_attention\", \"full_attention\", \"full_attention\", \"full_attention\"]";
    const cases = [_]Case{
        .{ .json = "{\"sliding_window\": 0}", .err = error.BadSlidingWindow },
        .{ .json = "{\"sliding_window\": -4}", .err = error.BadSlidingWindow },
        .{ .json = "{\"sliding_window\": \"4\"}", .err = error.BadSlidingWindow },
        .{ .json = "{\"sliding_window\": 4.0}", .err = error.BadSlidingWindow },
        .{ .json = "{\"sliding_window\": 4, \"use_sliding_window\": 1}", .err = error.BadSlidingWindow },
        .{ .json = "{\"sliding_window\": 4, \"layer_types\": [\"sliding_attention\"]}", .err = error.BadSlidingWindow },
        .{ .json = "{\"sliding_window\": 4, \"layer_types\": \"sliding_attention\"}", .err = error.BadSlidingWindow },
        .{ .json = "{\"sliding_window\": 4, \"layer_types\": [1, 2, 3, 4]}", .err = error.BadSlidingWindow },
        .{ .json = "{\"sliding_window\": 4, \"layer_types\": [\"chunked_attention\", \"full_attention\", \"full_attention\", \"full_attention\"]}", .err = error.UnsupportedLayerType },
        .{ .json = "{" ++ sliding_only ++ "}", .err = error.AmbiguousSlidingWindow },
        .{ .json = "{\"sliding_window\": 4, \"use_sliding_window\": false, " ++ sliding_only ++ "}", .err = error.AmbiguousSlidingWindow },
        .{ .json = "{\"sliding_window\": 4, \"max_window_layers\": 2}", .err = error.AmbiguousSlidingWindow },
    };
    for (cases) |c| try t.expectError(c.err, plan(c.json, 4, 64));
    try t.expectError(error.BadSlidingWindow, plan("{\"sliding_window\": 4}", 0, 64));
    try t.expectError(error.BadSlidingWindow, plan("{\"sliding_window\": 4}", swa.max_layers + 1, 64));
}

test "swa: a sliding row reads exactly the window's newest keys and a full row reads every key" {
    const p = (try plan(hybrid4, 4, 64)).?;
    const Row = struct { layer: usize, pos: usize, first: usize };
    const rows = [_]Row{
        .{ .layer = 0, .pos = 0, .first = 0 },   .{ .layer = 0, .pos = 3, .first = 0 },
        .{ .layer = 0, .pos = 4, .first = 1 },   .{ .layer = 2, .pos = 9, .first = 6 },
        .{ .layer = 3, .pos = 9, .first = 0 },   .{ .layer = 3, .pos = 63, .first = 0 },
        .{ .layer = 1, .pos = 63, .first = 60 },
    };
    for (rows) |r| {
        try t.expectEqual(r.first, p.firstKey(r.layer, r.pos));
        try t.expectEqual(r.first, swa.firstKey(p, r.layer, r.pos));
        try t.expectEqual(@as(usize, 0), swa.firstKey(null, r.layer, r.pos));
    }
}

test "swa: a mask plan keeps only in-range layers and the same context rule" {
    var m: swa.Mask = .empty;
    m.set(1);
    const p = (try swa.fromMask(4, m, 3, 64)).?;
    try t.expectEqual(@as(u8, 0b010), bits(p));
    try t.expectEqual(@as(?swa.Plan, null), try swa.fromMask(64, m, 3, 64));
    try t.expectEqual(@as(?swa.Plan, null), try swa.fromMask(0, m, 3, 64));
    try t.expectEqual(@as(?swa.Plan, null), try swa.fromMask(4, .empty, 3, 64));
    m.set(3);
    try t.expectError(error.BadSlidingWindow, swa.fromMask(4, m, 3, 64));
    try t.expectError(error.BadSlidingWindow, swa.fromMask(1 << 32, .full, swa.max_layers, 1 << 40));
}
