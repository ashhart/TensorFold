//! Gemma 4 MoE's CUDA catalogue. Selection outputs have no accumulator; their projection is checked separately.
const std = @import("std");
const c = @import("contract.zig");
const registry = @import("registry.zig");
pub const ref = @import("gemma_moe_ref.zig");
pub const Kind = enum { prep, router, topk, up_w1, up_w4, down_w1, down_w4, pre_up, pre_down, combine, head, reduce };
pub const symbols = [_][:0]const u8{
    "tf_gemma4_moe_prep",         "tf_gemma4_router_bf16",      "tf_gemma4_router_topk",
    "tf_gemma4_moe_up_w1",        "tf_gemma4_moe_up_w4",        "tf_gemma4_moe_down_w1",
    "tf_gemma4_moe_down_w4",      "tf_gemma4_moe_pre_up",       "tf_gemma4_moe_pre_down",
    "tf_gemma4_moe_combine_tail", "tf_gemma4_head_argmax_part", "tf_gemma4_head_argmax_reduce",
};
const control_names = blk: {
    var names: [symbols.len][]const u8 = undefined;
    for (symbols, &names) |name, *out| out.* = "control: " ++ name ++ " drops a required input or output";
    break :blk names;
};
pub fn controlName(kind: Kind) []const u8 {
    return control_names[@backingInt(kind)];
}
pub fn portName(kind: Kind, port: usize) []const u8 {
    return switch (kind) {
        .prep => ([_][]const u8{ "tf_gemma4_moe_prep router", "tf_gemma4_moe_prep expert input", "tf_gemma4_moe_prep group sums" })[port],
        .combine => ([_][]const u8{ "tf_gemma4_moe_combine_tail hidden", "tf_gemma4_moe_combine_tail next", "tf_gemma4_moe_combine_tail group sums" })[port],
        else => symbol(kind),
    };
}
pub fn symbol(kind: Kind) [:0]const u8 {
    return symbols[@backingInt(kind)];
}
pub fn up(kind: Kind) bool {
    return kind == .up_w1 or kind == .up_w4 or kind == .pre_up;
}
pub fn threads(kind: Kind) u32 {
    return switch (kind) {
        .up_w1, .down_w1 => 32,
        .router, .topk, .up_w4, .down_w4, .head => 128,
        else => 256,
    };
}
pub fn shared(kind: Kind) u32 {
    return switch (kind) {
        .pre_up, .pre_down => 39168,
        .head => 35328,
        else => 0,
    };
}
fn depth(s: c.Shape) usize {
    return s.k + 32;
}
const rows = [_]usize{ 1, 16, 128, 2048 };
fn envelope(comptime n: usize, comptime k: usize) [rows.len]c.Shape {
    var out: [rows.len]c.Shape = undefined;
    for (rows, &out) |r, *s| s.* = .{ .rows = r, .n = n, .k = k };
    return out;
}
const point = envelope(2816, 8);
const router = envelope(128, 2816);
const route = envelope(128, 8);
const up_shapes = envelope(704, 2816);
const down_shapes = envelope(2816, 704);
const head_shapes = [_]c.Shape{
    .{ .rows = 1, .n = 262144, .k = 2816 },  .{ .rows = 16, .n = 262144, .k = 2560 },
    .{ .rows = 15, .n = 65, .k = 64 },       .{ .rows = 8, .n = 63, .k = 128 },
    .{ .rows = 16, .n = 129, .k = 128 },     .{ .rows = 1, .n = 262144, .k = 5376 },
    .{ .rows = 16, .n = 262144, .k = 3840 },
};
const reduce_shapes = [_]c.Shape{
    .{ .rows = 1, .n = 1, .k = 1 },   .{ .rows = 16, .n = 512, .k = 1 },
    .{ .rows = 8, .n = 255, .k = 1 }, .{ .rows = 15, .n = 257, .k = 1 },
};
pub fn spec(kind: Kind) c.Spec {
    var s: c.Spec = .{
        .name = symbol(kind),
        .accum = .f32,
        .depth = depth,
        .out = .bf16,
        .ops = 12,
        .mids = 8,
        .served = &point,
        .tiles = .{ .{ .size = 16 }, .{}, .{} },
        .sums = .{ .f16 = 0, .bf16 = 0, .why = "nonlinear/rounded outputs: reduced-accumulator separation is reported, not assumed", .exact = false },
    };
    switch (kind) {
        .prep, .combine => {},
        .router => {
            s.served = &router;
            s.mids = 0;
            s.ops = 0;
            s.sums = .{};
        },
        .topk => {
            s.served = &route;
            s.out = .f32;
            s.mids = 0;
            s.sums.why = "normalized softmax weights can hide reduced accumulator errors; both margins are reported";
            s.nan = .{ .stated = "finite softmax: lower-ID ties, renormalized scaled weights; invalid softmax: NaN weights, distinct in-range IDs, legal M=1 plan" };
        },
        .up_w1, .up_w4, .pre_up, .down_w1, .down_w4, .pre_down => {
            s.served = if (up(kind)) &up_shapes else &down_shapes;
            s.tiles = .{ .{ .size = if (kind == .pre_up or kind == .pre_down) 64 else 16 }, .{ .size = 128, .step = 32, .min = 32 }, .{ .size = 64, .step = 64, .min = 64 } };
        },
        .head => {
            s.served = &head_shapes;
            s.accum = .none;
            s.out = .raw;
            s.replaces = "affine4 gemvSeg(sk=1) + bf16 softcap + tf_round_bf16_argmax";
            s.nan = .{ .stated = "BF16 softcap precedes selection; OR NaN/+Inf/-Inf bits (1/2/4), any flag invalidates token; finite ties select lowest ID" };
            s.tiles = .{ .{ .size = 8 }, .{ .size = 64 }, .{} };
        },
        .reduce => {
            s.served = &reduce_shapes;
            s.accum = .none;
            s.out = .raw;
            s.replaces = "host PartPick merge (lowest finite token, OR all flags)";
            s.nan = .{ .stated = "invalid partial IDs are ignored, flags OR across all parts, any flag invalidates token" };
            s.tiles = .{ .{ .size = 8 }, .{ .size = 256 }, .{} };
        },
    }
    return s;
}
/// No compiler was available for these additions. Zero registers is explicitly unmeasured, never a receipt.
pub const records = blk: {
    var out: [symbols.len]registry.CudaRecord = undefined;
    for (std.enums.values(Kind), &out) |kind, *r| r.* = .{
        .launch = .{ .name = "gemma4_moe " ++ symbols[@backingInt(kind)], .symbol = symbol(kind), .image = "gemma4_moe", .threads = threads(kind), .dynamic = shared(kind), .min_sm = 80 },
        .usage = registry.none,
    };
    break :blk out;
};
test "Gemma MoE: twelve symbols have served contracts and honest pending launch records" {
    for (std.enums.values(Kind), records, 0..) |kind, r, i| {
        try std.testing.expectEqualStrings(symbol(kind), r.launch.symbol);
        try std.testing.expectEqualStrings("gemma4_moe", r.launch.image);
        try std.testing.expectEqual(threads(kind), r.launch.threads);
        try std.testing.expectEqual(@as(u32, 80), r.launch.min_sm);
        try std.testing.expectEqual(shared(kind), r.launch.dynamic);
        try std.testing.expect(std.meta.eql(registry.none, r.usage));
        for (symbols[0..i]) |old| try std.testing.expect(!std.mem.eql(u8, old, symbol(kind)));
        const s = spec(kind);
        const shapes = try c.shapes(std.testing.allocator, s);
        defer std.testing.allocator.free(shapes);
        try std.testing.expect(shapes.len >= s.served.len);
        try std.testing.expect(try registry.checkCuda(std.testing.allocator, &.{r}, true) > 0);
    }
}
test {
    _ = ref;
}

test "Gemma MoE: every symbol reaches the aggregate launch resolver exactly once" {
    for (symbols) |name| {
        var count: usize = 0;
        for (registry.all_cuda) |r| if (std.mem.eql(u8, name, r.launch.symbol)) {
            count += 1;
        };
        try std.testing.expectEqual(@as(usize, 1), count);
    }
    for ([_]Kind{ .head, .reduce }) |kind| try std.testing.expect(spec(kind).replaces != null);
}
