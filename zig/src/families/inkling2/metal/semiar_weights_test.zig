//! Semi-AR weights: the BF16 bundle a synthetic shard's 84 tensors are read from, verbatim at their payload offsets.
const std = @import("std");
const t = std.testing;
const st = @import("core").safetensors;
const c = @import("../semiar_config.zig");
const manifest = @import("../semiar_manifest.zig");
const weights = @import("semiar_weights.zig");

const Shape = @TypeOf(manifest.globals[0]);
const Named = struct { name: []const u8, s: Shape };

/// The manifest's 84 tensors in the format's own order, or in the name order both public shards are written in.
fn tensors(a: std.mem.Allocator, alphabetical: bool) ![]Named {
    var list: std.ArrayList(Named) = .empty;
    for (manifest.globals) |s| try list.append(a, .{ .name = s.name, .s = s });
    for (0..c.layers_n) |index| for (manifest.layer) |s| {
        try list.append(a, .{ .name = try std.fmt.allocPrint(a, "layers.{d}.{s}", .{ index, s.name }), .s = s });
    };
    const items = try list.toOwnedSlice(a);
    if (alphabetical) std.mem.sort(Named, items, {}, struct {
        fn less(_: void, x: Named, y: Named) bool {
            return std.mem.lessThan(u8, x.name, y.name);
        }
    }.less);
    return items;
}

fn elements(s: Shape) usize {
    var n: usize = 1;
    for (s.dims) |d| n *= d;
    return n;
}

/// A header of `list`'s tensors with contiguous ranges in `list`'s order, as the loader indexes a shard.
fn header(a: std.mem.Allocator, list: []const Named) !*st.Header {
    const names = try a.create(st.Header);
    names.* = .empty;
    var at: usize = 0;
    for (list) |e| {
        var shape: [st.max_rank]usize = @splat(1);
        for (e.s.dims, 0..) |d, i| shape[i] = d;
        const bytes = elements(e.s) * 2;
        try names.put(a, e.name, .{
            .dtype = .bf16,
            .rank = @intCast(e.s.dims.len),
            .shape = shape,
            .begin = at,
            .end = at + bytes,
        });
        at += bytes;
    }
    return names;
}

/// The bundle's tensors in the manifest's order.
fn all(b: *const weights.Bundle, out: *[manifest.tensor_count]weights.Tensor) []weights.Tensor {
    var i: usize = 0;
    inline for (@typeInfo(weights.Globals).@"struct".field_names) |name| {
        out[i] = @field(b.globals, name);
        i += 1;
    }
    for (b.layers) |layer| inline for (@typeInfo(weights.Layer).@"struct".field_names) |name| {
        out[i] = @field(layer, name);
        i += 1;
    };
    return out;
}

test "Semi-AR weights: every BF16 tensor stays at its shard payload offset, 1,000,592,896 bytes in all" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]bool{ false, true }) |alphabetical| {
        const names = try header(a, try tensors(a, alphabetical));
        const b = try weights.Bundle.plan(names);
        try t.expectEqual(@as(usize, 1_000_592_896), b.bytes);
        var out: [manifest.tensor_count]weights.Tensor = undefined;
        var top: usize = 0;
        for (all(&b, &out), try tensors(a, false)) |tensor, e| {
            const entry = names.get(e.name) orelse return error.TestUnexpectedResult;
            try t.expectEqual(@as(u32, @intCast(entry.begin)), tensor.offset);
            try t.expectEqual(@as(u32, @intCast(entry.end - entry.begin)), tensor.bytes);
            try t.expect(@as(usize, tensor.offset) + tensor.bytes <= b.bytes);
            top = @max(top, @as(usize, tensor.offset) + tensor.bytes);
        }
        try t.expectEqual(b.bytes, top);
        // The name-ordered shard lists the selector's projection first and the injector's projection last.
        if (alphabetical) try t.expectEqual(b.bytes - @as(usize, b.globals.tok_proj.bytes), b.globals.tok_proj.offset);
    }
}

test "Semi-AR weights: a header missing a tensor or past 32-bit offsets is refused by name" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const names = try header(a, try tensors(a, true));
    var missing = try names.clone(a);
    try t.expect(missing.orderedRemove("layers.3.self_attn.k_norm.weight"));
    try t.expectError(error.SemiARWeightsTensor, weights.Bundle.plan(&missing));
    var oversize = try names.clone(a);
    oversize.getPtr("fc.weight").?.begin = @as(usize, std.math.maxInt(u32)) + 1;
    oversize.getPtr("fc.weight").?.end = @as(usize, std.math.maxInt(u32)) + 3;
    try t.expectError(error.SemiARWeightsOversize, weights.Bundle.plan(&oversize));
}
