//! Pin the published expression and logical leaf coordinates to the original 256-lane tree.
const std = @import("std");
const sources = @import("vulkan_comp_sources");
const t = std.testing;
const add: u16 = 256;
const Tree = struct {
    ops: [511]u16 = undefined,
    len: usize = 0,
    fn push(s: *Tree, op: u16) !void {
        if (s.len == s.ops.len) return error.SourceFormat;
        s.ops[s.len] = op;
        s.len += 1;
    }
};
const Parser = struct {
    text: []const u8,
    at: usize = 0,
    fn space(p: *Parser) void {
        while (p.at < p.text.len and std.ascii.isWhitespace(p.text[p.at])) p.at += 1;
    }
    fn take(p: *Parser, token: []const u8) bool {
        p.space();
        if (!std.mem.startsWith(u8, p.text[p.at..], token)) return false;
        p.at += token.len;
        return true;
    }
    fn need(p: *Parser, token: []const u8) !void {
        if (!p.take(token)) return error.SourceFormat;
    }
    fn number(p: *Parser) !u16 {
        p.space();
        const start = p.at;
        while (p.at < p.text.len and std.ascii.isDigit(p.text[p.at])) p.at += 1;
        if (start == p.at) return error.SourceFormat;
        return std.fmt.parseInt(u16, p.text[start..p.at], 10);
    }
    fn expr(p: *Parser, tree: *Tree) anyerror!void {
        try p.atom(tree);
        while (p.take("+")) {
            try p.atom(tree);
            try tree.push(add);
        }
    }
    fn atom(p: *Parser, tree: *Tree) anyerror!void {
        if (p.take("(")) {
            try p.expr(tree);
            return p.need(")");
        }
        try p.need("red[");
        try p.need("lid");
        var offset: u16 = 0;
        if (p.take("+")) {
            offset = try p.number();
            try p.need("u");
        }
        try p.need("]");
        if (offset >= add) return error.GatherOrder;
        try tree.push(offset);
    }
};
fn between(text: []const u8, first: []const u8, last: []const u8) ![]const u8 {
    const start = (std.mem.indexOf(u8, text, first) orelse return error.SourceFormat) + first.len;
    const end = (std.mem.indexOf(u8, text[start..], last) orelse return error.SourceFormat) + start;
    return text[start..end];
}
fn original(tree: *Tree, base: u16, stride: u16) !void {
    if (stride == 256) return tree.push(base);
    try original(tree, base, stride * 2);
    try original(tree, base + stride, stride * 2);
    try tree.push(add);
}
fn gather(text: []const u8) !void {
    if (std.mem.count(
        u8,
        text,
        "#ifdef SUBGROUP_FOLD\n" ++
            "    const uint lid = gl_SubgroupID * 32u + gl_SubgroupInvocationID;\n" ++
            "#else\n    const uint lid = gl_LocalInvocationID.x;\n#endif",
    ) != 1) return error.SubgroupCoordinates;
    if (std.mem.indexOf(u8, text, "for (uint s = 128u; s > 0u; s >>= 1u)") == null or
        std.mem.indexOf(u8, text, "red[lid] += red[lid + s]") == null) return error.SourceFormat;
    const body = try between(text, "? ((red[lid]", ": 0.0;");
    // Include the consumed leading parentheses and first leaf in the expression being parsed.
    const expression = try std.mem.concat(t.allocator, u8, &.{ "((red[lid]", body });
    defer t.allocator.free(expression);
    var parser: Parser = .{ .text = expression };
    var got: Tree = .{};
    try parser.expr(&got);
    parser.space();
    if (parser.at != expression.len) return error.SourceFormat;
    var want: Tree = .{};
    try original(&want, 0, 32);
    if (!std.mem.eql(u16, got.ops[0..got.len], want.ops[0..want.len])) return error.GatherOrder;
}
fn masks(text: []const u8) !void {
    var p: Parser = .{ .text = try between(text, ": 0.0;", "if (lid == 0u) reduced = p;") };
    for ([_]u16{ 16, 8, 4, 2, 1 }) |mask| {
        for ([_][]const u8{ "p", "=", "p", "+", "subgroupShuffleXor", "(", "p", "," }) |token| try p.need(token);
        if (try p.number() != mask) return error.ShuffleMask;
        for ([_][]const u8{ "u", ")", ";" }) |token| try p.need(token);
    }
    p.space();
    if (p.at != p.text.len) return error.ShuffleMask;
}
test "norm ordered source: gather operands keep the tree's first three ordered levels" {
    inline for (.{ sources.fast_norm, sources.fast_norm_gated }) |text| try gather(text);
}
test "norm ordered source: all five shuffle masks keep the tree's remaining strides" {
    inline for (.{ sources.fast_norm, sources.fast_norm_gated }) |text| try masks(text);
}
test "norm ordered source: changed gather offset and shuffle mask controls are rejected" {
    inline for (.{ sources.fast_norm, sources.fast_norm_gated }) |text| {
        const offset = try std.mem.replaceOwned(u8, t.allocator, text, "red[lid + 128u]", "red[lid + 127u]");
        defer t.allocator.free(offset);
        try t.expectError(error.GatherOrder, gather(offset));
        const mask = try std.mem.replaceOwned(u8, t.allocator, text, "subgroupShuffleXor(p, 16u)", "subgroupShuffleXor(p, 8u)");
        defer t.allocator.free(mask);
        try t.expectError(error.ShuffleMask, masks(mask));
        const local = try std.mem.replaceOwned(u8, t.allocator, text, "gl_SubgroupID * 32u + gl_SubgroupInvocationID", "gl_LocalInvocationID.x");
        defer t.allocator.free(local);
        try t.expectError(error.SubgroupCoordinates, gather(local));
    }
}

fn treeSum(values: [256]f32) f32 {
    var red = values;
    inline for (.{ 128, 64, 32, 16, 8, 4, 2, 1 }) |stride| {
        for (0..stride) |i| red[i] += red[i + stride];
    }
    return red[0];
}

fn mappedFold(values: [256]f32, coordinates: [256]u16, explicit: bool) f32 {
    var red: [256]f32 = undefined;
    for (coordinates, 0..) |coordinate, invocation| {
        const lid = if (explicit) coordinate else invocation;
        red[lid] = values[lid];
    }
    var lanes: [256]f32 = undefined;
    for (coordinates, 0..) |coordinate, invocation| {
        const lid = if (explicit) coordinate else invocation;
        lanes[coordinate] = if (lid < 32)
            ((red[lid] + red[lid + 128]) + (red[lid + 64] + red[lid + 192])) +
                ((red[lid + 32] + red[lid + 160]) + (red[lid + 96] + red[lid + 224]))
        else
            0.0;
    }
    inline for (.{ 16, 8, 4, 2, 1 }) |mask| {
        const previous = lanes;
        for (&lanes, 0..) |*lane, coordinate| lane.* = previous[coordinate] + previous[coordinate ^ mask];
    }
    return lanes[if (explicit) 0 else coordinates[0]];
}

test "norm logical leaves and publisher preserve tree bits under invocation-to-subgroup permutations" {
    var identity: [256]u16 = undefined;
    for (&identity, 0..) |*coordinate, i| coordinate.* = @intCast(i);
    var swapped = identity;
    std.mem.swap(u16, &swapped[0], &swapped[1]);
    var permuted: [256]u16 = undefined;
    for (&permuted, 0..) |*coordinate, i| coordinate.* = @intCast((i * 73 + 19) % 256);
    var subgroup_swapped: [256]u16 = undefined;
    for (&subgroup_swapped, 0..) |*coordinate, i| coordinate.* = @intCast(i ^ 224);
    var trigger: [256]f32 = @splat(0.0);
    trigger[0] = 16777216.0;
    trigger[1] = 1.0;
    trigger[2] = 1.0;
    const want: u32 = @bitCast(treeSum(trigger));
    try t.expectEqual(want, @as(u32, @bitCast(mappedFold(trigger, identity, false))));
    try t.expect(want != @as(u32, @bitCast(mappedFold(trigger, swapped, false))));
    for ([_][256]u16{ identity, swapped, permuted, subgroup_swapped }) |mapping| {
        var seen: [256]bool = @splat(false);
        for (mapping) |coordinate| {
            try t.expect(!seen[coordinate]);
            seen[coordinate] = true;
        }
        try t.expectEqual(want, @as(u32, @bitCast(mappedFold(trigger, mapping, true))));
        for (0..16) |trial| {
            var values: [256]f32 = undefined;
            for (&values, 0..) |*v, i| {
                const mantissa: u32 = @intCast((i * 65537 + trial * 8191) & 0x7fffff);
                const exponent: u32 = @intCast((i + trial) % 48 + 103);
                v.* = @bitCast(mantissa | (exponent << 23));
            }
            try t.expectEqual(@as(u32, @bitCast(treeSum(values))), @as(u32, @bitCast(mappedFold(values, mapping, true))));
        }
    }
}
