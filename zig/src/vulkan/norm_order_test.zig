//! Pin the published lane-zero expression to the original 256-lane tree; this evaluates no floating-point values.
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
    }
}
