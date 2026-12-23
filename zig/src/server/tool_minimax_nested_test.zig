//! MiniMax-M3 blocks whose values hold the same tags: the block's structure ends it, not the first closer.
const std = @import("std");
const json = @import("json");
const dsml_test = @import("tool_dsml_stream_test.zig");
const tool_lfm2 = @import("tool_lfm2.zig");
const tool_minimax = @import("tool_minimax.zig");
const tool_params = @import("tool_params.zig");
const tool_parse = @import("tool_parse.zig");
const tool_stream = @import("tool_stream.zig");
const work = @import("tool_scan_work.zig");
const Value = json.Value;
const Allocator = std.mem.Allocator;
const ns = tool_minimax.ns;

/// One MiniMax block calling write_file with `value` as its content.
fn call(comptime value: []const u8) []const u8 {
    return tool_minimax.open ++ "\n" ++ ns ++ "<invoke name=\"write_file\">" ++ ns ++ "<path>a.txt" ++ ns ++ "</path>" ++
        ns ++ "<content>" ++ value ++ ns ++ "</content>" ++ ns ++ "</invoke>\n" ++ tool_minimax.close;
}

const inner_call = tool_minimax.open ++ ns ++ "<invoke name=\"lookup\">" ++ ns ++ "<q>B" ++ ns ++ "</q>" ++ ns ++ "</invoke>" ++ tool_minimax.close;

/// Values that hold the block's own tags, balanced: each must come back byte for byte, as the one call's content.
const values = [_][]const u8{
    "A" ++ ns ++ "<content>B" ++ ns ++ "</content>C", // its own element, nested
    "A" ++ ns ++ "<content>B" ++ ns ++ "<content>C" ++ ns ++ "</content>D" ++ ns ++ "</content>E", // twice
    "A" ++ tool_minimax.open ++ "B" ++ tool_minimax.close ++ "C", // a call block's tags
    "A" ++ inner_call ++ "C", // a whole call, which must not be made
    "A" ++ inner_call ++ inner_call ++ "C",
    "A" ++ ns ++ "<invoke name=\"lookup\">" ++ ns ++ "<q>B" ++ ns ++ "</q>" ++ ns ++ "</invoke>C", // an invoke
    "A<minimax:tool_call><invoke name=\"x\"><parameter name=\"code\">B<parameter name=\"inner\">C</parameter>D</parameter></invoke></minimax:tool_call>E",
};

fn toolsOf(a: Allocator) ![]const Value {
    return (try json.parse(a, dsml_test.tools_text)).ok.array;
}

const Call = struct { name: []const u8, args: []const u8 };

/// The reply's calls, parsed whole as the non-streaming reply parses them.
fn callsOf(a: Allocator, text: []const u8, tools: []const Value) ![]const Call {
    const parsed = try tool_parse.parse(a, try tool_lfm2.dsml(a, try tool_minimax.dsml(a, text, tools), tools, true), tools, null);
    var calls: std.ArrayList(Call) = .empty;
    for (parsed.calls orelse &.{}) |c| {
        const f = c.get("function").?;
        try calls.append(a, .{ .name = f.get("name").?.string, .args = f.strField("arguments").? });
    }
    return calls.items;
}

/// One call to write_file with `value` as its content, and nothing else.
fn expectWrite(a: Allocator, calls: []const Call, value: []const u8) !void {
    try std.testing.expectEqual(@as(usize, 1), calls.len);
    try std.testing.expectEqualStrings("write_file", calls[0].name);
    const args = (try json.parseText(a, calls[0].args)).ok;
    try std.testing.expectEqualStrings("a.txt", args.get("path").?.string);
    try std.testing.expectEqualStrings(value, args.get("content").?.string);
}

/// The calls a stream sends as `text` arrives `step` bytes at a time, each prefix rewritten first when `rewrite`.
fn streamed(a: Allocator, text: []const u8, tools: []const Value, step: usize, rewrite: bool) ![]const Call {
    var s = try tool_stream.Streamer.init(a, tools);
    var rewriter: tool_minimax.Rewriter = .{}; // as the chat route rewrites each prefix
    var deltas: std.ArrayList(Value) = .empty;
    var n: usize = 0;
    while (n < text.len) {
        n = @min(text.len, n + step);
        const seen = if (rewrite) try rewriter.dsml(a, text[0..n], tools) else text[0..n];
        if (n < text.len) try s.feed(seen, &deltas) else try s.finish(seen, &deltas);
    }
    var calls: std.ArrayList(Call) = .empty;
    var args: std.ArrayList(u8) = .empty;
    for (deltas.items) |delta| for (delta.get("tool_calls").?.array) |one| {
        const f = one.get("function").?;
        if (one.get("id") != null) {
            if (calls.items.len > 0) calls.items[calls.items.len - 1].args = try args.toOwnedSlice(a);
            try calls.append(a, .{ .name = f.get("name").?.string, .args = "" });
        }
        if (f.strField("arguments")) |more| try args.appendSlice(a, more);
    };
    if (calls.items.len > 0) calls.items[calls.items.len - 1].args = args.items;
    return calls.items;
}

test "MiniMax nested: a value holding the block's own tags is one call's whole argument" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = try toolsOf(a);
    inline for (values) |v| {
        const text = "Writing it." ++ comptime call(v);
        try expectWrite(a, try callsOf(a, text, tools), v);
        const parsed = try tool_parse.parse(a, try tool_minimax.dsml(a, text, tools), tools, null);
        try std.testing.expectEqualStrings("Writing it.", parsed.content); // no closer or tail leaks out
    }
}

test "MiniMax nested: streams send the same one call at every split, raw or rewritten per prefix" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = try toolsOf(a);
    inline for (values) |v| {
        const text = comptime call(v);
        for ([_]usize{ 1, 2, 3, 5, 7, 13, 64, text.len }) |step| for ([_]bool{ false, true }) |rewrite| {
            try expectWrite(a, try streamed(a, text, tools, step, rewrite), v);
        };
    }
}

test "MiniMax nested: no inner block is rewritten while the block around it is still open" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = try toolsOf(a);
    const text = comptime call("A" ++ inner_call ++ "C");
    try std.testing.expect(std.mem.indexOf(u8, try tool_minimax.dsml(a, text, tools), "write_file") != null);
    for (0..text.len) |n| try std.testing.expectEqualStrings(text[0..n], try tool_minimax.dsml(a, text[0..n], tools));
}

test "MiniMax nested: a block after one holding a call is its own call, and the held call is not made" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = try toolsOf(a);
    const text = comptime call("A" ++ inner_call ++ "C") ++ "\n" ++ inner_call;
    for ([_]usize{ 1, 7, text.len }) |step| for ([_]bool{ false, true }) |rewrite| {
        const calls = try streamed(a, text, tools, step, rewrite);
        try std.testing.expectEqual(@as(usize, 2), calls.len);
        try expectWrite(a, calls[0..1], "A" ++ inner_call ++ "C");
        try std.testing.expectEqualStrings("lookup", calls[1].name);
    };
    const calls = try callsOf(a, text, tools);
    try std.testing.expectEqual(@as(usize, 2), calls.len);
    try expectWrite(a, calls[0..1], "A" ++ inner_call ++ "C");
    try std.testing.expectEqualStrings("lookup", calls[1].name);
}

test "MiniMax nested: an unmatched closer or opener of the value's own name makes no call, in either mode" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = try toolsOf(a);
    const texts = [_][]const u8{
        comptime call("A" ++ ns ++ "</content>B"), // the first closer ends the value; the rest is not an element
        comptime call("A" ++ ns ++ "<content>B"), // its closer is the inner opener's: the block never closes
    };
    for (texts) |text| {
        try std.testing.expectEqual(@as(usize, 0), (try callsOf(a, text, tools)).len);
        try std.testing.expectEqualStrings(text, try tool_minimax.dsml(a, text, tools));
        for ([_]usize{ 1, 7, text.len }) |step| for ([_]bool{ false, true }) |rewrite| {
            try std.testing.expectEqual(@as(usize, 0), (try streamed(a, text, tools, step, rewrite)).len);
        };
    }
}

/// Blocks a reply must not call from: each holds a whole lookup call inside an argument, then fails to parse.
const malformed = [_][]const u8{
    // a stray closer after the value that holds the call, before the invoke's own
    tool_minimax.open ++ "\n" ++ ns ++ "<invoke name=\"write_file\">" ++ ns ++ "<path>a.txt" ++ ns ++ "</path>" ++ ns ++
        "<content>A" ++ inner_call ++ "C" ++ ns ++ "</content>" ++ ns ++ "</stray>" ++ ns ++ "</invoke>\n" ++ tool_minimax.close,
    call("A" ++ ns ++ "</content>stray" ++ inner_call ++ inner_call), // the value closes early: text, then calls
    // a value its schema refuses after one that holds the call
    tool_minimax.open ++ ns ++ "<invoke name=\"lookup\">" ++ ns ++ "<q>A" ++ inner_call ++ ns ++ "</q>" ++ ns ++ "<n>NaN" ++
        ns ++ "</n>" ++ ns ++ "</invoke>" ++ tool_minimax.close,
};

test "MiniMax nested: a malformed block makes no call, not even one its value holds, whole or streamed" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = try toolsOf(a);
    inline for (malformed) |block| {
        try std.testing.expectEqual(@as(usize, 0), (try callsOf(a, block, tools)).len);
        try std.testing.expectEqualStrings(block, try tool_minimax.dsml(a, block, tools));
        for ([_]usize{ 1, 2, 7, block.len }) |step| for ([_]bool{ false, true }) |rewrite| {
            try std.testing.expectEqual(@as(usize, 0), (try streamed(a, block, tools, step, rewrite)).len);
        };
        // a block after it is still read, and so is one after a bare opener's junk
        for ([_][]const u8{ block ++ "\n" ++ inner_call, block ++ tool_minimax.open ++ "oops" ++ inner_call }) |text| {
            try std.testing.expectEqual(@as(usize, 1), (try callsOf(a, text, tools)).len);
            for ([_]usize{ 1, 2, 7, text.len }) |step| for ([_]bool{ false, true }) |rewrite| {
                const calls = try streamed(a, text, tools, step, rewrite);
                try std.testing.expectEqual(@as(usize, 1), calls.len);
                try std.testing.expectEqualStrings("B", (try json.parseText(a, calls[0].args)).ok.get("q").?.string);
            };
        }
    }
}

/// Counts the bytes allocated through it, as a request's arena keeps them.
const Counting = struct {
    child: Allocator,
    bytes: usize = 0,
    fn allocator(c: *Counting) Allocator {
        return .{ .ptr = c, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }
    fn of(ctx: *anyopaque) *Counting {
        return @ptrCast(@alignCast(ctx));
    }
    fn alloc(ctx: *anyopaque, len: usize, al: std.mem.Alignment, ra: usize) ?[*]u8 {
        of(ctx).bytes += len;
        return of(ctx).child.rawAlloc(len, al, ra);
    }
    fn resize(ctx: *anyopaque, memory: []u8, al: std.mem.Alignment, len: usize, ra: usize) bool {
        const ok = of(ctx).child.rawResize(memory, al, len, ra);
        if (ok) of(ctx).bytes += len -| memory.len;
        return ok;
    }
    fn remap(ctx: *anyopaque, memory: []u8, al: std.mem.Alignment, len: usize, ra: usize) ?[*]u8 {
        const moved = of(ctx).child.rawRemap(memory, al, len, ra);
        if (moved != null) of(ctx).bytes += len -| memory.len;
        return moved;
    }
    fn free(ctx: *anyopaque, memory: []u8, al: std.mem.Alignment, ra: usize) void {
        of(ctx).child.rawFree(memory, al, ra);
    }
};

/// The bytes searched and allocated as a block with `n` bytes of values streams in a byte at a time.
fn cost(n: usize, shape: usize, rewrite: bool) ![2]usize {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var counting: Counting = .{ .child = arena.allocator() };
    const a = counting.allocator();
    const tools = try toolsOf(a);
    var text: std.ArrayList(u8) = .empty;
    if (shape == 0) {
        // a complete argument, then one still arriving, each with elements of another name in its value
        try text.appendSlice(a, tool_minimax.open ++ ns ++ "<invoke name=\"write_file\">" ++ ns ++ "<path>");
        while (text.items.len < n / 2) try text.appendSlice(a, "p" ++ ns ++ "<b>c" ++ ns ++ "</b>");
        try text.appendSlice(a, ns ++ "</path>" ++ ns ++ "<content>");
        while (text.items.len < n) try text.appendSlice(a, "A" ++ ns ++ "<b>c" ++ ns ++ "</b>");
        try text.appendSlice(a, ns ++ "</content>" ++ ns ++ "</invoke>" ++ tool_minimax.close);
    } else {
        // a structured argument whose items keep arriving
        try text.appendSlice(a, tool_minimax.open ++ ns ++ "<invoke name=\"lookup\">" ++ ns ++ "<q>x" ++ ns ++ "</q>" ++ ns ++ "<tags>");
        while (text.items.len < n) try text.appendSlice(a, ns ++ "<item>t" ++ ns ++ "</item>");
        try text.appendSlice(a, ns ++ "</tags>" ++ ns ++ "</invoke>" ++ tool_minimax.close);
    }
    const before = counting.bytes;
    work.reset();
    const calls = try streamed(a, text.items, tools, 1, rewrite);
    try std.testing.expectEqual(@as(usize, 1), calls.len);
    return .{ work.total(), counting.bytes - before };
}

test "MiniMax nested: streaming a byte at a time searches and allocates in step with the block's length" {
    for ([_]usize{ 0, 1 }) |shape| for ([_]bool{ false, true }) |rewrite| {
        const small = try cost(1024, shape, rewrite);
        const large = try cost(2048, shape, rewrite);
        // twice the bytes: at most 2.2x the bytes searched and allocated, and the allocation near the text's size
        for (small, large) |s, l| try std.testing.expect(l * 10 <= s * 22);
        try std.testing.expect(large[1] < 2048 * 32);
    };
}

/// The bytes allocated as `k` blocks stream into a Rewriter a byte at a time, its last text the whole rewrite.
fn blocksCost(k: usize) !usize {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var counting: Counting = .{ .child = arena.allocator() };
    const a = counting.allocator();
    const tools = try toolsOf(a);
    var text: std.ArrayList(u8) = .empty;
    for (0..k) |_| try text.appendSlice(a, inner_call ++ "\n");
    const before = counting.bytes;
    var rewriter: tool_minimax.Rewriter = .{};
    var last: []const u8 = "";
    for (1..text.items.len + 1) |n| last = try rewriter.dsml(a, text.items[0..n], tools);
    const used = counting.bytes - before;
    try std.testing.expectEqualStrings(try tool_minimax.dsml(a, text.items, tools), last);
    try std.testing.expect(std.mem.indexOf(u8, last, tool_minimax.open) == null);
    return used;
}

test "MiniMax nested: many blocks streamed a byte at a time allocate in step with them, rewritten as whole" {
    const small = try blocksCost(128);
    const large = try blocksCost(256);
    try std.testing.expect(large * 10 <= small * 22);
    try std.testing.expect(large < 256 * inner_call.len * 32); // near the text's own size, not its square
}

/// The bytes a Memo examines as a block, `n` spaces around each of an array's items, arrives a byte at a time.
fn spaceCost(n: usize) !usize {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = try toolsOf(a);
    const schemas = try tool_params.schemas(a, tools);
    var text: std.ArrayList(u8) = .empty;
    try text.appendSlice(a, tool_minimax.open ++ ns ++ "<invoke name=\"lookup\">" ++ ns ++ "<tags>");
    try text.appendNTimes(a, ' ', n);
    try text.appendSlice(a, ns ++ "<item>x" ++ ns ++ "</item>");
    try text.appendNTimes(a, ' ', n);
    try text.appendSlice(a, ns ++ "<item>y" ++ ns ++ "</item>");
    try text.appendNTimes(a, ' ', n);
    try text.appendSlice(a, ns ++ "</tags>" ++ ns ++ "</invoke>" ++ tool_minimax.close);
    var memo: tool_minimax.Memo = .{};
    work.reset();
    for (tool_minimax.open.len..text.items.len) |i| try std.testing.expect(try memo.read(a, text.items[0..i], 0, &schemas) == .more);
    try std.testing.expect(try memo.read(a, text.items, 0, &schemas) == .done);
    return work.total();
}

test "MiniMax nested: space streamed inside an array, before and between its items, is read once" {
    const small = try spaceCost(1024);
    const large = try spaceCost(2048);
    try std.testing.expect(large * 10 <= small * 22);
}
