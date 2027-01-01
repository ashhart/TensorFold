//! Schema-typed `<parameter=K>` values: held whole, read once by the caller's Typer, then sent in scratch-sized pieces.

const std = @import("std");
const types = @import("types.zig");
const events = @import("events.zig");

const Allocator = std.mem.Allocator;

pub const Held = struct {
    typer: ?types.Typer,
    /// The open parameter's key, written as its bytes arrive.
    key: []u8,
    key_len: usize = 0,
    /// The open value is typed: its bytes wait in `bytes` until its close.
    on: bool = false,
    bytes: std.ArrayList(u8) = .empty,
    /// The closers of the containers open while `encode` checks the Typer's text.
    nest: std.ArrayList(u8) = .empty,

    pub fn init(gpa: Allocator, typer: ?types.Typer, max_key: usize) Allocator.Error!Held {
        return .{ .typer = typer, .key = try gpa.alloc(u8, max_key) };
    }

    pub fn deinit(h: *Held, gpa: Allocator) void {
        gpa.free(h.key);
        h.bytes.deinit(gpa);
        h.nest.deinit(gpa);
    }

    /// Opens a value of tool `name`; only a value with no type of its own (`untyped`) is offered to the Typer.
    pub fn open(h: *Held, name: []const u8, untyped: bool) Allocator.Error!bool {
        h.bytes.clearRetainingCapacity();
        const t = (if (untyped) h.typer else null) orelse {
            h.on = false;
            return false;
        };
        h.on = try t.typedFn(t.ctx, name, h.key[0..h.key_len]);
        return h.on;
    }

    /// The held value's JSON text, or null when the Typer broke its contract of one JSON value in valid UTF-8.
    pub fn encode(h: *Held, gpa: Allocator) Allocator.Error!?[]const u8 {
        h.on = false;
        const t = h.typer.?;
        const text = try t.encodeFn(t.ctx, h.bytes.items);
        if (!std.unicode.utf8ValidateSlice(text) or !try oneValue(gpa, &h.nest, text)) return null;
        return text;
    }
};

/// Sends valid UTF-8 `bytes` as argument deltas of call `index`, each at most `max` bytes, cut between codepoints.
pub fn send(sink: events.Sink, index: u32, bytes: []const u8, max: usize) events.Sink.Error!void {
    std.debug.assert(max >= 4);
    var at: usize = 0;
    while (at < bytes.len) {
        const end = @min(bytes.len, at + max);
        const n = if (end == bytes.len) end - at else events.utf8SafeLen(bytes[at..end]);
        try sink.emit(.{ .tool_call_args_delta = .{ .index = index, .bytes = bytes[at..][0..n] } });
        at += n;
    }
}

const ws_table: [256]bool = blk: {
    var tbl: [256]bool = @splat(false);
    tbl[' '] = true;
    tbl['\t'] = true;
    tbl['\n'] = true;
    tbl['\r'] = true;
    break :blk tbl;
};

const hex_table: [256]bool = blk: {
    var tbl: [256]bool = @splat(false);
    for ('0'..'9' + 1) |c| tbl[c] = true;
    for ('a'..'f' + 1) |c| tbl[c] = true;
    for ('A'..'F' + 1) |c| tbl[c] = true;
    break :blk tbl;
};

const nest_stack_cap = 64;

/// Whether `text` is exactly one RFC 8259 JSON value at any depth; any `\uXXXX` escape, a lone surrogate too, passes.
pub fn oneValue(gpa: Allocator, nest: *std.ArrayList(u8), text: []const u8) Allocator.Error!bool {
    nest.clearRetainingCapacity();
    var stack: [nest_stack_cap]u8 = undefined;
    var stack_len: usize = 0;
    var i: usize = 0;
    while (true) {
        i = space(text, i);
        if (i == text.len) return false;
        switch (text[i]) {
            '{', '[' => |open| {
                const close: u8 = if (open == '{') '}' else ']';
                i = space(text, i + 1);
                if (i == text.len or text[i] != close) {
                    if (nest.items.len == 0 and stack_len < nest_stack_cap) {
                        stack[stack_len] = close;
                        stack_len += 1;
                    } else {
                        try nest.append(gpa, close);
                    }
                    if (close == '}') i = member(text, i) orelse return false;
                    continue;
                }
                i += 1;
            },
            '"' => i = string(text, i) orelse return false,
            't' => i = word(text, i, "true") orelse return false,
            'f' => i = word(text, i, "false") orelse return false,
            'n' => i = word(text, i, "null") orelse return false,
            else => i = number(text, i) orelse return false,
        }
        // after a value: close the containers it ends, or step to the next element or member
        while (true) {
            i = space(text, i);
            const close: u8 = if (nest.items.len > 0)
                nest.items[nest.items.len - 1]
            else if (stack_len > 0)
                stack[stack_len - 1]
            else
                return i == text.len;
            if (i == text.len) return false;
            if (text[i] == close) {
                if (nest.items.len > 0) {
                    _ = nest.pop();
                } else {
                    stack_len -= 1;
                }
                i += 1;
                continue;
            }
            if (text[i] != ',') return false;
            i += 1;
            if (close == '}') i = member(text, i) orelse return false;
            break;
        }
    }
}

/// The index after a member's key and colon, before its value.
fn member(text: []const u8, from: usize) ?usize {
    var i = space(text, from);
    if (i == text.len or text[i] != '"') return null;
    i = space(text, string(text, i) orelse return null);
    return if (i < text.len and text[i] == ':') i + 1 else null;
}

fn space(text: []const u8, from: usize) usize {
    var i = from;
    if (i >= text.len or text[i] > ' ') return i;
    while (i < text.len and ws_table[text[i]]) i += 1;
    return i;
}

fn word(text: []const u8, i: usize, w: []const u8) ?usize {
    return if (std.mem.startsWith(u8, text[i..], w)) i + w.len else null;
}

/// The index after the string that opens at `from`; control bytes and unknown escapes refuse it.
fn string(text: []const u8, from: usize) ?usize {
    const Vec = @Vector(16, u8);
    const v_q: Vec = @splat('"');
    const v_bs: Vec = @splat('\\');
    const v_ctrl: Vec = @splat(0x20);
    var i = from + 1;
    while (i < text.len) {
        while (i + 16 <= text.len) {
            const chunk: Vec = text[i..][0..16].*;
            const mask: u16 = @as(u16, @bitCast(chunk == v_q)) | @as(u16, @bitCast(chunk == v_bs)) | @as(u16, @bitCast(chunk < v_ctrl));
            if (mask != 0) {
                i += @ctz(mask);
                break;
            }
            i += 16;
        }
        if (i >= text.len) return null;
        switch (text[i]) {
            '"' => return i + 1,
            0...0x1f => return null,
            '\\' => {
                i += 1;
                if (i == text.len) return null;
                switch (text[i]) {
                    '"', '\\', '/', 'b', 'f', 'n', 'r', 't' => {},
                    'u' => {
                        if (text.len - i < 5) return null;
                        for (text[i + 1 .. i + 5]) |h| if (!hex_table[h]) return null;
                        i += 4;
                    },
                    else => return null,
                }
                i += 1;
            },
            else => i += 1,
        }
    }
    return null;
}

/// The index after the number that starts at `from`: `-`, an integer without leading zeros, a fraction, an exponent.
fn number(text: []const u8, from: usize) ?usize {
    var i = from;
    if (i < text.len and text[i] == '-') i += 1;
    if (i < text.len and text[i] == '0') i += 1 else i = digits(text, i) orelse return null;
    if (i < text.len and text[i] == '.') i = digits(text, i + 1) orelse return null;
    if (i < text.len and (text[i] == 'e' or text[i] == 'E')) {
        i += 1;
        if (i < text.len and (text[i] == '+' or text[i] == '-')) i += 1;
        i = digits(text, i) orelse return null;
    }
    return i;
}

fn digits(text: []const u8, from: usize) ?usize {
    var i = from;
    while (i < text.len and std.ascii.isDigit(text[i])) i += 1;
    return if (i > from) i else null;
}

test "typed_value: oneValue uses zero allocs through depth 64, spills cleanly past 64, and SIMD string matches exact rules" {
    const t = std.testing;
    var zero_alloc = t.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    var nest: std.ArrayList(u8) = .empty;
    defer nest.deinit(t.allocator);

    // 64-deep nested arrays + long strings spanning multiple 16-byte SIMD chunks require 0 heap allocations.
    const body64 = "\"0123456789abcdef0123456789abcdef\\n\\u1aF9tail\"";
    var deep64: [64 + body64.len + 64]u8 = undefined;
    @memset(deep64[0..64], '[');
    @memcpy(deep64[64..][0..body64.len], body64);
    @memset(deep64[64 + body64.len ..], ']');
    try t.expect(try oneValue(zero_alloc.allocator(), &nest, &deep64));
    try t.expectEqual(@as(usize, 0), zero_alloc.allocations);

    // Control byte or bad escape inside SIMD chunk is rejected.
    try t.expect(!try oneValue(zero_alloc.allocator(), &nest, "\"0123456789abcdef\x1ftail\""));
    try t.expect(!try oneValue(zero_alloc.allocator(), &nest, "\"0123456789abcdef\\u12g4\""));

    // Depth 70 spills into `nest` cleanly without error.
    const body70 = "{\"k\":\"0123456789abcdef0123456789abcdef\"}";
    var deep70: [70 + body70.len + 70]u8 = undefined;
    @memset(deep70[0..70], '[');
    @memcpy(deep70[70..][0..body70.len], body70);
    @memset(deep70[70 + body70.len ..], ']');
    try t.expect(try oneValue(t.allocator, &nest, &deep70));
}
