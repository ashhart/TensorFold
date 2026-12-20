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

/// Whether `text` is exactly one RFC 8259 JSON value at any depth; any `\uXXXX` escape, a lone surrogate too, passes.
pub fn oneValue(gpa: Allocator, nest: *std.ArrayList(u8), text: []const u8) Allocator.Error!bool {
    nest.clearRetainingCapacity();
    var i: usize = 0;
    while (true) {
        i = space(text, i);
        if (i == text.len) return false;
        switch (text[i]) {
            '{', '[' => |open| {
                const close: u8 = if (open == '{') '}' else ']';
                i = space(text, i + 1);
                if (i == text.len or text[i] != close) {
                    try nest.append(gpa, close);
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
            const close = nest.getLastOrNull() orelse return i == text.len;
            if (i == text.len) return false;
            if (text[i] == close) {
                _ = nest.pop();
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
    while (i < text.len and (text[i] == ' ' or text[i] == '\t' or text[i] == '\n' or text[i] == '\r')) i += 1;
    return i;
}

fn word(text: []const u8, i: usize, w: []const u8) ?usize {
    return if (std.mem.startsWith(u8, text[i..], w)) i + w.len else null;
}

/// The index after the string that opens at `from`; control bytes and unknown escapes refuse it.
fn string(text: []const u8, from: usize) ?usize {
    var i = from + 1;
    while (i < text.len) : (i += 1) {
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
                        for (text[i + 1 .. i + 5]) |h| if (!std.ascii.isHex(h)) return null;
                        i += 4;
                    },
                    else => return null,
                }
            },
            else => {},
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
