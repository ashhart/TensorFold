//! Where each message the chat template renders begins, in tokens: only at proven boundaries of the prompt's encoding.
const std = @import("std");
const model_text = @import("model_text.zig");
const Allocator = std.mem.Allocator;

/// Token offsets of the byte starts where the tokens before spell the text exactly and each side re-encodes alone.
pub fn tokens(t: model_text.Text, a: Allocator, rendered: model_text.Rendered, ids: []const u32, bytes: []const usize) model_text.Error![]const u32 {
    if (bytes.len == 0 or rendered.segments.len > 0) return &.{};
    const edges = try tokenEdges(t, a, rendered.text, ids, bytes);
    if (edges.len == 0) return &.{};
    var out: std.ArrayList(u32) = .empty;
    var problem: []const u8 = "";
    var cursor: usize = 0;
    var lo: Edge = .{ .byte = 0, .token = 0 };
    var lo_ok = false; // the piece before `lo` encodes alone to its ids
    for (0..edges.len + 1) |j| {
        const hi: Edge = if (j < edges.len) edges[j] else .{ .byte = rendered.text.len, .token = ids.len };
        const piece = try slice(a, rendered, &cursor, lo.byte, hi.byte);
        const got: []const u32 = piece.encode(t, a, &problem) catch |e| if (e == error.OutOfMemory) return e else &.{};
        const ok = got.len > 0 and std.mem.eql(u32, got, ids[lo.token..hi.token]);
        if (j > 0 and lo_ok and ok) try out.append(a, @intCast(lo.token));
        lo = hi;
        lo_ok = ok;
    }
    return out.items;
}

const Edge = struct { byte: usize, token: usize };

/// The candidates in `bytes` where a token of `ids` begins, while the tokens' own bytes still spell `text` exactly.
fn tokenEdges(t: model_text.Text, a: Allocator, text: []const u8, ids: []const u32, bytes: []const usize) Allocator.Error![]const Edge {
    var edges: std.ArrayList(Edge) = .empty;
    var seen: std.AutoHashMapUnmanaged(u32, ?[]const u8) = .empty; // each distinct token's bytes, decoded once
    var at: usize = 0;
    var next: usize = 0;
    for (ids, 0..) |id, i| {
        while (next < bytes.len and bytes[next] < at) next += 1;
        if (i > 0 and next < bytes.len and bytes[next] == at and isUtf8Boundary(text, at)) try edges.append(a, .{ .byte = at, .token = i });
        if (next == bytes.len) break;
        // a fused unknown, a normalizer or a context-dependent decoder ends the proof here
        const slot = try seen.getOrPut(a, id);
        if (!slot.found_existing) slot.value_ptr.* = try t.tokenBytes(a, id);
        const own = slot.value_ptr.* orelse break;
        if (own.len == 0 or !std.mem.startsWith(u8, text[at..], own)) break;
        at += own.len;
    }
    return edges.items;
}

/// `r` from `start` to `end`, its request ranges searched from `cursor` on, since pieces come in order.
fn slice(a: Allocator, r: model_text.Rendered, cursor: *usize, start: usize, end: usize) Allocator.Error!model_text.Rendered {
    while (cursor.* < r.spans.len and r.spans[cursor.*][1] <= start) cursor.* += 1;
    var spans: std.ArrayList(model_text.Span) = .empty;
    for (r.spans[cursor.*..]) |p| {
        if (p[0] >= end) break;
        try spans.append(a, .{ @max(start, p[0]) - start, @min(end, p[1]) - start });
    }
    return .{ .text = r.text[start..end], .spans = spans.items };
}

/// True when `bytes` ends on a complete UTF-8 codepoint boundary (no truncated trailing multi-byte sequence).
fn utf8TailComplete(bytes: []const u8) bool {
    if (bytes.len == 0) return true;
    var i: usize = bytes.len;
    const min_i: usize = bytes.len -| 4;
    while (i > min_i) {
        i -= 1;
        if ((bytes[i] & 0xC0) != 0x80) {
            const need: usize = switch (bytes[i]) {
                0x00...0x7F => 1,
                0xC2...0xDF => 2,
                0xE0...0xEF => 3,
                0xF0...0xF4 => 4,
                else => return false,
            };
            if (bytes.len - i != need) return false;
            _ = std.unicode.utf8Decode(bytes[i..]) catch return false;
            return true;
        }
    }
    return false;
}

/// True when byte offset `at` lies on a valid UTF-8 codepoint boundary within `text`.
pub fn isUtf8Boundary(text: []const u8, at: usize) bool {
    if (at > text.len) return false;
    if (at == 0) return true;
    if (at < text.len and (text[at] & 0xC0) == 0x80) return false;
    return utf8TailComplete(text[0..at]);
}

/// Retreats token checkpoint `at` to the deepest index <= `at` on a complete UTF-8 codepoint.
pub fn snapSafeUtf8TokenBoundary(t: model_text.Text, a: Allocator, ids: []const u32, at: usize) Allocator.Error!usize {
    const limit = @min(at, ids.len);
    if (limit == 0) return 0;
    var seen: std.AutoHashMapUnmanaged(u32, ?[]const u8) = .empty;
    var tail: [4]u8 = undefined;
    var tail_len: usize = 0;
    var safe: usize = 0;
    for (ids[0..limit], 0..) |id, i| {
        const slot = try seen.getOrPut(a, id);
        if (!slot.found_existing) slot.value_ptr.* = try t.tokenBytes(a, id);
        const own = slot.value_ptr.* orelse return safe;
        for (own) |b| {
            if (tail_len == tail.len) {
                std.mem.copyForwards(u8, tail[0..3], tail[1..4]);
                tail[3] = b;
            } else {
                tail[tail_len] = b;
                tail_len += 1;
            }
        }
        if (utf8TailComplete(tail[0..tail_len])) safe = i + 1;
    }
    return safe;
}
