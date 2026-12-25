//! An OpenAI stream's text frames: only their words differ, so the bytes around them are built once and copied.
const std = @import("std");
const json = @import("json");
const deltaOf = @import("../chat_delta.zig").deltaOf;
const Value = json.Value;

const Kind = enum { content, reasoning };
/// The bytes before and after the words.
const Frame = struct { head: []const u8, tail: []const u8 };

/// One stream's frames, each built at its first use, and the buffer every one is written into.
pub const Frames = struct {
    content: ?Frame = null,
    reasoning: ?Frame = null,
    line: ?std.Io.Writer.Allocating = null,
};

/// Sends a chunk that is only words as its frame's bytes; false where the chunk has to be built as a tree.
pub fn send(r: anytype, delta: Value) error{Closed}!bool {
    const write = r.out.vt.text orelse return false;
    if (r.plan.token_stream) return false; // each chunk also says which tokens it covers
    const said = alone(delta) orelse return false;
    if (said.kind == .reasoning and !r.is_chat) return false; // a completion's chunk has no place for it
    const kept = if (said.kind == .content) &r.frames.content else &r.frames.reasoning;
    if (kept.* == null) kept.* = build(r, said.kind) catch return error.Closed;
    const frame = kept.* orelse return false;
    if (r.frames.line == null) r.frames.line = std.Io.Writer.Allocating.init(r.a);
    const line = &r.frames.line.?;
    line.clearRetainingCapacity();
    fill(&line.writer, frame, said.words) catch return error.Closed;
    try write(r.out.ctx, line.written());
    return true;
}

/// The words of a delta that holds nothing else, and what they add to.
fn alone(delta: Value) ?struct { kind: Kind, words: []const u8 } {
    if (delta == .string) return if (delta.string.len > 0) .{ .kind = .content, .words = delta.string } else null;
    if (delta != .object or delta.object.count() != 1) return null;
    const v = delta.object.values()[0];
    if (v != .string or v.string.len == 0) return null;
    const key = delta.object.keys()[0];
    if (std.mem.eql(u8, key, "reasoning_content")) return .{ .kind = .reasoning, .words = v.string };
    return if (std.mem.eql(u8, key, "content")) .{ .kind = .content, .words = v.string } else null;
}

/// The run's own chunk around a mark, cut there: only names, which come before the words, could hold it too.
fn build(r: anytype, kind: Kind) !?Frame {
    const mark = "@";
    const delta = if (kind == .content) Value{ .string = mark } else try deltaOf(r.a, "reasoning_content", mark);
    const text = try json.stringify(r.a, try r.chunk(delta, null), .{});
    const quoted = "\"" ++ mark ++ "\"";
    const at = std.mem.lastIndexOf(u8, text, quoted) orelse return null;
    return .{
        .head = try std.mem.concat(r.a, u8, &.{ "data: ", text[0..at] }),
        .tail = try std.mem.concat(r.a, u8, &.{ text[at + quoted.len ..], "\n\n" }),
    };
}

fn fill(w: *std.Io.Writer, frame: Frame, words: []const u8) std.Io.Writer.Error!void {
    try w.writeAll(frame.head);
    try json.writeString(w, words, .{});
    try w.writeAll(frame.tail);
}
