//! Typed streaming events of the tool-call parser; every payload slice borrows parser scratch until it returns.

const std = @import("std");

const Allocator = std.mem.Allocator;

/// Which delta stream a byte belongs to: model thinking, visible prose, or the open tool call's JSON arguments.
pub const Channel = enum(u8) { thinking, text, args };

pub const TruncationReason = enum(u8) {
    unclosed_thinking,
    partial_tool_header,
    unclosed_tool_call,
    malformed_tool_call,
    malformed_utf8,
    argument_limit,
};

pub const ToolStart = struct { index: u32, name: []const u8 };
pub const ArgsDelta = struct { index: u32, bytes: []const u8 };
pub const Truncation = struct { reason: TruncationReason, index: ?u32 = null };

pub const Kind = enum(u8) {
    thinking_delta,
    text_delta,
    tool_call_start,
    tool_call_args_delta,
    tool_call_end,
    stop_matched,
    truncated,
};

/// One incremental emission; slices are only valid during the sink call that receives them.
pub const StreamEvent = union(Kind) {
    thinking_delta: []const u8,
    text_delta: []const u8,
    tool_call_start: ToolStart,
    tool_call_args_delta: ArgsDelta,
    tool_call_end: u32,
    stop_matched: u32,
    truncated: Truncation,
};

/// Caller-owned event receiver; the parser keeps no global state and calls it synchronously.
pub const Sink = struct {
    ctx: *anyopaque,
    emitFn: *const fn (ctx: *anyopaque, event: StreamEvent) Error!void,

    pub const Error = error{ OutOfMemory, Disconnected };

    pub fn emit(self: Sink, event: StreamEvent) Error!void {
        return self.emitFn(self.ctx, event);
    }
};

/// Bounded scratch emits each complete UTF-8 codepoint, independently of feed and scratch boundaries.
pub const DeltaBuffer = struct {
    bytes: []u8,
    len: usize = 0,
    channel: Channel = .text,
    index: u32 = 0,

    pub fn put(self: *DeltaBuffer, channel: Channel, index: u32, b: u8, sink: Sink) Sink.Error!void {
        if (self.len > 0 and (self.channel != channel or self.index != index)) try self.flush(self.len, sink);
        self.channel = channel;
        self.index = index;
        if (self.len == self.bytes.len) try self.flush(utf8SafeLen(self.bytes), sink);
        self.bytes[self.len] = b;
        self.len += 1;
        if (utf8SafeLen(self.bytes[0..self.len]) == self.len) try self.flush(self.len, sink);
    }

    /// Emit everything except an incomplete trailing UTF-8 sequence, which waits for its next bytes.
    pub fn flushSafe(self: *DeltaBuffer, sink: Sink) Sink.Error!void {
        try self.flush(utf8SafeLen(self.bytes[0..self.len]), sink);
    }

    pub fn flushAll(self: *DeltaBuffer, sink: Sink) Sink.Error!void {
        try self.flush(self.len, sink);
    }

    fn flush(self: *DeltaBuffer, n: usize, sink: Sink) Sink.Error!void {
        if (n == 0) return;
        const bytes = self.bytes[0..n];
        try sink.emit(switch (self.channel) {
            .thinking => .{ .thinking_delta = bytes },
            .text => .{ .text_delta = bytes },
            .args => .{ .tool_call_args_delta = .{ .index = self.index, .bytes = bytes } },
        });
        std.mem.copyForwards(u8, self.bytes[0 .. self.len - n], self.bytes[n..self.len]);
        self.len -= n;
    }
};

/// Length of the prefix that does not stop inside a valid but incomplete UTF-8 sequence.
pub fn utf8SafeLen(bytes: []const u8) usize {
    var i = bytes.len;
    var back: usize = 0;
    while (i > 0 and back < 3) : (back += 1) {
        i -= 1;
        const c = bytes[i];
        if (c & 0xC0 == 0x80) continue;
        if (c < 0x80) return bytes.len;
        const need = std.unicode.utf8ByteSequenceLength(c) catch return bytes.len;
        return if (bytes.len - i < need) i else bytes.len;
    }
    return bytes.len;
}

/// SSE spellings of one channel for OpenAI chat completions and Anthropic messages streams.
pub const Wire = struct {
    openai_delta_field: []const u8,
    anthropic_block_type: []const u8,
    anthropic_delta_type: []const u8,
};

pub fn wire(channel: Channel) Wire {
    return switch (channel) {
        .thinking => .{
            .openai_delta_field = "reasoning_content",
            .anthropic_block_type = "thinking",
            .anthropic_delta_type = "thinking_delta",
        },
        .text => .{
            .openai_delta_field = "content",
            .anthropic_block_type = "text",
            .anthropic_delta_type = "text_delta",
        },
        .args => .{
            .openai_delta_field = "tool_calls",
            .anthropic_block_type = "tool_use",
            .anthropic_delta_type = "input_json_delta",
        },
    };
}

/// The delta channel an event carries bytes for, or null for structural events.
pub fn channelOf(event: StreamEvent) ?Channel {
    return switch (event) {
        .thinking_delta => .thinking,
        .text_delta => .text,
        .tool_call_args_delta => .args,
        else => null,
    };
}

/// Index used in a `Segment` for events that carry none (deltas, header truncations).
pub const no_index = std.math.maxInt(u32);

pub const Segment = struct {
    kind: Kind,
    index: u32,
    bytes: std.ArrayList(u8) = .empty,
};

pub const RawSegment = struct { kind: Kind, index: u32, start: usize, len: usize };

/// Semantic transcript plus optional raw sink events, whose boundaries and payload bytes compare exactly.
pub const Collector = struct {
    gpa: Allocator,
    segments: std.ArrayList(Segment) = .empty,
    raw_events: bool = false,
    raw: std.ArrayList(RawSegment) = .empty,
    raw_bytes: std.ArrayList(u8) = .empty,
    events: usize = 0,
    empty_deltas: usize = 0,
    bad_utf8_deltas: usize = 0,
    largest_delta: usize = 0,

    pub fn init(gpa: Allocator) Collector {
        return .{ .gpa = gpa };
    }

    pub fn deinit(self: *Collector) void {
        for (self.segments.items) |*s| s.bytes.deinit(self.gpa);
        self.segments.deinit(self.gpa);
        self.raw.deinit(self.gpa);
        self.raw_bytes.deinit(self.gpa);
        self.* = undefined;
    }

    pub fn sink(self: *Collector) Sink {
        return .{ .ctx = self, .emitFn = emitErased };
    }

    fn emitErased(ctx: *anyopaque, event: StreamEvent) Sink.Error!void {
        const self: *Collector = @ptrCast(@alignCast(ctx));
        return self.record(event);
    }

    pub fn record(self: *Collector, event: StreamEvent) Allocator.Error!void {
        self.events += 1;
        switch (event) {
            .thinking_delta => |b| try self.delta(.thinking_delta, no_index, b),
            .text_delta => |b| try self.delta(.text_delta, no_index, b),
            .tool_call_args_delta => |d| try self.delta(.tool_call_args_delta, d.index, d.bytes),
            .tool_call_start => |s| try self.push(.tool_call_start, s.index, s.name),
            .tool_call_end => |i| try self.push(.tool_call_end, i, ""),
            .stop_matched => |i| try self.push(.stop_matched, i, ""),
            .truncated => |t| try self.push(.truncated, t.index orelse no_index, @tagName(t.reason)),
        }
    }

    fn delta(self: *Collector, kind: Kind, index: u32, bytes: []const u8) Allocator.Error!void {
        try self.keepRaw(kind, index, bytes);
        if (bytes.len == 0) self.empty_deltas += 1;
        if (!std.unicode.utf8ValidateSlice(bytes)) self.bad_utf8_deltas += 1;
        self.largest_delta = @max(self.largest_delta, bytes.len);
        const n = self.segments.items.len;
        if (n > 0) {
            const last = &self.segments.items[n - 1];
            if (last.kind == kind and last.index == index) return last.bytes.appendSlice(self.gpa, bytes);
        }
        try self.pushMerged(kind, index, bytes);
    }

    fn keepRaw(self: *Collector, kind: Kind, index: u32, bytes: []const u8) Allocator.Error!void {
        if (!self.raw_events) return;
        try self.raw.ensureUnusedCapacity(self.gpa, 1);
        const start = self.raw_bytes.items.len;
        try self.raw_bytes.appendSlice(self.gpa, bytes);
        self.raw.appendAssumeCapacity(.{ .kind = kind, .index = index, .start = start, .len = bytes.len });
    }

    fn push(self: *Collector, kind: Kind, index: u32, bytes: []const u8) Allocator.Error!void {
        try self.keepRaw(kind, index, bytes);
        try self.pushMerged(kind, index, bytes);
    }

    fn pushMerged(self: *Collector, kind: Kind, index: u32, bytes: []const u8) Allocator.Error!void {
        try self.segments.ensureUnusedCapacity(self.gpa, 1);
        var seg: Segment = .{ .kind = kind, .index = index };
        try seg.bytes.appendSlice(self.gpa, bytes);
        self.segments.appendAssumeCapacity(seg);
    }

    pub fn count(self: *const Collector, kind: Kind) usize {
        var n: usize = 0;
        for (self.segments.items) |s| n += @intFromBool(s.kind == kind);
        return n;
    }

    pub fn eql(a: *const Collector, b: *const Collector) bool {
        if (!std.mem.eql(u8, a.raw_bytes.items, b.raw_bytes.items)) return false;
        if (a.raw.items.len != b.raw.items.len) return false;
        for (a.raw.items, b.raw.items) |x, y| {
            if (x.kind != y.kind or x.index != y.index or x.start != y.start or x.len != y.len) return false;
        }
        if (a.segments.items.len != b.segments.items.len) return false;
        for (a.segments.items, b.segments.items) |x, y| {
            if (x.kind != y.kind or x.index != y.index) return false;
            if (!std.mem.eql(u8, x.bytes.items, y.bytes.items)) return false;
        }
        return true;
    }

    pub fn dump(self: *const Collector) void {
        for (self.segments.items) |s| {
            std.debug.print("  {s}#{d} [{s}]\n", .{ @tagName(s.kind), s.index, s.bytes.items });
        }
    }
};

test "utf8SafeLen holds back only an incomplete trailing sequence" {
    const euro = "\u{20AC}";
    const clef = "\u{1D11E}";
    try std.testing.expectEqual(@as(usize, 2), utf8SafeLen("ab"));
    try std.testing.expectEqual(@as(usize, 1), utf8SafeLen("a" ++ euro[0..2]));
    try std.testing.expectEqual(@as(usize, 4), utf8SafeLen("a" ++ euro));
    try std.testing.expectEqual(@as(usize, 0), utf8SafeLen(clef[0..3]));
    try std.testing.expectEqual(@as(usize, 4), utf8SafeLen(clef));
    try std.testing.expectEqual(@as(usize, 2), utf8SafeLen("a\xff"));
    try std.testing.expectEqual(@as(usize, 3), utf8SafeLen("\x80\x80\x80"));
}

test "wire names cover both streaming protocols" {
    try std.testing.expectEqualStrings("input_json_delta", wire(.args).anthropic_delta_type);
    try std.testing.expectEqualStrings("reasoning_content", wire(.thinking).openai_delta_field);
    try std.testing.expectEqualStrings("text", wire(.text).anthropic_block_type);
    const args: StreamEvent = .{ .tool_call_args_delta = .{ .index = 0, .bytes = "{" } };
    try std.testing.expectEqual(Channel.args, channelOf(args).?);
    try std.testing.expectEqual(@as(?Channel, null), channelOf(.{ .tool_call_end = 0 }));
}

test "collector joins adjacent deltas and keeps structural events apart" {
    var c = Collector.init(std.testing.allocator);
    defer c.deinit();
    try c.record(.{ .text_delta = "a" });
    try c.record(.{ .text_delta = "b" });
    try c.record(.{ .tool_call_start = .{ .index = 0, .name = "f" } });
    try c.record(.{ .tool_call_args_delta = .{ .index = 0, .bytes = "{" } });
    try c.record(.{ .tool_call_args_delta = .{ .index = 0, .bytes = "}" } });
    try c.record(.{ .tool_call_end = 0 });
    try c.record(.{ .text_delta = "" });
    try std.testing.expectEqual(@as(usize, 5), c.segments.items.len);
    try std.testing.expectEqualStrings("ab", c.segments.items[0].bytes.items);
    try std.testing.expectEqualStrings("{}", c.segments.items[2].bytes.items);
    try std.testing.expectEqual(@as(usize, 1), c.empty_deltas);
}
