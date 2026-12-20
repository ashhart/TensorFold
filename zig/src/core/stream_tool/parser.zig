//! Incremental parser for streamed thinking, prose and tool calls: any byte split yields the same event stream.

const std = @import("std");
const events = @import("events.zig");
const boundary = @import("boundary.zig");
const json_value = @import("json_value.zig");
const dialects = @import("dialects.zig");

const Allocator = std.mem.Allocator;
const Sink = events.Sink;
const Channel = events.Channel;
const isSpace = dialects.isSpace;

const types = @import("types.zig");
const utf8 = @import("utf8.zig");
const typed_value = @import("typed_value.zig");
const InternalError = Sink.Error || error{ArgumentLimit};
const max_slots = types.max_slots;
const max_attr = types.max_attr;
const max_key = types.max_key;
const Fire = types.Fire;
const Slot = types.Slot;
const State = types.State;
const Head = types.Head;
const Step = types.Step;
const Active = types.Active;
pub const max_stops = types.max_stops;
pub const Config = types.Config;
pub const InitError = types.InitError;

pub const StreamParser = struct {
    gpa: Allocator,
    stops: [][]u8,
    think: bool,
    max_name: usize,
    max_args: usize,
    argument_bytes: usize = 0,
    encoding: utf8.Validator = .{},
    out: events.DeltaBuffer,
    raw: []u8,
    raw_len: usize = 0,
    hold: boundary.Hold = .{},
    state: State,
    block: u8 = 0,
    head: Head = .key1_open,
    scan: json_value.Scanner = .{},
    mark: usize = 0,
    name_start: usize = 0,
    name_end: usize = 0,
    call: ?u32 = null,
    next_index: u32 = 0,
    block_committed: bool = false,
    first_param: bool = true,
    attr: [max_attr]u8 = undefined,
    attr_len: usize = 0,
    raw_value: bool = false,
    value_started: bool = false,
    value_closed: bool = false,
    newline_held: bool = false,
    held: typed_value.Held,
    /// Pattern bytes compared so far; tests use it to show the parse stays linear in the input length.
    work: u64 = 0,

    pub fn init(gpa: Allocator, cfg: Config) InitError!StreamParser {
        if (cfg.stop_sequences.len > max_stops) return error.TooManyStops;
        for (cfg.stop_sequences) |s| {
            if (s.len == 0) return error.EmptyStop;
            if (s.len > boundary.max_pattern) return error.StopTooLong;
            if (!std.unicode.utf8ValidateSlice(s)) return error.InvalidStopUtf8;
        }
        if (cfg.scratch_bytes < 16) return error.ScratchTooSmall;
        if (cfg.max_header_bytes < 64) return error.HeaderTooSmall;
        if (cfg.max_name_bytes == 0 or cfg.max_name_bytes > cfg.max_header_bytes) return error.NameLimitInvalid;
        const stops = try gpa.alloc([]u8, cfg.stop_sequences.len);
        var made: usize = 0;
        errdefer {
            for (stops[0..made]) |s| gpa.free(s);
            gpa.free(stops);
        }
        while (made < stops.len) : (made += 1) stops[made] = try gpa.dupe(u8, cfg.stop_sequences[made]);
        const out = try gpa.alloc(u8, cfg.scratch_bytes);
        errdefer gpa.free(out);
        const raw = try gpa.alloc(u8, cfg.max_header_bytes);
        errdefer gpa.free(raw);
        const held = try typed_value.Held.init(gpa, cfg.typer, cfg.max_name_bytes);
        return .{
            .gpa = gpa,
            .stops = stops,
            .think = cfg.think,
            .max_name = cfg.max_name_bytes,
            .max_args = cfg.max_argument_bytes,
            .out = .{ .bytes = out },
            .raw = raw,
            .held = held,
            .state = if (cfg.think and cfg.starts_in_thinking) .thinking else .text,
        };
    }

    pub fn deinit(self: *StreamParser) void {
        for (self.stops) |s| self.gpa.free(s);
        self.gpa.free(self.stops);
        self.gpa.free(self.out.bytes);
        self.gpa.free(self.raw);
        self.held.deinit(self.gpa);
        self.* = undefined;
    }

    /// Parse the next piece of output; after an error from the sink only `deinit` is valid.
    pub fn feed(self: *StreamParser, bytes: []const u8, sink: Sink) Sink.Error!void {
        for (bytes) |b| {
            if (self.state == .done) break;
            switch (self.encoding.push(b)) {
                .bad => return self.rejectEncoding(sink),
                .more => continue,
                .complete => |word| for (word) |c| {
                    self.hold.push(c);
                    self.pump(sink, false) catch |err| switch (err) {
                        error.ArgumentLimit => return,
                        else => |e| return e,
                    };
                },
            }
        }
    }

    pub fn finish(self: *StreamParser, sink: Sink) Sink.Error!void {
        if (self.state == .done) return;
        if (self.encoding.len != 0) return self.rejectEncoding(sink);
        self.pump(sink, true) catch |err| switch (err) {
            error.ArgumentLimit => return,
            else => |e| return e,
        };
        if (self.state != .done) try self.closeOpen(sink);
    }

    fn rejectEncoding(self: *StreamParser, sink: Sink) Sink.Error!void {
        try self.out.flushAll(sink);
        try sink.emit(.{ .truncated = .{ .reason = .malformed_utf8, .index = self.call } });
        self.call = null;
        self.state = .done;
    }

    fn tags(self: *const StreamParser) dialects.Block {
        return dialects.blocks[self.block];
    }

    fn active(self: *const StreamParser) Active {
        var a: Active = .{};
        const blk = self.tags();
        switch (self.state) {
            .text => {
                if (self.think) a.add(dialects.think_open, .{ .fire = .think_open });
                for (dialects.blocks, 0..) |b, i| a.add(b.open, .{ .fire = .block_open, .arg = @intCast(i) });
            },
            .thinking => a.add(dialects.think_close, .{ .fire = .think_close }),
            .idle => {
                a.add(blk.invoke_open, .{ .fire = .invoke_open });
                a.add(blk.close, .{ .fire = .block_close });
            },
            .body => {
                a.add(blk.param_open, .{ .fire = .param_open });
                a.add(blk.invoke_close, .{ .fire = .invoke_close });
                a.add(blk.close, .{ .fire = .block_close });
            },
            .value => a.add(blk.param_close, .{ .fire = .param_close }),
            .json_args, .done => {},
            .json_head, .json_tail, .inv_name, .inv_attrs, .key, .key_attrs, .discard => {
                a.add(blk.close, .{ .fire = .block_close });
            },
        }
        if (self.state != .done) {
            for (self.stops, 0..) |s, i| a.add(s, .{ .fire = .stop, .arg = @intCast(i) });
        }
        return a;
    }

    fn pump(self: *StreamParser, sink: Sink, eos: bool) InternalError!void {
        var retries: u8 = 0;
        while (self.hold.len > 0 and self.state != .done) {
            const a = self.active();
            const verdict = boundary.decide(self.hold.bytes(), a.pats[0..a.n], &self.work);
            switch (verdict) {
                .fire => |i| {
                    self.hold.drop(a.pats[i].len);
                    retries = 0;
                    try self.fire(a.slots[i], a.pats[i], sink);
                    continue;
                },
                .wait => if (!eos) return,
                .content => {},
            }
            switch (try self.onByte(self.hold.buf[0], sink)) {
                .consumed => {
                    self.hold.drop(1);
                    retries = 0;
                },
                .retry => {
                    retries += 1;
                    std.debug.assert(retries < 4);
                },
            }
        }
    }

    fn fire(self: *StreamParser, slot: Slot, pat: []const u8, sink: Sink) InternalError!void {
        switch (slot.fire) {
            .stop => {
                try self.closeOpen(sink);
                try sink.emit(.{ .stop_matched = slot.arg });
            },
            .think_open, .think_close => {
                try self.flushAll(sink);
                self.state = if (slot.fire == .think_open) .thinking else .text;
            },
            .block_open => {
                try self.flushAll(sink);
                self.block = slot.arg;
                self.block_committed = false;
                self.raw_len = 0;
                self.state = .idle;
                const fits = self.rawAppend(pat);
                std.debug.assert(fits);
            },
            .block_close => switch (self.state) {
                .json_head, .inv_name, .inv_attrs => _ = try self.literal(sink, pat),
                .json_tail => {
                    try self.endCall(sink);
                    self.state = .text;
                },
                else => {
                    try self.dropCall(.malformed_tool_call, sink);
                    self.state = .text;
                },
            },
            .invoke_open => {
                if (!self.rawAppend(pat)) {
                    _ = try self.literal(sink, pat);
                    return;
                }
                self.mark = self.raw_len;
                self.state = .inv_name;
            },
            .invoke_close => {
                try self.putAll(.args, "}", sink);
                try self.endCall(sink);
                self.state = .idle;
            },
            .param_open => {
                if (!self.first_param) try self.putAll(.args, ",", sink);
                try self.putAll(.args, "\"", sink);
                self.held.key_len = 0;
                self.state = .key;
            },
            .param_close => {
                if (self.raw_value) {
                    if (!self.value_closed and !self.scan.finishScalar()) {
                        _ = try self.malformed(sink);
                        return;
                    }
                } else if (self.held.on) {
                    if (!try self.closeTyped(sink)) return;
                } else try self.putAll(.args, "\"", sink);
                self.first_param = false;
                self.state = .body;
            },
        }
    }

    fn onByte(self: *StreamParser, b: u8, sink: Sink) InternalError!Step {
        switch (self.state) {
            .text => try self.put(.text, b, sink),
            .thinking => try self.put(.thinking, b, sink),
            .discard, .done => {},
            .idle => {
                if (b == '{' and self.tags().json) {
                    self.head = .key1_open;
                    self.state = .json_head;
                } else if (!isSpace(b)) return self.literal(sink, "");
                if (!self.rawAppend(&.{b})) return self.literal(sink, "");
            },
            .json_head => return self.headByte(b, sink),
            .json_args => switch (self.scan.step(b)) {
                .more => try self.put(.args, b, sink),
                .done => {
                    try self.put(.args, b, sink);
                    self.state = .json_tail;
                },
                .done_before => {
                    self.state = .json_tail;
                    return .retry;
                },
                .bad => return self.malformed(sink),
            },
            .json_tail => {
                if (b == '}') {
                    try self.endCall(sink);
                    self.state = .idle;
                } else if (!isSpace(b)) return self.malformed(sink);
            },
            .inv_name => return self.nameByte(b, sink),
            .inv_attrs => {
                if (b == '>') return self.commitInvoke(sink);
                if (b == '<' or !self.rawAppend(&.{b})) return self.literal(sink, "");
            },
            .body => if (!isSpace(b)) return self.malformed(sink),
            .key => return self.keyByte(b, sink),
            .key_attrs => {
                if (b == '>') {
                    const raw = std.mem.indexOf(u8, self.attr[0..self.attr_len], dialects.raw_attr) != null;
                    try self.openValue(raw, sink);
                } else if (b == '<' or self.attr_len == max_attr) {
                    return self.malformed(sink);
                } else {
                    self.attr[self.attr_len] = b;
                    self.attr_len += 1;
                }
            },
            .value => return self.valueByte(b, sink),
        }
        return .consumed;
    }

    fn headByte(self: *StreamParser, b: u8, sink: Sink) InternalError!Step {
        const space = isSpace(b);
        var next = self.head;
        switch (self.head) {
            .key1_open, .key2_open => if (b == '"') {
                next = if (self.head == .key1_open) .key1 else .key2;
                self.mark = self.raw_len + 1;
            } else if (!space) return self.literal(sink, ""),
            .key1, .key2 => if (b == '"') {
                const key = self.raw[self.mark..self.raw_len];
                const good = if (self.head == .key1)
                    std.mem.eql(u8, key, "name")
                else
                    std.mem.eql(u8, key, "arguments") or std.mem.eql(u8, key, "parameters");
                if (!good) return self.literal(sink, "");
                next = if (self.head == .key1) .colon1 else .colon2;
            } else if (!dialects.isKeyByte(b) or self.raw_len - self.mark >= max_key) {
                return self.literal(sink, "");
            },
            .colon1, .colon2 => if (b == ':') {
                next = if (self.head == .colon1) .name_open else .value_start;
            } else if (!space) return self.literal(sink, ""),
            .name_open => if (b == '"') {
                next = .name;
                self.mark = self.raw_len + 1;
            } else if (!space) return self.literal(sink, ""),
            .name => if (b == '"') {
                if (!self.nameOk()) return self.literal(sink, "");
                self.markName();
                next = .after_name;
            } else if (!dialects.isNameByte(b) or self.raw_len - self.mark >= self.max_name) {
                return self.literal(sink, "");
            },
            .after_name => if (b == ',') {
                next = .key2_open;
            } else if (b == '}') {
                try self.commit(sink);
                try self.putAll(.args, "{}", sink);
                try self.endCall(sink);
                self.state = .idle;
                return .consumed;
            } else if (!space) return self.literal(sink, ""),
            .value_start => if (!space) {
                try self.commit(sink);
                self.scan = .{};
                self.state = .json_args;
                return .retry;
            },
        }
        if (!self.rawAppend(&.{b})) return self.literal(sink, "");
        self.head = next;
        return .consumed;
    }

    fn nameByte(self: *StreamParser, b: u8, sink: Sink) InternalError!Step {
        const quoted = self.tags().quoted;
        if (b == @as(u8, if (quoted) '"' else '>')) {
            if (!self.nameOk()) return self.literal(sink, "");
            self.markName();
            if (!quoted) return self.commitInvoke(sink);
            if (!self.rawAppend(&.{b})) return self.literal(sink, "");
            self.state = .inv_attrs;
            return .consumed;
        }
        if (!dialects.isNameByte(b) or self.raw_len - self.mark >= self.max_name) return self.literal(sink, "");
        if (!self.rawAppend(&.{b})) return self.literal(sink, "");
        return .consumed;
    }

    fn markName(self: *StreamParser) void {
        self.name_start = self.mark;
        self.name_end = self.raw_len;
    }

    fn nameOk(self: *const StreamParser) bool {
        const name = self.raw[self.mark..self.raw_len];
        return name.len > 0 and std.unicode.utf8ValidateSlice(name);
    }

    fn keyByte(self: *StreamParser, b: u8, sink: Sink) InternalError!Step {
        const quoted = self.tags().quoted;
        if (b == @as(u8, if (quoted) '"' else '>')) {
            if (self.held.key_len == 0) return self.malformed(sink);
            try self.putAll(.args, "\":", sink);
            if (quoted) {
                self.attr_len = 0;
                self.state = .key_attrs;
            } else try self.openValue(false, sink);
            return .consumed;
        }
        const need = std.unicode.utf8ByteSequenceLength(b) catch 1;
        if (!dialects.isNameByte(b) or need > self.max_name - self.held.key_len) return self.malformed(sink);
        self.held.key[self.held.key_len] = b;
        self.held.key_len += 1;
        try self.put(.args, b, sink);
        return .consumed;
    }

    fn openValue(self: *StreamParser, raw: bool, sink: Sink) InternalError!void {
        self.raw_value = raw;
        self.value_started = false;
        self.value_closed = false;
        self.newline_held = false;
        self.scan = .{};
        // the name stays in `raw` from its commit until the call ends: nothing appends to `raw` inside a call
        const typed = try self.held.open(self.raw[self.name_start..self.name_end], !raw and !self.tags().quoted);
        if (!raw and !typed) try self.putAll(.args, "\"", sink);
        self.state = .value;
    }

    fn valueByte(self: *StreamParser, b: u8, sink: Sink) InternalError!Step {
        if (!self.value_started) {
            self.value_started = true;
            if (b == '\n') return .consumed;
        }
        if (self.newline_held) {
            self.newline_held = false;
            const step = try self.valueOut('\n', sink);
            if (step != .consumed) return step;
        }
        if (b == '\n') {
            self.newline_held = true;
            return .consumed;
        }
        return self.valueOut(b, sink);
    }

    fn valueOut(self: *StreamParser, b: u8, sink: Sink) InternalError!Step {
        if (self.held.on) {
            try self.keep(b, sink);
            return .consumed;
        }
        if (!self.raw_value) {
            var buf: [6]u8 = undefined;
            try self.putAll(.args, dialects.escape(b, &buf), sink);
            return .consumed;
        }
        if (self.value_closed) return if (isSpace(b)) .consumed else self.malformed(sink);
        switch (self.scan.step(b)) {
            .more => try self.put(.args, b, sink),
            .done => {
                try self.put(.args, b, sink);
                self.value_closed = true;
            },
            .done_before => {
                self.value_closed = true;
                if (!isSpace(b)) return self.malformed(sink);
            },
            .bad => return self.malformed(sink),
        }
        return .consumed;
    }

    fn commitInvoke(self: *StreamParser, sink: Sink) InternalError!Step {
        try self.commit(sink);
        try self.putAll(.args, "{", sink);
        self.first_param = true;
        self.state = .body;
        return .consumed;
    }

    fn commit(self: *StreamParser, sink: Sink) InternalError!void {
        try self.flushAll(sink);
        const index = self.next_index;
        self.next_index += 1;
        self.call = index;
        self.argument_bytes = 0;
        self.block_committed = true;
        const name = self.raw[self.name_start..self.name_end];
        try sink.emit(.{ .tool_call_start = .{ .index = index, .name = name } });
        self.raw_len = 0;
    }

    fn endCall(self: *StreamParser, sink: Sink) InternalError!void {
        try self.flushAll(sink);
        const index = self.call.?;
        self.call = null;
        self.raw_len = 0;
        try sink.emit(.{ .tool_call_end = index });
    }

    fn dropCall(self: *StreamParser, reason: events.TruncationReason, sink: Sink) Sink.Error!void {
        try self.flushAll(sink);
        if (self.call) |index| {
            self.call = null;
            try sink.emit(.{ .truncated = .{ .reason = reason, .index = index } });
        }
    }

    fn malformed(self: *StreamParser, sink: Sink) InternalError!Step {
        try self.dropCall(.malformed_tool_call, sink);
        self.state = .discard;
        return .retry;
    }

    /// Uncommitted header that turned out not to be a tool call: its bytes go out as prose, unchanged.
    fn literal(self: *StreamParser, sink: Sink, tail: []const u8) InternalError!Step {
        self.state = .text;
        const held = self.raw_len;
        self.raw_len = 0;
        for (self.raw[0..held]) |c| try self.put(.text, c, sink);
        try self.putAll(.text, tail, sink);
        return .retry;
    }

    fn closeOpen(self: *StreamParser, sink: Sink) Sink.Error!void {
        try self.flushAll(sink);
        const reason: ?events.TruncationReason = switch (self.state) {
            .text, .discard, .done => null,
            .thinking => .unclosed_thinking,
            .idle => if (self.block_committed) null else .partial_tool_header,
            .json_head, .inv_name, .inv_attrs => .partial_tool_header,
            .json_args, .json_tail, .body, .key, .key_attrs, .value => .unclosed_tool_call,
        };
        if (reason) |r| try sink.emit(.{ .truncated = .{ .reason = r, .index = self.call } });
        self.call = null;
        self.state = .done;
    }

    fn rawAppend(self: *StreamParser, bytes: []const u8) bool {
        if (self.raw.len - self.raw_len < bytes.len) return false;
        @memcpy(self.raw[self.raw_len..][0..bytes.len], bytes);
        self.raw_len += bytes.len;
        return true;
    }

    /// A typed value's byte, held until its close; the held bytes count toward the argument limit.
    fn keep(self: *StreamParser, b: u8, sink: Sink) InternalError!void {
        if (self.held.bytes.items.len >= self.max_args - self.argument_bytes) return self.overLimit(sink);
        try self.held.bytes.append(self.gpa, b);
    }

    /// Sends a typed value's JSON text in scratch-sized pieces once all of it fits; false when the call was dropped.
    fn closeTyped(self: *StreamParser, sink: Sink) InternalError!bool {
        const text = (try self.held.encode(self.gpa)) orelse {
            _ = try self.malformed(sink);
            return false;
        };
        if (text.len > self.max_args - self.argument_bytes) try self.overLimit(sink);
        try self.flushAll(sink);
        try typed_value.send(sink, self.call.?, text, self.out.bytes.len);
        self.argument_bytes += text.len;
        return true;
    }

    fn overLimit(self: *StreamParser, sink: Sink) InternalError!void {
        try self.dropCall(.argument_limit, sink);
        self.state = .done;
        return error.ArgumentLimit;
    }

    fn put(self: *StreamParser, channel: Channel, b: u8, sink: Sink) InternalError!void {
        if (channel == .args) {
            const need = std.unicode.utf8ByteSequenceLength(b) catch 1;
            if (need > self.max_args - self.argument_bytes) return self.overLimit(sink);
            self.argument_bytes += 1;
        }
        try self.out.put(channel, if (channel == .args) self.call.? else 0, b, sink);
    }

    fn putAll(self: *StreamParser, channel: Channel, bytes: []const u8, sink: Sink) InternalError!void {
        for (bytes) |b| try self.put(channel, b, sink);
    }

    fn flushAll(self: *StreamParser, sink: Sink) Sink.Error!void {
        try self.out.flushAll(sink);
    }
};
