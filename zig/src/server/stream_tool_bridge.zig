const std = @import("std");
const json = @import("json");
const stream = @import("core").stream_tool;
const chat = @import("chat.zig");
const reply_text = @import("reply_text.zig");
const tool_params = @import("tool_params.zig");
const tool_parse = @import("tool_parse.zig");
const tool_specs = @import("tool_specs.zig");
const log = @import("log.zig");

/// Decided before any output: a late fallback could not take back events already streamed.
pub fn eligible(g: anytype) bool {
    // Thinking calls need the final close/answer context before the parser can decide their channel.
    if (comptime @hasField(@TypeOf(g.*), "thinking")) if (g.thinking) return false;
    return eligibleBytes(g);
}

fn eligibleBytes(g: anytype) bool {
    const sink = g.sink orelse return false;
    if (sink.stream_event == null or g.tools.len == 0 or g.single or (@hasField(@TypeOf(g.*), "loop_guard") and g.loop_guard) or g.lp != null or g.recipient != null) return false;
    const t = g.srv.text;
    if (!t.exact_token_bytes or t.vtable.token_bytes == null) return false;
    if (t.vtable.format != .template or t.native_inkling2 or t.native_ernie or t.native_deepseek) return false;
    if (!std.mem.eql(u8, g.srv.markers.close, "</think>")) return false;
    if (g.stops.strings.len > 8) return false;
    for (g.stops.strings) |s| if (s.len == 0 or s.len > 64 or !std.unicode.utf8ValidateSlice(s)) return false;
    const parts = t.templateParts() orelse [2][]const u8{ t.templateSource(), "" };
    for (parts) |source| {
        for ([_][]const u8{ "<function=", "<invoke name=", "<｜DSML｜function_calls>" }) |tag| {
            if (std.mem.indexOf(u8, source, tag) != null) return true;
        }
        if (std.mem.indexOf(u8, source, "<tool_call>") != null and
            std.mem.indexOf(u8, source, "\"name\"") != null and
            std.mem.indexOf(u8, source, "\"arguments\"") != null and
            std.mem.indexOf(u8, source, "<arg_key>") == null) return true;
    }
    return false;
}

/// Preserve the former exact-byte stream's end classification when thinking requires deferred channel parsing.
pub fn deferredReason(g: anytype, raw: []const u8, natural: []const u8) chat.Failure![]const u8 {
    if (!g.thinking or !eligibleBytes(g) or !std.mem.eql(u8, natural, "stop") or g.stops.matched(raw) != null) return natural;
    const Flags = struct {
        cut: bool = false,
        fn emit(ctx: *anyopaque, event: stream.StreamEvent) stream.Sink.Error!void {
            const flags: *@This() = @ptrCast(@alignCast(ctx));
            if (event == .truncated) switch (event.truncated.reason) {
                .partial_tool_header, .unclosed_tool_call => flags.cut = true,
                else => {},
            };
        }
    };
    var parser = stream.StreamParser.init(g.a, .{ .starts_in_thinking = true }) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return natural;
    };
    defer parser.deinit();
    var flags: Flags = .{};
    const sink: stream.Sink = .{ .ctx = &flags, .emitFn = Flags.emit };
    parser.feed(raw, sink) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return natural;
    };
    parser.finish(sink) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return natural;
    };
    return if (flags.cut) "length" else natural;
}

/// The parser owns every stop and boundary decision; a chunk's events wait for its token frame, then go out.
pub const Stream = struct {
    parser: stream.StreamParser,
    output: chat.Sink,
    tools: []const @import("json").Value,
    offered_names: []const []const u8,
    pass_unoffered: bool = false,
    chunk: std.heap.ArenaAllocator,
    held: std.ArrayList(stream.StreamEvent) = .empty,
    complete: u32 = 0,
    argument_started: bool = false,
    cut_call: bool = false,
    refused: bool = false,
    stopped: bool = false,
    stop_index: ?u32 = null,

    pub fn init(g: anytype) error{OutOfMemory}!Stream {
        var names: std.ArrayList([]const u8) = .empty;
        for (g.tools) |tool| {
            const name = try tool_specs.toolName(g.a, tool);
            if (name.len > 0) try names.append(g.a, name);
        }
        const typer = try g.a.create(Typer);
        typer.* = .{ .a = g.a, .schemas = try tool_params.schemas(g.a, g.tools), .offered_names = names.items };
        return .{
            .parser = stream.StreamParser.init(g.srv.gpa, .{
                .stop_sequences = g.stops.strings,
                .think = true,
                .starts_in_thinking = g.thinking,
                .typer = typer.typer(),
            }) catch |e| switch (e) {
                error.OutOfMemory => return error.OutOfMemory,
                else => unreachable,
            },
            .output = g.sink.?,
            .tools = g.tools,
            .offered_names = names.items,
            .pass_unoffered = g.srv.config.pass_unoffered_tools,
            .chunk = .init(g.srv.gpa),
        };
    }

    pub fn deinit(s: *Stream) void {
        s.parser.deinit();
        s.chunk.deinit();
    }

    fn sink(s: *Stream) stream.Sink {
        return .{ .ctx = s, .emitFn = event };
    }

    fn event(ctx: *anyopaque, e: stream.StreamEvent) stream.Sink.Error!void {
        const s: *Stream = @ptrCast(@alignCast(ctx));
        var name: []const u8 = if (e == .tool_call_start) e.tool_call_start.name else "";
        if (e == .tool_call_start) {
            var known = false;
            for (s.tools) |tool| {
                const f = tool.get("function") orelse tool;
                if (std.mem.eql(u8, f.strField("name") orelse "", e.tool_call_start.name)) known = true;
            }
            if (!known) if (tool_parse.mcpAlias(s.offered_names, name)) |offered| {
                log.line("info: resolved tool call name '{s}' -> '{s}'", .{ reply_text.pyStrip(name), offered });
                name = offered;
                known = true;
            } else if (s.pass_unoffered) {
                // a case or space variant of an offered name is that tool, as the whole reply reads it, never unoffered
                if (tool_parse.resolveOfferedSlice(s.offered_names, name)) |offered| {
                    name = offered;
                    known = true;
                } else if (tool_parse.plausibleToolName(name)) {
                    name = reply_text.pyStrip(name);
                    log.line("warning: passed through unoffered tool call '{s}' to client", .{name});
                    known = true;
                }
            };
            if (!known or e.tool_call_start.index >= 128) s.refused = true;
            s.argument_started = false;
        }
        if (s.refused) return;
        switch (e) {
            .tool_call_args_delta => |d| if (!s.argument_started) {
                s.argument_started = true;
                if (d.bytes.len == 0 or d.bytes[0] != '{') {
                    s.refused = true;
                    return;
                }
            },
            .tool_call_end => s.complete += 1,
            .truncated => |t| switch (t.reason) {
                .partial_tool_header, .unclosed_tool_call => s.cut_call = true,
                .unclosed_thinking => {},
                .malformed_tool_call, .malformed_utf8, .argument_limit => s.refused = true,
            },
            .stop_matched => |index| {
                s.stopped = true;
                s.stop_index = index;
            },
            else => {},
        }
        const a = s.chunk.allocator();
        try s.held.append(a, switch (e) {
            .thinking_delta => |b| .{ .thinking_delta = try a.dupe(u8, b) },
            .text_delta => |b| .{ .text_delta = try a.dupe(u8, b) },
            .tool_call_start => |t| .{ .tool_call_start = .{ .index = t.index, .name = try a.dupe(u8, name) } },
            .tool_call_args_delta => |d| .{ .tool_call_args_delta = .{ .index = d.index, .bytes = try a.dupe(u8, d.bytes) } },
            else => e,
        });
    }

    /// Parses one committed token; true once the parser ended the reply, on a resolved stop or a refused call.
    pub fn token(s: *Stream, g: anytype, id: u32) chat.Failure!bool {
        const bytes = (try g.srv.text.tokenBytes(s.chunk.allocator(), id)) orelse return error.Failed;
        s.parser.feed(bytes, s.sink()) catch |e| return s.failure(g, e);
        return s.refused or s.stopped;
    }

    /// Sends the events the committed tokens settled, after the chunk's own token frame.
    pub fn flush(s: *Stream, g: anytype) chat.Failure!bool {
        defer {
            s.held = .empty;
            _ = s.chunk.reset(.retain_capacity);
        }
        if (s.refused) return false;
        var wrote = false;
        for (s.held.items) |e| {
            s.output.stream_event.?(s.output.ctx, e) catch return s.failure(g, error.Disconnected);
            if (e != .stop_matched) wrote = true;
        }
        return wrote;
    }

    pub fn finish(s: *Stream, g: anytype) chat.Failure!void {
        if (s.refused) return error.Failed;
        s.parser.finish(s.sink()) catch |e| return s.failure(g, e);
        if (try s.flush(g)) g.wrote_ns = @import("clock.zig").nowNs(g.srv.io);
        if (s.refused) return error.Failed;
    }

    /// The reply's own end as the parser read it: deadline, cancel and loop stop are kept by the caller.
    pub fn reason(s: *const Stream, natural: []const u8) []const u8 {
        if (s.stopped and std.mem.eql(u8, natural, "length")) return "stop";
        if (!s.stopped and s.cut_call and std.mem.eql(u8, natural, "stop")) return "length";
        return natural;
    }

    /// The stop string that ended the reply; none when another cause ended it first.
    pub fn matched(s: *const Stream, strings: []const []const u8, finish_reason: []const u8) ?[]const u8 {
        const i = s.stop_index orelse return null;
        return if (std.mem.eql(u8, finish_reason, "stop")) strings[i] else null;
    }

    fn failure(_: *Stream, g: anytype, e: stream.Sink.Error) chat.Failure {
        return switch (e) {
            error.OutOfMemory => error.OutOfMemory,
            error.Disconnected => blk: {
                g.cancel();
                break :blk error.Cancelled;
            },
        };
    }
};

/// `<parameter=K>` values read by the offered schemas as the whole reply reads them (`tool_parse.functionBlock`).
const Typer = struct {
    a: std.mem.Allocator,
    schemas: tool_params.Schemas,
    offered_names: []const []const u8,
    /// The schema of the value `typed` accepted last; the parser encodes that value before it opens another.
    current: tool_params.Schema = undefined,

    fn typer(t: *Typer) stream.Typer {
        return .{ .ctx = t, .typedFn = typed, .encodeFn = encode };
    }

    /// Held only where `decode` may read the text as another type; the normalize opt-in needs no more.
    fn typed(ctx: *anyopaque, name: []const u8, key: []const u8) error{OutOfMemory}!bool {
        const t: *Typer = @ptrCast(@alignCast(ctx));
        t.current = try tool_params.schemaOf(&t.schemas, tool_parse.mcpAlias(t.offered_names, name) orelse name, key, t.a);
        return tool_params.schemaTakesJson(t.a, t.current);
    }

    /// Strict JSON: a non-finite number keeps the model's text as a string, a lone surrogate goes out escaped.
    fn encode(ctx: *anyopaque, value: []const u8) error{OutOfMemory}![]const u8 {
        const t: *Typer = @ptrCast(@alignCast(ctx));
        const decoded = try tool_params.decode(t.a, value, t.current, true);
        const v: json.Value = if (tool_params.finite(decoded)) decoded else .{ .string = value };
        const text = try json.stringify(t.a, v, .{ .ascii = false, .compact = true });
        if (std.unicode.utf8ValidateSlice(text)) return text;
        return json.stringify(t.a, v, .{ .ascii = true, .compact = true });
    }
};
