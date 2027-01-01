//! Tool calls as a grammar in the template's markup: required or named calls, or auto replies offering strict tools.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const errors = @import("errors.zig");
const prompt = @import("prompt.zig");
const tool_specs = @import("tool_specs.zig");
const lfm2 = @import("tool_grammar_lfm2.zig");
const deepseek = @import("tool_grammar_deepseek.zig");
const inkling = @import("tool_grammar_inkling.zig");
const atem = @import("tool_grammar_atem.zig");
const hy4 = @import("tool_grammar_hy4.zig");
const xml_schema = @import("tool_grammar_xml_schema.zig");
const grammar = @import("grammar.zig");
const recipient_grammar = @import("recipient_grammar.zig");
const recipient_reply = @import("recipient_reply.zig");
const max_text = grammar.max_text;
const Server = @import("server.zig").Server;
const Value = json.Value;
const Cx = errors.Cx;
const Allocator = std.mem.Allocator;

/// The template's call envelope, with XML parameters or JSON arguments.
pub const Style = enum { xml, json, gemma, glm, minimax, deepseek, mistral };

const probe = "tfprobe_fn";
const key = "tfprobe_k";

/// Blanks around and between calls: the template's newlines, never an endless run.
const blanks = "[ \\t\\r\\n]{0,8}";

/// The most blank characters between an argument's JSON tokens (grammar.py BLANKS).
const value_blanks = 32;

/// The style of `rendered`, a turn that calls `probe` with {key: "v"}; null: markup this grammar does not write.
pub fn style(rendered: []const u8) ?Style {
    if (deepseek.isStyle(rendered, probe, key)) return .deepseek;
    if (std.mem.indexOf(u8, rendered, "[TOOL_CALLS]" ++ probe ++ "[ARGS]{") != null) return .mistral;
    if (std.mem.indexOf(u8, rendered, "<|tool_call>call:" ++ probe ++ "{") != null) return .gemma;
    if (std.mem.indexOf(u8, rendered, mm ++ "<invoke name=\"" ++ probe ++ "\">") != null) return .minimax;
    const at = std.mem.lastIndexOf(u8, rendered, "<tool_call>") orelse return null;
    const text = rendered[at..];
    if (std.mem.indexOf(u8, text, "<function=" ++ probe ++ ">") != null and std.mem.indexOf(u8, text, "<parameter=" ++ key ++ ">") != null) return .xml;
    if (std.mem.indexOf(u8, text, "\"" ++ probe ++ "\"") != null and std.mem.indexOf(u8, text, "\"arguments\"") != null) return .json;
    if (std.mem.indexOf(u8, text, "<tool_call>" ++ probe ++ "<arg_key>" ++ key ++ "</arg_key>") != null) return .glm;
    return null;
}

/// MiniMax-M3's prefix: one call block around every invoke, each argument an element (xgrammar's minimax_m3_xml).
const mm = "]<]minimax[>[";

/// The grammar for a reply that must call one of `tools`: one call, or (`parallel`) one or more, then the end.
pub fn structure(srv: *Server, cx: *Cx, tools: []const Value, parallel: bool, thinking: bool) errors.Refused!api.Structure {
    const rendered = try probed(srv, cx);
    if (@import("chat_inkling2.zig").enabled(srv) and inkling.isNative(rendered, probe)) return native(srv, cx, tools, parallel, thinking);
    if (srv.recipients and atem.isNative(rendered, probe, key)) if (try atem.build(cx.a, tools, parallel, thinking and !@import("recipient_grammar.zig").thoughtIsLast(srv))) |text| {
        try fits(cx, text);
        const reason = try std.fmt.allocPrint(cx.a, "tool_choice \"required\" or a named function on backend '{s}'", .{srv.backendName()});
        var st = try srv.compiledStructure(cx, .structural_tag, text, reason, false);
        st.field = "tool_choice";
        return st;
    };
    const is_hy4 = hy4.isNative(srv.text, rendered, probe, key);
    if (is_hy4) if (try hy4.build(cx.a, tools, false)) |once| {
        try fits(cx, once);
        const text = if (parallel) (try hy4.build(cx.a, tools, true)) orelse once else once;
        const reason = try std.fmt.allocPrint(cx.a, "tool_choice \"required\" or a named function on backend '{s}'", .{srv.backendName()});
        var st = try srv.compiledToolStructure(cx, text, reason, thinking);
        st.field = "tool_choice";
        return st;
    };
    const s = if (is_hy4) .json else style(rendered) orelse .json; // fallback uses canonical JSON markup
    const markup = lfm2.isStyle(rendered, probe, key);
    // measured for one call: parallel calls repeat that call's rule, and the limit counts each tool once
    const once = if (markup) try lfmBuild(cx, tools, false) else try build(cx.a, s, tools, false);
    try fits(cx, once);
    const text = if (!parallel) once else if (markup) try lfmBuild(cx, tools, true) else try build(cx.a, s, tools, true);
    const reason = try std.fmt.allocPrint(cx.a, "tool_choice \"required\" or a named function on backend '{s}'", .{srv.backendName()});
    var st = try srv.compiledToolStructure(cx, text, reason, thinking);
    // The structure names the request's field; the sentence above words the 400.
    st.field = "tool_choice";
    return st;
}

/// Inkling 2's required calls as its template writes them, on the shared compiler: its stops are the eos ids alone.
fn native(srv: *Server, cx: *Cx, tools: []const Value, parallel: bool, thinking: bool) errors.Refused!api.Structure {
    const once = try inkling.build(cx.a, tools, false);
    try fits(cx, once);
    const text = if (parallel) try inkling.build(cx.a, tools, true) else once;
    const reason = try std.fmt.allocPrint(cx.a, "tool_choice \"required\" or a named function on backend '{s}'", .{srv.backendName()});
    var st = try srv.compiledStructure(cx, .structural_tag, text, reason, thinking);
    st.field = "tool_choice";
    return st;
}

/// An auto reply's grammar: free text or calls, strict tools' arguments in their schema; null for LFM2's markup.
pub fn optionalStructure(srv: *Server, cx: *Cx, tools: []const Value, all: bool, parallel: bool, thinking: bool) errors.Refused!?api.Structure {
    const rendered = try probed(srv, cx);
    if (lfm2.isStyle(rendered, probe, key)) return null; // its call list is one grammar rule, not a tag a trigger opens
    const is_hy4 = hy4.isNative(srv.text, rendered, probe, key);
    if (is_hy4) if (try hy4.optional(cx.a, tools, all, false)) |once| {
        try fits(cx, once);
        const text = if (parallel) (try hy4.optional(cx.a, tools, all, true)) orelse once else once;
        const reason = try std.fmt.allocPrint(cx.a, "strict tools under tool_choice \"auto\" on backend '{s}'", .{srv.backendName()});
        var st = try srv.compiledStructure(cx, .structural_tag, text, reason, thinking);
        st.field = "tool_choice";
        return st;
    };
    const s = if (is_hy4) .json else style(rendered) orelse .json;
    const once = try optional(cx.a, s, tools, all, false);
    try fits(cx, once);
    const text = if (parallel) try optional(cx.a, s, tools, all, true) else once;
    const reason = try std.fmt.allocPrint(cx.a, "strict tools under tool_choice \"auto\" on backend '{s}'", .{srv.backendName()});
    var st = try srv.compiledStructure(cx, .structural_tag, text, reason, thinking);
    // The structure names the request's field; the sentence above words the 400.
    st.field = "tool_choice";
    return st;
}

/// Auto tools alongside response_format / guided_*: admit either valid tool calls or the formatted answer (or 400).
pub fn autoWithFormatStructure(srv: *Server, cx: *Cx, f: Value, s: grammar.Spec, prompt_ids: []const u32, tools: []const Value, all: bool, parallel: bool, thinking: bool) errors.Refused!api.Structure {
    const rendered = try probed(srv, cx);
    if (srv.recipients and prompt_ids.len > 0) return recipientWithFormat(srv, cx, f, s, prompt_ids, rendered, tools, all, parallel, thinking);
    if (lfm2.isStyle(rendered, probe, key)) {
        return cx.fail(.request, "{s} cannot be combined with tools under tool_choice \"auto\" on LFM2: set tool_choice \"none\" or drop {s}", .{ s.field, s.field });
    }
    if (@import("chat_inkling2.zig").enabled(srv) and inkling.isNative(rendered, probe)) {
        const once_json = try json.stringify(cx.a, try inkling.callsFormat(cx.a, tools, all, false), .{ .ascii = false, .compact = true });
        try fits(cx, once_json);
        const calls_json = if (!parallel) once_json else try json.stringify(cx.a, try inkling.callsFormat(cx.a, tools, all, true), .{ .ascii = false, .compact = true });
        const text = try wrapOr(cx.a, calls_json, try recipient_grammar.body(cx.a, s));
        if (text.len > max_text) return cx.fail(.request, "{s}: the grammar is {d} bytes, more than the {d} KiB a grammar may be", .{ s.field, text.len, max_text / 1024 });
        return srv.compiledStructure(cx, .structural_tag, text, s.field, thinking);
    }
    const is_hy4 = hy4.isNative(srv.text, rendered, probe, key);
    if (is_hy4) if (try hy4.buildFormat(cx.a, tools, all, false)) |once_fmt| {
        const once_json = try json.stringify(cx.a, once_fmt, .{ .ascii = false, .compact = true });
        try fits(cx, once_json);
        const calls_json = if (!parallel) once_json else blk: {
            const par_fmt = (try hy4.buildFormat(cx.a, tools, all, true)) orelse once_fmt;
            break :blk try json.stringify(cx.a, par_fmt, .{ .ascii = false, .compact = true });
        };
        const text = try wrapOr(cx.a, calls_json, try recipient_grammar.body(cx.a, s));
        if (text.len > max_text) return cx.fail(.request, "{s}: the grammar is {d} bytes, more than the {d} KiB a grammar may be", .{ s.field, text.len, max_text / 1024 });
        return srv.compiledStructure(cx, .structural_tag, text, s.field, thinking);
    };
    const st_style = if (is_hy4) .json else style(rendered) orelse .json;
    const once_calls = try json.stringify(cx.a, try autoCallFormat(cx.a, st_style, tools, all, false), .{ .ascii = false, .compact = true });
    try fits(cx, once_calls);
    const text = try buildWithFormat(cx.a, st_style, tools, all, parallel, s);
    if (text.len > max_text) return cx.fail(.request, "{s}: the grammar is {d} bytes, more than the {d} KiB a grammar may be", .{ s.field, text.len, max_text / 1024 });
    return srv.compiledStructure(cx, .structural_tag, text, s.field, thinking);
}

/// A recipient reply: a thought, then ATEM calls or the answer in `s` (structural tags too); else 400.
fn recipientWithFormat(srv: *Server, cx: *Cx, f: Value, s: grammar.Spec, prompt_ids: []const u32, rendered: []const u8, tools: []const Value, all: bool, parallel: bool, thinking: bool) errors.Refused!api.Structure {
    const place = recipient_reply.placeAfter((try recipient_reply.Reading.of(cx.a, srv.text, prompt_ids, &.{}, thinking)).lead);
    const last = recipient_grammar.thoughtIsLast(srv);
    // No room for a call (open answer, closing thought) or no ATEM calls: `s` as without tools.
    if (place == .text or (last and place == .thought) or !atem.isNative(rendered, probe, key)) return recipient_grammar.structure(srv, cx, f, s, prompt_ids, thinking);
    if (if (f.get("grammar_budget")) |b| b.truthy() else false) return cx.fail(.request, "grammar_budget holds the answer alone and cannot hold tool calls under tool_choice \"auto\": set tool_choice \"none\" or drop grammar_budget", .{});
    const once_fmt = (try atem.callsFormat(cx.a, tools, all, false)) orelse
        return cx.fail(.request, "{s} cannot be combined with tools under tool_choice \"auto\" on backend '{s}': a strict tool's parameters use schema keywords its ATEM grammar cannot hold; set tool_choice \"none\" or drop {s}", .{ s.field, srv.backendName(), s.field });
    try fits(cx, try json.stringify(cx.a, once_fmt, .{ .ascii = false, .compact = true }));
    const calls_fmt = if (parallel) (try atem.callsFormat(cx.a, tools, all, true)).? else once_fmt;
    const calls_json = try json.stringify(cx.a, calls_fmt, .{ .ascii = false, .compact = true });
    const text = (try recipient_grammar.wrappedWithCalls(cx.a, s, calls_json, place, thinking and !last)).?;
    if (text.len > max_text) return cx.fail(.request, "{s}: the grammar is {d} bytes, more than the {d} KiB a grammar may be", .{ s.field, text.len, max_text / 1024 });
    var st = try srv.compiledStructure(cx, .structural_tag, text, s.field, false);
    st.holds = .messages;
    return st;
}

/// The template's rendering of an assistant turn that calls `probe`; empty when it renders no such turn.
fn probed(srv: *Server, cx: *Cx) errors.Refused![]const u8 {
    const probe_turn = (try json.parse(cx.a, "[{\"role\": \"user\", \"content\": \"x\"}, {\"role\": \"assistant\", \"content\": \"\", \"tool_calls\": [{\"id\": \"call_0\", \"type\": \"function\", \"function\": {\"name\": \"" ++ probe ++ "\", \"arguments\": {\"" ++ key ++ "\": \"v\"}}}]}]")).ok;
    var scratch: Cx = .{ .a = cx.a };
    return if (prompt.renderIds(srv, &scratch, probe_turn, &.{}, false, null, false)) |ids| try srv.text.decode(cx.a, ids) else |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Refused => "",
    };
}

/// A call body's proposal grammar, activated only after a single-token opener; unavailable hints stay optional.
pub fn draftHint(srv: *Server, cx: *Cx, tools: []const Value, compiler: ?*api.grammar.Compiler) errors.Refused!?api.DraftHint {
    const c = compiler orelse return null;
    if (tools.len == 0) return null;
    const rendered = try probed(srv, cx);
    const text = if (hy4.isNative(srv.text, rendered, probe, key))
        (try hy4.optional(cx.a, tools, false, false)) orelse return null
    else blk: {
        const s = style(rendered) orelse return null;
        break :blk try optional(cx.a, s, tools, false, false);
    };
    if (text.len > max_text) return null;
    const parsed = switch (try json.parse(cx.a, text)) {
        .ok => |v| v,
        .err => return null,
    };
    const format = parsed.get("format") orelse return null;
    const tags = format.get("tags") orelse return null;
    if (tags != .array or tags.array.len == 0) return null;
    const tag = tags.array[0];
    const begin = tag.strField("begin") orelse return null;
    const content = tag.get("content") orelse return null;
    const end = tag.strField("end") orelse return null;
    const after = srv.text.tokenId(begin) orelse return null;
    const body = try node(cx.a, "sequence", &.{.{ "elements", try list(cx.a, &.{
        content, try constant(cx.a, end),
    }) }});
    const source = try json.stringify(cx.a, try node(cx.a, "structural_tag", &.{.{ "format", body }}), .{ .compact = true });
    var scratch: Cx = .{ .a = cx.a };
    @import("grammar.zig").checkNesting(&scratch, .structural_tag, source, "tools") catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Refused => return null,
    };
    var err: [512]u8 = undefined;
    if (source.len > max_text) return null;
    const compiled = c.compile(srv.io, .structural_tag, source, &err) catch return null;
    return .{ .compiled = compiled, .after = after };
}

fn lfmBuild(cx: *Cx, tools: []const Value, parallel: bool) errors.Refused![]const u8 {
    return lfm2.build(cx.a, tools, parallel) catch |err| switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.InvalidSchema => cx.fail(.request, "tools: LFM2 cannot enforce a required non-keyword property or an unsupported schema constraint", .{}),
    };
}

/// A 400 before compiling when one call's grammar (each tool's name and schema once) passes grammar.zig's limit.
fn fits(cx: *Cx, once: []const u8) errors.Refused!void {
    if (once.len > max_text) return cx.fail(.request, "tools: the tools' names and schemas make a {d}-byte grammar, more than the {d} KiB a grammar may be", .{ once.len, max_text / 1024 });
}

/// TENSORFOLD_TOOL_GRAMMAR=1 (legacy TF_DSV41_TOOL_GRAMMAR): every auto tools request is held as strict tools are.
pub fn autoAllEnv() !bool {
    if (std.c.getenv("TENSORFOLD_TOOL_GRAMMAR")) |v| return std.mem.eql(u8, std.mem.trim(u8, std.mem.span(v), " "), "1");
    return @import("sys").environment.read(bool, "TF_DSV41_TOOL_GRAMMAR", false);
}

/// Whether an auto reply offering `tools` gets a grammar: a tool marked "strict": true, or `all` are held.
pub fn autoWanted(tools: []const Value, all: bool) bool {
    if (tools.len == 0) return false;
    if (all) return true;
    for (tools) |t| if (strict(t)) return true;
    return false;
}

/// OpenAI's function.strict (or a bare tool's strict) is true.
pub fn strict(tool: Value) bool {
    const function = if (tool.get("function")) |f| (if (f == .object) f else tool) else tool;
    const s = function.get("strict") orelse return false;
    return s == .bool and s.bool;
}

/// The structural tag's JSON text (xgrammar's form).
pub fn build(a: Allocator, s: Style, tools: []const Value, parallel: bool) Allocator.Error![]const u8 {
    const format = try buildFormat(a, s, tools, true, parallel);
    return json.stringify(a, try node(a, "structural_tag", &.{.{ "format", format }}), .{ .ascii = false, .compact = true });
}

/// Structural tag admitting either valid tool call(s) under `auto` or an answer matching `spec`.
pub fn buildWithFormat(a: Allocator, s: Style, tools: []const Value, all: bool, parallel: bool, spec: grammar.Spec) Allocator.Error![]const u8 {
    const calls_json = try json.stringify(a, try autoCallFormat(a, s, tools, all, parallel), .{ .ascii = false, .compact = true });
    const answer_json = try recipient_grammar.body(a, spec);
    return wrapOr(a, calls_json, answer_json);
}

fn wrapOr(a: Allocator, left_json: []const u8, right_json: []const u8) Allocator.Error![]const u8 {
    return std.mem.concat(a, u8, &.{ "{\"type\":\"structural_tag\",\"format\":{\"type\":\"or\",\"elements\":[", left_json, ",", right_json, "]}}" });
}

fn autoCallFormat(a: Allocator, s: Style, tools: []const Value, all: bool, parallel: bool) Allocator.Error!Value {
    const primary = try buildFormat(a, s, tools, all, parallel);
    if (s == .mistral) {
        return node(a, "or", &.{.{ "elements", try list(a, &.{ primary, try buildFormat(a, .json, tools, all, parallel) }) }});
    }
    return primary;
}

fn buildFormat(a: Allocator, s: Style, tools: []const Value, all: bool, parallel: bool) Allocator.Error!Value {
    const one = try anyCall(a, s, tools, all);
    const ws = try node(a, "regex", &.{.{ "pattern", .{ .string = blanks } }});
    if (s == .minimax) { // one block: its invokes back to back, as the template writes parallel calls
        var inner: std.ArrayList(Value) = .empty;
        try inner.appendSlice(a, &.{ ws, try constant(a, mm ++ "<tool_call>\n"), one });
        if (parallel) try inner.append(a, try node(a, "star", &.{.{ "content", one }}));
        try inner.appendSlice(a, &.{ try constant(a, mm ++ "</tool_call>"), ws });
        return node(a, "sequence", &.{.{ "elements", .{ .array = inner.items } }});
    }
    var parts: std.ArrayList(Value) = .empty;
    try parts.append(a, ws);
    if (s == .deepseek) try parts.appendSlice(a, &.{ try constant(a, dsml_open), ws });
    try parts.append(a, one);
    if (parallel) try parts.append(a, try more(a, ws, one));
    try parts.append(a, ws);
    if (s == .deepseek) try parts.appendSlice(a, &.{ try constant(a, dsml_close), ws });
    return node(a, "sequence", &.{.{ "elements", .{ .array = parts.items } }});
}

/// The auto structural tag: any text; the call opener starts a call tag, after which text may resume (`parallel`).
pub fn optional(a: Allocator, s: Style, tools: []const Value, all: bool, parallel: bool) Allocator.Error![]const u8 {
    const tag = if (s == .deepseek) blk: {
        const ws = try node(a, "regex", &.{.{ "pattern", .{ .string = blanks } }});
        const one = try anyCall(a, s, tools, all);
        var parts: std.ArrayList(Value) = .empty;
        try parts.appendSlice(a, &.{ ws, one });
        if (parallel) try parts.append(a, try more(a, ws, one));
        try parts.append(a, ws);
        const content = try node(a, "sequence", &.{.{ "elements", .{ .array = parts.items } }});
        break :blk try node(a, "tag", &.{ .{ "begin", .{ .string = dsml_open } }, .{ "content", content }, .{ "end", .{ .string = dsml_close } } });
    } else if (s == .minimax) blk: {
        const one = try anyCall(a, s, tools, all);
        const content = if (!parallel) one else try node(a, "sequence", &.{.{ "elements", try list(a, &.{ one, try node(a, "star", &.{.{ "content", one }}) }) }});
        break :blk try node(a, "tag", &.{ .{ "begin", .{ .string = mm ++ "<tool_call>\n" } }, .{ "content", content }, .{ "end", .{ .string = mm ++ "</tool_call>" } } });
    } else try callTag(a, s, tools, all);
    // Mistral occasionally spells the canonical JSON envelope as well as its native marker.
    const tags = if (s == .mistral) try list(a, &.{ tag, try callTag(a, .json, tools, all) }) else try list(a, &.{tag});
    const triggers = if (s == .mistral) try list(a, &.{ tag.get("begin").?, .{ .string = "<tool_call>" } }) else try list(a, &.{tag.get("begin").?});
    const format = try node(a, "triggered_tags", &.{ .{ "triggers", triggers }, .{ "tags", tags }, .{ "stop_after_first", .{ .bool = !parallel } } });
    return json.stringify(a, try node(a, "structural_tag", &.{.{ "format", format }}), .{ .ascii = false, .compact = true });
}

const dsml_open = "<｜DSML｜function_calls>";
const dsml_close = "</｜DSML｜function_calls>";

/// One call to any of `tools`; arguments in their schema when `all` or the tool is strict, else any JSON object.
fn anyCall(a: Allocator, s: Style, tools: []const Value, all: bool) Allocator.Error!Value {
    const calls = try a.alloc(Value, tools.len);
    for (tools, calls) |t, *c| {
        const constrained = all or strict(t);
        c.* = try call(a, s, try tool_specs.toolName(a, t), if (constrained) try parameters(a, t) else try anyObject(a), constrained);
    }
    if (calls.len == 1) return calls[0];
    return node(a, "or", &.{.{ "elements", .{ .array = calls } }});
}

/// Zero or more further calls, each after blanks.
fn more(a: Allocator, ws: Value, one: Value) Allocator.Error!Value {
    return node(a, "star", &.{.{ "content", try node(a, "sequence", &.{.{ "elements", try list(a, &.{ ws, one }) }}) }});
}

/// A call tag for the non-DSML styles: the opener all calls share, what follows it in each call, the closer.
fn callTag(a: Allocator, s: Style, tools: []const Value, all: bool) Allocator.Error!Value {
    const open: []const u8 = if (s == .gemma) "<|tool_call>" else if (s == .mistral) "[TOOL_CALLS]" else "<tool_call>";
    const bodies = try a.alloc(Value, tools.len);
    var close: []const u8 = "";
    for (tools, bodies) |t, *b| {
        const parts = (try anyCall(a, s, &.{t}, all)).get("elements").?.array;
        close = if (s == .mistral) "" else parts[parts.len - 1].strField("value").?;
        const body_end = if (s == .mistral) parts.len else parts.len - 1;
        var body: std.ArrayList(Value) = .empty;
        const rest = parts[0].strField("value").?[open.len..];
        if (rest.len > 0) try body.append(a, try constant(a, rest));
        try body.appendSlice(a, parts[1..body_end]);
        b.* = try node(a, "sequence", &.{.{ "elements", .{ .array = body.items } }});
    }
    const content = if (bodies.len == 1) bodies[0] else try node(a, "or", &.{.{ "elements", .{ .array = bodies } }});
    return node(a, "tag", &.{ .{ "begin", .{ .string = open } }, .{ "content", content }, .{ "end", .{ .string = close } } });
}

/// One call to `name`: <tool_call>, the name and its arguments in the template's style, </tool_call>.
fn call(a: Allocator, s: Style, name: []const u8, schema: Value, constrained: bool) Allocator.Error!Value {
    const ws = try node(a, "regex", &.{.{ "pattern", .{ .string = blanks } }});
    const elements = switch (s) {
        .deepseek => try list(a, &.{
            try constant(a, try std.fmt.allocPrint(a, "<｜DSML｜invoke name=\"{s}\">", .{name})),
            ws,
            try arguments(a, schema, "deepseek_v4_1_xml"),
            ws,
            try constant(a, "</｜DSML｜invoke>"),
        }),
        .xml => try list(a, &.{
            try constant(a, "<tool_call>"),                                        ws,
            try constant(a, try std.fmt.allocPrint(a, "<function={s}>", .{name})), try arguments(a, schema, "qwen_xml"),
            try constant(a, "</function>"),                                        ws,
            try constant(a, "</tool_call>"),
        }),
        .gemma => try list(a, &.{ try constant(a, try std.fmt.allocPrint(a, "<|tool_call>call:{s}", .{name})), try arguments(a, schema, "json"), try constant(a, "<tool_call|>") }),
        .json => blk: {
            const props = try json.newObject(a);
            const fixed = try json.newObject(a);
            try fixed.put(a, "const", .{ .string = name });
            try props.put(a, "name", .{ .object = fixed });
            try props.put(a, "arguments", schema);
            const whole = try json.newObject(a);
            try whole.put(a, "type", .{ .string = "object" });
            try whole.put(a, "properties", .{ .object = props });
            try whole.put(a, "required", try list(a, &.{ .{ .string = "name" }, .{ .string = "arguments" } }));
            break :blk try list(a, &.{ try constant(a, "<tool_call>"), ws, try arguments(a, .{ .object = whole }, "json"), ws, try constant(a, "</tool_call>") });
        },
        .minimax => if (constrained) try list(a, &.{
            try constant(a, try std.fmt.allocPrint(a, mm ++ "<invoke name=\"{s}\">", .{name})),
            try arguments(a, schema, "minimax_m3_xml"),
            try constant(a, mm ++ "</invoke>\n"),
        }) else try list(a, &.{try looseInvoke(a, name)}),
        // GLM's template writes NAME<arg_key>K</arg_key><arg_value>V</arg_value>... with no blanks: xgrammar's glm_xml
        .glm => try list(a, &.{
            try constant(a, try std.fmt.allocPrint(a, "<tool_call>{s}", .{name})), try arguments(a, schema, "glm_xml"),
            try constant(a, "</tool_call>"),
        }),
        .mistral => try list(a, &.{
            try constant(a, try std.fmt.allocPrint(a, "[TOOL_CALLS]{s}[ARGS]", .{name})),
            try arguments(a, schema, "json"),
        }),
    };
    return node(a, "sequence", &.{.{ "elements", elements }});
}

/// A loose MiniMax invoke: free text up to its own close, never another invoke or block marker.
fn looseInvoke(a: Allocator, name: []const u8) Allocator.Error!Value {
    const excludes = try list(a, &.{ .{ .string = mm ++ "<invoke" }, .{ .string = mm ++ "<tool_call>" }, .{ .string = mm ++ "</tool_call>" } });
    const begin = try std.fmt.allocPrint(a, mm ++ "<invoke name=\"{s}\">", .{name});
    return node(a, "tag", &.{ .{ "begin", .{ .string = begin } }, .{ "content", try node(a, "any_text", &.{.{ "excludes", excludes }}) }, .{ "end", .{ .string = mm ++ "</invoke>\n" } } });
}

/// The tool's parameter schema (OpenAI's function.parameters, a bare tool's parameters or input_schema).
pub fn parameters(a: Allocator, tool: Value) Allocator.Error!Value {
    const function = if (tool.get("function")) |f| (if (f == .object) f else tool) else tool;
    for ([_][]const u8{ "parameters", "input_schema" }) |k| if (function.get(k)) |p| if (p == .object) return p;
    const empty = try json.newObject(a);
    try empty.put(a, "type", .{ .string = "object" });
    try empty.put(a, "properties", .{ .object = try json.newObject(a) });
    return .{ .object = empty };
}

/// A tool that is not strict takes any JSON object, open explicitly: structural tags compile schemas in strict mode.
pub fn anyObject(a: Allocator) Allocator.Error!Value {
    return node(a, "object", &.{.{ "additionalProperties", .{ .bool = true } }});
}

pub fn arguments(a: Allocator, schema: Value, style_name: []const u8) Allocator.Error!Value {
    const effective = if (xml_schema.isXmlStyle(style_name)) try xml_schema.sanitize(a, schema) else schema;
    return node(a, "json_schema", &.{ .{ "json_schema", effective }, .{ "style", .{ .string = style_name } }, .{ "max_whitespace_cnt", try json.intValue(a, value_blanks) } });
}

pub fn constant(a: Allocator, text: []const u8) Allocator.Error!Value {
    return node(a, "const_string", &.{.{ "value", .{ .string = text } }});
}

pub fn list(a: Allocator, items: []const Value) Allocator.Error!Value {
    return .{ .array = try a.dupe(Value, items) };
}

/// {"type": kind, fields...}.
pub fn node(a: Allocator, kind: []const u8, entries: []const struct { []const u8, Value }) Allocator.Error!Value {
    const o = try json.newObject(a);
    try o.put(a, "type", .{ .string = kind });
    for (entries) |e| try o.put(a, e[0], e[1]);
    return .{ .object = o };
}

test {
    _ = inkling;
    _ = atem;
    _ = hy4;
    _ = xml_schema;
}

test "the probe call's markup picks the style" {
    try std.testing.expectEqual(Style.xml, style("<think></think><tool_call>\n<function=tfprobe_fn>\n<parameter=tfprobe_k>\nv\n</parameter>\n</function>\n</tool_call>\n").?);
    try std.testing.expectEqual(Style.json, style("<tool_call>\n{\"name\": \"tfprobe_fn\", \"arguments\": {\"tfprobe_k\": \"v\"}}\n</tool_call>").?);
    try std.testing.expectEqual(Style.gemma, style("<|tool_call>call:tfprobe_fn{tfprobe_k:<|\"|>v<|\"|>}<tool_call|>").?);
    try std.testing.expectEqual(Style.glm, style("</think><tool_call>tfprobe_fn<arg_key>tfprobe_k</arg_key><arg_value>v</arg_value></tool_call>").?);
    try std.testing.expectEqual(Style.minimax, style("</mm:think>" ++ mm ++ "<tool_call>\n" ++ mm ++ "<invoke name=\"tfprobe_fn\">" ++ mm ++ "<tfprobe_k>v" ++ mm ++ "</tfprobe_k>" ++ mm ++ "</invoke>\n" ++ mm ++ "</tool_call>").?);
    try std.testing.expectEqual(Style.mistral, style("[INST]x[/INST][TOOL_CALLS]tfprobe_fn[ARGS]{\"tfprobe_k\":\"v\"}</s>").?);
}

test "MiniMax-M3's grammar: one call block, invokes in minimax_m3_xml, more of them only with parallel calls" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, "[{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}]")).ok;
    const single = try build(a, .minimax, tools.array, false);
    for ([_][]const u8{ "<tool_call>\\n", "<invoke name=\\\"get_weather\\\">", "minimax_m3_xml", "</invoke>\\n", "</tool_call>" }) |text| try std.testing.expect(std.mem.indexOf(u8, single, text) != null);
    try std.testing.expect(std.mem.indexOf(u8, single, "\"type\":\"star\"") == null);
    try std.testing.expect(std.mem.indexOf(u8, try build(a, .minimax, tools.array, true), "\"type\":\"star\"") != null);
}

test "a required call's grammar names every offered tool and its schema; one call without parallel" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, "[{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}, {\"type\": \"function\", \"function\": {\"name\": \"now\"}}]")).ok;
    const many = try build(a, .xml, tools.array, true);
    try std.testing.expect(std.mem.indexOf(u8, many, "\"value\":\"<function=get_weather>\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, many, "\"value\":\"<function=now>\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, many, "\"style\":\"qwen_xml\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, many, "\"required\":[\"city\"]") != null);
    try std.testing.expect(std.mem.indexOf(u8, many, "\"type\":\"star\"") != null);
    const single = try build(a, .json, tools.array[0..1], false);
    try std.testing.expect(std.mem.indexOf(u8, single, "\"type\":\"star\"") == null and std.mem.indexOf(u8, single, "\"type\":\"or\"") == null);
    try std.testing.expect(std.mem.indexOf(u8, single, "\"const\":\"get_weather\"") != null);
    const glm = try build(a, .glm, tools.array[0..1], false);
    try std.testing.expect(std.mem.indexOf(u8, glm, "\"value\":\"<tool_call>get_weather\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, glm, "\"style\":\"glm_xml\"") != null);
}

test "GLM required tools keep their name, schema and parallel policy" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const picked = style("<tool_call>tfprobe_fn<arg_key>tfprobe_k</arg_key><arg_value>v</arg_value></tool_call>") orelse return error.TestExpectedStyle;
    try std.testing.expectEqualStrings("glm", @tagName(picked));
    const tools = (try json.parse(a, "[{\"name\":\"weather\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}},{\"name\":\"clock\"}]")).ok;
    const single = try build(a, picked, tools.array[0..1], false);
    for ([_][]const u8{ "<tool_call>weather", "glm_xml", "city", "</tool_call>" }) |text| try std.testing.expect(std.mem.indexOf(u8, single, text) != null);
    try std.testing.expect(std.mem.indexOf(u8, single, "clock") == null);
    try std.testing.expect(std.mem.indexOf(u8, single, "\"type\":\"star\"") == null);
    const many = try build(a, picked, tools.array, true);
    try std.testing.expect(std.mem.indexOf(u8, many, "<tool_call>clock") != null);
    try std.testing.expect(std.mem.indexOf(u8, many, "\"type\":\"star\"") != null);
}

test "Mistral v15 required and optional tool grammars emit [TOOL_CALLS]name[ARGS] with JSON schema" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const picked = style("[INST]x[/INST][TOOL_CALLS]tfprobe_fn[ARGS]{\"tfprobe_k\":\"v\"}</s>") orelse return error.TestExpectedStyle;
    try std.testing.expectEqual(Style.mistral, picked);
    const tools = (try json.parse(a, "[{\"name\":\"weather\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}},{\"name\":\"clock\"}]")).ok;
    const single = try build(a, picked, tools.array[0..1], false);
    for ([_][]const u8{ "[TOOL_CALLS]weather[ARGS]", "json_schema", "city" }) |text| try std.testing.expect(std.mem.indexOf(u8, single, text) != null);
    try std.testing.expect(std.mem.indexOf(u8, single, "clock") == null);
    try std.testing.expect(std.mem.indexOf(u8, single, "\"type\":\"star\"") == null);
    const many = try build(a, picked, tools.array, true);
    try std.testing.expect(std.mem.indexOf(u8, many, "[TOOL_CALLS]clock[ARGS]") != null);
    try std.testing.expect(std.mem.indexOf(u8, many, "\"type\":\"star\"") != null);
    const opt = try optional(a, picked, tools.array, true, false);
    for ([_][]const u8{ "\"begin\":\"[TOOL_CALLS]\"", "\"end\":\"\"", "weather[ARGS]", "<tool_call>" }) |text| try std.testing.expect(std.mem.indexOf(u8, opt, text) != null);
}

test {
    _ = @import("tool_grammar_deepseek_test.zig");
    _ = @import("tool_grammar_auto_test.zig");
}
