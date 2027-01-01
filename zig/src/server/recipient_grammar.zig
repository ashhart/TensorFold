//! Structured output from a model that writes messages to recipients (Muse): the grammar holds its answer's text.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const errors = @import("errors.zig");
const grammar = @import("grammar.zig");
const recipient_reply = @import("recipient_reply.zig");
const tool_grammar = @import("tool_grammar.zig");
const Server = @import("server.zig").Server;
const Allocator = std.mem.Allocator;
const Value = json.Value;
const Cx = errors.Cx;

const tag_open = "{\"type\":\"structural_tag\",\"format\":";
const sequence = "{\"type\":\"sequence\",\"elements\":[";
const schema_open = "{\"type\":\"json_schema\",\"json_schema\":";
/// The blanks a bare JSON grammar takes between two tokens (tf_grammar.cc BLANKS).
const schema_close = ",\"max_whitespace_cnt\":32}";

fn constant(comptime text: []const u8) []const u8 {
    return "{\"type\":\"const_string\",\"value\":\"" ++ text ++ "\"}";
}

const next_header = constant("<|start|>assistant");

/// A thought from `begin` to its end, then the next header's start. The reader ends a thought at any marker.
fn thought(comptime begin: []const u8) []const u8 {
    return "{\"type\":\"tag\",\"begin\":\"" ++ begin ++ "\",\"content\":{\"type\":\"any_text\"," ++
        "\"excludes\":[\"<|start|>\",\"<|eot|>\"]},\"end\":\"<|eom|>\"}," ++ next_header;
}

const may_think = "{\"type\":\"optional\",\"content\":" ++ sequence ++ thought(" to=self<|message|>") ++ "]}},";
const rest_of_thought = thought("") ++ ",";
/// The headers the reader takes as an answer's: to the user, or to no one named.
const header = "{\"type\":\"or\",\"elements\":[" ++ constant(" to=user<|message|>") ++ "," ++ constant("<|message|>") ++ "]},";

/// Whether `<|eom|>` ends the model's replies: no grammar takes an end token as text, so no thought can close.
pub fn thoughtIsLast(srv: *const Server) bool {
    const id = srv.text.tokenId("<|eom|>") orelse return false;
    return std.mem.indexOfScalar(u32, srv.eos, id) != null;
}

/// `s` compiled for a chat's `prompt` (empty: a raw prompt), inside the messages its reply still has to write.
pub fn structure(srv: *Server, cx: *Cx, f: Value, s: grammar.Spec, prompt: []const u32, thinking: bool) errors.Refused!api.Structure {
    if (!srv.recipients or prompt.len == 0) return srv.compiledStructure(cx, s.kind, s.text, s.field, thinking);
    // its text is free, so the model writes its messages, calls included, as it would with no format
    if (s.kind == .structural_tag) return srv.compiledStructure(cx, s.kind, s.text, s.field, false);
    const place = recipient_reply.placeAfter((try recipient_reply.Reading.of(cx.a, srv.text, prompt, &.{}, thinking)).lead);
    const last = thoughtIsLast(srv);
    // grammar_budget's limits were set on bare grammars, never on a thought's free text: it keeps `s` alone
    const budget = if (f.get("grammar_budget")) |b| b.truthy() else false;
    const bare = budget or (last and place == .thought);
    const text = if (bare) null else try wrapped(cx.a, s, place, thinking and !last);
    var st = try srv.compiledStructure(cx, if (text == null) s.kind else .structural_tag, text orelse s.text, s.field, false);
    st.holds = if (text == null) .answer else .messages;
    return st;
}

/// The structural tag for a reply that goes on from `place`: a thought, the answer's header, then `s`.
pub fn wrapped(a: Allocator, s: grammar.Spec, place: recipient_reply.Place, thinking: bool) Allocator.Error!?[]const u8 {
    const before: []const u8 = switch (place) {
        .header => if (thinking) may_think else "",
        .thought => rest_of_thought,
        .text => return null, // the answer's header is written: `s` alone
    };
    return try std.mem.concat(a, u8, &.{ tag_open, sequence, before, header, try body(a, s), "]}}" });
}

/// The structural tag for a recipient reply from `place`: a thought, then either `calls_json` or header + `s`.
pub fn wrappedWithCalls(a: Allocator, s: grammar.Spec, calls_json: []const u8, place: recipient_reply.Place, thinking: bool) Allocator.Error!?[]const u8 {
    const before: []const u8 = switch (place) {
        .header => if (thinking) may_think else "",
        .thought => rest_of_thought,
        .text => return null,
    };
    const answer = try std.mem.concat(a, u8, &.{ sequence, header, try body(a, s), "]}" });
    const branch = try std.mem.concat(a, u8, &.{ "{\"type\":\"or\",\"elements\":[", calls_json, ",", answer, "]}" });
    return try std.mem.concat(a, u8, &.{ tag_open, sequence, before, branch, "]}}" });
}

/// `s` as a structural tag's format. A schema's bytes go in as they are, so it admits what it admits alone.
pub fn body(a: Allocator, s: grammar.Spec) Allocator.Error![]const u8 {
    return switch (s.kind) {
        .json => schema_open ++ "{\"type\":\"object\"}" ++ schema_close,
        .json_schema => try std.mem.concat(a, u8, &.{ schema_open, s.text, schema_close }),
        .regex => try format(a, try tool_grammar.node(a, "regex", &.{.{ "pattern", .{ .string = s.text } }})),
        .grammar => try format(a, try tool_grammar.node(a, "grammar", &.{.{ "grammar", .{ .string = s.text } }})),
        .choice => try choice(a, s.text),
        .structural_tag => switch (try json.parse(a, s.text)) {
            .ok => |v| if (v.get("format")) |inner| try format(a, inner) else s.text,
            .err => s.text,
        },
    };
}

/// grammar.spec's list of strings, each a constant.
fn choice(a: Allocator, text: []const u8) Allocator.Error![]const u8 {
    const options = (try json.parse(a, text)).ok.array;
    const constants = try a.alloc(Value, options.len);
    for (options, constants) |o, *c| c.* = try tool_grammar.constant(a, o.string);
    return format(a, try tool_grammar.node(a, "or", &.{.{ "elements", .{ .array = constants } }}));
}

fn format(a: Allocator, v: Value) Allocator.Error![]const u8 {
    return json.stringify(a, v, .{ .ascii = false, .compact = true });
}
