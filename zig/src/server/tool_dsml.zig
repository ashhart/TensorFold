//! DeepSeek's DSML tool-call blocks, ``<｜DSML｜tool_calls>`` and V4.1's spaced ``<｜DSML｜ calls>``, as calls.
const std = @import("std");
const json = @import("json");
const reply_text = @import("reply_text.zig");
const Value = json.Value;
const tool_params = @import("tool_params.zig");
const tool_closers = @import("tool_closers.zig");
const Allocator = std.mem.Allocator;

pub const Error = error{ Invalid, OutOfMemory };
pub const Call = struct { name: []const u8, arguments: Value };

/// One spelling's tags: every one ``<｜DSML｜``, its separator, then its name.
pub const Spelling = struct {
    open: []const u8,
    close: []const u8,
    invoke_open: []const u8,
    invoke_close: []const u8,
    param_open: []const u8,
    param_close: []const u8,
};

fn spelled(comptime block: [2][]const u8, comptime sep: []const u8) Spelling {
    const mark = "\u{ff5c}DSML\u{ff5c}" ++ sep;
    return .{
        .open = block[0],
        .close = block[1],
        .invoke_open = "<" ++ mark ++ "invoke name=\"",
        .invoke_close = "</" ++ mark ++ "invoke>",
        .param_open = "<" ++ mark ++ "parameter name=\"",
        .param_close = "</" ++ mark ++ "parameter>",
    };
}

/// Existing tool_calls and spaced calls, followed by the structural grammar's function_calls envelope.
pub const spellings = [_]Spelling{ spelled(reply_text.calls[2], ""), spelled(reply_text.calls[4], " "), grammarSpelling() };

/// A length stop can end a reply at the block opener, before its first invoke.
pub fn bareOpener(content: []const u8) bool {
    const trimmed = reply_text.pyStrip(content);
    const spelling = openedBy(trimmed) orelse return false;
    return trimmed.len == spelling.open.len;
}

const rewritten_head = spellings[0].open ++ "\n" ++ spellings[0].invoke_open;

/// Whether a block the server rewrote opens `text`: closed, and without the newline DeepSeek writes after a name.
pub fn rewritten(text: []const u8) bool {
    if (!std.mem.startsWith(u8, text, rewritten_head)) return false;
    const q = std.mem.indexOfScalarPos(u8, text, rewritten_head.len, '"') orelse return false;
    return std.mem.startsWith(u8, text[q..], "\"><") and std.mem.indexOfPos(u8, text, q, spellings[0].close) != null;
}

/// xgrammar deepseek_v4_1_xml writes spaced parameter tags inside the canonical unspaced invokes.
fn grammarSpelling() Spelling {
    var sp = spelled(reply_text.calls[5], "");
    const parameters = spelled(reply_text.calls[5], " ");
    sp.param_open = parameters.param_open;
    sp.param_close = parameters.param_close;
    return sp;
}

/// The longest opener: a search resumed this far back finds one the last search saw only part of.
pub const open_max = @max(@max(spellings[0].open.len, spellings[1].open.len), spellings[2].open.len);

pub const Opener = struct { at: usize, spelling: *const Spelling };

/// The first block opener of either spelling at or after ``from``.
pub fn findOpen(text: []const u8, from: usize) ?Opener {
    var first: ?Opener = null;
    for (&spellings) |*sp| if (@import("tool_scan_work.zig").find(text, from, sp.open, false)) |at| {
        if (first == null or at < first.?.at) first = .{ .at = at, .spelling = sp };
    };
    return first;
}

/// Where the block ``o`` opens ends, past its spelling's closer outside its values; null while it is not closed.
pub fn blockEnd(text: []const u8, o: Opener) ?usize {
    const sp = o.spelling;
    const past = tool_closers.pastValues(text, o.at + sp.open.len, sp.close, sp.param_open, sp.param_close, true);
    return if (past == .at) past.at + sp.close.len else null;
}

/// Prose naming a block: no invoke after ``o``, an opener before its closer (or none once ``final``); null: wait.
pub fn named(text: []const u8, o: Opener, from: usize, final: bool) ?bool {
    var i = o.at + o.spelling.open.len;
    while (i < text.len and reply_text.spaceAt(text, i) > 0) i += reply_text.spaceAt(text, i);
    const lead = text[i..];
    if (std.mem.startsWith(u8, lead, o.spelling.invoke_open)) return false;
    if (!final and std.mem.startsWith(u8, o.spelling.invoke_open, lead)) return null; // it may still become one
    const at = @max(from, o.at + o.spelling.open.len);
    const next = findOpen(text, at);
    const close = find(text, o.spelling.close, at);
    if (next) |n| return close == null or n.at < close.?;
    return if (close != null) false else if (final) true else null;
}

/// The spelling whose block opener ``text`` starts with.
pub fn openedBy(text: []const u8) ?*const Spelling {
    for (&spellings) |*sp| if (std.mem.startsWith(u8, text, sp.open)) return sp;
    return null;
}

pub const Block = struct { inner: []const u8, spelling: *const Spelling };

/// ``payload`` as one whole block, its spelling's opener and closer around it; null for any other payload.
pub fn whole(payload: []const u8) ?Block {
    const sp = openedBy(payload) orelse return null;
    if (payload.len < sp.open.len + sp.close.len or !std.mem.endsWith(u8, payload, sp.close)) return null;
    return .{ .inner = payload[sp.open.len .. payload.len - sp.close.len], .spelling = sp };
}

fn find(hay: []const u8, needle: []const u8, from: usize) ?usize {
    if (from > hay.len) return null;
    return std.mem.indexOfPos(u8, hay, from, needle);
}

/// Reject nonfinite values at every nesting level, including overflow in inferred JSON.
pub fn allFiniteFloats(v: Value) bool {
    return switch (v) {
        .float => |f| std.math.isFinite(f),
        .array => |items| for (items) |item| {
            if (!allFiniteFloats(item)) break false;
        } else true,
        .object => |obj| for (obj.values()) |item| {
            if (!allFiniteFloats(item)) break false;
        } else true,
        else => true,
    };
}

fn allSpace(s: []const u8) bool {
    return reply_text.pyStrip(s).len == 0;
}

pub const Aborted = union(enum) { no, wait, skip: usize };

/// Returns the byte after an aborted orphan parameter opener (no ``="``), ``.wait`` if incomplete, or ``.no``.
pub fn abortedParamEnd(text: []const u8, i: usize, sp: *const Spelling) Aborted {
    if (sp.param_open.len < 3) return .no;
    const prefix = sp.param_open[0 .. sp.param_open.len - 2]; // strips trailing ``="``
    const rest = text[i..];
    if (!std.mem.startsWith(u8, rest, prefix)) return .no;
    if (std.mem.startsWith(u8, rest, sp.param_open)) return .no; // valid opener handled normally
    const after = prefix.len;
    if (after >= rest.len) return .wait;
    if (rest[after] == '=' or rest[after] == '"') return .no; // malformed key/flag stays rejected
    const lim = @min(rest.len, after + 64);
    for (rest[after..lim], after..) |c, off| {
        if (c == '>') return .{ .skip = i + off + 1 };
        if (c == '=' or c == '"' or c == '\n' or c == '\r') return .no;
    }
    return if (rest.len < after + 64) .wait else .no;
}

fn onlySpaceOrAbortedParams(s: []const u8, sp: *const Spelling) bool {
    var i: usize = 0;
    while (i < s.len) {
        const sp_n = reply_text.spaceAt(s, i);
        if (sp_n > 0) {
            i += sp_n;
            continue;
        }
        switch (abortedParamEnd(s, i, sp)) {
            .skip => |next| i = next,
            else => return false,
        }
    }
    return true;
}

const string_flag = "\" string=\"true\">";
const json_flag = "\" string=\"false\">";
const bare_flag = "\">";

fn isPrefix(text: []const u8, tag: []const u8) bool {
    return text.len < tag.len and std.mem.startsWith(u8, tag, text);
}

pub const ParamKind = enum { string, typed, inferred };

pub const ParamFlag = union(enum) {
    ok: struct { kind: ParamKind, len: usize },
    wait,
    invalid,
};

/// Parse a DSML parameter flag after its closing name quote; recover duplicate or name-echoed ``string="..."`` drift.
pub fn parseParamFlag(flag: []const u8, param_name: []const u8) ParamFlag {
    if (std.mem.startsWith(u8, flag, string_flag)) return .{ .ok = .{ .kind = .string, .len = string_flag.len } };
    if (std.mem.startsWith(u8, flag, json_flag)) return .{ .ok = .{ .kind = .typed, .len = json_flag.len } };
    if (std.mem.startsWith(u8, flag, bare_flag)) return .{ .ok = .{ .kind = .inferred, .len = bare_flag.len } };
    if (flag.len == 0 or flag[0] != '"') return .invalid;
    if (flag.len == 1) return .wait;

    const attr_prefix = " string=\"";
    const max_flag: usize = 128;
    const max_attrs: usize = 4;
    var at: usize = 1;
    var count: usize = 0;
    var all_true = true;
    var all_false = true;
    var first_val: []const u8 = "";

    while (count < max_attrs) {
        if (at >= flag.len) return .wait;
        const rest = flag[at..];
        if (!std.mem.startsWith(u8, rest, attr_prefix)) {
            if (isPrefix(rest, attr_prefix)) return .wait;
            return .invalid;
        }
        at += attr_prefix.len;
        const val_start = at;
        while (at < flag.len and flag[at] != '"') : (at += 1) {
            const c = flag[at];
            if (c == '<' or c == '>' or c == '\r' or c == '\n' or at >= max_flag) return .invalid;
        }
        if (at >= flag.len) return .wait;
        const val = flag[val_start..at];
        if (val.len == 0) return .invalid;
        if (count == 0) first_val = val;
        if (!std.mem.eql(u8, val, "true")) all_true = false;
        if (!std.mem.eql(u8, val, "false")) all_false = false;
        count += 1;
        at += 1;
        if (at >= flag.len) return .wait;
        if (flag[at] == '>') {
            if (count >= 2 or (count == 1 and std.mem.eql(u8, first_val, param_name))) {
                const kind: ParamKind = if (all_true) .string else if (all_false) .typed else .inferred;
                return .{ .ok = .{ .kind = kind, .len = at + 1 } };
            }
            return .invalid;
        }
        if (flag[at] == ' ' and count < max_attrs) continue;
        return .invalid;
    }
    return .invalid;
}

/// Every invoke of a block's inside in spelling ``sp``, or Invalid when anything in it is not a well-formed invoke.
pub fn calls(a: Allocator, block: []const u8, sp: *const Spelling) Error![]Call {
    var out: std.ArrayList(Call) = .empty;
    var at: usize = 0;
    var pos: usize = 0;
    while (find(block, sp.invoke_open, pos)) |s| {
        pos = s + 1;
        const name_start = s + sp.invoke_open.len;
        const q = std.mem.indexOfScalarPos(u8, block, name_start, '"') orelse continue;
        if (!std.mem.startsWith(u8, block[q..], "\">")) continue;
        const past = tool_closers.pastValues(block, q + 2, sp.invoke_close, sp.param_open, sp.param_close, true);
        const e = if (past == .at) past.at else continue;
        if (!allSpace(block[at..s])) return error.Invalid;
        at = e + sp.invoke_close.len;
        pos = at;
        const body = block[q + 2 .. e];
        const arguments = try json.newObject(a);
        var p: usize = 0;
        var kept: usize = 0;
        var residue: std.ArrayList(u8) = .empty;
        while (find(body, sp.param_open, p)) |ps| {
            p = ps + 1;
            const ns = ps + sp.param_open.len;
            const nq = std.mem.indexOfScalarPos(u8, body, ns, '"') orelse continue;
            const parsed_flag = switch (parseParamFlag(body[nq..], body[ns..nq])) {
                .ok => |f| f,
                else => continue,
            };
            const is_string = parsed_flag.kind == .string;
            const bare = parsed_flag.kind == .inferred;
            const v_start = nq + parsed_flag.len;
            const pe = find(body, sp.param_close, v_start) orelse continue;
            const value = body[v_start..pe];
            try residue.appendSlice(a, body[kept..ps]);
            kept = pe + sp.param_close.len;
            p = kept;
            if (is_string) {
                try arguments.put(a, body[ns..nq], .{ .string = value });
            } else switch (try json.parseText(a, value)) {
                .ok => |v| {
                    if (!tool_params.finiteJson(value) or !tool_params.finiteDecoded(v)) return error.Invalid;
                    if (bare and !allFiniteFloats(v)) return error.Invalid;
                    try arguments.put(a, body[ns..nq], v);
                },
                .err => {
                    if (!bare) return error.Invalid;
                    try arguments.put(a, body[ns..nq], .{ .string = value });
                },
            }
        }
        try residue.appendSlice(a, body[kept..]);
        if (!allSpace(residue.items)) {
            if (arguments.count() == 0 or !onlySpaceOrAbortedParams(residue.items, sp)) return error.Invalid;
        }
        try out.append(a, .{ .name = reply_text.pyStrip(block[name_start..q]), .arguments = .{ .object = arguments } });
    }
    if (out.items.len == 0 or !allSpace(block[at..])) return error.Invalid;
    return out.items;
}
