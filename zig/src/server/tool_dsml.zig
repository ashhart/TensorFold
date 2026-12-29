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

pub const native = spelled(reply_text.calls[5], "");

pub fn alternate(sp: *const Spelling) bool {
    return std.mem.eql(u8, sp.open, native.open) and !std.mem.eql(u8, sp.param_open, native.param_open);
}

/// The first parameter fixes the spelling for this block, even if a value quotes the other spelling.
pub fn choose(text: []const u8, sp: *const Spelling) *const Spelling {
    if (!alternate(sp)) return sp;
    const standard = std.mem.indexOf(u8, text, sp.param_open) orelse text.len;
    if (std.mem.indexOf(u8, text[0..standard], native.param_open) != null) return &native;
    return sp;
}

/// A parameter example can itself contain a parameter. Resume at a partial tag across stream chunks.
pub const ValueScan = struct {
    depth: usize = 0,
    name: bool = false,
    escaped: bool = false,
    at: usize = 0,

    pub fn end(v: *ValueScan, text: []const u8, sp: *const Spelling) ?usize {
        const prefix = sp.param_open[0 .. sp.param_open.len - 1];
        while (v.at < text.len) {
            if (v.name) {
                const ch = text[v.at];
                if (ch == '<' or ch == '>' or ch == '\n' or ch == '\r') {
                    v.name = false;
                    continue;
                }
                if (ch == (if (v.escaped) @as(u8, '\\') else '"')) {
                    const endings = if (v.escaped)
                        [_][]const u8{ "\\\">", "\\\" string=\\\"true\\\">", "\\\" string=\\\"false\\\">" }
                    else
                        [_][]const u8{ "\">", "\" string=\"true\">", "\" string=\"false\">" };
                    for (endings) |suffix| {
                        if (std.mem.startsWith(u8, text[v.at..], suffix)) {
                            v.depth += 1;
                            break;
                        }
                        if (std.mem.startsWith(u8, suffix, text[v.at..])) return null;
                    }
                    v.name = false;
                }
                v.at += 1;
                continue;
            }
            const i = std.mem.indexOfScalarPos(u8, text, v.at, '<') orelse break;
            const rest = text[i..];
            if (std.mem.startsWith(u8, rest, sp.param_close)) {
                if (v.depth == 0) return i;
                v.depth -= 1;
                v.at = i + sp.param_close.len;
                continue;
            }
            v.at = i;
            if (rest.len < prefix.len and std.mem.startsWith(u8, prefix, rest)) return null;
            if (std.mem.startsWith(u8, sp.param_close, rest)) return null;
            if (std.mem.startsWith(u8, rest, prefix)) {
                const flag = rest[prefix.len..];
                if (flag.len == 0 or std.mem.eql(u8, flag, "\\")) return null;
                v.escaped = flag[0] == '\\';
                if (flag[0] == '"' or std.mem.startsWith(u8, flag, "\\\"")) {
                    v.name = true;
                    v.at = i + prefix.len + 1 + @as(usize, @intFromBool(v.escaped));
                    continue;
                }
            }
            v.at = i + 1;
        }
        v.at = text.len;
        return null;
    }
};

pub fn pastValues(text: []const u8, from: usize, closer: []const u8, sp: *const Spelling, final: bool) tool_closers.Past {
    var pos = @min(from, text.len);
    var close = std.mem.indexOfPos(u8, text, pos, closer);
    while (std.mem.indexOfPos(u8, text, pos, sp.param_open)) |o| {
        if (close != null and close.? < o) break;
        var scan: ValueScan = .{ .at = o + sp.param_open.len };
        const e = scan.end(text, sp) orelse return if (!final) .open else if (close) |i| .{ .at = i } else .none;
        pos = e + sp.param_close.len;
        if (close != null and close.? < pos) close = std.mem.indexOfPos(u8, text, pos, closer);
    }
    return if (close) |i| .{ .at = i } else .none;
}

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
    const start = o.at + o.spelling.open.len;
    const sp = choose(text[start..], o.spelling);
    const past = pastValues(text, start, sp.close, sp, true);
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

/// Every invoke of a block's inside in spelling ``sp``, or Invalid when anything in it is not a well-formed invoke.
pub fn calls(a: Allocator, block: []const u8, initial: *const Spelling) Error![]Call {
    const sp = choose(block, initial);
    var out: std.ArrayList(Call) = .empty;
    var at: usize = 0;
    var pos: usize = 0;
    while (find(block, sp.invoke_open, pos)) |s| {
        pos = s + 1;
        const name_start = s + sp.invoke_open.len;
        const q = std.mem.indexOfScalarPos(u8, block, name_start, '"') orelse continue;
        if (!std.mem.startsWith(u8, block[q..], "\">")) continue;
        const past = pastValues(block, q + 2, sp.invoke_close, sp, true);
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
            const flag = body[nq..];
            const is_string = std.mem.startsWith(u8, flag, "\" string=\"true\">");
            const typed = std.mem.startsWith(u8, flag, "\" string=\"false\">");
            const bare = std.mem.startsWith(u8, flag, "\">");
            if (!is_string and !typed and !bare) continue;
            const v_start = nq + (if (is_string) "\" string=\"true\">".len else if (typed) "\" string=\"false\">".len else 2);
            var scan: ValueScan = .{ .at = v_start };
            const pe = scan.end(body, sp) orelse return error.Invalid;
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
