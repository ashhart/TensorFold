//! MiniMax-M3's tool calls (`]<]minimax[>[`-prefixed XML) rewritten as DeepSeek-V4's DSML, which the parser reads.
const std = @import("std");
const json = @import("json");
const tool_params = @import("tool_params.zig");
const reply_text = @import("reply_text.zig");
const work = @import("tool_scan_work.zig");
const Value = json.Value;
const Allocator = std.mem.Allocator;
const tool_kinds = @import("tool_kinds.zig");

pub const ns = "]<]minimax[>[";
pub const open = ns ++ "<tool_call>";
pub const close = ns ++ "</tool_call>";
const dsml_open = reply_text.calls[2][0];
const dsml_close = reply_text.calls[2][1];
const invoke = ns ++ "<invoke name=\"";
const invoke_end = ns ++ "</invoke>";
/// The longest element or invoke name read: an element's closer still fits its 256-byte buffer.
const max_name = 256 - ns.len - 3;
const max_depth = 64;

/// `text` with each complete, well-formed MiniMax call block as a DSML block typed by the tools' schemas.
pub fn dsml(a: Allocator, text: []const u8, tools: []const Value) Allocator.Error![]const u8 {
    var r: Rewriter = .{};
    return r.dsml(a, text, tools);
}

/// `dsml` over a text that only grows: each call reads on from the last, and may rewrite the text it returned.
pub const Rewriter = struct {
    out: std.ArrayList(u8) = .empty, // the text to `pos` with its blocks as DSML, then raw text to `copied`
    pos: usize = 0,
    copied: usize = 0,
    from: usize = 0, // where the next opener search starts
    memo: Memo = .{},
    schemas: ?tool_params.Schemas = null,

    pub fn dsml(r: *Rewriter, a: Allocator, text: []const u8, tools: []const Value) Allocator.Error![]const u8 {
        if (tools.len == 0) return text;
        if (text.len < r.copied) r.* = .{}; // not the text read before: read it afresh
        while (work.find(text, r.from, open, false)) |s| {
            if (r.schemas == null) r.schemas = try tool_params.schemas(a, tools);
            switch (try r.memo.read(a, text, s, &r.schemas.?)) {
                .more => { // a block still being written stays as written, and so does all after it
                    r.from = s;
                    break;
                },
                .refused => |past| r.from = past, // the block's own text; a later opener may still start one
                .done => |b| {
                    r.out.shrinkRetainingCapacity(r.out.items.len - (r.copied -| s)); // its raw text: rewritten
                    try r.out.appendSlice(a, text[@min(r.copied, s)..s]);
                    try r.out.appendSlice(a, b.dsml);
                    r.pos = b.end;
                    r.copied = b.end;
                    r.from = b.end;
                },
            }
        } else r.from = @max(r.from, text.len -| (open.len - 1));
        if (r.pos == 0) return text; // nothing rewritten: the text as written, not a copy
        try r.out.appendSlice(a, text[r.copied..]);
        r.copied = text.len;
        return r.out.items;
    }
};

/// A block read from its opener: its end and DSML, more text needed, or not a block and where its text ends.
pub const Read = union(enum) { done: struct { end: usize, dsml: []const u8 }, more, refused: usize };

/// A closer search: where it resumes, the same-name elements it is inside, and the name's offsets in the text.
const Scan = struct { from: usize, at: usize, depth: usize = 0, tag: [2]usize };

/// A structured value's opener, where its scan resumes, and whether that is still in the space before them.
const Frame = struct { at: usize, p: usize, lead: bool = false };

/// A block read over a text that only grows: scanned on from the last call, its DSML built once it has closed.
pub const Memo = struct {
    at: ?usize = null, // the block's opener
    p: usize = 0, // where the scan resumes: the next invoke, or the open invoke's next argument
    invoke: ?[2]usize = null, // the open invoke's name, as offsets
    calls: usize = 0,
    owns: bool = false, // an invoke opened: a refusal makes all through the block's closer its text
    owned: bool = false, // refused after an invoke opened: only the block's closer is still sought
    scan: ?Scan = null, // the closer search the text ran out in
    frames: [max_depth]Frame = @splat(.{ .at = std.math.maxInt(usize), .p = 0 }),

    /// The block opened at `at`, ended by its structure: a closer inside an argument's value does not end it.
    pub fn read(m: *Memo, a: Allocator, text: []const u8, at: usize, schemas: *const tool_params.Schemas) Allocator.Error!Read {
        if (m.at != at) m.* = .{ .at = at, .p = at + open.len };
        if (m.owned) return m.region(text);
        if (m.scan) |*sc| if (closerFrom(text, text[sc.tag[0]..sc.tag[1]], sc) == null) return .more;
        const end = switch (try m.walk(a, text, schemas, null)) {
            .more => return .more,
            .refused => |p| return m.refuse(text, p),
            .closed => |end| end,
        };
        var whole: Memo = .{ .at = at, .p = at + open.len };
        var out: std.ArrayList(u8) = .empty;
        try out.appendSlice(a, dsml_open);
        return switch (try whole.walk(a, text, schemas, &out)) {
            .closed => |e| .{ .done = .{ .end = e, .dsml = out.items } },
            .refused, .more => .{ .refused = end }, // a value its schema refuses or DSML cannot hold
        };
    }

    /// Not a block: before an invoke opens only its opener is text; after one, all through the block's closer is.
    fn refuse(m: *Memo, text: []const u8, p: usize) Read {
        if (!m.owns) return .{ .refused = m.at.? + open.len };
        m.owned = true;
        m.scan = .{ .from = p, .at = p, .tag = .{ 0, 0 } };
        return m.region(text);
    }

    /// The refused block's closer, past the call blocks inside it, so none of them is read as a call.
    fn region(m: *Memo, text: []const u8) Read {
        const end = closerFrom(text, "tool_call", &m.scan.?) orelse return .more;
        return .{ .refused = end + close.len };
    }

    const Step = union(enum) { more, refused: usize, closed: usize };

    /// The block's invokes and elements from `m.p`; with `out`, each also as DSML (the closed block's one pass).
    fn walk(m: *Memo, a: Allocator, text: []const u8, schemas: *const tool_params.Schemas, out: ?*std.ArrayList(u8)) Allocator.Error!Step {
        var p = m.p;
        var params: ?*json.Object = null;
        while (true) {
            p = skipSpace(text, p);
            m.p = p;
            if (m.invoke == null) {
                if (std.mem.startsWith(u8, text[p..], close)) {
                    if (m.calls == 0) return .{ .refused = p };
                    if (out) |o| try o.appendSlice(a, "\n" ++ dsml_close);
                    return .{ .closed = p + close.len };
                }
                if (short(text[p..], close) or short(text[p..], invoke)) return .more;
                if (!std.mem.startsWith(u8, text[p..], invoke)) return .{ .refused = p };
                const n0 = p + invoke.len;
                const window = text[n0..@min(text.len, n0 + max_name + 1)];
                const q = n0 + (std.mem.indexOfScalar(u8, window, '"') orelse
                    return if (window.len <= max_name) .more else .{ .refused = p });
                if (q + 1 == text.len) return .more;
                if (text[q + 1] != '>' or !safeName(text[n0..q])) return .{ .refused = p };
                if (out) |o| {
                    try o.print(a, "\n<\u{ff5c}DSML\u{ff5c}invoke name=\"{s}\">", .{text[n0..q]});
                    params = try json.newObject(a);
                }
                m.invoke = .{ n0, q };
                m.owns = true;
                p = q + 2;
                continue;
            }
            if (std.mem.startsWith(u8, text[p..], invoke_end)) {
                if (out) |o| {
                    if (params) |args| {
                        for (args.keys(), args.values()) |k, v| {
                            const spelled = json.stringify(a, v, .{ .ascii = true }) catch return error.OutOfMemory;
                            try o.print(a, "<\u{ff5c}DSML\u{ff5c}parameter name=\"{s}\" string=\"false\">{s}</\u{ff5c}DSML\u{ff5c}parameter>", .{ k, spelled });
                        }
                        params = null;
                    }
                    try o.appendSlice(a, "</\u{ff5c}DSML\u{ff5c}invoke>");
                }
                m.invoke = null;
                m.calls += 1;
                p += invoke_end.len;
                continue;
            }
            if (short(text[p..], invoke_end) or openerShort(text, p)) return .more;
            const child_open = opener(text, p) orelse return .{ .refused = p };
            const name = text[m.invoke.?[0]..m.invoke.?[1]];
            var cut = p;
            const el = switch (try element(a, text, &cut, try tool_params.schemaOf(schemas, name, child_open.tag, a), 0, if (out == null) m else null)) {
                .done => |el| el,
                .more => return .more,
                .refused => |at| return .{ .refused = at },
            };
            if (out != null) {
                if (!safeName(el.tag) or !safeValue(el.value)) return .{ .refused = p };
                try params.?.put(a, el.tag, el.value);
            }
            p = el.end;
        }
    }
};

/// Whether `rest` could still grow into `token` (the text ran out inside it).
fn short(rest: []const u8, token: []const u8) bool {
    return rest.len < token.len and std.mem.startsWith(u8, token, rest);
}

fn skipSpace(text: []const u8, at: usize) usize {
    const past = at + (text[at..].len - std.mem.trimStart(u8, text[at..], " \t\r\n").len);
    work.add(past - at + @intFromBool(past < text.len)); // the bytes examined, which tests count
    return past;
}

/// Whether the text at `at` could still grow into an element's opener.
fn openerShort(text: []const u8, at: usize) bool {
    const rest = text[at..];
    if (short(rest, ns ++ "<")) return true;
    if (!std.mem.startsWith(u8, rest, ns ++ "<") or (rest.len > ns.len + 1 and rest[ns.len + 1] == '/')) return false;
    const name = rest[ns.len + 1 ..];
    return name.len <= max_name and std.mem.indexOfScalar(u8, name, '>') == null;
}

/// The closer of `tag` from `sc`, counting same-name openers as nesting; null leaves `sc` where the text ran out.
fn closerFrom(text: []const u8, tag: []const u8, sc: *Scan) ?usize {
    while (work.find(text, sc.at, ns ++ "<", false)) |i| {
        const rest = text[i + ns.len + 1 ..];
        const closing = rest.len > 0 and rest[0] == '/';
        const name = if (closing) rest[1..] else rest;
        if (rest.len == 0 or (name.len <= tag.len and std.mem.startsWith(u8, tag, name))) {
            sc.at = i; // the name is still arriving: read it again next time
            return null;
        }
        if (std.mem.startsWith(u8, name, tag) and name[tag.len] == '>') {
            if (closing and sc.depth == 0) {
                sc.at = i;
                return i;
            }
            if (closing) sc.depth -= 1 else sc.depth += 1;
        }
        sc.at = i + ns.len + 1;
    }
    var tail = @max(sc.at, text.len -| ns.len); // a namespace the text ends inside may still open a name
    while (tail < text.len and !short(text[tail..], ns ++ "<")) tail += 1;
    sc.at = tail;
    return null;
}

/// The close token's byte offset after complete MiniMax call blocks before it have been rewritten.
pub fn closeAfterRewrite(a: Allocator, raw: []const u8, tools: []const Value, where: reply_text.Close) Allocator.Error!reply_text.Close {
    return switch (where) {
        .token => |at| if (at <= raw.len and std.mem.indexOf(u8, raw[0..at], open) != null)
            .{ .token = (try dsml(a, raw[0..at], tools)).len }
        else
            where,
        else => where,
    };
}

/// An element's opener: its name and the first byte of its contents.
const Opener = struct { tag: []const u8, content: usize };

fn opener(text: []const u8, at: usize) ?Opener {
    if (at > text.len or !std.mem.startsWith(u8, text[at..], ns ++ "<")) return null;
    const start = at + ns.len + 1;
    const gt = start + (std.mem.indexOfScalar(u8, text[start..@min(text.len, start + max_name + 1)], '>') orelse return null);
    const tag = text[start..gt];
    if (tag.len == 0 or tag[0] == '/') return null;
    return .{ .tag = tag, .content = gt + 1 };
}

const Parsed = struct { tag: []const u8, value: Value, end: usize };
const Element = union(enum) { done: Parsed, more, refused: usize };

/// One element and its matching closer; with `memo`, only its extent, resumed where the last scan stopped.
fn element(a: Allocator, text: []const u8, at: *usize, schema: tool_params.Schema, depth: usize, memo: ?*Memo) Allocator.Error!Element {
    const start = at.*;
    const deep = depth >= max_depth;
    if (deep and memo == null) return .{ .refused = start };
    const opened = opener(text, start) orelse return .{ .refused = start };
    // a scan leaves what the schema refuses to the build, which refuses the whole block it has found the end of
    const current = (try tool_kinds.resolved(a, schema.value, schema.root)) orelse if (memo == null) return .{ .refused = start } else @as(Value, .null);
    const kind = if (current == .object) current.get("type") else null;
    const structured = !deep and current == .object and (current.get("properties") != null or current.get("items") != null or
        (kind != null and kind.? == .string and (std.mem.eql(u8, kind.?.string, "object") or std.mem.eql(u8, kind.?.string, "array"))));
    var closer_buf: [256]u8 = undefined;
    const closer = std.fmt.bufPrint(&closer_buf, ns ++ "</{s}>", .{opened.tag}) catch return .{ .refused = start };
    var p = opened.content;
    const frame: ?*Frame = if (structured) if (memo) |m| &m.frames[depth] else null else null;
    const resumed = frame != null and frame.?.at == start;
    if (resumed and !frame.?.lead) {
        p = frame.?.p; // its elements before this were read in an earlier call
    } else {
        const lead = if (structured) skipSpace(text, if (resumed) frame.?.p else p) else p;
        // a structured value is elements or text: undecided until its first byte past the space, kept as read
        if (structured and (lead == text.len or short(text[lead..], ns ++ "<"))) {
            if (frame) |f| f.* = .{ .at = start, .p = lead, .lead = true };
            return .more;
        }
        if (!structured or !std.mem.startsWith(u8, text[lead..], ns ++ "<")) {
            const t0 = @intFromPtr(opened.tag.ptr) - @intFromPtr(text.ptr);
            const fresh: Scan = .{ .from = p, .at = p, .tag = .{ t0, t0 + opened.tag.len } };
            var sc = if (memo) |m| (if (m.scan != null and m.scan.?.from == p) m.scan.? else fresh) else fresh;
            const end = closerFrom(text, opened.tag, &sc) orelse {
                if (memo) |m| m.scan = sc; // the next call's search resumes here
                return .more;
            };
            if (memo) |m| m.scan = null;
            at.* = end + closer.len;
            if (memo != null) return .{ .done = .{ .tag = opened.tag, .value = .null, .end = at.* } };
            // a literal NaN or Infinity refuses a value its schema reads only as JSON; a string keeps its text
            if (!tool_params.finiteJson(text[p..end]) and try tool_params.jsonOnly(a, .{ .value = current, .root = schema.root })) return .{ .refused = start };
            const decoded = try tool_params.decode(a, text[p..end], .{ .value = current, .root = schema.root }, false);
            return .{ .done = .{ .tag = opened.tag, .value = decoded, .end = at.* } };
        }
        p = lead;
        if (frame) |f| f.* = .{ .at = start, .p = p };
    }
    var items: std.ArrayList(Value) = .empty;
    const obj: ?*json.Object = if (memo == null) try json.newObject(a) else null;
    var all_items = true;
    while (true) {
        p = skipSpace(text, p);
        if (frame) |f| f.p = p; // the space before the next element is read once
        if (std.mem.startsWith(u8, text[p..], closer)) {
            at.* = p + closer.len;
            const value: Value = if (obj == null) .null else if (all_items and items.items.len > 0) .{ .array = items.items } else .{ .object = obj.? };
            return .{ .done = .{ .tag = opened.tag, .value = value, .end = at.* } };
        }
        if (short(text[p..], closer) or openerShort(text, p)) return .more;
        const child_open = opener(text, p) orelse return .{ .refused = p };
        const is_item = std.mem.eql(u8, child_open.tag, "item");
        const sub = try childSchema(a, current, schema.root, child_open.tag, is_item);
        const child = switch (try element(a, text, &p, .{ .value = sub, .root = schema.root }, depth + 1, memo)) {
            .done => |c| c,
            .more => return .more,
            .refused => |r| return .{ .refused = r },
        };
        if (frame) |f| f.p = p;
        all_items = all_items and is_item;
        if (obj) |o| {
            if (is_item) try items.append(a, child.value);
            try o.put(a, child.tag, child.value);
        }
    }
}

/// The schema for one nested name, resolving references and selecting a supported combiner branch.
fn childSchema(a: Allocator, schema: Value, root: Value, tag: []const u8, is_item: bool) Allocator.Error!Value {
    if (schema == .object) {
        if (is_item) if (schema.get("items")) |items| return items;
        if (schema.get("properties")) |properties| if (properties == .object) if (properties.get(tag)) |child| return child;
        for ([_][]const u8{ "anyOf", "oneOf", "allOf" }) |key| if (schema.get(key)) |branches| if (branches == .array) {
            for (branches.array) |branch| {
                const current = (try tool_kinds.resolved(a, branch, root)) orelse continue;
                if (current != .object) continue;
                if (is_item and current.get("items") != null) return childSchema(a, current, root, tag, is_item);
                if (current.get("properties")) |properties| if (properties == .object and properties.get(tag) != null)
                    return childSchema(a, current, root, tag, is_item);
            }
        };
    }
    return .{ .object = try json.newObject(a) };
}

/// Text safe to interpolate in a DSML tag or attribute.
fn safeName(text: []const u8) bool {
    return std.mem.indexOfScalar(u8, text, '"') == null and std.mem.indexOf(u8, text, "\u{ff5c}DSML\u{ff5c}") == null;
}

fn safeValue(v: Value) bool {
    return switch (v) {
        .float => |f| !std.math.isNan(f),
        .string => true,
        .array => |items| for (items) |item| {
            if (!safeValue(item)) break false;
        } else true,
        .object => |obj| for (obj.keys(), obj.values()) |key, item| {
            if (!safeName(key) or !safeValue(item)) break false;
        } else true,
        else => true,
    };
}

test "tool_minimax: the template's calls as DSML, typed by the schema, nested items as arrays" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a,
        \\[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"tags":{"type":"array","items":{"type":"string"}}}}}}]
    )).ok;
    const text = "Checking." ++ open ++ "\n" ++ ns ++ "<invoke name=\"get_weather\">" ++ ns ++ "<city>Paris" ++ ns ++ "</city>" ++ ns ++ "<days>3" ++ ns ++ "</days>" ++ ns ++ "<tags>" ++ ns ++ "<item>a" ++ ns ++ "</item>" ++ ns ++ "<item>b" ++ ns ++ "</item>" ++ ns ++ "</tags>" ++ ns ++ "</invoke>\n" ++ close;
    const got = try dsml(a, text, tools.array);
    const parsed = try @import("tool_parse.zig").parse(a, got, tools.array, null);
    try std.testing.expectEqualStrings("Checking.", parsed.content);
    const call = parsed.calls.?[0];
    const args = (try json.parse(a, call.get("function").?.get("arguments").?.string)).ok;
    try std.testing.expectEqualStrings("Paris", args.get("city").?.string);
    try std.testing.expectEqualStrings("3", args.get("days").?.int);
    try std.testing.expectEqualStrings("b", args.get("tags").?.array[1].string);
    // a block still being written stays as written
    const partial = "x" ++ open ++ ns ++ "<invoke name=\"get_weather\">";
    try std.testing.expectEqualStrings(partial, try dsml(a, partial, tools.array));
}

test "tool_minimax: a nearer opener owns the closer, so a junk opener ahead of it loses nothing" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a,
        \\[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]
    )).ok;
    const text = "Go " ++ open ++ "oops" ++ open ++ ns ++ "<invoke name=\"get_weather\">" ++ ns ++ "<city>Paris" ++ ns ++ "</city>" ++ ns ++ "</invoke>" ++ close;
    const parsed = try @import("tool_parse.zig").parse(a, try dsml(a, text, tools.array), tools.array, null);
    const call = parsed.calls.?[0];
    try std.testing.expectEqualStrings("get_weather", call.get("function").?.get("name").?.string);
    // an opener inside an element's value is still the block's own text
    const held = open ++ ns ++ "<invoke name=\"get_weather\">" ++ ns ++ "<city>holds " ++ open ++ " text" ++ ns ++ "</city>" ++ ns ++ "</invoke>" ++ close;
    const kept = try @import("tool_parse.zig").parse(a, try dsml(a, held, tools.array), tools.array, null);
    try std.testing.expectEqual(@as(usize, 1), kept.calls.?.len);
}

test "tool_minimax: repeated parameter tags deduplicate in DSML so streaming and non-streaming match" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a,
        \\[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}}}}}]
    )).ok;
    const text = open ++ ns ++ "<invoke name=\"get_weather\">" ++
        ns ++ "<city>Paris" ++ ns ++ "</city>" ++
        ns ++ "<days>3" ++ ns ++ "</days>" ++
        ns ++ "<city>Lyon" ++ ns ++ "</city>" ++
        ns ++ "</invoke>" ++ close;
    const got = try dsml(a, text, tools.array);
    // Repeated parameter keys must emit once in DSML (last value wins, insertion order preserved).
    const first_city = std.mem.indexOf(u8, got, "name=\"city\"") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(?usize, null), std.mem.indexOfPos(u8, got, first_city + 1, "name=\"city\""));
    try std.testing.expect(std.mem.indexOf(u8, got, "\"Paris\"") == null);
    try std.testing.expect(std.mem.indexOf(u8, got, "\"Lyon\"") != null);
    const parsed = try @import("tool_parse.zig").parse(a, got, tools.array, null);
    const call = parsed.calls.?[0];
    try std.testing.expectEqualStrings("{\"city\":\"Lyon\",\"days\":3}", call.get("function").?.get("arguments").?.string);
    // An invalid value in an earlier overwritten duplicate still refuses the block.
    const bad_dup = open ++ ns ++ "<invoke name=\"get_weather\">" ++
        ns ++ "<days>NaN" ++ ns ++ "</days>" ++
        ns ++ "<days>2" ++ ns ++ "</days>" ++
        ns ++ "</invoke>" ++ close;
    try std.testing.expectEqualStrings(bad_dup, try dsml(a, bad_dup, tools.array));
}
