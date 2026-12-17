//! Structure-aware TOML 1.0 lexer, parser, and validator for Codex `config.toml`.
const std = @import("std");
const tv = @import("setup_agents_toml_val.zig");
const Allocator = std.mem.Allocator;

pub const TomlError = error{ MalformedToml, UnsupportedToml };

pub const KeyVal = struct {
    path: []const []const u8,
    stmt_start: usize,
    stmt_end: usize,
    val_start: usize,
    val_end: usize,
    str_val: ?[]const u8,
    str_array: ?[]const []const u8,
};

pub const TableBlock = struct {
    path: []const []const u8,
    is_array: bool,
    header_start: usize,
    body_start: usize,
    end: usize,
    entries: std.ArrayList(KeyVal) = .empty,
};

pub const InlineEntry = struct {
    path: []const []const u8,
    val_start: usize,
    val_end: usize,
    str_val: []const u8,
};

pub const Document = struct {
    root_end: usize,
    root_entries: []const KeyVal,
    tables: []const TableBlock,
    inline_entries: []const InlineEntry = &.{},
};

const Parser = struct {
    a: Allocator,
    src: []const u8,
    pos: usize = 0,
    inline_entries: std.ArrayList(InlineEntry) = .empty,

    fn eof(p: *const Parser) bool {
        return p.pos >= p.src.len;
    }

    fn peek(p: *const Parser) u8 {
        return p.src[p.pos];
    }

    fn skipHoriz(p: *Parser) void {
        while (!p.eof() and (p.peek() == ' ' or p.peek() == '\t')) p.pos += 1;
    }

    fn skipComment(p: *Parser) !void {
        if (p.eof() or p.peek() != '#') return;
        p.pos += 1;
        while (!p.eof()) {
            const ch = p.peek();
            if (ch == '\n') return;
            if (ch == '\r') {
                if (p.pos + 1 < p.src.len and p.src[p.pos + 1] == '\n') return;
                return error.MalformedToml;
            }
            if ((ch < 0x20 and ch != '\t') or ch == 0x7f) return error.MalformedToml;
            p.pos += 1;
        }
    }

    fn skipWsAndComments(p: *Parser) !void {
        while (!p.eof()) {
            const ch = p.peek();
            if (ch == ' ' or ch == '\t' or ch == '\n') {
                p.pos += 1;
            } else if (ch == '\r') {
                if (p.pos + 1 < p.src.len and p.src[p.pos + 1] == '\n') {
                    p.pos += 2;
                } else return error.MalformedToml;
            } else if (ch == '#') {
                try p.skipComment();
            } else break;
        }
    }

    fn expectLineEnd(p: *Parser) !usize {
        p.skipHoriz();
        try p.skipComment();
        if (p.eof()) return p.pos;
        if (p.peek() == '\r') {
            p.pos += 1;
            if (!p.eof() and p.peek() == '\n') p.pos += 1 else return error.MalformedToml;
            return p.pos;
        }
        if (p.peek() == '\n') {
            p.pos += 1;
            return p.pos;
        }
        return error.MalformedToml;
    }

    fn decodeUnicodeEscape(p: *Parser, digits: usize, out: *std.ArrayList(u8)) !void {
        if (p.pos + 1 + digits > p.src.len) return error.MalformedToml;
        const hex = p.src[p.pos + 1 .. p.pos + 1 + digits];
        for (hex) |c| if (!std.ascii.isHex(c)) return error.MalformedToml;
        const cp = std.fmt.parseInt(u32, hex, 16) catch return error.MalformedToml;
        if (cp > 0x10FFFF or (cp >= 0xD800 and cp <= 0xDFFF)) return error.MalformedToml;
        var buf: [4]u8 = undefined;
        const n = std.unicode.utf8Encode(@intCast(cp), &buf) catch return error.MalformedToml;
        try out.appendSlice(p.a, buf[0..n]);
        p.pos += 1 + digits;
    }

    fn decodeBasicEscape(p: *Parser, out: *std.ArrayList(u8)) !void {
        if (p.eof()) return error.MalformedToml;
        const esc = p.peek();
        switch (esc) {
            '"', '\\' => {
                try out.append(p.a, esc);
                p.pos += 1;
            },
            'b' => {
                try out.append(p.a, 0x08);
                p.pos += 1;
            },
            'f' => {
                try out.append(p.a, 0x0c);
                p.pos += 1;
            },
            'n' => {
                try out.append(p.a, '\n');
                p.pos += 1;
            },
            'r' => {
                try out.append(p.a, '\r');
                p.pos += 1;
            },
            't' => {
                try out.append(p.a, '\t');
                p.pos += 1;
            },
            'u' => try p.decodeUnicodeEscape(4, out),
            'U' => try p.decodeUnicodeEscape(8, out),
            else => return error.MalformedToml,
        }
    }

    fn parseBasicString(p: *Parser) ![]const u8 {
        if (p.eof() or p.peek() != '"') return error.MalformedToml;
        p.pos += 1;
        var out: std.ArrayList(u8) = .empty;
        while (!p.eof()) {
            const ch = p.peek();
            if (ch == '"') {
                p.pos += 1;
                return out.items;
            }
            if (ch == '\n' or ch == '\r' or (ch < 0x20 and ch != '\t') or ch == 0x7f) return error.MalformedToml;
            if (ch == '\\') {
                p.pos += 1;
                try p.decodeBasicEscape(&out);
                continue;
            }
            try out.append(p.a, ch);
            p.pos += 1;
        }
        return error.MalformedToml;
    }

    fn parseLiteralString(p: *Parser) ![]const u8 {
        if (p.eof() or p.peek() != '\'') return error.MalformedToml;
        p.pos += 1;
        const start = p.pos;
        while (!p.eof()) {
            const ch = p.peek();
            if (ch == '\'') {
                const slice = p.src[start..p.pos];
                p.pos += 1;
                return slice;
            }
            if (ch == '\n' or ch == '\r' or (ch < 0x20 and ch != '\t') or ch == 0x7f) return error.MalformedToml;
            p.pos += 1;
        }
        return error.MalformedToml;
    }

    fn parseMultilineBasic(p: *Parser) ![]const u8 {
        p.pos += 3;
        if (!p.eof() and p.peek() == '\n') {
            p.pos += 1;
        } else if (p.pos + 1 < p.src.len and p.src[p.pos] == '\r' and p.src[p.pos + 1] == '\n') {
            p.pos += 2;
        }
        var out: std.ArrayList(u8) = .empty;
        while (!p.eof()) {
            if (std.mem.startsWith(u8, p.src[p.pos..], "\"\"\"")) {
                var quotes: usize = 0;
                while (p.pos + quotes < p.src.len and p.src[p.pos + quotes] == '"') quotes += 1;
                if (quotes > 5) return error.MalformedToml;
                for (0..quotes - 3) |_| try out.append(p.a, '"');
                p.pos += quotes;
                return out.items;
            }
            const ch = p.peek();
            if (ch == '\\') {
                p.pos += 1;
                if (p.eof()) return error.MalformedToml;
                if (p.peek() == ' ' or p.peek() == '\t' or p.peek() == '\r' or p.peek() == '\n') {
                    var saw_nl = false;
                    while (!p.eof()) {
                        const c = p.peek();
                        if (c == '\n') {
                            saw_nl = true;
                            p.pos += 1;
                        } else if (c == '\r') {
                            if (p.pos + 1 < p.src.len and p.src[p.pos + 1] == '\n') {
                                saw_nl = true;
                                p.pos += 2;
                            } else return error.MalformedToml;
                        } else if (c == ' ' or c == '\t') {
                            p.pos += 1;
                        } else break;
                    }
                    if (!saw_nl) return error.MalformedToml;
                    continue;
                }
                try p.decodeBasicEscape(&out);
                continue;
            }
            if (ch == '\r' and (p.pos + 1 >= p.src.len or p.src[p.pos + 1] != '\n')) return error.MalformedToml;
            if ((ch < 0x20 and ch != '\t' and ch != '\n' and ch != '\r') or ch == 0x7f) return error.MalformedToml;
            try out.append(p.a, ch);
            p.pos += 1;
        }
        return error.MalformedToml;
    }

    fn parseMultilineLiteral(p: *Parser) ![]const u8 {
        p.pos += 3;
        if (!p.eof() and p.peek() == '\n') {
            p.pos += 1;
        } else if (p.pos + 1 < p.src.len and p.src[p.pos] == '\r' and p.src[p.pos + 1] == '\n') {
            p.pos += 2;
        }
        const start = p.pos;
        while (!p.eof()) {
            if (std.mem.startsWith(u8, p.src[p.pos..], "'''")) {
                var quotes: usize = 0;
                while (p.pos + quotes < p.src.len and p.src[p.pos + quotes] == '\'') quotes += 1;
                if (quotes > 5) return error.MalformedToml;
                const end = p.pos + quotes - 3;
                p.pos += quotes;
                return p.src[start..end];
            }
            const ch = p.peek();
            if (ch == '\r' and (p.pos + 1 >= p.src.len or p.src[p.pos + 1] != '\n')) return error.MalformedToml;
            if ((ch < 0x20 and ch != '\t' and ch != '\n' and ch != '\r') or ch == 0x7f) return error.MalformedToml;
            p.pos += 1;
        }
        return error.MalformedToml;
    }

    fn parseKeySegment(p: *Parser) ![]const u8 {
        p.skipHoriz();
        if (p.eof()) return error.MalformedToml;
        if (p.peek() == '"') return p.parseBasicString();
        if (p.peek() == '\'') return p.parseLiteralString();
        const start = p.pos;
        while (!p.eof()) {
            const c = p.peek();
            if (std.ascii.isAlphanumeric(c) or c == '_' or c == '-') p.pos += 1 else break;
        }
        if (p.pos == start) return error.MalformedToml;
        return p.src[start..p.pos];
    }

    fn parseKeyPath(p: *Parser) ![]const []const u8 {
        var segs: std.ArrayList([]const u8) = .empty;
        while (true) {
            try segs.append(p.a, try p.parseKeySegment());
            p.skipHoriz();
            if (!p.eof() and p.peek() == '.') {
                p.pos += 1;
                continue;
            }
            break;
        }
        return segs.items;
    }

    const ParsedVal = struct {
        str_val: ?[]const u8 = null,
        str_array: ?[]const []const u8 = null,
        node: *tv.NsNode,
    };

    fn isBareTokenChar(c: u8) bool {
        return std.ascii.isAlphanumeric(c) or c == '_' or c == '-' or c == '+' or c == '.' or c == ':';
    }

    fn parseValue(p: *Parser, depth: usize) anyerror!ParsedVal {
        if (depth > 32 or p.eof()) return error.MalformedToml;
        if (std.mem.startsWith(u8, p.src[p.pos..], "\"\"\"")) {
            return .{ .str_val = try p.parseMultilineBasic(), .node = try tv.NsNode.create(p.a, .value) };
        }
        if (std.mem.startsWith(u8, p.src[p.pos..], "'''")) {
            return .{ .str_val = try p.parseMultilineLiteral(), .node = try tv.NsNode.create(p.a, .value) };
        }
        const ch = p.peek();
        if (ch == '"') return .{ .str_val = try p.parseBasicString(), .node = try tv.NsNode.create(p.a, .value) };
        if (ch == '\'') return .{ .str_val = try p.parseLiteralString(), .node = try tv.NsNode.create(p.a, .value) };
        if (ch == '[') return p.parseArray(depth + 1);
        if (ch == '{') return p.parseInlineTable(depth + 1);
        const start = p.pos;
        while (!p.eof() and isBareTokenChar(p.peek())) p.pos += 1;
        if (p.pos == start) return error.MalformedToml;
        if (tv.isValidLocalDate(p.src[start..p.pos]) and p.pos + 1 < p.src.len and p.src[p.pos] == ' ' and std.ascii.isDigit(p.src[p.pos + 1])) {
            p.pos += 1;
            while (!p.eof() and isBareTokenChar(p.peek())) p.pos += 1;
        }
        if (!tv.isValidBareScalar(p.src[start..p.pos])) return error.MalformedToml;
        return .{ .node = try tv.NsNode.create(p.a, .value) };
    }

    fn parseArray(p: *Parser, depth: usize) anyerror!ParsedVal {
        p.pos += 1;
        var elems: std.ArrayList([]const u8) = .empty;
        var all_strings = true;
        while (true) {
            try p.skipWsAndComments();
            if (p.eof()) return error.MalformedToml;
            if (p.peek() == ']') {
                p.pos += 1;
                return .{ .str_array = if (all_strings) elems.items else null, .node = try tv.NsNode.create(p.a, .value) };
            }
            const item = try p.parseValue(depth);
            if (item.str_val) |s| try elems.append(p.a, s) else all_strings = false;
            try p.skipWsAndComments();
            if (p.eof()) return error.MalformedToml;
            if (p.peek() == ',') {
                p.pos += 1;
                continue;
            }
            if (p.peek() == ']') {
                p.pos += 1;
                return .{ .str_array = if (all_strings) elems.items else null, .node = try tv.NsNode.create(p.a, .value) };
            }
            return error.MalformedToml;
        }
    }

    fn parseInlineTable(p: *Parser, depth: usize) anyerror!ParsedVal {
        p.pos += 1;
        const inline_node = try tv.NsNode.create(p.a, .inline_table);
        p.skipHoriz();
        if (!p.eof() and p.peek() == '}') {
            p.pos += 1;
            return .{ .node = inline_node };
        }
        while (true) {
            p.skipHoriz();
            if (p.eof() or p.peek() == '\n' or p.peek() == '\r') return error.MalformedToml;
            const kpath = try p.parseKeyPath();
            p.skipHoriz();
            if (p.eof() or p.peek() != '=') return error.MalformedToml;
            p.pos += 1;
            p.skipHoriz();
            const v_start = p.pos;
            const val = try p.parseValue(depth);
            const v_end = p.pos;
            if (val.str_val) |sv| {
                try p.inline_entries.append(p.a, .{ .path = kpath, .val_start = v_start, .val_end = v_end, .str_val = sv });
            }
            try tv.insertKey(p.a, inline_node, kpath, val.node);
            p.skipHoriz();
            if (p.eof()) return error.MalformedToml;
            if (p.peek() == ',') {
                p.pos += 1;
                continue;
            }
            if (p.peek() == '}') {
                p.pos += 1;
                return .{ .node = inline_node };
            }
            return error.MalformedToml;
        }
    }
};

pub fn pathEql(a: []const []const u8, b: []const []const u8) bool {
    if (a.len != b.len) return false;
    for (a, b) |x, y| if (!std.mem.eql(u8, x, y)) return false;
    return true;
}

pub fn pathStartsWith(full: []const []const u8, prefix: []const []const u8) bool {
    return full.len >= prefix.len and pathEql(full[0..prefix.len], prefix);
}

/// Parses and strictly validates a complete TOML 1.0 document, rejecting bad scalars and conflicts.
pub fn parseDocument(a: Allocator, src: []const u8) !Document {
    if (!std.unicode.utf8ValidateSlice(src)) return error.MalformedToml;
    var p: Parser = .{ .a = a, .src = src };
    var root_entries: std.ArrayList(KeyVal) = .empty;
    var tables: std.ArrayList(TableBlock) = .empty;
    const ns_root = try tv.NsNode.create(a, .root);
    var cur_ns = ns_root;
    var root_end: usize = src.len;
    var cur_table: ?usize = null;

    while (true) {
        try p.skipWsAndComments();
        if (p.eof()) break;
        const stmt_start = p.pos;
        if (p.peek() == '[') {
            if (cur_table) |ti| tables.items[ti].end = stmt_start else root_end = stmt_start;
            p.pos += 1;
            const is_array = !p.eof() and p.peek() == '[';
            if (is_array) p.pos += 1;
            const path = try p.parseKeyPath();
            p.skipHoriz();
            if (p.eof() or p.peek() != ']') return error.MalformedToml;
            p.pos += 1;
            if (is_array) {
                if (p.eof() or p.peek() != ']') return error.MalformedToml;
                p.pos += 1;
            }
            const body_start = try p.expectLineEnd();
            cur_ns = try tv.openTable(a, ns_root, path, is_array);
            try tables.append(a, .{
                .path = path,
                .is_array = is_array,
                .header_start = stmt_start,
                .body_start = body_start,
                .end = src.len,
            });
            cur_table = tables.items.len - 1;
            continue;
        }
        const key_path = try p.parseKeyPath();
        p.skipHoriz();
        if (p.eof() or p.peek() != '=') return error.MalformedToml;
        p.pos += 1;
        p.skipHoriz();
        const val_start = p.pos;
        const val = try p.parseValue(0);
        const val_end = p.pos;
        const stmt_end = try p.expectLineEnd();
        try tv.insertKey(a, cur_ns, key_path, val.node);
        const kv: KeyVal = .{
            .path = key_path,
            .stmt_start = stmt_start,
            .stmt_end = stmt_end,
            .val_start = val_start,
            .val_end = val_end,
            .str_val = val.str_val,
            .str_array = val.str_array,
        };
        if (cur_table) |ti| try tables.items[ti].entries.append(a, kv) else try root_entries.append(a, kv);
    }
    return .{ .root_end = root_end, .root_entries = root_entries.items, .tables = tables.items, .inline_entries = p.inline_entries.items };
}

pub fn findTable(doc: Document, target: []const []const u8) ?*const TableBlock {
    for (doc.tables) |*tb| if (!tb.is_array and pathEql(tb.path, target)) return tb;
    return null;
}

pub fn findKey(entries: []const KeyVal, name: []const u8) ?KeyVal {
    for (entries) |kv| if (kv.path.len == 1 and std.mem.eql(u8, kv.path[0], name)) return kv;
    return null;
}

/// Returns true if a root scalar name collides with a dotted key or table header at the same prefix.
pub fn hasRootKeyCollision(doc: Document, name: []const u8) bool {
    const single = [_][]const u8{name};
    for (doc.root_entries) |kv| if (kv.path.len > 1 and std.mem.eql(u8, kv.path[0], name)) return true;
    for (doc.tables) |tb| if (pathStartsWith(tb.path, &single)) return true;
    return false;
}

pub fn hasCollidingManagedDef(doc: Document, target: []const []const u8) bool {
    const parent = target[0..1];
    for (doc.root_entries) |kv| {
        if (pathStartsWith(kv.path, target) or pathEql(kv.path, parent)) return true;
    }
    for (doc.tables) |tb| {
        if (tb.is_array and (pathStartsWith(tb.path, target) or pathEql(tb.path, parent))) return true;
        if (!tb.is_array and pathEql(tb.path, parent)) {
            for (tb.entries.items) |kv| if (kv.path.len >= 1 and std.mem.eql(u8, kv.path[0], target[1])) return true;
        }
        if (!tb.is_array and pathEql(tb.path, target)) {
            for (tb.entries.items) |kv| if (kv.path.len > 1) return true;
        }
    }
    return false;
}
