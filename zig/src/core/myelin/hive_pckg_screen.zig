//! Phase-2 splice-aware static pre-screen for PCKG v1 candidate kernel source.
const std = @import("std");

pub const max_source_bytes = 64 * 1024;

pub const ScreenError = error{
    EmptySource,
    SourceTooLarge,
    NulByte,
    ControlByte,
    NonAscii,
    ForbiddenDirective,
    UnterminatedComment,
    UnbalancedComment,
    UnterminatedLiteral,
    UnbalancedDelimiter,
    InvalidEntryName,
    MissingEntry,
};

pub fn validIdentifier(s: []const u8, max: usize) bool {
    if (s.len == 0 or s.len > max) return false;
    if (!(std.ascii.isAlphabetic(s[0]) or s[0] == '_')) return false;
    for (s[1..]) |c| if (!(std.ascii.isAlphanumeric(c) or c == '_')) return false;
    return true;
}

/// Phase-2 C/C++/Metal logical byte cursor that splices `\<newline>` and `\<CR><LF>`.
const Cursor = struct {
    src: []const u8,
    pos: usize = 0,

    fn skipSplice(self: *Cursor) void {
        while (self.pos + 1 < self.src.len and self.src[self.pos] == '\\') {
            if (self.src[self.pos + 1] == '\n') {
                self.pos += 2;
            } else if (self.src[self.pos + 1] == '\r' and self.pos + 2 < self.src.len and self.src[self.pos + 2] == '\n') {
                self.pos += 3;
            } else break;
        }
    }

    fn peek(self: Cursor) ?u8 {
        var c = self;
        c.skipSplice();
        return if (c.pos < c.src.len) c.src[c.pos] else null;
    }

    fn next(self: *Cursor) ?u8 {
        self.skipSplice();
        if (self.pos >= self.src.len) return null;
        const ch = self.src[self.pos];
        self.pos += 1;
        return ch;
    }

    fn peek2(self: Cursor) ?u8 {
        var c = self;
        _ = c.next() orelse return null;
        return c.peek();
    }
};

/// Static defense-in-depth screen run before the GPU compiler sees candidate source.
pub fn screenKernelSource(source: []const u8, entry: []const u8) ScreenError!void {
    if (source.len == 0) return error.EmptySource;
    if (source.len > max_source_bytes) return error.SourceTooLarge;
    if (!validIdentifier(entry, 128)) return error.InvalidEntryName;
    for (source) |c| {
        if (c == 0) return error.NulByte;
        if (c == 0x7f or (c < 0x20 and c != '\t' and c != '\n' and c != '\r')) return error.ControlByte;
        if (c >= 0x80) return error.NonAscii;
    }
    try checkTrigraphAndTraversal(source);

    const State = enum { code, line_comment, block_comment, string_lit, char_lit };
    var state: State = .code;
    var delims: [512]u8 = undefined;
    var depth: usize = 0;
    var entry_found = false;
    var in_directive = false;
    var cur: Cursor = .{ .src = source };

    while (cur.peek()) |c| {
        switch (state) {
            .line_comment => {
                _ = cur.next();
                if (c == '\n' or c == '\r') {
                    state = .code;
                    in_directive = false;
                }
            },
            .block_comment => {
                _ = cur.next();
                if (c == '*' and cur.peek() == '/') {
                    _ = cur.next();
                    state = .code;
                }
            },
            .string_lit, .char_lit => {
                _ = cur.next();
                if (c == '\\') {
                    if (cur.next() == null) return error.UnterminatedLiteral;
                } else if ((state == .string_lit and c == '"') or (state == .char_lit and c == '\'')) {
                    state = .code;
                } else if (c == '\n' or c == '\r') {
                    return error.UnterminatedLiteral;
                }
            },
            .code => {
                if (c == '\n' or c == '\r') {
                    _ = cur.next();
                    in_directive = false;
                } else if (c == '/' and cur.peek2() == '/') {
                    _ = cur.next();
                    _ = cur.next();
                    state = .line_comment;
                } else if (c == '/' and cur.peek2() == '*') {
                    _ = cur.next();
                    _ = cur.next();
                    state = .block_comment;
                } else if (c == '*' and cur.peek2() == '/') {
                    return error.UnbalancedComment;
                } else if (c == '%' and cur.peek2() == ':') {
                    return error.ForbiddenDirective;
                } else if (c == '"') {
                    _ = cur.next();
                    state = .string_lit;
                } else if (c == '\'') {
                    _ = cur.next();
                    state = .char_lit;
                } else if (c == '#') {
                    _ = cur.next();
                    in_directive = true;
                    try checkDirective(&cur);
                } else if (std.ascii.isAlphabetic(c) or c == '_') {
                    var ibuf: [128]u8 = undefined;
                    if (readLogicalIdent(&cur, &ibuf)) |name| {
                        if (!in_directive and std.mem.eql(u8, name, entry) and try nextCodeTokenIs(cur, '(')) {
                            entry_found = true;
                        }
                        if (std.mem.eql(u8, name, "asm") or std.mem.eql(u8, name, "__asm__") or
                            std.mem.eql(u8, name, "syscall")) return error.ForbiddenDirective;
                        if (try isForbiddenCall(cur, name)) return error.ForbiddenDirective;
                    }
                } else if (c == '{' or c == '(') {
                    _ = cur.next();
                    if (depth >= delims.len) return error.UnbalancedDelimiter;
                    delims[depth] = c;
                    depth += 1;
                } else if (c == '}' or c == ')') {
                    _ = cur.next();
                    if (depth == 0) return error.UnbalancedDelimiter;
                    depth -= 1;
                    const want: u8 = if (c == '}') '{' else '(';
                    if (delims[depth] != want) return error.UnbalancedDelimiter;
                } else {
                    _ = cur.next();
                }
            },
        }
    }
    if (state == .block_comment) return error.UnterminatedComment;
    if (state == .string_lit or state == .char_lit) return error.UnterminatedLiteral;
    if (depth != 0) return error.UnbalancedDelimiter;
    if (!entry_found) return error.MissingEntry;
}

fn checkTrigraphAndTraversal(source: []const u8) ScreenError!void {
    for (source, 0..) |c, i| {
        if (c == '?' and i + 2 < source.len and source[i + 1] == '?') {
            switch (source[i + 2]) {
                '=', '/', '\'', '(', ')', '!', '<', '>', '-' => return error.ForbiddenDirective,
                else => {},
            }
        }
    }
    var cur: Cursor = .{ .src = source };
    while (cur.next()) |c| {
        if (c == '.' and cur.peek() == '.') {
            const third = cur.peek2();
            if (third == '/' or third == '\\') return error.ForbiddenDirective;
        }
    }
}

fn skipDirectiveSpaceAndComments(cur: *Cursor) ScreenError!void {
    while (cur.peek()) |c| {
        if (c == ' ' or c == '\t') {
            _ = cur.next();
        } else if (c == '/' and cur.peek2() == '*') {
            _ = cur.next();
            _ = cur.next();
            var closed = false;
            while (cur.next()) |bc| {
                if (bc == '*' and cur.peek() == '/') {
                    _ = cur.next();
                    closed = true;
                    break;
                }
            }
            if (!closed) return error.UnterminatedComment;
        } else break;
    }
}

fn readDirectiveWord(cur: *Cursor, buf: []u8) ScreenError![]const u8 {
    try skipDirectiveSpaceAndComments(cur);
    var n: usize = 0;
    while (cur.peek()) |c| {
        if (!(std.ascii.isAlphanumeric(c) or c == '_')) break;
        _ = cur.next();
        if (n < buf.len) {
            buf[n] = c;
            n += 1;
        }
    }
    return buf[0..n];
}

fn checkDirective(cur: *Cursor) ScreenError!void {
    var d_buf: [32]u8 = undefined;
    const dir = try readDirectiveWord(cur, &d_buf);
    if (std.mem.eql(u8, dir, "embed") or std.mem.eql(u8, dir, "import") or
        std.mem.eql(u8, dir, "line") or std.mem.startsWith(u8, dir, "include"))
    {
        return error.ForbiddenDirective;
    }
    if (std.mem.eql(u8, dir, "pragma")) {
        var f_buf: [32]u8 = undefined;
        var s_buf: [32]u8 = undefined;
        const first = try readDirectiveWord(cur, &f_buf);
        const second = try readDirectiveWord(cur, &s_buf);
        if (std.mem.eql(u8, first, "clang") and std.mem.eql(u8, second, "module")) {
            return error.ForbiddenDirective;
        }
    }
}

fn readLogicalIdent(cur: *Cursor, buf: []u8) ?[]const u8 {
    var n: usize = 0;
    var overflow = false;
    while (cur.peek()) |c| {
        if (!(std.ascii.isAlphanumeric(c) or c == '_')) break;
        _ = cur.next();
        if (n < buf.len) {
            buf[n] = c;
            n += 1;
        } else {
            overflow = true;
        }
    }
    return if (overflow) null else buf[0..n];
}

fn skipCodeSpaceAndComments(cur: *Cursor) ScreenError!void {
    while (cur.peek()) |c| {
        if (c == ' ' or c == '\t' or c == '\n' or c == '\r') {
            _ = cur.next();
        } else if (c == '/' and cur.peek2() == '/') {
            _ = cur.next();
            _ = cur.next();
            while (cur.next()) |lc| if (lc == '\n' or lc == '\r') break;
        } else if (c == '/' and cur.peek2() == '*') {
            _ = cur.next();
            _ = cur.next();
            var closed = false;
            while (cur.next()) |bc| {
                if (bc == '*' and cur.peek() == '/') {
                    _ = cur.next();
                    closed = true;
                    break;
                }
            }
            if (!closed) return error.UnterminatedComment;
        } else break;
    }
}

fn nextCodeTokenIs(cur_in: Cursor, want: u8) ScreenError!bool {
    var cur = cur_in;
    try skipCodeSpaceAndComments(&cur);
    return cur.peek() == want;
}

fn isForbiddenCall(cur_in: Cursor, ident: []const u8) ScreenError!bool {
    const names = [_][]const u8{ "system", "popen", "fopen", "dlopen" };
    var matched = false;
    for (names) |name| {
        if (std.mem.eql(u8, ident, name)) {
            matched = true;
            break;
        }
    }
    if (!matched) return false;
    var cur = cur_in;
    try skipCodeSpaceAndComments(&cur);
    if (cur.peek() == '(') return true;
    if (cur.peek() == ')') {
        _ = cur.next();
        try skipCodeSpaceAndComments(&cur);
        return cur.peek() == '(';
    }
    return false;
}
