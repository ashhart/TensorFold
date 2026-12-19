//! Byte-exact canonical JSON serializer for tool schemas/arguments and raw assistant reply preservation checks.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;
const rounds_mod = @import("rounds.zig");

pub const default_max_depth: usize = 64;

pub const CanonicalOptions = struct {
    max_depth: usize = default_max_depth,
    reject_duplicate_keys: bool = true,
};

pub const JsonError = error{
    InvalidJson,
    InvalidUtf8,
    InvalidEscape,
    InvalidSurrogate,
    UnescapedControlChar,
    TrailingData,
    DuplicateObjectKey,
    MaxDepthExceeded,
    ExpectedJsonObject,
    OutOfMemory,
};

pub const PreserveError = error{
    AssistantReplyMutated,
    SealCountMismatch,
};

pub const CanonicalResult = struct {
    bytes: []u8,
    digest: [32]u8,

    pub fn deinit(self: *CanonicalResult, allocator: Allocator) void {
        allocator.free(self.bytes);
        self.* = undefined;
    }
};

pub const ReplySeal = struct {
    len: usize,
    digest: [32]u8,
};

const Entry = struct {
    key_decoded: []u8,
    key_json: []u8,
    value_json: []u8,
    order: usize,

    fn lessThan(_: void, a: Entry, b: Entry) bool {
        return switch (std.mem.order(u8, a.key_decoded, b.key_decoded)) {
            .lt => true,
            .gt => false,
            .eq => a.order < b.order,
        };
    }
};

const Parser = struct {
    allocator: Allocator,
    src: []const u8,
    pos: usize = 0,
    opts: CanonicalOptions,

    fn skipWs(self: *Parser) void {
        while (self.pos < self.src.len) : (self.pos += 1) {
            switch (self.src[self.pos]) {
                ' ', '\t', '\r', '\n' => {},
                else => break,
            }
        }
    }

    fn peek(self: *const Parser) ?u8 {
        if (self.pos >= self.src.len) return null;
        return self.src[self.pos];
    }

    fn parseValue(self: *Parser, out: *std.ArrayList(u8), depth: usize) JsonError!void {
        self.skipWs();
        const ch = self.peek() orelse return error.InvalidJson;
        switch (ch) {
            '{' => try self.parseObject(out, depth),
            '[' => try self.parseArray(out, depth),
            '"' => {
                const decoded = try self.parseDecodedString();
                defer self.allocator.free(decoded);
                try writeCanonicalString(self.allocator, out, decoded);
            },
            't' => try self.parseLiteral("true", out),
            'f' => try self.parseLiteral("false", out),
            'n' => try self.parseLiteral("null", out),
            '-', '0'...'9' => try self.parseNumber(out),
            else => return error.InvalidJson,
        }
    }

    fn parseLiteral(self: *Parser, lit: []const u8, out: *std.ArrayList(u8)) JsonError!void {
        if (self.src.len - self.pos < lit.len) return error.InvalidJson;
        if (!std.mem.eql(u8, self.src[self.pos..][0..lit.len], lit)) return error.InvalidJson;
        self.pos += lit.len;
        try out.appendSlice(self.allocator, lit);
    }

    fn parseNumber(self: *Parser, out: *std.ArrayList(u8)) JsonError!void {
        const start = self.pos;
        if (self.peek() == @as(?u8, '-')) self.pos += 1;
        const first = self.peek() orelse return error.InvalidJson;
        if (first == '0') {
            self.pos += 1;
            if (self.peek()) |next| {
                if (next >= '0' and next <= '9') return error.InvalidJson;
            }
        } else if (first >= '1' and first <= '9') {
            self.pos += 1;
            while (self.peek()) |d| : (self.pos += 1) {
                if (d < '0' or d > '9') break;
            }
        } else {
            return error.InvalidJson;
        }
        if (self.peek() == @as(?u8, '.')) {
            self.pos += 1;
            const frac_first = self.peek() orelse return error.InvalidJson;
            if (frac_first < '0' or frac_first > '9') return error.InvalidJson;
            while (self.peek()) |d| : (self.pos += 1) {
                if (d < '0' or d > '9') break;
            }
        }
        if (self.peek()) |e| {
            if (e == 'e' or e == 'E') {
                self.pos += 1;
                if (self.peek()) |sign| {
                    if (sign == '+' or sign == '-') self.pos += 1;
                }
                const exp_first = self.peek() orelse return error.InvalidJson;
                if (exp_first < '0' or exp_first > '9') return error.InvalidJson;
                while (self.peek()) |d| : (self.pos += 1) {
                    if (d < '0' or d > '9') break;
                }
            }
        }
        try out.appendSlice(self.allocator, self.src[start..self.pos]);
    }

    fn parseHex4(self: *Parser) JsonError!u16 {
        if (self.src.len - self.pos < 4) return error.InvalidEscape;
        var v: u16 = 0;
        for (self.src[self.pos..][0..4]) |c| {
            const nib: u16 = switch (c) {
                '0'...'9' => c - '0',
                'a'...'f' => c - 'a' + 10,
                'A'...'F' => c - 'A' + 10,
                else => return error.InvalidEscape,
            };
            v = (v << 4) | nib;
        }
        self.pos += 4;
        return v;
    }

    fn parseDecodedString(self: *Parser) JsonError![]u8 {
        if (self.peek() != @as(?u8, '"')) return error.InvalidJson;
        self.pos += 1;
        var buf: std.ArrayList(u8) = .empty;
        errdefer buf.deinit(self.allocator);
        while (self.pos < self.src.len) {
            const c = self.src[self.pos];
            if (c == '"') {
                self.pos += 1;
                if (!std.unicode.utf8ValidateSlice(buf.items)) return error.InvalidUtf8;
                return buf.toOwnedSlice(self.allocator);
            }
            if (c < 0x20) return error.UnescapedControlChar;
            if (c != '\\') {
                try buf.append(self.allocator, c);
                self.pos += 1;
                continue;
            }
            self.pos += 1;
            const esc = self.peek() orelse return error.InvalidEscape;
            self.pos += 1;
            switch (esc) {
                '"' => try buf.append(self.allocator, '"'),
                '\\' => try buf.append(self.allocator, '\\'),
                '/' => try buf.append(self.allocator, '/'),
                'b' => try buf.append(self.allocator, 0x08),
                'f' => try buf.append(self.allocator, 0x0c),
                'n' => try buf.append(self.allocator, '\n'),
                'r' => try buf.append(self.allocator, '\r'),
                't' => try buf.append(self.allocator, '\t'),
                'u' => {
                    const hi = try self.parseHex4();
                    var cp: u21 = hi;
                    if (hi >= 0xD800 and hi <= 0xDBFF) {
                        if (self.src.len - self.pos < 2 or self.src[self.pos] != '\\' or self.src[self.pos + 1] != 'u') {
                            return error.InvalidSurrogate;
                        }
                        self.pos += 2;
                        const lo = try self.parseHex4();
                        if (lo < 0xDC00 or lo > 0xDFFF) return error.InvalidSurrogate;
                        cp = 0x10000 + ((@as(u21, hi - 0xD800) << 10) | @as(u21, lo - 0xDC00));
                    } else if (hi >= 0xDC00 and hi <= 0xDFFF) {
                        return error.InvalidSurrogate;
                    }
                    var enc: [4]u8 = undefined;
                    const n = std.unicode.utf8Encode(cp, &enc) catch return error.InvalidUtf8;
                    try buf.appendSlice(self.allocator, enc[0..n]);
                },
                else => return error.InvalidEscape,
            }
        }
        return error.InvalidJson;
    }

    fn parseArray(self: *Parser, out: *std.ArrayList(u8), depth: usize) JsonError!void {
        if (depth >= self.opts.max_depth) return error.MaxDepthExceeded;
        self.pos += 1;
        try out.append(self.allocator, '[');
        self.skipWs();
        if (self.peek() == @as(?u8, ']')) {
            self.pos += 1;
            try out.append(self.allocator, ']');
            return;
        }
        var first = true;
        while (true) {
            if (!first) try out.append(self.allocator, ',');
            first = false;
            try self.parseValue(out, depth + 1);
            self.skipWs();
            const ch = self.peek() orelse return error.InvalidJson;
            if (ch == ',') {
                self.pos += 1;
                continue;
            }
            if (ch == ']') {
                self.pos += 1;
                try out.append(self.allocator, ']');
                return;
            }
            return error.InvalidJson;
        }
    }

    fn freeEntries(self: *Parser, entries: []Entry) void {
        for (entries) |e| {
            self.allocator.free(e.key_decoded);
            self.allocator.free(e.key_json);
            self.allocator.free(e.value_json);
        }
    }

    fn parseObject(self: *Parser, out: *std.ArrayList(u8), depth: usize) JsonError!void {
        if (depth >= self.opts.max_depth) return error.MaxDepthExceeded;
        self.pos += 1;
        self.skipWs();
        if (self.peek() == @as(?u8, '}')) {
            self.pos += 1;
            try out.appendSlice(self.allocator, "{}");
            return;
        }
        var entries: std.ArrayList(Entry) = .empty;
        defer {
            self.freeEntries(entries.items);
            entries.deinit(self.allocator);
        }
        while (true) {
            {
                self.skipWs();
                const key_decoded = try self.parseDecodedString();
                errdefer self.allocator.free(key_decoded);
                var key_buf: std.ArrayList(u8) = .empty;
                errdefer key_buf.deinit(self.allocator);
                try writeCanonicalString(self.allocator, &key_buf, key_decoded);
                const key_json = try key_buf.toOwnedSlice(self.allocator);
                errdefer self.allocator.free(key_json);

                self.skipWs();
                if (self.peek() != @as(?u8, ':')) return error.InvalidJson;
                self.pos += 1;

                var val_buf: std.ArrayList(u8) = .empty;
                errdefer val_buf.deinit(self.allocator);
                try self.parseValue(&val_buf, depth + 1);
                const val_json = try val_buf.toOwnedSlice(self.allocator);
                errdefer self.allocator.free(val_json);

                try entries.append(self.allocator, .{
                    .key_decoded = key_decoded,
                    .key_json = key_json,
                    .value_json = val_json,
                    .order = entries.items.len,
                });
            }

            self.skipWs();
            const ch = self.peek() orelse return error.InvalidJson;
            if (ch == ',') {
                self.pos += 1;
                continue;
            }
            if (ch == '}') {
                self.pos += 1;
                break;
            }
            return error.InvalidJson;
        }

        std.mem.sort(Entry, entries.items, {}, Entry.lessThan);
        if (self.opts.reject_duplicate_keys and entries.items.len > 1) {
            for (1..entries.items.len) |i| {
                if (std.mem.eql(u8, entries.items[i - 1].key_decoded, entries.items[i].key_decoded)) {
                    return error.DuplicateObjectKey;
                }
            }
        }

        try out.append(self.allocator, '{');
        var emitted: usize = 0;
        for (entries.items, 0..) |e, i| {
            if (!self.opts.reject_duplicate_keys and i + 1 < entries.items.len and
                std.mem.eql(u8, e.key_decoded, entries.items[i + 1].key_decoded))
            {
                continue;
            }
            if (emitted > 0) try out.append(self.allocator, ',');
            try out.appendSlice(self.allocator, e.key_json);
            try out.append(self.allocator, ':');
            try out.appendSlice(self.allocator, e.value_json);
            emitted += 1;
        }
        try out.append(self.allocator, '}');
    }
};

fn writeCanonicalString(allocator: Allocator, out: *std.ArrayList(u8), text: []const u8) Allocator.Error!void {
    try out.append(allocator, '"');
    const hex = "0123456789abcdef";
    for (text) |c| {
        switch (c) {
            '"' => try out.appendSlice(allocator, "\\\""),
            '\\' => try out.appendSlice(allocator, "\\\\"),
            0x08 => try out.appendSlice(allocator, "\\b"),
            0x0c => try out.appendSlice(allocator, "\\f"),
            '\n' => try out.appendSlice(allocator, "\\n"),
            '\r' => try out.appendSlice(allocator, "\\r"),
            '\t' => try out.appendSlice(allocator, "\\t"),
            else => {
                if (c < 0x20) {
                    const esc = [_]u8{ '\\', 'u', '0', '0', hex[c >> 4], hex[c & 0x0f] };
                    try out.appendSlice(allocator, &esc);
                } else {
                    try out.append(allocator, c);
                }
            },
        }
    }
    try out.append(allocator, '"');
}

/// Canonicalizes arbitrary valid UTF-8 JSON with lexicographically sorted object keys and compact separators.
pub fn canonicalizeJson(allocator: Allocator, input: []const u8, opts: CanonicalOptions) JsonError!CanonicalResult {
    if (!std.unicode.utf8ValidateSlice(input)) return error.InvalidUtf8;
    var p: Parser = .{ .allocator = allocator, .src = input, .opts = opts };
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try p.parseValue(&out, 0);
    p.skipWs();
    if (p.pos != p.src.len) return error.TrailingData;
    const bytes = try out.toOwnedSlice(allocator);
    var digest: [32]u8 = undefined;
    Sha256.hash(bytes, &digest, .{});
    return .{ .bytes = bytes, .digest = digest };
}

/// Canonicalizes a tool schema or tool_calls[].function.arguments payload, requiring a JSON object root.
pub fn canonicalizeToolJson(allocator: Allocator, input: []const u8, opts: CanonicalOptions) JsonError!CanonicalResult {
    var result = try canonicalizeJson(allocator, input, opts);
    errdefer result.deinit(allocator);
    if (result.bytes.len == 0 or result.bytes[0] != '{') return error.ExpectedJsonObject;
    return result;
}

/// Seals an emitted assistant reply's exact raw byte length and SHA-256 digest for replay verification.
pub fn sealAssistantReply(raw_bytes: []const u8) ReplySeal {
    var digest: [32]u8 = undefined;
    Sha256.hash(raw_bytes, &digest, .{});
    return .{ .len = raw_bytes.len, .digest = digest };
}

/// Verifies a replayed assistant message matches its sealed raw bytes without whitespace or markdown drift.
pub fn verifyAssistantReply(seal: ReplySeal, replayed_bytes: []const u8) PreserveError!void {
    if (replayed_bytes.len != seal.len) return error.AssistantReplyMutated;
    var actual: [32]u8 = undefined;
    Sha256.hash(replayed_bytes, &actual, .{});
    if (!std.mem.eql(u8, &actual, &seal.digest)) return error.AssistantReplyMutated;
}

/// Verifies every assistant message in a transcript against its ordered seals.
pub fn verifyTranscriptReplies(seals: []const ReplySeal, messages: []const rounds_mod.Message) PreserveError!void {
    var seal_idx: usize = 0;
    for (messages) |msg| {
        if (msg.role != .assistant) continue;
        if (seal_idx >= seals.len) return error.SealCountMismatch;
        try verifyAssistantReply(seals[seal_idx], msg.bytes);
        seal_idx += 1;
    }
    if (seal_idx != seals.len) return error.SealCountMismatch;
}
