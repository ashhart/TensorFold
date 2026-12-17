//! Incremental tool-call assembler: every chunking of one byte stream yields the same calls, text and failure.
const std = @import("std");
const lex = @import("json_lex.zig");

/// Every byte goes through one state machine, one byte at a time, so a split anywhere cannot change the result.
pub const Error = lex.LexError || error{
    OutOfMemory,
    UnexpectedByte,
    BadLiteral,
    NameNotString,
    EmptyName,
    BadName,
    ArgumentsNotObject,
    MissingName,
    MissingArguments,
    DuplicateKey,
    DepthExceeded,
    NameTooLong,
    ArgumentsTooLarge,
    CallTooLarge,
    TooManyCalls,
    BufferExceeded,
    Truncated,
};

pub const depth_ceiling = 256;
pub const tag_ceiling = 64;

/// `bare`: whitespace-separated call objects or arrays of them. `tagged`: prose with each region between tags.
pub const Framing = union(enum) { bare, tagged: Tags };
pub const Tags = struct { open: []const u8, close: []const u8 };

pub const Options = struct {
    framing: Framing = .bare,
    max_depth: u16 = 64,
    max_name_bytes: u32 = 256,
    max_arguments_bytes: u32 = 1 << 20,
    max_call_bytes: u64 = 4 << 20,
    max_calls: u32 = 128,
    max_buffer_bytes: u64 = 8 << 20,
    keep_text: bool = true,
};

/// One finished call: the decoded name and the exact bytes of its `arguments` object, first `{` to last `}`.
pub const Call = struct { name: []u8, arguments: []u8 };
pub const Failure = struct { err: Error, offset: u64 };
pub const Pending = struct { name: ?[]const u8, arguments: []const u8 };

const Phase = enum {
    prose,
    between,
    region_start,
    list_first,
    list_next,
    list_after,
    call_key_first,
    call_key,
    call_key_str,
    call_colon,
    name_start,
    name_str,
    args_start,
    value,
    call_after,
    region_end,
    close,
};

const V = enum { value, arr_first, obj_first, obj_key, colon, after, string, key, number, literal };
const Field = enum { name, arguments, other };

pub const Assembler = struct {
    gpa: std.mem.Allocator,
    o: Options,
    phase: Phase,
    offset: u64 = 0,
    failed: ?Failure = null,
    calls: std.ArrayList(Call) = .empty,
    text: std.ArrayList(u8) = .empty,
    retained: u64 = 0,
    matched: usize = 0,
    in_list: bool = false,
    call_bytes: u64 = 0,
    name: std.ArrayList(u8) = .empty,
    args: std.ArrayList(u8) = .empty,
    have_name: bool = false,
    have_args: bool = false,
    capturing: bool = false,
    key: [16]u8 = undefined,
    key_len: u8 = 0,
    field: Field = .other,
    str: lex.Str = .{},
    v: V = .value,
    stack: [depth_ceiling]u8 = undefined,
    depth: u16 = 0,
    num: lex.Num = .{},
    lit: []const u8 = "",
    lit_at: u8 = 0,

    pub fn init(gpa: std.mem.Allocator, o: Options) error{InvalidOptions}!Assembler {
        if (o.max_depth == 0 or o.max_depth > depth_ceiling) return error.InvalidOptions;
        if (o.max_name_bytes == 0 or o.max_arguments_bytes < 2 or o.max_calls == 0) return error.InvalidOptions;
        switch (o.framing) {
            .bare => {},
            .tagged => |t| {
                if (t.open.len == 0 or t.open.len > tag_ceiling) return error.InvalidOptions;
                if (t.close.len == 0 or t.close.len > tag_ceiling) return error.InvalidOptions;
                if (lex.isSpace(t.close[0])) return error.InvalidOptions;
            },
        }
        return .{ .gpa = gpa, .o = o, .phase = if (o.framing == .bare) .between else .prose };
    }

    pub fn deinit(a: *Assembler) void {
        for (a.calls.items) |c| {
            a.gpa.free(c.name);
            a.gpa.free(c.arguments);
        }
        a.calls.deinit(a.gpa);
        a.text.deinit(a.gpa);
        a.name.deinit(a.gpa);
        a.args.deinit(a.gpa);
    }

    /// Feeds any chunk, even one byte. After a failure, every later call returns the same error.
    pub fn feed(a: *Assembler, chunk: []const u8) Error!void {
        if (a.failed) |f| return f.err;
        for (chunk) |b| {
            a.step(b) catch |e| {
                a.failed = .{ .err = e, .offset = a.offset };
                return e;
            };
            a.offset += 1;
        }
    }

    /// Ends the stream: a call or region still open is `Truncated`; a partial open tag is kept as text.
    pub fn finish(a: *Assembler) Error!void {
        if (a.failed) |f| return f.err;
        const result: Error!void = switch (a.phase) {
            .between => {},
            .prose => a.emitText(a.o.framing.tagged.open[0..a.matched]),
            else => error.Truncated,
        };
        result catch |e| {
            a.failed = .{ .err = e, .offset = a.offset };
            return e;
        };
        a.matched = 0;
    }

    pub fn failure(a: *const Assembler) ?Failure {
        return a.failed;
    }

    /// The call being assembled: its name once complete, and the argument bytes captured so far.
    pub fn pending(a: *const Assembler) ?Pending {
        if (a.call_bytes == 0) return null;
        return .{ .name = if (a.have_name) a.name.items else null, .arguments = a.args.items };
    }

    /// Frees finished calls and kept text, so a long stream stays under `max_buffer_bytes`.
    pub fn releaseCompleted(a: *Assembler) void {
        for (a.calls.items) |c| {
            a.retained -= c.name.len + c.arguments.len;
            a.gpa.free(c.name);
            a.gpa.free(c.arguments);
        }
        a.calls.clearRetainingCapacity();
        a.retained -= a.text.items.len;
        a.text.clearRetainingCapacity();
    }

    fn keep(a: *Assembler, n: usize) Error!void {
        if (a.retained + n > a.o.max_buffer_bytes) return error.BufferExceeded;
        a.retained += n;
    }

    fn emitText(a: *Assembler, bytes: []const u8) Error!void {
        if (!a.o.keep_text or bytes.len == 0) return;
        try a.keep(bytes.len);
        try a.text.appendSlice(a.gpa, bytes);
    }

    fn capture(a: *Assembler, b: u8) Error!void {
        if (a.args.items.len + 1 > a.o.max_arguments_bytes) return error.ArgumentsTooLarge;
        try a.keep(1);
        try a.args.append(a.gpa, b);
    }

    fn step(a: *Assembler, b: u8) Error!void {
        if (a.call_bytes > 0) {
            if (a.call_bytes + 1 > a.o.max_call_bytes) return error.CallTooLarge;
            a.call_bytes += 1;
        }
        if (a.capturing) try a.capture(b);
        while (try a.dispatch(b)) {}
    }

    /// Handles one byte in the current phase. Returns true when the byte must be handled again in the new phase.
    fn dispatch(a: *Assembler, b: u8) Error!bool {
        const space = lex.isSpace(b);
        switch (a.phase) {
            .prose => try a.prose(b),
            .between => if (!space) try a.regionOpen(b),
            .region_start => if (!space) try a.regionOpen(b),
            .list_first => if (!space) {
                switch (b) {
                    ']' => try a.regionDone(),
                    '{' => try a.callOpen(),
                    else => return error.UnexpectedByte,
                }
            },
            .list_next => if (!space) {
                if (b == '{') try a.callOpen() else return error.UnexpectedByte;
            },
            .list_after => if (!space) {
                switch (b) {
                    ',' => a.phase = .list_next,
                    ']' => try a.regionDone(),
                    else => return error.UnexpectedByte,
                }
            },
            .call_key_first, .call_key => if (!space) {
                if (b == '"') {
                    a.phase = .call_key_str;
                    a.str = .{};
                    a.key_len = 0;
                } else if (b == '}' and a.phase == .call_key_first) {
                    return error.MissingName;
                } else return error.UnexpectedByte;
            },
            .call_key_str => try a.keyByte(b),
            .call_colon => if (!space) {
                if (b != ':') return error.UnexpectedByte;
                a.phase = switch (a.field) {
                    .name => .name_start,
                    .arguments => .args_start,
                    .other => blk: {
                        a.beginValue();
                        break :blk .value;
                    },
                };
            },
            .name_start => if (!space) {
                if (b != '"') return error.NameNotString;
                a.str = .{};
                a.phase = .name_str;
            },
            .name_str => try a.nameByte(b),
            .args_start => if (!space) {
                if (b != '{') return error.ArgumentsNotObject;
                a.capturing = true;
                try a.capture(b);
                a.beginValue();
                a.phase = .value;
                return true;
            },
            .value => return a.valueByte(b),
            .call_after => if (!space) {
                switch (b) {
                    ',' => a.phase = .call_key,
                    '}' => try a.callDone(),
                    else => return error.UnexpectedByte,
                }
            },
            .region_end => if (!space) {
                if (b != a.o.framing.tagged.close[0]) return error.UnexpectedByte;
                a.matched = 1;
                a.phase = .close;
                a.closeCheck();
            },
            .close => {
                if (b != a.o.framing.tagged.close[a.matched]) return error.UnexpectedByte;
                a.matched += 1;
                a.closeCheck();
            },
        }
        return false;
    }

    fn prose(a: *Assembler, b: u8) Error!void {
        const open = a.o.framing.tagged.open;
        const m = a.matched;
        if (b == open[m]) {
            a.matched += 1;
            if (a.matched == open.len) {
                a.matched = 0;
                a.phase = .region_start;
            }
            return;
        }
        var k: usize = m;
        while (k > 0) : (k -= 1) {
            if (b == open[k - 1] and std.mem.eql(u8, open[m + 1 - k .. m], open[0 .. k - 1])) break;
        }
        try a.emitText(open[0 .. m + 1 - @max(k, 1)]);
        if (k == 0) try a.emitText(&.{b});
        a.matched = k;
    }

    fn closeCheck(a: *Assembler) void {
        if (a.matched < a.o.framing.tagged.close.len) return;
        a.matched = 0;
        a.phase = .prose;
    }

    fn regionOpen(a: *Assembler, b: u8) Error!void {
        if (b == '{') {
            a.in_list = false;
            try a.callOpen();
        } else if (b == '[') {
            a.in_list = true;
            a.phase = .list_first;
        } else return error.UnexpectedByte;
    }

    fn regionDone(a: *Assembler) Error!void {
        a.phase = if (a.o.framing == .bare) .between else .region_end;
    }

    fn callOpen(a: *Assembler) Error!void {
        if (a.calls.items.len >= a.o.max_calls) return error.TooManyCalls;
        a.call_bytes = 1;
        a.have_name = false;
        a.have_args = false;
        a.phase = .call_key_first;
    }

    fn callDone(a: *Assembler) Error!void {
        if (!a.have_name) return error.MissingName;
        if (!a.have_args) return error.MissingArguments;
        try a.calls.ensureUnusedCapacity(a.gpa, 1);
        const name = try a.name.toOwnedSlice(a.gpa);
        const args = a.args.toOwnedSlice(a.gpa) catch |e| {
            a.gpa.free(name);
            return e;
        };
        a.calls.appendAssumeCapacity(.{ .name = name, .arguments = args });
        a.call_bytes = 0;
        if (a.in_list) a.phase = .list_after else try a.regionDone();
    }

    /// Keeps at most 16 decoded key bytes: a key cut there is too long to be `name` or `arguments` anyway.
    fn keyByte(a: *Assembler, b: u8) Error!void {
        const o = try a.str.byte(b);
        var buf: [4]u8 = undefined;
        const n: usize = switch (o) {
            .none => return,
            .raw => |r| blk: {
                buf[0] = r;
                break :blk 1;
            },
            .char => |cp| std.unicode.utf8Encode(cp, &buf) catch unreachable,
            .done => {
                const k = a.key[0..a.key_len];
                a.field = .other;
                if (std.mem.eql(u8, k, "name")) a.field = .name;
                if (std.mem.eql(u8, k, "arguments")) a.field = .arguments;
                const again = if (a.field == .name) a.have_name else a.field == .arguments and a.have_args;
                if (again) return error.DuplicateKey;
                a.phase = .call_colon;
                return;
            },
        };
        if (a.key_len + n > a.key.len) return;
        @memcpy(a.key[a.key_len..][0..n], buf[0..n]);
        a.key_len += @intCast(n);
    }

    fn nameByte(a: *Assembler, b: u8) Error!void {
        const o = try a.str.byte(b);
        switch (o) {
            .done => {
                if (a.name.items.len == 0) return error.EmptyName;
                a.have_name = true;
                a.phase = .call_after;
                return;
            },
            .char => |cp| if (cp < 0x20 or cp == 0x7F) return error.BadName,
            .raw => |r| if (r == 0x7F) return error.BadName,
            .none => return,
        }
        const add: usize = switch (o) {
            .char => |cp| std.unicode.utf8CodepointSequenceLength(cp) catch unreachable,
            else => 1,
        };
        if (a.name.items.len + add > a.o.max_name_bytes) return error.NameTooLong;
        try a.keep(add);
        _ = try lex.decodeInto(a.gpa, &a.name, o);
    }

    fn beginValue(a: *Assembler) void {
        a.v = .value;
        a.depth = 0;
    }

    fn push(a: *Assembler, c: u8) Error!void {
        if (a.depth >= a.o.max_depth) return error.DepthExceeded;
        a.stack[a.depth] = c;
        a.depth += 1;
    }

    fn valueDone(a: *Assembler) void {
        if (a.depth > 0) {
            a.v = .after;
            return;
        }
        if (a.capturing) {
            a.capturing = false;
            a.have_args = true;
        }
        a.phase = .call_after;
    }

    fn valueByte(a: *Assembler, b: u8) Error!bool {
        const space = lex.isSpace(b);
        switch (a.v) {
            .value, .arr_first => if (!space) {
                if (b == ']' and a.v == .arr_first) {
                    a.depth -= 1;
                    a.valueDone();
                    return false;
                }
                switch (b) {
                    '{' => {
                        try a.push('{');
                        a.v = .obj_first;
                    },
                    '[' => {
                        try a.push('[');
                        a.v = .arr_first;
                    },
                    '"' => {
                        a.str = .{};
                        a.v = .string;
                    },
                    '-', '0'...'9' => {
                        a.num = .{};
                        _ = try a.num.byte(b);
                        a.v = .number;
                    },
                    't', 'f', 'n' => {
                        a.lit = if (b == 't') "true" else if (b == 'f') "false" else "null";
                        a.lit_at = 1;
                        a.v = .literal;
                    },
                    else => return error.UnexpectedByte,
                }
            },
            .obj_first, .obj_key => if (!space) {
                if (b == '"') {
                    a.str = .{};
                    a.v = .key;
                } else if (b == '}' and a.v == .obj_first) {
                    a.depth -= 1;
                    a.valueDone();
                } else return error.UnexpectedByte;
            },
            .colon => if (!space) {
                if (b != ':') return error.UnexpectedByte;
                a.v = .value;
            },
            .after => if (!space) {
                const top = a.stack[a.depth - 1];
                if (b == ',') {
                    a.v = if (top == '{') .obj_key else .value;
                } else if ((b == '}' and top == '{') or (b == ']' and top == '[')) {
                    a.depth -= 1;
                    a.valueDone();
                } else return error.UnexpectedByte;
            },
            .string, .key => if (try a.str.byte(b) == .done) {
                if (a.v == .key) a.v = .colon else a.valueDone();
            },
            .number => if (!try a.num.byte(b)) {
                a.valueDone();
                return true;
            },
            .literal => {
                if (b != a.lit[a.lit_at]) return error.BadLiteral;
                a.lit_at += 1;
                if (a.lit_at == a.lit.len) a.valueDone();
            },
        }
        return false;
    }
};

test "one call in two framings" {
    const gpa = std.testing.allocator;
    var a = try Assembler.init(gpa, .{});
    defer a.deinit();
    try a.feed(" {\"name\":\"f\",\"arguments\":{\"x\": [1, 2.5e-3, true, null]}}\n");
    try a.finish();
    try std.testing.expectEqualStrings("{\"x\": [1, 2.5e-3, true, null]}", a.calls.items[0].arguments);
    var t = try Assembler.init(gpa, .{ .framing = .{ .tagged = .{ .open = "<call>", .close = "</call>" } } });
    defer t.deinit();
    try t.feed("hi <ca<call> {\"arguments\":{},\"name\":\"g\"} </call> <c");
    try t.finish();
    try std.testing.expectEqualStrings("g", t.calls.items[0].name);
    try std.testing.expectEqualStrings("hi <ca <c", t.text.items);
}
