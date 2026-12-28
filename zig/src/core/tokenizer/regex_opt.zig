//! Compile-time jump threading, ASCII start-set analysis, and VM execution for the tokenizer regex engine.
const std = @import("std");
const unicode = @import("unicode.zig");

/// ASCII bytes `0..127` that may begin a match from a VM instruction; `any_start` disables pruning.
pub const StartInfo = struct {
    ascii: [2]u64 = .{ 0, 0 },
    any_start: bool = false,

    pub inline fn allowsAscii(self: StartInfo, b: u8) bool {
        if (self.any_start) return true;
        return ((self.ascii[b >> 6] >> @intCast(b & 63)) & 1) != 0;
    }

    pub inline fn hasAscii(self: StartInfo, b: u8) bool {
        return ((self.ascii[b >> 6] >> @intCast(b & 63)) & 1) != 0;
    }

    fn merge(self: *StartInfo, other: StartInfo) bool {
        const a0 = self.ascii[0] | other.ascii[0];
        const a1 = self.ascii[1] | other.ascii[1];
        const any = self.any_start or other.any_start;
        const changed = a0 != self.ascii[0] or a1 != self.ascii[1] or any != self.any_start;
        self.ascii = .{ a0, a1 };
        self.any_start = any;
        return changed;
    }
};

fn resolveJump(prog: anytype, start_pc: u32) u32 {
    var pc = start_pc;
    var steps: usize = 0;
    while (steps < prog.len) : (steps += 1) {
        switch (prog[pc]) {
            .jump => |to| pc = to,
            else => return pc,
        }
    }
    return pc;
}

/// Flattens jump chains and computes conservative ASCII start masks for every VM instruction.
pub fn analyze(a: std.mem.Allocator, prog: anytype, classes: anytype) ![]const StartInfo {
    for (prog) |*inst| {
        switch (inst.*) {
            .jump => |*to| to.* = resolveJump(prog, to.*),
            .split => |*to| {
                to[0] = resolveJump(prog, to[0]);
                to[1] = resolveJump(prog, to[1]);
            },
            .look => |*look| look.next = resolveJump(prog, look.next),
            else => {},
        }
    }

    const all_ascii_no_nl: [2]u64 = .{
        ~(@as(u64, 1) << '\n'),
        std.math.maxInt(u64),
    };
    const info = try a.alloc(StartInfo, prog.len);
    @memset(info, .{});

    var changed = true;
    while (changed) {
        changed = false;
        var pc = prog.len;
        while (pc > 0) {
            pc -= 1;
            var next_info: StartInfo = .{};
            switch (prog[pc]) {
                .char => |cp| if (cp < 128) {
                    next_info.ascii[cp >> 6] |= @as(u64, 1) << @intCast(cp & 63);
                },
                .class => |idx| next_info.ascii = classes[idx].ascii,
                .class_run => |rc| {
                    next_info.ascii = classes[rc.class].ascii;
                    if (rc.min == 0 and pc + 1 < prog.len) _ = next_info.merge(info[pc + 1]);
                },
                .any => next_info.ascii = all_ascii_no_nl,
                .jump => |to| next_info = info[to],
                .split => |to| {
                    _ = next_info.merge(info[to[0]]);
                    _ = next_info.merge(info[to[1]]);
                },
                .look => |look| {
                    if (look.atomic) {
                        if (pc + 1 < prog.len) _ = next_info.merge(info[pc + 1]);
                        if (next_info.any_start) _ = next_info.merge(info[look.next]);
                    } else {
                        next_info.any_start = true;
                    }
                },
                .anchor, .done => next_info.any_start = true,
            }
            if (info[pc].merge(next_info)) changed = true;
        }
    }
    return info;
}

/// The backtrack frames a search over `bytes` of text may hold: a fixed part and a few for each byte, as its budget is.
pub fn maxFrames(bytes: usize) usize {
    return (1 << 16) +| 4 *| bytes;
}

/// Runs the backtracking VM from `(pc, pos)` using a 64-frame stack buffer before spilling to `m.stack`.
pub fn runVm(m: anytype, re: anytype, s: []const u8, pc: u32, pos: usize) !?usize {
    const Frame = @TypeOf(m.stack.items[0]);
    const base = m.stack.items.len;
    defer m.stack.shrinkRetainingCapacity(base);
    var inline_buf: [64]Frame = undefined;
    var inline_len: usize = 1;
    inline_buf[0] = .{ .pc = pc, .pos = pos };
    while (m.stack.items.len > base or inline_len > 0) {
        var f = if (m.stack.items.len > base) m.stack.pop().? else blk: {
            inline_len -= 1;
            break :blk inline_buf[inline_len];
        };
        while (true) {
            if (m.left == 0) return error.RegexBudget;
            m.left -= 1;
            switch (re.prog[f.pc]) {
                .char => |want| {
                    if (f.pos >= s.len) break;
                    if (want < 128) {
                        if (s[f.pos] != @as(u8, @intCast(want))) break;
                        f.pos += 1;
                    } else {
                        const d = unicode.decodeAt(s, f.pos);
                        if (d.cp != want) break;
                        f.pos += d.len;
                    }
                    f.pc += 1;
                },
                .class => |index| {
                    if (f.pos >= s.len) break;
                    const b = s[f.pos];
                    if (b < 128) {
                        if (!re.classes[index].hasAscii(b)) break;
                        f.pos += 1;
                    } else {
                        const d = unicode.decodeAt(s, f.pos);
                        if (!re.classes[index].slow(d.cp)) break;
                        f.pos += d.len;
                    }
                    f.pc += 1;
                },
                .class_run => |rc| {
                    const class = &re.classes[rc.class];
                    const a0 = class.ascii[0];
                    const a1 = class.ascii[1];
                    var matched: usize = 0;
                    while (f.pos < s.len) {
                        const b = s[f.pos];
                        if (b < 128) {
                            if (((if (b < 64) a0 else a1) >> @intCast(b & 63)) & 1 == 0) break;
                            f.pos += 1;
                        } else {
                            const d = unicode.decodeAt(s, f.pos);
                            if (!class.slow(d.cp)) break;
                            f.pos += d.len;
                        }
                        matched += 1;
                    }
                    if (matched > 0) {
                        if (m.left < matched) return error.RegexBudget;
                        m.left -= matched;
                    }
                    if (matched < rc.min) break;
                    f.pc += 1;
                },
                .any => {
                    if (f.pos >= s.len or s[f.pos] == '\n') break;
                    const b = s[f.pos];
                    f.pos += if (b < 128) 1 else unicode.decodeAt(s, f.pos).len;
                    f.pc += 1;
                },
                .split => |to| {
                    if (f.pos < s.len) {
                        const b = s[f.pos];
                        if (b < 128) {
                            const ok0 = re.start[to[0]].allowsAscii(b);
                            const ok1 = re.start[to[1]].allowsAscii(b);
                            if (!ok0) {
                                if (!ok1) break;
                                f.pc = to[1];
                                continue;
                            }
                            if (!ok1) {
                                f.pc = to[0];
                                continue;
                            }
                        }
                    }
                    if (inline_len < inline_buf.len and m.stack.items.len == base) {
                        inline_buf[inline_len] = .{ .pc = to[1], .pos = f.pos };
                        inline_len += 1;
                    } else {
                        if (m.stack.items.len >= maxFrames(s.len)) return error.RegexBudget;
                        try m.stack.append(m.a, .{ .pc = to[1], .pos = f.pos });
                    }
                    f.pc = to[0];
                },
                .jump => |to| f.pc = to,
                .look => |look| {
                    const end = try runVm(m, re, s, f.pc + 1, f.pos);
                    if ((end != null) == look.negate) break;
                    if (look.atomic) f.pos = end.?;
                    f.pc = look.next;
                },
                .anchor => |at| {
                    if (!switch (at) {
                        .text_start => f.pos == 0,
                        .text_end => f.pos == s.len,
                        .line_end => f.pos == s.len or s[f.pos] == '\n',
                        .search_start => f.pos == m.from,
                    }) break;
                    f.pc += 1;
                },
                .done => return f.pos,
            }
        }
    }
    return null;
}
