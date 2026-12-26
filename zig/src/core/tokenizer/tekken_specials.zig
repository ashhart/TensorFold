//! Pre-indexed `<` and `[` special-token matcher for Mistral Tekken v15.
const std = @import("std");
const tekken = @import("tekken.zig");
const Special = tekken.Special;

pub const Match = struct {
    at: usize,
    special: Special,
};

pub const Index = struct {
    lt: []Special = &.{},
    lb: []Special = &.{},
    lt_second_mask: [4]u64 = .{ 0, 0, 0, 0 },
    lb_second_mask: [4]u64 = .{ 0, 0, 0, 0 },
    lt_has_len1: bool = false,
    lb_has_len1: bool = false,

    pub fn build(arena: std.mem.Allocator, scratch: std.mem.Allocator, named: []const Special) !Index {
        var lt_list: std.ArrayList(Special) = .empty;
        defer lt_list.deinit(scratch);
        var lb_list: std.ArrayList(Special) = .empty;
        defer lb_list.deinit(scratch);
        var lt_mask: [4]u64 = .{ 0, 0, 0, 0 };
        var lb_mask: [4]u64 = .{ 0, 0, 0, 0 };
        var lt_len1 = false;
        var lb_len1 = false;
        for (named) |sp| {
            if (sp.str.len == 0) continue;
            if (sp.str[0] == '<') {
                try lt_list.append(scratch, sp);
                if (sp.str.len == 1) lt_len1 = true else setBit(&lt_mask, sp.str[1]);
            } else if (sp.str[0] == '[') {
                try lb_list.append(scratch, sp);
                if (sp.str.len == 1) lb_len1 = true else setBit(&lb_mask, sp.str[1]);
            }
        }
        return .{
            .lt = try arena.dupe(Special, lt_list.items),
            .lb = try arena.dupe(Special, lb_list.items),
            .lt_second_mask = lt_mask,
            .lb_second_mask = lb_mask,
            .lt_has_len1 = lt_len1,
            .lb_has_len1 = lb_len1,
        };
    }

    pub inline fn isEmpty(self: *const Index) bool {
        return self.lt.len == 0 and self.lb.len == 0;
    }

    pub fn findNext(self: *const Index, text: []const u8, start: usize) ?Match {
        const has_lt = self.lt.len > 0;
        const has_lb = self.lb.len > 0;
        var scan = start;
        while (scan < text.len) {
            const found = if (has_lt and has_lb)
                std.mem.indexOfAnyPos(u8, text, scan, "[<")
            else if (has_lt)
                std.mem.indexOfScalarPos(u8, text, scan, '<')
            else
                std.mem.indexOfScalarPos(u8, text, scan, '[');
            scan = found orelse return null;
            const is_lt = text[scan] == '<';
            const has_len1 = if (is_lt) self.lt_has_len1 else self.lb_has_len1;
            const mask = if (is_lt) self.lt_second_mask else self.lb_second_mask;
            if (has_len1 or (scan + 1 < text.len and hasBit(mask, text[scan + 1]))) {
                const list = if (is_lt) self.lt else self.lb;
                for (list) |sp| {
                    if (std.mem.startsWith(u8, text[scan..], sp.str)) {
                        return .{ .at = scan, .special = sp };
                    }
                }
            }
            scan += 1;
        }
        return null;
    }
};

fn setBit(mask: *[4]u64, b: u8) void {
    mask[b >> 6] |= @as(u64, 1) << @intCast(b & 63);
}

inline fn hasBit(mask: [4]u64, b: u8) bool {
    return (mask[b >> 6] & (@as(u64, 1) << @intCast(b & 63))) != 0;
}
