//! Pre-indexed `<` and `[` special-token matcher for Mistral Tekken v15.
const std = @import("std");
const tekken = @import("tekken.zig");
const Special = tekken.Special;

pub const Match = struct {
    at: usize,
    special: Special,
};

const simd_lanes = 16;
const SimdVec = @Vector(simd_lanes, u8);

fn scanLtOrLb(text: []const u8, start: usize) ?usize {
    var i = start;
    while (text.len - i >= simd_lanes) {
        const blk: SimdVec = text[i..][0..simd_lanes].*;
        const hit = (blk == @as(SimdVec, @splat('<'))) | (blk == @as(SimdVec, @splat('[')));
        const bits: u16 = @bitCast(hit);
        if (bits != 0) return i + @ctz(bits);
        i += simd_lanes;
    }
    while (i < text.len) : (i += 1) {
        if (text[i] == '<' or text[i] == '[') return i;
    }
    return null;
}

pub const Index = struct {
    lt: []Special = &.{},
    lb: []Special = &.{},
    lt_second_mask: [4]u64 = .{ 0, 0, 0, 0 },
    lb_second_mask: [4]u64 = .{ 0, 0, 0, 0 },
    lt_has_len1: bool = false,
    lb_has_len1: bool = false,

    pub fn build(arena: std.mem.Allocator, _: std.mem.Allocator, named: []const Special) !Index {
        var lt_count: usize = 0;
        var lb_count: usize = 0;
        var lt_mask: [4]u64 = .{ 0, 0, 0, 0 };
        var lb_mask: [4]u64 = .{ 0, 0, 0, 0 };
        var lt_len1 = false;
        var lb_len1 = false;
        for (named) |sp| {
            if (sp.str.len == 0) continue;
            if (sp.str[0] == '<') {
                lt_count += 1;
                if (sp.str.len == 1) lt_len1 = true else setBit(&lt_mask, sp.str[1]);
            } else if (sp.str[0] == '[') {
                lb_count += 1;
                if (sp.str.len == 1) lb_len1 = true else setBit(&lb_mask, sp.str[1]);
            }
        }
        const lt_out: []Special = if (lt_count > 0) try arena.alloc(Special, lt_count) else &.{};
        const lb_out: []Special = if (lb_count > 0) try arena.alloc(Special, lb_count) else &.{};
        var lt_i: usize = 0;
        var lb_i: usize = 0;
        for (named) |sp| {
            if (sp.str.len == 0) continue;
            if (sp.str[0] == '<') {
                lt_out[lt_i] = sp;
                lt_i += 1;
            } else if (sp.str[0] == '[') {
                lb_out[lb_i] = sp;
                lb_i += 1;
            }
        }
        return .{
            .lt = lt_out,
            .lb = lb_out,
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
        if (!has_lt and !has_lb) return null;
        var scan = start;
        while (scan < text.len) {
            const found = if (has_lt and has_lb)
                scanLtOrLb(text, scan)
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
