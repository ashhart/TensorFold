//! Logical capacities of the owner's MoE work regions, independent of their backing allocation.
const std = @import("std");

pub const max_rows: u32 = 4096;
pub const max_slots: u32 = 24576;

pub const Capacity = struct {
    act_bytes: usize,
    eout_bytes: usize,

    pub fn step(s: Capacity, c: anytype) u32 {
        const act_row = @as(usize, c.picks) * c.width * 2;
        const eout_row = @as(usize, c.picks) * @max(@as(usize, c.width) * 2, @as(usize, c.hidden)) * 2;
        if (act_row == 0 or eout_row == 0) return 0;
        return @intCast(@min(max_rows, @min(max_slots / c.picks, @min(s.act_bytes / act_row, s.eout_bytes / eout_row))));
    }

    pub fn check(s: Capacity, c: anytype) !void {
        if (c.rows == 0 or c.rows > s.step(c)) return error.MoeScratchTooSmall;
    }
};
