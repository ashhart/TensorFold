//! The Inkling 2 forward's setup on a card, shared by the drivers: the family's own (xpu_open.zig).
const run = @import("inkling2_run");
const e = run.open;

pub const dev = e.dev;
pub const F = e.F;
pub const X = e.X;
pub const S = e.S;
pub const ER = e.ER;
pub const Dsr = e.Dsr;
pub const Bump = e.Bump;

pub const Opened = e.Opened;

/// The drivers' call: `wanted` slots and no kept prompt states.
pub fn open(gpa: @import("std").mem.Allocator, io: @import("std").Io, dir: []const u8, ordinal: ?u32, context: u32, wanted: u32, rows: u32) !*Opened {
    return Opened.open(gpa, io, dir, ordinal, context, wanted, rows, 0, false, null);
}
