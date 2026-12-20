//! A stream's committed target taps over the drafter's window, by position modulo the window.
const kv_grow = @import("kv_grow.zig");
const shared = @import("dflash").tap_ring;

pub const Ring = shared.Ring;
pub const carry = shared.carry;

/// Rows a growing ring takes for `need`: the K/V growth rule, at most the window.
pub fn grownRows(held: u32, need: u32, step: u32, window: u32) u32 {
    return kv_grow.rows(held, need, step, window);
}
