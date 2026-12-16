//! Parallel-V bit-exact GDN prefill chain (fn_gdn_chain_v8, TF_FLASHNEXT_GDN_VSPLIT=1, grid 32x8, TPR=2, 0 ULP).
const std = @import("std");

pub const nk: usize = 16;
pub const nv: usize = 32;
pub const dk: usize = 128;
pub const dv: usize = 128;
pub const v_splits: usize = 8;
pub const rows_per_blk: usize = dv / v_splits;
pub const steps: usize = 16;
pub const tpr: usize = 2;
pub const threads: u32 = @intCast(rows_per_blk * tpr);
pub const row_bytes: usize = 1104;
pub const stage_bytes: usize = steps * row_bytes;
pub const smem_bytes: u32 = @intCast(2 * stage_bytes);
pub const symbol: [:0]const u8 = "fn_gdn_chain_v8";
pub const env_flag: [:0]const u8 = "TF_FLASHNEXT_GDN_VSPLIT";

/// True when `raw` enables the vsplit GDN chain ("1"); default false.
pub fn enabled(raw: ?[]const u8) bool {
    const s = raw orelse return false;
    return std.mem.eql(u8, std.mem.trim(u8, s, " \t\r\n"), "1");
}

/// Launch grid for `fn_gdn_chain_v8`: (NV=32, V_SPLITS=8, 1) = 256 blocks.
pub fn grid() [3]u32 {
    return .{ @intCast(nv), @intCast(v_splits), 1 };
}
