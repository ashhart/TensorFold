//! TF_CUDA_PREFILL_D512_OSPLIT's planner: which MLA chunk launches take tf_mla_chunks_osplit_r32's 32-head tiles.
const std = @import("std");

pub const symbol: [:0]const u8 = "tf_mla_chunks_osplit_r32";
/// Heads a block: two 16-head mma tiles, so every warp has a score tile where r16 leaves four idle.
pub const heads_tile = 32;
/// Rows below this (a decode step) keep the 16-head tiles.
pub const min_rows = 2;

/// common/mla_osplit.cuh's osplit_smem(): q's and two 32-key tiles' latent, p, the row reductions.
pub fn smem() u32 {
    return (heads_tile * 512 + 2 * 32 * 512 + heads_tile * 32) * 2 + (heads_tile * 4 + 2 * heads_tile) * 4;
}

/// The SMs the switch is qualified for: Blackwell's sm_120 and GB10's sm_121, 99 KiB a block.
pub fn device(capability: u32) bool {
    return capability == 120 or capability == 121;
}

pub const Form = enum { r16, osplit };

/// A launch's form: the 32-head tiles when loaded (switch on, matching device) for a prompt of 32 heads or more.
pub fn plan(loaded: bool, rows: usize, heads: usize) Form {
    return if (loaded and rows >= min_rows and heads >= heads_tile) .osplit else .r16;
}

/// Blocks a launch takes: rows by head tiles by chunks.
pub fn grid(form: Form, rows: usize, heads: usize, nch: usize) [3]u32 {
    const hb: usize = if (form == .osplit) heads_tile else 16;
    return .{ @intCast(rows), @intCast((heads + hb - 1) / hb), @intCast(nch) };
}

test "d512 osplit plan: shared bytes fit sm_120 and sm_121's 101,376 a block, as the kernel's static_assert holds" {
    try std.testing.expectEqual(@as(u32, 101120), smem());
    try std.testing.expect(smem() <= 101376);
    try std.testing.expect(smem() > 93568); // more than r16's wide_smem<16, 64>(): the latent alone, at twice the heads
}

test "d512 osplit plan: off, a decode row or fewer than 32 heads keep r16; the grid halves the head tiles" {
    try std.testing.expectEqual(Form.r16, plan(false, 4096, 128));
    try std.testing.expectEqual(Form.r16, plan(true, 1, 128));
    try std.testing.expectEqual(Form.r16, plan(true, 4096, 31));
    try std.testing.expectEqual(Form.osplit, plan(true, 2, 32));
    try std.testing.expectEqual(Form.osplit, plan(true, 65536, 48));
    try std.testing.expectEqual([3]u32{ 4096, 4, 17 }, grid(.osplit, 4096, 128, 17));
    try std.testing.expectEqual([3]u32{ 4096, 8, 17 }, grid(.r16, 4096, 128, 17));
    try std.testing.expectEqual([3]u32{ 7, 2, 1 }, grid(.osplit, 7, 48, 1));
    for ([_]u32{ 70, 75, 80, 86, 89, 90, 100, 103, 110, 122 }) |sm| try std.testing.expect(!device(sm));
    try std.testing.expect(device(120) and device(121));
}
