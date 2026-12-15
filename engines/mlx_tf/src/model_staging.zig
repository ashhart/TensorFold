//! Chain staging for Model.forwardCommitChain: admission, bounds, then the token/position/slot/length/window/step rows.
const owner_life = @import("owner_lifecycle.zig");

/// Writes one chain's staging rows and returns the row count; any refusal returns before the first staging write.
pub fn stageChain(m: anytype, tokens: []const u32) !u32 {
    if (tokens.len == 0) return error.EmptyPrompt;
    if (tokens.len > m.max_rows) return error.BatchTooLarge;
    const rows: u32 = @intCast(tokens.len);
    if (@as(usize, m.pos) + rows > m.max_context) return error.ContextLengthExceeded;
    try owner_life.admitStaging(m);

    const tok_dst = m.tokens_buf.slice(u32, rows);
    const pos_dst = m.positions_buf.slice(u32, rows);
    const slot_dst = m.kv_slots_buf.slice(u32, rows);
    const seq_dst = m.seq_lens_buf.slice(u32, rows);
    const win_dst = m.conv_windows_buf.slice([4]u32, rows);
    const step_dst = m.scan_steps_buf.slice(u32, rows);
    for (0..rows) |r| {
        const ur: u32 = @intCast(r);
        tok_dst[r] = tokens[r];
        pos_dst[r] = m.pos + ur;
        slot_dst[r] = m.pos + ur;
        seq_dst[r] = m.pos + ur + 1;
        win_dst[r] = .{ ur, ur + 1, ur + 2, ur + 3 };
        step_dst[r] = ur;
    }
    return rows;
}
