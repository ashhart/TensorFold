//! Preflight-first commitKeep staging shared by Model.commitKeep and host caller-boundary regressions.
const owner_life = @import("owner_lifecycle.zig");

/// What Model.commitKeep encodes after staging: kept row count, whether rows are 0..n-1, and 3-tap history sources.
pub const Plan = struct { keep_len: u32, contiguous: bool, hist_src: [3]u32 };

/// Refuses rows the last verify cannot hold before admission or any staging write, then stages steps and keep rows.
pub fn stage(m: anytype, accepted_rows: []const u32) !Plan {
    if (accepted_rows.len == 0) return error.EmptyPrompt;
    if (accepted_rows.len > m.verify_rows) return error.BatchTooLarge;
    for (accepted_rows[1..], accepted_rows[0 .. accepted_rows.len - 1]) |r, prev| {
        if (r <= prev) return error.BadKeepRows;
    }
    const last = accepted_rows[accepted_rows.len - 1];
    if (last >= m.verify_rows) return error.BadKeepRows;
    if (@as(usize, m.pos) + last + 1 > m.max_context) return error.ContextLengthExceeded;
    try owner_life.admitStaging(m);

    const keep_len: u32 = @intCast(accepted_rows.len);
    var contiguous = true;
    const step_dst = m.scan_steps_buf.slice(u32, keep_len);
    const keep_dst = m.keep_rows_buf.slice(u32, keep_len);
    for (accepted_rows, 0..) |r, i| {
        step_dst[i] = r;
        keep_dst[i] = r;
        if (r != i) contiguous = false;
    }
    return .{ .keep_len = keep_len, .contiguous = contiguous, .hist_src = .{
        if (keep_len >= 3) 3 + accepted_rows[keep_len - 3] else if (keep_len == 2) 2 else 1,
        if (keep_len >= 2) 3 + accepted_rows[keep_len - 2] else 2,
        3 + accepted_rows[keep_len - 1],
    } };
}

test {
    _ = @import("commit_keep_stage_test.zig");
}
