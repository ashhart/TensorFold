//! Path B's exact Qwen 4B decode options, each off by default: unset, serving is unchanged.
const platform = @import("sys");

/// TF_Q27_PATH_ROWS and TF_Q27_PATH_BOUND: one-row qk schedules and top-k span bounds; off the target, refused.
pub fn prepareRows(h: anytype, paired: bool, mtp_on: bool) !void {
    comptime platform.environment.registered("TF_Q27_PATH_ROWS");
    const rows = try platform.environment.read(u32, "TF_Q27_PATH_ROWS", 0);
    if (rows > 3) return error.BadPathBRows;
    comptime platform.environment.registered("TF_Q27_PATH_BOUND");
    const bound = try platform.environment.read(bool, "TF_Q27_PATH_BOUND", false);
    if (rows == 0 and !bound) return;
    try target(h, paired, mtp_on);
    h.back.bound_topk = bound;
    h.model.kernels.single_qk = @intCast(rows);
}

/// The target the options were measured on: the tied-head Qwen 4B on one Mac, with no MTP head or drafter.
pub fn target(h: anytype, paired: bool, mtp_on: bool) !void {
    const c = h.model.config;
    const qwen4b = c.tied_head and c.hidden == 2560 and c.layers == 32 and c.vocab == 248320 and !c.looped and !c.moe();
    if (!qwen4b) return error.UnsupportedPathBTarget;
    if (paired or mtp_on or h.draft != null or h.sn_mtp != null) return error.UnsupportedPathBTarget;
}
