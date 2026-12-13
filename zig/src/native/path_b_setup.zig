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

/// TF_Q27_PATH_B (bit 0 reuses block 0's one-row GDN projections by token, bit 1 drafts from history) and its audit.
pub fn prepare(h: anytype, paired: bool, mtp_on: bool, o: anytype, copies_set: bool) !bool {
    comptime platform.environment.registered("TF_Q27_PATH_B");
    const mode = try platform.environment.read(u32, "TF_Q27_PATH_B", 0);
    if (mode > 3) return error.BadPathBMode;
    comptime platform.environment.registered("TF_Q27_PATH_AUDIT");
    const audit = try platform.environment.read(bool, "TF_Q27_PATH_AUDIT", false);
    comptime platform.environment.registered("TF_Q27_PATH_SHARE");
    const requested_share = try platform.environment.read(u32, "TF_Q27_PATH_SHARE", 0);
    if (requested_share > 64 or requested_share != 0 and mode & 2 == 0) return error.BadPathBShare;
    if (mode == 0 and !audit) return false;
    try target(h, paired, mtp_on);
    // --myelin may swap a projection's kernel mid-run: a reused projection would keep the old kernel's bits
    if (mode & 1 != 0 and o.myelin.on) return error.UnsupportedPathBTarget;
    // history drafts ride the copy rows: refused rather than ignored when drafts or copies are off
    if (mode & 2 != 0 and (!o.drafts or copies_set and !h.back.copies)) return error.PathBNeedsCopies;
    share = requested_share;
    try h.runner.enablePath(mode & 1 != 0, audit);
    if (mode & 2 != 0) h.back.copies = true;
    return mode & 2 != 0;
}

/// TF_Q27_PATH_SHARE, read once at startup: the match that keeps a minority's shared copy (0 never keeps it).
var share: u32 = 0;

/// Hands the lane host the history proposer that TF_Q27_PATH_B bit 1 asked for.
pub fn attach(h: anytype) void {
    const path = @import("path_b_proposer.zig");
    h.host.proposers = .{ .ctx = &share, .make = path.make, .free = path.free };
}
