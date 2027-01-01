//! Metadata admission shared by the served boot and the DSpark loader, before device allocation.
const std = @import("std");
const host = @import("dsv41");

const Config = host.config.Config;
const Format = host.config.Format;
const Pack = host.pack.Pack;

fn experimental(c: *const Config) bool {
    const flag = @import("sys").environment.read(bool, "TF_LOCAL_OQH_MTP", false) catch return false;
    return flag and c.mtp_layers == 3 and c.dspark_targets.len == 3 and c.dspark_experts == 128 and c.dspark_topk == 3 and c.dspark_block == 5 and c.hidden == 5120 and c.expert_width == 2304;
}

pub fn checkVision(c: *const Config, enabled: bool) error{VisionOnOqh}!void {
    if (enabled and c.format == .oqh) return error.VisionOnOqh;
}

/// The drafter's shapes a boot can run, FP8 or EXL3; DsparkOnExl3 is the historical refusal name.
pub fn checkDrafts(c: *const Config, enabled: bool) error{ DsparkOnExl3, DsparkOnOqh }!void {
    if (!enabled) return;
    if (c.format == .oqh and !experimental(c)) return error.DsparkOnOqh;
    if (c.mtp_layers == 0) return;
    if (c.dspark_targets.len == 0 or c.dspark_experts == 0) return error.DsparkOnExl3;
    if (c.dspark_block == 0 or c.dspark_block > 16) return error.DsparkOnExl3;
    if (c.dspark_topk == 0 or c.dspark_topk > c.dspark_experts) return error.DsparkOnExl3;
    if (c.dspark_experts % 8 != 0) return error.DsparkOnExl3;
}

/// How `prefix` is stored: a trellis group, or the release's dense FP8; any other storage is refused.
fn storedAs(pack: *const Pack, prefix: []const u8) !Format {
    return switch (try host.projection.trellisGroup(pack, prefix)) {
        .exl3 => .exl3,
        .fp8_block => .release_fp8,
        else => error.UnsupportedProjection,
    };
}

/// How an EXL3 pack stores its drafter: main_proj and every block alike, as trellises or in release formats.
pub fn drafterFormat(pack: *const Pack, c: *const Config) !Format {
    // the release's own checkpoint has one storage; only an EXL3 pack may keep its mtp blocks unconverted
    if (c.format == .oqh) return if (experimental(c)) .oqh else error.DsparkOnOqh;
    if (c.format != .exl3) return c.format;
    var buf: [64]u8 = undefined;
    const stored = try storedAs(pack, try std.fmt.bufPrint(&buf, "mtp.0.{s}", .{host.names.dspark_main_proj}));
    for (0..c.mtp_layers) |i| {
        const probe = try std.fmt.bufPrint(&buf, "mtp.{d}.attn.wq_a", .{i});
        if (try storedAs(pack, probe) != stored) {
            if (!@import("builtin").is_test) std.log.err("dsv41 metal: {s} is not stored as mtp.0.main_proj ({t})", .{ probe, stored });
            return error.MixedDsparkStorage;
        }
    }
    return stored;
}

test "oqh does not pass mixed MTP weights to the release drafter" {
    const c: Config = .{ .format = .oqh };
    try checkDrafts(&c, false);
    try std.testing.expectError(error.DsparkOnOqh, checkDrafts(&c, true));
}

test "oqh vision and drafts refuse unsupported paths before device setup" {
    const c: Config = .{ .format = .oqh, .mtp_layers = 0 };
    try std.testing.expectError(error.VisionOnOqh, checkVision(&c, true));
    try checkVision(&c, false);
    try std.testing.expectError(error.DsparkOnOqh, checkDrafts(&c, true));
    for ([_]Format{ .release_fp8, .exl3 }) |fmt| {
        const other: Config = .{ .format = fmt, .mtp_layers = 0 };
        try checkVision(&other, true);
        try checkDrafts(&other, true);
    }
}

pub fn checkBlock(stored: u32, runtime: u32) !void {
    if (stored != 5 or runtime != 5) return error.UnsupportedDraftConfiguration;
}

test "packed drafts require explicit five-wide blocks at both boundaries" {
    try checkBlock(5, 5);
    for ([_]u32{ 0, 4, 7 }) |n| {
        try std.testing.expectError(error.UnsupportedDraftConfiguration, checkBlock(5, n));
        try std.testing.expectError(error.UnsupportedDraftConfiguration, checkBlock(n, 5));
    }
}
