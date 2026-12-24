//! The CUDA format gate: EXL3 at any world; the release at world 4 (TF_DSV41_RELEASE_PREVIEW=0 refuses it).

const std = @import("std");
const Config = @import("config.zig").Config;
const block = @import("block.zig");
const dk = @import("dsv41_kernels");
const cuda = @import("cuda");
const environment = @import("sys").environment;
const quiet = @import("builtin").is_test;

/// The world a release checkpoint runs at: 72 GiB of weights a rank, so four GB10s (D§6).
pub const release_world = 4;

pub const release_world_problem = "DeepSeek V4.1 CUDA: the release's FP8 and MXFP4 weights run at TF_TP_WORLD=4 " ++
    "(72 GiB a rank); other worlds need the EXL3 pack";

pub const tfq6_world_problem = "DeepSeek V4.1 CUDA: TFQ experts run at TF_TP_WORLD=1 or 3 (each rank holds a " ++
    "128-column share of every expert)";

pub const release_preview_problem = "DeepSeek V4.1 CUDA: TF_DSV41_RELEASE_PREVIEW=0 refuses the " ++
    "release weights; unset it to run them";

/// TF_DSV41_RELEASE_PREVIEW: the release weights run unless it is 0.
pub fn previewEnv() !bool {
    return environment.read(bool, "TF_DSV41_RELEASE_PREVIEW", true);
}

/// The refusal's text for `c` at `world` (`preview`: previewEnv), null when this engine runs it.
pub fn problem(c: *const Config, world: u32, preview: bool) ?[]const u8 {
    if (c.format != .release_fp8) return null;
    if (c.tfq6_moe) return if ((world == 1 or world == 3) and tfq6Cuts(c, world)) null else tfq6_world_problem;
    if (world != release_world) return release_world_problem;
    return if (preview) null else release_preview_problem;
}

/// Every rank's share of the experts' width sits on TFQ's 128-column tiles.
pub fn tfq6Cuts(c: *const Config, world: u32) bool {
    for (0..world) |r| {
        const s = @import("partition.zig").expertShare(c, r, world) catch return false;
        if (s.lo % 128 != 0 or s.len % 128 != 0) return false;
    }
    return world > 0;
}

/// Gate format admission and boot release assets before opening the pack.
pub fn admit(k: *dk.Kernels, ctx: *const cuda.Context, io: std.Io, c: *const Config, rank: u32, world: u32) !void {
    if (problem(c, world, try previewEnv())) |text| {
        if (!quiet) std.log.err("{s}", .{text});
        return error.UnsupportedCheckpoint;
    }
    if (c.format == .release_fp8) try boot(k, ctx, io, c, rank, world);
}

/// A release run's boot on this rank: GB10's block-scaled MMA images (else refused by name), its Engram shards on disk.
pub fn boot(k: *dk.Kernels, ctx: *const cuda.Context, io: std.Io, c: *const Config, rank: u32, world: u32) !void {
    k.loadRelease(ctx) catch |err| {
        if (!quiet) std.log.err("DeepSeek V4.1 CUDA: the release kernels did not load ({t}); they run on sm_121a (GB10)", .{err});
        return err;
    };
    const dir = try environment.path("TF_DSV41_ENGRAM_DIR", (environment.Process{}).get("TF_DSV41_ENGRAM_DIR"));
    @import("engram_boot.zig").checkShards(io, dir, c, rank, world) catch |err| {
        if (!quiet) std.log.err("DeepSeek V4.1 CUDA: TF_DSV41_ENGRAM_DIR must hold rank {d} of {d}'s Engram packs (tf-dsv41-engram-pack): {t}", .{ rank, world, err });
        return err;
    };
}

/// The first EXL3-only knob a release run refuses (null: none is on); TBO's two segments would share the scratch.
pub fn exl3Knob(o: block.Options, l2pf: bool, ex_stacks: bool, forms_inplace: bool) ?[]const u8 {
    if (o.r1) return "TF_DSV41_R1 (or its eight separate knobs)";
    if (o.expert_topp != null and !o.tfq6_moe) return "TF_DSV41_EXPERT_TOPP";
    if (o.pfd != null) return "TF_DSV41_PF_DENSE";
    if (o.gm_v2 != .off) return "TF_DSV41_GM_V2";
    if (o.gm_gu2) return "TF_DSV41_GM_GU2";
    if (o.x3ld_epi) return "TF_DSV41_X3LD_EPI";
    if (o.router_group_rot) return "TF_DSV41_ROUTER_GROUP_ROT";
    if (o.pf_tbo) return "TF_DSV41_PF_TBO";
    if (l2pf) return "TF_DSV41_L2PF";
    if (ex_stacks) return "TF_DSV41_EX_STACKS";
    if (forms_inplace) return "TF_DSV41_FORMS_INPLACE";
    return null;
}

/// Refuse EXL3-only runtime knobs when serving a release checkpoint.
pub fn checkKnobs(c: *const Config, o: block.Options, l2pf: bool, ex_stacks: bool, forms_inplace: bool) !void {
    if (c.format == .release_fp8) if (exl3Knob(o, l2pf, ex_stacks, forms_inplace)) |knob| {
        if (!quiet) std.log.err("DeepSeek V4.1 CUDA: {s} is an EXL3-only setting; unset it for the release checkpoint", .{knob});
        return error.BadKnob;
    };
}

test "the CUDA gate admits EXL3 at any world and the release at world 4 only, refused by name elsewhere" {
    const a = std.testing.allocator;
    const exl3 = try Config.parse(a, @embedFile("fixtures/config.json"));
    for ([_]u32{ 1, 2, 3, 4 }) |w| try std.testing.expect(problem(&exl3, w, false) == null);
    const release = try Config.parse(a, @embedFile("fixtures/flash1017-config.json"));
    try std.testing.expect(problem(&release, 4, true) == null);
    try std.testing.expectEqualStrings(release_preview_problem, problem(&release, 4, false).?);
    for ([_]u32{ 1, 2, 3, 8 }) |w| for ([_]bool{ false, true }) |pv| try std.testing.expectEqualStrings(release_world_problem, problem(&release, w, pv).?);
}

test "the release runs at world 4 with TF_DSV41_RELEASE_PREVIEW unset, and 0 refuses it" {
    const env = @import("sys").env;
    const name = "TF_DSV41_RELEASE_PREVIEW";
    defer _ = env.unsetenv(name);
    const release = try Config.parse(std.testing.allocator, @embedFile("fixtures/flash1017-config.json"));
    _ = env.unsetenv(name);
    try std.testing.expect(problem(&release, release_world, try previewEnv()) == null);
    _ = env.setenv(name, "0", 1);
    try std.testing.expectEqualStrings(release_preview_problem, problem(&release, release_world, try previewEnv()).?);
}

test "a release run names the EXL3-only knob it refuses" {
    try std.testing.expect(exl3Knob(.{}, false, false, false) == null);
    try std.testing.expectEqualStrings("TF_DSV41_R1 (or its eight separate knobs)", exl3Knob(.{ .r1 = true }, false, false, false).?);
    try std.testing.expectEqualStrings("TF_DSV41_EXPERT_TOPP", exl3Knob(.{ .expert_topp = 0.9 }, false, false, false).?);
    try std.testing.expectEqualStrings("TF_DSV41_PF_TBO", exl3Knob(.{ .pf_tbo = true }, false, false, false).?);
    try std.testing.expectEqualStrings("TF_DSV41_L2PF", exl3Knob(.{}, true, false, false).?);
    try std.testing.expectEqualStrings("TF_DSV41_FORMS_INPLACE", exl3Knob(.{}, false, false, true).?);
}
