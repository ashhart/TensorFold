//! Volta (sm_70) Qwen3.5 serving mode and geometry admission checks.
const std = @import("std");
const cuda = @import("cuda");
const geometry = @import("cuda_geometry.zig");
const sm110 = @import("cuda_sm110_modes.zig");

pub const Modes = sm110.Modes;
pub const current = sm110.current;

/// Dense MLX affine 4-bit/group-64 Qwen3.5 geometry qualified on sm_70.
pub fn admitsGeometry(g: geometry.Geometry) bool {
    if (g.moe() or g.exl3 or g.exlr8 or g.tfq3 or g.tfq5 or g.fitq or g.bf16 or g.kinds.modelopt or g.kinds.ct) return false;
    if (g.rope != .plain or g.pocket != 0 or g.loop != null) return false;
    return !g.bits.mixed(g.layers);
}

/// sm_70's projections and attention probabilities pass through row-scaled FP16, so Qwen serves there only on opt-in.
pub fn checkMath(sm: u32, fp16: bool) !void {
    if (sm == 70 and !fp16) return error.QwenSm70Fp16NotOptedIn;
}

/// TF_CUDA_VOLTA_FP16: 0 (default) refuses sm_70 serving, 1 accepts its FP16 target math.
pub fn optedIn() !bool {
    return @import("sys").environment.read(bool, "TF_CUDA_VOLTA_FP16", false);
}

pub fn checkDevice(ctx: *const cuda.Context, now: Modes) !void {
    if (try ctx.capability() != 70) return;
    try check(70, now);
}

pub fn check(sm: u32, modes: Modes) !void {
    if (sm != 70) return;
    if (modes.slide) return error.QwenSm70SlideUnqualified;
    if (modes.dspine) return error.QwenSm70DspineUnqualified;
    if (count(modes.dspine_window)) return error.QwenSm70DspineWindowUnqualified;
    if (modes.kv8) return error.QwenSm70Fp8KvUnqualified;
    if (modes.prompt_int8) return error.QwenSm70Int8PromptUnqualified;
    if (modes.rope_yarn) return error.QwenSm70RopeYarnUnqualified;
    if (count(modes.kv_pages)) return error.QwenSm70KvPagesUnqualified;
    if (one(modes.kv_pages_all)) return error.QwenSm70KvPagesAllUnqualified;
    if (count(modes.kv_share)) return error.QwenSm70KvShareUnqualified;
    if (one(modes.request_starts)) return error.QwenSm70RequestStartsUnqualified;
    if (modes.kv_page_test != null) return error.QwenSm70KvPageTestUnqualified;
    if (one(modes.keep_late)) return error.QwenSm70KeepLateUnqualified;
    if (modes.no_trees != null) return error.QwenSm70NoTreesUnqualified;
    if (modes.draft_nodes != null) return error.QwenSm70DraftNodesUnqualified;
}

fn count(raw: ?[]const u8) bool {
    const v = raw orelse return false;
    return (std.fmt.parseInt(usize, v, 10) catch return true) != 0;
}

fn one(raw: ?[]const u8) bool {
    return std.mem.eql(u8, raw orelse return false, "1");
}

pub fn explain(err: anyerror) ?[]const u8 {
    return switch (err) {
        error.QwenSm70Fp16NotOptedIn => "sm_70 rounds Qwen activations and attention probabilities to FP16, " ++
            "so its tokens can differ from other GPUs; set TF_CUDA_VOLTA_FP16=1 to accept that",
        error.Sm70ProductDrafter => "sm_70 product: --drafter must point to a DFlash2 checkpoint",
        error.QwenSm70DrafterConfigUnreadable => "sm_70 product: could not read or parse --drafter config.json",
        error.QwenSm70FatbinsMissing => "sm_70 fatbins missing: rebuild with -Dgpu=sm_70 and CUDA 12.x",
        error.QwenSm70MultiGpuUnqualified => "multi-GPU --tp and --rank are not supported for Qwen on sm_70; serve on one GPU",
        error.QwenSm70VisionUnqualified => "--vision is not supported for Qwen on sm_70; serve text without --vision",
        error.QwenSm70FullPrecisionUnqualified => "--precision full is not supported for Qwen on sm_70; use checkpoint precision",
        error.QwenSm70MtpUnqualified => "--mtp-drafts is not supported for Qwen on sm_70; serve plain or with DFlash2",
        error.QwenSm70GeometryUnqualified => "sm_70 supports dense Qwen3.5 MLX affine 4-bit/group-64 checkpoints only",
        error.QwenSm70SlideUnqualified => "--slide is not supported for Qwen on sm_70; omit it",
        error.QwenSm70DspineUnqualified => "DSpine --drafter is not supported for Qwen on sm_70; use DFlash2 or plain decoding",
        error.QwenSm70DspineWindowUnqualified => "TF_DSPINE_WINDOW is not supported for Qwen on sm_70; unset it",
        error.QwenSm70Fp8KvUnqualified => "--kv-cache fp8 is not supported on sm_70; use bf16",
        error.QwenSm70Int8PromptUnqualified => "--prompt-precision int8 is not supported on sm_70; use bf16",
        error.QwenSm70RopeYarnUnqualified => "--rope-yarn is not qualified for Qwen on sm_70; omit it",
        error.QwenSm70KvPagesUnqualified => "TF_QWEN_KV_PAGES is not qualified for Qwen on sm_70; unset it or use 0",
        error.QwenSm70KvPagesAllUnqualified => "TF_QWEN_KV_PAGES_ALL=1 is not qualified for Qwen on sm_70; unset it",
        error.QwenSm70KvShareUnqualified => "TF_QWEN_KV_SHARE is not qualified for Qwen on sm_70; unset it or use 0",
        error.QwenSm70RequestStartsUnqualified => "TF_QWEN_REQUEST_STARTS=1 is not qualified for Qwen on sm_70; unset it",
        error.QwenSm70KvPageTestUnqualified => "TF_QWEN_KV_PAGE_TEST is not qualified for Qwen on sm_70; unset it",
        error.QwenSm70KeepLateUnqualified => "TF_QWEN_KEEP_LATE=1 is not qualified for Qwen on sm_70; unset it",
        error.QwenSm70NoTreesUnqualified => "TF_NO_TREES is not qualified for Qwen on sm_70; unset it",
        error.QwenSm70DraftNodesUnqualified => "TF_DRAFT_NODES is not qualified for Qwen on sm_70; unset it",
        else => null,
    };
}

test "SM70 refuses an EXLR8 manifest over an otherwise affine-4 layout" {
    var g: geometry.Geometry = .{
        .hidden = 2048,
        .intermediate = 6144,
        .layers = 24,
        .vocab = 248320,
        .k_heads = 16,
        .v_heads = 16,
        .q_heads = 8,
        .kv_heads = 2,
        .eps = 1e-6,
        .tied = true,
        .context = 262144,
        .linear = @splat(false),
    };
    try std.testing.expect(admitsGeometry(g));
    g.exlr8 = true; // Geometry.read detects the manifest separately from the affine quantization table.
    try std.testing.expect(!admitsGeometry(g));
}

test "SM70 accepts default BF16 modes and refuses unqualified options with explanations" {
    try check(70, .{});
    try check(70, .{ .kv_pages = "0", .kv_share = "0", .kv_pages_all = "0", .request_starts = "0", .keep_late = "0" });
    try check(86, .{ .kv8 = true, .prompt_int8 = true, .kv_pages = "256", .keep_late = "1" });
    const cases = [_]struct { modes: Modes, err: anyerror }{
        .{ .modes = .{ .slide = true }, .err = error.QwenSm70SlideUnqualified },
        .{ .modes = .{ .dspine = true }, .err = error.QwenSm70DspineUnqualified },
        .{ .modes = .{ .kv8 = true }, .err = error.QwenSm70Fp8KvUnqualified },
        .{ .modes = .{ .prompt_int8 = true }, .err = error.QwenSm70Int8PromptUnqualified },
        .{ .modes = .{ .rope_yarn = true }, .err = error.QwenSm70RopeYarnUnqualified },
        .{ .modes = .{ .kv_pages = "256" }, .err = error.QwenSm70KvPagesUnqualified },
        .{ .modes = .{ .kv_pages_all = "1" }, .err = error.QwenSm70KvPagesAllUnqualified },
        .{ .modes = .{ .kv_share = "32" }, .err = error.QwenSm70KvShareUnqualified },
        .{ .modes = .{ .request_starts = "1" }, .err = error.QwenSm70RequestStartsUnqualified },
        .{ .modes = .{ .kv_page_test = "256" }, .err = error.QwenSm70KvPageTestUnqualified },
        .{ .modes = .{ .keep_late = "1" }, .err = error.QwenSm70KeepLateUnqualified },
        .{ .modes = .{ .no_trees = "1" }, .err = error.QwenSm70NoTreesUnqualified },
        .{ .modes = .{ .draft_nodes = "8" }, .err = error.QwenSm70DraftNodesUnqualified },
    };
    for (cases) |c| {
        try std.testing.expectError(c.err, check(70, c.modes));
        try std.testing.expect(std.mem.indexOf(u8, explain(c.err).?, "sm_70") != null);
        try std.testing.expect(@import("cuda_native_explain.zig").explain(null, c.err) != null);
    }
    for ([_]anyerror{
        error.Sm70ProductDrafter,
        error.QwenSm70DrafterConfigUnreadable,
        error.QwenSm70FatbinsMissing,
        error.QwenSm70MultiGpuUnqualified,
        error.QwenSm70VisionUnqualified,
        error.QwenSm70FullPrecisionUnqualified,
        error.QwenSm70MtpUnqualified,
        error.QwenSm70GeometryUnqualified,
    }) |err| try std.testing.expect(@import("cuda_native_explain.zig").explain(null, err) != null);
}

test "SM70 FP16 target math is refused unless TF_CUDA_VOLTA_FP16=1 opts in, and other GPUs are untouched" {
    try std.testing.expectError(error.QwenSm70Fp16NotOptedIn, checkMath(70, false));
    try checkMath(70, true);
    for ([_]u32{ 80, 86, 89, 110, 120, 121 }) |sm| try checkMath(sm, false);
    const environment = @import("sys").environment;
    try std.testing.expect(!try environment.value(bool, "TF_CUDA_VOLTA_FP16", null, false));
    try std.testing.expect(!try environment.value(bool, "TF_CUDA_VOLTA_FP16", "0", false));
    try std.testing.expect(try environment.value(bool, "TF_CUDA_VOLTA_FP16", "1", false));
    const why = explain(error.QwenSm70Fp16NotOptedIn).?;
    try std.testing.expect(std.mem.indexOf(u8, why, "TF_CUDA_VOLTA_FP16=1") != null);
    try std.testing.expect(@import("cuda_native_explain.zig").explain(null, error.QwenSm70Fp16NotOptedIn) != null);
}
