//! Declarative Metal family table: supported formats, display names and option gates shared across metal.zig.
const std = @import("std");
const api = @import("engine_api");
const tf = @import("tensorfold");
const q27_eng = @import("qwen27_engine.zig");

/// Every checkpoint-wide MLX affine width the per-module readers take (oQ quants): 2-8 bits but 7, groups 32-128.
pub const affine_widths = blk: {
    var out: [18][]const u8 = undefined;
    for ([_]u8{ 2, 3, 4, 5, 6, 8 }, 0..) |bits, i| for ([_]u16{ 32, 64, 128 }, 0..) |group, j| {
        out[3 * i + j] = std.fmt.comptimePrint("mlx-q{d}g{d}", .{ bits, group });
    };
    const done = out;
    break :blk &done;
};

/// Flash Next's: the MLX affine widths, and TFQ3 when the checkpoint holds its .tffpw records (tfq3_files.hasRecords).
pub const flashnext_formats = affine_widths.* ++ [_][]const u8{ @import("flashnext_memory").tfq3_files.format, "exlr8", "bf16", "exl3", "utq" };

/// Qwen3.5 dense: MLX affine widths plus EXL3 checkpoints.
pub const qwen35_formats = affine_widths.* ++ [_][]const u8{"exl3"};

/// Gemma 4's: MLX affine 2-6 or 8 bits in groups of 64, uniform or per module (oQ packs).
pub const gemma4_widths: []const []const u8 = &.{ "mlx-q2g64", "mlx-q3g64", "mlx-q4g64", "mlx-q5g64", "mlx-q6g64", "mlx-q8g64" };

/// Engine dispatch route for a registered Metal `model_type`, preserving `metal.open` gate boundaries.
pub const Route = enum {
    // Pre-CFG speech/audio engines (early HC-Cascade refusal)
    drama,
    zonos,
    // Pre-Qwen4 native engines (early HC-Cascade refusal)
    kimi,
    ling,
    nemochonk,
    muse_glimmer,
    glm_loop,
    // Qwen4 family (paired with dynamic checkpoint matchers)
    qwen4,
    // Post-Qwen4 pre-refusal engines
    qwen3,
    mistral_contrastive,
    hy4,
    // Post-refusal pre-vision engines
    lfm3,
    flashnext,
    glm,
    gemma4,
    uocr,
    // Post-vision engines
    glm_dsa,
    qwen35,
    qwen27_only,
    step5,
    spark25,
    inkling2_loop,
    inkling2_small,
    minimax_m3,
    llama,
    flint,
    ricursive,
    dory,
    lfm2_moe,
    nemotron,
};

/// Capability metadata, dispatch route and pre-load refusal switches for one registered Metal `model_type`.
pub const Entry = struct {
    /// Model identifier from `config.json` (`model_type`).
    model_type: []const u8,
    /// Dispatch route in `metal.open`.
    route: Route,
    /// Quantization formats advertised in `capabilities`.
    formats: []const []const u8,
    /// Default human-readable name for refusal messages when `one_mac` or `refuses_learn` is set.
    name: ?[]const u8 = null,
    /// Override name when the checkpoint resolves to the dense 27B engine (`qwen3_5` -> `"Qwen3.8-27B"`).
    dense_name: ?[]const u8 = null,
    /// Single-Mac family whose `--speed-up` pair startup must be refused before loading weights.
    one_mac: bool = false,
    /// Refuses `--learn` (`nemotron_h*` uses `one_mac` without this; `glm_moe_dsa` sets this without `one_mac`).
    refuses_learn: bool = false,
    /// Accepts `--drafter` (dense non-SenseNova checkpoints also allow `--drafter` via `supportsDrafter`).
    drafter: bool = false,
    /// Accepts `--vision` (`qwen3_5` stays false so non-dense 2B refuses while dense 27B returns in `openQwen27`).
    vision: bool = false,
    /// Accepts `--variant` EXLR8 manifest selection (`supportsVariant` also admits dense checkpoints).
    variant: bool = false,
    /// Supports v3 folded-memory `--slide` alongside legacy learners.
    v3_slide: bool = false,
    /// Supports Qwen `--mtp-drafts` / `--mtp-confidence` when `dense` is true.
    qwen_mtp: bool = false,
    /// Refuses `--recall` before checkpoint load (`qwen4_exp`).
    refuses_recall: bool = false,
    /// Accepts `--loops` in `metal.refusal` (`dory`, `inkling2_loop`).
    loops: bool = false,
};

const glm_flash_formats: []const []const u8 = &.{ "mlx-q4g64", tf.glm.tfq3.format };
const sn_formats: []const []const u8 = &.{ "bf16", "awq", "mlx-q4g64", "mlx-q5g64", "mlx-q6g64", "mlx-q8g64" };
const lfm3_formats: []const []const u8 = &.{ "mlx-q4g32", "mlx-q4g64", "mlx-q6g64", "mlx-q8g64" };
const gemma4_formats: []const []const u8 = &.{
    "mlx-q2g64", "mlx-q3g64", "mlx-q4g64", "mlx-q5g64", "mlx-q6g64", "mlx-q8g64", "exlr8",
};
const spark_formats: []const []const u8 = &.{
    "bf16", "mlx-q2g64", "mlx-q3g64", "mlx-q4g64", "mlx-q5g64", "mlx-q6g64", "mlx-q8g64",
};

pub const entries = [_]Entry{
    .{ .model_type = "kimi_k3", .route = .kimi, .formats = &.{"mxfp4"} },
    .{ .model_type = "kimi_k31", .route = .kimi, .formats = &.{"mxfp4"} },
    .{ .model_type = "bailing_hybrid", .route = .ling, .formats = &.{ "bf16", "fp8-block128", "tfq6", "exl3", "fitq" }, .drafter = true, .vision = true },
    .{ .model_type = "bailing_moe_v3_vl", .route = .ling, .formats = &.{ "bf16", "fp8-block128", "tfq6", "exl3", "fitq" }, .drafter = true, .vision = true },
    .{ .model_type = "llada3_moe", .route = .ling, .formats = &.{ "bf16", "fp8-block128", "tfq6", "exl3", "fitq" }, .drafter = true, .vision = true },
    .{ .model_type = "llada3_moe_vl", .route = .ling, .formats = &.{ "bf16", "fp8-block128", "tfq6", "exl3", "fitq" }, .drafter = true, .vision = true },
    .{ .model_type = "mistral_large5", .route = .nemochonk, .formats = &.{ "mxfp4", "mxfp8", "bf16", "exl3", "fitq" } },
    .{ .model_type = "nemochonk", .route = .nemochonk, .formats = &.{ "mxfp4", "mxfp8", "bf16", "exl3", "fitq" } },
    .{ .model_type = "muse_glimmer", .route = .muse_glimmer, .formats = &.{ "bf16", "exl3" }, .vision = true, .drafter = true },
    .{ .model_type = "muse_glimmer_text", .route = .muse_glimmer, .formats = &.{ "bf16", "exl3" }, .vision = true, .drafter = true },
    .{ .model_type = "glm_loop", .route = .glm_loop, .formats = &.{ "mxfp8", "bf16" }, .vision = true },
    .{ .model_type = "glm_loop_text", .route = .glm_loop, .formats = &.{ "mxfp8", "bf16" }, .vision = true },
    .{ .model_type = "qwen4", .route = .qwen4, .formats = @import("qwen4").family.native_host.formats, .vision = true },
    .{ .model_type = "qwen4_text", .route = .qwen4, .formats = @import("qwen4").family.native_host.formats, .vision = true },
    .{ .model_type = "qwen4_moe", .route = .qwen4, .formats = @import("qwen4").family.native_host.formats, .vision = true },
    .{ .model_type = "qwen4_moe_text", .route = .qwen4, .formats = @import("qwen4").family.native_host.formats, .vision = true },
    .{ .model_type = "fish_omni", .route = .drama, .formats = &.{ "fp8-block128", "nvfp4" } },
    .{ .model_type = "zonos3", .route = .zonos, .formats = &.{"bf16"} },
    .{ .model_type = "nemotron_h", .route = .nemotron, .formats = affine_widths, .name = "Nemotron", .one_mac = true, .v3_slide = true },
    .{ .model_type = "nemotron_h_puzzle", .route = .nemotron, .formats = affine_widths, .name = "Nemotron 3.5 Bolt", .one_mac = true },
    .{ .model_type = "qwen4_exp", .route = .flashnext, .formats = &flashnext_formats, .vision = true, .drafter = true, .refuses_recall = true },
    .{ .model_type = "glm5_next", .route = .glm, .formats = glm_flash_formats, .drafter = true, .vision = true },
    .{
        .model_type = "qwen3_5",
        .route = .qwen35,
        .formats = &qwen35_formats,
        .name = "Qwen3.5-2B",
        .dense_name = "Qwen3.8-27B",
        .one_mac = true,
        .refuses_learn = true,
        .v3_slide = true,
        .qwen_mtp = true,
    },
    .{
        .model_type = "qwen3_5_moe",
        .route = .qwen27_only,
        .formats = &qwen35_formats,
        .name = "Qwen3.5-MoE",
        .one_mac = true,
        .refuses_learn = true,
        .drafter = true,
        .v3_slide = true,
        .qwen_mtp = true,
    },
    .{ .model_type = "sensenova_loop", .route = .qwen27_only, .formats = sn_formats, .name = "SenseNova-Loop", .one_mac = true, .refuses_learn = true },
    .{ .model_type = "lfm3", .route = .lfm3, .formats = lfm3_formats, .vision = true },
    .{ .model_type = "lfm3_vl", .route = .lfm3, .formats = lfm3_formats, .vision = true },
    .{ .model_type = "lfm2_moe", .route = .lfm2_moe, .formats = &.{ "mlx-q4g64", "mlx-q6g64", "mlx-q8g64" }, .name = "LFM2.5-24B-A2B", .one_mac = true, .refuses_learn = true },
    .{ .model_type = "glm_moe_dsa", .route = .glm_dsa, .formats = &.{"exlr8"}, .name = "GLM-5.3 (EXLR8)", .refuses_learn = true },
    .{ .model_type = "gemma4", .route = .gemma4, .formats = gemma4_formats, .name = "Gemma 4", .one_mac = true, .refuses_learn = true, .drafter = true, .vision = true, .variant = true },
    .{ .model_type = "gemma4_unified", .route = .gemma4, .formats = gemma4_widths, .name = "Gemma 4", .one_mac = true, .refuses_learn = true, .drafter = true, .vision = true, .variant = true },
    .{ .model_type = "step5_vl", .route = .step5, .formats = &.{"mlx-q2g128"}, .name = "Step-5", .one_mac = true, .refuses_learn = true, .vision = true },
    .{ .model_type = "spark2_5", .route = .spark25, .formats = spark_formats, .name = "Spark-X2.6", .one_mac = true, .refuses_learn = true },
    .{ .model_type = "inkling2_loop", .route = .inkling2_loop, .formats = &.{ "modelopt-nvfp4", "tfq3", "tfq5", "mlx-q4g64" }, .drafter = true, .vision = true, .loops = true },
    .{ .model_type = "inkling2_loop_text", .route = .inkling2_loop, .formats = &.{ "modelopt-nvfp4", "tfq3", "tfq5", "mlx-q4g64" }, .drafter = true },
    .{ .model_type = "inkling2", .route = .inkling2_small, .formats = &.{"exl3"}, .drafter = true, .vision = true },
    .{ .model_type = "minimax_m3_vl", .route = .minimax_m3, .formats = &.{ "mlx-q3g64", "mlx-q8g64" }, .name = "MiniMax-M3.1-Flash", .one_mac = true, .refuses_learn = true, .vision = true },
    .{ .model_type = "hy_v4_flash", .route = .hy4, .formats = &.{ "bf16", "mlx-q4g64", "mlx-q8g64" }, .vision = true },
    .{ .model_type = "qwen3", .route = .qwen3, .formats = &.{"bf16"} },
    .{ .model_type = "mistral_contrastive", .route = .mistral_contrastive, .formats = &.{"bf16"} },
    .{ .model_type = "llama", .route = .llama, .formats = &.{ "bf16", "compressed-tensors-int4-g32", "tfq5", "mlx-q4g32", "mlx-q4g64", "mlx-q8g32", "mlx-q8g64" }, .name = "Llama", .one_mac = true, .refuses_learn = true, .drafter = true },
    .{ .model_type = "mistral", .route = .llama, .formats = &.{ "bf16", "compressed-tensors-int4-g32", "mlx-q4g32", "mlx-q4g64", "mlx-q8g32", "mlx-q8g64" }, .name = "Llama", .one_mac = true, .refuses_learn = true, .drafter = true },
    .{ .model_type = "qwen2", .route = .llama, .formats = &.{"tfq5"}, .name = "Qwen2", .one_mac = true, .refuses_learn = true },
    // the Llama forward with two passes and row prompts (any Apple GPU): llama.zig's host
    .{ .model_type = "nanbeige", .route = .llama, .formats = &.{"bf16"}, .name = "Nanbeige4.3-3B", .one_mac = true, .refuses_learn = true },
    .{ .model_type = "flint", .route = .flint, .formats = &.{"mlx-q4g64"}, .name = "Flint", .one_mac = true, .refuses_learn = true, .drafter = true },
    .{ .model_type = "unlimited-ocr", .route = .uocr, .formats = &.{"bf16"}, .name = "Unlimited-OCR-2", .one_mac = true, .refuses_learn = true, .vision = true },
    .{ .model_type = "ricursive", .route = .ricursive, .formats = &.{ "bf16", "modelopt-nvfp4-mlp" }, .name = "Ripple", .one_mac = true, .refuses_learn = true, .drafter = true },
    .{ .model_type = "dory", .route = .dory, .formats = &.{ "bf16", "exl3" }, .name = "Dory", .one_mac = true, .refuses_learn = true, .loops = true },
};

pub const families: []const api.Family = blk: {
    var out: [entries.len]api.Family = undefined;
    for (entries, 0..) |entry, i| {
        out[i] = .{ .model_type = entry.model_type, .formats = entry.formats };
    }
    const done = out;
    break :blk &done;
};

/// Returns the registered metadata entry for `model_type`, or `null` when unknown.
pub fn find(model_type: []const u8) ?Entry {
    for (entries) |entry| if (std.mem.eql(u8, entry.model_type, model_type)) return entry;
    return null;
}

/// Returns the dispatch route for `model_type`, or `null` when unknown.
pub fn routeOf(model_type: []const u8) ?Route {
    return if (find(model_type)) |entry| entry.route else null;
}

/// Gemma 4 31B (`gemma4`) and 12B (`gemma4_unified`, its text model): one native family, gemma4.zig's host.
pub fn isGemma4(model_type: []const u8) bool {
    return routeOf(model_type) == .gemma4;
}

/// Whether `model_type` exits before the Qwen4 gate and therefore refuses `--hc-cascade*` early.
pub fn refusesEarlyHcCascade(model_type: []const u8) bool {
    return switch (routeOf(model_type) orelse return false) {
        .drama, .zonos, .kimi, .ling, .nemochonk, .muse_glimmer, .glm_loop => true,
        else => false,
    };
}

/// Whether `model_type` accepts `--loops` in `metal.refusal`.
pub fn supportsLoops(model_type: []const u8) bool {
    return if (find(model_type)) |entry| entry.loops else false;
}

/// Selects the dense display name when `dense` is true and configured, otherwise the default family name.
pub fn displayName(entry: Entry, dense: bool) ?[]const u8 {
    return if (dense) entry.dense_name orelse entry.name else entry.name;
}

/// Returns the display name when `model_type` refuses `--speed-up` on one Mac, else `null`.
pub fn oneMacName(model_type: []const u8, dense: bool) ?[]const u8 {
    const entry = find(model_type) orelse return null;
    if (!entry.one_mac) return null;
    return displayName(entry, dense);
}

/// Returns the display name when `model_type` refuses `--learn`, else `null` (`nemotron_h*` supports learning).
pub fn learnRefusalName(model_type: []const u8, dense: bool) ?[]const u8 {
    const entry = find(model_type) orelse return null;
    if (!entry.refuses_learn) return null;
    return displayName(entry, dense);
}

/// Whether `--drafter` is supported for `model_type` (dense non-SenseNova checkpoints also allow it).
pub fn supportsDrafter(model_type: []const u8, dense: bool) bool {
    if (dense and !q27_eng.isSenseNova(model_type)) return true;
    return if (find(model_type)) |entry| entry.drafter else false;
}

/// Whether late-dispatched hosts accept `--vision` for `model_type` (dense `qwen3_5` exits earlier in `openQwen27`).
pub fn supportsVision(model_type: []const u8) bool {
    return if (find(model_type)) |entry| entry.vision else false;
}

/// Whether `--variant` EXLR8 manifest selection is supported for `model_type`.
pub fn supportsVariant(model_type: []const u8, dense: bool) bool {
    return dense or (if (find(model_type)) |entry| entry.variant else false);
}

/// Whether `model_type` supports v3 folded-memory `--slide`.
pub fn supportsV3Slide(model_type: []const u8) bool {
    return if (find(model_type)) |entry| entry.v3_slide else false;
}

/// Whether `model_type` allows Qwen `--mtp-drafts` / `--mtp-confidence`.
pub fn supportsQwenMtp(model_type: []const u8, dense: bool) bool {
    return dense and (if (find(model_type)) |entry| entry.qwen_mtp else false);
}

/// Whether `model_type` refuses `--recall` before checkpoint load.
pub fn refusesRecall(model_type: []const u8) bool {
    return if (find(model_type)) |entry| entry.refuses_recall else false;
}

test "Metal capabilities: family table lists every unique model_type in families order" {
    try std.testing.expectEqual(entries.len, families.len);
    for (entries, 0..) |entry, i| {
        try std.testing.expectEqualStrings(entry.model_type, families[i].model_type);
        try std.testing.expectEqualSlices([]const u8, entry.formats, families[i].formats);
        for (entries[i + 1 ..]) |later| {
            try std.testing.expect(!std.mem.eql(u8, entry.model_type, later.model_type));
        }
    }
}

test "Metal capabilities: family table matches one-Mac, learn, drafter, vision, variant, slide, MTP and recall gates" {
    try std.testing.expect(isGemma4("gemma4") and isGemma4("gemma4_unified") and !isGemma4("gemma3"));
    try std.testing.expectEqualStrings("Qwen3.8-27B", oneMacName("qwen3_5", true).?);
    try std.testing.expectEqualStrings("Qwen3.5-2B", oneMacName("qwen3_5", false).?);
    try std.testing.expectEqualStrings("Qwen3.8-27B", learnRefusalName("qwen3_5", true).?);
    try std.testing.expectEqualStrings("Qwen3.5-2B", learnRefusalName("qwen3_5", false).?);
    try std.testing.expectEqualStrings("GLM-5.3 (EXLR8)", learnRefusalName("glm_moe_dsa", false).?);
    try std.testing.expect(oneMacName("glm_moe_dsa", false) == null);
    try std.testing.expectEqualStrings("Nemotron", oneMacName("nemotron_h", false).?);
    try std.testing.expectEqualStrings("Nemotron 3.5 Bolt", oneMacName("nemotron_h_puzzle", false).?);
    try std.testing.expect(learnRefusalName("nemotron_h", false) == null);
    try std.testing.expect(learnRefusalName("nemotron_h_puzzle", false) == null);
    try std.testing.expect(oneMacName("qwen4_exp", false) == null and learnRefusalName("qwen4_exp", false) == null);
    try std.testing.expect(oneMacName("unknown", false) == null and learnRefusalName("unknown", false) == null);

    for ([_][]const u8{
        "sensenova_loop", "lfm2_moe",    "gemma4", "gemma4_unified", "step5_vl", "spark2_5",
        "minimax_m3_vl",  "qwen3_5_moe", "llama",  "qwen2",          "flint",    "unlimited-ocr",
        "ricursive",      "nanbeige",
    }) |t| {
        try std.testing.expect(oneMacName(t, false) != null);
        try std.testing.expectEqualStrings(oneMacName(t, false).?, learnRefusalName(t, false).?);
    }

    try std.testing.expect(supportsDrafter("qwen3_5", true));
    try std.testing.expect(!supportsDrafter("qwen3_5", false));
    try std.testing.expect(!supportsDrafter("sensenova_loop", true));
    for ([_][]const u8{ "gemma4", "gemma4_unified", "llama", "qwen3_5_moe", "flint", "glm5_next", "inkling2_loop", "inkling2", "ricursive" }) |t| {
        try std.testing.expect(supportsDrafter(t, false));
    }
    try std.testing.expect(!supportsDrafter("nemotron_h", false) and !supportsDrafter("nanbeige", false));

    for ([_][]const u8{ "qwen4_exp", "glm5_next", "lfm3", "lfm3_vl", "gemma4", "gemma4_unified", "step5_vl", "minimax_m3_vl", "inkling2_loop", "inkling2", "unlimited-ocr", "hy_v4_flash" }) |t| {
        try std.testing.expect(supportsVision(t));
    }
    try std.testing.expect(!supportsVision("qwen3_5") and !supportsVision("spark2_5") and !supportsVision("unknown"));
    try std.testing.expect(supportsVariant("gemma4", false) and supportsVariant("gemma4_unified", false));
    try std.testing.expect(supportsVariant("qwen3_5", true) and !supportsVariant("qwen3_5", false));
    try std.testing.expect(supportsV3Slide("nemotron_h") and supportsV3Slide("qwen3_5") and supportsV3Slide("qwen3_5_moe"));
    try std.testing.expect(!supportsV3Slide("nemotron_h_puzzle") and !supportsV3Slide("gemma4"));
    try std.testing.expect(supportsQwenMtp("qwen3_5", true) and supportsQwenMtp("qwen3_5_moe", true));
    try std.testing.expect(!supportsQwenMtp("qwen3_5", false) and !supportsQwenMtp("llama", true));
    try std.testing.expect(refusesRecall("qwen4_exp") and !refusesRecall("glm5_next"));

    for ([_][]const u8{ "fish_omni", "zonos3", "kimi_k3", "kimi_k31", "mistral_large5", "nemochonk", "muse_glimmer", "muse_glimmer_text", "glm_loop", "glm_loop_text" }) |t| {
        try std.testing.expect(refusesEarlyHcCascade(t));
    }
    for ([_][]const u8{ "qwen4", "qwen4_exp", "glm5_next", "nemotron_h", "unknown" }) |t| {
        try std.testing.expect(!refusesEarlyHcCascade(t));
    }
    try std.testing.expect(supportsLoops("dory") and supportsLoops("inkling2_loop"));
    try std.testing.expect(!supportsLoops("inkling2_loop_text") and !supportsLoops("llama") and !supportsLoops("unknown"));
    try std.testing.expectEqual(@as(?Route, .nemotron), routeOf("nemotron_h"));
    try std.testing.expectEqual(@as(?Route, .llama), routeOf("nanbeige"));
    try std.testing.expectEqual(@as(?Route, null), routeOf("unknown"));
}

test "Metal capabilities: Ling admits BF16, FP8 block-128, EXL3, and FITQ with drafter and vision" {
    const want: []const []const u8 = &.{ "bf16", "fp8-block128", "exl3", "fitq" };
    for ([_][]const u8{ "bailing_hybrid", "bailing_moe_v3_vl" }) |mt| {
        const e = find(mt).?;
        try std.testing.expectEqual(Route.ling, e.route);
        try std.testing.expectEqualSlices([]const u8, want, e.formats);
        try std.testing.expect(supportsDrafter(mt, false) and supportsVision(mt));
        try std.testing.expect(refusesEarlyHcCascade(mt));
    }
}

test "Metal capabilities: NemoChonk admits MXFP4, MXFP8, BF16, EXL3, and FITQ without unimplemented tfq6" {
    const want: []const []const u8 = &.{ "mxfp4", "mxfp8", "bf16", "exl3", "fitq" };
    for ([_][]const u8{ "mistral_large5", "nemochonk" }) |mt| {
        const e = find(mt).?;
        try std.testing.expectEqual(Route.nemochonk, e.route);
        try std.testing.expectEqualSlices([]const u8, want, e.formats);
        try std.testing.expect(refusesEarlyHcCascade(mt));
    }
}
