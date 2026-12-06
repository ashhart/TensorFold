//! What the native CUDA server refuses before any device work: flags no CUDA family serves, and --drafter per family.
const std = @import("std");
const api = @import("engine_api");
const nemotron = @import("nemotron");
const qwen35 = @import("qwen35");
pub const deepseek_release_message = "DeepSeek-V4.1 is not served by this release's CUDA server; its whole-model gate is #827";
const glm_model_type = "glm5_next"; // GLM-5.3-Flash's (glm.cuda_native.model_type): its Options take mtp_confidence

pub const Targets = struct { built_sm: ?u32, sms: []const u32 };

/// Refuse unqualified Thor product combinations before dispatching to a model loader.
pub fn sm110Startup(
    a: std.mem.Allocator,
    io: std.Io,
    o: api.Open,
    moss_image: bool,
    targets: Targets,
    capability: *const fn (std.mem.Allocator, ?u32, *[]const u8) anyerror!?u32,
    problem: *[]const u8,
) !bool {
    if (targets.built_sm) |sm| {
        if (sm != 110) return false;
    } else {
        if (targets.sms.len < 2 or std.mem.indexOfScalar(u32, targets.sms, 110) == null) return false;
        // The MOSS-Image and LFM2 loaders open CUDA device 0 regardless of the default device.
        const fixed_device = moss_image or std.mem.eql(u8, o.model_type, "lfm2_vl");
        const selected = (try capability(a, if (fixed_device) 0 else o.device, problem)) orelse return true;
        if (selected != 110) return false;
    }
    return sm110Product(a, io, o, moss_image, problem);
}

/// The first Thor product serves Qwen3.8-27B text with DFlash2 on one GPU.
pub fn sm110Product(a: std.mem.Allocator, io: std.Io, o: api.Open, moss_image: bool, problem: *[]const u8) !bool {
    const model = if (moss_image) "MOSS-Image" else o.model_type;
    if (!std.mem.eql(u8, model, qwen35.native.model_type)) {
        problem.* = try std.fmt.allocPrint(a, "sm_110 product: {s} is not qualified; serve Qwen3.8-27B", .{model});
        return true;
    }
    problem.* = if (o.tp != 1 or o.rank != 0)
        "sm_110 product: --tp and --rank must select one GPU"
    else if (o.vision != null)
        "sm_110 product: --vision is not qualified; serve text without --vision"
    else if (o.precision == .full)
        "sm_110 product: --precision full is not qualified; use checkpoint precision"
    else if (o.mtp_drafts != null)
        "sm_110 product: --mtp-drafts is not qualified; use the DFlash2 drafter"
    else if (!o.drafts or o.drafter == null)
        "sm_110 product: use --drafter with a DFlash2 checkpoint and omit --no-drafts"
    else if (o.drafter_bits != 4)
        "sm_110 product: --drafter-bits must be 4 for the qualified DFlash2 path"
    else if (!(try qwen35.geometry.Geometry.read(a, io, o.dir)).sm110Product())
        "sm_110 product: use the Qwen3.8-27B MLX affine 4-bit/group-64 or NVIDIA ModelOpt NVFP4 checkpoint"
    else
        return false;
    return true;
}

/// Flags refused whatever the family; null when `o` may open.
pub fn backend(o: api.Open) ?[]const u8 {
    if (std.mem.eql(u8, o.model_type, "sensenova_loop")) {
        if (o.loops) |count| if (count < 1 or count > 4) return "--loops: SenseNova Loop accepts a count from 1 to 4";
        if (o.vision != null) return "SenseNova Loop supports text only; image input and --vision are not supported";
        if (o.slide or o.learn != null or o.learn_conversations or o.record != null) return "SenseNova Loop does not support learning or training";
        if (o.tp != 1 or o.rank != 0) return "SenseNova Loop does not support pipeline stages or tensor-parallel ranks";
    }
    if (std.mem.eql(u8, o.model_type, "deepseek_v4") or std.mem.eql(u8, o.model_type, "deepseek_v41"))
        return deepseek_release_message;
    const qwen_mtp = std.mem.eql(u8, o.model_type, "qwen3_5") or std.mem.eql(u8, o.model_type, "qwen3_5_moe");
    if (o.mtp_drafts) |n| {
        if (qwen_mtp) {
            const max = @import("qwen35").native.max_mtp_drafts;
            if (n > max) return std.fmt.comptimePrint("--mtp-drafts: Qwen CUDA drafts at most {d}", .{max});
        } else if (n > nemotron.native.max_drafts) {
            return std.fmt.comptimePrint("--mtp-drafts: the CUDA engine drafts at most {d}", .{nemotron.native.max_drafts});
        }
    }
    if (o.mtp_confidence) |c| if (!(c >= 0 and c <= 1)) return "--mtp-confidence must be from 0 to 1";
    if (std.mem.eql(u8, o.model_type, glm_model_type) or std.mem.eql(u8, o.model_type, "glm_moe_dsa")) { // one GLM engine
        if (o.mtp_drafts != null) return "--mtp-drafts: GLM-5.3-Flash's MTP head drafts at the lanes' depth; serve it without --mtp-drafts (--mtp-confidence stops its chains)";
        if (o.mtp_confidence != null and o.drafter != null) return "--mtp-confidence stops the MTP head's chains, and with --drafter DFlash2 drafts instead: serve without one of them";
    } else if (o.mtp_drafts != null or o.mtp_confidence != null) {
        if (qwen_mtp and o.mtp_confidence != null) return "--mtp-confidence is not supported by the Qwen CUDA MTP head";
        if (!qwen_mtp and !std.mem.eql(u8, o.model_type, nemotron.native.model_type) and
            !std.mem.eql(u8, o.model_type, nemotron.omni.model_type) and !std.mem.eql(u8, o.model_type, nemotron.transcribe.model_type))
            return "--mtp-drafts: this CUDA family's drafts are not tunable; serve it without --mtp-drafts or --mtp-confidence";
    }
    if (o.policy.len > 0) return "--policy is not supported by this CUDA build";
    if (@import("disk_spill.zig").refusal(o, "")) |why| return why;
    if (o.rope_yarn != null and !std.mem.eql(u8, o.model_type, "qwen3_5") and !std.mem.eql(u8, o.model_type, "qwen3_5_moe") and !std.mem.eql(u8, o.model_type, "sensenova_loop"))
        return "--rope-yarn: this CUDA family has no YaRN rope; serve it without --rope-yarn";
    if (o.learn != null and !o.learn_conversations) return "--learn learns shared prompt prefixes on Macs only; CUDA keeps conversation states on disk with --learn-conversations: serve with it, or without --learn, --learn-dir or --learn-gib";
    if (o.speed_up != null) return "--speed-up links two Macs: serve without --speed-up on CUDA";
    if (o.prompt_cache_over_cap) return "--prompt-cache-over-cap lifts a Mac's 70% cap: on CUDA the prompt cache takes at most the memory the weights and streams leave, so serve without it";
    // Fish and Qwen4 open outside family(), so their --tp is refused here
    if (std.mem.eql(u8, o.model_type, "fish_omni") or std.mem.eql(u8, o.model_type, "zonos3") or std.mem.eql(u8, o.model_type, "qwen4") or std.mem.eql(u8, o.model_type, "qwen4_text"))
        if (unranked(o)) |why| return why;
    return null;
}

test "Nemotron 3.5 Transcribe takes --mtp-drafts and --mtp-confidence as the other Nemotron checkpoints do" {
    const types = [_][]const u8{ nemotron.native.model_type, nemotron.omni.model_type, nemotron.transcribe.model_type };
    for (types) |t| {
        try std.testing.expect(backend(.{ .dir = "d", .model_type = t, .mtp_drafts = 2 }) == null);
        try std.testing.expect(backend(.{ .dir = "d", .model_type = t, .mtp_confidence = 0.5 }) == null);
    }
    // a family whose drafts are not tunable still refuses each flag by name
    const fixed = "--mtp-drafts: this CUDA family's drafts are not tunable; serve it without --mtp-drafts or --mtp-confidence";
    try std.testing.expectEqualStrings(fixed, backend(.{ .dir = "d", .model_type = "lfm2", .mtp_drafts = 2 }).?);
    try std.testing.expectEqualStrings(fixed, backend(.{ .dir = "d", .model_type = "lfm2", .mtp_confidence = 0.5 }).?);
}

/// LFM2 opens outside `family()`: its ranks are refused here, and --vision goes on to core's gate in its open.
pub fn lfm2(o: api.Open) ?[]const u8 {
    return unranked(o);
}

pub const no_ranks = "this CUDA family has no tensor-parallel ranks: serve without --tp and --rank";

/// --tp or --rank for a family that opens outside `family()` (Fish, Qwen4, LFM2): refused, never ignored.
pub fn unranked(o: api.Open) ?[]const u8 {
    return if (o.tp != 1 or (o.given.rank and o.rank != 0)) no_ranks else null;
}

/// A given --rank below the world, as main's CLI refused it, and a world in the family's `worlds` when it lists them.
pub fn place(comptime F: type, a: std.mem.Allocator, o: api.Open) !?[]const u8 {
    if (o.given.rank and o.rank >= o.tp) return try std.fmt.allocPrint(a, "argument --rank: {d} is not below --tp {d}", .{ o.rank, o.tp });
    if (comptime @hasDecl(F, "worlds")) if (std.mem.indexOfScalar(u32, &F.worlds.ids, o.tp) == null) return F.worlds.refusal;
    return null;
}

/// --drafter only if `F` says so, --learn-conversations only as Nemotron, GLM or kept_disk; null: `o` may open `F`.
pub fn family(comptime F: type, o: api.Open) ?[]const u8 {
    if (o.variant != null and !(@hasDecl(F, "Options") and @hasField(F.Options, "variant"))) return "--variant selects a Qwen4 EXLR8 manifest; this CUDA family has no native variant selector";
    if (comptime @hasDecl(F, "kvHostRefusal")) if (F.kvHostRefusal(o)) |why| return why;
    if (qwen35Tp(F, o)) |why| return why; // ahead of every flag's own refusal: no rank of this family serves yet
    if (o.vision != null and !(@hasDecl(F, "Options") and @hasField(F.Options, "vision")))
        return "--vision: this CUDA family reads no images; serve it without --vision";
    const ranked = @hasDecl(F, "Options") and @hasField(F.Options, "rank");
    if ((o.tp != 1 or (o.given.rank and o.rank != 0)) and !ranked) return no_ranks;
    // ahead of the drafter's and --learn-conversations' refusals (--spill-gib sets that flag), on a line of its own
    if (o.spill == .evicted and F != nemotron.native and @import("cuda_disk.zig").keptDisk(F) == null) return "--spill-gib keeps evicted states on disk for Nemotron, the Qwen hybrids, Flash Next, Gemma 4, Dory and Spark2.5 only on CUDA: serve this model without it";
    // GLM's disk store writes every rank's part between passes and stages nothing at eviction (cuda_glm_disk.attach)
    if (@import("cuda_glm_disk.zig").serves(F) and o.spill != .off) {
        const name = if (F == @import("glm_cuda").native_dsa) "full GLM-5.3" else "GLM-5.3-Flash";
        return std.fmt.comptimePrint("--spill-gib: {s} on CUDA keeps states on disk " ++
            "with --learn-conversations alone; serve it without it", .{name});
    }
    // a live-half keep holds one KDA half, and GLM's disk image holds both (cuda_disk_image.zig)
    if (F == @import("glm_cuda").native and o.learn_conversations and @import("glm_cuda").snapshots.layout.liveHalfEnabled())
        return "--learn-conversations and TF_GLM_KV_LIVE_HALF=1: GLM-5.3-Flash's disk image holds both KDA halves and a live-half keep one; serve without one of them";
    if (o.drafter != null and !(@hasDecl(F, "takes_drafter") and F.takes_drafter)) {
        if (@hasDecl(F, "drafter_refusal")) return F.drafter_refusal; // a family without an MTP head says so itself
        return "--drafter loads a separate drafter, and this CUDA family drafts with its own MTP head: serve without --drafter";
    }
    if (o.learn_conversations and F != nemotron.native and !@import("cuda_glm_disk.zig").serves(F) and @import("cuda_disk.zig").keptDisk(F) == null) return "--learn-conversations keeps conversation states on disk for Nemotron, GLM-5.3 (Flash and full), the Qwen hybrids, Flash Next, Gemma 4, Dory and Spark2.5 only on CUDA: serve this model without it";
    if (o.learn_conversations and o.tp > 1) if (@import("cuda_disk.zig").keptDisk(F)) |K| if (@hasDecl(K, "one_rank") and K.one_rank) return "--learn-conversations keeps one rank's states on disk for this CUDA family: serve without --tp or without --learn-conversations";
    if (o.kv8 and !(@hasDecl(F, "Options") and @hasField(F.Options, "kv8"))) return "--kv-cache fp8: this CUDA family keeps bf16 caches; serve without it";
    if (o.prompt_int8 and !(@hasDecl(F, "Options") and @hasField(F.Options, "prompt_int8"))) return "--prompt-precision int8: this CUDA family's prompt matmuls take bf16 inputs; serve without it";
    if (o.loops != null and (F == qwen35.native or F == qwen35.native_moe)) return "--loops: this Qwen checkpoint has no recurrent loop";
    if (o.loops != null and !(@hasDecl(F, "Options") and @hasField(F.Options, "loops"))) return "--loops sets a looped model's recurrent passes (Dory's): this CUDA family has none; serve without it";
    if ((o.prompt_cache_gib orelse 0) > 0 and @import("cuda_kv_pool.zig").keepsNoPrompts(F)) return no_prompts;
    if (o.loop_adapter != null and !(@hasDecl(F, "Options") and @hasField(F.Options, "loop_adapter"))) return "--loop-adapter loads a Looped Qwen3.8-Flash-Next overlay: this CUDA family is not Flash Next; serve without it";
    if (o.loop_passes != null and o.loop_adapter == null) return "--loop-passes sets --loop-adapter's passes: name the adapter too, or serve without it";
    if (o.loop_cd_omega != null and o.loop_adapter == null) return "--loop-cd-omega sets --loop-adapter's LoopCD weight: name the adapter too, or serve without it";
    if (o.loop_cd_ref_first != null and o.loop_adapter == null) return "--loop-cd-ref sets --loop-adapter's LoopCD reference: name the adapter too, or serve without it";
    // the prompt cache keeps the extra passes' slots (cuda_snap.zig Extra); their disk images do not exist yet
    if (o.loop_adapter != null and (o.loop_passes orelse 2) > 1 and o.learn_conversations) return "--loop-adapter at two passes or more keeps its prompt states in memory only: serve without --learn-conversations";
    return null;
}

pub const no_prompts = "--prompt-cache-gib: this CUDA family keeps no prompt states; serve without it";
pub const qwen35_plan_only = "--tp: the dense Qwen3.5 CUDA family plans its tensor-parallel shards but serves no rank yet: serve without --tp";
pub const qwen35_moe_no_ranks = "--tp: qwen3_5_moe has no tensor-parallel plan and no ranks: serve without --tp";
pub const qwen35_learn_ranks = "--learn-conversations: the Qwen3.5 CUDA family keeps no per-rank states yet: serve without --tp or without --learn-conversations";

/// --tp on the Qwen3.5 CUDA families: the dense one has a shard plan, no rank serves yet; the MoE shares its options.
fn qwen35Tp(comptime F: type, o: api.Open) ?[]const u8 {
    if (o.tp == 1) return null;
    if (F == qwen35.native_moe) return qwen35_moe_no_ranks;
    if (F != qwen35.native) return null;
    return if (o.learn_conversations) qwen35_learn_ranks else qwen35_plan_only;
}

test "a family must consume rank options before tensor parallelism is admitted" {
    const Single = struct {
        pub const Options = struct { context: usize };
    };
    const Ranked = struct {
        pub const Options = struct { context: usize, rank: usize };
    };
    try std.testing.expectStringStartsWith(family(Single, .{ .dir = "d", .model_type = "m", .tp = 2 }) orelse "", "this CUDA family has no tensor-parallel ranks");
    try std.testing.expect(family(Ranked, .{ .dir = "d", .model_type = "m", .tp = 2 }) == null);
    try std.testing.expectEqualStrings(no_ranks, family(Single, .{ .dir = "d", .model_type = "m", .tp = 2 }).?);
    // the families past family(): one rank opens, two are refused by the same words
    try std.testing.expect(unranked(.{ .dir = "d", .model_type = "qwen4", .tp = 1 }) == null);
    try std.testing.expectEqualStrings(no_ranks, unranked(.{ .dir = "d", .model_type = "qwen4", .tp = 2 }).?);
    try std.testing.expectEqualStrings(no_ranks, unranked(.{ .dir = "d", .model_type = "qwen4", .rank = 1, .given = .{ .rank = true } }).?);
    try std.testing.expectEqualStrings(no_ranks, family(Single, .{ .dir = "d", .model_type = "m", .rank = 1, .given = .{ .rank = true } }).?);
    try std.testing.expect(unranked(.{ .dir = "d", .model_type = "qwen4", .rank = 0, .given = .{ .tp = true, .rank = true } }) == null);
    try std.testing.expect(family(Single, .{ .dir = "d", .model_type = "m", .rank = 0, .given = .{ .rank = true } }) == null);
    try std.testing.expectEqualStrings(no_ranks, lfm2(.{ .dir = "d", .model_type = "lfm2", .tp = 2 }).?);
    for ([_][]const u8{ "fish_omni", "zonos3", "qwen4", "qwen4_text" }) |m| {
        try std.testing.expect(backend(.{ .dir = "d", .model_type = m, .tp = 1 }) == null);
        try std.testing.expectEqualStrings(no_ranks, backend(.{ .dir = "d", .model_type = m, .tp = 2 }).?);
    }
}

test "the CUDA server serves --tp, and Flash Next's two ranks pass family admission" {
    try std.testing.expect(for (@import("cuda.zig").serves) |x| {
        if (std.mem.eql(u8, x, "--tp")) break true;
    } else false);
    const flashnext = @import("flashnext").native;
    try std.testing.expect(family(flashnext, .{ .dir = "d", .model_type = flashnext.model_type, .tp = 2 }) == null); // kept prompt states and drafts together
}

test "the dense Qwen3.5 family has its shard plan and serves no rank: --tp is refused by name, one rank opens as before" {
    const dense = qwen35.native;
    const two: api.Open = .{ .dir = "d", .model_type = "qwen3_5", .tp = 2 };
    try std.testing.expectEqualStrings(qwen35_plan_only, family(dense, two).?);
    try std.testing.expect(!std.mem.eql(u8, no_ranks, family(dense, two).?));
    try std.testing.expect(family(dense, .{ .dir = "d", .model_type = "qwen3_5" }) == null);
    try std.testing.expect(family(dense, .{ .dir = "d", .model_type = "qwen3_5", .tp = 1, .rank = 0 }) == null);
    // the plan's stop comes before each flag's own check, so none of these reaches its own refusal at two ranks
    const flags = [_]api.Open{
        .{ .dir = "d", .model_type = "qwen3_5", .tp = 2, .drafter = "x" },
        .{ .dir = "d", .model_type = "qwen3_5", .tp = 2, .kv8 = true },
        .{ .dir = "d", .model_type = "qwen3_5", .tp = 2, .prompt_int8 = true },
        .{ .dir = "d", .model_type = "qwen3_5", .tp = 2, .vision = .{} },
        .{ .dir = "d", .model_type = "qwen3_5", .tp = 2, .slide = true },
        .{ .dir = "d", .model_type = "qwen3_5", .tp = 2, .spill = .evicted },
    };
    for (flags) |o| try std.testing.expectEqualStrings(qwen35_plan_only, family(dense, o).?);
    for (flags) |o| {
        var one = o;
        one.tp = 1;
        try std.testing.expect(family(dense, one) == null);
    }
}

test "the MoE family shares the dense options' rank fields and is still refused --tp by name" {
    const moe = qwen35.native_moe;
    try std.testing.expect(@hasField(moe.Options, "rank"));
    const two: api.Open = .{ .dir = "d", .model_type = "qwen3_5_moe", .tp = 2 };
    try std.testing.expectEqualStrings(qwen35_moe_no_ranks, family(moe, two).?);
    var learn = two;
    learn.learn_conversations = true;
    try std.testing.expectEqualStrings(qwen35_moe_no_ranks, family(moe, learn).?);
    try std.testing.expect(family(moe, .{ .dir = "d", .model_type = "qwen3_5_moe" }) == null);
}

test "--learn-conversations at --tp names the Qwen3.5 family's states, and without --tp opens as before" {
    const learn: api.Open = .{ .dir = "d", .model_type = "qwen3_5", .learn = "/s", .learn_conversations = true };
    try std.testing.expect(family(qwen35.native, learn) == null);
    var two = learn;
    two.tp = 2;
    try std.testing.expectEqualStrings(qwen35_learn_ranks, family(qwen35.native, two).?);
    two.drafter = "x"; // the flag's own sentence wins over the plan's stop, as it will when the stop is lifted
    try std.testing.expectEqualStrings(qwen35_learn_ranks, family(qwen35.native, two).?);
}

test "the Qwen3.5 options carry the rank flags, and an unset master stays null" {
    const F = qwen35.native;
    const options = @import("cuda_options.zig");
    var opts: F.Options = .{ .context = 4096, .drafts = false };
    var why: []const u8 = "";
    const asked: api.Open = .{ .dir = "", .model_type = "qwen3_5", .tp = 2, .rank = 1, .master = "node0", .master_port = 29600 };
    try std.testing.expect(options.set(F, asked, &opts, &why));
    try std.testing.expectEqual(@as(usize, 2), opts.tp);
    try std.testing.expectEqual(@as(usize, 1), opts.rank);
    try std.testing.expectEqualStrings("node0", opts.master.?);
    try std.testing.expectEqual(@as(u16, 29600), opts.master_port);
    try std.testing.expect(options.set(F, .{ .dir = "", .model_type = "qwen3_5" }, &opts, &why));
    try std.testing.expectEqual(@as(usize, 1), opts.tp);
    try std.testing.expectEqual(@as(usize, 0), opts.rank);
    try std.testing.expect(opts.master == null);
    try std.testing.expectEqual(@as(u16, 29551), opts.master_port);
}

test "--learn is refused whatever the family, and --slide or a learned-disk size alone is not" {
    try std.testing.expectStringStartsWith(backend(.{ .dir = "d", .model_type = "nemotron_h", .learn = "/x" }) orelse "", "--learn learns shared prompt prefixes on Macs only");
    try std.testing.expect(backend(.{ .dir = "d", .model_type = "nemotron_h", .learn = "/x", .learn_conversations = true }) == null);
    try std.testing.expect(backend(.{ .dir = "d", .model_type = "nemotron_h", .slide = true, .learn_gib = 8, .learn_min_free_gib = 2 }) == null);
}

test "GLM-5.3-Flash takes --mtp-confidence alone: --mtp-drafts, or a drafter beside it, is refused by name" {
    try std.testing.expect(backend(.{ .dir = "d", .model_type = "glm5_next", .mtp_confidence = 0.3 }) == null);
    try std.testing.expectStringStartsWith(backend(.{ .dir = "d", .model_type = "glm5_next", .mtp_drafts = 2 }) orelse "", "--mtp-drafts: GLM-5.3-Flash's");
    try std.testing.expectStringStartsWith(backend(.{ .dir = "d", .model_type = "glm5_next", .mtp_confidence = 0.3, .drafter = "x" }) orelse "", "--mtp-confidence stops");
}

test "--rope-yarn opens only Qwen3.5 and 3.6, before any family branch (the routes past openWith too)" {
    for ([_][]const u8{ "qwen3_5", "qwen3_5_moe" }) |t| try std.testing.expect(backend(.{ .dir = "d", .model_type = t, .rope_yarn = 4 }) == null);
    for ([_][]const u8{ "fish_omni", "qwen4", "qwen4_text", "lfm2_vl", "nemotron_h", "glm4_moe" }) |t|
        try std.testing.expectStringStartsWith(backend(.{ .dir = "d", .model_type = t, .rope_yarn = 4 }) orelse "", "--rope-yarn");
    try std.testing.expect(backend(.{ .dir = "d", .model_type = "qwen4" }) == null);
}

test "flags with nothing to do on CUDA are refused, not ignored" {
    try std.testing.expectStringStartsWith(backend(.{ .dir = "d", .model_type = "nemotron_h", .speed_up = "rank0.json" }) orelse "", "--speed-up links two Macs");
    try std.testing.expectStringStartsWith(backend(.{ .dir = "d", .model_type = "nemotron_h", .prompt_cache_over_cap = true }) orelse "", "--prompt-cache-over-cap");
    try std.testing.expect(backend(.{ .dir = "d", .model_type = "nemotron_h", .prompt_cache_gib = 4 }) == null);
}

test "--vision is each family's to take: LFM2 passes it on to core's gate at its open, its ranks are still refused" {
    for ([_][]const u8{ "nemotron_h", "nemotron_h_omni", "glm5_next", "lfm2_vl" }) |t| {
        try std.testing.expect(backend(.{ .dir = "d", .model_type = t, .vision = .{} }) == null);
    }
    try std.testing.expect(lfm2(.{ .dir = "d", .model_type = "lfm2_vl", .vision = .{} }) == null);
    try std.testing.expect(lfm2(.{ .dir = "d", .model_type = "lfm2_vl" }) == null);
    try std.testing.expectEqualStrings(no_ranks, lfm2(.{ .dir = "d", .model_type = "lfm2_vl", .vision = .{}, .tp = 2 }).?);
    const one: api.Open = .{ .dir = "d", .model_type = "lfm2_vl", .vision = .{}, .rank = 1, .given = .{ .rank = true } };
    try std.testing.expectEqualStrings(no_ranks, lfm2(one).?);
}

test "--drafter opens only a family that takes one" {
    const Mtp = struct {};
    const Drafted = struct {
        pub const takes_drafter = true;
    };
    try std.testing.expectStringStartsWith(family(Mtp, .{ .dir = "d", .model_type = "m", .drafter = "/x" }) orelse "", "--drafter loads a separate drafter");
    try std.testing.expect(family(Drafted, .{ .dir = "d", .model_type = "m", .drafter = "/x" }) == null);
    try std.testing.expect(family(Mtp, .{ .dir = "d", .model_type = "m" }) == null);
}

test "Inkling 2 Mini admits its external DFlash2 checkpoint" {
    const F = @import("inkling2").native;
    try std.testing.expect(F.takes_drafter);
    try std.testing.expect(family(F, .{ .dir = "target", .model_type = F.model_type, .drafter = "dflash2" }) == null);
}

test "--kv-cache fp8 opens only a family whose options take it" {
    const Bf16 = struct {
        pub const Options = struct { context: usize };
    };
    const Fp8 = struct {
        pub const Options = struct { context: usize, kv8: bool = false };
    };
    try std.testing.expectStringStartsWith(family(Bf16, .{ .dir = "d", .model_type = "m", .kv8 = true }) orelse "", "--kv-cache fp8");
    try std.testing.expect(family(Fp8, .{ .dir = "d", .model_type = "m", .kv8 = true }) == null);
    try std.testing.expect(family(Bf16, .{ .dir = "d", .model_type = "m" }) == null);
}

test "--loops opens only a looped family, whose options take the count" {
    const Plain = struct {
        pub const Options = struct { context: usize };
    };
    const Looped = struct {
        pub const Options = struct { context: usize, loops: ?u32 = null };
    };
    try std.testing.expectStringStartsWith(family(Plain, .{ .dir = "d", .model_type = "m", .loops = 4 }) orelse "", "--loops");
    try std.testing.expect(family(Looped, .{ .dir = "d", .model_type = "dory", .loops = 4 }) == null);
    try std.testing.expect(family(Plain, .{ .dir = "d", .model_type = "m" }) == null);
}

test "a family that explicitly declines a drafter refuses it" {
    const Declined = struct {
        pub const takes_drafter = false;
    };
    try std.testing.expectStringStartsWith(family(Declined, .{ .dir = "d", .model_type = "m", .drafter = "draft" }) orelse "", "--drafter loads a separate drafter");
}

test "a family with no head of its own words its --drafter refusal" {
    const Headless = struct {
        pub const takes_drafter = false;
        pub const drafter_refusal = "--drafter: none yet";
    };
    try std.testing.expectEqualStrings("--drafter: none yet", family(Headless, .{ .dir = "d", .model_type = "m", .drafter = "x" }) orelse "");
}

test "--loop-adapter keeps the prompt cache at any passes; disk states only at one pass" {
    const F = @import("flashnext").native;
    for ([_]?u32{ null, 1, 2, 3 }) |t| try std.testing.expect(family(F, .{ .dir = "d", .model_type = "qwen4_exp", .loop_adapter = "a", .loop_passes = t, .prompt_cache_gib = 4 }) == null);
    try std.testing.expect(family(F, .{ .dir = "d", .model_type = "qwen4_exp", .loop_adapter = "a", .loop_passes = 1, .learn_conversations = true }) == null);
    for ([_]?u32{ null, 2 }) |t| try std.testing.expectStringStartsWith(family(F, .{ .dir = "d", .model_type = "qwen4_exp", .loop_adapter = "a", .loop_passes = t, .learn_conversations = true }) orelse "", "--loop-adapter at two passes");
}

test "--loop-cd-omega rides --loop-adapter: alone it is refused, with the adapter it opens at any passes" {
    const F = @import("flashnext").native;
    try std.testing.expectStringStartsWith(family(F, .{ .dir = "d", .model_type = "qwen4_exp", .loop_cd_omega = 0.15 }) orelse "", "--loop-cd-omega");
    for ([_]?u32{ null, 1, 3, 4 }) |t| try std.testing.expect(family(F, .{ .dir = "d", .model_type = "qwen4_exp", .loop_adapter = "a", .loop_passes = t, .loop_cd_omega = 0.15 }) == null);
    try std.testing.expectStringStartsWith(family(F, .{ .dir = "d", .model_type = "qwen4_exp", .loop_cd_ref_first = true }) orelse "", "--loop-cd-ref");
    for ([_]bool{ false, true }) |f| try std.testing.expect(family(F, .{ .dir = "d", .model_type = "qwen4_exp", .loop_adapter = "a", .loop_passes = 4, .loop_cd_omega = 0.15, .loop_cd_ref_first = f }) == null);
}

test "--learn-conversations opens Nemotron, GLM-5.3-Flash and a family whose states declare a disk image, no other" {
    const Other = struct {};
    const Imaged = struct {
        pub const kept_disk = struct {};
    };
    try std.testing.expect(family(Imaged, .{ .dir = "d", .model_type = "m", .learn_conversations = true }) == null);
    try std.testing.expect(family(@import("flashnext").native, .{ .dir = "d", .model_type = "qwen4_exp", .learn_conversations = true }) == null);
    const tp = family(@import("flashnext").native, .{ .dir = "d", .model_type = "qwen4_exp", .tp = 2, .drafts = false, .learn_conversations = true });
    try std.testing.expectStringStartsWith(tp orelse "", "--learn-conversations keeps one rank's");
    // the refusal is the kept states' flag, not a family's name: ranked states without it pass
    const OneRank = struct {
        pub const Options = struct { context: usize, rank: usize };
        pub const kept_disk = struct {
            pub const one_rank = true;
        };
    };
    const AllRanks = struct {
        pub const Options = struct { context: usize, rank: usize };
        pub const kept_disk = struct {};
    };
    try std.testing.expectStringStartsWith(family(OneRank, .{ .dir = "d", .model_type = "m", .tp = 2, .learn_conversations = true }) orelse "", "--learn-conversations keeps one rank's");
    try std.testing.expect(family(OneRank, .{ .dir = "d", .model_type = "m", .learn_conversations = true }) == null);
    try std.testing.expect(family(AllRanks, .{ .dir = "d", .model_type = "m", .tp = 2, .learn_conversations = true }) == null);
    try std.testing.expectStringStartsWith(family(Other, .{ .dir = "d", .model_type = "m", .learn_conversations = true }) orelse "", "--learn-conversations keeps");
    try std.testing.expect(family(nemotron.native, .{ .dir = "d", .model_type = "nemotron_h", .learn_conversations = true }) == null);
    try std.testing.expect(family(@import("glm_cuda").native, .{ .dir = "d", .model_type = "glm5_next", .learn_conversations = true }) == null);
    try std.testing.expect(family(@import("glm_cuda").native_dsa, .{ .dir = "d", .model_type = "glm_moe_dsa", .learn_conversations = true }) == null);
}

test "CUDA MTP controls respect window and probability bounds" {
    for ([_]u32{ 0, 8, 15, 23, 31 }) |n| {
        try std.testing.expect(backend(.{ .dir = "d", .model_type = "nemotron_h_omni", .mtp_drafts = n }) == null);
    }
    try std.testing.expect(backend(.{ .dir = "d", .model_type = "nemotron_h_omni", .mtp_drafts = 32 }) != null);
    for ([_]f64{ 0, 0.5, 1 }) |c| {
        try std.testing.expect(backend(.{ .dir = "d", .model_type = "nemotron_h", .mtp_confidence = c }) == null);
    }
    for ([_]f64{ -0.1, 1.1, std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64) }) |c| {
        try std.testing.expect(backend(.{ .dir = "d", .model_type = "nemotron_h", .mtp_confidence = c }) != null);
    }
}

test "CUDA MTP controls refuse unsupported families before device work" {
    for ([_][]const u8{ "glm5_next", "lfm2_vl" }) |model_type| {
        try std.testing.expect(backend(.{ .dir = "d", .model_type = model_type }) == null);
        try std.testing.expectStringStartsWith(backend(.{ .dir = "d", .model_type = model_type, .mtp_drafts = 0 }) orelse "", "--mtp-drafts");
    }
    try std.testing.expectStringStartsWith(backend(.{ .dir = "d", .model_type = "lfm2_vl", .mtp_confidence = 0 }) orelse "", "--mtp-drafts");
}

test "policy options are refused by families that do not implement them" {
    try std.testing.expect(backend(.{ .dir = "d", .model_type = "nemotron_h", .policy = "kv=fp8" }) != null);
    try std.testing.expect(backend(.{ .dir = "d", .model_type = "lfm2_vl", .policy = "kv=fp8" }) != null);
}

test "prompt precision: int8 is refused unless a CUDA family consumes the option" {
    const Bf16 = struct {
        pub const Options = struct {};
    };
    const Int8 = struct {
        pub const Options = struct { prompt_int8: bool = false };
    };
    const request: api.Open = .{ .dir = "d", .model_type = "m", .prompt_int8 = true };
    try std.testing.expectStringStartsWith(family(Bf16, request) orelse "", "--prompt-precision int8:");
    try std.testing.expect(family(Int8, request) == null);
    try std.testing.expect(family(Bf16, .{ .dir = "d", .model_type = "m" }) == null);
}

test "CUDA prompt cache admission: a promptless family accepts null and zero and refuses a positive budget" {
    const Promptless = struct {
        pub const keeps_no_prompts = true;
    };
    const Declined = struct {
        pub const keeps_no_prompts = false;
    };
    for ([_]?f64{ null, 0, 4 }) |gib| {
        const asked: api.Open = .{ .dir = "d", .model_type = "m", .prompt_cache_gib = gib };
        if ((gib orelse 0) > 0) {
            try std.testing.expectEqualStrings(no_prompts, family(Promptless, asked).?);
        } else try std.testing.expect(family(Promptless, asked) == null);
        try std.testing.expect(family(Declined, asked) == null);
    }
    try std.testing.expect(family(@import("lfm2_moe_cuda").native, .{ .dir = "d", .model_type = "lfm2_moe", .prompt_cache_gib = 4 }) == null);
}

test "--spill-gib and --checkpoint-slots open the families with a disk image; GLM takes slots, the rest refuse them by name" {
    const spilled: api.Open = .{ .dir = "d", .model_type = "m", .learn = "/s", .learn_conversations = true, .spill = .evicted, .keep = 2 };
    try std.testing.expect(backend(spilled) == null);
    try std.testing.expect(family(nemotron.native, spilled) == null);
    try std.testing.expect(family(@import("qwen35").native, spilled) == null);
    try std.testing.expect(family(@import("qwen35").native_moe, spilled) == null);
    try std.testing.expect(family(@import("flashnext").native, spilled) == null);
    const glm = @import("glm_cuda").native; // its states go to disk with --learn-conversations alone
    try std.testing.expectStringStartsWith(family(glm, spilled) orelse "", "--spill-gib keeps evicted states");
    const finish: api.Open = .{ .dir = "d", .model_type = "glm5_next", .learn = "/s", .learn_conversations = true, .spill = .finish };
    const slots: api.Open = .{ .dir = "d", .model_type = "glm5_next", .learn = "/s", .learn_conversations = true, .keep = 2 };
    try std.testing.expectStringStartsWith(family(glm, finish) orelse "", "--spill-gib: GLM-5.3-Flash ");
    try std.testing.expect(family(glm, slots) == null); // slots bounds the RAM entries beside the store
    try std.testing.expect(family(glm, .{ .dir = "d", .model_type = "glm5_next", .learn = "/s", .learn_conversations = true }) == null);
    const full = @import("glm_cuda").native_dsa; // the same store, named apart from Flash
    try std.testing.expectStringStartsWith(family(full, spilled) orelse "", "--spill-gib keeps evicted states");
    const full_open: api.Open = .{
        .dir = "d",
        .model_type = "glm_moe_dsa",
        .learn = "/s",
        .learn_conversations = true,
    };
    var full_finish = full_open;
    full_finish.spill = .finish;
    var full_slots = full_open;
    full_slots.keep = 2;
    const named = family(full, full_finish) orelse "";
    try std.testing.expectStringStartsWith(named, "--spill-gib: full GLM-5.3 ");
    try std.testing.expect(std.mem.indexOf(u8, named, "Flash") == null);
    try std.testing.expect(family(full, full_slots) == null);
    try std.testing.expect(family(full, full_open) == null);
    const Other = struct {};
    try std.testing.expectStringStartsWith(family(Other, spilled) orelse "", "--spill-gib keeps evicted states");
    try std.testing.expectStringStartsWith(backend(.{ .dir = "d", .model_type = "m", .keep = 2 }) orelse "", "--checkpoint-slots sets how many");
    try std.testing.expect(backend(.{ .dir = "d", .model_type = "m" }) == null);
}

test "GLM keeps its prompt states on disk with --learn-conversations alone, and refuses it with TF_GLM_KV_LIVE_HALF=1" {
    // TF_GLM_KV_LIVE_HALF's keeps omit the dead KDA half; they must never reach a store a server without the flag reads
    const glm = @import("glm_cuda").native;
    try std.testing.expect(@import("cuda_disk.zig").keptDisk(glm) == null);
    const spill: api.Open = .{ .dir = "d", .model_type = "glm5_next", .learn = "/s", .learn_conversations = true, .spill = .evicted };
    try std.testing.expectStringStartsWith(family(glm, spill) orelse "", "--spill-gib keeps evicted states");
    const learn: api.Open = .{ .dir = "d", .model_type = "glm5_next", .learn = "/s", .learn_conversations = true };
    try std.testing.expect(family(glm, learn) == null);
    const env = @import("sys").env;
    try std.testing.expectEqual(@as(c_int, 0), env.setenv("TF_GLM_KV_LIVE_HALF", "1", 1));
    defer _ = env.unsetenv("TF_GLM_KV_LIVE_HALF");
    try std.testing.expectStringStartsWith(family(glm, learn) orelse "", "--learn-conversations and TF_GLM_KV_LIVE_HALF=1");
}

/// The scopes this open's startup check covers, from its flags and model type.
fn startupFlags(o: api.Open) @import("sys").environment.Flags {
    const flashnext = @import("flashnext").native.model_type; // families/flashnext/cuda_lanes.zig declares it
    const gemma4 = @import("gemma4_cuda"); // the 12B (native) and the 31B (native31)
    const is_gemma4 = std.mem.eql(u8, o.model_type, gemma4.native.model_type) or std.mem.eql(u8, o.model_type, gemma4.native31.model_type);
    return .{ .cuda = true, .slide = o.slide, .device = o.device, .segments = o.segments, .flashnext = std.mem.eql(u8, o.model_type, flashnext), .gemma4 = is_gemma4 };
}

const TopkFixture = struct {
    pub fn get(_: @This(), key: []const u8) ?[]const u8 {
        return if (std.mem.eql(u8, key, "TF_FLASHNEXT_GPU_TOPK")) "yes" else null;
    }
};

test "the CUDA server's startup check covers the Flash Next table only for a Flash Next checkpoint" {
    const settings = @import("sys").environment;
    const flash: api.Open = .{ .dir = "d", .model_type = @import("flashnext").native.model_type };
    const other: api.Open = .{ .dir = "d", .model_type = "nemotron_h" };
    try std.testing.expect(startupFlags(flash).flashnext);
    try std.testing.expect(!startupFlags(other).flashnext);
    const why = try settings.refusal(std.testing.allocator, TopkFixture{}, startupFlags(flash));
    defer if (why) |w| std.testing.allocator.free(w);
    try std.testing.expectStringStartsWith(why.?, "TF_FLASHNEXT_GPU_TOPK");
    try std.testing.expect(try settings.refusal(std.testing.allocator, TopkFixture{}, startupFlags(other)) == null);
}

/// Validate CUDA settings and residency support before checkpoint or driver work at direct entry points.
pub fn startup(a: std.mem.Allocator, o: api.Open, problem: *[]const u8) !bool {
    const settings = @import("sys").environment;
    if (try settings.refusal(a, settings.Process{}, startupFlags(o))) |why| {
        problem.* = why;
        return true;
    }
    if (o.fsrRefusal("cuda")) |why| {
        problem.* = why;
        return true;
    }
    return false;
}

test "a rank outside its world and a world the family does not serve refuse by name before admission" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const fnx = @import("flashnext").native;
    try std.testing.expectEqualStrings(fnx.worlds.refusal, (try place(fnx, a, .{ .dir = "d", .model_type = "m", .tp = 3, .given = .{ .tp = true } })).?);
    try std.testing.expectEqualStrings("argument --rank: 1 is not below --tp 1", (try place(fnx, a, .{ .dir = "d", .model_type = "m", .rank = 1, .given = .{ .rank = true } })).?);
    try std.testing.expect(try place(fnx, a, .{ .dir = "d", .model_type = "m", .tp = 2, .rank = 1, .given = .{ .tp = true, .rank = true } }) == null);
    try std.testing.expect(try place(fnx, a, .{ .dir = "d", .model_type = "m" }) == null);
}

test "SenseNova loop: CUDA rejects unsupported modes" {
    const base: api.Open = .{ .dir = "d", .model_type = "sensenova_loop" };
    try std.testing.expect(backend(base) == null);
    var o = base;
    o.vision = .{};
    try std.testing.expectStringStartsWith(backend(o).?, "SenseNova Loop supports text only");
    o = base;
    o.drafter = "mtp";
    try std.testing.expect(backend(o) == null);
    try std.testing.expect(family(qwen35.native_loop, o) == null);
    o = base;
    o.mtp_drafts = 1;
    try std.testing.expectStringStartsWith(backend(o).?, "--mtp-drafts: this CUDA family");
    o = base;
    o.slide = true;
    try std.testing.expectStringStartsWith(backend(o).?, "SenseNova Loop does not support learning");
    o = base;
    o.learn_conversations = true;
    try std.testing.expectStringStartsWith(backend(o).?, "SenseNova Loop does not support learning");
    o = base;
    o.tp = 2;
    try std.testing.expectStringStartsWith(backend(o).?, "SenseNova Loop does not support pipeline");
    o = base;
    o.rank = 1;
    try std.testing.expectStringStartsWith(backend(o).?, "SenseNova Loop does not support pipeline");
    o = base;
    o.loops = 2;
    try std.testing.expect(family(qwen35.native_loop, o) == null);
    o.loops = 0;
    try std.testing.expectStringStartsWith(backend(o).?, "--loops:");
    o.loops = 5;
    try std.testing.expectStringStartsWith(backend(o).?, "--loops:");
}

test "SenseNova loop: drafter refusal uses the live family context and clears the startup callback" {
    try @import("cuda_drafted.zig").checkLoopDrafterRefusal();
}
