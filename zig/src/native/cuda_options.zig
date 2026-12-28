//! A CUDA family's options from the serve flags it takes: its ranks, images and videos, NVFP4 precision and fp8 caches.
const std = @import("std");
const api = @import("engine_api");

/// Sets what `o` asks of `F` in `opts`, plus `bound` when `F.Options` carries it.
pub fn setBound(comptime F: type, o: api.Open, opts: *F.Options, bound: anytype, problem: *[]const u8) bool {
    if (!set(F, o, opts, problem)) return false;
    if (@hasField(F.Options, "bound")) opts.bound = bound;
    return true;
}

/// Sets what `o` asks of `F` in `opts`; false with `problem` set when F cannot take a flag given (--precision).
pub fn set(comptime F: type, o: api.Open, opts: *F.Options, problem: *[]const u8) bool {
    const requested = if (comptime @hasDecl(F, "requestedLanes")) F.requestedLanes(o.lanes, o.lanes_fixed) catch |err| {
        problem.* = F.explain(null, err) orelse @errorName(err);
        return false;
    } else o.lanes;
    if (@hasField(F.Options, "slide_forget")) opts.slide_forget = api.pocket_usage.enabled(o.slide, o.slide_forget);
    if (@hasField(F.Options, "mtp_drafts")) opts.mtp_drafts = o.mtp_drafts;
    if (@hasField(F.Options, "mtp_confidence")) opts.mtp_confidence = o.mtp_confidence;
    if (@hasField(F.Options, "mtp_drafts") and o.mtp_drafts == 0) opts.drafts = false;
    if (@hasField(F.Options, "lanes")) opts.lanes = requested;
    if (@hasField(F.Options, "lanes_fixed")) opts.lanes_fixed = o.lanes_fixed;
    if (@hasField(F.Options, "one_stream")) opts.one_stream = o.lanes == 1;
    if (@hasField(F.Options, "prompt_cache_gib")) opts.prompt_cache_gib = o.prompt_cache_gib; // Flash Next: TF_KV_SHARE
    if (o.moe_top_k) |r| {
        if (r < 1 or r > 256) {
            problem.* = "--moe-top-k takes a routed-expert count from 1 to 256";
            return false;
        }
        if (comptime @hasField(F.Options, "moe_top_k")) opts.moe_top_k = @intCast(r) else {
            problem.* = "--moe-top-k: this family serves its checkpoint's routed width only";
            return false;
        }
    }
    if (@hasField(F.Options, "rank")) {
        opts.tp = @intCast(o.tp);
        opts.rank = @intCast(o.rank);
        opts.master = if (o.master.len > 0) o.master else null;
        opts.master_port = o.master_port;
    }
    if (@hasField(F.Options, "launch_from")) opts.launch_from = o.launch_from;
    if (comptime @hasField(F.Options, "vision")) {
        if (o.vision) |vo| {
            const own: ?u32 = comptime if (@hasDecl(F, "default_image_tokens")) F.default_image_tokens else null;
            opts.vision = .{ .image_tokens = if (vo.image_tokens_set) vo.image_tokens else own orelse vo.image_tokens, .max_images = vo.max_images };
            // a family that reads videos takes the counts its tower holds (Nemotron Omni's only a token budget)
            const L = @typeInfo(@FieldType(F.Options, "vision")).optional.child;
            if (comptime @hasField(L, "video_tokens")) opts.vision.?.video_tokens = vo.video_tokens;
            if (comptime @hasField(L, "max_videos")) opts.vision.?.max_videos = vo.max_videos;
            if (comptime @hasField(L, "max_frames")) opts.vision.?.max_frames = vo.max_frames;
        }
    }
    if (o.variant) |variant| {
        if (comptime @hasField(F.Options, "variant")) opts.variant = variant else {
            problem.* = "--variant: this family has no checkpoint manifest profiles";
            return false;
        }
    }
    if (o.precision) |p| {
        if (!@hasField(F.Options, "precision")) {
            problem.* = "--precision: this CUDA family reads no NVFP4 checkpoint; serve it without --precision";
            return false;
        }
        opts.precision = std.meta.stringToEnum(@typeInfo(@TypeOf(opts.precision)).optional.child, @tagName(p)) orelse {
            problem.* = "--precision: unknown value for this CUDA family; serve without --precision or with --precision full";
            return false;
        };
    }
    if (o.embedding_residency) |p| {
        if (comptime @hasField(F.Options, "embedding_residency")) {
            opts.embedding_residency = std.meta.stringToEnum(@FieldType(F.Options, "embedding_residency"), @tagName(p)) orelse {
                problem.* = "--embedding-residency: this CUDA family does not accept the selected embedding residency";
                return false;
            };
        } else {
            problem.* = "--embedding-residency: this CUDA family does not support mapped host embedding rows";
            return false;
        }
    }
    if (comptime @hasField(F.Options, "embedding_residency_explicit")) opts.embedding_residency_explicit = o.embedding_residency != null;
    if (comptime @hasField(F.Options, "drafter")) opts.drafter = o.drafter;
    if (comptime @hasField(F.Options, "drafter_bits")) opts.drafter_bits = o.drafter_bits;
    if (comptime @hasField(F.Options, "rope_yarn")) opts.rope_yarn = o.rope_yarn;
    if (@hasField(F.Options, "kv8")) opts.kv8 = o.kv8;
    if (@hasField(F.Options, "prompt_int8")) opts.prompt_int8 = o.prompt_int8;
    if (@hasField(F.Options, "loops")) opts.loops = o.loops;
    if (@hasField(F.Options, "loop_adapter")) opts.loop_adapter = o.loop_adapter;
    if (@hasField(F.Options, "loop_passes")) if (o.loop_passes) |t| {
        opts.loop_passes = t;
    };
    if (@hasField(F.Options, "loop_cd_omega")) opts.loop_cd_omega = o.loop_cd_omega;
    if (@hasField(F.Options, "loop_cd_ref_first")) opts.loop_cd_ref_first = o.loop_cd_ref_first;
    if (@hasField(F.Options, "rank_disk") and api.profile.localPageDisk()) {
        if (!o.learn_conversations or o.learn == null or o.confidential or (std.fmt.parseInt(u16, api.profile.given(.TF_KV_PAGE_SHM) orelse "0", 10) catch 0) != 0) {
            problem.* = "TF_KV_PAGE_DISK=rank needs disk learning on every rank, without confidential mode or shared memory";
            return false;
        }
        opts.rank_disk = .{ .root = o.learn.?, .limits = .{ .cap = @intFromFloat(o.learn_gib * (1 << 30)), .daily = @intFromFloat(o.learn_daily_gib * (1 << 30)), .floor = @intFromFloat(o.learn_min_free_gib * (1 << 30)) } };
    }
    if (@hasField(F.Options, "learn_conversations")) opts.learn_conversations = o.learn_conversations;
    return true;
}

test "mtp policy: native options forward positive controls and preserve the explicit zero switch" {
    const F = struct {
        pub const Options = struct { drafts: bool = true, mtp_drafts: ?u32 = null, mtp_confidence: ?f64 = null };
    };
    var opts: F.Options = .{};
    var why: []const u8 = "";
    try std.testing.expect(set(F, .{ .dir = "", .model_type = "nemotron_h", .mtp_drafts = 2, .mtp_confidence = 0.5 }, &opts, &why));
    try std.testing.expectEqual(@as(?u32, 2), opts.mtp_drafts);
    try std.testing.expectEqual(@as(?f64, 0.5), opts.mtp_confidence);
    try std.testing.expect(opts.drafts);
    opts = .{};
    try std.testing.expect(set(F, .{ .dir = "", .model_type = "nemotron_h", .mtp_drafts = 0 }, &opts, &why));
    try std.testing.expect(!opts.drafts);
}

test "native family options forward lane counts and fixedness only when declared" {
    const Counted = struct {
        pub const Options = struct { lanes: u32 = 1 };
    };
    const Fixed = struct {
        pub const Options = struct { lanes: u32 = 1, lanes_fixed: bool = false };
    };
    var why: []const u8 = "";
    var counted: Counted.Options = .{};
    var fixed: Fixed.Options = .{};
    const request: api.Open = .{ .dir = "", .model_type = "kolibri1", .lanes = 7, .lanes_fixed = true };
    try std.testing.expect(set(Counted, request, &counted, &why));
    try std.testing.expect(set(Fixed, request, &fixed, &why));
    try std.testing.expectEqual(@as(u32, 7), counted.lanes);
    try std.testing.expectEqual(@as(u32, 7), fixed.lanes);
    try std.testing.expect(fixed.lanes_fixed);
}

test "--prompt-cache-gib reaches a family that declares it, unset as unset (Flash Next's TF_KV_SHARE decides by it)" {
    const F = struct {
        pub const Options = struct { prompt_cache_gib: ?f64 = 1 };
    };
    var why: []const u8 = "";
    var opts: F.Options = .{};
    for ([_]?f64{ 0, 2.5, null }) |g| {
        try std.testing.expect(set(F, .{ .dir = "d", .model_type = "qwen4_exp", .prompt_cache_gib = g }, &opts, &why));
        try std.testing.expectEqual(g, opts.prompt_cache_gib);
    }
}

test "prompt precision: family options receive both explicit int8 and default bf16" {
    const F = struct {
        pub const Options = struct { prompt_int8: bool = false };
    };
    var why: []const u8 = "";
    var opts: F.Options = .{ .prompt_int8 = true };
    for ([_]bool{ false, true, false }) |on| {
        try std.testing.expect(set(F, .{ .dir = "d", .model_type = "qwen3_5", .prompt_int8 = on }, &opts, &why));
        try std.testing.expectEqual(on, opts.prompt_int8);
    }
}

test "embedding residency is forwarded only to families that implement it" {
    const Supported = struct {
        pub const Options = struct { embedding_residency: enum { auto, device, host } = .auto, embedding_residency_explicit: bool = false };
    };
    const Unsupported = struct {
        pub const Options = struct {};
    };
    var supported: Supported.Options = .{};
    var unsupported: Unsupported.Options = .{};
    var why: []const u8 = "";
    try std.testing.expect(set(Supported, .{ .dir = "d", .model_type = "qwen3_5", .embedding_residency = .host }, &supported, &why));
    try std.testing.expectEqual(@as(@TypeOf(supported.embedding_residency), .host), supported.embedding_residency);
    try std.testing.expect(supported.embedding_residency_explicit);
    supported = .{};
    try std.testing.expect(set(Supported, .{ .dir = "d", .model_type = "qwen3_5" }, &supported, &why));
    try std.testing.expect(!supported.embedding_residency_explicit);
    try std.testing.expect(set(Supported, .{ .dir = "d", .model_type = "qwen3_5", .embedding_residency = .auto }, &supported, &why));
    try std.testing.expect(supported.embedding_residency_explicit);
    try std.testing.expect(!set(Unsupported, .{ .dir = "d", .model_type = "other", .embedding_residency = .host }, &unsupported, &why));
    try std.testing.expect(std.mem.indexOf(u8, why, "does not support") != null);
}

test "full-only precision: checkpoint is unknown before a family can load or allocate" {
    const Full = struct {
        pub const Options = struct { precision: ?enum { full } = null };
    };
    var opts: Full.Options = .{};
    var why: []const u8 = "";
    try std.testing.expect(set(Full, .{ .dir = "d", .model_type = "qwen3_5", .precision = .full }, &opts, &why));
    try std.testing.expectEqual(@as(?@typeInfo(@TypeOf(opts.precision)).optional.child, .full), opts.precision);
    try std.testing.expect(!set(Full, .{ .dir = "d", .model_type = "qwen3_5", .precision = .checkpoint }, &opts, &why));
    try std.testing.expect(std.mem.indexOf(u8, why, "unknown") != null);
    const Both = struct {
        pub const Options = struct { precision: ?enum { checkpoint, full } = null };
    };
    var existing: Both.Options = .{};
    try std.testing.expect(set(Both, .{ .dir = "d", .model_type = "nemotron_h", .precision = .checkpoint }, &existing, &why));
    try std.testing.expectEqual(@as(?@typeInfo(@TypeOf(existing.precision)).optional.child, .checkpoint), existing.precision);
}

test "fact usage: native CUDA options require both slide and explicit forgetting" {
    const F = struct {
        pub const Options = struct { slide_forget: bool = true };
    };
    for ([_]bool{ false, true }) |slide| for ([_]bool{ false, true }) |forget| {
        var o: F.Options = .{};
        var why: []const u8 = "";
        const request: api.Open = .{ .dir = "d", .model_type = "nemotron_h", .slide = slide, .slide_forget = forget };
        try std.testing.expect(set(F, request, &o, &why));
        try std.testing.expectEqual(slide and forget, o.slide_forget);
        try std.testing.expectEqual(slide and forget, api.pocket_usage.enabled(request.slide, request.slide_forget));
    };
}

test "--moe-top-k: a routed width reaches a family that declares it, and is refused by name elsewhere" {
    const Routed = struct {
        pub const Options = struct { moe_top_k: u32 = 0 };
    };
    const Plain = struct {
        pub const Options = struct { lanes: u32 = 8 };
    };
    var why: []const u8 = "";
    var routed: Routed.Options = .{};
    var plain: Plain.Options = .{};
    // unset keeps the checkpoint's own width
    try std.testing.expect(set(Routed, .{ .dir = "d", .model_type = "minimax_m3_vl" }, &routed, &why));
    try std.testing.expectEqual(@as(u32, 0), routed.moe_top_k);
    for ([_]i64{ 1, 4, 256 }) |r| {
        routed = .{};
        try std.testing.expect(set(Routed, .{ .dir = "d", .model_type = "minimax_m3_vl", .moe_top_k = r }, &routed, &why));
        try std.testing.expectEqual(@as(u32, @intCast(r)), routed.moe_top_k);
    }
    // the range is checked whatever the family declares
    for ([_]i64{ 0, -1, 257 }) |r| {
        try std.testing.expect(!set(Routed, .{ .dir = "d", .model_type = "minimax_m3_vl", .moe_top_k = r }, &routed, &why));
        try std.testing.expectEqualStrings("--moe-top-k takes a routed-expert count from 1 to 256", why);
        try std.testing.expect(!set(Plain, .{ .dir = "d", .model_type = "qwen4_moe", .moe_top_k = r }, &plain, &why));
        try std.testing.expectEqualStrings("--moe-top-k takes a routed-expert count from 1 to 256", why);
    }
    // a family without the field refuses an explicit width instead of dropping it
    try std.testing.expect(!set(Plain, .{ .dir = "d", .model_type = "qwen4_moe", .moe_top_k = 2 }, &plain, &why));
    try std.testing.expectEqualStrings("--moe-top-k: this family serves its checkpoint's routed width only", why);
    try std.testing.expect(set(Plain, .{ .dir = "d", .model_type = "qwen4_moe" }, &plain, &why));
}
