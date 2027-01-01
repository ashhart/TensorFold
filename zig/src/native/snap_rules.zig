//! A family's prompt cache rules and copies from its `snap_*` decls: backend-neutral, for CUDA and Metal alike.
const std = @import("std");
const api = @import("engine_api");

/// Any row, the head one token on (Nemotron's); a family's snap_grid, snap_lookahead, warm_quiet, snap_fork, snap_tail.
pub fn cacheRules(comptime F: type) api.prompt_cache.Rules {
    var rules: api.prompt_cache.Rules = .{ .lookahead = 1, .min_prompt = 0 };
    if (@hasDecl(F, "snap_lookahead")) rules.lookahead = F.snap_lookahead;
    const own_warm = !@hasDecl(F, "request_starts_warm_quiet"); // else only its CUDA host store warms (cuda_snaps.zig)
    if (own_warm and @hasDecl(F, "warm_quiet")) rules.warm = .waits;
    if (own_warm and @hasDecl(F, "warm_usable")) rules.warm_usable = F.warm_usable;
    if (own_warm and @hasDecl(F, "keep_reply") and F.keep_reply and @hasDecl(F, "any_endpoint_qualified") and F.any_endpoint_qualified) rules.any_endpoint = true;
    if (@hasDecl(F, "snap_history_prefix")) rules.reasoning_strip_preserves_prefix = F.snap_history_prefix;
    if (@hasDecl(F, "snap_fork")) rules.fork = F.snap_fork; // opt-in, a family at a time after its device check
    if (@hasDecl(F, "snap_tail")) rules.tail = if (@import("core").profile.lookup(F.snap_tail)) |v| std.mem.eql(u8, v, "1") else false;
    // A family whose pass keeps a state at any row keeps the request's proven message starts by default.
    if (@hasDecl(F, "snap_message_starts")) rules.message_starts = F.snap_message_starts;
    if (@hasDecl(F, "snap_message_starts") and @hasDecl(F, "model_type") and std.mem.eql(u8, F.model_type, "qwen4_exp"))
        rules.message_starts = @import("sys").environment.read(u8, "TF_FLASHNEXT_MESSAGE_STARTS", rules.message_starts) catch rules.message_starts;
    if (@hasDecl(F, "snap_intermediate")) { // a chunk-invariant family's opt-in ladder of intermediate checkpoints
        rules.intermediate = F.snap_intermediate.tokens;
        rules.intermediate_most = F.snap_intermediate.most;
    }
    if (@hasDecl(F, "snap_grid")) {
        rules.planned = true;
        rules.grid = F.snap_grid;
    }
    return rules;
}

/// The family's `snap_*` copies and `image`, its disk rows (null: none); a container-level value, so the pointer holds.
pub fn Snaps(comptime F: type, comptime image: ?*const api.prompt_cache.rows.Image) type {
    return struct {
        pub const vtable: api.prompt_cache.Snapshots.VTable = .{
            .bytes = F.snap_bytes,
            .save = F.snap_save,
            .restore = F.snap_restore,
            .drop = F.snap_drop,
            .reclaimable = if (@hasDecl(F, "snap_reclaimable")) F.snap_reclaimable else null,
            .pool_pages = if (@hasDecl(F, "snap_pool_pages")) F.snap_pool_pages else null,
            .draftable = if (@hasDecl(F, "snap_draftable")) F.snap_draftable else null,
            .draftable_at = if (@hasDecl(F, "snap_draftable_at")) F.snap_draftable_at else null,
            .disk_draftable = if (@hasDecl(F, "snap_disk_draftable")) F.snap_disk_draftable else null,
            .representation_aware = if (@hasDecl(F, "snap_representation_aware")) F.snap_representation_aware else null,
            .rows = image,
            .charged = if (@hasDecl(F, "snap_charged")) F.snap_charged else null,
            .spare = if (@hasDecl(F, "snap_spare")) F.snap_spare else null,
            .trim = if (@hasDecl(F, "snap_trim")) F.snap_trim else null,
            .reuses = if (@hasDecl(F, "snap_reuses")) F.snap_reuses else null,
        };
    };
}

// A chunk-invariant family's rows do not depend on where a pass cuts, so it keeps message starts by default.
pub fn snapInvariant(comptime F: type) bool {
    return @hasDecl(F, "snap_cut_invariant") and F.snap_cut_invariant;
}

/// Request-start spacing: invariant families use their grid; other families retain their opt-in switch.
pub fn requestStep(comptime F: type) u32 {
    if (snapInvariant(F)) return if (@hasDecl(F, "snap_grid")) F.snap_grid else F.prompt_rows;
    if (!@hasDecl(F, "request_starts_switch")) return 0; // each family names its own opt-in, so it turns on alone
    return requestStepFor(F, @import("profile").lookup(F.request_starts_switch));
}

/// Only exact 1 turns message starts on; the family's `request_starts_default_on` cannot.
pub fn requestStepFor(comptime F: type, value: ?[]const u8) u32 {
    if (value) |v| {
        if (!std.mem.eql(u8, v, "1")) return 0;
    } else if (!@hasDecl(F, "request_starts_default_on") or !F.request_starts_default_on) return 0;
    return if (@hasDecl(F, "request_starts") and F.request_starts) F.snap_grid else 0;
}
