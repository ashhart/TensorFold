//! The lane core's facts of a loaded Flash Next model, pure so a host test drives them without a device.
const std = @import("std");
const lanes = @import("lanes");
const hip = @import("hip");
const serve = @import("hip_serve");
const cache = @import("cache.zig");

/// MTP drafts the HIP head takes at most: the window's rows less its pending token.
pub const mtp_max_drafts: u32 = cache.max_window - 1;

/// The policy's `--mtp-drafts` capped at the head's.
pub fn capDrafts(asked: u8) u32 {
    return @min(mtp_max_drafts, @as(u32, asked));
}

/// A shared round's copy window and a lone stream's first: the pending row and three copies; lone runs grow past it.
const shared_copy_rows = 4;

/// Most head drafts a stream chains in a shared round; a lone stream chains the policy's drafts.
pub const shared_chain_drafts = 3;

/// The lane core's facts of a loaded model: `drafting` names a head that drafts, `drafts` its capped chains.
pub fn factsFor(exact_width: u32, streams: usize, drafting: bool, drafts: u32) lanes.Model {
    return .{
        .exact_width = exact_width,
        .first_copy_rows = shared_copy_rows,
        .gpu_tokens = false,
        .mtp = drafting,
        .speculate = drafting,
        .speculate_early = false,
        .drafts = drafts,
        .shared_mtp_cap = if (drafting) shared_chain_drafts else 0,
        .hidden_rows = true,
        .batch_rows = @intCast(exact_width * streams),
        .max_streams = @intCast(streams),
        .draft_streams = drafting,
        .shared_heads = false, // no shared-round price table: a shared round would draft untimed at the widest grant
    };
}

/// Applies measured target window and shared-round costs to `m` (no-op when unmeasured).
pub fn applyCosts(m: *lanes.Model, c: *const serve.costs.Costs) void {
    if (c.windows > 0) {
        m.window_costs = c.window[0..c.windows];
        m.plain_guard = true;
        m.copy_guard = true;
    }
    if (c.shareds > 0) {
        m.shared_costs = c.shared[0..c.shareds];
        m.window_costs_lone = true;
    }
}

test "the shared round's copy window: the lane core takes three copies, a lone stream the whole window" {
    const a = std.testing.allocator;
    var cfg = try lanes.Config.init(a, factsFor(cache.max_window, 2, true, 3), cache.max_window, cache.max_window - 1);
    defer cfg.deinit(a);
    try std.testing.expectEqual(@as(u32, 3), cfg.first_copy);
    try std.testing.expectEqual(@as(u32, 7), cfg.max_copy);
    try std.testing.expectEqual(@as(u32, 4), cfg.base_width);
}

test "the extracted facts retain the loaded head drafting mode" {
    for ([_]bool{ false, true }) |drafting| {
        const facts = factsFor(cache.max_window, 2, drafting, 3);
        try std.testing.expectEqual(drafting, facts.draft_streams);
    }
}

test "untimed shared rounds keep head drafts out: only lone rounds draft" {
    const facts = factsFor(cache.max_window, 2, true, 3);
    try std.testing.expect(facts.draft_streams);
    try std.testing.expect(!facts.shared_heads);
    const a = std.testing.allocator;
    var cfg = try lanes.Config.init(a, facts, cache.max_window, cache.max_window - 1);
    defer cfg.deinit(a);
    try cfg.checkSharedPrices();
}

test "the facts cap shared chains at three, and the default policy asks the lane core for three drafts" {
    const a = std.testing.allocator;
    const asked: u32 = (hip.Policy{}).mtp.drafts;
    var cfg = try lanes.Config.init(a, factsFor(cache.max_window, 1, true, asked), cache.max_window, cache.max_window - 1);
    defer cfg.deinit(a);
    try std.testing.expectEqual(@as(u32, 3), cfg.most_drafts);
    try std.testing.expectEqual(@as(u32, 3), cfg.shared_mtp_cap);
    var deep = try lanes.Config.init(a, factsFor(cache.max_window, 1, true, 7), cache.max_window, cache.max_window - 1);
    defer deep.deinit(a);
    try std.testing.expectEqual(@as(u32, 7), deep.most_drafts);
    try std.testing.expectEqual(@as(u32, 3), deep.shared_mtp_cap);
}

test "without built-in MTP drafting, shared_mtp_cap stays zero so external drafters are not capped at three" {
    const a = std.testing.allocator;
    const plain = factsFor(cache.max_window, 2, false, 0);
    try std.testing.expectEqual(@as(u32, 0), plain.shared_mtp_cap);
    var cfg = try lanes.Config.init(a, plain, cache.max_window, cache.max_window - 1);
    defer cfg.deinit(a);
    try std.testing.expectEqual(@as(u32, 0), cfg.shared_mtp_cap);

    // Unmeasured costs leave facts unchanged.
    var untouched = plain;
    const empty: serve.costs.Costs = .{};
    applyCosts(&untouched, &empty);
    try std.testing.expect(!untouched.plain_guard and !untouched.copy_guard and !untouched.window_costs_lone);
    try std.testing.expectEqual(@as(usize, 0), untouched.window_costs.len);
    try std.testing.expectEqual(@as(usize, 0), untouched.shared_costs.len);
}
