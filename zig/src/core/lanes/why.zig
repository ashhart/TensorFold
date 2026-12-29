//! Why a begun stream resumed no deeper (#3686): the same reason names the reply's report.
const std = @import("std");

/// One reason a request; the names are /metrics labels, so the set is fixed.
pub const Reason = enum(u8) {
    none, // resumed as deep as any kept or remembered prompt shares, within SLACK tokens
    cold, // nothing kept shares the prompt
    too_short, // the prompt is below the family's shortest kept prompt
    bypass, // no lookup: a prompt-only, prompt-logprobs or untaught request, past the window, or a failed lookup
    prompt_changed, // the prompt parts from a kept prompt at `shared`, outside a reply the engine wrote
    reply_changed, // it parts inside a reply the engine wrote: the template re-rendered the model's own output
    image_changed, // an image at `shared` differs (another picture, or the same one re-sized)
    frame_changed, // a kept state matches the tokens, but the family's image frame differs
    rows_changed, // a kept state matches the tokens, but its decoded rows' arithmetic differs
    ends_inside, // a kept state matches, but the prompt ends inside it: a state must leave a row to compute
    off_grid, // a kept state matches, but not at one of this request's chunk starts
    between_marks, // the prompt extends a kept prompt, but no state was kept between the resume point and `shared`
    evicted, // the deeper state was removed for room
    shed, // the deeper state was removed under memory pressure
    expired, // the deeper state expired (the backend dropped it, or a peer could not resume it)
    cleared, // the deeper state went when the weights changed
    not_kept, // the deeper state was never kept: memory pressure, the budget, promised room, or a failed save
    restore_failed, // the deeper state was found, but its restore was refused
    incompatible, // the deeper state exists but its representation cannot serve this request's drafted mode
};
pub const reasons = std.enums.values(Reason).len;

/// Tokens a re-rendered generation prompt may differ by and still count as resumed as deep as anything kept.
pub const SLACK = 32;

/// A request's reason, `shared` (N) the longest prefix it shares with a kept or remembered prompt.
pub const Why = struct {
    reason: Reason = .bypass,
    shared: u32 = 0,
    resumed: u32 = 0, // planned at lookup; `ended` makes it what the backend restored (cached_tokens)

    /// The tokens resumed less than planned: the backend refused the restore.
    pub fn ended(w: Why, resumed: u32) Why {
        return .{ .reason = if (resumed < w.resumed) .restore_failed else w.reason, .shared = @max(w.shared, resumed), .resumed = resumed };
    }

    pub fn lost(w: Why) u32 {
        return w.shared -| w.resumed;
    }
};
