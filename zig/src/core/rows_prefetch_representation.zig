//! Representation-aware lookup of pending disk writes and learned rows.
const pc = @import("prompt_cache.zig");
const modes = @import("cache_modes.zig");
const rows_store = @import("rows_store.zig");
const write = @import("rows_write.zig");
const select = @import("rows_select.zig");
const Name = @import("rows_chain.zig").Name;

/// A pending write that can satisfy this request's snapshot representation.
pub fn writingFor(s: *pc.Store, prompt: []const u32, starts: []const u32, spans: []const modes.Span, drafted: bool) ?Name {
    const r = s.disk orelse return null;
    const w = r.worker orelse return null;
    const have = s.findFor(prompt, starts, spans, drafted);
    var at: u32 = if (have) |e| e.at else 0;
    var name: ?Name = null;
    var jobs: [write.io.max_jobs]?*write.io.Job = undefined;
    w.cancellations(&jobs);
    for (jobs) |job| if (job) |j| {
        if (j.generation != w.generation.load(.acquire) or j.at <= at) continue;
        if (!s.diskDraftCompatibleFor(j.at, drafted)) continue;
        if (s.most == 0 or r.blankBytes(j.at) > s.budget) continue;
        const state: rows_store.State = .{ .name = j.name, .at = j.at, .tokens = j.tokens, .spans = j.spans, .starts = j.starts, .own = 0, .rows = 0, .used = 0, .shared = j.shared };
        if (!r.matches(&state, prompt, starts, spans)) continue;
        name = j.name;
        at = j.at;
    };
    return name;
}

/// The learned state this representation would restore now (null: none or it would not fit).
pub fn chooseFor(s: *pc.Store, prompt: []const u32, starts: []const u32, spans: []const modes.Span, drafted: bool) ?usize {
    const r = s.disk orelse return null;
    const i = select.chooseFor(s, prompt, starts, spans, s.findFor(prompt, starts, spans, drafted), drafted).restore orelse return null;
    if (r.blankBytes(r.states.items[i].at) > s.budget or s.most == 0) return null;
    return i;
}
