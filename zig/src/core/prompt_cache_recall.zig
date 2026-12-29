//! Disk imprint recall for prompt_cache.Store: loads a learned state longer than `have` into RAM.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const imprint = @import("prompt_imprint.zig");
const modes = @import("cache_modes.zig");
const images = @import("cache_images.zig");
const index = @import("prompt_cache_index.zig");
const policy = @import("prompt_cache_policy.zig");
const learned = @import("prompt_learn.zig");

/// A learned state on disk longer than `have`, read back as a shared entry; else `have` (none, or reading failed).
pub fn recall(s: *pc.Store, prompt: []const u32, born: u32, starts: []const u32, spans: []const modes.Span, have: ?*pc.Entry) ?*pc.Entry {
    const im = s.imprint orelse return have;
    const read = s.family.vtable.read orelse return have;
    const Eligible = struct {
        fn accepts(store: *const pc.Store, at: u32) bool {
            return store.diskDraftCompatible(at);
        }
    };
    const m = @import("prompt_imprint_best.zig").bestWhere(
        imprint.Meta,
        im.metas.items,
        prompt,
        starts,
        s.rules.planned,
        if (have) |x| x.at else 0,
        s,
        Eligible.accepts,
    ) orelse return have;
    if (s.image_frame != 0 or !images.diskSafe(m.tokens) or !images.equal(&.{}, s.image_query orelse &.{}, @intCast(m.tokens.len))) return have;
    if (!modes.equal(&.{}, spans, m.at)) return have; // the request decodes rows the learned prompt pass prefilled
    const bytes = s.family.vtable.bytes(s.family.ptr, m.at);
    while (bytes <= s.budget and (s.held + s.spare() + bytes > s.budget or s.entries.items.len >= s.most)) {
        s.remove(@import("rows_pin.zig").victimOthersAt(s, have, prompt, born, bytes, 1, m.at, s.diskDraftCompatibleFor(m.at, true)) orelse return have);
        s.counts.evicted += 1;
    }
    if (bytes > s.budget) return have;
    const e = s.gpa.create(pc.Entry) catch return have;
    e.* = .{ .tokens = &.{}, .at = m.at, .saved = undefined, .bytes = bytes, .born = born, .used = s.clock, .seen = .of(s, m.tokens, &.{}, m.starts, m.at), .last = &.{}, .shared = true, .recalled = true };
    e.tokens = s.gpa.dupe(u32, m.tokens) catch return @import("prompt_anchors.zig").dropRecalled(s, e, have, false);
    e.last = s.gpa.dupe(u32, prompt) catch return @import("prompt_anchors.zig").dropRecalled(s, e, have, false);
    const key = m.key;
    e.saved = read(s.family.ptr, im.dir, key, m.at) catch |err| {
        pc.why.restoreFailed(s, prompt, e.tokens.len, e.at, pc.why.queryKey(s, e.tokens, e.at, spans));
        pc.note("reading the learned {d} tokens failed ({s}); forgotten, a later pass learns them again", .{ e.at, @errorName(err) });
        learned.unlearn(s, im, key);
        return @import("prompt_anchors.zig").dropRecalled(s, e, have, false);
    };
    e.draftable = s.savedDraftable(e.saved);
    if (!s.draftCompatible(e)) return @import("prompt_anchors.zig").dropRecalled(s, e, have, true);
    im.touch(key);
    index.add(s, e) catch return @import("prompt_anchors.zig").dropRecalled(s, e, have, true);
    policy.link(s, e);
    s.held += bytes;
    if (!@import("builtin").is_test) std.log.info("prompt cache: read {d} learned tokens from disk", .{m.at});
    return e;
}
