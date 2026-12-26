//! What the page tiers call a request's pages and cuts, and which of its cuts a request may resume.
const std = @import("std");
const radix = @import("prompt_radix.zig");
const chain = @import("rows_chain.zig");

pub const Name = chain.Name;
/// Digests of the checkpoint and of all else that decides a page's bits.
pub const Identity = struct { checkpoint: Name, profile: Name };

/// What every name hashes first: the identity, the tenant, and how the store cuts its pages.
pub fn keying(s: *const radix.Store, id: Identity, page_bytes: u64, q: radix.Query) chain.Keying {
    var sha = std.crypto.hash.sha2.Sha256.init(.{});
    sha.update("radix-page-context-v1");
    sha.update(&id.checkpoint);
    sha.update(&id.profile);
    const values = [_]u64{ q.namespace, @intFromBool(q.salt != null), q.salt orelse 0, q.frame, s.tree.per, page_bytes, s.rules.grid };
    sha.update(std.mem.sliceAsBytes(&values));
    return .{ .identity = 0, .context = sha.finalResult(), .block = @intCast(s.rules.page), .lookahead = s.rules.lookahead, .planned = s.rules.planned, .grid = s.rules.grid };
}

/// Whether the key names all that the request's rows depend on: one word a token, no image and no frame.
pub fn whole(q: radix.Query) bool {
    return q.key.len == q.prompt_len and q.images.len == 0 and q.frame == 0;
}

/// The name of the request's state at `at`; its key must hold the store's lookahead past it.
pub fn cut(s: *const radix.Store, k: chain.Keying, q: radix.Query, at: u32) Name {
    return chain.state(k, q.key[0 .. at + s.rules.lookahead], &.{}, q.starts, at);
}

/// Whether a chunk of the request starts at this page edge: a planned store resumes nowhere else.
pub fn resumes(s: *const radix.Store, q: radix.Query, at: u32) bool {
    if (!s.rules.planned) return true;
    return if (q.starts.len > 0) std.mem.indexOfScalar(u32, q.starts, at) != null else at % s.rules.grid == 0;
}

/// The last page edge the request may resume, with its lookahead and one token left to prefill; 0 for none.
pub fn last(s: *const radix.Store, q: radix.Query) u32 {
    const page: u32 = @intCast(s.rules.page);
    var at = (q.prompt_len -| @max(1, s.rules.lookahead)) / page * page;
    while (at > 0 and !resumes(s, q, at)) at -= page;
    return at;
}
