//! Exact reply-end snapshot capture for single-Mac Flash Next Metal after clean decode completion.
const std = @import("std");
const api = @import("engine_api");
const tf = @import("tensorfold");
const fz = tf.flashnext_replay;
const fx = tf.flashnext_engine;
const pc = api.prompt_cache;
const Host = @import("flashnext_host.zig").Host;

/// Exact settled cache position for a completed Flash Next reply, or null when live state cannot be snapshotted.
pub fn replyStandPos(prompt_len: usize, emitted_len: usize, rounds: u64, min_rows: u32, has_mtp: bool, total_rounds: usize, ar_t: i32, extra_keep: usize, extra_width: usize, cap: usize) ?usize {
    if (emitted_len == 0) return null;
    if (rounds == 0) {
        if (has_mtp or emitted_len != 1 or prompt_len == 0 or prompt_len > cap) return null;
        return prompt_len;
    }
    if (total_rounds != rounds + 1) return null;
    if (has_mtp and (min_rows < 2 or extra_width < 2)) return null;
    if (ar_t < 0) return null;
    const t_end: usize = @intCast(ar_t);
    if (extra_keep > t_end) return null;
    const kv_len = t_end - extra_keep;
    if (kv_len + 1 != prompt_len + emitted_len or kv_len < 2 or kv_len > cap) return null;
    return kv_len;
}

/// Optional dual-fit pin so a client that strips reasoning still hits the pre-reply mark when both states fit.
pub fn pinReplyHistory(store: *const pc.Store, entry: *const pc.Entry, history: u32, at: u32) bool {
    if (entry.at != history) return false;
    var bytes = entry.bytes +| store.family.vtable.bytes(store.family.ptr, at);
    var slots: usize = 2;
    for (store.entries.items) |other| {
        if (other == entry) continue;
        if (other.borrowers == 0 and other.spill_pins == 0 and !store.keep_others) continue;
        bytes +|= other.bytes;
        slots +|= 1;
    }
    return bytes <= store.budget and slots <= store.most;
}

/// Snapshot Flash Next Metal reply-end state on non-TP clean finish before the next request resets the engine.
pub fn keep(h: *Host, r: *const api.Request, key: []const u32, emitted: []const u32, res: fx.Result) void {
    const store = if (h.cache) |*s| s else return;
    if (store.hold or h.eng.r.tp != null or h.eng.tree != null or emitted.len == 0) return;
    const e = h.eng;
    const m = e.m;
    var total_rounds: usize = 0;
    var ar_t: i32 = 0;
    var extra_keep: usize = 0;
    var extra_width: usize = 0;
    if (res.rounds > 0) {
        const ar = e.r.ar.b.slice(i32, fz.AR_WORDS);
        const rg = e.ring.slice(u32, fz.RING_WORDS * fx.RING);
        if (ar[2] <= 0) return;
        total_rounds = @intCast(ar[2]);
        ar_t = ar[1];
        const slot = ((total_rounds - 1) & (fx.RING - 1)) * fz.RING_WORDS;
        extra_keep = rg[slot];
        extra_width = rg[slot + 19];
    }
    const stands = replyStandPos(r.prompt.len, emitted.len, res.rounds, res.min_rows, m.has_mtp, total_rounds, ar_t, extra_keep, extra_width, m.cap) orelse return;
    const total_len = r.prompt.len + emitted.len;
    if (stands + store.rules.lookahead > total_len) return;
    const full_tokens = h.gpa.alloc(u32, total_len) catch return;
    defer h.gpa.free(full_tokens);
    @memcpy(full_tokens[0..r.prompt.len], r.prompt);
    @memcpy(full_tokens[r.prompt.len..], emitted);
    const full_key = if (key.len == r.prompt.len and key.ptr != r.prompt.ptr) h.gpa.dupe(u32, full_tokens) catch return else full_tokens;
    defer if (full_key.ptr != full_tokens.ptr) h.gpa.free(full_key);
    if (full_key.ptr != full_tokens.ptr) @memcpy(full_key[0..r.prompt.len], key);
    if (res.rounds > 0) {
        if ((total_rounds - 1) % 2 == 1) {
            const n = fz.PLE_TAIL * e.r.shape.wide() * 2;
            @memcpy(e.cins[0].b.contents()[e.cins[0].off..][0..n], e.cins[1].b.contents()[e.cins[1].off..][0..n]);
        }
        m.pos = stands;
        m.state = 0;
        m.state_row = 0;
        m.ple.hist = .{ full_tokens[stands - 2], full_tokens[stands - 1] };
    } else if (m.pos != stands) return;
    const prev_prompt = h.prompt;
    h.prompt = full_tokens;
    defer h.prompt = prev_prompt;
    const frame = fz.vis_prompt.frameKey(r.images);
    const prev_salt = store.salt;
    store.salt = r.cacheSalt();
    defer store.salt = prev_salt;
    const target: u32 = if (r.history_len > 0) (if (r.history_len == r.prompt.len and store.rules.lookahead > 0) @intCast(r.prompt.len -| store.rules.lookahead) else r.history_len) else 0;
    const pin = if (target > 0 and target < stands) blk: {
        const prev_q, const prev_f = .{ store.image_query, store.image_frame };
        store.image_query, store.image_frame = .{ r.images, frame };
        defer {
            store.image_query, store.image_frame = .{ prev_q, prev_f };
        }
        const probe = full_key[0..@min(full_key.len, @as(usize, target) + @max(@as(usize, 1), store.rules.lookahead))];
        const entry = store.find(probe, r.chunks, &.{}) orelse break :blk null;
        break :blk if (pinReplyHistory(store, entry, target, @intCast(stands))) entry else null;
    } else null;
    if (pin) |entry| entry.borrowers += 1;
    defer if (pin) |entry| {
        entry.borrowers -= 1;
    };
    _ = store.keepBornFrame(full_key, r.bornLen(), @intCast(stands), null, r.chunks, &.{}, r.images, frame);
}

test "status after a reply finishes: Flash Next reply keep exact stand position" {
    const t = std.testing;
    try t.expectEqual(@as(?usize, 14), replyStandPos(10, 5, 2, 2, true, 3, 16, 2, 2, 1024));
    try t.expectEqual(@as(?usize, null), replyStandPos(10, 5, 2, 2, true, 3, 17, 2, 2, 1024));
    try t.expectEqual(@as(?usize, null), replyStandPos(10, 5, 2, 1, true, 3, 16, 2, 2, 1024));
    try t.expectEqual(@as(?usize, null), replyStandPos(10, 5, 2, 2, true, 3, 16, 2, 1, 1024));
    try t.expectEqual(@as(?usize, 14), replyStandPos(10, 5, 2, 1, false, 3, 16, 2, 1, 1024));
    try t.expectEqual(@as(?usize, null), replyStandPos(10, 1, 0, 1, true, 0, 0, 0, 0, 1024));
    try t.expectEqual(@as(?usize, 10), replyStandPos(10, 1, 0, 1, false, 0, 0, 0, 0, 1024));
    try t.expectEqual(@as(?usize, null), replyStandPos(10, 0, 1, 2, false, 2, 10, 1, 2, 1024));
}
