//! Keep a prompt snapshot within the unpromised budget and protect queued resumptions.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const Store = pc.Store;
const Entry = pc.Entry;
const modes = @import("cache_modes.zig");
const images = @import("cache_images.zig");
const learned = @import("prompt_learn.zig");
const index = @import("prompt_cache_index.zig");
const policy = @import("prompt_cache_policy.zig");
const others = @import("prompt_cache_others.zig");
const rows = @import("rows_store.zig");
const chain = @import("rows_chain.zig");
const note = pc.note;
const sharedKey = pc.Store.sharedKey;

fn saveWithTrim(s: *Store, owner: ?*anyopaque, at: u32, bytes: u64) !pc.Saved {
    const f = s.family;
    return f.vtable.save(f.ptr, owner, at) catch |err| {
        if (s.reservation_guard != null) return err;
        if (err != error.OutOfMemory and err != (f.vtable.pressure_error orelse return err)) return err;
        const trim = f.vtable.trim orelse return err;
        const spare = s.spare();
        if (spare == 0 or bytes > s.budget -| s.held) return err;
        trim(f.ptr, 0);
        if (s.spare() >= spare or bytes > s.budget -| s.held -| s.spare()) return err;
        return f.vtable.save(f.ptr, owner, at);
    };
}

pub const Kept = struct { ok: bool, ticket: ?chain.Name = null };

pub fn keepBorn(s: *Store, prompt: []const u32, born: u32, at: u32, owner: ?*anyopaque, starts: []const u32, spans: []const modes.Span) bool {
    var ticket: ?chain.Name = null;
    if (place(s, prompt, born, at, owner, starts, spans, &ticket)) return true;
    pc.why.refused(s, prompt, at, spans); // a later prompt on this path says not_kept, not cold
    return false;
}

/// Keep and return the exact queued durable point when a disk write was accepted.
pub fn keepBornPoint(s: *Store, prompt: []const u32, born: u32, at: u32, owner: ?*anyopaque, starts: []const u32, spans: []const modes.Span) Kept {
    var ticket: ?chain.Name = null;
    const ok = place(s, prompt, born, at, owner, starts, spans, &ticket);
    if (!ok) pc.why.refused(s, prompt, at, spans);
    return .{ .ok = ok, .ticket = ticket };
}

/// The state at `at` kept, or the same one touched; false when nothing was kept.
fn place(s: *Store, prompt: []const u32, born: u32, at: u32, owner: ?*anyopaque, starts: []const u32, spans: []const modes.Span, ticket: *?chain.Name) bool {
    s.collectExpired();
    const n = @as(usize, at) + s.rules.lookahead;
    if (at == 0 or n > prompt.len or s.hold) return false;
    s.clock += 1;
    const shared = if (s.keep_spliced) false else std.mem.indexOfScalar(u64, s.shared_keys.items, sharedKey(prompt[0..n])) != null;
    const draftable = s.draftableAt(at, s.draft_query);
    for (s.entries.items) |e| if (!e.expired and e.salt == s.salt and (!e.remote or s.keep_remote) and (!e.spliced or s.keep_spliced) and e.at == at and std.mem.eql(u32, e.tokens, prompt[0..n]) and modes.equal(e.decode_spans, spans, at) and images.matches(s, e)) {
        if (!s.representationSufficientFor(e, at, s.draft_query)) continue;
        if (s.disk) |r| {
            if (!e.remote and !e.spliced) {
                if (r.second_sight.enabledNow()) {
                    rows.write.queuedGenPoint(r, e, starts, keepGen(s), ticket);
                } else if (rows.write.durableName(r, e, starts)) |name| {
                    ticket.* = name;
                }
            }
        }
        e.used = e.seen.touch(s.clock); // the same state again: no copy
        e.shared = e.shared or (shared and !e.spliced);
        @import("prompt_cache_decay.zig").kept(s, e, prompt);
        e.rewind = e.rewind or (at == s.active_rewind_at and sharedKey(e.tokens) == s.active_rewind_key);
        e.branched = e.branched or (at == s.active_fork_at and sharedKey(e.tokens) == s.active_fork_key);
        e.anchor = e.anchor or (at == s.active_anchor_at and sharedKey(e.tokens) == s.active_anchor_key);
        if (shared and !e.remote and !e.spliced) learned.learn(s, e, starts);
        return true;
    };
    const image_noted = s.disk != null and rows.write.imageNoted(s, prompt[0..n]);
    const image_ids = images.prefix(s.gpa, s.image_query orelse &.{}, @intCast(n)) catch |err| return s.fail(at, err);
    var owns_images = true;
    defer if (owns_images) s.gpa.free(image_ids);
    const decoded = modes.prefix(s.gpa, spans, at) catch |err| return s.fail(at, err);
    var owns_decoded = true;
    defer if (owns_decoded) s.gpa.free(decoded);
    const bytes = s.family.vtable.bytes(s.family.ptr, at);
    if ((!s.family.vtable.compressed_ram and bytes > s.budget) or s.most == 0 or s.budget == 0) {
        s.counts.refused += 1;
        if (!s.confidential_keep) s.ring.note(s.salt, prompt[0..n], at, .not_kept);
        note("kept nothing at {d} tokens: {d} MiB passes the {d} MiB budget{s}", .{ at, bytes >> 20, s.budget >> 20, if (bytes > s.budget) s.over else "" });
        return false;
    }
    const promised = if (s.reservation_guard) |g| g.promised else @import("prompt_cache_reserve.zig").Room{};
    const limit = s.budget -| promised.bytes;
    const slots = s.most -| promised.slots;
    if (s.family.vtable.compressed_ram) return placeCompressed(s, prompt, born, at, owner, starts, n, shared, image_noted, image_ids, decoded, &owns_images, &owns_decoded, bytes, limit, slots, ticket);
    if (s.reservation_guard != null) {
        const can = @import("prompt_cache_reserve.zig").evictable(s, null, prompt, .after_fence);
        // Only a charged-state family can use reusable storage for less than its conservative byte estimate.
        const reuse = promised.bytes == 0 and s.family.vtable.reuses != null and s.family.vtable.charged != null;
        if (bytes > limit or slots == 0 or (!reuse and s.held -| can.bytes + bytes > limit) or
            s.entries.items.len - can.slots >= slots)
        {
            if (!s.confidential_keep) s.ring.note(s.salt, prompt[0..n], at, .not_kept);
            return s.fail(at, error.CachePromised);
        }
    }
    // Use fitting spare storage, otherwise make room for new storage.
    while (s.entries.items.len > 0) {
        if (s.family.vtable.reuses) |f| if (s.entries.items.len < slots and (promised.bytes == 0 or s.held + bytes <= limit) and f(s.family.ptr, at)) break;
        const free_ = s.spare();
        if (s.held + free_ + bytes <= limit and s.entries.items.len < slots) break;
        if (free_ > 0) {
            if (s.family.vtable.trim) |f| f(s.family.ptr, limit -| s.held -| bytes); // trim unusable spare first
            if (s.spare() < free_) continue;
        }
        s.remove(@import("rows_pin.zig").victimOthersAt(s, null, prompt, born, bytes, 1, at, draftable) orelse {
            if (!s.confidential_keep) s.ring.note(s.salt, prompt[0..n], at, .not_kept);
            return if (s.keep_others) others.refuse(s, at, bytes) else s.fail(at, error.CacheBorrowed);
        });
        s.counts.evicted += 1;
    }
    if (bytes > limit or slots == 0) {
        if (!s.confidential_keep) s.ring.note(s.salt, prompt[0..n], at, .not_kept);
        return s.fail(at, error.CachePromised);
    }
    if (s.entries.items.len == 0) if (s.family.vtable.trim) |f| f(s.family.ptr, limit -| bytes);
    const e = s.gpa.create(Entry) catch return s.fail(at, error.OutOfMemory);
    const last = s.gpa.dupe(u32, prompt) catch { // one copy: the state's tokens are its prefix
        s.gpa.destroy(e);
        return s.fail(at, error.OutOfMemory);
    };
    const saved = saveWithTrim(s, owner, at, bytes) catch |err| {
        @import("prompt_cache_lifetime.zig").freeTokens(s, last);
        s.gpa.destroy(e);
        return s.fail(at, err);
    };
    const charged = if (s.family.vtable.charged) |f| f(s.family.ptr, saved) else bytes;
    e.* = .{ .salt = s.salt, .image_noted = image_noted, .tokens = last[0..n], .images = image_ids, .image_frame = s.image_frame, .decode_spans = decoded, .at = at, .saved = saved, .draftable = s.savedDraftable(saved), .bytes = charged, .born = born, .used = s.clock, .seen = .of(s, last[0..n], decoded, starts, at), .last = last, .shared = shared, .rewind = at == s.active_rewind_at and sharedKey(last[0..n]) == s.active_rewind_key, .branched = at == s.active_fork_at and sharedKey(last[0..n]) == s.active_fork_key, .anchor = at == s.active_anchor_at and sharedKey(last[0..n]) == s.active_anchor_key, .intermediate = @import("prompt_intermediate.zig").is(s.rules, prompt.len, at), .own = last, .remote = s.keep_remote, .spliced = s.keep_spliced };
    owns_decoded = false;
    owns_images = false;
    index.add(s, e) catch {
        s.free(e);
        return s.fail(at, error.OutOfMemory);
    };
    policy.link(s, e);
    @import("prompt_cache_decay.zig").kept(s, e, prompt);
    s.held += charged;
    s.counts.kept += 1;
    if (!e.remote and !e.spliced) @import("prompt_cache_remote.zig").retireTwins(s, e); // the engine's own copy hides remote twins
    if (shared and !e.remote and !e.spliced) learned.learn(s, e, starts);
    if (s.disk) |r| if (!e.remote and !e.spliced) rows.write.queuedGenPoint(r, e, starts, keepGen(s), ticket); // remote and spliced states never spill to disk
    @import("prompt_cache_lifetime.zig").consolidate(s, e);
    if (s.family.vtable.trim) |f| f(s.family.ptr, s.budget -| s.held); // spare storage only within the budget's room
    return true;
}

fn placeCompressed(
    s: *Store,
    prompt: []const u32,
    born: u32,
    at: u32,
    owner: ?*anyopaque,
    starts: []const u32,
    n: usize,
    shared: bool,
    image_noted: bool,
    image_ids: []images.Identity,
    decoded: []modes.Span,
    owns_images: *bool,
    owns_decoded: *bool,
    raw_bytes: u64,
    limit: u64,
    slots: usize,
    ticket: *?chain.Name,
) bool {
    const saved = saveWithTrim(s, owner, at, raw_bytes) catch |err| return s.fail(at, err);
    const charged = if (s.family.vtable.charged) |f| f(s.family.ptr, saved) else raw_bytes;
    if (charged > s.budget) {
        s.family.vtable.drop(s.family.ptr, saved);
        s.counts.refused += 1;
        if (!s.confidential_keep) s.ring.note(s.salt, prompt[0..n], at, .not_kept);
        return false;
    }
    if (s.reservation_guard != null) {
        const can = @import("prompt_cache_reserve.zig").evictable(s, null, prompt, .after_fence);
        if (charged > limit or slots == 0 or s.held -| can.bytes + charged > limit or s.entries.items.len - can.slots >= slots) {
            s.family.vtable.drop(s.family.ptr, saved);
            if (!s.confidential_keep) s.ring.note(s.salt, prompt[0..n], at, .not_kept);
            return s.fail(at, error.CachePromised);
        }
    }
    while (s.entries.items.len > 0) {
        const free_ = s.spare();
        if (s.held + free_ + charged <= limit and s.entries.items.len < slots) break;
        if (free_ > 0) {
            if (s.family.vtable.trim) |f| f(s.family.ptr, limit -| s.held -| charged);
            if (s.spare() < free_) continue;
        }
        s.remove(@import("rows_pin.zig").victimOthersAt(s, null, prompt, born, charged, 1, at, s.draftableAt(at, s.draft_query)) orelse {
            s.family.vtable.drop(s.family.ptr, saved);
            if (!s.confidential_keep) s.ring.note(s.salt, prompt[0..n], at, .not_kept);
            return if (s.keep_others) others.refuse(s, at, charged) else s.fail(at, error.CacheBorrowed);
        });
        s.counts.evicted += 1;
    }
    if (charged > limit or slots == 0) {
        s.family.vtable.drop(s.family.ptr, saved);
        if (!s.confidential_keep) s.ring.note(s.salt, prompt[0..n], at, .not_kept);
        return s.fail(at, error.CachePromised);
    }
    const e = s.gpa.create(Entry) catch {
        s.family.vtable.drop(s.family.ptr, saved);
        return s.fail(at, error.OutOfMemory);
    };
    const last = s.gpa.dupe(u32, prompt) catch {
        s.family.vtable.drop(s.family.ptr, saved);
        s.gpa.destroy(e);
        return s.fail(at, error.OutOfMemory);
    };
    e.* = .{ .salt = s.salt, .image_noted = image_noted, .tokens = last[0..n], .images = image_ids, .image_frame = s.image_frame, .decode_spans = decoded, .at = at, .saved = saved, .draftable = s.savedDraftable(saved), .bytes = charged, .born = born, .used = s.clock, .seen = .of(s, last[0..n], decoded, starts, at), .last = last, .shared = shared, .rewind = at == s.active_rewind_at and sharedKey(last[0..n]) == s.active_rewind_key, .branched = at == s.active_fork_at and sharedKey(last[0..n]) == s.active_fork_key, .anchor = at == s.active_anchor_at and sharedKey(last[0..n]) == s.active_anchor_key, .intermediate = @import("prompt_intermediate.zig").is(s.rules, prompt.len, at), .own = last, .remote = s.keep_remote, .spliced = s.keep_spliced };
    owns_decoded.* = false;
    owns_images.* = false;
    index.add(s, e) catch {
        s.free(e);
        return s.fail(at, error.OutOfMemory);
    };
    policy.link(s, e);
    @import("prompt_cache_decay.zig").kept(s, e, prompt);
    s.held += charged;
    s.counts.kept += 1;
    if (!e.remote and !e.spliced) @import("prompt_cache_remote.zig").retireTwins(s, e);
    if (shared and !e.remote and !e.spliced) learned.learn(s, e, starts);
    if (s.disk) |r| if (!e.remote and !e.spliced) rows.write.queuedGenPoint(r, e, starts, keepGen(s), ticket);
    @import("prompt_cache_lifetime.zig").consolidate(s, e);
    if (s.family.vtable.trim) |f| f(s.family.ptr, s.budget -| s.held);
    return true;
}

fn keepGen(s: *Store) u64 {
    if (s.request_gen != 0) return s.request_gen;
    s.next_request += 1;
    return s.next_request;
}
