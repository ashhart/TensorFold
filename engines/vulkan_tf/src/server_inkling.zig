//! Inkling prefix snapshots and ordered generation for the Vulkan server.
const Tokenizer = @import("tokenizer.zig").Tokenizer;
const gpu = @import("gpu.zig");
const inkling2 = @import("inkling2.zig");
const model_mod = @import("model.zig");
const os = @import("os.zig");
const paged_kv = @import("paged_kv.zig");
const samp_mod = @import("sampler.zig");
const std = @import("std");

pub fn ink2PrefixReuseLen(
    prev_tokens: []const u32,
    prompt_tokens: []const u32,
    model_pos: u32,
    has_pending_dspark_commit: bool,
    enable_prefix_cache: bool,
) usize {
    if (!enable_prefix_cache) return 0;
    if (has_pending_dspark_commit) return 0;
    if (prev_tokens.len == 0) return 0;
    if (prompt_tokens.len <= prev_tokens.len) return 0;
    if (@as(usize, model_pos) != prev_tokens.len) return 0;
    if (!std.mem.eql(u32, prompt_tokens[0..prev_tokens.len], prev_tokens)) return 0;
    return prev_tokens.len;
}

pub const Inkling2SystemPrefixes = struct {
    shared: usize = 0,
    full: usize = 0,
};

pub fn findInkling2SharedPrefixBytes(rendered: []const u8) usize {
    const system = "<|message_system|>";
    const text = system ++ "<|content_text|>";
    const end_message = "<|end_message|>";
    var offset: usize = 0;
    while (std.mem.startsWith(u8, rendered[offset..], system)) {
        const end = std.mem.indexOfPos(u8, rendered, offset + system.len, end_message) orelse break;
        const block = rendered[offset..end];
        if (std.mem.startsWith(u8, block, text)) {
            const body = block[text.len..];
            // OpenAI-compatible OMP providers can coalesce the system blocks.
            for (0..body.len) |i| {
                if (i != 0 and body[i - 1] != '\n') continue;
                if (std.mem.startsWith(u8, body[i..], "<project-context>") or
                    std.mem.startsWith(u8, body[i..], "<memories>"))
                {
                    return if (i == 0) offset else offset + text.len + i;
                }
            }
        }
        offset = end + end_message.len;
    }
    return 0;
}

pub fn findInkling2SystemPrefixEnd(tok: *const Tokenizer, prompt_ids: []const u32) usize {
    const sys_id = tok.piece_to_id.get("<|message_system|>") orelse return 0;
    const end_id = tok.piece_to_id.get("<|end_message|>") orelse return 0;
    var i: usize = 0;
    while (i < prompt_ids.len and prompt_ids[i] == sys_id) {
        const end = std.mem.indexOfScalarPos(u32, prompt_ids, i + 1, end_id) orelse break;
        i = end + 1;
    }
    return i;
}

pub fn shouldSaveInk2Snapshot(new_len: usize, cur_len: usize, max_snap_toks: usize) bool {
    if (new_len < 512 or new_len > max_snap_toks) return false;
    if (cur_len == 0) return true;
    return (new_len >= 2048) or (new_len * 2 >= cur_len);
}

pub const Inkling2Snapshots = struct {
    const recent_prompt = 4;
    const shared_prefix = recent_prompt + 1;
    const branch_start = shared_prefix + 2;
    const branch_count = 8;
    pub const default_max_tokens = 65536;

    // System prefixes are ordered by recency, independently of the last conversation.
    entries: [branch_start + branch_count]?inkling2.PrefixSnapshot = @splat(null),
    next_branch: usize = 0,
    disk_path: ?[]u8 = null,
    disk_pending: bool = true,
    max_tokens: usize = default_max_tokens,

    fn bestMatch(self: *const Inkling2Snapshots, prompt: []const u32, live_len: usize) ?usize {
        var best: ?usize = null;
        var best_len = live_len;
        for (&self.entries, 0..) |*slot, i| {
            const snap = if (slot.*) |*s| s else continue;
            const len = snap.tokens.len;
            if (len > best_len and len < prompt.len and std.mem.eql(u32, prompt[0..len], snap.tokens)) {
                best = i;
                best_len = len;
            }
        }
        return best;
    }

    fn touch(self: *Inkling2Snapshots, i: usize) void {
        if (i == shared_prefix + 1) {
            std.mem.swap(?inkling2.PrefixSnapshot, &self.entries[shared_prefix], &self.entries[i]);
            return;
        }
        if (i >= recent_prompt or i == 0) return;
        const snap = self.entries[i];
        std.mem.copyBackwards(?inkling2.PrefixSnapshot, self.entries[1 .. i + 1], self.entries[0..i]);
        self.entries[0] = snap;
    }

    fn storeSystem(self: *Inkling2Snapshots, a: std.mem.Allocator, ctx: *gpu.Context, snap: inkling2.PrefixSnapshot) void {
        var keep: usize = 0;
        var tokens = snap.tokens.len;
        while (keep < recent_prompt - 1) : (keep += 1) {
            const existing = if (self.entries[keep]) |*s| s else break;
            tokens += existing.tokens.len;
            if (tokens > self.max_tokens) break;
        }
        for (self.entries[keep..recent_prompt]) |*slot| {
            if (slot.*) |*old| old.deinit(a, ctx);
            slot.* = null;
        }
        std.mem.copyBackwards(?inkling2.PrefixSnapshot, self.entries[1 .. keep + 1], self.entries[0..keep]);
        self.entries[0] = snap;
    }

    pub fn storeShared(self: *Inkling2Snapshots, a: std.mem.Allocator, ctx: *gpu.Context, snap: inkling2.PrefixSnapshot) void {
        const newest = &self.entries[shared_prefix];
        const oldest = &self.entries[shared_prefix + 1];
        if (oldest.*) |*old| old.deinit(a, ctx);
        oldest.* = newest.*;
        if (oldest.*) |*old| {
            if (old.tokens.len + snap.tokens.len > self.max_tokens) {
                old.deinit(a, ctx);
                oldest.* = null;
            }
        }
        newest.* = snap;
    }

    fn storeBranch(self: *Inkling2Snapshots, a: std.mem.Allocator, ctx: *gpu.Context, snap: inkling2.PrefixSnapshot) void {
        const slot = &self.entries[branch_start + self.next_branch];
        if (slot.*) |*old| old.deinit(a, ctx);
        slot.* = snap;
        self.next_branch = (self.next_branch + 1) % branch_count;
    }
};

pub fn runInkling2Generate(
    a: std.mem.Allocator,
    m: *inkling2.Inkling2Model,
    prompt_ids: []const u32,
    opts: model_mod.GenOptions,
    draft_depth: u32,
    enable_prefix_cache: bool,
    prev_tokens: ?*std.ArrayListUnmanaged(u32),
    cb: model_mod.TokenCallback,
    user_data: ?*anyopaque,
) !model_mod.GenStats {
    return runInkling2GenerateEx(a, m, prompt_ids, opts, draft_depth, enable_prefix_cache, prev_tokens, null, .{}, cb, user_data);
}

pub fn runInkling2GenerateEx(
    a: std.mem.Allocator,
    m: *inkling2.Inkling2Model,
    prompt_ids: []const u32,
    opts: model_mod.GenOptions,
    draft_depth: u32,
    enable_prefix_cache: bool,
    prev_tokens: ?*std.ArrayListUnmanaged(u32),
    snaps: ?*Inkling2Snapshots,
    prefixes: Inkling2SystemPrefixes,
    cb: model_mod.TokenCallback,
    user_data: ?*anyopaque,
) !model_mod.GenStats {
    const t_total0 = os.nowMs();
    const ms = m.stats();
    const max_toks: u32 = @intCast(@min(@as(usize, opts.max_tokens), @as(usize, ms.max_context) -| prompt_ids.len));
    const sp = opts.sampling;
    const has_penalties = (sp.repetition_penalty != 1.0 and sp.repetition_penalty > 0.0) or
        sp.frequency_penalty != 0.0 or sp.presence_penalty != 0.0;
    const force_dspark_greedy = blk: {
        if (os.getEnv("VULKAN_TF_DSPARK_GREEDY")) |raw| {
            const trimmed = std.mem.trim(u8, raw, " \t\r\n");
            if (std.mem.eql(u8, trimmed, "1")) break :blk true;
        }
        break :blk false;
    };
    const is_greedy = force_dspark_greedy or ((sp.temperature <= 1e-6) and !has_penalties);

    var rng = samp_mod.Rng.init(sp.seed);
    var recent: std.ArrayList(u32) = .empty;
    defer recent.deinit(a);
    if (has_penalties) try recent.appendSlice(a, prompt_ids);

    errdefer if (prev_tokens) |pt| pt.clearRetainingCapacity();

    const live_cached: usize = if (prev_tokens) |pt|
        ink2PrefixReuseLen(pt.items, prompt_ids, m.pos, m.pending_dspark_commit != null, enable_prefix_cache)
    else
        0;

    const best_snap_idx = if (enable_prefix_cache and snaps != null)
        snaps.?.bestMatch(prompt_ids, live_cached)
    else
        null;

    const tp0 = os.nowMs();
    var cached_tokens: usize = 0;
    if (best_snap_idx) |si| {
        const sn = &snaps.?.entries[si].?;
        try m.restorePrefixSnapshot(sn);
        cached_tokens = sn.tokens.len;
        if (prev_tokens) |pt| {
            pt.clearRetainingCapacity();
            pt.appendSlice(a, sn.tokens) catch pt.clearRetainingCapacity();
        }
        snaps.?.touch(si);
    } else if (live_cached > 0) {
        cached_tokens = live_cached;
    } else {
        if (prev_tokens) |pt| pt.clearRetainingCapacity();
        m.reset();
    }

    var prefilled = cached_tokens;
    if (enable_prefix_cache) {
        if (snaps) |cache| {
            const shared_end = prefixes.shared;
            const persist_shared = cache.disk_pending and cache.disk_path != null and shared_end >= 512;
            if (persist_shared) cache.disk_pending = false;
            if (shared_end > prefilled and shared_end < prompt_ids.len and
                shouldSaveInk2Snapshot(shared_end, 0, cache.max_tokens))
            {
                try m.prefill(prompt_ids[prefilled..shared_end], false);
                prefilled = shared_end;
                if (m.savePrefixSnapshot(a, prompt_ids[0..shared_end])) |snap| {
                    cache.storeShared(a, m.ctx, snap);
                    if (persist_shared) {
                        m.writeSharedPrefixSnapshot(cache.disk_path.?, &cache.entries[Inkling2Snapshots.shared_prefix].?) catch {
                            os.writeStderr("[PREFIX] Could not save shared Inkling prefix\n");
                        };
                    }
                } else |_| {}
            }
            const cur_s0_len = if (cache.entries[0]) |s0| s0.tokens.len else 0;
            if (prefixes.full > prefilled and prefixes.full < prompt_ids.len and
                shouldSaveInk2Snapshot(prefixes.full, cur_s0_len, cache.max_tokens))
            {
                try m.prefill(prompt_ids[prefilled..prefixes.full], false);
                prefilled = prefixes.full;
                if (m.savePrefixSnapshot(a, prompt_ids[0..prefixes.full])) |snap| {
                    cache.storeSystem(a, m.ctx, snap);
                } else |_| {}
            }
            if (m.global_pages != null and prompt_ids.len > 512) {
                // Retain exact recurrent state at recent complete page boundaries.
                // Keep earlier cold prefill at its normal chunk size.
                const last_page = (prompt_ids.len - 1) / paged_kv.page_tokens;
                const first_page = @max(prefilled / paged_kv.page_tokens + 1, last_page -| (Inkling2Snapshots.branch_count - 1));
                if (first_page <= last_page) {
                    for (first_page..last_page + 1) |page| {
                        const end = page * paged_kv.page_tokens;
                        if (end < 512) continue;
                        try m.prefill(prompt_ids[prefilled..end], false);
                        prefilled = end;
                        if (m.savePrefixSnapshot(a, prompt_ids[0..end])) |snap| {
                            cache.storeBranch(a, m.ctx, snap);
                        } else |_| {}
                    }
                }
            }
        }
    }
    try m.prefill(prompt_ids[prefilled..], true);
    if (prev_tokens) |pt| {
        pt.appendSlice(a, prompt_ids[cached_tokens..]) catch pt.clearRetainingCapacity();
    }

    if (enable_prefix_cache) {
        if (snaps) |cache| {
            const recent_slot = &cache.entries[Inkling2Snapshots.recent_prompt];
            const cur_s1_len: usize = if (recent_slot.*) |s1| s1.tokens.len else 0;
            const keep_s1 = (prompt_ids.len > prefixes.full) and shouldSaveInk2Snapshot(prompt_ids.len, cur_s1_len, cache.max_tokens);
            if (keep_s1) {
                if (m.savePrefixSnapshot(a, prompt_ids)) |new_s1| {
                    if (recent_slot.*) |*old_s1| old_s1.deinit(a, m.ctx);
                    recent_slot.* = new_s1;
                } else |_| {}
            }
        }
    }

    var next_tok: u32 = if (max_toks == 0)
        0
    else if (is_greedy)
        try m.argmaxNext()
    else
        try m.sampleNext(sp, &rng, if (has_penalties) recent.items else &.{});
    const prefill_ms = os.nowMs() - tp0;

    var generated: u32 = 0;
    var spec_steps: u64 = 0;
    var spec_drafted: u64 = 0;
    var spec_accepted: u64 = 0;
    const eff_depth: u32 = if (draft_depth == 0) 7 else std.math.clamp(draft_depth, 1, 7);

    const td0 = os.nowMs();
    if (m.hasDSpark()) {
        if (generated < max_toks and (!opts.stop_on_eos or next_tok != ms.eos_id)) {
            const keep_first = if (cb) |f| f(user_data, next_tok) else true;
            if (keep_first) {
                if (has_penalties) try recent.append(a, next_tok);
                generated += 1;
                var cur_tok = next_tok;
                var step_buf: [8]u32 = undefined;
                while (generated < max_toks) {
                    const rem: usize = @intCast(max_toks - generated);
                    const slice = step_buf[0..@min(step_buf.len, rem)];
                    const sr = if (is_greedy)
                        try m.forwardSpeculativeStep(cur_tok, eff_depth, slice)
                    else
                        try m.forwardSpeculativeStepSampled(cur_tok, eff_depth, sp, &rng, if (has_penalties) recent.items else &.{}, slice);
                    spec_steps += 1;
                    spec_drafted += sr.drafted;
                    spec_accepted += sr.accepted;
                    if (prev_tokens) |pt| {
                        if (sr.count > 0 and pt.items.len + sr.count == @as(usize, m.pos)) {
                            pt.append(a, cur_tok) catch pt.clearRetainingCapacity();
                            if (sr.count > 1 and pt.items.len > 0) {
                                pt.appendSlice(a, slice[0 .. sr.count - 1]) catch pt.clearRetainingCapacity();
                            }
                        } else {
                            pt.clearRetainingCapacity();
                        }
                    }
                    var stop_now = false;
                    for (slice[0..sr.count]) |t| {
                        if (opts.stop_on_eos and t == ms.eos_id) {
                            stop_now = true;
                            break;
                        }
                        if (cb) |f| {
                            if (!f(user_data, t)) {
                                stop_now = true;
                                break;
                            }
                        }
                        if (has_penalties) try recent.append(a, t);
                        generated += 1;
                        if (generated >= max_toks) break;
                    }
                    if (stop_now or sr.count == 0) break;
                    cur_tok = slice[sr.count - 1];
                }
            }
        }
        m.flushDSpark() catch {
            if (prev_tokens) |pt| pt.clearRetainingCapacity();
        };
    } else {
        while (generated < max_toks) {
            if (opts.think) |b| next_tok = b.pick(next_tok); // a spent thinking budget's close replaces the draw
            if (opts.stop_on_eos and next_tok == ms.eos_id) break;
            if (cb) |f| {
                if (!f(user_data, next_tok)) break;
            }
            if (opts.think) |b| b.commit(next_tok);
            if (has_penalties) try recent.append(a, next_tok);
            generated += 1;
            if (generated >= max_toks) break;
            try m.decodeStep(next_tok, true);
            if (prev_tokens) |pt| {
                if (pt.items.len + 1 == @as(usize, m.pos)) {
                    pt.append(a, next_tok) catch pt.clearRetainingCapacity();
                } else {
                    pt.clearRetainingCapacity();
                }
            }
            next_tok = if (is_greedy)
                try m.argmaxNext()
            else
                try m.sampleNext(sp, &rng, if (has_penalties) recent.items else &.{});
        }
    }
    const decode_ms = os.nowMs() - td0;
    const total_ms = os.nowMs() - t_total0;
    const decode_steps: u32 = if (generated > 1) generated - 1 else 0;
    const tps: f64 = if (decode_steps > 0 and decode_ms > 0.0)
        @as(f64, @floatFromInt(decode_steps)) / (decode_ms / 1000.0)
    else
        0.0;

    return .{
        .prompt_tokens = @intCast(prompt_ids.len),
        .completion_tokens = generated,
        .rounds = if (spec_steps > 0) @intCast(spec_steps) else generated,
        .drafts_accepted = @intCast(spec_accepted),
        .drafts_proposed = @intCast(spec_drafted),
        .cached_tokens = @intCast(cached_tokens),
        .prefill_ms = prefill_ms,
        .decode_ms = decode_ms,
        .total_ms = total_ms,
        .tok_per_sec = tps,
    };
}

test "inkling2 multi-turn prefix reuse matcher" {
    const prev = [_]u32{ 10, 20, 30, 40 };
    const next_ok = [_]u32{ 10, 20, 30, 40, 50, 60 };
    const next_same = [_]u32{ 10, 20, 30, 40 };
    const next_short = [_]u32{ 10, 20 };
    const next_mismatch = [_]u32{ 10, 20, 99, 40, 50 };

    try std.testing.expectEqual(@as(usize, 4), ink2PrefixReuseLen(&prev, &next_ok, 4, false, true));
    try std.testing.expectEqual(@as(usize, 0), ink2PrefixReuseLen(&prev, &next_ok, 4, false, false));
    try std.testing.expectEqual(@as(usize, 0), ink2PrefixReuseLen(&prev, &next_ok, 4, true, true));
    try std.testing.expectEqual(@as(usize, 0), ink2PrefixReuseLen(&prev, &next_ok, 3, false, true));
    try std.testing.expectEqual(@as(usize, 0), ink2PrefixReuseLen(&prev, &next_ok, 5, false, true));
    try std.testing.expectEqual(@as(usize, 0), ink2PrefixReuseLen(&.{}, &next_ok, 0, false, true));
    try std.testing.expectEqual(@as(usize, 0), ink2PrefixReuseLen(&prev, &next_same, 4, false, true));
    try std.testing.expectEqual(@as(usize, 0), ink2PrefixReuseLen(&prev, &next_short, 4, false, true));
    try std.testing.expectEqual(@as(usize, 0), ink2PrefixReuseLen(&prev, &next_mismatch, 4, false, true));
}

test "inkling2 prefix snapshot eviction protects anchors from short side prompts" {
    const cap: usize = 65536;
    try std.testing.expect(!shouldSaveInk2Snapshot(256, 0, cap));
    try std.testing.expect(shouldSaveInk2Snapshot(640, 0, cap));
    try std.testing.expect(shouldSaveInk2Snapshot(12000, 0, cap));
    try std.testing.expect(!shouldSaveInk2Snapshot(640, 12000, cap));
    try std.testing.expect(!shouldSaveInk2Snapshot(1500, 12000, cap));
    try std.testing.expect(shouldSaveInk2Snapshot(12000, 28667, cap));
    try std.testing.expect(shouldSaveInk2Snapshot(12500, 12000, cap));
    try std.testing.expect(!shouldSaveInk2Snapshot(70000, 12000, cap));
}

test "inkling2 system snapshots retain a reused prefix across other sessions" {
    const a = std.testing.allocator;
    var ctx: gpu.Context = undefined;
    var cache: Inkling2Snapshots = .{};
    defer for (&cache.entries) |*slot| {
        if (slot.*) |*snap| snap.deinit(a, &ctx);
    };

    for (1..5) |value| {
        cache.storeSystem(a, &ctx, .{ .tokens = try a.dupe(u32, &.{@intCast(value)}) });
    }
    const first = &.{ 1, 99 };
    const hit = cache.bestMatch(first, 0) orelse return error.TestExpectedEqual;
    cache.touch(hit);
    cache.storeSystem(a, &ctx, .{ .tokens = try a.dupe(u32, &.{5}) });
    try std.testing.expect(cache.bestMatch(first, 0) != null);
    try std.testing.expect(cache.bestMatch(&.{ 2, 99 }, 0) == null);
    try std.testing.expect(cache.bestMatch(first, 1) == null);
}

test "inkling2 shares the prefix before project context, preserving each folder suffix" {
    const tools = "<|message_system|>tool_declare<|content_xml|>[]<|end_message|>";
    const system = "<|message_system|><|content_text|>";
    const shared = tools ++ system ++ "Shared instructions\n\n";
    const a = shared ++ "<project-context>\nFolder A<|end_message|><|message_user|>";
    const b = shared ++ "<project-context>\nFolder B<|end_message|><|message_user|>";
    try std.testing.expectEqualStrings(shared, a[0..findInkling2SharedPrefixBytes(a)]);
    try std.testing.expectEqualStrings(shared, b[0..findInkling2SharedPrefixBytes(b)]);
    const split = tools ++ system ++ "Shared instructions<|end_message|>";
    try std.testing.expectEqual(split.len, findInkling2SharedPrefixBytes(split ++ system ++ "<project-context>\nFolder A<|end_message|>"));
    try std.testing.expectEqual(@as(usize, 0), findInkling2SharedPrefixBytes(system ++ "An inline <project-context> reference<|end_message|>"));
}
