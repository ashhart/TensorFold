//! Copy proposals from a stream's own context (Python SuffixLookupProposer) behind a small proposer interface.
const std = @import("std");
const Allocator = std.mem.Allocator;
const json_copy = @import("json_copy.zig");
const packed_index = @import("packed_prompt_index.zig");
const diff_mirror = @import("diff_mirror.zig");
pub const Pair = @import("pattern_proposer.zig").Pair(Proposer);

/// Optional text-level codec for shadow suffix copies (valid while the proposer lives).
pub const TextCodec = struct {
    ctx: *anyopaque,
    decode: *const fn (ctx: *anyopaque, gpa: Allocator, ids: []const u32) anyerror![]u8,
    encode: *const fn (ctx: *anyopaque, gpa: Allocator, text: []const u8) anyerror![]u32,
    piece: ?*const fn (ctx: *anyopaque, id: u32) ?[]const u8 = null,
};

/// What the round loop asks of a proposer: a copied continuation, its evidence, and how it fared.
pub const Proposer = struct {
    ptr: *anyopaque,
    vtable: *const VTable,
    /// Non-null for a copy planner needing same-root neural candidates; wrappers pass it through unchanged.
    preview: ?HeadPreview = null,
    /// require_majority's exception: a copy matching at least this many tokens keeps its rows (0: none does).
    minority_match: u32 = 0,

    pub const HeadPreview = struct {
        ctx: *anyopaque,
        write: *const fn (*anyopaque, u64, u32, []const u32, []const f64) void,
    };

    pub const VTable = struct {
        propose: *const fn (ptr: *anyopaque, context: []const u32, max_draft: i64) anyerror![]const u32,
        /// Copies yield in a shared round where fewer than half the streams ask for a majority (shared_copy.zig).
        require_majority: bool = false,
        /// A priced proposer's window in a shared round; null takes `propose`.
        propose_shared: ?*const fn (*anyopaque, []const u32, i64) anyerror![]const u32 = null,
        propose_after: ?*const fn (ptr: *anyopaque, history: []const u32, tail: []const u32, max_draft: i64) anyerror![]const u32 = null,
        voted: ?*const fn (ptr: *anyopaque) bool = null,
        last_match: *const fn (ptr: *anyopaque) i64,
        last_end: ?*const fn (ptr: *anyopaque) usize = null,
        observe: ?*const fn (ptr: *anyopaque, proposed: i64, accepted: i64) void = null,
        /// The proposer prices its own drafts: `propose`'s result is taken as is, no width, length or match gate.
        priced: bool = false,
        /// Every non-forced round of the stream, whatever drafted it: the window's rows and its drafts kept.
        round: ?*const fn (ptr: *anyopaque, rows: u32, kept: u32) void = null,
        /// Whether the current copy can bypass neural chain generation; null retains the ordinary copy policy.
        skip_chain: ?*const fn (ptr: *anyopaque, count: usize) bool = null,
    };

    /// Tokens valid until the next `propose`.
    pub fn propose(p: Proposer, context: []const u32, max_draft: i64) ![]const u32 {
        return p.vtable.propose(p.ptr, context, max_draft);
    }

    /// Tail tokens are a query, never new history for the proposer's index.
    pub fn proposeAfter(p: Proposer, history: []const u32, tail: []const u32, max_draft: i64) ![]const u32 {
        if (p.vtable.propose_after) |call| return call(p.ptr, history, tail, max_draft);
        return if (tail.len == 0) p.propose(history, max_draft) else &.{};
    }

    pub fn eligible(p: Proposer, minimum: i64) bool {
        if (p.lastMatch() >= minimum) return true;
        return if (p.vtable.voted) |check| check(p.ptr) else false;
    }

    /// A priced proposer's window: its shared form in a shared round when it has one, else its own.
    pub fn pricedWindow(p: Proposer, context: []const u32, limit: i64, alone: bool) ![]const u32 {
        if (!alone) if (p.vtable.propose_shared) |shared| return shared(p.ptr, context, limit);
        return p.propose(context, limit);
    }

    pub fn lastMatch(p: Proposer) i64 {
        return p.vtable.last_match(p.ptr);
    }

    /// Where the last match's continuation starts in the history it searched (null: the proposer does not say).
    pub fn lastEnd(p: Proposer) ?usize {
        return if (p.vtable.last_end) |f| f(p.ptr) else null;
    }

    pub fn observe(p: Proposer, proposed: i64, accepted: i64) void {
        if (p.vtable.observe) |f| f(p.ptr, proposed, accepted);
    }

    pub fn round(p: Proposer, rows: u32, kept: u32) void {
        if (p.vtable.round) |f| f(p.ptr, rows, kept);
    }
};

pub const max_ngram = 8;
const Key = [max_ngram]u32;

pub const Params = struct {
    indexed_suffix: bool = false,
    ngram: usize = 3,
    min_match: i64 = 6,
    vote_below: i64 = 0,
    prior_reply: []const u32 = &.{},
    max_extension: i64 = 64,
    /// Asks (`propose` or `proposeAfter` calls with room) left empty after `window` rejected proposals in a row.
    silence_rounds: i64 = 16,
    window: usize = 4,
    confident_match: i64 = 24,
    /// The verbatim bar for carrying a window alone: a `.raw` match of this much context (0: never).
    skip_match: i64 = 10,
    /// How many copied tokens the high bar needs: `min(asked, skip_span)` of them.
    skip_span: i64 = 6,
    codec: ?TextCodec = null,
    prompt_len: usize = 0,
    /// Earlier positions of the query n-gram a lookup compares, newest first (0: all of them).
    max_scan: usize = 0,
    /// Packed position chains vs per-n-gram lists; both give the same proposals.
    chain: bool = true,
};

/// Optional opt-in edit-aware rolling suffix-copy drafter hooks (`TF_EDIT_COPY_DRAFT=1`, null by default).
pub const EditCopyHooks = struct {
    ctx: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        propose: *const fn (ctx: *anyopaque, history: []const u32, tail: []const u32, max_draft: i64) anyerror![]const u32,
        observe: *const fn (ctx: *anyopaque, proposed: i64, accepted: i64) void,
        round: *const fn (ctx: *anyopaque, rows: u32, kept: u32) void,
        skip_chain: *const fn (ctx: *anyopaque, count: usize) bool,
        last_match: *const fn (ctx: *anyopaque) i64,
        last_end: *const fn (ctx: *anyopaque) usize,
        corroborated: *const fn (ctx: *anyopaque) bool,
        deinit: *const fn (ctx: *anyopaque, gpa: Allocator) void,
    };
};

/// Continuations with enough matching context; silent for `silence_rounds` asks after rejection, not rounds.
pub const SuffixLookup = struct {
    gpa: Allocator,
    params: Params,
    suffix: ?@import("suffix_index.zig").Index = null,
    edit_copy: ?EditCopyHooks = null,
    index: std.AutoHashMapUnmanaged(Key, std.ArrayList(u32)) = .empty,
    compact: packed_index.Index = .{},
    indexed: usize = 0,
    last_key: Key = undefined,
    recent: std.ArrayList(i64) = .empty,
    silent_for: i64 = 0,
    out: std.ArrayList(u32) = .empty,
    proposals: i64 = 0,
    proposed_tokens: i64 = 0,
    judged_tokens: i64 = 0,
    accepted_tokens: i64 = 0,
    voted_tokens: u64 = 0,
    voted_accepted: u64 = 0,
    silenced_rounds: i64 = 0, // asks the silence answered empty (Python's name: a round may ask more than once)
    last_match: i64 = 0,
    last_confident: bool = false,
    last_end: usize = 0, // the history index the last match's continuation starts at
    replay: @import("replay_draft.zig").Replay = .{},
    last_source: enum { none, raw, json, diff, vote, replay } = .none,
    json: json_copy.JsonCopy,
    diff: diff_mirror.DiffMirror,

    pub fn init(gpa: Allocator, params: Params) !SuffixLookup {
        if (params.ngram < 1 or params.ngram > max_ngram) return error.BadNgram;
        if (params.min_match < @as(i64, @intCast(params.ngram))) return error.MinMatchBelowNgram;
        var p = params;
        p.window = @max(1, p.window);
        return .{ .gpa = gpa, .params = p, .json = .init(gpa), .diff = .init(gpa), .suffix = if (p.indexed_suffix) try .init(gpa, 8192) else null };
    }

    pub fn deinit(s: *SuffixLookup) void {
        if (s.edit_copy) |ec| {
            ec.vtable.deinit(ec.ctx, s.gpa);
            s.edit_copy = null;
        }
        if (s.suffix) |*x| x.deinit();
        s.diff.deinit();
        s.json.deinit();
        s.clearIndex();
        s.index.deinit(s.gpa);
        s.compact.deinit(s.gpa);
        s.recent.deinit(s.gpa);
        s.out.deinit(s.gpa);
    }

    pub fn proposer(s: *SuffixLookup) Proposer {
        if (s.edit_copy != null) return .{ .ptr = s, .vtable = &edit_copy_vtable };
        if (s.suffix != null) return .{ .ptr = s, .vtable = &indexed_vtable };
        return .{ .ptr = s, .vtable = if (s.params.vote_below > 0) &vtable else &inactive_vtable };
    }

    pub const vtable: Proposer.VTable = .{ .propose = proposeFn, .propose_after = afterFn, .last_match = lastMatchFn, .voted = votedFn, .last_end = lastEndFn, .observe = observeFn };
    const inactive_vtable: Proposer.VTable = blk: {
        var result = vtable;
        result.voted = null;
        break :blk result;
    };
    const indexed_vtable: Proposer.VTable = blk: {
        var result = inactive_vtable;
        result.skip_chain = skipChain;
        result.round = indexedRound;
        result.voted = corroborated;
        break :blk result;
    };
    const edit_copy_vtable: Proposer.VTable = blk: {
        var result = inactive_vtable;
        result.skip_chain = editCopySkipChain;
        result.round = editCopyRound;
        result.voted = editCopyCorroborated;
        break :blk result;
    };
    fn editCopySkipChain(ptr: *anyopaque, count: usize) bool {
        return if (@as(*SuffixLookup, @ptrCast(@alignCast(ptr))).edit_copy) |ec| ec.vtable.skip_chain(ec.ctx, count) else false;
    }
    fn editCopyCorroborated(ptr: *anyopaque) bool {
        return if (@as(*SuffixLookup, @ptrCast(@alignCast(ptr))).edit_copy) |ec| ec.vtable.corroborated(ec.ctx) else false;
    }
    fn editCopyRound(ptr: *anyopaque, rows: u32, kept: u32) void {
        if (@as(*SuffixLookup, @ptrCast(@alignCast(ptr))).edit_copy) |ec| ec.vtable.round(ec.ctx, rows, kept);
    }

    fn skipChain(ptr: *anyopaque, count: usize) bool {
        const s: *SuffixLookup = @ptrCast(@alignCast(ptr));
        return s.last_match == 10 and count >= 6;
    }

    fn corroborated(ptr: *anyopaque) bool {
        const s: *SuffixLookup = @ptrCast(@alignCast(ptr));
        return s.last_match >= 3;
    }

    fn indexedRound(ptr: *anyopaque, _: u32, _: u32) void {
        const s: *SuffixLookup = @ptrCast(@alignCast(ptr));
        s.suffix.?.round();
    }

    fn proposeFn(ptr: *anyopaque, context: []const u32, max_draft: i64) anyerror![]const u32 {
        const s: *SuffixLookup = @ptrCast(@alignCast(ptr));
        return s.propose(context, max_draft);
    }

    fn afterFn(ptr: *anyopaque, history: []const u32, tail: []const u32, max_draft: i64) anyerror![]const u32 {
        const s: *SuffixLookup = @ptrCast(@alignCast(ptr));
        return s.proposeAfter(history, tail, max_draft);
    }

    fn votedFn(ptr: *anyopaque) bool {
        const s: *SuffixLookup = @ptrCast(@alignCast(ptr));
        return s.last_source == .vote;
    }

    fn lastMatchFn(ptr: *anyopaque) i64 {
        const s: *SuffixLookup = @ptrCast(@alignCast(ptr));
        return s.last_match;
    }

    fn lastEndFn(ptr: *anyopaque) usize {
        const s: *SuffixLookup = @ptrCast(@alignCast(ptr));
        return s.last_end;
    }

    fn observeFn(ptr: *anyopaque, proposed: i64, accepted: i64) void {
        const s: *SuffixLookup = @ptrCast(@alignCast(ptr));
        s.observe(proposed, accepted) catch {};
    }

    fn clearIndex(s: *SuffixLookup) void {
        var it = s.index.valueIterator();
        while (it.next()) |list| list.deinit(s.gpa);
        s.index.clearRetainingCapacity();
        s.compact.clear();
    }

    fn keyAt(s: *const SuffixLookup, context: []const u32, end: usize) Key {
        var key: Key = @splat(0xFFFF_FFFF);
        const n = s.params.ngram;
        @memcpy(key[0..n], context[end - n .. end]);
        return key;
    }

    fn extend(s: *SuffixLookup, context: []const u32) !void {
        const n = s.params.ngram;
        var position = @max(s.indexed, n - 1);
        if (s.params.chain) {
            try s.compact.extend(s.gpa, n, context);
            s.indexed = context.len;
            return;
        }
        while (position < context.len) : (position += 1) {
            const got = try s.index.getOrPut(s.gpa, s.keyAt(context, position + 1));
            if (!got.found_existing) got.value_ptr.* = .empty;
            try got.value_ptr.append(s.gpa, @intCast(position));
        }
        s.indexed = context.len;
    }

    /// The copied continuation is borrowed until the next proposal.
    pub fn propose(s: *SuffixLookup, history: []const u32, max_draft: i64) ![]const u32 {
        return s.proposeAfter(history, &.{}, max_draft);
    }

    const RawMatch = struct { voted: bool = false, len: i64 = 0, end: usize = 0, count: usize = 0 };

    fn matchRaw(s: *SuffixLookup, history: []const u32, tail: []const u32, max_draft: i64) !RawMatch {
        const n = s.params.ngram;
        if (history.len < n + 1) return .{};
        if (s.silent_for > 0) {
            s.silent_for -= 1;
            s.silenced_rounds += 1;
            return .{};
        }
        try s.extend(history);
        s.last_key = s.keyAt(history, s.indexed);
        const len = std.math.add(usize, history.len, tail.len) catch return error.ContextTooLong;
        var key: Key = @splat(0xFFFF_FFFF);
        for (key[0..n], len - n..) |*k, i| k.* = joined(history, tail, i);
        var cursor: Cursor = if (s.params.chain)
            .{ .chain = s.compact.cursor(key[0..n]) }
        else
            .{ .list = .{ .left = (s.index.get(key) orelse return .{}).items } };
        var recent = cursor;
        var best_end: usize = 0;
        var best_len: i64 = 0;
        var scanned: usize = 0;
        while (cursor.next()) |at| {
            const end: usize = at + 1;
            if (end >= history.len) continue;
            if (s.params.max_scan != 0 and scanned == s.params.max_scan) break; // positions compared, newest first
            scanned += 1;
            var length: i64 = 0;
            while (length < s.params.max_extension and length < end and history[end - 1 - @as(usize, @intCast(length))] == joined(history, tail, len - 1 - @as(usize, @intCast(length)))) length += 1;
            if (length > best_len) {
                best_len = length;
                best_end = end;
                if (length >= s.params.max_extension) break;
            }
        }
        if (best_len < s.params.vote_below and scanned >= 3 and max_draft >= 2) {
            var votes: @import("suffix_vote.zig").Evidence = .{};
            while (votes.len < @min(scanned, votes.ends.len)) {
                const end: usize = @as(usize, recent.next() orelse break) + 1;
                if (end < history.len) votes.add(end);
            }
            if (votes.choose(history, @intCast(max_draft))) |v| {
                var matched: usize = n;
                while (matched < v.end and matched < s.params.max_extension and
                    history[v.end - matched - 1] == joined(history, tail, len - matched - 1)) matched += 1;
                return .{ .len = @intCast(matched), .end = v.end, .count = v.count, .voted = true };
            }
        }
        const count = if (best_len >= s.params.min_match) @min(history.len - best_end, @as(usize, @intCast(max_draft))) else 0;
        return .{ .len = best_len, .end = best_end, .count = count };
    }

    /// Match history followed by a drafted tail; only history supplies candidates and copied tokens.
    pub fn proposeAfter(s: *SuffixLookup, history: []const u32, tail: []const u32, max_draft: i64) ![]const u32 {
        if (s.edit_copy) |ec| {
            const got = try ec.vtable.propose(ec.ctx, history, tail, max_draft);
            s.last_match = ec.vtable.last_match(ec.ctx);
            s.last_end = ec.vtable.last_end(ec.ctx);
            if (got.len > 0) {
                s.proposals += 1;
                s.proposed_tokens += @intCast(got.len);
            }
            return got;
        }
        if (s.suffix) |*x| {
            const got = x.propose(history, tail, @intCast(@max(0, max_draft)));
            s.last_match = @intCast(x.matched);
            s.last_end = x.at;
            return got;
        }
        const n = s.params.ngram;
        s.out.clearRetainingCapacity();
        s.last_match = 0;
        s.last_confident = false;
        s.last_end = 0;
        s.last_source = .none;
        const changed = s.indexed > history.len or (s.indexed != 0 and !std.mem.eql(u32, &s.keyAt(history, s.indexed), &s.last_key));
        if (changed) {
            s.clearIndex();
            s.indexed = 0;
            s.diff.deinit();
            s.diff = .init(s.gpa);
            s.json.deinit();
            s.json = .init(s.gpa);
        }
        if (max_draft <= 0) return s.out.items;
        if (s.params.prior_reply.len != 0 and history.len >= s.params.prompt_len) {
            if (s.replay.propose(s.params.prior_reply, history[s.params.prompt_len..], tail, @intCast(max_draft))) |m| {
                s.last_source = .replay;
                s.last_match = @intCast(m.matched);
                s.last_end = history.len;
                s.proposals += 1;
                s.proposed_tokens += @intCast(m.tokens.len);
                return m.tokens;
            }
        }
        const raw = try s.matchRaw(history, tail, max_draft);
        const want_len: usize = @intCast(max_draft);
        if (!raw.voted and raw.count >= want_len and raw.len >= s.params.confident_match) return s.emitRaw(history, raw);
        if (s.params.codec) |codec| {
            const prompt_end = @min(s.params.prompt_len, history.len);
            if (!s.diff.built and !(raw.count >= want_len and raw.len >= s.params.confident_match) and s.diff.checkCue(codec, history, tail, prompt_end)) {
                s.diff.build(codec, history[0..prompt_end], n);
            }
            if (s.diff.built) {
                const dm = s.diff.match(history, tail, n, s.params.min_match, s.params.max_extension);
                if (dm.len >= s.params.min_match and (raw.count == 0 or dm.len >= raw.len)) {
                    const count = try s.diff.emit(dm.end, want_len, &s.out, s.gpa);
                    if (count > 0) {
                        s.last_source = .diff;
                        s.last_match = dm.len;
                        s.last_confident = dm.len >= s.params.confident_match;
                        s.last_end = @min(dm.end, prompt_end);
                        s.proposals += 1;
                        s.proposed_tokens += @intCast(count);
                        return s.out.items;
                    }
                }
            }
            if (raw.count >= want_len and raw.len >= s.params.confident_match) return s.emitRaw(history, raw);
            if (!s.json.built and s.json.checkCue(codec, history, tail, prompt_end)) {
                s.json.build(codec, history[0..prompt_end], n);
            }
            if (s.json.built) {
                const jm = s.json.match(history, tail, n, s.params.min_match, s.params.max_extension);
                if (jm.len >= s.params.min_match and (raw.voted or raw.count == 0 or jm.len > raw.len)) {
                    const cont = s.json.continuation(jm.end, want_len);
                    if (cont.len > 0) {
                        try s.out.appendSlice(s.gpa, cont);
                        s.last_source = .json;
                        s.last_match = jm.len;
                        s.last_confident = jm.len >= s.params.confident_match;
                        s.last_end = @min(jm.end, prompt_end);
                        s.proposals += 1;
                        s.proposed_tokens += @intCast(cont.len);
                        return s.out.items;
                    }
                }
            }
        }
        return s.emitRaw(history, raw);
    }

    fn emitRaw(s: *SuffixLookup, history: []const u32, raw: RawMatch) ![]const u32 {
        s.last_match = raw.len;
        s.last_end = raw.end;
        if (raw.count == 0) return s.out.items;
        s.last_source = if (raw.voted) .vote else .raw;
        s.last_confident = raw.len >= s.params.confident_match;
        try s.out.appendSlice(s.gpa, history[raw.end..][0..raw.count]);
        s.proposals += 1;
        s.proposed_tokens += @intCast(raw.count);
        return s.out.items;
    }

    /// An n-gram's earlier positions, newest first: the chain's links, or the list read backwards.
    const Cursor = union(enum) {
        chain: packed_index.Cursor,
        list: struct { left: []const u32 },

        fn next(c: *Cursor) ?u32 {
            switch (c.*) {
                .chain => |*x| {
                    return x.next();
                },
                .list => |*x| {
                    if (x.left.len == 0) return null;
                    const at = x.left[x.left.len - 1];
                    x.left = x.left[0 .. x.left.len - 1];
                    return at;
                },
            }
        }
    };

    fn joined(history: []const u32, tail: []const u32, i: usize) u32 {
        return if (i < history.len) history[i] else tail[i - history.len];
    }

    fn allAnchor(tokens: []const u32, anchor: u32) bool {
        for (tokens) |t| if (t != anchor) return false;
        return true;
    }

    /// A `.raw` match of `skip_match` context and `min(asked, skip_span)` copies can carry the window alone.
    pub fn skipsDrafter(s: *const SuffixLookup, history: []const u32, asked: u32) bool {
        if (s.params.skip_match <= 0 or s.last_source != .raw or s.last_match < s.params.skip_match) return false;
        const bar: usize = @intCast(s.params.skip_match);
        if (history.len < bar or asked == 0) return false;
        const anchor = history[history.len - 1];
        if (allAnchor(history[history.len - bar ..], anchor)) return false;
        const span: usize = @intCast(@min(asked, @as(u32, @intCast(@max(0, s.params.skip_span)))));
        if (s.out.items.len < span) return false;
        return !allAnchor(s.out.items, anchor);
    }

    pub fn observe(s: *SuffixLookup, proposed: i64, accepted: i64) !void {
        s.judged_tokens += proposed;
        s.accepted_tokens += accepted;
        if (proposed <= 0) return;
        if (s.edit_copy) |ec| {
            ec.vtable.observe(ec.ctx, proposed, accepted);
            return;
        }
        if (s.suffix) |*x| {
            x.observe(@intCast(proposed), @intCast(@max(0, accepted)));
            return;
        }
        if (s.last_source == .vote) {
            s.voted_tokens +|= @intCast(proposed);
            s.voted_accepted +|= @intCast(accepted);
        }
        if (s.last_source == .replay) {
            s.replay.observe(@intCast(proposed), @intCast(accepted));
            return;
        }
        if (s.last_source == .json) {
            s.json.observe(proposed, accepted, s.params.window, s.params.silence_rounds);
            return;
        }
        if (s.last_source == .diff) {
            s.diff.observe(proposed, accepted, s.params.window, s.params.silence_rounds);
            return;
        }
        try s.recent.append(s.gpa, accepted);
        if (s.recent.items.len > s.params.window) {
            const drop = s.recent.items.len - s.params.window;
            std.mem.copyForwards(i64, s.recent.items, s.recent.items[drop..]);
            s.recent.shrinkRetainingCapacity(s.params.window);
        }
        if (s.recent.items.len >= s.params.window and std.mem.max(i64, s.recent.items) == 0) {
            s.silent_for = s.params.silence_rounds;
            s.recent.clearRetainingCapacity();
        }
    }
};

test "suffix lookup: the chain index proposes what the list index does, ask by ask; max_scan stops the walk early" {
    const gpa = std.testing.allocator;
    var chain = try SuffixLookup.init(gpa, .{ .ngram = 3, .min_match = 4 });
    defer chain.deinit();
    var list = try SuffixLookup.init(gpa, .{ .ngram = 3, .min_match = 4, .chain = false });
    defer list.deinit();
    var history: [3000]u32 = undefined;
    var x: u32 = 12345;
    for (&history, 0..) |*t, i| {
        x = x *% 1103515245 +% 12345;
        // a small vocabulary with repeated passages: copies of every length
        t.* = if (i > 600 and (x >> 20) % 3 == 0) history[i - 517] else (x >> 16) % 11;
    }
    var asks: usize = 0;
    var end: usize = 8;
    while (end <= history.len) : (end += 7) {
        const a = try chain.propose(history[0..end], 12);
        const b = try list.propose(history[0..end], 12);
        try std.testing.expectEqualSlices(u32, b, a);
        try std.testing.expectEqual(list.last_match, chain.last_match);
        try std.testing.expectEqual(list.last_end, chain.last_end);
        if (a.len > 0) asks += 1;
    }
    try std.testing.expect(asks > 50);
    var capped = try SuffixLookup.init(gpa, .{ .ngram = 2, .min_match = 2, .max_scan = 1 });
    defer capped.deinit();
    // newest [1, 2] at 6 matches 2 back; older at 2 matches 3: max_scan=1 keeps newest
    const ctx2 = [_]u32{ 0, 1, 2, 3, 8, 1, 2, 4, 0, 1, 2 };
    const got = try capped.propose(&ctx2, 1);
    try std.testing.expectEqualSlices(u32, &.{4}, got);
    var full = try SuffixLookup.init(gpa, .{ .ngram = 2, .min_match = 2 });
    defer full.deinit();
    try std.testing.expectEqualSlices(u32, &.{3}, try full.propose(&ctx2, 1));
}

test "suffix lookup copies the continuation after a repeated n-gram" {
    const gpa = std.testing.allocator;
    var s = try SuffixLookup.init(gpa, .{ .ngram = 2, .min_match = 2 });
    defer s.deinit();
    const ctx = [_]u32{ 1, 2, 3, 4, 5, 9, 1, 2, 3 };
    const got = try s.propose(&ctx, 3);
    try std.testing.expectEqualSlices(u32, &.{ 4, 5, 9 }, got);
    try std.testing.expectEqual(@as(i64, 3), s.last_match);
}

test "a drafted tail continues the history's copy, and history alone is indexed" {
    const gpa = std.testing.allocator;
    var s = try SuffixLookup.init(gpa, .{ .ngram = 3, .min_match = 4 });
    defer s.deinit();
    const history = [_]u32{ 7, 1, 2, 3, 4, 5, 6, 8, 9, 7, 1 };
    try std.testing.expectEqualSlices(u32, &.{ 5, 6, 8 }, try s.proposeAfter(&history, &.{ 2, 3, 4 }, 3));
    try std.testing.expectEqual(@as(i64, 5), s.last_match);
    try std.testing.expectEqual(history.len, s.indexed);
    try std.testing.expectEqual(@as(usize, 0), (try s.proposeAfter(&history, &.{ 2, 3, 9 }, 3)).len);
}

test "silence lasts silence_rounds asks however many a round makes; round() and an ask without room leave it" {
    const gpa = std.testing.allocator;
    var s = try SuffixLookup.init(gpa, .{ .ngram = 2, .min_match = 2, .silence_rounds = 3, .window = 2 });
    defer s.deinit();
    const p = s.proposer();
    const ctx = [_]u32{ 1, 2, 3, 4, 5, 9, 1, 2, 3 };
    try s.observe(3, 0);
    try s.observe(3, 0);
    try std.testing.expectEqual(@as(i64, 3), s.silent_for);
    p.round(4, 0); // the round hook: SuffixLookup has none, so rounds never shorten the silence
    try std.testing.expectEqual(@as(usize, 0), (try p.proposeAfter(&ctx, &.{}, 0)).len); // no room: not an ask
    try std.testing.expectEqual(@as(i64, 3), s.silent_for);
    try std.testing.expectEqual(@as(usize, 0), (try p.proposeAfter(&ctx, &.{3}, 3)).len); // root copies' first ask
    try std.testing.expectEqual(@as(usize, 0), (try p.propose(&ctx, 3)).len);
    p.round(4, 0);
    try std.testing.expectEqual(@as(usize, 0), (try p.propose(&ctx, 3)).len);
    try std.testing.expectEqual(@as(i64, 3), s.silenced_rounds);
    try std.testing.expectEqualSlices(u32, &.{ 4, 5, 9 }, try p.propose(&ctx, 3));
}
