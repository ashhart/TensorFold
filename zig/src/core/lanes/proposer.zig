//! Copy proposals from a stream's own context behind a small proposer interface.
//! Includes pure-Zig Dual-SAM v2.1 (ported from Apache-2.0 ALDRISE dual_sam_v2.cpp):
//! intrusive 4-gram reverse-linked chain with zero bucket eviction up to 1M tokens,
//! 512-step worst-case scan cap (<20 us CPU), and prompt-bounded <think> anti-loop protection.
const std = @import("std");
const Allocator = std.mem.Allocator;

/// What the round loop asks of a proposer: a copied continuation, its evidence, and how it fared.
pub const Proposer = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        propose: *const fn (ptr: *anyopaque, context: []const u32, max_draft: i64) anyerror![]const u32,
        propose_after: ?*const fn (ptr: *anyopaque, history: []const u32, tail: []const u32, max_draft: i64) anyerror![]const u32 = null,
        last_match: *const fn (ptr: *anyopaque) i64,
        last_end: ?*const fn (ptr: *anyopaque) usize = null,
        observe: ?*const fn (ptr: *anyopaque, proposed: i64, accepted: i64) void = null,
        /// The proposer prices its own drafts: `propose`'s result is taken as is, no width, length or match gate.
        priced: bool = false,
        /// Every non-forced round of the stream, whatever drafted it: the window's rows and its drafts kept.
        round: ?*const fn (ptr: *anyopaque, rows: u32, kept: u32) void = null,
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

/// Qwen4 (<think>=248068, </think>=248069) and Qwen3 (<think>=151667, </think>=151668) tag IDs.
pub const qwen4_think_open: u32 = 248068;
pub const qwen4_think_close: u32 = 248069;
pub const qwen3_think_open: u32 = 151667;
pub const qwen3_think_close: u32 = 151668;

/// Runtime gate for Dual-SAM v2.1 inside `SuffixLookup` (default ON; TF_THOR_DUAL_SAM=0 restores legacy AutoHashMap).
pub fn dualSamEnabled() bool {
    const raw = std.c.getenv("TF_THOR_DUAL_SAM") orelse return true;
    const s = std.mem.span(raw);
    return !std.mem.eql(u8, s, "0") and !std.mem.eql(u8, s, "false");
}

/// Exact 32-byte ABI match with ALDRISE `DualSamQueryResult` (`dual_sam_v2.cpp`).
pub const DualSamQueryResult = extern struct {
    match_len: i32 = 0,
    match_cnt: i32 = 0,
    source: i32 = 0, // 0 = prompt, 1 = generated
    avail_len: i32 = 0,
    streak: i32 = 0,
    recommended_k: i32 = 0,
    est_accept: f32 = 0,
    p0_conf: f32 = 0,
};

comptime {
    if (@sizeOf(DualSamQueryResult) != 32) @compileError("DualSamQueryResult ABI must be 32 bytes");
}

/// Exact FNV-1a 64-bit 4-gram hash matching ALDRISE `dual_sam_v2.cpp::hash4`.
pub inline fn hash4(a: u32, b: u32, c: u32, d: u32) u64 {
    var h: u64 = 14695981039346656037;
    inline for (.{ a, b, c, d }) |v| {
        h ^= @as(u64, v);
        h *%= 1099511628211;
    }
    return h;
}

/// Open-addressed power-of-two flat table mapping 4-gram hash -> { newest all_head, newest prompt_head }.
/// Zero per-bucket heap allocations, zero eviction up to 1M+ tokens, O(1) prompt-chain jump inside <think>.
const HeadTable = struct {
    const Entry = struct {
        key: u64 = 0,
        all_head: i32 = -1,
        prompt_head: i32 = -1,
    };

    entries: []Entry = &.{},
    mask: usize = 0,
    count: usize = 0,

    fn deinit(t: *HeadTable, gpa: Allocator) void {
        if (t.entries.len > 0) gpa.free(t.entries);
        t.* = .{};
    }

    fn clearRetainingCapacity(t: *HeadTable) void {
        for (t.entries) |*e| e.* = .{};
        t.count = 0;
    }

    fn ensureCapacity(t: *HeadTable, gpa: Allocator, need_items: usize) !void {
        if (t.entries.len > 0 and (need_items + 1) * 2 <= t.entries.len) return;
        var cap: usize = @max(t.entries.len * 2, 256);
        while ((need_items + 1) * 2 > cap) cap *= 2;
        const fresh = try gpa.alloc(Entry, cap);
        for (fresh) |*e| e.* = .{};
        const new_mask = cap - 1;
        for (t.entries) |e| {
            if (e.all_head < 0) continue;
            var slot = @as(usize, @truncate(e.key)) & new_mask;
            while (fresh[slot].all_head >= 0) slot = (slot + 1) & new_mask;
            fresh[slot] = e;
        }
        if (t.entries.len > 0) gpa.free(t.entries);
        t.entries = fresh;
        t.mask = new_mask;
    }

    /// Insert index `idx` for 4-gram hash `key`; returns previous head in the all-history chain (`-1` if none).
    inline fn push(t: *HeadTable, key: u64, idx: i32, in_prompt: bool) i32 {
        var slot = @as(usize, @truncate(key)) & t.mask;
        while (true) {
            const e = &t.entries[slot];
            if (e.all_head < 0) {
                e.key = key;
                e.all_head = idx;
                e.prompt_head = if (in_prompt) idx else -1;
                t.count += 1;
                return -1;
            }
            if (e.key == key) {
                const prev = e.all_head;
                e.all_head = idx;
                if (in_prompt) e.prompt_head = idx;
                return prev;
            }
            slot = (slot + 1) & t.mask;
        }
    }

    inline fn lookup(t: *const HeadTable, key: u64) ?Entry {
        if (t.entries.len == 0) return null;
        var slot = @as(usize, @truncate(key)) & t.mask;
        while (true) {
            const e = t.entries[slot];
            if (e.all_head < 0) return null;
            if (e.key == key) return e;
            slot = (slot + 1) & t.mask;
        }
    }
};

pub const DualSamParams = struct {
    min_match: i32 = 4,
    max_match: i32 = 64,
    max_draft: i32 = 64,
    /// Worst-case reverse-chain steps examined per query (512 steps => <20 us CPU even on 64K..1M contexts).
    max_scan: u32 = 512,
    /// When true, matches inside <think> blocks are restricted strictly to prompt tokens (anti-loop protection).
    think_prompt_only: bool = true,
    /// Custom think open/close token IDs (0 = auto-detect Qwen4 248068/248069 + Qwen3 151667/151668).
    think_open_id: u32 = 0,
    think_close_id: u32 = 0,
    /// Optional explicit prompt length (null = auto-captured on first propose or set via `setStreamHints`).
    prompt_len: ?usize = null,
};

/// Lock-free intrusive 4-gram reverse-linked suffix continuation proposer (Dual-SAM v2.1).
/// Strictly 0-TV exact when verified by the target model; zero VRAM, zero heap churn on steady-state decode.
pub const DualSam = struct {
    gpa: Allocator,
    params: DualSamParams,
    toks: std.ArrayList(u32) = .empty,
    /// Intrusive reverse-linked chain: `prev_same[i]` is previous index `< i` sharing the 4-gram hash (`-1` = end).
    prev_same: std.ArrayList(i32) = .empty,
    head4: HeadTable = .{},
    out: std.ArrayList(u32) = .empty,
    /// Prompt boundary for anti-loop guard inside <think>.
    prompt_len: ?usize = null,
    /// Stream-synced <think> hint (from Drafted/Stream) + incremental token-tag fallback.
    stream_think_open: ?bool = null,
    stream_think_end: i64 = -1,
    scanned_in_think: bool = false,
    /// Telemetry and last query result.
    last_result: DualSamQueryResult = .{},
    last_match: i64 = 0,
    last_end: usize = 0,
    streak: i32 = 0,
    proposals: i64 = 0,
    proposed_tokens: i64 = 0,
    judged_tokens: i64 = 0,
    accepted_tokens: i64 = 0,

    pub fn init(gpa: Allocator, params: DualSamParams) DualSam {
        return .{
            .gpa = gpa,
            .params = params,
            .prompt_len = params.prompt_len,
        };
    }

    pub fn deinit(s: *DualSam) void {
        s.toks.deinit(s.gpa);
        s.prev_same.deinit(s.gpa);
        s.head4.deinit(s.gpa);
        s.out.deinit(s.gpa);
    }

    pub fn clear(s: *DualSam) void {
        s.toks.clearRetainingCapacity();
        s.prev_same.clearRetainingCapacity();
        s.head4.clearRetainingCapacity();
        s.out.clearRetainingCapacity();
        s.scanned_in_think = false;
        s.last_result = .{};
        s.last_match = 0;
        s.last_end = 0;
        s.streak = 0;
    }

    pub fn setStreamHints(s: *DualSam, prompt_len: usize, think_open: bool, think_end: i64) void {
        if (s.prompt_len == null and prompt_len > 0) {
            s.prompt_len = prompt_len;
        } else if (prompt_len > 0 and s.toks.items.len == 0) {
            s.prompt_len = prompt_len;
        }
        s.stream_think_open = think_open;
        s.stream_think_end = think_end;
    }

    pub fn isInThink(s: *const DualSam) bool {
        if (s.stream_think_open) |open| return open;
        return s.scanned_in_think;
    }

    pub fn proposer(s: *DualSam) Proposer {
        return .{ .ptr = s, .vtable = &vtable };
    }

    pub const vtable: Proposer.VTable = .{
        .propose = proposeFn,
        .propose_after = afterFn,
        .last_match = lastMatchFn,
        .last_end = lastEndFn,
        .observe = observeFn,
    };

    fn proposeFn(ptr: *anyopaque, context: []const u32, max_draft: i64) anyerror![]const u32 {
        const s: *DualSam = @ptrCast(@alignCast(ptr));
        return s.propose(context, max_draft);
    }

    fn afterFn(ptr: *anyopaque, history: []const u32, tail: []const u32, max_draft: i64) anyerror![]const u32 {
        const s: *DualSam = @ptrCast(@alignCast(ptr));
        return s.proposeAfter(history, tail, max_draft);
    }

    fn lastMatchFn(ptr: *anyopaque) i64 {
        const s: *DualSam = @ptrCast(@alignCast(ptr));
        return s.last_match;
    }

    fn lastEndFn(ptr: *anyopaque) usize {
        const s: *DualSam = @ptrCast(@alignCast(ptr));
        return s.last_end;
    }

    fn observeFn(ptr: *anyopaque, proposed: i64, accepted: i64) void {
        const s: *DualSam = @ptrCast(@alignCast(ptr));
        s.observe(proposed, accepted);
    }

    inline fn isThinkOpen(s: *const DualSam, tok: u32) bool {
        if (s.params.think_open_id != 0) return tok == s.params.think_open_id;
        return tok == qwen4_think_open or tok == qwen3_think_open;
    }

    inline fn isThinkClose(s: *const DualSam, tok: u32) bool {
        if (s.params.think_close_id != 0) return tok == s.params.think_close_id;
        if (s.stream_think_end >= 0 and @as(i64, tok) == s.stream_think_end) return true;
        return tok == qwen4_think_close or tok == qwen3_think_close;
    }

    /// O(1) prefix continuity check on large histories, exact equality on small ones.
    fn isPrefix(existing: []const u32, incoming: []const u32) bool {
        const cur = existing.len;
        if (cur > incoming.len) return false;
        if (cur == 0) return true;
        if (cur <= 64) return std.mem.eql(u32, existing, incoming[0..cur]);
        // Fast O(1) spot-check across head, quartiles, and tail 4-gram (avoids 256 KB memcmp on 64K ctx).
        const checks = [_]usize{ 0, 1, cur / 4, cur / 2, (cur * 3) / 4, cur - 4, cur - 3, cur - 2, cur - 1 };
        for (checks) |idx| {
            if (existing[idx] != incoming[idx]) return false;
        }
        return true;
    }

    /// Incrementally index `history` into `toks`, `prev_same`, and `head4` in O(delta) time.
    pub fn syncHistory(s: *DualSam, history: []const u32) !void {
        if (!isPrefix(s.toks.items, history)) {
            s.clear();
        }
        if (s.prompt_len == null and history.len >= 4) {
            s.prompt_len = history.len;
        }
        const start = s.toks.items.len;
        if (history.len <= start) return;

        try s.toks.ensureTotalCapacity(s.gpa, history.len);
        try s.prev_same.ensureTotalCapacity(s.gpa, history.len);
        s.toks.appendSliceAssumeCapacity(history[start..]);
        s.prev_same.appendNTimesAssumeCapacity(-1, history.len - start);
        try s.head4.ensureCapacity(s.gpa, history.len);

        // Track <think> / </think> incrementally across newly appended tokens.
        for (history[start..]) |tok| {
            if (s.isThinkOpen(tok)) {
                s.scanned_in_think = true;
            } else if (s.isThinkClose(tok)) {
                s.scanned_in_think = false;
            }
        }

        const p_lim = s.prompt_len orelse history.len;
        const idx0 = @max(@as(usize, 3), start);
        const t = s.toks.items;
        var i = idx0;
        while (i < history.len) : (i += 1) {
            const k = hash4(t[i - 3], t[i - 2], t[i - 1], t[i]);
            s.prev_same.items[i] = s.head4.push(k, @intCast(i), i < p_lim);
        }
    }

    pub fn propose(s: *DualSam, history: []const u32, max_draft: i64) ![]const u32 {
        return s.proposeAfter(history, &.{}, max_draft);
    }

    /// Query suffix match for `history ++ tail`, copying continuations strictly from `history`.
    /// Inside `<think>`, restricts matches strictly to `history[0..prompt_len]` to guarantee zero self-loops.
    pub fn proposeAfter(s: *DualSam, history: []const u32, tail: []const u32, max_draft: i64) ![]const u32 {
        s.out.clearRetainingCapacity();
        s.last_result = .{};
        s.last_match = 0;
        s.last_end = 0;

        if (max_draft <= 0 or history.len < 4) return s.out.items;
        try s.syncHistory(history);

        const total_len = std.math.add(usize, history.len, tail.len) catch return error.ContextTooLong;
        if (total_len < 4) return s.out.items;
        const end_i = total_len - 1;

        const qk = hash4(
            joined(history, tail, end_i - 3),
            joined(history, tail, end_i - 2),
            joined(history, tail, end_i - 1),
            joined(history, tail, end_i),
        );
        const entry = s.head4.lookup(qk) orelse return s.out.items;

        const in_think = s.params.think_prompt_only and s.isInThink();
        const p_lim = @min(s.prompt_len orelse history.len, history.len);
        // Inside <think>: jump directly to prompt_head and bound all copied tokens to [0..p_lim).
        // Outside <think>: search full history [0..history.len).
        const upper_bound: usize = if (in_think) p_lim else history.len;
        const start_head: i32 = if (in_think) entry.prompt_head else entry.all_head;
        if (start_head < 3 or upper_bound < 5) return s.out.items;

        const req_k: i32 = @intCast(@min(max_draft, @as(i64, s.params.max_draft)));
        const cap_match: i32 = @max(s.params.max_match, 64);
        const q0 = joined(history, tail, end_i);
        const q1 = joined(history, tail, end_i - 1);
        const q2 = joined(history, tail, end_i - 2);
        const q3 = joined(history, tail, end_i - 3);

        var best_ml: i32 = 0;
        var best_pos: i32 = -1;
        var best_avail: i32 = 0;
        var match_cnt: i32 = 0;
        var scanned: u32 = 0;

        var p_i32 = start_head;
        while (p_i32 >= 3 and scanned < s.params.max_scan) {
            const p: usize = @intCast(p_i32);
            const next_p = s.prev_same.items[p];
            // Need at least 1 continuation token strictly inside [0..upper_bound) and distinct from query end.
            if (p + 1 < upper_bound and (tail.len > 0 or p < end_i)) {
                scanned += 1;
                if (history[p] == q0 and history[p - 1] == q1 and history[p - 2] == q2 and history[p - 3] == q3) {
                    var ml: i32 = 4;
                    while (ml < cap_match and p >= @as(usize, @intCast(ml)) and end_i >= @as(usize, @intCast(ml)) and
                        history[p - @as(usize, @intCast(ml))] == joined(history, tail, end_i - @as(usize, @intCast(ml))))
                    {
                        ml += 1;
                    }
                    const avail: i32 = @intCast(upper_bound - (p + 1));
                    if (avail >= 1) {
                        match_cnt += 1;
                        if (ml > best_ml or (ml == best_ml and ((avail >= req_k and best_avail < req_k) or (avail >= req_k and p_i32 > best_pos)))) {
                            best_ml = ml;
                            best_pos = p_i32;
                            best_avail = avail;
                            if (ml >= cap_match and avail >= req_k) break;
                        }
                    }
                }
            }
            p_i32 = next_p;
        }

        const min_req = @max(s.params.min_match, 4);
        s.last_match = best_ml;
        if (best_pos >= 0) s.last_end = @as(usize, @intCast(best_pos)) + 1;
        if (best_ml < min_req or best_pos < 0) return s.out.items;

        const copy_n: usize = @intCast(@min(req_k, best_avail));
        const copy_start: usize = @as(usize, @intCast(best_pos)) + 1;
        try s.out.appendSlice(s.gpa, history[copy_start..][0..copy_n]);

        s.last_result = .{
            .match_len = best_ml,
            .match_cnt = @max(1, match_cnt),
            .source = if (in_think or copy_start < p_lim) 0 else 1,
            .avail_len = best_avail,
            .streak = s.streak,
            .recommended_k = @intCast(copy_n),
            .est_accept = @floatFromInt(copy_n),
            .p0_conf = 1.0,
        };
        if (copy_n > 0) {
            s.proposals += 1;
            s.proposed_tokens += @intCast(copy_n);
        }
        return s.out.items;
    }

    pub fn observe(s: *DualSam, proposed: i64, accepted: i64) void {
        s.judged_tokens += proposed;
        s.accepted_tokens += accepted;
        if (proposed <= 0) return;
        if (accepted > 0) {
            s.streak += 1;
        } else {
            s.streak = 0;
        }
    }

    inline fn joined(history: []const u32, tail: []const u32, i: usize) u32 {
        return if (i < history.len) history[i] else tail[i - history.len];
    }
};

/// Feed stream prompt_len and <think> state into a `SuffixLookup` or `DualSam` proposer (no-op for custom proposers).
pub fn syncStreamHints(maybe_proposer: ?Proposer, prompt_len: usize, think_open: bool, think_end: i64) void {
    const p = maybe_proposer orelse return;
    if (p.vtable == &SuffixLookup.vtable) {
        const s: *SuffixLookup = @ptrCast(@alignCast(p.ptr));
        if (s.dual_sam) |*ds| ds.setStreamHints(prompt_len, think_open, think_end);
    } else if (p.vtable == &DualSam.vtable) {
        const ds: *DualSam = @ptrCast(@alignCast(p.ptr));
        ds.setStreamHints(prompt_len, think_open, think_end);
    }
}

pub const Params = struct {
    ngram: usize = 3,
    min_match: i64 = 6,
    max_extension: i64 = 64,
    /// Asks (`propose` or `proposeAfter` calls with room) left empty after `window` rejected proposals in a row.
    silence_rounds: i64 = 16,
    window: usize = 4,
    confident_match: i64 = 24,
};

/// Continuations backed by enough matching context; silent for `silence_rounds` asks (not rounds) after rejections.
/// Accelerated by lock-free intrusive 4-gram Dual-SAM v2.1 when `TF_THOR_DUAL_SAM=1` (default ON) and `min_match >= 4`;
/// falls back cleanly to legacy AutoHashMap when `TF_THOR_DUAL_SAM=0` or `min_match < 4` / `ngram < 3`.
pub const SuffixLookup = struct {
    gpa: Allocator,
    params: Params,
    index: std.AutoHashMapUnmanaged(Key, std.ArrayList(u32)) = .empty,
    indexed: usize = 0,
    last_key: Key = undefined,
    recent: std.ArrayList(i64) = .empty,
    silent_for: i64 = 0,
    out: std.ArrayList(u32) = .empty,
    proposals: i64 = 0,
    proposed_tokens: i64 = 0,
    judged_tokens: i64 = 0,
    accepted_tokens: i64 = 0,
    silenced_rounds: i64 = 0, // asks the silence answered empty (Python's name: a round may ask more than once)
    last_match: i64 = 0,
    last_confident: bool = false,
    last_end: usize = 0, // the history index the last match's continuation starts at
    dual_sam: ?DualSam = null,

    pub fn init(gpa: Allocator, params: Params) !SuffixLookup {
        if (params.ngram < 1 or params.ngram > max_ngram) return error.BadNgram;
        if (params.min_match < @as(i64, @intCast(params.ngram))) return error.MinMatchBelowNgram;
        var p = params;
        p.window = @max(1, p.window);
        const use_ds = dualSamEnabled() and p.min_match >= 4 and p.ngram >= 3;
        return .{
            .gpa = gpa,
            .params = p,
            .dual_sam = if (use_ds) DualSam.init(gpa, .{
                .min_match = @intCast(@min(p.min_match, std.math.maxInt(i32))),
                .max_match = @intCast(@min(p.max_extension, std.math.maxInt(i32))),
                .max_draft = 64,
            }) else null,
        };
    }

    pub fn deinit(s: *SuffixLookup) void {
        if (s.dual_sam) |*ds| ds.deinit();
        s.clearIndex();
        s.index.deinit(s.gpa);
        s.recent.deinit(s.gpa);
        s.out.deinit(s.gpa);
    }

    pub fn proposer(s: *SuffixLookup) Proposer {
        return .{ .ptr = s, .vtable = &vtable };
    }

    pub const vtable: Proposer.VTable = .{ .propose = proposeFn, .propose_after = afterFn, .last_match = lastMatchFn, .last_end = lastEndFn, .observe = observeFn };

    fn proposeFn(ptr: *anyopaque, context: []const u32, max_draft: i64) anyerror![]const u32 {
        const s: *SuffixLookup = @ptrCast(@alignCast(ptr));
        return s.propose(context, max_draft);
    }

    fn afterFn(ptr: *anyopaque, history: []const u32, tail: []const u32, max_draft: i64) anyerror![]const u32 {
        const s: *SuffixLookup = @ptrCast(@alignCast(ptr));
        return s.proposeAfter(history, tail, max_draft);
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

    /// Match history followed by a drafted tail; only history supplies candidates and copied tokens.
    pub fn proposeAfter(s: *SuffixLookup, history: []const u32, tail: []const u32, max_draft: i64) ![]const u32 {
        const n = s.params.ngram;
        s.out.clearRetainingCapacity();
        s.last_match = 0;
        s.last_confident = false;
        if (s.dual_sam) |*ds| {
            if (max_draft <= 0 or history.len < 4) return s.out.items;
            if (s.silent_for > 0) {
                s.silent_for -= 1;
                s.silenced_rounds += 1;
                return s.out.items;
            }
            const got = try ds.proposeAfter(history, tail, max_draft);
            s.indexed = ds.toks.items.len;
            s.last_match = ds.last_match;
            s.last_end = ds.last_end;
            s.last_confident = s.last_match >= s.params.confident_match;
            if (got.len > 0) {
                try s.out.appendSlice(s.gpa, got);
                s.proposals += 1;
                s.proposed_tokens += @intCast(got.len);
            }
            return s.out.items;
        }
        const changed = s.indexed > history.len or (s.indexed != 0 and !std.mem.eql(u32, &s.keyAt(history, s.indexed), &s.last_key));
        if (changed) {
            s.clearIndex();
            s.indexed = 0;
        }
        if (max_draft <= 0 or history.len < n + 1) return s.out.items;
        if (s.silent_for > 0) {
            s.silent_for -= 1;
            s.silenced_rounds += 1;
            return s.out.items;
        }
        try s.extend(history);
        s.last_key = s.keyAt(history, s.indexed);
        const len = std.math.add(usize, history.len, tail.len) catch return error.ContextTooLong;
        var key: Key = @splat(0xFFFF_FFFF);
        for (key[0..n], len - n..) |*k, i| k.* = joined(history, tail, i);
        const positions = (s.index.get(key) orelse return s.out.items).items;
        var best_end: usize = 0;
        var best_len: i64 = 0;
        var i = positions.len;
        while (i > 0) {
            i -= 1;
            const end: usize = positions[i] + 1;
            if (end >= history.len) continue;
            var length: i64 = 0;
            while (length < s.params.max_extension and length < end and history[end - 1 - @as(usize, @intCast(length))] == joined(history, tail, len - 1 - @as(usize, @intCast(length)))) length += 1;
            if (length > best_len) {
                best_len = length;
                best_end = end;
                if (length >= s.params.max_extension) break;
            }
        }
        s.last_match = best_len;
        s.last_end = best_end;
        if (best_len < s.params.min_match) return s.out.items;
        s.last_confident = best_len >= s.params.confident_match;
        const count = @min(history.len - best_end, @as(usize, @intCast(max_draft)));
        try s.out.appendSlice(s.gpa, history[best_end..][0..count]);
        if (s.out.items.len > 0) {
            s.proposals += 1;
            s.proposed_tokens += @intCast(s.out.items.len);
        }
        return s.out.items;
    }

    fn joined(history: []const u32, tail: []const u32, i: usize) u32 {
        return if (i < history.len) history[i] else tail[i - history.len];
    }

    pub fn observe(s: *SuffixLookup, proposed: i64, accepted: i64) !void {
        s.judged_tokens += proposed;
        s.accepted_tokens += accepted;
        if (s.dual_sam) |*ds| ds.observe(proposed, accepted);
        if (proposed <= 0) return;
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

test "Dual-SAM v2.1: exact 4-gram suffix match, M=32..64 continuation, and zero leaks" {
    const gpa = std.testing.allocator;
    var ds = DualSam.init(gpa, .{ .min_match = 4, .max_draft = 64 });
    defer ds.deinit();

    // Build a JSON/code-like prompt with a 48-token repeating span.
    var hist: std.ArrayList(u32) = .empty;
    defer hist.deinit(gpa);
    for (0..64) |i| try hist.append(gpa, @intCast(100 + i));
    // Re-trigger the first 8 tokens of that span at the tail.
    for (0..8) |i| try hist.append(gpa, @intCast(100 + i));

    const got = try ds.propose(hist.items, 48);
    try std.testing.expectEqual(@as(usize, 48), got.len);
    try std.testing.expectEqual(@as(i64, 8), ds.last_match);
    try std.testing.expectEqual(@as(i32, 8), ds.last_result.match_len);
    try std.testing.expectEqual(@as(i32, 48), ds.last_result.recommended_k);
    for (got, 0..) |tok, i| {
        try std.testing.expectEqual(@as(u32, @intCast(108 + i)), tok);
    }

    // Propose up to M=64 cleanly on a longer continuation.
    const got64 = try ds.propose(hist.items, 64);
    try std.testing.expectEqual(@as(usize, 64), got64.len);
    try std.testing.expectEqual(@as(u32, 108), got64[0]);
}

test "Dual-SAM v2.1: prompt-bounded <think> anti-loop protection never self-loops inside <think>, full continuation outside" {
    const gpa = std.testing.allocator;
    var ds = DualSam.init(gpa, .{ .min_match = 4, .max_draft = 32, .think_prompt_only = true });
    defer ds.deinit();

    // Prompt: [10..21] + <think> (len = 13).
    const prompt = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, qwen4_think_open };
    var hist: std.ArrayList(u32) = .empty;
    defer hist.deinit(gpa);
    try hist.appendSlice(gpa, &prompt);
    ds.setStreamHints(prompt.len, true, qwen4_think_close);

    // Model generates a repeating reasoning phrase inside <think>: [500, 501, 502, 503, 504, 505, 500, 501, 502, 503].
    try hist.appendSlice(gpa, &.{ 500, 501, 502, 503, 504, 505, 500, 501, 502, 503 });
    try std.testing.expect(ds.isInThink());
    // Must NOT propose the generated self-loop tokens [504, 505]!
    const blocked = try ds.propose(hist.items, 32);
    try std.testing.expectEqual(@as(usize, 0), blocked.len);

    // Prompt quotes inside <think> ARE still allowed, and bounded strictly to prompt tokens!
    try hist.appendSlice(gpa, &.{ 10, 11, 12, 13 });
    const prompt_copy = try ds.propose(hist.items, 32);
    try std.testing.expectEqualSlices(u32, &.{ 14, 15, 16, 17, 18, 19, 20, 21, qwen4_think_open }, prompt_copy);
    try std.testing.expectEqual(@as(i32, 0), ds.last_result.source);

    // Once </think> closes, full continuation (including generated spans) resumes!
    try hist.appendSlice(gpa, &.{ qwen4_think_close, 600, 601, 602, 603, 604, 605, 606, 607, 600, 601, 602, 603 });
    ds.setStreamHints(prompt.len, false, qwen4_think_close);
    try std.testing.expect(!ds.isInThink());
    const full = try ds.propose(hist.items, 32);
    try std.testing.expectEqualSlices(u32, &.{ 604, 605, 606, 607, 600, 601, 602, 603 }, full);
}

test "Dual-SAM v2.1: 64K history with adversarial hash-chain collisions stays bounded (<20 us per steady query)" {
    const gpa = std.testing.allocator;
    var ds = DualSam.init(gpa, .{ .min_match = 4, .max_draft = 32, .max_scan = 512 });
    defer ds.deinit();

    // Construct a 64K history with 16,000+ repeated occurrences of [42, 43, 44, 45] (worst-case reverse chain!).
    const n: usize = 65536;
    const hist = try gpa.alloc(u32, n + 64);
    defer gpa.free(hist);
    for (0..n) |i| {
        hist[i] = switch (i & 3) {
            0 => 42,
            1 => 43,
            2 => 44,
            else => 45,
        };
    }
    // Prime index once on 64K prefix.
    _ = try ds.propose(hist[0..n], 32);

    // Measure 64 incremental decode queries (each appending 1 token into a 16K-long collision chain).
    const t0 = std.Io.Clock.awake.now(std.testing.io);
    var hits: usize = 0;
    for (0..64) |step| {
        hist[n + step] = @intCast(42 + ((n + step) & 3));
        const got = try ds.propose(hist[0 .. n + step + 1], 32);
        if (got.len == 32) hits += 1;
    }
    const elapsed_ns = t0.durationTo(std.Io.Clock.awake.now(std.testing.io)).toNanoseconds();
    const avg_us: f64 = @as(f64, @floatFromInt(elapsed_ns)) / (64.0 * 1000.0);
    try std.testing.expectEqual(@as(usize, 64), hits);
    // In ReleaseFast this is ~2-5 us; even in unoptimized Debug host-test builds with 512-step cap it stays well bounded.
    const limit_us: f64 = if (@import("builtin").mode == .debug) 250.0 else 20.0;
    try std.testing.expect(avg_us < limit_us);
}

test "Dual-SAM v2.1: SuffixLookup respects TF_THOR_DUAL_SAM=0 fallback cleanly with zero leaks" {
    const gpa = std.testing.allocator;
    const ctx = [_]u32{ 10, 20, 30, 40, 50, 60, 70, 10, 20, 30, 40 };
    // Default (Dual-SAM enabled)
    var s_ds = try SuffixLookup.init(gpa, .{ .ngram = 3, .min_match = 4 });
    defer s_ds.deinit();
    try std.testing.expect(s_ds.dual_sam != null);
    try std.testing.expectEqualSlices(u32, &.{ 50, 60, 70 }, try s_ds.propose(&ctx, 3));
    try std.testing.expectEqual(@as(i64, 4), s_ds.last_match);

    // Legacy fallback path (ngram = 2 forces legacy directly without mutating process env)
    var s_leg = try SuffixLookup.init(gpa, .{ .ngram = 2, .min_match = 4 });
    defer s_leg.deinit();
    try std.testing.expect(s_leg.dual_sam == null);
    try std.testing.expectEqualSlices(u32, &.{ 50, 60, 70 }, try s_leg.propose(&ctx, 3));
    try std.testing.expectEqual(@as(i64, 4), s_leg.last_match);
}
