//! Idle peer-GPU live post-think shadow-prefill state machine and allocator-safe Turn-2 registry.
const std = @import("std");

/// Opaque snapshot handle matching prompt_cache.Saved and lane_remote.Filled.saved.
pub const Saved = *anyopaque;
pub const GridMode = enum { relative_to_base, global_grid };
pub const EosTailPolicy = enum { aligned_only, flush_tail };
pub const State = enum { idle, bypassed, thinking, streaming, preempted, published };
pub const DispatchOutcome = enum { ignored, thinking, activated, buffered, dispatched, bypassed };
pub const PeerError = error{ Yielded, PeerBusy, PeerUnavailable, PinFailed, PrefillFailed, OutOfMemory };
pub const InitError = error{ InvalidChunkGrid, InvalidMaxAnswerTokens };

pub const Config = struct {
    chunk_grid: u32 = 256,
    grid_mode: GridMode = .relative_to_base,
    eos_tail_policy: EosTailPolicy = .aligned_only,
    max_answer_tokens: u32 = 65536,
};

/// Live peer rank load snapshot; shadow-prefill runs only while active_streams and queued_foreground are zero.
pub const PeerStatus = struct {
    peer_rank: u32 = 0,
    available: bool = false,
    active_streams: u32 = 0,
    queued_foreground: u32 = 0,

    pub fn isIdle(p: PeerStatus) bool {
        return p.available and p.active_streams == 0 and p.queued_foreground == 0;
    }
};

/// One exact chunk-grid-aligned slice dispatched to an idle peer rank.
pub const Slice = struct {
    peer_rank: u32,
    base_saved: Saved,
    start_pos: u32,
    end_pos: u32,
    full_prefix: []const u32,
    tokens: []const u32,
    chunk_index: u32,
    is_eos_tail: bool = false,
};

/// Peer-rank transport contract carrying an atomic cancel flag for in-flight foreground preemption.
pub const Exported = struct {
    payload: Saved,
    drop_ctx: *anyopaque,
    drop_fn: *const fn (ctx: *anyopaque, saved: Saved) void,
    portable: bool = true,
};

pub const PeerTransport = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        status: *const fn (ptr: *anyopaque) PeerStatus,
        pin_history: *const fn (ptr: *anyopaque, history_tokens: []const u32, history_len: u32, cancel: *const std.atomic.Value(bool)) PeerError!?Saved,
        prefill_slice: *const fn (ptr: *anyopaque, slice: Slice, cancel: *const std.atomic.Value(bool)) PeerError!Saved,
        drop: *const fn (ptr: *anyopaque, saved: Saved) void,
        export_saved: ?*const fn (ptr: *anyopaque, saved: Saved, at: u32, cancel: *const std.atomic.Value(bool)) PeerError!Exported = null,
    };

    pub fn status(t: PeerTransport) PeerStatus {
        return t.vtable.status(t.ptr);
    }

    pub fn pinHistory(t: PeerTransport, history_tokens: []const u32, history_len: u32, cancel: *const std.atomic.Value(bool)) PeerError!?Saved {
        return t.vtable.pin_history(t.ptr, history_tokens, history_len, cancel);
    }

    pub fn prefillSlice(t: PeerTransport, slice: Slice, cancel: *const std.atomic.Value(bool)) PeerError!Saved {
        return t.vtable.prefill_slice(t.ptr, slice, cancel);
    }

    pub fn drop(t: PeerTransport, saved: Saved) void {
        t.vtable.drop(t.ptr, saved);
    }
};

/// Closing delimiter configuration matching lanes.Stream think_end and think_close.
pub const ThinkRule = struct {
    think_end: i64 = -1,
    think_close: []const u32 = &.{},
    think_open: bool = true,
};

pub const Stats = struct {
    bypass_single_gpu: u64 = 0,
    bypass_peer_busy: u64 = 0,
    bypass_no_snapshot: u64 = 0,
    think_closes: u64 = 0,
    slices_dispatched: u64 = 0,
    tokens_shadow_prefilled: u64 = 0,
    preemptions: u64 = 0,
    partial_handoffs: u64 = 0,
    published_branches: u64 = 0,
};

pub const PublishReceipt = struct {
    at: u32,
    base_pos: u32,
    answer_tokens_warmed: u32,
    partial: bool,
    peer_rank: u32,
};

/// Input to Registry.publish; `prefix_tokens` is borrowed and cloned with the registry's own allocator.
pub const PublishInput = struct {
    saved: Saved,
    at: u32,
    base_pos: u32,
    prefix_tokens: []const u32,
    peer_rank: u32,
    partial: bool,
    portable: bool = false,
    cache_salt: ?u64 = null,
    drop_ctx: *anyopaque,
    drop_fn: *const fn (ctx: *anyopaque, saved: Saved) void,
};

const StoredEntry = struct {
    saved: Saved,
    at: u32,
    base_pos: u32,
    prefix_tokens: []u32,
    peer_rank: u32,
    partial: bool,
    portable: bool,
    cache_salt: ?u64,
    drop_ctx: *anyopaque,
    drop_fn: *const fn (ctx: *anyopaque, saved: Saved) void,
};

pub const Claimed = struct { saved: Saved, at: u32, portable: bool = false };
const Dropper = struct { ctx: *anyopaque, drop: *const fn (ctx: *anyopaque, saved: Saved) void };

/// Bounded thread-safe registry owning every stored prefix slice with its own allocator `r.gpa`.
pub const Registry = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    max_entries: usize,
    mutex: std.Io.Mutex = .init,
    entries: std.ArrayList(StoredEntry) = .empty,
    claimed_drops: std.AutoHashMapUnmanaged(usize, Dropper) = .empty,
    running: std.atomic.Value(u32) = .init(0),
    claimed_outstanding: std.atomic.Value(usize) = .init(0),

    pub fn init(gpa: std.mem.Allocator, io: std.Io, max_entries: usize) Registry {
        return .{ .gpa = gpa, .io = io, .max_entries = max_entries };
    }

    pub fn waitRunningZero(r: *Registry) void {
        while (r.running.load(.acquire) != 0 or r.claimed_outstanding.load(.acquire) != 0) {
            std.Thread.yield() catch {};
        }
    }

    /// Drops every buffered unpublished snapshot outside `r.mutex` without allocating.
    pub fn clear(r: *Registry) void {
        while (true) {
            r.mutex.lockUncancelable(r.io);
            const maybe: ?StoredEntry = if (r.entries.items.len > 0) r.entries.pop() else null;
            r.mutex.unlock(r.io);
            const e = maybe orelse break;
            e.drop_fn(e.drop_ctx, e.saved);
            r.gpa.free(e.prefix_tokens);
        }
    }

    pub fn deinit(r: *Registry) void {
        r.waitRunningZero();
        r.clear();
        r.mutex.lockUncancelable(r.io);
        r.entries.deinit(r.gpa);
        r.claimed_drops.deinit(r.gpa);
        r.mutex.unlock(r.io);
    }

    pub fn len(r: *Registry) usize {
        r.mutex.lockUncancelable(r.io);
        defer r.mutex.unlock(r.io);
        return r.entries.items.len;
    }

    /// Clones `input.prefix_tokens` with `r.gpa` and takes ownership of `input.saved` on success.
    pub fn publish(r: *Registry, input: PublishInput) !void {
        if (r.max_entries == 0) {
            input.drop_fn(input.drop_ctx, input.saved);
            return;
        }
        const owned_prefix = try r.gpa.dupe(u32, input.prefix_tokens);
        errdefer r.gpa.free(owned_prefix);
        const entry: StoredEntry = .{
            .saved = input.saved,
            .at = input.at,
            .base_pos = input.base_pos,
            .prefix_tokens = owned_prefix,
            .peer_rank = input.peer_rank,
            .partial = input.partial,
            .portable = input.portable,
            .cache_salt = input.cache_salt,
            .drop_ctx = input.drop_ctx,
            .drop_fn = input.drop_fn,
        };
        var dropped_entry: ?StoredEntry = null;
        r.mutex.lockUncancelable(r.io);
        defer {
            r.mutex.unlock(r.io);
            if (dropped_entry) |old| {
                old.drop_fn(old.drop_ctx, old.saved);
                r.gpa.free(old.prefix_tokens);
            }
        }
        for (r.entries.items, 0..) |existing, i| {
            if (existing.cache_salt == entry.cache_salt and std.mem.eql(u32, existing.prefix_tokens, entry.prefix_tokens)) {
                dropped_entry = existing;
                r.entries.items[i] = entry;
                return;
            }
        }
        try r.entries.ensureUnusedCapacity(r.gpa, 1);
        if (r.entries.items.len >= r.max_entries) dropped_entry = r.entries.orderedRemove(0);
        r.entries.appendAssumeCapacity(entry);
    }

    /// Fast length gate matching lane_remote.fill for unsalted prompts (`cached < at < prompt_len`).
    pub fn hasReadyPrefix(r: *Registry, prompt_len: u64, cached: u64) bool {
        return r.hasReadyPrefixSalted(prompt_len, cached, null);
    }

    /// Salt-aware length gate enforcing exact tenant isolation (`cache_salt == query_salt`).
    pub fn hasReadyPrefixSalted(r: *Registry, prompt_len: u64, cached: u64, cache_salt: ?u64) bool {
        r.mutex.lockUncancelable(r.io);
        defer r.mutex.unlock(r.io);
        for (r.entries.items) |e| {
            if (e.cache_salt == cache_salt and e.at > cached and e.at < prompt_len) return true;
        }
        return false;
    }

    /// Claims ownership of the longest exact-prefix unsalted branch strictly beyond `cached`.
    pub fn claim(r: *Registry, prompt: []const u32, cached: u64) ?Claimed {
        return r.claimSalted(prompt, cached, null);
    }

    /// Claims ownership of the longest exact-prefix branch matching `cache_salt` strictly beyond `cached`.
    pub fn claimSalted(r: *Registry, prompt: []const u32, cached: u64, cache_salt: ?u64) ?Claimed {
        r.mutex.lockUncancelable(r.io);
        defer r.mutex.unlock(r.io);
        var best_idx: ?usize = null;
        var best_at: u32 = 0;
        for (r.entries.items, 0..) |e, i| {
            if (e.cache_salt != cache_salt) continue;
            if (e.at <= cached or e.at >= prompt.len or e.at <= best_at) continue;
            if (!std.mem.eql(u32, prompt[0..e.at], e.prefix_tokens)) continue;
            best_idx = i;
            best_at = e.at;
        }
        const idx = best_idx orelse return null;
        const e = r.entries.items[idx];
        r.claimed_drops.put(r.gpa, @intFromPtr(e.saved), .{ .ctx = e.drop_ctx, .drop = e.drop_fn }) catch return null;
        _ = r.claimed_outstanding.fetchAdd(1, .acq_rel);
        _ = r.entries.orderedRemove(idx);
        r.gpa.free(e.prefix_tokens);
        return .{ .saved = e.saved, .at = e.at, .portable = e.portable };
    }

    /// Releases a claimed Saved handle via its owning peer callback outside the registry lock.
    pub fn dropSaved(r: *Registry, saved: Saved) void {
        var dropper: ?Dropper = null;
        r.mutex.lockUncancelable(r.io);
        if (r.claimed_drops.fetchRemove(@intFromPtr(saved))) |kv| dropper = kv.value;
        r.mutex.unlock(r.io);
        if (dropper) |d| {
            d.drop(d.ctx, saved);
            _ = r.claimed_outstanding.fetchSub(1, .acq_rel);
        }
    }
};

fn longestPrefixSuffix(pat: []const u32, length: usize) usize {
    var k: usize = length -| 1;
    while (k > 0) : (k -= 1) {
        if (std.mem.eql(u32, pat[0..k], pat[length - k .. length])) return k;
    }
    return 0;
}

/// Worker-owned state machine driving delimiter detection, chunk alignment, and preemption.
pub const Coordinator = struct {
    gpa: std.mem.Allocator,
    cfg: Config,
    peer: ?PeerTransport,
    state: State = .idle,
    think_rule: ThinkRule = .{},
    match_len: usize = 0,
    pending_history: []const u32 = &.{},
    prefix_buf: std.ArrayList(u32) = .empty,
    base_pos: u32 = 0,
    committed_pos: u32 = 0,
    cache_salt: ?u64 = null,
    committed_saved: ?Saved = null,
    active_peer_rank: u32 = 0,
    slices_sent: u32 = 0,
    stats: Stats = .{},

    pub fn init(gpa: std.mem.Allocator, cfg: Config, peer: ?PeerTransport) InitError!Coordinator {
        if (cfg.chunk_grid == 0) return error.InvalidChunkGrid;
        if (cfg.max_answer_tokens == 0) return error.InvalidMaxAnswerTokens;
        return .{ .gpa = gpa, .cfg = cfg, .peer = peer };
    }

    pub fn deinit(c: *Coordinator) void {
        c.reset();
        c.prefix_buf.deinit(c.gpa);
    }

    pub fn reset(c: *Coordinator) void {
        c.dropCommitted();
        c.prefix_buf.clearRetainingCapacity();
        c.pending_history = &.{};
        c.think_rule = .{};
        c.match_len = 0;
        c.base_pos = 0;
        c.committed_pos = 0;
        c.cache_salt = null;
        c.active_peer_rank = 0;
        c.slices_sent = 0;
        c.state = .idle;
    }

    pub fn beginTurn(c: *Coordinator, history_prefix: []const u32, think_rule: ThinkRule) void {
        c.reset();
        if (c.peer == null) {
            c.state = .bypassed;
            c.stats.bypass_single_gpu += 1;
            return;
        }
        if (history_prefix.len == 0 or history_prefix.len > std.math.maxInt(u32) or !think_rule.think_open) {
            c.state = .bypassed;
            c.stats.bypass_no_snapshot += 1;
            return;
        }
        if (think_rule.think_end < 0 and think_rule.think_close.len == 0) {
            c.state = .bypassed;
            c.stats.bypass_no_snapshot += 1;
            return;
        }
        c.pending_history = history_prefix;
        c.think_rule = think_rule;
        c.state = .thinking;
    }

    /// Processes one committed token; propagates error.Yielded immediately on peer preemption.
    pub fn onToken(c: *Coordinator, token: u32, cancel: *const std.atomic.Value(bool)) (PeerError || std.mem.Allocator.Error)!DispatchOutcome {
        return switch (c.state) {
            .idle, .bypassed, .preempted, .published => .ignored,
            .thinking => c.handleThinkingToken(token, cancel),
            .streaming => c.handleStreamingToken(token, cancel),
        };
    }

    pub fn onTokens(c: *Coordinator, tokens: []const u32, cancel: *const std.atomic.Value(bool)) (PeerError || std.mem.Allocator.Error)!DispatchOutcome {
        var best: DispatchOutcome = .ignored;
        for (tokens) |tok| best = mergeOutcome(best, try c.onToken(tok, cancel));
        return best;
    }

    /// Publishes committed stripped-think progress into `registry` (cloning prefix with `registry.gpa`).
    pub fn finishEos(c: *Coordinator, registry: ?*Registry, cancel: *const std.atomic.Value(bool)) !?PublishReceipt {
        var was_preempted = c.state == .preempted;
        if (c.state == .streaming and c.cfg.eos_tail_policy == .flush_tail) {
            const total: u32 = @intCast(c.prefix_buf.items.len);
            if (total > c.committed_pos) {
                _ = c.dispatchSlice(total, true, cancel) catch {
                    was_preempted = true;
                };
            }
        }
        if ((c.state != .streaming and c.state != .preempted) or c.committed_pos <= c.base_pos or c.committed_saved == null) {
            c.dropCommitted();
            c.state = .idle;
            return null;
        }
        const saved = c.committed_saved.?;
        const receipt: PublishReceipt = .{
            .at = c.committed_pos,
            .base_pos = c.base_pos,
            .answer_tokens_warmed = c.committed_pos - c.base_pos,
            .partial = was_preempted,
            .peer_rank = c.active_peer_rank,
        };
        if (registry) |reg| {
            const p = c.peer.?;
            if (p.vtable.export_saved) |export_fn| {
                const exported = try export_fn(p.ptr, saved, c.committed_pos, cancel);
                reg.publish(.{
                    .saved = exported.payload,
                    .at = c.committed_pos,
                    .base_pos = c.base_pos,
                    .prefix_tokens = c.prefix_buf.items[0..c.committed_pos],
                    .peer_rank = c.active_peer_rank,
                    .partial = was_preempted,
                    .portable = exported.portable,
                    .cache_salt = c.cache_salt,
                    .drop_ctx = exported.drop_ctx,
                    .drop_fn = exported.drop_fn,
                }) catch |err| {
                    exported.drop_fn(exported.drop_ctx, exported.payload);
                    return err;
                };
                c.dropCommitted();
            } else {
                // Registry.publish clones prefix_tokens with reg.gpa; saved stays with c if publish fails.
                try reg.publish(.{
                    .saved = saved,
                    .at = c.committed_pos,
                    .base_pos = c.base_pos,
                    .prefix_tokens = c.prefix_buf.items[0..c.committed_pos],
                    .peer_rank = c.active_peer_rank,
                    .partial = was_preempted,
                    .portable = false,
                    .cache_salt = c.cache_salt,
                    .drop_ctx = p.ptr,
                    .drop_fn = p.vtable.drop,
                });
                c.committed_saved = null;
            }
        } else {
            c.dropCommitted();
        }
        c.state = .published;
        c.stats.published_branches += 1;
        return receipt;
    }

    fn handleThinkingToken(c: *Coordinator, token: u32, cancel: *const std.atomic.Value(bool)) (PeerError || std.mem.Allocator.Error)!DispatchOutcome {
        if (!c.feedThinkDetector(token)) return .thinking;
        c.stats.think_closes += 1;
        const p = c.peer orelse {
            c.state = .bypassed;
            c.stats.bypass_single_gpu += 1;
            return .bypassed;
        };
        if (cancel.load(.acquire)) {
            c.markPreempted();
            return error.Yielded;
        }
        const st = p.status();
        if (!st.isIdle()) {
            c.state = .bypassed;
            c.stats.bypass_peer_busy += 1;
            return .bypassed;
        }
        const hist_len: u32 = @intCast(c.pending_history.len);
        const pinned = p.pinHistory(c.pending_history, hist_len, cancel) catch |err| switch (err) {
            error.Yielded, error.PeerBusy => {
                c.markPreempted();
                return error.Yielded;
            },
            error.OutOfMemory => return error.OutOfMemory,
            error.PeerUnavailable, error.PinFailed, error.PrefillFailed => {
                c.state = .bypassed;
                c.stats.bypass_no_snapshot += 1;
                return .bypassed;
            },
        };
        const handle = pinned orelse {
            c.state = .bypassed;
            c.stats.bypass_no_snapshot += 1;
            return .bypassed;
        };
        c.prefix_buf.clearRetainingCapacity();
        c.prefix_buf.appendSlice(c.gpa, c.pending_history) catch |err| {
            p.drop(handle);
            return err;
        };
        c.base_pos = hist_len;
        c.committed_pos = hist_len;
        c.committed_saved = handle;
        c.active_peer_rank = st.peer_rank;
        c.slices_sent = 0;
        c.state = .streaming;
        return .activated;
    }

    fn handleStreamingToken(c: *Coordinator, token: u32, cancel: *const std.atomic.Value(bool)) (PeerError || std.mem.Allocator.Error)!DispatchOutcome {
        if (c.prefix_buf.items.len - c.base_pos >= c.cfg.max_answer_tokens) return .buffered;
        try c.prefix_buf.append(c.gpa, token);
        const target_end = c.nextAlignedEnd();
        if (target_end <= c.committed_pos or c.prefix_buf.items.len < target_end) return .buffered;
        return c.dispatchSlice(target_end, false, cancel);
    }

    fn nextAlignedEnd(c: *const Coordinator) u32 {
        const g = c.cfg.chunk_grid;
        return switch (c.cfg.grid_mode) {
            .relative_to_base => c.committed_pos +| g,
            .global_grid => ((c.committed_pos / g) + 1) *| g,
        };
    }

    fn dispatchSlice(c: *Coordinator, end_pos: u32, is_eos_tail: bool, cancel: *const std.atomic.Value(bool)) PeerError!DispatchOutcome {
        const p = c.peer orelse {
            c.state = .bypassed;
            return .bypassed;
        };
        if (cancel.load(.acquire) or !p.status().isIdle()) {
            c.markPreempted();
            return error.Yielded;
        }
        const old_saved = c.committed_saved orelse {
            c.state = .bypassed;
            return .bypassed;
        };
        const slice: Slice = .{
            .peer_rank = c.active_peer_rank,
            .base_saved = old_saved,
            .start_pos = c.committed_pos,
            .end_pos = end_pos,
            .full_prefix = c.prefix_buf.items[0..end_pos],
            .tokens = c.prefix_buf.items[c.committed_pos..end_pos],
            .chunk_index = c.slices_sent,
            .is_eos_tail = is_eos_tail,
        };
        const new_saved = p.prefillSlice(slice, cancel) catch |err| switch (err) {
            error.Yielded, error.PeerBusy => {
                c.markPreempted();
                return error.Yielded;
            },
            else => {
                c.markPreempted();
                return err;
            },
        };
        // Previous committed snapshot is released only after replacement succeeds.
        if (new_saved != old_saved) p.drop(old_saved);
        const delta = end_pos - c.committed_pos;
        c.committed_saved = new_saved;
        c.committed_pos = end_pos;
        c.slices_sent += 1;
        c.stats.slices_dispatched += 1;
        c.stats.tokens_shadow_prefilled += delta;
        return .dispatched;
    }

    fn markPreempted(c: *Coordinator) void {
        c.state = .preempted;
        c.stats.preemptions += 1;
        if (c.committed_pos > c.base_pos) c.stats.partial_handoffs += 1;
    }

    fn dropCommitted(c: *Coordinator) void {
        if (c.committed_saved) |saved| {
            if (c.peer) |p| p.drop(saved);
            c.committed_saved = null;
        }
    }

    fn feedThinkDetector(c: *Coordinator, token: u32) bool {
        if (c.think_rule.think_end >= 0) return @as(i64, token) == c.think_rule.think_end;
        const pat = c.think_rule.think_close;
        if (pat.len == 0) return false;
        while (c.match_len > 0 and pat[c.match_len] != token) {
            c.match_len = longestPrefixSuffix(pat, c.match_len);
        }
        if (pat[c.match_len] == token) c.match_len += 1;
        if (c.match_len == pat.len) {
            c.match_len = 0;
            return true;
        }
        return false;
    }
};

fn outcomeRank(o: DispatchOutcome) u8 {
    return switch (o) {
        .ignored => 0,
        .thinking => 1,
        .buffered => 2,
        .bypassed => 3,
        .activated => 4,
        .dispatched => 5,
    };
}

fn mergeOutcome(a: DispatchOutcome, b: DispatchOutcome) DispatchOutcome {
    return if (outcomeRank(b) >= outcomeRank(a)) b else a;
}
