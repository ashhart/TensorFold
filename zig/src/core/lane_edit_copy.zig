//! Live `lanes/proposer` adapter for `core/edit_copy_drafter` (`TF_EDIT_COPY_DRAFT=1`, default off).
const std = @import("std");
const Allocator = std.mem.Allocator;
const lanes = @import("lanes");
const ecd = @import("edit_copy_drafter/root.zig");

/// Per-stream adapter bridging `edit_copy_drafter.SuffixIndex` + `Arbiter` into `lanes.SuffixLookup`.
pub const Adapter = struct {
    index: ecd.SuffixIndex,
    arbiter: ecd.Arbiter,
    out_buf: [ecd.arbiter.max_supported_k]u32 = undefined,
    tail_buf: [32]u32 = undefined,
    last_plan: ?ecd.RoundPlan = null,
    last_proposed_copy: u16 = 0,
    last_match_len: i64 = 0,
    last_end_pos: usize = 0,

    pub fn init(gpa: Allocator, max_draft_k: u16, neural_available: bool) !*Adapter {
        const k: u16 = std.math.clamp(max_draft_k, 1, ecd.arbiter.max_supported_k);
        var idx = try ecd.SuffixIndex.init(gpa, .{
            .ring_capacity = 8_192,
            .bucket_count = 4_096,
            .memory_budget = 2 * 1024 * 1024,
            .max_candidates_per_order = 16,
            .max_verify_len = 32,
        });
        errdefer idx.deinit();
        const arb = try ecd.Arbiter.init(.{
            .max_draft_k = k,
            .neural_available = neural_available,
        });
        const self = try gpa.create(Adapter);
        self.* = .{ .index = idx, .arbiter = arb };
        return self;
    }

    pub fn deinit(self: *Adapter, gpa: Allocator) void {
        self.index.deinit();
        gpa.destroy(self);
    }

    /// Attaches an edit-copy drafter adapter onto `lookup`; `lookup.deinit()` frees it automatically.
    pub fn attach(gpa: Allocator, lookup: *lanes.SuffixLookup, max_draft_k: u16, neural_available: bool) !void {
        const self = try init(gpa, max_draft_k, neural_available);
        lookup.edit_copy = .{ .ctx = self, .vtable = &vtable };
    }

    /// Synchronizes committed `history` into the rolling suffix ring, rolling back on any prefix mismatch.
    pub fn syncHistory(self: *Adapter, history: []const u32) void {
        const cur_u64 = self.index.len();
        const ret_start = self.index.retainedStart();
        const cur: usize = @intCast(@min(cur_u64, std.math.maxInt(usize)));
        if (history.len < ret_start) {
            self.index.reset();
        } else {
            const common_cap = @min(cur, history.len);
            const check_start: usize = @intCast(ret_start);
            var diverge: ?usize = null;
            if (common_cap > check_start) {
                var i = check_start;
                while (i < common_cap) : (i += 1) {
                    if (self.index.tokenAt(@intCast(i)) != history[i]) {
                        diverge = i;
                        break;
                    }
                }
            }
            if (diverge) |at| {
                self.index.rollbackTo(@intCast(at)) catch self.index.reset();
            } else if (history.len < cur) {
                self.index.rollbackTo(@intCast(history.len)) catch self.index.reset();
            }
        }
        const start: usize = @intCast(self.index.len());
        if (history.len > start) {
            self.index.appendSlice(history[start..]) catch {
                self.index.reset();
                const keep = @min(history.len, self.index.config.ring_capacity);
                self.index.appendSlice(history[history.len - keep ..]) catch {};
            };
        }
    }

    pub fn propose(self: *Adapter, history: []const u32, tail: []const u32, max_draft: i64) ![]const u32 {
        self.last_match_len = 0;
        self.last_end_pos = 0;
        self.last_plan = null;
        self.last_proposed_copy = 0;
        if (max_draft <= 0) return &.{};

        self.syncHistory(history);
        const cap: usize = @min(@as(usize, @intCast(max_draft)), @as(usize, self.arbiter.config.max_draft_k));
        if (cap == 0) return &.{};

        const proposal = if (tail.len == 0)
            try self.index.propose(cap, self.out_buf[0..cap])
        else blk: {
            const total = history.len + tail.len;
            const span = @min(total, self.tail_buf.len);
            const start = total - span;
            for (0..span) |i| {
                const pos = start + i;
                self.tail_buf[i] = if (pos < history.len) history[pos] else tail[pos - history.len];
            }
            break :blk try self.index.proposeForTail(self.tail_buf[0..span], cap, self.out_buf[0..cap]);
        };

        const plan = try self.arbiter.planRound(proposal);
        self.last_plan = plan;
        if (plan.copy_tokens == 0 or proposal.tokens.len == 0) return &.{};
        const take: usize = @min(@as(usize, plan.copy_tokens), proposal.tokens.len);
        self.last_proposed_copy = @intCast(take);
        self.last_match_len = @intCast(proposal.matched_suffix_len);
        self.last_end_pos = if (proposal.match_end_pos != ecd.suffix_index.absent)
            @intCast(@min(proposal.match_end_pos + 1, history.len))
        else
            0;
        return proposal.tokens[0..take];
    }

    pub fn observe(self: *Adapter, proposed: i64, accepted: i64) void {
        if (proposed <= 0) return;
        const plan = self.last_plan orelse return;
        const cap = self.arbiter.config.max_draft_k;
        const cprop: u16 = @intCast(@min(@as(usize, @intCast(proposed)), @as(usize, cap)));
        const acc: u16 = @intCast(@min(@as(usize, @intCast(@max(0, accepted))), @as(usize, cprop)));
        self.arbiter.recordOutcome(.{
            .plan = plan,
            .copy_proposed = cprop,
            .neural_proposed = 0,
            .accepted_total = acc,
            .bonus_emitted = true,
        }) catch {};
    }

    pub fn onRound(self: *Adapter, _: u32, _: u32) void {
        // Advance cooldown when a round bypassed copy proposals entirely (neural-only or plain decode).
        if (self.last_proposed_copy == 0 and self.arbiter.copy_cooldown > 0) {
            self.arbiter.copy_cooldown -= 1;
        }
        self.last_proposed_copy = 0;
    }

    fn of(ctx: *anyopaque) *Adapter {
        return @ptrCast(@alignCast(ctx));
    }

    fn proposeFn(ctx: *anyopaque, history: []const u32, tail: []const u32, max_draft: i64) anyerror![]const u32 {
        return of(ctx).propose(history, tail, max_draft);
    }
    fn observeFn(ctx: *anyopaque, proposed: i64, accepted: i64) void {
        of(ctx).observe(proposed, accepted);
    }
    fn roundFn(ctx: *anyopaque, rows: u32, kept: u32) void {
        of(ctx).onRound(rows, kept);
    }
    fn skipChainFn(ctx: *anyopaque, count: usize) bool {
        const self = of(ctx);
        const plan = self.last_plan orelse return false;
        return plan.strategy == .copy_only and count > 0;
    }
    fn lastMatchFn(ctx: *anyopaque) i64 {
        return of(ctx).last_match_len;
    }
    fn lastEndFn(ctx: *anyopaque) usize {
        return of(ctx).last_end_pos;
    }
    fn corroboratedFn(ctx: *anyopaque) bool {
        return of(ctx).last_match_len >= @as(i64, ecd.suffix_index.min_ngram);
    }
    fn deinitFn(ctx: *anyopaque, gpa: Allocator) void {
        of(ctx).deinit(gpa);
    }

    pub const vtable: lanes.proposer.EditCopyHooks.VTable = .{
        .propose = proposeFn,
        .observe = observeFn,
        .round = roundFn,
        .skip_chain = skipChainFn,
        .last_match = lastMatchFn,
        .last_end = lastEndFn,
        .corroborated = corroboratedFn,
        .deinit = deinitFn,
    };
};

pub const attach = Adapter.attach;
