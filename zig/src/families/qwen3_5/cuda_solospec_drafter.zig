//! lanes.drafter.Drafter adapter over CUDA SoloSpec One-Pass/Two-Pass runtime and LiteTree head.
const std = @import("std");
const lanes = @import("lanes");
const core = @import("core");
const E = @import("cuda_engine.zig");
const Solospec = @import("cuda_solospec.zig");
const ss = core.solospec;
const dr = lanes.drafter;
const Stream = lanes.Stream;

/// Stream-to-cache resolver wired from cuda_native.Lanes at drafter open.
pub const CacheLookup = struct {
    ptr: *anyopaque,
    lookup: *const fn (*anyopaque, *Stream) ?*E.Cache,
};

/// Forward output produced by either the production CUDA Engine or a host test executor.
pub const ForwardOutput = struct {
    topk: usize,
    ids: []u32,
    logits: []f32,
    hidden: ?[]f32 = null,
};

/// Pluggable execution seam defaulting to the real CUDA Engine forward, readout, and cache rollback.
pub const RuntimeExecutor = struct {
    ptr: *anyopaque,
    forward_draft: *const fn (
        ptr: *anyopaque,
        stream: *Stream,
        draft_ids: []const u32,
        mask: ss.schedule.HybridMask,
        topk: usize,
        want_hidden: bool,
        out_ids: []u32,
        out_logits: []f32,
        out_hidden: ?[]f32,
    ) anyerror!void,
    forward_one_pass: *const fn (
        ptr: *anyopaque,
        stream: *Stream,
        verify_ids: []const u32,
        draft_ids: []const u32,
        mask: ss.schedule.HybridMask,
        topk: usize,
        want_hidden: bool,
        out_verify_tokens: []u32,
        out_ids: []u32,
        out_logits: []f32,
        out_hidden: ?[]f32,
    ) anyerror!void,
    commit_or_rollback: *const fn (
        ptr: *anyopaque,
        stream: *Stream,
        accepted_rows: []const u32,
    ) anyerror!void,
    embed_fn: *const fn (ctx: *const anyopaque, token_id: u32, out: []f32) bool,
    embed_ctx: *const anyopaque,
};

const StreamCtx = struct {
    held: ss.tree_head.Proposal = .{},
    has_held: bool = false,
    committed: u64 = 0,
    last_pending: u32 = 0,
    carry: ss.schedule.CarryState = .{},
    budget: ss.schedule.AdaptiveBudget,
};

/// CUDA SoloSpec drafter implementing TensorFold shared lane drafting without extra KV cache.
pub const SoloSpecDrafter = struct {
    gpa: std.mem.Allocator,
    e: *E.Engine,
    state: *Solospec.State,
    lookup: ?CacheLookup = null,
    executor: ?RuntimeExecutor = null,
    fused: ?@import("cuda_solospec_onepass.zig").Pending = null,
    streams: std.AutoHashMapUnmanaged(*Stream, StreamCtx) = .empty,
    no_taps: [0]u32 = .{},
    costs_buf: [E.most_window]f64 = @splat(1.0),
    n_costs: usize = 0,

    pub fn init(gpa: std.mem.Allocator, io: std.Io, e: *E.Engine, dir: []const u8) !*SoloSpecDrafter {
        return initWithImage(gpa, io, e, dir, @import("cuda").kernels.qwen35_loop);
    }

    pub fn initWithImage(gpa: std.mem.Allocator, io: std.Io, e: *E.Engine, dir: []const u8, image: []const u8) !*SoloSpecDrafter {
        const st = try Solospec.State.initWithImage(gpa, io, e, dir, image);
        errdefer st.deinit();
        const self = try gpa.create(SoloSpecDrafter);
        self.* = .{ .gpa = gpa, .e = e, .state = st };
        e.solospec = st;
        return self;
    }

    pub fn deinit(self: *SoloSpecDrafter) void {
        if (self.e.solospec == self.state) self.e.solospec = null;
        if (self.fused) |p| p.deinit(self.gpa);
        self.streams.deinit(self.gpa);
        self.state.deinit();
        self.gpa.destroy(self);
    }

    pub fn bindCacheLookup(self: *SoloSpecDrafter, ptr: *anyopaque, lookup: *const fn (*anyopaque, *Stream) ?*E.Cache) void {
        self.lookup = .{ .ptr = ptr, .lookup = lookup };
    }

    pub fn setExecutor(self: *SoloSpecDrafter, exec: ?RuntimeExecutor) void {
        self.executor = exec;
    }

    pub fn reserve(self: *SoloSpecDrafter, count: u32) !void {
        try self.streams.ensureTotalCapacity(self.gpa, count);
    }

    pub fn drafter(self: *SoloSpecDrafter) dr.Drafter {
        return .{
            .kind = "SoloSpec",
            .borrow_target = true,
            .ptr = self,
            .vtable = &.{
                .taps = tapsFn,
                .facts = factsFn,
                .open = openFn,
                .absorb = absorbFn,
                .hold = holdFn,
                .held = heldFn,
                .release = releaseFn,
                .tree = treeFn,
                .chances = chancesFn,
            },
        };
    }

    /// Execute One-Pass fused [verify | draft] forward, score next tree via LiteTree, and guard GDN commits.
    pub fn runOnePassRound(
        self: *SoloSpecDrafter,
        stream: *Stream,
        verify_ids: []const u32,
        verify_parents: []const i32,
        anchor_row: usize,
        draft_rows: usize,
        accepted_rows: []const u32,
        out_verify_tokens: []u32,
    ) !ss.tree_head.Proposal {
        const ctx = self.streams.getPtr(stream) orelse return error.UnknownSoloSpecStream;
        if (verify_ids.len == 0 or verify_ids.len != verify_parents.len or out_verify_tokens.len < verify_ids.len or anchor_row >= verify_ids.len or accepted_rows.len == 0) {
            return error.InvalidSoloSpecRound;
        }
        const cap = @min(@max(draft_rows, 1), @min(self.state.max_draft_block, @as(usize, ctx.budget.current)));
        const head_ptr: ?*const ss.weights.LoadedTreeHead = if (self.state.bundle.tree_head) |*h| h else null;
        const k: usize = if (head_ptr) |h| @intCast(h.config.k) else @min(self.e.g.vocab, 8);
        var draft_ids: [ss.schedule.max_window]u32 = undefined;
        fillDraftInputs(draft_ids[0..cap], verify_ids[anchor_row], &ctx.carry, self.state.mask_token_id);
        const total_cands = try std.math.mul(usize, cap, k);
        const cand_ids = try self.gpa.alloc(u32, total_cands);
        defer self.gpa.free(cand_ids);
        const cand_logits = try self.gpa.alloc(f32, total_cands);
        defer self.gpa.free(cand_logits);
        const hidden_buf: ?[]f32 = if (head_ptr) |h| try self.gpa.alloc(f32, try std.math.mul(usize, cap, h.config.d_h)) else null;
        defer if (hidden_buf) |hb| self.gpa.free(hb);
        const mask = try ss.schedule.HybridMask.buildOnePass(verify_parents, cap, anchor_row);
        if (!mask.verifyIsolated()) return error.MaskIsolationBroken;
        if (self.executor) |exec| {
            try self.state.guard.beginRound(ctx.committed, verify_ids.len, cap);
            errdefer _ = self.state.guard.rollbackDraft();
            try exec.forward_one_pass(
                exec.ptr,
                stream,
                verify_ids,
                draft_ids[0..cap],
                mask,
                k,
                hidden_buf != null,
                out_verify_tokens[0..verify_ids.len],
                cand_ids,
                cand_logits,
                hidden_buf,
            );
            const next_len = try self.state.guard.commitAccepted(accepted_rows);
            try exec.commit_or_rollback(exec.ptr, stream, accepted_rows);
            ctx.committed = next_len;
        } else {
            const cache = self.resolveCache(stream) orelse return error.UnknownQwenStream;
            _ = try self.state.armOnePass(cache, verify_parents, anchor_row, cap);
            errdefer _ = self.state.rollbackCache(self.e, cache) catch {};
            var all_ids: [ss.schedule.max_window]u32 = undefined;
            @memcpy(all_ids[0..verify_ids.len], verify_ids);
            @memcpy(all_ids[verify_ids.len .. verify_ids.len + cap], draft_ids[0..cap]);
            const total = verify_ids.len + cap;
            try self.e.forward(&.{.{ .cache = cache, .rows = total, .parents = null, .undo = true }}, all_ids[0..total], .logits);
            for (0..verify_ids.len) |vr| {
                var top_id: [1]u32 = undefined;
                var top_lg: [1]f32 = undefined;
                try Solospec.extractTopKBf16(self.e.rowLogits(vr), 1, &top_id, &top_lg);
                out_verify_tokens[vr] = top_id[0];
            }
            for (0..cap) |dr_i| {
                try Solospec.extractTopKBf16(
                    self.e.rowLogits(verify_ids.len + dr_i),
                    k,
                    cand_ids[dr_i * k ..][0..k],
                    cand_logits[dr_i * k ..][0..k],
                );
            }
            if (hidden_buf) |hb| try self.state.readDraftHidden(self.e, verify_ids.len, cap, hb);
            ctx.committed = try self.state.commitAcceptedCache(self.e, cache, accepted_rows, @intCast(cap));
        }
        const prop = try self.scoreProposal(head_ptr, cap, k, cand_ids, cand_logits, hidden_buf, &ctx.carry, out_verify_tokens[accepted_rows[accepted_rows.len - 1]], cap);
        ctx.held = prop;
        ctx.has_held = true;
        return prop;
    }

    pub fn resolveCache(self: *SoloSpecDrafter, s: *Stream) ?*E.Cache {
        const lk = self.lookup orelse return null;
        return lk.lookup(lk.ptr, s);
    }

    fn cast(ptr: *anyopaque) *SoloSpecDrafter {
        return @ptrCast(@alignCast(ptr));
    }

    fn tapsFn(ptr: *anyopaque) []const u32 {
        return &cast(ptr).no_taps;
    }

    fn factsFn(ptr: *anyopaque) dr.Facts {
        const self = cast(ptr);
        const max_block: u32 = @intCast(self.state.max_draft_block);
        return .{
            .depth = max_block,
            .step_ms = 0.0,
            .fixed_block = true,
            .trees = true,
            .tree_nodes = @min(max_block, 16),
            .stream_bytes = 0,
            .chances = true,
        };
    }

    fn openFn(ptr: *anyopaque, s: *Stream) anyerror!void {
        const self = cast(ptr);
        const budget = try ss.schedule.AdaptiveBudget.init(
            2,
            @intCast(self.state.max_draft_block),
            self.state.budget.current,
            0.7,
        );
        try self.streams.put(self.gpa, s, .{ .budget = budget });
    }

    fn absorbFn(ptr: *anyopaque, items: []const dr.Absorb) anyerror!void {
        const self = cast(ptr);
        for (items) |it| {
            const ctx = self.streams.getPtr(it.stream) orelse return error.UnknownSoloSpecStream;
            const kept: u32 = if (it.rows) |r| @intCast(r.len) else @intCast(it.follow.len);
            if (!it.prompt and it.offered > 0) {
                const accepted_drafts: u32 = if (kept > 1) kept - 1 else 0;
                _ = ctx.budget.observe(accepted_drafts, it.offered, self.state.moe_active_experts);
            }
            const fused = try @import("cuda_solospec_onepass.zig").absorb(self, it);
            ctx.committed = it.start + kept;
            if (it.follow.len > 0) ctx.last_pending = it.follow[it.follow.len - 1];
            if (!fused) ctx.has_held = false;
        }
    }

    fn holdFn(ptr: *anyopaque, items: []const dr.Hold) anyerror!void {
        const self = cast(ptr);
        for (items) |it| try self.holdOne(it.stream, it.pending, it.depth);
    }

    fn holdOne(self: *SoloSpecDrafter, s: *Stream, pending: u32, max_nodes: u32) anyerror!void {
        const ctx = self.streams.getPtr(s) orelse return error.UnknownSoloSpecStream;
        if (ctx.has_held and ctx.last_pending == pending) {
            ctx.held.len = @min(ctx.held.len, @as(usize, @max(max_nodes, 1)));
            return;
        }
        const cap_u32 = @min(@max(max_nodes, 1), @min(@as(u32, @intCast(self.state.max_draft_block)), ctx.budget.current));
        const cap: usize = @intCast(cap_u32);
        const head_ptr: ?*const ss.weights.LoadedTreeHead = if (self.state.bundle.tree_head) |*h| h else null;
        const k: usize = if (head_ptr) |h| @intCast(h.config.k) else @min(self.e.g.vocab, 8);
        var draft_ids: [ss.schedule.max_window]u32 = undefined;
        fillDraftInputs(draft_ids[0..cap], pending, &ctx.carry, self.state.mask_token_id);
        const total_cands = try std.math.mul(usize, cap, k);
        const cand_ids = try self.gpa.alloc(u32, total_cands);
        defer self.gpa.free(cand_ids);
        const cand_logits = try self.gpa.alloc(f32, total_cands);
        defer self.gpa.free(cand_logits);
        const hidden_buf: ?[]f32 = if (head_ptr) |h| try self.gpa.alloc(f32, try std.math.mul(usize, cap, h.config.d_h)) else null;
        defer if (hidden_buf) |hb| self.gpa.free(hb);
        const mask = try ss.schedule.HybridMask.buildTwoPassDraft(cap);
        if (!mask.verifyIsolated()) return error.MaskIsolationBroken;
        if (self.executor) |exec| {
            try self.state.guard.beginRound(ctx.committed, 0, cap);
            errdefer _ = self.state.guard.rollbackDraft();
            try exec.forward_draft(exec.ptr, s, draft_ids[0..cap], mask, k, hidden_buf != null, cand_ids, cand_logits, hidden_buf);
            _ = self.state.guard.rollbackDraft();
            try exec.commit_or_rollback(exec.ptr, s, &.{});
        } else {
            const cache = self.resolveCache(s) orelse return error.UnknownQwenStream;
            const room = cache.cap -| cache.len;
            if (room == 0) return error.QwenContextFull;
            const run_cap = @min(cap, @min(room, self.e.verify_rows));
            const run_mask = if (run_cap == cap) mask else try ss.schedule.HybridMask.buildTwoPassDraft(run_cap);
            try self.state.prepareTwoPass(self.e, cache, run_cap);
            errdefer _ = self.state.rollbackCache(self.e, cache) catch {};
            try self.e.forward(&.{.{ .cache = cache, .rows = run_cap, .undo = true }}, draft_ids[0..run_cap], .logits);
            for (0..run_cap) |dr_i| {
                try Solospec.extractTopKBf16(
                    self.e.rowLogits(dr_i),
                    k,
                    cand_ids[dr_i * k ..][0..k],
                    cand_logits[dr_i * k ..][0..k],
                );
            }
            if (hidden_buf) |hb| try self.state.readDraftHidden(self.e, 0, run_cap, hb[0 .. run_cap * self.state.hidden_dim]);
            _ = try self.state.rollbackCache(self.e, cache);
            _ = run_mask;
            const prop = try self.scoreProposal(
                head_ptr,
                run_cap,
                k,
                cand_ids[0 .. run_cap * k],
                cand_logits[0 .. run_cap * k],
                if (hidden_buf) |hb| hb[0 .. run_cap * self.state.hidden_dim] else null,
                &ctx.carry,
                pending,
                run_cap,
            );
            ctx.held = prop;
            ctx.has_held = true;
            ctx.last_pending = pending;
            return;
        }
        const prop = try self.scoreProposal(head_ptr, cap, k, cand_ids, cand_logits, hidden_buf, &ctx.carry, pending, cap);
        ctx.held = prop;
        ctx.has_held = true;
        ctx.last_pending = pending;
    }

    pub fn scoreProposal(
        self: *SoloSpecDrafter,
        head_ptr: ?*const ss.weights.LoadedTreeHead,
        rows: usize,
        k: usize,
        cand_ids: []const u32,
        cand_logits: []const f32,
        hidden_buf: ?[]const f32,
        carry: *const ss.schedule.CarryState,
        pending: u32,
        max_nodes: usize,
    ) !ss.tree_head.Proposal {
        const EmbedCtx = struct { state: *Solospec.State, e: *E.Engine };
        var cuda_embed: EmbedCtx = .{ .state = self.state, .e = self.e };
        const cudaEmbedFn = struct {
            fn call(raw_ctx: *const anyopaque, tok: u32, out: []f32) bool {
                const ec: *const EmbedCtx = @ptrCast(@alignCast(raw_ctx));
                return ec.state.readTargetEmbedding(ec.e, tok, out);
            }
        }.call;
        const cands: ss.tree_head.Candidates = .{
            .rows = rows,
            .topk = k,
            .ids = cand_ids,
            .logits = cand_logits,
            .hidden = hidden_buf,
            .d_h = if (head_ptr) |h| h.config.d_h else 0,
            .embed_ctx = if (self.executor) |ex| ex.embed_ctx else &cuda_embed,
            .embed_fn = if (self.executor) |ex| ex.embed_fn else cudaEmbedFn,
        };
        const branch_limit = @min(k, ss.tree_head.default_branch);
        return ss.tree_head.selectTree(self.gpa, head_ptr, cands, carry, pending, max_nodes, branch_limit);
    }

    fn heldFn(ptr: *anyopaque, streams: []const *Stream, outs: []const []u32) anyerror!void {
        const self = cast(ptr);
        if (streams.len != outs.len) return error.InvalidSoloSpecRound;
        for (streams, outs) |s, out| {
            const ctx = self.streams.getPtr(s) orelse return error.UnknownSoloSpecStream;
            if (!ctx.has_held or ctx.held.len == 0) {
                @memset(out, ctx.last_pending);
                continue;
            }
            const n = @min(out.len, ctx.held.len);
            @memcpy(out[0..n], ctx.held.tokens[0..n]);
            if (n < out.len) @memset(out[n..], ctx.held.tokens[n - 1]);
        }
    }

    fn releaseFn(ptr: *anyopaque, s: *Stream) void {
        const self = cast(ptr);
        if (self.fused) |p| if (p.stream == s) {
            _ = self.state.rollbackCache(self.e, p.cache) catch {};
            p.deinit(self.gpa);
            self.fused = null;
        };
        _ = self.streams.remove(s);
    }

    fn treeFn(ptr: *anyopaque, s: *Stream, gpa: std.mem.Allocator) anyerror!?lanes.stream.Held {
        const self = cast(ptr);
        const ctx = self.streams.getPtr(s) orelse return null;
        if (!ctx.has_held or ctx.held.len == 0) {
            return .{ .count = 0, .tokens = try gpa.alloc(u32, 0) };
        }
        const tokens = try gpa.dupe(u32, ctx.held.tokens[0..ctx.held.len]);
        errdefer gpa.free(tokens);
        const parents = try gpa.dupe(i32, ctx.held.parents[0..ctx.held.len]);
        return .{ .count = @intCast(ctx.held.len), .tokens = tokens, .parents = parents };
    }

    fn chancesFn(ptr: *anyopaque, s: *Stream, out: []f64) anyerror!bool {
        const self = cast(ptr);
        const ctx = self.streams.getPtr(s) orelse return false;
        if (!ctx.has_held or out.len > ctx.held.len) return false;
        for (out, 0..) |*dst, i| dst.* = @exp(ctx.held.path_logp[i]);
        return true;
    }
};

fn fillDraftInputs(dst: []u32, pending: u32, carry: *const ss.schedule.CarryState, mask_token_id: u32) void {
    dst[0] = pending;
    for (1..dst.len) |i| {
        dst[i] = if (carry.len > 0 and i - 1 < carry.len) carry.token_ids[i - 1] else mask_token_id;
    }
}
