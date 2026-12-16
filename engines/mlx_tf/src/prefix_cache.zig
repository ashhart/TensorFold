//! Zero-Copy Hybrid KV + GDN Multi-Turn Prefix Cache.
const std = @import("std");
const mtl = @import("metal4.zig");
const model_mod = @import("model.zig");
const state_mod = @import("prefix_cache_state.zig");

const Model = model_mod.Model;
const Buffer = mtl.Buffer;
const nowMs = model_mod.nowMs;
const PrefixCacheState = state_mod.PrefixCacheState;

const CopyParams = extern struct { count: u32 };

pub const PrefillResult = struct {
    next_tok: u32,
    cached_tokens: usize,
    prefilled_tokens: usize,
    restore_ms: f64,
    prefill_ms: f64,
};

const SlotBuffers = struct {
    state_buf: Buffer,
    hist_buf: Buffer,
};

pub const HybridPrefixCache = struct {
    a: std.mem.Allocator,
    m: *Model,
    slots: []SlotBuffers,
    state: PrefixCacheState,

    /// Allocate `max_slots` GPU GDN+conv checkpoint slots (e.g. 4 on 27B, 8 on 0.8B/2B).
    pub fn init(a: std.mem.Allocator, m: *Model, max_slots: usize, im_end_id: u32) !HybridPrefixCache {
        if (m.c.is_lfm) return error.UnsupportedModel; // a slot holds GDN state, not the LFM2 short-conv history
        const cap = @max(2, max_slots);
        var state = try PrefixCacheState.init(a, cap, im_end_id);
        errdefer state.deinit();

        const slots = try a.alloc(SlotBuffers, cap);
        var created: usize = 0;
        errdefer {
            for (0..created) |i| {
                slots[i].state_buf.deinit();
                slots[i].hist_buf.deinit();
            }
            a.free(slots);
        }

        const sb = m.gdn_state_buf.len;
        const hb = m.gdn_hist_buf.len;
        for (0..cap) |i| {
            const st = try m.ctx.allocBuffer(sb);
            errdefer st.deinit();
            const hi = try m.ctx.allocBuffer(hb);
            slots[i] = .{ .state_buf = st, .hist_buf = hi };
            created += 1;
        }
        m.ctx.commitResidency();

        return .{
            .a = a,
            .m = m,
            .slots = slots,
            .state = state,
        };
    }

    pub fn deinit(self: *HybridPrefixCache) void {
        self.state.deinit();
        for (self.slots) |*sb| {
            sb.state_buf.deinit();
            sb.hist_buf.deinit();
        }
        self.a.free(self.slots);
    }

    /// Invalidate all checkpoints (e.g., after an out-of-band `m.reset()` or multi-stream wave).
    pub fn invalidate(self: *HybridPrefixCache) void {
        self.state.invalidate();
    }

    /// Commit stepped generated tokens matching `m.pos` and save a turn-end checkpoint.
    pub fn commitGenerated(self: *HybridPrefixCache, gen_tokens: []const u32, last_next_tok: u32) !void {
        if (gen_tokens.len == 0) return;
        const next_opt: ?u32 = if (last_next_tok == 0) null else last_next_tok;
        const slot = (try self.state.commitGenerated(self.m.pos, gen_tokens, next_opt)) orelse return;
        copyState(self.m, self.m.gdn_state_buf, self.slots[slot].state_buf, self.m.gdn_hist_buf, self.slots[slot].hist_buf) catch |err| {
            self.state.checkpoints[slot].valid = false;
            return err;
        };
    }

    fn copyState(m: *Model, src_s: Buffer, dst_s: Buffer, src_h: Buffer, dst_h: Buffer) !void {
        var cb = m.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(m.p.copy_u4);

        const s_u4: u32 = @intCast(src_s.len / 16);
        enc.setBuffer(src_s, 0, 0);
        enc.setBuffer(dst_s, 0, 1);
        enc.setValue(CopyParams{ .count = s_u4 }, 2);
        enc.dispatchThreads(.{ .width = s_u4, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        const h_u4: u32 = @intCast(src_h.len / 16);
        enc.setBuffer(src_h, 0, 0);
        enc.setBuffer(dst_h, 0, 1);
        enc.setValue(CopyParams{ .count = h_u4 }, 2);
        enc.dispatchThreads(.{ .width = h_u4, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        enc.end();
        cb.commit();
        try m.ctx.waitIdle();
    }

    fn saveCheckpoint(self: *HybridPrefixCache, prefix_len: u32, next_tok: u32, has_next_tok: bool) !void {
        const idx = self.state.chooseSaveSlot(prefix_len) orelse return;
        try copyState(self.m, self.m.gdn_state_buf, self.slots[idx].state_buf, self.m.gdn_hist_buf, self.slots[idx].hist_buf);
        self.state.recordCheckpoint(idx, prefix_len, next_tok, has_next_tok);
    }

    /// Prefill `prompt` using the deepest valid GPU GDN+conv checkpoint and zero-copy KV cache reuse.
    pub fn prefillCached(self: *HybridPrefixCache, prompt: []const u32, chunk_size: u32, need_logits_buf: bool) !PrefillResult {
        const plan = try self.state.planPrefill(prompt, need_logits_buf);
        const m = self.m;
        try @import("owner_lifecycle.zig").admitStaging(m);

        const t_rest0 = nowMs();
        if (plan.hit_idx) |hi| {
            copyState(m, self.slots[hi].state_buf, m.gdn_state_buf, self.slots[hi].hist_buf, m.gdn_hist_buf) catch |err| {
                self.invalidate();
                return err;
            };
            m.pos = self.state.applyRestore(hi);
        } else {
            _ = self.state.applyRestore(null);
            try m.resetChecked();
        }
        const restore_ms = nowMs() - t_rest0;

        if (plan.exact_next_tok) |exact_tok| {
            return .{
                .next_tok = exact_tok,
                .cached_tokens = plan.hit_len,
                .prefilled_tokens = 0,
                .restore_ms = restore_ms,
                .prefill_ms = 0,
            };
        }

        // Invalidate cache metadata if GPU prefill fails partway so live_tokens never outruns KV state.
        errdefer self.invalidate();

        const suffix = prompt[plan.hit_len..];
        const t_pp0 = nowMs();
        var next_tok: u32 = 0;
        if (plan.split_rel) |sr| {
            const tok_mid = try m.prefill(suffix[0..sr], chunk_size);
            try self.state.commitPrefilled(suffix[0..sr]);
            try self.saveCheckpoint(m.pos, tok_mid, true);
            next_tok = try m.prefill(suffix[sr..], chunk_size);
            try self.state.commitPrefilled(suffix[sr..]);
        } else {
            next_tok = try m.prefill(suffix, chunk_size);
            try self.state.commitPrefilled(suffix);
        }
        const prefill_ms = nowMs() - t_pp0;

        try self.saveCheckpoint(m.pos, next_tok, true);

        return .{
            .next_tok = next_tok,
            .cached_tokens = plan.hit_len,
            .prefilled_tokens = suffix.len,
            .restore_ms = restore_ms,
            .prefill_ms = prefill_ms,
        };
    }
};

test "prefix cache refuses LFM2 before allocating: no slot keeps the short-conv history that a hit resumes from" {
    var m: Model = undefined;
    m.c.is_lfm = true;
    try std.testing.expectError(error.UnsupportedModel, HybridPrefixCache.init(std.testing.failing_allocator, &m, 4, 7));
    m.c.is_lfm = false;
    try std.testing.expectError(error.OutOfMemory, HybridPrefixCache.init(std.testing.failing_allocator, &m, 4, 7));
}
