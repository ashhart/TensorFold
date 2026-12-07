//! Zero-Copy Hybrid KV + GDN Multi-Turn Prefix Cache.
//!
//! Solves one of the hardest serving problems for Hybrid Recurrent + Attention models
//! (Qwen3.5 / Qwen3.8 Gated DeltaNet + GQA):
//!   - Full-attention KV slots [0..prefix_len) are reused in-place with ZERO bytes copied.
//!   - Recurrent GDN state + 3-tap conv history are checkpointed into fast GPU buffers
//!     and restored in a single `copy_u4` command buffer (< 0.5 ms on 0.8B/2B, < 2 ms on 27B).
//!   - Automatically inserts a boundary checkpoint after `<|im_end|>` system/context blocks
//!     so both multi-turn follow-ups AND different user queries sharing a system prompt
//!     get instant prefix cache hits with 100% bit-exact parity.
const std = @import("std");
const mtl = @import("metal4.zig");
const model_mod = @import("model.zig");

const Model = model_mod.Model;
const Buffer = mtl.Buffer;
const nowMs = model_mod.nowMs;
const ergo_dspark_mod = @import("ergo_dspark.zig");

const CopyParams = extern struct { count: u32 };

pub const PrefillResult = struct {
    next_tok: u32,
    cached_tokens: usize,
    prefilled_tokens: usize,
    restore_ms: f64,
    prefill_ms: f64,
};

const Checkpoint = struct {
    valid: bool = false,
    prefix_len: u32 = 0,
    next_tok: u32 = 0,
    state_buf: Buffer,
    hist_buf: Buffer,
};

pub const HybridPrefixCache = struct {
    a: std.mem.Allocator,
    m: *Model,
    checkpoints: []Checkpoint,
    live_tokens: std.ArrayList(u32) = .empty,
    im_end_id: u32,

    /// Allocate `max_slots` GPU GDN+conv checkpoint slots (e.g. 4 on 27B, 8 on 0.8B/2B).
    pub fn init(a: std.mem.Allocator, m: *Model, max_slots: usize, im_end_id: u32) !HybridPrefixCache {
        const cap = @max(2, max_slots);
        const cps = try a.alloc(Checkpoint, cap);
        var created: usize = 0;
        errdefer {
            for (0..created) |i| {
                cps[i].state_buf.deinit();
                cps[i].hist_buf.deinit();
            }
            a.free(cps);
        }

        const sb = m.gdn_state_buf.len;
        const hb = m.gdn_hist_buf.len;
        for (0..cap) |i| {
            const st = try m.ctx.allocBuffer(sb);
            errdefer st.deinit();
            const hi = try m.ctx.allocBuffer(hb);
            cps[i] = .{ .state_buf = st, .hist_buf = hi };
            created += 1;
        }
        m.ctx.commitResidency();

        return .{
            .a = a,
            .m = m,
            .checkpoints = cps,
            .im_end_id = im_end_id,
        };
    }

    pub fn deinit(self: *HybridPrefixCache) void {
        self.live_tokens.deinit(self.a);
        for (self.checkpoints) |*cp| {
            cp.state_buf.deinit();
            cp.hist_buf.deinit();
        }
        self.a.free(self.checkpoints);
    }

    /// Invalidate all checkpoints (e.g., after an out-of-band `m.reset()` or multi-stream wave).
    pub fn invalidate(self: *HybridPrefixCache) void {
        self.live_tokens.clearRetainingCapacity();
        for (self.checkpoints) |*cp| cp.valid = false;
    }

    /// Notify the cache that generation appended `gen_tokens` after the prompt so the
    /// live KV/GDN state now represents `live_tokens ++ gen_tokens`, and save a checkpoint
    /// at the end of the turn so the next multi-turn follow-up hits the entire conversation!
    pub fn commitGenerated(self: *HybridPrefixCache, gen_tokens: []const u32, last_next_tok: u32) !void {
        if (gen_tokens.len == 0) return;
        try self.live_tokens.appendSlice(self.a, gen_tokens);
        // Only save if model position matches live_tokens length
        if (self.m.pos == self.live_tokens.items.len) {
            try self.saveCheckpoint(self.m.pos, last_next_tok);
        }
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

    fn saveCheckpoint(self: *HybridPrefixCache, prefix_len: u32, next_tok: u32) !void {
        if (prefix_len == 0) return;
        // Overwrite existing checkpoint at same prefix_len, or pick an empty slot, or evict deepest/middle slot (preserving shortest system prompt slot 0!).
        var slot: ?usize = null;
        for (self.checkpoints, 0..) |cp, i| {
            if (cp.valid and cp.prefix_len == prefix_len) {
                slot = i;
                break;
            }
        }
        if (slot == null) {
            for (self.checkpoints, 0..) |cp, i| {
                if (!cp.valid) {
                    slot = i;
                    break;
                }
            }
        }
        if (slot == null) {
            // Keep index 0 (typically the shortest shared system prompt checkpoint), evict the oldest/smallest other slot > 0
            var best_idx: usize = 1;
            var best_len: u32 = self.checkpoints[1].prefix_len;
            for (1..self.checkpoints.len) |i| {
                if (self.checkpoints[i].prefix_len < best_len) {
                    best_len = self.checkpoints[i].prefix_len;
                    best_idx = i;
                }
            }
            slot = best_idx;
        }
        const idx = slot.?;
        try copyState(self.m, self.m.gdn_state_buf, self.checkpoints[idx].state_buf, self.m.gdn_hist_buf, self.checkpoints[idx].hist_buf);
        self.checkpoints[idx].valid = true;
        self.checkpoints[idx].prefix_len = prefix_len;
        self.checkpoints[idx].next_tok = next_tok;
    }

    /// Prefill `prompt` using the deepest valid GPU GDN+conv checkpoint + zero-copy KV cache reuse.
    /// When `need_logits_buf` is true (e.g. `temperature > 0` sampling), ensures at least 1 final token
    /// is evaluated so `m.logits_buf[0]` is freshly populated.
    pub fn prefillCached(self: *HybridPrefixCache, prompt: []const u32, chunk_size: u32, need_logits_buf: bool) !PrefillResult {
        if (prompt.len == 0) return error.EmptyPrompt;
        const m = self.m;

        // 1. Compute longest common prefix with live KV buffer
        var lcp: usize = 0;
        const max_lcp = @min(prompt.len, self.live_tokens.items.len);
        while (lcp < max_lcp and prompt[lcp] == self.live_tokens.items[lcp]) : (lcp += 1) {}

        // If we need full logits for sampling, we must run at least the final prompt token
        const max_reusable: usize = if (need_logits_buf and lcp == prompt.len and lcp > 0) lcp - 1 else lcp;

        // 2. Find deepest valid checkpoint <= max_reusable
        var hit_idx: ?usize = null;
        var hit_len: u32 = 0;
        for (self.checkpoints, 0..) |cp, i| {
            if (cp.valid and cp.prefix_len <= max_reusable and cp.prefix_len > hit_len) {
                hit_len = cp.prefix_len;
                hit_idx = i;
            }
        }

        const t_rest0 = nowMs();
        if (hit_idx) |hi| {
            // Invalidate any checkpoints strictly deeper than hit_len (their KV slots are about to be overwritten)
            for (self.checkpoints) |*cp| {
                if (cp.valid and cp.prefix_len > hit_len) cp.valid = false;
            }
            try copyState(m, self.checkpoints[hi].state_buf, m.gdn_state_buf, self.checkpoints[hi].hist_buf, m.gdn_hist_buf);
            m.pos = hit_len;
        } else {
            // Complete miss: reset KV/GDN and invalidate all checkpoints
            self.invalidate();
            m.reset();
            hit_len = 0;
        }
        const restore_ms = nowMs() - t_rest0;

        // Exact full-prompt cache hit for greedy decoding!
        if (hit_len == prompt.len) {
            return .{
                .next_tok = self.checkpoints[hit_idx.?].next_tok,
                .cached_tokens = hit_len,
                .prefilled_tokens = 0,
                .restore_ms = restore_ms,
                .prefill_ms = 0,
            };
        }

        // Update live_tokens to match the new prompt
        self.live_tokens.clearRetainingCapacity();
        try self.live_tokens.appendSlice(self.a, prompt);

        // 3. Auto-detect a natural system/context turn boundary (`<|im_end|>` + optional `\n`) inside the
        //    uncached delta so sibling requests sharing the same system prompt hit immediately!
        const suffix = prompt[hit_len..];
        var split_rel: ?usize = null;
        if (self.im_end_id != 0 and suffix.len >= 32) {
            // Find the FIRST `<|im_end|>` in the uncached suffix that leaves >= 4 tokens remaining
            for (0..suffix.len - 4) |k| {
                if (suffix[k] == self.im_end_id) {
                    const boundary = k + 1;
                    if (boundary >= 16) {
                        split_rel = boundary;
                        break;
                    }
                }
            }
        }

        const t_pp0 = nowMs();
        var next_tok: u32 = 0;
        if (split_rel) |sr| {
            // Prefill up to system/turn boundary, save checkpoint, then prefill remainder
            const tok_mid = try m.prefill(suffix[0..sr], chunk_size);
            try self.saveCheckpoint(m.pos, tok_mid);
            next_tok = try m.prefill(suffix[sr..], chunk_size);
        } else {
            next_tok = try m.prefill(suffix, chunk_size);
        }
        const prefill_ms = nowMs() - t_pp0;

        // Save checkpoint at the end of this prompt (for exact repeats & multi-turn continuation)
        try self.saveCheckpoint(m.pos, next_tok);

        return .{
            .next_tok = next_tok,
            .cached_tokens = hit_len,
            .prefilled_tokens = suffix.len,
            .restore_ms = restore_ms,
            .prefill_ms = prefill_ms,
        };
    }
};

// ============================================================================
// Ergo + Ergo-DSpark Prefix KV Cache (Zero-Copy BF16/INT8 Global KV + Local-512 Snapshot
// + 4K-Stride Sub-Checkpoints + Dual Host-RAM Backup: Pinned System/Tools + Saved Conversation!)
// ============================================================================
const ErgoCheckpoint = struct {
    valid: bool = false,
    drafter_valid: bool = false,
    has_next_tok: bool = false,
    prefix_len: u32 = 0,
    next_tok: u32 = 0,
    local_k: []u8,
    local_v: []u8,
};

const ErgoSubLocalSnap = struct {
    prefix_len: u32,
    local_k: []u8,
    local_v: []u8,
};

const ErgoHostSnapshot = struct {
    tokens: []u32 = &.{},
    local_k: []u8 = &.{},
    local_v: []u8 = &.{},
    global_k: []u8 = &.{},
    global_v: []u8 = &.{},
    global_k_sc: []u8 = &.{},
    global_v_sc: []u8 = &.{},
    dr_k: []u8 = &.{},
    dr_v: []u8 = &.{},
    sub_locals: std.ArrayList(ErgoSubLocalSnap) = .empty,
    next_tok: u32 = 0,
    has_next_tok: bool = false,
    drafter_valid: bool = false,

    fn deinit(self: *ErgoHostSnapshot, a: std.mem.Allocator) void {
        if (self.tokens.len > 0) a.free(self.tokens);
        if (self.local_k.len > 0) a.free(self.local_k);
        if (self.local_v.len > 0) a.free(self.local_v);
        if (self.global_k.len > 0) a.free(self.global_k);
        if (self.global_v.len > 0) a.free(self.global_v);
        if (self.global_k_sc.len > 0) a.free(self.global_k_sc);
        if (self.global_v_sc.len > 0) a.free(self.global_v_sc);
        if (self.dr_k.len > 0) a.free(self.dr_k);
        if (self.dr_v.len > 0) a.free(self.dr_v);
        for (self.sub_locals.items) |s| {
            a.free(s.local_k);
            a.free(s.local_v);
        }
        self.sub_locals.deinit(a);
        self.* = .{};
    }
};

const HostMatch = struct {
    len: u32 = 0,
    sub_idx: ?usize = null,
};

pub const ErgoPrefixCache = struct {
    pub const max_pin_tokens: usize = 24576;
    pub const max_conv_backup_tokens: usize = 32768;
    const max_sub_snaps: usize = 6;

    a: std.mem.Allocator,
    m: *Model,
    checkpoints: []ErgoCheckpoint,
    pinned: ErgoHostSnapshot = .{},
    saved_conv: ErgoHostSnapshot = .{},
    live_tokens: std.ArrayList(u32) = .empty,
    turn_end_id: u32,
    n_local: usize,
    n_global: usize,
    max_win: usize,
    local_row_bytes: usize,
    global_row_bytes: usize,
    global_sc_row_bytes: usize,

    pub fn init(a: std.mem.Allocator, m: *Model, max_slots: usize, turn_end_id: u32) !ErgoPrefixCache {
        const cap = @max(2, max_slots);
        const n_local = m.c.numErgoLocalLayers();
        const n_global = m.c.numErgoGlobalLayers();
        const max_win = m.c.local_attention_window;
        const local_row_bytes = m.c.kvProjOut() * 2;
        const global_row_bytes = if (m.ergo_kv_i8) m.c.kvProjOut() else m.c.kvProjOut() * 2;
        const global_sc_row_bytes = if (m.ergo_kv_i8) m.c.num_kv_heads * 2 else 0;
        const snap_bytes = n_local * max_win * local_row_bytes;

        const cps = try a.alloc(ErgoCheckpoint, cap);
        var created: usize = 0;
        errdefer {
            for (0..created) |i| {
                a.free(cps[i].local_k);
                a.free(cps[i].local_v);
            }
            a.free(cps);
        }
        for (0..cap) |i| {
            const lk = try a.alloc(u8, snap_bytes);
            errdefer a.free(lk);
            const lv = try a.alloc(u8, snap_bytes);
            cps[i] = .{ .local_k = lk, .local_v = lv };
            created += 1;
        }
        return .{
            .a = a,
            .m = m,
            .checkpoints = cps,
            .turn_end_id = turn_end_id,
            .n_local = n_local,
            .n_global = n_global,
            .max_win = max_win,
            .local_row_bytes = local_row_bytes,
            .global_row_bytes = global_row_bytes,
            .global_sc_row_bytes = global_sc_row_bytes,
        };
    }

    pub fn deinit(self: *ErgoPrefixCache) void {
        self.pinned.deinit(self.a);
        self.saved_conv.deinit(self.a);
        self.live_tokens.deinit(self.a);
        for (self.checkpoints) |*cp| {
            self.a.free(cp.local_k);
            self.a.free(cp.local_v);
        }
        self.a.free(self.checkpoints);
    }

    /// Invalidates live GPU KV checkpoints while preserving host-RAM backups (`pinned` & `saved_conv`).
    pub fn invalidate(self: *ErgoPrefixCache) void {
        self.live_tokens.clearRetainingCapacity();
        for (self.checkpoints) |*cp| {
            cp.valid = false;
            cp.drafter_valid = false;
        }
    }

    pub fn pinnedTokens(self: *const ErgoPrefixCache) u32 {
        if (self.pinned.tokens.len > 0) return @intCast(self.pinned.tokens.len);
        return if (self.checkpoints.len > 0 and self.checkpoints[0].valid) self.checkpoints[0].prefix_len else 0;
    }

    pub fn maxCachedTokens(self: *const ErgoPrefixCache) u32 {
        var best: u32 = @intCast(@max(self.pinned.tokens.len, self.saved_conv.tokens.len));
        for (self.checkpoints) |cp| {
            if (cp.valid and cp.prefix_len > best) best = cp.prefix_len;
        }
        return best;
    }

    fn captureHostSnapshot(
        self: *ErgoPrefixCache,
        dst: *ErgoHostSnapshot,
        label: []const u8,
        prefix_tokens: []const u32,
        max_cap: usize,
        drafter_opt: ?*ergo_dspark_mod.ErgoDSpark,
        next_tok: u32,
        has_next_tok: bool,
        drafter_valid: bool,
    ) void {
        const L = prefix_tokens.len;
        if (L == 0 or L > max_cap) return;

        const dr_valid_eff = if (drafter_opt) |dr| (drafter_valid and L <= dr.window_size) else false;
        const local_bytes = self.n_local * self.max_win * self.local_row_bytes;
        const global_layer_bytes = L * self.global_row_bytes;
        const global_bytes = self.n_global * global_layer_bytes;
        const sc_layer_bytes = L * self.global_sc_row_bytes;
        const sc_bytes = self.n_global * sc_layer_bytes;
        const dr_row_bytes: usize = ergo_dspark_mod.kv_width * 2;
        const dr_layer_bytes = L * dr_row_bytes;
        const dr_bytes: usize = if (dr_valid_eff) ergo_dspark_mod.num_layers * dr_layer_bytes else 0;

        var next_snap = ErgoHostSnapshot{
            .next_tok = next_tok,
            .has_next_tok = has_next_tok,
            .drafter_valid = dr_valid_eff,
        };
        errdefer next_snap.deinit(self.a);

        next_snap.tokens = self.a.dupe(u32, prefix_tokens) catch return;
        next_snap.local_k = self.a.alloc(u8, local_bytes) catch return;
        next_snap.local_v = self.a.alloc(u8, local_bytes) catch return;
        next_snap.global_k = self.a.alloc(u8, global_bytes) catch return;
        next_snap.global_v = self.a.alloc(u8, global_bytes) catch return;
        if (sc_bytes > 0) {
            next_snap.global_k_sc = self.a.alloc(u8, sc_bytes) catch return;
            next_snap.global_v_sc = self.a.alloc(u8, sc_bytes) catch return;
        }
        if (dr_bytes > 0) {
            next_snap.dr_k = self.a.alloc(u8, dr_bytes) catch return;
            next_snap.dr_v = self.a.alloc(u8, dr_bytes) catch return;
        }

        const t0 = nowMs();
        self.copyLocalWindow(@intCast(L), next_snap.local_k, next_snap.local_v, true);
        for (0..self.n_global) |gi| {
            const dev_k = self.m.k_cache_buf.ptr + gi * self.m.kv_layer_stride;
            const dev_v = self.m.v_cache_buf.ptr + gi * self.m.kv_layer_stride;
            @memcpy(next_snap.global_k[gi * global_layer_bytes ..][0..global_layer_bytes], dev_k[0..global_layer_bytes]);
            @memcpy(next_snap.global_v[gi * global_layer_bytes ..][0..global_layer_bytes], dev_v[0..global_layer_bytes]);
            if (sc_layer_bytes > 0) {
                const dev_ks = self.m.ergo_global_k_sc_buf.ptr + gi * self.m.ergo_kv_sc_stride;
                const dev_vs = self.m.ergo_global_v_sc_buf.ptr + gi * self.m.ergo_kv_sc_stride;
                @memcpy(next_snap.global_k_sc[gi * sc_layer_bytes ..][0..sc_layer_bytes], dev_ks[0..sc_layer_bytes]);
                @memcpy(next_snap.global_v_sc[gi * sc_layer_bytes ..][0..sc_layer_bytes], dev_vs[0..sc_layer_bytes]);
            }
        }
        if (drafter_opt) |dr| {
            if (dr_bytes > 0) {
                for (0..ergo_dspark_mod.num_layers) |li| {
                    @memcpy(next_snap.dr_k[li * dr_layer_bytes ..][0..dr_layer_bytes], dr.layers[li].k_ctx.ptr[0..dr_layer_bytes]);
                    @memcpy(next_snap.dr_v[li * dr_layer_bytes ..][0..dr_layer_bytes], dr.layers[li].v_ctx.ptr[0..dr_layer_bytes]);
                }
            }
        }

        // Preserve any valid intermediate 4K/turn sub-checkpoints (< L) so partial prefix edits STILL hit!
        for (self.checkpoints) |cp| {
            if (!cp.valid or cp.prefix_len == 0 or cp.prefix_len >= L) continue;
            if (drafter_opt != null and !cp.drafter_valid) continue;
            if (next_snap.sub_locals.items.len >= max_sub_snaps) break;
            var dup = false;
            for (next_snap.sub_locals.items) |ex| {
                if (ex.prefix_len == cp.prefix_len) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            const sk = self.a.dupe(u8, cp.local_k) catch continue;
            const sv = self.a.dupe(u8, cp.local_v) catch {
                self.a.free(sk);
                continue;
            };
            next_snap.sub_locals.append(self.a, .{
                .prefix_len = cp.prefix_len,
                .local_k = sk,
                .local_v = sv,
            }) catch {
                self.a.free(sk);
                self.a.free(sv);
            };
        }

        const sub_bytes = next_snap.sub_locals.items.len * 2 * local_bytes;
        dst.deinit(self.a);
        dst.* = next_snap;
        const total_mib = @as(f64, @floatFromInt(2 * (local_bytes + global_bytes + sc_bytes + dr_bytes) + sub_bytes)) / (1024.0 * 1024.0);
        std.debug.print("[ergo-pin] saved {s} ({d} tok, {d} sub-ckpts) in host RAM ({d:.1} MiB, {d:.1} ms)\n", .{
            label, L, dst.sub_locals.items.len, total_mib, nowMs() - t0,
        });
    }

    fn savePinned(
        self: *ErgoPrefixCache,
        prefix_tokens: []const u32,
        drafter_opt: ?*ergo_dspark_mod.ErgoDSpark,
        next_tok: u32,
        has_next_tok: bool,
        drafter_valid: bool,
    ) void {
        const L = prefix_tokens.len;
        // Protect an existing large OMP system+tools pin from being overwritten by small side-channel requests!
        if (self.pinned.tokens.len >= 2048 and L < 2048) return;
        self.captureHostSnapshot(&self.pinned, "sys-pin", prefix_tokens, max_pin_tokens, drafter_opt, next_tok, has_next_tok, drafter_valid);
    }

    fn bestHostMatch(
        snap: *const ErgoHostSnapshot,
        prompt: []const u32,
        drafter_opt: ?*ergo_dspark_mod.ErgoDSpark,
        need_logits_buf: bool,
    ) HostMatch {
        if (snap.tokens.len == 0) return .{};
        if (drafter_opt != null and !snap.drafter_valid) return .{};

        var lcp: usize = 0;
        const max_lcp = @min(prompt.len, snap.tokens.len);
        while (lcp < max_lcp and prompt[lcp] == snap.tokens[lcp]) : (lcp += 1) {}
        if (lcp == 0) return .{};

        const max_reusable: usize = if (need_logits_buf and lcp == prompt.len and lcp > 0) lcp - 1 else lcp;
        const dr_cap: usize = if (drafter_opt) |dr| dr.window_size else std.math.maxInt(usize);

        var best = HostMatch{};
        const L = snap.tokens.len;
        if (L <= max_reusable and L <= dr_cap and !(L == prompt.len and (!snap.has_next_tok or need_logits_buf))) {
            best = .{ .len = @intCast(L), .sub_idx = null };
        }
        for (snap.sub_locals.items, 0..) |sub, si| {
            const sl: usize = sub.prefix_len;
            // Sub-snapshots do not carry next_tok, so require strictly < prompt.len
            if (sl > best.len and sl <= max_reusable and sl < prompt.len and sl <= dr_cap) {
                best = .{ .len = sub.prefix_len, .sub_idx = si };
            }
        }
        return best;
    }

    fn restoreHostSnapshot(
        self: *ErgoPrefixCache,
        snap: *const ErgoHostSnapshot,
        restore_len: u32,
        sub_idx: ?usize,
        drafter_opt: ?*ergo_dspark_mod.ErgoDSpark,
    ) u32 {
        const L: usize = restore_len;
        const snap_L: usize = snap.tokens.len;
        const global_copy_bytes = L * self.global_row_bytes;
        const global_snap_stride = snap_L * self.global_row_bytes;
        const sc_copy_bytes = L * self.global_sc_row_bytes;
        const sc_snap_stride = snap_L * self.global_sc_row_bytes;

        const lk = if (sub_idx) |si| snap.sub_locals.items[si].local_k else snap.local_k;
        const lv = if (sub_idx) |si| snap.sub_locals.items[si].local_v else snap.local_v;

        self.invalidate();
        self.copyLocalWindow(restore_len, lk, lv, false);
        for (0..self.n_global) |gi| {
            const dev_k = self.m.k_cache_buf.ptr + gi * self.m.kv_layer_stride;
            const dev_v = self.m.v_cache_buf.ptr + gi * self.m.kv_layer_stride;
            @memcpy(dev_k[0..global_copy_bytes], snap.global_k[gi * global_snap_stride ..][0..global_copy_bytes]);
            @memcpy(dev_v[0..global_copy_bytes], snap.global_v[gi * global_snap_stride ..][0..global_copy_bytes]);
            if (sc_copy_bytes > 0) {
                const dev_ks = self.m.ergo_global_k_sc_buf.ptr + gi * self.m.ergo_kv_sc_stride;
                const dev_vs = self.m.ergo_global_v_sc_buf.ptr + gi * self.m.ergo_kv_sc_stride;
                @memcpy(dev_ks[0..sc_copy_bytes], snap.global_k_sc[gi * sc_snap_stride ..][0..sc_copy_bytes]);
                @memcpy(dev_vs[0..sc_copy_bytes], snap.global_v_sc[gi * sc_snap_stride ..][0..sc_copy_bytes]);
            }
        }
        self.m.pos = restore_len;

        if (drafter_opt) |dr| {
            const dr_row_bytes: usize = ergo_dspark_mod.kv_width * 2;
            const dr_copy_bytes = L * dr_row_bytes;
            const dr_snap_stride = snap_L * dr_row_bytes;
            for (0..ergo_dspark_mod.num_layers) |li| {
                @memcpy(dr.layers[li].k_ctx.ptr[0..dr_copy_bytes], snap.dr_k[li * dr_snap_stride ..][0..dr_copy_bytes]);
                @memcpy(dr.layers[li].v_ctx.ptr[0..dr_copy_bytes], snap.dr_v[li * dr_snap_stride ..][0..dr_copy_bytes]);
            }
            dr.ctx_begin = 0;
            dr.ctx_end = restore_len;
            dr.committed_end = restore_len;
        }

        // Re-populate Slot 0 from restored snapshot so subsequent turns get fast zero-copy hits!
        @memcpy(self.checkpoints[0].local_k, lk);
        @memcpy(self.checkpoints[0].local_v, lv);
        self.checkpoints[0].valid = true;
        self.checkpoints[0].drafter_valid = snap.drafter_valid;
        self.checkpoints[0].has_next_tok = (sub_idx == null and snap.has_next_tok);
        self.checkpoints[0].prefix_len = restore_len;
        self.checkpoints[0].next_tok = if (sub_idx == null) snap.next_tok else 0;

        // Also re-populate any shallower sub-checkpoints (< restore_len) into slots 1..
        var next_slot: usize = 1;
        for (snap.sub_locals.items) |sub| {
            if (next_slot >= self.checkpoints.len) break;
            if (sub.prefix_len == 0 or sub.prefix_len >= restore_len) continue;
            @memcpy(self.checkpoints[next_slot].local_k, sub.local_k);
            @memcpy(self.checkpoints[next_slot].local_v, sub.local_v);
            self.checkpoints[next_slot].valid = true;
            self.checkpoints[next_slot].drafter_valid = snap.drafter_valid;
            self.checkpoints[next_slot].has_next_tok = false;
            self.checkpoints[next_slot].prefix_len = sub.prefix_len;
            self.checkpoints[next_slot].next_tok = 0;
            next_slot += 1;
        }
        return restore_len;
    }

    fn copyLocalWindow(self: *const ErgoPrefixCache, prefix_len: u32, snap_k: []u8, snap_v: []u8, comptime save: bool) void {
        if (prefix_len == 0 or self.n_local == 0) return;
        const win: usize = @min(@as(usize, prefix_len), self.max_win);
        const start_pos: usize = @as(usize, prefix_len) - win;
        const ring: usize = self.m.ergo_local_ring_size;
        const slot0: usize = start_pos % ring;
        const first_n: usize = @min(win, ring - slot0);
        const second_n: usize = win - first_n;
        const rb = self.local_row_bytes;
        const layer_snap_stride = self.max_win * rb;

        for (0..self.n_local) |li| {
            const dev_k = self.m.ergo_local_k_buf.ptr + li * self.m.ergo_local_kv_stride;
            const dev_v = self.m.ergo_local_v_buf.ptr + li * self.m.ergo_local_kv_stride;
            const host_k = snap_k.ptr + li * layer_snap_stride;
            const host_v = snap_v.ptr + li * layer_snap_stride;

            if (save) {
                @memcpy(host_k[0 .. first_n * rb], dev_k[slot0 * rb ..][0 .. first_n * rb]);
                @memcpy(host_v[0 .. first_n * rb], dev_v[slot0 * rb ..][0 .. first_n * rb]);
                if (second_n > 0) {
                    @memcpy(host_k[first_n * rb ..][0 .. second_n * rb], dev_k[0 .. second_n * rb]);
                    @memcpy(host_v[first_n * rb ..][0 .. second_n * rb], dev_v[0 .. second_n * rb]);
                }
            } else {
                @memcpy(dev_k[slot0 * rb ..][0 .. first_n * rb], host_k[0 .. first_n * rb]);
                @memcpy(dev_v[slot0 * rb ..][0 .. first_n * rb], host_v[0 .. first_n * rb]);
                if (second_n > 0) {
                    @memcpy(dev_k[0 .. second_n * rb], host_k[first_n * rb ..][0 .. second_n * rb]);
                    @memcpy(dev_v[0 .. second_n * rb], host_v[first_n * rb ..][0 .. second_n * rb]);
                }
            }
        }
    }

    fn saveCheckpoint(self: *ErgoPrefixCache, prefix_len: u32, next_tok: u32, has_next_tok: bool, drafter_valid: bool) void {
        if (prefix_len == 0) return;
        var slot: ?usize = null;
        for (self.checkpoints, 0..) |cp, i| {
            if (cp.valid and cp.prefix_len == prefix_len) {
                slot = i;
                break;
            }
        }
        if (slot == null) {
            for (self.checkpoints, 0..) |cp, i| {
                if (!cp.valid) {
                    slot = i;
                    break;
                }
            }
        }
        if (slot == null) {
            // Preserve slot 0 (deepest/pinned shared system+tools prompt!), evict smallest slot > 0
            var best_idx: usize = 1;
            var best_len: u32 = self.checkpoints[1].prefix_len;
            for (1..self.checkpoints.len) |i| {
                if (self.checkpoints[i].prefix_len < best_len) {
                    best_len = self.checkpoints[i].prefix_len;
                    best_idx = i;
                }
            }
            slot = best_idx;
        }
        const idx = slot.?;
        self.copyLocalWindow(prefix_len, self.checkpoints[idx].local_k, self.checkpoints[idx].local_v, true);
        self.checkpoints[idx].valid = true;
        self.checkpoints[idx].drafter_valid = drafter_valid;
        self.checkpoints[idx].has_next_tok = has_next_tok;
        self.checkpoints[idx].prefix_len = prefix_len;
        self.checkpoints[idx].next_tok = next_tok;
    }

    fn prefillSpan(
        self: *ErgoPrefixCache,
        span: []const u32,
        drafter_opt: ?*ergo_dspark_mod.ErgoDSpark,
        chunk_size: u32,
        want_last_logits: bool,
        save_intermediate_ckpts: bool,
    ) !u32 {
        const m = self.m;
        const step_cap: usize = @min(@as(usize, chunk_size), m.max_rows);
        const span_final_pos: u64 = @as(u64, m.pos) + span.len;
        var off: usize = 0;
        var tok: u32 = 0;
        while (off < span.len) {
            const n: u32 = @intCast(@min(span.len - off, step_cap));
            const is_last = (off + n == span.len);
            const pos0 = m.pos;
            const chunk_end_pos: u64 = @as(u64, pos0) + n;
            const skip_evicted_dr: bool = if (drafter_opt) |dr|
                (!is_last and chunk_end_pos > dr.window_size and chunk_end_pos + dr.window_size <= span_final_pos)
            else
                false;
            const saved_ane = m.ane_enabled;
            if (skip_evicted_dr) m.ane_enabled = false;
            const t0 = nowMs();
            tok = try m.prefillChunk(span[off..][0..n], is_last and want_last_logits);
            m.ane_enabled = saved_ane;
            const t1 = nowMs();
            var absorb_ms: f64 = 0.0;
            var flush_ms: f64 = 0.0;
            if (drafter_opt) |dr| {
                if (skip_evicted_dr) {
                    dr.discardPendingAne();
                    dr.committed_end += n;
                    dr.ctx_end = dr.committed_end;
                    dr.ctx_begin = @max(dr.ctx_begin, dr.ctx_end -| (@as(u64, dr.window_size) - 1));
                } else {
                    dr.absorbContiguous(n);
                    const t2 = nowMs();
                    absorb_ms = t2 - t1;
                    try dr.flushAll();
                    flush_ms = nowMs() - t2;
                }
            }
            std.debug.print("[ergo-pp] n={d} pos={d}->{d} target={d:.1}ms absorb={d:.1}ms flush={d:.1}ms\n", .{
                n, pos0, m.pos, t1 - t0, absorb_ms, flush_ms,
            });
            // Save 4K-stride checkpoints during multi-chunk prefill so dynamic tail edits never fall back to 0!
            if (save_intermediate_ckpts and !is_last and n >= 2048) {
                const dr_ok_mid: bool = if (drafter_opt) |dr|
                    (dr.ctx_begin == 0 and dr.ctx_end == m.pos and dr.committed_end == m.pos and m.pos <= dr.window_size)
                else
                    true;
                self.saveCheckpoint(m.pos, 0, false, dr_ok_mid);
            }
            off += n;
        }
        return tok;
    }

    /// Prefill `prompt` using the deepest valid Ergo KV + Ergo-DSpark checkpoint across:
    ///   1. Live GPU KV checkpoints (zero-copy up to 262K for continuations, 0..32K for rewinds),
    ///   2. Host-RAM `saved_conv` (preserves active multi-turn conversation across title-gen/smol calls!),
    ///   3. Host-RAM `pinned` system+tools backup + 4K sub-checkpoints (survives dynamic prompt tail edits!).
    pub fn prefillCached(
        self: *ErgoPrefixCache,
        prompt: []const u32,
        drafter_opt: ?*ergo_dspark_mod.ErgoDSpark,
        chunk_size: u32,
        need_logits_buf: bool,
    ) !PrefillResult {
        if (prompt.len == 0) return error.EmptyPrompt;
        const m = self.m;

        // 1. Live GPU checkpoint scan
        var lcp: usize = 0;
        const max_lcp = @min(prompt.len, self.live_tokens.items.len);
        while (lcp < max_lcp and prompt[lcp] == self.live_tokens.items[lcp]) : (lcp += 1) {}
        const max_reusable: usize = if (need_logits_buf and lcp == prompt.len and lcp > 0) lcp - 1 else lcp;

        var hit_idx: ?usize = null;
        var hit_len: u32 = 0;
        for (self.checkpoints, 0..) |cp, i| {
            if (!cp.valid) continue;
            const dr_can_hit: bool = if (drafter_opt) |dr|
                (cp.drafter_valid and
                    ((dr.ctx_end == cp.prefix_len and dr.committed_end == cp.prefix_len) or
                        (dr.ctx_begin == 0 and cp.prefix_len <= dr.ctx_end and cp.prefix_len <= dr.window_size)))
            else
                true;
            if (!dr_can_hit) continue;
            if (cp.prefix_len == prompt.len and (!cp.has_next_tok or need_logits_buf)) continue;
            if (cp.prefix_len <= max_reusable and cp.prefix_len > hit_len) {
                hit_len = cp.prefix_len;
                hit_idx = i;
            }
        }

        // 2. Host-RAM dual snapshot scan (`saved_conv` + `pinned`, including 4K sub-checkpoints!)
        const pin_m = bestHostMatch(&self.pinned, prompt, drafter_opt, need_logits_buf);
        const conv_m = bestHostMatch(&self.saved_conv, prompt, drafter_opt, need_logits_buf);

        const HitSource = enum { none, live, pinned, saved_conv };
        var src: HitSource = if (hit_idx != null) .live else .none;
        var best_len: u32 = hit_len;
        var best_sub: ?usize = null;
        if (pin_m.len > best_len) {
            best_len = pin_m.len;
            best_sub = pin_m.sub_idx;
            src = .pinned;
        }
        if (conv_m.len > best_len) {
            best_len = conv_m.len;
            best_sub = conv_m.sub_idx;
            src = .saved_conv;
        }

        if (self.live_tokens.items.len > 0 and best_len < self.live_tokens.items.len) {
            std.debug.print("[ergo-lcp] live={d} prompt={d} lcp={d} hit={d} src={s}\n", .{
                self.live_tokens.items.len, prompt.len, lcp, best_len, @tagName(src),
            });
        }

        const t_rest0 = nowMs();
        switch (src) {
            .saved_conv => {
                hit_len = self.restoreHostSnapshot(&self.saved_conv, best_len, best_sub, drafter_opt);
                hit_idx = 0;
            },
            .pinned => {
                hit_len = self.restoreHostSnapshot(&self.pinned, best_len, best_sub, drafter_opt);
                hit_idx = 0;
            },
            .live => {
                const hi = hit_idx.?;
                for (self.checkpoints) |*cp| {
                    if (cp.valid and cp.prefix_len > hit_len) {
                        cp.valid = false;
                        cp.drafter_valid = false;
                    }
                }
                self.copyLocalWindow(hit_len, self.checkpoints[hi].local_k, self.checkpoints[hi].local_v, false);
                m.pos = hit_len;
                if (drafter_opt) |dr| {
                    if (dr.ctx_end != hit_len or dr.committed_end != hit_len) {
                        dr.ctx_begin = 0;
                        dr.ctx_end = hit_len;
                        dr.committed_end = hit_len;
                    }
                }
            },
            .none => {
                // Before a small side-channel request (e.g. OMP title-gen!) wipes a long live conversation,
                // preserve the entire live conversation in host RAM so the user's next turn restores 100%!
                if (self.live_tokens.items.len >= 2048 and
                    prompt.len < 2048 and
                    m.pos == self.live_tokens.items.len and
                    self.live_tokens.items.len <= max_conv_backup_tokens)
                {
                    const live_dr_ok: bool = if (drafter_opt) |dr|
                        (dr.ctx_begin == 0 and dr.ctx_end == m.pos and dr.committed_end == m.pos and m.pos <= dr.window_size)
                    else
                        true;
                    self.captureHostSnapshot(
                        &self.saved_conv,
                        "conv-backup",
                        self.live_tokens.items,
                        max_conv_backup_tokens,
                        drafter_opt,
                        0,
                        false,
                        live_dr_ok,
                    );
                }
                self.invalidate();
                m.reset();
                if (drafter_opt) |dr| dr.reset();
                hit_len = 0;
            },
        }
        const restore_ms = nowMs() - t_rest0;

        if (hit_len == prompt.len) {
            return .{
                .next_tok = self.checkpoints[hit_idx.?].next_tok,
                .cached_tokens = hit_len,
                .prefilled_tokens = 0,
                .restore_ms = restore_ms,
                .prefill_ms = 0,
            };
        }

        self.live_tokens.clearRetainingCapacity();
        try self.live_tokens.appendSlice(self.a, prompt);

        // Auto-pin the first `<ctrl100>` system+tools boundary whenever the restored prefix hasn't passed it yet!
        const suffix = prompt[hit_len..];
        var prefix_has_turn_end = false;
        if (self.turn_end_id != 0) {
            for (prompt[0..hit_len]) |t| {
                if (t == self.turn_end_id) {
                    prefix_has_turn_end = true;
                    break;
                }
            }
        }
        var split_rel: ?usize = null;
        if (!prefix_has_turn_end and self.turn_end_id != 0 and suffix.len >= 32) {
            for (0..suffix.len - 4) |k| {
                if (suffix[k] == self.turn_end_id) {
                    const boundary = k + 1;
                    if (hit_len + boundary >= 16) {
                        split_rel = boundary;
                        break;
                    }
                }
            }
        }

        const t_pp0 = nowMs();
        var next_tok: u32 = 0;
        if (split_rel) |sr| {
            _ = try self.prefillSpan(suffix[0..sr], drafter_opt, chunk_size, false, true);
            const dr_ok_sys: bool = if (drafter_opt) |dr|
                (dr.ctx_begin == 0 and dr.ctx_end == m.pos and dr.committed_end == m.pos and m.pos <= dr.window_size)
            else
                true;
            self.saveCheckpoint(m.pos, 0, false, dr_ok_sys);
            self.savePinned(prompt[0..m.pos], drafter_opt, 0, false, dr_ok_sys);
            next_tok = try self.prefillSpan(suffix[sr..], drafter_opt, chunk_size, true, true);
        } else {
            next_tok = try self.prefillSpan(suffix, drafter_opt, chunk_size, true, true);
        }
        const prefill_ms = nowMs() - t_pp0;

        const dr_ok_end: bool = if (drafter_opt) |dr|
            (dr.ctx_end == m.pos and dr.committed_end == m.pos)
        else
            true;
        self.saveCheckpoint(m.pos, next_tok, true, dr_ok_end);

        return .{
            .next_tok = next_tok,
            .cached_tokens = hit_len,
            .prefilled_tokens = suffix.len,
            .restore_ms = restore_ms,
            .prefill_ms = prefill_ms,
        };
    }

    /// Commit actually-ingested generated tokens (`m.pos - live_tokens.len`) and flush drafter taps!
    pub fn commitGenerated(self: *ErgoPrefixCache, gen_tokens: []const u32, drafter_opt: ?*ergo_dspark_mod.ErgoDSpark) !void {
        const m = self.m;
        if (m.pos <= self.live_tokens.items.len) return;
        const committed: usize = @as(usize, m.pos) - self.live_tokens.items.len;
        if (committed > gen_tokens.len) return;
        try self.live_tokens.appendSlice(self.a, gen_tokens[0..committed]);
        var dr_ok = false;
        if (drafter_opt) |dr| {
            try dr.flushAll();
            dr_ok = (dr.ctx_end == m.pos and dr.committed_end == m.pos);
        }
        self.saveCheckpoint(m.pos, 0, false, dr_ok);
    }
};
