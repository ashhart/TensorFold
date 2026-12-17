//! Opt-in CUDA SoloSpec runtime for Qwen3.5/3.8: row-partitioned LoRA sideband, hybrid masks, and GDN guard.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const bf16 = @import("bf16_round");
const E = @import("cuda_engine.zig");
const Round = @import("cuda_round.zig");
const ss = core.solospec;
const sig = cuda.kernels.loop_sig;

pub const LayerSlot = struct {
    slot: ss.config.TargetSlot,
    in_dim: usize,
    out_dim: usize,
    a_t: u64,
    b_t: u64,
};

/// Active CUDA SoloSpec runtime state attached to Engine.solospec only when --drafter selects SoloSpec.
pub const State = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    bundle: ss.weights.LoadedBundle,
    mod: cuda.Module,
    lora_down: cuda.Function,
    lora_up: cuda.Function,
    weights_dev: cuda.DeviceBuffer,
    latent_dev: cuda.DeviceBuffer,
    embed_id_dev: ?cuda.DeviceBuffer = null,
    embed_row_dev: ?cuda.DeviceBuffer = null,
    undo_dev: ?cuda.DeviceBuffer = null,
    host_hidden: []u16 = &.{},
    host_embed_row: []u16 = &.{},
    layers: []?LayerSlot,
    rank: usize,
    hidden_dim: usize,
    mode: ss.schedule.Mode = .one_pass,
    pending_mask: ?ss.schedule.HybridMask = null,
    pending_cache: ?*E.Cache = null,
    pending_undo_saved: bool = false,
    active_verify_rows: usize = 0,
    active_draft_rows: usize = 0,
    guard: ss.schedule.RecurrentGuard = .{},
    carry: ss.schedule.CarryState = .{},
    budget: ss.schedule.AdaptiveBudget,
    moe_active_experts: u32 = 0,
    max_draft_block: usize,
    mask_token_id: u32 = 0,

    pub fn init(gpa: std.mem.Allocator, io: std.Io, e: *E.Engine, dir: []const u8) !*State {
        return initWithImage(gpa, io, e, dir, cuda.kernels.qwen35_loop);
    }

    pub fn initWithImage(gpa: std.mem.Allocator, io: std.Io, e: *E.Engine, dir: []const u8, image: []const u8) !*State {
        const specs = try buildLayerSpecs(gpa, e.g);
        defer gpa.free(specs);
        var bundle = try ss.weights.LoadedBundle.load(gpa, io, dir, specs);
        errdefer bundle.deinit();
        if (bundle.tree_head) |th| {
            if (th.config.d_h != e.g.hidden or th.config.d_embed != e.g.hidden) return error.MismatchedTreeHeadShape;
        }
        var mod = try cuda.Module.load(e.d, image);
        errdefer mod.unload();
        const lora_down = try mod.function("qwen35_loop_lora_down");
        const lora_up = try mod.function("qwen35_loop_lora_up");
        const rank = bundle.adapter.config.rank;
        const scale = bundle.adapter.config.scale;
        var total_bytes: usize = 0;
        for (bundle.adapter.layers) |opt| {
            const lw = opt orelse continue;
            const a_elems = try std.math.mul(usize, lw.in_dim, lw.rank);
            const b_elems = try std.math.mul(usize, lw.rank, lw.out_dim);
            total_bytes = try std.math.add(usize, total_bytes, E.aligned(try std.math.mul(usize, a_elems, 2)));
            total_bytes = try std.math.add(usize, total_bytes, E.aligned(try std.math.mul(usize, b_elems, 2)));
        }
        if (total_bytes == 0) return error.EmptyAdapter;
        var weights_dev = try cuda.DeviceBuffer.alloc(e.d, total_bytes);
        errdefer weights_dev.free();
        const latent_elems = try std.math.mul(usize, E.most_window, rank);
        const latent_bytes = E.aligned(try std.math.mul(usize, latent_elems, 2));
        var latent_dev = try cuda.DeviceBuffer.alloc(e.d, latent_bytes);
        errdefer latent_dev.free();
        var embed_id_dev: ?cuda.DeviceBuffer = null;
        errdefer if (embed_id_dev) |*b| b.free();
        var embed_row_dev: ?cuda.DeviceBuffer = null;
        errdefer if (embed_row_dev) |*b| b.free();
        var host_hidden: []u16 = &.{};
        errdefer if (host_hidden.len > 0) gpa.free(host_hidden);
        var host_embed_row: []u16 = &.{};
        errdefer if (host_embed_row.len > 0) gpa.free(host_embed_row);
        if (bundle.tree_head != null) {
            embed_id_dev = try cuda.DeviceBuffer.alloc(e.d, 256);
            embed_row_dev = try cuda.DeviceBuffer.alloc(e.d, E.aligned(try std.math.mul(usize, e.g.hidden, 2)));
            host_hidden = try gpa.alloc(u16, try std.math.mul(usize, E.most_window, e.g.hidden));
            host_embed_row = try gpa.alloc(u16, e.g.hidden);
        }
        const layer_slots = try gpa.alloc(?LayerSlot, bundle.adapter.layers.len);
        errdefer gpa.free(layer_slots);
        @memset(layer_slots, null);
        var max_elems: usize = 0;
        for (bundle.adapter.layers) |opt| {
            const lw = opt orelse continue;
            max_elems = @max(max_elems, @max(lw.in_dim * lw.rank, lw.rank * lw.out_dim));
        }
        const host_stage = try gpa.alloc(u16, max_elems);
        defer gpa.free(host_stage);
        var off: usize = 0;
        for (bundle.adapter.layers, 0..) |opt, li| {
            const lw = opt orelse continue;
            const a_elems = lw.in_dim * lw.rank;
            try ss.weights.LoadedAdapter.packTransposedABf16(lw, host_stage[0..a_elems]);
            try weights_dev.upload(off, std.mem.sliceAsBytes(host_stage[0..a_elems]));
            const a_ptr = weights_dev.ptr + off;
            off += E.aligned(a_elems * 2);
            const b_elems = lw.rank * lw.out_dim;
            try ss.weights.LoadedAdapter.packScaledTransposedBBf16(lw, scale, host_stage[0..b_elems]);
            try weights_dev.upload(off, std.mem.sliceAsBytes(host_stage[0..b_elems]));
            const b_ptr = weights_dev.ptr + off;
            off += E.aligned(b_elems * 2);
            layer_slots[li] = .{
                .slot = lw.slot,
                .in_dim = lw.in_dim,
                .out_dim = lw.out_dim,
                .a_t = a_ptr,
                .b_t = b_ptr,
            };
        }
        const max_block: usize = if (bundle.tree_head) |th| @min(@as(usize, th.config.depth), 16) else 8;
        const budget = try ss.schedule.AdaptiveBudget.init(2, @intCast(max_block), @intCast(@min(max_block, 8)), 0.7);
        const st = try gpa.create(State);
        st.* = .{
            .gpa = gpa,
            .d = e.d,
            .bundle = bundle,
            .mod = mod,
            .lora_down = lora_down,
            .lora_up = lora_up,
            .weights_dev = weights_dev,
            .latent_dev = latent_dev,
            .embed_id_dev = embed_id_dev,
            .embed_row_dev = embed_row_dev,
            .host_hidden = host_hidden,
            .host_embed_row = host_embed_row,
            .layers = layer_slots,
            .rank = rank,
            .hidden_dim = e.g.hidden,
            .budget = budget,
            .max_draft_block = max_block,
        };
        return st;
    }

    pub fn deinit(self: *State) void {
        if (self.undo_dev) |*b| b.free();
        if (self.host_embed_row.len > 0) self.gpa.free(self.host_embed_row);
        if (self.host_hidden.len > 0) self.gpa.free(self.host_hidden);
        if (self.embed_row_dev) |*b| b.free();
        if (self.embed_id_dev) |*b| b.free();
        self.gpa.free(self.layers);
        self.latent_dev.free();
        self.weights_dev.free();
        self.mod.unload();
        self.bundle.deinit();
        self.gpa.destroy(self);
    }

    pub fn clearActive(self: *State) void {
        self.active_verify_rows = 0;
        self.active_draft_rows = 0;
        self.pending_mask = null;
        self.pending_cache = null;
        self.pending_undo_saved = false;
    }

    /// Arm One-Pass fused [verify | draft] mask and GDN guard before Engine.forward runs Round.build.
    pub fn armOnePass(
        self: *State,
        cache: *E.Cache,
        verify_parents: []const i32,
        anchor_row: usize,
        draft_rows: usize,
    ) !ss.schedule.HybridMask {
        const mask = try ss.schedule.HybridMask.buildOnePass(verify_parents, draft_rows, anchor_row);
        if (!mask.verifyIsolated()) return error.MaskIsolationBroken;
        try self.guard.beginRound(cache.len, verify_parents.len, draft_rows);
        self.mode = .one_pass;
        self.pending_mask = mask;
        self.pending_cache = cache;
        self.pending_undo_saved = false;
        self.active_verify_rows = mask.verify_rows;
        self.active_draft_rows = mask.draft_rows;
        return mask;
    }

    /// Arm Two-Pass bidirectional draft block mask (verify_rows = 0) and rollback-only GDN guard.
    pub fn armTwoPassDraft(self: *State, cache: *E.Cache, draft_rows: usize) !ss.schedule.HybridMask {
        const mask = try ss.schedule.HybridMask.buildTwoPassDraft(draft_rows);
        if (!mask.verifyIsolated()) return error.MaskIsolationBroken;
        try self.guard.beginRound(cache.len, 0, draft_rows);
        self.mode = .two_pass;
        self.pending_mask = mask;
        self.pending_cache = cache;
        self.pending_undo_saved = false;
        self.active_verify_rows = 0;
        self.active_draft_rows = draft_rows;
        return mask;
    }

    /// Patch staged Ancestor and rowpar tables AFTER Round.build so hybrid masks are never overwritten.
    pub fn patchRoundTables(self: *State, st_buf: []u8, parts: []const E.Part, record: bool) !usize {
        const mask = self.pending_mask orelse return Round.build(st_buf, parts, record);
        if (!record or parts.len != 1) return error.InvalidSoloSpecRound;
        const total = mask.total();
        if (parts[0].rows != total) return error.InvalidSoloSpecRound;
        if (self.pending_cache) |expected| {
            if (parts[0].cache != expected) return error.InvalidSoloSpecRound;
        }
        if (!mask.verifyIsolated()) return error.MaskIsolationBroken;
        var parents: [ss.schedule.max_window]i32 = undefined;
        for (0..total) |r| {
            parents[r] = mask.rows[r].parent;
        }
        var part = parts[0];
        part.parents = parents[0..total];
        const peak = try Round.build(st_buf, &.{part}, record);
        const anc = Round.ancestors(st_buf);
        for (0..total) |r| anc[r] = .{ .bits = mask.rows[r].bits, .depth = mask.rows[r].depth, .chain = 0 };
        return peak;
    }

    /// Stage exact per-row M-RoPE positions (`seg.len + anc.depth + seg.delta`) for active SoloSpec masks.
    pub fn stagePositions(self: *const State, st_buf: []u8, seg: @import("cuda_cache.zig").Seg) bool {
        const mask = self.pending_mask orelse return false;
        const mpos: []i32 = @alignCast(std.mem.bytesAsSlice(i32, st_buf[Round.mpos_at..][0 .. 3 * Round.max_rows * 4]));
        const base: i32 = seg.len + seg.delta;
        for (0..mask.total()) |r| {
            const pos: i32 = base + @as(i32, @intCast(mask.rows[r].depth));
            for (0..Round.mrope_axes) |a| mpos[Round.mropeOffset(r, a)] = pos;
        }
        return true;
    }

    /// Stage One-Pass mask directly into a staged buffer and arm GDN guard (host helper and test seam).
    pub fn stageOnePass(
        self: *State,
        st_buf: []u8,
        committed_len: u64,
        verify_parents: []const i32,
        anchor_row: usize,
        draft_rows: usize,
    ) !ss.schedule.HybridMask {
        const mask = try ss.schedule.HybridMask.buildOnePass(verify_parents, draft_rows, anchor_row);
        if (!mask.verifyIsolated()) return error.MaskIsolationBroken;
        try self.guard.beginRound(committed_len, verify_parents.len, draft_rows);
        self.mode = .one_pass;
        self.pending_mask = mask;
        self.pending_cache = null;
        self.active_verify_rows = mask.verify_rows;
        self.active_draft_rows = mask.draft_rows;
        const anc = Round.ancestors(st_buf);
        for (0..mask.total()) |r| {
            anc[r] = .{ .bits = mask.rows[r].bits, .depth = mask.rows[r].depth, .chain = 0 };
        }
        return mask;
    }

    /// Authorize cache.keep against RecurrentGuard BEFORE GPU recurrent state is mutated.
    pub fn authorizeKeep(self: *State, cache: *E.Cache, accepted_rows: []const u32) !void {
        if (!self.guard.active) return;
        if (self.pending_cache) |expected| {
            if (expected != cache) return;
        }
        if (accepted_rows.len == 0) {
            _ = self.guard.rollbackDraft();
            self.clearActive();
            return;
        }
        _ = try self.guard.commitAccepted(accepted_rows);
        self.clearActive();
    }

    /// Commit only accepted verify rows into `cache` through RecurrentGuard + cache.keep.
    pub fn commitAcceptedCache(
        self: *State,
        e: *E.Engine,
        cache: *E.Cache,
        accepted_rows: []const u32,
        proposed_drafts: u32,
    ) !u64 {
        const next_len = try self.guard.commitAccepted(accepted_rows);
        self.clearActive();
        try cache.keep(e, accepted_rows);
        const accepted_drafts: u32 = if (accepted_rows.len > 1) @intCast(accepted_rows.len - 1) else 0;
        _ = self.budget.observe(accepted_drafts, proposed_drafts, self.moe_active_experts);
        return next_len;
    }

    pub fn prepareTwoPass(self: *State, e: *E.Engine, cache: *E.Cache, rows: usize) !void {
        _ = try self.armTwoPassDraft(cache, rows);
        errdefer {
            _ = self.guard.rollbackDraft();
            self.clearActive();
        }
        if (rows == 1 and !e.rollback_capable) try self.saveSingleRowBackup(e, cache);
    }

    /// Save a device GDN state backup before a 1-row draft pass when Engine.rollback_capable is false.
    pub fn saveSingleRowBackup(self: *State, e: *E.Engine, cache: *E.Cache) !void {
        const bytes = e.g.stateBytes();
        if (self.undo_dev == null or self.undo_dev.?.len < bytes) {
            if (self.undo_dev) |*old| old.free();
            self.undo_dev = null;
            self.undo_dev = try cuda.DeviceBuffer.alloc(e.d, bytes);
        }
        try self.undo_dev.?.copyFrom(0, cache.state.ptr, bytes, e.stream.handle);
        self.pending_undo_saved = true;
    }

    /// Roll back speculative draft state in `cache` without advancing committed GDN/KV length.
    pub fn rollbackCache(self: *State, e: *E.Engine, cache: *E.Cache) !u64 {
        const saved_undo = self.pending_undo_saved;
        const kept = self.guard.rollbackDraft();
        self.clearActive();
        if (cache.last) |last| {
            if (last.rows == 1 and !last.undo and saved_undo) {
                try cache.state.copyFrom(0, self.undo_dev.?.ptr, e.g.stateBytes(), e.stream.handle);
                cache.last = null;
                cache.len = last.start;
            } else {
                try cache.keep(e, &.{});
            }
        }
        return kept;
    }

    /// Read back draft rows' final BF16 hidden states from Engine.h into host FP32 buffer.
    pub fn readDraftHidden(self: *State, e: *E.Engine, row_start: usize, draft_rows: usize, out_f32: []f32) !void {
        const elems = try std.math.mul(usize, draft_rows, self.hidden_dim);
        if (out_f32.len < elems or self.host_hidden.len < elems) return error.InvalidCandidates;
        const byte_off = try std.math.mul(usize, try std.math.mul(usize, row_start, self.hidden_dim), 2);
        const bytes = try std.math.mul(usize, elems, 2);
        try e.d.check(
            e.d.api.cuMemcpyDtoHAsync_v2(std.mem.sliceAsBytes(self.host_hidden[0..elems]).ptr, e.h + byte_off, bytes, e.stream.handle),
            "cuMemcpyDtoHAsync",
        );
        try e.stream.synchronize();
        for (self.host_hidden[0..elems], out_f32[0..elems]) |bits, *dst| dst.* = bf16.value(bits);
    }

    /// Read one target token embedding vector into FP32 (supports mapped host, BF16 device, and quantized tables).
    pub fn readTargetEmbedding(self: *State, e: *E.Engine, token_id: u32, out_f32: []f32) bool {
        if (token_id >= e.g.vocab or out_f32.len != self.hidden_dim) return false;
        if (e.host_embed) |hb| {
            const row = hb.slice(u16)[@as(usize, token_id) * self.hidden_dim ..][0..self.hidden_dim];
            for (row, out_f32) |bits, *dst| dst.* = bf16.value(bits);
            return true;
        }
        if (self.host_embed_row.len < self.hidden_dim) return false;
        if (e.embed_bits == 16 and e.embed_w != 0) {
            const byte_off = @as(usize, token_id) * self.hidden_dim * 2;
            const dst_bytes = std.mem.sliceAsBytes(self.host_embed_row[0..self.hidden_dim]);
            e.d.check(e.d.api.cuMemcpyDtoH_v2(dst_bytes.ptr, e.embed_w + byte_off, dst_bytes.len), "cuMemcpyDtoH") catch return false;
            for (self.host_embed_row[0..self.hidden_dim], out_f32) |bits, *dst| dst.* = bf16.value(bits);
            return true;
        }
        const id_dev = self.embed_id_dev orelse return false;
        const row_dev = self.embed_row_dev orelse return false;
        var tok_buf = [1]u32{token_id};
        id_dev.upload(0, std.mem.sliceAsBytes(&tok_buf)) catch return false;
        e.embed(id_dev.ptr, row_dev.ptr, 1, e.tables.ptr + Round.params_at) catch return false;
        const dst_bytes = std.mem.sliceAsBytes(self.host_embed_row[0..self.hidden_dim]);
        e.d.check(e.d.api.cuMemcpyDtoHAsync_v2(dst_bytes.ptr, row_dev.ptr, dst_bytes.len, e.stream.handle), "cuMemcpyDtoHAsync") catch return false;
        e.stream.synchronize() catch return false;
        for (self.host_embed_row[0..self.hidden_dim], out_f32) |bits, *dst| dst.* = bf16.value(bits);
        return true;
    }

    /// Dispatch row-partitioned BF16 LoRA strictly on draft rows [verify_rows..verify_rows+draft_rows).
    pub fn applyLayer(
        self: *const State,
        e: anytype,
        layer_idx: usize,
        slot: ss.config.TargetSlot,
        x_ptr: u64,
        in_dim: usize,
        out_ptr: u64,
        out_dim: usize,
        total_rows: usize,
    ) !void {
        if (self.active_draft_rows == 0) return;
        if (layer_idx >= self.layers.len) return;
        const ls = self.layers[layer_idx] orelse return;
        if (ls.slot != slot) return;
        if (ls.in_dim != in_dim or ls.out_dim != out_dim) return error.MismatchedAdapterShape;
        const part: ss.sideband.Partition = .{
            .verify_rows = self.active_verify_rows,
            .draft_rows = self.active_draft_rows,
        };
        try part.checkTotal(total_rows);
        const x_off = try std.math.mul(usize, try std.math.mul(usize, part.verify_rows, in_dim), 2);
        const out_off = try std.math.mul(usize, try std.math.mul(usize, part.verify_rows, out_dim), 2);
        const x_draft = x_ptr + x_off;
        const out_draft = out_ptr + out_off;
        const down_args = .{
            x_draft,
            ls.a_t,
            self.latent_dev.ptr,
            @as(c_int, @intCast(in_dim)),
            @as(c_int, @intCast(self.rank)),
            @as(u64, 0),
        };
        sig.check(sig.lora_down, @TypeOf(down_args));
        try e.run(self.lora_down, .{ part.draft_rows, self.rank, 1 }, .{ 256, 1, 1 }, down_args);
        const up_args = .{
            out_draft,
            self.latent_dev.ptr,
            ls.b_t,
            @as(c_int, @intCast(out_dim)),
            @as(c_int, @intCast(self.rank)),
            @as(c_int, @intCast(out_dim)),
            @as(c_int, 0),
            @as(u64, 0),
        };
        sig.check(sig.lora_up, @TypeOf(up_args));
        try e.run(self.lora_up, .{ part.draft_rows, 1, 1 }, .{ 256, 1, 1 }, up_args);
    }

    pub fn buildLayerSpecs(gpa: std.mem.Allocator, g: E.Geometry) ![]ss.weights.LayerSpec {
        const specs = try gpa.alloc(ss.weights.LayerSpec, g.layers);
        for (specs, 0..) |*sp, i| {
            const is_lin = g.linear[i];
            sp.* = .{
                .is_linear = is_lin,
                .in_dim = if (is_lin) g.valueWidth() else g.attnWidth(),
                .out_dim = g.hidden,
            };
        }
        return specs;
    }
};

/// Extract top-K token ids and FP32 logits from one row of BF16 vocabulary logits.
pub fn extractTopKBf16(row_bf16: []const u16, k: usize, out_ids: []u32, out_logits: []f32) !void {
    if (k == 0 or k > row_bf16.len or out_ids.len < k or out_logits.len < k) return error.InvalidCandidates;
    for (0..k) |i| {
        out_ids[i] = 0;
        out_logits[i] = -std.math.inf(f32);
    }
    for (row_bf16, 0..) |bits, tok| {
        const val = bf16.value(bits);
        if (!std.math.isFinite(val)) return error.ProposalNonfinite;
        if (val <= out_logits[k - 1]) continue;
        var pos = k - 1;
        while (pos > 0 and val > out_logits[pos - 1]) : (pos -= 1) {
            out_logits[pos] = out_logits[pos - 1];
            out_ids[pos] = out_ids[pos - 1];
        }
        out_logits[pos] = val;
        out_ids[pos] = @intCast(tok);
    }
}

/// Extract top-K token ids and FP32 logits from one row of FP32 vocabulary logits.
pub fn extractTopKF32(row_f32: []const f32, k: usize, out_ids: []u32, out_logits: []f32) !void {
    if (k == 0 or k > row_f32.len or out_ids.len < k or out_logits.len < k) return error.InvalidCandidates;
    for (0..k) |i| {
        out_ids[i] = 0;
        out_logits[i] = -std.math.inf(f32);
    }
    for (row_f32, 0..) |val, tok| {
        if (!std.math.isFinite(val)) return error.ProposalNonfinite;
        if (val <= out_logits[k - 1]) continue;
        var pos = k - 1;
        while (pos > 0 and val > out_logits[pos - 1]) : (pos -= 1) {
            out_logits[pos] = out_logits[pos - 1];
            out_ids[pos] = out_ids[pos - 1];
        }
        out_logits[pos] = val;
        out_ids[pos] = @intCast(tok);
    }
}
