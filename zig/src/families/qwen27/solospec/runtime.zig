//! Apple Silicon Metal SoloSpec runtime for Qwen3.8-27B over quantized base weights (TFQ/EXL3/MLX/GGUF).
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const Target = @import("../model.zig").Model;
const TargetConfig = @import("../config.zig").Config;
const Runner = @import("../decode_round.zig").Runner;
const Round = @import("../round_plan.zig").Round;
const Tree = @import("dflash").selector.Tree;
const Options = @import("dflash").selector.Options;
const Context = @import("../dflash/runtime_model.zig").Context;
const Ring = @import("../tap_ring.zig").Ring;
const Ask = @import("../dspine/runtime.zig").Ask;
const source = @import("kernel_sources").solospec;
const propose_mod = @import("propose.zig");
pub const onepass = @import("onepass.zig");
pub const Ref = core.draft_ops.Ref;
pub const ProjRef = @import("../projection.zig").Ref;
const ss = core.solospec;
const buf_opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;

pub const LoraParams = extern struct {
    row0: u32,
    draft_rows: u32,
    in_dim: u32,
    out_dim: u32,
    rank: u32,
};

pub const HybridAttnParams = extern struct {
    prefix_len: u32,
    total_rows: u32,
    q_heads: u32,
    kv_heads: u32,
    head_dim: u32,
    key_stride: u32,
    value_stride: u32,
    has_gate: u32,
    scale: f32,
    first_row: u32 = 0,
};

pub const LayerBuffers = struct {
    slot: ss.config.TargetSlot,
    in_dim: usize,
    out_dim: usize,
    a_off: usize,
    b_off: usize,
};

/// Pluggable execution seam defaulting to the real Metal target Runner forward, readout, and rollback.
pub const RuntimeExecutor = struct {
    ptr: *anyopaque,
    forward_draft: *const fn (
        ptr: *anyopaque,
        ctx_key: usize,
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
        ctx_key: usize,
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
        ctx_key: usize,
        accepted_rows: []const u32,
    ) anyerror!void,
    embed_fn: *const fn (ctx: *const anyopaque, token_id: u32, out: []f32) bool,
    embed_ctx: *const anyopaque,
};

/// Per-stream SoloSpec state keyed by Context pointer (0 for primary slot 0); never shared across requests.
pub const StreamState = struct {
    slot: ?u32 = null,
    cached: ?ss.tree_head.Proposal = null,
    committed_end: u64 = 0,
    last_pending: u32 = 0,
    guard: ss.schedule.RecurrentGuard = .{},
    carry: ss.schedule.CarryState = .{},
    budget: ss.schedule.AdaptiveBudget,
};

/// Metal SoloSpec adapter and optional LiteTree head attached to a qwen27 target Model.
pub const Model = struct {
    allocator: std.mem.Allocator,
    target: *Target,
    runner: ?*Runner = null,
    embedding: ?@import("embedding.zig").Lookup = null,
    executor: ?RuntimeExecutor = null,
    fused: ?@import("onepass.zig").Pending = null,
    bundle: ss.weights.LoadedBundle,
    down_pipe: mtl.Pipeline,
    up_pipe: mtl.Pipeline,
    hybrid_attn_pipe: mtl.Pipeline,
    weights_buf: mtl.Buffer,
    latent_buf: mtl.Buffer,
    mask_buf: mtl.Buffer,
    ring_buf: mtl.Buffer,
    layers: []?LayerBuffers,
    streams: std.AutoHashMapUnmanaged(usize, StreamState) = .empty,
    rank: usize,
    max_block: u32,
    active_slot: u32 = 0,
    active_verify_rows: u32 = 0,
    active_draft_rows: u32 = 0,
    active_mask: ?ss.schedule.HybridMask = null,
    mode: ss.schedule.Mode = .two_pass,
    committed_end: u64 = 0,
    failed_flag: bool = false,
    host_only: bool = false,
    mask_token_id: u32 = 0,
    guard: ss.schedule.RecurrentGuard = .{},
    carry: ss.schedule.CarryState = .{},
    budget: ss.schedule.AdaptiveBudget,
    residency: ?mtl.ResidencySet.Follow = null,
    no_taps: [0]u32 = .{},

    pub const admit = propose_mod.admit;
    pub const buildLayerSpecs = propose_mod.buildLayerSpecs;

    pub fn load(a: std.mem.Allocator, io: std.Io, target: *Target, dir: []const u8) !*Model {
        const specs = try buildLayerSpecs(a, target.config);
        defer a.free(specs);
        var bundle = try ss.weights.LoadedBundle.load(a, io, dir, specs);
        errdefer bundle.deinit();
        if (bundle.tree_head) |th| {
            if (th.config.d_h != target.config.hidden or th.config.d_embed != target.config.hidden) {
                return error.DraftForAnotherTarget;
            }
        }
        const lib = try mtl.Library.fromSource(target.device, source, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const down_pipe = try mtl.Pipeline.init(target.device, lib, "tf_solospec_lora_down", false);
        errdefer down_pipe.deinit();
        const up_pipe = try mtl.Pipeline.init(target.device, lib, "tf_solospec_lora_up", false);
        errdefer up_pipe.deinit();
        const hybrid_attn_pipe = try mtl.Pipeline.init(target.device, lib, "tf_solospec_hybrid_attn", false);
        errdefer hybrid_attn_pipe.deinit();
        const rank = bundle.adapter.config.rank;
        const scale = bundle.adapter.config.scale;
        var total_bytes: usize = 0;
        for (bundle.adapter.layers) |opt| {
            const lw = opt orelse continue;
            total_bytes = try std.math.add(usize, total_bytes, align256(try std.math.mul(usize, try std.math.mul(usize, lw.in_dim, lw.rank), 2)));
            total_bytes = try std.math.add(usize, total_bytes, align256(try std.math.mul(usize, try std.math.mul(usize, lw.rank, lw.out_dim), 2)));
        }
        if (total_bytes == 0) return error.EmptyAdapter;
        const weights_buf = try target.device.buffer(total_bytes, buf_opts);
        errdefer weights_buf.deinit();
        const latent_bytes = align256(try std.math.mul(usize, try std.math.mul(usize, ss.schedule.max_window, rank), 2));
        const latent_buf = try target.device.buffer(latent_bytes, buf_opts);
        errdefer latent_buf.deinit();
        const mask_buf = try target.device.buffer(align256(ss.schedule.max_window * @sizeOf(u64)), buf_opts);
        errdefer mask_buf.deinit();
        const ring_buf = try target.device.buffer(256, buf_opts);
        errdefer ring_buf.deinit();
        const layer_bufs = try a.alloc(?LayerBuffers, bundle.adapter.layers.len);
        errdefer a.free(layer_bufs);
        @memset(layer_bufs, null);
        const dst_bytes = weights_buf.contents();
        var off: usize = 0;
        for (bundle.adapter.layers, 0..) |opt, li| {
            const lw = opt orelse continue;
            const a_elems = lw.in_dim * lw.rank;
            const a_slice: []u16 = @alignCast(std.mem.bytesAsSlice(u16, dst_bytes[off .. off + a_elems * 2]));
            try ss.weights.LoadedAdapter.packTransposedABf16(lw, a_slice);
            const a_off = off;
            off += align256(a_elems * 2);
            const b_elems = lw.rank * lw.out_dim;
            const b_slice: []u16 = @alignCast(std.mem.bytesAsSlice(u16, dst_bytes[off .. off + b_elems * 2]));
            try ss.weights.LoadedAdapter.packScaledTransposedBBf16(lw, scale, b_slice);
            const b_off = off;
            off += align256(b_elems * 2);
            layer_bufs[li] = .{ .slot = lw.slot, .in_dim = lw.in_dim, .out_dim = lw.out_dim, .a_off = a_off, .b_off = b_off };
        }
        const max_block: u32 = if (bundle.tree_head) |th| @min(th.config.depth, 16) else 8;
        const budget = try ss.schedule.AdaptiveBudget.init(2, max_block, @min(max_block, 8), 0.7);
        const embedding: ?@import("embedding.zig").Lookup = if (bundle.tree_head != null)
            try @import("embedding.zig").Lookup.init(target)
        else
            null;
        errdefer if (embedding) |lookup| lookup.deinit();
        const m = try a.create(Model);
        m.* = .{
            .allocator = a,
            .target = target,
            .bundle = bundle,
            .embedding = embedding,
            .down_pipe = down_pipe,
            .up_pipe = up_pipe,
            .hybrid_attn_pipe = hybrid_attn_pipe,
            .weights_buf = weights_buf,
            .latent_buf = latent_buf,
            .mask_buf = mask_buf,
            .ring_buf = ring_buf,
            .layers = layer_bufs,
            .rank = rank,
            .max_block = max_block,
            .budget = budget,
        };
        target.solospec = m;
        return m;
    }

    /// Load adapter and LiteTree weights for host-executed tests without allocating Metal device objects.
    pub fn loadWithExecutor(a: std.mem.Allocator, io: std.Io, target: *Target, dir: []const u8, exec: RuntimeExecutor) !*Model {
        const specs = try buildLayerSpecs(a, target.config);
        defer a.free(specs);
        var bundle = try ss.weights.LoadedBundle.load(a, io, dir, specs);
        errdefer bundle.deinit();
        if (bundle.tree_head) |th| {
            if (th.config.d_h != target.config.hidden or th.config.d_embed != target.config.hidden) {
                return error.DraftForAnotherTarget;
            }
        }
        const layer_bufs = try a.alloc(?LayerBuffers, bundle.adapter.layers.len);
        errdefer a.free(layer_bufs);
        @memset(layer_bufs, null);
        const max_block: u32 = if (bundle.tree_head) |th| @min(th.config.depth, 16) else 8;
        const budget = try ss.schedule.AdaptiveBudget.init(2, max_block, @min(max_block, 8), 0.7);
        const m = try a.create(Model);
        m.* = .{
            .allocator = a,
            .target = target,
            .executor = exec,
            .bundle = bundle,
            .down_pipe = undefined,
            .up_pipe = undefined,
            .hybrid_attn_pipe = undefined,
            .weights_buf = undefined,
            .latent_buf = undefined,
            .mask_buf = undefined,
            .ring_buf = undefined,
            .layers = layer_bufs,
            .rank = bundle.adapter.config.rank,
            .max_block = max_block,
            .host_only = true,
            .budget = budget,
        };
        target.solospec = m;
        return m;
    }

    pub fn deinit(m: *Model) void {
        if (m.target.solospec == m) m.target.solospec = null;
        m.streams.deinit(m.allocator);
        m.allocator.free(m.layers);
        if (!m.host_only) {
            m.ring_buf.deinit();
            m.mask_buf.deinit();
            m.latent_buf.deinit();
            m.weights_buf.deinit();
            m.hybrid_attn_pipe.deinit();
            m.up_pipe.deinit();
            m.down_pipe.deinit();
        }
        if (m.embedding) |lookup| lookup.deinit();
        if (m.fused) |p| p.deinit(m.allocator);
        m.bundle.deinit();
        m.allocator.destroy(m);
    }

    pub fn bindRunner(m: *Model, runner: *Runner) void {
        m.runner = runner;
    }

    pub fn setExecutor(m: *Model, exec: ?RuntimeExecutor) void {
        m.executor = exec;
    }

    pub fn clearActive(m: *Model) void {
        m.active_verify_rows = 0;
        m.active_draft_rows = 0;
        m.active_mask = null;
    }

    pub fn streamState(m: *Model, ctx_key: usize) !*StreamState {
        const gop = try m.streams.getOrPut(m.allocator, ctx_key);
        if (!gop.found_existing) {
            gop.value_ptr.* = .{
                .budget = try ss.schedule.AdaptiveBudget.init(2, m.max_block, @min(m.max_block, 8), 0.7),
            };
        }
        return gop.value_ptr;
    }

    pub fn bindContext(m: *Model, context: ?*Context, slot: u32) !void {
        const st = try m.streamState(if (context) |c| @intFromPtr(c) else 0);
        if (st.guard.active) return error.RecurrentRoundAlreadyActive;
        const committed = if (context) |c| c.committed_end else m.committed_end;
        if (committed < st.committed_end or committed == 0) {
            st.carry.clear();
            st.cached = null;
        }
        st.committed_end = committed;
        st.slot = slot;
    }

    /// Stage One-Pass [verify | draft] mask into mask_buf and arm the per-stream GDN RecurrentGuard.
    pub fn stageOnePass(
        m: *Model,
        ctx_key: usize,
        slot: u32,
        committed_len: u64,
        verify_parents: []const i32,
        anchor_row: usize,
        draft_rows: usize,
    ) !ss.schedule.HybridMask {
        const mask = try ss.schedule.HybridMask.buildOnePass(verify_parents, draft_rows, anchor_row);
        if (!mask.verifyIsolated()) return error.MaskIsolationBroken;
        const st = try m.streamState(ctx_key);
        try st.guard.beginRound(committed_len, verify_parents.len, draft_rows);
        errdefer _ = st.guard.rollbackDraft();
        try m.guard.beginRound(committed_len, verify_parents.len, draft_rows);
        if (!m.host_only) {
            const mask_words = m.mask_buf.slice(u64, ss.schedule.max_window);
            @memset(mask_words, 0);
            for (0..mask.total()) |r| mask_words[r] = mask.rows[r].bits;
        }
        m.active_slot = slot;
        m.active_verify_rows = @intCast(mask.verify_rows);
        m.active_draft_rows = @intCast(mask.draft_rows);
        m.active_mask = mask;
        m.mode = .one_pass;
        return mask;
    }

    /// Stage Two-Pass bidirectional draft block mask into mask_buf and arm rollback-only GDN guard.
    pub fn stageTwoPassDraft(m: *Model, ctx_key: usize, slot: u32, committed_len: u64, draft_rows: usize) !ss.schedule.HybridMask {
        const mask = try ss.schedule.HybridMask.buildTwoPassDraft(draft_rows);
        if (!mask.verifyIsolated()) return error.MaskIsolationBroken;
        const st = try m.streamState(ctx_key);
        try st.guard.beginRound(committed_len, 0, draft_rows);
        errdefer _ = st.guard.rollbackDraft();
        try m.guard.beginRound(committed_len, 0, draft_rows);
        if (!m.host_only) {
            const mask_words = m.mask_buf.slice(u64, ss.schedule.max_window);
            @memset(mask_words, 0);
            for (0..mask.total()) |r| mask_words[r] = mask.rows[r].bits;
        }
        m.active_slot = slot;
        m.active_verify_rows = 0;
        m.active_draft_rows = @intCast(draft_rows);
        m.active_mask = mask;
        m.mode = .two_pass;
        return mask;
    }

    /// Authorize and commit only accepted verify rows into Runner GDN/KV state; rejects draft rows before keep.
    pub fn commitAccepted(m: *Model, ctx_key: usize, round: ?*const Round, accepted_rows: []const u32, proposed_drafts: u32) !u64 {
        const st = try m.streamState(ctx_key);
        const next_len = try st.guard.commitAccepted(accepted_rows);
        _ = m.guard.commitAccepted(accepted_rows) catch {};
        m.clearActive();
        if (m.executor) |exec| {
            try exec.commit_or_rollback(exec.ptr, ctx_key, accepted_rows);
        } else if (comptime !@hasDecl(mtl, "Record")) {
            if (m.runner) |r| if (round) |rd| try r.keep(rd, &.{accepted_rows});
        }
        st.committed_end = next_len;
        if (ctx_key == 0) m.committed_end = next_len;
        const accepted_drafts: u32 = if (accepted_rows.len > 1) @intCast(accepted_rows.len - 1) else 0;
        _ = st.budget.observe(accepted_drafts, proposed_drafts, 0);
        return next_len;
    }

    /// Roll back speculative draft state on `ctx_key` without mutating committed GDN or KV buffers.
    pub fn rollbackDraft(m: *Model, ctx_key: usize, round: ?*const Round) !u64 {
        const st = try m.streamState(ctx_key);
        const kept = st.guard.rollbackDraft();
        _ = m.guard.rollbackDraft();
        m.clearActive();
        if (m.executor) |exec| {
            try exec.commit_or_rollback(exec.ptr, ctx_key, &.{});
        } else if (comptime !@hasDecl(mtl, "Record")) {
            if (m.runner) |r| if (round) |rd| try r.keep(rd, &.{&.{}});
        }
        return kept;
    }

    /// Encode row-partitioned BF16 LoRA strictly on rows [verify_rows..verify_rows+draft_rows).
    pub fn encodeLayer(
        m: *const Model,
        enc: mtl.ComputeEncoder,
        layer_idx: usize,
        x: ProjRef,
        out: ProjRef,
        total_rows: u32,
    ) void {
        if (m.active_draft_rows == 0) return;
        if (layer_idx >= m.layers.len) return;
        const lb = m.layers[layer_idx] orelse return;
        if (@as(usize, m.active_verify_rows) + @as(usize, m.active_draft_rows) > total_rows) return;
        const params: LoraParams = .{
            .row0 = m.active_verify_rows,
            .draft_rows = m.active_draft_rows,
            .in_dim = @intCast(lb.in_dim),
            .out_dim = @intCast(lb.out_dim),
            .rank = @intCast(m.rank),
        };
        enc.setPipeline(m.down_pipe);
        enc.setBuffer(x.buffer, x.offset, 0);
        enc.setBuffer(m.weights_buf, lb.a_off, 1);
        enc.setBuffer(m.latent_buf, 0, 2);
        enc.setValue(params, 3);
        enc.dispatchGroups(mtl.Size.of(params.draft_rows, params.rank, 1), mtl.Size.of(256, 1, 1));
        enc.barrier();
        enc.setPipeline(m.up_pipe);
        enc.setBuffer(out.buffer, out.offset, 0);
        enc.setBuffer(m.latent_buf, 0, 1);
        enc.setBuffer(m.weights_buf, lb.b_off, 2);
        enc.setValue(params, 3);
        enc.dispatchThreads(mtl.Size.of(params.out_dim, params.draft_rows, 1), mtl.Size.of(256, 1, 1));
        enc.barrier();
    }

    /// Encode FP32-accumulated hybrid masked GQA attention reading per-row 64-bit masks from mask_buf.
    pub fn encodeHybridAttention(
        m: *const Model,
        enc: mtl.ComputeEncoder,
        q: ProjRef,
        k_cache: ProjRef,
        v_cache: ProjRef,
        out: ProjRef,
        q_gate: ?ProjRef,
        params: HybridAttnParams,
    ) void {
        if (m.active_draft_rows == 0 or params.total_rows == 0) return;
        enc.setPipeline(m.hybrid_attn_pipe);
        enc.setBuffer(q.buffer, q.offset, 0);
        enc.setBuffer(k_cache.buffer, k_cache.offset, 1);
        enc.setBuffer(v_cache.buffer, v_cache.offset, 2);
        enc.setBuffer(m.mask_buf, 0, 3);
        enc.setBuffer(out.buffer, out.offset, 4);
        const gate_ref = q_gate orelse out;
        enc.setBuffer(gate_ref.buffer, gate_ref.offset, 5);
        enc.setValue(params, 6);
        enc.dispatchGroups(mtl.Size.of(params.q_heads, params.total_rows, 1), mtl.Size.of(256, 1, 1));
        enc.barrier();
    }

    pub fn binds(m: *const Model, target: *const Target) bool {
        return m.target == target;
    }

    pub fn tapIds(m: *const Model) []const u32 {
        return &m.no_taps;
    }

    pub fn tapWidth(_: *const Model) usize {
        return 0;
    }

    pub fn failed(m: *const Model) bool {
        return m.failed_flag;
    }

    pub fn idle(m: *const Model) bool {
        return m.active_draft_rows == 0 and !m.guard.active;
    }

    pub fn committedEnd(m: *const Model) u64 {
        return m.committed_end;
    }

    pub fn absorb(m: *Model, _: Ref, rows: u32) !void {
        m.committed_end += rows;
        const st = try m.streamState(0);
        st.committed_end = m.committed_end;
    }

    pub fn proposeAsk(m: *Model, ask: Ask) !Tree {
        return propose_mod.proposeAsk(m, ask);
    }

    pub fn propose(m: *Model, pending: u32, nodes: u32) !Tree {
        return propose_mod.proposeAsk(m, .{ .context = null, .pending = pending, .nodes = nodes, .sampling = null, .position = m.committed_end + 1 });
    }

    pub fn proposeOptions(m: *Model, pending: u32, options: Options) !Tree {
        return m.propose(pending, options.nodes);
    }

    pub fn proposeMany(m: *Model, asks: []const Ask, out: []Tree) !void {
        if (asks.len != out.len) return error.InvalidProposalBatch;
        var built: usize = 0;
        errdefer for (out[0..built]) |*t| t.deinit();
        for (asks, out) |ask, *dst| {
            dst.* = try propose_mod.proposeAsk(m, ask);
            built += 1;
        }
    }

    pub fn newContext(m: *Model, a: std.mem.Allocator, _: bool) !*Context {
        const g = m.ring();
        const x = try Context.taps(a, m.target.device, g.window, g.stride, null);
        x.stride = 0;
        x.setResident(m.residency);
        return x;
    }

    pub fn contextBytes(_: *const Model, _: bool) usize {
        return 0;
    }

    pub fn buffers(m: *const Model, list: *std.ArrayList(mtl.Buffer), a: std.mem.Allocator) !void {
        try list.append(a, m.weights_buf);
        try list.append(a, m.latent_buf);
        try list.append(a, m.mask_buf);
        try list.append(a, m.ring_buf);
        if (m.embedding) |lookup| {
            try list.append(a, lookup.ids);
            try list.append(a, lookup.row);
        }
    }

    pub fn setResident(m: *Model, hook: ?mtl.ResidencySet.Follow) void {
        m.residency = hook;
    }

    pub fn ring(m: *Model) Ring {
        return .{ .buf = m.ring_buf, .end = &m.committed_end, .window = 1, .stride = 0 };
    }

    pub fn reset(m: *Model) void {
        if (m.fused) |p| p.deinit(m.allocator);
        m.fused = null;
        m.committed_end = 0;
        m.failed_flag = false;
        m.carry.clear();
        _ = m.guard.rollbackDraft();
        var it = m.streams.valueIterator();
        while (it.next()) |st| {
            st.committed_end = 0;
            st.carry.clear();
            st.cached = null;
            _ = st.guard.rollbackDraft();
        }
        m.clearActive();
    }

    pub fn fit(_: *Model, _: u64) !void {}
};

fn align256(bytes: usize) usize {
    return (bytes + 255) & ~@as(usize, 255);
}

pub const TestSupport = if (@import("builtin").is_test) @import("runtime_test.zig") else struct {};

test {
    _ = TestSupport;
}
