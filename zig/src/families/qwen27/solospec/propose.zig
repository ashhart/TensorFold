//! Metal SoloSpec target admission, top-K extraction, and draft proposal execution over Runner or host Executor.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const bf16 = @import("bf16_round");
const Target = @import("../model.zig").Model;
const TargetConfig = @import("../config.zig").Config;
const Round = @import("../round_plan.zig").Round;
const Tree = @import("dflash").selector.Tree;
const Ask = @import("../dspine/runtime.zig").Ask;
const Runtime = @import("runtime.zig");
const ss = core.solospec;

/// Validate a SoloSpec checkpoint directory against a qwen27 target config before loading weights.
pub fn admit(a: std.mem.Allocator, io: std.Io, target_dir: []const u8, draft_dir: []const u8) !void {
    const t_path = try std.fs.path.join(a, &.{ target_dir, "config.json" });
    defer a.free(t_path);
    const t_text = try std.Io.Dir.cwd().readFileAlloc(io, t_path, a, .limited(16 << 20));
    defer a.free(t_text);
    const tc = try @import("../config.zig").parse(a, t_text, null);
    const specs = try buildLayerSpecs(a, tc);
    defer a.free(specs);
    const cfg_path = try std.fs.path.join(a, &.{ draft_dir, ss.config.adapter_config_file });
    defer a.free(cfg_path);
    const cfg_text = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .limited(ss.config.max_config_bytes));
    defer a.free(cfg_text);
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const acfg = try ss.config.parseAdapterConfig(arena.allocator(), cfg_text);
    const w_path = try std.fs.path.join(a, &.{ draft_dir, ss.config.adapter_weights_file });
    defer a.free(w_path);
    var meta = try core.safetensors.Metadata.read(a, io, w_path);
    defer meta.deinit();
    _ = try ss.weights.validateAdapterHeader(a, acfg, meta.names, specs);
    if (try ss.config.hasTreeHeadFiles(a, io, draft_dir)) {
        const th_cfg_path = try std.fs.path.join(a, &.{ draft_dir, ss.config.tree_head_dir, ss.config.tree_head_config_file });
        defer a.free(th_cfg_path);
        const th_text = try std.Io.Dir.cwd().readFileAlloc(io, th_cfg_path, a, .limited(ss.config.max_config_bytes));
        defer a.free(th_text);
        const th_cfg = try ss.config.parseTreeHeadConfig(a, th_text);
        if (th_cfg.d_h != tc.hidden or th_cfg.d_embed != tc.hidden) return error.DraftForAnotherTarget;
        const th_w_path = try std.fs.path.join(a, &.{ draft_dir, ss.config.tree_head_dir, ss.config.tree_head_weights_file });
        defer a.free(th_w_path);
        var th_meta = try core.safetensors.Metadata.read(a, io, th_w_path);
        defer th_meta.deinit();
        _ = try ss.weights.validateTreeHeadHeader(th_cfg, th_meta.names);
    }
}

pub fn buildLayerSpecs(a: std.mem.Allocator, tc: TargetConfig) ![]ss.weights.LayerSpec {
    const specs = try a.alloc(ss.weights.LayerSpec, tc.layers);
    const lin_in = tc.v_heads * tc.dv;
    const attn_in = tc.heads * tc.head_dim;
    for (specs, 0..) |*sp, i| {
        const is_lin = tc.kinds[i] == .linear;
        sp.* = .{ .is_linear = is_lin, .in_dim = if (is_lin) lin_in else attn_in, .out_dim = tc.hidden };
    }
    return specs;
}

/// Propose a verified speculative tree for `ask` using real forward inference, LoRA, and loaded LiteTree head.
pub fn proposeAsk(m: *Runtime.Model, ask: Ask) !Tree {
    const ctx_key: usize = if (ask.context) |c| @intFromPtr(c) else 0;
    const st = try m.streamState(ctx_key);
    const slot = st.slot orelse if (ctx_key == 0) @as(u32, 0) else return error.SoloSpecContextUnbound;
    if (m.runner) |runner| {
        if (slot >= runner.slots) return error.SoloSpecContextUnbound;
        if (runner.active != null) return error.RoundNotReady;
        if (runner.kv != null) return error.SoloSpecPagedAttentionUnsupported;
    } else if (m.executor == null) return error.SoloSpecRunnerUnbound;
    if (st.cached) |prop| {
        st.cached = null;
        if (st.last_pending == ask.pending) return ownedTree(m, prop, ask.nodes);
    }
    const cap_u32 = @min(@max(ask.nodes, 1), @min(m.max_block, st.budget.current));
    const cap: usize = @intCast(cap_u32);
    const head_ptr: ?*const ss.weights.LoadedTreeHead = if (m.bundle.tree_head) |*h| h else null;
    const k: usize = if (head_ptr) |h| @intCast(h.config.k) else @min(m.target.config.vocab, 8);
    var draft_ids: [ss.schedule.max_window]u32 = undefined;
    draft_ids[0] = ask.pending;
    for (1..cap) |i| {
        draft_ids[i] = if (st.carry.len > 0 and i - 1 < st.carry.len) st.carry.token_ids[i - 1] else m.mask_token_id;
    }
    const total_cands = try std.math.mul(usize, cap, k);
    const cand_ids = try m.allocator.alloc(u32, total_cands);
    defer m.allocator.free(cand_ids);
    const cand_logits = try m.allocator.alloc(f32, total_cands);
    defer m.allocator.free(cand_logits);
    const hidden_buf: ?[]f32 = if (head_ptr) |h| try m.allocator.alloc(f32, try std.math.mul(usize, cap, h.config.d_h)) else null;
    defer if (hidden_buf) |hb| m.allocator.free(hb);
    const committed = if (ask.context) |c| c.committed_end else m.committed_end;
    if (m.runner) |runner| if (runner.offsets[slot] != committed) return error.BadDraftPosition;
    const mask = try m.stageTwoPassDraft(ctx_key, slot, committed, cap);
    errdefer _ = m.rollbackDraft(ctx_key, null) catch {};
    if (m.executor) |exec| {
        try exec.forward_draft(exec.ptr, ctx_key, draft_ids[0..cap], mask, k, hidden_buf != null, cand_ids, cand_logits, hidden_buf);
        _ = try m.rollbackDraft(ctx_key, null);
    } else {
        const runner = m.runner orelse return error.SoloSpecRunnerUnbound;
        var parents: [ss.schedule.max_window]i32 = undefined;
        for (0..cap) |i| parents[i] = if (i == 0) -1 else @intCast(i - 1);
        var round = try Round.init(
            m.allocator,
            &.{.{
                .slot = slot,
                .ids = draft_ids[0..cap],
                .parents = parents[0..cap],
                .start = runner.offsets[slot],
                .capacity = runner.capacity,
            }},
            @intCast(m.target.config.conv_kernel),
            runner.slots,
            @intCast(m.target.config.vocab),
        );
        defer round.deinit();
        errdefer _ = m.rollbackDraft(ctx_key, &round) catch {};
        if (comptime !@hasDecl(mtl, "Record")) try runner.verifyHead(&round, .all);
        const vocab = m.target.config.vocab;
        const logits_all = m.target.frame.get(.logits).buffer.slice(u16, cap * vocab);
        for (0..cap) |r| {
            try extractTopKBf16(logits_all[r * vocab ..][0..vocab], k, cand_ids[r * k ..][0..k], cand_logits[r * k ..][0..k]);
        }
        if (hidden_buf) |hb| {
            const h_dim = m.target.config.hidden;
            const h_raw = m.target.frame.get(.hidden).buffer.slice(u16, cap * h_dim);
            for (h_raw, hb) |bits, *dst| dst.* = bf16.value(bits);
        }
        _ = try m.rollbackDraft(ctx_key, &round);
    }
    const prop = try score(m, st, cap, k, cand_ids, cand_logits, hidden_buf, ask.pending);
    st.last_pending = ask.pending;
    return ownedTree(m, prop, cap);
}

pub fn score(m: *Runtime.Model, st: *Runtime.StreamState, cap: usize, k: usize, cand_ids: []const u32, cand_logits: []const f32, hidden_buf: ?[]const f32, pending: u32) !ss.tree_head.Proposal {
    const head_ptr: ?*const ss.weights.LoadedTreeHead = if (m.bundle.tree_head) |*h| h else null;
    const MetalEmbed = struct {
        fn call(raw: *const anyopaque, tok: u32, out: []f32) bool {
            const model: *Runtime.Model = @ptrCast(@alignCast(@constCast(raw)));
            const lookup = model.embedding orelse return false;
            lookup.read(model.target, tok, out) catch return false;
            return true;
        }
    };
    const cands: ss.tree_head.Candidates = .{
        .rows = cap,
        .topk = k,
        .ids = cand_ids,
        .logits = cand_logits,
        .hidden = hidden_buf,
        .d_h = if (head_ptr) |h| h.config.d_h else 0,
        .embed_ctx = if (m.executor) |ex| ex.embed_ctx else m,
        .embed_fn = if (m.executor) |ex| ex.embed_fn else MetalEmbed.call,
    };
    return ss.tree_head.selectTree(
        m.allocator,
        head_ptr,
        cands,
        &st.carry,
        pending,
        cap,
        @min(k, ss.tree_head.default_branch),
    );
}

pub fn ownedTree(m: *Runtime.Model, prop: ss.tree_head.Proposal, max_nodes: usize) !Tree {
    const n = @min(prop.len, max_nodes);
    const tokens = try m.allocator.dupe(u32, prop.tokens[0..n]);
    errdefer m.allocator.free(tokens);
    const parents_out = try m.allocator.dupe(i32, prop.parents[0..n]);
    errdefer m.allocator.free(parents_out);
    const scores = try m.allocator.alloc(f64, n);
    for (scores, 0..) |*s, i| s.* = @exp(prop.path_logp[i]);
    return .{ .gpa = m.allocator, .tokens = tokens, .parents = parents_out, .scores = scores };
}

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
