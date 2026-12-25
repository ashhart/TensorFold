//! Tree-DFlash2 verify, deferred O(0) KV compaction, and host tree/probability vtable hooks for Muse Glimmer 1.5.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
pub const lanes_mod = lanes;
const be = lanes.backend;
const dflash2 = @import("dflash2.zig");
const tree = @import("dflash2_tree.zig");
const forward = @import("forward.zig");
const kernels = @import("kernels.zig");
const tree_k = @import("tree_kernels.zig");
const round = @import("round.zig");
const Metal = @import("backend.zig").Metal;
const window = @import("backend.zig").window;

pub const PendingCommit = struct {
    slot: u32,
    base_pos: u32,
    path_len: u32,
    path: [window]u32 = @splat(0),
};

inline fn sync(e: mtl.ComputeEncoder) void {
    if (e.dispatchType() == .concurrent) e.barrier();
}

/// Encodes any deferred winning-path KV compaction across full, sliding, and drafter caches inside `e`.
pub fn encodePendingCommit(m: *Metal, e: mtl.ComputeEncoder) void {
    const pc = m.pending_commit orelse return;
    m.pending_commit = null;
    const c = m.model.c;
    const st = &m.state;
    const full_args = kernels.TreeCompactArgs{
        .slot = pc.slot,
        .kv_stride_slot = st.limits.max_ctx,
        .ring_mask = 0,
        .n_kv = c.n_kv,
        .head_dim = c.head_dim,
        .base_pos = pc.base_pos,
        .path_len = pc.path_len,
        .path = pc.path,
    };
    for (0..c.full_count) |fi| {
        m.k.treeCompactKv(e, .{ .buf = st.full_k[fi] }, .{ .buf = st.full_v[fi] }, full_args);
    }
    const slide_args = kernels.TreeCompactArgs{
        .slot = pc.slot,
        .kv_stride_slot = st.limits.ring_size,
        .ring_mask = st.limits.ring_size - 1,
        .n_kv = c.n_kv,
        .head_dim = c.head_dim,
        .base_pos = pc.base_pos,
        .path_len = pc.path_len,
        .path = pc.path,
    };
    for (0..c.sliding_count) |si| {
        m.k.treeCompactKv(e, .{ .buf = st.slide_k[si] }, .{ .buf = st.slide_v[si] }, slide_args);
    }
    if (m.drafter) |dr| {
        const df_args = kernels.TreeCompactArgs{
            .slot = pc.slot,
            .kv_stride_slot = dr.ring_size,
            .ring_mask = dr.ring_size - 1,
            .n_kv = dr.c.n_kv,
            .head_dim = dr.c.head_dim,
            .base_pos = pc.base_pos,
            .path_len = pc.path_len,
            .path = pc.path,
        };
        for (0..dr.c.layers) |li| {
            m.k.treeCompactKv(e, .{ .buf = dr.kc[li] }, .{ .buf = dr.vc[li] }, df_args);
        }
    }
    sync(e);
}

/// Flushes a deferred KV compaction synchronously before snapshot save or slot buffer reallocation.
pub fn flushPendingCommit(m: *Metal) !void {
    if (m.pending_commit == null) return;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = m.queue.commandBufferUnretained();
    const enc = cb.compute(.concurrent);
    encodePendingCommit(m, enc);
    enc.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) {
        m.healthy.store(false, .release);
        return error.MuseGlimmerGpuFailed;
    }
}

/// Builds a calibrated greedy or keyed Gumbel-coupled draft tree from GPU `out_drafts`/`ui`/`edge_probs`.
pub fn buildDraftTree(m: *Metal, slot: u32, req: be.DraftRequest, want_drafts: u32, allow_branch: bool) void {
    const dr = m.drafter orelse return;
    const rec = &m.slots[slot];
    const b1: usize = dr.c.block_size - 1;
    const top: usize = dflash2.topk_k;
    const vocab = m.model.c.vocab;
    const chain = dr.sc.out_drafts.slice(u32, b1);

    if (!allow_branch or want_drafts <= 1) {
        const n: usize = @min(@as(usize, want_drafts), b1);
        @memcpy(rec.held[0..n], chain[0..n]);
        for (0..n) |i| {
            rec.held_parents[i] = @as(i32, @intCast(i)) - 1;
            rec.held_depths[i] = @intCast(i);
            rec.held_q[i] = 0.5;
            rec.held_probs[i] = 0.0;
        }
        rec.held_count = @intCast(n);
        rec.has_tree_probs = false;
        return;
    }

    const cands = dr.sc.ui.slice(u32, b1 * top);
    const probs = dr.sc.edge_probs.slice(f32, b1 * top * top);
    var built: tree.BuiltTree = .{};
    if (req.stream.sampling) |sp| {
        if (sp.temperature > 0.0) {
            const gctx = tree.GumbelCtx{
                .seed = sp.seed,
                .pos0 = @intCast(req.position),
                .inv_t = 1.0 / @max(@as(f64, sp.temperature), 1e-6),
                .top_p = @as(f64, sp.top_p),
                .min_log = if (sp.min_p > 0.0) @log(@as(f64, sp.min_p)) else -std.math.inf(f64),
                .top_k = sp.top_k,
            };
            built = tree.buildCoupledTree(gctx, cands, probs, &rec.calib, b1, top, want_drafts, vocab);
        } else {
            built = tree.buildAnchoredTree(chain, cands, probs, &rec.calib, b1, top, want_drafts, vocab);
        }
    } else {
        built = tree.buildAnchoredTree(chain, cands, probs, &rec.calib, b1, top, want_drafts, vocab);
    }

    if (built.len == 0) {
        const n: usize = @min(@as(usize, want_drafts), b1);
        @memcpy(rec.held[0..n], chain[0..n]);
        for (0..n) |i| {
            rec.held_parents[i] = @as(i32, @intCast(i)) - 1;
            rec.held_depths[i] = @intCast(i);
            rec.held_q[i] = 0.5;
            rec.held_probs[i] = 0.0;
        }
        rec.held_count = @intCast(n);
        rec.has_tree_probs = false;
        return;
    }

    @memcpy(rec.held[0..built.len], built.tokens[0..built.len]);
    @memcpy(rec.held_parents[0..built.len], built.parents[0..built.len]);
    @memcpy(rec.held_depths[0..built.len], built.depths[0..built.len]);
    @memcpy(rec.held_q[0..built.len], built.node_q[0..built.len]);
    @memcpy(rec.held_probs[0..built.len], built.node_p[0..built.len]);
    rec.held_count = @intCast(built.len);
    rec.has_tree_probs = true;
}

pub fn treeFn(ptr: *anyopaque, s: *lanes.Stream, gpa: std.mem.Allocator) !?lanes.stream.Held {
    const m = Metal.fromPtr(ptr);
    const slot = try m.find(s);
    const rec = &m.slots[slot];
    if (rec.held_count == 0) return null;
    const n: usize = rec.held_count;
    const toks = try gpa.dupe(u32, rec.held[0..n]);
    errdefer gpa.free(toks);
    const pars = try gpa.dupe(i32, rec.held_parents[0..n]);
    return .{ .count = rec.held_count, .tokens = toks, .parents = pars };
}

pub fn probabilitiesFn(ptr: *anyopaque, s: *lanes.Stream, out: []f64) !bool {
    const m = Metal.fromPtr(ptr);
    const slot = try m.find(s);
    const rec = &m.slots[slot];
    if (!rec.has_tree_probs or rec.held_count == 0 or out.len == 0) return false;
    const n = @min(out.len, @as(usize, rec.held_count));
    @memcpy(out[0..n], rec.held_probs[0..n]);
    return true;
}

const draw_plan = @import("tree_draw_plan.zig");
pub const DrawMode = draw_plan.DrawMode;
pub const RowDrawSpec = draw_plan.RowDrawSpec;
pub const DrawPlan = draw_plan.DrawPlan;
pub const maskWords = draw_plan.maskWords;
pub const isGreedySampling = draw_plan.isGreedySampling;
pub const stageMaskRow = draw_plan.stageMaskRow;
pub const selectMode = draw_plan.selectMode;
pub const canSingleGpuDraw = draw_plan.canSingleGpuDraw;
pub const encodeGpuDrawBufs = draw_plan.encodeGpuDrawBufs;
pub const encodeRowDraw = draw_plan.encodeRowDraw;
pub const drawSingleGpu = draw_plan.drawSingleGpu;
pub const queueOneGpu = draw_plan.queueOneGpu;

fn needsGpuDraw(windows: []const be.Window) bool {
    for (windows) |w| {
        if (!isGreedySampling(w.stream.sampling) or w.masks.len > 0) return true;
    }
    return false;
}

fn canGpuDraw(vocab: u32, windows: []const be.Window, out: []const be.Verified) bool {
    if (vocab == 0 or vocab > tree_k.sample_topk_max_vocab) return false;
    if (windows.len != out.len or windows.len > 8) return false;
    var total: usize = 0;
    for (windows, out) |w, o| {
        if (o.rows.len > 0) return false;
        const n = w.rows();
        if (w.positions.len < n) return false;
        total += n;
        if (total > round.logits_rows_max) return false;
        if (!isGreedySampling(w.stream.sampling)) {
            for (w.positions[0..n]) |pos| if (pos > std.math.maxInt(u32)) return false;
        }
    }
    return total > 0;
}

/// Applies optional GPU grammar mask and dispatches GPU argmax / top-k / full sampling into `m.scratch.tokens`.
pub fn encodeGpuDraw(m: *const Metal, e: mtl.ComputeEncoder, plan: *const DrawPlan) void {
    draw_plan.encodeGpuDrawBufs(&m.k.tree, &m.scratch, e, m.model.c.vocab, plan);
}

/// 0-ULP bit-exact single-slot branching tree verify (rows <= 16, arbitrary topological parent[r] < r).
pub fn verifyTree(m: *Metal, w: be.Window, o: be.Verified) !void {
    const slot = try m.find(w.stream);
    const rec = &m.slots[slot];
    const rows = w.rows();
    const parents = w.parents orelse return error.MuseGlimmerWindow;
    if (rows == 0 or rows > tree.max_width or parents.len != rows) return error.MuseGlimmerWindow;
    if (o.sampled.len != rows or o.drafts.len != rows - 1 or w.positions.len != rows) return error.MuseGlimmerWindow;
    if (w.held > rec.held_count) return error.MuseGlimmerWindow;

    const base_pos = m.state.streams[slot].pos;
    const tm = try tree.buildMeta(parents, base_pos);
    for (w.positions, 0..) |p, r| {
        if (p != @as(u64, base_pos) + 1 + tm.depths[r]) return error.MuseGlimmerPosition;
    }

    var toks: [tree.max_width]u32 = undefined;
    toks[0] = w.pending;
    if (w.held > 0) @memcpy(toks[1..][0..w.held], rec.held[0..w.held]);
    if (w.tokens.len > 0) @memcpy(toks[1 + w.held ..][0..w.tokens.len], w.tokens);
    for (toks[0..rows]) |id| if (id >= m.model.c.vocab) return error.MuseGlimmerTokenOutOfRange;

    const vocab = m.model.c.vocab;
    const words = maskWords(vocab);
    const one_w = [_]be.Window{w};
    const one_o = [_]be.Verified{o};
    const gpu_draw = canGpuDraw(vocab, &one_w, &one_o);
    const plan = if (gpu_draw) DrawPlan.initWindows(&one_w, vocab, m.scratch.grammar_bits.slice(u32, rows * words)) else DrawPlan{};

    try m.scratch.loadTree(&m.state, slot, toks[0..rows], &tm);
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        m.queue.roundBegin("verify_tree");
        defer m.queue.roundEnd();
        const cb = m.queue.commandBufferUnretained();
        const enc = cb.compute(.concurrent);
        encodePendingCommit(m, enc);
        forward.encode(m.model, m.k, &m.state, &m.scratch, enc, .{
            .logits_rows = @intCast(rows),
            .drafter = m.drafter,
            .vis = null,
            .exl3_gpu = if (m.exl3_gpu) |*ex| ex else null,
        });
        if (gpu_draw and plan.any_work) {
            sync(enc);
            encodeGpuDraw(m, enc, &plan);
        }
        enc.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) {
            m.healthy.store(false, .release);
            return error.MuseGlimmerGpuFailed;
        }
    }

    const stride = m.scratch.logits_stride;
    const all_logits = m.scratch.logits.slice(f32, rows * stride);
    const all_toks = m.scratch.tokens.slice(u32, rows);

    if (w.held > 0) @memcpy(o.drafts[0..w.held], rec.held[0..w.held]);
    if (w.tokens.len > 0) @memcpy(o.drafts[w.held..][0..w.tokens.len], w.tokens);

    if (gpu_draw) {
        @memcpy(o.sampled[0..rows], all_toks[0..rows]);
    } else {
        // Fallback when GPU draw is ineligible (e.g., logprobs rows requested or position > u32).
        @memset(o.sampled, 0);
        var cur: usize = 0;
        while (true) {
            const mask = if (w.masks.len >= (cur + 1) * words) w.masks[cur * words ..][0..words] else &.{};
            const picked = try m.draw(w.stream, all_logits[cur * stride ..][0..vocab], all_toks[cur], w.positions[cur], mask);
            o.sampled[cur] = picked;
            var next_row: ?usize = null;
            for (cur + 1..rows) |r| {
                if (parents[r] == @as(i32, @intCast(cur)) and toks[r] == picked) {
                    next_row = r;
                    break;
                }
            }
            cur = next_row orelse break;
        }
    }

    @memcpy(rec.verified_parents[0..rows], parents);
    rec.start = base_pos;
    rec.first = 0;
    rec.verified = rows;
    rec.tree_verified = true;
    m.state.streams[slot].pos = base_pos + @as(u32, @intCast(rows));
}

/// Linear-chain single/multi-stream verify with fused in-CB GPU grammar mask & full/top-k sampling.
pub fn verifyLinearGpuSampled(m: *Metal, windows: []const be.Window, out: []be.Verified) !void {
    var segments: [8]round.Segment = undefined;
    var ids: [round.logits_rows_max]u32 = undefined;
    var total: usize = 0;

    for (windows, out, 0..) |w, o, i| {
        const n = w.rows();
        if (n > tree.max_width or total + n > round.logits_rows_max or o.sampled.len != n or o.drafts.len != n - 1 or w.positions.len != n)
            return error.MuseGlimmerWindow;
        const slot = try m.find(w.stream);
        if (w.held > m.slots[slot].held_count) return error.MuseGlimmerWindow;
        if (w.parents) |parents| {
            if (parents.len != n) return error.MuseGlimmerWindow;
            for (parents, 0..) |p, row_i| if (p != @as(i32, @intCast(row_i)) - 1) return error.MuseGlimmerWindow;
        }
        for (segments[0..i]) |s| if (s.slot == slot) return error.MuseGlimmerWindow;
        for (w.positions, 0..) |p, row| if (p != @as(u64, m.state.streams[slot].pos) + row + 1) return error.MuseGlimmerPosition;
        segments[i] = .{ .slot = slot, .rows = @intCast(n) };
        ids[total] = w.pending;
        if (w.held > 0) @memcpy(ids[total + 1 ..][0..w.held], m.slots[slot].held[0..w.held]);
        if (w.tokens.len > 0) @memcpy(ids[total + 1 + w.held ..][0..w.tokens.len], w.tokens);
        m.slots[slot].start = m.state.streams[slot].pos;
        m.slots[slot].first = total;
        m.slots[slot].verified = n;
        m.slots[slot].tree_verified = false;
        total += n;
    }

    const vocab = m.model.c.vocab;
    for (ids[0..total]) |id| if (id >= vocab) return error.MuseGlimmerTokenOutOfRange;
    const words = maskWords(vocab);
    const plan = DrawPlan.initWindows(windows, vocab, m.scratch.grammar_bits.slice(u32, total * words));

    try m.scratch.load(&m.state, segments[0..windows.len], ids[0..total]);
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const rname: []const u8 = if (m.scratch.rows == 1) "decode1" else if (m.scratch.rows <= 16) "verify16" else "prefill";
        m.queue.roundBegin(rname);
        defer m.queue.roundEnd();
        const cb = m.queue.commandBufferUnretained();
        const enc = cb.compute(.concurrent);
        encodePendingCommit(m, enc);
        forward.encode(m.model, m.k, &m.state, &m.scratch, enc, .{
            .logits_rows = @intCast(total),
            .drafter = m.drafter,
            .vis = null,
            .exl3_gpu = if (m.exl3_gpu) |*ex| ex else null,
        });
        if (plan.any_work) {
            sync(enc);
            encodeGpuDraw(m, enc, &plan);
        }
        enc.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) {
            m.healthy.store(false, .release);
            return error.MuseGlimmerGpuFailed;
        }
    }

    const all_toks = m.scratch.tokens.slice(u32, total);
    for (windows, out, segments[0..windows.len]) |w, o, segment| {
        const sl = segment.slot;
        const rec = &m.slots[sl];
        if (w.held > 0) @memcpy(o.drafts[0..w.held], rec.held[0..w.held]);
        if (w.tokens.len > 0) @memcpy(o.drafts[w.held..][0..w.tokens.len], w.tokens);
        @memcpy(o.sampled, all_toks[rec.first..][0..o.sampled.len]);
        m.state.streams[sl].pos = rec.start + @as(u32, @intCast(o.sampled.len));
    }
}

/// Deferred O(0) winning-path KV commit (skips compaction completely when path is a linear prefix).
pub fn keepTree(m: *Metal, slot: u32, path: []const u32) !void {
    const rec = &m.slots[slot];
    if (path.len == 0 or path.len > rec.verified or path.len > window) return error.MuseGlimmerWindow;
    try tree.validatePath(rec.verified_parents[0..rec.verified], path);
    if (rec.has_tree_probs and rec.verified > 1) {
        const offered = @min(@as(usize, rec.held_count), rec.verified - 1);
        rec.calib.observeRound(&rec.held_parents, &rec.held_depths, &rec.held_q, offered, path);
    }
    if (!tree.isLinearPrefix(path)) {
        try flushPendingCommit(m);
        var pbuf: [window]u32 = @splat(0);
        @memcpy(pbuf[0..path.len], path);
        m.pending_commit = .{
            .slot = slot,
            .base_pos = rec.start,
            .path_len = @intCast(path.len),
            .path = pbuf,
        };
    }
    m.state.streams[slot].pos = rec.start + @as(u32, @intCast(path.len));
    rec.verified = 0;
    rec.tree_verified = false;
}

fn activeSlotCount(m: *const Metal) usize {
    var n: usize = 0;
    for (m.slots) |sl| if (sl.stream != null) {
        n += 1;
    };
    return n;
}

/// Handles branching tree windows and any linear sampled/grammar-masked batch via in-CB GPU sampling.
pub fn tryVerifyBranching(m: *Metal, ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) !bool {
    var any_branch = false;
    for (windows) |w| if (w.parents) |p| if (!tree.isChainParents(p)) {
        any_branch = true;
        break;
    };
    if (!any_branch) {
        if (needsGpuDraw(windows) and canGpuDraw(m.model.c.vocab, windows, out)) {
            try verifyLinearGpuSampled(m, windows, out);
            return true;
        }
        return false;
    }
    for (windows, out, 0..) |w, o, i| {
        if (w.parents) |p| if (!tree.isChainParents(p)) {
            try verifyTree(m, w, o);
            continue;
        };
        if (needsGpuDraw(windows[i .. i + 1]) and canGpuDraw(m.model.c.vocab, windows[i .. i + 1], out[i .. i + 1])) {
            try verifyLinearGpuSampled(m, windows[i .. i + 1], out[i .. i + 1]);
            continue;
        }
        try Metal.verify(ptr, windows[i .. i + 1], out[i .. i + 1]);
    }
    return true;
}

pub fn draftFn(ptr: *anyopaque, requests: []const be.DraftRequest) !void {
    const m = Metal.fromPtr(ptr);
    const dr = m.drafter orelse {
        for (requests) |req| if (req.depth != 0) return error.NoDrafter;
        return;
    };
    const b1 = dr.c.block_size - 1;
    const allow_branch = (requests.len == 1 and activeSlotCount(m) == 1 and (m.model.has_exl3 or m.k.attn_decode_nax_split == null));
    for (requests) |req| {
        const slot = try m.find(req.stream);
        m.slots[slot].held_count = 0;
        m.slots[slot].has_tree_probs = false;
        if (req.depth == 0) continue;
        const d = @min(req.depth, b1);
        const anchor_tok: u32 = if (req.follow.len > 0) req.follow[req.follow.len - 1] else switch (req.first orelse return error.NoFirstToken) {
            .value => |id| id,
            .handle => |h| try m.readHandle(h),
        };
        const pos0: u32 = @intCast(req.position - 1);
        try m.runDraft(slot, anchor_tok, pos0, m.slots[slot].held[0..b1]);
        buildDraftTree(m, slot, req, d, allow_branch);
    }
}

pub fn keepFn(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) !void {
    const m = Metal.fromPtr(ptr);
    if (windows.len != paths.len) return error.MuseGlimmerWindow;
    for (windows, paths) |w, path| {
        const slot = try m.find(w.stream);
        const rec = &m.slots[slot];
        if (rec.tree_verified) {
            try keepTree(m, slot, path);
            continue;
        }
        if (path.len == 0 or path.len > w.rows() or rec.verified != w.rows()) return error.MuseGlimmerWindow;
        for (path, 0..) |p, i| if (p != i) return error.MuseGlimmerTreeUnsupported;
        if (rec.has_tree_probs and rec.verified > 1) {
            const offered = @min(@as(usize, rec.held_count), rec.verified - 1);
            rec.calib.observeRound(&rec.held_parents, &rec.held_depths, &rec.held_q, offered, path);
        }
        m.state.streams[slot].pos = rec.start + @as(u32, @intCast(path.len));
        rec.verified = 0;
    }
}
