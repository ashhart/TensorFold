//! Fused BF16 router + TFP6 MoE dispatch and tree-aware PLE staging helpers for Qwen4 GPU graph ops.
const std = @import("std");
const moe = @import("moe_quant.zig");
const ple_rows = @import("ple_rows.zig");
const tree_meta = @import("tree_meta.zig");

/// Run router GEMM + top-k routing + TFP6 shared/routed experts in one fused path when eligible.
pub fn routedFusedRouter(o: anytype, layer: usize, x: anytype) !?@TypeOf(x) {
    const l = o.model.layers[layer];
    if (o.trace != null or o.profile != null or l.dense != null) return null;
    const rm = l.router orelse return null;
    const srm = l.shared_router orelse return null;
    if (x.kind != .bf16 or (x.offset & 7) != 0 or x.width != rm.params.k) return null;
    if (!o.gpu.canFuseRouter(rm, srm, x.rows)) return null;

    try o.at(.router);
    const logits = try o.scratch.take(x.rows, @intCast(rm.params.n), .bf16);
    const shared_gate = try o.scratch.take(x.rows, @intCast(srm.params.n), .bf16);
    try o.at(.shared_expert);
    const shared = try o.scratch.take(x.rows, x.width, .bf16);
    const sh_act = try o.scratch.take(x.rows, o.model.c.intermediate, .bf16);
    try o.gpu.sharedExpertForward(layer, x, sh_act, shared);

    const y = try o.scratch.take(x.rows, x.width, .bf16);
    const top = o.model.c.top_k;
    const picks = try o.scratch.take(x.rows, top, .i32);
    const weights = try o.scratch.take(x.rows, top, .bf16);
    const expert_out = try o.scratch.take(x.rows, top * x.width, .bf16);
    const acts = try o.scratch.take(x.rows, top * o.model.c.intermediate, .bf16);
    try moe.geometry(o.model.c);
    try moe.shape(x, x.rows, o.model.c.hidden, .bf16);
    try moe.shape(logits, x.rows, moe.experts, .bf16);
    try moe.shape(shared_gate, x.rows, 1, .bf16);
    try moe.shape(shared, x.rows, x.width, .bf16);
    try o.at(.experts);
    try o.gpu.expertsForwardWithRouter(layer, rm, srm, x, logits, shared_gate, shared, picks, weights, acts, expert_out, y);
    return y;
}

const Staged = struct {
    segment: []u16,
    dim: usize,
    width: usize,
    pub fn put(s: Staged, r: usize, j: usize, row: []const u16) !void {
        @memcpy(s.segment[r * s.dim + j * s.width ..][0..s.width], row);
    }
};

fn seedTail(tail: []u32, eos: u32, history: []const u32) void {
    @memset(tail, eos);
    const kept = @min(tail.len, history.len);
    @memcpy(tail[tail.len - kept ..], history[history.len - kept ..]);
}

/// Stage one window's PLE rows (chain or tree) into `embedding` at `offset`.
pub fn lexicalRows(o: anytype, w: anytype, history: []const u32, tokens: []const u32, parents: ?[]const i32, embedding: anytype, offset: usize) !void {
    const c = o.model.c;
    const heads = (c.ngram - 1) * c.ngram_heads;
    const width = c.ple_dim / heads;
    const G = @TypeOf(o.gpu.*);
    const B = @TypeOf(o.scratch.backend.*);
    const ahead = @hasField(G, "ple_readahead") and o.gpu.ple_readahead;
    const is_tree = if (parents) |ps| !tree_meta.TreeInfo.isChain(ps) else false;
    if (comptime @hasDecl(B, "beginStage")) {
        if (ahead and !is_tree) {
            ple_rows.adviseWindow(o.host, o.model.weights, w.table, w.policy, @intCast(c.ple_eos), history, tokens, width, o.problem, .{}) catch {};
        }
        const ids_all = try o.host.alloc(usize, try std.math.mul(usize, tokens.len, heads));
        defer o.host.free(ids_all);
        const tail = try o.host.alloc(u32, c.ngram - 1);
        defer o.host.free(tail);
        if (is_tree) {
            const ps = parents.?;
            const nm1 = c.ngram - 1;
            for (tokens, 0..) |token, r| {
                seedTail(tail, @intCast(c.ple_eos), history);
                var anc: [16]u32 = undefined;
                var n_anc: usize = 0;
                var cur: i32 = ps[r];
                while (cur >= 0 and n_anc < nm1) {
                    anc[n_anc] = tokens[@intCast(cur)];
                    n_anc += 1;
                    cur = ps[@intCast(cur)];
                }
                if (n_anc > 0) {
                    for (0..nm1 - n_anc) |k| tail[k] = tail[k + n_anc];
                    for (0..n_anc) |k| tail[nm1 - n_anc + k] = anc[n_anc - 1 - k];
                }
                try w.policy.step(tail, token, ids_all[r * heads ..][0..heads]);
            }
        } else {
            seedTail(tail, @intCast(c.ple_eos), history);
            for (tokens, 0..) |token, r| try w.policy.step(tail, token, ids_all[r * heads ..][0..heads]);
        }
        const count = try std.math.mul(usize, tokens.len, c.ple_dim);
        const stage = try o.scratch.backend.beginStage(count * 2);
        errdefer o.scratch.backend.release(stage);
        const dst: [*]u16 = @ptrCast(@alignCast(stage.contents()));
        try o.model.weights.lookupPleBatch(w.table, ids_all, tokens.len, heads, width, dst[0..count], o.problem);
        try o.scratch.backend.commitStage(embedding.buffer, embedding.offset + offset * c.ple_dim * 2, stage, count * 2);
        return;
    }
    const segment = try o.host.alloc(u16, try std.math.mul(usize, tokens.len, c.ple_dim));
    defer o.host.free(segment);
    const sink: Staged = .{ .segment = segment, .dim = c.ple_dim, .width = width };
    if (is_tree) {
        try ple_rows.stageTree(o.host, o.model.weights, w.table, w.policy, @intCast(c.ple_eos), history, tokens, parents.?, width, o.problem, sink);
    } else {
        try ple_rows.stage(o.host, o.model.weights, w.table, w.policy, @intCast(c.ple_eos), history, tokens, width, o.problem, sink, if (ahead) .{} else null);
    }
    try o.scratch.backend.write(embedding.buffer, embedding.offset + offset * c.ple_dim * 2, std.mem.sliceAsBytes(segment));
}
