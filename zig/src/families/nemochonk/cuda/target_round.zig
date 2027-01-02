//! NemoChonk's target pass: the family's mega_dispatch round, one engine call for each span of it.
const std = @import("std");
const cuda = @import("cuda");
const mega = @import("mega_dispatch");
const config = @import("../config.zig");
const kernels = @import("kernels.zig");
const layer = @import("layer.zig");
const taps_mod = @import("taps.zig");
const tp_k = @import("kernels_tp.zig");
const weights = @import("weights.zig");
const dense_ops = @import("kernels_dense.zig").Ops;
const head_screen = @import("head_screen.zig");
const ForwardOpts = @import("forward.zig").ForwardOpts;
const Scratch = @import("round.zig").Scratch;
const State = @import("state.zig").State;

const Ref = kernels.Ref;
const Stream = cuda.Stream;

/// A mixer, a feed-forward, the experts and the head are one call each. A write reads the next block's input too.
const fusions = [_]mega.Fusion{
    &.{ .write, .read },
    &.{ .qkv, .delta, .project_out },
    &.{ .qkv, .positions, .attend, .project_out },
    &.{ .qkv, .positions, .index, .attend, .project_out },
    &.{ .gate_up, .act, .down },
    &.{ .router, .route, .experts, .mix, .project_out, .gate_up, .act, .down },
    &.{ .head, .greedy },
};

fn mixerPart(b: config.BlockSpec) mega.Part {
    if (b.mixer == .gdp) return .delta;
    return if (b.use_sparse) .indexed else .attention;
}

fn feedForwardPart(b: config.BlockSpec) ?mega.Part {
    return switch (b.ffn) {
        .none => null,
        .dense => .dense,
        .moe => .experts,
    };
}

/// The passes a model makes, laid out once when it loads and run for every token.
pub const Rounds = struct {
    steps: []const mega.Step,
    /// To the picked tokens.
    picks: mega.Plan,
    /// To the final norm, when no row wants logits.
    residual: mega.Plan,

    pub fn init(gpa: std.mem.Allocator, specs: []const config.BlockSpec) !Rounds {
        if (specs.len == 0) return error.InvalidConfig;
        var blocks: std.ArrayList(mega.Block) = .empty;
        defer blocks.deinit(gpa);
        for (specs, 0..) |b, i| {
            try blocks.append(gpa, .{ .part = mixerPart(b), .layer = @intCast(i) });
            if (feedForwardPart(b)) |part| try blocks.append(gpa, .{ .part = part, .layer = @intCast(i) });
        }
        const steps = try mega.round(gpa, mega.programs.nemochonk, blocks.items, &.{ .head, .greedy });
        errdefer gpa.free(steps);
        const residual = mega.through(steps, .{ .part = .close, .role = .read }).?;
        var picks = try mega.Plan.init(gpa, steps, &fusions);
        errdefer picks.deinit(gpa);
        return .{ .steps = steps, .picks = picks, .residual = try mega.Plan.init(gpa, residual, &fusions) };
    }

    pub fn deinit(r: *Rounds, gpa: std.mem.Allocator) void {
        r.residual.deinit(gpa);
        r.picks.deinit(gpa);
        gpa.free(r.steps);
        r.* = undefined;
    }

    /// The pass that ends when one block has written its result. The caller frees it.
    fn upTo(r: Rounds, gpa: std.mem.Allocator, b: config.BlockSpec, block: u32) !mega.Plan {
        const last: mega.Step = .{ .part = feedForwardPart(b) orelse mixerPart(b), .role = .write, .layer = @intCast(block) };
        return mega.Plan.init(gpa, mega.through(r.steps, last).?, &fusions);
    }
};

/// The target's pass over the rows already on the device.
pub fn encodeTarget(m: *const weights.Model, k: *const kernels.Kernels, st: *const State, sc: *const Scratch, s: Stream, opts: ForwardOpts) !void {
    const rounds = m.rounds.?;
    const picked = @min(opts.logits_rows, @min(sc.rows, sc.logits_rows_max));
    const pass: Pass = .{
        .x = .{ .c = &m.c, .m = m, .k = k, .st = st, .sc = sc, .tp = opts.tp, .adaptive_topk = opts.adaptive_topk },
        .s = s,
        .opts = opts,
        .picked = picked,
    };
    if (opts.stop_after_block) |block| {
        var part = try rounds.upTo(m.gpa, m.c.blocks()[block], block);
        defer part.deinit(m.gpa);
        return part.run(pass);
    }
    const plan = if (picked == 0) rounds.residual else rounds.picks;
    try plan.run(pass);
}

/// What a read norms the residual into. A block with experts is read twice, the second time for its router.
const Read = struct {
    norm: Ref,
    into: Ref,
    by: [3]f32,
    norm2: ?Ref = null,
    into2: ?Ref = null,
    by2: [3]f32 = .{ 0, 0, 0 },
};

const Pass = struct {
    x: layer.Ctx,
    s: Stream,
    opts: ForwardOpts,
    /// The last rows that want a token.
    picked: u32,

    pub fn launch(p: Pass, span: []const mega.Step) !void {
        const step = span[0];
        switch (step.role) {
            .embed => try p.embed(),
            .read => try p.read(step),
            .qkv => try p.mixer(step),
            .gate_up => try layer.runDenseFfn(p.x, p.s, &p.x.m.blocks[step.layer].ffn.dense, p.x.sc.rows),
            .router => try p.experts(step),
            .write => try p.write(step, if (span.len > 1) span[1] else null),
            .head => try p.head(),
            else => return error.UnsupportedStep,
        }
    }

    fn embed(p: Pass) !void {
        const m = p.x.m;
        const k = p.x.k;
        const sc = p.x.sc;
        const tp = p.x.tp;
        const c = p.x.c;
        const H = c.hidden;
        const rows = sc.rows;
        if (m.head.emb_sharded and tp.active()) {
            const v_lo: u32 = if (tp.rank == 0) 0 else m.head.vocab_half;
            const v_hi: u32 = if (tp.rank == 0) m.head.vocab_half else c.vocab;
            const tbl = if (tp.rank == 0) m.head.tok_emb_lo else m.head.tok_emb_hi;
            try tp_k.Ops.embedShard(&k.tp, p.s, sc.ref("ids"), tbl, sc.ref("x_mixer"), rows, H, v_lo, v_hi);
            try tp.allReduceBf16(k, p.s, sc.ref("x_mixer"), sc.ref("tp_recv"), sc.tp_recv_bytes, rows * H);
            try tp_k.Ops.replicateWide(&k.tp, p.s, sc.ref("x_mixer"), sc.ref("streams"), rows, H);
        } else {
            try k.embedWide(p.s, sc.ref("ids"), m.head.tok_emb_lo, m.head.tok_emb_hi, sc.ref("streams"), rows, H, m.head.vocab_half);
        }
        if (p.opts.vis.emb) |vemb| {
            _ = try k.vis.scatterSpans(p.s, vemb, sc.ref("streams"), p.opts.vis.spans, p.opts.vis.chunk_start, rows, H);
        }
    }

    fn read(p: Pass, step: mega.Step) !void {
        const sc = p.x.sc;
        const r = p.readOf(step);
        try p.x.k.wideReadNormFast(p.s, sc.ref("streams"), r.norm, r.into, r.norm2, r.into2, .{
            .D = p.x.c.hidden,
            .rows = sc.rows,
            .eps = p.x.c.norm_eps,
            .flags = if (r.norm2 != null) 2 else 0,
            .f1 = r.by,
            .f2 = r.by2,
        });
    }

    fn readOf(p: Pass, step: mega.Step) Read {
        const m = p.x.m;
        const sc = p.x.sc;
        if (step.part == .close) return .{ .norm = m.head.norm, .into = sc.ref("h_final"), .by = m.head.read_sc };
        const blk = &m.blocks[step.layer];
        if (step.part == .dense or step.part == .experts) return .{ .norm = blk.ffn_norm.?, .into = sc.ref("x_ffn"), .by = blk.ffn_conn.?.rd };
        var r: Read = .{ .norm = blk.attn_norm, .into = sc.ref("x_mixer"), .by = blk.attn_conn.rd };
        if (blk.ffn == .moe) {
            r.norm2 = blk.ffn.moe.shortcut_norm;
            r.into2 = sc.ref("x_shortcut");
            r.by2 = blk.ffn.moe.shortcut_rd;
        }
        return r;
    }

    /// Run routed experts on `s_moe` concurrently with mixer and shared FFN; gate NCCL TP on graph rows <= 16.
    pub fn overlapsMoe(concurrent_moe: bool, rows: u32, is_moe: bool, allow_graph_tp_overlap: bool) bool {
        return concurrent_moe and rows >= 1 and is_moe and (rows > 16 or allow_graph_tp_overlap);
    }

    fn overlaps(p: Pass, blk: *const weights.Block) bool {
        return overlapsMoe(p.x.sc.concurrent_moe, p.x.sc.rows, blk.ffn == .moe, p.x.tp.allowsGraphMoeOverlap());
    }

    fn mixer(p: Pass, step: mega.Step) !void {
        const x = p.x;
        const sc = x.sc;
        const blk = &x.m.blocks[step.layer];
        if (p.overlaps(blk)) {
            try sc.ev_fork.record(p.s);
            try sc.s_moe.wait(sc.ev_fork);
        }
        switch (blk.mixer) {
            .gdp => |*g| try layer.runGdp(x, p.s, blk.spec.gdp_idx, g),
            .dsa => |*d| {
                const arena = x.st.dsa[blk.spec.dsa_idx];
                try layer.runDsa(x, p.s, d, arena.kv, arena.ix, sc.ref("mrows"), sc.rows, sc.max_pos, blk.spec.use_sparse);
            },
        }
        if (p.overlaps(blk)) {
            if (blk.ffn.moe.exl3_moe != null and x.tp.active()) {
                try layer.runMoeRoutedExl3Local(x, sc.s_moe, &blk.ffn.moe, sc.rows, step.layer);
            } else {
                try layer.runMoeRouted(x, sc.s_moe, &blk.ffn.moe, sc.rows, step.layer);
            }
        }
    }

    fn experts(p: Pass, step: mega.Step) !void {
        const sc = p.x.sc;
        const blk = &p.x.m.blocks[step.layer];
        if (!p.overlaps(blk)) return layer.runMoe(p.x, p.s, &blk.ffn.moe, sc.rows, step.layer);
        if (blk.ffn.moe.exl3_moe != null and p.x.tp.active()) {
            try layer.runMoeSharedLocal(p.x, p.s, &blk.ffn.moe, sc.rows);
            try sc.ev_join.record(sc.s_moe);
            try p.s.wait(sc.ev_join);
            try p.x.tp.allReducePairedBf16F32(
                p.x.k,
                p.s,
                sc.ref("s_out"),
                sc.rows * p.x.c.hidden,
                sc.ref("lat_sum"),
                sc.rows * p.x.c.latent,
                sc.ref("tp_send"),
                sc.tp_send_bytes,
                sc.ref("tp_recv"),
                sc.tp_recv_bytes,
            );
            try layer.runMoeRoutedExl3Finish(p.x, p.s, &blk.ffn.moe, sc.rows);
            return;
        }
        try layer.runMoeShared(p.x, p.s, &blk.ffn.moe, sc.rows);
        try sc.ev_join.record(sc.s_moe);
        try p.s.wait(sc.ev_join);
    }

    /// A block's result into the residual, and what the next block reads from it, unless the pass ends here.
    fn write(p: Pass, step: mega.Step, next: ?mega.Step) !void {
        const c = p.x.c;
        const k = p.x.k;
        const sc = p.x.sc;
        const blk = &p.x.m.blocks[step.layer];
        const mixed = step.part != .dense and step.part != .experts;
        const conn = if (mixed) blk.attn_conn else blk.ffn_conn.?;
        const out = if (mixed) sc.ref("m_out") else sc.ref("f_out");
        const extra: ?Ref = if (step.part == .experts) sc.ref("s_out") else null;
        const to = next orelse return k.wideWrite(p.s, sc.ref("streams"), out, extra, conn.write_logit, conn.ret_logit, .{
            .D = c.hidden,
            .rows = sc.rows,
            .eps = c.norm_eps,
            .max_forget = c.max_forget,
        });
        const r = p.readOf(to);
        const with_extra: u32 = if (extra != null) 1 else 0;
        const with_second: u32 = if (r.norm2 != null) 2 else 0;
        try k.wideWriteReadFast(p.s, sc.ref("streams"), out, extra, r.norm, r.into, r.norm2, r.into2, .{
            .D = c.hidden,
            .rows = sc.rows,
            .eps = c.norm_eps,
            .flags = with_extra | with_second,
            .ww = conn.ww,
            .rt = conn.rt,
            .f1 = r.by,
            .f2 = r.by2,
        });
        // Only what the next block or the head reads is a block's readout, not what its own feed-forward does.
        if (to.part == .dense or to.part == .experts) return;
        if (p.opts.taps) |tc| if (tc.plan.slotOf(step.layer)) |slot| try taps_mod.encodeTap(tc, p.s, r.into, sc.rows, c.hidden, slot);
    }

    fn head(p: Pass) !void {
        const m = p.x.m;
        const k = p.x.k;
        const sc = p.x.sc;
        const tp = p.x.tp;
        const c = p.x.c;
        const s = p.s;
        const H = c.hidden;
        const lr = p.picked;
        const lo = m.head.lm_head_lo;
        const hi = m.head.lm_head_hi;
        const logits = sc.ref("logits");
        const parts = sc.ref("argmax_part");
        const tokens = sc.ref("tokens");
        const h_ref = sc.ref("h_final").at(@as(usize, sc.rows - lr) * H * 2);
        if (m.head.lm_head_sharded and tp.active()) {
            const v_loc = m.head.vocab_local;
            if (v_loc == 0 or @as(u64, v_loc) * tp.world != c.vocab) return error.UnsupportedTpGeometry;
            const w_loc = if (tp.rank == 0) lo else hi;
            const pairs = sc.ref("lmh_local_pairs");
            const recv = sc.ref("tp_recv");
            const da: kernels.DenseArgs = .{ .K = H, .N = v_loc, .rows = lr, .x_stride = H, .y_stride = v_loc };
            if (p.opts.argmax_only and try dense_ops.lmheadArgmaxLocalPairs(k, s, h_ref, w_loc, m.head.vocab_off, null, parts, pairs, da)) {
                return tp.allGatherArgmaxPairs(k, s, pairs, recv, tokens, lr);
            }
            const local_out = if (lr == 1) recv else logits;
            try k.dense(s, h_ref, w_loc, local_out, true, da);
            try tp.allGatherLogits(k, s, local_out, recv, logits, lr, v_loc, c.vocab);
        } else {
            const da: kernels.DenseArgs = .{ .K = H, .N = c.vocab, .rows = lr, .x_stride = H, .y_stride = c.vocab };
            if (p.opts.sample_screen and lr >= 1 and lr <= head_screen.max_rows) {
                if (m.head.head_screen) |proxy| {
                    try head_screen.encodeSampleMinP(&k.head_screen, s, proxy, lo, hi, h_ref, H, lr, sc.ref("hs_scratch"), sc.hs_layout, null, null);
                    return;
                }
            }
            if (p.opts.argmax_only and lr >= 1 and lr <= head_screen.max_rows) {
                if (m.head.head_screen) |proxy| {
                    try head_screen.encodeGreedy(&k.head_screen, s, proxy, lo, hi, h_ref, H, lr, sc.ref("hs_scratch"), sc.hs_layout, parts, tokens, null, null);
                    return;
                }
            }
            if (p.opts.argmax_only and lr == 1 and try k.lmheadArgmaxR1(s, h_ref, lo, hi, null, parts, tokens, da)) return;
            if (p.opts.argmax_only and lr > 1 and lr <= 16 and try k.lmheadArgmaxMr(s, h_ref, lo, hi, null, parts, tokens, da)) return;
            const da_lo: kernels.DenseArgs = .{ .K = H, .N = lo.rows(), .rows = lr, .x_stride = H, .y_stride = c.vocab };
            const da_hi: kernels.DenseArgs = .{ .K = H, .N = hi.rows(), .rows = lr, .x_stride = H, .y_stride = c.vocab };
            try k.dense(s, h_ref, lo, logits, true, da_lo);
            try k.dense(s, h_ref, hi, logits.at(@as(usize, lo.rows()) * 4), true, da_hi);
        }
        try k.argmaxF32(s, logits, parts, tokens, lr, c.vocab);
    }
};

/// A mixer alone, one with a feed-forward, and two whose experts read the block's input too.
const four = [_]config.BlockSpec{
    .{ .block_idx = 0, .mixer = .gdp, .mixer_sub = 0, .ffn = .none, .ffn_sub = 0 },
    .{ .block_idx = 1, .mixer = .dsa, .mixer_sub = 1, .ffn = .dense, .ffn_sub = 2 },
    .{ .block_idx = 2, .mixer = .dsa, .mixer_sub = 3, .ffn = .moe, .ffn_sub = 3, .has_indexer = true, .use_sparse = true, .dsa_idx = 1 },
    .{ .block_idx = 3, .mixer = .gdp, .mixer_sub = 4, .ffn = .moe, .ffn_sub = 4, .gdp_idx = 1, .moe_idx = 1 },
};

test "a mixer, a feed-forward and a write with its next read are one call each" {
    var rounds = try Rounds.init(std.testing.allocator, &four);
    defer rounds.deinit(std.testing.allocator);
    // The embedding and the first read, a call and a write for each of seven parts, and the head.
    try std.testing.expectEqual(2 + 2 * 7 + 1, rounds.picks.spans.len);
    try std.testing.expectEqual(rounds.picks.spans.len - 1, rounds.residual.spans.len);
    try std.testing.expectEqual(rounds.steps.len - 2, rounds.residual.steps.len);
    try std.testing.expectError(error.InvalidConfig, Rounds.init(std.testing.allocator, &.{}));
}

test "a pass that stops after a block ends with a write that reads nothing" {
    var rounds = try Rounds.init(std.testing.allocator, &four);
    defer rounds.deinit(std.testing.allocator);
    for ([_]usize{ 4, 8, 12, 16 }, [_]mega.Part{ .delta, .dense, .experts, .experts }, 0..) |calls, part, block| {
        var plan = try rounds.upTo(std.testing.allocator, four[block], @intCast(block));
        defer plan.deinit(std.testing.allocator);
        try std.testing.expectEqual(calls, plan.spans.len);
        try std.testing.expectEqual(1, plan.spans[calls - 1]);
        try std.testing.expectEqual(mega.Step{ .part = part, .role = .write, .layer = @intCast(block) }, plan.steps[plan.steps.len - 1]);
    }
}

fn roundTrip(gpa: std.mem.Allocator) !void {
    var rounds = try Rounds.init(gpa, &four);
    rounds.deinit(gpa);
}

test "a model that cannot get memory for its rounds keeps none of it" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, roundTrip, .{});
}

test "overlapsMoe enables decode, verify, and prefill overlap while guarding NCCL TP graph capture" {
    const t = std.testing;
    try t.expect(Pass.overlapsMoe(true, 1, true, true));
    try t.expect(Pass.overlapsMoe(true, 8, true, true));
    try t.expect(Pass.overlapsMoe(true, 16, true, true));
    try t.expect(Pass.overlapsMoe(true, 64, true, true));
    try t.expect(!Pass.overlapsMoe(true, 1, true, false));
    try t.expect(!Pass.overlapsMoe(true, 16, true, false));
    try t.expect(Pass.overlapsMoe(true, 17, true, false));
    try t.expect(Pass.overlapsMoe(true, 64, true, false));
    try t.expect(!Pass.overlapsMoe(true, 0, true, true));
    try t.expect(!Pass.overlapsMoe(false, 1, true, true));
    try t.expect(!Pass.overlapsMoe(true, 1, false, true));
}

test "weights: shouldBuildHeadScreen enables 0-ULP proxy for aligned unsharded heads including EXL3" {
    const t = std.testing;
    try t.expect(weights.shouldBuildHeadScreen(true, false, 3072));
    try t.expect(weights.shouldBuildHeadScreen(true, false, 256));
    try t.expect(!weights.shouldBuildHeadScreen(false, false, 3072));
    try t.expect(!weights.shouldBuildHeadScreen(true, true, 3072));
    try t.expect(!weights.shouldBuildHeadScreen(true, false, 0));
    try t.expect(!weights.shouldBuildHeadScreen(true, false, 3000));
}
