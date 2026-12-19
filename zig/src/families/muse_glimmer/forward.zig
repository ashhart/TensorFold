//! Muse Glimmer 1.5 forward pass: prompt prefill, decode/verify, CUDA graphs, and TP collectives.
const std = @import("std");
const cuda = @import("cuda");
const c = @import("config.zig");
const wts = @import("weights.zig");
const kern = @import("kernels.zig");
const mdl = @import("model.zig");
const tp = @import("tp.zig");

const Stream = cuda.Stream;
const Model = mdl.Model;
const Chain = mdl.Chain;
const prompt_rows = mdl.prompt_rows;
const round_rows = mdl.round_rows;
const ring = mdl.ring;
const tap_rows = mdl.tap_rows;

const Pass = struct {
    m: *const Model,
    k: *const kern.Kernels,
    s: Stream,
    chains: []const Chain,
    rows: usize,
    prompt: bool,
    graphed: bool = false,

    fn project(p: Pass, w: wts.Proj, x: u64, out: u64, rows: usize) !void {
        const lin = p.k.linear();
        const in: cuda.qlinear.Rows = .{ .x = x, .part = p.m.s.part };
        if (p.prompt and w == .nvfp4) return lin.prompt(p.s, w, in, out, rows);
        var at: usize = 0;
        while (at < rows) : (at += round_rows) {
            const n = @min(round_rows, rows - at);
            const slice: cuda.qlinear.Rows = .{ .x = x + at * w.inputs() * 2, .part = in.part };
            try lin.decode(p.s, w, slice, out + at * w.outputs() * 2, n);
        }
    }

    fn projectF32(p: Pass, w: wts.Proj, x: u64, out: u64, rows: usize) !void {
        const lin = p.k.linear();
        const in: cuda.qlinear.Rows = .{ .x = x, .part = p.m.s.part };
        if (p.prompt and w == .nvfp4) return lin.promptF32(p.s, w, in, out, rows);
        var at: usize = 0;
        while (at < rows) : (at += round_rows) {
            const n = @min(round_rows, rows - at);
            const slice: cuda.qlinear.Rows = .{ .x = x + at * w.inputs() * 2, .part = in.part };
            try lin.decodeF32(p.s, w, slice, out + at * w.outputs() * 4, n);
        }
    }

    fn projectMany(p: Pass, ws: []const wts.Proj, x: u64, outs: []const u64, rows: usize) !void {
        if (p.prompt) {
            for (ws, outs) |w, out| try p.project(w, x, out, rows);
            return;
        }
        const lin = p.k.linear();
        const in: cuda.qlinear.Rows = .{ .x = x, .part = p.m.s.part };
        try lin.decodeMany(p.s, ws, in, outs, rows);
    }

    fn slidingAttn(p: Pass, idx: usize) !void {
        const x = p.m.s;
        const m = p.m;
        const w: cuda.window_attention.Window = .{
            .h = m.w.q_heads,
            .hk = m.w.kv_heads,
            .d = c.head_dim,
            .win = c.sliding_window,
            .ring = ring,
            .scale = kern.scale,
        };
        if (p.prompt) {
            const off = p.chains[0].slot * ring * m.w.kv_width * 2;
            return p.k.win.prompt(p.s, x.q, m.ringOf(idx, false) + off, m.ringOf(idx, true) + off, x.att, p.chains[0].p0, p.rows, w);
        }
        try p.k.win.decode(p.s, x.q, m.ringOf(idx, false), m.ringOf(idx, true), x.att, x.pos, x.slot, w, 0, p.rows);
    }

    fn fullAttn(p: Pass, idx: usize) !void {
        const x = p.m.s;
        const m = p.m;
        const pe = m.pageElems();
        const kvw = m.w.kv_width;
        const qw = m.w.q_width;
        const kc = m.cache(idx, false);
        const vc = m.cache(idx, true);
        var row0: usize = 0;
        var at: usize = 0;
        while (at < p.chains.len) : (at += kern.max_segs) {
            const group = p.chains[at..@min(p.chains.len, at + kern.max_segs)];
            var sg = std.mem.zeroes(kern.AttnSegs);
            var rows: usize = 0;
            for (group, 0..) |ch, j| {
                sg.kc[j] = kc;
                sg.vc[j] = vc;
                sg.meta[j] = x.meta + (at + j) * 4;
                sg.pt[j] = if (p.graphed) x.cur_pt else m.tableOf(ch.slot);
                sg.row0[j] = @intCast(rows);
                rows += ch.tokens.len;
            }
            sg.ps = @intCast(pe);
            sg.n = @intCast(group.len);
            try p.k.kvWrite(p.s, sg, x.kv + row0 * 2 * kvw * 2, rows, kvw);
            const qa = x.q + row0 * qw * 2;
            const ya = x.att + row0 * qw * 2;
            if (p.prompt) {
                try p.k.prompt(p.s, qa, kc, vc, ya, group[0].p0, rows, m.w.q_heads, m.w.kv_heads, m.tableOf(group[0].slot), pe);
            } else {
                const xa = x.xs + row0 * (qw / 64) * 4;
                try p.k.attend(p.s, sg, qa, x.po, x.pm, x.pl, ya, xa, rows, m.w.q_heads, m.w.kv_heads, m.chunks(), m.chunkBlocks());
            }
            row0 += rows;
        }
    }
};

fn uploadMeta(m: *const Model, s: Stream, chains: []const Chain, rows: usize) !void {
    const buf = try m.gpa.alloc(i32, 3 * rows + chains.len);
    defer m.gpa.free(buf);
    var at: usize = 0;
    for (chains, 0..) |ch, j| {
        for (ch.tokens, 0..) |t, i| {
            buf[at + i] = @intCast(t);
            buf[rows + at + i] = @intCast(ch.p0 + i);
            buf[2 * rows + at + i] = @intCast(ch.slot);
        }
        buf[3 * rows + j] = @intCast(ch.p0);
        at += ch.tokens.len;
    }
    const x = m.s;
    try cuda.copy_source.enqueue(m.d, x.ids, std.mem.sliceAsBytes(buf[0..rows]), s);
    try cuda.copy_source.enqueue(m.d, x.pos, std.mem.sliceAsBytes(buf[rows .. 2 * rows]), s);
    try cuda.copy_source.enqueue(m.d, x.slot, std.mem.sliceAsBytes(buf[2 * rows .. 3 * rows]), s);
    try cuda.copy_source.enqueue(m.d, x.meta, std.mem.sliceAsBytes(buf[3 * rows .. 3 * rows + chains.len]), s);
}

/// Forward prompt chunk or decode window chains; writes bf16 logits for rows [head0, head0 + heads) into m.s.logits.
fn recordTap(m: *const Model, s: Stream, chains: []const Chain, layer_idx: usize, h: u64) !void {
    const ti = std.mem.indexOfScalar(u32, m.taps[0..m.n_taps], @intCast(layer_idx)) orelse return;
    const h_bytes: usize = c.hidden * 2;
    const dst_pitch: usize = m.tapRowBytes();
    const col_off: usize = ti * h_bytes;
    var row0: usize = 0;
    for (chains) |ch| {
        const ring_base = m.tapRing(ch.slot) orelse return error.NoTaps;
        var done: usize = 0;
        while (done < ch.tokens.len) {
            const at = (ch.p0 + done) % tap_rows;
            const n = @min(ch.tokens.len - done, tap_rows - at);
            const cp: cuda.abi.Memcpy2D = .{
                .src = h + (row0 + done) * h_bytes,
                .src_pitch = h_bytes,
                .dst = ring_base + at * dst_pitch + col_off,
                .dst_pitch = dst_pitch,
                .width = h_bytes,
                .height = n,
            };
            try m.d.check(m.d.api.cuMemcpy2DAsync_v2(&cp, s.handle), "cuMemcpy2DAsync");
            done += n;
        }
        row0 += ch.tokens.len;
    }
}

/// Copy staged tap_out [rows, n_taps * hidden] into slot tapRing at positions [p0, p0 + rows).
fn scatterTaps(m: *const Model, s: Stream, ch: Chain) !void {
    if (m.n_taps == 0) return;
    const row_bytes = m.tapRowBytes();
    const ring_base = m.tapRing(ch.slot) orelse return error.NoTaps;
    var done: usize = 0;
    while (done < ch.tokens.len) {
        const at = (ch.p0 + done) % tap_rows;
        const n = @min(ch.tokens.len - done, tap_rows - at);
        try m.d.check(m.d.api.cuMemcpyDtoDAsync_v2(
            ring_base + at * row_bytes,
            m.s.tap_out + done * row_bytes,
            n * row_bytes,
            s.handle,
        ), "cuMemcpyDtoDAsync");
        done += n;
    }
}

/// Forward prompt chunk or decode window chains; writes bf16 logits for rows [head0, head0 + heads) into m.s.logits.
pub fn forward(m: *Model, k: *const kern.Kernels, s: Stream, chains: []const Chain, prompt: bool, head0: usize, heads: usize) !void {
    var rows: usize = 0;
    for (chains) |ch| {
        if (ch.tokens.len == 0 or ch.slot >= m.slots or ch.p0 + ch.tokens.len > m.context) return error.BadChain;
        if (ch.p0 + ch.tokens.len > m.caps[ch.slot]) return error.PastPages;
        if (!prompt and ch.tokens.len + c.sliding_window > ring) return error.BadWindow;
        for (ch.tokens) |t| if (t >= c.vocab) return error.InvalidMuseGlimmerToken;
        rows += ch.tokens.len;
    }
    if (rows > @as(usize, if (prompt) prompt_rows else round_rows) or (prompt and chains.len != 1)) return error.BadWindow;
    if (chains.len > round_rows or heads > round_rows or head0 + heads > rows) return error.BadWindow;

    if (m.tp_comm) |tc| if (tc.rank == 0) {
        const pay_bytes = chains.len * @sizeOf(tp.ChainWire) + rows * 4;
        const pay = try m.gpa.alignedAlloc(u8, .@"4", pay_bytes);
        defer m.gpa.free(pay);
        const cw_end = chains.len * @sizeOf(tp.ChainWire);
        const cws: []tp.ChainWire = std.mem.bytesAsSlice(tp.ChainWire, pay[0..cw_end]);
        const toks: []u32 = std.mem.bytesAsSlice(u32, @as([]align(4) u8, @alignCast(pay[cw_end..])));
        var t_at: usize = 0;
        for (chains, cws) |ch, *cw| {
            cw.* = .{ .slot = @intCast(ch.slot), .p0 = @intCast(ch.p0), .len = @intCast(ch.tokens.len) };
            @memcpy(toks[t_at..][0..ch.tokens.len], ch.tokens);
            t_at += ch.tokens.len;
        }
        try tc.sendOp(s, .{
            .op = @backingInt(tp.Op.forward),
            .a = @intFromBool(prompt),
            .b = @intCast(head0),
            .c = @intCast(heads),
            .d = @intCast(chains.len),
            .x0 = @intCast(rows),
        }, pay);
    };

    try uploadMeta(m, s, chains, rows);

    // Single-chain decode/verify (rows 1..16): replay slot-independent CUDA graph (enabled on TP=1 and TP>1)!
    const use_graph = !prompt and chains.len == 1 and head0 == 0 and heads == rows and rows <= 16;
    if (use_graph) {
        const ch = chains[0];
        try m.d.check(m.d.api.cuMemcpyDtoDAsync_v2(m.s.cur_pt, m.tableOf(ch.slot), m.perSlot() * 4, s.handle), "cuMemcpyDtoDAsync");
        if (m.graphs[rows] == null or m.graph_taps != m.n_taps) {
            if (m.graph_taps != m.n_taps) m.clearGraphs();
            // Warm up once before capturing
            try forwardBody(m, k, s, chains, rows, false, 0, rows, true);
            try s.synchronize();
            try cuda.graph.beginCapture(s, .thread_local);
            forwardBody(m, k, s, chains, rows, false, 0, rows, true) catch |err| {
                if (cuda.graph.endCapture(s)) |g| {
                    var gg = g;
                    gg.deinit();
                } else |_| {}
                return err;
            };
            var g = try cuda.graph.endCapture(s);
            defer g.deinit();
            m.graphs[rows] = try g.instantiate();
            m.graph_taps = m.n_taps;
            // Warm-up already computed this round outputs and staged tap_out; scatter taps and return!
            try scatterTaps(m, s, ch);
            return;
        }
        try m.graphs[rows].?.launchOn(s);
        try scatterTaps(m, s, ch);
        return;
    }

    try forwardBody(m, k, s, chains, rows, prompt, head0, heads, false);
}

fn forwardBody(m: *const Model, k: *const kern.Kernels, s: Stream, chains: []const Chain, rows: usize, prompt: bool, head0: usize, heads: usize, graphed: bool) !void {
    const p: Pass = .{ .m = m, .k = k, .s = s, .chains = chains, .rows = rows, .prompt = prompt, .graphed = graphed };
    const x = m.s;
    const w = m.w;
    const cfg = &w.config;

    // 1. Embeddings + weight-less RMSNorm (MuseGlimmerTextNormedEmbedding)
    if (w.embed_nvfp4) |e| {
        try k.embedNvfp4(s, x.ids, e.codes, e.scales, e.scale2, x.r, rows, c.hidden);
    } else {
        try k.embed.bf16(s, x.ids, w.embed_bf16, x.r, rows, c.hidden);
    }
    try k.norms.rms(s, x.r, .bf16, null, x.h, .bf16, rows, c.hidden, cfg.rms_norm_eps);

    const qw = w.q_width;
    const kvw = w.kv_width;
    const inter = w.inter;
    const q_raw = x.wide;
    const k_raw = q_raw + rows * qw * 2;
    const v_raw = k_raw + rows * kvw * 2;
    const g_raw = v_raw + rows * kvw * 2;
    const mg = x.wide;
    const mu = x.wide + rows * inter * 2;

    var full_at: usize = 0;
    var sliding_at: usize = 0;
    for (w.layers, 0..) |l, li| {
        // Pre-attention centered RMSNorm (plus previous layer post-FFN residual add on layers > 0)
        if (li == 0) {
            try k.norms.rms(s, x.h, .bf16, l.input_norm, x.x, .bf16, rows, c.hidden, cfg.rms_norm_eps);
        } else {
            try k.norms.addRmsH(s, x.r, x.h, l.input_norm, .f32, x.h, x.x, null, rows, c.hidden, cfg.rms_norm_eps);
            if (m.n_taps > 0) {
                if (graphed) {
                    if (std.mem.indexOfScalar(u32, m.taps[0..m.n_taps], @intCast(li - 1))) |ti| {
                        const h_bytes: usize = c.hidden * 2;
                        const cp: cuda.abi.Memcpy2D = .{
                            .src = x.h,
                            .src_pitch = h_bytes,
                            .dst = x.tap_out + ti * h_bytes,
                            .dst_pitch = m.tapRowBytes(),
                            .width = h_bytes,
                            .height = rows,
                        };
                        try m.d.check(m.d.api.cuMemcpy2DAsync_v2(&cp, s.handle), "cuMemcpy2DAsync");
                    }
                } else {
                    try recordTap(m, s, chains, li - 1, x.h);
                }
            }
        }

        // Q+Gate (both N=4096) and K+V (both N=256) fused pairs on NVFP4 decode (matching qmmf_many sk!)
        try p.projectMany(&.{ l.q, l.gate }, x.x, &.{ q_raw, g_raw }, rows);
        try p.projectMany(&.{ l.k, l.v }, x.x, &.{ k_raw, v_raw }, rows);

        // QK-norm (q * 3.87, k * 1.0) + RoPE (sliding) or NoPE (full) + sliding ring write
        const src: cuda.qk_rows.Src = .{
            .q = q_raw,
            .q_ld = @intCast(qw),
            .q_hs = c.head_dim,
            .k = k_raw,
            .k_ld = @intCast(kvw),
            .k_hs = c.head_dim,
            .v = v_raw,
            .v_ld = @intCast(kvw),
            .v_hs = c.head_dim,
        };
        const qk_shape: cuda.qk_rows.Shape = .{
            .norms = w.qk_norms,
            .norms_bf16 = false,
            .inv = if (l.sliding) m.inv else null,
            .rot = if (l.sliding) c.head_dim else 0,
            .eps = cfg.rms_norm_eps,
            .round = false,
        };
        var qk_out: cuda.qk_rows.Out = .{
            .q = x.q,
            .k = x.kv,
            .v = x.kv + kvw * 2,
            .kv_ld = 2 * kvw,
        };
        if (l.sliding) {
            qk_out.kc = m.ringOf(sliding_at, false);
            qk_out.vc = m.ringOf(sliding_at, true);
            qk_out.len = ring;
        }
        try k.qk.rowsFrom(s, src, .{ .h = w.q_heads, .hk = w.kv_heads, .dim = c.head_dim }, qk_shape, x.pos, x.slot, qk_out, rows);

        // Attention (sliding or full paged)
        if (l.sliding) {
            try p.slidingAttn(sliding_at);
            sliding_at += 1;
        } else {
            try p.fullAttn(full_at);
            full_at += 1;
        }

        // Elementwise sigmoid attention gate + o_proj (+ TP AllReduce)
        try k.act.outputGate(s, x.att, g_raw, qw, c.head_dim, x.y, null, rows, w.q_heads, c.head_dim);
        if (m.tp_comm) |tc| {
            if (l.o == .nvfp4) {
                const n_el = rows * c.hidden;
                try p.projectF32(l.o, x.y, x.o_f32, rows);
                try tc.allGatherF32(x.o_f32, x.o_gather, n_el, s);
                try k.rank_sum.rankSum(s, x.o_gather, x.o_gather + w.rank * n_el * 4, w.world, w.rank, n_el, x.o_f32);
                try k.norms.rms(s, x.o_f32, .f32, l.post_attn_norm, x.r, .bf16, rows, c.hidden, cfg.post_norm_eps);
            } else {
                try p.project(l.o, x.y, x.o, rows);
                try tc.allReduceBf16(x.o, rows * c.hidden, s);
                try k.norms.rms(s, x.o, .bf16, l.post_attn_norm, x.r, .bf16, rows, c.hidden, cfg.post_norm_eps);
            }
        } else {
            try p.project(l.o, x.y, x.o, rows);
            try k.norms.rms(s, x.o, .bf16, l.post_attn_norm, x.r, .bf16, rows, c.hidden, cfg.post_norm_eps);
        }
        try k.norms.addRmsH(s, x.r, x.h, l.pre_ffn_norm, .f32, x.h, x.x, null, rows, c.hidden, cfg.rms_norm_eps);

        // SwiGLU MLP + post-FFN centered RMSNorm (eps=1e-8) (2-way fused on NVFP4 decode) (+ TP AllReduce)
        try p.projectMany(&.{ l.mlp_gate, l.mlp_up }, x.x, &.{ mg, mu }, rows);
        try k.act.swiglu(s, mg, inter, mu, inter, x.y, null, rows, inter);
        if (m.tp_comm) |tc| {
            if (l.mlp_down == .nvfp4) {
                const n_el = rows * c.hidden;
                try p.projectF32(l.mlp_down, x.y, x.o_f32, rows);
                try tc.allGatherF32(x.o_f32, x.o_gather, n_el, s);
                try k.rank_sum.rankSum(s, x.o_gather, x.o_gather + w.rank * n_el * 4, w.world, w.rank, n_el, x.o_f32);
                try k.norms.rms(s, x.o_f32, .f32, l.post_ffn_norm, x.r, .bf16, rows, c.hidden, cfg.post_norm_eps);
            } else {
                try p.project(l.mlp_down, x.y, x.o, rows);
                try tc.allReduceBf16(x.o, rows * c.hidden, s);
                try k.norms.rms(s, x.o, .bf16, l.post_ffn_norm, x.r, .bf16, rows, c.hidden, cfg.post_norm_eps);
            }
        } else {
            try p.project(l.mlp_down, x.y, x.o, rows);
            try k.norms.rms(s, x.o, .bf16, l.post_ffn_norm, x.r, .bf16, rows, c.hidden, cfg.post_norm_eps);
        }
    }

    // Final residual add + standard RMSNorm (pre-scaled by output_multiplier)
    if (w.layers.len == 0) {
        try k.norms.rms(s, x.h, .bf16, w.final_norm_scaled, x.x, .bf16, rows, c.hidden, cfg.rms_norm_eps);
    } else {
        try k.norms.addRmsH(s, x.r, x.h, w.final_norm_scaled, .f32, x.h, x.x, null, rows, c.hidden, cfg.rms_norm_eps);
    }

    if (heads == 0) return;
    const hx = x.x + head0 * c.hidden * 2;
    if (m.tp_comm) |tc| {
        const vl = w.vocab_local;
        try k.linear().decode(s, w.head, .{ .x = hx, .part = x.part }, x.logits_loc, heads);
        try tc.allGatherBytes(x.logits_loc, x.logits_gather, heads * vl * 2, s);
        const chunk_bytes = vl * 2;
        const full_bytes = c.vocab * 2;
        for (0..w.world) |rk| {
            const cp: cuda.abi.Memcpy2D = .{
                .src = x.logits_gather + rk * heads * chunk_bytes,
                .src_pitch = chunk_bytes,
                .dst = x.logits + rk * chunk_bytes,
                .dst_pitch = full_bytes,
                .width = chunk_bytes,
                .height = heads,
            };
            try m.d.check(m.d.api.cuMemcpy2DAsync_v2(&cp, s.handle), "cuMemcpy2DAsync");
        }
    } else {
        try k.linear().decode(s, w.head, .{ .x = hx, .part = x.part }, x.logits, heads);
    }
    try k.act.softcap(s, x.logits, x.logits, heads, c.vocab, cfg.final_logit_softcapping);
}
