//! One dense forward: the engine's operators a recipe's layers call, and the pass from token ids to bf16 logits.
const std = @import("std");
const cuda = @import("cuda");
const env = @import("sys").environment;
const recipe = @import("recipe.zig");
const kern = @import("kernels.zig");
const mdl = @import("model.zig");

const Model = mdl.Model;
const Kernels = kern.Kernels;
const Stream = cuda.Stream;
const Weight = cuda.qmmf.Weight;
const tail: cuda.norms.Tail = .{ .round = true }; // the norms' torch points: bf16(w * bf16(h * inv))

/// Image rows over a chain's embedding: chain rows [row, row + rows) take `src` [rows, hidden] bf16.
pub const Inject = struct { row: usize, rows: usize, src: u64 };

/// A stream's rows in one forward: its slot, first position, tokens, and the image rows spliced over them.
pub const Chain = struct { slot: usize, p0: usize, tokens: []const u32, images: []const Inject = &.{} };

/// Step kinds cached by the dense decode CUDA graph cache.
pub const GraphKind = enum(u64) { decode = 1 };
/// Reusable decode step-graph cache for cuda_dense backends.
pub const GraphCache = cuda.step_graph.Cache(GraphKind, "cuda_dense");

/// Decode CUDA graphs on by default; TF_DENSE_DECODE_GRAPH=0 runs every decode step eagerly.
pub fn graphOn() bool {
    return env.read(bool, "TF_DENSE_DECODE_GRAPH", true) catch true;
}

/// Opt-in vectorized 16-stream MMA paged decode attention (TF_DENSE_FAST_ATTN=1); default 0 keeps bit-exact tokens.
pub fn fastAttnOn() bool {
    return env.read(bool, "TF_DENSE_FAST_ATTN", false) catch false;
}

fn useFastAttn(m: *const Model, prompt: bool) bool {
    return !prompt and fastAttnOn() and m.g.head_dim == 128 and m.g.group() <= 8;
}

fn decodeZ(m: *const Model, chains: []const Chain, rows: usize) usize {
    if (!useFastAttn(m, false)) return m.chunkBlocks();
    var max_limit: usize = 0;
    for (chains) |ch| max_limit = @max(max_limit, ch.p0 + ch.tokens.len);
    return m.fastSplitZ(rows, max_limit);
}

/// Target post-layer residual taps captured during forward into `[rows, layers.len, hidden]` bf16.
pub const FeatureTaps = struct { layers: []const u32, buf: u64 };

/// What a forward runs on: the model's state, the shared and the recipe's kernels, the weights, the CUDA stream.
pub fn Engine(comptime R: type) type {
    return struct { m: *const Model, k: *const Kernels, own: *const R.Kernels, w: *const R.Weights, s: Stream, taps: ?recipe.Tap = null, feature_taps: ?FeatureTaps = null, graphs: ?*GraphCache = null };
}

/// A forward's rows (a prompt chunk, or a round of windows) and the operators a recipe's layers call on them.
pub fn Pass(comptime R: type) type {
    return struct {
        const P = @This();
        m: *const Model,
        k: *const Kernels,
        own: *const R.Kernels,
        w: *const R.Weights,
        s: Stream,
        g: recipe.Geometry,
        chains: []const Chain,
        rows: usize,
        prompt: bool,
        taps: ?recipe.Tap = null, // a check's: the rows a recipe names (its projections'), none when served
        feature_taps: ?FeatureTaps = null, // a drafter's: target post-layer residuals copied into [rows, ntaps, H]

        /// Rows [rows, width] at `at` to the check's tap under `stage`; nothing without one.
        pub fn tap(p: *const P, stage: []const u8, at: u64, width: usize) !void {
            if (p.taps) |t| try t.at(t.ctx, stage, at, p.rows, width);
        }

        /// Copy post-layer residual `src` [rows, hidden] bf16 into its slot if `layer_idx` is tapped; no-op otherwise.
        pub fn tapLayer(p: *const P, layer_idx: usize, src: u64) !void {
            const ft = p.feature_taps orelse return;
            for (ft.layers, 0..) |target, slot| if (target == layer_idx) {
                const width = p.g.hidden * 2;
                const cp: cuda.abi.Memcpy2D = .{
                    .src = src,
                    .src_pitch = width,
                    .dst = ft.buf + slot * width,
                    .dst_pitch = ft.layers.len * width,
                    .width = width,
                    .height = p.rows,
                };
                try p.m.d.check(p.m.d.api.cuMemcpy2DAsync_v2(&cp, p.s.handle), "cuMemcpy2DAsync");
                return;
            };
        }

        fn part(p: *const P, w: Weight) !u64 {
            if (p.k.lane.partBytes(p.rows, w) > p.m.part_bytes) return error.LanePartTooSmall;
            return p.m.s.part;
        }

        /// out [rows, n] bf16 = x [rows, k] times `w`, fp32 sums rounded once.
        pub fn project(p: *const P, w: Weight, x: u64, out: u64) !void {
            try p.k.lane.matmul(p.s, x, w.k, p.rows, w, out, try p.part(w));
        }

        /// out [rows, n] fp32 = x [rows, k] times `w`: the sums a recipe's own kernel rounds.
        pub fn projectF32(p: *const P, w: Weight, x: u64, out: u64) !void {
            try p.k.lane.matmulF32(p.s, x, w.k, p.rows, w, out, try p.part(w));
        }

        /// out [rows, n] = bf16(x times `w` + b): the fp32 sums and the bias rounded once (vit.cu's bias).
        pub fn projectBias(p: *const P, w: Weight, b: u64, x: u64, out: u64) !void {
            if (w.n > p.m.acc_width) return error.AccTooNarrow;
            try p.projectF32(w, x, p.m.s.acc);
            try p.k.vit.bias(p.s, p.m.s.acc, b, out, p.rows, w.n);
        }

        /// h = bf16(h + r) (r null: as is), x = bf16(w * bf16(h * inv_rms)).
        pub fn norm(p: *const P, r: ?u64, w: u64) !void {
            const x = p.m.s;
            try p.k.norms.addRmsTail(p.s, x.h, r, w, x.h, x.x, null, p.rows, p.g.hidden, p.g.eps, tail);
        }

        /// out [rows, f] = bf16(bf16(silu(gate)) * up) from gate|up [rows, 2 f].
        pub fn siluMul(p: *const P, gu: u64, out: u64, f: usize) !void {
            try p.k.siluMul(p.s, gu, out, p.rows, f);
        }

        /// Layer `layer`'s keys and values (kv [rows, 2 kv width]) into the pages, then q's attention into out.
        pub fn attend(p: *const P, layer: usize, q: u64, kv: u64, out: u64) !void {
            if (layer >= p.g.layers) return error.BadLayer;
            const m = p.m;
            const x = m.s;
            const kc = m.cache(layer, false);
            const vc = m.cache(layer, true);
            const qw = p.g.qWidth();
            if (useFastAttn(m, p.prompt)) {
                const nz = decodeZ(m, p.chains, p.rows);
                std.debug.assert(nz <= m.partialSlots());
                var row0: usize = 0;
                var at: usize = 0;
                while (at < p.chains.len) : (at += kern.dense_max_segs) {
                    const group = p.chains[at..@min(p.chains.len, at + kern.dense_max_segs)];
                    var sg = std.mem.zeroes(kern.DenseAttnSegs);
                    var rows: usize = 0;
                    for (group, 0..) |ch, j| {
                        sg.kc[j] = kc;
                        sg.vc[j] = vc;
                        sg.meta[j] = x.meta + (at + j) * 4;
                        sg.pt[j] = m.tableOf(ch.slot);
                        sg.row0[j] = @intCast(rows);
                        rows += ch.tokens.len;
                    }
                    sg.ps = @intCast(m.pageElems());
                    sg.n = @intCast(group.len);
                    try p.k.denseKvWrite(p.s, sg, kv + row0 * 2 * p.g.kvWidth() * 2, rows);
                    try p.k.denseAttend(p.s, sg, q + row0 * qw * 2, x.po, x.pm, x.pl, out + row0 * qw * 2, x.xs + row0 * (qw / 64) * 4, rows, nz);
                    row0 += rows;
                }
                return;
            }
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
                    sg.pt[j] = m.tableOf(ch.slot);
                    sg.row0[j] = @intCast(rows);
                    rows += ch.tokens.len;
                }
                sg.ps = @intCast(m.pageElems());
                sg.n = @intCast(group.len);
                try p.k.kvWrite(p.s, sg, kv + row0 * 2 * p.g.kvWidth() * 2, rows);
                const qa = q + row0 * qw * 2;
                const oa = out + row0 * qw * 2;
                if (p.prompt) {
                    try p.k.prompt(p.s, qa, kc, vc, oa, group[0].p0, rows, m.tableOf(group[0].slot), m.pageElems());
                } else {
                    try p.k.attend(p.s, sg, qa, x.po, x.pm, x.pl, oa, x.xs + row0 * (qw / 64) * 4, rows, m.chunks(), m.chunkBlocks());
                }
                row0 += rows;
            }
        }
    };
}

/// A forward's rows, its chains, images and logits rows bounded; images only in a prompt chunk.
pub fn rowsOf(m: *const Model, chains: []const Chain, prompt: bool, head0: usize, heads: usize) !usize {
    var rows: usize = 0;
    for (chains) |ch| {
        if (ch.tokens.len == 0 or ch.slot >= m.slots or ch.p0 + ch.tokens.len > m.caps[ch.slot]) return error.BadChain;
        if (ch.images.len > 0 and !prompt) return error.BadWindow;
        for (ch.images) |im| if (im.rows == 0 or im.row >= ch.tokens.len or im.rows > ch.tokens.len - im.row) return error.BadChain;
        rows += ch.tokens.len;
    }
    if (rows > @as(usize, if (prompt) mdl.prompt_rows else mdl.round_rows) or (prompt and chains.len != 1)) return error.BadWindow;
    if (chains.len > mdl.round_rows or heads > mdl.round_rows or head0 + heads > rows) return error.BadWindow;
    return rows;
}

/// Each chain's image rows over the embedding rows `h` [rows, hidden] bf16: one device copy an inject, on `s`.
pub fn splice(d: *const cuda.Driver, s: Stream, h: u64, hidden: usize, chains: []const Chain) !void {
    var row0: usize = 0;
    for (chains) |ch| {
        for (ch.images) |im| try d.check(d.api.cuMemcpyDtoDAsync_v2(h + (row0 + im.row) * hidden * 2, im.src, im.rows * hidden * 2, s.handle), "cuMemcpyDtoDAsync");
        row0 += ch.tokens.len;
    }
}

/// Build the step-graph cache key for a decode pass over `chains`.
pub fn keyDecode(c: *GraphCache, gpa: std.mem.Allocator, m: *const Model, chains: []const Chain, rows: usize, head0: usize, heads: usize, z: usize) !void {
    try c.begin(gpa, .decode);
    try c.word(@intCast(rows));
    try c.word(@intCast(head0));
    try c.word(@intCast(heads));
    try c.word(m.arena);
    try c.word(m.table);
    try c.word(m.s.ids);
    try c.word(m.s.logits);
    try c.word(m.s.part);
    try c.word(@intCast(m.part_bytes));
    try c.word(m.s.po);
    try c.word(m.s.pm);
    try c.word(m.s.pl);
    try c.word(@intCast(m.chunks()));
    try c.word(@intCast(z));
    try c.word(@intCast(chains.len));
    for (chains) |ch| {
        try c.word(@intCast(ch.slot));
        try c.word(@intCast(ch.tokens.len));
    }
}

/// Append feature-tap buffer pointer and exact tapped layer indices to the step-graph key.
pub fn keyFeatureTaps(c: *GraphCache, taps: ?FeatureTaps) !void {
    try c.word(if (taps) |ft| ft.buf else 0);
    try c.word(if (taps) |ft| @as(u64, ft.layers.len) else 0);
    if (taps) |ft| for (ft.layers) |layer_idx| try c.word(layer_idx);
}

fn runBody(comptime R: type, e: Engine(R), chains: []const Chain, rows: usize, prompt: bool, head0: usize, heads: usize) !void {
    const m = e.m;
    const p: Pass(R) = .{ .m = m, .k = e.k, .own = e.own, .w = e.w, .s = e.s, .g = m.g, .chains = chains, .rows = rows, .prompt = prompt, .taps = e.taps, .feature_taps = e.feature_taps };
    try R.embed(&p);
    try splice(m.d, e.s, m.s.h, m.g.hidden, chains);
    for (0..m.g.layers) |i| try R.layer(&p, i);
    try R.final(&p);
    if (heads == 0) return;
    if (@hasDecl(R, "projectHead")) {
        try R.projectHead(&p, head0, heads);
        return;
    }
    const head: Weight = R.head(e.w);
    const x = m.s.x + head0 * m.g.hidden * 2;
    if (e.k.lane.partBytes(heads, head) > m.part_bytes) return error.LanePartTooSmall;
    try e.k.lane.matmul(e.s, x, m.g.hidden, heads, head, m.s.logits, m.s.part);
}

/// Every chain's rows (a prompt chunk, or windows): the recipe's layers, then logits rows [head0, head0 + heads).
pub fn forward(comptime R: type, e: Engine(R), chains: []const Chain, prompt: bool, head0: usize, heads: usize) !void {
    const m = e.m;
    const rows = try rowsOf(m, chains, prompt, head0, heads);
    if (!prompt and e.taps == null and rows <= 64 and graphOn()) {
        if (e.graphs) |gc| {
            try keyDecode(gc, m.gpa, m, chains, rows, head0, heads, decodeZ(m, chains, rows));
            try keyFeatureTaps(gc, e.feature_taps);
            const Step = struct {
                e: Engine(R),
                chains: []const Chain,
                rows: usize,
                head0: usize,
                heads: usize,
                pub fn prepare(st: @This()) !void {
                    try upload(st.e.m, st.e.s, st.chains, st.rows);
                }
                pub fn body(st: @This()) !void {
                    try runBody(R, st.e, st.chains, st.rows, false, st.head0, st.heads);
                }
            };
            if (try gc.run(e.s, Step{ .e = e, .chains = chains, .rows = rows, .head0 = head0, .heads = heads })) return;
        }
    }
    try upload(m, e.s, chains, rows);
    try runBody(R, e, chains, rows, prompt, head0, heads);
}

fn put(m: *const Model, s: Stream, dst: u64, bytes: []const u8) !void {
    try mdl.put(m.d, s, dst, bytes);
}

/// Tokens and positions a row, each chain's first position, staged for the launches.
fn upload(m: *const Model, s: Stream, chains: []const Chain, rows: usize) !void {
    const ids = try m.gpa.alloc(i32, 2 * rows + chains.len);
    defer m.gpa.free(ids);
    var at: usize = 0;
    for (chains, 0..) |ch, j| {
        for (ch.tokens, 0..) |t, i| {
            ids[at + i] = @intCast(t);
            ids[rows + at + i] = @intCast(ch.p0 + i);
        }
        ids[2 * rows + j] = @intCast(ch.p0);
        at += ch.tokens.len;
    }
    const x = m.s;
    try put(m, s, x.ids, std.mem.sliceAsBytes(ids[0..rows]));
    try put(m, s, x.pos, std.mem.sliceAsBytes(ids[rows .. 2 * rows]));
    try put(m, s, x.meta, std.mem.sliceAsBytes(ids[2 * rows ..]));
}

test "decode step-graph key distinguishes slot, row counts, heads and z while ignoring token ids and p0" {
    const t = std.testing;
    var m: Model = .{ .gpa = t.allocator, .d = undefined, .g = .{ .hidden = 128, .layers = 1, .heads = 4, .kv_heads = 2, .head_dim = 64, .vocab = 16, .eps = 1e-5, .context = 2048, .acc = 128, .wide = 256, .mid = 128 }, .context = 2048, .acc_width = 128, .part_bytes = 0, .arena = 0x1000, .table = 0x2000 };
    m.s = std.mem.zeroes(mdl.Scratch);
    m.s.ids = 0x3000;
    m.s.logits = 0x4000;
    var gc: GraphCache = .{};
    defer gc.clear();
    const tok_a = [_]u32{1};
    const tok_b = [_]u32{99};
    try keyDecode(&gc, t.allocator, &m, &.{.{ .slot = 0, .p0 = 10, .tokens = &tok_a }}, 1, 0, 1, 16);
    const k0 = try t.allocator.dupe(u64, gc.words.items);
    defer t.allocator.free(k0);
    // Changing token id and p0 keeps the exact same graph key (staged via prepare())
    try keyDecode(&gc, t.allocator, &m, &.{.{ .slot = 0, .p0 = 512, .tokens = &tok_b }}, 1, 0, 1, 16);
    try t.expectEqualSlices(u64, k0, gc.words.items);
    // Changing slot or z must produce a distinct key
    try keyDecode(&gc, t.allocator, &m, &.{.{ .slot = 1, .p0 = 512, .tokens = &tok_b }}, 1, 0, 1, 16);
    try t.expect(!std.mem.eql(u64, k0, gc.words.items));
    try keyDecode(&gc, t.allocator, &m, &.{.{ .slot = 0, .p0 = 512, .tokens = &tok_b }}, 1, 0, 1, 32);
    try t.expect(!std.mem.eql(u64, k0, gc.words.items));
    // Reallocated part scratch or different tapped layers must produce a distinct key
    m.s.part = 0x9000;
    try keyDecode(&gc, t.allocator, &m, &.{.{ .slot = 0, .p0 = 512, .tokens = &tok_b }}, 1, 0, 1, 16);
    try t.expect(!std.mem.eql(u64, k0, gc.words.items));
    try keyFeatureTaps(&gc, .{ .layers = &.{ 1, 4 }, .buf = 0x5000 });
    const kf0 = try t.allocator.dupe(u64, gc.words.items);
    defer t.allocator.free(kf0);
    try keyDecode(&gc, t.allocator, &m, &.{.{ .slot = 0, .p0 = 512, .tokens = &tok_b }}, 1, 0, 1, 16);
    try keyFeatureTaps(&gc, .{ .layers = &.{ 2, 4 }, .buf = 0x5000 });
    try t.expect(!std.mem.eql(u64, kf0, gc.words.items));
    // Context-length-driven fastSplitZ transition (e.g. 2048 -> 2049) changes nz and forces a distinct graph key.
    const z_short = m.fastSplitZ(1, 2048);
    const z_long = m.fastSplitZ(1, 2049);
    try t.expect(z_short != z_long);
    try keyDecode(&gc, t.allocator, &m, &.{.{ .slot = 0, .p0 = 2047, .tokens = &tok_a }}, 1, 0, 1, z_short);
    const kz0 = try t.allocator.dupe(u64, gc.words.items);
    defer t.allocator.free(kz0);
    try keyDecode(&gc, t.allocator, &m, &.{.{ .slot = 0, .p0 = 2048, .tokens = &tok_a }}, 1, 0, 1, z_long);
    try t.expect(!std.mem.eql(u64, kz0, gc.words.items));
    // Batched rows transition at fixed context (2048): rows and fastSplitZ cap both force distinct keys.
    var m8 = m;
    m8.g.kv_heads = 8;
    const z_r1 = m8.fastSplitZ(1, 2048);
    const z_r2 = m8.fastSplitZ(2, 2048);
    const z_r8 = m8.fastSplitZ(8, 2048);
    try t.expectEqual(@as(usize, 16), z_r1);
    try t.expectEqual(@as(usize, 16), z_r2);
    try t.expectEqual(@as(usize, 8), z_r8);
    const chains8 = [_]Chain{
        .{ .slot = 0, .p0 = 2047, .tokens = &tok_a },
        .{ .slot = 1, .p0 = 2047, .tokens = &tok_a },
        .{ .slot = 2, .p0 = 2047, .tokens = &tok_a },
        .{ .slot = 3, .p0 = 2047, .tokens = &tok_a },
        .{ .slot = 4, .p0 = 2047, .tokens = &tok_a },
        .{ .slot = 5, .p0 = 2047, .tokens = &tok_a },
        .{ .slot = 6, .p0 = 2047, .tokens = &tok_a },
        .{ .slot = 7, .p0 = 2047, .tokens = &tok_a },
    };
    try keyDecode(&gc, t.allocator, &m8, chains8[0..1], 1, 0, 1, z_r1);
    const kr1 = try t.allocator.dupe(u64, gc.words.items);
    defer t.allocator.free(kr1);
    try keyDecode(&gc, t.allocator, &m8, chains8[0..2], 2, 0, 2, z_r2);
    try t.expect(!std.mem.eql(u64, kr1, gc.words.items));
    try keyDecode(&gc, t.allocator, &m8, &chains8, 8, 0, 8, z_r8);
    try t.expect(!std.mem.eql(u64, kr1, gc.words.items));
}
