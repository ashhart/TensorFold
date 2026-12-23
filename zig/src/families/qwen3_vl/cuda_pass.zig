//! Qwen3-VL text forward: 3D mRoPE, QK-norm, DeepStack layers 0..2, paged GQA, CUDA decode graphs.
const std = @import("std");
const cuda = @import("cuda");
const dense = @import("cuda_dense");
const kern = @import("cuda_kernels.zig");
const mdl = @import("cuda_model.zig");
const wt = @import("cuda_weights.zig");

const Kernels = dense.kernels.Kernels;
const GraphCache = dense.pass.GraphCache;
const Stream = cuda.Stream;
const Inject = dense.pass.Inject;
const AttnSegs = dense.kernels.AttnSegs;
const max_segs = dense.kernels.max_segs;
const Weight = cuda.qmmf.Weight;

pub const Chain = struct {
    slot: usize,
    p0: usize,
    delta: i32 = 0,
    tokens: []const u32,
    images: []const Inject = &.{},
    pos3: ?[3][]const i32 = null,
    src: ?[]const i32 = null,
    deep: [3]u64 = @splat(0),
};

pub const Engine = struct {
    m: *const mdl.Model,
    k: *const Kernels,
    own: *const kern.Kernels,
    w: *const wt.Weights,
    s: Stream,
    graphs: ?*GraphCache = null,
};

fn validate(m: *const dense.model.Model, chains: []const Chain, prompt: bool, head0: usize, heads: usize) !usize {
    var rows: usize = 0;
    for (chains) |ch| {
        if (ch.tokens.len == 0 or ch.slot >= m.slots or ch.p0 + ch.tokens.len > m.caps[ch.slot])
            return error.BadChain;
        for (ch.tokens) |t| if (t >= m.g.vocab) return error.TokenOutsideVocabulary;
        if (!prompt and (ch.images.len > 0 or ch.pos3 != null or ch.src != null))
            return error.BadWindow;
        for (ch.images) |im| {
            if (im.rows == 0 or im.row >= ch.tokens.len or im.rows > ch.tokens.len - im.row)
                return error.BadChain;
        }
        rows += ch.tokens.len;
    }
    const max_rows: usize = if (prompt) mdl.prompt_rows else mdl.round_rows;
    if (rows > max_rows or (prompt and chains.len != 1)) return error.BadWindow;
    if (chains.len > mdl.round_rows or heads > mdl.round_rows or head0 + heads > rows)
        return error.BadWindow;
    return rows;
}

fn matmul(k: *const Kernels, s: Stream, m: *const dense.model.Model, w: Weight, x: u64, out: u64, rows: usize) !void {
    if (k.lane.partBytes(rows, w) > m.part_bytes) return error.LanePartTooSmall;
    try k.lane.matmul(s, x, w.k, rows, w, out, m.s.part);
}

fn attend(k: *const Kernels, m: *const dense.model.Model, s: Stream, chains: []const Chain, layer: usize, q: u64, kv: u64, out: u64, prompt: bool) !void {
    const x = m.s;
    const kc = m.cache(layer, false);
    const vc = m.cache(layer, true);
    const qw = m.g.qWidth();
    const kvw = m.g.kvWidth();
    var row0: usize = 0;
    var at: usize = 0;
    while (at < chains.len) : (at += max_segs) {
        const group = chains[at..@min(chains.len, at + max_segs)];
        var sg = std.mem.zeroes(AttnSegs);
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
        try k.kvWrite(s, sg, kv + row0 * 2 * kvw * 2, rows);
        const qa = q + row0 * qw * 2;
        const oa = out + row0 * qw * 2;
        if (prompt) {
            try k.prompt(s, qa, kc, vc, oa, group[0].p0, rows, m.tableOf(group[0].slot), m.pageElems());
        } else {
            try k.attend(s, sg, qa, x.po, x.pm, x.pl, oa, x.xs + row0 * (qw / 64) * 4, rows, m.chunks(), m.chunkBlocks());
        }
        row0 += rows;
    }
}

fn spliceImages(d: *const cuda.Driver, s: Stream, h: u64, hidden: usize, chains: []const Chain) !void {
    var row0: usize = 0;
    for (chains) |ch| {
        for (ch.images) |im| {
            const dst = h + (row0 + im.row) * hidden * 2;
            try d.check(d.api.cuMemcpyDtoDAsync_v2(dst, im.src, im.rows * hidden * 2, s.handle), "cuMemcpyDtoDAsync");
        }
        row0 += ch.tokens.len;
    }
}

fn runBody(e: Engine, chains: []const Chain, rows: usize, prompt: bool, head0: usize, heads: usize) !void {
    const m = &e.m.base;
    const x = m.s;
    const k = e.k;
    const s = e.s;
    const w = e.w;
    const g = m.g;
    const H = g.hidden;

    try k.embed.bf16(s, x.ids, w.embed, x.h, rows, H);
    try spliceImages(m.d, s, x.h, H, chains);

    const pos3_dev: u64 = if (prompt and chains[0].pos3 != null) e.m.pos3.ptr else 0;
    const src_dev: u64 = if (prompt and chains[0].src != null) e.m.src.ptr else 0;
    const pos_stride: usize = if (pos3_dev != 0) rows else 0;

    var pending_r = false;
    for (w.layers, 0..) |ly, i| {
        try k.norms.addRmsTail(s, x.h, if (pending_r) x.r else null, ly.ln1, x.h, x.x, null, rows, H, g.eps, .{ .round = true });
        try matmul(k, s, m, ly.qkv, x.x, x.wide, rows);
        try e.own.qkMrope(s, x.wide, ly.q_norm, ly.k_norm, m.inv, x.pos, pos3_dev, pos_stride, 0, x.q, x.kv, rows);
        try attend(k, m, s, chains, i, x.q, x.kv, x.y, prompt);
        try matmul(k, s, m, ly.o, x.y, x.r, rows);
        try k.norms.addRmsTail(s, x.h, x.r, ly.ln2, x.h, x.x, null, rows, H, g.eps, .{ .round = true });
        try matmul(k, s, m, ly.gate_up, x.x, x.wide, rows);
        try k.siluMul(s, x.wide, x.y, rows, g.mid);
        try matmul(k, s, m, ly.down, x.y, x.r, rows);

        if (prompt and i < 3 and chains[0].deep[i] != 0 and src_dev != 0) {
            try e.own.deepstackAdd(s, x.h, x.r, chains[0].deep[i], src_dev, 0, rows, rows);
            pending_r = false;
        } else {
            pending_r = true;
        }
    }

    try k.norms.addRmsTail(s, x.h, if (pending_r) x.r else null, w.norm, x.h, x.x, null, rows, H, g.eps, .{ .round = true });
    if (heads == 0) return;
    try matmul(k, s, m, w.head, x.x + head0 * H * 2, x.logits, heads);
}

fn upload(qm: *const mdl.Model, s: Stream, chains: []const Chain, rows: usize, prompt: bool) !void {
    const m = &qm.base;
    const ids = try m.gpa.alloc(i32, 2 * rows + chains.len);
    defer m.gpa.free(ids);
    var at: usize = 0;
    for (chains, 0..) |ch, j| {
        for (ch.tokens, 0..) |t, i| {
            ids[at + i] = @intCast(t);
            ids[rows + at + i] = @intCast(@as(i64, @intCast(ch.p0 + i)) + ch.delta);
        }
        ids[2 * rows + j] = @intCast(ch.p0);
        at += ch.tokens.len;
    }
    const x = m.s;
    try dense.model.put(m.d, s, x.ids, std.mem.sliceAsBytes(ids[0..rows]));
    try dense.model.put(m.d, s, x.pos, std.mem.sliceAsBytes(ids[rows .. 2 * rows]));
    try dense.model.put(m.d, s, x.meta, std.mem.sliceAsBytes(ids[2 * rows ..]));

    if (prompt and chains[0].pos3 != null) {
        const p3 = chains[0].pos3.?;
        const tmp = try m.gpa.alloc(i32, 3 * rows);
        defer m.gpa.free(tmp);
        for (0..3) |ax| {
            @memcpy(tmp[ax * rows ..][0..rows], p3[ax]);
        }
        try dense.model.put(m.d, s, qm.pos3.ptr, std.mem.sliceAsBytes(tmp));
    }
    if (prompt and chains[0].src != null) {
        try dense.model.put(m.d, s, qm.src.ptr, std.mem.sliceAsBytes(chains[0].src.?));
    }
}

fn keyDecodeChains(c: *GraphCache, gpa: std.mem.Allocator, qm: *const mdl.Model, chains: []const Chain, rows: usize, head0: usize, heads: usize) !void {
    const m = &qm.base;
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
    try c.word(@intCast(m.chunkBlocks()));
    try c.word(@intCast(chains.len));
    for (chains) |ch| {
        try c.word(@intCast(ch.slot));
        try c.word(@intCast(ch.tokens.len));
    }
}

/// Execute Qwen3-VL prefill or batched decode forward pass, capturing decode graphs when enabled.
pub fn forward(e: Engine, chains: []const Chain, prompt: bool, head0: usize, heads: usize) !void {
    const m = &e.m.base;
    const rows = try validate(m, chains, prompt, head0, heads);
    if (!prompt and rows <= 64 and dense.pass.graphOn()) {
        if (e.graphs) |gc| {
            try keyDecodeChains(gc, m.gpa, e.m, chains, rows, head0, heads);
            const Step = struct {
                e: Engine,
                chains: []const Chain,
                rows: usize,
                head0: usize,
                heads: usize,
                pub fn prepare(st: @This()) !void {
                    try upload(st.e.m, st.e.s, st.chains, st.rows, false);
                }
                pub fn body(st: @This()) !void {
                    try runBody(st.e, st.chains, st.rows, false, st.head0, st.heads);
                }
            };
            if (try gc.run(e.s, Step{ .e = e, .chains = chains, .rows = rows, .head0 = head0, .heads = heads })) return;
        }
    }
    try upload(e.m, e.s, chains, rows, prompt);
    try runBody(e, chains, rows, prompt, head0, heads);
}
