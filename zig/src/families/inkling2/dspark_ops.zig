//! The DSpark drafter's kernels (inkling2/dspark.cu): tap mix, norms, q/k prep, block attention, the Markov head.
const std = @import("std");
const cuda = @import("cuda");

/// Keys a block attention chunk covers (absolute positions, so a row's bits never depend on the call).
pub const chunk = 1024;
/// Query rows x query heads of one key head a block attention call holds at most (dspark.cu's kMaxQ).
pub const max_q = 48;
/// The Markov rank the head's kernels hold (dspark.cu's 256-wide fold rows and rnn's shared rows).
pub const rank = 256;
/// The attention head width dspark.cu's kD fixes.
pub const head_dim = 128;
/// Rows a block drafts at most (dspark.cu's kMaxRows).
pub const max_rows = 8;

/// A draft head these kernels would run wrong is refused: any other Markov rank or head_dim, or a longer block.
pub fn checkHead(markov_rank: usize, dim: usize, block: usize) !void {
    if (markov_rank != rank or dim != head_dim or block == 0 or block > max_rows) return error.Inkling2DraftShape;
}

/// dspark.cu's QkArgs, field for field.
pub const QkArgs = extern struct {
    x: u64,
    qw: u64,
    kw: u64,
    q: u64,
    kc: u64,
    vc: u64,
    ld: i64,
    hq: i32,
    hk: i32,
    ring: i32,
    pos0: i32,
    eps: f32,
    theta: f32,
    phase_words: u64 = 0,
};

/// dspark.cu's AttnArgs, field for field.
pub const AttnArgs = extern struct {
    q: u64,
    kc: u64,
    vc: u64,
    po: u64,
    pml: u64,
    T: i32,
    hq: i32,
    hk: i32,
    ring: i32,
    lo: i32,
    hi: i32,
    c0: i32,
    scale: f32,
};

pub const Kernels = struct {
    mod: cuda.Module,
    /// act_rows: the SiLU is core's tf_swiglu_rows in torch's form
    rows: cuda.Module,
    mix: cuda.Function,
    addnorm: cuda.Function,
    qk: cuda.Function,
    attn: cuda.Function,
    merge: cuda.Function,
    silu: cuda.Function,
    ctx: cuda.Function,
    rnn: cuda.Function,
    vocab: cuda.Function,
    pick: cuda.Function,
    vocab_rows: cuda.Function,
    pick_rows: cuda.Function,
    many: Many,
    mini_tap: cuda.Function,
    mini_hidden: cuda.Function,

    pub fn load(d: *const cuda.Driver) !Kernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(d, cuda.kernels.inkling2_dspark);
        errdefer mod.unload();
        var rows = try cuda.Module.load(d, cuda.kernels.act_rows);
        errdefer rows.unload();
        return .{
            .mod = mod,
            .rows = rows,
            .mix = try mod.function("tf_ink2_dsp_mix"),
            .addnorm = try mod.function("tf_ink2_dsp_addnorm"),
            .qk = try mod.function("tf_ink2_dsp_qk"),
            .attn = try mod.function("tf_ink2_dsp_attn"),
            .merge = try mod.function("tf_ink2_dsp_merge"),
            .silu = try rows.function("tf_swiglu_rows_expf"),
            .ctx = try mod.function("tf_ink2_dsp_ctx"),
            .rnn = try mod.function("tf_ink2_dsp_rnn"),
            .vocab = try mod.function("tf_ink2_dsp_vocab"),
            .pick = try mod.function("tf_ink2_dsp_pick_merge"),
            .vocab_rows = try mod.function("tf_ink2_dsp_vocab_rows"),
            .pick_rows = try mod.function("tf_ink2_dsp_pick_rows"),
            .mini_tap = try mod.function("tf_ink2_mini_tap"),
            .mini_hidden = try mod.function("tf_ink2_mini_hidden"),
            .many = .{
                .qk = try mod.function("tf_ink2_dsp_qk_many"),
                .attn = try mod.function("tf_ink2_dsp_attn_many"),
                .merge = try mod.function("tf_ink2_dsp_merge_many"),
                .ctx = try mod.function("tf_ink2_dsp_ctx_many"),
                .rnn = try mod.function("tf_ink2_dsp_rnn_many"),
                .pick = try mod.function("tf_ink2_dsp_pick_many"),
            },
        };
    }

    pub fn unload(k: *Kernels) void {
        k.rows.unload();
        k.mod.unload();
        k.* = undefined;
    }
};

fn int(x: anytype) i32 {
    return @intCast(x);
}

fn go(f: cuda.Function, s: cuda.Stream, grid: cuda.Dim3, threads: u32, a: *cuda.Args) !void {
    try cuda.launch.launch(f, .{ .grid = grid, .block = .{ .x = threads } }, s, a);
}

/// out bf16 [rows][c] = RMSNorm(alpha . taps[row]) * w; taps bf16 [rows][n][c], alpha fp32 [n].
pub fn mix(k: *const Kernels, s: cuda.Stream, taps: u64, alpha: u64, w: u64, out: u64, rows: usize, n: usize, c: usize, eps: f32) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ taps, alpha, w, out }) |v| a.add(v);
    a.add(int(n));
    a.add(int(c));
    a.add(eps);
    try go(k.mix, s, .{ .x = @intCast(rows) }, 512, &a);
}

/// resid += `nparts` fp32 partials (`stride` elements apart, rank order); out = RMSNorm(resid) * w, both bf16.
pub fn addNorm(k: *const Kernels, s: cuda.Stream, resid: u64, parts: u64, nparts: usize, stride: usize, w: u64, out: u64, rows: usize, c: usize, eps: f32) !void {
    var a: cuda.Args = .{};
    a.add(resid);
    a.add(parts);
    a.add(int(nparts));
    a.add(@as(i64, @intCast(stride)));
    a.add(w);
    a.add(out);
    a.add(int(c));
    a.add(eps);
    try go(k.addnorm, s, .{ .x = @intCast(rows) }, 512, &a);
}

/// The q/k launch's refusals: a negative head count, no key head, no ring, or rows narrower than their heads.
pub fn checkQk(q: QkArgs) !void {
    if (q.hq < 0 or q.hk <= 0 or q.ring <= 0 or q.ld < (q.hq + 2 * q.hk) * head_dim) return error.Inkling2DraftShape;
}

pub fn qk(k: *const Kernels, s: cuda.Stream, q: QkArgs, rows: usize) !void {
    try checkQk(q);
    var a: cuda.Args = .{};
    a.add(q);
    try go(k.qk, s, .{ .x = @intCast(rows), .y = @intCast(q.hq + q.hk) }, 64, &a);
}

/// Chunks a block's keys [lo, hi] span.
pub fn chunks(lo: usize, hi: usize) usize {
    return hi / chunk - lo / chunk + 1;
}

/// Block attention over keys [a.lo, a.hi], then the chunks merged into `out` bf16 [T][hq][128].
pub fn attend(k: *const Kernels, s: cuda.Stream, at: AttnArgs, out: u64) !void {
    const lo: usize = @intCast(at.lo);
    const hi: usize = @intCast(at.hi);
    if (lo > hi or at.T * @divExact(at.hq, at.hk) > max_q) return error.Inkling2DraftShape;
    if (at.ring <= 0 or hi - lo >= @as(usize, @intCast(at.ring))) return error.Inkling2DraftShape; // keys would alias
    var x = at;
    x.c0 = int(lo / chunk);
    const n = chunks(lo, hi);
    var a: cuda.Args = .{};
    a.add(x);
    try go(k.attn, s, .{ .x = @intCast(n), .y = @intCast(at.hk) }, 256, &a);
    var m: cuda.Args = .{};
    m.add(at.po);
    m.add(at.pml);
    m.add(int(n));
    m.add(at.T * at.hq);
    m.add(out);
    try go(k.merge, s, .{ .x = @intCast(at.T * at.hq) }, 128, &m);
}

/// gu bf16 [rows][2 * inter] (gates, then ups) to bf16(silu(gate) * up) by core's tf_swiglu_rows_expf.
pub fn silu(k: *const Kernels, s: cuda.Stream, gu: u64, out: u64, rows: usize, inter: usize) !void {
    if (inter % 64 != 0) return error.Inkling2DraftShape;
    var a: cuda.Args = .{};
    a.add(gu);
    a.add(@as(i64, @intCast(2 * inter)));
    a.add(gu + 2 * inter);
    a.add(@as(i64, @intCast(2 * inter)));
    a.add(out);
    a.add(@as(u64, 0));
    a.add(int(inter));
    try go(k.silu, s, .{ .x = @intCast(rows), .y = @intCast((inter / 8 + 255) / 256) }, 256, &a);
}

/// The Markov head's context rows: fp32 [rows][3r] from the hidden rows and f_rnn.
pub fn ctx(k: *const Kernels, s: cuda.Stream, hidden: u64, frnn: u64, w: u64, bias: u64, out: u64, rows: usize, c: usize, r: usize) !void {
    if (rows > max_rows or r != rank) return error.Inkling2DraftShape;
    var a: cuda.Args = .{};
    for ([_]u64{ hidden, frnn, w, bias, out }) |v| a.add(v);
    for ([_]i32{ int(rows), int(c), int(r) }) |v| a.add(v);
    try go(k.ctx, s, .{ .x = @intCast((3 * r + 7) / 8) }, 256, &a);
}

/// One recurrence step from walk[j]: the state in place and the step's latent.
pub fn rnn(k: *const Kernels, s: cuda.Stream, cx: u64, w: u64, w1: u64, walk: u64, j: usize, state: u64, latent: u64, r: usize, c: usize) !void {
    if (r != rank) return error.Inkling2DraftShape;
    var a: cuda.Args = .{};
    for ([_]u64{ cx, w, w1, walk }) |v| a.add(v);
    a.add(int(j));
    a.add(state);
    a.add(latent);
    a.add(int(r));
    a.add(int(c));
    try go(k.rnn, s, .{ .x = 1 }, @intCast(r), &a);
}

pub fn vocab(k: *const Kernels, s: cuda.Stream, base: u64, latent: u64, fold: u64, fbias: u64, cap: f32, valid: usize, nv: usize, out: u64) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ base, latent, fold, fbias }) |v| a.add(v);
    a.add(cap);
    a.add(int(valid));
    a.add(int(nv));
    a.add(out);
    try go(k.vocab, s, .{ .x = @intCast((nv + 7) / 8) }, 256, &a);
}

/// Every rank's (value, id), 16 bytes a rank, into walk[j + 1]: one warp, as MiniMax M3 launches the shared merge.
pub fn pick(k: *const Kernels, s: cuda.Stream, picks: u64, world: usize, walk: u64, j: usize) !void {
    var a: cuda.Args = .{};
    a.add(picks);
    a.add(int(world));
    a.add(int(16));
    a.add(walk);
    a.add(int(j));
    try go(k.pick, s, .{ .x = 1 }, 32, &a);
}

pub fn vocabRows(k: *const Kernels, s: cuda.Stream, base: u64, base_ld: usize, latent: u64, fold: u64, fbias: u64, cap: f32, valid: usize, nv: usize, rows: usize, out: u64) !void {
    var a: cuda.Args = .{};
    a.add(base);
    a.add(@as(i64, @intCast(base_ld)));
    for ([_]u64{ latent, fold, fbias }) |v| a.add(v);
    a.add(cap);
    a.add(int(valid));
    a.add(int(nv));
    a.add(int(rows));
    a.add(out);
    try go(k.vocab_rows, s, .{ .x = @intCast((nv + 7) / 8) }, 256, &a);
}

/// Every stream's best pick across ranks (rank q's row r at (q * rows + r) * 16 bytes) into its walk, a block a stream.
pub fn pickRows(k: *const Kernels, s: cuda.Stream, picks: u64, world: usize, rows: usize, walk: u64, t: usize, j: usize) !void {
    var a: cuda.Args = .{};
    a.add(picks);
    for ([_]usize{ world, rows }) |v| a.add(int(v));
    a.add(walk);
    for ([_]usize{ t, j }) |v| a.add(int(v));
    try go(k.pick_rows, s, .{ .x = @intCast(rows) }, 32, &a);
}

/// The batched pass's kernels (dspark_many.cuh): every stream of a pass in one launch.
pub const Many = struct {
    qk: cuda.Function,
    attn: cuda.Function,
    merge: cuda.Function,
    ctx: cuda.Function,
    rnn: cuda.Function,
    pick: cuda.Function,
};

/// dspark_many.cuh's DspStream, field for field: a stream's caches by layer, f_rnn, anchor, keys, race.
pub const Stream = extern struct {
    kc: [8]u64 = @splat(0),
    vc: [8]u64 = @splat(0),
    frnn: u64 = 0,
    seed: u64 = 0,
    p: i32 = 0,
    race: i32 = 0,
    inv_t: f32 = 0,
    lo: [8]i32 = @splat(0),
    pad: i32 = 0,
};

/// A stream table on the device and the host copy it was uploaded from, which the launchers check.
pub const Table = struct { dev: u64, host: []const Stream };

/// The rows of a batched q/k launch: (stream, position) pairs on the device and on the host.
pub const Rows = struct { dev: u64, host: []const [2]i32 };

/// A batched q/k launch keeps the one-stream refusals, and each row names a stream with caches at `layer`.
pub fn checkQkMany(q: QkArgs, tab: []const Stream, at: []const [2]i32, layer: usize) !void {
    try checkQk(q);
    if (layer >= 8 or at.len == 0) return error.Inkling2DraftShape;
    for (at) |r| {
        if (r[0] < 0 or r[0] >= tab.len or r[1] < 0) return error.Inkling2DraftShape;
        const st = tab[@intCast(r[0])];
        if (st.kc[layer] == 0 or st.vc[layer] == 0) return error.Inkling2DraftShape;
    }
}

/// Each stream's window [lo, p + T - 1] fits the ring and `maxc` chunks; the partials hold `cap` chunks in all.
pub fn checkAttendMany(at: AttnArgs, tab: []const Stream, layer: usize, maxc: usize, cap: usize) !void {
    if (at.T <= 0 or at.hk <= 0 or at.hq <= 0 or @rem(at.hq, at.hk) != 0) return error.Inkling2DraftShape;
    if (at.T * @divExact(at.hq, at.hk) > max_q or at.ring <= 0) return error.Inkling2DraftShape;
    if (layer >= 8 or tab.len == 0 or maxc == 0 or tab.len * maxc > cap) return error.Inkling2DraftShape;
    for (tab) |st| {
        const lo = st.lo[layer];
        const hi = @as(i64, st.p) + at.T - 1;
        if (st.p < 0 or lo < 0 or lo > hi or hi - lo >= at.ring) return error.Inkling2DraftShape; // keys would alias
        if (chunks(@intCast(lo), @intCast(hi)) > maxc or st.kc[layer] == 0 or st.vc[layer] == 0) return error.Inkling2DraftShape;
    }
}

/// q/k prep over several streams' rows: row r is stream at[r][0] at position at[r][1] (QkArgs' kc, vc, pos0 unused).
pub fn qkMany(k: *const Kernels, s: cuda.Stream, q: QkArgs, tab: Table, at: Rows, layer: usize) !void {
    try checkQkMany(q, tab.host, at.host, layer);
    var a: cuda.Args = .{};
    a.add(q);
    a.add(tab.dev);
    a.add(at.dev);
    a.add(int(layer));
    try go(k.many.qk, s, .{ .x = @intCast(at.host.len), .y = @intCast(q.hq + q.hk) }, 64, &a);
}

/// Every stream's block attention (at most `maxc` chunks each), then its merge into `out` [n][T][hq][128].
pub fn attendMany(k: *const Kernels, s: cuda.Stream, at: AttnArgs, tab: Table, layer: usize, maxc: usize, cap: usize, out: u64) !void {
    try checkAttendMany(at, tab.host, layer, maxc, cap);
    const n = tab.host.len;
    var a: cuda.Args = .{};
    a.add(at);
    a.add(tab.dev);
    a.add(int(layer));
    a.add(int(maxc));
    try go(k.many.attn, s, .{ .x = @intCast(maxc), .y = @intCast(at.hk), .z = @intCast(n) }, 256, &a);
    var m: cuda.Args = .{};
    for ([_]u64{ at.po, at.pml, tab.dev }) |v| m.add(v);
    for ([_]i32{ int(layer), at.T, int(maxc), at.T * at.hq }) |v| m.add(v);
    m.add(out);
    try go(k.many.merge, s, .{ .x = @intCast(at.T * at.hq), .y = @intCast(n) }, 128, &m);
}

/// The Markov head's context rows of `n` streams (hidden rows `hstride` elements apart): fp32 [n][rows][3r].
pub fn ctxMany(k: *const Kernels, s: cuda.Stream, hidden: u64, hstride: usize, st: u64, w: u64, bias: u64, out: u64, n: usize, rows: usize, c: usize, r: usize) !void {
    if (rows > max_rows or r != rank) return error.Inkling2DraftShape;
    var a: cuda.Args = .{};
    a.add(hidden);
    a.add(@as(i64, @intCast(hstride)));
    for ([_]u64{ st, w, bias, out }) |v| a.add(v);
    for ([_]i32{ int(rows), int(c), int(r) }) |v| a.add(v);
    try go(k.many.ctx, s, .{ .x = @intCast((3 * r + 7) / 8), .y = @intCast(n) }, 256, &a);
}

/// One recurrence step of `n` streams' walks (ctx rows `cstride` floats apart, walks `t` apart).
pub fn rnnMany(k: *const Kernels, s: cuda.Stream, cx: u64, cstride: usize, w: u64, w1: u64, walk: u64, t: usize, j: usize, state: u64, latent: u64, n: usize, r: usize, c: usize) !void {
    if (r != rank) return error.Inkling2DraftShape;
    var a: cuda.Args = .{};
    a.add(cx);
    a.add(@as(i64, @intCast(cstride)));
    for ([_]u64{ w, w1, walk }) |v| a.add(v);
    for ([_]usize{ t, j }) |v| a.add(int(v));
    a.add(state);
    a.add(latent);
    for ([_]usize{ r, c }) |v| a.add(int(v));
    try go(k.many.rnn, s, .{ .x = @intCast(n) }, @intCast(r), &a);
}

/// Each of `n` streams' step pick on this rank (greedy over nv, or raced over valid) into `picks`, 16 bytes apart.
pub fn pickMany(k: *const Kernels, s: cuda.Stream, scores: u64, nv: usize, valid: usize, base: usize, st: u64, step: usize, picks: u64, n: usize) !void {
    var a: cuda.Args = .{};
    a.add(scores);
    for ([_]usize{ nv, valid, base }) |v| a.add(int(v));
    a.add(st);
    a.add(int(step));
    a.add(picks);
    try go(k.many.pick, s, .{ .x = @intCast(n) }, 1024, &a);
}

/// Mini's four visit taps, row-interleaved, including the final post-norm row.
pub fn miniTap(k: *const Kernels, s: cuda.Stream, src: u64, dst: u64, rows: usize, channel: usize, width: usize) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ src, dst }) |v| a.add(v);
    for ([_]i32{ int(rows), int(channel), int(width) }) |v| a.add(v);
    try go(k.mini_tap, s, .{ .x = @intCast((width + 255) / 256), .y = @intCast(rows) }, 256, &a);
}

/// Mini's hidden projection before the target unembedding; #4858's vocabulary fold is not its checkpoint arithmetic.
pub fn miniHidden(k: *const Kernels, s: cuda.Stream, y: u64, stride: usize, latent: u64, w: u64, bias: u64, out: u64, n: usize, width: usize, r: usize) !void {
    var a: cuda.Args = .{};
    a.add(y);
    a.add(@as(i64, @intCast(stride)));
    for ([_]u64{ latent, w, bias, out }) |v| a.add(v);
    for ([_]i32{ int(width), int(r) }) |v| a.add(v);
    try go(k.mini_hidden, s, .{ .x = @intCast((width + 7) / 8), .y = @intCast(n) }, 256, &a);
}

test "dspark ops: argument structs keep dspark.cu's layouts; chunks by absolute position" {
    try std.testing.expectEqual(@as(usize, 7 * 8 + 8 + 4 * 4 + 2 * 4), @sizeOf(QkArgs));
    try std.testing.expectEqual(@as(usize, 5 * 8 + 8 * 4), @sizeOf(AttnArgs));
    try std.testing.expectEqual(@as(usize, 1), chunks(0, 1023));
    try std.testing.expectEqual(@as(usize, 2), chunks(1000, 1030));
}

test "dspark ops: a head, a block or a ring the kernels would run wrong is refused before a launch" {
    const no = error.Inkling2DraftShape;
    try checkHead(256, 128, 8);
    try std.testing.expectError(no, checkHead(8, 128, 8)); // tiny-random's rank
    try std.testing.expectError(no, checkHead(512, 128, 8));
    try std.testing.expectError(no, checkHead(256, 64, 8));
    try std.testing.expectError(no, checkHead(256, 128, 9));
    const k: Kernels = undefined;
    const s: cuda.Stream = undefined;
    try std.testing.expectError(no, silu(&k, s, 0, 0, 8, 4600)); // not a multiple of 64 columns
    try std.testing.expectError(no, rnn(&k, s, 0, 0, 0, 0, 0, 0, 0, 512, 4608));
    try std.testing.expectError(no, ctx(&k, s, 0, 0, 0, 0, 0, 8, 4608, 128));
    try std.testing.expectError(no, ctx(&k, s, 0, 0, 0, 0, 0, 9, 4608, 256));
    try std.testing.expectError(no, ctxMany(&k, s, 0, 0, 0, 0, 0, 0, 2, 9, 4608, 256));
    try std.testing.expectError(no, rnnMany(&k, s, 0, 0, 0, 0, 0, 8, 0, 0, 0, 2, 512, 4608));
    const q: QkArgs = .{ .x = 0, .qw = 0, .kw = 0, .q = 0, .kc = 0, .vc = 0, .ld = 32 * 64, .hq = 24, .hk = 4, .ring = 4096, .pos0 = 0, .eps = 1e-6, .theta = 1e6 };
    try std.testing.expectError(no, qk(&k, s, q, 8)); // 64-wide heads
    const at: AttnArgs = .{ .q = 0, .kc = 0, .vc = 0, .po = 0, .pml = 0, .T = 8, .hq = 24, .hk = 4, .ring = 4096, .lo = 0, .hi = 4096, .c0 = 0, .scale = 1 };
    try std.testing.expectError(no, attend(&k, s, at, 0)); // 4,097 keys in a 4,096-row ring
}

test "dspark ops: a batched q/k launch keeps the one-stream refusals and checks its rows" {
    const no = error.Inkling2DraftShape;
    const k: Kernels = undefined;
    const s: cuda.Stream = undefined;
    var tab = [_]Stream{ .{}, .{} };
    for (&tab, 0..) |*st, i| {
        st.kc[2] = 0x1000 * (i + 1);
        st.vc[2] = 0x1000 * (i + 1) + 0x800;
    }
    const at = [_][2]i32{ .{ 0, 70 }, .{ 1, 4100 }, .{ 1, 4101 } };
    const q: QkArgs = .{ .x = 0, .qw = 0, .kw = 0, .q = 0, .kc = 0, .vc = 0, .ld = 32 * 128, .hq = 24, .hk = 4, .ring = 4096, .pos0 = 0, .eps = 1e-6, .theta = 1e6 };
    try checkQkMany(q, &tab, &at, 2);
    const t: Table = .{ .dev = 0, .host = &tab };
    const r: Rows = .{ .dev = 0, .host = &at };
    var bad = q;
    bad.ld = 32 * 64;
    try std.testing.expectError(no, qkMany(&k, s, bad, t, r, 2)); // rows narrower than their heads
    bad = q;
    bad.ring = 0;
    try std.testing.expectError(no, qkMany(&k, s, bad, t, r, 2));
    bad = q;
    bad.hk = 0;
    try std.testing.expectError(no, qkMany(&k, s, bad, t, r, 2));
    try std.testing.expectError(no, qkMany(&k, s, q, t, r, 8)); // the table holds 8 layers
    try std.testing.expectError(no, qkMany(&k, s, q, t, r, 1)); // no caches at layer 1
    try std.testing.expectError(no, qkMany(&k, s, q, t, .{ .dev = 0, .host = &.{} }, 2));
    try std.testing.expectError(no, qkMany(&k, s, q, t, .{ .dev = 0, .host = &.{.{ 2, 70 }} }, 2)); // past the table
    try std.testing.expectError(no, qkMany(&k, s, q, t, .{ .dev = 0, .host = &.{.{ -1, 70 }} }, 2));
    try std.testing.expectError(no, qkMany(&k, s, q, t, .{ .dev = 0, .host = &.{.{ 0, -1 }} }, 2));
}

test "dspark ops: a batched attention checks each window, the layer and the partials' room" {
    const no = error.Inkling2DraftShape;
    const k: Kernels = undefined;
    const s: cuda.Stream = undefined;
    var tab = [_]Stream{ .{ .p = 0 }, .{ .p = 70_000 }, .{ .p = 3000 } };
    for (&tab, [_]i32{ 0, 70_000 - 4088, 2500 }) |*st, lo| {
        st.kc[3] = 0x1000;
        st.vc[3] = 0x2000;
        st.lo[3] = lo;
    }
    const at: AttnArgs = .{ .q = 0, .kc = 0, .vc = 0, .po = 0, .pml = 0, .T = 8, .hq = 24, .hk = 4, .ring = 4096, .lo = 0, .hi = 0, .c0 = 0, .scale = 1 };
    try checkAttendMany(at, &tab, 3, 5, 15);
    const t: Table = .{ .dev = 0, .host = &tab };
    try std.testing.expectError(no, attendMany(&k, s, at, t, 3, 5, 14, 0)); // partials for 14 chunks, 15 needed
    try std.testing.expectError(no, attendMany(&k, s, at, t, 3, 4, 15, 0)); // stream 1 spans 5 chunks
    try std.testing.expectError(no, attendMany(&k, s, at, t, 8, 5, 15, 0));
    try std.testing.expectError(no, attendMany(&k, s, at, t, 2, 5, 15, 0)); // no caches at layer 2
    var bad = at;
    bad.ring = 4095;
    try std.testing.expectError(no, attendMany(&k, s, bad, t, 3, 5, 15, 0)); // stream 1's 4,096 keys alias
    bad = at;
    bad.T = 9;
    try std.testing.expectError(no, attendMany(&k, s, bad, t, 3, 5, 15, 0)); // 54 query rows a key head
    var late = tab;
    late[2].lo[3] = 3008;
    try std.testing.expectError(no, attendMany(&k, s, at, .{ .dev = 0, .host = &late }, 3, 5, 15, 0)); // lo past hi
    late = tab;
    late[0].p = -1;
    try std.testing.expectError(no, attendMany(&k, s, at, .{ .dev = 0, .host = &late }, 3, 5, 15, 0));
    try std.testing.expectError(no, attendMany(&k, s, at, .{ .dev = 0, .host = &.{} }, 3, 5, 15, 0));
}
