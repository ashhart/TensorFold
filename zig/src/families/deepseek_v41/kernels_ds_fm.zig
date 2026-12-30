//! DeepSeek-V4.1 full-vocabulary semi-autoregressive DSpark Markov CUDA launches (TF_DSV41_DRAFT_FULL_MARKOV).

const cuda = @import("cuda");
const ops = @import("kernels_ops.zig");

const Ops = ops.Ops;

/// Resolved optional kernels from dsv41_glue; null in fatbins compiled before ds_full_markov.cuh.
pub const Set = struct {
    init: cuda.Function,
    score: cuda.Function,
    step: cuda.Function,
};

/// Resolve all three full-Markov kernels from `m_glue`, or null when any symbol is absent.
pub fn load(m_glue: cuda.Module) ?Set {
    return .{
        .init = m_glue.function("dsv41_ds_fm_init") catch return null,
        .score = m_glue.function("dsv41_ds_fm_score") catch return null,
        .step = m_glue.function("dsv41_ds_fm_step") catch return null,
    };
}

/// Seed full-Markov prev[0..S) from staged w.ds.i64 anchors (at s * n).
pub fn init(o: Ops, s64: u64, S: usize, n: usize, vocab_total: usize, prev: u64) !void {
    const set = o.f.ds_fm orelse return error.Unsupported;
    if (S == 0 or S > 32 or n == 0 or vocab_total == 0) return error.Shape;
    var a: cuda.Args = .{};
    a.add(s64);
    a.add(@as(c_int, @intCast(S)));
    a.add(@as(c_int, @intCast(n)));
    a.add(@as(c_int, @intCast(vocab_total)));
    a.add(prev);
    try o.go(set.init, .{ 1, 1, 1 }, 32, 0, null, &a);
}

/// Score step j across all local vocab words V for S slots: scores[s, v] = base[(s*n+j)*V+v] + dot(w2, w1[prev[s]]).
pub fn score(o: Ops, base: u64, w1: u64, w2: u64, prev: u64, scores: u64, S: usize, n: usize, j: usize, V: usize, vocab_lo: u32, vocab_total: usize, R: usize, sms: usize) !void {
    const set = o.f.ds_fm orelse return error.Unsupported;
    if (S == 0 or S > 16 or n == 0 or j >= n or V == 0 or R == 0 or @as(usize, vocab_lo) + V > vocab_total) return error.Shape;
    var a: cuda.Args = .{};
    for ([_]u64{ base, w1, w2, prev, scores }) |p| a.add(p);
    for ([_]usize{ S, n, j, V, vocab_lo, vocab_total, R }) |v| a.add(@as(c_int, @intCast(v)));
    const rows_cta = (V + 7) / 8;
    const blocks = @max(@as(usize, 1), @min(rows_cta, @max(sms, 1) * 4));
    try o.go(set.score, .{ blocks, 1, 1 }, 256, 0, null, &a);
}

/// Pick global greedy argmax over step_all, strip Markov bias into gathered_dst [W][S*n][2*k], and advance prev.
pub fn step(o: Ops, step_all: u64, w1: u64, w2: u64, prev: u64, gathered_dst: u64, W: usize, S: usize, n: usize, j: usize, k: usize, vocab_total: usize, R: usize) !void {
    const set = o.f.ds_fm orelse return error.Unsupported;
    if (W == 0 or S == 0 or S > 16 or n == 0 or j >= n or k == 0 or vocab_total == 0 or R == 0) return error.Shape;
    var a: cuda.Args = .{};
    for ([_]u64{ step_all, w1, w2, prev, gathered_dst }) |p| a.add(p);
    for ([_]usize{ W, S, n, j, k, vocab_total, R }) |v| a.add(@as(c_int, @intCast(v)));
    try o.go(set.step, .{ S, 1, 1 }, 256, 0, null, &a);
}
