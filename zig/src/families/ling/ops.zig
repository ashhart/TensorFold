//! Ling-3.1's launches on the shared modules: grouped sigmoid routing (moe_glue), MLA (cuda.mla), its SwiGLU order.
const std = @import("std");
const cuda = @import("cuda");
const glm = @import("glm_cuda");

const glue = glm.glue;
const latent = glm.latent;
const mla = cuda.mla;
const Groups = @import("config.zig").Groups;

/// Ling's qk_rope_head_dim: the roped columns after the latent in q and in the cache.
pub const rope_width = mla.rope_width;
pub const RopeRows = mla.RopeRows;
pub const ropeFreqs = mla.ropeFreqs;
pub const chunksSmem = mla.chunksSmem;

/// The shared modules Ling launches beside GLM's glue, and its SwiGLU order (the ling_act image).
pub const Kernels = struct {
    mla: mla.Mla,
    moe: cuda.moe_glue.MoeGlue,
    act: cuda.Module,
    mrope: cuda.Module, // ling_rope3: Ling-3.2's rope at per-row 3D positions
    rope3_fn: cuda.Function,
    swiglu: [2]cuda.Function, // 512 and 64 blocks, min(silu(g), L) * clip(u, -L, L)
    path: Path, // TF_LING_MLA_FAST: main's MLA kernels or the faster ones

    pub fn load(d: *const cuda.Driver) !Kernels {
        var k: Kernels = undefined;
        k.mla = try mla.Mla.load(d);
        errdefer k.mla.unload();
        k.moe = try cuda.moe_glue.MoeGlue.load(d);
        errdefer k.moe.unload();
        k.act = try cuda.Module.load(d, cuda.kernels.ling_act);
        errdefer k.act.unload();
        k.swiglu = .{ try k.act.function("tf_ling_swiglu_512"), try k.act.function("tf_ling_swiglu_64") };
        k.path = try pathFrom(@import("sys").getenv);
        k.mrope = try cuda.Module.load(d, cuda.kernels.ling_rope3);
        errdefer k.mrope.unload();
        k.rope3_fn = try k.mrope.function("tf_ling_rope3");
        return k;
    }

    pub fn unload(k: *Kernels) void {
        k.mrope.unload();
        k.act.unload();
        k.moe.unload();
        k.mla.unload();
    }
};

fn parts(p: latent.Partials) mla.Partials {
    return .{ .po = p.po, .pm = p.pm, .pl = p.pl };
}

/// The kernel's clamp for a limit: 0 (unclamped, as the experts' 0) as +inf, whose min and clip are exact.
pub fn clampOf(limit: f32) f32 {
    return if (limit == 0) std.math.inf(f32) else limit;
}

/// glue.swiglu in Ling's order: [gate | up] -> bf16(min(bf16(silu(g)), L) * clip(u, -L, L)), 64-sums in `xs`; 0: none.
pub fn swiglu(k: *const Kernels, stream: cuda.Stream, gu: u64, out: u64, xs: u64, limit: f32, rows: usize, w: usize) !void {
    const block: usize = if (w % 512 == 0) 512 else if (w % 64 == 0) 64 else return error.NoSwigluBlock;
    const f, const threads: u32 = if (block == 512) .{ k.swiglu[0], 128 } else .{ k.swiglu[1], 64 };
    var a: cuda.Args = .{};
    inline for (.{ gu, out, xs, clampOf(limit), @as(i64, @intCast(w)) }) |v| a.add(v);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(w / block) }, .block = .{ .x = threads } }, stream, &a);
}

/// Group-limited routing on moe_glue's score form; `logits` holds `slices` fp32 partials, added in slice order.
pub fn select(k: *const Kernels, stream: cuda.Stream, logits: u64, slices: usize, bias: u64, pick: u64, wts: u64, rows: usize, top_k: usize, experts: usize, scale: f32, norm: bool, groups: Groups) !void {
    const r: cuda.moe_glue.Route = .{ .experts = experts, .topk = top_k, .shared = true, .normalize = norm, .scale = scale, .score = true, .slices = slices, .groups = groups.n, .keep = groups.keep };
    try k.moe.topk(stream, logits, bias, r, pick, wts, rows);
}

/// The absorb: q_nope the first d = 128 of each head's `q_stride` columns, out rows `out_stride` apart per head.
pub fn absorbQ(k: *const Kernels, stream: cuda.Stream, q: u64, q_stride: usize, wk: u64, out: u64, out_stride: usize, rows: usize, heads: usize, d: usize, lw: usize) !void {
    try k.mla.absorbQ(stream, q, q_stride, wk, out, out_stride, rows, heads, d, lw);
}

/// latent.expand_v at 128-wide v heads: out [rows][heads][dv] bf16 = o_lat [rows][heads][lw] . wv [heads][dv][lw].
pub fn expandV(k: *const Kernels, stream: cuda.Stream, ol: u64, wv: u64, out: u64, rows: usize, heads: usize, dv: usize, lw: usize) !void {
    try k.mla.expandV(stream, ol, wv, out, rows, heads, dv, lw);
}

/// The GPT-J rope at device i32 pos + r, fp32 inv_freq [32], cos and sin times `scale` (1: the plain rope's bits).
pub fn rope(k: *const Kernels, stream: cuda.Stream, v: RopeRows, rows: usize, heads: usize, pos: u64, inv_freq: u64, scale: f32) !void {
    try k.mla.rope(stream, v, rows, heads, pos, inv_freq, scale);
}

/// The rope at each row's own time, height and width (`pos3`: i32 [3][n] from the first row): Ling-3.2's MRoPE.
pub fn rope3(k: *const Kernels, s: cuda.Stream, v: RopeRows, rows: usize, heads: usize, pos3: u64, n: usize, inv_freq: u64, scale: f32) !void {
    if (rows == 0 or heads == 0) return;
    var a: cuda.Args = .{};
    const hw = @import("vision_rope.zig").hw_pairs;
    inline for (.{ v.x, w64(v.x_row), w64(v.x_head), v.out, w64(v.o_row), w64(v.o_head) }) |x| a.add(x);
    inline for (.{ pos3, w64(n), hw, inv_freq, scale }) |x| a.add(x);
    const grid: cuda.launch.Dim3 = .{ .x = @intCast(rows), .y = @intCast(heads) };
    try cuda.launch.launch(k.rope3_fn, .{ .grid = grid, .block = .{ .x = rope_width / 2 } }, s, &a);
}

fn w64(v: usize) i64 {
    return @intCast(v);
}

/// latent.attention with roped keys: main's chunk tiles and GLM's merge, or the 16-key stages (TF_LING_MLA_FAST=1).
pub fn attention(k: *const Kernels, set: glue.Set, stream: cuda.Stream, qa: u64, cache: u64, pos: u64, p: latent.Partials, out: u64, dummy: u64, rows: usize, heads: usize, lw: usize, nch: usize, scale: f32) !void {
    if (lw != mla.latent_width) return error.LatentShape;
    if (k.path.decode == .k16w) {
        try k.mla.chunksK16w(stream, qa, cache, pos, parts(p), rows, heads, nch, scale, mla.wide_lg);
        return k.mla.mergeK16w(stream, parts(p), out, rows, heads, pos, mla.wide_lg);
    }
    try k.mla.chunks(stream, qa, cache, pos, parts(p), rows, heads, nch, scale);
    try latent.merge(set, stream, p, out, dummy, rows, heads, lw, nch, false);
}

/// Ling's MLA kernels: main's by default, or with TF_LING_MLA_FAST=1 faster ones whose sums run in another order.
pub const Path = struct { decode: enum { tiles, k16w }, keys: enum { lane, kvb } };

/// TF_LING_MLA_FAST through `get`: unset or 0 keeps main's kernels, 1 opts into the faster ones.
pub fn pathFrom(get: *const fn ([*:0]const u8) ?[:0]const u8) !Path {
    const on = try @import("sys").environment.value(bool, "TF_LING_MLA_FAST", get("TF_LING_MLA_FAST"), false);
    return if (on) .{ .decode = .k16w, .keys = .kvb } else .{ .decode = .tiles, .keys = .lane };
}

test "TF_LING_MLA_FAST: unset and 0 keep main's decode tiles and prompt keys, 1 opts into both faster kernels" {
    const Env = struct {
        var v: ?[:0]const u8 = null;
        fn get(_: [*:0]const u8) ?[:0]const u8 {
            return v;
        }
    };
    for ([_]?[:0]const u8{ null, "0" }) |v| {
        Env.v = v;
        try std.testing.expectEqual(Path{ .decode = .tiles, .keys = .lane }, try pathFrom(Env.get));
    }
    Env.v = "1";
    try std.testing.expectEqual(Path{ .decode = .k16w, .keys = .kvb }, try pathFrom(Env.get));
    Env.v = "2";
    if (pathFrom(Env.get)) |_| return error.TestUnexpectedResult else |_| {}
}

test "two blocks of the 16-key stages fit a GB10 SM's 100 KiB of shared memory" {
    try std.testing.expect(2 * (mla.occSmem() + 1024) <= 100 * 1024);
}

test "the roped chunk tiles fit the 99 KiB a GB10 block may take, on GLM's row blocks and head tiles" {
    try std.testing.expect(chunksSmem(16) <= 99 * 1024);
    try std.testing.expectEqual(@as(f32, 1.0), ropeFreqs(6e6)[0]);
    try std.testing.expect(mla.heads_tile == latent.heads_tile and mla.prompt_rows == latent.prompt_rows and mla.prompt_rb == latent.prompt_rb);
}
