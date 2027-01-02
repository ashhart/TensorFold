//! ERNIE 5.5's latent MoE over a call's rows: the routers' picks, the routed experts, the shared expert, their sums.
const cuda = @import("cuda");
const moe_cuda = @import("cuda_moe.zig");
const weights = @import("weights.zig");
const Config = @import("config.zig").Config;
const Kernels = @import("forward.zig").Kernels;

/// The latent MoE's modules: the routers' picks, the experts' plan and MXFP4 kernels, moe_glue's combine, TFQ v6's.
pub const MoeKernels = struct { moe: *const moe_cuda.Moe, glue: *const cuda.moe_glue.MoeGlue, ex: cuda.experts.Grouped, plan: cuda.grouped.Router, tfq: ?*const cuda.tfq6.Kernels = null };

/// TFQ v6 routed act between gate+up and down on A8 uses batch_a8 with X ahead for bf16, a8_32 or smem for fp32.
pub const routed_act_fp32 = false;

/// An MoE call's device rows for n rows (n x topk pairs), and host room for the picks.
pub const MoeBufs = struct {
    logits: u64, // fp32 [n][2 x experts]
    ids: u64, // i32 [pairs]
    wts: u64, // fp32 [pairs]
    own: u64, // i32 [pairs]: a rank's picks as its experts' ids, the others -1
    wm: u64, // fp32 [2][pairs]: each owner's weights, the other's slots 0
    lat: u64, // bf16 [n][latent]
    up: u64, // [pairs][inter], bf16 for MXFP4 and for TFQ v6 unless routed_act_fp32
    y: u64, // fp32 [pairs][latent]
    halves: u64, // fp32 [2][n][latent]: the owners' partials
    rsum: u64, // bf16 [n][latent]
    ln: u64,
    pair: u64, // bf16 [2][n][hidden]: fc2's out, then the shared expert's
    sg: u64, // bf16 [n][inter]
    su: u64,
    sa: u64,
    shalves: u64, // fp32 [2][n][hidden]
    ones: u64, // fp32 {1, 1}
    plan: cuda.grouped.Plan,
};

/// The MoE head every rank runs alike: the routers' fp32 logits, the picks with their weights, fc1.
pub fn moeShared(k: Kernels, x: MoeKernels, s: cuda.Stream, c: *const Config, w: *const weights.Moe, b: MoeBufs, h: u64, n: usize) !void {
    const hidden: usize = c.hidden;
    try k.mm(s, h, hidden, n, w.router, b.logits, .f32);
    try x.moe.picks(s, b.logits, w.bias, w.rscale, b.ids, b.wts, .{ .rows = n, .k = c.moe.topk, .ls = 2 * @as(usize, c.moe.experts) });
    try k.mm(s, h, hidden, n, w.fc1, b.lat, .bf16);
}

/// The pairs' experts [first, first + count) from `picks` (others skipped): SiTU's up and the fp32 down into b.y.
pub fn routed(x: MoeKernels, s: cuda.Stream, c: *const Config, w: *const weights.Moe, first: usize, count: usize, picks: u64, b: MoeBufs, n: usize) !void {
    const pairs = n * c.moe.topk;
    if (w.tfq6Part(first, count)) |l| {
        // TFQ v6's softcap mode applies SiTU to bf16 g and u, then writes the routed act to b.up.
        const t = x.tfq orelse return error.NoTfq6Kernels;
        const m = c.moe;
        return cuda.tfq6.moe_rt.launchMoe(t, s, l, b.lat, m.latent, picks, m.topk, b.y, m.topk, n, m.topk, .swiglu_softcap, @floatCast(c.situ_beta), @floatCast(c.situ_linear_beta), false, true, .{ .ptr = b.up, .elements = pairs * @as(usize, m.inter), .fp32 = routed_act_fp32, .prompt32 = t.moe_prompt32 });
    }
    const view = w.view(c, first, count);
    const tile = cuda.experts.promptTile(.mxfp4);
    const items = cuda.grouped.maxItems(pairs, view.experts, tile);
    try x.plan.route(s, picks, pairs, view.experts, tile, b.plan);
    try x.ex.prompt(s, .up, .{ .x = b.lat, .stride = c.moe.latent, .slots = c.moe.topk }, view, b.plan, b.up, items, pairs, tile, -1);
    try x.ex.prompt(s, .down_f32, .{ .x = b.up, .stride = c.moe.inter }, view, b.plan, b.y, items, pairs, tile, -1);
}

/// A latent MoE half over h into out: every expert in one plan, the owners' partials added, latent norm, fc2, shared.
pub fn moeFfn(k: Kernels, x: MoeKernels, s: cuda.Stream, c: *const Config, w: *const weights.Moe, b: MoeBufs, h: u64, out: u64, n: usize) !void {
    const m = c.moe;
    const pairs = n * m.topk;
    const own = m.experts / 2;
    try moeShared(k, x, s, c, w, b, h, n);
    try routed(x, s, c, w, 0, m.experts, b.ids, b, n);
    // each owner's weights, the other's slots 0, so the two partials sum as the split's do
    for (0..2) |i| try x.moe.own(s, .{ .ids = b.ids, .wts = b.wts, .wts_out = b.wm + i * pairs * 4, .pairs = pairs, .first = i * own, .count = own });
    for (0..2) |i| try x.glue.combine(s, b.y, .f32, b.wm + i * pairs * 4, b.halves + i * n * m.latent * 4, .f32, n, m.topk, m.latent);
    try moeBack(k, s, c, w, b, n);
    const act = k.act orelse return error.NoSitu;
    const hidden: usize = c.hidden;
    const inter: usize = m.inter;
    try k.mm(s, h, hidden, n, w.s_gate, b.sg, .bf16);
    try k.mm(s, h, hidden, n, w.s_up, b.su, .bf16);
    try act.situ(s, b.sg, inter, b.su, inter, b.sa, null, n, inter, @floatCast(c.situ_beta), @floatCast(c.situ_linear_beta));
    for (w.s_down, 0..) |wd, i| try k.mm(s, b.sa + i * (inter / 2) * 2, inter, n, wd, b.shalves + i * n * hidden * 4, .f32);
    try moeFinish(k, x, s, c, b, out, n);
}

/// Rank i's routed experts at world 2: its picks as its experts' ids (the others -1), its slots into its fp32 partial.
pub fn moeRank(_: Kernels, x: MoeKernels, s: cuda.Stream, c: *const Config, w: *const weights.Moe, b: MoeBufs, i: usize, n: usize) !void {
    const m = c.moe;
    const pairs = n * m.topk;
    const own = m.experts / 2;
    try x.moe.own(s, .{ .ids = b.ids, .ids_out = b.own, .pairs = pairs, .first = i * own, .count = own });
    try routed(x, s, c, w, i * (m.experts / 2), m.experts / 2, b.own, b, n);
    try x.moe.combine(s, .{ .y = b.y, .wts = b.wts, .own = b.own, .out = b.halves + i * n * m.latent * 4, .rows = n, .slots = m.topk, .dims = m.latent });
}

/// The owners' partials added (the all-reduce at world 2), the latent norm and fc2 into the pair's first slot.
pub fn moeBack(k: Kernels, s: cuda.Stream, c: *const Config, w: *const weights.Moe, b: MoeBufs, n: usize) !void {
    const lat: usize = c.moe.latent;
    try k.addHalves(s, b.halves, b.rsum, n * lat);
    try k.norms.rms(s, b.rsum, .bf16, w.latent_norm, b.ln, .bf16, n, lat, @floatCast(c.eps));
    try k.mm(s, b.ln, lat, n, w.fc2, b.pair, .bf16);
}

/// Rank i's shared-expert columns: its gate and up, SiTU, its half of down's inputs into shalves' half i.
pub fn moeSharedRank(k: Kernels, s: cuda.Stream, c: *const Config, w: *const weights.Moe, b: MoeBufs, h: u64, i: usize, n: usize) !void {
    const act = k.act orelse return error.NoSitu;
    const hidden: usize = c.hidden;
    const half: usize = c.moe.inter / 2;
    try k.mm(s, h, hidden, n, w.s_gate_ranks[i], b.sg, .bf16);
    try k.mm(s, h, hidden, n, w.s_up_ranks[i], b.su, .bf16);
    try act.situ(s, b.sg, half, b.su, half, b.sa, null, n, half, @floatCast(c.situ_beta), @floatCast(c.situ_linear_beta));
    try k.mm(s, b.sa, half, n, w.s_down[i], b.shalves + i * n * hidden * 4, .f32);
}

/// The shared halves into the pair's second slot, both slots weighted 1 in fp32 and rounded once: torch's bf16 add.
pub fn moeFinish(k: Kernels, x: MoeKernels, s: cuda.Stream, c: *const Config, b: MoeBufs, out: u64, n: usize) !void {
    const hidden: usize = c.hidden;
    try k.addHalves(s, b.shalves, b.pair + n * hidden * 2, n * hidden);
    try x.glue.combine(s, b.pair, .bf16, b.ones, out, .bf16, 1, 2, n * hidden);
}
