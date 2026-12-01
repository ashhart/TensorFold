//! Qwen3.5 MoE's routed experts on CUDA (qwen3_5_moe): the router's top-k, the grouped plan, the experts and combine.
const cuda = @import("cuda");
const E = @import("cuda_engine.zig");
const explain = @import("cuda_explain.zig");

/// The routed rows' scratch: logits, picks and weights a row, the plan, the pairs' activations and sums.
pub const Scratch = struct {
    logits: u64 = 0,
    picks: u64 = 0,
    wts: u64 = 0,
    members: u64 = 0,
    items: u64 = 0,
    counts: u64 = 0,
    rank: u64 = 0,
    hist: u64 = 0,
    act: u64 = 0,
    y: u64 = 0,

    /// Carves it from `t` (the engine's scratch taker) for `most` rows.
    pub fn carve(t: anytype, g: E.Geometry, most: usize) !Scratch {
        const pairs = most * g.slots();
        const count = g.experts + 1;
        return .{
            .logits = try t.alloc(most * count * 4),
            .picks = try t.alloc(pairs * 4),
            .wts = try t.alloc(pairs * 4),
            .members = try t.alloc(pairs * 4),
            .items = try t.alloc(3 * cuda.grouped.maxItems(pairs, count, 16) * 4),
            .counts = try t.alloc(2 * 4),
            .rank = try t.alloc(pairs * 4),
            .hist = try t.alloc(((pairs + 1023) / 1024) * count * 4),
            .act = try t.alloc(pairs * g.intermediate * 2),
            .y = try t.alloc(pairs * g.hidden * 4),
        };
    }
};

/// Routed experts over `total` normed rows at x into out (wide: prefill kernels); `params` word 2 caps the rows.
pub fn rows(e: *E.Engine, router: u64, layer: cuda.experts.Layer, x: u64, out: u64, total: usize, wide: bool, params: u64) !void {
    const g = e.g;
    const s = e.routed;
    const slots = g.slots();
    const count = g.experts + 1;
    const pairs = total * slots;
    const tile: usize = if (wide) 64 else 16;
    const items = cuda.grouped.maxItems(pairs, count, tile);
    const plan: cuda.grouped.Plan = .{ .members = s.members, .items = s.items, .counts = s.counts, .rank = s.rank, .hist = s.hist };
    const grouped: cuda.experts.Grouped = .{ .affine4 = &e.experts, .affine3 = &e.experts3, .exl3 = if (e.kit) |k| &k.grouped else null };
    try e.moe.route(e.stream, x, g.hidden, total, router, s.logits, g.hidden, count, params);
    try e.moe.pick(e.stream, s.logits, s.picks, s.wts, total, g.experts, g.top_k, params);
    try e.plan.routeRows(e.stream, s.picks, pairs, count, tile, plan, if (params == 0) 0 else params + 2 * 4, slots);
    const live = params != 0;
    const ranked = pairs > cuda.grouped.small;
    const router_path: explain.RouterPlan = if (ranked) (if (live) .ranked_rows else .ranked) else if (live) .small_rows else .small;
    explain.reportRouter(router_path, total, pairs, slots, count);
    const rows_in: cuda.experts.Rows = .{ .x = x, .stride = g.hidden, .slots = slots };
    const act_in: cuda.experts.Rows = .{ .x = s.act, .stride = g.intermediate };
    const nvfp4 = layer.format == .nvfp4;
    const arithmetic = explain.reportExperts(wide, nvfp4, total, pairs, slots, count);
    switch (arithmetic) {
        .nvfp4_prompt, .nvfp4_decode => { // prompt tiles differ; fp32 down sums both ways
            const k = if (e.mo) |*m| if (m.experts) |*nx| nx else return error.FormatNotLoaded else return error.FormatNotLoaded;
            const launch = if (arithmetic == .nvfp4_prompt) &cuda.experts.Nvfp4Experts.runFact else &cuda.experts.Nvfp4Experts.run;
            try launch(k, e.stream, .up, rows_in, layer, plan, s.act, items, -1);
            try launch(k, e.stream, .down_f32, act_in, layer, plan, s.y, items, -1);
        },
        .grouped_prompt => {
            try grouped.prompt(e.stream, .up, rows_in, layer, plan, s.act, items, pairs, tile, -1);
            try grouped.prompt(e.stream, .down_bf16, act_in, layer, plan, s.y, items, pairs, tile, -1);
        },
        .grouped_decode => {
            try grouped.decode(e.stream, .up, rows_in, layer, plan, s.act, items, pairs, tile, -1);
            try grouped.decode(e.stream, .down_f32, act_in, layer, plan, s.y, items, pairs, tile, -1);
        },
    }
    try e.moe.combine(e.stream, s.y, !wide or nvfp4, s.wts, out, total, slots, g.hidden, params);
}
