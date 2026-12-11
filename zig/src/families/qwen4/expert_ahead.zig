//! The GPU side of TF_QWEN4_EXPERT_FORECAST_SRC=1 (decode: one row, or a token and its drafted successor).

/// Encodes layer `layer`'s mlp mixer on the residual `h` (no writeback pending) and its route `r` into `picks`.
pub fn encode(o: anytype, layer: usize, r: anytype, h: anytype, picks: anytype) !void {
    const G = @TypeOf(o.gpu.*);
    const c = o.model.c;
    const hc = o.model.layers[layer].mlp;
    const rows = h.rows;
    if (rows != picks.rows or h.width != c.wide()) return error.Qwen4HcGeometry;
    const mark = o.scratch.used;
    const sums = try o.scratch.take(rows, h.width / 256, .f32);
    const normed = try o.scratch.take(rows, h.width, .bf16);
    const x = try o.scratch.take(rows, c.hidden, .bf16);
    const fused = if (comptime @hasDecl(G, "hcWbNorm")) o.gpu.fused != null and o.trace == null and o.gpu.fusesDownInject(hc.down, null) and o.gpu.fusesUpMix(hc.up) else false;
    if (fused) {
        // the decode fusions' own kernels, without a writeback and without the inject projection
        const low = try o.scratch.take(rows, @intCast(hc.down.params.n), .bf16);
        try o.gpu.hcWbNorm(hc.norm, h, null, null, sums, normed, c.eps);
        try o.gpu.hcDownInject(hc.down, null, normed, low, null);
        try o.gpu.hcUpMix(hc.up, low, normed, x);
    } else {
        try o.gpu.hcNorm(hc.norm, h, sums, normed, c.eps);
        const down = try o.project(hc.down, normed);
        const low = try o.scratch.take(rows, down.width, .bf16);
        try o.gpu.hcActivation(down, low, c.streams, false);
        const up = try o.project(hc.up, low);
        try o.gpu.hcMix(up, normed, x, try o.scratch.take(rows, c.hidden / 32, .f32));
    }
    const host = picks.width == c.experts + 1;
    const logits = if (host) picks else try o.scratch.take(rows, c.experts + 1, .f32);
    try o.gpu.routerLogits(r.router, r.shared_gate, x, logits);
    if (!host) try o.gpu.moeRoute(logits, picks, try o.scratch.take(rows, c.top_k + 1, .f32), c.experts, c.top_k);
    try o.scratch.rewind(mark);
}
