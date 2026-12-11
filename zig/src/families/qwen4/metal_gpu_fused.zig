//! The fused hyper-connection and router encodes (metal_fused.zig's kernels), for metal_gpu.zig's Gpu as its methods.

/// Whether the hyper-connection down (and inject) projections and their activations run as one dispatch.
pub fn fusesDownInject(g: anytype, down: anytype, inject: anytype) bool {
    if (g.fused == null or g.trace != null) return false;
    return g.fused.?.downInjectFits(down.params, if (inject) |i| i.params else null);
}
/// low = hc activation(down . x); with `inject`, inj = hc injection(inject . x): one dispatch.
pub fn hcDownInject(g: anytype, down: anytype, inject: anytype, x: anytype, low: anytype, inj: anytype) !void {
    if (x.kind != .bf16 or x.width != down.params.k or low.rows != x.rows or low.width != down.params.n) return error.Qwen4ProjectionShape;
    if (inject) |i| if (inj == null or inj.?.rows != x.rows or inj.?.width != i.params.n) return error.Qwen4ProjectionShape;
    const FV = @TypeOf(g.*).FusedKernels.View;
    try g.fused.?.encodeDownInject(try g.encoder(), x.rows, try @TypeOf(g.*).view(FV, x), @TypeOf(g.*).raw(FV, down.weight), @TypeOf(g.*).raw(FV, down.scales), @TypeOf(g.*).raw(FV, down.biases), down.params, try @TypeOf(g.*).view(FV, low), if (inject) |i| @TypeOf(g.*).raw(FV, i.weight) else null, if (inject) |i| i.params else null, if (inj) |t| try @TypeOf(g.*).view(FV, t) else null);
}
/// The branch writeback (when given) into h in place, then the stream sums and the normed rows: one dispatch.
pub fn hcWbNorm(g: anytype, n: anytype, h: anytype, branch: anytype, injection: anytype, sums: anytype, y: anytype, eps: f32) !void {
    if (!n.prepared) return error.Qwen4NormNotPrepared;
    const FV = @TypeOf(g.*).FusedKernels.View;
    try g.fused.?.encodeWbNorm(try g.encoder(), h.rows, try @TypeOf(g.*).view(FV, h), if (branch) |b| try @TypeOf(g.*).view(FV, b) else null, if (injection) |i| try @TypeOf(g.*).view(FV, i) else null, @TypeOf(g.*).raw(FV, n.buffer), try @TypeOf(g.*).view(FV, sums), try @TypeOf(g.*).view(FV, y), eps, g.rounding == .hf);
}
pub fn fusesUpMix(g: anytype, up: anytype) bool {
    return g.fused != null and g.trace == null and g.fused.?.upMixFits(up.params);
}
/// mixed = hc mix(up . low, normed): one dispatch.
pub fn hcUpMix(g: anytype, up: anytype, low: anytype, normed: anytype, mixed: anytype) !void {
    if (low.kind != .bf16 or low.width != up.params.k or normed.rows != low.rows or mixed.rows != low.rows or mixed.width != g.c.hidden) return error.Qwen4ProjectionShape;
    const FV = @TypeOf(g.*).FusedKernels.View;
    try g.fused.?.encodeUpMix(try g.encoder(), low.rows, try @TypeOf(g.*).view(FV, low), @TypeOf(g.*).raw(FV, up.weight), @TypeOf(g.*).raw(FV, up.scales), @TypeOf(g.*).raw(FV, up.biases), up.params, try @TypeOf(g.*).view(FV, normed), try @TypeOf(g.*).view(FV, mixed));
}
pub fn fusesGateUp(g: anytype, gate: anytype, up: anytype) bool {
    return g.fused != null and g.trace == null and g.fused.?.gateUpFits(gate.params, up.params);
}
/// act = bf16(silu(gate . x) * (up . x)): one dispatch.
pub fn gateUpAct(g: anytype, gate: anytype, up: anytype, x: anytype, act: anytype) !void {
    if (x.kind != .bf16 or x.width != gate.params.k or act.rows != x.rows or act.width != gate.params.n) return error.Qwen4ProjectionShape;
    const FV = @TypeOf(g.*).FusedKernels.View;
    try g.fused.?.encodeGateUpAct(try g.encoder(), x.rows, try @TypeOf(g.*).view(FV, x), gate.params, @TypeOf(g.*).raw(FV, gate.weight), @TypeOf(g.*).raw(FV, gate.scales), @TypeOf(g.*).raw(FV, gate.biases), up.params, @TypeOf(g.*).raw(FV, up.weight), @TypeOf(g.*).raw(FV, up.scales), @TypeOf(g.*).raw(FV, up.biases), try @TypeOf(g.*).view(FV, act));
}
/// routerLogits for this layer's router and the next layer's into logits rows [0, rows) and [rows, 2 rows).
pub fn routerPair(g: anytype, router: anytype, gate: anytype, router2: anytype, gate2: anytype, x: anytype, logits: anytype) !void {
    for ([_]@TypeOf(router){ router, gate, router2, gate2 }) |m| if (m.params.format != .bf16) return error.Qwen4RouterFormat;
    if (gate.params.n != 1 or gate2.params.n != 1 or router2.params.n != router.params.n) return error.Qwen4RouterFormat;
    const experts: usize = @intCast(router.params.n);
    if (x.kind != .bf16 or x.width != router.params.k or x.width != router2.params.k or logits.kind != .f32 or logits.rows != 2 * x.rows or logits.width != experts + 1) return error.Qwen4RoutedShape;
    const FV = @TypeOf(g.*).FusedKernels.View;
    try g.fused.?.encodeRouterPair(try g.encoder(), x.rows, x.width, experts, try @TypeOf(g.*).view(FV, x), @TypeOf(g.*).raw(FV, router.weight), @TypeOf(g.*).raw(FV, gate.weight), @TypeOf(g.*).raw(FV, router2.weight), @TypeOf(g.*).raw(FV, gate2.weight), try @TypeOf(g.*).view(FV, logits));
}
