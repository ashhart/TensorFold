//! Strict-FP32 serial host reference for HC-Cascade v4.0 FourStreamHCRouterRefine and StatelessTwoHopMoECascade.
const std = @import("std");

pub const Error = error{
    BadCascadeReferenceShape,
    NonfiniteCascadeValue,
};

/// Round FP32 to BF16 bits (IEEE-754 ties-to-even, NaN preserved).
pub fn f32ToBf16(v: f32) u16 {
    const u: u32 = @bitCast(v);
    if (std.math.isNan(v)) return @truncate((u >> 16) | 0x40);
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

pub fn bf16ToF32(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

fn silu(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

fn boundTanh(x: f32, max_delta: f32) f32 {
    if (max_delta <= 0.0) return x;
    return max_delta * std.math.tanh(x / max_delta);
}

fn rmsNormUnweightedRow(src_bf16: []const u16, dst_f32: []f32, eps: f32) void {
    var sq: f32 = 0.0;
    for (src_bf16) |h| {
        const xf = bf16ToF32(h);
        sq += xf * xf;
    }
    const mean_sq = sq / @as(f32, @floatFromInt(src_bf16.len));
    const inv_rms = 1.0 / @sqrt(mean_sq + eps);
    for (src_bf16, dst_f32) |h, *o| o.* = bf16ToF32(h) * inv_rms;
}

pub const RouterRefineParams = struct {
    stream_dim: usize,
    num_experts: usize,
    rank: usize,
    max_logit_delta: f32,
};

pub const RouterRefineWeights = struct {
    down_proj: []const f32,
    up_proj: []const f32,
};

/// Reference `FourStreamHCRouterRefine`: active rows get `bf16(float(base) + delta)`, inactive rows stay bit-exact.
pub fn routerRefine(
    a: std.mem.Allocator,
    p: RouterRefineParams,
    w: RouterRefineWeights,
    rows: usize,
    hc_norm_bf16: []const u16,
    base_logits_bf16: []const u16,
    phase_mask: ?[]const u32,
    out_logits_bf16: []u16,
) !void {
    if (hc_norm_bf16.len != rows * p.stream_dim or
        base_logits_bf16.len != rows * p.num_experts or
        out_logits_bf16.len != rows * p.num_experts or
        w.down_proj.len != p.rank * p.stream_dim or
        w.up_proj.len != p.num_experts * p.rank)
    {
        return error.BadCascadeReferenceShape;
    }
    if (phase_mask) |pm| if (pm.len != rows) return error.BadCascadeReferenceShape;
    const mid = try a.alloc(f32, p.rank);
    defer a.free(mid);
    for (0..rows) |r| {
        const dst_row = out_logits_bf16[r * p.num_experts ..][0..p.num_experts];
        const base_row = base_logits_bf16[r * p.num_experts ..][0..p.num_experts];
        if (phase_mask) |pm| {
            if (pm[r] == 0) {
                @memcpy(dst_row, base_row);
                continue;
            }
        }
        const x_row = hc_norm_bf16[r * p.stream_dim ..][0..p.stream_dim];
        for (0..p.rank) |k| {
            const w_row = w.down_proj[k * p.stream_dim ..][0..p.stream_dim];
            var acc: f32 = 0.0;
            for (0..p.stream_dim) |j| acc += bf16ToF32(x_row[j]) * w_row[j];
            mid[k] = silu(acc);
        }
        for (0..p.num_experts) |e| {
            const u_row = w.up_proj[e * p.rank ..][0..p.rank];
            var acc: f32 = 0.0;
            for (0..p.rank) |k| acc += mid[k] * u_row[k];
            const delta = boundTanh(acc, p.max_logit_delta);
            const sum = bf16ToF32(base_row[e]) + delta;
            if (!std.math.isFinite(sum)) return error.NonfiniteCascadeValue;
            dst_row[e] = f32ToBf16(sum);
        }
    }
}

pub const Hop2Params = struct {
    hc_count: usize,
    hidden_size: usize,
    num_experts: usize,
    top_k: usize,
    query_rank: usize,
    router_rank: usize,
    out_rank: usize,
    max_logit_delta: f32,
    eps: f32,
    target_lanes: []const u8,

    pub fn streamDim(self: Hop2Params) usize {
        return self.hc_count * self.hidden_size;
    }
};

pub const Hop2Weights = struct {
    u_gate_w: []const f32,
    u_gate_b: []const f32,
    query_down: []const f32,
    query_up: []const f32,
    router_delta_down: []const f32,
    router_delta_up: []const f32,
    g_hop2: []const f32,
    out_down: []const f32,
    out_up: []const f32,
};

/// Reference Hop-2 Stage 1: per-stream unweighted FP32 RMSNorm, uncertainty gate `u_t`, and BF16 `q_hop2`.
pub fn hop2QueryAndGate(
    a: std.mem.Allocator,
    p: Hop2Params,
    w: Hop2Weights,
    rows: usize,
    h_post1_bf16: []const u16,
    phase_mask: ?[]const u32,
    out_u_t: []f32,
    out_q_hop2_bf16: []u16,
) !void {
    const s = p.streamDim();
    const d = p.hidden_size;
    if (h_post1_bf16.len != rows * s or out_u_t.len != rows or out_q_hop2_bf16.len != rows * d or
        w.u_gate_w.len != s or w.u_gate_b.len != 1 or
        w.query_down.len != p.query_rank * s or w.query_up.len != d * p.query_rank)
    {
        return error.BadCascadeReferenceShape;
    }
    if (phase_mask) |pm| if (pm.len != rows) return error.BadCascadeReferenceShape;
    const h_unit = try a.alloc(f32, s);
    defer a.free(h_unit);
    const q_mid = try a.alloc(f32, p.query_rank);
    defer a.free(q_mid);
    const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(p.hc_count));

    for (0..rows) |r| {
        const row_in = h_post1_bf16[r * s ..][0..s];
        for (0..p.hc_count) |lane| {
            rmsNormUnweightedRow(row_in[lane * d ..][0..d], h_unit[lane * d ..][0..d], p.eps);
        }
        var u_acc: f32 = w.u_gate_b[0];
        for (0..s) |j| u_acc += h_unit[j] * w.u_gate_w[j];
        const u_raw = sigmoid(u_acc);
        const active = if (phase_mask) |pm| pm[r] != 0 else true;
        out_u_t[r] = if (active) u_raw else 0.0;

        for (0..p.query_rank) |k| {
            const qd_row = w.query_down[k * s ..][0..s];
            var acc: f32 = 0.0;
            for (0..s) |j| acc += h_unit[j] * qd_row[j];
            q_mid[k] = silu(acc);
        }
        const q_out = out_q_hop2_bf16[r * d ..][0..d];
        for (0..d) |j| {
            var q_base: f32 = 0.0;
            for (0..p.hc_count) |lane| q_base += h_unit[lane * d + j];
            q_base *= inv_hc;
            const qu_row = w.query_up[j * p.query_rank ..][0..p.query_rank];
            var q_delta: f32 = 0.0;
            for (0..p.query_rank) |k| q_delta += q_mid[k] * qu_row[k];
            const val = q_base + q_delta;
            if (!std.math.isFinite(val)) return error.NonfiniteCascadeValue;
            q_out[j] = f32ToBf16(val);
        }
    }
}

/// Reference Hop-2 Stage 2: pure-FP32 router delta + softmax + deterministic top-k + renorm -> BF16 weights.
pub fn hop2Route(
    a: std.mem.Allocator,
    p: Hop2Params,
    w: Hop2Weights,
    rows: usize,
    q_hop2_bf16: []const u16,
    base_logits_bf16: []const u16,
    out_picks: []i32,
    out_weights_bf16: []u16,
) !void {
    const d = p.hidden_size;
    const e = p.num_experts;
    const k_top = p.top_k;
    if (k_top == 0 or k_top > 16 or k_top > e or
        q_hop2_bf16.len != rows * d or base_logits_bf16.len != rows * e or
        out_picks.len != rows * k_top or out_weights_bf16.len != rows * k_top or
        w.router_delta_down.len != p.router_rank * d or w.router_delta_up.len != e * p.router_rank)
    {
        return error.BadCascadeReferenceShape;
    }
    const mid = try a.alloc(f32, p.router_rank);
    defer a.free(mid);
    const logits = try a.alloc(f32, e);
    defer a.free(logits);
    const probs = try a.alloc(f32, e);
    defer a.free(probs);
    const taken = try a.alloc(bool, e);
    defer a.free(taken);

    for (0..rows) |r| {
        const q_row = q_hop2_bf16[r * d ..][0..d];
        const b_row = base_logits_bf16[r * e ..][0..e];
        for (0..p.router_rank) |m| {
            const rd_row = w.router_delta_down[m * d ..][0..d];
            var acc: f32 = 0.0;
            for (0..d) |j| acc += bf16ToF32(q_row[j]) * rd_row[j];
            mid[m] = silu(acc);
        }
        var max_v: f32 = -std.math.inf(f32);
        for (0..e) |ei| {
            const ru_row = w.router_delta_up[ei * p.router_rank ..][0..p.router_rank];
            var acc: f32 = 0.0;
            for (0..p.router_rank) |m| acc += mid[m] * ru_row[m];
            const lg = bf16ToF32(b_row[ei]) + boundTanh(acc, p.max_logit_delta);
            if (!std.math.isFinite(lg)) return error.NonfiniteCascadeValue;
            logits[ei] = lg;
            if (lg > max_v) max_v = lg;
        }
        var exp_sum: f32 = 0.0;
        for (0..e) |ei| {
            const ev = @exp(logits[ei] - max_v);
            probs[ei] = ev;
            exp_sum += ev;
        }
        for (0..e) |ei| probs[ei] /= exp_sum;

        @memset(taken, false);
        var top_vals: [16]f32 = undefined;
        var top_sum: f32 = 0.0;
        const p_out = out_picks[r * k_top ..][0..k_top];
        const w_out = out_weights_bf16[r * k_top ..][0..k_top];
        for (0..k_top) |slot| {
            var best_v: f32 = -std.math.inf(f32);
            var best_i: usize = 0;
            var found = false;
            for (0..e) |ei| {
                if (taken[ei]) continue;
                if (!found or probs[ei] > best_v) {
                    best_v = probs[ei];
                    best_i = ei;
                    found = true;
                }
            }
            taken[best_i] = true;
            p_out[slot] = @intCast(best_i);
            top_vals[slot] = best_v;
            top_sum += best_v;
        }
        for (0..k_top) |slot| {
            w_out[slot] = f32ToBf16(top_vals[slot] / top_sum);
        }
    }
}

/// Reference routed-only BF16 expert combine matching `q4_mix` without shared expert.
pub fn routedMixBf16(
    rows: usize,
    top_k: usize,
    hidden: usize,
    expert_out_bf16: []const u16,
    weights_bf16: []const u16,
    out_bf16: []u16,
) !void {
    if (expert_out_bf16.len != rows * top_k * hidden or
        weights_bf16.len != rows * top_k or
        out_bf16.len != rows * hidden)
    {
        return error.BadCascadeReferenceShape;
    }
    for (0..rows) |r| {
        for (0..hidden) |col| {
            var sum: f32 = 0.0;
            for (0..top_k) |j| {
                const slot = r * top_k + j;
                const prod = bf16ToF32(expert_out_bf16[slot * hidden + col]) * bf16ToF32(weights_bf16[slot]);
                sum += bf16ToF32(f32ToBf16(prod));
            }
            out_bf16[r * hidden + col] = f32ToBf16(sum);
        }
    }
}

/// Reference Hop-2 Stage 3: unweighted FP32 RMSNorm of `exp_out`, low-rank projection, and masked target-lane add.
pub fn hop2Inject(
    a: std.mem.Allocator,
    p: Hop2Params,
    w: Hop2Weights,
    rows: usize,
    h_post1_bf16: []const u16,
    exp_out_bf16: []const u16,
    u_t: []const f32,
    phase_mask: ?[]const u32,
    out_h_bf16: []u16,
) !void {
    const s = p.streamDim();
    const d = p.hidden_size;
    const nl = p.target_lanes.len;
    if (h_post1_bf16.len != rows * s or exp_out_bf16.len != rows * d or u_t.len != rows or
        out_h_bf16.len != rows * s or w.g_hop2.len != nl * d or
        w.out_down.len != p.out_rank * d or w.out_up.len != nl * d * p.out_rank)
    {
        return error.BadCascadeReferenceShape;
    }
    if (phase_mask) |pm| if (pm.len != rows) return error.BadCascadeReferenceShape;
    @memcpy(out_h_bf16, h_post1_bf16);

    const exp_unit = try a.alloc(f32, d);
    defer a.free(exp_unit);
    const proj = try a.alloc(f32, p.out_rank);
    defer a.free(proj);

    for (0..rows) |r| {
        if (phase_mask) |pm| if (pm[r] == 0) continue;
        rmsNormUnweightedRow(exp_out_bf16[r * d ..][0..d], exp_unit, p.eps);
        for (0..p.out_rank) |k| {
            const od_row = w.out_down[k * d ..][0..d];
            var acc: f32 = 0.0;
            for (0..d) |j| acc += exp_unit[j] * od_row[j];
            proj[k] = silu(acc);
        }
        const ur = u_t[r];
        for (p.target_lanes, 0..) |lane, li| {
            const dst_lane = out_h_bf16[r * s + @as(usize, lane) * d ..][0..d];
            for (0..d) |j| {
                const row_idx = li * d + j;
                const ou_row = w.out_up[row_idx * p.out_rank ..][0..p.out_rank];
                var delta: f32 = 0.0;
                for (0..p.out_rank) |k| delta += proj[k] * ou_row[k];
                const scaled_bf16 = f32ToBf16(ur * std.math.tanh(w.g_hop2[row_idx]) * delta);
                const updated = bf16ToF32(dst_lane[j]) + bf16ToF32(scaled_bf16);
                if (!std.math.isFinite(updated)) return error.NonfiniteCascadeValue;
                dst_lane[j] = f32ToBf16(updated);
            }
        }
    }
}
