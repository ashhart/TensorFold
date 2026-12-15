//! Fixed-K-order grouped MoE SwiGLU executor and ascending-expert-ID scatter-reduce oracle.
const std = @import("std");
const plan = @import("plan.zig");

pub const ExpertWeights = struct {
    gate: []const f32,
    up: []const f32,
    down: []const f32,

    pub fn expertGate(w: ExpertWeights, shape: plan.Shape, expert_id: usize) []const f32 {
        const stride = shape.intermediate * shape.hidden;
        return w.gate[expert_id * stride ..][0..stride];
    }

    pub fn expertUp(w: ExpertWeights, shape: plan.Shape, expert_id: usize) []const f32 {
        const stride = shape.intermediate * shape.hidden;
        return w.up[expert_id * stride ..][0..stride];
    }

    pub fn expertDown(w: ExpertWeights, shape: plan.Shape, expert_id: usize) []const f32 {
        const stride = shape.hidden * shape.intermediate;
        return w.down[expert_id * stride ..][0..stride];
    }
};

pub const Mutations = struct {
    non_ascending_scatter: bool = false,
    batch_dependent_k_split: bool = false,
};

pub const ExecStats = struct {
    active_lanes: usize,
    active_experts: usize,
    total_assignments: usize,
    gate_split_k: usize,
    down_split_k: usize,

    pub fn avgLanesPerActiveExpert(s: ExecStats) f64 {
        if (s.active_experts == 0) return 0.0;
        return @as(f64, @floatFromInt(s.total_assignments)) / @as(f64, @floatFromInt(s.active_experts));
    }
};

// Strict FP32 dot product following a weight-shape-only K-split and fixed left-to-right slice reduction.
pub fn fixedDotF32(x: []const f32, w: []const f32, sched: plan.KSchedule, split_override: ?usize) !f32 {
    @setFloatMode(.strict);
    const schedule = if (split_override) |n| try sched.withSplits(n) else sched;
    const splits = schedule.split_k;
    if (splits == 0 or splits > 8) return error.InvalidShape;
    if (x.len != sched.k_dim or w.len != sched.k_dim) return error.InvalidTensorShape;
    var partials: [8]f32 = @splat(0.0);
    for (0..splits) |s| {
        const bounds = try schedule.sliceBounds(s);
        const start = bounds.start;
        const end = bounds.end;
        var acc: f32 = 0.0;
        var k = start;
        while (k < end) : (k += 1) {
            acc += x[k] * w[k];
        }
        partials[s] = acc;
    }
    var sum: f32 = 0.0;
    for (0..splits) |s| sum += partials[s];
    return sum;
}

fn siluF32(x: f32) f32 {
    @setFloatMode(.strict);
    return x / (1.0 + @exp(-x));
}

fn evalExpertSwiGLU(
    x_row: []const f32,
    w_gate: []const f32,
    w_up: []const f32,
    w_down: []const f32,
    shape: plan.Shape,
    gate_sched: plan.KSchedule,
    down_sched: plan.KSchedule,
    gate_split_override: ?usize,
    down_split_override: ?usize,
    act_scratch: []f32,
    out_row: []f32,
) !void {
    @setFloatMode(.strict);
    for (0..shape.intermediate) |m| {
        const g_row = w_gate[m * shape.hidden ..][0..shape.hidden];
        const u_row = w_up[m * shape.hidden ..][0..shape.hidden];
        const g = try fixedDotF32(x_row, g_row, gate_sched, gate_split_override);
        const u = try fixedDotF32(x_row, u_row, gate_sched, gate_split_override);
        act_scratch[m] = siluF32(g) * u;
    }
    for (0..shape.hidden) |h| {
        const d_row = w_down[h * shape.intermediate ..][0..shape.intermediate];
        out_row[h] = try fixedDotF32(act_scratch[0..shape.intermediate], d_row, down_sched, down_split_override);
    }
}

pub fn executeGrouped(
    gpa: std.mem.Allocator,
    weights: ExpertWeights,
    inputs: []const f32,
    routes_by_row: []const plan.Route,
    active_lanes: usize,
    shape: plan.Shape,
    out_hidden: []f32,
    mutations: Mutations,
) !ExecStats {
    @setFloatMode(.strict);
    const layout = try plan.ScratchLayout.compute(shape, active_lanes);
    if (inputs.len != layout.final_out_bytes / @sizeOf(f32) or out_hidden.len != layout.final_out_bytes / @sizeOf(f32)) {
        return error.InvalidTensorShape;
    }
    const expert_words = try plan.mul(shape.intermediate, shape.hidden);
    const weight_words = try plan.mul(shape.experts, expert_words);
    if (weights.gate.len != weight_words or weights.up.len != weight_words or weights.down.len != weight_words) return error.InvalidTensorShape;
    var grouped = try plan.buildGroupedBatch(gpa, shape, routes_by_row, active_lanes);
    defer grouped.deinit();

    const gate_sched = try plan.KSchedule.fixed(shape.hidden, plan.k_tile_size);
    const down_sched = try plan.KSchedule.fixed(shape.intermediate, plan.k_tile_size);
    const gate_override: ?usize = if (mutations.batch_dependent_k_split and active_lanes > 1) 1 else null;
    const down_override: ?usize = if (mutations.batch_dependent_k_split and active_lanes > 1) 1 else null;

    const per_route_out = try gpa.alloc(f32, layout.per_route_out_bytes / @sizeOf(f32));
    defer gpa.free(per_route_out);
    const act_scratch = try gpa.alloc(f32, shape.intermediate);
    defer gpa.free(act_scratch);

    // Stage 1: Grouped per-expert execution reusing expert weights across all active lanes hitting expert e.
    for (0..shape.experts) |e| {
        const bucket = try grouped.expertSlice(e);
        if (bucket.len == 0) continue;
        const w_gate = weights.expertGate(shape, e);
        const w_up = weights.expertUp(shape, e);
        const w_down = weights.expertDown(shape, e);
        for (bucket) |item| {
            const x_row = inputs[@as(usize, item.row) * shape.hidden ..][0..shape.hidden];
            const slot_idx = @as(usize, item.row) * shape.top_k + @as(usize, item.route_slot);
            const dst = per_route_out[slot_idx * shape.hidden ..][0..shape.hidden];
            try evalExpertSwiGLU(
                x_row,
                w_gate,
                w_up,
                w_down,
                shape,
                gate_sched,
                down_sched,
                gate_override,
                down_override,
                act_scratch,
                dst,
            );
        }
    }

    // Stage 2: Deterministic scatter-reduce in strictly ascending expert-ID order (never arrival order).
    @memset(out_hidden, 0.0);
    for (0..active_lanes) |r| {
        const row_routes = try grouped.rowCanonicalRoutes(r);
        const dst = out_hidden[r * shape.hidden ..][0..shape.hidden];
        if (!mutations.non_ascending_scatter) {
            for (0..shape.top_k) |slot| {
                const w = row_routes[slot].weight;
                const src = per_route_out[(r * shape.top_k + slot) * shape.hidden ..][0..shape.hidden];
                for (0..shape.hidden) |h| dst[h] += w * src[h];
            }
        } else {
            // Planted fault: descending expert-ID scatter order violates strict ascending FP32 accumulation.
            var rev: usize = shape.top_k;
            while (rev > 0) {
                rev -= 1;
                const w = row_routes[rev].weight;
                const src = per_route_out[(r * shape.top_k + rev) * shape.hidden ..][0..shape.hidden];
                for (0..shape.hidden) |h| dst[h] += w * src[h];
            }
        }
    }

    return .{
        .active_lanes = active_lanes,
        .active_experts = grouped.active_experts,
        .total_assignments = layout.max_assignments,
        .gate_split_k = gate_override orelse gate_sched.split_k,
        .down_split_k = down_override orelse down_sched.split_k,
    };
}

pub fn executeSolo(
    gpa: std.mem.Allocator,
    weights: ExpertWeights,
    x_row: []const f32,
    row_routes: []const plan.Route,
    shape: plan.Shape,
    out_hidden: []f32,
) !void {
    _ = try executeGrouped(gpa, weights, x_row, row_routes, 1, shape, out_hidden, .{});
}

pub fn argmaxToken(hidden: []const f32, lm_head: []const f32, vocab: usize) u32 {
    @setFloatMode(.strict);
    var best_id: u32 = 0;
    var best_val: f32 = -std.math.inf(f32);
    for (0..vocab) |v| {
        const row = lm_head[v * hidden.len ..][0..hidden.len];
        var acc: f32 = 0.0;
        for (0..hidden.len) |h| acc += hidden[h] * row[h];
        if (acc > best_val) {
            best_val = acc;
            best_id = @intCast(v);
        }
    }
    return best_id;
}
