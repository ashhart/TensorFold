//! Single-pass HC-Cascade v4.0 forward graph (1.00x KV/GDN) and engine runtime admission helpers.
const std = @import("std");
const shared = @import("hybrid_graph");
const cfg = @import("config.zig");
const graph = @import("graph.zig");
const admission = @import("native_admission.zig");
const cascade_cfg = @import("hc_cascade_config.zig");
const cascade_w = @import("hc_cascade_weights.zig");
const metal_cascade = @import("metal_hc_cascade.zig");
const state_layout_mod = @import("state_layout.zig");

fn aligned(bytes: usize) !usize {
    const mask: usize = 255;
    return (try std.math.add(usize, bytes, mask)) & ~mask;
}

/// Extra scratch bytes required by HC-Cascade v4.0 over Stock Qwen4-MoE for up to `rows` rows.
pub fn scratchBytes(c: *const cfg.Config, adp: cascade_cfg.Adapter, rows: usize) !usize {
    const s = c.wide();
    const d = c.hidden;
    const max_rank = @max(@max(adp.router_refine_rank, adp.hop2_query_rank), @max(adp.hop2_router_rank, adp.hop2_out_rank));
    var total: usize = 0;
    total = try std.math.add(usize, total, try aligned(try std.math.mul(usize, rows, @sizeOf(u32)))); // phase_mask
    total = try std.math.add(usize, total, try aligned(try std.math.mul(usize, try std.math.mul(usize, rows, s), 4))); // h_unit
    total = try std.math.add(usize, total, try aligned(try std.math.mul(usize, rows, 4))); // u_t
    total = try std.math.add(usize, total, try aligned(try std.math.mul(usize, try std.math.mul(usize, rows, max_rank), 4))); // mid
    total = try std.math.add(usize, total, try aligned(try std.math.mul(usize, try std.math.mul(usize, rows, d), 2))); // q_hop2
    total = try std.math.add(usize, total, try aligned(try std.math.mul(usize, try std.math.mul(usize, rows, d), 4))); // exp_unit
    // Reserve one extra routed pass's scratch so Hop-2 can run after Hop-1 without rewinding `h_post1`.
    const slots = try std.math.mul(usize, rows, c.top_k);
    const exp_w = try std.math.add(usize, d, c.intermediate);
    const slot_bytes = try std.math.add(usize, 6, try std.math.mul(usize, exp_w, 2));
    const hop2_route = try std.math.mul(usize, rows, try std.math.mul(usize, try std.math.add(usize, c.experts, d), 2));
    total = try std.math.add(usize, total, try aligned(try std.math.mul(usize, slots, slot_bytes)));
    total = try std.math.add(usize, total, try aligned(hop2_route));
    total = try std.math.add(usize, total, 4096);
    return total;
}

pub fn Runtime(comptime B: type) type {
    return struct {
        adapter: cascade_cfg.Adapter,
        think: cascade_cfg.ThinkTokens,
        phase_gated: bool,
        weights: cascade_w.DeviceWeights(B),

        pub fn deinitDrained(self: *@This(), backend: *B) void {
            self.weights.deinitDrained(backend);
            self.* = undefined;
        }
    };
}

pub const Plan = struct {
    adapter: cascade_cfg.Adapter,
    think: cascade_cfg.ThinkTokens,
    phase_gated: bool,
    safetensors_path: []u8,
    weight_bytes: usize,
    scratch_bytes: usize,

    pub fn deinit(self: *Plan, a: std.mem.Allocator) void {
        a.free(self.safetensors_path);
        self.* = undefined;
    }
};

/// Discover and validate an HC-Cascade v4.0 adapter during `Engine.open` before any device allocation.
pub fn planOpen(
    comptime G: type,
    a: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
    c: *const cfg.Config,
    o: admission.Options,
    want_loops: usize,
    p: *cfg.Problem,
) !?Plan {
    var discovered = cascade_w.discover(a, io, dir, c.root, o.hc_cascade) catch |err| {
        const msg: []const u8 = switch (err) {
            error.HcCascadeSidecarMissing => "hc_cascade sidecar missing",
            error.BadHcCascadeConfig, error.BadHcCascadeRange, error.BadHcCascadeTargetLanes => "hc_cascade config invalid",
            error.BadHcCascadeSidecar => "hc_cascade sidecar path invalid",
            else => return err,
        };
        return p.reject(msg);
    };
    errdefer if (discovered) |*d| d.deinit(a);
    const d = discovered orelse return null;
    if (want_loops > 1) return p.reject("hc_cascade cannot combine with --loops > 1");
    if (comptime !@hasDecl(G, "loadHcCascade")) return p.reject("hc_cascade requires Metal backend");
    const adp = d.adapter;
    if (c.experts == 0) return p.reject("hc_cascade requires Qwen4-MoE");
    if (adp.num_hidden_layers != c.layers or adp.hidden_size != c.hidden or
        adp.hc_count != c.streams or adp.num_experts != c.experts or adp.top_k != c.top_k)
    {
        return p.reject("hc_cascade geometry mismatch");
    }
    if (adp.num_experts > metal_cascade.max_experts or adp.top_k > metal_cascade.max_top_k or
        adp.hop2_router_rank > metal_cascade.max_router_rank)
    {
        return p.reject("hc_cascade kernel geometry limit");
    }
    if (o.capacity == 0 or o.capacity > c.context or o.capacity > std.math.maxInt(i32)) return p.reject("--context");
    const w_bytes = try cascade_w.deviceBytes(adp);
    const s_bytes = try scratchBytes(c, adp, try admission.maxBatchRows(o));
    const phase_gated = o.hc_cascade_phase_gated orelse adp.phase_gated;
    const think = cascade_cfg.resolveThinkTokens(a, io, dir, adp, c.vocab);
    const owned_path = d.safetensors_path;
    discovered = null;
    return .{
        .adapter = adp,
        .think = think,
        .phase_gated = phase_gated,
        .safetensors_path = owned_path,
        .weight_bytes = w_bytes,
        .scratch_bytes = s_bytes,
    };
}

pub fn makePlan(
    c: *const cfg.Config,
    backend_kind: admission.Backend,
    base_weights: u64,
    hc_plan: Plan,
    o: admission.Options,
    p: *cfg.Problem,
) !admission.Plan {
    // Strictly 1.00x KV cache and 1.00x GDN state layout (no extra layer slots).
    const layout = try state_layout_mod.Layout.ofMode(c, o.capacity, backend_kind == .cuda);
    return admission.Plan.makeWithLayout(
        c,
        backend_kind,
        try std.math.add(u64, base_weights, hc_plan.weight_bytes),
        layout,
        hc_plan.scratch_bytes,
        o,
        p,
    );
}

pub fn loadRuntime(comptime G: type, a: std.mem.Allocator, io: std.Io, gpu: *G, backend: *G.Storage, plan: Plan) !Runtime(G.Storage) {
    if (comptime !@hasDecl(G, "loadHcCascade")) unreachable;
    try gpu.loadHcCascade(a);
    const dw = try cascade_w.DeviceWeights(G.Storage).load(a, io, backend, plan.safetensors_path, plan.adapter);
    return .{
        .adapter = plan.adapter,
        .think = plan.think,
        .phase_gated = plan.phase_gated,
        .weights = dw,
    };
}

/// Salt the prompt-cache key with the active HC-Cascade v4.0 adapter digest and gating mode.
pub fn modeKey(rt: anytype, h: *std.crypto.hash.sha2.Sha256) void {
    h.update("hc-cascade-v4.0\x00");
    const pg: u8 = @intFromBool(rt.phase_gated);
    h.update(&.{pg});
    h.update(&rt.weights.digest);
}

/// Stage per-row 0/1 masks across batch segments and return whether any row needs HC-Cascade execution.
pub fn stageBatchMasks(
    e: anytype,
    rt: anytype,
    items: anytype,
    is_prefill: bool,
    out_masks: []u32,
) !bool {
    const eos = e.c.eos[0..e.c.eos_count];
    var off: usize = 0;
    var any_active = false;
    for (items) |item| {
        const slot = try e.slotOf(item.state);
        const n = item.tokens.len;
        const active = slot.phase.stage(item.tokens, is_prefill, rt.phase_gated, rt.think, eos, out_masks[off..][0..n]);
        any_active = any_active or active;
        off += n;
    }
    return any_active;
}

/// Non-mutating check of whether a batch would have any active cascade row (used before fused argmax).
pub fn peekBatchActive(e: anytype, rt: anytype, items: anytype) !bool {
    if (!rt.phase_gated) return true;
    const eos = e.c.eos[0..e.c.eos_count];
    for (items) |item| {
        const slot = try e.slotOf(item.state);
        var cur = slot.phase.in_think;
        for (item.tokens) |tok| {
            const st = cascade_cfg.stepToken(cur, tok, rt.think, eos);
            if (st.active) return true;
            cur = st.next_in_think;
        }
    }
    return false;
}

/// True when `e` may execute fused greedy argmax without bypassing active HC-Cascade rows.
pub fn allowFusedArgmax(e: anytype, items: anytype) bool {
    if (!e.canFusedArgmax()) return false;
    if (comptime !@hasField(@TypeOf(e.*), "hc_cascade")) return true;
    const rt = if (e.hc_cascade) |*r| r else return true;
    return !(peekBatchActive(e, rt, items) catch true);
}

/// Stage phase masks and dispatch either the exact Stock fast-path (all inactive) or HC-Cascade v4.0.
pub fn dispatch(
    ops: anytype,
    e: anytype,
    rt: anytype,
    geometry: anytype,
    batch: anytype,
    tokens: []const u32,
    items: anytype,
    is_prefill: bool,
) !@TypeOf(ops.*).Tensor {
    const masks = try e.a.alloc(u32, tokens.len);
    defer e.a.free(masks);
    const any_active = try stageBatchMasks(e, rt, items, is_prefill, masks);
    if (!any_active) return graph.forward(ops, geometry, batch, tokens);
    return forward(ops, rt, batch, tokens, masks);
}

/// Stage an inactive batch for `forwardGreedy`, rejecting if any row requires HC-Cascade.
pub fn admitGreedy(e: anytype, rt: anytype, items: anytype, count: usize) !void {
    const masks = try e.a.alloc(u32, count);
    defer e.a.free(masks);
    if (try stageBatchMasks(e, rt, items, false, masks)) return error.Qwen4FusedArgmaxUnavailable;
}

fn Mixed(comptime O: type) type {
    return struct { mixed: O.Tensor, injection: ?O.Tensor };
}

fn hyperNoCapture(o: anytype, g: shared.Geometry, layer: usize, boundary: shared.Boundary, h: anytype, inject: bool) !Mixed(@TypeOf(o.*)) {
    if (@hasDecl(@TypeOf(o.*), "hyper")) {
        if (try o.hyper(layer, boundary, h, inject)) |done| return .{ .mixed = done.mixed, .injection = done.injection };
    }
    const normed = try o.hcNorm(layer, boundary, h, g.hidden, g.eps);
    const low = try shared.downAct(o, layer, boundary, normed, g.streams);
    const mixed = try shared.upMix(o, layer, boundary, low, normed, g.streams);
    const injection = if (inject) try o.hcInjection(try o.hcProject(layer, boundary, .inject, normed), g.streams) else null;
    return .{ .mixed = mixed, .injection = injection };
}

/// Execute single-pass 40-layer Qwen4-MoE with HC-Cascade v4.0 router refinement (`L12..39`) and Hop-2 (`L12..27`).
pub fn forward(ops: anytype, rt: anytype, batch: anytype, tokens: []const u32, phase_masks: []const u32) !@TypeOf(ops.*).Tensor {
    const c = ops.model.c;
    const adp = rt.adapter;
    if (tokens.len == 0 or phase_masks.len != tokens.len) return error.EmptyForward;
    if (batch.layers() != c.layers) return error.WrongStateLayout;
    for (tokens) |tok| if (tok >= c.vocab) return error.TokenOutOfRange;

    try batch.admit(tokens.len);
    errdefer batch.poison();

    var ls: [cfg.max_layers]graph.Layer = undefined;
    const g = try graph.geometry(c, try graph.layers(c, &ls));
    var h = try ops.embed(tokens, c.hidden, c.streams);
    const rows = h.rows;
    const s = c.wide();
    const d = c.hidden;
    const max_rank = @max(@max(adp.router_refine_rank, adp.hop2_query_rank), @max(adp.hop2_router_rank, adp.hop2_out_rank));

    // Allocate persistent cascade workspaces before setting `layer_mark` so layer rewinds preserve them.
    const mask_t = try ops.scratch.take(rows, 1, .i32);
    try ops.scratch.backend.write(mask_t.buffer, mask_t.offset, std.mem.sliceAsBytes(phase_masks));
    const h_unit = try ops.scratch.take(rows, s, .f32);
    const u_t = try ops.scratch.take(rows, 1, .f32);
    const mid = try ops.scratch.take(rows, max_rank, .f32);
    const q_hop2 = try ops.scratch.take(rows, d, .bf16);
    const exp_unit = try ops.scratch.take(rows, d, .f32);
    ops.layer_mark = ops.scratch.used;

    for (g.layers, 0..) |layer, i| {
        if (layer.ple) h = try ops.ple(i, batch, tokens, h);
        const attention = try hyperNoCapture(ops, g, i, .attention, h, true);
        const branch = switch (layer.kind) {
            .linear_attention => try ops.delta(i, batch, attention.mixed),
            .indexed_attention => try ops.indexed(i, batch, attention.mixed),
        };
        h = try ops.writeback(h, branch, attention.injection.?);

        const refine_idx = adp.routerRefineIndex(i);
        const hop2_idx = adp.hop2Index(i);
        if (refine_idx == null and hop2_idx == null) {
            const mlp = try hyperNoCapture(ops, g, i, .mlp, h, true);
            const y = switch (layer.feed_forward) {
                .dense => try shared.dense(ops, g, i, mlp.mixed),
                .routed => try ops.routed(i, mlp.mixed),
            };
            h = try ops.writeback(h, y, mlp.injection.?);
        } else {
            const normed = try ops.hcNorm(i, .mlp, h, g.hidden, g.eps);
            const low = try shared.downAct(ops, i, .mlp, normed, g.streams);
            const mixed = try shared.upMix(ops, i, .mlp, low, normed, g.streams);
            const injection = try ops.hcInjection(try ops.hcProject(i, .mlp, .inject, normed), g.streams);
            const l = ops.model.layers[i];
            const G = @TypeOf(ops.gpu.*);
            if (comptime !@hasDecl(G, "hc_cascade_ops")) unreachable;
            const y = if (refine_idx) |ri| blk: {
                try ops.at(.router);
                const router_w = l.router orelse return error.Qwen4RoutedLayer;
                const base_logits = try ops.project(router_w, mixed);
                try G.hc_cascade_ops.routerRefine(ops.gpu, &rt.weights, ri, normed, base_logits, mask_t, mid, base_logits);
                break :blk try ops.routedWithLogits(i, mixed, base_logits);
            } else try ops.routed(i, mixed);
            h = try ops.writeback(h, y, injection);

            if (hop2_idx) |hi| {
                // Hop-1 temporaries are dead after writeback; reuse layer scratch for Hop-2 experts.
                try ops.scratch.rewind(ops.layer_mark);
                const router_w = l.router orelse return error.Qwen4RoutedLayer;
                try G.hc_cascade_ops.hop2Query(ops.gpu, &rt.weights, hi, h, mask_t, h_unit, u_t, mid, q_hop2);
                const base_logits_h2 = try ops.project(router_w, q_hop2);
                const picks_h2 = try ops.scratch.take(rows, c.top_k, .i32);
                const weights_h2 = try ops.scratch.take(rows, c.top_k, .bf16);
                try G.hc_cascade_ops.hop2Route(ops.gpu, &rt.weights, hi, q_hop2, base_logits_h2, mid, picks_h2, weights_h2);
                const exp_out = try ops.routedOnly(i, q_hop2, picks_h2, weights_h2);
                try G.hc_cascade_ops.hop2Inject(ops.gpu, &rt.weights, hi, exp_out, u_t, mask_t, exp_unit, mid, h);
            }
        }
        try ops.finishLayer(h);
    }

    const readout = try hyperNoCapture(ops, g, 0, .readout, h, false);
    const logits = try ops.head(readout.mixed);
    try batch.advanced(tokens);
    return logits;
}
