//! Multi-pass Loop4-HC v3.0 forward graph with isolated per-pass states, Depth-AttnRes bridges and Prompt-Split fork.
const std = @import("std");
const shared = @import("hybrid_graph");
const cfg = @import("config.zig");
const graph = @import("graph.zig");
const qsa = @import("cuda_attention.zig");
const attention_plan = @import("attention_plan.zig");
const loop_cfg = @import("loop4hc_config.zig");
const loop_w = @import("loop4hc_weights.zig");

fn aligned(bytes: usize) !usize {
    const mask: usize = 255;
    return (try std.math.add(usize, bytes, mask)) & ~mask;
}

/// Persistent scratch bytes required for Loop4-HC multi-pass execution before `ops.layer_mark`.
pub fn scratchBytes(c: *const cfg.Config, adp: loop_cfg.Adapter, num_passes: usize, rows: usize) !usize {
    if (num_passes <= 1) return 0;
    const s = c.wide();
    const bf16_slot = try aligned(try std.math.mul(usize, try std.math.mul(usize, rows, s), 2));
    const extra = num_passes - 1;
    // anchor + T exits + 4*(T-1) mixer taps + out_tmp
    const bf16_count = 1 + num_passes + loop_cfg.mixer_count * extra + 1;
    var total = try std.math.mul(usize, bf16_count, bf16_slot);
    const tilde = try aligned(try std.math.mul(usize, try std.math.mul(usize, rows, s), 4));
    const cat = try aligned(try std.math.mul(usize, try std.math.mul(usize, rows, try std.math.mul(usize, 2, s)), 4));
    const rms = try aligned(try std.math.mul(usize, try std.math.mul(usize, rows, adp.hc_count), 4));
    const max_rank = @max(adp.entry_rank, adp.mixer_rank);
    const mid = try aligned(try std.math.mul(usize, try std.math.mul(usize, rows, max_rank), 4));
    total = try std.math.add(usize, total, tilde);
    total = try std.math.add(usize, total, cat);
    total = try std.math.add(usize, total, rms);
    total = try std.math.add(usize, total, mid);
    return total;
}

fn Mixed(comptime O: type) type {
    return struct { mixed: O.Tensor, injection: ?O.Tensor };
}

fn hyper(o: anytype, g: shared.Geometry, layer: usize, boundary: shared.Boundary, h: anytype, inject: bool) !Mixed(@TypeOf(o.*)) {
    const normed = try o.hcNorm(layer, boundary, h, g.hidden, g.eps);
    const down = try o.hcProject(layer, boundary, .down, normed);
    const low = try o.hcActivate(down, g.streams);
    const up = try o.hcProject(layer, boundary, .up, low);
    const mixed = try o.hcMix(up, normed, g.streams);
    const injection = if (inject) try o.hcInjection(try o.hcProject(layer, boundary, .inject, normed), g.streams) else null;
    return .{ .mixed = mixed, .injection = injection };
}

fn runLayer(
    o: anytype,
    g: shared.Geometry,
    phys: usize,
    state_slot: usize,
    run_ple: bool,
    state: anytype,
    tokens: []const u32,
    h_in: @TypeOf(o.*).Tensor,
) !@TypeOf(o.*).Tensor {
    var h = h_in;
    const layer = g.layers[phys];
    if (run_ple and layer.ple) h = try o.pleAt(phys, state_slot, state, tokens, h);
    const attention = try hyper(o, g, phys, .attention, h, true);
    const branch = switch (layer.kind) {
        .linear_attention => try o.deltaAt(phys, state_slot, state, attention.mixed),
        .indexed_attention => try o.indexedAt(phys, state_slot, state, attention.mixed),
    };
    h = try o.writeback(h, branch, attention.injection.?);
    const mlp = try hyper(o, g, phys, .mlp, h, true);
    const y = switch (layer.feed_forward) {
        .dense => try shared.dense(o, g, phys, mlp.mixed),
        .routed => try o.routed(phys, mlp.mixed),
    };
    h = try o.writeback(h, y, mlp.injection.?);
    try o.finishLayer(h);
    return h;
}

fn forkCoreState(
    backend: anytype,
    c: *const cfg.Config,
    adp: loop_cfg.Adapter,
    schedule: *const loop_cfg.Schedule,
    batch: anytype,
    problem: *cfg.Problem,
) !void {
    const t_passes = schedule.num_passes;
    const qsa_geom = try qsa.Geometry.of(c, problem);
    const kv_row = try std.math.mul(usize, try std.math.mul(usize, c.kv_heads, c.head_dim), 2);
    const idx_row = try std.math.mul(usize, c.index_dim, 2);
    for (adp.core_start..adp.core_end) |phys| {
        const src_slot = schedule.slotOf(0, phys) orelse return error.WrongStateLayout;
        for (1..t_passes) |t| {
            const dst_slot = schedule.slotOf(t, phys) orelse return error.WrongStateLayout;
            for (batch.segments()) |seg| {
                const st = seg.state;
                const src_l = st.layout.layers[src_slot];
                const dst_l = st.layout.layers[dst_slot];
                switch (c.kinds[phys]) {
                    .linear_attention => {
                        for (0..seg.tokens.len) |r| {
                            const sc = try st.row(r, src_l.conv);
                            const dc = try st.row(r, dst_l.conv);
                            try backend.copy(dc.buffer, dc.offset, sc.buffer, sc.offset, sc.len);
                            const sr = try st.row(r, src_l.recurrent);
                            const dr = try st.row(r, dst_l.recurrent);
                            try backend.copy(dr.buffer, dr.offset, sr.buffer, sr.offset, sr.len);
                        }
                        try st.captured(dst_slot);
                    },
                    .indexed_attention => {
                        const n = seg.tokens.len;
                        const plan = try attention_plan.Plan.init(qsa_geom, .{
                            .rows = n,
                            .start = st.base_pos,
                            .capacity = st.layout.capacity,
                            .eps = c.eps,
                        });
                        const kv_off = try std.math.mul(usize, st.base_pos, kv_row);
                        const kv_len = try std.math.mul(usize, n, kv_row);
                        try backend.copy(st.buffer, dst_l.key.offset + kv_off, st.buffer, src_l.key.offset + kv_off, kv_len);
                        try backend.copy(st.buffer, dst_l.value.offset + kv_off, st.buffer, src_l.value.offset + kv_off, kv_len);
                        const idx_off = try std.math.mul(usize, st.base_pos, idx_row);
                        const idx_len = try std.math.mul(usize, n, idx_row);
                        try backend.copy(st.buffer, dst_l.index.offset + idx_off, st.buffer, src_l.index.offset + idx_off, idx_len);
                        if (plan.pool_count > 0) {
                            const pool_off = try std.math.mul(usize, plan.first_pool, idx_row);
                            const pool_len = try std.math.mul(usize, plan.pool_count, idx_row);
                            try backend.copy(st.buffer, dst_l.pooled.offset + pool_off, st.buffer, src_l.pooled.offset + pool_off, pool_len);
                        }
                        try st.captured(dst_slot);
                    },
                }
            }
        }
    }
}

/// Run Loop4-HC v3.0 multi-pass forward (`apply_bridges == false` runs Prompt-Split single-pass Core + state fork).
pub fn forward(ops: anytype, runtime: anytype, batch: anytype, tokens: []const u32, apply_bridges: bool) !@TypeOf(ops.*).Tensor {
    const Tensor = @TypeOf(ops.*).Tensor;
    const c = ops.model.c;
    const adp = runtime.adapter;
    const schedule = &runtime.schedule;
    const t_passes = schedule.num_passes;
    if (tokens.len == 0) return error.EmptyForward;
    if (t_passes < 2 or t_passes > loop_cfg.max_trained_passes_limit) return error.BadLoopCount;
    if (batch.layers() != schedule.len) return error.WrongStateLayout;
    for (tokens) |tok| if (tok >= c.vocab) return error.TokenOutOfRange;

    try batch.admit(tokens.len);
    errdefer batch.poison();

    var ls: [cfg.max_layers]graph.Layer = undefined;
    const geometry = try graph.geometry(c, try graph.layers(c, &ls));
    const backend = ops.scratch.backend;
    var h = try ops.embed(tokens, c.hidden, c.streams);
    const rows = h.rows;
    const s = c.wide();
    const bytes_h = try h.bytes();

    var anchor: Tensor = undefined;
    var exits: [loop_cfg.max_trained_passes_limit]Tensor = undefined;
    var taps: [loop_cfg.mixer_count][loop_w.max_extra_slots]Tensor = undefined;
    var out_tmp: Tensor = undefined;
    var tilde: Tensor = undefined;
    var cat: Tensor = undefined;
    var base_rms: Tensor = undefined;
    var mid: Tensor = undefined;

    if (apply_bridges) {
        anchor = try ops.scratch.take(rows, s, .bf16);
        for (0..t_passes) |t| exits[t] = try ops.scratch.take(rows, s, .bf16);
        for (0..loop_cfg.mixer_count) |m| {
            for (0..t_passes - 1) |t| taps[m][t] = try ops.scratch.take(rows, s, .bf16);
        }
        out_tmp = try ops.scratch.take(rows, s, .bf16);
        tilde = try ops.scratch.take(rows, s, .f32);
        cat = try ops.scratch.take(rows, 2 * s, .f32);
        base_rms = try ops.scratch.take(rows, adp.hc_count, .f32);
        mid = try ops.scratch.take(rows, @max(adp.entry_rank, adp.mixer_rank), .f32);
        ops.layer_mark = ops.scratch.used;
    }

    const steps = schedule.slice();
    for (steps[0..adp.core_start]) |step| {
        h = try runLayer(ops, geometry, step.physical_layer, step.state_slot, true, batch, tokens, h);
    }

    const core_len = adp.coreLen();
    if (!apply_bridges) {
        for (steps[adp.core_start .. adp.core_start + core_len]) |step| {
            h = try runLayer(ops, geometry, step.physical_layer, step.state_slot, true, batch, tokens, h);
        }
        try forkCoreState(backend, c, adp, schedule, batch, ops.problem);
    } else {
        for (0..t_passes) |t| {
            if (t == 0) {
                try backend.copy(anchor.buffer, anchor.offset, h.buffer, h.offset, bytes_h);
            } else {
                try ops.gpu.loop4hcWorkspaceEntry(&runtime.weights, t - 1, anchor, exits[0..t], tilde, cat, base_rms, mid, out_tmp);
                try backend.copy(h.buffer, h.offset, out_tmp.buffer, out_tmp.offset, bytes_h);
            }
            const pass_base = adp.core_start + t * core_len;
            for (steps[pass_base .. pass_base + core_len]) |step| {
                h = try runLayer(ops, geometry, step.physical_layer, step.state_slot, t == 0, batch, tokens, h);
                if (adp.mixerIndex(step.physical_layer)) |m| {
                    if (t >= 1) {
                        try ops.gpu.loop4hcCrossPassMixer(&runtime.weights, m, t - 1, h, taps[m][0..t], tilde, cat, base_rms, mid, out_tmp);
                        try backend.copy(h.buffer, h.offset, out_tmp.buffer, out_tmp.offset, bytes_h);
                    }
                    if (t + 1 < t_passes) {
                        try backend.copy(taps[m][t].buffer, taps[m][t].offset, h.buffer, h.offset, bytes_h);
                    }
                }
            }
            try backend.copy(exits[t].buffer, exits[t].offset, h.buffer, h.offset, bytes_h);
        }
        if (adp.loop_cd_omega > 0) {
            try ops.gpu.loop4hcCdHidden(exits[t_passes - 1], exits[0], adp.loop_cd_omega, adp.rms_eps, out_tmp);
            try backend.copy(h.buffer, h.offset, out_tmp.buffer, out_tmp.offset, bytes_h);
        }
    }

    const coda_start = adp.core_start + t_passes * core_len;
    for (steps[coda_start..steps.len]) |step| {
        h = try runLayer(ops, geometry, step.physical_layer, step.state_slot, true, batch, tokens, h);
    }

    const readout = try hyper(ops, geometry, 0, .readout, h, false);
    const logits = try ops.head(readout.mixed);
    try batch.advanced(tokens);
    return logits;
}
