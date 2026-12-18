//! Batched CFG and single-branch GPU-resident denoising steps for MOSS-Image on Metal, with optional TeaCache.
const std = @import("std");
const mtl = @import("metal");
const cfg = @import("config.zig");
const host = @import("host.zig");
const wts = @import("weights.zig");
const ks = @import("kernels.zig");
const tf = @import("transformer.zig");
const model = @import("model.zig");
const Ref = @import("../../core/qwen_vl/weights.zig").Ref;

const Model = model.Model;
const Prompt = model.Prompt;
const Scratch = model.Scratch;
const StepOpts = model.StepOpts;
const Timing = model.Timing;
const Modulated = tf.Modulated;
const H = cfg.hidden;
const F = cfg.ffn;

const PairViews = struct {
    x: Ref,
    xn: Ref,
    att: Ref,
    y: Ref,
    ug: Ref,
    s: Ref,
    q: Ref,
    k_: Ref,
    v: Ref,
    sums: Ref,
    lat: Ref,
    vel2: Ref,
};

fn pairViews(t: *Model, n_c: usize, n_u: usize) !PairViews {
    const R = t.image;
    const n_both = n_c + n_u;
    const n_max = @max(n_c, n_u);
    const sizes = [_]usize{
        try Scratch.mul(n_both, H * 2), // x
        try Scratch.mul(n_both, H * 2), // xn
        try Scratch.mul(n_both, H * 2), // att
        try Scratch.mul(n_both, H * 2), // y
        try Scratch.mul(n_both, 2 * F * 2), // ug
        try Scratch.mul(n_both, F * 2), // s
        try Scratch.mul(n_max, H * 2), // q
        try Scratch.mul(n_max, H * 2), // k_
        try Scratch.mul(n_max, H * 2), // v
        try Scratch.mul(R, H * 4), // sums (video_in)
        try Scratch.mul(R, cfg.channels * 2), // lat
        try Scratch.mul(2 * R, cfg.channels * 2), // vel2 (cond + uncond)
    };
    var need: usize = 0;
    for (sizes) |sz| need = try Scratch.add(need, std.mem.alignForward(usize, sz, 256));
    if (need > t.capacity) {
        const grown = try t.device.buffer(need, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        t.scratch.deinit();
        t.scratch = grown;
        t.capacity = need;
        // Re-place single views so later single calls stay valid on the grown buffer.
        const single_plan = try Scratch.of(t.max_text, R);
        t.place(single_plan);
    }
    var pv: PairViews = undefined;
    var at: usize = 0;
    const ptrs = [_]*Ref{ &pv.x, &pv.xn, &pv.att, &pv.y, &pv.ug, &pv.s, &pv.q, &pv.k_, &pv.v, &pv.sums, &pv.lat, &pv.vel2 };
    for (ptrs, sizes) |dst, sz| {
        dst.* = .{ .buf = t.scratch, .off = at };
        at += std.mem.alignForward(usize, sz, 256);
    }
    return pv;
}

fn normAt(t: *const Model, e: mtl.ComputeEncoder, x: Ref, w: Ref, m: ?Modulated, xn: Ref, rows: usize) void {
    const s = if (m) |v| t.vec(v.scale) else t.vec(.ones);
    const b = if (m) |v| t.vec(v.shift) else t.vec(.ones);
    ks.norm(e, t.k.get("mi_norm"), x, w, s, b, xn, rows, H, cfg.eps, m != null);
}

fn gateAddAt(t: *const Model, e: mtl.ComputeEncoder, x: Ref, y: Ref, gate: host.Vector, rows: usize) void {
    ks.gateAdd(e, t.k.get("mi_gate_add"), x, y, t.vec(gate), rows, H);
}

fn gateAddNormAt(t: *const Model, e: mtl.ComputeEncoder, x: Ref, y: Ref, gate: host.Vector, w: Ref, m: ?Modulated, xn: Ref, rows: usize) void {
    const s = if (m) |v| t.vec(v.scale) else t.vec(.ones);
    const b = if (m) |v| t.vec(v.shift) else t.vec(.ones);
    ks.gateAddNorm(e, t.k.get("mi_gate_add_norm"), x, y, t.vec(gate), w, s, b, xn, rows, H, cfg.eps, m != null);
}

const TeaViews = struct {
    prev_mod: Ref,
    xin: Ref,
    res_c: Ref,
    res_u: Ref,
    l1: Ref,
};
const tc_l1_groups: usize = 128;

fn teaViews(t: *Model) !TeaViews {
    const R = t.image;
    const img_bytes = try Scratch.mul(R, H * 2);
    const l1_bytes = tc_l1_groups * 2 * 4;
    const sizes = [_]usize{ img_bytes, img_bytes, img_bytes, img_bytes, l1_bytes };
    var need: usize = 0;
    for (sizes) |sz| need = try Scratch.add(need, std.mem.alignForward(usize, sz, 256));
    if (t.tc_buf == null or need > t.tc_cap) {
        const grown = try t.device.buffer(need, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        if (t.tc_buf) |old| old.deinit();
        t.tc_buf = grown;
        t.tc_cap = need;
    }
    var tv: TeaViews = undefined;
    var at: usize = 0;
    const ptrs = [_]*Ref{ &tv.prev_mod, &tv.xin, &tv.res_c, &tv.res_u, &tv.l1 };
    for (ptrs, sizes) |dst, sz| {
        dst.* = .{ .buf = t.tc_buf.?, .off = at };
        at += std.mem.alignForward(usize, sz, 256);
    }
    return tv;
}

fn updateLatents(t: *const Model, e: mtl.ComputeEncoder, cond_vel: Ref, uncond_vel: Ref, guidance: f32, dt: f32, sigma_next: f32, opts: StepOpts) void {
    const count = t.image * cfg.channels;
    const lat_f32: Ref = .{ .buf = t.lat_f32_buf };
    const prev_f32: Ref = .{ .buf = t.preview_f32_buf };
    if (opts.sampler == .dpmpp_2m) {
        const prev_v: Ref = .{ .buf = t.prev_v_buf };
        const has_prev = opts.prev_dt != 0 and sigma_next > 0;
        const ratio: f32 = if (has_prev) dt / (2.0 * opts.prev_dt) else 0.0;
        const c_curr: f32 = 1.0 + ratio;
        const c_prev: f32 = -ratio;
        t.k.cfgDpm2m(e, lat_f32, cond_vel, uncond_vel, prev_v, prev_f32, count, guidance, dt, c_curr, c_prev, sigma_next, has_prev, opts.write_preview);
    } else {
        t.k.cfgEuler(e, lat_f32, cond_vel, uncond_vel, prev_f32, count, guidance, dt, sigma_next, opts.write_preview);
    }
}

fn blockBodyPair(t: *const Model, e: mtl.ComputeEncoder, pv: PairViews, b: wts.Block, n_c: usize, n_u: usize, p_c: *const Prompt, p_u: *const Prompt) void {
    const R = t.image;
    const n_both = n_c + n_u;
    t.k.linear(e, pv.xn, b.qkv, pv.ug, n_both, 3 * H, H);
    ks.heads(e, t.k.get("mi_qk"), pv.ug, pv.ug.at(H * 2), pv.ug.at(2 * H * 2), b.q_norm, b.k_norm, p_c.cos(), p_c.sin(R), pv.q, pv.k_, pv.v, n_c, cfg.heads, 3 * H, cfg.eps);
    t.k.attention(e, pv.q, pv.k_, pv.v, pv.att, n_c, cfg.heads);
    const u_ug = pv.ug.at(n_c * 3 * H * 2);
    ks.heads(e, t.k.get("mi_qk"), u_ug, u_ug.at(H * 2), u_ug.at(2 * H * 2), b.q_norm, b.k_norm, p_u.cos(), p_u.sin(R), pv.q, pv.k_, pv.v, n_u, cfg.heads, 3 * H, cfg.eps);
    t.k.attention(e, pv.q, pv.k_, pv.v, pv.att.at(n_c * H * 2), n_u, cfg.heads);
    t.k.linear(e, pv.att, b.o, pv.y, n_both, H, H);
    gateAddNormAt(t, e, pv.x, pv.y, .gate_a, b.norm2, .{ .scale = .scale_f, .shift = .shift_f }, pv.xn, n_both);
    t.k.linear(e, pv.xn, b.up_gate, pv.ug, n_both, 2 * F, H);
    ks.situV4(e, t.k.get("mi_situ_v4"), pv.ug, pv.ug.at(F * 2), pv.s, n_both, F, 2 * F);
    t.k.linear(e, pv.s, b.down, pv.y, n_both, H, F);
}

fn blockBodySingleAt(t: *const Model, e: mtl.ComputeEncoder, pv: PairViews, b: wts.Block, n_c: usize, p_c: *const Prompt) void {
    const R = t.image;
    t.k.linear(e, pv.xn, b.qkv, pv.ug, n_c, 3 * H, H);
    ks.heads(e, t.k.get("mi_qk"), pv.ug, pv.ug.at(H * 2), pv.ug.at(2 * H * 2), b.q_norm, b.k_norm, p_c.cos(), p_c.sin(R), pv.q, pv.k_, pv.v, n_c, cfg.heads, 3 * H, cfg.eps);
    t.k.attention(e, pv.q, pv.k_, pv.v, pv.att, n_c, cfg.heads);
    t.k.linear(e, pv.att, b.o, pv.y, n_c, H, H);
    gateAddNormAt(t, e, pv.x, pv.y, .gate_a, b.norm2, .{ .scale = .scale_f, .shift = .shift_f }, pv.xn, n_c);
    t.k.linear(e, pv.xn, b.up_gate, pv.ug, n_c, 2 * F, H);
    ks.situV4(e, t.k.get("mi_situ_v4"), pv.ug, pv.ug.at(F * 2), pv.s, n_c, F, 2 * F);
    t.k.linear(e, pv.s, b.down, pv.y, n_c, H, F);
}

/// One batched CFG step on GPU-resident latents (41 shared layers batched, Euler or DPM++ 2M, optional TeaCache).
pub fn stepPair(t: *Model, p_c: *const Prompt, p_u: *const Prompt, timestep: f32, skip: ?usize, guidance: f32, dt: f32, sigma_next: f32, opts: StepOpts) !Timing {
    if (skip) |s| if (s >= cfg.layers) return error.BadSkipLayer;
    const R = t.image;
    const count = R * cfg.channels;
    const n_c = R + p_c.rows;
    const n_u = R + p_u.rows;
    const n_both = n_c + n_u;
    const started = mtl.clock.seconds();
    const spent = try t.modulate(timestep);
    const pv = try pairViews(t, n_c, n_u);
    const lat_f32: Ref = .{ .buf = t.lat_f32_buf };
    const x_u = pv.x.at(n_c * H * 2);
    const y_u = pv.y.at(n_c * H * 2);
    const xn_u = pv.xn.at(n_c * H * 2);

    const pool = mtl.objc.Pool.push();
    defer pool.pop();

    const tc_on = opts.teacache > 0 and opts.total_steps >= 5 and opts.step_index + 2 < opts.total_steps;
    const tc_can_skip = tc_on and opts.step_index >= 2 and t.tc_valid and t.tc_was_pair;
    var gpu_s: f64 = 0;
    var norm0_done = false;
    const tv: ?TeaViews = if (tc_on) try teaViews(t) else null;

    if (tc_can_skip) {
        // Probe block-0 modulated input relative L1 delta (~0.4 ms).
        const cb1 = t.queue.commandBuffer();
        const e1 = cb1.compute(.serial);
        t.k.f32ToBf16(e1, lat_f32, pv.lat, count);
        t.k.linearBias(e1, pv.lat, t.w.video_in, t.w.video_in_b, pv.sums, pv.x, R, H, cfg.channels);
        t.k.copyBf16(e1, pv.x, x_u, R * H);
        t.k.copyBf16(e1, .{ .buf = p_c.text }, pv.x.at(R * H * 2), p_c.rows * H);
        t.k.copyBf16(e1, .{ .buf = p_u.text }, x_u.at(R * H * 2), p_u.rows * H);
        normAt(t, e1, pv.x, t.w.blocks[0].norm1, .{ .scale = .scale_a, .shift = .shift_a }, pv.xn, n_both);
        t.k.relL1Part(e1, pv.xn, tv.?.prev_mod, tv.?.l1, R * H, tc_l1_groups);
        const t1 = try Model.finish(cb1, e1, started, 0);
        gpu_s += t1.gpu;

        const parts = Model.floats(tv.?.l1, tc_l1_groups * 2);
        var sum_d: f64 = 0;
        var sum_r: f64 = 0;
        for (0..tc_l1_groups) |g| {
            sum_d += parts[g * 2];
            sum_r += parts[g * 2 + 1];
        }
        const rel_l1: f32 = @floatCast(sum_d / @max(sum_r, 1e-6));
        if (t.tc_accum + rel_l1 < opts.teacache) {
            t.tc_accum += rel_l1;
            t.tc_skipped += 1;
            const cb2 = t.queue.commandBuffer();
            const e2 = cb2.compute(.serial);
            t.k.addBf16(e2, pv.x, tv.?.res_c, R * H);
            t.k.addBf16(e2, x_u, tv.?.res_u, R * H);
            normAt(t, e2, pv.x, t.w.final_norm, .{ .scale = .scale_out, .shift = .shift_out }, pv.xn, R);
            normAt(t, e2, x_u, t.w.final_norm, .{ .scale = .scale_out, .shift = .shift_out }, pv.xn.at(R * H * 2), R);
            t.k.linear(e2, pv.xn, t.w.final_out, pv.vel2, 2 * R, cfg.channels, H);
            updateLatents(t, e2, pv.vel2, pv.vel2.at(count * 2), guidance, dt, sigma_next, opts);
            const t2 = try Model.finish(cb2, e2, started, spent);
            return .{ .wall = t2.wall, .gpu = gpu_s + t2.gpu, .host = spent };
        }
        t.tc_accum = 0;
        norm0_done = true;
    }

    const cb = t.queue.commandBuffer();
    const e = cb.compute(.serial);
    if (!norm0_done) {
        t.k.f32ToBf16(e, lat_f32, pv.lat, count);
        t.k.linearBias(e, pv.lat, t.w.video_in, t.w.video_in_b, pv.sums, pv.x, R, H, cfg.channels);
        t.k.copyBf16(e, pv.x, x_u, R * H);
        t.k.copyBf16(e, .{ .buf = p_c.text }, pv.x.at(R * H * 2), p_c.rows * H);
        t.k.copyBf16(e, .{ .buf = p_u.text }, x_u.at(R * H * 2), p_u.rows * H);
    }
    const tc_record = tc_on and opts.step_index >= 1;
    if (tc_record) {
        // Save pre-block embedded image rows (identical for cond and uncond).
        t.k.copyBf16(e, pv.x, tv.?.xin, R * H);
    }

    var c_pending = false;
    var u_pending = false;
    for (t.w.blocks, 0..) |b, i| {
        if (skip == i) {
            if (u_pending) {
                gateAddAt(t, e, x_u, y_u, .gate_f, n_u);
                u_pending = false;
            }
            if (c_pending) {
                gateAddNormAt(t, e, pv.x, pv.y, .gate_f, b.norm1, .{ .scale = .scale_a, .shift = .shift_a }, pv.xn, n_c);
            } else if (!(i == 0 and norm0_done)) {
                normAt(t, e, pv.x, b.norm1, .{ .scale = .scale_a, .shift = .shift_a }, pv.xn, n_c);
            }
            blockBodySingleAt(t, e, pv, b, n_c, p_c);
            c_pending = true;
        } else {
            if (c_pending and u_pending) {
                gateAddNormAt(t, e, pv.x, pv.y, .gate_f, b.norm1, .{ .scale = .scale_a, .shift = .shift_a }, pv.xn, n_both);
            } else if (!c_pending and !u_pending) {
                if (!(i == 0 and norm0_done)) {
                    normAt(t, e, pv.x, b.norm1, .{ .scale = .scale_a, .shift = .shift_a }, pv.xn, n_both);
                }
                if (tc_record and i == 0) {
                    t.k.copyBf16(e, pv.xn, tv.?.prev_mod, R * H);
                }
            } else {
                if (c_pending) {
                    gateAddNormAt(t, e, pv.x, pv.y, .gate_f, b.norm1, .{ .scale = .scale_a, .shift = .shift_a }, pv.xn, n_c);
                } else {
                    normAt(t, e, pv.x, b.norm1, .{ .scale = .scale_a, .shift = .shift_a }, pv.xn, n_c);
                }
                if (u_pending) {
                    gateAddNormAt(t, e, x_u, y_u, .gate_f, b.norm1, .{ .scale = .scale_a, .shift = .shift_a }, xn_u, n_u);
                } else {
                    normAt(t, e, x_u, b.norm1, .{ .scale = .scale_a, .shift = .shift_a }, xn_u, n_u);
                }
            }
            blockBodyPair(t, e, pv, b, n_c, n_u, p_c, p_u);
            c_pending = true;
            u_pending = true;
        }
    }
    // Final head on cond [0..R) and uncond [n_c..n_c+R) packed into pv.xn[0..2*R).
    if (tc_record) {
        if (c_pending) gateAddAt(t, e, pv.x, pv.y, .gate_f, R);
        if (u_pending) gateAddAt(t, e, x_u, y_u, .gate_f, R);
        t.k.subBf16(e, pv.x, tv.?.xin, tv.?.res_c, R * H);
        t.k.subBf16(e, x_u, tv.?.xin, tv.?.res_u, R * H);
        normAt(t, e, pv.x, t.w.final_norm, .{ .scale = .scale_out, .shift = .shift_out }, pv.xn, R);
        normAt(t, e, x_u, t.w.final_norm, .{ .scale = .scale_out, .shift = .shift_out }, pv.xn.at(R * H * 2), R);
        t.tc_valid = true;
        t.tc_was_pair = true;
        t.tc_accum = 0;
    } else {
        if (c_pending) {
            gateAddNormAt(t, e, pv.x, pv.y, .gate_f, t.w.final_norm, .{ .scale = .scale_out, .shift = .shift_out }, pv.xn, R);
        } else {
            normAt(t, e, pv.x, t.w.final_norm, .{ .scale = .scale_out, .shift = .shift_out }, pv.xn, R);
        }
        if (u_pending) {
            gateAddNormAt(t, e, x_u, y_u, .gate_f, t.w.final_norm, .{ .scale = .scale_out, .shift = .shift_out }, pv.xn.at(R * H * 2), R);
        } else {
            normAt(t, e, x_u, t.w.final_norm, .{ .scale = .scale_out, .shift = .shift_out }, pv.xn.at(R * H * 2), R);
        }
    }
    t.k.linear(e, pv.xn, t.w.final_out, pv.vel2, 2 * R, cfg.channels, H);
    updateLatents(t, e, pv.vel2, pv.vel2.at(count * 2), guidance, dt, sigma_next, opts);
    const t2 = try Model.finish(cb, e, started, spent);
    return .{ .wall = t2.wall, .gpu = gpu_s + t2.gpu, .host = spent };
}

/// One single-branch step on GPU-resident latents (guidance == 1.0 or dynamic CFG-stop late step).
pub fn stepSingle(t: *Model, p: *const Prompt, timestep: f32, skip: ?usize, dt: f32, sigma_next: f32, opts: StepOpts) !Timing {
    if (skip) |s| if (s >= cfg.layers) return error.BadSkipLayer;
    const R = t.image;
    const count = R * cfg.channels;
    const N = R + p.rows;
    const started = mtl.clock.seconds();
    const spent = try t.modulate(timestep);
    if (t.lora) |b| try b.ensureScratch(N, 2 * F);
    const lat_f32: Ref = .{ .buf = t.lat_f32_buf };
    const pool = mtl.objc.Pool.push();
    defer pool.pop();

    const tc_on = opts.teacache > 0 and opts.total_steps >= 5 and opts.step_index + 2 < opts.total_steps and !t.hasActiveLora();
    const tc_can_skip = tc_on and opts.step_index >= 2 and t.tc_valid and !t.tc_was_pair;
    var gpu_s: f64 = 0;
    var norm0_done = false;
    const tv: ?TeaViews = if (tc_on) try teaViews(t) else null;

    if (tc_can_skip) {
        const cb1 = t.queue.commandBuffer();
        const e1 = cb1.compute(.serial);
        t.k.f32ToBf16(e1, lat_f32, t.lat, count);
        t.k.copyBf16(e1, .{ .buf = p.text }, t.x.at(R * H * 2), p.rows * H);
        t.linearBias(e1, t.lat, t.w.video_in, t.w.video_in_b, t.x, R, H, cfg.channels);
        t.norm(e1, N, t.w.blocks[0].norm1, .{ .scale = .scale_a, .shift = .shift_a });
        t.k.relL1Part(e1, t.xn, tv.?.prev_mod, tv.?.l1, R * H, tc_l1_groups);
        const t1 = try Model.finish(cb1, e1, started, 0);
        gpu_s += t1.gpu;

        const parts = Model.floats(tv.?.l1, tc_l1_groups * 2);
        var sum_d: f64 = 0;
        var sum_r: f64 = 0;
        for (0..tc_l1_groups) |g| {
            sum_d += parts[g * 2];
            sum_r += parts[g * 2 + 1];
        }
        const rel_l1: f32 = @floatCast(sum_d / @max(sum_r, 1e-6));
        if (t.tc_accum + rel_l1 < opts.teacache) {
            t.tc_accum += rel_l1;
            t.tc_skipped += 1;
            const cb2 = t.queue.commandBuffer();
            const e2 = cb2.compute(.serial);
            t.k.addBf16(e2, t.x, tv.?.res_c, R * H);
            t.norm(e2, R, t.w.final_norm, .{ .scale = .scale_out, .shift = .shift_out });
            t.linear(e2, t.xn, t.w.final_out, t.vel, R, cfg.channels, H);
            updateLatents(t, e2, t.vel, t.vel, 1.0, dt, sigma_next, opts);
            const t2 = try Model.finish(cb2, e2, started, spent);
            return .{ .wall = t2.wall, .gpu = gpu_s + t2.gpu, .host = spent };
        }
        t.tc_accum = 0;
        norm0_done = true;
    }

    const cb = t.queue.commandBuffer();
    const e = cb.compute(.serial);
    if (!norm0_done) {
        t.k.f32ToBf16(e, lat_f32, t.lat, count);
        t.k.copyBf16(e, .{ .buf = p.text }, t.x.at(R * H * 2), p.rows * H);
        t.linearBias(e, t.lat, t.w.video_in, t.w.video_in_b, t.x, R, H, cfg.channels);
    }
    const tc_record = tc_on and opts.step_index >= 1;
    if (tc_record) t.k.copyBf16(e, t.x, tv.?.xin, R * H);

    var started_blocks = false;
    for (t.w.blocks, 0..) |b, i| {
        if (skip == i) continue;
        if (!started_blocks) {
            if (!(i == 0 and norm0_done)) {
                t.norm(e, N, b.norm1, .{ .scale = .scale_a, .shift = .shift_a });
            }
            if (tc_record and i == 0) t.k.copyBf16(e, t.xn, tv.?.prev_mod, R * H);
            started_blocks = true;
        } else {
            t.gateAddNorm(e, N, .gate_f, b.norm1, .{ .scale = .scale_a, .shift = .shift_a });
        }
        t.blockBody(e, b, N, p.cos(), p.sin(R));
    }
    if (tc_record) {
        if (started_blocks) t.gateAdd(e, R, .gate_f);
        t.k.subBf16(e, t.x, tv.?.xin, tv.?.res_c, R * H);
        t.norm(e, R, t.w.final_norm, .{ .scale = .scale_out, .shift = .shift_out });
        t.tc_valid = true;
        t.tc_was_pair = false;
        t.tc_accum = 0;
    } else {
        if (started_blocks) {
            t.gateAddNorm(e, R, .gate_f, t.w.final_norm, .{ .scale = .scale_out, .shift = .shift_out });
        } else {
            t.norm(e, R, t.w.final_norm, .{ .scale = .scale_out, .shift = .shift_out });
        }
    }
    t.linear(e, t.xn, t.w.final_out, t.vel, R, cfg.channels, H);
    updateLatents(t, e, t.vel, t.vel, 1.0, dt, sigma_next, opts);
    const t2 = try Model.finish(cb, e, started, spent);
    return .{ .wall = t2.wall, .gpu = gpu_s + t2.gpu, .host = spent };
}
