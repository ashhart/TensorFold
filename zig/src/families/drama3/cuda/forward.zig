//! Drama 3's forward on the CUDA engine's buffers: binds the shared schedule in `../forward.zig` to CUDA launches.
const std = @import("std");
const cuda = @import("cuda");
const cfg = @import("../config.zig");
const wts = @import("weights.zig");
const kern = @import("kernels.zig");
const eng = @import("engine.zig");
const sched = @import("../forward.zig");

const Engine = eng.Engine;
pub const Sampling = sched.Sampling;
pub const Probe = sched.Probe;
pub const Guidance = sched.Guidance;
pub const max_split_rows = eng.max_split_rows;

/// The scratch and stream one chain of launches uses: the backbone and the tower run concurrently in a frame.
pub const Lane = struct { s: cuda.Stream, xn: u64, tmp: u64, proj: u64, y: u64, q: u64, pos: u64, pml: u64, pacc: u64 };

/// The backbone's lane: the main stream and its scratch.
pub fn laneBB(e: *Engine, pos: u64) Lane {
    return .{ .s = e.stream, .xn = e.xn, .tmp = e.tmp, .proj = e.proj, .y = e.y, .q = e.q, .pos = pos, .pml = e.pml[0], .pacc = e.pacc[0] };
}

/// The tower's lane on stream `s`, with its own scratch.
pub fn laneTW(e: *Engine, s: cuda.Stream) Lane {
    return .{ .s = s, .xn = e.t_xn, .tmp = e.t_tmp, .proj = e.t_proj, .y = e.t_y, .q = e.t_q, .pos = e.pos, .pml = e.pml[1], .pacc = e.pacc[1] };
}

fn qkLay(l: sched.QkLayout) kern.Kernels.QkLayout {
    return .{ .q_off = l.q_off, .q_head_stride = l.q_head_stride, .k_off = l.k_off, .v_off = l.v_off, .gate_off = l.gate_off, .gate_head_stride = l.gate_head_stride };
}

const Scratch = struct { x: u64, xn: u64, tmp: u64, proj: u64, conv_out: u64, o32: u64, y: u64, sp: u64, sact: u64, shout: u64, picks: u64, rw: u64, mix: u64, mixed: u64, act: u64 };

const Binding = struct {
    e: *Engine,

    pub fn scratch(b: Binding) Scratch {
        const e = b.e;
        return .{ .x = e.x, .xn = e.xn, .tmp = e.tmp, .proj = e.proj, .conv_out = e.conv_out, .o32 = e.o32, .y = e.y, .sp = e.sp, .sact = e.sact, .shout = e.shout, .picks = e.picks, .rw = e.rw, .mix = e.mix, .mixed = e.mixed, .act = e.act };
    }

    pub fn ids(b: Binding) cfg.Ids {
        return b.e.c.ids;
    }
    pub fn cbEmb(b: Binding) u64 {
        return b.e.w.cb_emb;
    }
    pub fn kvBB(b: Binding, li: usize) [2]u64 {
        return b.e.kv_bb[li];
    }
    pub fn kvTW(b: Binding, ti: usize) [2]u64 {
        return b.e.kv_tw[ti];
    }
    pub fn conv(b: Binding, li: usize) u64 {
        return b.e.conv[li];
    }
    pub fn gstate(b: Binding, li: usize) u64 {
        return b.e.gstate[li];
    }
    pub fn tower(b: Binding, ti: usize) wts.TowerLayer {
        return b.e.w.tower[ti];
    }

    pub fn backboneLayer(b: Binding, li: usize) sched.BackboneLayer {
        const L = &b.e.w.layers[li];
        return .{ .full = L.full, .in_norm = L.in_norm, .post_norm = L.post_norm, .gdn = L.gdn, .attn = L.attn, .moe_in = L.moe_in, .shared_down = L.shared_down };
    }

    pub fn frameState(b: Binding) sched.FrameState {
        const e = b.e;
        return .{ .sem_begin = e.c.ids.sem_begin, .sem_end = e.c.ids.sem_end, .embed = e.w.embed, .cb_emb = e.w.cb_emb, .final_norm = e.w.final_norm, .cand_head = e.w.cand_head, .cand_ids = e.w.cand_ids, .n_cand = e.w.n_cand, .heads = e.w.heads, .hlast = e.hlast, .cand_logits = e.cand_logits, .code_logits = e.code_logits, .frame = e.frame, .frames_out = e.frames_out, .cur_input = e.cur_input, .bb_input = e.bb_input, .window = e.window, .pos = e.pos, .pos_bb = e.pos_bb, .step = e.step, .count = e.count, .x = e.x, .th = e.th };
    }

    pub fn mainLane(b: Binding) Lane {
        return laneTW(b.e, b.e.stream);
    }
    pub fn towerLane(_: Binding, ln: Lane) Lane {
        return ln;
    }
    pub fn laneBB(b: Binding, pos: u64) Lane {
        return eng_fwd_laneBB(b.e, pos);
    }
    pub fn admitSampling(_: Binding, _: Sampling) !void {}

    pub fn rmsnorm(b: Binding, ln: Lane, x: u64, x_str: usize, w: u64, out: u64, out_str: usize, rows: usize, cols: usize, eps: f32, f32_: bool) !void {
        try b.e.k.rmsnorm(ln.s, x, x_str, w, out, out_str, rows, cols, eps, f32_);
    }

    pub fn addRmsnorm(b: Binding, ln: Lane, x: u64, add: u64, add_str: usize, w: u64, out: u64, rows: usize, cols: usize, eps: f32) !void {
        try b.e.k.addRmsnorm(ln.s, x, add, add_str, w, out, rows, cols, eps);
    }

    pub fn linear(b: Binding, ln: Lane, w: u64, in: u64, k_dim: usize, in_str: usize, n: usize, out: u64, out_str: usize, t: usize) !void {
        const scale = b.e.w.scaleOf(w);
        try b.e.k.linearMaybeFp8(ln.s, w, scale, b.e.dequant_scratch, in, k_dim, in_str, n, out, out_str, t);
    }

    pub fn headLinear(b: Binding, ln: Lane, w: u64, in: u64, k_dim: usize, n: usize, out: u64) !void {
        try b.e.k.gemv(ln.s, w, in, k_dim, n, 0, out);
    }

    pub fn attention(b: Binding, ln: Lane, t: usize, start: usize, lay_in: sched.QkLayout, qn: u64, kn: u64, kc: u64, vc: u64, interleaved: bool) !void {
        const e = b.e;
        const k = &e.k;
        const s = ln.s;
        const ps = cfg.attn_proj;
        const lay = qkLay(lay_in);
        try k.qkRope(s, ln.proj, ps, lay, qn, kn, ln.pos, ln.q, kc, vc, t, interleaved, cfg.rope_theta, cfg.eps);
        if (t == 1) {
            if (t <= max_split_rows) return k.attnSplit(s, ln.q, kc, vc, ln.pos, ln.pml, ln.pacc, ln.proj, ps, lay, ln.y, t);
            return k.attnDecode(s, ln.q, kc, vc, ln.pos, ln.proj, ps, lay, ln.y, t);
        }
        std.debug.assert(ln.pos == e.pos and ln.s.handle == e.stream.handle);
        const ac = @min(e.o.attn_chunk, e.o.max_rows);
        var c0: usize = 0;
        while (c0 < t) : (c0 += ac) {
            const tc = @min(ac, t - c0);
            const L = start + c0 + tc;
            const ld = (L + 7) / 8 * 8;
            if (c0 > 0) try e.setPos(start + c0);
            const qrow = ln.q + c0 * 4096 * 2;
            try k.qGroup(s, qrow, e.qg, tc);
            const m8 = 8 * tc;
            try k.gemm(s, .t, .n, L, m8, 256, 0.0625, kc, 512, 256, e.qg, 256, m8 * 256, e.scores, ld, m8 * ld, 2, .bf16, .f32);
            try k.causalSoftmax(s, e.scores, tc, ld, e.pos);
            try k.bf16F32(s, vc, e.vf, L * 512);
            try k.gemm(s, .n, .n, 256, m8, L, 1.0, e.vf, 512, 256, e.scores, ld, m8 * ld, e.og, 256, m8 * 256, 2, .f32, .f32);
            try k.attnGate(s, e.og, ln.proj + c0 * ps * 2, ps, lay, ln.y + c0 * 4096 * 2, tc);
        }
        if (t > ac) try e.setPos(start);
    }

    pub fn convSilu(b: Binding, ln: Lane, proj: u64, ps: usize, t: usize, w: u64, state: u64, out: u64, ch: usize) !void {
        try b.e.k.convSilu(ln.s, proj, ps, t, w, state, out, ch);
    }

    pub fn gdn(b: Binding, ln: Lane, conv_out: u64, proj: u64, ps: usize, t: usize, a_log: u64, dt_bias: u64, state: u64, o32: u64) !void {
        try b.e.k.gdn(ln.s, conv_out, proj, ps, t, a_log, dt_bias, state, o32);
    }

    pub fn gatedNorm(b: Binding, ln: Lane, o32: u64, proj: u64, ps: usize, w: u64, y: u64, t: usize, eps: f32) !void {
        try b.e.k.gatedNorm(ln.s, o32, proj, ps, w, y, t, eps);
    }

    pub fn route(b: Binding, ln: Lane, li: usize, sp: u64, mp: usize, r_off: usize, picks: u64, rw: u64, t: usize) !void {
        const L = &b.e.w.layers[li];
        if (L.slots != 0) try b.e.k.routerCompact(ln.s, sp, mp, r_off, picks, rw, L.slots, t) else try b.e.k.router(ln.s, sp, mp, r_off, picks, rw, t);
    }

    pub fn swiglu(b: Binding, ln: Lane, src: u64, src_str: usize, off: usize, cols: usize, out_str: usize, dst: u64, t: usize) !void {
        try b.e.k.swiglu(ln.s, src, src_str, off, cols, out_str, dst, t);
    }

    pub fn routedExperts(b: Binding, ln: Lane, li: usize, t: usize) !void {
        const e = b.e;
        const k = &e.k;
        const L = &e.w.layers[li];
        const pairs = t * cfg.top_k;
        const prompt = t > 2;
        const tile: usize = if (prompt) cuda.experts.promptTile(.fp8g) else 16;
        try k.plan.route(ln.s, e.picks, pairs, cfg.experts, tile, e.plan);
        const items = cuda.grouped.maxItems(pairs, cfg.experts, tile);
        if (L.experts.format == .nvfp4) {
            try k.nvfp4Experts(ln.s, prompt, e.xn, cfg.top_k, L.experts, e.plan, e.gu, e.down, items);
        } else {
            try k.actQuant(ln.s, e.xn, cfg.hidden, e.xq, cfg.hidden, e.xsc, t, cfg.hidden);
            try k.experts(ln.s, true, prompt, e.xq, cfg.hidden, cfg.top_k, e.xsc, L.experts, e.plan, e.gu, items);
            try k.actQuant(ln.s, e.gu, cfg.expert_width, e.gq, cfg.expert_width, e.gsc, pairs, cfg.expert_width);
            try k.experts(ln.s, false, prompt, e.gq, cfg.expert_width, 0, e.gsc, L.experts, e.plan, e.down, items);
        }
    }

    pub fn moeCombine(b: Binding, ln: Lane, _: usize, t: usize) !void {
        const e = b.e;
        try e.k.moeCombine(ln.s, e.x, e.down, e.rw, e.shout, e.sp, cfg.moe_proj, 2 * cfg.shared_width + cfg.experts, cfg.hidden, t);
    }

    pub fn towerMix(b: Binding, ln: Lane, lf: u64, lfs: usize, code_col: usize, inf: u64, with_shared: bool, table: u64, cb_emb: u64, h: u64, enorm: u64, hnorm: u64, out: u64, hidden: usize, sem_begin: i32, sem_end: i32, cb_size: usize, eps: f32, t: usize) !void {
        try b.e.k.towerMix(ln.s, lf, lfs, code_col, inf, with_shared, table, cb_emb, h, enorm, hnorm, out, hidden, sem_begin, sem_end, @intCast(cb_size), eps, t);
    }

    pub fn cfgMix(b: Binding, ln: Lane, cond: u64, uncond: u64, n: usize, gamma: f32) !void {
        try b.e.k.cfgMix(ln.s, cond, uncond, n, gamma);
    }

    pub fn argmax(b: Binding, ln: Lane, logits: u64, n: usize, ids_buf: u64, dst: u64, sem_begin: i32, cb_size: usize) !void {
        try b.e.k.argmax(ln.s, logits, n, ids_buf, dst, sem_begin, @intCast(cb_size));
    }

    pub fn copyI32(b: Binding, ln: Lane, src: u64, dst: u64, n: usize) !void {
        try b.e.k.copyI32(ln.s, src, dst, n);
    }

    pub fn sampleMain(b: Binding, ln: Lane, logits: u64, n: usize, ids_buf: u64, window: u64, smp: Sampling, step: u64, dst: u64, sem_begin: i32, cb_size: usize) !void {
        try b.e.k.sampleMain(ln.s, logits, n, ids_buf, window, .{ .temperature = smp.temperature, .top_k = smp.top_k, .top_p = smp.top_p, .seed = smp.seed }, step, dst, sem_begin, @intCast(cb_size));
    }

    pub fn sampleCode(b: Binding, ln: Lane, logits: u64, cb_size: usize, smp: Sampling, step: u64, slot: u32, dst: u64) !void {
        try b.e.k.sampleCode(ln.s, logits, cb_size, .{ .temperature = smp.temperature, .top_k = smp.top_k, .top_p = smp.top_p, .seed = smp.seed }, step, @intCast(slot), dst);
    }

    pub fn nextInput(b: Binding, ln: Lane, frame: u64, bb_in: u64, pos: u64, pos_bb: u64) !void {
        try b.e.k.nextInput(ln.s, frame, bb_in, pos, pos_bb);
    }

    pub fn forkTowerTail(b: Binding, main_ln: Lane, ts: Lane, can_split: bool) !Lane {
        const e = b.e;
        if (e.o.split and can_split) {
            try e.ev_fork.record(main_ln.s);
            try e.stream2.wait(e.ev_fork);
            return laneTW(e, e.stream2);
        }
        return ts;
    }

    pub fn recordTowerTailDone(b: Binding, ts: Lane, can_split: bool) !void {
        if (b.e.o.split and can_split) try b.e.ev_join.record(ts.s);
    }

    pub fn joinTowerTail(b: Binding, main_ln: Lane, can_split: bool) !void {
        if (b.e.o.split and can_split) try main_ln.s.wait(b.e.ev_join);
    }

    pub fn embedBackbone(b: Binding, ln: Lane, bb_in: u64, embed: u64, cb_emb: u64, out: u64, t: usize, hidden: usize, sem_begin: i32, sem_end: i32, cb_size: usize) !void {
        try b.e.k.embedBackbone(ln.s, bb_in, embed, cb_emb, out, t, hidden, sem_begin, sem_end, @intCast(cb_size));
    }

    pub fn finishFrame(b: Binding, ln: Lane, frame: u64, frames_out: u64, cur_input: u64, window: u64, pos: u64, step: u64, count: u64) !void {
        try b.e.k.finishFrame(ln.s, frame, frames_out, cur_input, window, pos, step, count);
    }
};

fn eng_fwd_laneBB(e: *Engine, pos: u64) Lane {
    return laneBB(e, pos);
}

/// One backbone layer over `t` rows on lane `ln`, `e.x` (the residual stream) in and out.
pub fn backboneLayer(e: *Engine, ln: Lane, li: usize, t: usize, start: usize) !void {
    return sched.backboneLayer(Binding{ .e = e }, ln, li, t, start);
}

/// Tower layer `ti` over `t` rows: hidden `hin` -> `hout`; label frames `lf`, input frames `inf`.
pub fn towerLayer(e: *Engine, ln: Lane, ti: usize, t: usize, start: usize, hin: u64, hout: u64, lf: u64, lfs: usize, inf: u64) !void {
    return sched.towerLayer(Binding{ .e = e }, ln, ti, t, start, hin, hout, lf, lfs, inf);
}

/// A frame step's launches, one graph: sample, the tower, record, then the backbone row at the next position.
pub fn enqueueFrame(e: *Engine, smp: Sampling, probe: ?Probe, force: ?Engine.Force) !void {
    return enqueueFrameGuided(e, smp, probe, force, null);
}

/// Frame step with optional semantic CFG guidance, keeping the shared schedule in `../forward.zig`.
pub fn enqueueFrameGuided(e: *Engine, smp: Sampling, probe: ?Probe, force: ?Engine.Force, guidance: ?Guidance) !void {
    const fc: ?sched.Force = if (force) |v| .{ .frame = v.frame, .picks = v.picks } else null;
    return sched.enqueueFrameGuided(Binding{ .e = e }, smp, probe, fc, guidance);
}
