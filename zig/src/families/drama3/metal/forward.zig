//! Drama 3's forward on Metal: binds the shared schedule in `../forward.zig` to Metal command-buffer dispatches.
const std = @import("std");
const cfg = @import("../config.zig");
const wts = @import("weights.zig");
const k = @import("kernels.zig");
const eng = @import("engine.zig");
const sched = @import("../forward.zig");

const Engine = eng.Engine;
pub const Sampling = sched.Sampling;
pub const Probe = sched.Probe;
pub const Guidance = sched.Guidance;

/// The scratch one chain of dispatches uses (the backbone's, or the tower's own).
pub const Lane = struct { xn: u64, tmp: u64, proj: u64, y: u64, q: u64, pos: u64 };

pub fn laneBB(e: *Engine, pos: u64) Lane {
    return .{ .xn = e.xn, .tmp = e.tmp, .proj = e.proj, .y = e.y, .q = e.q, .pos = pos };
}

pub fn laneTW(e: *Engine) Lane {
    return .{ .xn = e.t_xn, .tmp = e.t_tmp, .proj = e.t_proj, .y = e.t_y, .q = e.t_q, .pos = e.pos };
}

fn qkLay(l: sched.QkLayout) k.QkLayout {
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
        return laneTW(b.e);
    }
    pub fn towerLane(b: Binding, _: Lane) Lane {
        return laneTW(b.e);
    }
    pub fn laneBB(b: Binding, pos: u64) Lane {
        return eng_fwd_laneBB(b.e, pos);
    }

    pub fn admitSampling(_: Binding, smp: Sampling) !void {
        if (!smp.greedy() and (smp.top_k < 1 or smp.top_k > 64)) return error.TopKUnsupportedOnMetal;
    }

    pub fn rmsnorm(b: Binding, _: Lane, x: u64, x_str: usize, w: u64, out: u64, out_str: usize, rows: usize, cols: usize, eps: f32, f32_: bool) error{}!void {
        k.rmsnorm(b.e.g, x, x_str, w, out, out_str, rows, cols, eps, f32_);
    }

    pub fn addRmsnorm(b: Binding, _: Lane, x: u64, add: u64, add_str: usize, w: u64, out: u64, rows: usize, cols: usize, eps: f32) error{}!void {
        k.addRmsnorm(b.e.g, x, add, add_str, w, out, rows, cols, eps);
    }

    pub fn linear(b: Binding, _: Lane, w: u64, in: u64, k_dim: usize, in_str: usize, n: usize, out: u64, out_str: usize, t: usize) error{}!void {
        k.linear(b.e.g, w, in, k_dim, in_str, n, out, out_str, t, false);
    }

    pub fn headLinear(b: Binding, _: Lane, w: u64, in: u64, k_dim: usize, n: usize, out: u64) error{}!void {
        k.linear(b.e.g, w, in, k_dim, k_dim, n, out, n, 1, true);
    }

    pub fn attention(b: Binding, ln: Lane, t: usize, _: usize, lay_in: sched.QkLayout, qn: u64, kn: u64, kc: u64, vc: u64, interleaved: bool) error{}!void {
        const lay = qkLay(lay_in);
        k.qkRope(b.e.g, ln.proj, cfg.attn_proj, lay, qn, kn, ln.pos, ln.q, kc, vc, t, interleaved, cfg.rope_theta, cfg.eps);
        k.attn(b.e.g, ln.q, kc, vc, ln.pos, ln.proj, cfg.attn_proj, lay, ln.y, t);
    }

    pub fn convSilu(b: Binding, _: Lane, proj: u64, ps: usize, t: usize, w: u64, state: u64, out: u64, ch: usize) error{}!void {
        k.convSilu(b.e.g, proj, ps, t, w, state, out, ch);
    }

    pub fn gdn(b: Binding, _: Lane, conv_out: u64, proj: u64, ps: usize, t: usize, a_log: u64, dt_bias: u64, state: u64, o32: u64) error{}!void {
        k.gdn(b.e.g, conv_out, proj, ps, t, a_log, dt_bias, state, o32);
    }

    pub fn gatedNorm(b: Binding, _: Lane, o32: u64, proj: u64, ps: usize, w: u64, y: u64, t: usize, eps: f32) error{}!void {
        k.gatedNorm(b.e.g, o32, proj, ps, w, y, t, eps);
    }

    pub fn route(b: Binding, _: Lane, li: usize, sp: u64, mp: usize, r_off: usize, picks: u64, rw: u64, t: usize) error{}!void {
        const L = &b.e.w.layers[li];
        if (L.expert_count == cfg.experts) k.router(b.e.g, sp, mp, r_off, picks, rw, t) else k.routerCompact(b.e.g, sp, mp, r_off, picks, rw, L.expert_slots, t);
    }

    pub fn swiglu(b: Binding, _: Lane, src: u64, src_str: usize, off: usize, cols: usize, out_str: usize, dst: u64, t: usize) error{}!void {
        k.swiglu(b.e.g, src, src_str, off, cols, out_str, dst, t);
    }

    pub fn routedExperts(b: Binding, _: Lane, li: usize, t: usize) error{}!void {
        const e = b.e;
        const g = e.g;
        const L = &e.w.layers[li];
        const pairs = t * cfg.top_k;
        const prompt = t > 1;
        if (prompt) k.plan(g, e.picks, pairs, e.counts, e.members, e.o.max_rows * cfg.top_k);
        const r: k.Route = .{ .table = L.experts, .picks = e.picks, .counts = e.counts, .members = e.members, .cap = e.o.max_rows * cfg.top_k, .pairs = pairs, .prompt = prompt, .experts = L.expert_count };
        if (L.nvfp4) {
            k.expertsNvfp4(g, true, e.xn, r, cfg.hidden, cfg.expert_width, e.gu);
            k.expertsNvfp4(g, false, e.gu, r, cfg.expert_width, cfg.hidden, e.down);
        } else {
            k.actQuant(g, e.xn, cfg.hidden, e.xq, cfg.hidden, e.xsc, t, cfg.hidden);
            k.experts(g, true, e.xq, e.xsc, r, cfg.hidden, cfg.expert_width, e.gu);
            k.actQuant(g, e.gu, cfg.expert_width, e.gq, cfg.expert_width, e.gsc, pairs, cfg.expert_width);
            k.experts(g, false, e.gq, e.gsc, r, cfg.expert_width, cfg.hidden, e.down);
        }
    }

    pub fn moeCombine(b: Binding, _: Lane, li: usize, t: usize) error{}!void {
        const e = b.e;
        const L = &e.w.layers[li];
        if (L.nvfp4)
            k.moeCombineNvfp4(e.g, e.x, e.down, e.rw, e.shout, e.xn, L.moe_in + (2 * cfg.shared_width + cfg.experts) * cfg.hidden * 2, cfg.hidden, t)
        else
            k.moeCombine(e.g, e.x, e.down, e.rw, e.shout, e.sp, cfg.moe_proj, 2 * cfg.shared_width + cfg.experts, cfg.hidden, t);
    }

    pub fn towerMix(b: Binding, _: Lane, lf: u64, lfs: usize, code_col: usize, inf: u64, with_shared: bool, table: u64, cb_emb: u64, h: u64, enorm: u64, hnorm: u64, out: u64, hidden: usize, sem_begin: i32, sem_end: i32, cb_size: usize, eps: f32, t: usize) error{}!void {
        k.towerMix(b.e.g, .{ .lf = lf, .lfs = lfs, .code_col = code_col, .inf = inf, .with_shared = with_shared, .table = table, .cb_emb = cb_emb, .h = h, .enorm = enorm, .hnorm = hnorm, .out = out }, hidden, sem_begin, sem_end, @intCast(cb_size), eps, t);
    }

    pub fn cfgMix(b: Binding, _: Lane, _: u64, uncond: u64, _: usize, gamma: f32) error{}!void {
        @import("guidance.zig").mix(b.e, uncond, gamma);
    }

    pub fn argmax(b: Binding, _: Lane, logits: u64, n: usize, ids_buf: u64, dst: u64, sem_begin: i32, cb_size: usize) error{}!void {
        k.argmax(b.e.g, logits, n, ids_buf, dst, sem_begin, @intCast(cb_size));
    }

    pub fn copyI32(b: Binding, _: Lane, src: u64, dst: u64, n: usize) error{}!void {
        k.copyI32(b.e.g, src, dst, n);
    }

    pub fn sampleMain(b: Binding, _: Lane, logits: u64, n: usize, ids_buf: u64, window: u64, smp: Sampling, step: u64, dst: u64, sem_begin: i32, cb_size: usize) error{}!void {
        k.sampleMain(b.e.g, logits, n, ids_buf, window, k.sampling(smp), step, dst, sem_begin, @intCast(cb_size));
    }

    pub fn sampleCode(b: Binding, _: Lane, logits: u64, cb_size: usize, smp: Sampling, step: u64, slot: u32, dst: u64) error{}!void {
        k.sampleCode(b.e.g, logits, cb_size, k.sampling(smp), step, @intCast(slot), dst);
    }

    pub fn nextInput(b: Binding, _: Lane, frame: u64, bb_in: u64, pos: u64, pos_bb: u64) error{}!void {
        k.nextInput(b.e.g, frame, bb_in, pos, pos_bb);
    }

    pub fn forkTowerTail(_: Binding, _: Lane, ts: Lane, _: bool) error{}!Lane {
        return ts;
    }
    pub fn recordTowerTailDone(_: Binding, _: Lane, _: bool) error{}!void {}
    pub fn joinTowerTail(_: Binding, _: Lane, _: bool) error{}!void {}

    pub fn embedBackbone(b: Binding, _: Lane, bb_in: u64, embed: u64, cb_emb: u64, out: u64, t: usize, hidden: usize, sem_begin: i32, sem_end: i32, cb_size: usize) error{}!void {
        k.embedBackbone(b.e.g, bb_in, embed, cb_emb, out, t, hidden, sem_begin, sem_end, @intCast(cb_size));
    }

    pub fn finishFrame(b: Binding, _: Lane, frame: u64, frames_out: u64, cur_input: u64, window: u64, pos: u64, step: u64, count: u64) error{}!void {
        k.finishFrame(b.e.g, frame, frames_out, cur_input, window, pos, step, count);
    }
};

fn eng_fwd_laneBB(e: *Engine, pos: u64) Lane {
    return laneBB(e, pos);
}

/// One backbone layer over `t` rows, `e.x` (the residual stream) in and out.
pub fn backboneLayer(e: *Engine, ln: Lane, li: usize, t: usize) void {
    sched.backboneLayer(Binding{ .e = e }, ln, li, t, 0) catch |err| switch (err) {};
}

/// Tower layer `ti` over `t` rows: hidden `hin` -> `hout`; label frames `lf` (`lfs` ints apart), input frames `inf`.
pub fn towerLayer(e: *Engine, ln: Lane, ti: usize, t: usize, hin: u64, hout: u64, lf: u64, lfs: usize, inf: u64) void {
    sched.towerLayer(Binding{ .e = e }, ln, ti, t, 0, hin, hout, lf, lfs, inf) catch |err| switch (err) {};
}

/// A frame step's dispatches: sample, the tower, record, then the backbone row at the next position.
pub fn enqueueFrame(e: *Engine, smp: Sampling, probe: ?Probe, force: ?Engine.Force) !void {
    return enqueueFrameGuided(e, smp, probe, force, null);
}

/// Frame step with optional semantic CFG guidance, keeping the shared schedule in `../forward.zig`.
pub fn enqueueFrameGuided(e: *Engine, smp: Sampling, probe: ?Probe, force: ?Engine.Force, guidance: ?Guidance) !void {
    const fc: ?sched.Force = if (force) |v| .{ .frame = v.frame, .picks = v.picks } else null;
    return sched.enqueueFrameGuided(Binding{ .e = e }, smp, probe, fc, guidance);
}
