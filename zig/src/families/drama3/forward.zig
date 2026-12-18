//! Drama 3's forward schedule: backbone layer, MoE, tower layer and frame step over a backend binding `b`.
const std = @import("std");
const cfg = @import("config.zig");
const common = @import("common.zig");
const wtn = @import("weight_names.zig");

const H = cfg.hidden;
const W = cfg.frame_width;

pub const Sampling = common.Sampling;
pub const Probe = common.Probe;
pub const Guidance = struct { unconditioned: u64, gamma: f32 };
pub const Force = struct { frame: u64, picks: u64 };
pub const QkLayout = struct { q_off: usize, q_head_stride: usize, k_off: usize, v_off: usize, gate_off: usize, gate_head_stride: usize };

pub const BackboneLayer = struct {
    full: bool,
    in_norm: u64,
    post_norm: u64,
    gdn: wtn.Gdn = undefined,
    attn: wtn.Attn = undefined,
    moe_in: u64,
    shared_down: u64,
};

pub const FrameState = struct {
    sem_begin: i32,
    sem_end: i32,
    embed: u64,
    cb_emb: u64,
    final_norm: u64,
    cand_head: u64,
    cand_ids: u64,
    n_cand: usize,
    heads: [cfg.codebooks - 1]u64,
    hlast: u64,
    cand_logits: u64,
    code_logits: u64,
    frame: u64,
    frames_out: u64,
    cur_input: u64,
    bb_input: u64,
    window: u64,
    pos: u64,
    pos_bb: u64,
    step: u64,
    count: u64,
    x: u64,
    th: [2]u64,
};

pub const lay_bb: QkLayout = .{ .q_off = 0, .q_head_stride = 2 * cfg.head_dim, .k_off = 2 * cfg.heads * cfg.head_dim, .v_off = 2 * cfg.heads * cfg.head_dim + cfg.kv_heads * cfg.head_dim, .gate_off = cfg.head_dim, .gate_head_stride = 2 * cfg.head_dim };
pub const lay_tw: QkLayout = .{ .q_off = 0, .q_head_stride = cfg.head_dim, .k_off = 2 * cfg.heads * cfg.head_dim, .v_off = 2 * cfg.heads * cfg.head_dim + cfg.kv_heads * cfg.head_dim, .gate_off = cfg.heads * cfg.head_dim, .gate_head_stride = cfg.head_dim };

/// One backbone layer over `t` rows on lane `ln`, reading and writing the residual stream `x`.
pub fn backboneLayer(b: anytype, ln: anytype, li: usize, t: usize, start: usize) !void {
    const s = b.scratch();
    const L = b.backboneLayer(li);
    try b.rmsnorm(ln, s.x, H, L.in_norm, s.xn, H, t, H, cfg.eps, true);
    if (L.full) {
        const kv = b.kvBB(li);
        try b.linear(ln, L.attn.qkv, s.xn, H, H, cfg.attn_proj, s.proj, cfg.attn_proj, t);
        try b.attention(ln, t, start, lay_bb, L.attn.q_norm, L.attn.k_norm, kv[0], kv[1], false);
        try b.linear(ln, L.attn.o, s.y, 4096, 4096, H, s.tmp, H, t);
    } else {
        const ps = cfg.gdn_proj;
        try b.linear(ln, L.gdn.proj, s.xn, H, H, ps, s.proj, ps, t);
        try b.convSilu(ln, s.proj, ps, t, L.gdn.conv, b.conv(li), s.conv_out, cfg.conv_channels);
        try b.gdn(ln, s.conv_out, s.proj, ps, t, L.gdn.a_log, L.gdn.dt_bias, b.gstate(li), s.o32);
        try b.gatedNorm(ln, s.o32, s.proj, ps, L.gdn.norm, s.y, t, cfg.eps);
        try b.linear(ln, L.gdn.out, s.y, 4096, 4096, H, s.tmp, H, t);
    }
    try b.addRmsnorm(ln, s.x, s.tmp, H, L.post_norm, s.xn, t, H, cfg.eps);
    try moe(b, ln, li, L, t);
}

fn moe(b: anytype, ln: anytype, li: usize, L: BackboneLayer, t: usize) !void {
    const s = b.scratch();
    const mp = cfg.moe_proj;
    try b.linear(ln, L.moe_in, s.xn, H, H, mp, s.sp, mp, t);
    try b.route(ln, li, s.sp, mp, 2 * cfg.shared_width, s.picks, s.rw, t);
    try b.swiglu(ln, s.sp, mp, 0, cfg.shared_width, cfg.shared_width, s.sact, t);
    try b.linear(ln, L.shared_down, s.sact, cfg.shared_width, cfg.shared_width, H, s.shout, H, t);
    try b.routedExperts(ln, li, t);
    try b.moeCombine(ln, li, t);
}

/// Tower layer `ti` over `t` rows: hidden `hin` -> `hout`; label frames `lf` (`lfs` ints apart), input frames `inf`.
pub fn towerLayer(b: anytype, ln: anytype, ti: usize, t: usize, start: usize, hin: u64, hout: u64, lf: u64, lfs: usize, inf: u64) !void {
    const s = b.scratch();
    const T = b.tower(ti);
    const kv = b.kvTW(ti);
    const ids = b.ids();
    const code_col: usize = if (ti < cfg.shared_layers) 1 else 1 + (ti - cfg.shared_layers);
    try b.towerMix(ln, lf, lfs, code_col, inf, ti == 0, T.table, b.cbEmb(), hin, T.enorm, T.hnorm, s.mix, H, ids.sem_begin, ids.sem_end, cfg.codebook_size, cfg.eps, t);
    try b.linear(ln, T.eh, s.mix, 2 * H, 2 * H, H, s.mixed, H, t);
    try b.rmsnorm(ln, s.mixed, H, T.attn_norm, ln.xn, H, t, H, cfg.eps, true);
    try b.linear(ln, T.qkv, ln.xn, H, H, cfg.attn_proj, ln.proj, cfg.attn_proj, t);
    try b.attention(ln, t, start, lay_tw, T.q_norm, T.k_norm, kv[0], kv[1], true);
    try b.linear(ln, T.wo, ln.y, 4096, 4096, H, ln.tmp, H, t);
    try b.addRmsnorm(ln, s.mixed, ln.tmp, H, T.ffn_norm, ln.xn, t, H, cfg.eps);
    try b.linear(ln, T.w13, ln.xn, H, H, 2 * cfg.tower_ffn, ln.proj, 2 * cfg.tower_ffn, t);
    try b.swiglu(ln, ln.proj, 2 * cfg.tower_ffn, 0, cfg.tower_ffn, cfg.tower_ffn, s.act, t);
    try b.linear(ln, T.w2, s.act, cfg.tower_ffn, cfg.tower_ffn, H, ln.tmp, H, t);
    try b.addRmsnorm(ln, s.mixed, ln.tmp, H, T.final_norm, hout, t, H, cfg.eps);
}

fn probeName(buf: []u8, comptime fmt: []const u8, i: usize) []const u8 {
    return std.fmt.bufPrint(buf, fmt, .{i}) catch unreachable;
}

/// One frame step's dispatches: sample main and codebooks, run the tower, then run the next backbone row at `pos + 1`.
pub fn enqueueFrame(b: anytype, smp: Sampling, probe: ?Probe, force: ?Force) !void {
    return enqueueFrameGuided(b, smp, probe, force, null);
}

/// Frame step with optional semantic classifier-free guidance mixed onto candidate logits before sampling.
pub fn enqueueFrameGuided(b: anytype, smp: Sampling, probe: ?Probe, force: ?Force, guidance: ?Guidance) !void {
    try b.admitSampling(smp);
    const f = b.frameState();
    const greedy = smp.greedy();
    const can_split = probe == null;
    const main_ln = b.mainLane();
    try b.headLinear(main_ln, f.cand_head, f.hlast, H, f.n_cand, f.cand_logits);
    if (guidance) |guide| try b.cfgMix(main_ln, f.cand_logits, guide.unconditioned, f.n_cand, guide.gamma);
    if (probe) |p| try p.f(p.ctx, "tower_decode0.candidate_logits", f.cand_logits, 1, f.n_cand, true);
    if (force) |fc| {
        try b.argmax(main_ln, f.cand_logits, f.n_cand, f.cand_ids, fc.picks, f.sem_begin, cfg.codebook_size);
        try b.copyI32(main_ln, fc.frame, f.frame, 2);
    } else if (greedy) {
        try b.argmax(main_ln, f.cand_logits, f.n_cand, f.cand_ids, f.frame, f.sem_begin, cfg.codebook_size);
    } else {
        try b.sampleMain(main_ln, f.cand_logits, f.n_cand, f.cand_ids, f.window, smp, f.step, f.frame, f.sem_begin, cfg.codebook_size);
    }
    var hin = f.hlast;
    var ts = main_ln;
    for (0..cfg.tower_layers) |ti| {
        const hout = f.th[ti % 2];
        try towerLayer(b, b.towerLane(ts), ti, 1, 0, hin, hout, f.frame, W, f.cur_input);
        var nb: [64]u8 = undefined;
        if (probe) |p| try p.f(p.ctx, probeName(&nb, "tower_decode0.layer{d:0>2}", ti), hout, 1, H, false);
        hin = hout;
        if (ti >= cfg.shared_layers) {
            const hi = ti - cfg.shared_layers;
            try b.headLinear(ts, f.heads[hi], hout, H, cfg.codebook_size, f.code_logits);
            if (probe) |p| try p.f(p.ctx, probeName(&nb, "tower_decode0.head{d}_logits", hi), f.code_logits, 1, cfg.codebook_size, true);
            const out = f.frame + (2 + hi) * 4;
            if (force) |fc| {
                try b.argmax(ts, f.code_logits, cfg.codebook_size, 0, fc.picks + (2 + hi) * 4, 0, 0);
                try b.copyI32(ts, fc.frame + (2 + hi) * 4, out, 1);
            } else if (greedy) {
                try b.argmax(ts, f.code_logits, cfg.codebook_size, 0, out, 0, 0);
            } else {
                try b.sampleCode(ts, f.code_logits, cfg.codebook_size, smp, f.step, @intCast(2 + hi), out);
            }
            if (hi == 0) {
                try b.nextInput(main_ln, f.frame, f.bb_input, f.pos, f.pos_bb);
                ts = try b.forkTowerTail(main_ln, ts, can_split);
            }
        }
    }
    try b.recordTowerTailDone(ts, can_split);
    const bb = b.laneBB(f.pos_bb);
    try b.embedBackbone(bb, f.bb_input, f.embed, f.cb_emb, f.x, 1, H, f.sem_begin, f.sem_end, cfg.codebook_size);
    for (0..cfg.layers) |li| try backboneLayer(b, bb, li, 1, 0);
    try b.rmsnorm(bb, f.x, H, f.final_norm, f.hlast, H, 1, H, cfg.eps, true);
    try b.joinTowerTail(main_ln, can_split);
    try b.finishFrame(main_ln, f.frame, f.frames_out, f.cur_input, f.window, f.pos, f.step, f.count);
}
