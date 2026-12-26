//! Mixed-code FITQ routed-expert dispatch (fitq_mix.cu): compact 1D decode, fused 1-row, single-launch verify.
const std = @import("std");
const Module = @import("module.zig").Module;
const Function = @import("module.zig").Function;
const Stream = @import("stream.zig").Stream;
const launch = @import("launch.zig");
const grouped = @import("grouped.zig");
const host = @import("fitq_plan.zig");
const rules = @import("fitq_moe_rules.zig");
const moe = @import("fitq_moe.zig");
const Kernels = @import("fitq.zig").Kernels;

const Code = host.Code;

const moe_u1 = @import("fitq_moe_u1.zig");
pub const U1Fns = moe_u1.U1Fns;
pub const runU1 = moe_u1.runU1;

pub fn mixArgs(codes_: []const Code, of: u64) moe.MixArgs {
    var a: moe.MixArgs = .{ .of = of, .n = @intCast(codes_.len), .code = @splat(0) };
    for (codes_, a.code[0..codes_.len]) |cd, *o| o.* = @backingInt(cd);
    return a;
}

fn mixSide10(e: *const moe.Experts, k: *const Kernels, s: Stream, down_: bool, p: moe.PlanArgs, sd: moe.Side, mx: moe.MixArgs, routed: usize, ranks: u32, y: u64, ldy: u32, l3: bool, gu_pipe: bool) !void {
    if (down_ and (y % 16 != 0 or ldy % 4 != 0 or ldy < @as(u32, @intCast(sd.n)))) return error.FitqShape;
    const j: usize = @intFromBool(down_);
    const per_item: usize = @intCast(@divExact(sd.n128, 128));
    const max_units: usize = @as(usize, @intCast(p.nitems)) * per_item;
    const r: usize = @max(ranks, 1);
    const exp_units: usize = ((routed + r - 1) / r) * per_item;
    const occ = if (gu_pipe and !down_) e.mix10_p_occ else if (l3) e.mix10_l3_occ[j] else e.mix10_occ[j];
    const fn_ = if (gu_pipe and !down_) e.mix10_p_fn else if (l3) e.mix10_l3_fns[j] else e.mix10_fns[j];
    const chunk = rules.mix10Chunk(exp_units, @as(usize, k.sms) * occ);
    const ctas = rules.mix10Chunks(max_units, @intCast(mx.n), chunk);
    var a: launch.Args = .{};
    a.add(p);
    a.add(sd);
    if (down_) {
        a.add(y);
        a.add(@as(i32, @intCast(ldy)));
    }
    a.add(mx);
    a.add(@as(i32, @intCast(chunk)));
    try launch.launch(fn_, .{ .grid = .{ .x = ctas, .y = 1, .z = 1 }, .block = .{ .x = moe.gx_threads }, .shared = moe.gx_shared }, s, &a);
}

fn mixPlan(e: *const moe.Experts, s: Stream, p: moe.PlanArgs, m: moe.Mix, w: *const moe.Work) !void {
    var a: launch.Args = .{};
    a.add(p);
    a.add(m.gu_of);
    a.add(@as(i32, m.ngu));
    a.add(m.dn_of);
    a.add(@as(i32, m.ndn));
    a.add(w.mixPlanItems(false));
    a.add(w.mixPlanCounts(false));
    a.add(@as(i32, @intCast(w.nseg)));
    const grid: u32 = @as(u32, m.ngu) + @as(u32, m.ndn) + 1;
    try launch.launch(e.mix_plan_fn, .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = 256 } }, s, &a);
}

fn mixSelfPlan(e: *const moe.Experts, s: Stream, p: moe.PlanArgs, m: moe.Mix, w: *const moe.Work) !void {
    var a: launch.Args = .{};
    a.add(p);
    a.add(m.gu_of);
    a.add(@as(i32, m.ngu));
    a.add(m.dn_of);
    a.add(@as(i32, m.ndn));
    a.add(w.mixPlanItems(false));
    a.add(w.mixPlanCounts(false));
    a.add(@as(i32, @intCast(w.nseg)));
    try launch.launch(e.mix_selfplan_fn, .{ .grid = .{ .x = 1, .y = 1, .z = 1 }, .block = .{ .x = 256 } }, s, &a);
}

fn mixTables(e: *const moe.Experts, s: Stream, p: moe.PlanArgs, gu: moe.Side, dn: moe.Side, m: moe.Mix, w: *const moe.Work) !void {
    var a: launch.Args = .{};
    a.add(p);
    a.add(gu);
    a.add(dn);
    a.add(m.gu_of);
    a.add(@as(i32, m.ngu));
    a.add(m.dn_of);
    a.add(@as(i32, m.ndn));
    a.add(w.mixSegs(false, 0));
    a.add(w.mixSegs(true, 0));
    a.add(@as(i32, @intCast(w.nseg)));
    const grid: u32 = @as(u32, m.ngu) + @as(u32, m.ndn) + 1;
    try launch.launch(e.mix_tables_fn, .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = 256 } }, s, &a);
}

fn preLive(w: *const moe.Work, down: bool) u64 {
    return w.at(.mix) + @as(u64, @intFromBool(down)) * 4;
}

fn preLiveHi(w: *const moe.Work, down: bool) u64 {
    return w.at(.mix) + (2 + @as(u64, @intFromBool(down))) * 4;
}

fn preCodes(w: *const moe.Work, down: bool) u64 {
    const stride = std.mem.alignForward(u64, w.nseg, 16);
    return w.at(.mix) + 16 + @as(u64, @intFromBool(down)) * stride;
}

fn preTables(e: *const moe.Experts, s: Stream, p: moe.PlanArgs, gu: moe.Side, dn: moe.Side, m: moe.Mix, w: *const moe.Work, split: bool) !void {
    var a: launch.Args = .{};
    a.add(p);
    a.add(gu);
    a.add(dn);
    a.add(mixArgs(m.gu[0..m.ngu], m.gu_of));
    a.add(mixArgs(m.dn[0..m.ndn], m.dn_of));
    a.add(preCodes(w, false));
    a.add(preCodes(w, true));
    a.add(preLive(w, false));
    const fn_ = if (split) e.pre_tables_split_fn else e.pre_tables_fn;
    try launch.launch(fn_, .{ .grid = .{ .x = 18, .y = 1, .z = 1 }, .block = .{ .x = 256 } }, s, &a);
}

fn execPreMix(e: *const moe.Experts, k: *const Kernels, s: Stream, side_codes: []const Code, segs: u64, codes: u64, live: u64, live_hi: u64, nseg: u32, per_u: u32, t: usize, y_f32: u64, ldy: u32, members: u64, hdn_base: u64) !bool {
    if (nseg == 0) return false;
    if (per_u == 0 or segs % 8 != 0) return error.FitqShape;
    const scatter = y_f32 != 0;
    var tier: usize = 0;
    var has_p8 = false;
    for (side_codes) |cd| {
        if (cd == .plain8) {
            tier = 2;
            has_p8 = true;
        } else if (cd == .t6 or cd == .fq6 or cd == .fq5p5) {
            tier = @max(tier, 1);
        }
    }
    const grid = nseg * per_u;
    if (t == moe.quarter_tile) {
        var a: launch.Args = .{};
        a.add(segs);
        a.add(codes);
        a.add(live);
        a.add(@as(i32, @intCast(per_u)));
        if (scatter) {
            a.add(y_f32);
            a.add(@as(i32, @intCast(ldy)));
            a.add(members);
            a.add(hdn_base);
        }
        if (tier <= 1) {
            const fn_ = if (scatter) e.pre4_mix_t6_o4_out_fn else e.pre4_mix_t6_o4_rf_fn;
            try launch.launch(fn_, .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = 128 }, .shared = moe.pre4_w3_t6_shared }, s, &a);
        } else {
            try k.p5k.rfk.launchPre4Rf(s, tier, scatter, grid, &a);
        }
        return scatter;
    }
    if (t == moe.prompt_tile) {
        if (!k.promptCompactFits()) return error.FitqPromptNeedsSm80;
        var a_lo: launch.Args = .{};
        a_lo.add(segs);
        a_lo.add(codes);
        a_lo.add(live);
        a_lo.add(@as(i32, @intCast(per_u)));
        if (scatter) {
            a_lo.add(y_f32);
            a_lo.add(@as(i32, @intCast(ldy)));
            a_lo.add(members);
            a_lo.add(hdn_base);
        }
        try k.p5k.rfk.launchPre4Rf(s, tier, scatter, grid, &a_lo);
        var a_hi: launch.Args = .{};
        a_hi.add(segs);
        a_hi.add(codes);
        a_hi.add(live_hi);
        a_hi.add(live);
        a_hi.add(@as(i32, @intCast(per_u)));
        if (scatter) {
            a_hi.add(y_f32);
            a_hi.add(@as(i32, @intCast(ldy)));
            a_hi.add(members);
            a_hi.add(hdn_base);
        }
        try k.p5k.rfk.launchPre8Rf(s, has_p8, scatter, grid, &a_hi);
        return scatter;
    }
    if (!host.itemFits(k.smem_optin)) return error.FitqPromptNeedsSm80;
    var a: launch.Args = .{};
    a.add(segs);
    a.add(codes);
    a.add(live);
    a.add(@as(i32, @intCast(per_u)));
    try launch.launch(k.pre_mix2_fn, .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = 256 }, .shared = host.prompt_item_shared }, s, &a);
    return false;
}

fn leanMix10(e: *const moe.Experts, s: Stream, down_: bool, p: moe.PlanArgs, sd: moe.Side, mx: moe.MixArgs, w: *const moe.Work, y: u64, ldy: u32) !void {
    if (down_ and (y % 16 != 0 or ldy % 4 != 0 or ldy < @as(u32, @intCast(sd.n)))) return error.FitqShape;
    const j: usize = @intFromBool(down_);
    const ctas: u32 = @intCast(@as(usize, @intCast(p.nitems)) * @as(usize, @intCast(@divExact(sd.n128, 128))));
    var a: launch.Args = .{};
    a.add(p);
    a.add(sd);
    if (down_) {
        a.add(y);
        a.add(@as(i32, @intCast(ldy)));
    }
    a.add(mx);
    a.add(w.mixPlanItems(down_));
    a.add(w.mixPlanCounts(down_));
    a.add(@as(i32, @intCast(w.nseg)));
    try launch.launch(e.mix10_lean_fns[j], .{ .grid = .{ .x = ctas, .y = 1, .z = 1 }, .block = .{ .x = moe.gx_threads }, .shared = moe.gx_shared }, s, &a);
}

fn gateUpMix10Fed(e: *const moe.Experts, k: *const Kernels, s: Stream, p: moe.PlanArgs, gu: moe.Side, mx: moe.MixArgs, f: moe.Feed, ranks: u32) !void {
    if (f.rows > moe.gf8_rows) return error.FitqShape;
    const units: u64 = @as(u64, @intCast(p.nitems)) * @as(u64, @intCast(@divExact(gu.n128, 128)));
    const r: u64 = @max(ranks, 1);
    const wide = (units + r - 1) / r <= k.sms * e.mix10f_occ[1];
    const threads: u32 = if (wide) moe.gx_wide_threads else moe.gx_threads;
    var a: launch.Args = .{};
    a.add(p);
    a.add(gu);
    a.add(mx);
    a.add(f);
    try launch.launch(e.mix10f_fns[@intFromBool(wide)], .{ .grid = .{ .x = @intCast(units), .y = 1, .z = 1 }, .block = .{ .x = threads }, .shared = moe.mixFedShared(threads / 32, @intCast(f.d)) }, s, &a);
}

fn downMix10Fed(e: *const moe.Experts, s: Stream, p: moe.PlanArgs, dn: moe.Side, mx: moe.MixArgs, y: u64, ldy: u32, f: moe.Feed, pipe: bool) !void {
    if (f.rows > moe.fed_rows or y % 16 != 0 or ldy % 4 != 0 or ldy < @as(u32, @intCast(dn.n))) return error.FitqShape;
    const units: u64 = @as(u64, @intCast(p.nitems)) * @as(u64, @intCast(@divExact(dn.n128, 128)));
    var a: launch.Args = .{};
    a.add(p);
    a.add(dn);
    a.add(y);
    a.add(@as(i32, @intCast(ldy)));
    a.add(mx);
    a.add(f);
    try launch.launch(if (pipe) e.mix10df_pipe_fn else e.mix10df_fn, .{ .grid = .{ .x = @intCast(units), .y = 1, .z = 1 }, .block = .{ .x = moe.gx_threads }, .shared = moe.gfShared(@intCast(f.d)) }, s, &a);
}

fn downMix10FedSc(e: *const moe.Experts, s: Stream, p: moe.PlanArgs, dn: moe.Side, mx: moe.MixArgs, y: u64, ldy: u32, f: moe.Feed, caps: [2]f32, units: u32) !void {
    if (f.rows > moe.fed_rows or y % 16 != 0 or ldy % 4 != 0 or ldy < @as(u32, @intCast(dn.n))) return error.FitqShape;
    var a: launch.Args = .{};
    a.add(p);
    a.add(dn);
    a.add(y);
    a.add(@as(i32, @intCast(ldy)));
    a.add(mx);
    a.add(f);
    a.add(caps[0]);
    a.add(caps[1]);
    try launch.launch(e.mix10df_sc_fn, .{ .grid = .{ .x = units, .y = 1, .z = 1 }, .block = .{ .x = moe.gx_threads }, .shared = moe.gfShared(@intCast(f.d)) }, s, &a);
}

fn verifyMix10(e: *const moe.Experts, s: Stream, down_: bool, p: moe.PlanArgs, sd: moe.Side, mx: moe.MixArgs, y: u64, ldy: u32) !void {
    if (down_ and (y % 16 != 0 or ldy % 4 != 0 or ldy < @as(u32, @intCast(sd.n)))) return error.FitqShape;
    const j: usize = @intFromBool(down_);
    const chunk: u32 = 2;
    const max_units: usize = @as(usize, @intCast(p.nitems)) * @as(usize, @intCast(@divExact(sd.n128, 128)));
    const ctas = rules.mix10Chunks(max_units, @intCast(mx.n), chunk);
    var a: launch.Args = .{};
    a.add(p);
    a.add(sd);
    if (down_) {
        a.add(y);
        a.add(@as(i32, @intCast(ldy)));
    }
    a.add(mx);
    a.add(@as(i32, @intCast(chunk)));
    try launch.launch(e.mix10v_fns[j], .{ .grid = .{ .x = ctas, .y = 1, .z = 1 }, .block = .{ .x = moe.gx_threads }, .shared = moe.gx_shared }, s, &a);
}

/// Size `PlanArgs.nitems` for `runTok16` (self-plan builds tile-16 segments directly; table mode reads caller plan).
pub fn tok16TabPlan(p: moe.PlanArgs, nseg_t16: u32, self_plan: bool) moe.PlanArgs {
    var out = p;
    if (self_plan) out.nitems = @intCast(nseg_t16);
    return out;
}

/// Unified TOK=16 direct-from-sW MoE path for uniform and mixed layers (M=2..320).
pub fn runTok16(e: *const moe.Experts, k: *const Kernels, s: Stream, l: moe.Layer, m_opt: ?moe.Mix, w: *const moe.Work, c: moe.Call, p: moe.PlanArgs, gu: moe.Side, dn: moe.Side, xin: host.Rows, xdn: host.Rows, self_plan: bool) !void {
    if (c.y % 16 != 0 or c.ldy % 4 != 0 or c.ldy < l.dims or c.plan.members == 0) return error.FitqShape;
    const nseg_t16: u32 = @intCast(grouped.maxItems(c.rows * w.slots, l.experts + 1, moe.tile));
    if (w.nseg != 0 and nseg_t16 > w.nseg) return error.FitqShape;
    const mx_gu: moe.MixArgs = if (m_opt) |m| mixArgs(m.gu[0..m.ngu], m.gu_of) else std.mem.zeroes(moe.MixArgs);
    const mx_dn: moe.MixArgs = if (m_opt) |m| mixArgs(m.dn[0..m.ndn], m.dn_of) else std.mem.zeroes(moe.MixArgs);
    const gu_sc: i32 = if (m_opt) |m| (if (m.ngu == 1) @backingInt(m.gu[0]) else -1) else @backingInt(l.gu.code);
    const dn_sc: i32 = if (m_opt) |m| (if (m.ndn == 1) @backingInt(m.dn[0]) else -1) else @backingInt(l.dn.code);

    var atab: launch.Args = .{};
    atab.add(tok16TabPlan(p, nseg_t16, self_plan));
    atab.add(gu);
    atab.add(dn);
    atab.add(mx_gu);
    atab.add(mx_dn);
    atab.add(gu_sc);
    atab.add(dn_sc);
    atab.add(preCodes(w, false));
    atab.add(preCodes(w, true));
    atab.add(preLive(w, false));
    if (self_plan) {
        const sp_fn = if (l.experts <= 256) e.selfplan_t16_fast_fn else e.selfplan_t16_fn;
        try launch.launch(sp_fn, .{ .grid = .{ .x = 1, .y = 1, .z = 1 }, .block = .{ .x = 256 } }, s, &atab);
    } else {
        try launch.launch(e.pre_tables_t16_fn, .{ .grid = .{ .x = 18, .y = 1, .z = 1 }, .block = .{ .x = 256 } }, s, &atab);
    }

    if (!c.xin_ready) try k.produce(s, c.x, c.ldx, l.dims, l.gu.rot_in, l.gu.signs, 0, 0, xin, c.rows, 0);

    const gu_per_u: u32 = @divExact(@as(u32, @intCast(gu.n128)), 128);
    if (gu_sc == @backingInt(Code.t6) and c.rows <= 10) {
        var agu: launch.Args = .{};
        agu.add(w.at(.segs_gu));
        agu.add(preLive(w, false));
        agu.add(@as(i32, @intCast(gu_per_u)));
        try launch.launch(e.gu_dir_t6_fn, .{ .grid = .{ .x = nseg_t16 * gu_per_u, .y = 1, .z = 1 }, .block = .{ .x = 128 } }, s, &agu);
    } else {
        var agu: launch.Args = .{};
        agu.add(w.at(.segs_gu));
        agu.add(preCodes(w, false));
        agu.add(preLive(w, false));
        agu.add(@as(i32, @intCast(gu_per_u)));
        try launch.launch(e.pre4_t16_rf_fn, .{ .grid = .{ .x = nseg_t16 * gu_per_u, .y = 1, .z = 1 }, .block = .{ .x = 128 }, .shared = moe.pre4_t16_shared }, s, &agu);
    }

    try e.runAct(k, s, l, w, c, xdn);

    const dn_per_u: u32 = @divExact(@as(u32, @intCast(dn.n128)), 128);
    var adn: launch.Args = .{};
    adn.add(w.at(.segs_dn));
    adn.add(preCodes(w, true));
    adn.add(preLive(w, true));
    adn.add(@as(i32, @intCast(dn_per_u)));
    adn.add(c.y);
    adn.add(@as(i32, @intCast(c.ldy)));
    adn.add(c.plan.members);
    adn.add(w.at(.hdn));
    try launch.launch(e.pre4_t16_out_fn, .{ .grid = .{ .x = nseg_t16 * dn_per_u, .y = 1, .z = 1 }, .block = .{ .x = 128 }, .shared = moe.pre4_t16_shared }, s, &adn);
}

/// Dispatch one mixed-code routed FITQ MoE layer call.
pub fn runMixed(e: *const moe.Experts, k: *const Kernels, s: Stream, l: moe.Layer, m: moe.Mix, w: *const moe.Work, c: moe.Call) !void {
    const routed = c.rows * c.topk;
    const t = moe.capTileForSmem(moe.callTile(l, c, w.slots), k.smem_optin);
    if (t != moe.tile and t != moe.quarter_tile and t != moe.prompt_tile and t != moe.item_tile) return error.FitqShape;
    const nseg: u32 = @intCast(grouped.maxItems(c.rows * w.slots, l.experts + 1, t));
    if (nseg > w.nseg) return error.FitqShape;
    var vcode = true;
    for (m.gu[0..m.ngu]) |cd| vcode = vcode and rules.verifyCode(cd, c.rows, l.dims, l.width);
    for (m.dn[0..m.ndn]) |cd| vcode = vcode and rules.verifyCode(cd, c.rows, l.dims, l.width);
    const small = t == moe.tile and moe.mixedCall(l, m, c.rows, w.slots);
    const ver = !small and t == moe.tile and moe.verifyFits(l, c.rows, nseg) and (c.verify orelse (vcode and c.rows <= l.verify_upto));
    const xin = moe.inRows(l, w);
    const xdn: host.Rows = .{ .xq = w.at(.xdn), .ldx = host.rowPitch(l.width), .amax = w.at(.amax_dn), .sum = w.at(.sum_dn) };
    const p: moe.PlanArgs = .{ .items = c.plan.items, .counts = c.plan.counts, .members = c.plan.members, .nitems = @intCast(nseg), .slots = @intCast(w.slots), .experts = @intCast(l.experts), .tok = w.at(.tok), .sidx = w.at(.sidx) };
    var gu = moe.side(l.gu, xin, w.at(.hgu), 2 * l.width, w, .segs_gu);
    gu.acc = w.at(.ks_acc);
    gu.cnt = w.at(.ks_cnt);
    const dn = moe.side(l.dn, xdn, w.at(.hdn), l.dims, w, .segs_dn);
    const pipe = rules.moePipeOn();
    const selfplan_opt = rules.moeSelfplanOn();
    const pair_pack_ok = @as(usize, c.rows) * w.slots < 65536 and l.experts < 2048 and nseg <= rules.gx_vitems;
    if (small) {
        const self_plan = moe.plansItself(l, c.rows, w.slots);
        var pg = p;
        if (self_plan) {
            pg.picks = c.picks;
            pg.npairs = @intCast(c.rows * w.slots);
        }
        const gu1: ?Code = if (m.ngu == 1) m.gu[0] else null;
        const dn1: ?Code = if (m.ndn == 1) m.dn[0] else null;
        const fd = moe.fed(l, c);
        if (c.rows == 1 and self_plan and c.picks != 0) {
            return runU1(e, k, s, l, m, w, c, pg, gu, dn, xin, xdn, fd);
        }
        const tok16_ok = rules.preOptOn() and c.verify != true and rules.tok16Fits(c.rows, c.topk, l.experts) and
            !rules.sideHasPlain8(m.gu[0..m.ngu]) and !rules.sideHasPlain8(m.dn[0..m.ndn]) and
            c.y % 16 == 0 and c.ldy % 4 == 0 and c.ldy >= l.dims and c.plan.members != 0;
        const fast_sp = rules.tok16SelfPlanFits(c.rows, w.slots, l.experts, rules.sideHasPlain8(m.gu[0..m.ngu]) or rules.sideHasPlain8(m.dn[0..m.ndn]), l.gu.rot_in, l.dn.rot_in);
        const sp_ok = if (fast_sp) (c.picks != 0) else (c.picks != 0 and c.rows * w.slots <= 256 and c.plan.items != 0 and c.plan.counts != 0);
        if (!fd and tok16_ok and (!self_plan or sp_ok)) {
            return runTok16(e, k, s, l, m, w, c, if (self_plan) pg else p, gu, dn, xin, xdn, self_plan);
        }
        const lean_self = pipe and rules.p5On() and !fd and self_plan and pair_pack_ok and (gu1 == null or dn1 == null);
        const lean_small = pipe and !fd and !self_plan and pair_pack_ok and (gu1 == null or dn1 == null);
        const use_lean = lean_self or lean_small;
        if (lean_self) {
            try mixSelfPlan(e, s, pg, m, w);
        } else if (lean_small) {
            try mixPlan(e, s, p, m, w);
        }
        const fgu: moe.Feed = .{ .x = c.x, .ldx = @intCast(c.ldx), .d = @intCast(l.dims), .rows = @intCast(c.rows), .isign = l.gu.signs, .sstride = 0 };
        if (fd) {
            if (gu1) |cd| try e.gateUpFed(k, s, cd, pg, gu, fgu) else try gateUpMix10Fed(e, k, s, pg, gu, mixArgs(m.gu[0..m.ngu], m.gu_of), fgu, l.ranks);
        } else {
            if (!c.xin_ready) try k.produce(s, c.x, c.ldx, l.dims, l.gu.rot_in, l.gu.signs, 0, 0, xin, c.rows, 0);
            const gu_pipe = pipe and self_plan and c.rows == 1;
            if (use_lean) try leanMix10(e, s, false, p, gu, mixArgs(m.gu[0..m.ngu], m.gu_of), w, 0, 0) else if (gu1) |cd| try e.gateUp(k, s, cd, pg, gu) else try mixSide10(e, k, s, false, pg, gu, mixArgs(m.gu[0..m.ngu], m.gu_of), routed, l.ranks, 0, 0, pipe and !gu_pipe, gu_pipe);
        }
        const fdn: moe.Feed = .{ .x = w.at(.hgu), .ldx = @intCast(2 * l.width), .d = @intCast(l.width), .rows = @intCast(c.rows), .isign = l.dn.signs, .sstride = @intCast(l.dn.sstride) };
        if (dn1 != null and fd and c.act == null) return e.downFed(k, s, dn1.?, p, dn, c.y, c.ldy, fdn);
        if (dn1 == null and fd and c.act == null) {
            const dn_units: u64 = @as(u64, @intCast(p.nitems)) * @as(u64, @intCast(@divExact(dn.n128, 128)));
            const r: u64 = @max(l.ranks, 1);
            const df_occ = if (pipe) e.mix10df_pipe_occ else e.mix10df_occ;
            if ((dn_units + r - 1) / r <= k.sms * df_occ)
                return downMix10Fed(e, s, p, dn, mixArgs(m.dn[0..m.ndn], m.dn_of), c.y, c.ldy, fdn, pipe);
        }
        if (dn1 == null and pipe and c.rows == 1 and c.softcap != null and l.dn.rot_in == 128 and dn.n128 <= 1024 and l.width % 128 == 0 and l.width / 128 <= moe.gf_blocks) {
            const live_items: u64 = @min(@as(u64, @intCast(p.nitems)), @as(u64, c.rows) * c.topk);
            const dn_units: u64 = live_items * @as(u64, @intCast(@divExact(dn.n128, 128)));
            const r: u64 = @max(l.ranks, 1);
            if (dn_units > 0 and (dn_units + r - 1) / r <= k.sms * e.mix10df_sc_occ)
                return downMix10FedSc(e, s, p, dn, mixArgs(m.dn[0..m.ndn], m.dn_of), c.y, c.ldy, fdn, c.softcap.?, @intCast(dn_units));
        }
        try e.runAct(k, s, l, w, c, xdn);
        if (use_lean) return leanMix10(e, s, true, p, dn, mixArgs(m.dn[0..m.ndn], m.dn_of), w, c.y, c.ldy);
        if (dn1) |cd| return e.down(k, s, cd, p, dn, c.y, c.ldy);
        return mixSide10(e, k, s, true, p, dn, mixArgs(m.dn[0..m.ndn], m.dn_of), routed, l.ranks, c.y, c.ldy, pipe and c.rows > 1, false);
    }
    const tok16_ok = rules.preOptOn() and c.verify != true and rules.tok16Fits(c.rows, c.topk, l.experts) and
        !rules.sideHasPlain8(m.gu[0..m.ngu]) and !rules.sideHasPlain8(m.dn[0..m.ndn]) and
        c.y % 16 == 0 and c.ldy % 4 == 0 and c.ldy >= l.dims and c.plan.members != 0;
    if ((ver or t == moe.quarter_tile) and tok16_ok) {
        const fast_sp = rules.tok16SelfPlanFits(c.rows, w.slots, l.experts, rules.sideHasPlain8(m.gu[0..m.ngu]) or rules.sideHasPlain8(m.dn[0..m.ndn]), l.gu.rot_in, l.dn.rot_in);
        if (fast_sp and c.picks != 0) {
            var pfast = p;
            pfast.picks = c.picks;
            pfast.npairs = @intCast(c.rows * w.slots);
            return runTok16(e, k, s, l, m, w, c, pfast, gu, dn, xin, xdn, true);
        }
        if (c.plan.items != 0 and c.plan.counts != 0) {
            return runTok16(e, k, s, l, m, w, c, p, gu, dn, xin, xdn, false);
        }
    }
    const gu_vm10 = ver and pair_pack_ok and m.ngu > 1 and c.rows <= rules.vm10MaxRows(m.ngu, l.ranks);
    const dn_vm10 = ver and pair_pack_ok and m.ndn > 1 and c.rows <= rules.vm10MaxRows(m.ndn, l.ranks);
    const unified_pre = !ver and rules.preOptOn() and (t == moe.quarter_tile or t == moe.prompt_tile or t == moe.item_tile);
    const fast_tables = !ver and !unified_pre and selfplan_opt;
    const need_split = !unified_pre and !fast_tables and !((gu_vm10 or (ver and m.ngu == 1)) and (dn_vm10 or (ver and m.ndn == 1)));
    const lean_ver = pipe and ver and !need_split and (gu_vm10 or dn_vm10);
    if (need_split) try e.split(s, p, m, w);
    if (lean_ver) try mixPlan(e, s, p, m, w);
    if (fast_tables) try mixTables(e, s, p, gu, dn, m, w);
    if (unified_pre) try preTables(e, s, p, gu, dn, m, w, t == moe.prompt_tile);
    if (!c.xin_ready) try k.produce(s, c.x, c.ldx, l.dims, l.gu.rot_in, l.gu.signs, 0, 0, xin, c.rows, 0);
    if (gu_vm10) {
        if (lean_ver) try leanMix10(e, s, false, p, gu, mixArgs(m.gu[0..m.ngu], m.gu_of), w, 0, 0) else try verifyMix10(e, s, false, p, gu, mixArgs(m.gu[0..m.ngu], m.gu_of), 0, 0);
    } else if (ver and m.ngu == 1) {
        try e.verify(k, s, m.gu[0], rules.verifyPipe(m.gu[0], c.rows, l.dims), p, gu, false, 0, 0);
    } else if (unified_pre) {
        _ = try execPreMix(e, k, s, m.gu[0..m.ngu], w.at(.segs_gu), preCodes(w, false), preLive(w, false), preLiveHi(w, false), nseg, @divExact(@as(u32, @intCast(gu.n128)), 128), t, 0, 0, 0, 0);
    } else {
        for (m.gu[0..m.ngu], 0..) |cd, g| {
            var pg = p;
            pg.items = w.mixItems(false, g);
            pg.counts = w.mixCounts(false, g);
            if (ver) {
                try e.verify(k, s, cd, rules.verifyPipe(cd, c.rows, l.dims), pg, gu, false, 0, 0);
            } else if (fast_tables) {
                var kd = l.gu;
                kd.code = cd;
                try kd.exec(k, s, w.mixSegs(false, g), nseg, t);
            } else {
                try e.table(s, pg, gu, dn);
                var kd = l.gu;
                kd.code = cd;
                try kd.exec(k, s, w.at(.segs_gu), nseg, t);
            }
        }
    }
    try e.runAct(k, s, l, w, c, xdn);
    var scattered = false;
    if (dn_vm10) {
        if (lean_ver) try leanMix10(e, s, true, p, dn, mixArgs(m.dn[0..m.ndn], m.dn_of), w, c.y, c.ldy) else try verifyMix10(e, s, true, p, dn, mixArgs(m.dn[0..m.ndn], m.dn_of), c.y, c.ldy);
    } else if (ver and m.ndn == 1) {
        try e.verify(k, s, m.dn[0], rules.verifyPipe(m.dn[0], c.rows, l.dims), p, dn, true, c.y, c.ldy);
    } else if (unified_pre) {
        const fuse_out = c.y % 16 == 0 and c.ldy % 4 == 0 and c.ldy >= l.dims;
        scattered = try execPreMix(e, k, s, m.dn[0..m.ndn], w.at(.segs_dn), preCodes(w, true), preLive(w, true), preLiveHi(w, true), nseg, @divExact(@as(u32, @intCast(dn.n128)), 128), t, if (fuse_out) c.y else 0, c.ldy, c.plan.members, w.at(.hdn));
    } else {
        for (m.dn[0..m.ndn], 0..) |cd, g| {
            var pd = p;
            pd.items = w.mixItems(true, g);
            pd.counts = w.mixCounts(true, g);
            if (ver) {
                try e.verify(k, s, cd, rules.verifyPipe(cd, c.rows, l.dims), pd, dn, true, c.y, c.ldy);
            } else if (fast_tables) {
                var kd = l.dn;
                kd.code = cd;
                try kd.exec(k, s, w.mixSegs(true, g), nseg, t);
            } else {
                try e.table(s, pd, gu, dn);
                var kd = l.dn;
                kd.code = cd;
                try kd.exec(k, s, w.at(.segs_dn), nseg, t);
            }
        }
    }
    if (!ver and !scattered) try e.scatter(s, w.at(.hdn), l.dims, l.dims, c.plan.members, c.picks, l.experts, c.y, c.ldy, routed);
}
