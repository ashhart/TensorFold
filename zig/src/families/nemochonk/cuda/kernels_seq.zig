// GDP, DSA sparse attention (with BF16 MMA prefill), and MXFP4 routed-expert CUDA launch wrappers.
const cuda = @import("cuda");
const kt = @import("kernel_types.zig");

const Stream = cuda.Stream;
const Args = cuda.Args;
const launch = cuda.launch.launch;
const Ref = kt.Ref;
const GdpArgs = kt.GdpArgs;
const GdpState = kt.GdpState;
const GdpWeights = kt.GdpWeights;
const GdpChunkArgs = kt.GdpChunkArgs;
const DsaArgs = kt.DsaArgs;
const PlanArgs = kt.PlanArgs;
const XpArgs = kt.XpArgs;

pub const Ops = struct {
    pub fn gdpDec(k: anytype, s: Stream, qkvg: Ref, y: Ref, gseg: Ref, nseg: u32, gst: GdpState, gw: GdpWeights, ga: GdpArgs) !void {
        var args = Args{};
        args.add(qkvg.ptr);
        args.add(y.ptr);
        args.add(gseg.ptr);
        args.add(gst);
        args.add(gw);
        args.add(ga);
        try launch(k.gdp_dec, .{ .grid = .{ .x = 24, .y = nseg }, .block = .{ .x = 512 } }, s, &args);
    }

    pub fn gdpDec4Commit(k: anytype, s: Stream, qkvg: Ref, gdp_u: Ref, o_norm: Ref, y: Ref, gseg: Ref, gst: GdpState, gw: GdpWeights, ga: GdpArgs) !void {
        var a1 = Args{};
        a1.add(qkvg.ptr);
        a1.add(gdp_u.ptr);
        a1.add(gseg.ptr);
        a1.add(gst);
        a1.add(gw);
        a1.add(ga);
        try launch(k.gdp_dec4_commit, .{ .grid = .{ .x = 96, .y = 1 }, .block = .{ .x = 128 } }, s, &a1);

        var a2 = Args{};
        a2.add(qkvg.ptr);
        a2.add(gdp_u.ptr);
        a2.add(o_norm.ptr);
        a2.add(y.ptr);
        a2.add(gseg.ptr);
        a2.add(gst);
        a2.add(ga);
        try launch(k.gdp_onorm_tail, .{ .grid = .{ .x = 96 }, .block = .{ .x = 64 } }, s, &a2);
    }

    pub fn gdpRound(k: anytype, s: Stream, qkvg: Ref, gdp_gb: Ref, gdp_u: Ref, o_norm: Ref, y: Ref, gseg: Ref, nseg: u32, rows: u32, gst: GdpState, gw: GdpWeights, ga: GdpArgs) !void {
        var a1 = Args{};
        a1.add(qkvg.ptr);
        a1.add(gdp_gb.ptr);
        a1.add(gseg.ptr);
        a1.add(gst);
        a1.add(gw);
        a1.add(ga);
        try launch(k.gdp_conv, .{ .grid = .{ .x = 24, .y = nseg }, .block = .{ .x = 256 } }, s, &a1);

        var a2 = Args{};
        a2.add(qkvg.ptr);
        a2.add(gdp_gb.ptr);
        a2.add(gdp_u.ptr);
        a2.add(gseg.ptr);
        a2.add(gst);
        a2.add(ga);
        try launch(k.gdp_state, .{ .grid = .{ .x = 96, .y = nseg }, .block = .{ .x = 128 } }, s, &a2);

        var a3 = Args{};
        a3.add(gdp_u.ptr);
        a3.add(o_norm.ptr);
        a3.add(y.ptr);
        a3.add(ga.eps);
        try launch(k.gdp_onorm, .{ .grid = .{ .x = 24, .y = rows }, .block = .{ .x = 32 } }, s, &a3);
    }

    pub fn gdpChunkMma(k: anytype, s: Stream, qkvg: Ref, scr: Ref, gdp_u: Ref, o_norm: Ref, y: Ref, gst: GdpState, gw: GdpWeights, ca: GdpChunkArgs) !void {
        var a1 = Args{};
        a1.add(qkvg.ptr);
        a1.add(scr.ptr);
        a1.add(gst);
        a1.add(gw);
        a1.add(ca);
        try launch(k.gdp_chunk_qkv, .{ .grid = .{ .x = 24, .y = ca.nc }, .block = .{ .x = 128 } }, s, &a1);

        var a2 = Args{};
        a2.add(scr.ptr);
        a2.add(ca);
        try launch(k.gdp_chunk_wy, .{ .grid = .{ .x = 24, .y = ca.nc }, .block = .{ .x = 128 } }, s, &a2);

        var a3 = Args{};
        a3.add(qkvg.ptr);
        a3.add(scr.ptr);
        a3.add(gdp_u.ptr);
        a3.add(gst);
        a3.add(ca);
        try launch(k.gdp_chunk_recur_mma, .{ .grid = .{ .x = 2, .y = 24 }, .block = .{ .x = 128 } }, s, &a3);

        var a4 = Args{};
        a4.add(gdp_u.ptr);
        a4.add(o_norm.ptr);
        a4.add(y.ptr);
        a4.add(ca.eps);
        try launch(k.gdp_onorm, .{ .grid = .{ .x = 24, .y = ca.rows }, .block = .{ .x = 32 } }, s, &a4);
    }

    pub fn dsaKvIxWrite(k: anytype, s: Stream, qkv: Ref, kv_cache: Ref, ln_w: Ref, ln_b: Ref, ix_cache: Ref, mrows: Ref, da: DsaArgs) !void {
        var args = Args{};
        args.add(qkv.ptr);
        args.add(kv_cache.ptr);
        args.add(ln_w.ptr);
        args.add(ln_b.ptr);
        args.add(ix_cache.ptr);
        args.add(mrows.ptr);
        args.add(da);
        try launch(k.dsa_kv_ix_write, .{ .grid = .{ .x = da.rows }, .block = .{ .x = 256 } }, s, &args);
    }

    pub fn dsaIxScores(k: anytype, s: Stream, q_ix: Ref, w_ix: Ref, ix_cache: Ref, mrows: Ref, scores: Ref, active_len: u32, da: DsaArgs) !void {
        var args = Args{};
        args.add(q_ix.ptr);
        args.add(w_ix.ptr);
        args.add(ix_cache.ptr);
        args.add(mrows.ptr);
        args.add(scores.ptr);
        args.add(da);
        try launch(k.dsa_ix_scores, .{ .grid = .{ .x = (active_len + 3) / 4, .y = da.rows }, .block = .{ .x = 128 } }, s, &args);
    }

    pub fn dsaIxTopk(k: anytype, s: Stream, scores: Ref, mrows: Ref, topk_idx: Ref, da: DsaArgs) !void {
        var args = Args{};
        args.add(scores.ptr);
        args.add(mrows.ptr);
        args.add(topk_idx.ptr);
        args.add(da);
        try launch(k.dsa_ix_topk, .{ .grid = .{ .x = da.rows }, .block = .{ .x = 256 } }, s, &args);
    }

    pub fn dsaMqaPrefillMma(k: anytype, s: Stream, qkv: Ref, kv_cache: Ref, mrows: Ref, topk_idx: Ref, out: Ref, da: DsaArgs) !void {
        var args = Args{};
        args.add(qkv.ptr);
        args.add(kv_cache.ptr);
        args.add(mrows.ptr);
        args.add(topk_idx.ptr);
        args.add(out.ptr);
        args.add(da);
        try launch(k.dsa_mqa_prefill_mma, .{ .grid = .{ .x = da.rows }, .block = .{ .x = 128 } }, s, &args);
    }

    pub fn dsaMqaDirect(k: anytype, s: Stream, qkv: Ref, kv_cache: Ref, mrows: Ref, topk_idx: Ref, out: Ref, da: DsaArgs) !void {
        var args = Args{};
        args.add(qkv.ptr);
        args.add(kv_cache.ptr);
        args.add(mrows.ptr);
        args.add(topk_idx.ptr);
        args.add(out.ptr);
        args.add(da);
        try launch(k.dsa_mqa_direct, .{ .grid = .{ .x = da.rows }, .block = .{ .x = 256 } }, s, &args);
    }

    pub fn dsaMqaAttend(k: anytype, s: Stream, qkv: Ref, kv_cache: Ref, mrows: Ref, topk_idx: Ref, partial: Ref, da: DsaArgs) !void {
        var args = Args{};
        args.add(qkv.ptr);
        args.add(kv_cache.ptr);
        args.add(mrows.ptr);
        args.add(topk_idx.ptr);
        args.add(partial.ptr);
        args.add(da);
        try launch(k.dsa_mqa_attend, .{ .grid = .{ .x = da.splits, .y = da.rows }, .block = .{ .x = 256 } }, s, &args);
    }

    pub fn dsaMqaMerge(k: anytype, s: Stream, partial: Ref, out: Ref, da: DsaArgs) !void {
        var args = Args{};
        args.add(partial.ptr);
        args.add(out.ptr);
        args.add(da);
        try launch(k.dsa_mqa_merge, .{ .grid = .{ .x = 16, .y = da.rows }, .block = .{ .x = 256 } }, s, &args);
    }

    pub fn xpW1R1(k: anytype, s: Stream, x: Ref, table: Ref, tids: Ref, act: Ref, xa: XpArgs) !void {
        var args = Args{};
        args.add(x.ptr);
        args.add(table.ptr);
        args.add(tids.ptr);
        args.add(act.ptr);
        args.add(xa);
        try launch(k.xp_w1_r1, .{ .grid = .{ .x = (xa.N + 31) / 32, .y = xa.topk }, .block = .{ .x = 128 } }, s, &args);
    }

    pub fn xpW2R1(k: anytype, s: Stream, act: Ref, table: Ref, tids: Ref, xout: Ref, xa: XpArgs) !void {
        var args = Args{};
        args.add(act.ptr);
        args.add(table.ptr);
        args.add(tids.ptr);
        args.add(xout.ptr);
        args.add(xa);
        try launch(k.xp_w2_r1, .{ .grid = .{ .x = (xa.N + 7) / 8, .y = xa.topk }, .block = .{ .x = 128 } }, s, &args);
    }

    pub fn xpCombineNormR1(k: anytype, s: Stream, xout: Ref, tw: Ref, nw: Ref, ynorm: Ref, xa: XpArgs) !void {
        var args = Args{};
        args.add(xout.ptr);
        args.add(tw.ptr);
        args.add(nw.ptr);
        args.add(ynorm.ptr);
        args.add(xa);
        try launch(k.xp_combine_norm_r1, .{ .grid = .{ .x = 1 }, .block = .{ .x = 256 } }, s, &args);
    }

    pub fn routePlan(k: anytype, s: Stream, tids: Ref, slots: Ref, nslots: Ref, pairs: Ref, where: Ref, tiles: Ref, pa: PlanArgs) !void {
        var args = Args{};
        args.add(tids.ptr);
        args.add(slots.ptr);
        args.add(nslots.ptr);
        args.add(pairs.ptr);
        args.add(where.ptr);
        args.add(tiles.ptr);
        args.add(pa);
        try launch(k.route_plan, .{ .grid = .{ .x = 1 }, .block = .{ .x = 512 } }, s, &args);
    }

    pub fn xpW1Rp4(k: anytype, s: Stream, x: Ref, table: Ref, slots: Ref, nslots: Ref, pairs: Ref, act: Ref, max_slots: u32, xa: XpArgs) !void {
        var args = Args{};
        args.add(x.ptr);
        args.add(table.ptr);
        args.add(slots.ptr);
        args.add(nslots.ptr);
        args.add(pairs.ptr);
        args.add(act.ptr);
        args.add(xa);
        try launch(k.xp_w1_rp4, .{ .grid = .{ .x = (xa.N + 31) / 32, .y = max_slots }, .block = .{ .x = 128 } }, s, &args);
    }

    pub fn xpW2Rp4(k: anytype, s: Stream, act: Ref, table: Ref, slots: Ref, nslots: Ref, pairs: Ref, xout: Ref, max_slots: u32, xa: XpArgs) !void {
        var args = Args{};
        args.add(act.ptr);
        args.add(table.ptr);
        args.add(slots.ptr);
        args.add(nslots.ptr);
        args.add(pairs.ptr);
        args.add(xout.ptr);
        args.add(xa);
        try launch(k.xp_w2_rp4, .{ .grid = .{ .x = (xa.N + 7) / 8, .y = max_slots }, .block = .{ .x = 128 } }, s, &args);
    }

    pub fn xpW1Mma(k: anytype, s: Stream, x: Ref, table: Ref, tiles: Ref, nslots: Ref, pairs: Ref, act: Ref, max_tiles: u32, xa: XpArgs) !void {
        var args = Args{};
        args.add(x.ptr);
        args.add(table.ptr);
        args.add(tiles.ptr);
        args.add(nslots.ptr);
        args.add(pairs.ptr);
        args.add(act.ptr);
        args.add(xa);
        try launch(k.xp_w1_mma, .{ .grid = .{ .x = (xa.N + 63) / 64, .y = max_tiles }, .block = .{ .x = 256 } }, s, &args);
    }

    pub fn xpW2Mma(k: anytype, s: Stream, act: Ref, table: Ref, tiles: Ref, nslots: Ref, xout: Ref, max_tiles: u32, xa: XpArgs) !void {
        var args = Args{};
        args.add(act.ptr);
        args.add(table.ptr);
        args.add(tiles.ptr);
        args.add(nslots.ptr);
        args.add(xout.ptr);
        args.add(xa);
        try launch(k.xp_w2_mma, .{ .grid = .{ .x = (xa.N + 63) / 64, .y = max_tiles }, .block = .{ .x = 256 } }, s, &args);
    }

    pub fn xpCombineNorm(k: anytype, s: Stream, xout: Ref, where: Ref, tw: Ref, nw: Ref, ynorm: Ref, xa: XpArgs) !void {
        var args = Args{};
        args.add(xout.ptr);
        args.add(where.ptr);
        args.add(tw.ptr);
        args.add(nw.ptr);
        args.add(ynorm.ptr);
        args.add(xa);
        try launch(k.xp_combine_norm, .{ .grid = .{ .x = xa.rows }, .block = .{ .x = 256 } }, s, &args);
    }
};
