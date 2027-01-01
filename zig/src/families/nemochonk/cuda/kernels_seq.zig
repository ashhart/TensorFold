// GDP, DSA sparse attention (with Blackwell MMA), Wide Residual fast, and MXFP4 routed-expert CUDA launch wrappers.
const cuda = @import("cuda");
const kt = @import("kernel_types.zig");

const Stream = cuda.Stream;
const Args = cuda.Args;
const launch = cuda.launch.launch;
const Ref = kt.Ref;
const WideArgs = kt.WideArgs;
const WideFastArgs = kt.WideFastArgs;
const NormArgs = kt.NormArgs;
const GdpArgs = kt.GdpArgs;
const GdpState = kt.GdpState;
const GdpWeights = kt.GdpWeights;
const GdpChunkArgs = kt.GdpChunkArgs;
const DsaArgs = kt.DsaArgs;
const PlanArgs = kt.PlanArgs;
const PlanBucketArgs = kt.PlanBucketArgs;
const XpArgs = kt.XpArgs;

/// Launch geometry of `nc_dsa_ix_scores`: four keys a block across `active_len`, one grid row per query row.
pub fn ixScoresConfig(active_len: u32, rows: u32) cuda.Config {
    return .{ .grid = .{ .x = (active_len + 3) / 4, .y = rows }, .block = .{ .x = 128 } };
}

/// The argument values of one `nc_dsa_ix_scores` launch, in kernel order.
pub const IxScores = struct {
    q_ix: u64,
    w_ix: u64,
    ix_cache: u64,
    mrows: u64,
    scores: u64,
    da: DsaArgs,

    pub fn args(v: IxScores) Args {
        var a = Args{};
        a.add(v.q_ix);
        a.add(v.w_ix);
        a.add(v.ix_cache);
        a.add(v.mrows);
        a.add(v.scores);
        a.add(v.da);
        return a;
    }
};

pub const dsa_topk_par_chunks: u32 = 64;
pub const dsa_topk_par_thresh: u32 = 8192;
pub const dsa_topk_par_row_bytes: usize = 9216;

pub fn seqPdl(k: anytype) bool {
    const T = switch (@typeInfo(@TypeOf(k))) {
        .pointer => |p| p.child,
        else => @TypeOf(k),
    };
    return if (@hasField(T, "pdl")) k.pdl else false;
}

pub fn dsaTopkParGrid(rows: u32, pdl: bool) cuda.Config {
    return .{ .grid = .{ .x = dsa_topk_par_chunks, .y = rows }, .block = .{ .x = 256 }, .pdl = pdl };
}

/// Device buffers of one DSA layer's indexer selection.
pub const IxRefs = struct { q_ix: Ref, w_ix: Ref, ix_cache: Ref, mrows: Ref, scores: Ref, topk_idx: Ref, topk_scr: Ref };

pub const Ops = struct {
    pub fn wideReadNormFast(k: anytype, s: Stream, streams: Ref, nw1: Ref, o1: Ref, nw2: ?Ref, o2: ?Ref, wa: WideFastArgs) !void {
        var args = Args{};
        args.add(streams.ptr);
        args.add(nw1.ptr);
        args.add(o1.ptr);
        args.add(if (nw2) |w| w.ptr else nw1.ptr);
        args.add(if (o2) |o| o.ptr else o1.ptr);
        args.add(wa);
        try launch(k.wide_read_norm_fast, .{ .grid = .{ .x = wa.rows }, .block = .{ .x = 256 } }, s, &args);
    }

    pub fn wideWriteReadFast(
        k: anytype,
        s: Stream,
        streams: Ref,
        upd: Ref,
        extra: ?Ref,
        nw1: Ref,
        o1: Ref,
        nw2: ?Ref,
        o2: ?Ref,
        wa: WideFastArgs,
    ) !void {
        var args = Args{};
        args.add(streams.ptr);
        args.add(upd.ptr);
        args.add(if (extra) |x| x.ptr else upd.ptr);
        args.add(nw1.ptr);
        args.add(o1.ptr);
        args.add(if (nw2) |w| w.ptr else nw1.ptr);
        args.add(if (o2) |o| o.ptr else o1.ptr);
        args.add(wa);
        try launch(k.wide_write_read_fast, .{ .grid = .{ .x = wa.rows }, .block = .{ .x = 256 } }, s, &args);
    }

    pub fn wideWrite(k: anytype, s: Stream, streams: Ref, upd: Ref, extra: ?Ref, wl: Ref, rt: Ref, wa: WideArgs) !void {
        var a = wa;
        a.has_extra = @intFromBool(extra != null);
        var args = Args{};
        args.add(streams.ptr);
        args.add(upd.ptr);
        args.add(if (extra) |x| x.ptr else upd.ptr);
        args.add(wl.ptr);
        args.add(rt.ptr);
        args.add(a);
        try launch(k.wide_write, .{ .grid = .{ .x = (a.D + 255) / 256, .y = a.rows }, .block = .{ .x = 256 }, .pdl = seqPdl(k) }, s, &args);
    }

    pub fn addRmsNorm(k: anytype, s: Stream, res: Ref, upd: Ref, extra: ?Ref, w: Ref, y: Ref, wa: WideArgs) !void {
        var a = wa;
        a.has_extra = @intFromBool(extra != null);
        var args = Args{};
        args.add(res.ptr);
        args.add(upd.ptr);
        args.add(if (extra) |x| x.ptr else upd.ptr);
        args.add(w.ptr);
        args.add(y.ptr);
        args.add(a);
        try launch(k.add_rms_norm, .{ .grid = .{ .x = a.rows }, .block = .{ .x = 256 }, .pdl = seqPdl(k) }, s, &args);
    }

    pub fn layerNorm(k: anytype, s: Stream, x: Ref, w: Ref, b: Ref, y: Ref, rows: u32, na: NormArgs) !void {
        var args = Args{};
        args.add(x.ptr);
        args.add(w.ptr);
        args.add(b.ptr);
        args.add(y.ptr);
        args.add(na);
        try launch(k.layer_norm, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 }, .pdl = seqPdl(k) }, s, &args);
    }

    pub fn mtpPrep(k: anytype, s: Stream, ids: Ref, tok_emb_lo: Ref, tok_emb_hi: Ref, h_in: Ref, ne: Ref, nh: Ref, cat: Ref, rows: u32, na: NormArgs, half_v: u32) !void {
        var args = Args{};
        args.add(ids.ptr);
        args.add(tok_emb_lo.ptr);
        args.add(tok_emb_hi.ptr);
        args.add(h_in.ptr);
        args.add(ne.ptr);
        args.add(nh.ptr);
        args.add(cat.ptr);
        args.add(na);
        args.add(half_v);
        try launch(k.mtp_prep, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 } }, s, &args);
    }

    pub fn dualRmsNorm(k: anytype, s: Stream, x: Ref, w1: Ref, y1: Ref, w2: Ref, y2: Ref, rows: u32, na: NormArgs) !void {
        var args = Args{};
        args.add(x.ptr);
        args.add(w1.ptr);
        args.add(y1.ptr);
        args.add(w2.ptr);
        args.add(y2.ptr);
        args.add(na);
        try launch(k.dual_rms_norm, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 }, .pdl = seqPdl(k) }, s, &args);
    }

    pub fn gdpDec(k: anytype, s: Stream, qkvg: Ref, y: Ref, gseg: Ref, nseg: u32, gst: GdpState, gw: GdpWeights, ga: GdpArgs) !void {
        var args = Args{};
        args.add(qkvg.ptr);
        args.add(y.ptr);
        args.add(gseg.ptr);
        args.add(gst);
        args.add(gw);
        args.add(ga);
        try launch(k.gdp_dec, .{ .grid = .{ .x = ga.h_num, .y = nseg }, .block = .{ .x = 512 } }, s, &args);
    }

    pub fn gdpDec4Commit(k: anytype, s: Stream, qkvg: Ref, gdp_u: Ref, o_norm: Ref, y: Ref, gseg: Ref, gst: GdpState, gw: GdpWeights, ga: GdpArgs) !void {
        var a1 = Args{};
        a1.add(qkvg.ptr);
        a1.add(gdp_u.ptr);
        a1.add(gseg.ptr);
        a1.add(gst);
        a1.add(gw);
        a1.add(ga);
        try launch(k.gdp_dec4_commit, .{ .grid = .{ .x = ga.h_num * 4, .y = 1 }, .block = .{ .x = 128 } }, s, &a1);

        var a2 = Args{};
        a2.add(qkvg.ptr);
        a2.add(gdp_u.ptr);
        a2.add(o_norm.ptr);
        a2.add(y.ptr);
        a2.add(gseg.ptr);
        a2.add(gst);
        a2.add(ga);
        try launch(k.gdp_onorm_tail, .{ .grid = .{ .x = ga.h_num * 4 }, .block = .{ .x = 64 } }, s, &a2);
    }

    pub fn gdpRound(k: anytype, s: Stream, qkvg: Ref, gdp_gb: Ref, gdp_u: Ref, o_norm: Ref, y: Ref, gseg: Ref, nseg: u32, rows: u32, gst: GdpState, gw: GdpWeights, ga: GdpArgs) !void {
        var a1 = Args{};
        a1.add(qkvg.ptr);
        a1.add(gdp_gb.ptr);
        a1.add(gseg.ptr);
        a1.add(gst);
        a1.add(gw);
        a1.add(ga);
        try launch(k.gdp_conv, .{ .grid = .{ .x = ga.h_num, .y = nseg }, .block = .{ .x = 256 } }, s, &a1);

        const pdl = seqPdl(k);
        var a2 = Args{};
        a2.add(qkvg.ptr);
        a2.add(gdp_gb.ptr);
        a2.add(gdp_u.ptr);
        a2.add(gseg.ptr);
        a2.add(gst);
        a2.add(ga);
        try launch(k.gdp_state, .{ .grid = .{ .x = ga.h_num, .y = nseg }, .block = .{ .x = 512 }, .pdl = pdl }, s, &a2);

        var a3 = Args{};
        a3.add(gdp_u.ptr);
        a3.add(o_norm.ptr);
        a3.add(y.ptr);
        a3.add(ga.eps);
        a3.add(ga.h_num);
        try launch(k.gdp_onorm, .{ .grid = .{ .x = (ga.h_num + 3) / 4, .y = rows }, .block = .{ .x = 128 }, .pdl = pdl }, s, &a3);
    }

    pub fn gdpChunkMma(k: anytype, s: Stream, qkvg: Ref, scr: Ref, gdp_u: Ref, o_norm: Ref, y: Ref, gst: GdpState, gw: GdpWeights, ca: GdpChunkArgs) !void {
        const pdl = seqPdl(k);
        var a1 = Args{};
        a1.add(qkvg.ptr);
        a1.add(scr.ptr);
        a1.add(gst);
        a1.add(gw);
        a1.add(ca);
        try launch(k.gdp_chunk_qkv, .{ .grid = .{ .x = ca.h_num, .y = ca.nc }, .block = .{ .x = 128 }, .pdl = pdl }, s, &a1);

        var a2 = Args{};
        a2.add(scr.ptr);
        a2.add(ca);
        try launch(k.gdp_chunk_wy, .{ .grid = .{ .x = ca.h_num, .y = ca.nc }, .block = .{ .x = 128 }, .pdl = pdl }, s, &a2);

        var a3 = Args{};
        a3.add(qkvg.ptr);
        a3.add(scr.ptr);
        a3.add(gdp_u.ptr);
        a3.add(gst);
        a3.add(ca);
        try launch(k.gdp_chunk_recur_mma, .{ .grid = .{ .x = 2, .y = ca.h_num }, .block = .{ .x = 128 }, .pdl = pdl }, s, &a3);

        var a4 = Args{};
        a4.add(gdp_u.ptr);
        a4.add(o_norm.ptr);
        a4.add(y.ptr);
        a4.add(ca.eps);
        a4.add(ca.h_num);
        try launch(k.gdp_onorm, .{ .grid = .{ .x = (ca.h_num + 3) / 4, .y = ca.rows }, .block = .{ .x = 128 }, .pdl = pdl }, s, &a4);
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
        const v = IxScores{ .q_ix = q_ix.ptr, .w_ix = w_ix.ptr, .ix_cache = ix_cache.ptr, .mrows = mrows.ptr, .scores = scores.ptr, .da = da };
        var args = v.args();
        try launch(k.dsa_ix_scores, ixScoresConfig(active_len, da.rows), s, &args);
    }

    pub fn dsaIxScoresMma(k: anytype, s: Stream, q_ix: Ref, w_ix: Ref, ix_cache: Ref, mrows: Ref, scores: Ref, active_len: u32, da: DsaArgs) !void {
        var args = Args{};
        args.add(q_ix.ptr);
        args.add(w_ix.ptr);
        args.add(ix_cache.ptr);
        args.add(mrows.ptr);
        args.add(scores.ptr);
        args.add(da);
        try launch(k.dsa_ix_scores_mma, .{ .grid = .{ .x = (active_len + 63) / 64, .y = (da.rows + 63) / 64 }, .block = .{ .x = 256 }, .pdl = seqPdl(k) }, s, &args);
    }

    /// The indexer's scores then top-k, `ix_rows_max` rows a chunk; `mma` admits the 16+ row tensor-core scores.
    pub fn dsaIxSelect(k: anytype, s: Stream, r: IxRefs, active_len: u32, rows: u32, ix_rows_max: u32, mma: bool, da: DsaArgs) !void {
        var rb: u32 = 0;
        while (rb < rows) {
            const sub_r = @min(ix_rows_max, rows - rb);
            var sub_a = da;
            sub_a.rows = sub_r;
            sub_a.row_base = rb;
            if (mma and sub_r >= 16) {
                try Ops.dsaIxScoresMma(k, s, r.q_ix, r.w_ix, r.ix_cache, r.mrows, r.scores, active_len, sub_a);
            } else {
                try Ops.dsaIxScores(k, s, r.q_ix, r.w_ix, r.ix_cache, r.mrows, r.scores, active_len, sub_a);
            }
            if (sub_r <= 16 and active_len > dsa_topk_par_thresh) {
                try Ops.dsaIxTopkPar(k, s, r.scores, r.mrows, r.topk_idx, r.topk_scr, sub_a);
            } else {
                try Ops.dsaIxTopk(k, s, r.scores, r.mrows, r.topk_idx, sub_a);
            }
            rb += sub_r;
        }
    }

    pub fn dsaIxTopk(k: anytype, s: Stream, scores: Ref, mrows: Ref, topk_idx: Ref, da: DsaArgs) !void {
        var args = Args{};
        args.add(scores.ptr);
        args.add(mrows.ptr);
        args.add(topk_idx.ptr);
        args.add(da);
        try launch(k.dsa_ix_topk_fast, .{ .grid = .{ .x = da.rows }, .block = .{ .x = 256 }, .pdl = seqPdl(k) }, s, &args);
    }

    /// Chunk-parallel 0-ULP exact Top-K: CUDA-Graph-safe fixed grid, single-CTA fast path on short rows.
    pub fn dsaIxTopkPar(k: anytype, s: Stream, scores: Ref, mrows: Ref, topk_idx: Ref, topk_scr: Ref, da: DsaArgs) !void {
        const pdl = seqPdl(k);
        const par_cfg = dsaTopkParGrid(da.rows, pdl);
        var init_a = Args{};
        init_a.add(scores.ptr);
        init_a.add(mrows.ptr);
        init_a.add(topk_idx.ptr);
        init_a.add(topk_scr.ptr);
        init_a.add(da);
        try launch(k.dsa_ix_topk_par_init, .{ .grid = .{ .x = da.rows }, .block = .{ .x = 256 }, .pdl = pdl }, s, &init_a);
        for ([_]u32{ 0, 1, 2 }) |pass| {
            var ha = Args{};
            ha.add(scores.ptr);
            ha.add(mrows.ptr);
            ha.add(topk_scr.ptr);
            ha.add(da);
            ha.add(pass);
            try launch(k.dsa_ix_topk_par_hist, par_cfg, s, &ha);
        }
        var ca = Args{};
        ca.add(scores.ptr);
        ca.add(mrows.ptr);
        ca.add(topk_scr.ptr);
        ca.add(da);
        try launch(k.dsa_ix_topk_par_count, par_cfg, s, &ca);
        try launch(k.dsa_ix_topk_par_scatter, par_cfg, s, &init_a);
    }

    pub fn dsaMqaPrefillMma(k: anytype, s: Stream, qkv: Ref, kv_cache: Ref, mrows: Ref, topk_idx: Ref, out: Ref, da: DsaArgs) !void {
        var args = Args{};
        args.add(qkv.ptr);
        args.add(kv_cache.ptr);
        args.add(mrows.ptr);
        args.add(topk_idx.ptr);
        args.add(out.ptr);
        args.add(da);
        try launch(k.dsa_mqa_prefill_sparse, .{ .grid = .{ .x = da.rows, .y = (da.n_heads + 15) / 16 }, .block = .{ .x = 256 }, .pdl = seqPdl(k) }, s, &args);
    }

    pub fn dsaMqaDirect(k: anytype, s: Stream, qkv: Ref, kv_cache: Ref, mrows: Ref, topk_idx: Ref, out: Ref, da: DsaArgs) !void {
        var args = Args{};
        args.add(qkv.ptr);
        args.add(kv_cache.ptr);
        args.add(mrows.ptr);
        args.add(topk_idx.ptr);
        args.add(out.ptr);
        args.add(da);
        try launch(k.dsa_mqa_direct, .{ .grid = .{ .x = da.rows, .y = 1, .z = (da.n_heads + 15) / 16 }, .block = .{ .x = 256 } }, s, &args);
    }

    pub fn dsaMqaAttend(k: anytype, s: Stream, qkv: Ref, kv_cache: Ref, mrows: Ref, topk_idx: Ref, partial: Ref, da: DsaArgs) !void {
        var args = Args{};
        args.add(qkv.ptr);
        args.add(kv_cache.ptr);
        args.add(mrows.ptr);
        args.add(topk_idx.ptr);
        args.add(partial.ptr);
        args.add(da);
        try launch(k.dsa_mqa_attend, .{ .grid = .{ .x = da.splits, .y = da.rows, .z = (da.n_heads + 15) / 16 }, .block = .{ .x = 256 } }, s, &args);
    }

    pub fn dsaMqaMerge(k: anytype, s: Stream, partial: Ref, out: Ref, da: DsaArgs) !void {
        var args = Args{};
        args.add(partial.ptr);
        args.add(out.ptr);
        args.add(da);
        try launch(k.dsa_mqa_merge, .{ .grid = .{ .x = da.n_heads, .y = da.rows }, .block = .{ .x = 256 } }, s, &args);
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

    pub fn routePlanBuckets(k: anytype, s: Stream, tids: Ref, slots: Ref, nslots: Ref, pairs: Ref, where: Ref, tiles_b: Ref, pa: PlanBucketArgs) !void {
        var args = Args{};
        args.add(tids.ptr);
        args.add(slots.ptr);
        args.add(nslots.ptr);
        args.add(pairs.ptr);
        args.add(where.ptr);
        args.add(tiles_b.ptr);
        args.add(pa);
        try launch(k.route_plan_buckets, .{ .grid = .{ .x = 1 }, .block = .{ .x = 512 } }, s, &args);
    }

    pub fn xpGatherX(k: anytype, s: Stream, x: Ref, pairs: Ref, x_sorted: Ref, xa: XpArgs) !void {
        var args = Args{};
        args.add(x.ptr);
        args.add(pairs.ptr);
        args.add(x_sorted.ptr);
        args.add(xa);
        const total = xa.rows * xa.topk;
        try launch(k.xp_gather_x, .{ .grid = .{ .x = (total + 3) / 4 }, .block = .{ .x = 128 } }, s, &args);
    }

    pub fn xpW1Rp4(k: anytype, s: Stream, x: Ref, table: Ref, slots: Ref, nslots: Ref, pairs: Ref, act: Ref, max_slots: u32, xa: XpArgs, m4_only: bool) !void {
        var args = Args{};
        args.add(x.ptr);
        args.add(table.ptr);
        args.add(slots.ptr);
        args.add(nslots.ptr);
        args.add(pairs.ptr);
        args.add(act.ptr);
        args.add(xa);
        const f = if (m4_only) k.xp_w1_rp4_m4 else k.xp_w1_rp4;
        try launch(f, .{ .grid = .{ .x = (xa.N + 31) / 32, .y = max_slots }, .block = .{ .x = 128 } }, s, &args);
    }

    pub fn xpW2Rp4(k: anytype, s: Stream, act: Ref, table: Ref, slots: Ref, nslots: Ref, pairs: Ref, xout: Ref, max_slots: u32, xa: XpArgs, m4_only: bool) !void {
        var args = Args{};
        args.add(act.ptr);
        args.add(table.ptr);
        args.add(slots.ptr);
        args.add(nslots.ptr);
        args.add(pairs.ptr);
        args.add(xout.ptr);
        args.add(xa);
        const f = if (m4_only) k.xp_w2_rp4_m4 else k.xp_w2_rp4;
        try launch(f, .{ .grid = .{ .x = (xa.N + 7) / 8, .y = max_slots }, .block = .{ .x = 128 } }, s, &args);
    }

    pub fn xpW1MmaBucket(k: anytype, s: Stream, bucket: u32, x: Ref, table: Ref, tiles: Ref, nslots: Ref, pairs: ?Ref, act: Ref, max_tiles: u32, xa: XpArgs) !void {
        if (max_tiles == 0) return;
        var args = Args{};
        args.add(x.ptr);
        args.add(table.ptr);
        args.add(tiles.ptr);
        args.add(nslots.ptr);
        args.add(if (pairs) |p| p.ptr else @as(u64, 0));
        args.add(act.ptr);
        args.add(xa);
        const f = switch (bucket) {
            0 => k.xp_w1_mma16,
            1 => k.xp_w1_mma32,
            else => k.xp_w1_mma64,
        };
        const nth: u32 = if (bucket == 0) 128 else 256;
        try launch(f, .{ .grid = .{ .x = (xa.N + 63) / 64, .y = max_tiles }, .block = .{ .x = nth } }, s, &args);
    }

    pub fn xpW2MmaBucket(k: anytype, s: Stream, bucket: u32, act: Ref, table: Ref, tiles: Ref, nslots: Ref, xout: Ref, max_tiles: u32, xa: XpArgs) !void {
        if (max_tiles == 0) return;
        var args = Args{};
        args.add(act.ptr);
        args.add(table.ptr);
        args.add(tiles.ptr);
        args.add(nslots.ptr);
        args.add(xout.ptr);
        args.add(xa);
        const f = switch (bucket) {
            0 => k.xp_w2_mma16,
            1 => k.xp_w2_mma32,
            else => k.xp_w2_mma64,
        };
        const nth: u32 = if (bucket == 0) 128 else 256;
        try launch(f, .{ .grid = .{ .x = (xa.N + 63) / 64, .y = max_tiles }, .block = .{ .x = nth } }, s, &args);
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

    pub fn xpLutSelftest(k: anytype, s: Stream, mismatches: Ref) !void {
        var args = Args{};
        args.add(mismatches.ptr);
        try launch(k.xp_lut_selftest, .{ .grid = .{ .x = 256 }, .block = .{ .x = 256 } }, s, &args);
    }
};
