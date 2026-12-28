//! The served engine knobs onto a forward before its buffer plan (serve_knobs.zig reads them).
const std = @import("std");
const cone = @import("cone.zig");
const pf = @import("forward_prefill.zig");
const dk = @import("dsv41_kernels");
const pk = @import("serve_knobs.zig");
const Forward = @import("forward.zig").Forward;
const env = pk.env;
const indexBound = pk.indexBound;
const indexBudget = pk.indexBudget;
const kvNormStore = pk.kvNormStore;
const mhcPfRows = pk.mhcPfRows;
const mhcSiteRows = pk.mhcSiteRows;
const pf4k = pk.pf4k;
const pf4k_rows = pk.pf4k_rows;
const pfOverlap = pk.pfOverlap;
const pfOverlapSite = pk.pfOverlapSite;
const pfTbo = pk.pfTbo;
const pfTboGmSms = pk.pfTboGmSms;
const prefillRows = pk.prefillRows;
const routerGroupRot = pk.routerGroupRot;
const streamRb = pk.streamRb;
const x3ldEpi = pk.x3ldEpi;
const cudaFuseDec = pk.cudaFuseDec;

/// The knobs onto a forward before its buffer plan, on every rank; R1 is read where the forward is made (`r1`).
pub fn apply(f: *Forward, a: std.mem.Allocator, io: std.Io, rank: u32) !void {
    const own_prefill = try @import("sys").environment.read(bool, "TF_DSV41_OWN_PREFILL", true);
    return applyFor(f, a, io, rank, own_prefill);
}

/// Applies served knobs with the caller's resolved `own_prefill` and staged state (`front_stage`/`stage_rank`).
pub fn applyFor(f: *Forward, a: std.mem.Allocator, io: std.Io, rank: u32, own_prefill: bool) !void {
    try @import("layer_hash_forward.zig").attach(f, io, env("TF_DSV41_LAYER_HASH"), rank);
    f.opts.kv_norm_store = try kvNormStore(&env);
    f.opts.router_group_rot = try routerGroupRot(&env);
    f.opts.x3ld_epi = try x3ldEpi(&env);
    f.opts.cuda_fuse_dec = try cudaFuseDec(&env);
    f.opts.pfd = try pk.pfDenseFor(a, io, &env, f.opts.format);
    // TF_DSV41_PF_4K / auto-wide: the forward's plan keeps 2,048-row segments; wider encoder segments use k4ws
    const big = try pf4k(&env);
    const explicit_rows = try prefillRows(&env);
    if (explicit_rows) |r| if (!big) {
        f.opts.prefill_rows = r;
    };
    if (try indexBudget(&env)) |b| f.opts.index_budget = b;
    pf.state(f).ahead = try pk.prefetchAheadDefault(&env);
    f.opts.gm_v2 = try @import("gm2pf.zig").modeFor(&env, f.opts.format, f.widths);
    f.opts.mhc_pf_rows = try mhcPfRows(&env);
    f.opts.pf_tbo = try pfTbo(&env);
    const tail = try pk.promptTail(&env);
    const explicit_prefill = env("TF_DSV41_PREFILL") != null;
    const staged = f.front_stage or f.stage_rank != null;
    pf.state(f).mode = try pk.prefillModeFor(&env, own_prefill, tail, big, f.opts.pf_tbo, staged);
    // 4K needs x3gm v2 (v1's 4K tuning is not emitted) and cone/replay (workspace released before decoder/finish)
    if (big and ((f.opts.format != .release_fp8 and f.opts.gm_v2 == .off) or pf.state(f).mode == .full)) {
        std.log.scoped(.dsv41).err("TF_DSV41_PF_4K=1 needs TF_DSV41_GM_V2=1 (or split) and TF_DSV41_PREFILL=cone|replay", .{});
        return error.BadKnob;
    }
    const ws_rows = if (!own_prefill or staged) 0 else pk.widePrefillRows(&env, f.opts.format, f.opts.gm_v2, pf.state(f).mode, big, if (big) null else explicit_rows);
    pf.state(f).k4 = ws_rows > 0;
    pf.state(f).k4_opportunistic = ws_rows > 0 and !big;
    pf.state(f).k4_rows = if (ws_rows > 0) ws_rows else pf4k_rows;
    f.opts.stream_rb = try streamRb(&env);
    f.opts.index_bound = try indexBound(&env);
    f.opts.index_tp_shard = try pk.indexTpShardFor(&env, f.opts.world);
    // TF_DSV41_BRANCHES: the side stream exists before any capture
    if (f.branches == null) f.branches = try @import("branches.zig").install(f.gpa, f, rank);
    // TF_DSV41_PF_OVERLAP: the pieces' exchanges go on the branches' side stream (one peer: TP=2)
    f.opts.pf_overlap = try pfOverlap(&env);
    f.opts.pf_overlap_site = try pfOverlapSite(&env);
    f.opts.gm_gu2 = try pk.gmGu2For(&env, f.opts.gm_v2);
    f.opts.mhc_site_rows = try mhcSiteRows(&env);
    if (f.opts.mhc_site_rows > 0) std.log.scoped(.dsv41).info("mhc: prefill boundary sites in pieces of about {d} rows", .{f.opts.mhc_site_rows});
    if (f.opts.gm_gu2 and f.opts.gm_v2 != .one) {
        std.log.scoped(.dsv41).err("TF_DSV41_GM_GU2=1 needs TF_DSV41_GM_V2=1 (x3gm v2's one plan a block)", .{});
        return error.BadKnob;
    }
    if (f.opts.gm_gu2) std.log.scoped(.dsv41).info("x3gm: gate / up at 128-member passes (GU2) in >=3,072-row segments", .{});
    if (try @import("sys").environment.read(bool, "TF_DSV41_PF_GM32", false)) {
        const ex = &f.runner.kernels.exl3;
        f.opts.pf_gm32 = f.opts.world == 2 and f.opts.gm_v2 == .one and !f.opts.pf_tbo and !big and
            try dk.exl3.gmV3() and ex.gm3[dk.exl3.v3_small.gu].per_sm > 0 and ex.gm3[dk.exl3.v3_small.dn].per_sm > 0;
        std.log.scoped(.dsv41).info("32-member expert plan available for short segments: {}", .{f.opts.pf_gm32});
    }
    if (f.opts.pf_overlap_site and f.opts.pf_overlap < 2) {
        std.log.scoped(.dsv41).err("TF_DSV41_PF_OVERLAP_SITE=1 needs TF_DSV41_PF_OVERLAP=2..8 (the pieces it overlaps)", .{});
        return error.BadKnob;
    }
    // TF_DSV41_PF_TBO: the second micro-batch on the side stream, CED's encoder segments only; x3gm's grid capped
    if (f.opts.pf_tbo) {
        if (!f.opts.branches or pf.state(f).mode != .replay) {
            std.log.scoped(.dsv41).err("TF_DSV41_PF_TBO=1 needs TF_DSV41_BRANCHES=1 (its side stream) and TF_DSV41_PREFILL=replay", .{});
            return error.BadKnob;
        }
        dk.exl3.gm_sms_cap = try pfTboGmSms(&env);
    }
    if (f.opts.pf_overlap > 0 and (!f.opts.branches or f.opts.world != 2)) {
        std.log.scoped(.dsv41).err("TF_DSV41_PF_OVERLAP={d} needs TF_DSV41_BRANCHES=1 (its side stream) and TP=2 (world {d})", .{ f.opts.pf_overlap, f.opts.world });
        return error.BadKnob;
    }
    if (pf.state(f).mode != .full) {
        const ced = @import("ced.zig");
        const mode = pf.state(f).mode;
        if (ced.decoderStart(f.cfg)) |d| {
            if (std.mem.indexOfScalar(u32, try f.backbone(a), d) == null) {
                if (!explicit_prefill) {
                    pf.state(f).mode = .full;
                    if (pf.state(f).k4_opportunistic) {
                        pf.state(f).k4 = false;
                        pf.state(f).k4_opportunistic = false;
                    }
                } else {
                    std.log.scoped(.dsv41).err("TF_DSV41_PREFILL={t}: the forward's layers do not reach the decoder's first ({d})", .{ mode, d });
                    return error.BadKnob;
                }
            } else if (mode == .cone) {
                // TF_DSV41_PREFILL=cone: stash ring holds the cone's rows (encoder passes -> decoder entry)
                f.opts.stash_rows = try cone.ring(f.cfg);
            }
        } else |e| {
            if (!explicit_prefill) {
                pf.state(f).mode = .full;
                if (pf.state(f).k4_opportunistic) {
                    pf.state(f).k4 = false;
                    pf.state(f).k4_opportunistic = false;
                }
            } else {
                std.log.scoped(.dsv41).err("TF_DSV41_PREFILL={t}: no decoder layer in this model ({t}: the first ratio-1 layer must be a kv source and no later layer Engram's)", .{ mode, e });
                return e;
            }
        }
    }
    if (rank != 0) return;
    const log = std.log.scoped(.dsv41);
    log.info("KV norm/store fusion: {s}", .{if (f.opts.kv_norm_store) "on" else "off"});
    log.info("router grouping/rotation fusion: {s}", .{if (f.opts.router_group_rot) "on" else "off"});
    if (f.opts.index_bound) log.info("index bound: decode index scores stop at each row's own keys (_scores_b)", .{});
    if (f.opts.index_tp_shard) log.info("index TP shard: streamed prefill top-k sharded across {d} ranks (TF_DSV41_INDEX_TP_SHARD)", .{f.opts.world});
    if (f.opts.x3ld_epi) log.info("x3ld epilogues: gateup_epilogue / down_combine fused into the decode expert streamer (TF_DSV41_X3LD_EPI)", .{});
    if (f.opts.cuda_fuse_dec) log.info("Engram CUDA fuse_dec: native CUDA epilogue enabled (TF_DSV41_CUDA_FUSE_DEC)", .{});
    if (f.opts.stream_rb == 1) log.info("stream top-k: _stream_pf (the next tile's key loads issued ahead)", .{});
    if (f.opts.stream_rb > 1) log.info("stream top-k: {d} rows a program (_stream_rb{d})", .{ f.opts.stream_rb, f.opts.stream_rb });
    if (f.opts.pf_tbo) log.info("prefill tbo: encoder segments two at a time on two streams, x3gm on at most {d} SMs (0: all){s}", .{ dk.exl3.gm_sms_cap, if (f.opts.pf_overlap > 0) "; TF_DSV41_PF_OVERLAP is off under it" else "" });
    if (f.opts.pf_overlap > 0) log.info("prefill overlap: a segment's exchanges in {d} row pieces on the side stream{s}", .{ f.opts.pf_overlap, if (f.opts.pf_overlap_site) ", every piece; the next mixing site in the same pieces, each after its own" else "" });
    const seg_rows: u32 = if (pf.state(f).k4) pf.state(f).k4_rows else @intCast(f.opts.prefill_rows);
    const seg_note: []const u8 = if (big) " (4K: one x3gm block a segment, in the prefill's own workspace)" else if (pf.state(f).k4) " (auto wide encoder workspace; 2K fallback)" else "";
    log.info("serve knobs: pf_dense {s}, prefill rows {d}{s}, index budget {d} MiB, R1 {s}, prefetch ahead {s}, x3gm v2 {t}, prefill {t}, mhc pfdec {d}", .{ if (f.opts.pfd != null) "fused" else "off", seg_rows, seg_note, f.opts.index_budget >> 20, if (f.opts.r1) "on" else "off", if (pf.state(f).ahead) "on" else "off", f.opts.gm_v2, pf.state(f).mode, f.opts.mhc_pf_rows });
}
