//! In-place DFlash2 vocabulary shortlist with hysteresis widening and TP per-rank top-16 merge.
const std = @import("std");
const ze = @import("ze");
const kbin = @import("xpu_flashnext_kernels");
const ld = @import("xpu_load.zig");
const ops = @import("xpu_ops.zig");
const fwd = @import("xpu_forward.zig");
const dflash2 = @import("xpu_dflash2.zig");

pub const vocab_qwen4: usize = 248320;
pub const head_rows: usize = 98304;
pub const tail_lo: usize = 248000;
pub const tail_rows: usize = 320;
pub const total_rows: usize = head_rows + tail_rows;

/// Reports whether `tok` lies inside the 16-aligned Qwen4 shortlist slices.
pub fn inShortlist(tok: u32) bool {
    return tok < head_rows or (tok >= tail_lo and tok < tail_lo + tail_rows);
}

/// Sliding-window hysteresis tracker that widens a stream to full vocabulary on sustained outside tokens.
pub const WidenTracker = struct {
    out_bits: u32 = 0,
    total: u32 = 0,
    widened: bool = false,

    pub fn reset(t: *WidenTracker) void {
        t.* = .{};
    }

    pub fn observe(t: *WidenTracker, tok: u32) void {
        const outside: u32 = @intFromBool(!inShortlist(tok));
        t.out_bits = (t.out_bits << 1) | outside;
        if (t.total < (1 << 30)) t.total += 1;
        const cnt: u32 = @popCount(t.out_bits);
        if (cnt >= 6 or (t.total <= 32 and cnt >= 4 and cnt * 2 >= t.total)) {
            t.widened = true;
        }
    }

    pub fn observeSlice(t: *WidenTracker, ids: []const u32) void {
        for (ids) |tok| t.observe(tok);
    }
};

pub const RankSlice = struct {
    local_lo: usize,
    len: usize,
    global_lo: usize,
};

/// Returns the 16-aligned shortlist slice owned by rank `rk` for TP=2 (`vp == 124160`).
pub fn rankShortlistSlice(rk: usize, vp: usize) ?RankSlice {
    if (vp * 2 != vocab_qwen4) return null;
    if (rk == 0) return .{ .local_lo = 0, .len = head_rows, .global_lo = 0 };
    if (rk == 1) return .{ .local_lo = tail_lo - vp, .len = tail_rows, .global_lo = tail_lo };
    return null;
}

/// Reports whether TP > 1 shortlist narrowing is supported for `(vocab, tp)`.
pub fn tpShortlistSupported(vocab: usize, tp: usize) bool {
    return vocab == vocab_qwen4 and tp == 2;
}

/// Per-rank staging buffers and kernels for TP per-rank top-16 selection.
pub const RankTopk = struct {
    pv: *anyopaque,
    pi: *anyopaque,
    tv: *anyopaque,
    ti: *anyopaque,
    topk_1_off: ze.H,
    topk_2: ze.H,
};

/// Loads top-16 kernels and allocates P2P-resident staging buffers on peer ranks `1..tp`.
pub fn initTpTopk(r: *fwd.Runner, df: *dflash2.Drafter) !void {
    const d0 = &r.devs[0];
    const pv_b = dflash2.max_block * dflash2.topk_groups * dflash2.top_k * 4;
    const tv_b = dflash2.max_block * dflash2.top_k * 4;
    for (1..r.tp) |rk| {
        const d = &r.devs[rk];
        const m = try d.g.module(&kbin.flashnext_dflash2);
        const tv = try d.allocZero(tv_b);
        const ti = try d.allocZero(tv_b);
        try d0.g.makeResident(tv, tv_b);
        try d0.g.makeResident(ti, tv_b);
        df.rk_topk[rk] = .{
            .pv = try d.allocZero(pv_b),
            .pi = try d.allocZero(pv_b),
            .tv = tv,
            .ti = ti,
            .topk_1_off = try d.loadK(m, "fn_df2_topk16_stage1_off", 256),
            .topk_2 = try d.loadK(m, "fn_df2_topk16_stage2", 256),
        };
    }
}

/// Runs per-rank LM-head projection and local top-16 selection, then merges `[nd, 16]` lists on rank 0.
pub fn proposeTpTopk(r: *fwd.Runner, df: *dflash2.Drafter, nd: usize, narrow: bool, evs: *[ld.max_tp]ze.H) !void {
    const d0 = &r.devs[0];
    const c = df.cfg;
    const ndu: u32 = @intCast(nd);
    const mult: f32 = @floatCast(c.out_mult);
    const softcap: f32 = @floatCast(c.softcap);
    const vp = r.shp.vocab_per;
    const use_narrow = narrow and tpShortlistSupported(ld.vocab, r.tp);
    const rows_b = nd * dflash2.hidden * 2;
    try ze.check(d0.g.api.zeCommandListAppendSignalEvent(d0.list, evs[0]));
    for (1..r.tp) |rk| {
        const d = &r.devs[rk];
        const a = &r.acts[rk];
        const tk = df.rk_topk[rk].?;
        try ze.check(d.g.api.zeCommandListAppendWaitOnEvents(d.list, 1, evs[0..1].ptr));
        try d.copy(a.mixed, df.drafts(), rows_b);
        const sl = if (use_narrow) rankShortlistSlice(rk, vp).? else RankSlice{ .local_lo = 0, .len = vp, .global_lo = rk * vp };
        const head_slice = if (use_narrow) dflash2.rowView(r.weights[rk].head, sl.local_lo, sl.len) else r.weights[rk].head;
        try ops.linearBf16(d, head_slice, a.mixed, a.shard_logits, nd);
        try d.launch(tk.topk_1_off, .{ .x = dflash2.topk_groups, .y = ndu }, .{
            a.shard_logits, @as(i32, @intCast(sl.len)), @as(i32, @intCast(sl.global_lo)), mult, softcap, tk.pv, tk.pi,
        });
        try d.launch(tk.topk_2, .{ .x = ndu }, .{ tk.pv, tk.pi, tk.tv, tk.ti });
        try ze.check(d.g.api.zeCommandListAppendSignalEvent(d.list, evs[rk]));
    }
    const sl0 = if (use_narrow) rankShortlistSlice(0, vp).? else RankSlice{ .local_lo = 0, .len = vp, .global_lo = 0 };
    const head_slice0 = if (use_narrow) dflash2.rowView(r.weights[0].head, sl0.local_lo, sl0.len) else r.weights[0].head;
    try ops.linearBf16(d0, head_slice0, df.drafts(), r.acts[0].shard_logits, nd);
    try d0.launch(df.k.topk_1_off, .{ .x = dflash2.topk_groups, .y = ndu }, .{
        r.acts[0].shard_logits, @as(i32, @intCast(sl0.len)), @as(i32, @intCast(sl0.global_lo)), mult, softcap, df.pv, df.pi,
    });
    try d0.launch(df.k.topk_2, .{ .x = ndu }, .{ df.pv, df.pi, df.mergeSourceV(0), df.mergeSourceI(0) });
    try df.proposeSelector(d0, nd);
    try ze.check(d0.g.api.zeCommandListAppendWaitOnEvents(d0.list, @intCast(r.tp - 1), evs[1..r.tp].ptr));
    const tk_b = nd * dflash2.top_k * 4;
    for (1..r.tp) |rk| {
        const tk = df.rk_topk[rk].?;
        try d0.copy(df.mergeSourceV(rk), tk.tv, tk_b);
        try d0.copy(df.mergeSourceI(rk), tk.ti, tk_b);
    }
    try d0.launch(df.k.topk_merge, .{ .x = ndu }, .{
        df.merge_v, df.merge_i, @as(i32, @intCast(r.tp)), @as(i32, @intCast(dflash2.max_block)), df.tv, df.ti,
    });
}

/// Runs per-rank full-vocab LM-head projection and gathers shards into `df.logits` on rank 0.
pub fn proposeTpGather(r: *fwd.Runner, df: *dflash2.Drafter, nd: usize, evs: *[ld.max_tp]ze.H) !void {
    const d0 = &r.devs[0];
    const rows_b = nd * dflash2.hidden * 2;
    try ze.check(d0.g.api.zeCommandListAppendSignalEvent(d0.list, evs[0]));
    for (1..r.tp) |rk| {
        const d = &r.devs[rk];
        const a = &r.acts[rk];
        try ze.check(d.g.api.zeCommandListAppendWaitOnEvents(d.list, 1, evs[0..1].ptr));
        try d.copy(a.mixed, df.drafts(), rows_b);
        try ops.linearBf16(d, r.weights[rk].head, a.mixed, a.shard_logits, nd);
        try ze.check(d.g.api.zeCommandListAppendSignalEvent(d.list, evs[rk]));
    }
    try ops.linearBf16(d0, r.weights[0].head, df.drafts(), r.acts[0].shard_logits, nd);
    try df.proposeSelector(d0, nd);
    try ze.check(d0.g.api.zeCommandListAppendWaitOnEvents(d0.list, @intCast(r.tp - 1), evs[1..r.tp].ptr));
    const vp = r.shp.vocab_per;
    for (0..nd) |row| for (0..r.tp) |src_rk| {
        const cp = dflash2.shardCopy(row, src_rk, ld.vocab, vp);
        try d0.copy(ld.off(df.logits, cp.dst), ld.off(r.acts[src_rk].shard_logits, cp.src), cp.len);
    };
}

/// Runs TP > 1 DFlash2 proposal using either per-rank top-16 merge or full-vocab logit gather.
pub fn proposeTp(r: *fwd.Runner, df: *dflash2.Drafter, anchor: u32, nd: usize, out: []u32, probs: []f64) !usize {
    const d0 = &r.devs[0];
    const evs = &df.evs[df.ev_slot];
    defer {
        for (1..r.tp) |rk| r.devs[rk].sync() catch {};
        d0.sync() catch {};
        for (evs[0..r.tp]) |ev| if (ev != null) ze.check(d0.g.api.zeEventHostReset(ev)) catch {};
    }
    if (df.tp_topk_enabled) {
        try proposeTpTopk(r, df, nd, df.isNarrow(&r.cur.df), evs);
        return df.proposeWalkFromTopk(d0, anchor, nd, out, probs);
    }
    try proposeTpGather(r, df, nd, evs);
    return df.proposeFinish(d0, anchor, nd, out, probs);
}
