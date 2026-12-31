//! One target forward over packed session windows, with segmented recurrence, convolution and attention.
const std = @import("std");
const mtl = @import("metal");
const fz = @import("replay.zig");
const variants = @import("variants.zig");
const gx_mod = @import("gx.zig");
const tfq3 = @import("tfq3.zig");
const Session = @import("session.zig").Session;
const Engine = @import("engine.zig").Engine;
const Buf = fz.Buf;
pub const Seg = struct { s: *Session, row0: usize, rows: usize };

/// `masks` (grammars) and `pens` (presence and frequency penalties) edit the rows' logits before argmax and draws.
pub fn encode(e: *Engine, segs: []const Seg, rows: usize, ids: Buf, masks: ?*const @import("grammar.zig").Masks, pens: ?*const @import("penalties.zig").Rows) !void {
    const r = e.r;
    const m = e.m;
    const t = &m.t;
    const sh = r.shape;
    const d = sh.hidden;
    const wide = sh.wide();
    if (r.tp != null or r.gpu_round) return error.BatchModeUnsupported;
    if (r.fsr) |stream| stream.trace_streams = segs.len;
    defer if (r.fsr) |stream| {
        stream.trace_streams = 1;
    };
    r.rows = rows;
    try @import("rotary_cache.zig").prepare(r, t.log2base, t.pos8, rows);
    var cur: usize = 0;
    var ce: [2]variants.Const = undefined;
    try variants.callAs(r, "qa_embed_rows@embed", rows, &.{ ids, m.embed[0], m.embed[1], m.embed[2] }, &.{t.h[0]}, variants.width(&ce, "BITS", "GS", m.embed_w));
    for (0..sh.layers) |i| {
        const l = &m.layers[i];
        if (i > 0) try m.grouped(t.h[cur], t.h[1 - cur]) else try r.call("q4_hc_norm_none#[10240]", &.{t.h[cur]}, &.{ t.h[1 - cur], t.ssp });
        cur = 1 - cur;
        if (i == sh.ple_layer) {
            const p = &m.ple;
            var tabs: [2 + 3 * fz.GROUPS]Buf = undefined;
            tabs[0] = t.ple_ids;
            tabs[1] = p.starts;
            for (p.tables, 0..) |b, j| tabs[2 + j] = b;
            if (r.fsr) |stream| if (try stream.tables(r, t.ple_ids, rows)) |staged| {
                tabs = staged;
            };
            var cp: [2]variants.Const = undefined;
            try variants.callAs(r, "qa_ple_lookup@ple", rows, &tabs, &.{t.emb}, variants.width(&cp, "BITS", "GS", p.w));
            if (p.scale) |sc| sc.apply(r.enc, t.emb, rows * d, r.serial);
            try m.lane(t.emb, d, p.kv, "lane_qmm_bytes_grouped@ple.kv", t.kvp);
            const apart = together(r);
            for (segs) |g| {
                const v = view(sh, t.*, g.row0);
                r.rows = g.rows;
                const pp = &g.s.m.ple;
                try r.call("q4_ple_gate@ple", &.{ v.kvp, v.h[cur], pp.ks, pp.qs, pp.cs, t.eps }, &.{ v.gated, pp.cin.at(fz.PLE_TAIL * wide * 2) });
                if (!apart) try r.call("q4_ple_conv@ple", &.{ pp.cin, pp.conv, v.gated, v.h[cur] }, &.{v.hout});
            }
            if (apart) {
                r.enc.barrier();
                for (segs) |g| {
                    const v = view(sh, t.*, g.row0);
                    r.rows = g.rows;
                    const pp = &g.s.m.ple;
                    try r.call("q4_ple_conv@ple", &.{ pp.cin, pp.conv, v.gated, v.h[cur] }, &.{v.hout});
                }
                apartEnd(r);
            }
            r.rows = rows;
            try r.call("q4_hc_norm_none#[10240]", &.{t.hout}, &.{ t.h[1 - cur], t.ssp });
            cur = 1 - cur;
        }
        try m.hcProject(t.h[cur], l.ahc, "qa_hc_down@ahc", "qa_hc_up@ahc", t.inj_a);
        try m.lane(t.mixed, d, l.proj, if (l.linear) "lane_qmm_bytes_grouped@gdn.in" else "lane_qmm_bytes_grouped@att.proj", t.p);
        @import("lane_w.zig").touch(r, l.out);
        if (l.linear) {
            const apart = r.gdn_pipe == null and together(r);
            defer if (apart) apartEnd(r);
            for (segs) |g| {
                const v = view(sh, t.*, g.row0);
                const sl = &g.s.m.layers[i];
                r.rows = g.rows;
                const ins = [_]Buf{ v.p, sl.cs[0], sl.so[0], l.conv, l.alog, l.dt, l.norm, t.eps, g.s.m.t.rows };
                const outs = [_]Buf{ v.gout, sl.cs[1], sl.so[1] };
                const gdn_w = if (g.rows == 8 or g.rows == 16) r.batch_gdn_wide else null;
                if (gdn_w orelse r.gdn_pipe) |pipe| {
                    fz.gdn_step.step(r, pipe, &ins, &outs, 0, sh.value_heads);
                } else {
                    try r.callAs("q4_gdn@gdn", if (r.gdn_step and g.rows > 1) 8 else g.rows, &ins, &outs);
                }
            }
        } else {
            try r.call("q4_attn_prep@att", &.{ t.p, t.pos8, l.qn, l.kn, l.iqn, t.eps, t.log2base }, &.{ t.q, t.kout, t.iq });
            try attention(e, segs, i);
            r.rows = rows;
            try r.call("q4_attn_merge_gate#[24, 16, 256]", &.{ t.po, t.pm, t.p }, &.{t.aout});
        }
        r.rows = rows;
        try m.lane(if (l.linear) t.gout else t.aout, if (l.linear) sh.valueWidth() else sh.attnWidth(), l.out, if (l.linear) "lane_qmm_bytes_grouped@gdn.out" else "lane_qmm_bytes_grouped@att.o", t.branch);
        try r.call("q4_hc_norm_plain#[10240]", &.{ t.h[cur], t.inj_a, t.branch }, &.{ t.h[1 - cur], t.ssp });
        cur = 1 - cur;
        r.touch(l.router);
        try m.hcProject(t.h[cur], l.mhc, "qa_hc_down@mhc", "qa_hc_up@mhc", t.inj_m);
        try r.router("q4_router_float@moe", t.mixed, l.router, t.rows, t.lg, rows);
        if (r.fsr) |stream| try stream.prepare(r, i, t.lg, t.rows, t.pick, t.wts, rows, t.mixed, if (i + 1 < sh.layers) m.layers[i + 1].router else null, @import("fsr_runtime.zig").guarded(l.xw));
        if (l.tfq3) |*tl| tfq3.dispatch.moeDecode(r.tfq3.?, r, tl, t.mixed, t.lg, l.ex, t.act, t.pick, t.wts, t.rows, t.ydown, rows, l.xw) else if (gx_mod.sharedGroups(r, l.xw, rows, r.gx_shared)) r.gx.?.encode(r, t.mixed, t.lg, l.ex, t.act, t.pick, t.wts, t.rows, t.ydown, rows) else if (l.xw) |w| try variants.experts(r, "qa_expert_gateup@moe.gate", "qa_expert_down_y@moe.down", t.mixed, t.lg, l.ex, t.act, t.pick, t.wts, t.rows, t.ydown, w) else try r.experts("qa_expert_gateup@moe.gate", "qa_expert_down_y@moe.down", t.mixed, t.lg, l.ex, t.act, t.pick, t.wts, t.rows, t.ydown);
        if (r.fsr) |stream| try stream.after(r);
    }
    try m.grouped(t.h[cur], t.h[1 - cur]);
    cur = 1 - cur;
    m.last = t.h[cur];
    try m.hcProject(t.h[cur], m.mix, "qa_hc_down@mix", "qa_hc_up@mix", t.inj_a);
    try m.lane(t.mixed, d, m.head, "lane_qmm_bytes_grouped@head", t.logits);
    if (masks) |k| {
        k.encode(r.enc, t.logits, rows);
        if (!r.serial) r.enc.barrier();
    }
    if (pens) |p| {
        p.encode(r.enc, t.logits);
        if (!r.serial) r.enc.barrier();
    }
    r.enc.setPipeline(r.argmax_pipe);
    for ([_]Buf{ t.logits, t.picks, t.vocab }, 0..) |b, j| r.enc.setBuffer(b.b, b.off, j);
    r.enc.dispatchThreads(mtl.Size.of(1024 * rows, 1, 1), mtl.Size.of(1024, 1, 1));
    if (!r.serial) r.enc.barrier();
}

/// On a concurrent encoder, the sessions' launches that follow write only their own rows: no barrier until `apartEnd`.
fn together(r: *fz.Run) bool {
    if (r.serial) return false;
    r.serial = true;
    return true;
}

fn apartEnd(r: *fz.Run) void {
    r.serial = false;
    r.enc.barrier();
}

/// Each window's rows, selection and attention in turn; with rows on SSD all selections first, then one wait.
fn attention(e: *Engine, segs: []const Seg, i: usize) !void {
    const r = e.r;
    const away = for (segs) |g| {
        if (g.s.m.kvFrom() > 0) break true;
    } else false;
    if (!away) {
        for (segs) |g| try attend(e, g, i, try select(e, g, i));
        return;
    }
    var sparse: [fz.MAXR]bool = undefined;
    for (segs, 0..) |g, k| sparse[k] = try select(e, g, i);
    try r.fsr.?.pause(r);
    for (segs, 0..) |g, k| if (g.s.m.kvFrom() > 0) {
        if (!sparse[k]) return error.HorizonOutOfStep;
        try g.s.m.horizon.?.gather(&g.s.m, i, &g.s.select[i / r.shape.full_interval].?, g.s.m.pos + g.rows, g.rows);
    };
    for (segs, 0..) |g, k| try attend(e, g, i, sparse[k]);
}

/// A window's keys and values into its cache; true when the indexer chose its rows' ids.
fn select(e: *Engine, g: Seg, i: usize) !bool {
    const r = e.r;
    const sh = r.shape;
    var t = view(sh, e.m.t, g.row0);
    t.p = e.m.t.p.at(g.row0 * sh.attnProjWidth() * 2);
    const sl = &g.s.m.layers[i];
    const st = &g.s.m.t;
    r.rows = g.rows;
    r.enc.setPipeline(r.kv_pipe);
    for ([_]Buf{ t.kout, t.p, sl.keys, sl.vals, sl.raw.at(g.s.m.kvFrom() * sh.index_kv_heads * sh.index_dim * 2), st.kvmeta }, 0..) |b, j|
        r.enc.setBuffer(b.b, b.off, j);
    r.enc.dispatchThreads(mtl.Size.of(sh.kvWidth() * g.rows, 1, 1), mtl.Size.of(256, 1, 1));
    if (!r.serial) r.enc.barrier();
    if (g.s.select[i / sh.full_interval]) |*sel| if (sel.meta(g.s.m.pos, g.rows)) {
        try sel.encodeAt(r, sl, t.iq, t.eps, t.log2base, g.s.m.pos, g.rows, g.s.m.bpos);
        return true;
    };
    return false;
}

fn attend(e: *Engine, g: Seg, i: usize, sparse: bool) !void {
    const r = e.r;
    const t = view(r.shape, e.m.t, g.row0);
    const kv = @import("horizon.zig").View.of(&g.s.m, i);
    r.rows = g.rows;
    const old_shape = r.shapes.get("Kc_shape").?;
    const old_ids = r.shapes.get("IDS_shape").?;
    try r.shapes.put(r.arena, "Kc_shape", kv.shape orelse g.s.shape);
    defer r.shapes.put(r.arena, "Kc_shape", old_shape) catch unreachable;
    defer r.shapes.put(r.arena, "IDS_shape", old_ids) catch unreachable;
    if (sparse) {
        const sel = &g.s.select[i / r.shape.full_interval].?;
        try r.shapes.put(r.arena, "IDS_shape", sel.ids_shape);
        return r.call("q4_attn_parts#[24, 256]", &.{ t.q, kv.keys, kv.vals, sel.keys, sel.counts, sel.sparse, t.scale }, &.{ t.po, t.pm });
    }
    try r.call("q4_attn_parts#[24, 256]", &.{ t.q, kv.keys, kv.vals, t.ids81, g.s.m.t.nk8, t.zero8, t.scale }, &.{ t.po, t.pm });
}

fn view(sh: @import("flashnext_memory").shape.Shape, t: fz.Tmp, row: usize) fz.Tmp {
    const wide = sh.wide();
    var v = t;
    v.h = .{ t.h[0].at(row * wide * 2), t.h[1].at(row * wide * 2) };
    v.kvp = t.kvp.at(row * sh.pleKvpWidth() * 2);
    v.gated = t.gated.at(row * wide * 2);
    v.hout = t.hout.at(row * wide * 2);
    v.p = t.p.at(row * sh.gdnProjWidth() * 2);
    v.gout = t.gout.at(row * sh.valueWidth() * 2);
    v.q = t.q.at(row * sh.attnWidth() * 2);
    v.kout = t.kout.at(row * sh.kvWidth() * 2);
    v.iq = t.iq.at(row * sh.index_heads * sh.index_dim * 2);
    v.po = t.po.at(row * sh.heads * 16 * sh.head_dim * 4);
    v.pm = t.pm.at(row * sh.heads * 16 * 2 * 4);
    return v;
}
