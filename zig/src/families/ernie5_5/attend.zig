//! One attention pass over a prompt chunk or the concatenated rows of verify windows. A split chunk: its own rows.
const cuda = @import("cuda");
const model = @import("model.zig");
const forward = @import("forward.zig");
const state = @import("state.zig");
const hca = @import("hca.zig");
const hca_local = @import("hca_local.zig");
const dsa_local = @import("dsa_local.zig");
const weights = @import("weights.zig");
const Plan = @import("hca_rows.zig").Plan;
const L2pf = @import("l2pf.zig").L2pf;
const Model = model.Model;
const max_windows = @import("batch.zig").max_windows;

/// Layer li's attention over the n rows of `spans`, a weight read once: only the keys and their scores go by stream.
pub fn run(m: *Model, k: forward.Kernels, spans: []const Model.Span, n: usize, li: usize, local: ?Plan, ahead: ?*const L2pf) !void {
    const wl = &m.w.layers[li];
    if (li == 0) {
        try forward.mhcBroadcast(k, m.s, &m.w.config, wl.hyper[0], m.mix, m.e, m.res[0], m.h, n);
    } else {
        try m.enter(k, wl.hyper[0], m.res[0], n, local);
    }
    switch (wl.attention) {
        .hca => |*w| try compressed(m, k, spans, n, li, w, local, ahead),
        .dsa => |*w| try sparse(m, k, spans, n, li, w, local, ahead),
    }
    try m.leave(k, m.res[0], m.res[1], n, local);
    try m.enter(k, wl.hyper[1], m.res[1], n, local);
}

fn compressed(m: *Model, k: forward.Kernels, spans: []const Model.Span, n: usize, li: usize, w: *const weights.Hca, local: ?Plan, ahead: ?*const L2pf) !void {
    const c = &m.w.config;
    const s = m.s;
    const width = m.store.width();
    var each: [max_windows]forward.HcaSpan = undefined;
    for (spans, each[0..spans.len]) |v, *e| {
        const p0 = v.st.len;
        const st = v.st.layers[li].hca;
        const block = m.posv + state.blocks(p0, v.ids.len).first * hca.ratio * 4;
        const keys = @min(width, hca.keys(p0 + v.ids.len - 1));
        e.* = .{ .store = st.store, .st = st.st, .block_pos = block, .p0 = p0, .offset = v.offset, .n = v.ids.len, .nch = hca.chunks(keys) };
    }
    const one = each[0];
    var b = m.hb;
    b.store = one.store;
    b.st = one.st;
    b.block_pos = one.block_pos;
    b.pos = m.posv + one.p0 * 4;
    if (spans.len > 1) {
        b.pos = m.round_pos;
        b.spans = each[0..spans.len];
    }
    const l: forward.Lists = .{ .w = width, .nch = one.nch };
    if (!m.split) return forward.hcaAttention(k, s, c, w, m.store, b, m.h, m.x, one.p0, n, l);
    try forward.hcaShared(k, s, c, w, m.store, b, m.h, one.p0, n);
    if (local) |p| return hca_local.finish(k, m.sk, s, c, w, b, m.hr[m.peer.?.rank], m.sb, m.x, l, p, null);
    for (m.hr, 0..) |r, i| if (m.mine(i)) try forward.hcaRankFront(k, m.sk, s, c, w, b, r, m.sb, i, n, l);
    if (ahead) |p| try p.fork(s, li, .a);
    const z = try m.gatherZ(k, spans.len, n, c.hca.head_dim);
    for (m.hr, 0..) |r, i| if (m.mine(i)) try forward.hcaRankBack(k, m.sk, s, c, w, b, r, m.sb, z, i, n);
    if (ahead) |p| try p.fork(s, li, .b);
    try m.gather(m.sb.halves, n * @as(usize, c.hidden));
    try forward.addRanks(k, s, c, m.sb, m.x, n);
}

fn sparse(m: *Model, k: forward.Kernels, spans: []const Model.Span, n: usize, li: usize, w: *const weights.Dsa, local: ?Plan, ahead: ?*const L2pf) !void {
    const c = &m.w.config;
    const s = m.s;
    var each: [max_windows]forward.DsaSpan = undefined;
    for (spans, each[0..spans.len]) |v, *e| {
        const p0 = v.st.len;
        const st = v.st.layers[li].dsa;
        e.* = .{ .cache = st.cache, .pages = .{}, .ids = &.{}, .ixk = st.ixk, .icnt = m.icnt + p0 * 4, .p0 = p0, .offset = v.offset, .n = v.ids.len };
        if (v.st.table != 0) { // a stream opened on the pool
            e.pages = .{ .pt = v.st.table, .rows = model.Paging.rows, .step = m.paging.?.step() };
            e.ids = v.st.lease.ids.items;
        }
    }
    const one = each[0];
    var b = m.db;
    b.cache = one.cache;
    b.ixk = one.ixk;
    b.icnt = one.icnt;
    b.pages = one.pages;
    b.ids = one.ids;
    if (m.paging) |*pg| b.pool_pages = pg.pool.total();
    b.pos = m.posv + one.p0 * 4;
    if (spans.len > 1) {
        b.pos = m.round_pos;
        b.spans = each[0..spans.len];
    }
    const x: forward.DsaKernels = .{ .qk = &m.k.qk, .si = &m.k.si, .topk = &m.k.topk, .index = &m.k.index };
    if (!m.split) return forward.dsaAttention(k, x, s, c, w, m.store.positions, b, m.h, m.x, one.p0, n);
    // a verify window's or a round's rows are all picked on both ranks
    const own: forward.Rows = if (spans.len > 1) .{ .first = 0, .count = n } else forward.indexRows(n, if (m.peer) |p| p.rank else null, m.heads());
    try forward.dsaShared(k, x, s, c, w, m.store.positions, b, m.h, one.p0, n, own);
    if (dsa_local.choose(local, one.p0)) |p| return dsa_local.finish(k, x, m.sk, s, c, w, b, m.dr[m.peer.?.rank], m.sb, m.x, p);
    if (own.count < n) {
        try m.gatherInts(b.picks, (n + 1) / 2 * @import("window.zig").topk);
        try m.gatherInts(b.picked, (n + 1) / 2);
    }
    try forward.dsaLists(x, s, b, n);
    for (m.dr, 0..) |r, i| if (m.mine(i)) try forward.dsaRankFront(k, m.sk, s, c, w, b, r, m.sb, i, n);
    if (ahead) |p| try p.fork(s, li, .a);
    const z = try m.gatherZ(k, spans.len, n, c.mla.value);
    for (m.dr, 0..) |r, i| if (m.mine(i)) try forward.dsaRankBack(k, m.sk, s, c, w, b, r, m.sb, z, i, n);
    if (ahead) |p| try p.fork(s, li, .b);
    try m.gather(m.sb.halves, n * @as(usize, c.hidden));
    try forward.addRanks(k, s, c, m.sb, m.x, n);
}

test {
    @import("std").testing.refAllDecls(@This());
}
