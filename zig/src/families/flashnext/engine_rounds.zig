//! The GPU-side rounds' buffers an engine sets up once at load.
const fz = @import("replay.zig");
const engine = @import("engine.zig");
const Engine = engine.Engine;
const MAXR = fz.MAXR;
const CS_ROW = fz.CS_ROW;
const SO_ROW = fz.SO_ROW;
const PLE_TAIL = fz.PLE_TAIL;
const WIDE = fz.WIDE;
const i32Buf = fz.i32Buf;

/// DeltaNet states (kept, window rows), PLE tail pair, arena, token ring, per-width row counts, MTP slots.
pub fn rounds(e: *Engine) !void {
    const r = e.r;
    const m = e.m;
    const s = r.shape;
    const n_lin = s.linearLayers();
    const cs_row = s.csRowBytes();
    const so_row = s.soRowBytes();
    const wide = s.wide();
    const gdn_rec = fz.gdn_step.recordBytes(s);
    e.g_cs = try r.buffer(n_lin * cs_row);
    e.g_so = try r.buffer(n_lin * so_row);
    e.o_cs = try r.buffer(n_lin * MAXR * cs_row);
    e.o_so = try r.buffer(n_lin * MAXR * so_row);
    var gi: usize = 0;
    for (m.activeLayers()) |*L| if (L.linear) {
        L.cs[0] = .{ .b = e.g_cs, .off = gi * cs_row };
        L.cs[1] = .{ .b = e.o_cs, .off = gi * MAXR * cs_row };
        L.so[0] = .{ .b = e.g_so, .off = gi * so_row };
        L.so[1] = .{ .b = e.o_so, .off = gi * MAXR * so_row };
        gi += 1;
    };
    if (r.gdn_kept != null) m.recs = .{ .{ .b = try r.buffer(n_lin * gdn_rec) }, .{ .b = try r.buffer(n_lin * gdn_rec) } };
    m.marks = try fz.Marks.init(r, n_lin);
    e.cins = .{ m.ple.cin, .{ .b = try r.buffer((PLE_TAIL + MAXR) * wide * 2) } };
    r.ar = .{ .b = try r.buffer(4 * fz.AR_WORDS) };
    e.ring = try r.buffer(fz.RING_WORDS * 4 * engine.RING);
    e.hist = try r.buffer((r.window.capacity + 64) * 4);
    e.wids = .{ .b = try r.buffer(64) };
    e.draw_at = .{ .b = try r.buffer(4 * MAXR) };
    for (1..MAXR + 1) |n| {
        e.rows_w[n] = try i32Buf(r, &.{@intCast(n)});
        e.mdims_w[n] = try i32Buf(r, &.{ @intCast(n), 16, 0, 0, 0, 0, 0, 0 });
    }
    e.host = .{ .rows = m.t.rows, .mdims = m.t.mdims, .pos8 = m.t.pos8, .nk8 = m.t.nk8, .kvmeta = m.t.kvmeta, .slots = m.mtp.slots };
    e.gpu_slots = m.mtp.slots;
    if (m.has_mtp) {
        for (1..MAXR + 1) |n| { // the head absorbing a window of n rows: slot MAXR - 1 + n
            const sl = &e.gpu_slots[MAXR - 1 + n];
            try m.mtpMeta(sl, n);
            sl.pos8 = .{ .b = r.ar.b, .off = fz.AR_ABS_POS * 4 };
            sl.nk8 = .{ .b = r.ar.b, .off = fz.AR_ABS_NK * 4 };
            sl.kvmeta = .{ .b = r.ar.b, .off = fz.AR_ABS_KV * 4 };
        }
        for (1..MAXR - 1) |j| { // chained draft j: slot j
            try m.mtpMeta(&e.gpu_slots[j], 1);
            const b = (fz.AR_CHAIN + (j - 1) * fz.AR_CHAIN_STRIDE) * 4;
            e.gpu_slots[j].pos8 = .{ .b = r.ar.b, .off = b };
            e.gpu_slots[j].nk8 = .{ .b = r.ar.b, .off = b + 16 * 4 };
            e.gpu_slots[j].kvmeta = .{ .b = r.ar.b, .off = b + 32 * 4 };
        }
    }
}

/// fz_gdn keeping one state for a lone stream beside shared sessions: their rounds keep their kernels.
pub fn keepLoneStates(e: *Engine) !void {
    const r = e.r;
    if (r.gdn_kept != null or r.tp != null or e.tree != null) return;
    r.gdn_kept = try fz.gdn_step.compile(r, true);
    const n_lin = r.shape.linearLayers();
    const gdn_rec = fz.gdn_step.recordBytes(r.shape);
    e.m.recs = .{ .{ .b = try r.buffer(n_lin * gdn_rec) }, .{ .b = try r.buffer(n_lin * gdn_rec) } };
}

/// fz_gdn keeping one state a layer, kept rows replayed (the recorded bits), on every Mac.
pub fn keepStates(e: *Engine) !void {
    const r = e.r;
    if (r.gdn_kept != null or r.tp != null or e.tree != null) return;
    r.gdn_pipe = r.gdn_pipe orelse try fz.gdn_step.compile(r, false);
    r.gdn_kept = try fz.gdn_step.compile(r, true);
    const n_lin = r.shape.linearLayers();
    const gdn_rec = fz.gdn_step.recordBytes(r.shape);
    e.m.recs = .{ .{ .b = try r.buffer(n_lin * gdn_rec) }, .{ .b = try r.buffer(n_lin * gdn_rec) } };
}
