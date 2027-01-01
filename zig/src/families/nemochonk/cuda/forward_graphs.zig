//! CUDA Graph capture and replay cache for NemoChonk decode, verify, and fused MTP steps.
const std = @import("std");
const cuda = @import("cuda");
const weights = @import("weights.zig");
const kernels = @import("kernels.zig");
const taps_mod = @import("taps.zig");
const tp_mod = @import("tp.zig");
const State = @import("state.zig").State;
const Scratch = @import("round.zig").Scratch;
const fwd = @import("forward.zig");
const long = @import("forward_graphs_long.zig");
const seq_ops = @import("kernels_seq.zig");

const Stream = cuda.Stream;
const ForwardOpts = fwd.ForwardOpts;
const encodeTarget = fwd.encodeTarget;
const encodeMtpEx = fwd.encodeMtpEx;
const encodeFusedMtpVerifyEx = fwd.encodeFusedMtpVerifyEx;
const encodeMtpTop4 = fwd.encodeMtpTop4;

pub const GraphKey = struct {
    kind: enum(u8) { decode_r1, verify_single, draft_chain, fused_mtp, mtp_top4 },
    p1: u8 = 0,
    p2: u8 = 0,
    nseg: u8 = 1,
    long_ctx: bool = false,
    par_topk: bool = false,
};

pub const GraphCache = struct {
    const max_entries = 128;
    enabled: bool = true,
    allow_tp_graphs: bool = true,
    adaptive_topk: bool = false,
    /// A long-context capture missed its plan once: long-context steps run eagerly from then on.
    long_off: bool = false,
    keys: [max_entries]GraphKey = undefined,
    execs: [max_entries]cuda.graph.Exec = undefined,
    /// The indexer nodes of each long-context entry; null for context-free entries.
    held: [max_entries]?*long.Held = @splat(null),
    gpa: std.mem.Allocator = std.heap.c_allocator,
    len: usize = 0,

    pub fn deinit(gc: *GraphCache) void {
        for (gc.execs[0..gc.len], gc.held[0..gc.len]) |*e, *h| {
            // A long-context entry's table owns its executable and source graph; `e` copies that handle.
            if (h.*) |p| p.deinit(gc.gpa) else e.deinit();
            h.* = null;
        }
        gc.len = 0;
    }

    pub fn find(gc: *const GraphCache, key: GraphKey) ?cuda.graph.Exec {
        for (gc.keys[0..gc.len], gc.execs[0..gc.len]) |k, e| {
            if (std.meta.eql(k, key)) return e;
        }
        return null;
    }

    fn gate(gc: *const GraphCache, m: *const weights.Model, tp: tp_mod.TpGroup) long.Gate {
        return .{ .enabled = gc.enabled and (!tp.active() or gc.allow_tp_graphs), .long_off = gc.long_off, .topk = m.c.dsa_topk };
    }

    /// `pass` from `key`'s long-context graph: the eager pass captured once, its indexer grids set per step.
    pub fn runLong(gc: *GraphCache, scores: cuda.Function, s: Stream, key: GraphKey, shape: long.Shape, step: long.Step, pass: anytype) !void {
        for (gc.keys[0..gc.len], 0..) |k, i| if (std.meta.eql(k, key)) {
            const h = gc.held[i] orelse return pass.run();
            _ = long.retarget(h, gc.execs[i], scores, step) catch |err| {
                if (err == error.CudaContextLost) return err;
                // Nodes may now hold mixed grids: the graph never runs again, and this step runs eagerly.
                gc.long_off = true;
                std.log.warn("nemochonk graphs: a long-context indexer update failed ({s}); long-context steps run eagerly", .{@errorName(err)});
                return pass.run();
            };
            return gc.execs[i].launchOn(s);
        };
        if (gc.len >= max_entries) return pass.run();
        var want_buf: [long.max_nodes]long.Launch = undefined;
        const want = long.plan(&want_buf, shape) orelse return pass.run();
        const h = try gc.gpa.create(long.Held);
        h.* = .{};
        // Not an errdefer: the eager fallbacks below return success and must free the capture too.
        var kept = false;
        defer if (!kept) h.deinit(gc.gpa);
        try cuda.graph.beginCapture(s, .thread_local);
        pass.run() catch |err| {
            var g = cuda.graph.endCapture(s) catch null;
            if (g) |*gr| gr.deinit();
            return err;
        };
        h.graph = try cuda.graph.endCapture(s);
        long.index(gc.gpa, h.graph.?, scores, want, step, h) catch |err| {
            if (err != error.LongGraphMismatch) return err;
            gc.long_off = true;
            std.log.warn("nemochonk graphs: a long-context capture missed its indexer plan; long-context steps run eagerly", .{});
            return pass.run();
        };
        h.exec = h.graph.?.instantiate() catch |err| {
            if (err != error.GraphNotPermitted) return err;
            gc.enabled = false;
            return pass.run();
        };
        try h.exec.?.upload(s);
        gc.keys[gc.len] = key;
        gc.execs[gc.len] = h.exec.?;
        gc.held[gc.len] = h;
        gc.len += 1;
        kept = true;
        try h.exec.?.launchOn(s);
    }

    pub fn insert(gc: *GraphCache, key: GraphKey, exec: cuda.graph.Exec) void {
        if (gc.len < max_entries) {
            gc.keys[gc.len] = key;
            gc.execs[gc.len] = exec;
            gc.len += 1;
        } else {
            var tmp = exec;
            tmp.deinit();
        }
    }

    fn finishCapture(gc: *GraphCache, s: Stream, key: GraphKey) !bool {
        var g = try cuda.graph.endCapture(s);
        defer g.deinit();
        var exec = g.instantiate() catch |err| switch (err) {
            error.GraphNotPermitted => {
                gc.enabled = false;
                return false;
            },
            else => return err,
        };
        try exec.upload(s);
        try exec.launchOn(s);
        gc.insert(key, exec);
        return true;
    }

    pub fn runTargetDecode1(
        gc: *GraphCache,
        m: *const weights.Model,
        k: *const kernels.Kernels,
        st: *const State,
        sc: *Scratch,
        s: Stream,
        argmax_only: bool,
        taps: ?taps_mod.TapCtx,
        tp: tp_mod.TpGroup,
    ) !void {
        return gc.runTargetDecode1Ex(m, k, st, sc, s, argmax_only, false, taps, tp);
    }

    pub fn runTargetDecode1Ex(
        gc: *GraphCache,
        m: *const weights.Model,
        k: *const kernels.Kernels,
        st: *const State,
        sc: *Scratch,
        s: Stream,
        argmax_only: bool,
        sample_screen: bool,
        taps: ?taps_mod.TapCtx,
        tp: tp_mod.TpGroup,
    ) !void {
        const opts: ForwardOpts = .{ .logits_rows = 1, .argmax_only = argmax_only, .sample_screen = sample_screen, .taps = taps, .adaptive_topk = gc.adaptive_topk, .tp = tp };
        const route = long.decodeRoute(gc.gate(m, tp), sc.max_pos, sc.nseg, sc.rows, sc.gdp_commit_nokept);
        if (route == .eager) {
            try encodeTarget(m, k, st, sc, s, opts);
            return;
        }
        const p2: u8 = @intCast(@as(u32, @intFromBool(argmax_only)) | (@as(u32, @intFromBool(taps != null)) << 1) | (@as(u32, @intFromBool(sample_screen)) << 2));
        const key = GraphKey{ .kind = .decode_r1, .p1 = 1, .p2 = p2, .long_ctx = route == .long, .par_topk = route == .long and sc.max_pos + 1 > seq_ops.dsa_topk_par_thresh };
        if (route == .long) {
            const pass = TargetPass{ .m = m, .k = k, .st = st, .sc = sc, .s = s, .opts = opts };
            return gc.runLong(k.dsa_ix_scores, s, key, targetShape(m, sc), .{ .max_pos = sc.max_pos }, pass);
        }
        if (gc.find(key)) |exec| {
            try exec.launchOn(s);
            return;
        }
        const prev_gm = sc.graph_mode;
        const prev_sl = sc.graph_sparse_len;
        sc.graph_mode = true;
        sc.graph_sparse_len = 0;
        defer {
            sc.graph_mode = prev_gm;
            sc.graph_sparse_len = prev_sl;
        }
        try cuda.graph.beginCapture(s, .thread_local);
        encodeTarget(m, k, st, sc, s, opts) catch |err| {
            var g = cuda.graph.endCapture(s) catch null;
            if (g) |*gr| gr.deinit();
            return err;
        };
        if (!try gc.finishCapture(s, key)) {
            sc.graph_mode = prev_gm;
            sc.graph_sparse_len = prev_sl;
            try encodeTarget(m, k, st, sc, s, opts);
        }
    }

    pub fn runVerifySingle(
        gc: *GraphCache,
        m: *const weights.Model,
        k: *const kernels.Kernels,
        st: *const State,
        sc: *Scratch,
        s: Stream,
        logits_rows: u32,
        argmax_only: bool,
        taps: ?taps_mod.TapCtx,
        tp: tp_mod.TpGroup,
    ) !void {
        return gc.runVerifySingleEx(m, k, st, sc, s, logits_rows, argmax_only, false, taps, tp);
    }

    pub fn runVerifySingleEx(
        gc: *GraphCache,
        m: *const weights.Model,
        k: *const kernels.Kernels,
        st: *const State,
        sc: *Scratch,
        s: Stream,
        logits_rows: u32,
        argmax_only: bool,
        sample_screen: bool,
        taps: ?taps_mod.TapCtx,
        tp: tp_mod.TpGroup,
    ) !void {
        const opts: ForwardOpts = .{ .logits_rows = logits_rows, .argmax_only = argmax_only, .sample_screen = sample_screen, .taps = taps, .adaptive_topk = gc.adaptive_topk, .tp = tp };
        const route = long.verifyRoute(gc.gate(m, tp), sc.max_pos, sc.nseg, sc.rows, sc.gdp_commit_nokept);
        if (route == .eager) {
            try encodeTarget(m, k, st, sc, s, opts);
            return;
        }
        const p2: u8 = @intCast((logits_rows & 0x1F) | (@as(u32, @intFromBool(argmax_only)) << 5) | (@as(u32, @intFromBool(taps != null)) << 6) | (@as(u32, @intFromBool(sample_screen)) << 7));
        const key = GraphKey{ .kind = .verify_single, .p1 = @intCast(sc.rows), .p2 = p2, .nseg = @intCast(sc.nseg), .long_ctx = route == .long, .par_topk = route == .long and sc.max_pos + 1 > seq_ops.dsa_topk_par_thresh };
        if (route == .long) {
            const pass = TargetPass{ .m = m, .k = k, .st = st, .sc = sc, .s = s, .opts = opts };
            return gc.runLong(k.dsa_ix_scores, s, key, targetShape(m, sc), .{ .max_pos = sc.max_pos }, pass);
        }
        if (gc.find(key)) |exec| {
            try exec.launchOn(s);
            return;
        }
        const prev_gm = sc.graph_mode;
        const prev_sl = sc.graph_sparse_len;
        sc.graph_mode = true;
        sc.graph_sparse_len = 0;
        defer {
            sc.graph_mode = prev_gm;
            sc.graph_sparse_len = prev_sl;
        }
        try cuda.graph.beginCapture(s, .thread_local);
        encodeTarget(m, k, st, sc, s, opts) catch |err| {
            var g = cuda.graph.endCapture(s) catch null;
            if (g) |*gr| gr.deinit();
            return err;
        };
        if (!try gc.finishCapture(s, key)) {
            sc.graph_mode = prev_gm;
            sc.graph_sparse_len = prev_sl;
            try encodeTarget(m, k, st, sc, s, opts);
        }
    }

    pub fn runFusedMtpVerifyEx(
        gc: *GraphCache,
        m: *const weights.Model,
        k: *const kernels.Kernels,
        st: *const State,
        sc: *Scratch,
        s: Stream,
        sync_rows: u32,
        draft_depth: u32,
        mtp_pos: u32,
        tp: tp_mod.TpGroup,
    ) !void {
        const route = long.fusedRoute(gc.gate(m, tp), sc.max_pos, sc.rows, sync_rows, draft_depth, mtp_pos);
        if (route == .eager) {
            try encodeFusedMtpVerifyEx(m, k, st, sc, s, sync_rows, draft_depth, mtp_pos, tp);
            return;
        }
        const key = GraphKey{ .kind = .fused_mtp, .p1 = @intCast(sync_rows), .p2 = @intCast(draft_depth), .long_ctx = route == .long, .par_topk = route == .long and sc.max_pos + 1 > seq_ops.dsa_topk_par_thresh };
        if (route == .long) {
            var shape = targetShape(m, sc);
            shape.mtp_ix = if (m.mtp) |*mt| mt.dsa.indexer != null else false;
            shape.mtp_mrows = sc.ref("mtp_mrows").ptr;
            shape.sync_rows = sync_rows;
            shape.draft_depth = draft_depth;
            const pass = FusedPass{ .m = m, .k = k, .st = st, .sc = sc, .s = s, .sync_rows = sync_rows, .draft_depth = draft_depth, .mtp_pos = mtp_pos, .tp = tp };
            return gc.runLong(k.dsa_ix_scores, s, key, shape, .{ .max_pos = sc.max_pos, .mtp_pos = mtp_pos }, pass);
        }
        if (gc.find(key)) |exec| {
            try exec.launchOn(s);
            return;
        }
        const prev_gm = sc.graph_mode;
        const prev_sl = sc.graph_sparse_len;
        sc.graph_mode = true;
        sc.graph_sparse_len = 0;
        defer {
            sc.graph_mode = prev_gm;
            sc.graph_sparse_len = prev_sl;
        }
        try cuda.graph.beginCapture(s, .thread_local);
        encodeFusedMtpVerifyEx(m, k, st, sc, s, sync_rows, draft_depth, mtp_pos, tp) catch |err| {
            var g = cuda.graph.endCapture(s) catch null;
            if (g) |*gr| gr.deinit();
            return err;
        };
        if (!try gc.finishCapture(s, key)) {
            sc.graph_mode = prev_gm;
            sc.graph_sparse_len = prev_sl;
            try encodeFusedMtpVerifyEx(m, k, st, sc, s, sync_rows, draft_depth, mtp_pos, tp);
        }
    }

    pub fn runDraftChain(
        gc: *GraphCache,
        m: *const weights.Model,
        k: *const kernels.Kernels,
        st: *const State,
        sc: *Scratch,
        s: Stream,
        sync_rows: u32,
        depth: u32,
        mtp_start: u32,
        tp: tp_mod.TpGroup,
    ) !void {
        const route = long.draftChainRoute(gc.gate(m, tp), sync_rows, depth, mtp_start);
        if (route == .eager) {
            try encodeDraftChainBody(m, k, st, sc, s, sync_rows, depth, mtp_start, tp);
            return;
        }
        const key = GraphKey{
            .kind = .draft_chain,
            .p1 = @intCast(sync_rows),
            .p2 = @intCast(depth),
            .long_ctx = route == .long,
            .par_topk = route == .long and (mtp_start + sync_rows > seq_ops.dsa_topk_par_thresh),
        };
        if (route == .long) {
            const mtp_ix = if (m.mtp) |*mt| mt.dsa.indexer != null else false;
            const shape: long.Shape = .{
                .ix_layers = 0,
                .rows = 0,
                .ix_rows_max = sc.ix_rows_max,
                .mrows = 0,
                .mtp_ix = mtp_ix,
                .mtp_mrows = sc.ref("mtp_mrows").ptr,
                .sync_rows = sync_rows,
                .draft_depth = depth,
            };
            const pass = DraftChainPass{ .m = m, .k = k, .st = st, .sc = sc, .s = s, .sync_rows = sync_rows, .depth = depth, .mtp_start = mtp_start, .tp = tp };
            return gc.runLong(k.dsa_ix_scores, s, key, shape, .{ .max_pos = 0, .mtp_pos = mtp_start }, pass);
        }
        if (gc.find(key)) |exec| {
            try exec.launchOn(s);
            return;
        }
        const prev_gm = sc.graph_mode;
        const prev_sl = sc.graph_sparse_len;
        sc.graph_mode = true;
        sc.graph_sparse_len = 0;
        defer {
            sc.graph_mode = prev_gm;
            sc.graph_sparse_len = prev_sl;
        }
        try cuda.graph.beginCapture(s, .thread_local);
        encodeDraftChainBody(m, k, st, sc, s, sync_rows, depth, mtp_start, tp) catch |err| {
            var g = cuda.graph.endCapture(s) catch null;
            if (g) |*gr| gr.deinit();
            return err;
        };
        if (!try gc.finishCapture(s, key)) {
            sc.graph_mode = prev_gm;
            sc.graph_sparse_len = prev_sl;
            try encodeDraftChainBody(m, k, st, sc, s, sync_rows, depth, mtp_start, tp);
        }
    }

    pub fn runMtpTop4(
        gc: *GraphCache,
        m: *const weights.Model,
        k: *const kernels.Kernels,
        st: *const State,
        sc: *Scratch,
        s: Stream,
        rows: u32,
        max_pos: u32,
        absorb_h_final: bool,
        tp: tp_mod.TpGroup,
    ) !void {
        const route = long.mtpTop4Route(gc.gate(m, tp), max_pos, rows, absorb_h_final, m.head.draft_lm_head != null);
        if (route == .eager) {
            try encodeMtpTop4(m, k, st, sc, s, rows, max_pos, absorb_h_final, tp);
            return;
        }
        const key = GraphKey{
            .kind = .mtp_top4,
            .p1 = @intCast(rows),
            .p2 = @intFromBool(absorb_h_final),
            .long_ctx = route == .long,
            .par_topk = route == .long and max_pos + 1 > seq_ops.dsa_topk_par_thresh,
        };
        if (route == .long) {
            const mtp_ix = if (m.mtp) |*mt| mt.dsa.indexer != null else false;
            const shape: long.Shape = .{
                .ix_layers = @intFromBool(mtp_ix),
                .rows = rows,
                .ix_rows_max = sc.ix_rows_max,
                .mrows = sc.ref("mtp_mrows").ptr,
            };
            const pass = MtpTop4Pass{ .m = m, .k = k, .st = st, .sc = sc, .s = s, .rows = rows, .max_pos = max_pos, .absorb_h_final = absorb_h_final, .tp = tp };
            return gc.runLong(k.dsa_ix_scores, s, key, shape, .{ .max_pos = max_pos }, pass);
        }
        if (gc.find(key)) |exec| {
            try exec.launchOn(s);
            return;
        }
        const prev_gm = sc.graph_mode;
        const prev_sl = sc.graph_sparse_len;
        sc.graph_mode = true;
        sc.graph_sparse_len = 0;
        defer {
            sc.graph_mode = prev_gm;
            sc.graph_sparse_len = prev_sl;
        }
        try cuda.graph.beginCapture(s, .thread_local);
        encodeMtpTop4(m, k, st, sc, s, rows, max_pos, absorb_h_final, tp) catch |err| {
            var g = cuda.graph.endCapture(s) catch null;
            if (g) |*gr| gr.deinit();
            return err;
        };
        if (!try gc.finishCapture(s, key)) {
            sc.graph_mode = prev_gm;
            sc.graph_sparse_len = prev_sl;
            try encodeMtpTop4(m, k, st, sc, s, rows, max_pos, absorb_h_final, tp);
        }
    }
};

fn encodeDraftChainBody(
    mm: *const weights.Model,
    kk: *const kernels.Kernels,
    stt: *const State,
    scc: *const Scratch,
    ss: Stream,
    sr: u32,
    dep: u32,
    ms: u32,
    tpg: tp_mod.TpGroup,
) !void {
    const row_sz = @sizeOf(kernels.DsaRow);
    try encodeMtpEx(
        mm,
        kk,
        stt,
        scc,
        ss,
        scc.ref("mtp_sync_ids"),
        scc.ref("h_final"),
        scc.ref("mtp_mrows"),
        scc.ref("mtp_h_out"),
        if (dep >= 1) scc.ref("ids").at(4) else null,
        sr,
        ms + sr - 1,
        tpg,
    );
    if (dep > 1) {
        const hh: usize = mm.c.hidden;
        var cur_h = scc.ref("mtp_h_out").at(@as(usize, sr - 1) * hh * 2);
        var ping: bool = true;
        for (1..dep) |step_i| {
            const out_h = if (ping) scc.ref("mtp_h_b") else scc.ref("mtp_h_out");
            ping = !ping;
            const d_pos = ms + sr + @as(u32, @intCast(step_i - 1));
            try encodeMtpEx(
                mm,
                kk,
                stt,
                scc,
                ss,
                scc.ref("ids").at(step_i * 4),
                cur_h,
                scc.ref("mtp_mrows").at((sr + step_i - 1) * row_sz),
                out_h,
                scc.ref("ids").at((step_i + 1) * 4),
                1,
                d_pos,
                tpg,
            );
            cur_h = out_h;
        }
    }
}

/// The target pass's indexer shape: DSA layers that select sparsely with an indexer, chunked by `ix_rows_max`.
fn targetShape(m: *const weights.Model, sc: *const Scratch) long.Shape {
    var ix_layers: u32 = 0;
    for (m.blocks[0..m.c.num_blocks]) |*blk| switch (blk.mixer) {
        .dsa => |*d| ix_layers += @intFromBool(d.indexer != null and blk.spec.use_sparse),
        .gdp => {},
    };
    return .{ .ix_layers = ix_layers, .rows = sc.rows, .ix_rows_max = sc.ix_rows_max, .mrows = sc.ref("mrows").ptr };
}

const TargetPass = struct {
    m: *const weights.Model,
    k: *const kernels.Kernels,
    st: *const State,
    sc: *const Scratch,
    s: Stream,
    opts: ForwardOpts,

    fn run(p: TargetPass) !void {
        try encodeTarget(p.m, p.k, p.st, p.sc, p.s, p.opts);
    }
};

const FusedPass = struct {
    m: *const weights.Model,
    k: *const kernels.Kernels,
    st: *const State,
    sc: *const Scratch,
    s: Stream,
    sync_rows: u32,
    draft_depth: u32,
    mtp_pos: u32,
    tp: tp_mod.TpGroup,

    fn run(p: FusedPass) !void {
        try encodeFusedMtpVerifyEx(p.m, p.k, p.st, p.sc, p.s, p.sync_rows, p.draft_depth, p.mtp_pos, p.tp);
    }
};

const DraftChainPass = struct {
    m: *const weights.Model,
    k: *const kernels.Kernels,
    st: *const State,
    sc: *const Scratch,
    s: Stream,
    sync_rows: u32,
    depth: u32,
    mtp_start: u32,
    tp: tp_mod.TpGroup,

    fn run(p: DraftChainPass) !void {
        try encodeDraftChainBody(p.m, p.k, p.st, p.sc, p.s, p.sync_rows, p.depth, p.mtp_start, p.tp);
    }
};

const MtpTop4Pass = struct {
    m: *const weights.Model,
    k: *const kernels.Kernels,
    st: *const State,
    sc: *const Scratch,
    s: Stream,
    rows: u32,
    max_pos: u32,
    absorb_h_final: bool,
    tp: tp_mod.TpGroup,

    fn run(p: MtpTop4Pass) !void {
        try encodeMtpTop4(p.m, p.k, p.st, p.sc, p.s, p.rows, p.max_pos, p.absorb_h_final, p.tp);
    }
};
