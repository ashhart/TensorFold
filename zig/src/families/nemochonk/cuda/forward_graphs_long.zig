//! Long-context NemoChonk CUDA graphs: the eager pass captured once, each step's DSA indexer grids set in place.
const std = @import("std");
const cuda = @import("cuda");
const kt = @import("kernel_types.zig");
const seq = @import("kernels_seq.zig");

const graph = cuda.graph;
const abi = cuda.abi;

/// Most `nc_dsa_ix_scores` launches one held long-context graph carries; a larger pass runs eagerly.
pub const max_nodes = 128;

/// What the graph cache does with a step: run it eagerly, replay a context-free graph, or a long-context one.
pub const Route = enum { eager, short, long };

/// The cache's switches and the model's DSA top-k.
pub const Gate = struct { enabled: bool, long_off: bool, topk: u32 };

/// Single-row decode: one segment whose commit keeps no rows.
pub fn decodeRoute(g: Gate, max_pos: u32, nseg: u32, rows: u32, commit_nokept: bool) Route {
    if (!g.enabled or nseg != 1 or rows != 1 or !commit_nokept) return .eager;
    return ctxRoute(g, max_pos + 1 > g.topk);
}

/// Verify of 1..8 segments and at most 16 rows (short and long context).
pub fn verifyRoute(g: Gate, max_pos: u32, nseg: u32, rows: u32, commit_nokept: bool) Route {
    if (!g.enabled or nseg == 0 or nseg > 8 or rows < nseg or rows > 16 or commit_nokept) return .eager;
    return ctxRoute(g, max_pos + 1 > g.topk);
}

/// Fused MTP draft + verify; long only when every DSA call of the pass selects sparsely.
pub fn fusedRoute(g: Gate, max_pos: u32, rows: u32, sync_rows: u32, depth: u32, mtp_pos: u32) Route {
    if (!g.enabled or sync_rows > 6 or depth > 6) return .eager;
    const long_ctx = (max_pos + 1 > g.topk) or (mtp_pos + sync_rows + depth > g.topk);
    if (!long_ctx) return .short;
    if (g.long_off or rows > 16 or max_pos + 1 <= g.topk) return .eager;
    const first_mtp: ?u32 = if (sync_rows > 0) mtp_pos + sync_rows else if (depth > 1) mtp_pos + 1 else null;
    if (first_mtp) |len| {
        if (len <= g.topk) return .eager;
        const last_mtp = mtp_pos + sync_rows + (if (depth > 1) depth - 1 else 0);
        const target_par = max_pos + 1 > seq.dsa_topk_par_thresh;
        if ((len > seq.dsa_topk_par_thresh) != target_par or (last_mtp > seq.dsa_topk_par_thresh) != target_par) return .eager;
    }
    return .long;
}

/// Linear MTP draft chain; long when every MTP DSA call is sparse on one side of the parallel top-k threshold.
pub fn draftChainRoute(g: Gate, sync_rows: u32, depth: u32, mtp_start: u32) Route {
    if (!g.enabled or sync_rows == 0 or sync_rows > 8 or depth > 8) return .eager;
    const first_len = mtp_start + sync_rows;
    const last_len = mtp_start + sync_rows + (if (depth > 1) depth - 1 else 0);
    if (last_len <= g.topk) return .short;
    if (g.long_off or first_len <= g.topk) return .eager;
    if ((first_len > seq.dsa_topk_par_thresh) != (last_len > seq.dsa_topk_par_thresh)) return .eager;
    return .long;
}

/// Single MTP top-4 draft step (absorb or expand); long when `max_pos + 1 > topk`.
pub fn mtpTop4Route(g: Gate, max_pos: u32, rows: u32, absorb_h_final: bool, has_draft_head: bool) Route {
    const max_r: u32 = if (absorb_h_final) 8 else 4;
    if (!g.enabled or !has_draft_head or rows == 0 or rows > max_r) return .eager;
    return ctxRoute(g, max_pos + 1 > g.topk);
}

fn ctxRoute(g: Gate, long_ctx: bool) Route {
    if (!long_ctx) return .short;
    return if (g.long_off) .eager else .long;
}

/// What a launch's active length follows: the target's `max_pos + 1`, or the MTP base position plus `lift`.
pub const Anchor = enum(u8) { target, mtp };

/// One eager `nc_dsa_ix_scores` launch, in pass order.
pub const Launch = struct {
    anchor: Anchor,
    lift: u32 = 0,
    rows: u32,
    row_base: u32,
    mrows: u64,
};

/// The host values that move between steps of one held graph.
pub const Step = struct { max_pos: u32, mtp_pos: u32 = 0 };

pub fn activeLen(l: Launch, st: Step) u32 {
    return switch (l.anchor) {
        .target => st.max_pos + 1,
        .mtp => st.mtp_pos + l.lift,
    };
}

/// A pass's indexer launches: fused MTP sync rows, one row per draft step, then the target layers.
pub const Shape = struct {
    ix_layers: u32,
    rows: u32,
    ix_rows_max: u32,
    mrows: u64,
    mtp_ix: bool = false,
    mtp_mrows: u64 = 0,
    sync_rows: u32 = 0,
    draft_depth: u32 = 0,
};

/// The pass's `nc_dsa_ix_scores` launches in eager order; null when they exceed `out` or cannot be chunked.
pub fn plan(out: []Launch, sh: Shape) ?[]Launch {
    if (sh.ix_rows_max == 0) return null;
    var n: usize = 0;
    const row_sz = @sizeOf(kt.DsaRow);
    if (sh.mtp_ix) {
        if (sh.sync_rows > 0) {
            const l = Launch{ .anchor = .mtp, .lift = sh.sync_rows, .rows = 0, .row_base = 0, .mrows = sh.mtp_mrows };
            if (!chunks(out, &n, l, sh.sync_rows, sh.ix_rows_max)) return null;
        }
        var i: u32 = 1;
        while (i < sh.draft_depth) : (i += 1) {
            const at = @as(u64, sh.sync_rows + i - 1) * row_sz;
            const l = Launch{ .anchor = .mtp, .lift = sh.sync_rows + i, .rows = 0, .row_base = 0, .mrows = sh.mtp_mrows + at };
            if (!chunks(out, &n, l, 1, sh.ix_rows_max)) return null;
        }
    }
    for (0..sh.ix_layers) |_| {
        const l = Launch{ .anchor = .target, .rows = 0, .row_base = 0, .mrows = sh.mrows };
        if (!chunks(out, &n, l, sh.rows, sh.ix_rows_max)) return null;
    }
    return out[0..n];
}

fn chunks(out: []Launch, n: *usize, l: Launch, rows: u32, ix_rows_max: u32) bool {
    var rb: u32 = 0;
    while (rb < rows) {
        if (n.* == out.len) return false;
        var c = l;
        c.rows = @min(ix_rows_max, rows - rb);
        c.row_base = rb;
        out[n.*] = c;
        n.* += 1;
        rb += c.rows;
    }
    return true;
}

/// A held long-context graph: its executable, the captured graph that owns `nodes`, and each node's grid now.
pub const Held = struct {
    /// The source graph: its nodes stay valid for `retarget` only while it lives, so it is kept with them.
    graph: ?graph.Graph = null,
    exec: ?graph.Exec = null,
    n: usize = 0,
    nodes: [max_nodes]graph.Node = undefined,
    launches: [max_nodes]Launch = undefined,
    values: [max_nodes]seq.IxScores = undefined,
    grid_x: [max_nodes]u32 = undefined,

    /// Destroys the executable, then the source graph its nodes belong to, then the table (`gpa` made it).
    pub fn deinit(h: *Held, gpa: std.mem.Allocator) void {
        if (h.exec) |*e| e.deinit();
        h.exec = null;
        if (h.graph) |*g| g.deinit();
        h.graph = null;
        gpa.destroy(h);
    }
};

/// Finds `want`'s launches among `g`'s kernel nodes; each must be exactly what eager launched at `st`.
pub fn index(gpa: std.mem.Allocator, g: graph.Graph, scores: cuda.Function, want: []const Launch, st: Step, h: *Held) !void {
    if (want.len > max_nodes) return error.LongGraphMismatch;
    const all = try gpa.alloc(graph.Node, try g.nodeCount());
    defer gpa.free(all);
    h.n = 0;
    for (try g.nodes(all)) |node| {
        var p: abi.KernelNodeParams = undefined;
        // Event and memory nodes are not kernel nodes: the driver refuses them, and they are skipped.
        if (g.d.api.cuGraphKernelNodeGetParams_v2(node, &p) != abi.success) continue;
        if (p.func != scores.handle) continue;
        if (h.n == want.len) return error.LongGraphMismatch;
        const w = want[h.n];
        const v = try readValues(p.params);
        const cfg = seq.ixScoresConfig(activeLen(w, st), w.rows);
        if (!sameGeometry(p, cfg)) return error.LongGraphMismatch;
        if (v.da.rows != w.rows or v.da.row_base != w.row_base or v.da.use_sparse != 1 or v.mrows != w.mrows) {
            return error.LongGraphMismatch;
        }
        h.nodes[h.n] = node;
        h.launches[h.n] = w;
        h.values[h.n] = v;
        h.grid_x[h.n] = p.grid_x;
        h.n += 1;
    }
    if (h.n != want.len) return error.LongGraphMismatch;
}

fn readValues(params: ?[*]?*anyopaque) !seq.IxScores {
    const ps = params orelse return error.LongGraphMismatch;
    var u: [5]u64 = undefined;
    for (&u, 0..) |*x, i| x.* = @as(*align(1) const u64, @ptrCast(ps[i] orelse return error.LongGraphMismatch)).*;
    const da = @as(*align(1) const kt.DsaArgs, @ptrCast(ps[5] orelse return error.LongGraphMismatch)).*;
    return .{ .q_ix = u[0], .w_ix = u[1], .ix_cache = u[2], .mrows = u[3], .scores = u[4], .da = da };
}

fn sameGeometry(p: abi.KernelNodeParams, cfg: cuda.Config) bool {
    return p.grid_x == cfg.grid.x and p.grid_y == cfg.grid.y and p.grid_z == cfg.grid.z and
        p.block_x == cfg.block.x and p.block_y == cfg.block.y and p.block_z == cfg.block.z and p.shared_bytes == cfg.shared;
}

/// Sets each indexer node to the grid eager would launch at `st`; returns how many nodes changed.
pub fn retarget(h: *Held, exec: graph.Exec, scores: cuda.Function, st: Step) !usize {
    var changed: usize = 0;
    for (0..h.n) |i| {
        const cfg = seq.ixScoresConfig(activeLen(h.launches[i], st), h.launches[i].rows);
        if (cfg.grid.x == h.grid_x[i]) continue;
        var a = h.values[i].args();
        // A failed set leaves this node's grid unknown: 0 never matches, so the next step sets it again.
        h.grid_x[i] = 0;
        try exec.setKernel(h.nodes[i], scores, cfg, &a);
        h.grid_x[i] = cfg.grid.x;
        changed += 1;
    }
    return changed;
}
