//! The recording CUDA driver and eager pass the long-context graph tests replay against (no GPU).
const std = @import("std");
const t = std.testing;
const cuda = @import("cuda");
const abi = cuda.abi;
const kt = @import("cuda/kernel_types.zig");
const seq = @import("cuda/kernels_seq.zig");
const long = @import("cuda/forward_graphs_long.zig");
const fg = @import("cuda/forward_graphs.zig");

pub const topk: u32 = 2048;
pub const slot_keys: u32 = 1 << 18;
pub const target_mrows: u64 = 0xA000_0000;
pub const mtp_mrows: u64 = 0xB000_0000;

/// A launch as the device receives it: function, geometry, and each argument's bytes in kernel order.
pub const Launch = struct {
    func: abi.Function = null,
    grid: [3]c_uint = .{ 0, 0, 0 },
    block: [3]c_uint = .{ 0, 0, 0 },
    shared: c_uint = 0,
    len: usize = 0,
    bytes: [96]u8 = @splat(0),

    fn eql(a: Launch, b: Launch) bool {
        return a.func == b.func and std.mem.eql(c_uint, &a.grid, &b.grid) and std.mem.eql(c_uint, &a.block, &b.block) and
            a.shared == b.shared and std.mem.eql(u8, a.bytes[0..a.len], b.bytes[0..b.len]);
    }
};

pub const h_scores: usize = 0x101;
pub const h_mma: usize = 0x102;
pub const h_topk: usize = 0x103;
pub const h_topk_init: usize = 0x106;
pub const h_topk_hist: usize = 0x107;
pub const h_topk_count: usize = 0x108;
pub const h_topk_scatter: usize = 0x109;
pub const h_attend: usize = 0x104;
pub const h_merge: usize = 0x105;

/// Argument sizes of each fake kernel, matching the launch wrappers in kernels_seq.zig.
pub fn arity(f: abi.Function) []const usize {
    return switch (@intFromPtr(f)) {
        h_scores, h_mma, h_attend => &.{ 8, 8, 8, 8, 8, 32 },
        h_topk => &.{ 8, 8, 8, 32 },
        h_topk_init, h_topk_scatter => &.{ 8, 8, 8, 8, @sizeOf(kt.DsaArgs) },
        h_topk_hist => &.{ 8, 8, 8, @sizeOf(kt.DsaArgs), 4 },
        h_topk_count => &.{ 8, 8, 8, @sizeOf(kt.DsaArgs) },
        h_merge => &.{ 8, 8, 32 },
        else => @panic("unknown fake kernel"),
    };
}

pub fn record(f: abi.Function, g: [3]c_uint, b: [3]c_uint, shared: c_uint, params: ?[*]?*anyopaque) Launch {
    var l = Launch{ .func = f, .grid = g, .block = b, .shared = shared };
    for (arity(f), 0..) |sz, i| {
        const src: [*]const u8 = @ptrCast(params.?[i].?);
        @memcpy(l.bytes[l.len..][0..sz], src[0..sz]);
        l.len += sz;
    }
    return l;
}

const Node = struct { kernel: bool, l: Launch = .{}, ptrs: [8]?*anyopaque = @splat(null) };
/// A captured graph: it owns its nodes, whose handles are valid only while it lives.
const GraphSlot = struct { live: bool = false, n: usize = 0, nodes: [1024]Node = undefined };
/// An executable: its own copy of the source graph's kernel launches, keyed by the source node index.
pub const ExecSlot = struct { live: bool = false, src: usize = 0, n: usize = 0, ids: [1024]usize = undefined, l: [1024]Launch = undefined };
/// CUDA_ERROR_INVALID_HANDLE: what the hardened driver answers for a destroyed graph, node or executable.
const invalid_handle: abi.Result = 400;
const max_graphs = 8;
const max_execs = 8;

/// The driver: eager and graph launches append what the device would run to `dev`; no handle is ever reused.
pub const Fake = struct {
    pub var drv: cuda.Driver = undefined;
    var capturing = false;
    pub var foreign = false;
    var graphs: [max_graphs]GraphSlot = @splat(.{});
    pub var execs: [max_execs]ExecSlot = @splat(.{});
    pub var dev: [2048]Launch = undefined;
    pub var dev_len: usize = 0;
    pub var eager_launches: usize = 0;
    pub var graph_launches: usize = 0;
    pub var sets: usize = 0;
    pub var graphs_made: usize = 0;
    pub var graphs_destroyed: usize = 0;
    pub var execs_made: usize = 0;
    pub var execs_destroyed: usize = 0;
    /// Calls that named a destroyed graph, node or executable: each one is refused with `invalid_handle`.
    pub var stale_uses: usize = 0;
    pub var double_destroys: usize = 0;
    /// Destroy order, 'e' for an executable and 'g' for a graph (for exec-before-graph checks).
    pub var destroyed: [32]u8 = undefined;
    pub var destroyed_len: usize = 0;
    pub var instantiate_result: abi.Result = 0;
    pub var upload_result: abi.Result = 0;
    pub var set_result: abi.Result = 0;

    pub fn install() void {
        capturing = false;
        foreign = false;
        graphs = @splat(.{});
        execs = @splat(.{});
        dev_len = 0;
        eager_launches = 0;
        graph_launches = 0;
        sets = 0;
        graphs_made = 0;
        graphs_destroyed = 0;
        execs_made = 0;
        execs_destroyed = 0;
        stale_uses = 0;
        double_destroys = 0;
        destroyed_len = 0;
        instantiate_result = 0;
        upload_result = 0;
        set_result = 0;
        drv = undefined;
        drv.func_name = null;
        drv.api.cuLaunchKernel = launch;
        drv.api.cuStreamBeginCapture_v2 = begin;
        drv.api.cuStreamEndCapture = end;
        drv.api.cuStreamIsCapturing = status;
        drv.api.cuGraphGetNodes = getNodes;
        drv.api.cuGraphKernelNodeGetParams_v2 = getParams;
        drv.api.cuGraphInstantiateWithFlags = instantiate;
        drv.api.cuGraphUpload = upload;
        drv.api.cuGraphLaunch = graphLaunch;
        drv.api.cuGraphExecKernelNodeSetParams_v2 = setParams;
        drv.api.cuGraphExecDestroy = execDestroy;
        drv.api.cuGraphDestroy = graphDestroy;
        drv.api.cuGetErrorName = noText;
        drv.api.cuGetErrorString = noText;
    }

    fn push(l: Launch) void {
        dev[dev_len] = l;
        dev_len += 1;
    }

    fn noText(_: abi.Result, _: *?[*:0]const u8) callconv(.c) abi.Result {
        return 1;
    }

    fn launch(f: abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint, sh: c_uint, _: abi.Stream, params: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
        const l = record(f, .{ gx, gy, gz }, .{ bx, by, bz }, sh, params);
        if (!capturing) {
            eager_launches += 1;
            push(l);
            return 0;
        }
        const g = &graphs[graphs_made];
        // A foreign (event-like) node before every kernel node: indexing must skip what is not a kernel.
        if (foreign) {
            g.nodes[g.n] = .{ .kernel = false };
            g.n += 1;
        }
        g.nodes[g.n] = .{ .kernel = true, .l = l };
        const nd = &g.nodes[g.n];
        var off: usize = 0;
        for (arity(f), 0..) |sz, i| {
            nd.ptrs[i] = &nd.l.bytes[off];
            off += sz;
        }
        g.n += 1;
        return 0;
    }
    fn begin(_: abi.Stream, _: abi.CaptureMode) callconv(.c) abi.Result {
        if (graphs_made == max_graphs) @panic("fake driver: too many graphs");
        capturing = true;
        graphs[graphs_made] = .{};
        return 0;
    }
    fn end(_: abi.Stream, out: *abi.Graph) callconv(.c) abi.Result {
        capturing = false;
        graphs[graphs_made].live = true;
        out.* = @ptrFromInt(0x6001 + graphs_made);
        graphs_made += 1;
        return 0;
    }
    fn status(_: abi.Stream, s: *abi.CaptureStatus) callconv(.c) abi.Result {
        s.* = if (capturing) .active else .none;
        return 0;
    }
    /// The live graph a handle names, else null (counted as a stale use).
    fn graphOf(g: abi.Graph) ?usize {
        const gi = @intFromPtr(g) -% 0x6001;
        if (gi < graphs_made and graphs[gi].live) return gi;
        stale_uses += 1;
        return null;
    }
    /// A node handle is its graph's index and its own: (graph + 1) << 16 | (node + 1).
    fn nodeHandle(gi: usize, i: usize) abi.GraphNode {
        return @ptrFromInt(((gi + 1) << 16) | (i + 1));
    }
    /// The node a handle names, if its graph is still alive (else a stale use).
    fn nodeOf(node: abi.GraphNode) ?struct { gi: usize, i: usize } {
        const v = @intFromPtr(node);
        const gi = (v >> 16) -% 1;
        const i = (v & 0xffff) -% 1;
        if (gi >= graphs_made or !graphs[gi].live or i >= graphs[gi].n) {
            stale_uses += 1;
            return null;
        }
        return .{ .gi = gi, .i = i };
    }
    fn getNodes(g: abi.Graph, out: ?[*]abi.GraphNode, n: *usize) callconv(.c) abi.Result {
        const gi = graphOf(g) orelse return invalid_handle;
        if (out) |o| {
            const m = @min(n.*, graphs[gi].n);
            for (0..m) |i| o[i] = nodeHandle(gi, i);
            n.* = m;
        } else n.* = graphs[gi].n;
        return 0;
    }
    fn getParams(node: abi.GraphNode, p: *abi.KernelNodeParams) callconv(.c) abi.Result {
        const at = nodeOf(node) orelse return invalid_handle;
        const nd = &graphs[at.gi].nodes[at.i];
        if (!nd.kernel) return 1;
        const l = nd.l;
        p.* = .{ .func = l.func, .grid_x = l.grid[0], .grid_y = l.grid[1], .grid_z = l.grid[2], .block_x = l.block[0], .block_y = l.block[1], .block_z = l.block[2], .shared_bytes = l.shared, .params = &nd.ptrs, .extra = null };
        return 0;
    }
    fn instantiate(out: *abi.GraphExec, g: abi.Graph, _: u64) callconv(.c) abi.Result {
        if (instantiate_result != 0) return instantiate_result;
        const gi = graphOf(g) orelse return invalid_handle;
        if (execs_made == max_execs) return 2;
        const e = &execs[execs_made];
        e.* = .{ .live = true, .src = gi };
        for (graphs[gi].nodes[0..graphs[gi].n], 0..) |nd, i| if (nd.kernel) {
            e.ids[e.n] = i;
            e.l[e.n] = nd.l;
            e.n += 1;
        };
        out.* = @ptrFromInt(0x7001 + execs_made);
        execs_made += 1;
        return 0;
    }
    /// The live executable a handle names, else null (counted as a stale use).
    fn slot(e: abi.GraphExec) ?*ExecSlot {
        const si = @intFromPtr(e) -% 0x7001;
        if (si < execs_made and execs[si].live) return &execs[si];
        stale_uses += 1;
        return null;
    }
    fn upload(e: abi.GraphExec, _: abi.Stream) callconv(.c) abi.Result {
        _ = slot(e) orelse return invalid_handle;
        return upload_result;
    }
    fn graphLaunch(e: abi.GraphExec, _: abi.Stream) callconv(.c) abi.Result {
        const x = slot(e) orelse return invalid_handle;
        graph_launches += 1;
        for (x.l[0..x.n]) |l| push(l);
        return 0;
    }
    /// An executable's node is updated through its source graph's node handle, which must still be alive.
    fn setParams(e: abi.GraphExec, node: abi.GraphNode, p: *const abi.KernelNodeParams) callconv(.c) abi.Result {
        const x = slot(e) orelse return invalid_handle;
        const at = nodeOf(node) orelse return invalid_handle;
        if (at.gi != x.src) return invalid_handle;
        if (set_result != 0) return set_result;
        for (x.ids[0..x.n], 0..) |nid, j| if (nid == at.i) {
            x.l[j] = record(p.func, .{ p.grid_x, p.grid_y, p.grid_z }, .{ p.block_x, p.block_y, p.block_z }, p.shared_bytes, p.params);
            sets += 1;
            return 0;
        };
        return 1;
    }
    fn execDestroy(e: abi.GraphExec) callconv(.c) abi.Result {
        const x = slot(e) orelse {
            double_destroys += 1;
            return invalid_handle;
        };
        x.live = false;
        execs_destroyed += 1;
        note('e');
        return 0;
    }
    fn graphDestroy(g: abi.Graph) callconv(.c) abi.Result {
        const gi = graphOf(g) orelse {
            double_destroys += 1;
            return invalid_handle;
        };
        graphs[gi].live = false;
        graphs_destroyed += 1;
        note('g');
        return 0;
    }
    fn note(c: u8) void {
        if (destroyed_len < destroyed.len) destroyed[destroyed_len] = c;
        destroyed_len += 1;
    }
    /// Whether `g` is still alive, read without a driver call.
    pub fn graphLive(g: cuda.graph.Graph) bool {
        const gi = @intFromPtr(g.handle) -% 0x6001;
        return gi < graphs_made and graphs[gi].live;
    }
};

pub const K = struct {
    dsa_ix_scores: cuda.Function,
    dsa_ix_scores_mma: cuda.Function,
    dsa_ix_topk_fast: cuda.Function,
    dsa_ix_topk_par_init: cuda.Function,
    dsa_ix_topk_par_hist: cuda.Function,
    dsa_ix_topk_par_count: cuda.Function,
    dsa_ix_topk_par_scatter: cuda.Function,
    dsa_mqa_attend: cuda.Function,
    dsa_mqa_merge: cuda.Function,
};

pub fn fakeK() K {
    const f = struct {
        fn at(h: usize) cuda.Function {
            return .{ .d = &Fake.drv, .handle = @ptrFromInt(h) };
        }
    }.at;
    return .{
        .dsa_ix_scores = f(h_scores),
        .dsa_ix_scores_mma = f(h_mma),
        .dsa_ix_topk_fast = f(h_topk),
        .dsa_ix_topk_par_init = f(h_topk_init),
        .dsa_ix_topk_par_hist = f(h_topk_hist),
        .dsa_ix_topk_par_count = f(h_topk_count),
        .dsa_ix_topk_par_scatter = f(h_topk_scatter),
        .dsa_mqa_attend = f(h_attend),
        .dsa_mqa_merge = f(h_merge),
    };
}

pub fn stream() cuda.Stream {
    return .{ .d = &Fake.drv, .handle = @ptrFromInt(0x5001) };
}

/// A DSA layer: sparse with an indexer, sparse without one, or dense attention.
pub const Layer = enum { ix, no_ix, dense };
pub const model_layers = [_]Layer{ .ix, .dense, .ix, .ix, .no_ix, .ix, .ix, .ix, .ix, .ix };
pub const wide_layers: [9]Layer = @splat(.ix);

/// A decode, verify or fused pass's DSA launches in eager order (runDsa from the indexer on, forward.zig order).
pub const Pass = struct {
    k: *const K,
    step: *const long.Step,
    layers: []const Layer = &model_layers,
    rows: u32 = 1,
    ix_rows_max: u32 = 64,
    sync_rows: u32 = 0,
    depth: u32 = 0,
    mtp_ix: bool = true,
    /// Planted control: this target layer's indexer runs at `active_len + 4`.
    plant: ?usize = null,
    /// Planted failure: the pass errors before its first launch.
    fail: bool = false,

    pub fn run(p: Pass) !void {
        if (p.fail) return error.PlantedPass;
        const st = p.step.*;
        if (p.sync_rows > 0) try p.dsa(mtp_mrows, p.sync_rows, st.mtp_pos + p.sync_rows - 1, p.mtp_ix, true, 4, null);
        var i: u32 = 1;
        while (i < p.depth) : (i += 1) {
            const at = @as(u64, p.sync_rows + i - 1) * @sizeOf(kt.DsaRow);
            try p.dsa(mtp_mrows + at, 1, st.mtp_pos + p.sync_rows + (i - 1), p.mtp_ix, true, 4, null);
        }
        for (p.layers, 0..) |l, li| try p.dsa(target_mrows, p.rows, st.max_pos, l == .ix, l != .dense, 0x10 * (li + 1), li);
    }

    fn dsa(p: Pass, mrows: u64, rows: u32, max_pos: u32, has_ix: bool, use_sparse: bool, arena: usize, li: ?usize) !void {
        const s = stream();
        const active_len = max_pos + 1;
        const sparse = use_sparse and active_len > topk;
        const splits: u32 = if (rows > 32) 1 else 16;
        const da = kt.DsaArgs{ .rows = rows, .slot_keys = slot_keys, .topk = topk, .use_sparse = @intFromBool(sparse), .splits = splits, .qkv_stride = 4864, .has_ix = @intFromBool(has_ix) };
        const cache = kt.Ref{ .ptr = 0xC000_0000 + @as(u64, arena) * 0x100_0000 };
        if (has_ix and sparse) {
            const refs = seq.IxRefs{ .q_ix = .{ .ptr = 0xD100 }, .w_ix = .{ .ptr = 0xD200 }, .ix_cache = cache, .mrows = .{ .ptr = mrows }, .scores = .{ .ptr = 0xD300 }, .topk_idx = .{ .ptr = 0xD400 }, .topk_scr = .{ .ptr = 0xD480 } };
            const plant: u32 = if (li != null and li == p.plant) 4 else 0;
            try seq.Ops.dsaIxSelect(p.k, s, refs, active_len + plant, rows, p.ix_rows_max, false, da);
        }
        try seq.Ops.dsaMqaAttend(p.k, s, .{ .ptr = 0xD500 }, cache, .{ .ptr = mrows }, .{ .ptr = 0xD400 }, .{ .ptr = 0xD600 }, da);
        try seq.Ops.dsaMqaMerge(p.k, s, .{ .ptr = 0xD600 }, .{ .ptr = 0xD700 }, da);
    }

    pub fn shape(p: Pass) long.Shape {
        var n: u32 = 0;
        for (p.layers) |l| n += @intFromBool(l == .ix);
        const fused = p.sync_rows > 0 or p.depth > 0;
        return .{ .ix_layers = n, .rows = p.rows, .ix_rows_max = p.ix_rows_max, .mrows = target_mrows, .mtp_ix = fused and p.mtp_ix, .mtp_mrows = mtp_mrows, .sync_rows = p.sync_rows, .draft_depth = p.depth };
    }
};

var want_buf: [2048]Launch = undefined;

/// The launches eager runs at `st` (the pass alone, no cache).
pub fn eagerAt(p: Pass, step: *long.Step, st: long.Step) ![]const Launch {
    step.* = st;
    Fake.dev_len = 0;
    try p.run();
    @memcpy(want_buf[0..Fake.dev_len], Fake.dev[0..Fake.dev_len]);
    return want_buf[0..Fake.dev_len];
}

/// The launches the device runs when the cache handles `st`.
pub fn cachedAt(gc: *fg.GraphCache, key: fg.GraphKey, p: Pass, step: *long.Step, st: long.Step) ![]const Launch {
    step.* = st;
    Fake.dev_len = 0;
    try gc.runLong(p.k.dsa_ix_scores, stream(), key, p.shape(), st, p);
    return Fake.dev[0..Fake.dev_len];
}

pub fn same(a: []const Launch, b: []const Launch) bool {
    if (a.len != b.len) return false;
    for (a, b) |x, y| if (!x.eql(y)) return false;
    return true;
}

pub fn scoresOf(ls: []const Launch, out: []Launch) []Launch {
    var n: usize = 0;
    for (ls) |l| if (@intFromPtr(l.func) == h_scores) {
        out[n] = l;
        n += 1;
    };
    return out[0..n];
}

pub const long_positions = [_]u32{ 2048, 2049, 2050, 2051, 2052, 2055, 4095, 4096, 32767, 131071, 3000, 2048, 131071 };

pub fn expectNoLeaks(gc: *fg.GraphCache) !void {
    gc.deinit();
    try t.expectEqual(@as(usize, 0), gc.len);
    try t.expectEqual(Fake.execs_made, Fake.execs_destroyed);
    try t.expectEqual(Fake.graphs_made, Fake.graphs_destroyed);
    try t.expectEqual(@as(usize, 0), Fake.stale_uses);
    try t.expectEqual(@as(usize, 0), Fake.double_destroys);
    for (Fake.execs) |e| try t.expect(!e.live);
}
