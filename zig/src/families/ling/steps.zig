//! Ling's one-sequence verify windows as CUDA graphs on main's graph cache: ids go up first.
const std = @import("std");
const cuda = @import("cuda");
const fw = @import("forward.zig");
const latent = @import("graph.zig").latent;
const kg = cuda.keyed_graph;

/// A graph's MLA calls run the window's chunk count rounded up to this many (trailing chunks merge as nothing).
pub const bucket = 8;

/// What a captured window depends on besides the weights: the sequence and scratch, rows, KDA copy, chunk count.
pub const Key = struct { arena: u64, buffers: u64, rows: u32, parity: u32, nch: u32 };

/// A shared pass's graph: the model (backbone or MTP layer), streams, rows, each stream's KDA copy and the chunk count.
pub const SharedKey = struct { model: u64, buffers: u64, streams: u32, rows: u32, parity: u32, nch: u32, moving: u64 };
/// Shared round graphs held at most: 8 streams' rounds of 8 to 24 rows on either KDA copy fit.
pub const shared_graphs = 48;

pub const Graphs = struct {
    gpa: std.mem.Allocator,
    eng: cuda.graph_cache.CudaEngine,
    cache: cuda.graph_cache.Cache(Key),
    epoch: u64 = 0, // the graphs' fingerprint: a new value drops them all (shared scratch may have moved)
    rows_max: usize = 0, // the widest window since the last drop
    shared: kg.Cache(SharedKey, shared_graphs) = .{},
    shared_epoch: u64 = 0, // the epoch the shared graphs were recorded in

    /// The graphs (replays are byte-equal to eager windows).
    pub fn create(gpa: std.mem.Allocator, d: *const cuda.Driver) !?*Graphs {
        const g = try gpa.create(Graphs);
        g.* = .{ .gpa = gpa, .eng = .{ .d = d }, .cache = undefined };
        g.cache = cuda.graph_cache.Cache(Key).init(gpa, g.eng.engine(), .{ .max = 48 }); // windows and MTP steps
        g.cache.name = "ling windows";
        return g;
    }

    pub fn destroy(g: *Graphs) void {
        g.shared.clear(g.gpa);
        g.cache.deinit();
        g.gpa.destroy(g);
    }
};

/// After an eager forward (prompt chunk, shared window) shared scratch may have moved: drop graphs that point at it.
pub fn eager(graphs: ?*Graphs, rows: usize, prompt: bool) void {
    const g = graphs orelse return;
    if (!prompt and rows <= g.rows_max) return;
    g.epoch += 1;
    g.rows_max = if (prompt) 0 else rows;
}

/// A shared window's forward after eager()'s check: in decode, a graph held by streams, rows, KDA copies and chunks.
pub fn shared(graphs: ?*Graphs, f: fw.Forward, segs: []const fw.Seg, ids: []const i32) !void {
    const rows = try f.rowsOf(segs);
    eager(graphs, rows, false);
    const g = graphs orelse return f.run(segs, ids);
    if (f.b.prompt) return f.run(segs, ids);
    if (ids.len != rows) return error.TooManyRows;
    var gf = f;
    const body: SharedBody = .{ .f = &gf, .segs = segs, .rows = rows };
    return sharedRun(g, &gf, segs, ids, &body);
}

/// `pass.run()` on `f` (rows of `segs`, `ids` uploaded first) as a shared graph; the sequences left pending.
fn sharedRun(g: *Graphs, f: *fw.Forward, segs: []const fw.Seg, ids: []const i32, pass: anytype) !void {
    const rows = try f.rowsOf(segs);
    if (g.shared_epoch != g.epoch) { // scratch may have moved since they were recorded
        g.shared.clear(g.gpa);
        g.shared_epoch = g.epoch;
    }
    f.nch_fix = 0;
    for (segs) |sg| f.nch_fix = @max(f.nch_fix, chunks(f.*, sg.st, sg.rows));
    try f.upload(ids);
    var h = std.hash.Wyhash.init(0);
    var parity: u32 = 0;
    for (segs, 0..) |sg, i| {
        if (sg.st.cur.len > 0) parity |= @as(u32, sg.st.cur[0]) << @intCast(i);
        const st = sg.st;
        const vs = [_]u64{ sg.rows, st.arena.buf.ptr, st.pos_dev, st.conv, st.rec, st.proj, st.save_k, st.cache };
        for (vs ++ [_]u64{ st.rope_base, f.g.windowBase(st.pos) }) |v| h.update(std.mem.asBytes(&v));
    }
    const key: SharedKey = .{
        .model = @intFromPtr(f.g),
        .buffers = f.b.arena.buf.ptr,
        .streams = @intCast(segs.len),
        .rows = @intCast(rows),
        .parity = parity,
        .nch = @intCast(f.nch_fix),
        .moving = h.final(),
    };
    try g.shared.run(g.gpa, f.s, key, pass);
    for (segs) |sg| { // what stack() leaves on the host, which a replay does not run
        sg.st.pending = sg.rows;
        sg.st.prompt = false;
    }
}

/// A shared round's launches, its ids already uploaded.
const SharedBody = struct {
    f: *const fw.Forward,
    segs: []const fw.Seg,
    rows: usize,

    pub fn run(b: *const SharedBody) !void {
        try b.f.embedRows(b.rows);
        try b.f.stack(b.segs);
        try b.f.head(b.rows);
    }
};

const Body = struct {
    f: *const fw.Forward,
    segs: []const fw.Seg,
    rows: usize,

    fn run(ctx: *anyopaque, s: cuda.Stream) anyerror!void {
        const b: *const Body = @ptrCast(@alignCast(ctx));
        _ = s; // the forward's own stream is the one captured
        try b.f.embedRows(b.rows);
        try b.f.stack(b.segs);
        try b.f.head(b.rows);
    }
};

/// f.run(segs, ids); a graph's when `graphs` is set and the window is one sequence's.
pub fn run(graphs: ?*Graphs, f: fw.Forward, segs: []const fw.Seg, ids: []const i32) !void {
    const g = graphs orelse return f.run(segs, ids);
    if (segs.len != 1 or f.b.prompt) return f.run(segs, ids);
    const rows = try f.rowsOf(segs);
    if (ids.len != rows) return error.TooManyRows;
    const st = segs[0].st;
    // wider than any window since the last drop: eager first, so scratch grows outside a capture
    if (rows > g.rows_max) {
        eager(g, rows, false);
        return f.run(segs, ids);
    }
    var gf = f;
    gf.nch_fix = chunks(f, st, rows);
    try gf.upload(ids);
    const key: Key = .{ .arena = st.arena.buf.ptr, .buffers = f.b.arena.buf.ptr, .rows = @intCast(rows), .parity = if (st.cur.len > 0) st.cur[0] else 0, .nch = @intCast(gf.nch_fix) };
    var body: Body = .{ .f = &gf, .segs = segs, .rows = rows };
    _ = try g.cache.run(key, f.s, g.epoch, .{ .ctx = &body, .run = Body.run });
    st.pending = rows; // what stack() leaves on the host, which a replay does not run
    st.prompt = false;
}

/// The chunks a graph of `rows` rows at `st`'s position runs, past any windowed skip: a multiple of `bucket`.
pub fn chunks(f: fw.Forward, st: *const fw.State, rows: usize) usize {
    if (f.g.mla_layers == 0) return 0;
    const skip = f.g.windowBase(st.pos) * latent.chunk; // the MTP layer's window: keys it leaves out
    return @min(f.b.nch, std.mem.alignForward(usize, latent.chunksFor(st.pos + rows - skip), bucket));
}
