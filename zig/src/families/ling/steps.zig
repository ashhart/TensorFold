//! Ling's one-sequence verify windows as CUDA graphs on main's graph cache: ids go up first.
const std = @import("std");
const cuda = @import("cuda");
const fw = @import("forward.zig");
const latent = @import("graph.zig").latent;

/// A graph's MLA calls run the window's chunk count rounded up to this many (trailing chunks merge as nothing).
pub const bucket = 8;

/// What a captured window depends on besides the weights: sequence, scratch, rows, KDA copy, chunks, rope shift.
pub const Key = struct { arena: u64, buffers: u64, rows: u32, parity: u32, nch: u32, rope_shift: i32, tap_dst: u64, mrope_frame_end: u32 };

pub const Graphs = struct {
    gpa: std.mem.Allocator,
    eng: cuda.graph_cache.CudaEngine,
    cache: cuda.graph_cache.Cache(Key),
    epoch: u64 = 0, // the graphs' fingerprint: a new value drops them all (shared scratch may have moved)
    rows_max: usize = 0, // the widest window since the last drop

    /// The graphs (replays are byte-equal to eager windows).
    pub fn create(gpa: std.mem.Allocator, d: *const cuda.Driver) !?*Graphs {
        const g = try gpa.create(Graphs);
        g.* = .{ .gpa = gpa, .eng = .{ .d = d }, .cache = undefined };
        g.cache = cuda.graph_cache.Cache(Key).init(gpa, g.eng.engine(), .{ .max = 24 });
        g.cache.name = "ling windows";
        return g;
    }

    pub fn destroy(g: *Graphs) void {
        g.cache.deinit();
        g.gpa.destroy(g);
    }
};

/// After eager forward (prompt chunk, shared window) scratch may move: drop graphs pointing to it.
pub fn eager(graphs: ?*Graphs, rows: usize, prompt: bool) void {
    const g = graphs orelse return;
    if (!prompt and rows <= g.rows_max) return;
    g.epoch += 1;
    g.rows_max = if (prompt) 0 else rows;
}

/// A shared window's forward (several sequences: eager), after eager()'s check.
pub fn shared(graphs: ?*Graphs, f: fw.Forward, segs: []const fw.Seg, ids: []const i32) !void {
    eager(graphs, try f.rowsOf(segs), false);
    return f.run(segs, ids);
}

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
    if (st.mrope_pos3 != 0 and st.pos < st.csaMropeEnd()) return f.run(segs, ids);
    // wider than any window since the last drop: eager first, so scratch grows outside a capture
    if (rows > g.rows_max) {
        eager(g, rows, false);
        return f.run(segs, ids);
    }
    var gf = f;
    const key_nch: u32 = if (f.g.w.config.hasCsaIndexer()) blk: {
        const blks = csaBlocks(f, st, rows);
        gf.csa_blks_fix = blks;
        break :blk @intCast(blks);
    } else blk: {
        gf.nch_fix = chunks(f, st, rows);
        break :blk @intCast(gf.nch_fix);
    };
    try gf.upload(ids);
    const shift: i32 = @as(i32, @intCast(st.rope_base)) + st.mrope_delta;
    const key: Key = .{ .arena = st.arena.buf.ptr, .buffers = f.b.arena.buf.ptr, .rows = @intCast(rows), .parity = if (st.cur.len > 0) st.cur[0] else 0, .nch = key_nch, .rope_shift = shift, .tap_dst = if (f.taps) |t| t.dst else 0, .mrope_frame_end = @intCast(st.mrope_frame_end) };
    var body: Body = .{ .f = &gf, .segs = segs, .rows = rows };
    _ = try g.cache.run(key, f.s, g.epoch, .{ .ctx = &body, .run = Body.run });
    st.pending = rows; // what stack() leaves on the host, which a replay does not run
    st.prompt = false;
}

/// The chunk count a graph of `rows` rows at `st`'s position runs (0 without MLA layers): a multiple of `bucket`.
fn chunks(f: fw.Forward, st: *const fw.State, rows: usize) usize {
    if (f.g.mla_layers == 0) return 0;
    return @min(f.b.nch, std.mem.alignForward(usize, latent.chunksFor(st.pos + rows), bucket));
}

/// Bucketed CSA block count for CUDA graph capture (1024 blocks = 4096 tokens per bucket).
fn csaBlocks(f: fw.Forward, st: *const fw.State, rows: usize) usize {
    if (f.g.mla_layers == 0 or !st.has_csa) return 0;
    const need = (st.pos + rows) / st.csa_ratio + 1;
    return @min(st.csa_max_blocks, std.mem.alignForward(usize, need, 1024));
}
