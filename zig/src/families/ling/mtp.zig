//! Ling's MTP layer as the draft head, in DeepSeek-V3's form: one MLA and MoE layer after the model's last layer.
const std = @import("std");
const cuda = @import("cuda");
const weights = @import("weights.zig");
const fw = @import("forward.zig");
const steps = @import("steps.zig");

const glue = @import("graph.zig").glue;

/// The longest chain one round drafts (--mtp-drafts).
pub const max_drafts = 6;
/// Drafts a round at most by default: deeper chains never priced ahead at TP=2 on the TFQ6 pack (results/s1-mtp.md).
pub const default_drafts = 2;

/// The MTP layer's graph over a view of the weights (its layer alone, its norm as `norm`) and its scratch.
pub const Head = struct {
    view: weights.Weights,
    mtp: weights.Mtp,
    g: fw.Graph,
    bm: fw.Buffers, // a verify's kept rows, then the chain's rows
    cat: cuda.DeviceBuffer, // bf16 [rows][2 hidden]: enorm(embedding) | hnorm(hidden), then a graph's hidden rows

    /// In place (the graph points at `view`): `w` holds the MTP layer last; `main` lends its rope, split and group.
    pub fn init(
        h: *Head,
        gpa: std.mem.Allocator,
        d: *const cuda.Driver,
        m: *const fw.Modules,
        s: cuda.Stream,
        w: *const weights.Weights,
        main: *const fw.Graph,
        rows: usize,
        capacity: usize,
        att: *const fw.Att,
    ) !void {
        const c = &w.config;
        h.mtp = w.mtp orelse return error.NoMtpLayer;
        h.view = w.*;
        h.view.layers = w.layers[w.layers.len - 1 ..];
        h.view.norm = h.mtp.norm;
        h.g = try fw.Graph.init(gpa, d, m, s, &h.view);
        errdefer h.g.deinit();
        h.g.tp = main.tp;
        h.g.freq = main.freq; // the backbone's rope (YaRN when on), its latent cache rules
        h.g.rope_scale = main.rope_scale;
        h.g.sm = main.sm;
        h.g.split = main.split;
        h.g.table = main.table;
        h.bm = try fw.Buffers.init(d, m, w, fw.window_rows, false, capacity, att);
        errdefer h.bm.deinit();
        const D: usize = c.hidden;
        h.cat = try cuda.DeviceBuffer.alloc(d, (@max(rows, fw.window_rows) * 4 + fw.window_rows * 2) * D);
    }

    pub fn deinit(h: *Head) void {
        h.cat.free();
        h.bm.deinit();
        h.g.deinit();
        h.* = undefined;
    }

    pub fn forward(h: *const Head, m: *const fw.Modules, s: cuda.Stream, b: *const fw.Buffers) fw.Forward {
        return .{ .m = m, .g = &h.g, .s = s, .b = b };
    }

    /// `hidden`'s rows and the token after each through the layer; b.normed then holds the rows the head reads.
    pub fn absorb(
        h: *const Head,
        graphs: ?*steps.Graphs,
        m: *const fw.Modules,
        s: cuda.Stream,
        b: *const fw.Buffers,
        hd: *fw.State,
        next: []const u32,
        hidden: u64,
    ) !void {
        var f = h.forward(m, s, b);
        const rows = next.len;
        const seg = [_]fw.Seg{.{ .st = hd, .row0 = 0, .rows = rows }};
        _ = try f.rowsOf(&seg);
        var body: Body = .{ .h = h, .f = &f, .hd = hd, .rows = rows, .hidden = hidden };
        const g = graphs orelse return h.eager(f, next, &body);
        if (b.prompt or rows > g.rows_max) {
            steps.eager(g, rows, b.prompt);
            return h.eager(f, next, &body);
        }
        f.nch_fix = steps.chunks(f, hd, rows);
        try f.upload(@ptrCast(next));
        const D: usize = h.view.config.hidden;
        body.hidden = h.cat.ptr + h.cat.len - fw.window_rows * D * 2; // a graph reads its hidden rows from one place
        try copy(b.arena.buf.d, s, body.hidden, hidden, rows * D * 2);
        const key: steps.Key = .{
            .arena = hd.arena.buf.ptr,
            .buffers = b.arena.buf.ptr,
            .rows = @intCast(rows),
            .parity = @intCast(h.g.windowBase(hd.pos)), // a windowed layer's start
            .nch = @intCast(f.nch_fix),
        };
        _ = try g.cache.run(key, s, g.epoch, .{ .ctx = &body, .run = Body.run });
        try done(f, hd, rows);
    }

    fn eager(h: *const Head, f: fw.Forward, next: []const u32, body: *Body) !void {
        _ = h;
        try f.upload(@ptrCast(next));
        try Body.run(body, f.s);
        try done(f, body.hd, body.rows);
    }

    fn copy(d: *const cuda.Driver, s: cuda.Stream, dst: u64, src: u64, bytes: usize) !void {
        try d.check(d.api.cuMemcpyDtoDAsync_v2(dst, src, bytes, s.handle), "cuMemcpyDtoDAsync");
    }

    fn done(f: fw.Forward, hd: *fw.State, rows: usize) !void {
        hd.pending = rows;
        hd.prompt = f.b.prompt;
        try f.commit(hd, rows);
    }

    const Body = struct {
        h: *const Head,
        f: *const fw.Forward,
        hd: *fw.State,
        rows: usize,
        hidden: u64,

        fn run(ctx: *anyopaque, s: cuda.Stream) anyerror!void {
            const x: *const Body = @ptrCast(@alignCast(ctx));
            _ = s; // the forward's own stream is the one captured
            const f = x.f;
            const o = f.ops();
            const c = &x.h.view.config;
            const D: usize = c.hidden;
            const cat = x.h.cat.ptr;
            try f.embedRows(x.rows);
            try glue.rmsnorm(o.set(), o.s, f.b.x, D, x.h.mtp.enorm, cat, 2 * D, null, c.eps, x.rows, D);
            try glue.rmsnorm(o.set(), o.s, x.hidden, D, x.h.mtp.hnorm, cat + D * 2, 2 * D, null, c.eps, x.rows, D);
            try o.mm(x.h.mtp.eh, cat, 2 * D, x.rows, f.b.x);
            try f.layer(&.{.{ .st = x.hd, .row0 = 0, .rows = x.rows }}, 0, x.rows, null);
            try f.final(x.rows);
        }
    };
};
