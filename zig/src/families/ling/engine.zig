//! Ling-3.1-flash's CUDA engine (TP=1 or a TP=2 rank): a sequence per slot, prompt chunks, verify windows, kept states.
const std = @import("std");
const cuda = @import("cuda");
const glm = @import("glm_cuda");
const config = @import("config.zig");
const weights = @import("weights.zig");
const fw = @import("forward.zig");
const tp = @import("tp.zig");
const steps = @import("steps.zig");
const rope = @import("rope.zig");
const kv_split = @import("kv_split.zig");
const head = @import("mtp.zig");

const sampler = glm.sampler;
pub const Sampling = sampler.Sampling;

/// A prompt pass's chunk rows by default (Options.prompt_rows); marks cut chunks anywhere besides.
pub const prompt_rows = 1024;
/// A verify window's most rows: the pending token and up to 15 drafts (forward.window_rows).
pub const window_rows = fw.window_rows;
/// A shared verify's most rows and streams.
pub const shared_rows = 64;
pub const max_shared = 8;
/// The native window (max_position_embeddings) of Ling-3.1 and 3.2; past it YaRN (rope.zig) reaches 4x, the card's 1M.
pub const native_window = rope.default_native;
/// The MTP layer's chain at most.
pub const max_drafts = head.max_drafts;

pub const Options = struct {
    capacity: usize, // tokens a sequence holds
    prompt_rows: usize = prompt_rows, // rows a prompt chunk takes at most
    layers: ?[]const u32 = null, // a thin model's backbone layers, ascending (checks on a real checkpoint); null: all
    group: ?*const cuda.tp_group.Group = null, // TP=2: the ranks' group (this rank's share loads, blocks reduce)
    prompt_logits: usize = 1, // rows the prompt pass's logits hold: the last row's is all it reads (checks: more)
    rope_yarn: ?f64 = null, // --rope-yarn: YaRN at this factor (rope.of); null: the plain rope
    context: ?usize = null, // the served context, which decides the split (null: the capacity)
    mtp: bool = false, // load the MTP layer, if the checkpoint has one, and draft with it
    mtp_window: usize = 0, // --mtp-window: the MTP layer's decode attention over its newest keys; 0: all
};

/// Rank 0's word on its request (cancelled or not), asked before each chunk.
pub const Cancel = struct { ptr: ?*anyopaque, check: *const fn (?*anyopaque) bool };
/// One stream's window of a shared verify: its slot, its ids, and its drawn tokens.
pub const Part = struct { slot: u32, ids: []const u32, out: []u32 };
/// A kept prompt state as the prompt cache holds it: its id and position.
pub const Kept = struct { id: u64, at: u32 };
/// Where a prompt pass resumes: kept state `id` at `at`.
pub const Resume = struct { id: u64, at: usize };
/// The pass's marks: it cuts a chunk at each and calls `call` standing there.
pub const Marks = struct { at: []const u32, ctx: *anyopaque, call: *const fn (ctx: *anyopaque, at: u32) void };
/// One chunk's outcome: where the pass stands, and the first token once the prompt is done.
pub const Step = struct { at: usize, first: ?u32 };

/// A stream's sequence: the layers' caches, its sampling rule, the MTP layer's cache and the rows its next draft reads.
pub const Seq = struct {
    st: fw.State,
    sampling: ?Sampling = null, // null: greedy
    hd: ?fw.State = null, // the MTP layer's latent cache: every position whose next token it has read
    hold: ?cuda.DeviceBuffer = null, // the last prompt row's final-norm row (its next token not yet known)
    lag: draft_lag.Lag = .{}, // rows the MTP layer has yet to read (draft_lag.zig)
    lag_rows: ?cuda.DeviceBuffer = null, // those rows
    rows: u64 = 0, // the final-norm rows the next draft reads: `hold`, or the last verify's
    claimed: u64 = 0, // when a stream last took the slot (Lanes' draw count): the oldest free slot goes first
    media: ?pictures.Media = null, // a picture prompt's rows and positions until its prompt pass ends
};

const pictures = @import("pictures.zig");

const kept = @import("kept.zig");
const Snap = kept.Snap;
const draft_lag = @import("draft_lag.zig");

pub const Engine = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    c: config.Config,
    m: fw.Modules,
    stream: cuda.Stream,
    w: weights.Weights, // every loaded layer
    main: weights.Weights, // a view of w: the backbone layers alone
    g: fw.Graph,
    att: fw.Att, // the attention partials bp, bd and bs share: one forward at a time, one stream
    bp: fw.Buffers, // prompt chunks
    bd: fw.Buffers, // one stream's verify window
    bs: fw.Buffers, // shared verify windows
    smp: sampler.Sampler,
    pairs: cuda.DeviceBuffer, // (value, id) a row of greedy draws
    seqs: std.ArrayList(?*Seq) = .empty, // by slot; slot 0 made at init
    cur: *Seq = undefined,
    slot: u32 = 0,
    capacity: usize,
    chunk: usize,
    snaps: std.AutoHashMapUnmanaged(u64, Snap) = .empty,
    next_snap: u64 = 1,
    link: ?*tp.Link = null, // TP=2: the steps' link (rank 0 sends on it when `lead`, rank 1 receives in tp.follow)
    lead: bool = false,
    asleep: bool = false, // rank 0: the other ranks sleep on their lines until its next step
    dropped: std.ArrayList(u64) = .empty, // kept states dropped since the last step: rank 1 drops them first
    graphs: ?*steps.Graphs = null, // one sequence's verify windows and MTP steps as CUDA graphs
    mtp: ?head.Head = null, // the MTP layer as the draft head
    vision: ?*pictures.Vision = null, // --vision: the tower (rank 0) and the rows\' splice

    /// The checkpoint at `dir` in its own format.
    pub fn init(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, ctx: *const cuda.Context, dir: []const u8, o: Options) !*Engine {
        if (o.prompt_rows == 0 or o.capacity < window_rows + 2) return error.BadOptions;
        var why: config.Why = .{};
        var opened = weights.open(gpa, io, dir, &why) catch |err| {
            std.log.err("{s}: {s}", .{ dir, why.text() });
            return err;
        };
        defer opened.ck.close();
        const c = opened.c;
        const span = o.context orelse o.capacity;
        const nat = rope.native(c.max_pos, c.yarn);
        const yarn = try rope.of(c.yarn, nat, o.rope_yarn);
        if (span > rope.window(yarn, nat)) return error.LingContext;
        const mtp = o.mtp and c.mtp > 0 and o.layers == null;
        const e = try gpa.create(Engine);
        errdefer gpa.destroy(e);
        e.* = .{ .gpa = gpa, .d = d, .c = c, .m = undefined, .stream = undefined, .w = undefined, .main = undefined, .g = undefined, .att = undefined, .bp = undefined, .bd = undefined, .bs = undefined, .smp = undefined, .pairs = undefined, .capacity = o.capacity, .chunk = o.prompt_rows };
        e.m = try fw.Modules.load(d, ctx);
        errdefer e.m.deinit();
        e.stream = try cuda.Stream.init(d, false);
        errdefer e.stream.deinit();
        const main = try backbone(gpa, &c, o.layers);
        defer gpa.free(main);
        const last = [_]u32{c.layers}; // the MTP layer loads last
        const layers = try std.mem.concat(gpa, u32, &.{ main, last[0..@intFromBool(mtp)] });
        defer gpa.free(layers);
        {
            var pack = try cuda.modelopt.Packer.load(d);
            defer pack.unload();
            const g = o.group;
            var at: weights.Options = .{ .rank = if (g) |x| @intCast(x.rank) else 0, .world = if (g) |x| @intCast(x.world) else 1 };
            at.pack = .{ .io = io, .dir = dir };
            e.w = try weights.load(gpa, d, e.stream, &pack, &opened.ck, c, layers, at);
        }
        errdefer e.w.drop(weights.drains(e.stream)); // leaked on a failed drain: a queued launch may read them
        e.main = e.w;
        e.main.layers = e.w.layers[0..main.len];
        e.g = try fw.Graph.init(gpa, d, &e.m, e.stream, &e.main);
        errdefer e.g.drop(weights.drains(e.stream)); // as e.w
        e.g.tp = o.group;
        if (yarn) |y| try e.g.useYarn(y);
        e.g.split = kv_split.of(if (o.group) |x| x.rank else 0, if (o.group) |x| x.world else 1, span);
        if (e.g.split) |s| { // the cache write's page table, one entry per 512 positions (the graph's store holds it)
            const t = try gpa.alloc(i32, (o.capacity + kv_split.chunk - 1) / kv_split.chunk);
            defer gpa.free(t);
            s.table(t);
            e.g.table = try e.g.store.keep(std.mem.sliceAsBytes(t), "ling.kv_split.table");
        }
        e.att = try fw.Att.init(d, &e.w, &.{ o.prompt_rows, window_rows, shared_rows }, o.capacity, e.g.split);
        errdefer e.att.deinit();
        if (mtp) {
            e.mtp = @as(head.Head, undefined);
            e.mtp.?.init(gpa, d, &e.m, e.stream, &e.w, &e.g, o.prompt_rows, o.capacity, &e.att) catch |err| {
                e.mtp = null;
                return err;
            };
            e.mtp.?.g.window = o.mtp_window;
            std.log.info("ling: the MTP layer (layer {d}) drafts", .{c.layers});
        }
        errdefer if (e.mtp) |*h| h.deinit();
        e.bp = try fw.Buffers.initRows(d, &e.m, &e.w, o.prompt_rows, true, o.capacity, &e.att, @min(o.prompt_rows, o.prompt_logits));
        errdefer e.bp.deinit();
        e.bd = try fw.Buffers.init(d, &e.m, &e.w, window_rows, false, o.capacity, &e.att);
        errdefer e.bd.deinit();
        e.bs = try fw.Buffers.init(d, &e.m, &e.w, shared_rows, false, o.capacity, &e.att);
        errdefer e.bs.deinit();
        e.smp = try sampler.Sampler.init(d, c.vocab, window_rows);
        errdefer e.smp.deinit();
        e.pairs = try cuda.DeviceBuffer.alloc(d, 8 * window_rows);
        errdefer e.pairs.free();
        errdefer {
            for (0..e.seqs.items.len) |i| e.dropSeq(i);
            e.seqs.deinit(gpa);
        }
        // GLM's terminal drain, run before the cleanups above: the stream drains, or the process ends
        errdefer cuda.completion.drain(d, e.stream, "a failed Ling engine open did not drain");
        try e.bind(0);
        e.graphs = try steps.Graphs.create(gpa, d);
        errdefer if (e.graphs) |g| g.destroy();
        try e.stream.synchronize();
        return e;
    }

    /// The backbone layers to load: `thin` (ascending, each below c.layers), or all of them.
    fn backbone(gpa: std.mem.Allocator, c: *const config.Config, thin: ?[]const u32) ![]u32 {
        if (thin) |t| {
            for (t, 0..) |i, k| if (i >= c.layers or (k > 0 and i <= t[k - 1])) return error.BadLayers;
            return gpa.dupe(u32, t);
        }
        const all = try gpa.alloc(u32, c.layers);
        for (all, 0..) |*l, i| l.* = @intCast(i);
        return all;
    }

    pub fn deinit(e: *Engine) void {
        cuda.completion.drain(e.d, e.stream, "the Ling engine did not drain before it closed");
        if (e.graphs) |g| g.destroy();
        var it = e.snaps.valueIterator();
        while (it.next()) |s| e.freeSnap(s);
        e.snaps.deinit(e.gpa);
        e.snaps = .empty; // free() below looks for states naming each slot
        e.dropped.deinit(e.gpa);
        for (0..e.seqs.items.len) |i| e.free(i);
        e.seqs.deinit(e.gpa);
        e.pairs.free();
        e.smp.deinit();
        e.bs.deinit();
        e.bd.deinit();
        e.bp.deinit();
        if (e.mtp) |*h| h.deinit();
        e.att.deinit();
        e.g.deinit();
        e.w.deinit();
        e.stream.deinit();
        e.m.deinit();
        const gpa = e.gpa;
        gpa.destroy(e);
    }

    pub fn forward(e: *const Engine, b: *const fw.Buffers) fw.Forward {
        return .{ .m = &e.m, .g = &e.g, .s = e.stream, .b = b };
    }

    /// Binds slot `slot`'s sequence for the steps that follow, making it (zeroed) on first use.
    pub fn bind(e: *Engine, slot: u32) !void {
        if (slot >= e.seqs.items.len) try e.seqs.appendNTimes(e.gpa, null, slot + 1 - e.seqs.items.len);
        if (e.seqs.items[slot] == null) {
            const q = try e.gpa.create(Seq);
            errdefer e.gpa.destroy(q);
            q.* = .{ .st = try fw.State.init(e.gpa, e.d, &e.g, e.capacity) };
            errdefer q.st.deinit();
            if (e.mtp) |*h| {
                q.hd = try fw.State.init(e.gpa, e.d, &h.g, e.capacity);
                errdefer q.hd.?.deinit();
                q.hold = try cuda.DeviceBuffer.alloc(e.d, @as(usize, e.c.hidden) * 2);
            }
            e.seqs.items[slot] = q;
        }
        e.cur = e.seqs.items[slot].?;
        e.slot = slot;
    }

    /// TP: rank 0's step on `slot` to the other ranks, the drops queued before it first (nothing elsewhere).
    pub fn sendOn(e: *Engine, slot: u32, h: tp.Header, ids: []const u32) !void {
        const l = e.link orelse return;
        if (!e.lead) return;
        if (e.asleep) { // the other ranks wait on their lines, not in NCCL: wake them for this step
            cuda.tp_watch.wake();
            e.asleep = false;
        }
        const put = e.m.glue.put_words;
        while (e.dropped.items.len > 0) {
            var ids32: [64]u32 = undefined;
            const n = @min(e.dropped.items.len, ids32.len);
            for (ids32[0..n], e.dropped.items[0..n]) |*x, id| x.* = @intCast(id);
            try l.send(put, .{ .kind = @backingInt(tp.Kind.drop) }, ids32[0..n]);
            e.dropped.replaceRangeAssumeCapacity(0, n, &.{});
        }
        var hh = h;
        hh.slot = slot;
        try l.send(put, hh, ids);
    }

    fn send(e: *Engine, kind: tp.Kind, h: tp.Header, ids: []const u32) !void {
        var hh = h;
        hh.kind = @backingInt(kind);
        return e.sendOn(e.slot, hh, ids);
    }

    /// TP: no stream left on rank 0, so the other ranks sleep on their lines until its next step.
    pub fn idle(e: *Engine) !void {
        if (!e.lead or e.asleep or !cuda.tp_watch.open()) return;
        try e.send(.idle, .{ .kind = 0 }, &.{});
        e.asleep = true;
    }

    /// TP: rank 0 is closing; the other ranks leave their loops.
    pub fn end(e: *Engine) !void {
        try e.send(.end, .{ .kind = 0 }, &.{});
    }

    /// Frees slot `slot`'s sequence (slot 0 stays, and so does a slot whose rows a kept state needs) and binds slot 0.
    pub fn release(e: *Engine, slot: u32) void {
        e.sendOn(slot, .{ .kind = @backingInt(tp.Kind.release) }, &.{}) catch |err| std.log.err("release step to the other ranks: {s}", .{@errorName(err)});
        if (slot != 0 and !e.slotNeeded(slot)) e.free(slot);
        e.cur = e.seqs.items[0].?;
        e.slot = 0;
    }

    fn free(e: *Engine, slot: usize) void {
        if (e.seqs.items[slot] == null) return;
        cuda.completion.drain(e.d, e.stream, "a Ling sequence release did not drain");
        e.dropSeq(slot);
    }

    /// Slot `slot`'s sequence gone, its arena freed (the stream has drained).
    fn dropSeq(e: *Engine, slot: usize) void {
        const q = e.seqs.items[slot] orelse return;
        kept.gone(e, @intCast(slot));
        q.st.deinit();
        if (q.lag_rows) |*b| b.free();
        if (q.hd) |*h| h.deinit();
        if (q.hold) |*b| b.free();
        if (q.media) |*m| m.deinit();
        e.gpa.destroy(q);
        e.seqs.items[slot] = null;
    }

    /// Bytes one more stream's sequence takes: its arena, and the MTP layer's.
    pub fn seqBytes(e: *const Engine) u64 {
        const q = e.seqs.items[0].?;
        return q.st.arena.buf.len + if (q.hd) |h| h.arena.buf.len + @as(usize, e.c.hidden) * 2 else 0;
    }

    /// The committed length: the pending token sits here, a window's row r draws position pos + 1 + r.
    pub fn pos(e: *const Engine) usize {
        return e.cur.st.pos;
    }

    /// A fresh sequence with `sampling` (null or temperature 0: greedy).
    pub fn begin(e: *Engine, sampling: ?Sampling) !void {
        e.cur.sampling = sampler.check(sampling);
        var sh: tp.Header = .{ .kind = 0 };
        if (e.cur.sampling) |s| {
            sh.flags = 1;
            sh.seed = s.seed;
            sh.temperature = s.temperature;
            sh.top_p = s.top_p;
            sh.min_p = s.min_p;
            sh.top_k = s.top_k;
        }
        try e.send(.begin, sh, &.{});
        e.cur.lag.n = 0;
        pictures.clear(e);
        try e.cur.st.reset(e.stream);
        if (e.cur.hd) |*h| try h.reset(e.stream);
    }

    /// The whole prompt pass: chunks, then the first token from the last row; `from` restores a kept state.
    pub fn prefill(e: *Engine, ids: []const u32, from: ?Resume, cancel: ?Cancel, marks: ?Marks) !u32 {
        var at = try e.prefillStart(ids.len, from);
        while (true) {
            const s = try e.prefillChunk(ids, at, cancel, marks);
            if (s.first) |t| return t;
            at = s.at;
        }
    }

    /// Where a pass over `len` ids starts: 0, or `from`'s position with its kept state restored.
    pub fn prefillStart(e: *Engine, len: usize, from: ?Resume) !usize {
        if (len == 0 or len + window_rows >= e.capacity) return error.PromptTooLong;
        const r = from orelse return 0;
        if (r.at == 0 or r.at >= len) return error.BadResume;
        try e.send(.restore, .{ .kind = 0, .a = r.id }, &.{});
        try e.restoreState(r.id);
        if (e.cur.st.pos != r.at) return error.BadResume;
        return r.at;
    }

    /// One chunk of `ids` from `at` (the sequence's position): up to the chunk rows, cut at the next mark.
    pub fn prefillChunk(e: *Engine, ids: []const u32, at: usize, cancel: ?Cancel, marks: ?Marks) !Step {
        const len = ids.len;
        if (at >= len or at != e.cur.st.pos) return error.BadChunk;
        if (marks) |m| if (at > 0 and std.mem.indexOfScalar(u32, m.at, @intCast(at)) != null) m.call(m.ctx, @intCast(at));
        if (cancel) |c| if (c.check(c.ptr)) return error.Cancelled;
        var stop = @min(len, at + e.chunk);
        if (marks) |m| for (m.at) |x| if (x > at and x < stop) {
            stop = x;
            break;
        };
        const part = ids[at..stop];
        try e.send(.chunk, .{ .kind = 0, .depth = @intCast(at), .seed = stop, .a = len }, part);
        return e.chunkRun(part, at, stop, len);
    }

    /// prefillChunk's forward of rows at .. stop of a `len`-token prompt, `part` its ids from `at`.
    pub fn chunkRun(e: *Engine, part: []const u32, at: usize, stop: usize, len: usize) !Step {
        if (stop <= at or stop > len or part.len < stop - at or at != e.cur.st.pos) return error.BadChunk;
        kept.written(e, at); // on every rank: the chunk writes rows from `at`, so states needing rows past it are gone
        const ids = part;
        const rows = stop - at;
        const f = e.forward(&e.bp);
        steps.eager(e.graphs, rows, true); // the prompt path's scratch may move: graphs are captured again after it
        const seg = [_]fw.Seg{.{ .st = &e.cur.st, .row0 = 0, .rows = rows }};
        try f.embed(@ptrCast(ids[0..rows]));
        try pictures.splice(e, e.bp.x, at, rows);
        try f.stack(&seg);
        try f.final(rows);
        var first: ?u32 = null;
        if (stop == len) {
            try f.logitsOf(rows - 1, 1);
            var t: [1]u32 = undefined;
            try e.draw(e.bp.logits, 1, len, &t);
            first = t[0];
        }
        try e.absorbPrompt(part[0..rows], at);
        try f.commit(&e.cur.st, rows);
        if (stop == len) try pictures.done(e);
        return .{ .at = stop, .first = first };
    }

    /// A chunk's rows through the MTP layer with the token after each; its last row waits for the next chunk.
    fn absorbPrompt(e: *Engine, part: []const u32, at: usize) !void {
        const h = if (e.mtp) |*x| x else return;
        const q = e.cur;
        const hd = &q.hd.?;
        const D: usize = e.c.hidden;
        try hd.setPos(e.stream, if (at > 0) at - 1 else 0);
        if (at > 0) try h.absorb(e.graphs, &e.m, e.stream, &h.bm, hd, part[0..1], q.hold.?.ptr);
        try e.copy(q.hold.?.ptr, e.bp.normed + (part.len - 1) * D * 2, D * 2); // before the layer writes b.normed
        if (part.len > 1) try h.absorb(e.graphs, &e.m, e.stream, &e.bp, hd, part[1..], e.bp.normed);
        q.rows = q.hold.?.ptr;
    }

    /// A verify window: `ids` (pending token, then drafts) at the committed position; `out[r]` drawn at pos + 1 + r.
    pub fn verify(e: *Engine, ids: []const u32, out: []u32) !void {
        if (ids.len == 0 or ids.len > window_rows) return error.WindowTooWide;
        try e.send(.verify, .{ .kind = 0 }, ids);
        const f = e.forward(&e.bd);
        const at = e.cur.st.pos;
        try steps.run(e.graphs, f, &.{.{ .st = &e.cur.st, .row0 = 0, .rows = ids.len }}, @ptrCast(ids));
        e.cur.rows = e.bd.normed;
        try e.draw(e.bd.logits, ids.len, at + 1, out);
    }

    /// Several streams' windows in one forward, each stream's rows on its own sequence.
    pub fn verifyShared(e: *Engine, parts: []const Part) !void {
        if (parts.len == 0 or parts.len > max_shared) return error.WindowTooWide;
        if (e.lead) {
            var buf: [2 * max_shared + shared_rows]u32 = undefined;
            var n: usize = 2 * parts.len;
            for (parts, 0..) |p, i| {
                if (n + p.ids.len > buf.len) return error.WindowTooWide;
                buf[2 * i] = p.slot;
                buf[2 * i + 1] = @intCast(p.ids.len);
                @memcpy(buf[n..][0..p.ids.len], p.ids);
                n += p.ids.len;
            }
            try e.send(.shared, .{ .kind = 0, .depth = @intCast(parts.len) }, buf[0..n]);
        }
        var segs: [max_shared]fw.Seg = undefined;
        var ids: [shared_rows]u32 = undefined;
        var rows: usize = 0;
        for (parts, 0..) |p, i| {
            if (p.ids.len == 0 or p.ids.len > window_rows or rows + p.ids.len > shared_rows) return error.WindowTooWide;
            for (parts[0..i]) |q| if (q.slot == p.slot) return error.SlotTwice;
            try e.bind(p.slot);
            segs[i] = .{ .st = &e.cur.st, .row0 = rows, .rows = p.ids.len };
            @memcpy(ids[rows..][0..p.ids.len], p.ids);
            rows += p.ids.len;
        }
        try steps.shared(e.graphs, e.forward(&e.bs), segs[0..parts.len], @ptrCast(ids[0..rows]));
        for (parts, segs[0..parts.len]) |p, sg| {
            try e.bind(p.slot);
            e.cur.rows = e.bs.normed + sg.row0 * e.c.hidden * 2;
            try e.draw(e.bs.logits + sg.row0 * e.c.vocab * 2, sg.rows, sg.st.pos + 1, p.out);
        }
    }

    /// The last window's first `n` rows committed (the KDA states replayed when fewer than it ran).
    pub fn keep(e: *Engine, n: usize) !void {
        try e.send(.keep, .{ .kind = 0, .a = n }, &.{});
        try e.forward(&e.bd).commit(&e.cur.st, n);
    }

    /// The MTP layer reads the kept rows with `follow`, the token after each, then chains `depth` drafts into `out`.
    pub fn draft(e: *Engine, follow: []const u32, depth: usize, out: []u32) !void {
        const h = if (e.mtp) |*x| x else return error.NoDraftHead;
        const q = e.cur;
        const n = follow.len;
        if (n == 0 or n > window_rows or n > q.st.pos or depth > max_drafts or out.len < depth) return error.BadDraft;
        try e.send(.draft, .{ .kind = 0, .a = depth }, follow);
        const hd = &q.hd.?;
        const D: usize = e.c.hidden;
        // a round drafting nothing leaves its rows for later; the layer reads every row before the next draft
        const lg = &q.lag;
        if (!lg.join(q.st.pos - n, n)) return error.BadDraft;
        if (q.lag_rows == null) q.lag_rows = try cuda.DeviceBuffer.alloc(e.d, (draft_lag.most + draft_lag.seg_rows) * D * 2);
        try e.copy(q.lag_rows.?.ptr + lg.n * D * 2, q.rows, n * D * 2);
        @memcpy(lg.ids[lg.n..][0..n], follow);
        lg.n += n;
        if (lg.waits(depth)) return;
        var done: usize = 0;
        var t: usize = 0;
        while (done < lg.n) : (done += t) {
            t = @min(lg.n - done, draft_lag.seg_rows);
            try hd.setPos(e.stream, lg.at + done);
            try h.absorb(e.graphs, &e.m, e.stream, &h.bm, hd, lg.ids[done..][0..t], q.lag_rows.?.ptr + done * D * 2);
        }
        lg.n = 0;
        var last = t - 1; // h.bm's row of the newest token read
        const f = h.forward(&e.m, e.stream, &h.bm);
        for (0..depth) |j| {
            try f.logitsOf(last, 1);
            try e.draw(h.bm.logits, 1, q.st.pos + 1 + j, out[j..][0..1]);
            if (j + 1 == depth) break;
            try h.absorb(e.graphs, &e.m, e.stream, &h.bm, hd, out[j..][0..1], h.bm.normed + last * D * 2);
            last = 0;
        }
    }

    /// `rows` logits rows -> the tokens at positions first, first + 1, ...
    pub fn draw(e: *Engine, logits: u64, rows: usize, first: u64, out: []u32) !void {
        if (e.cur.sampling) |s| {
            const span = [_]glm.shard.Span{.{ .lo = 0, .hi = e.c.vocab }};
            return e.smp.draw(e.stream, .local, &span, &.{.{ .rank = 0, .logits = logits }}, rows, first, sampler.rule(s), out);
        }
        const V: usize = e.c.vocab;
        for (0..rows) |r| {
            var a: cuda.Args = .{};
            inline for (.{ logits + r * V * 2, @as(i64, @intCast(V)), @as(u32, 0), e.pairs.ptr + r * 8 }) |v| a.add(v);
            try cuda.launch.launch(e.m.glue.top1, .{ .grid = .{ .x = 1 }, .block = .{ .x = 1024 } }, e.stream, &a);
        }
        try e.stream.synchronize();
        var got: [window_rows][2]u32 = undefined;
        try e.pairs.download(0, std.mem.sliceAsBytes(got[0..rows]));
        for (out[0..rows], got[0..rows]) |*o, p| o.* = p[1];
    }

    /// Bytes a state kept at `at` takes: the KDA part and the held row (its rows stay in the slot).
    pub fn stateBytes(e: *const Engine, at: usize) u64 {
        return kept.bytes(e.cur, at);
    }

    /// The bound sequence's state kept under a new id (the pass standing at a mark): kept.keep.
    pub fn keepState(e: *Engine) !u64 {
        return kept.keep(e);
    }

    /// The bound sequence made kept state `id`'s: kept.restore.
    pub fn restoreState(e: *Engine, id: u64) !void {
        return kept.restore(e, id);
    }

    pub fn holds(e: *const Engine, id: u64) bool {
        const s = e.snaps.get(id) orelse return false;
        return !s.stale;
    }

    /// The slot whose cache rows kept state `id` needs (null: none, or the state is stale).
    pub fn rowsSlot(e: *const Engine, id: u64) ?u32 {
        const s = e.snaps.get(id) orelse return null;
        return if (s.stale) null else s.slot;
    }

    /// Whether a kept state still needs slot `slot`'s cache rows.
    pub fn slotNeeded(e: *const Engine, slot: u32) bool {
        var it = e.snaps.valueIterator();
        while (it.next()) |s| if (!s.stale and s.slot == slot) return true;
        return false;
    }

    /// When a stream last took slot `slot` (0: never, or the slot is not made yet).
    pub fn claimedAt(e: *const Engine, slot: u32) u64 {
        if (slot >= e.seqs.items.len) return 0;
        return if (e.seqs.items[slot]) |q| q.claimed else 0;
    }

    pub fn dropState(e: *Engine, id: u64) void {
        var kv = e.snaps.fetchRemove(id) orelse return;
        if (e.lead) e.dropped.appendAssumeCapacity(id); // kept.keep reserved it: rank 1 drops it before the next step
        e.freeSnap(&kv.value);
    }

    fn freeSnap(e: *Engine, s: *Snap) void {
        s.buf.free();
        e.gpa.free(s.cur);
    }

    pub fn copy(e: *const Engine, dst: u64, src: u64, bytes: usize) !void {
        try e.d.check(e.d.api.cuMemcpyDtoDAsync_v2(dst, src, bytes, e.stream.handle), "cuMemcpyDtoDAsync");
    }
};
