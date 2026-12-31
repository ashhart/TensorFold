//! Ling-3.1-flash CUDA engine (TP=1 or TP=2 rank): sequence per slot, prompt chunks, verify windows, kept states.
const std = @import("std");
const cuda = @import("cuda");
const glm = @import("glm_cuda");
const config = @import("config.zig");
const weights = @import("weights.zig");
const fw = @import("forward.zig");
const tp = @import("tp.zig");
const steps = @import("steps.zig");
const dspark_mod = @import("cuda_dspark.zig");
const llada3_spec = @import("cuda_llada3_spec.zig");
const vision_mod = @import("cuda_vision.zig");
const lanes = @import("lanes");

const sampler = glm.sampler;
pub const Sampling = sampler.Sampling;

/// A prompt pass's chunk rows by default (Options.prompt_rows); marks cut chunks anywhere besides.
pub const prompt_rows = 1024;
/// A verify window's most rows: the pending token and up to 15 drafts (forward.window_rows).
pub const window_rows = fw.window_rows;
/// A shared verify's most rows and streams.
pub const shared_rows = 64;
pub const max_shared = 8;
/// Native window ceiling (Ling-3.3-flash: 1M; checkpoint max_position_embeddings also bounds open).
pub const native_window = 1_048_576;

pub const Options = struct {
    capacity: usize, // tokens a sequence holds
    context: ?usize = null, // requested context checked against max_position_embeddings before load when set
    prompt_rows: usize = prompt_rows, // rows a prompt chunk takes at most
    layers: ?[]const u32 = null, // a thin model's backbone layers, ascending (checks on a real checkpoint); null: all
    group: ?*const cuda.tp_group.Group = null, // TP=2: the ranks' group (this rank's share loads, blocks reduce)
    prompt_logits: usize = 1, // rows the prompt pass's logits hold: the last row's is all it reads (checks: more)
    drafter: ?[]const u8 = null, // optional LingV3ForCausalLMDSparkMLA draft checkpoint directory
    vision: ?vision_mod.Limits = null, // optional --vision image token/count limits
};

/// Rank 0's word on its request (cancelled or not), asked before each chunk.
pub const Cancel = struct { ptr: ?*anyopaque, check: *const fn (?*anyopaque) bool };
/// One stream's window of a shared verify: its slot, its ids, optional grammar mask pointer, and its drawn tokens.
pub const Part = struct { slot: u32, ids: []const u32, out: []u32, bits: u64 = 0 };
/// A kept prompt state as the prompt cache holds it: its id and position.
pub const Kept = struct { id: u64, at: u32 };
/// Where a prompt pass resumes: kept state `id` at `at`.
pub const Resume = struct { id: u64, at: usize };
/// The pass's marks: it cuts a chunk at each and calls `call` standing there.
pub const Marks = struct { at: []const u32, ctx: *anyopaque, call: *const fn (ctx: *anyopaque, at: u32) void };
/// One chunk's outcome: where the pass stands, and the first token once the prompt is done.
pub const Step = struct { at: usize, first: ?u32 };

/// A stream's sequence: the layers' caches, optional DSpark KV ring, last prompt logits, and its sampling rule.
pub const Seq = struct {
    st: fw.State,
    ds: ?dspark_mod.SeqState = null,
    prompt_logits: cuda.DeviceBuffer, // last prefill row [vocab] bf16, for masked first-token redraws
    sampling: ?Sampling = null, // null: greedy
};

const kept = @import("kept.zig");
const Snap = kept.Snap;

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
    graphs: ?*steps.Graphs = null, // one sequence's verify windows as CUDA graphs
    dspark: ?*dspark_mod.Drafter = null, // optional external Ling-3.3 DSpark drafter (TP=1 or TP=2)
    self_spec: ?*llada3_spec.SelfSpec = null, // native LLaDA3 self-spec block diffusion drafter
    images: ?*vision_mod.Images = null, // optional CUDA vision tower + per-slot image rows/M-RoPE

    /// The checkpoint at `dir` in its own format.
    pub fn init(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, ctx: *const cuda.Context, dir: []const u8, o: Options) !*Engine {
        if (o.prompt_rows == 0 or o.capacity < window_rows + 2) return error.BadOptions;
        var why: config.Why = .{};
        const parsed = weights.readConfig(gpa, io, dir, &why) catch |err| {
            std.log.err("{s}: {s}", .{ dir, why.text() });
            return err;
        };
        if (o.context) |req| if (req > parsed.max_position_embeddings) return error.LingContext;
        var opened = weights.openModel(gpa, io, dir, parsed, &why) catch |err| {
            if (why.text().len > 0) std.log.err("{s}: {s}", .{ dir, why.text() });
            return err;
        };
        defer opened.ck.close();
        const c = opened.c;
        if (c.mtp > 0 and o.drafter == null) std.log.info("{s}: the MTP layer is not loaded: drafts come from the prompt's own text only", .{dir});
        const e = try gpa.create(Engine);
        errdefer gpa.destroy(e);
        e.* = .{ .gpa = gpa, .d = d, .c = c, .m = undefined, .stream = undefined, .w = undefined, .main = undefined, .g = undefined, .att = undefined, .bp = undefined, .bd = undefined, .bs = undefined, .smp = undefined, .pairs = undefined, .capacity = o.capacity, .chunk = o.prompt_rows };
        e.m = try fw.Modules.load(d, ctx);
        errdefer e.m.deinit();
        e.stream = try cuda.Stream.init(d, false);
        errdefer e.stream.deinit();
        const layers = try backbone(gpa, &c, o.layers);
        defer gpa.free(layers);
        var pack = try cuda.modelopt.Packer.load(d);
        defer pack.unload();
        const g = o.group;
        const rank: u32 = if (g) |x| @intCast(x.rank) else 0;
        const world: u32 = if (g) |x| @intCast(x.world) else 1;
        e.w = try weights.load(gpa, d, e.stream, &pack, &opened.ck, c, layers, .{ .rank = rank, .world = world });
        errdefer e.w.drop(weights.drains(e.stream)); // leaked on a failed drain: a queued launch may read them
        e.main = e.w;
        e.g = try fw.Graph.init(gpa, d, &e.m, e.stream, &e.main);
        errdefer e.g.drop(weights.drains(e.stream)); // as e.w
        e.g.tp = o.group;
        e.att = try fw.Att.init(d, &e.w, &.{ o.prompt_rows, window_rows, shared_rows }, o.capacity);
        errdefer e.att.deinit();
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
        if (o.drafter) |ddir| {
            e.dspark = try dspark_mod.Drafter.init(gpa, io, d, e.stream, &e.m, &pack, ddir, &c, e.w.head, o.group, @max(o.prompt_rows, shared_rows));
        }
        errdefer if (e.dspark) |ds| ds.deinit();
        if (e.dspark == null and llada3_spec.SelfSpec.hasWeights(&e.w)) {
            e.self_spec = try llada3_spec.SelfSpec.init(gpa, d, e.stream, &e.m, &pack, &opened.ck, &e.w);
        }
        errdefer if (e.self_spec) |ss| ss.deinit();
        if (o.vision) |vl| {
            e.images = try vision_mod.Images.init(gpa, io, d, e.stream, dir, &c, vl, o.prompt_rows, o.capacity, rank == 0);
        }
        errdefer if (e.images) |v| v.deinit();
        errdefer {
            for (0..e.seqs.items.len) |i| e.dropSeq(i);
            e.seqs.deinit(gpa);
        }
        // GLM's terminal drain, run before the cleanups above: the stream drains, or the process ends
        errdefer cuda.completion.drain(d, e.stream, "a failed Ling engine open did not drain");
        try e.bind(0);
        e.graphs = try steps.Graphs.create(gpa, d);
        errdefer if (e.graphs) |gr| gr.destroy();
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
        if (e.images) |v| v.deinit();
        if (e.self_spec) |ss| ss.deinit();
        if (e.dspark) |ds| ds.deinit();
        e.pairs.free();
        e.smp.deinit();
        e.bs.deinit();
        e.bd.deinit();
        e.bp.deinit();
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
            var st = try fw.State.init(e.gpa, e.d, &e.g, e.capacity);
            errdefer st.deinit();
            var prompt_logits = try cuda.DeviceBuffer.alloc(e.d, e.c.vocab * 2);
            errdefer prompt_logits.free();
            const ds: ?dspark_mod.SeqState = if (e.dspark) |d| try dspark_mod.SeqState.init(e.d, &d.c) else null;
            q.* = .{ .st = st, .ds = ds, .prompt_logits = prompt_logits };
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

    /// Frees slot `slot`'s sequence (slot 0 stays) and binds slot 0.
    pub fn release(e: *Engine, slot: u32) void {
        e.sendOn(slot, .{ .kind = @backingInt(tp.Kind.release) }, &.{}) catch |err| std.log.err("release step to the other ranks: {s}", .{@errorName(err)});
        if (e.images) |v| v.releaseSlot(slot);
        if (slot != 0) e.free(slot);
        e.cur = e.seqs.items[0].?;
        e.slot = 0;
    }

    fn free(e: *Engine, slot: usize) void {
        if (e.seqs.items[slot] == null) return;
        cuda.completion.drain(e.d, e.stream, "a Ling sequence release did not drain");
        e.dropSeq(slot);
    }

    /// Slot `slot`'s sequence gone, its arena freed (the stream has drained).
    pub fn dropSeq(e: *Engine, slot: usize) void {
        const q = e.seqs.items[slot] orelse return;
        if (q.ds) |*ds| ds.deinit();
        q.prompt_logits.free();
        q.st.deinit();
        e.gpa.destroy(q);
        e.seqs.items[slot] = null;
    }

    /// Bytes one more stream's sequence takes: its arena, saved prompt logits, plus optional DSpark and vision.
    pub fn seqBytes(e: *const Engine) u64 {
        const q = e.seqs.items[0].?;
        return q.st.arena.buf.len + q.prompt_logits.len + (if (q.ds) |d| d.arena.len else 0) + (if (e.images) |v| v.streamBytes() else 0);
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
        if (e.images) |v| v.clearSlot(e.slot);
        if (e.cur.ds) |*ds| ds.reset();
        try e.cur.st.reset(e.stream);
    }

    fn mropeOf(e: *const Engine, st: *const fw.State) dspark_mod.Mrope {
        return .{ .pos3 = st.mrope_pos3, .frame_end = st.mrope_frame_end, .delta = st.mrope_delta, .hw_n = e.c.mrope_section[1] + e.c.mrope_section[2] };
    }

    /// Rank 0: encode request images, apply 3D M-RoPE metadata, and broadcast rows + pos3 at TP=2.
    pub fn encodeImages(e: *Engine, imgs: []const lanes.stream.Image, prompt_len: usize, from: usize) !void {
        if (imgs.len == 0) return;
        const v = e.images orelse return error.NoVision;
        if (e.lead) try e.idle(); // avoid NCCL wait timeout while rank 0 runs vision tower
        try v.begin(e.slot, imgs, prompt_len, from);
        const meta = v.slotMeta(e.slot);
        e.cur.st.mrope_pos3 = meta.pos3_ptr;
        e.cur.st.mrope_frame_end = meta.frame_end;
        e.cur.st.mrope_delta = meta.delta;
        if (e.lead) {
            const spans = v.slotSpans(e.slot);
            const words = try e.gpa.alloc(u32, spans.len * 3);
            defer e.gpa.free(words);
            for (spans, 0..) |sp, i| {
                words[i * 3] = sp.at;
                words[i * 3 + 1] = sp.n;
                words[i * 3 + 2] = sp.row;
            }
            try e.send(.vision, .{ .kind = 0, .depth = @intCast(meta.frame_end), .a = @bitCast(@as(i64, meta.delta)), .seed = @intCast(meta.row_count) }, words);
            try e.link.?.rows(meta.rows_ptr, meta.row_count * v.out_hidden * 2);
            if (meta.frame_end > 0) try e.link.?.rows(meta.pos3_ptr, meta.frame_end * 3 * 4);
        }
    }

    /// Rank 1 follower: receive vision spans + broadcast feature rows and 3D M-RoPE pos3.
    pub fn takeImages(e: *Engine, words: []const u32, frame_end: usize, delta: i32, row_count: usize) !void {
        const v = e.images orelse return error.NoVision;
        try v.take(e.slot, words, frame_end, delta, row_count);
        const meta = v.slotMeta(e.slot);
        try e.link.?.rows(meta.rows_ptr, meta.row_count * v.out_hidden * 2);
        if (meta.frame_end > 0) try e.link.?.rows(meta.pos3_ptr, meta.frame_end * 3 * 4);
        e.cur.st.mrope_pos3 = meta.pos3_ptr;
        e.cur.st.mrope_frame_end = meta.frame_end;
        e.cur.st.mrope_delta = meta.delta;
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
        const ids = part;
        const rows = stop - at;
        var f = e.forward(&e.bp);
        if (e.dspark) |ds| f.taps = .{ .layers = ds.c.tapIds(), .dst = ds.tap_buf };
        steps.eager(e.graphs, rows, true); // the prompt path's scratch may move: graphs are captured again after it
        const seg = [_]fw.Seg{.{ .st = &e.cur.st, .row0 = 0, .rows = rows }};
        try f.embed(@ptrCast(ids[0..rows]));
        if (e.images) |v| try v.splice(f.ops(), e.slot, at, rows, e.bp.x);
        try f.stack(&seg);
        try f.final(rows);
        var first: ?u32 = null;
        if (stop == len) {
            try f.logitsOf(rows - 1, 1);
            try e.copy(e.cur.prompt_logits.ptr, e.bp.logits, e.c.vocab * 2);
            var t: [1]u32 = undefined;
            try e.draw(e.bp.logits, 1, len, &t);
            first = t[0];
        }
        try f.commit(&e.cur.st, rows);
        if (e.dspark) |ds| try ds.absorb(&e.cur.ds.?, ds.tap_buf, at, rows, e.mropeOf(&e.cur.st));
        return .{ .at = stop, .first = first };
    }

    /// First token redrawn from the saved final prompt logits row under grammar bitmask `bits`.
    pub fn redrawFirst(e: *Engine, len: usize, bits: u64) !u32 {
        var t: [1]u32 = .{0};
        try e.drawMasked(e.cur.prompt_logits.ptr, 1, len, bits, &t);
        return t[0];
    }

    /// Verify window: `ids` (pending token, then drafts) at committed pos; `out[r]` drawn at pos + 1 + r.
    pub fn verify(e: *Engine, ids: []const u32, out: []u32) !void {
        return e.verifyMasked(ids, 0, out);
    }

    /// Verify window with optional per-row grammar bitmask `bits` (0 for unmasked).
    pub fn verifyMasked(e: *Engine, ids: []const u32, bits: u64, out: []u32) !void {
        if (ids.len == 0 or ids.len > window_rows) return error.WindowTooWide;
        try e.send(.verify, .{ .kind = 0 }, ids);
        var f = e.forward(&e.bd);
        if (e.dspark) |ds| f.taps = .{ .layers = ds.c.tapIds(), .dst = e.cur.ds.?.win_taps };
        const at = e.cur.st.pos;
        try steps.run(e.graphs, f, &.{.{ .st = &e.cur.st, .row0 = 0, .rows = ids.len }}, @ptrCast(ids));
        try e.drawMasked(e.bd.logits, ids.len, at + 1, bits, out);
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
        var f = e.forward(&e.bs);
        if (e.dspark) |ds| f.taps = .{ .layers = ds.c.tapIds(), .dst = ds.tap_buf };
        try steps.shared(e.graphs, f, segs[0..parts.len], @ptrCast(ids[0..rows]));
        if (e.dspark) |ds| {
            const row_b = @as(usize, ds.c.tapWidth()) * 2;
            for (parts, segs[0..parts.len]) |p, sg| {
                const q = e.seqs.items[p.slot].?;
                try e.copy(q.ds.?.win_taps, ds.tap_buf + sg.row0 * row_b, sg.rows * row_b);
            }
        }
        for (parts, segs[0..parts.len]) |p, sg| {
            try e.bind(p.slot);
            try e.drawMasked(e.bs.logits + sg.row0 * e.c.vocab * 2, sg.rows, sg.st.pos + 1, p.bits, p.out);
        }
    }

    /// The last window's first `n` rows committed (the KDA states replayed when fewer than it ran).
    pub fn keep(e: *Engine, n: usize) !void {
        try e.send(.keep, .{ .kind = 0, .a = n }, &.{});
        const old_pos = e.cur.st.pos;
        try e.forward(&e.bd).commit(&e.cur.st, n);
        if (e.dspark) |ds| try ds.absorb(&e.cur.ds.?, e.cur.ds.?.win_taps, old_pos, n, e.mropeOf(&e.cur.st));
    }

    /// True when native LLaDA3 self-spec block diffusion drafting is ready.
    pub fn hasLlada3SelfSpec(e: *const Engine) bool {
        return e.self_spec != null and llada3_spec.SelfSpec.hasWeights(&e.w);
    }

    /// Propose `depth` LLaDA3 self-spec draft tokens on the bound sequence from `pending` anchor token.
    pub fn draftLlada3(e: *Engine, pending: u32, depth: usize, out_drafts: []u32) !void {
        const ss = e.self_spec orelse return error.NoDraftHead;
        if (e.lead) try e.send(.draft, .{ .kind = 0, .flags = 0, .depth = @intCast(depth), .a = e.cur.st.pos, .seed = pending }, &.{});
        try ss.draft(e.forward(&e.bd), &e.cur.st, pending, depth, out_drafts);
    }

    /// Propose `depth` DSpark draft tokens on the bound sequence at `anchor` with `pending` token.
    pub fn draft(e: *Engine, pending: u32, anchor: usize, depth: usize, out_drafts: []u32, out_confs: ?[]f32, dump_logits: ?[]u16) !void {
        return e.draftEx(pending, anchor, depth, out_drafts, out_confs, dump_logits, dump_logits != null);
    }

    /// Propose with explicit TP-symmetric base_logits gather flag (used by tp.follow when rank 0 dumps logits).
    pub fn draftEx(e: *Engine, pending: u32, anchor: usize, depth: usize, out_drafts: []u32, out_confs: ?[]f32, dump_logits: ?[]u16, gather_logits: bool) !void {
        const ds = e.dspark orelse return error.NoDraftHead;
        const head_w = e.w.head orelse return error.TiedHeadNotBuilt;
        if (e.lead) try e.send(.draft, .{ .kind = 0, .flags = @intFromBool(gather_logits), .depth = @intCast(depth), .a = anchor, .seed = pending }, &.{});
        try ds.propose(&e.cur.ds.?, e.w.embed, head_w, pending, anchor, depth, out_drafts, out_confs, dump_logits, gather_logits, e.mropeOf(&e.cur.st));
    }

    /// `rows` logits rows -> the tokens at positions first, first + 1, ...
    pub fn draw(e: *Engine, logits: u64, rows: usize, first: u64, out: []u32) !void {
        if (e.cur.sampling) |s| {
            const span = [_]glm.shard.Span{.{ .lo = 0, .hi = e.c.vocab }};
            return e.smp.draw(e.stream, .local, &span, &.{.{ .rank = 0, .logits = logits }}, rows, first, sampler.rule(s), out);
        }
        return e.drawGreedy(logits, rows, out);
    }

    /// `rows` logits rows under optional per-row grammar bitmask `bits` (0 keeps the unmasked draw path).
    pub fn drawMasked(e: *Engine, logits: u64, rows: usize, first: u64, bits: u64, out: []u32) !void {
        if (bits == 0) return e.draw(logits, rows, first, out);
        if (rows == 0 or rows > e.smp.rows or out.len < rows) return error.WindowTooWide;
        const V: usize = e.c.vocab;
        try e.copy(e.smp.full.ptr, logits, rows * V * 2);
        try e.smp.mask(e.stream, rows, bits, (V + 31) / 32);
        if (e.cur.sampling) |s| return e.smp.drawFull(e.stream, rows, first, sampler.rule(s), out);
        return e.drawGreedy(e.smp.full.ptr, rows, out);
    }

    fn drawGreedy(e: *Engine, logits: u64, rows: usize, out: []u32) !void {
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

    /// Bytes a state kept at `at` takes: KDA part, MLA rows, CSA caches, and optional DSpark ring.
    pub fn stateBytes(e: *const Engine, at: usize) u64 {
        return kept.bytes(e, &e.cur.st, at);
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
        return e.snaps.contains(id);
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
