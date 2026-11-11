//! TP over processes until #552: rank 0's Leader sends each step (header, ids, slot) first; other ranks `follow` it.
const std = @import("std");
const cuda = @import("cuda");
const cuda_pdl = @import("cuda_pdl.zig");
const engine = @import("cuda_engine.zig");
const fw = @import("cuda_forward.zig");
const prompt_solo = @import("cuda_prompt_solo.zig");
const prompt_cuts = @import("cuda_prompt_cuts.zig");
const images_mod = @import("cuda_images.zig");
const vcfg = @import("vision_config.zig");
const sampler = @import("cuda_sampler.zig");
const prompt_wire = @import("cuda_prompt_wire.zig");
const dflash = @import("dflash.zig");
const pages_mod = @import("cuda_pages.zig");
const sparse = @import("cuda_sparse.zig");
const prompt_pair = @import("cuda_prompt_pair.zig");
const Engine = engine.Engine;
const repetition = @import("cuda_repetition.zig");
const processor_wire = @import("cuda_processor_wire.zig");
pub const Kind = enum(u32) { begin = 1, prefill, verify, keep, draft, end, drop, release, chunk, shared, image, block, many, redraw, idle, snapshots, pool, form, cuts, processor, disk, draft_shared };
pub const draft_shared_words = @import("cuda_mtp_wire.zig").words;
/// One step as it crosses: 64 bytes, then `n` u32 ids.
pub const Header = extern struct {
    kind: u32,
    n: u32 = 0, // ids that follow
    depth: u32 = 0, // draft: drafts to chain; chunk: where it starts; shared: its parts; begin: the stream's owner class
    flags: u32 = 0, // pool: TF_GLM_KV_SPLIT; begin: sampled; draft: from the prompt (1), chances (2); prefill, chunk: prompt_logprobs (1); chunk: indexer rows split (2), a capped step's rows (from bit 2); verify, shared: whole rows; snapshots: pages shared
    a: u64 = 0, // begin: the prompt cache's pages first in its table; keep: rows; prefill, chunk: the kept state it resumes (0: none); redraw: the prompt's length; form: a bit a window's rows
    seed: u64 = 0, // begin: the sampling seed; prefill, chunk: the kept state's position
    temperature: f64 = 0,
    top_p: f64 = 0,
    min_p: f64 = 0,
    top_k: u32 = 0, // begin: top_k; chunk: the prompt's length
    slot: u32 = 0, // the stream's sequence the step runs on (Engine.bind)
    comptime {
        std.debug.assert(@sizeOf(Header) == 64);
    }
};
/// tf_glm_put_words' argument: a step's header (16 words) and up to `put_ids` ids.
pub const Words = extern struct { w: [96]u32 };
/// Ids the first broadcast of a step carries beside its header: a window's, or a block's reqs, in one message.
const inline_ids = 48;
const first_bytes = 64 + inline_ids * 4;
pub const put_ids = 96 - 16;
/// The most ids one step carries (a prompt at the engine's capacity).
pub const Link = struct {
    d: *const cuda.Driver,
    lib: *const cuda.nccl.Library,
    comm: cuda.nccl.Comm,
    stream: cuda.Stream,
    buf: cuda.DeviceBuffer, // header, then ids
    ids: []u32, // host copy of the last step's ids
    gpa: std.mem.Allocator,
    wait: bool, // TF_GLM_LINK_WAIT=1: every step uploaded and waited for, as before the put
    waiter: cuda.host_wait.Waiter = .{}, // TF_CUDA_HOST_WFE: the step broadcast's parked wait
    asleep: bool = false, // rank 0: the other ranks sleep on their lines (cuda.tp_watch) until its next step
    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, lib: *const cuda.nccl.Library, comm: cuda.nccl.Comm, stream: cuda.Stream, asked_ids: usize) !Link {
        const max_ids = @max(asked_ids, prompt_wire.words);
        const buf = try cuda.DeviceBuffer.alloc(d, 64 + max_ids * 4);
        errdefer {
            var owned = buf;
            owned.free();
        }
        const wait = try @import("sys").environment.read(bool, "TF_GLM_LINK_WAIT", false);
        return .{ .d = d, .lib = lib, .comm = comm, .stream = stream, .buf = buf, .ids = try gpa.alloc(u32, max_ids), .gpa = gpa, .wait = wait };
    }
    /// Rank 0, before it serves: whether the other ranks begin asleep; at TP its kept states' disk steps cross here.
    pub fn lead(l: *Link, asleep: bool, world: usize) void {
        l.asleep = asleep;
        if (world > 1) @import("cuda_disk_ranks.zig").link = l;
    }
    pub fn deinit(l: *Link) void {
        if (@import("cuda_disk_ranks.zig").link == l) @import("cuda_disk_ranks.zig").link = null;
        l.gpa.free(l.ids);
        l.buf.free();
        l.waiter.deinit();
    }
    fn bcast(l: *Link, bytes: usize) !void {
        try l.post(bytes);
        try l.waiter.synchronize(l.stream);
    }
    fn post(l: *Link, bytes: usize) !void {
        try l.lib.check(l.lib.api.ncclBroadcast(l.buf.ptr, l.buf.ptr, bytes, .u8, 0, l.comm, l.stream.handle), "ncclBroadcast");
    }
    /// Rank 0: the step and ids to every rank; up to `put_ids` ids go by `put` unwaited, longer ones upload and wait.
    pub fn send(l: *Link, put: cuda.Function, h: Header, ids: []const u32) !void {
        if (ids.len > l.ids.len) return error.TooManyIds;
        var hh = h;
        hh.n = @intCast(ids.len);
        if (!l.wait and ids.len <= put_ids) {
            var w: Words = undefined;
            @memcpy(w.w[0..16], std.mem.bytesAsSlice(u32, std.mem.asBytes(&hh)));
            @memcpy(w.w[16..][0..ids.len], ids);
            var a: cuda.Args = .{};
            a.add(l.buf.ptr);
            a.add(@as(u32, @intCast(16 + ids.len)));
            a.add(w);
            try cuda_pdl.launch(put, .{ .grid = .{ .x = 1 }, .block = .{ .x = 128 } }, l.stream, &a);
            try l.post(first_bytes);
            if (ids.len > inline_ids) try l.post(64 + ids.len * 4);
            return;
        }
        try l.buf.uploadAsync(0, std.mem.asBytes(&hh), l.stream.handle);
        if (ids.len > 0 and ids.len <= inline_ids) try l.buf.uploadAsync(64, std.mem.sliceAsBytes(ids), l.stream.handle);
        try l.bcast(first_bytes);
        if (ids.len > inline_ids) {
            try l.buf.uploadAsync(64, std.mem.sliceAsBytes(ids), l.stream.handle);
            try l.bcast(64 + ids.len * 4);
        }
    }
    /// `bytes` at `ptr` from rank 0 into every rank's `ptr` (image rows: the follower's buffer is the same size).
    pub fn rows(l: *Link, ptr: u64, bytes: usize) !void {
        if (bytes == 0) return;
        try l.lib.check(l.lib.api.ncclBroadcast(ptr, ptr, bytes, .u8, 0, l.comm, l.stream.handle), "ncclBroadcast");
    }
    /// `bytes` after the header from rank `root` into every rank's buffer (a disk step's take: cuda_disk_ranks).
    pub fn from(l: *Link, root: u32, bytes: usize) !void {
        if (bytes == 0) return;
        if (64 + bytes > l.buf.len) return error.TooManyIds;
        try l.lib.check(l.lib.api.ncclBroadcast(l.buf.ptr + 64, l.buf.ptr + 64, bytes, .u8, @intCast(root), l.comm, l.stream.handle), "ncclBroadcast");
        try l.stream.synchronize();
    }
    /// Other ranks: the next step and its ids (valid until the next receive).
    pub fn receive(l: *Link) !struct { h: Header, ids: []const u32 } {
        try l.bcast(first_bytes);
        var first: [first_bytes]u8 align(8) = undefined;
        try l.buf.download(0, &first);
        const h = std.mem.bytesAsValue(Header, first[0..@sizeOf(Header)]).*;
        if (h.n > l.ids.len) return error.TooManyIds;
        if (h.n > inline_ids) {
            try l.bcast(64 + h.n * 4);
            try l.buf.download(64, std.mem.sliceAsBytes(l.ids[0..h.n]));
        } else if (h.n > 0) {
            @memcpy(l.ids[0..h.n], std.mem.bytesAsSlice(u32, first[64..][0 .. h.n * 4]));
        }
        return .{ .h = h, .ids = l.ids[0..h.n] };
    }
};
/// A prompt step's outcome (Leader.chunk): the first token once it ends the prompt, and the rows it took.
pub const Chunk = struct { first: ?u32, rows: usize };
/// Rank 0's engine: every step goes to the other ranks first.
pub const Leader = struct {
    e: *Engine,
    link: *Link,
    /// Versioned descriptors and readiness precede masks; an empty table clears an earlier active operation.
    pub fn processors(x: Leader, stage: *const repetition.Stage) !void {
        const descriptors = stage.descriptors();
        if (descriptors.len == 0 and x.e.processor_rows.table.len == 0) return;
        var table: repetition.Table = .{};
        try table.set(descriptors, x.e.c.vocab, stage.words, x.e.seqs.items.len, x.e.capacity);
        if (descriptors.len != 0 and stage.masks.items.len != descriptors.len * stage.words) return error.BadProcessorTable;
        var words: [repetition.max_rows * 4]u32 = undefined;
        for (descriptors, 0..) |r, i| {
            words[4 * i] = r.slot;
            words[4 * i + 1] = r.position;
            words[4 * i + 2] = @bitCast(r.factor);
            words[4 * i + 3] = 0;
        }
        if (descriptors.len * 4 > x.link.ids.len) return error.TooManyIds;
        try x.e.prepareProcessors(table, stage.words);
        if (descriptors.len != 0) try x.e.processor_rows.masks.?.uploadAsync(0, std.mem.sliceAsBytes(stage.masks.items), x.e.stream.handle);
        try x.send(.{ .kind = @backingInt(Kind.processor), .flags = 1, .depth = @intCast(descriptors.len), .a = x.e.c.vocab, .seed = stage.words }, words[0 .. descriptors.len * 4]);
        if (!try processor_wire.vote(x.e, false)) return error.ProcessorRefused;
        if (descriptors.len != 0) try x.link.rows(x.e.processor_rows.masks.?.ptr, descriptors.len * stage.words * 4);
    }
    /// The step on the bound stream's sequence (its slot) to every rank.
    fn send(x: Leader, h: Header, ids: []const u32) !void {
        var hh = h;
        hh.slot = x.e.slot;
        if (x.link.asleep) { // the other ranks wait on their lines, not in NCCL: wake them for this step
            cuda.tp_watch.wake();
            x.link.asleep = false;
        }
        try x.link.send(x.e.m.glue.put_words, hh, ids);
    }
    /// A prompt step's flags: 1 when its rows go through the head (the other ranks join each pass's broadcasts).
    fn rows(x: Leader) u32 {
        return @intFromBool(x.e.prompt_logprobs != null);
    }
    /// No stream is left, or rank 0's tower is about to run: the other ranks sleep on their lines until the next step.
    pub fn idle(x: Leader) !void {
        if (x.link.asleep or !cuda.tp_watch.open()) return;
        try x.send(.{ .kind = @backingInt(Kind.idle) }, &.{});
        x.link.asleep = true;
    }
    /// The stream's sequence for the steps that follow (each step names it, so the other ranks bind it too).
    pub fn bind(x: Leader, slot: u32) !void {
        try x.e.bind(slot);
    }
    /// Frees a stream's sequence on every rank.
    pub fn release(x: Leader, slot: u32) !void {
        try x.flush();
        try x.e.bind(slot);
        try x.send(.{ .kind = @backingInt(Kind.release) }, &.{});
        x.e.release(slot);
    }
    /// States rank 0 dropped since the last step, so the other ranks free theirs (ids that fit one step at a time).
    fn flush(x: Leader) !void {
        const d = &x.e.dropped;
        while (d.items.len > 0) {
            const n = @min(d.items.len, x.link.ids.len);
            try x.send(.{ .kind = @backingInt(Kind.drop) }, d.items[0..n]);
            d.replaceRangeAssumeCapacity(0, n, &.{});
        }
    }

    pub fn begin(x: Leader, s: ?sampler.Sampling) !void {
        return x.beginOn(s, &.{}, 0);
    }

    /// `begin` on a paged sequence: its page ids (rank 0's lease, the cache's `kept` first) go to every rank's table.
    pub fn beginOn(x: Leader, s: ?sampler.Sampling, pages: []const u32, kept: usize) !void {
        try x.flush();
        const c = sampler.check(s);
        var h: Header = .{ .kind = @backingInt(Kind.begin), .a = kept };
        if (pages.len > 0) if (x.e.pages) |p| { // TF_GLM_KV_SPLIT: the owner class every id is of (0 otherwise)
            h.depth = p.leases[x.e.slot].owner;
        };
        if (c) |v| {
            h.flags = 1;
            h.seed = v.seed;
            h.temperature = v.temperature;
            h.top_p = v.top_p;
            h.min_p = v.min_p;
            h.top_k = v.top_k;
        }
        try x.send(h, pages);
        try x.e.begin(c);
    }

    /// Every rank's prompt cache at rank 0's budget (snapshots.agree), its states past the pool's pages as rank 0's.
    pub fn snapshots(x: Leader, budget: u64) !void {
        try x.send(.{ .kind = @backingInt(Kind.snapshots), .a = budget, .flags = @intFromBool(x.e.share_pages) }, &.{});
        try @import("cuda_snapshots.zig").agree(x.e, budget);
    }

    /// The other ranks make rank 0's pool: `streams` paged sequences and `pages` pages, each page's bytes checked.
    pub fn pool(x: Leader, streams: u32, pages: usize, page_bytes: u64) !void {
        try x.send(.{ .kind = @backingInt(Kind.pool), .depth = streams, .a = pages, .seed = page_bytes, .flags = @intFromBool(x.e.settings.kv_split) }, &.{});
    }

    /// Rank 0's tower encodes the bound slot's images past `from` with the other ranks asleep (#3614), then their rows.
    pub fn encode(x: Leader, v: *images_mod.Images, list: []const @import("lanes").stream.Image, from: usize) !void {
        try x.idle(); // a net plugin may time out an NCCL wait as long as the pass: they wait on their lines instead
        try v.begin(x.e.slot, list, from); // a refusal leaves every rank as it was, asleep until rank 0's next step
        try x.images(v);
    }

    /// The prompt pass's image rows (rank 0 encoded them for the bound slot) to every rank: spans, then the rows.
    pub fn images(x: Leader, v: *const images_mod.Images) !void {
        try x.flush();
        const words = try spanWords(v.gpa, v.spans.items, x.link.ids.len);
        defer v.gpa.free(words);
        try x.send(.{ .kind = @backingInt(Kind.image) }, words);
        try x.link.rows(v.rows.ptr, v.rowCount() * vcfg.out_hidden * 2);
    }

    /// `cancel` (rank 0's), asked before each chunk, decides for every rank; `from` every rank holds; `marks` rank 0's.
    pub fn prefill(x: Leader, ids: []const u32, from: ?engine.Resume, cancel: ?engine.Cancel, marks: ?engine.Marks) !u32 {
        try x.flush();
        try x.send(.{ .kind = @backingInt(Kind.prefill), .flags = x.rows(), .a = if (from) |r| r.id else 0, .seed = if (from) |r| r.at else 0 }, ids);
        return x.e.prefill(ids, from, cancel, marks);
    }

    /// The bound sequence's request chunk starts (TF_GLM_REQUEST_STARTS) to every rank, before its first prompt step.
    pub fn cuts(x: Leader, starts: []const u32) !void {
        try prompt_cuts.set(x.e.gpa, &x.e.cur.cuts, starts); // a refusal here leaves every rank as it was
        try x.flush();
        try x.send(.{ .kind = @backingInt(Kind.cuts) }, starts);
    }

    /// One prompt step on every rank (Engine.prefillChunk): to the next cut, or two if `alone` and solo or pair allow.
    pub fn chunk(x: Leader, ids: []const u32, start: usize, alone: bool, from: ?engine.Resume, cancel: ?engine.Cancel, marks: ?engine.Marks) !Chunk {
        return x.chunkCapped(ids, start, alone, from, cancel, marks, 0);
    }

    /// chunk under the lane host's `max_rows` (0: none): full GLM-5.3 cuts inside the cold chunk (cuda_prompt_cuts).
    pub fn chunkCapped(x: Leader, ids: []const u32, start: usize, alone: bool, from: ?engine.Resume, cancel: ?engine.Cancel, marks: ?engine.Marks, max_rows: u32) !Chunk {
        if (start >= ids.len) return error.BadChunk;
        try x.flush();
        const starts = x.e.cur.cuts.items;
        const capped = x.e.c.dsa and (max_rows != 0 or !prompt_cuts.coldCut(ids.len, starts, start)); // or a capped pass's rest
        const wide = !capped and alone and (prompt_solo.at(x.e, start, ids.len, from, marks) or prompt_pair.pairedAt(x.e, start, ids.len, from, marks));
        const n = if (capped) prompt_cuts.cappedEnd(ids.len, starts, start, max_rows) - start else prompt_cuts.leaderRows(ids.len, starts, start, wide);
        const cap: u32 = if (capped) @intCast(n) else 0;
        const part = ids[start..@min(ids.len, start + n + 1)];
        const split = sparse.splitAt(start, x.e.settings.index_split, x.e.share.world); // a paired step's chunks share it
        try x.send(.{ .kind = @backingInt(Kind.chunk), .flags = x.rows() | @as(u32, @intFromBool(split)) << 1 | cap << 2, .a = if (from) |r| r.id else 0, .seed = if (from) |r| r.at else 0, .depth = @intCast(start), .top_k = @intCast(ids.len) }, part);
        x.e.index_split = split;
        x.e.cap_rows = cap;
        const first = try x.e.prefillChunk(part, start, ids.len, from, cancel, marks);
        return .{ .first = first, .rows = @min(ids.len - start, n) };
    }

    /// `bits`: the rows' grammar words (structured output, with Engine.structured), else 0.
    pub fn verify(x: Leader, ids: []const u32, out: []u32, bits: u64) !void {
        try x.flush();
        try x.send(.{ .kind = @backingInt(Kind.verify), .flags = @intFromBool(x.e.structured) }, ids);
        try x.e.verify(ids, out, bits);
    }

    /// Several streams' windows in one forward on every rank (Engine.verifyShared): parts' slots and rows, then ids.
    pub fn verifyShared(x: Leader, parts: []const engine.Part) !void {
        if (parts.len == 0 or parts.len > engine.max_shared) return error.WindowTooWide;
        try x.flush();
        var buf: [2 * engine.max_shared + engine.shared_rows]u32 = undefined;
        var n: usize = 2 * parts.len;
        for (parts, 0..) |p, i| {
            if (n + p.ids.len > buf.len) return error.WindowTooWide;
            buf[2 * i] = p.slot;
            buf[2 * i + 1] = @intCast(p.ids.len);
            @memcpy(buf[n..][0..p.ids.len], p.ids);
            n += p.ids.len;
        }
        try x.send(.{ .kind = @backingInt(Kind.shared), .flags = @intFromBool(x.e.structured), .depth = @intCast(parts.len) }, buf[0..n]);
        try x.e.verifyShared(parts);
    }

    pub fn prefillMany(x: Leader, parts: []const engine.Prompt, firsts: []u32) !void {
        var buf: [prompt_wire.words]u32 = undefined;
        const ids = try prompt_wire.encode(parts, x.e.capacity, &buf);
        try x.flush();
        try x.send(.{ .kind = @backingInt(Kind.many), .depth = @intCast(parts.len) }, ids);
        try x.e.prefillMany(parts, firsts);
    }

    pub fn keep(x: Leader, n: usize) !void {
        try x.flush();
        try x.send(.{ .kind = @backingInt(Kind.keep), .a = n }, &.{});
        try x.e.keep(n);
    }

    /// Structured output's first token: every rank gathers the prompt's last row again, rank 0 draws it among `bits`.
    pub fn redraw(x: Leader, len: usize, bits: u64) !u32 {
        try x.flush();
        try x.send(.{ .kind = @backingInt(Kind.redraw), .a = len }, &.{});
        return x.e.redrawFirst(len, bits);
    }

    /// With `chances` every rank picks with its softmax sum, so rank 0 reads each draft's chance (--mtp-confidence).
    pub fn draft(x: Leader, from_prompt: bool, follow_ids: []const u32, depth: usize, out: []u32, chances: ?[]f64) !void {
        try x.flush();
        try x.send(.{ .kind = @backingInt(Kind.draft), .depth = @intCast(depth), .flags = @intFromBool(from_prompt) | @as(u32, @intFromBool(chances != null)) << 1 }, follow_ids);
        try x.e.draft(from_prompt, follow_ids, depth, out, chances);
    }

    /// Several streams' MTP absorbs and chained drafts in one batch on every rank (Engine.draftShared).
    pub fn draftShared(x: Leader, parts: []const engine.DraftPart) !void {
        try @import("cuda_mtp_shared.zig").validate(x.e, parts);
        var buf: [draft_shared_words]u32 = undefined;
        const enc = try encodeDraftShared(parts, &buf);
        try x.flush();
        try x.send(enc.h, enc.ids);
        try x.e.draftShared(parts);
    }

    /// DFlash2's round on every rank (Engine.draftBlock): each stream's slot, kept rows and anchor.
    pub fn block(x: Leader, reqs: []dflash.Req) !void {
        if (reqs.len == 0 or reqs.len > dflash.MAX_S) return error.TooManyStreams;
        try x.flush();
        var buf: [3 * dflash.MAX_S]u32 = undefined;
        for (reqs, 0..) |q, i| buf[3 * i ..][0..3].* = .{ q.slot, @intCast(q.n), q.anchor };
        try x.send(.{ .kind = @backingInt(Kind.block), .depth = @intCast(reqs.len), .flags = @import("dflash_proposals.zig").mask(reqs) }, buf[0 .. 3 * reqs.len]);
        try x.e.draftBlock(reqs);
    }

    /// Every rank's expert forms, bit r - 1 for a window of r rows (the same bits; load timing picks them by width).
    pub fn expertForm(x: Leader, forms: u64) !void {
        try x.send(.{ .kind = @backingInt(Kind.form), .a = forms }, &.{});
        x.e.m.experts.fact = forms;
    }

    /// A kept state's disk step (cuda_disk_ranks): its op and ids to every rank.
    pub fn disk(x: Leader, h: Header, ids: []const u32) !void {
        try x.flush();
        var hh = h;
        hh.kind = @backingInt(Kind.disk);
        try x.send(hh, ids);
    }

    /// The other ranks leave their loops.
    pub fn end(x: Leader) !void {
        try x.send(.{ .kind = @backingInt(Kind.end) }, &.{});
    }
};

/// A prompt step whose rows go through the head (Leader.rows): this rank's columns join each pass's broadcasts.
fn promptRows(h: Header) bool {
    const kind: Kind = @fromBackingInt(@intCast(h.kind));
    return (kind == .prefill or kind == .chunk) and h.flags & 1 != 0;
}

/// A prompt chunk whose indexer rows split across the ranks (Leader.chunk): this rank picks for its block of rows.
fn indexSplit(h: Header) bool {
    const kind: Kind = @fromBackingInt(@intCast(h.kind));
    return kind == .chunk and h.flags & 2 != 0;
}

/// A verify step under a grammar (Engine.structured): this rank's columns join the gather of each draw's whole rows.
fn structuredStep(h: Header) bool {
    const kind: Kind = @fromBackingInt(@intCast(h.kind));
    return (kind == .verify or kind == .shared) and h.flags & 1 != 0;
}

/// A rank other than 0 runs rank 0's steps until it ends; a cancelled prefill is error.Cancelled and the loop goes on.
pub fn follow(e: *Engine, link: *Link) !void {
    var drafts: [engine.max_drafts]u32 = undefined;
    var chances: [engine.max_drafts]f64 = undefined;
    var sampled: [engine.shared_rows]u32 = undefined;
    cuda.tp_watch.sleep(e.io); // rank 0 starts with no stream: its first step wakes this rank
    while (true) {
        const step = try link.receive();
        const h = step.h;
        const kind: Kind = @fromBackingInt(@intCast(h.kind));
        if (kind == .processor) {
            _ = try processor_wire.apply(e, link, h, step.ids);
            continue;
        }
        if (kind != .end and kind != .drop and kind != .shared and kind != .block and kind != .many and kind != .idle and kind != .snapshots and kind != .pool and kind != .form and kind != .disk and kind != .draft_shared) try e.bind(h.slot);
        e.prompt_logprobs = if (promptRows(h)) .{} else null;
        e.structured = structuredStep(h); // rank 0 alone masks them
        switch (kind) {
            .processor => unreachable,
            .begin => {
                if (step.ids.len > 0) try (e.pages orelse return error.BadStep).mapOwned(h.slot, step.ids, std.math.cast(usize, h.a) orelse return error.BadStep, h.depth);
                try e.beginFollowing(if (h.flags & 1 != 0) .{ .seed = h.seed, .temperature = h.temperature, .top_p = h.top_p, .min_p = h.min_p, .top_k = h.top_k } else null);
            },
            .pool => {
                if (e.pages != null) return error.BadStep;
                e.pages = try pages_mod.Pages.followFlagged(e.gpa, e, h.depth, @intCast(h.a), h.seed, h.flags & 1 != 0);
            },
            .cuts => try prompt_cuts.set(e.gpa, &e.cur.cuts, step.ids), // the bound sequence's, before its first prompt step
            .prefill => {
                const ids = try e.gpa.dupe(u32, step.ids);
                defer e.gpa.free(ids);
                const from: ?engine.Resume = if (h.a != 0) .{ .id = h.a, .at = h.seed } else null;
                _ = e.prefill(ids, from, null, null) catch |err| switch (err) {
                    error.Cancelled => {},
                    else => return err,
                };
            },
            .chunk => {
                const ids = try e.gpa.dupe(u32, step.ids);
                defer e.gpa.free(ids);
                const from: ?engine.Resume = if (h.a != 0) .{ .id = h.a, .at = h.seed } else null;
                e.index_split = indexSplit(h);
                e.cap_rows = h.flags >> 2;
                _ = e.prefillChunk(ids, h.depth, h.top_k, from, null, null) catch |err| switch (err) {
                    error.Cancelled => {},
                    else => return err,
                };
            },
            .verify => try e.verify(step.ids, sampled[0..step.ids.len], 0),
            .redraw => _ = try e.redrawFirst(@intCast(h.a), 0),
            .shared => {
                const k = h.depth;
                if (k == 0 or k > engine.max_shared or step.ids.len < 2 * k) return error.BadStep;
                var parts: [engine.max_shared]engine.Part = undefined;
                var outs: [engine.shared_rows]u32 = undefined;
                var at: usize = 2 * k;
                var row: usize = 0;
                for (parts[0..k], 0..) |*p, i| {
                    const n = step.ids[2 * i + 1];
                    if (at + n > step.ids.len or row + n > outs.len) return error.BadStep;
                    p.* = .{ .slot = step.ids[2 * i], .ids = step.ids[at..][0..n], .out = outs[row..][0..n] };
                    at += n;
                    row += n;
                }
                try e.verifyShared(parts[0..k]);
            },
            .many => {
                var parts: [engine.max_together]engine.Prompt = undefined;
                const decoded = try prompt_wire.decode(step.ids, h.depth, e.capacity, &parts);
                var firsts: [engine.max_together]u32 = undefined;
                try e.prefillMany(decoded, &firsts);
            },
            .keep => try e.keep(@intCast(h.a)),
            .form => e.m.experts.fact = h.a,
            .draft => {
                const ids = try e.gpa.dupe(u32, step.ids);
                defer e.gpa.free(ids);
                try e.draft(h.flags & 1 != 0, ids, h.depth, &drafts, if (h.flags & 2 != 0) &chances else null);
            },
            .draft_shared => {
                var parts: [engine.max_shared]engine.DraftPart = undefined;
                var outs: [engine.max_shared][engine.max_drafts]u32 = undefined;
                var part_chances: [engine.max_shared][engine.max_drafts]f64 = undefined;
                var follow_buf: [engine.max_shared * fw.window_rows]u32 = undefined;
                try e.draftShared(try decodeDraftShared(h, step.ids, &parts, &outs, &part_chances, &follow_buf));
            },
            .block => {
                const k = h.depth;
                if (k == 0 or k > dflash.MAX_S or step.ids.len != 3 * k) return error.BadStep;
                var reqs: [dflash.MAX_S]dflash.Req = undefined;
                for (reqs[0..k], 0..) |*q, i| q.* = .{ .slot = step.ids[3 * i], .pos = 0, .n = step.ids[3 * i + 1], .anchor = step.ids[3 * i + 2], .propose = @import("dflash_proposals.zig").enabled(h.flags, i) };
                try e.draftBlock(reqs[0..k]);
            },
            .image => {
                const v = e.images orelse return error.NoVision; // the ranks agreed on --vision (cuda_ranks)
                try v.take(h.slot, step.ids);
                try link.rows(v.rows.ptr, v.rowCount() * vcfg.out_hidden * 2);
            },
            .snapshots => {
                e.share_pages = h.flags & 1 != 0; // TF_KV_SHARE on rank 0: a kept state leaves the shared store's pages out
                try @import("cuda_snapshots.zig").agree(e, h.a);
            },
            .disk => try @import("cuda_disk_ranks.zig").step(e, link, h, step.ids),
            .drop => for (step.ids) |id| e.dropState(id),
            .release => e.release(h.slot),
            .idle => cuda.tp_watch.sleep(e.io),
            .end => return cuda.tp_watch.ended(), // rank 0 ends on purpose: its line closing from here is expected
        }
    }
}

test "a step's header is 64 bytes and keeps its fields" {
    const h: Header = .{ .kind = @backingInt(Kind.draft), .n = 3, .depth = 2, .flags = 1, .a = 7, .seed = 1 << 62, .temperature = 0.6, .top_p = 0.95, .top_k = 20 };
    const bytes = std.mem.asBytes(&h);
    var back: Header = undefined;
    @memcpy(std.mem.asBytes(&back), bytes);
    try std.testing.expectEqual(h, back);
    try std.testing.expectEqual(Kind.draft, @as(Kind, @fromBackingInt(@intCast(back.kind))));
}

// The production image-step serializer, isolated so the host can test the offered video limits.
pub fn spanWords(a: std.mem.Allocator, spans: []const images_mod.Span, max_words: usize) ![]u32 {
    const n = std.math.mul(usize, spans.len, 3) catch return error.TooManyIds;
    if (n > max_words) return error.TooManyIds;
    const words = try a.alloc(u32, n);
    for (spans, 0..) |sp, i| words[3 * i ..][0..3].* = .{ sp.at, sp.n, sp.row };
    return words;
}

pub const encodeDraftShared = @import("cuda_mtp_wire.zig").encodeDraftShared;
pub const decodeDraftShared = @import("cuda_mtp_wire.zig").decodeDraftShared;

test "128 video pairs cross the span serializer and a follower's receiver; one word short is refused" {
    const a = std.testing.allocator;
    var spans: [128]images_mod.Span = undefined;
    for (&spans, 0..) |*sp, i| sp.* = .{ .at = @intCast(i * 2), .n = 1, .row = @intCast(i) };
    const words = try spanWords(a, &spans, 3 * spans.len);
    defer a.free(words);
    var v: images_mod.Images = undefined;
    v.gpa = a;
    v.spans = .empty;
    v.slot = 9;
    defer v.spans.deinit(a);
    v.limits = .{ .image_tokens = 64, .max_images = 8, .video_tokens = 128, .max_frames = 256 };
    v.video_ids = .{ 1, 2, 3 };
    try v.take(9, words);
    try std.testing.expectEqualSlices(images_mod.Span, &spans, v.spans.items);
    try std.testing.expectEqual(@as(u32, 9), v.slot);
    try std.testing.expectEqual(@as(usize, 128), v.rowCount());
    try std.testing.expectError(error.TooManyIds, spanWords(a, &spans, 3 * spans.len - 1));
}

test "a link whose host allocation fails frees its device buffer" {
    const Mock = struct {
        var frees: usize = 0;
        fn alloc(ptr: *cuda.abi.DevicePtr, _: usize) callconv(.c) cuda.abi.Result {
            ptr.* = 4096;
            return 0;
        }
        fn free(_: cuda.abi.DevicePtr) callconv(.c) cuda.abi.Result {
            frees += 1;
            return 0;
        }
    };
    Mock.frees = 0;
    var d: cuda.Driver = undefined;
    d.api.cuMemAlloc_v2 = Mock.alloc;
    d.api.cuMemFree_v2 = Mock.free;
    var lib: cuda.nccl.Library = undefined;
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
    const before = cuda.usage(false).device;
    defer {
        if (Mock.frees == 0) {
            var leaked: cuda.DeviceBuffer = .{ .d = &d, .ptr = 4096, .len = 64 + 128 * 4 };
            leaked.free();
        }
    }
    try std.testing.expectError(error.OutOfMemory, Link.init(failing.allocator(), &d, &lib, null, .{ .d = &d, .handle = null }, 128));
    try std.testing.expectEqual(@as(usize, 1), Mock.frees);
    try std.testing.expectEqual(before, cuda.usage(false).device);
}
test "flag 1 asks for prompt rows on prefill and chunk steps only (begin's is sampling, draft's from the prompt)" {
    try std.testing.expect(promptRows(.{ .kind = @backingInt(Kind.chunk), .flags = 1, .depth = 2048, .top_k = 4000 }));
    try std.testing.expect(promptRows(.{ .kind = @backingInt(Kind.prefill), .flags = 1 }));
    try std.testing.expect(!promptRows(.{ .kind = @backingInt(Kind.chunk), .depth = 2048, .top_k = 4000 }));
    try std.testing.expect(!promptRows(.{ .kind = @backingInt(Kind.begin), .flags = 1, .seed = 7 }));
    try std.testing.expect(!promptRows(.{ .kind = @backingInt(Kind.draft), .flags = 1, .depth = 3 }));
}

test "flag 1 on verify and shared steps draws from whole rows; a prompt step's flag 1 does not" {
    try std.testing.expect(structuredStep(.{ .kind = @backingInt(Kind.verify), .flags = 1, .n = 4 }));
    try std.testing.expect(structuredStep(.{ .kind = @backingInt(Kind.shared), .flags = 1, .depth = 2 }));
    try std.testing.expect(!structuredStep(.{ .kind = @backingInt(Kind.verify), .n = 4 }));
    try std.testing.expect(!structuredStep(.{ .kind = @backingInt(Kind.chunk), .flags = 1, .depth = 2048 }));
    try std.testing.expect(!structuredStep(.{ .kind = @backingInt(Kind.begin), .flags = 1 }));
}

test "flag 2 on a chunk splits its indexer rows across the ranks, beside flag 1's prompt rows; elsewhere it does not" {
    try std.testing.expect(indexSplit(.{ .kind = @backingInt(Kind.chunk), .flags = 2, .depth = 65536, .top_k = 70000 }));
    try std.testing.expect(indexSplit(.{ .kind = @backingInt(Kind.chunk), .flags = 3, .depth = 65536, .top_k = 70000 }));
    try std.testing.expect(promptRows(.{ .kind = @backingInt(Kind.chunk), .flags = 3, .depth = 65536, .top_k = 70000 }));
    try std.testing.expect(!indexSplit(.{ .kind = @backingInt(Kind.chunk), .flags = 1, .depth = 65536, .top_k = 70000 }));
    try std.testing.expect(!indexSplit(.{ .kind = @backingInt(Kind.prefill), .flags = 2 }));
}

// Enough words for every offered frame pair and image, even with a small text context.
pub fn linkCapacity(cap: usize, media: ?images_mod.Limits) !usize {
    const lim = media orelse return cap;
    const frames: usize = (@as(usize, lim.max_frames) + 1) / 2;
    const pairs = std.math.mul(usize, frames, lim.max_videos) catch return error.TooManyImages;
    const spans = std.math.add(usize, pairs, lim.max_images) catch return error.TooManyImages;
    const words = std.math.mul(usize, spans, 3) catch return error.TooManyImages;
    return @max(cap, words);
}
test "a small text context still sizes the link for every offered media span" {
    try std.testing.expectEqual(@as(usize, 792), try linkCapacity(64, .{ .image_tokens = 2048, .max_images = 8, .video_tokens = 4096, .max_videos = 2, .max_frames = 256 }));
}
