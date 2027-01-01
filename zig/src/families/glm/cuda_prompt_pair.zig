//! A prompt step of two chunks in one pass (TF_GLM_PROMPT_PAIR): each chunk's exchanges under the other's sites.
const trace = @import("cuda_prefill_trace.zig");
const std = @import("std");
const cuda = @import("cuda");
const fw = @import("cuda_forward.zig");
const glue = @import("cuda_glue.zig");
const weights = @import("cuda_weights.zig");
const dflash = @import("dflash.zig");
const snapshots = @import("cuda_snapshots.zig");
const engine = @import("cuda_engine.zig");
const Engine = engine.Engine;

/// The fewest rows a paired step's second chunk takes: a shorter one's sites end before the first's exchanges do.
pub const min_rows = fw.prefill_rows / 4;

/// A paired step's second chunk: twins of the prompt buffers, pieces on their side stream, and its first position.
pub const Pair = struct {
    bp: fw.Buffers,
    pieces: fw.Pieces,
    pos: cuda.DeviceBuffer, // an i32: where the second chunk's view of the sequence starts
    steps: u64 = 0, // paired steps so far (glm-pair-check counts them)

    pub fn init(d: *const cuda.Driver, w: *const weights.Weights, bp: *const fw.Buffers, pieces: *const fw.Pieces, capacity: usize, joint: bool, mla_ovn: glue.Mla) !Pair {
        var b = try fw.Buffers.initTwin(d, w, bp, capacity, joint, mla_ovn);
        errdefer b.deinit();
        var p = try fw.Pieces.initTwin(d, pieces);
        errdefer p.deinit();
        return .{ .bp = b, .pieces = p, .pos = try cuda.DeviceBuffer.alloc(d, 4) };
    }

    pub fn deinit(p: *Pair) void {
        p.pos.free();
        p.pieces.deinit();
        p.bp.deinit();
        p.* = undefined;
    }
};

/// Whether an engine makes the pair's twin: TF_GLM_PROMPT_PAIR on, no solo passes, and ranks to hide exchanges from.
pub fn wanted(on: bool, solo: bool, world: usize) bool {
    return on and !solo and world > 1;
}

/// Whether a step at `start` of a `len`-id prompt takes the next chunk too: min_rows or more there, and no mark at it.
pub fn takesTwo(start: usize, len: usize, world: usize, marks: []const u32) bool {
    const next = start + fw.prefill_rows;
    if (next >= len or len - next < @max(min_rows, world)) return false;
    return std.mem.indexOfScalar(u32, marks, @intCast(next)) == null;
}

/// Whether a pair at `start` (b of `rb` rows) rebases the index rings where chunks one at a time do: at a, or not.
pub fn ringsAgree(base: usize, ring: usize, start: usize, rb: usize) bool {
    const ra = fw.prefill_rows;
    return start + ra > base + ring or start + ra + rb <= base + ring;
}

/// The pieces a forward over `b` exchanges in: the engine's, or the pair's for its twin; none for other buffers.
pub fn piecesOf(e: *const Engine, b: *const fw.Buffers) ?*const fw.Pieces {
    if (b == &e.bp) return &e.pieces;
    const p = if (e.pair) |*p| p else return null;
    return if (b == &p.bp) &p.pieces else null;
}

/// Whether a pair at `start` would hold rows a drafter's context keeps: the prompt's last WIN (dflash.promptRun).
fn tapped(e: *const Engine, start: usize, len: usize) bool {
    return (e.has_drafter or e.drafter != null) and start + 2 * fw.prefill_rows + @as(usize, @intCast(dflash.WIN)) > len;
}

/// Rank 0's choice for the step at `start` (the others take the ids it sends); not with prompt rows, prof or taps.
pub fn pairedAt(e: *const Engine, start: usize, len: usize, from: ?engine.Resume, marks: ?engine.Marks) bool {
    if (e.pair == null or !e.settings.pair or tapped(e, start, len) or e.prompt_logprobs != null or e.prompt_profs[3] != null) return false;
    if (e.cur.cuts.items.len > 0) return false; // a paired step would step over a request start
    if (e.pieces.count == 1 and !e.settings.split) return false; // run takes such a chunk whole
    if (!takesTwo(start, len, e.share.world, if (marks) |m| m.at else &.{})) return false;
    // a resumed step restores its kept state, and the rings' base, after this choice
    const base = if (from) |r| (e.snaps.get(r.id) orelse return false).bases[0] else e.cur.st.base;
    return ringsAgree(base, e.cur.st.ring_rows, start, @min(len - start - fw.prefill_rows, fw.prefill_rows));
}

/// Engine.prefillChunk of two chunks (`part`: both, then the next id): one pass, then each chunk's MTP rows and commit.
pub fn prefill(e: *Engine, part: []const u32, start: usize, len: usize, cancel: ?engine.Cancel, marks: ?engine.Marks, split: bool) !?u32 {
    const ra: usize = fw.prefill_rows;
    if (len <= start + ra) return error.BadChunk;
    const rb: usize = @min(len - start - ra, fw.prefill_rows);
    const pair = if (e.pair) |*p| p else return error.BadChunk;
    if (rb < e.share.world or part.len != @min(len - start, ra + rb + 1) or tapped(e, start, len) or e.prompt_logprobs != null) return error.BadChunk;
    if (!ringsAgree(e.cur.st.base, e.cur.st.ring_rows, start, rb)) return error.BadChunk; // pairedAt's rule, every rank
    for (part) |id| if (id >= e.c.vocab) return error.TokenOutsideVocabulary; // pairBody embeds staged ids unchecked
    const pair_stamp = trace.span(e.stream, .paired_prefill);
    defer pair_stamp.end();
    if (marks) |m| if (start > 0 and std.mem.indexOfScalar(u32, m.at, @intCast(start)) != null) m.call(m.ctx, @intCast(start));
    const gate_stamp = trace.span(e.stream, .gate);
    e.gate(cancel) catch |err| {
        if (err == error.Cancelled) try snapshots.interrupted(e, marks, @intCast(start));
        return err;
    };
    gate_stamp.end();
    var one: [1]fw.Rank = undefined;
    var two: [1]fw.Rank = undefined;
    var fa = e.view(&e.bp, &one);
    var fb = e.view(&pair.bp, &two);
    fa.prof = null;
    fb.prof = null;
    fa.taps = null; // none of these rows is a drafter's (tapped)
    fb.taps = null;
    fa.index_split = split; // the step's choice (TF_GLM_INDEX_SPLIT) for both chunks
    fb.index_split = split;
    const st = &e.cur.st;
    try st.ready(e.stream, ra + rb); // one rebase for both chunks, at a as a chunk at a time, before b's view copies it
    var sb = st.*;
    sb.pos_dev = pair.pos.ptr;
    try sb.setPos(e.stream, st.pos + ra);
    two[0].st = &sb;
    st.pending = ra;
    st.prompt = true;
    const ids: []const i32 = @ptrCast(part);
    try uploadIds(pair, e, ids[0..ra], ids[ra .. ra + rb]);
    const last = start + ra + rb == len;
    try fw.Forward.pairBody(&fa, &fb, ra, rb, last);
    pair.steps += 1;
    e.index_splits += @intFromBool(split);
    trace.part(0, ra);
    trace.context(null, null, .chunk);
    try mtpRows(e, &fa, ids[1 .. ra + 1], e.bp.fnormed);
    var commit_stamp = trace.span(e.stream, .commit);
    try fa.commit(ra);
    commit_stamp.end();
    st.pending = rb;
    st.prompt = true;
    var first: ?u32 = null;
    trace.part(ra, rb);
    if (last) {
        const draw_stamp = trace.span(e.stream, .draw);
        var t: [1]u32 = undefined;
        try e.draw(pair.bp.logits, 1, len, 0, &t);
        first = t[0];
        draw_stamp.end();
        try e.holdPrompt(pair.bp.fnormed + (rb - 1) * e.c.hidden * 2);
    }
    try mtpRows(e, &fa, ids[ra + 1 ..], pair.bp.fnormed); // the MTP head on a's buffers, over b's rows
    commit_stamp = trace.span(e.stream, .commit);
    try fa.commit(rb);
    commit_stamp.end();
    return first;
}

/// decode._absorb_rows of a chunk: the MTP head over its next ids `nxt` on its final-norm rows `hidden`.
pub fn mtpRows(e: anytype, f: anytype, nxt: []const i32, hidden: u64) !void {
    const head = if (@hasField(@TypeOf(e.*), "has_drafter")) e.mtpHead() else e.mtp;
    if (!head or nxt.len == 0) return;
    const context = trace.mtpContext(nxt.len);
    defer context.end();
    const stamp = trace.span(e.stream, .mtp);
    defer stamp.end();
    try f.mtpMode(nxt, &.{hidden}, false);
    try e.cur.st.setMtpLen(e.stream, e.cur.st.mtp_len + nxt.len);
}

test "a prompt step takes the next chunk when it holds min_rows or more and no kept state starts there" {
    const C = fw.prefill_rows;
    try std.testing.expect(takesTwo(0, 2 * C, 3, &.{}));
    try std.testing.expect(takesTwo(0, C + min_rows, 3, &.{}));
    try std.testing.expect(!takesTwo(0, C + min_rows - 1, 3, &.{})); // a shorter tail goes alone
    try std.testing.expect(!takesTwo(0, C, 3, &.{}));
    try std.testing.expect(!takesTwo(C, 2 * C, 3, &.{})); // the prompt's last chunk
    try std.testing.expect(takesTwo(2 * C, 5 * C, 3, &.{}));
    try std.testing.expect(!takesTwo(0, 3 * C, 3, &.{C})); // a state kept at the next chunk's start: that chunk starts a step
    try std.testing.expect(takesTwo(0, 3 * C, 3, &.{ 2 * C, 3 * C })); // marks past the pair
}

test "beside a drafter a step pairs until the last WIN rows, which are tapped a chunk at a time; without one, to the end" {
    const C = fw.prefill_rows;
    const len = 8 * C;
    const last = len - 2 * C - @as(usize, @intCast(dflash.WIN)); // where a pair ends at the window's first row
    var seq: @import("cuda_engine_types.zig").Seq = undefined;
    seq.cuts = .empty;
    seq.st.base = 0;
    seq.st.ring_rows = len;
    var e: Engine = undefined;
    e.pair = @as(Pair, undefined);
    e.settings = .{};
    e.share.world = 2;
    e.pieces.count = 3;
    e.cur = &seq;
    e.drafter = null;
    e.prompt_logprobs = null;
    e.prompt_profs = @splat(null);
    for ([_]bool{ true, false }) |drafter| {
        e.has_drafter = drafter;
        try std.testing.expect(pairedAt(&e, 0, len, null, null));
        try std.testing.expect(pairedAt(&e, last, len, null, null));
        try std.testing.expectEqual(!drafter, pairedAt(&e, last, len - 1, null, null)); // one row too many
        try std.testing.expectEqual(!drafter, pairedAt(&e, last + C, len, null, null));
        try std.testing.expect(!pairedAt(&e, 0, len, null, .{ .at = &.{C}, .ctx = &e, .call = undefined })); // a mark
    }
    var loaded: dflash.Drafter = undefined; // has_drafter is off from the loop: the pointer alone counts too
    e.drafter = &loaded;
    try std.testing.expect(pairedAt(&e, last, len, null, null));
    try std.testing.expect(!pairedAt(&e, last, len - 1, null, null));
}

fn uploadIds(pair: *const Pair, e: anytype, ids_a: []const i32, ids_b: []const i32) !void {
    try fw.checkTokenIds(ids_a, e.c.vocab);
    try fw.checkTokenIds(ids_b, e.c.vocab);
    try cuda.copy_source.enqueue(e.d, e.bp.ids, std.mem.sliceAsBytes(ids_a), e.stream);
    try cuda.copy_source.enqueue(e.d, pair.bp.ids, std.mem.sliceAsBytes(ids_b), e.stream);
}

test "a pair rebases the index rings where a chunk at a time would, so a ring based at chunk 0 pairs from chunk 2" {
    const C = fw.prefill_rows;
    try std.testing.expect(ringsAgree(0, 2 * C, 0, C)); // neither rebases
    try std.testing.expect(!ringsAgree(0, 2 * C, C, C)); // a chunk at a time rebases at b's start, a pair at a's
    try std.testing.expect(!ringsAgree(0, 2 * C, C, 1));
    try std.testing.expect(ringsAgree(0, 2 * C, 2 * C, C)); // both at a's start
    try std.testing.expect(ringsAgree(C, 2 * C, C, C));
}

test "only ranks that exchange make the twin: TP=1 has no exchanges to hide" {
    try std.testing.expect(!wanted(true, false, 1));
    try std.testing.expect(wanted(true, false, 2));
    try std.testing.expect(!wanted(false, false, 3));
}

test "a server with solo passes holds no twin: they take the pair's steps" {
    try std.testing.expect(!wanted(true, true, 2));
    try std.testing.expect(!wanted(true, true, 3));
}

test "GLM embedding: paired prefill checks both ID slices before either upload" {
    const Fake = struct {
        var calls: usize = 0;
        fn hostAlloc(_: *?*anyopaque, _: usize, _: c_uint) callconv(.c) cuda.abi.Result {
            calls += 1;
            return cuda.abi.error_not_ready;
        }
    };
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuMemHostAlloc = Fake.hostAlloc;
    var pair: Pair = undefined;
    pair.bp.ids = 0;
    var bp: fw.Buffers = undefined;
    bp.ids = 0;
    const stream: cuda.Stream = .{ .d = &d, .handle = null };
    const e = .{ .d = &d, .bp = &bp, .stream = stream, .c = @import("config.zig").Config{ .vocab = 128 } };
    for ([_][2][2]i32{ .{ .{ 128, 0 }, .{ 0, 0 } }, .{ .{ 0, 0 }, .{ 128, 0 } }, .{ .{ -1, 0 }, .{ 0, 0 } }, .{ .{ 0, 0 }, .{ 0, -1 } } }) |ids| {
        try std.testing.expectError(error.BadTokenId, uploadIds(&pair, &e, &ids[0], &ids[1]));
        try std.testing.expectEqual(0, Fake.calls);
    }
    try std.testing.expectError(error.NotReady, uploadIds(&pair, &e, &.{ 127, 0 }, &.{ 127, 0 }));
}
