//! TF_GLM_MULTI_FILL: one pass over several streams' pieces, each from where it stands to its next mark or end.
const std = @import("std");
const fw = @import("cuda_forward.zig");
const engine = @import("cuda_engine.zig");
const snapshots = @import("cuda_snapshots.zig");
const Engine = engine.Engine;

/// One stream's piece: rows from `start` of its `len`-id prompt; `part` those ids and the next one (if any).
pub const Piece = struct {
    slot: u32,
    start: usize,
    rows: usize,
    len: usize,
    part: []const u32,
    from: ?engine.Resume = null, // its first piece: the kept state it resumes (from.at == start)
    mark: bool = false, // start is one of its marks: the state there is kept before the pass
};

/// Wire header words per piece: slot, start, rows, len, resumed id's two halves, its position, flags.
const head_words = 8;
/// The most words a pass's step carries: every header, a chunk's rows and each piece's next id.
pub const words = engine.max_together * (head_words + 1) + engine.prompt_rows;

/// Whether `pieces` go in one pass: 1 to max_together on distinct slots, prompt_rows in all, each a valid step.
pub fn fits(pieces: []const Piece, capacity: usize) bool {
    if (pieces.len == 0 or pieces.len > engine.max_together) return false;
    var rows: usize = 0;
    for (pieces, 0..) |p, i| {
        if (p.rows == 0 or p.start + p.rows > p.len or p.len + fw.window_rows >= capacity) return false;
        if (p.part.len != @min(p.len - p.start, p.rows + 1)) return false;
        if (p.from) |r| if (r.at != p.start or r.at == 0) return false;
        for (pieces[0..i]) |q| if (q.slot == p.slot) return false;
        rows += p.rows;
    }
    return rows <= fw.prefill_rows;
}

pub fn encode(pieces: []const Piece, capacity: usize, buf: []u32) ![]u32 {
    if (!fits(pieces, capacity)) return error.BadPrompts;
    var n: usize = head_words * pieces.len;
    for (pieces) |p| n += p.part.len;
    if (buf.len < n) return error.BadStep;
    var at: usize = head_words * pieces.len;
    for (pieces, 0..) |p, i| {
        const r = p.from orelse engine.Resume{ .id = 0, .at = 0 };
        buf[head_words * i ..][0..head_words].* = .{ p.slot, @intCast(p.start), @intCast(p.rows), @intCast(p.len), @truncate(r.id), @intCast(r.id >> 32), @intCast(r.at), @as(u32, @intFromBool(p.mark)) | @as(u32, @intFromBool(p.from != null)) << 1 };
        @memcpy(buf[at..][0..p.part.len], p.part);
        at += p.part.len;
    }
    return buf[0..n];
}

pub fn decode(ids: []const u32, count: usize, capacity: usize, out: *[engine.max_together]Piece) ![]const Piece {
    if (count == 0 or count > out.len or ids.len < head_words * count) return error.BadStep;
    var at: usize = head_words * count;
    for (out[0..count], 0..) |*p, i| {
        const w = ids[head_words * i ..][0..head_words];
        const start: usize = w[1];
        const rows: usize = w[2];
        const len: usize = w[3];
        if (start >= len or rows > len - start) return error.BadStep;
        const n = @min(len - start, rows + 1);
        if (n > ids.len - at) return error.BadStep;
        const from: ?engine.Resume = if (w[7] & 2 != 0) .{ .id = @as(u64, w[5]) << 32 | w[4], .at = w[6] } else null;
        p.* = .{ .slot = w[0], .start = start, .rows = rows, .len = len, .part = ids[at..][0..n], .from = from, .mark = w[7] & 1 != 0 };
        at += n;
    }
    if (at != ids.len or !fits(out[0..count], capacity)) return error.BadStep;
    return out[0..count];
}

/// What a piece's first pass does to the kept state around it, as `prefillStart` does for a solo prompt.
pub const Entry = struct {
    copy_out: bool, // a prompt's first piece (fresh, start 0): save a resident snapshot of this slot before its rows are overwritten
    restart_drafter: bool, // a resume that kept no DFlash2 ring: the rows before it were never tapped
};

/// `ring_kept`: the resumed state kept DFlash2's context (read before `restoreState`, which clears it).
pub fn entry(from: ?engine.Resume, start: usize, ring_kept: bool, drafter: bool) Entry {
    // a continuation piece (from null, start > 0) copies nothing: solo copies out at start 0 only
    return .{ .copy_out = from == null and start == 0, .restart_drafter = from != null and drafter and !ring_kept };
}

/// A marked piece keeps its state as prefillChunk does: over a `len`-id pass (DFlash2 tapped only its last WIN rows).
pub fn markPiece(e: anytype, p: Piece, m: ?engine.Marks) void {
    e.pass_len = p.len;
    if (m) |x| x.call(x.ctx, @intCast(p.start));
}

/// Whether a piece's prompt rows go through the MTP head: not when DFlash2 drafts (`prefillChunk`, `prefillMany`).
pub fn absorbsMtp(mtp: bool, drafter: bool, next_ids: usize) bool {
    return mtp and !drafter and next_ids > 0;
}

/// The pass's shared forward: the engine's prefill settings (split, ring, bi, kda_wide) as `cuda_prompts` sets them.
pub fn forward(e: anytype, ranks: []const fw.Rank, taps: @FieldType(fw.Forward, "taps")) fw.Forward {
    return .{ .d = e.d, .m = &e.m, .stream = e.stream, .ranks = ranks, .exchange = e.exchange(), .pieces = &e.pieces, .split = e.settings.split, .ring = e.settings.ring, .bi = e.settings.bi, .kda_wide = e.settings.kda_wide, .taps = taps };
}

/// The pass on every rank: restores, marks, the gate, the shared forward, then drafter rows and first tokens.
pub fn run(e: *Engine, pieces: []const Piece, marks: ?[]const ?engine.Marks, firsts: []?u32) !void {
    try @import("cuda_kv_ranks.zig").refuseShared(&e.c);
    if (!fits(pieces, e.capacity) or firsts.len < pieces.len) return error.BadPrompts;
    for (pieces, 0..) |p, k| {
        if (p.slot >= e.seqs.items.len or e.seqs.items[p.slot] == null) return error.BadPrompts;
        try e.bind(p.slot);
        const ring = if (p.from) |r| if (e.snaps.get(r.id)) |s| s.drafter_from != null else false else false;
        const act = entry(p.from, p.start, ring, e.drafter != null);
        if (p.from) |r| { // Engine.prefillStart's resume
            try e.restoreState(r.id);
            if (act.restart_drafter) try e.drafter.?.restart(p.slot, r.at);
        }
        if (e.cur.st.pos != p.start or e.cur.st.pending != 0) return error.BadPrompts;
        if (act.copy_out) snapshots.copyOut(e, p.slot, null); // before this piece's rows reach the unpaged KV
        if (!p.mark) continue;
        markPiece(e, p, if (marks) |m| m[k] else null); // prefillChunk mark at chunk start
        try e.gate(null); // the kept state's id to the other ranks, which copy their bound sequence now
    }
    var segs: [engine.max_together]fw.Seg = undefined;
    var ids: [fw.prefill_rows]u32 = undefined;
    var rows: usize = 0;
    for (pieces, 0..) |p, k| {
        try e.bind(p.slot);
        segs[k] = .{ .st = &e.cur.st, .row0 = rows, .rows = p.rows, .image_slot = p.slot };
        @memcpy(ids[rows..][0..p.rows], p.part[0..p.rows]);
        rows += p.rows;
    }
    try e.gate(null);
    var one: [1]fw.Rank = .{.{ .w = &e.w, .st = segs[0].st, .b = &e.bp, .segs = segs[0..pieces.len] }};
    var f = forward(e, &one, if (e.drafter) |dr| dr.taps(true) else null);
    try f.run(@ptrCast(ids[0..rows]));
    if (e.drafter) |dr| for (pieces, segs[0..pieces.len]) |p, g|
        try dr.promptSegment(e, p.slot, p.start, p.rows, p.len, g.row0);
    const D = e.c.hidden;
    for (pieces, segs[0..pieces.len], 0..) |p, g, k| {
        firsts[k] = null;
        if (p.start + p.rows != p.len) continue;
        try e.bind(p.slot);
        var t: [1]u32 = undefined;
        try e.draw(e.bp.logits + k * e.share.vocab.len() * 2, 1, p.len, 0, &t);
        firsts[k] = t[0];
        try e.holdPrompt(e.bp.fnormed + (g.row0 + g.rows - 1) * D * 2);
    }
    f.pieces = null;
    f.taps = null;
    for (pieces, segs[0..pieces.len]) |p, g| {
        one[0] = .{ .w = &e.w, .st = g.st, .b = &e.bp };
        const nxt: []const u32 = p.part[1..]; // decode._absorb_rows: each row's next token, as the whole pass
        if (absorbsMtp(e.mtp, e.drafter != null, nxt.len)) {
            try f.mtpMode(@ptrCast(nxt), &.{e.bp.fnormed + g.row0 * D * 2}, false);
            try g.st.setMtpLen(e.stream, g.st.mtp_len + nxt.len);
        }
        try f.commit(g.rows);
    }
}

test "a pass's pieces cross the wire whole: resumed ids past 32 bits, marks, a piece ending inside its prompt" {
    const ids = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    const pieces = [_]Piece{
        .{ .slot = 3, .start = 0, .rows = 4, .len = 9, .part = ids[0..5], .mark = false },
        .{ .slot = 5, .start = 4, .rows = 5, .len = 9, .part = ids[4..9], .from = .{ .id = (@as(u64, 7) << 32) | 11, .at = 4 }, .mark = true },
    };
    var buf: [words]u32 = undefined;
    const wire = try encode(&pieces, 1 << 16, &buf);
    var out: [engine.max_together]Piece = undefined;
    const back = try decode(wire, pieces.len, 1 << 16, &out);
    for (pieces, back) |a, b| {
        try std.testing.expectEqual(a.slot, b.slot);
        try std.testing.expectEqual(a.start, b.start);
        try std.testing.expectEqual(a.rows, b.rows);
        try std.testing.expectEqual(a.len, b.len);
        try std.testing.expectEqual(a.from, b.from);
        try std.testing.expectEqual(a.mark, b.mark);
        try std.testing.expectEqualSlices(u32, a.part, b.part);
    }
    const bad = [_]Piece{.{ .slot = 1, .start = 2, .rows = 3, .len = 9, .part = ids[2..5] }}; // part one id short
    try std.testing.expect(!fits(&bad, 1 << 16));
}

test "multifill entry: a prompt's first piece copies out a resident snapshot, a resume or a continuation does not" {
    try std.testing.expect(entry(null, 0, false, false).copy_out);
    try std.testing.expect(entry(null, 0, false, true).copy_out);
    try std.testing.expect(!entry(.{ .id = 1, .at = 4 }, 4, false, true).copy_out);
    try std.testing.expect(!entry(null, 4096, false, true).copy_out); // a later piece of a fresh prompt
}

test "multifill entry: a resume keeps DFlash2's kept ring and restarts it only when none was kept" {
    const r = engine.Resume{ .id = 1, .at = 4 };
    try std.testing.expect(!entry(r, 4, true, true).restart_drafter); // ring kept: restart would wipe it
    try std.testing.expect(entry(r, 4, false, true).restart_drafter);
    try std.testing.expect(!entry(r, 4, false, false).restart_drafter); // no drafter
    try std.testing.expect(!entry(null, 0, false, true).restart_drafter); // fresh piece
}

test "multifill mtp: the prompt rows skip the MTP head under a DFlash2 drafter" {
    try std.testing.expect(absorbsMtp(true, false, 3));
    try std.testing.expect(!absorbsMtp(true, true, 3));
    try std.testing.expect(!absorbsMtp(true, false, 0));
    try std.testing.expect(!absorbsMtp(false, false, 3));
}

const MarkFake = struct {
    const Slot = struct { ring: ?struct { ptr: u64 } = .{ .ptr = 0x1000 }, from: i64 = 0, v_rows: usize = 0 };
    const Drafter = struct {
        state: Slot = .{},
        pub fn snapshotSlot(d: *@This(), _: u32) !*Slot {
            return &d.state;
        }
    };
    const Part = struct { live: u64, len: usize };
    const Plan = struct { parts: [3]Part = undefined, count: usize = 0, len: usize = 0 };
    drafter: ?*Drafter,
    slot: u32 = 0,
    snap_drafter: bool = true,
    pass_len: usize = 0,
    cur: struct { st: struct { pos: usize = 2048 } } = .{ .st = .{} },
    origin: ?i64 = null,

    fn keep(ctx: *anyopaque, _: u32) void {
        const f: *MarkFake = @ptrCast(@alignCast(ctx));
        var plan: Plan = .{};
        f.origin = @import("cuda_drafter_snap.zig").append(f, &plan) catch null;
    }
};

test "multifill mark: a marked piece keeps its state over the whole prompt pass, so the DFlash2 ring origin is not stale" {
    var d: MarkFake.Drafter = .{};
    var f: MarkFake = .{ .drafter = &d };
    const ids: [6144]u32 = undefined;
    const p: Piece = .{ .slot = 0, .start = 2048, .rows = 2048, .len = 6144, .part = ids[2048..4097] };
    markPiece(&f, p, .{ .at = &.{2048}, .ctx = &f, .call = MarkFake.keep });
    try std.testing.expectEqual(@as(usize, 6144), f.pass_len);
    try std.testing.expectEqual(@as(?i64, 2048), f.origin); // no ring rows of this sequence yet: empty ring at the mark
    // control: a prompt no longer than WIN taps every row, so the whole ring from 0 is valid
    f = .{ .drafter = &d, .cur = .{ .st = .{ .pos = 500 } } };
    const q: Piece = .{ .slot = 0, .start = 500, .rows = 500, .len = 1000, .part = ids[500..1001] };
    markPiece(&f, q, .{ .at = &.{500}, .ctx = &f, .call = MarkFake.keep });
    try std.testing.expectEqual(@as(?i64, 0), f.origin);
}

const ForwardFake = struct {
    d: *const @import("cuda").Driver = undefined,
    m: fw.Modules = undefined,
    stream: @import("cuda").Stream = undefined,
    pieces: fw.Pieces = undefined,
    settings: struct { split: bool = true, ring: bool = false, bi: bool = false, kda_wide: bool = true } = .{},
    fn exchange(_: *const @This()) fw.Exchange {
        return .local;
    }
};

test "multifill forward: the shared forward carries the engine's bidirectional ring setting" {
    var e: ForwardFake = .{ .settings = .{ .bi = true } };
    try std.testing.expect(forward(&e, &.{}, null).bi);
    e.settings.bi = false;
    try std.testing.expect(!forward(&e, &.{}, null).bi);
    // the other settings still ride along
    e.settings = .{ .split = false, .ring = true, .bi = true, .kda_wide = false };
    const f = forward(&e, &.{}, null);
    try std.testing.expect(!f.split and f.ring and f.bi and !f.kda_wide);
}
