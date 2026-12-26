//! One round as packed segments, for a forward that takes decode windows and prompt chunks together.
const std = @import("std");
const Cuts = @import("cuts.zig").Cuts;
const Ledger = @import("ledger.zig").Ledger;
const turn = @import("turn.zig");

/// A lane as it enters a round.
pub const Lane = struct {
    at: u32, // rows its state holds
    len: u32, // its prompt's rows: short of them it is filling, from there on it decodes
    drafts: u32 = 0, // drafted tokens it wants checked after its pending one
    carries: bool = false, // a layer's state cannot drop a row (state.zig)
    cuts: Cuts = .{},
    waited: u32 = 0, // choices that passed it over while it was filling
    background: bool = false,

    pub fn filling(l: Lane) bool {
        return l.at < l.len;
    }

    fn turnOf(l: Lane) turn.Turn {
        return .{ .waited = l.waited, .background = l.background, .left = l.len - l.at };
    }
};

pub const Limits = struct {
    budget: u32, // rows a round runs, decode and prompt together
    floor: u32 = 1, // rows prompts get however many lanes decode
    snaps: u32 = 0, // carried states one round can save
    aged: u32 = 8, // choices a prompt waits before it goes first
};

/// A lane's rows in the round: contiguous, from where its state stands. A lane has at most one.
pub const Segment = struct {
    lane: u32,
    kind: enum { decode, prompt },
    start: u32, // the lane's row that its first row is
    rows: u32,
    offset: u32 = 0, // its first row in the round
    logits: u32 = 0, // its last rows whose logits are read
    snap_at: u32 = 0, // the slot of its first saved state
    snaps: u32 = 0, // carried states saved: one after every row but the last
    solo: bool = false, // it ends where a solo pass cuts: only there may a state be kept for another prompt
};

pub const Round = struct {
    segments: []Segment, // decode windows in lane order, then prompt chunks in turn order
    decode: u32,
    prompt: u32,
    snaps: u32,
};

/// What a verified window leaves behind.
pub const Commit = struct {
    at: u32, // rows the lane now holds; its append-only state is cut back to them
    snap: ?u32, // the saved state its other state goes back to; null: it stays as the window left it
};

/// `kept` of a decode window's rows stand, the pending one always.
pub fn commit(s: Segment, kept: u32) Commit {
    std.debug.assert(s.kind == .decode and kept > 0 and kept <= s.rows);
    return .{ .at = s.start + kept, .snap = if (kept == s.rows or s.snaps == 0) null else s.snap_at + kept - 1 };
}

pub const Planner = struct {
    limits: Limits,
    book: Ledger = .{},

    /// Plans a round over `lanes` into `out`, a segment a lane at most. Equal lanes and debt give an equal round.
    pub fn next(p: *Planner, lanes: []const Lane, out: []Segment) Round {
        std.debug.assert(out.len >= lanes.len);
        var n: usize = 0;
        for (lanes, 0..) |l, i| if (!l.filling()) {
            out[n] = .{ .lane = @intCast(i), .kind = .decode, .start = l.at, .rows = 1 };
            n += 1;
        };
        const windows = n;
        const decode = p.draft(lanes, out[0..windows], if (windows < lanes.len) p.limits.floor else 0);
        p.book.open(p.limits.budget, decode, p.limits.floor);
        while (p.book.left > 0) {
            const i = p.first(lanes, out[windows..n]) orelse break;
            const l = lanes[i];
            const end = l.cuts.end(l.len, l.at, p.book.left);
            if (end - l.at > p.book.left and n > windows) break; // too long for this round: it opens a later one
            out[n] = .{ .lane = i, .kind = .prompt, .start = l.at, .rows = end - l.at };
            p.book.charge(end - l.at);
            n += 1;
        }
        return pack(lanes, out[0..n], decode);
    }

    /// Drafts join a level at a time, so no lane's long guess costs another its first; returns the decode rows.
    fn draft(p: *const Planner, lanes: []const Lane, windows: []Segment, reserve: u32) u32 {
        var rows: u32 = @intCast(windows.len);
        var snaps: u32 = 0;
        var level: u32 = 1;
        while (true) : (level += 1) {
            var grew = false;
            for (windows) |*w| {
                const l = lanes[w.lane];
                if (l.drafts < level) continue;
                if (rows >= p.limits.budget -| reserve) return rows;
                if (l.carries and snaps == p.limits.snaps) continue;
                if (l.carries) snaps += 1;
                w.rows += 1;
                rows += 1;
                grew = true;
            }
            if (!grew) return rows;
        }
    }

    /// The prompt whose turn it is among those this round has not taken.
    fn first(p: *const Planner, lanes: []const Lane, taken: []const Segment) ?u32 {
        var found: ?u32 = null;
        for (lanes, 0..) |l, i| {
            if (!l.filling() or holds(taken, i)) continue;
            if (found) |f| if (!turn.before(l.turnOf(), lanes[f].turnOf(), p.limits.aged)) continue;
            found = @intCast(i);
        }
        return found;
    }

    fn holds(taken: []const Segment, lane: usize) bool {
        for (taken) |s| if (s.lane == lane) return true;
        return false;
    }

    fn pack(lanes: []const Lane, segments: []Segment, decode: u32) Round {
        var rows: u32 = 0;
        var snaps: u32 = 0;
        for (segments) |*s| {
            const l = lanes[s.lane];
            const end = s.start + s.rows;
            s.offset = rows;
            rows += s.rows;
            s.snap_at = snaps;
            if (s.kind == .prompt) {
                s.logits = @intFromBool(end == l.len);
                s.solo = end == l.cuts.solo(l.len, s.start).to;
                continue;
            }
            s.logits = s.rows;
            if (l.carries) s.snaps = s.rows - 1;
            snaps += s.snaps;
        }
        return .{ .segments = segments, .decode = decode, .prompt = rows - decode, .snaps = snaps };
    }
};
