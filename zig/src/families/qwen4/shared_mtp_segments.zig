//! Inactive segmented head absorption and rollback over owned waves; bookkeeping only, no serving caller.
const std = @import("std");
const r = @import("shared_mtp_records.zig");
const p = @import("shared_mtp_absorb.zig");
const m = @import("shared_mtp_owned.zig");
/// Canonical logical head state of one live slot generation: kept head rows, a finished last row, held drafts.
pub const Head = struct {
    key: r.Key,
    pos: u64,
    absorbed: bool = false,
    held: u8 = 0,
    poisoned: bool = false,
    /// Rejected drafts or a failed pass: keep rows before `to`; the next pass rewrites from there.
    pub fn rewind(h: *Head, to: u64) !void {
        if (to > h.pos) return error.Rollback;
        h.* = .{ .key = h.key, .pos = to };
    }
};
/// `run`: one packed pass (finish[i]: segment i ends its span). `rewind`: a lane's state to rows before `to`.
pub const Exec = struct {
    ptr: *anyopaque,
    run: *const fn (ptr: *anyopaque, view: m.View, wave: p.Wave, finish: [8]bool) anyerror!void,
    rewind: *const fn (ptr: *anyopaque, lane: usize, key: r.Key, to: u64, finish: bool) anyerror!void,
};
/// Drives an owner's waves against per-lane heads; heads[i] belongs to the owner's selected lane i.
pub const Run = struct {
    owner: *m.Owner,
    heads: []Head,
    pub fn init(owner: *m.Owner, heads: []Head) !Run {
        if (heads.len != owner.selected.len) return error.SlotMismatch;
        for (heads, owner.selected) |h, s| if (!std.meta.eql(h.key, s.key)) return error.SlotMismatch;
        return .{ .owner = owner, .heads = heads };
    }
    /// One wave; false once every pending row is absorbed. A failed pass poisons only that wave's lanes.
    pub fn step(run: *Run, exec: Exec) !bool {
        for (run.heads) |h| if (h.poisoned) return error.Poisoned;
        const o = run.owner;
        const w = (try o.next()) orelse return false;
        errdefer o.completeDrained(w.ticket, false) catch unreachable;
        var finish: [8]bool = @splat(false);
        for (w.items[0..w.count], finish[0..w.count]) |s, *f| {
            const h = run.heads[s.index];
            if (!std.meta.eql(h.key, s.key)) return error.SlotMismatch;
            if (h.pos != s.head_at) return error.Shifted; // a gap, held rows not rewound, or a stale shift
            const v = o.spans[s.index];
            f.* = s.offset + s.rows == v.offset + v.rows;
        }
        exec.run(exec.ptr, try o.view(w.ticket), w, finish) catch |err| {
            for (w.items[0..w.count]) |s| run.heads[s.index] = .{ .key = s.key, .pos = s.head_at, .poisoned = true };
            return err;
        };
        for (w.items[0..w.count], finish[0..w.count]) |s, f| run.heads[s.index] = .{ .key = s.key, .pos = s.head_at + s.rows, .absorbed = f };
        o.completeDrained(w.ticket, true) catch unreachable;
        return true;
    }
    /// Rewind lane i to row `to` in its owned span, state then progress; later rows replay. A failed rewind poisons.
    pub fn rollback(run: *Run, exec: Exec, i: usize, to: u64) !void {
        const o = run.owner;
        if (o.flight != null) return error.Busy;
        if (i >= run.heads.len) return error.SlotMismatch;
        const v = &o.spans[i];
        const first = v.at - v.shift;
        if (to < first) return error.BeforeSpan; // rows before the span are no longer owned
        if (to - first > v.done or to > run.heads[i].pos) return error.Rollback;
        const finish = v.rows > 0 and to - first == v.rows; // nothing is replayed, so the last row stays finished
        exec.rewind(exec.ptr, i, run.heads[i].key, to, finish) catch |err| {
            run.heads[i].poisoned = true;
            return err;
        };
        run.heads[i].rewind(to) catch unreachable;
        run.heads[i].absorbed = finish;
        v.done = @intCast(to - first);
    }
};
