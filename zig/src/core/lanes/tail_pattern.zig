//! Greedy-only tail pattern extrapolation (repeat, periodic cycle, strided constant step) behind `Proposer`.
const std = @import("std");
const Proposer = @import("proposer.zig").Proposer;
const Sampling = @import("sampling.zig").Sampling;

pub const max_draft: usize = 15;
pub const max_period: usize = 16;
pub const min_periodic_run: usize = 6;
pub const min_step_transitions: usize = 3;
pub const max_abs_step: i64 = 64;
const match_bar: i64 = 10;
const fail_window: usize = 2;
const silence_asks: u32 = 8;

/// Only unmasked greedy requests (`temperature <= 0`) may extrapolate algebraic or periodic tail patterns.
pub fn eligible(sampling: ?Sampling, has_constraint: bool) bool {
    if (has_constraint) return false;
    if (sampling) |smp| if (smp.temperature > 0.0) return false;
    return true;
}

pub const TailPattern = struct {
    out: [max_draft]u32 = @splat(0),
    out_len: usize = 0,
    last_match: i64 = 0,
    zero_streak: usize = 0,
    silent_for: u32 = 0,

    pub fn proposer(t: *TailPattern) Proposer {
        return .{ .ptr = t, .vtable = &vtable };
    }

    pub const vtable: Proposer.VTable = .{
        .propose = proposeFn,
        .propose_after = afterFn,
        .last_match = lastMatchFn,
        .observe = observeFn,
        .skip_chain = skipChainFn,
    };

    fn self(ptr: *anyopaque) *TailPattern {
        return @ptrCast(@alignCast(ptr));
    }

    fn proposeFn(ptr: *anyopaque, history: []const u32, limit: i64) anyerror![]const u32 {
        return self(ptr).proposeAfter(history, &.{}, limit);
    }

    fn afterFn(ptr: *anyopaque, history: []const u32, tail: []const u32, limit: i64) anyerror![]const u32 {
        return self(ptr).proposeAfter(history, tail, limit);
    }

    fn lastMatchFn(ptr: *anyopaque) i64 {
        return self(ptr).last_match;
    }

    fn observeFn(ptr: *anyopaque, proposed: i64, accepted: i64) void {
        self(ptr).observe(proposed, accepted);
    }

    fn skipChainFn(ptr: *anyopaque, count: usize) bool {
        return self(ptr).last_match >= match_bar and count >= 2;
    }

    fn joined(history: []const u32, tail: []const u32, idx: usize) u32 {
        return if (idx < history.len) history[idx] else tail[idx - history.len];
    }

    fn maxSeen(history: []const u32, tail: []const u32) u32 {
        var hi: u32 = 0;
        for (history) |v| if (v > hi) {
            hi = v;
        };
        for (tail) |v| if (v > hi) {
            hi = v;
        };
        return hi;
    }

    pub fn proposeAfter(t: *TailPattern, history: []const u32, tail: []const u32, limit: i64) ![]const u32 {
        t.out_len = 0;
        t.last_match = 0;
        if (limit <= 0) return t.out[0..0];
        if (t.silent_for > 0) {
            t.silent_for -= 1;
            return t.out[0..0];
        }
        const total = std.math.add(usize, history.len, tail.len) catch return error.ContextTooLong;
        if (total < min_step_transitions + 1) return t.out[0..0];
        const cap = @min(@as(usize, @intCast(limit)), max_draft);
        if (cap < 2) return t.out[0..0];

        const max_p = @min(max_period, total / 2);
        var period: usize = 1;
        while (period <= max_p) : (period += 1) {
            const need = @max(2 * period, min_periodic_run);
            if (total < need) continue;
            var run: usize = 0;
            while (run < total) : (run += 1) {
                if (joined(history, tail, total - 1 - run) != joined(history, tail, total - 1 - (run % period))) break;
            }
            if (run >= need) {
                for (0..cap) |m| t.out[m] = joined(history, tail, total - period + (m % period));
                t.out_len = cap;
                t.last_match = @intCast(@max(match_bar, @as(i64, @intCast(run))));
                return t.out[0..cap];
            }
        }

        const upper: i64 = @intCast(maxSeen(history, tail));
        const max_s = @min(max_period, total / (min_step_transitions + 1));
        var stride: usize = 1;
        stride_loop: while (stride <= max_s) : (stride += 1) {
            const base = total - stride;
            var deltas: [max_period]i64 = @splat(0);
            var any_nonzero = false;
            for (0..stride) |lane| {
                const last_v: i64 = @intCast(joined(history, tail, base + lane));
                const prev_v: i64 = @intCast(joined(history, tail, base + lane - stride));
                const d = last_v - prev_v;
                if (@abs(d) > max_abs_step) continue :stride_loop;
                if (d != 0) any_nonzero = true;
                for (1..min_step_transitions) |step_i| {
                    const a: i64 = @intCast(joined(history, tail, base + lane - step_i * stride));
                    const b: i64 = @intCast(joined(history, tail, base + lane - (step_i + 1) * stride));
                    if (a - b != d) continue :stride_loop;
                }
                deltas[lane] = d;
            }
            if (!any_nonzero) continue;
            var count: usize = 0;
            while (count < cap) : (count += 1) {
                const lane = count % stride;
                const cyc: i64 = @intCast(count / stride + 1);
                const anchor: i64 = @intCast(joined(history, tail, base + lane));
                const next = anchor + cyc * deltas[lane];
                if (next < 0 or next > upper) break;
                t.out[count] = @intCast(next);
            }
            if (count < 2) continue;
            t.out_len = count;
            t.last_match = @intCast(@max(match_bar, @as(i64, @intCast((min_step_transitions + 1) * stride))));
            return t.out[0..count];
        }
        return t.out[0..0];
    }

    pub fn observe(t: *TailPattern, proposed: i64, accepted: i64) void {
        if (proposed <= 0) return;
        if (accepted <= 0) {
            t.zero_streak += 1;
            if (t.zero_streak >= fail_window) {
                t.silent_for = silence_asks;
                t.zero_streak = 0;
            }
        } else {
            t.zero_streak = 0;
        }
    }
};

/// Pairs a base suffix proposer with greedy tail extrapolation, extending tail-truncated cycles up to `max_draft`.
pub const Wrapper = struct {
    base: Proposer,
    tail: TailPattern = .{},
    selected: Proposer,
    table: Proposer.VTable,

    pub fn init(base: Proposer) Wrapper {
        var table = base.vtable.*;
        table.propose = propose;
        table.propose_after = after;
        table.last_match = matched;
        table.last_end = if (base.vtable.last_end != null) end else null;
        table.observe = observe;
        table.round = round;
        table.voted = if (base.vtable.voted != null) voted else null;
        table.skip_chain = skip;
        table.propose_shared = if (base.vtable.propose_shared != null) shared else null;
        return .{ .base = base, .selected = base, .table = table };
    }

    pub fn proposer(w: *Wrapper) Proposer {
        return .{ .ptr = w, .vtable = &w.table, .minority_match = w.base.minority_match };
    }

    fn self(ptr: *anyopaque) *Wrapper {
        return @ptrCast(@alignCast(ptr));
    }

    fn baseSkips(w: *const Wrapper, count: usize) bool {
        return if (w.base.vtable.skip_chain) |f| f(w.base.ptr, count) else true;
    }

    fn choose(w: *Wrapper, got: []const u32, history: []const u32, tail: []const u32, limit: i64) ![]const u32 {
        w.selected = w.base;
        if (limit <= 0) return got;
        const cap = @min(@as(usize, @intCast(limit)), max_draft);
        if (got.len >= cap and w.baseSkips(got.len)) return got;
        const extra = try w.tail.proposeAfter(history, tail, limit);
        if (got.len == 0) {
            if (extra.len > 0) {
                w.selected = w.tail.proposer();
                return extra;
            }
            return got;
        }
        if (extra.len >= got.len and std.mem.startsWith(u32, extra, got)) {
            if (extra.len > got.len or !w.baseSkips(got.len)) {
                w.selected = w.tail.proposer();
                return extra;
            }
        }
        return got;
    }

    fn propose(ptr: *anyopaque, history: []const u32, limit: i64) anyerror![]const u32 {
        const w = self(ptr);
        return w.choose(try w.base.propose(history, limit), history, &.{}, limit);
    }

    fn after(ptr: *anyopaque, history: []const u32, tail: []const u32, limit: i64) anyerror![]const u32 {
        const w = self(ptr);
        return w.choose(try w.base.proposeAfter(history, tail, limit), history, tail, limit);
    }

    fn shared(ptr: *anyopaque, history: []const u32, limit: i64) anyerror![]const u32 {
        const w = self(ptr);
        return w.choose(try w.base.pricedWindow(history, limit, false), history, &.{}, limit);
    }

    fn matched(ptr: *anyopaque) i64 {
        return self(ptr).selected.lastMatch();
    }

    fn end(ptr: *anyopaque) usize {
        return self(ptr).selected.lastEnd() orelse std.math.maxInt(usize);
    }

    fn observe(ptr: *anyopaque, proposed: i64, accepted: i64) void {
        self(ptr).selected.observe(proposed, accepted);
    }

    fn round(ptr: *anyopaque, rows: u32, kept: u32) void {
        self(ptr).base.round(rows, kept);
    }

    fn voted(ptr: *anyopaque) bool {
        const chosen = self(ptr).selected;
        return if (chosen.vtable.voted) |f| f(chosen.ptr) else false;
    }

    fn skip(ptr: *anyopaque, count: usize) bool {
        const chosen = self(ptr).selected;
        return if (chosen.vtable.skip_chain) |f| f(chosen.ptr, count) else true;
    }
};
