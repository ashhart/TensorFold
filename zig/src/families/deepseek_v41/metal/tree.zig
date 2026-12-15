//! True Zero-Dup Tree windows on Metal: single-slot masked tree forward, GPU early-accept, <10us in-place keep!
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const kv = @import("kv.zig");
const snapshots = @import("snapshots.zig");
const pipelines = @import("pipelines.zig");
const pick = @import("pick.zig");
const picks = @import("picks.zig");
const target_ = @import("target.zig");
const launch_ = @import("target_launch.zig");
const round_prof = @import("round_prof.zig");

const iface = host.iface;
const Config = host.config.Config;
const Target = target_.Target;
const R = pipelines.max_rows;
pub const unrun: u32 = std.math.maxInt(u32);

/// True when `g`'s rows are not one chain from row 0.
pub fn branched(g: iface.Segment) bool {
    const ps = g.parents orelse return false;
    for (ps, 0..) |q, r| if (q != @as(i32, @intCast(r)) - 1) return true;
    return false;
}

/// One slot's Zero-Dup tree window: all tree rows live directly on the slot's own buffers!
pub const Open = struct {
    live: bool = false,
    pending: bool = false,
    start: u64 = 0,
    rows: u8 = 0,
    tokens: [R]u32 = undefined,
    parents: [R]i32 = undefined,
};

pub const Tree = struct {
    open: []Open = &.{},
    stats: Stats = .{},

    pub const Stats = struct {
        trees: u64 = 0,
        launches: u64 = 0,
        shadow_rows: u64 = 0,
        adopted: u64 = 0,
        binds: u64 = 0,
        synced_rows: u64 = 0,
        by_slot: [16]u64 = @splat(0),
    };

    pub fn deinit(tr: *Tree, t: *Target) void {
        t.a.free(tr.open);
    }

    fn of(tr: *const Tree, slot: u32) ?*Open {
        return if (slot < tr.open.len) &tr.open[slot] else null;
    }

    pub fn pending(tr: *const Tree, slot: u32) bool {
        return if (tr.of(slot)) |o| o.pending else false;
    }

    /// Zero-Dup Tree stores all tree rows directly at indices 0..rows-1 in taps -> identity (null map)!
    pub fn map(_: *const Tree, _: u32) ?[]const u32 {
        return null;
    }

    pub fn close(tr: *Tree, slot: u32) void {
        if (tr.of(slot)) |o| {
            o.live = false;
            o.pending = false;
        }
    }

    pub fn forget(tr: *Tree, slot: u32) void {
        tr.close(slot);
    }

    /// Run each branched tree segment as a single-slot Zero-Dup Tree launch with behind-the-verify early DSpark!
    pub fn window(tr: *Tree, t: *Target, segs: []const iface.Segment, outs: [][]u32) !void {
        var any = false;
        for (segs) |g| if (branched(g)) {
            any = true;
            break;
        };
        if (!any) return;
        if (tr.open.len < t.slots.len) {
            const all = try t.a.alloc(Open, t.slots.len);
            @memset(all, .{});
            t.a.free(tr.open);
            tr.open = all;
        }
        const c = t.env.c;
        const V: usize = c.vocab;
        const look = c.engram_max_ngram - 1;
        for (segs, outs, 0..) |g, out, i| {
            if (!branched(g)) continue;
            if (g.slot >= t.slots.len) return error.NoSlot;
            for (segs, 0..) |x, j| if (j != i and x.slot == g.slot) return error.BadRows;
            const s = &t.slots[g.slot];
            if (!s.live) return error.SlotNotLive;
            if (g.start != s.hist.items.len) return error.PositionMismatch;
            const ps = g.parents.?;
            const n = g.tokens.len;
            if (n == 0 or n > R or ps.len != n or g.draws.len != n or out.len < n or ps[0] != -1) return error.TreeRows;
            if (g.start + n > s.kv.limit) return error.PastLimit;
            for (g.tokens) |id| if (id >= c.vocab) return error.BadToken;
            for (ps[1..], 1..) |q, r| {
                if (q < 0 or q >= r) return error.TreeParents;
                if (g.draws[r] != g.draws[@intCast(q)] + 1) return error.TreeDraws;
            }

            var rec: ?round_prof.Round = if (t.prof) |p| p.begin(1, @intCast(n)) else null;
            const o = &tr.open[g.slot];
            o.* = .{
                .live = true,
                .pending = true,
                .start = g.start,
                .rows = @intCast(n),
            };
            @memcpy(o.tokens[0..n], g.tokens);
            @memcpy(o.parents[0..n], ps);
            if (s.open) t.commitTaps(s, s.rows);
            s.whole = false;

            const at: usize = @intCast(g.start);
            const run_one = [_]Target.Run{.{
                .kv = &s.kv,
                .ids = g.tokens,
                .start = @intCast(g.start),
                .lookback = s.hist.items[at -| look..at],
                .parents = ps,
            }};
            // Pass segs[i..i+1] as `group` so Hook.then queues early behind-the-verify DSpark tree walk!
            launch_.run(t, &run_one, segs[i .. i + 1], if (rec) |*r| r else null) catch |e| return t.fail(e);

            tr.stats.launches += 1;
            t.stats.launches += 1;
            const lg = t.b.logitsOf(c, n);
            const keyed = if (g.sampling) |smp| smp.temperature > 0 and n > 1 else false;
            if (keyed) try picks.keyed(lg[0 .. n * V], g.draws, g.sampling.?, t.pick_vals, t.pick_ids, out[0..n]) else {
                for (0..n) |r| out[r] = try pick.choose(t, lg[r * V ..][0..V], g.draws[r], g.sampling);
            }
            // Tentatively record root token in hist until keep() commits the winning path
            try s.hist.appendSlice(t.a, g.tokens[0..1]);
            s.high = @max(s.high, g.start + n);
            s.base = g.start;
            s.rows = @intCast(n);
            s.open = true;
            s.after_prompt = false;
            s.tail.end = @intCast(g.start + 1);
            s.tail.done = s.tail.end;
            s.whole = true;
            t.stats.windows += 1;
            t.stats.rows += n;
            tr.stats.trees += 1;
            if (g.slot < tr.stats.by_slot.len) tr.stats.by_slot[g.slot] += 1;
            if (rec) |*r| {
                r.lap(.choose);
                r.end();
            }
            if (t.env.lookup) |l| launch_.prefetchNextTree(t, l, g, out);
        }
    }

    /// In-place forward-order compaction of winning tree `path` into sequential committed slots (<10us, 0 shadows!).
    pub fn keep(tr: *Tree, t: *Target, slot: u32, path: []const u32) !void {
        const o = tr.of(slot) orelse return error.NotAPath;
        if (path.len == 0 or path.len > o.rows or path[0] != 0) return error.NotAPath;
        for (path[1..], 1..) |r, d| {
            if (r >= o.rows or o.parents[r] != @as(i32, @intCast(path[d - 1]))) return error.NotAPath;
        }
        o.pending = false;
        const c = t.env.c;
        const s = &t.slots[slot];
        const m: u32 = @intCast(path.len);
        const p0: u32 = @intCast(o.start);
        const row_b = @as(usize, c.head_dim) * 2;
        const kb = kv.index_key_bytes;

        // Compacts window, pool, keys and ratio-2 carry in place: path[d] >= d rises, so forward copies never clobber.
        var any_moved = false;
        for (path, 0..) |r, d| if (r != d) {
            any_moved = true;
            break;
        };
        for (s.kv.regions, 0..) |*reg, l| {
            if (any_moved) {
                const win = reg.window.contents();
                for (path, 0..) |r, d| {
                    if (r == d) continue;
                    const src_w = kv.windowRows(c, p0 + r);
                    const dst_w = kv.windowRows(c, p0 + @as(u32, @intCast(d)));
                    @memcpy(win[dst_w[0] * row_b ..][0..row_b], win[src_w[0] * row_b ..][0..row_b]);
                    @memcpy(win[dst_w[1] * row_b ..][0..row_b], win[src_w[1] * row_b ..][0..row_b]);
                }
            }
            if (reg.pool != null) {
                const ratio = c.compressRatio(@intCast(l));
                const base_k = p0 / ratio;
                const all_rows = kv.poolRows(c, @intCast(l), s.kv.limit);
                const pool_b = kv.poolBytes(reg, @as(usize, all_rows) * row_b);
                const keys_b = kv.keysBytes(reg, @as(usize, all_rows) * kb);
                for (path, 0..) |r, d| {
                    const pos_d = p0 + @as(u32, @intCast(d));
                    if ((pos_d + 1) % ratio != 0) continue;
                    const dst_k = pos_d / ratio;
                    const src_k = base_k + r;
                    if (src_k != dst_k) {
                        @memcpy(pool_b[dst_k * row_b ..][0..row_b], pool_b[src_k * row_b ..][0..row_b]);
                        @memcpy(keys_b[dst_k * kb ..][0..kb], keys_b[src_k * kb ..][0..kb]);
                    }
                }
                if (ratio > 1) kv.rewindCarryRow(reg, c, o.start, m, path[path.len - 1]);
            }
        }
        if (any_moved) tr.stats.adopted += 1;

        // Commit winning path's taps into ring (read-only on s.kv.taps so race-free with GPU early!)
        t.commitTapsPath(s, path);

        // Update slot history to exact winning path
        s.hist.shrinkRetainingCapacity(@intCast(o.start));
        for (path) |r| try s.hist.append(t.a, o.tokens[r]);
        s.high = @max(s.high, s.hist.items.len);
        s.tail.end = @intCast(s.hist.items.len);
        s.tail.done = s.tail.end;
    }
};
