//! A shared round's streams drafted in one head pass a step (cuda_lanes.zig's draftFn), and the depth log.
const std = @import("std");
const lanes = @import("lanes");
const mtp = @import("cuda_mtp.zig");
const mtp_ops = @import("cuda_mtp_ops.zig");
const be = lanes.backend;

/// TF_FLASHNEXT_BATCH_HEADS=0 drafts a shared round's streams one at a time (the batched head gives the same drafts).
pub fn batchHeads() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_BATCH_HEADS", true) catch true;
}

/// TF_FLASHNEXT_SAMPLED_HEADS=0 keeps sampled streams (temperature above zero) out of a shared round's batched head.
pub fn sampledHeads() bool {
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_SAMPLED_HEADS", true) catch true;
}

/// TF_FLASHNEXT_DEPTH_LOG=1: every 200 draft calls, the drafts a stream got by round width (streams drafting together).
var depth_hist: [5][max_hist]u64 = @splat(@splat(0));
var depth_calls: u64 = 0;
const max_hist = 17;

/// A round's greedy chains: depth (main's 6 past `wideStreams()` drafting) and the configured stop.
pub const Rule = struct { greedy: usize, greedy_stop: f64 };

pub fn rule(self: anytype, width: usize) Rule {
    var greedy = if (width <= wideStreams()) self.depth_greedy else @min(self.depth_greedy, mtp.default_depth);
    if (width >= 2) if (greedyRowBudget()) |budget| {
        const cap = @max(@as(usize, 1), budget / width -| 1);
        greedy = @min(greedy, cap);
    };
    const stop = self.confidence;
    return .{ .greedy = greedy, .greedy_stop = stop };
}

/// Optional verify-row budget across concurrent greedy streams (TF_THOR_GREEDY_ROW_BUDGET, e.g. 40 or 48 to fit BM=48).
fn greedyRowBudget() ?usize {
    const raw = std.c.getenv("TF_THOR_GREEDY_ROW_BUDGET") orelse return null;
    const v = std.fmt.parseInt(usize, std.mem.span(raw), 10) catch return null;
    return if (v >= 2) v else null;
}

/// Default Thor MTP batch-scaled depth ladder [C2, C3-4, C5-8, C9+]; C1 stays untouched at engine defaults (8/6).
pub const default_thor_mtp_ladder: [4]usize = .{ 7, 3, 2, 1 };

pub fn parseMtpLadder(raw: ?[]const u8) ?[4]usize {
    const s = raw orelse return default_thor_mtp_ladder;
    if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return null;
    if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return default_thor_mtp_ladder;
    var out = default_thor_mtp_ladder;
    var it = std.mem.splitScalar(u8, s, ',');
    var i: usize = 0;
    while (it.next()) |tok| : (i += 1) {
        if (i >= 4) return default_thor_mtp_ladder;
        const v = std.fmt.parseInt(usize, std.mem.trim(u8, tok, " \t"), 10) catch return default_thor_mtp_ladder;
        if (v == 0 or v > mtp.max_chain) return default_thor_mtp_ladder;
        out[i] = v;
    }
    return if (i == 4) out else default_thor_mtp_ladder;
}

/// Apply batch-scaled MTP cap for width >= 2 (C1 stays untouched); keeps C1..C16 <= 32 verify rows in one pass.
pub fn ladderCap(width: usize, base: usize, ladder: ?[4]usize) usize {
    if (width <= 1) return base;
    const l = ladder orelse return base;
    const rung: usize = if (width <= 2) 0 else if (width <= 4) 1 else if (width <= 8) 2 else 3;
    return @min(base, l[rung]);
}

/// Per-stream MTP draft cap for a round of `width` streams (Thor defaults to batch-scaled ladder; TF_THOR_MTP_DEPTH_LADDER=0 disables).
pub fn depthCap(self: anytype, width: usize, sm: ?mtp.Sampling) usize {
    const rl = rule(self, width);
    const base = mtp.depthFor(sm, self.depth, rl.greedy);
    const SelfT = switch (@typeInfo(@TypeOf(self))) {
        .pointer => |p| p.child,
        else => @TypeOf(self),
    };
    const is_thor = if (@hasField(SelfT, "engine")) self.engine.batch_k.thor != null else false;
    if (!is_thor) return base;
    const raw = if (std.c.getenv("TF_THOR_MTP_DEPTH_LADDER")) |v| std.mem.span(v) else null;
    return ladderCap(width, base, parseMtpLadder(raw));
}

/// A chain's stop rule: a greedy stream's from the round, a sampled stream's always the engine's.
pub fn stopFor(self: anytype, r: Rule, sm: ?mtp.Sampling) f64 {
    return if (mtp.isSampled(sm)) self.confidence else r.greedy_stop;
}

/// TF_FLASHNEXT_GREEDY_WIDE: the round width (streams drafting together) up to which greedy chains keep their depth.
pub const default_wide: usize = 4;
fn wideStreams() usize {
    return @import("sys").environment.read(usize, "TF_FLASHNEXT_GREEDY_WIDE", default_wide) catch default_wide;
}

/// Requests without trees or media drafted together: draftFn's rollbacks, one head pass a step; `done` marks them.
pub fn batched(self: anytype, requests: []const be.DraftRequest, done: []bool) !void {
    const rl = rule(self, requests.len);
    var ds: [mtp_ops.max_lanes]*mtp.Draft = undefined;
    var nexts: [mtp_ops.max_lanes][]const u32 = undefined;
    var firsts: [mtp_ops.max_lanes][1]u32 = undefined;
    var rows: [mtp_ops.max_lanes]u64 = undefined;
    var counts: [mtp_ops.max_lanes]usize = undefined;
    var positions: [mtp_ops.max_lanes]u64 = undefined;
    var sms: [mtp_ops.max_lanes]?mtp.Sampling = undefined;
    var stops: [mtp_ops.max_lanes]f64 = undefined;
    var outs: [mtp_ops.max_lanes]*mtp.Chain = undefined;
    var which: [mtp_ops.max_lanes]usize = undefined;
    var rseqs: [mtp_ops.max_lanes]*@import("cuda_prompt.zig").Seq = undefined;
    var rds: [mtp_ops.max_lanes]*mtp.Draft = undefined;
    var rkeeps: [mtp_ops.max_lanes]usize = undefined;
    var nr: usize = 0;
    for (requests) |r| {
        if (r.lanes != null) continue;
        if (mtp.isSampled(r.stream.sampling) and !sampledHeads()) continue;
        const l = try self.lane(r.stream);
        const d = if (l.draft) |*x| x else continue;
        if (d.media != null) continue;
        if (r.rows) |path| {
            for (path, 0..) |row, i| if (row != i) return error.TreesNotBuilt;
            if (r.follow.len < path.len) return error.PositionMismatch;
        }
        const kp = if (r.rows) |path| path.len else d.rows;
        if (self.ranks == null and d.log != null and d.open and kp > 0 and kp < d.rows and nr < mtp_ops.max_lanes) {
            rseqs[nr] = &l.seq;
            rds[nr] = d;
            rkeeps[nr] = kp;
            nr += 1;
        } else if (r.rows) |path| {
            try self.ops().rollback(&l.seq, d, path.len);
        } else if (d.open) {
            try self.ops().rollback(&l.seq, d, d.rows);
        }
    }
    if (nr > 0) try self.ops().rollbackLateMany(rseqs[0..nr], rds[0..nr], rkeeps[0..nr]);
    var hists: [mtp_ops.max_lanes][2]i64 = undefined;
    var ptoks: [mtp_ops.max_lanes]u32 = undefined;
    var n: usize = 0;
    for (requests, 0..) |r, ri| {
        if (r.lanes != null) continue;
        if (mtp.isSampled(r.stream.sampling) and !sampledHeads()) continue;
        const l = try self.lane(r.stream);
        const d = if (l.draft) |*x| x else continue;
        if (d.media != null) continue;
        if (r.position != l.seq.fed + 1) return error.PositionMismatch;
        const room = l.seq.cap - l.seq.fed - 1;
        counts[n] = @min(@min(r.depth, depthCap(self, requests.len, r.stream.sampling)), room);
        if (r.rows) |path| {
            nexts[n] = r.follow[0..path.len];
            rows[n] = d.streams.ptr;
        } else {
            firsts[n] = .{self.value(r.first orelse return error.NoFirstToken)};
            nexts[n] = &firsts[n];
            rows[n] = d.prompt_last;
        }
        hists[n] = l.seq.history;
        ptoks[n] = nexts[n][nexts[n].len - 1];
        ds[n] = d;
        positions[n] = r.position;
        sms[n] = r.stream.sampling;
        stops[n] = stopFor(self, rl, r.stream.sampling);
        outs[n] = &l.chain;
        which[n] = ri;
        n += 1;
    }
    if (n < 2) {
        // one stream: it drafts alone below (its rollback is idempotent)
        return;
    }
    const SelfT = @TypeOf(self.*);
    const has_ngram = comptime blk: {
        if (!@hasField(SelfT, "engine")) break :blk false;
        const ET = @FieldType(SelfT, "engine");
        const Inner = switch (@typeInfo(ET)) {
            .pointer => |p| p.child,
            else => ET,
        };
        break :blk @hasField(Inner, "ngram");
    };
    if (has_ngram and self.engine.ngram.direct != null) {
        @import("cuda_ple_gather_lanes.zig").warmTokens(&self.engine.ngram, hists[0..n], ptoks[0..n], null);
    }
    try self.ops().draftMany(ds[0..n], nexts[0..n], rows[0..n], counts[0..n], positions[0..n], sms[0..n], stops[0..n], outs[0..n]);
    for (which[0..n]) |ri| done[ri] = true;
    if (has_ngram and self.engine.ngram.direct != null) {
        var chains: [mtp_ops.max_lanes][]const u32 = undefined;
        for (outs[0..n], 0..) |ch, k| chains[k] = ch.slice();
        @import("cuda_ple_gather_lanes.zig").warmTokens(&self.engine.ngram, hists[0..n], ptoks[0..n], chains[0..n]);
    }
}

/// TF_FLASHNEXT_DEPTH_LOG=1: each stream's chain length by how many streams drafted together.
pub fn depthLog(self: anytype, requests: []const be.DraftRequest) void {
    const v = std.c.getenv("TF_FLASHNEXT_DEPTH_LOG") orelse return;
    if (!std.mem.eql(u8, std.mem.span(v), "1")) return;
    const w = @min(requests.len, 5) - 1;
    for (requests) |r| {
        const l = self.lane(r.stream) catch continue;
        depth_hist[w][@min(l.chain.n, max_hist - 1)] += 1;
    }
    depth_calls += 1;
    if (depth_calls % 200 != 0) return;
    for (depth_hist, 1..) |row, width| {
        var any: u64 = 0;
        for (row) |c| any += c;
        if (any == 0) continue;
        std.debug.print("DEPTH width={d}{s}", .{ width, if (width == 5) "+" else "" });
        for (row, 0..) |c, d| if (c > 0) std.debug.print(" {d}:{d}", .{ d, c });
        std.debug.print("\n", .{});
    }
}

test {
    _ = @import("cuda_lanes_draft_test.zig");
}
