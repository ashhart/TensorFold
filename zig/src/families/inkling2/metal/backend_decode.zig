//! Inkling 2 Mini queue/verify orchestration, including opt-in host timing around GPU readback and draws.
const std = @import("std");
const lanes = @import("lanes");
const st = @import("state.zig");
const fwd = @import("forward.zig");
const sample = @import("sample.zig");
const flight = @import("flight.zig");
const commit = @import("commit.zig");
const be = lanes.backend;
const mtl = @import("metal");
const draws = @import("draw.zig");
const prof = @import("profile.zig");
const policy = @import("gpu_tokens_policy.zig");
const pgmd = @import("../pgmd.zig");

/// Compute the PGMD lock for row `r` of a verify window (handling both chain and tree parents).
fn pgmdWindowLock(stream: *const lanes.Stream, tokens: []const u32, parents: ?[]const i32, r: usize, vocab: usize) pgmd.Lock {
    var extra_buf: [st.window_rows]u32 = undefined;
    var extra_len: usize = 0;
    if (parents) |ps| {
        var rev: [st.window_rows]u32 = undefined;
        var rev_len: usize = 0;
        var cur: usize = r;
        while (cur > 0 and rev_len < rev.len) {
            rev[rev_len] = tokens[cur - 1];
            rev_len += 1;
            const p = ps[cur];
            if (p <= 0) break;
            cur = @intCast(p);
        }
        for (0..rev_len) |j| extra_buf[j] = rev[rev_len - 1 - j];
        extra_len = rev_len;
    } else {
        extra_len = @min(r, tokens.len);
        @memcpy(extra_buf[0..extra_len], tokens[0..extra_len]);
    }
    return pgmd.lockAt(stream.context.items, extra_buf[0..extra_len], stream.prompt_len, stream.decode_spans, vocab);
}

/// The lock for `queue`'s draw after `token` at `position`: a landed draw is uncommitted, a pending token committed.
fn pgmdQueueLock(stream: *const lanes.Stream, token: u32, position: u64, vocab: usize) pgmd.Lock {
    const fed = stream.context.items[0..@min(stream.context.items.len, position - 1)];
    return pgmd.lockAt(fed, &.{token}, stream.prompt_len, stream.decode_spans, vocab);
}

fn started(self: anytype) f64 {
    return if (self.profile != null) prof.now() else 0;
}

fn host(self: anytype, kind: prof.Host, start: f64) void {
    if (self.profile) |*p| p.host(kind, prof.now() - start);
}

fn profiler(self: anytype) ?*prof.Profiler {
    return if (self.profile) |*p| p else null;
}

fn finish(self: anytype, start: f64) void {
    if (self.profile) |*p| _ = p.step(prof.now() - start);
}
fn noteRead(self: anytype) void {
    if (self.profile) |*p| p.noteRead();
}
pub fn queue(self: anytype, stream: *lanes.Stream, what: be.Feed, position: u64) !u64 {
    const decode_start = started(self);
    try self.ring.check();
    const cache = try self.cacheOf(stream);
    if (position != cache.len + 1 or cache.pending != null) return error.InvalidInklingPosition;
    if (cache.len + 1 > cache.capacity) return error.Inkling2ContextFull;
    const pgmd_active = pgmd.enabled() and stream.sampling != null and stream.sampling.?.temperature > 0.0;
    if (pgmd_active or !policy.request(self.options.gpu_tokens, self.prepared, self.drafter != null, stream)) {
        try self.ring.drain();
        const token = switch (what) {
            .handle => |h| blk: {
                const read_start = started(self);
                const token = try self.ring.read(h, self.vocab());
                host(self, .read, read_start);
                break :blk token;
            },
            .value => |v| v,
        };
        if (token >= self.vocab()) return error.InvalidInklingToken;
        const generation = if (self.prepared) self.nextTapGeneration() else 0;
        const taps: ?st.Ref = if (self.prepared) .{ .buf = self.scratch.taps.? } else null;
        _ = self.nextVerifyGeneration();
        // T=0 always, and drafted unconstrained rows, draw on the GPU over the logits it just wrote.
        const draw_how = sample.drawHow(stream.sampling, position);
        const gpu_pick = draw_how == .greedy or policy.verifyDraws(self.prepared, self.drafter != null, stream);
        const pick: ?sample.Draw = if (gpu_pick) .{ .how = draw_how, .out = .{ .buf = self.scratch.picks } } else null;
        try fwd.run(self.model, &self.scratch, cache, &.{token}, .{ .taps = taps, .decode = true, .draw = pick, .profile = profiler(self) });
        if (self.prepared) cache.tap = .{ .buf = self.scratch.taps, .start = @intCast(cache.len), .rows = 1, .gen = generation };
        cache.len += 1;
        noteRead(self);
        const draw_start = started(self);
        var next = if (gpu_pick) self.scratch.picks.slice(u32, 1)[0] else try self.draw(self.logits(cache), stream.sampling, position, &.{});
        if (pgmd_active and draw_how != .greedy) {
            const lock = pgmdQueueLock(stream, token, position, self.vocab());
            if (lock != .none) if (draws.pgmdMajorityOverride(self.logits(cache), stream.sampling.?, lock)) |x1| {
                next = x1;
            };
        }
        const handle = self.ring.put(next);
        host(self, .sampling, draw_start);
        finish(self, decode_start);
        return handle;
    }
    switch (what) {
        .handle => |h| if (h >= self.ring.next or self.ring.next - h > flight.ring) return error.InvalidInklingTokenHandle,
        .value => |v| if (v >= self.vocab()) return error.InvalidInklingToken,
    }
    try self.ring.prepare(if (what == .value) 2 else 1);
    const generation = if (self.prepared) self.nextTapGeneration() else 0;
    const taps: ?st.Ref = if (self.prepared) .{ .buf = self.scratch.taps.? } else null;
    _ = self.nextVerifyGeneration();
    const saved_next = self.ring.next;
    errdefer self.ring.next = saved_next;
    const in = switch (what) {
        .handle => |h| h,
        .value => |v| try self.ring.takeWrite(v),
    };
    const out = try self.ring.take();
    var pieces: commit.Set(mtl) = .{};
    try fwd.run(self.model, &self.scratch, cache, &.{0}, .{
        .ids = self.ring.slotOf(in),
        .meta = self.ring.setMeta(out, cache.len),
        .decode = true,
        .draw = .{ .how = sample.drawHow(stream.sampling, position), .out = self.ring.slotOf(out) },
        .flight = &pieces,
        .taps = taps,
        .profile = profiler(self),
    });
    self.ring.flights.appendAssumeCapacity(.{ .end = out + 1, .pieces = pieces });
    if (self.prepared) cache.tap = .{ .buf = self.scratch.taps, .start = @intCast(cache.len), .rows = 1, .gen = generation };
    cache.len += 1;
    finish(self, decode_start);
    return out;
}
pub fn verify(self: anytype, windows: []const be.Window, out: []be.Verified) !void {
    const words = draws.minMaskWords(self.model.config.text.vocab);
    if (windows.len != out.len or windows.len > st.batch_rows) return error.InvalidInklingWindows;
    try self.ring.drain();
    var segments: [st.batch_rows]fwd.Segment = undefined;
    var ids: [st.batch_rows]u32 = undefined;
    var depths: [st.batch_rows]u32 = undefined;
    var draw_ops: [st.batch_rows]?sample.Draw = @splat(null);
    var any_gpu_draw = false;
    var total: usize = 0;
    var begun: usize = 0;
    errdefer for (segments[0..begun]) |seg| seg.cache.rollback(self.model.queue) catch {};
    for (windows, out, 0..) |w, o, i| {
        const rows = w.rows();
        if (rows == 0 or rows > st.window_rows or total + rows > st.batch_rows or w.held != 0 or o.sampled.len != rows or o.drafts.len != rows - 1 or w.positions.len != rows) return error.UnsupportedInklingWindow;
        if (w.masks.len != 0 and w.masks.len != rows * words) return error.InvalidInklingMasks;
        const cache = try self.cacheOf(w.stream);
        if (cache.pending != null) return error.InklingWindowAlreadyOpen;
        if (w.parents) |ps| {
            if (ps.len != rows) return error.UnsupportedInklingWindow;
            try st.validateParents(ps, depths[total..][0..rows]);
            for (w.positions, depths[total..][0..rows]) |p, d| if (p != cache.len + d + 1) return error.InvalidInklingPosition;
        } else {
            for (w.positions, 0..) |p, r| if (p != cache.len + r + 1) return error.InvalidInklingPosition;
        }
        if (gpuDraws(self, w.stream) and w.masks.len == 0) {
            for (w.positions, 0..) |p, r| {
                draw_ops[total + r] = .{ .how = sample.drawHow(w.stream.sampling, p), .out = .{ .buf = self.scratch.picks, .off = (total + r) * 4 } };
            }
            any_gpu_draw = true;
        }
        segments[i] = .{ .cache = cache, .rows = rows, .parents = w.parents };
        ids[total] = w.pending;
        @memcpy(ids[total + 1 ..][0..w.tokens.len], w.tokens);
        total += rows;
    }
    for (segments[0..windows.len]) |seg| {
        if (seg.parents) |ps| {
            if (st.isChain(ps)) try seg.cache.beginStage(seg.rows) else try seg.cache.beginTree(self.model.queue, seg.rows, ps);
        } else try seg.cache.beginStage(seg.rows);
        begun += 1;
    }
    const verify_gen = self.nextVerifyGeneration();
    const generation = if (self.prepared) self.nextTapGeneration() else 0;
    const taps: ?st.Ref = if (self.prepared) .{ .buf = self.scratch.taps.? } else null;
    const decode_start = started(self);
    try fwd.runShared(self.model, &self.scratch, segments[0..windows.len], ids[0..total], .{ .all = true, .draws = if (any_gpu_draw) draw_ops[0..total] else &.{}, .taps = taps, .profile = profiler(self) });
    const read_start = started(self);
    const picks = self.scratch.picks.slice(u32, total);
    const all = self.scratch.logits_all.slice(f32, total * self.vocab());
    host(self, .read, read_start);
    if (self.profile != null) for (0..total) |_| noteRead(self);
    var base: usize = 0;
    for (windows, out, segments[0..windows.len]) |w, o, seg| {
        if (self.prepared) seg.cache.tap = .{ .buf = self.scratch.taps, .off = base * st.feature_row_bytes, .start = @intCast(seg.cache.len), .rows = seg.rows, .gen = generation };
        seg.cache.logits_base = base;
        seg.cache.logits_gen = verify_gen;
        @memcpy(o.drafts, w.tokens);
        if (gpuDraws(self, w.stream) and w.masks.len == 0) {
            const pick_start = started(self);
            @memcpy(o.sampled, picks[base..][0..seg.rows]);
            host(self, .read, pick_start);
            const sample_start = started(self);
            if (pgmd.enabled()) if (w.stream.sampling) |smp| if (smp.temperature > 0.0) {
                for (0..seg.rows) |r| {
                    const lock = pgmdWindowLock(w.stream, w.tokens, w.parents, r, self.vocab());
                    if (lock != .none) {
                        const l = all[(base + r) * self.vocab() ..][0..self.vocab()];
                        if (draws.pgmdMajorityOverride(l, smp, lock)) |x1| o.sampled[r] = x1;
                    }
                }
            };
            if (o.rows.len == seg.rows) for (0..seg.rows) |r| {
                o.rows[r] = draws.logprobRow(all[(base + r) * self.vocab() ..][0..self.vocab()], o.sampled[r], w.stream.logprobs orelse 0);
            };
            host(self, .sampling, sample_start);
        } else for (0..seg.rows) |r| {
            const sample_start = started(self);
            const l = all[(base + r) * self.vocab() ..][0..self.vocab()];
            o.sampled[r] = try self.draw(l, w.stream.sampling, w.positions[r], draws.maskRow(w.masks, words, r));
            if (pgmd.enabled() and draws.maskOpen(draws.maskRow(w.masks, words, r), self.vocab())) if (w.stream.sampling) |smp| if (smp.temperature > 0.0) {
                const lock = pgmdWindowLock(w.stream, w.tokens, w.parents, r, self.vocab());
                if (lock != .none) if (draws.pgmdMajorityOverride(l, smp, lock)) |x1| {
                    o.sampled[r] = x1;
                };
            };
            if (o.rows.len == seg.rows) o.rows[r] = draws.logprobRow(l, o.sampled[r], w.stream.logprobs orelse 0);
            host(self, .sampling, sample_start);
        }
        base += seg.rows;
    }
    finish(self, decode_start);
}

/// Unconstrained verify rows draw on GPU with token flights or a drafter/tap consumer; T=0 greedy always uses GPU.
fn gpuDraws(self: anytype, stream: *lanes.Stream) bool {
    return policy.request(self.options.gpu_tokens, self.prepared, self.drafter != null, stream) or
        policy.verifyDraws(self.prepared, self.drafter != null, stream) or
        sample.drawHow(stream.sampling, 0) == .greedy;
}

test "PGMD queue and verify read the same history: landed, pending and window rows" {
    const t = std.testing;
    const r = pgmd.inkling2_roles;
    const vocab = 250000;
    const Case = struct { prompt: []const u32, emitted: []const u32, token: u32, want: pgmd.Lock };
    const cases = [_]Case{
        // `token` closes the thought: answer phase, NOVEL locks (the history without it is still thinking).
        .{ .prompt = &.{ r.user, r.text, 10, 11, r.end }, .emitted = &.{ r.model, r.thinking, 5, 6 }, .token = r.end, .want = .lock_any },
        // `token` makes a period-1 run: SELF stays unlocked (the history without it is NOVEL).
        .{ .prompt = &.{ r.user, r.text, 10, 11, r.end, r.model, r.text }, .emitted = &.{ 3, 7, 7 }, .token = 7, .want = .none },
        // counted once `token` is NOVEL and locks (counted twice it would make a SELF run).
        .{ .prompt = &.{ r.user, r.text, 10, 11, r.end, r.model, r.text }, .emitted = &.{ 3, 7 }, .token = 7, .want = .lock_any },
    };
    for (cases) |c| {
        var s = try lanes.Stream.init(t.allocator, .{ .id = "pgmd", .prompt = c.prompt, .max_new = 64 });
        defer s.deinit(t.allocator);
        _ = try s.commit(t.allocator, c.emitted, &.{});
        const n: u64 = s.context.items.len;
        // land(): the draw is fed at n + 1 before it commits
        const landed = pgmdQueueLock(&s, c.token, n + 1, vocab);
        // verify: row 1 after the pending token, chain and tree
        const chain = pgmdWindowLock(&s, &.{c.token}, null, 1, vocab);
        const tree = pgmdWindowLock(&s, &.{c.token}, &.{ -1, 0 }, 1, vocab);
        // engine verify -> pipe: the committed pending token is fed at n + 1
        _ = try s.commit(t.allocator, &.{c.token}, &.{});
        const pending = pgmdQueueLock(&s, c.token, n + 1, vocab);
        try t.expectEqual(c.want, landed);
        try t.expectEqual(c.want, chain);
        try t.expectEqual(c.want, tree);
        try t.expectEqual(c.want, pending);
    }
}

test "PGMD tree rows read only their own path, never a sibling's token" {
    const t = std.testing;
    const r = pgmd.inkling2_roles;
    const vocab = 250000;
    var s = try lanes.Stream.init(t.allocator, .{ .id = "pgmd", .prompt = &.{ r.user, r.text, 10, 11, r.end, r.model, r.text }, .max_new = 64 });
    defer s.deinit(t.allocator);
    _ = try s.commit(t.allocator, &.{ 5, 7 }, &.{});
    // rows: 0 pending, 1 = 7 and 2 = 3 both children of 0, 3 = 7 child of 1
    const tokens = [_]u32{ 7, 3, 7 };
    const parents = [_]i32{ -1, 0, 0, 1 };
    const paths = [_][]const u32{ &.{}, &.{7}, &.{3}, &.{ 7, 7 } };
    const want = [_]pgmd.Lock{ .lock_any, .lock_any, .lock_any, .none };
    for (paths, want, 0..) |path, w, row| {
        try t.expectEqual(w, pgmdWindowLock(&s, &tokens, &parents, row, vocab));
        try t.expectEqual(w, pgmd.lockAt(s.context.items, path, s.prompt_len, s.decode_spans, vocab));
    }
    // the chain reading of row 3 (7, 3, 7) would be NOVEL and lock
    try t.expectEqual(pgmd.Lock.lock_any, pgmdWindowLock(&s, &tokens, null, 3, vocab));
}
