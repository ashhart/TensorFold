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
    const extra = extra_buf[0..extra_len];
    var sim_think = stream.think_open;
    for (extra) |tok| {
        if (@as(i64, tok) == stream.think_end) sim_think = false;
    }
    const prov = pgmd.classifySplit(stream.context.items, extra, stream.prompt_len, stream.decode_spans, pgmd.inkling2_roles, pgmd.default_min_k, vocab);
    return pgmd.lockFor(prov, sim_think);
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
        // T=0: the GPU's argmax over the logits it just wrote (the scan's own pick); only the token comes back
        const greedy = sample.drawHow(stream.sampling, position) == .greedy;
        const pick: ?sample.Draw = if (greedy) .{ .how = .greedy, .out = .{ .buf = self.scratch.picks } } else null;
        try fwd.run(self.model, &self.scratch, cache, &.{token}, .{ .taps = taps, .decode = true, .draw = pick, .profile = profiler(self) });
        if (self.prepared) cache.tap = .{ .buf = self.scratch.taps, .start = @intCast(cache.len), .rows = 1, .gen = generation };
        cache.len += 1;
        noteRead(self);
        const draw_start = started(self);
        var next = if (greedy) self.scratch.picks.slice(u32, 1)[0] else try self.draw(self.logits(cache), stream.sampling, position, &.{});
        if (pgmd_active and !greedy) {
            const prov = pgmd.classify(stream.context.items, stream.prompt_len, stream.decode_spans, pgmd.inkling2_roles, pgmd.default_min_k, self.vocab());
            const lock = pgmd.lockFor(prov, stream.think_open);
            if (lock != .none) {
                const inv_t: f32 = @floatCast(1.0 / stream.sampling.?.temperature);
                if (draws.pgmdMajorityOverride(self.logits(cache), inv_t, lock)) |x1| next = x1;
            }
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
                const inv_t: f32 = @floatCast(1.0 / smp.temperature);
                for (0..seg.rows) |r| {
                    const lock = pgmdWindowLock(w.stream, w.tokens, w.parents, r, self.vocab());
                    if (lock != .none) {
                        const l = all[(base + r) * self.vocab() ..][0..self.vocab()];
                        if (draws.pgmdMajorityOverride(l, inv_t, lock)) |x1| o.sampled[r] = x1;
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
            if (pgmd.enabled() and w.masks.len == 0) if (w.stream.sampling) |smp| if (smp.temperature > 0.0) {
                const lock = pgmdWindowLock(w.stream, w.tokens, w.parents, r, self.vocab());
                if (lock != .none) {
                    const inv_t: f32 = @floatCast(1.0 / smp.temperature);
                    if (draws.pgmdMajorityOverride(l, inv_t, lock)) |x1| o.sampled[r] = x1;
                }
            };
            if (o.rows.len == seg.rows) o.rows[r] = draws.logprobRow(l, o.sampled[r], w.stream.logprobs orelse 0);
            host(self, .sampling, sample_start);
        }
        base += seg.rows;
    }
    finish(self, decode_start);
}

/// A window's rows are drawn on the GPU when token flights are on, and at T=0 always: greedy reads no logits back.
fn gpuDraws(self: anytype, stream: *lanes.Stream) bool {
    return policy.request(self.options.gpu_tokens, self.prepared, self.drafter != null, stream) or sample.drawHow(stream.sampling, 0) == .greedy;
}
