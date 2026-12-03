//! Decision scoring (.score) and trunk-shared multi-branch scoring (.decide) for Dory 1.0 on Metal.
const std = @import("std");
const mtl = @import("metal");
const st = @import("metal_state.zig");
const snap_mod = @import("metal_snap.zig");
const fwd = @import("metal_run.zig");
const backend = @import("metal_backend.zig");

const Metal = backend.Metal;

/// Validate a single `.score` request before touching the GPU.
pub fn checkScore(prompt: []const u32, labels: []const u32, logits: []const f64, capacity: usize, vocab: usize) !void {
    if (prompt.len == 0 or prompt.len > capacity) return error.PromptOutsideContext;
    for (prompt) |t| if (t >= vocab) return error.InvalidDoryToken;
    if (labels.len == 0 or labels.len != logits.len) return error.BadLabels;
    for (labels) |t| if (t >= vocab) return error.LabelOutsideVocabulary;
}

/// Validate a `.decide` request before touching the GPU; sets `problem` and returns `error.Refused` on client errors.
pub fn checkDecision(
    trunk: []const u32,
    branches: []const []const u32,
    counts: []const usize,
    labels: []const u32,
    logits: []const f64,
    capacity: usize,
    vocab: usize,
    problem: *[]const u8,
) error{Refused}!struct { max_len: usize, max_branch: usize } {
    if (branches.len == 0 or counts.len != branches.len) {
        problem.* = "a decision requires at least one branch with a matching label count";
        return error.Refused;
    }
    for (trunk) |t| if (t >= vocab) {
        problem.* = "a prompt holds a token outside the vocabulary";
        return error.Refused;
    };
    var total_labels: usize = 0;
    var max_len: usize = 0;
    var max_branch: usize = 0;
    for (branches, counts) |b, n| {
        if (b.len == 0) {
            problem.* = "a decision branch must not be empty";
            return error.Refused;
        }
        if (trunk.len + b.len > capacity) {
            problem.* = "a decision sequence does not fit the context window";
            return error.Refused;
        }
        for (b) |t| if (t >= vocab) {
            problem.* = "a prompt holds a token outside the vocabulary";
            return error.Refused;
        };
        if (n == 0) {
            problem.* = "a decision branch requires at least one label";
            return error.Refused;
        }
        total_labels += n;
        max_len = @max(max_len, trunk.len + b.len);
        max_branch = @max(max_branch, b.len);
    }
    if (total_labels != labels.len or logits.len != labels.len) {
        problem.* = "branch label counts do not match labels or logits";
        return error.Refused;
    }
    for (labels) |t| if (t >= vocab) {
        problem.* = "a label is outside the vocabulary";
        return error.Refused;
    };
    return .{ .max_len = max_len, .max_branch = max_branch };
}

/// Exact float64 logsumexp of one fp32 logit row; refuses non-finite logits.
pub fn logsumexpF32(row: []const f32) !f64 {
    if (row.len == 0) return error.NonFiniteScore;
    var top: f64 = -std.math.inf(f64);
    for (row) |x| {
        const v: f64 = x;
        if (!std.math.isFinite(v)) return error.NonFiniteScore;
        top = @max(top, v);
    }
    var sum: f64 = 0;
    for (row) |x| sum += @exp(@as(f64, x) - top);
    const lse = top + @log(sum);
    if (!std.math.isFinite(lse)) return error.NonFiniteScore;
    return lse;
}

/// Copy requested label logits from fp32 `row` into f64 `out`, refusing non-finite values.
fn extractLabels(row: []const f32, labels: []const u32, out: []f64) !void {
    for (labels, out) |t, *dst| {
        const v: f64 = row[t];
        if (!std.math.isFinite(v)) return error.NonFiniteScore;
        dst.* = v;
    }
}

/// Feed `ids` into `cache` starting at `cache.len`; writes the final row's fp32 logits when `want_logits`.
fn feedScore(self: *Metal, cache: *st.Cache, ids: []const u32, want_logits: bool) !void {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const max_chunk: usize = self.model.prompt_rows;
    var at: usize = 0;
    while (at < ids.len) {
        const end = @min(ids.len, at + max_chunk);
        const chunk = ids[at..end];
        const last = want_logits and end == ids.len;
        const s = if (chunk.len > self.model.batch_rows or (chunk.len > st.window_rows and self.prompt != null))
            try self.ensurePrompt()
        else
            &self.scratch;
        @memcpy(s.ids.slice(u32, chunk.len), chunk);
        const cb = self.model.queue.commandBuffer();
        try fwd.encode(cb, self.model, s, &.{.{ .cache = cache, .p0 = cache.len, .rows = chunk.len }}, .{
            .head0 = if (last) chunk.len - 1 else 0,
            .heads = if (last) 1 else 0,
            .logits_dst = if (last) fwd.b(cache.logits) else null,
        });
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.log.err("dory score forward failed: {s}", .{msg});
            return error.GpuFailed;
        }
        cache.len += chunk.len;
        at = end;
    }
}

/// Score `labels` at the final row of `prompt`; returns full-vocabulary float64 logsumexp when `mass`, else 0.
pub fn score(self: *Metal, prompt: []const u32, labels: []const u32, logits: []f64, mass: bool) !f64 {
    const vocab = self.model.config.vocab;
    try checkScore(prompt, labels, logits, self.options.capacity, vocab);
    try self.drainInFlight();
    var cache = try st.Cache.init(self.model.device, self.model.config, self.model.sched, prompt.len, self.model.sliding_ring);
    defer cache.deinit();
    cache.setResident(self.follow);
    try feedScore(self, &cache, prompt, true);
    const row = cache.logits.slice(f32, vocab);
    try extractLabels(row, labels, logits);
    return if (mass) try logsumexpF32(row) else 0;
}

/// Score every branch after a shared `trunk` in one reusable cache, sharing trunk KV on per_loop caches.
pub fn decide(
    self: *Metal,
    trunk: []const u32,
    branches: []const []const u32,
    counts: []const usize,
    labels: []const u32,
    logits: []f64,
    problem: *[]const u8,
) !void {
    const c = self.model.config;
    const vocab = c.vocab;
    const shape = try checkDecision(trunk, branches, counts, labels, logits, self.options.capacity, vocab, problem);
    try self.drainInFlight();
    var cache = try st.Cache.init(self.model.device, c, self.model.sched, shape.max_len, self.model.sliding_ring);
    defer cache.deinit();
    cache.setResident(self.follow);

    const share_trunk = trunk.len > 0 and branches.len > 1;
    var at: usize = 0;
    if (share_trunk) {
        try feedScore(self, &cache, trunk, false);
        const live_trunk = trunk.len - snap_mod.slidingLo(c, trunk.len);
        const need_snap = live_trunk + shape.max_branch > self.model.sliding_ring;
        var saved: ?snap_mod.Snap = if (need_snap)
            try snap_mod.save(self.gpa, self.model.device, self.model.queue, c, self.model.sched, &cache)
        else
            null;
        defer if (saved) |*sn| sn.deinit();
        if (saved) |*sn| sn.setResident(self.follow);

        for (branches, counts, 0..) |b, n, bi| {
            if (bi > 0) {
                if (saved) |*sn| {
                    try snap_mod.restore(self.gpa, self.model.queue, c, self.model.sched, sn, &cache);
                } else {
                    cache.len = trunk.len;
                }
            }
            try feedScore(self, &cache, b, true);
            try extractLabels(cache.logits.slice(f32, vocab), labels[at..][0..n], logits[at..][0..n]);
            at += n;
        }
        return;
    }

    const joined: []u32 = if (trunk.len > 0) try self.gpa.alloc(u32, shape.max_len) else &.{};
    defer if (trunk.len > 0) self.gpa.free(joined);
    if (trunk.len > 0) @memcpy(joined[0..trunk.len], trunk);
    for (branches, counts) |b, n| {
        cache.len = 0;
        const seq = if (trunk.len > 0) blk: {
            @memcpy(joined[trunk.len..][0..b.len], b);
            break :blk joined[0 .. trunk.len + b.len];
        } else b;
        try feedScore(self, &cache, seq, true);
        try extractLabels(cache.logits.slice(f32, vocab), labels[at..][0..n], logits[at..][0..n]);
        at += n;
    }
}

test "Dory Metal score logsumexp matches f64 reference and refuses non-finite rows" {
    const row = [_]f32{ 1.0, 2.0, 1.0 };
    const want = 2.0 + @log(1.0 + 2.0 * @exp(@as(f64, -1.0)));
    try std.testing.expectApproxEqRel(want, try logsumexpF32(&row), 1e-15);
    try std.testing.expectError(error.NonFiniteScore, logsumexpF32(&.{ 1.0, std.math.inf(f32) }));
    try std.testing.expectError(error.NonFiniteScore, logsumexpF32(&.{ 1.0, std.math.nan(f32) }));
    try std.testing.expectError(error.NonFiniteScore, logsumexpF32(&.{}));
}

test "Dory Metal score and decision validation refuse bad inputs before GPU work" {
    var out: [2]f64 = undefined;
    try checkScore(&.{ 1, 2 }, &.{ 3, 4 }, &out, 8, 10);
    try std.testing.expectError(error.PromptOutsideContext, checkScore(&.{}, &.{ 3, 4 }, &out, 8, 10));
    try std.testing.expectError(error.PromptOutsideContext, checkScore(&.{ 1, 2, 3 }, &.{ 3, 4 }, &out, 2, 10));
    try std.testing.expectError(error.InvalidDoryToken, checkScore(&.{10}, &.{ 3, 4 }, &out, 8, 10));
    try std.testing.expectError(error.BadLabels, checkScore(&.{1}, &.{}, out[0..0], 8, 10));
    try std.testing.expectError(error.BadLabels, checkScore(&.{1}, &.{3}, &out, 8, 10));
    try std.testing.expectError(error.LabelOutsideVocabulary, checkScore(&.{1}, &.{ 3, 10 }, &out, 8, 10));

    var prob: []const u8 = "";
    const ok = try checkDecision(&.{ 1, 2 }, &.{ &.{3}, &.{ 4, 5 } }, &.{ 1, 1 }, &.{ 6, 7 }, &out, 8, 10, &prob);
    try std.testing.expectEqual(@as(usize, 4), ok.max_len);
    try std.testing.expectEqual(@as(usize, 2), ok.max_branch);
    try std.testing.expectError(error.Refused, checkDecision(&.{1}, &.{}, &.{}, &.{}, out[0..0], 8, 10, &prob));
    try std.testing.expect(prob.len > 0);
    try std.testing.expectError(error.Refused, checkDecision(&.{1}, &.{&.{}}, &.{1}, &.{2}, out[0..1], 8, 10, &prob));
    try std.testing.expectError(error.Refused, checkDecision(&.{ 1, 2 }, &.{&.{ 3, 4 }}, &.{1}, &.{2}, out[0..1], 3, 10, &prob));
    try std.testing.expectError(error.Refused, checkDecision(&.{1}, &.{&.{2}}, &.{1}, &.{10}, out[0..1], 8, 10, &prob));
}
