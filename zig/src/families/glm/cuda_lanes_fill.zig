//! TF_GLM_MULTI_FILL: batched prefill_many over fresh, marked and resumed prompts, a piece a pass.
const std = @import("std");
const lanes = @import("lanes");
const engine = @import("cuda_engine.zig");
const pieces_mod = @import("cuda_prompt_pieces.zig");
const prompt_cuts = @import("cuda_prompt_cuts.zig");
const share_mod = @import("cuda_share.zig");
const Lanes = @import("cuda_lanes.zig").Lanes;

const max = engine.max_together;

/// The steps vtable with batched fresh prompts (open.batchable's many_rows); MULTI_FILL's adds many_resumed.
pub const steps_many_vt: lanes.backend.Backend.VTable = vt: {
    var v = Lanes.steps_vt;
    v.prefill_many = Lanes.prefillManyFn;
    v.many_rows = @intCast(engine.prompt_rows);
    break :vt v;
};
/// TF_GLM_MULTI_FILL takes at most this many prompts a call: small calls hold early prompts back less.
pub const multi_max = 2;

/// TF_GLM_MULTI_FILL: resumed prompts join batched passes too, a pair a call, in one pass.
pub const steps_multi_vt: lanes.backend.Backend.VTable = vt: {
    var v = steps_many_vt;
    v.many_resumed = true;
    v.many_max = multi_max;
    v.prefill_many = multiFn;
    break :vt v;
};

/// Eligibility for fresh-prompt batching (keeps nothing at request start).
pub fn canBatch(s: anytype) bool {
    return s.prompt_logprobs == null and s.images.len == 0 and s.reuse.saved == null and s.prompt_len <= engine.prompt_rows and s.chunks.len == 0;
}

/// The stepped vtable rank 0 runs; a pass kept alone (a shared store, untiled or local shares) takes null.
fn pick(many: bool, multi: bool, shared: bool, tiled: bool, local_shares: usize, opted: bool) ?*const lanes.backend.Backend.VTable {
    if (shared and opted) std.log.info("TF_KV_SHARE keeps a prompt pass alone: prompts fill one a time, TF_GLM_PROMPT_MANY and TF_GLM_MULTI_FILL batch nothing", .{});
    if (shared or !tiled or local_shares > 0) return null;
    return if (multi) &steps_multi_vt else if (many) &steps_many_vt else null;
}

/// Rank 0's read: MULTI_FILL (default on, `0` off) wins; PROMPT_MANY (default off) counts only when MULTI_FILL is `0`.
pub fn fromEnv(shared: bool, tiled: bool, local_shares: usize) !?*const lanes.backend.Backend.VTable {
    const env = @import("sys").environment;
    const ranks = @import("cuda_ranks.zig");
    // read as the raw parse, not value(): unset and blank keep the default and an explicit =1 must be told from it
    const many = try env.parse("TF_GLM_PROMPT_MANY", ranks.environment("TF_GLM_PROMPT_MANY"));
    const multi = try env.parse("TF_GLM_MULTI_FILL", ranks.environment("TF_GLM_MULTI_FILL"));
    return pick(
        (many orelse 0) != 0,
        if (multi) |n| n != 0 else true, // unset and blank keep the default: on
        shared,
        tiled,
        local_shares,
        (many orelse 0) != 0 or (multi orelse 0) != 0, // an explicit opt-in, not the default (the TF_KV_SHARE startup line only fires for one)
    );
}

/// MULTI_FILL's prefill_many: the pieces pass, else the fresh-prompt batch; multi-pass prompts go one at a time.
fn multiFn(ptr: *anyopaque, ss: []const *lanes.Stream) anyerror!bool {
    const self: *Lanes = @ptrCast(@alignCast(ptr));
    if (!onePass(ss)) return false;
    if (self.x.e.m.tiled and !self.x.e.c.kv_ranks and ss.len <= max and share_mod.of(self.x.e) == null and try multiFill(self, ss)) return true;
    return Lanes.prefillManyFn(ptr, ss);
}

/// Prompt taken by a batched pass: text only (no logprobs, images or request starts), one chunk past kept state.
pub fn admits(s: anytype) bool {
    const rows = if (s.reuse.saved != null) s.prompt_len -| s.reuse.at else s.prompt_len;
    return s.prompt_logprobs == null and s.images.len == 0 and s.chunks.len == 0 and rows <= engine.prompt_rows;
}

/// The prompts' rows past their kept states fit one pass (prompt_rows).
pub fn onePass(ss: anytype) bool {
    var rows: usize = 0;
    for (ss) |s| rows += if (s.reuse.saved != null) s.prompt_len -| s.reuse.at else s.prompt_len;
    return rows <= engine.prompt_rows;
}

/// Invariant over streams as opens left them: a null resume (stale snapshot) stands its prompt at 0.
pub fn onePassAt(ss: anytype, at: []const usize) bool {
    var rows: usize = 0;
    for (ss, at[0..ss.len]) |s, a| rows += s.prompt_len - a;
    return rows <= engine.prompt_rows;
}

/// Where a piece from `start` ends: the chunk grid or the prompt's end (a mark inside a chunk is no cut, as solo).
pub fn cut(start: usize, len: usize) usize {
    return prompt_cuts.nextCut(len, &.{}, start);
}

/// One pass's pieces: unfinished streams by next piece's rows, shortest first, ties by place, prompt_rows cap.
pub const Pick = struct { who: usize, end: usize };
pub fn plan(lens: []const usize, at: []const usize, out: *[max]Pick) usize {
    var order: [max]usize = undefined; // the unfinished streams, by their next piece's rows then their place
    var ends: [max]usize = undefined;
    var n: usize = 0;
    for (lens, at, 0..) |len, a, i| {
        if (a >= len) continue;
        ends[i] = cut(a, len);
        var j = n;
        while (j > 0 and ends[order[j - 1]] - at[order[j - 1]] > ends[i] - a) : (j -= 1) order[j] = order[j - 1];
        order[j] = i;
        n += 1;
    }
    var rows: usize = 0;
    var k: usize = 0;
    for (order[0..n]) |i| {
        const r = ends[i] - at[i];
        if (k > 0 and rows + r > engine.prompt_rows) break; // shortest first: the rest are longer still
        out[k] = .{ .who = i, .end = ends[i] };
        rows += r;
        k += 1;
    }
    return k;
}

/// A pass is refused before any stream opens: untiled, too many streams, or local shares (full GLM-5.3 at TP=1).
pub fn refuses(tiled: bool, streams: usize, local_shares: usize) bool {
    return !tiled or streams > max or local_shares > 0;
}

/// The repetition-penalty rows for each stream's first token (its prompt's last row), as many() stages them.
fn stagePenalties(self: *Lanes, ss: []const *lanes.Stream) !*@import("cuda_repetition.zig").Stage {
    const stage = try self.resetProcessors();
    for (ss) |s| try self.addProcessor(s, s.prompt_len, s.prompt(), &.{});
    return stage;
}

/// The streams' prompts through passes of pieces; false: refused before any stream opened (each then goes alone).
pub fn multiFill(self: *Lanes, ss: []const *lanes.Stream) !bool {
    if (refuses(self.x.e.m.tiled, ss.len, self.x.e.local.len)) return false;
    for (ss) |s| if (!admits(s)) return false;
    var opened: usize = 0;
    errdefer for (ss[0..opened]) |s| Lanes.releaseFn(self, s);
    var at: [max]usize = undefined; // where each prompt stands
    var from: [max]?engine.Resume = undefined; // its kept state, until its first piece restores it
    var marks: [max]?engine.Marks = undefined;
    var keeps: [max]share_mod.Keeps = undefined; // shared store mark contexts, alive through passes
    for (ss, 0..) |s, i| {
        from[i] = try self.opening(s);
        opened += 1;
        at[i] = if (from[i]) |r| r.at else 0;
        marks[i] = self.marksOf(s, &keeps[i]);
    }
    // A null resume stands its prompt cold: re-check invariant with real starts, else pass runs multi-pass.
    if (!onePassAt(ss, &at)) {
        for (ss[0..opened]) |s| Lanes.releaseFn(self, s);
        return false;
    }
    // Penalties reach first token as in many(): staged once, keyed on (slot, prompt_len); only final piece hits.
    try self.x.processors(try stagePenalties(self, ss));
    while (true) {
        var lens: [max]usize = undefined;
        for (ss, 0..) |s, i| {
            lens[i] = s.prompt_len;
        }
        var picks: [max]Pick = undefined;
        const k = plan(lens[0..ss.len], at[0..ss.len], &picks);
        if (k == 0) {
            std.log.info("multi_fill: {d} prompts filled by pieces", .{ss.len}); // served-path proof
            return true;
        }
        var pcs: [max]pieces_mod.Piece = undefined;
        var mk: [max]?engine.Marks = undefined;
        for (picks[0..k], 0..) |p, j| {
            const i = p.who;
            const ids = ss[i].prompt();
            const m = marks[i];
            const marked = at[i] > 0 and m != null and std.mem.indexOfScalar(u32, m.?.at, @intCast(at[i])) != null;
            pcs[j] = .{ .slot = self.lanes.getPtr(ss[i]).?.slot, .start = at[i], .rows = p.end - at[i], .len = ids.len, .part = ids[at[i]..@min(ids.len, p.end + 1)], .from = from[i], .mark = marked };
            mk[j] = m;
        }
        var firsts: [max]?u32 = undefined;
        try self.x.prefillPieces(pcs[0..k], mk[0..k], firsts[0..k]);
        for (picks[0..k], pcs[0..k], firsts[0..k]) |p, pc, f| {
            at[p.who] = pc.start + pc.rows;
            lanes.prefill_widths.completed(self.x.e.gpa, ss[p.who], pc.rows); // per-prompt width stat
            from[p.who] = null;
            if (f) |t| self.lanes.getPtr(ss[p.who]).?.first = self.take(t);
        }
    }
}

test "a piece ends on the chunk grid or at the prompt's end, whatever the marks" {
    const C = engine.prompt_rows;
    try std.testing.expectEqual(@as(usize, 300), cut(0, 300));
    try std.testing.expectEqual(C, cut(0, 3 * C)); // the grid, as a solo chunk fill
    try std.testing.expectEqual(2 * C, cut(C, 9 * C));
    try std.testing.expectEqual(@as(usize, 300), cut(200, 300));
}

test "multifill plan: shortest next piece first, ties by place, finished streams skipped" {
    var out: [max]Pick = undefined;
    {
        const lens = [_]usize{ 300, 100, 100, 200 };
        const at = [_]usize{ 0, 0, 0, 0 };
        try std.testing.expectEqual(@as(usize, 4), plan(&lens, &at, &out));
        const got = [_]usize{ out[0].who, out[1].who, out[2].who, out[3].who };
        try std.testing.expectEqual([_]usize{ 1, 2, 3, 0 }, got); // 100 (place 1), 100 (place 2), 200, 300
    }
    { // the first done, the second half filled (its remaining rows shortest), the third fresh
        const lens = [_]usize{ 300, 300, 300 };
        const at = [_]usize{ 300, 128, 0 };
        try std.testing.expectEqual(@as(usize, 2), plan(&lens, &at, &out));
        const got = [_]usize{ out[0].who, out[1].who };
        try std.testing.expectEqual([_]usize{ 1, 2 }, got);
    }
    { // every stream is done
        const lens = [_]usize{ 10, 20 };
        const at = [_]usize{ 10, 20 };
        try std.testing.expectEqual(@as(usize, 0), plan(&lens, &at, &out));
    }
}

test "multifill plan: the pass is capped at prompt_rows, one piece always goes" {
    const R = engine.prompt_rows;
    var out: [max]Pick = undefined;
    { // two halves of the budget fit together (the cap is a strict >, not >=)
        const lens = [_]usize{ R / 2, R / 2 };
        const at = [_]usize{ 0, 0 };
        try std.testing.expectEqual(@as(usize, 2), plan(&lens, &at, &out));
    }
    { // just over the budget: only the first goes, the rest wait for the next pass
        const lens = [_]usize{ R / 2 + 1, R / 2 + 1 };
        const at = [_]usize{ 0, 0 };
        try std.testing.expectEqual(@as(usize, 1), plan(&lens, &at, &out));
    }
    { // a lone full-width piece still goes (progress is never starved by the cap)
        const lens = [_]usize{R};
        const at = [_]usize{0};
        try std.testing.expectEqual(@as(usize, 1), plan(&lens, &at, &out));
    }
}

test "multifill plan: a mark inside a chunk is no cut (it fires only at a chunk start, as in the solo fill)" {
    var out: [max]Pick = undefined;
    const lens = [_]usize{1000};
    const at = [_]usize{0};
    try std.testing.expectEqual(@as(usize, 1), plan(&lens, &at, &out));
    try std.testing.expectEqual(@as(usize, 1000), out[0].end);
}

test "multifill admits: logprobs, images, request starts and over-long prompts fall back to solo fills" {
    const S = struct {
        prompt_len: usize,
        reuse: struct { saved: ?*const u8 = null, at: usize = 0 } = .{},
        prompt_logprobs: ?*const u8 = null,
        images: []const u8 = &.{},
        chunks: []const u32 = &.{},
    };
    const keep: u8 = 0;
    try std.testing.expect(admits(S{ .prompt_len = 10 }));
    try std.testing.expect(admits(S{ .prompt_len = engine.prompt_rows }));
    try std.testing.expect(!admits(S{ .prompt_len = engine.prompt_rows + 1 }));
    try std.testing.expect(!admits(S{ .prompt_len = 10, .prompt_logprobs = &keep }));
    try std.testing.expect(!admits(S{ .prompt_len = 10, .images = &[_]u8{1} }));
    try std.testing.expect(!admits(S{ .prompt_len = 10, .chunks = &[_]u32{5} }));
    // a resumed prompt counts only the rows past its kept state
    try std.testing.expect(admits(S{ .prompt_len = engine.prompt_rows + 5, .reuse = .{ .saved = &keep, .at = 10 } }));
    try std.testing.expect(!admits(S{ .prompt_len = 2 * engine.prompt_rows, .reuse = .{ .saved = &keep, .at = 10 } }));
}

test "multifill refuses a pass over local shares (full GLM-5.3 at TP=1) as prefillMany does, and an untiled or over-wide one" {
    try std.testing.expect(refuses(true, 2, 1));
    try std.testing.expect(refuses(false, 2, 0));
    try std.testing.expect(refuses(true, max + 1, 0));
    try std.testing.expect(!refuses(true, max, 0));
}

test "multifill takes a pair a call, in one pass: rows past the kept states fit prompt_rows, else each goes alone" {
    const S = struct { prompt_len: usize, reuse: struct { saved: ?*const u8 = null, at: usize = 0 } = .{} };
    const keep: u8 = 0;
    const R = engine.prompt_rows;
    try std.testing.expectEqual(@as(u8, 2), steps_multi_vt.many_max);
    try std.testing.expectEqual(@as(u8, 0), steps_many_vt.many_max); // PROMPT_MANY alone keeps its calls whole
    try std.testing.expect(onePass(&[_]S{ .{ .prompt_len = R / 2 }, .{ .prompt_len = R / 2 } }));
    try std.testing.expect(!onePass(&[_]S{ .{ .prompt_len = R / 2 + 1 }, .{ .prompt_len = R / 2 } }));
    // resumed: only rows past kept state count (two 10,240-token prompts kept at 10,240 minus their suffixes)
    try std.testing.expect(onePass(&[_]S{ .{ .prompt_len = 10240 + 680, .reuse = .{ .saved = &keep, .at = 10240 } }, .{ .prompt_len = 10240 + 690, .reuse = .{ .saved = &keep, .at = 10240 } } }));
    try std.testing.expect(!onePass(&[_]S{ .{ .prompt_len = 4096 + 1632, .reuse = .{ .saved = &keep, .at = 4096 } }, .{ .prompt_len = 4096 + 1792, .reuse = .{ .saved = &keep, .at = 4096 } } }));
}

test "multifill default: MULTI_FILL unset is on, =0 hands the batch to PROMPT_MANY, =1 is on" {
    const env = @import("sys").env;
    const names = [_][:0]const u8{ "TF_GLM_MULTI_FILL", "TF_GLM_PROMPT_MANY" };
    var held: [names.len]?[:0]u8 = .{ null, null };
    defer for (names, 0..) |name, i| { // a value the process already had goes back, as kv_prompts' TF_KV_SHARE does
        if (held[i]) |v| {
            _ = env.setenv(name, v, 1);
            std.testing.allocator.free(v);
        } else _ = env.unsetenv(name);
    };
    for (names, 0..) |name, i| held[i] = if (@import("sys").getenv(name)) |v| try std.testing.allocator.dupeSentinel(u8, v, 0) else null;
    _ = env.unsetenv("TF_GLM_MULTI_FILL");
    _ = env.unsetenv("TF_GLM_PROMPT_MANY");
    try std.testing.expectEqual(@as(?*const lanes.backend.Backend.VTable, &steps_multi_vt), try fromEnv(false, true, 0)); // unset: the batched pass defaults on
    try std.testing.expectEqual(@as(?*const lanes.backend.Backend.VTable, null), try fromEnv(true, true, 0)); // TF_KV_SHARE keeps a pass alone, quietly by default
    try std.testing.expectEqual(@as(?*const lanes.backend.Backend.VTable, null), try fromEnv(false, false, 0)); // untiled: each goes alone
    try std.testing.expectEqual(@as(?*const lanes.backend.Backend.VTable, null), try fromEnv(false, true, 1)); // local shares (full GLM-5.3 at TP=1) too
    _ = env.setenv("TF_GLM_MULTI_FILL", " ", 1);
    try std.testing.expectEqual(@as(?*const lanes.backend.Backend.VTable, &steps_multi_vt), try fromEnv(false, true, 0)); // blank is unset: the default
    _ = env.setenv("TF_GLM_MULTI_FILL", "0", 1);
    try std.testing.expectEqual(@as(?*const lanes.backend.Backend.VTable, null), try fromEnv(false, true, 0)); // =0 with PROMPT_MANY unset: no batched pass at all
    _ = env.setenv("TF_GLM_PROMPT_MANY", "1", 1);
    try std.testing.expectEqual(@as(?*const lanes.backend.Backend.VTable, &steps_many_vt), try fromEnv(false, true, 0)); // =0: PROMPT_MANY's fresh-only batch
    _ = env.setenv("TF_GLM_MULTI_FILL", "1", 1);
    try std.testing.expectEqual(@as(?*const lanes.backend.Backend.VTable, &steps_multi_vt), try fromEnv(false, true, 0)); // =1 explicit: the multi pass
    _ = env.unsetenv("TF_GLM_MULTI_FILL");
    try std.testing.expectEqual(@as(?*const lanes.backend.Backend.VTable, &steps_multi_vt), try fromEnv(false, true, 0)); // PROMPT_MANY=1 alone: the multi pass
    _ = env.setenv("TF_GLM_PROMPT_MANY", "0", 1);
    try std.testing.expectEqual(@as(?*const lanes.backend.Backend.VTable, &steps_multi_vt), try fromEnv(false, true, 0)); // PROMPT_MANY=0 does not veto the default
}

test "multifill stale resume: a resume that comes back null stands its prompt cold, so the pass refuses" {
    const m = engine.prompt_rows;
    var e: engine.Engine = undefined;
    e.gpa = std.testing.allocator;
    e.snaps = .empty;
    defer e.snaps.deinit(e.gpa);
    const kept_snap: @import("cuda_engine_types.zig").Snap = .{
        .lease = .{},
        .len = 1,
        .pos = 2 * m,
        .mtp_len = 0,
        .cur = &.{},
        .bases = .{ 0, 0 },
    };
    try e.snaps.put(e.gpa, 7, kept_snap); // every rank holds state 7; no rank holds 8, so its resume fails
    var self: Lanes = .{ .x = .{ .e = &e, .link = undefined } };
    const K = 2 * m; // each prompt's kept state stands two passes deep; its suffix is the claimed rows
    var stale_kept: engine.Kept = .{ .id = 8, .at = K, .below = prompt_cuts.below(&.{}, K) };
    var held_kept: engine.Kept = .{ .id = 7, .at = K, .below = prompt_cuts.below(&.{}, K) };
    var stale: lanes.Stream = undefined;
    var held: lanes.Stream = undefined;
    var fine: lanes.Stream = undefined;
    stale.chunks = &.{};
    stale.reuse = .{ .saved = &stale_kept, .at = K };
    stale.reuse_failed = false;
    stale.reuse_error = null;
    stale.prompt_len = K + m / 4; // claimed rows: m/4 a prompt, m/2 the pair — one pass
    held.chunks = &.{};
    held.reuse = .{ .saved = &held_kept, .at = K };
    held.reuse_failed = false;
    held.reuse_error = null;
    held.prompt_len = K + m / 4;
    fine.chunks = &.{};
    fine.reuse = .{ .saved = &held_kept, .at = K };
    fine.reuse_failed = false;
    fine.reuse_error = null;
    fine.prompt_len = K + m / 4;

    // The claimed states admit the pair (onePass is multiFill's pre-open check), so both streams open.
    const pair = [_]*lanes.Stream{ &stale, &held };
    try std.testing.expect(onePass(&pair));
    var at: [2]usize = undefined;
    for (pair, 0..) |s, i| at[i] = if (self.resumeFrom(s, s.prompt_len)) |r| r.at else 0;
    // The stale snapshot's resume comes back null: that prompt stands cold (at 0), the held one resumes.
    try std.testing.expect(stale.reuse_failed);
    try std.testing.expectEqual(@as(?anyerror, error.SnapshotStale), stale.reuse_error);
    try std.testing.expect(!held.reuse_failed);
    try std.testing.expectEqual(@as(usize, 0), at[0]);
    try std.testing.expectEqual(@as(usize, K), at[1]);
    // The real rows no longer fit one pass: the call must refuse, never run a multi-pass cold prefill.
    try std.testing.expect(!onePassAt(&pair, &at));

    // A pair whose resumes both hold stands where it claimed, and the pass stays one.
    const fine_pair = [_]*lanes.Stream{ &fine, &held };
    var fine_at: [2]usize = undefined;
    for (fine_pair, 0..) |s, i| fine_at[i] = if (self.resumeFrom(s, s.prompt_len)) |r| r.at else 0;
    try std.testing.expect(!fine.reuse_failed and !held.reuse_failed);
    try std.testing.expect(onePassAt(&fine_pair, &fine_at));
}

test "multifill stages each stream's repetition penalty for its first token, as many() does" {
    var e: engine.Engine = undefined;
    e.gpa = std.testing.allocator;
    e.c.vocab = 64;
    var self: Lanes = .{ .x = .{ .e = &e, .link = undefined } };
    defer self.deinit();
    var a: lanes.Stream = undefined;
    var b: lanes.Stream = undefined;
    var c: lanes.Stream = undefined;
    var pa = [_]u32{ 1, 2, 3 };
    var pb = [_]u32{ 4, 5, 6, 7, 8 };
    a.penalties = .{ .repetition = 1.3 };
    b.penalties = .{ .repetition = 1.3 };
    c.penalties = .{};
    a.prompt_len = pa.len;
    b.prompt_len = pb.len;
    c.prompt_len = 2;
    a.context = .fromOwnedSlice(&pa);
    b.context = .fromOwnedSlice(&pb);
    c.context = .fromOwnedSlice(pa[0..2]);
    try self.lanes.put(e.gpa, &a, .{ .slot = 0 });
    try self.lanes.put(e.gpa, &b, .{ .slot = 1 });
    try self.lanes.put(e.gpa, &c, .{ .slot = 2 });
    const stage = try stagePenalties(&self, &[_]*lanes.Stream{ &a, &b, &c });
    const rows = stage.descriptors();
    try std.testing.expectEqual(@as(usize, 3), rows.len);
    try std.testing.expectEqual(@as(u32, 0), rows[0].slot);
    try std.testing.expectEqual(@as(u32, pa.len), rows[0].position);
    try std.testing.expectEqual(@as(f32, 1.3), rows[0].factor);
    try std.testing.expectEqual(@as(u32, 1), rows[1].slot);
    try std.testing.expectEqual(@as(u32, pb.len), rows[1].position);
    try std.testing.expectEqual(@as(f32, 1.3), rows[1].factor);
    try std.testing.expectEqual(@as(f32, 1.0), rows[2].factor); // an unpenalised stream stays a no-op row
    // the penalised prompts' tokens are in their masks: the first token cannot repeat them
    try std.testing.expect(stage.masks.items[0] & (1 << 2) != 0);
    try std.testing.expect(stage.masks.items[stage.words] & (1 << 7) != 0);
}
