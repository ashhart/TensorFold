//! A verbatim copy carries the window on real Metal state: the serving loop's
//! Copies extension (SuffixLookup + skipsDrafter, as qwen27_slots wires it) sits
//! the neural call out for one Generation round, the target verifies the copied
//! rows and absorbs their taps, and the next round drafts neurally again. The
//! skip run's tokens, final recurrent/KV/logits state and timing are matched
//! against the always-neural run on the same synthetic graphs.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const q = tf.qwen27;
const lanes = tf.lanes;
const target_graph = @import("synthetic_graph.zig");
const draft_graph = @import("dflash_graph.zig");

/// The same shape the serving loop's lone-stream Copier carries (qwen27_slots.zig).
const Copies = struct {
    lookup: lanes.SuffixLookup,
    history: []const u32 = &.{},
    asked: u32 = 0,
    fn call(ptr: *anyopaque, path: []const u32, max: u32) anyerror![]const u32 {
        const c: *Copies = @ptrCast(@alignCast(ptr));
        c.asked = max;
        return c.lookup.proposeAfter(c.history, path[1..], max); // path[0], the pending token, already ends the history
    }
    fn skip(ptr: *anyopaque) bool {
        const c: *Copies = @ptrCast(@alignCast(ptr));
        return c.lookup.skipsDrafter(c.history, c.asked);
    }
};

/// Counts its calls: a skipped round never reaches it. Answers with the target's own stream.
const Oracle = struct {
    a: std.mem.Allocator,
    runner: *q.decode_round.Runner,
    tokens: []const u32,
    prompt: usize,
    calls: u32 = 0,
    fn propose(ptr: *anyopaque, pending: u32, limit: u32) !q.dflash.selector.Tree {
        const o: *Oracle = @ptrCast(@alignCast(ptr));
        o.calls += 1;
        const at = o.runner.offsets[0] - o.prompt;
        if (at >= o.tokens.len or pending != o.tokens[at]) return error.OraclePosition;
        const count = @min(@as(usize, limit), @min(7, o.tokens.len - at - 1));
        const ids = try o.a.alloc(u32, count);
        const parents = try o.a.alloc(i32, ids.len);
        const scores = try o.a.alloc(f64, ids.len);
        for (ids, 0..) |*id, depth| {
            id.* = o.tokens[at + 1 + depth];
            parents[depth] = if (depth == 0) -1 else @intCast(depth - 1);
            scores[depth] = 0;
        }
        return .{ .gpa = o.a, .tokens = ids, .parents = parents, .scores = scores };
    }
};

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const io = init.io;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const target = try target_graph.createLayers(a, 5);
    defer target.deinit();
    try @import("tree_commit.zig").run(target.device, target.queue);
    try @import("dflash_head.zig").run(a, target.device, target.queue);
    try @import("dflash_conv.zig").run(target.device, target.queue);
    var runner = try q.decode_round.Runner.init(a, target, 1, 256);
    defer runner.deinit();
    runner.capture_taps = true;
    runner.taps.ids = .{ 0, 1, 2, 3, 4, 0, 0, 0 };
    const draft = try draft_graph.create(a, target);
    defer draft.deinit();
    const session = q.session.Session{ .runner = &runner };
    var prompt: [32]u32 = undefined;
    for (&prompt, 0..) |*id, i| id.* = @intCast((i * 17 + 7) % 96);
    try session.promptChunk(&prompt, true);
    // the plain greedy baseline: the tokens any drafting scheme must serve and the state it must leave
    var plain: [16]u32 = undefined;
    var plain_final: [32]u8 = undefined;
    for (&plain, 0..) |*id, i| {
        id.* = try session.greedy();
        if (i + 1 == plain.len) plain_final = try session.fingerprint();
        if (i + 1 < plain.len) try session.step(id.*);
    }
    var emitted: std.ArrayList(u32) = .empty;
    var oracle = Oracle{ .a = a, .runner = &runner, .tokens = &plain, .prompt = prompt.len };
    var generation = try q.dflash.generation.Generation.init(a, &runner, draft);
    defer generation.deinit();
    generation.proposer = .{ .ptr = &oracle, .call = Oracle.propose };

    // RUN A: every round neural — the comparison's tokens, state and timing
    try runner.reset(0);
    try draft.reset();
    try generation.prefill(&prompt, 16);
    try emitted.append(a, try session.greedy()); // pending: already delivered, as the serving loop commits it
    const neural_gpu0 = runner.gpu_seconds;
    const neural_start = std.Io.Clock.awake.now(io);
    while (emitted.items.len < plain.len) {
        const result = try generation.runRound(@intCast(plain.len - emitted.items.len), 15, &.{}, true, null, 0);
        defer a.free(result.tokens);
        if (result.tokens.len == 0) break;
        try emitted.appendSlice(a, result.tokens);
    }
    try generation.settle(); // land the last round's keep before state reads, as run returns do
    const neural_ns = neural_start.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds();
    const neural_gpu = runner.gpu_seconds - neural_gpu0;
    if (!std.mem.eql(u32, &plain, emitted.items)) return error.NeuralTokensDiffer;
    if (!std.mem.eql(u8, &plain_final, &try session.fingerprint())) return error.NeuralStateDiffers;
    const neural_calls = oracle.calls;
    const neural_end = draft.committedEnd();

    // RUN B: the first round's copy is verbatim enough to carry the window alone.
    // The plant (what production's context gives it): this stream's last 25 tokens,
    // pending included, seen once before behind a break marker and followed by the
    // target's own continuation — a `.raw` hit past the confident_match bar.
    try runner.reset(0);
    try draft.reset();
    oracle.calls = 0;
    emitted.clearRetainingCapacity();
    try generation.prefill(&prompt, 16);
    try emitted.append(a, try session.greedy());
    var copies = Copies{ .lookup = try lanes.SuffixLookup.init(a, .{ .min_match = 5 }) };
    defer copies.lookup.deinit();
    const anchor_len = 26;
    var history: std.ArrayList(u32) = .empty;
    defer history.deinit(a);
    for (0..4) |i| try history.append(a, @intCast((prompt[6] + 1 + i) % 96)); // break marker: last filler differs from the anchor's predecessor
    try history.appendSlice(a, prompt[prompt.len + 1 - anchor_len ..]);
    try history.append(a, plain[0]); // the anchor ends with the pending token
    try history.appendSlice(a, plain[1..9]); // the earlier occurrence's continuation: the real next eight
    for (0..40) |i| try history.append(a, @intCast((i * 29 + 3) % 96)); // padding so the copy can answer the full 63-row ask
    try history.appendSlice(a, &prompt);
    try history.append(a, plain[0]); // the real stream ends the history, pending last
    var extra: u32 = 16;
    var skip_round = true;
    var skip_landed: u32 = 0;
    const skip_gpu0 = runner.gpu_seconds;
    const skip_start = std.Io.Clock.awake.now(io);
    var round: usize = 0;
    var rounds: usize = 0;
    while (emitted.items.len < plain.len) : (round += 1) {
        rounds += 1;
        if (round > 0) {
            var real: std.ArrayList(u32) = .empty;
            try real.appendSlice(a, &prompt);
            try real.appendSlice(a, emitted.items);
            copies.history = try real.toOwnedSlice(a); // arena-held until the round ends
        } else copies.history = history.items;
        const calls_before = oracle.calls;
        const end_before = draft.committedEnd();
        const extend: q.dflash.generation.Extender = .{ .ptr = &copies, .call = Copies.call, .skip = Copies.skip };
        // the skip round serves an eight-token window; the rest stays for neural rounds
        const remaining: u32 = @intCast(@min(plain.len - emitted.items.len, if (round == 0) @as(usize, 8) else plain.len));
        const result = try generation.runRound(remaining, 15, &.{}, true, extend, extra);
        defer a.free(result.tokens);
        if (skip_round) {
            if (oracle.calls != calls_before) return error.SkippedRoundDrafted;
            if (!copies.lookup.skipsDrafter(copies.history, copies.asked)) return error.CopyDidNotClearTheBar;
            if (result.tree_landed != 0) return error.SkipRoundConsumedTree;
            skip_landed = result.extension_landed;
            skip_round = false;
        } else {
            if (oracle.calls == calls_before) return error.NeuralRoundSkipped;
            if (copies.lookup.skipsDrafter(copies.history, copies.asked)) return error.SkipFiredOffAnchor;
        }
        if (result.tokens.len > 0 and draft.committedEnd() <= end_before) return error.TapsNotAbsorbed;
        if (result.extended > 0) {
            try copies.lookup.observe(result.extended, result.extension_landed);
            if (result.extension_landed == result.extended) extra = @min(64, extra * 2) else if (2 * result.extension_landed < result.extended) extra = @max(16, extra / 2);
        }
        if (result.tokens.len == 0) break;
        try emitted.appendSlice(a, result.tokens);
    }
    try generation.settle();
    const skip_ns = skip_start.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds();
    const skip_gpu = runner.gpu_seconds - skip_gpu0;
    if (!std.mem.eql(u32, &plain, emitted.items)) return error.SkipTokensDiffer;
    if (!std.mem.eql(u8, &plain_final, &try session.fingerprint())) return error.SkipStateDiffers;
    if (draft.committedEnd() != neural_end) return error.SkipTapsShort;
    std.debug.print("skip round: the verbatim copy carried the window alone — drafter called on {d} of {d} rounds (neural run: {d}), {d} copied rows verified and taps absorbed to {d}\n", .{ oracle.calls, rounds, neural_calls, skip_landed, draft.committedEnd() });
    std.debug.print("matched: all {d} tokens and final recurrent/KV/logits state byte-equal the always-neural run\n", .{plain.len});
    std.debug.print("timing: neural {d:.2} ms wall / {d:.2} ms gpu, copy-skip {d:.2} ms wall / {d:.2} ms gpu\n", .{ @as(f64, @floatFromInt(neural_ns)) / 1e6, neural_gpu * 1e3, @as(f64, @floatFromInt(skip_ns)) / 1e6, skip_gpu * 1e3 });
}
