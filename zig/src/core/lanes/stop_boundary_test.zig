//! Exhaustive interior draft-block stop-boundary sweep and planted-fault self-checks.
const std = @import("std");
const Config = @import("config.zig").Config;
const Cost = @import("config.zig").Cost;
const Drafted = @import("drafted.zig").Drafted;
const Engine = @import("engine.zig").Engine;
const fake = @import("fake.zig");
const grammar = @import("grammar.zig");
const proposer = @import("proposer.zig");
const gate = @import("stop_boundary_gate.zig");
const Sampling = @import("sampling.zig").Sampling;
const sm = @import("stream.zig");
const Stream = sm.Stream;

const t = std.testing;
const gpa = t.allocator;
const prompt = [_]u32{ 5, 11, 17, 23, 29, 31, 37, 41 };
const turn2_suffix = [_]u32{ 43, 47, 53, 59 };
const keyed: Sampling = .{ .seed = 77, .temperature = 1.0, .top_k = 0, .top_p = 0.9 };
const high_prior: [15]f64 = @splat(0.99);

const Mode = enum { plain, inline_chain, external_drafted, copy_draft };
const Cause = enum { eos, stop_single, stop_multi, max_new, answer_budget, grammar_tool, cancel_check };

/// Tool-call grammar allowing parity-filtered normal tokens and terminating cleanly on `tool_close_token`.
const ToolCallGrammar = struct {
    step: usize = 0,
    done: bool = false,
    fn constraint(g: *ToolCallGrammar) grammar.Constraint {
        return grammar.Constraint.init(.{ .ptr = g, .vtable = &.{ .accept = accept, .rollback = rollback, .terminated = terminated, .fill = fill, .drafts = noDrafts, .free = noop } }, 4, null);
    }
    fn accept(p: *anyopaque, tok: u32) anyerror!bool {
        const g: *ToolCallGrammar = @ptrCast(@alignCast(p));
        if (g.done or !gate.grammarAllows(g.step, tok)) return false;
        if (tok == gate.tool_close_token) g.done = true else g.step += 1;
        return true;
    }
    fn rollback(p: *anyopaque, n: usize) anyerror!void {
        const g: *ToolCallGrammar = @ptrCast(@alignCast(p));
        for (0..n) |_| {
            if (g.done) g.done = false else g.step -= 1;
        }
    }
    fn terminated(p: *anyopaque) bool {
        return @as(*const ToolCallGrammar, @ptrCast(@alignCast(p))).done;
    }
    fn fill(p: *anyopaque, words: []u32) anyerror!void {
        const g: *ToolCallGrammar = @ptrCast(@alignCast(p));
        for (words, 0..) |*w, wi| {
            var bits: u32 = 0;
            for (0..32) |b| {
                const tok: u32 = @intCast(wi * 32 + b);
                if (!g.done and tok < gate.vocab and gate.grammarAllows(g.step, tok)) bits |= @as(u32, 1) << @intCast(b);
            }
            w.* = bits;
        }
    }
    fn noDrafts(_: *anyopaque, _: []u32) anyerror!usize {
        return 0;
    }
    fn noop(_: *anyopaque) void {}
};

/// Priced copy proposer exercising `plan.kind == .copy` across exact widths W in greedy and sampled runs.
const CopyProposer = struct {
    width: usize,
    smp: ?Sampling,
    overrides: []const gate.Override,
    miss_at: ?usize,
    prompt_len: usize,
    has_grammar: bool,
    buf: [16]u32 = undefined,
    fn iface(c: *CopyProposer) proposer.Proposer {
        return .{ .ptr = c, .vtable = &.{ .propose = propose, .last_match = lastMatch, .priced = true } };
    }
    fn lastMatch(_: *anyopaque) i64 {
        return 4;
    }
    fn propose(p: *anyopaque, context: []const u32, max_tokens: i64) anyerror![]const u32 {
        const c: *CopyProposer = @ptrCast(@alignCast(p));
        const n: usize = @intCast(@max(0, @min(@as(i64, @intCast(c.width)), max_tokens)));
        var cur = gate.recurrentHash(context);
        var len = context.len;
        for (0..n) |j| {
            const g_step: ?usize = if (c.has_grammar) len - c.prompt_len else null;
            c.buf[j] = try gate.draftToken(cur, len, c.smp, @intCast(len), c.overrides, g_step, c.miss_at);
            cur = gate.stepRecurrent(cur, len, c.buf[j]);
            len += 1;
        }
        return c.buf[0..n];
    }
};

const StopCtx = struct {
    needle: []const u32,
    fn check(p: *anyopaque, emitted: []const u32) bool {
        return std.mem.endsWith(u32, emitted, @as(*const @This(), @ptrCast(@alignCast(p))).needle);
    }
};

const CancelCtx = struct {
    stream: *const Stream,
    at: usize,
    fn check(p: *anyopaque) bool {
        const c: *const @This() = @ptrCast(@alignCast(p));
        return c.stream.emitted().len >= c.at;
    }
};

const RunResult = struct {
    emitted: []u32,
    context: []u32,
    reason: sm.Reason,
    cache_len: usize,
    snap: gate.Snapshot,
    fn deinit(r: *RunResult) void {
        gpa.free(r.emitted);
        gpa.free(r.context);
        r.snap.deinit(gpa);
    }
};

fn buildCfg(mode: Mode, width: u32, drafted_ptr: ?*const Drafted) !Config {
    var costs: [16]Cost = undefined;
    for (&costs, 1..) |*c, w| c.* = .{ .width = @intCast(w), .ms = 5.0 + 0.05 * @as(f64, @floatFromInt(w)) };
    const d: u32 = if (mode == .plain) 0 else width - 1;
    var base = @import("config.zig").Model{
        .exact_width = 16,
        .gpu_tokens = true,
        .mtp = mode == .inline_chain,
        .speculate = mode == .inline_chain,
        .speculate_early = false,
        .drafts = d,
        .draft_prior = &high_prior,
        .window_costs = &costs,
        .mtp_step_ms = 0.01,
        .plain_guard = false,
        .batch_rows = 32,
        .max_streams = 4,
        .draft_streams = true,
    };
    if (drafted_ptr) |drf| base = drf.facts(base);
    var cfg = try Config.init(gpa, base, 16, d);
    cfg.timed = false;
    cfg.pipelined = false;
    cfg.first_copy = d;
    cfg.max_copy = if (mode == .copy_draft) d else 0;
    cfg.lone_copies = mode == .copy_draft;
    cfg.context_copies = mode == .copy_draft;
    return cfg;
}

/// Run one turn under `mode`, stopping at `target_emitted` tokens via `cause`, capturing post-stop state.
fn runTurn(mode: Mode, width: u32, cause: Cause, target_emitted: usize, smp: ?Sampling, faults: gate.Faults, reuse: ?*const gate.Snapshot, prompt_ids: []const u32, base_offset: usize) !RunResult {
    var ov_buf: [4]gate.Override = undefined;
    var ov_len: usize = 0;
    const stop_pos = prompt_ids.len + target_emitted - 1;
    switch (cause) {
        .eos => {
            ov_buf[0] = .{ .pos = stop_pos, .token = gate.eos_token };
            ov_len = 1;
        },
        .stop_single => {
            ov_buf[0] = .{ .pos = stop_pos, .token = gate.stop_single_token };
            ov_len = 1;
        },
        .stop_multi => {
            for (gate.stop_multi, 0..) |tok, i| ov_buf[i] = .{ .pos = stop_pos - 2 + i, .token = tok };
            ov_len = 3;
        },
        .answer_budget => {
            ov_buf[0] = .{ .pos = prompt_ids.len + base_offset, .token = gate.think_end_token };
            ov_len = 1;
        },
        .grammar_tool => {
            ov_buf[0] = .{ .pos = stop_pos, .token = gate.tool_close_token };
            ov_len = 1;
        },
        .max_new, .cancel_check => {},
    }
    const ovs = ov_buf[0..ov_len];
    const miss_at: ?usize = if (cause == .cancel_check) stop_pos else null;
    var target: gate.StopGateBackend = .{ .a = gpa, .faults = faults, .overrides = ovs, .miss_at = miss_at };
    defer target.deinit();
    var drf: gate.GateDrafter = .{ .a = gpa, .facts_ = .{ .depth = if (width > 1) width - 1 else 0, .step_ms = 0.01, .plain_guard = false, .prior = &high_prior }, .overrides = ovs, .miss_at = miss_at, .faults = faults };
    defer drf.deinit();
    var wrapped: ?Drafted = if (mode == .external_drafted) try Drafted.init(gpa, target.backend(), drf.drafter()) else null;
    defer if (wrapped) |*w| w.deinit();
    var cfg = try buildCfg(mode, width, if (wrapped) |*w| w else null);
    defer cfg.deinit(gpa);
    var clock: fake.FixedClock = .{};
    const backend = if (wrapped) |*w| w.backend() else target.backend();
    var e = Engine.init(gpa, &cfg, backend, clock.clock());
    defer e.deinit();
    var tg: ToolCallGrammar = .{};
    var gc = tg.constraint();
    var cp: CopyProposer = .{ .width = if (width > 1) width - 1 else 0, .smp = smp, .overrides = ovs, .miss_at = miss_at, .prompt_len = prompt_ids.len, .has_grammar = cause == .grammar_tool };
    const single_needle = [_]u32{gate.stop_single_token};
    var stop_ctx: StopCtx = .{ .needle = if (cause == .stop_multi) &gate.stop_multi else &single_needle };
    var cancel_ctx: CancelCtx = .{ .stream = undefined, .at = target_emitted };
    var s = try Stream.init(gpa, .{
        .id = "sb",
        .prompt = prompt_ids,
        .max_new = if (cause == .max_new) @intCast(target_emitted) else 48,
        .eos = if (cause == .eos) &.{gate.eos_token} else &.{},
        .sampling = smp,
        .drafts = mode != .plain,
        .proposer = if (mode == .copy_draft) cp.iface() else null,
        .stop_check = if (cause == .stop_single or cause == .stop_multi) .{ .ptr = &stop_ctx, .check = StopCtx.check } else null,
        .think_end = if (cause == .answer_budget) gate.think_end_token else -1,
        .answer_max = if (cause == .answer_budget) @intCast(target_emitted - base_offset - 1) else 0,
        .grammar = if (cause == .grammar_tool) &gc else null,
        .reuse = if (reuse) |snap| .{ .saved = @constCast(snap), .at = @intCast(snap.kv_len) } else .{},
    });
    defer s.deinit(gpa);
    if (cause == .cancel_check) {
        cancel_ctx.stream = &s;
        s.cancel_check = .{ .ptr = &cancel_ctx, .check = CancelCtx.check };
    }
    try e.addStream(&s);
    while (e.activeCount() > 0) {
        try e.step();
        if (!s.finished and s.isCancelled()) e.discard(&s);
    }
    var snap = target.last_snapshot;
    target.last_snapshot = .{};
    if (mode == .external_drafted) {
        snap.drafter_pos = drf.last_pos;
        snap.drafter_hash = drf.last_hash;
    }
    return .{ .emitted = try gpa.dupe(u32, s.emitted()), .context = try gpa.dupe(u32, s.context.items), .reason = s.reason, .cache_len = @intCast(s.cache_len), .snap = snap };
}

fn checkContinuation(turn1: *const RunResult, smp: ?Sampling) !void {
    const p2 = try std.mem.concat(gpa, u32, &.{ turn1.context, &turn2_suffix });
    defer gpa.free(p2);
    var fresh = try runTurn(.plain, 1, .max_new, 6, smp, .{}, null, p2, 0);
    defer fresh.deinit();
    var resumed = try runTurn(.plain, 1, .max_new, 6, smp, .{}, &turn1.snap, p2, 0);
    defer resumed.deinit();
    try t.expectEqual(fresh.reason, resumed.reason);
    try t.expectEqualSlices(u32, fresh.emitted, resumed.emitted);
    try t.expectEqual(fresh.snap.kv_page_hash, resumed.snap.kv_page_hash);
    try t.expectEqual(fresh.snap.recurrent_hash, resumed.snap.recurrent_hash);
    try t.expectEqual(fresh.snap.imprint_key, resumed.snap.imprint_key);
}

test "stop boundary: sweep k = 0..W-1 across W in {2,4,8,15}, stop causes, draft modes, greedy and sampled" {
    const widths = [_]u32{ 2, 4, 8, 15 };
    const modes = [_]Mode{ .inline_chain, .external_drafted, .copy_draft };
    const causes = [_]Cause{ .eos, .stop_single, .stop_multi, .max_new, .grammar_tool, .cancel_check };
    const samplings = [_]?Sampling{ null, keyed };
    for (widths) |w| {
        const base: usize = 1 + w;
        for (0..w) |k| {
            const target_len = base + k + 1;
            for (causes) |cause| {
                for (samplings) |smp| {
                    var plain = try runTurn(.plain, 1, cause, target_len, smp, .{}, null, &prompt, base);
                    defer plain.deinit();
                    try t.expectEqual(target_len, plain.emitted.len);
                    for (modes) |mode| {
                        var got = try runTurn(mode, w, cause, target_len, smp, .{}, null, &prompt, base);
                        defer got.deinit();
                        try t.expectEqual(plain.reason, got.reason);
                        try t.expectEqualSlices(u32, plain.emitted, got.emitted);
                        const has_next_accepted = got.snap.stop_round_width > k + 1 and cause != .grammar_tool and cause != .cancel_check;
                        const want_kv = if (has_next_accepted) prompt.len + target_len else prompt.len + target_len - 1;
                        try t.expectEqual(want_kv, got.cache_len);
                        if (cause != .max_new) try t.expectEqual(@as(usize, w), got.snap.stop_round_width);
                        try gate.expectExact(&got.snap, got.context, got.cache_len, mode == .external_drafted);
                        if (k == 0 or k + 1 == w or k == w / 2) try checkContinuation(&got, smp);
                    }
                }
            }
            if (k >= 1 and k + 1 < w) {
                for (samplings) |smp| {
                    var plain = try runTurn(.plain, 1, .answer_budget, target_len, smp, .{}, null, &prompt, base);
                    defer plain.deinit();
                    try t.expectEqual(sm.Reason.length, plain.reason);
                    for (modes) |mode| {
                        var got = try runTurn(mode, w, .answer_budget, target_len, smp, .{}, null, &prompt, base);
                        defer got.deinit();
                        try t.expectEqual(sm.Reason.length, got.reason);
                        try t.expectEqualSlices(u32, plain.emitted, got.emitted);
                        try t.expectEqual(@as(usize, w), got.snap.stop_round_width);
                        try t.expectEqual(prompt.len + target_len, got.cache_len);
                        try gate.expectExact(&got.snap, got.context, got.cache_len, mode == .external_drafted);
                        try checkContinuation(&got, smp);
                    }
                }
            }
        }
    }
}

test "stop boundary: planted faults (off-by-1 KV, stale recurrent, unrolled drafter) are reliably caught" {
    const w: u32 = 8;
    const base: usize = 1 + w;
    const target_len = base + 3;
    {
        var bad = try runTurn(.inline_chain, w, .eos, target_len, keyed, .{ .off_by_one_kv = true }, null, &prompt, base);
        defer bad.deinit();
        try t.expectError(error.KvLenMismatch, gate.expectExact(&bad.snap, bad.context, bad.cache_len, false));
    }
    {
        var bad = try runTurn(.inline_chain, w, .stop_multi, target_len, null, .{ .stale_recurrent = true }, null, &prompt, base);
        defer bad.deinit();
        try t.expectError(error.RecurrentHashMismatch, gate.expectExact(&bad.snap, bad.context, bad.cache_len, false));
        const p2 = try std.mem.concat(gpa, u32, &.{ bad.context, &turn2_suffix });
        defer gpa.free(p2);
        var fresh = try runTurn(.plain, 1, .max_new, 6, null, .{}, null, p2, 0);
        defer fresh.deinit();
        var resumed = try runTurn(.plain, 1, .max_new, 6, null, .{}, &bad.snap, p2, 0);
        defer resumed.deinit();
        try t.expect(!std.mem.eql(u32, fresh.emitted, resumed.emitted));
    }
    {
        var bad = try runTurn(.external_drafted, w, .cancel_check, target_len, keyed, .{ .unrolled_drafter = true }, null, &prompt, base);
        defer bad.deinit();
        try t.expectError(error.DrafterPosMismatch, gate.expectExact(&bad.snap, bad.context, bad.cache_len, true));
    }
}
