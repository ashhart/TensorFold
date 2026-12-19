//! Deterministic host tests for LSC round-boundary grouping and pure-integer hysteretic KV trimming.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const lsc = @import("root.zig");

const Message = lsc.Message;
const Role = lsc.Role;

fn msg(role: Role, tokens: u64, bytes: []const u8) Message {
    return .{ .role = role, .tokens = tokens, .bytes = bytes };
}

fn toolCallMsg(tokens: u64, bytes: []const u8) Message {
    return .{ .role = .assistant, .tokens = tokens, .bytes = bytes, .has_tool_calls = true };
}

fn toolResMsg(tokens: u64, id: []const u8, bytes: []const u8) Message {
    return .{ .role = .tool, .tokens = tokens, .bytes = bytes, .tool_call_id = id };
}

test "LSC rounds: pins leading system/developer and first user round while keeping tool chains atomic" {
    const msgs = [_]Message{
        msg(.system, 100, "sys"),
        msg(.developer, 50, "dev"),
        msg(.user, 40, "initial goal"),
        toolCallMsg(25, "{\"cmd\":\"ls\"}"),
        toolResMsg(35, "call_0", "src/\nbuild.zig"),
        msg(.assistant, 20, "listed"),
        msg(.user, 30, "turn 1"),
        toolCallMsg(15, "{\"path\":\"a.zig\"}"),
        toolResMsg(45, "call_1", "code"),
        msg(.assistant, 10, "done 1"),
        msg(.user, 20, "turn 2"),
        msg(.assistant, 20, "done 2"),
    };

    var g = try lsc.group(a, &msgs, true);
    defer g.deinit(a);

    try t.expectEqual(@as(usize, 2), g.pinned_prefix_msgs);
    try t.expectEqual(@as(u64, 150), g.pinned_prefix_tokens);
    try t.expectEqual(@as(usize, 6), g.pinned_end_msg);
    try t.expectEqual(@as(u64, 270), g.pinned_tokens);
    try t.expectEqual(@as(usize, 3), g.rounds.len);
    try t.expectEqual(@as(usize, 1), g.firstDroppableRound());
    try t.expectEqual(@as(usize, 2), g.droppableCount());
    try t.expectEqual(@as(u64, 410), g.total_tokens);

    try t.expect(g.rounds[0].pinned);
    try t.expectEqual(@as(usize, 2), g.rounds[0].start_msg);
    try t.expectEqual(@as(usize, 6), g.rounds[0].end_msg);
    try t.expectEqual(@as(u64, 120), g.rounds[0].tokens);

    try t.expect(!g.rounds[1].pinned);
    try t.expectEqual(@as(usize, 6), g.rounds[1].start_msg);
    try t.expectEqual(@as(usize, 10), g.rounds[1].end_msg);
    try t.expectEqual(@as(u64, 100), g.rounds[1].tokens);

    try t.expect(!g.rounds[2].pinned);
    try t.expectEqual(@as(usize, 10), g.rounds[2].start_msg);
    try t.expectEqual(@as(usize, 12), g.rounds[2].end_msg);
    try t.expectEqual(@as(u64, 40), g.rounds[2].tokens);

    for (g.rounds) |r| {
        try t.expect(!lsc.hasOrphanLeadingTool(&msgs, r.start_msg));
    }
    try t.expect(lsc.hasOrphanLeadingTool(&msgs, 4));
    try t.expect(lsc.hasOrphanLeadingTool(&msgs, 8));
}

test "LSC config: pure-integer watermark bounds, defaults, and u128 overflow safety" {
    const default_cfg: lsc.Config = .{ .budget = 1000 };
    try default_cfg.validate();
    try t.expectEqual(@as(u32, 3), default_cfg.rho_num);
    try t.expectEqual(@as(u32, 5), default_cfg.rho_den);
    try t.expectEqual(@as(u64, 600), default_cfg.watermark());

    const odd_cfg: lsc.Config = .{ .budget = 1003, .rho_num = 3, .rho_den = 5 };
    try odd_cfg.validate();
    try t.expectEqual(@as(u64, 601), odd_cfg.watermark());

    const huge_cfg: lsc.Config = .{ .budget = std.math.maxInt(u64), .rho_num = 3, .rho_den = 5 };
    try huge_cfg.validate();
    const expected_huge: u64 = @intCast((@as(u128, std.math.maxInt(u64)) * 3) / 5);
    try t.expectEqual(expected_huge, huge_cfg.watermark());

    try t.expectError(error.ZeroBudget, lsc.Trimmer.init(.{ .budget = 0 }));
    try t.expectError(error.InvalidWatermarkRatio, lsc.Trimmer.init(.{ .budget = 100, .rho_num = 0, .rho_den = 5 }));
    try t.expectError(error.InvalidWatermarkRatio, lsc.Trimmer.init(.{ .budget = 100, .rho_num = 3, .rho_den = 0 }));
    try t.expectError(error.InvalidWatermarkRatio, lsc.Trimmer.init(.{ .budget = 100, .rho_num = 5, .rho_den = 5 }));
    try t.expectError(error.InvalidWatermarkRatio, lsc.Trimmer.init(.{ .budget = 100, .rho_num = 6, .rho_den = 5 }));
}

test "LSC hysteretic trimmer: 100% KV prefix hits during growth and strict round-boundary cuts at B+1" {
    var trimmer = try lsc.Trimmer.init(.{ .budget = 1000, .rho_num = 3, .rho_den = 5 });

    var history: std.ArrayList(Message) = .empty;
    defer history.deinit(a);
    try history.append(a, msg(.system, 100, "system-prompt"));
    try history.append(a, msg(.developer, 50, "dev-rules"));
    try history.append(a, msg(.user, 50, "root-task"));
    try history.append(a, msg(.assistant, 50, "root-ack"));

    // Turn 0: pinned = 250, droppable round 1 = 150 -> total 400 <= 1000.
    try history.append(a, msg(.user, 50, "r1-u"));
    try history.append(a, toolCallMsg(30, "r1-tc"));
    try history.append(a, toolResMsg(40, "c1", "r1-tr"));
    try history.append(a, msg(.assistant, 30, "r1-a"));
    const s0 = try trimmer.step(a, history.items);
    try t.expectEqual(lsc.TrimOutcome.no_trim_prefix_hit, s0.outcome);
    try t.expectEqual(@as(u64, 400), s0.active_tokens);
    try t.expectEqual(@as(usize, 1), s0.cut_round);
    try t.expect(!s0.kv_prefix_preserved);
    try t.expect(s0.span.isContiguous());

    // Turns 1..4: each adds 150 tokens (550, 700, 850, 1000); every turn hits 100% KV prefix.
    const labels = [_][4][]const u8{
        .{ "r2-u", "r2-tc", "r2-tr", "r2-a" },
        .{ "r3-u", "r3-tc", "r3-tr", "r3-a" },
        .{ "r4-u", "r4-tc", "r4-tr", "r4-a" },
        .{ "r5-u", "r5-tc", "r5-tr", "r5-a" },
    };
    var prev_tokens: u64 = 400;
    for (labels) |lbl| {
        try history.append(a, msg(.user, 50, lbl[0]));
        try history.append(a, toolCallMsg(30, lbl[1]));
        try history.append(a, toolResMsg(40, "cid", lbl[2]));
        try history.append(a, msg(.assistant, 30, lbl[3]));
        const res = try trimmer.step(a, history.items);
        try t.expectEqual(lsc.TrimOutcome.no_trim_prefix_hit, res.outcome);
        try t.expectEqual(@as(usize, 1), res.cut_round);
        try t.expectEqual(@as(usize, 0), res.dropped_rounds_delta);
        try t.expect(res.kv_prefix_preserved);
        try t.expectEqual(prev_tokens, res.kv_reusable_tokens);
        try t.expectEqual(prev_tokens + 150, res.active_tokens);
        prev_tokens = res.active_tokens;
    }
    try t.expectEqual(@as(u64, 1000), prev_tokens);

    // Turn 5: adding 150 tokens crosses B (1150 > 1000), cutting whole rounds to <= 600 (watermark).
    try history.append(a, msg(.user, 50, "r6-u"));
    try history.append(a, toolCallMsg(30, "r6-tc"));
    try history.append(a, toolResMsg(40, "cid6", "r6-tr"));
    try history.append(a, msg(.assistant, 30, "r6-a"));
    const trim1 = try trimmer.step(a, history.items);
    try t.expectEqual(lsc.TrimOutcome.trimmed_to_watermark, trim1.outcome);
    try t.expectEqual(@as(u64, 600), trim1.watermark_tokens);
    try t.expect(trim1.active_tokens <= 600);
    try t.expectEqual(@as(u64, 550), trim1.active_tokens);
    try t.expectEqual(@as(usize, 5), trim1.cut_round);
    try t.expectEqual(@as(usize, 4), trim1.dropped_rounds_delta);
    try t.expectEqual(@as(usize, 4), trim1.dropped_rounds_total);
    try t.expect(!trim1.kv_prefix_preserved);
    try t.expect(!lsc.hasOrphanLeadingTool(history.items, trim1.span.suffix_start_msg));

    const kept = try trim1.span.materialize(a, history.items);
    defer a.free(kept);
    try t.expectEqual(@as(usize, 12), kept.len);
    try t.expectEqualStrings("system-prompt", kept[0].bytes);
    try t.expectEqualStrings("root-task", kept[2].bytes);
    try t.expectEqualStrings("r5-u", kept[4].bytes);
    try t.expectEqualStrings("r6-u", kept[8].bytes);

    // Turns 6..8: re-growth from 550 -> 700 -> 850 -> 1000 holds cut_round=5 with 100% KV prefix hits.
    const labels2 = [_][4][]const u8{
        .{ "r7-u", "r7-tc", "r7-tr", "r7-a" },
        .{ "r8-u", "r8-tc", "r8-tr", "r8-a" },
        .{ "r9-u", "r9-tc", "r9-tr", "r9-a" },
    };
    prev_tokens = trim1.active_tokens;
    for (labels2) |lbl| {
        try history.append(a, msg(.user, 50, lbl[0]));
        try history.append(a, toolCallMsg(30, lbl[1]));
        try history.append(a, toolResMsg(40, "cid", lbl[2]));
        try history.append(a, msg(.assistant, 30, lbl[3]));
        const res = try trimmer.step(a, history.items);
        try t.expectEqual(lsc.TrimOutcome.no_trim_prefix_hit, res.outcome);
        try t.expectEqual(@as(usize, 5), res.cut_round);
        try t.expect(res.kv_prefix_preserved);
        try t.expectEqual(prev_tokens, res.kv_reusable_tokens);
        try t.expectEqual(prev_tokens + 150, res.active_tokens);
        prev_tokens = res.active_tokens;
    }

    // Turn 9: second budget breach (1150 > 1000) advances cut_round cleanly to 9 (active 550 <= 600).
    try history.append(a, msg(.user, 50, "r10-u"));
    try history.append(a, toolCallMsg(30, "r10-tc"));
    try history.append(a, toolResMsg(40, "cid10", "r10-tr"));
    try history.append(a, msg(.assistant, 30, "r10-a"));
    const trim2 = try trimmer.step(a, history.items);
    try t.expectEqual(lsc.TrimOutcome.trimmed_to_watermark, trim2.outcome);
    try t.expectEqual(@as(usize, 9), trim2.cut_round);
    try t.expectEqual(@as(u64, 550), trim2.active_tokens);
    try t.expect(!trim2.kv_prefix_preserved);

    const stats = trimmer.telemetry();
    try t.expectEqual(@as(u64, 10), stats.turn_count);
    try t.expectEqual(@as(u64, 2), stats.trim_count);
    try t.expectEqual(@as(u64, 7), stats.prefix_hit_turns);
}

test "LSC trimmer: detects silent prefix mutation and preserves active turn when large" {
    var trimmer = try lsc.Trimmer.init(.{ .budget = 500, .rho_num = 3, .rho_den = 5 });
    var msgs = [_]Message{
        msg(.system, 100, "sys-v1"),
        msg(.user, 50, "first"),
        msg(.assistant, 50, "ack"),
        msg(.user, 100, "turn-1"),
    };
    const r0 = try trimmer.step(a, &msgs);
    try t.expectEqual(@as(u64, 300), r0.active_tokens);

    // Mutate one byte inside the pinned system prompt; cryptographic digest must detect prefix invalidation.
    msgs[0].bytes = "sys-v2";
    const extended = [_]Message{
        msgs[0],
        msgs[1],
        msgs[2],
        msgs[3],
        msg(.assistant, 50, "reply-1"),
    };
    const r1 = try trimmer.step(a, &extended);
    try t.expectEqual(lsc.TrimOutcome.no_trim_prefix_hit, r1.outcome);
    try t.expect(!r1.kv_prefix_preserved);
    try t.expectEqual(@as(u64, 0), r1.kv_reusable_tokens);

    // Active round alone (250) + pinned (200) = 450 > watermark (300) but <= budget (500): stays intact.
    const huge_active = [_]Message{
        msgs[0],
        msgs[1],
        msgs[2],
        msgs[3],
        msg(.assistant, 50, "reply-1"),
        msg(.user, 250, "big-active-turn"),
    };
    const r2 = try trimmer.step(a, &huge_active);
    try t.expectEqual(lsc.TrimOutcome.trimmed_to_watermark, r2.outcome);
    try t.expectEqual(@as(u64, 450), r2.active_tokens);
    try t.expectEqual(@as(usize, 2), r2.cut_round);
    const kept = try r2.span.materialize(a, &huge_active);
    defer a.free(kept);
    try t.expectEqualStrings("big-active-turn", kept[kept.len - 1].bytes);
}

test "LSC trimmer: pinned overflow, empty history, regression refusal, and token overflow guard" {
    var trimmer = try lsc.Trimmer.init(.{ .budget = 100, .rho_num = 3, .rho_den = 5 });

    const empty_res = try trimmer.step(a, &.{});
    try t.expectEqual(@as(u64, 0), empty_res.active_tokens);
    try t.expectEqual(@as(usize, 0), empty_res.span.keptCount());

    const big_pinned = [_]Message{
        msg(.system, 80, "sys"),
        msg(.user, 50, "first-user"),
    };
    const over = try trimmer.step(a, &big_pinned);
    try t.expectEqual(lsc.TrimOutcome.pinned_exceeds_budget, over.outcome);
    try t.expectEqual(@as(u64, 130), over.active_tokens);
    try t.expectEqual(@as(usize, 2), over.span.keptCount());

    var trimmer2 = try lsc.Trimmer.init(.{ .budget = 200, .rho_num = 1, .rho_den = 2 });
    const four_rounds = [_]Message{
        msg(.system, 20, "s"),
        msg(.user, 20, "u0"),
        msg(.user, 80, "u1"),
        msg(.user, 80, "u2"),
        msg(.user, 80, "u3"),
    };
    _ = try trimmer2.step(a, &four_rounds);
    try t.expectError(error.HistoryRegressed, trimmer2.step(a, four_rounds[0..2]));
    trimmer2.reset();
    try t.expectEqual(@as(u64, 0), trimmer2.telemetry().turn_count);

    const overflow_msgs = [_]Message{
        msg(.system, std.math.maxInt(u64), "s"),
        msg(.user, 1, "u"),
    };
    try t.expectError(error.TokenOverflow, lsc.group(a, &overflow_msgs, true));
}

test "LSC end-to-end coding agent: frozen clock, canonical tools, sealed replies, and unpinned first round" {
    var clock = try lsc.SessionClock.bindUnixSeconds(1797649200);
    const stamp = try clock.strftimeNow(a, "%F %T %Z");
    defer a.free(stamp);
    var tool_a = try lsc.canonicalizeToolJson(a, "{\"z\":1,\"a\":2}", .{});
    defer tool_a.deinit(a);
    var tool_b = try lsc.canonicalizeToolJson(a, " { \"a\" : 2 , \"z\" : 1 } ", .{});
    defer tool_b.deinit(a);
    try t.expectEqualStrings(tool_a.bytes, tool_b.bytes);

    const sys_bytes = try std.fmt.allocPrint(a, "date={s};tool={s}", .{ stamp, tool_a.bytes });
    defer a.free(sys_bytes);
    const sys_replayed = try std.fmt.allocPrint(a, "date={s};tool={s}", .{ stamp, tool_b.bytes });
    defer a.free(sys_replayed);

    const reply0 = "Patched `root.zig`.\n";
    const seal_tc = lsc.sealAssistantReply(tool_a.bytes);
    const seal0 = lsc.sealAssistantReply(reply0);

    var trimmer = try lsc.Trimmer.init(.{ .budget = 400, .rho_num = 3, .rho_den = 5 });
    const turn0 = [_]Message{
        msg(.system, 80, sys_bytes),
        msg(.user, 40, "fix build"),
        toolCallMsg(20, tool_a.bytes),
        toolResMsg(40, "t0", "ok"),
        msg(.assistant, 20, reply0),
    };
    const r0 = try trimmer.step(a, &turn0);
    try t.expectEqual(@as(u64, 200), r0.active_tokens);

    const turn1 = [_]Message{
        msg(.system, 80, sys_replayed),
        msg(.user, 40, "fix build"),
        toolCallMsg(20, tool_b.bytes),
        toolResMsg(40, "t0", "ok"),
        msg(.assistant, 20, reply0),
        msg(.user, 50, "run tests"),
    };
    try lsc.verifyTranscriptReplies(&.{ seal_tc, seal0 }, &turn1);
    const r1 = try trimmer.step(a, &turn1);
    try t.expect(r1.kv_prefix_preserved);
    try t.expectEqual(@as(u64, 200), r1.kv_reusable_tokens);

    var unpinned = try lsc.Trimmer.init(.{
        .budget = 250,
        .rho_num = 3,
        .rho_den = 5,
        .pin_first_user_round = false,
    });
    const seq = [_]Message{
        msg(.system, 50, "s"),
        msg(.user, 100, "u0"),
        msg(.user, 100, "u1"),
        msg(.user, 80, "u2"),
    };
    const u_res = try unpinned.step(a, &seq);
    try t.expectEqual(lsc.TrimOutcome.trimmed_to_watermark, u_res.outcome);
    try t.expectEqual(@as(usize, 2), u_res.cut_round);
    try t.expectEqual(@as(u64, 130), u_res.active_tokens);
    try t.expectEqual(@as(u64, 50), u_res.pinned_tokens);
}

test "LSC trimmer: empty step followed by non-empty step does not claim KV prefix preservation" {
    var trimmer = try lsc.Trimmer.init(.{ .budget = 500, .rho_num = 3, .rho_den = 5 });
    const empty_res = try trimmer.step(a, &.{});
    try t.expect(!empty_res.kv_prefix_preserved);
    try t.expectEqual(@as(u64, 0), empty_res.kv_reusable_tokens);

    const first = [_]Message{
        msg(.system, 50, "sys"),
        msg(.user, 40, "hello"),
    };
    const next_res = try trimmer.step(a, &first);
    try t.expect(!next_res.kv_prefix_preserved);
    try t.expectEqual(@as(u64, 0), next_res.kv_reusable_tokens);
    try t.expectEqual(@as(u64, 0), trimmer.prefix_hit_turns);

    const second = [_]Message{
        msg(.system, 50, "sys"),
        msg(.user, 40, "hello"),
        msg(.assistant, 30, "hi"),
    };
    const hit_res = try trimmer.step(a, &second);
    try t.expect(hit_res.kv_prefix_preserved);
    try t.expectEqual(@as(u64, 90), hit_res.kv_reusable_tokens);
    try t.expectEqual(@as(u64, 1), trimmer.prefix_hit_turns);
}
