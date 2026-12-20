//! Developer-role normalization, per-mode model-card sampling defaults, and exact penalty/bias contract parity.
const std = @import("std");
const api = @import("engine_api");
const core = @import("core");
const server = @import("root.zig");
const json = server.json;
const errors = @import("errors.zig");
const fields = @import("fields.zig");
const family = @import("family_sampling.zig");
const messages = @import("messages.zig");
const kimi = @import("kimi_prompt.zig");
const late = @import("late_system_test.zig");
const t = std.testing;

fn promptText(ids: []const u32) ![]u8 {
    const out = try t.allocator.alloc(u8, ids.len);
    for (ids, out) |id, *b| b.* = @intCast(id);
    return out;
}

test "developer role: chat, responses, and messages render identical prompts for leading and mid-conversation turns" {
    var text: late.DropLate = .{};
    var backend: late.Capture = .{};
    defer t.allocator.free(backend.prompt);
    var srv = try server.Server.init(t.allocator, t.io, backend.engine(), text.text(), .{
        .served_name = "m",
        .model_ids = &.{"m"},
        .enable_thinking = false,
        .use_drafts = false,
    }, null);
    defer srv.deinit();
    try t.expectEqualStrings("user", srv.late_system);

    const chat_sys =
        \\{"model":"m","max_tokens":4,"messages":[{"role":"system","content":"lead"},{"role":"system","content":"rules"},{"role":"user","content":"hi"},{"role":"system","content":"stay brief"},{"role":"assistant","content":"ok"},{"role":"user","content":"go"}]}
    ;
    const chat_dev =
        \\{"model":"m","max_tokens":4,"messages":[{"role":"system","content":"lead"},{"role":"developer","content":"rules"},{"role":"user","content":"hi"},{"role":"developer","content":"stay brief"},{"role":"assistant","content":"ok"},{"role":"user","content":"go"}]}
    ;
    const resp_dev =
        \\{"model":"m","max_output_tokens":4,"instructions":"lead","input":[{"role":"developer","content":[{"type":"input_text","text":"rules"}]},{"role":"user","content":"hi"},{"role":"developer","content":"stay brief"},{"role":"assistant","content":"ok"},{"role":"user","content":"go"}]}
    ;
    const msg_dev =
        \\{"model":"m","max_tokens":4,"system":"lead","messages":[{"role":"developer","content":"rules"},{"role":"user","content":"hi"},{"role":"developer","content":"stay brief"},{"role":"assistant","content":"ok"},{"role":"user","content":"go"}]}
    ;
    const msg_count =
        \\{"model":"m","system":"lead","messages":[{"role":"developer","content":"rules"},{"role":"user","content":"hi"},{"role":"developer","content":"stay brief"},{"role":"assistant","content":"ok"},{"role":"user","content":"go"}]}
    ;

    const r_sys = try late.exchange(srv, "/v1/chat/completions", chat_sys);
    defer t.allocator.free(r_sys.body);
    try t.expectEqual(@as(u16, 200), r_sys.status);
    const want = try t.allocator.dupe(u32, backend.prompt);
    defer t.allocator.free(want);

    for ([_][2][]const u8{
        .{ "/v1/chat/completions", chat_dev },
        .{ "/v1/responses", resp_dev },
        .{ "/v1/messages", msg_dev },
    }) |case| {
        const got = try late.exchange(srv, case[0], case[1]);
        defer t.allocator.free(got.body);
        try t.expectEqual(@as(u16, 200), got.status);
        try t.expectEqualSlices(u32, want, backend.prompt);
    }

    const rendered = try promptText(want);
    defer t.allocator.free(rendered);
    try t.expect(std.mem.indexOf(u8, rendered, "[system]lead\n\nrules\n") != null);
    try t.expect(std.mem.indexOf(u8, rendered, "[user]stay brief\n") != null);
    try t.expect(std.mem.indexOf(u8, rendered, "[developer]") == null);

    const counted = try late.exchange(srv, "/v1/messages/count_tokens", msg_count);
    defer t.allocator.free(counted.body);
    try t.expectEqual(@as(u16, 200), counted.status);
    const want_count = try std.fmt.allocPrint(t.allocator, "\"input_tokens\": {d}", .{want.len});
    defer t.allocator.free(want_count);
    try t.expect(std.mem.indexOf(u8, counted.body, want_count) != null);

    // Leading developer alone on /v1/messages matches leading system on /v1/chat/completions.
    const solo_chat = try late.exchange(srv, "/v1/chat/completions", "{\"model\":\"m\",\"max_tokens\":4,\"messages\":[{\"role\":\"developer\",\"content\":\"only\"},{\"role\":\"user\",\"content\":\"hi\"}]}");
    defer t.allocator.free(solo_chat.body);
    try t.expectEqual(@as(u16, 200), solo_chat.status);
    const solo_ids = try t.allocator.dupe(u32, backend.prompt);
    defer t.allocator.free(solo_ids);
    const solo_msg = try late.exchange(srv, "/v1/messages", "{\"model\":\"m\",\"max_tokens\":4,\"messages\":[{\"role\":\"developer\",\"content\":\"only\"},{\"role\":\"user\",\"content\":\"hi\"}]}");
    defer t.allocator.free(solo_msg.body);
    try t.expectEqual(@as(u16, 200), solo_msg.status);
    try t.expectEqualSlices(u32, solo_ids, backend.prompt);

    // Unsupported blocks/fields on developer and leading system placement rule on /v1/messages stay refused.
    const bad_img = try late.exchange(srv, "/v1/messages", "{\"model\":\"m\",\"max_tokens\":4,\"messages\":[{\"role\":\"developer\",\"content\":[{\"type\":\"image\",\"source\":{\"type\":\"url\",\"url\":\"https://example.com/a.png\"}}]},{\"role\":\"user\",\"content\":\"hi\"}]}");
    defer t.allocator.free(bad_img.body);
    try t.expectEqual(@as(u16, 400), bad_img.status);
    const bad_clear = try late.exchange(srv, "/v1/messages", "{\"model\":\"m\",\"max_tokens\":4,\"messages\":[{\"role\":\"developer\",\"content\":\"x\",\"clear_at\":\"next\"},{\"role\":\"user\",\"content\":\"hi\"}]}");
    defer t.allocator.free(bad_clear.body);
    try t.expectEqual(@as(u16, 400), bad_clear.status);
    const bad_sys = try late.exchange(srv, "/v1/messages", "{\"model\":\"m\",\"max_tokens\":4,\"messages\":[{\"role\":\"system\",\"content\":\"b\"},{\"role\":\"user\",\"content\":\"a\"}]}");
    defer t.allocator.free(bad_sys.body);
    try t.expectEqual(@as(u16, 400), bad_sys.status);
    try t.expect(std.mem.indexOf(u8, bad_sys.body, "mid-conversation system messages must follow a user turn and precede an assistant or end") != null);
}

test "developer role: kimi renderer and title-request detector normalize developer identically to system" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const sys_msgs = (try json.parse(a, "[{\"role\":\"system\",\"content\":\"rules\"},{\"role\":\"user\",\"content\":\"hi\"}]")).ok;
    const dev_msgs = (try json.parse(a, "[{\"role\":\"developer\",\"content\":\"rules\"},{\"role\":\"user\",\"content\":\"hi\"}]")).ok;
    const sys_segs = try kimi.render(a, sys_msgs, .{});
    const dev_segs = try kimi.render(a, dev_msgs, .{});
    try t.expectEqual(sys_segs.len, dev_segs.len);
    for (sys_segs, dev_segs) |s, d| {
        try t.expectEqualStrings(s.text, d.text);
        try t.expectEqual(s.allow_special, d.allow_special);
        try t.expectEqual(s.request, d.request);
    }

    const dev_title = (try json.parse(a, "[{\"role\":\"developer\",\"content\":\"Generate a short title.\"},{\"role\":\"user\",\"content\":\"hello\"}]")).ok;
    try t.expect(messages.isTitleRequest(dev_title, false));
    try t.expect(!messages.isTitleRequest(dev_title, true));
}

test "per-mode sampling: shipped families, mode_sampling overlays, startupAuto, and CLI precedence" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const base_cfg = "{\"do_sample\":true,\"temperature\":1.0,\"top_k\":20,\"top_p\":0.95}";

    // Complete Qwen 3.5 / Qwen 4 / Flash-Next instruct card coverage.
    for ([_][]const u8{ "qwen3_5", "qwen3_5_moe", "qwen4", "qwen4_text", "qwen4_exp", "qwen4_moe", "qwen3_8_flash_next", "sensenova_loop" }) |mt| {
        try t.expect(family.hasInstruct(mt));
        const out = (try family.resolveInstruct(a, mt, base_cfg, .{}, true, "card")).?;
        try t.expectEqual(@as(f64, 0.7), out.get("temperature").?.float);
        try t.expectEqual(@as(f64, 0.8), out.get("top_p").?.float);
        try t.expectEqual(@as(?i64, 20), out.get("top_k").?.int64());
        try t.expectEqual(@as(f64, 1.5), out.get("presence_penalty").?.float);
    }

    // Families without built-in instruct cards keep null defaults until mode_sampling supplies them.
    for ([_][]const u8{ "glm5_next", "glm_moe_dsa", "nemotron_h", "gemma4", "gemma4_text" }) |mt| {
        try t.expect((try family.resolve(a, mt, null, .{})) == null);
        const auto_none = try family.startupAuto(a, mt, base_cfg, .{}, true);
        try t.expect(auto_none.set == null and auto_none.problem == null);
    }
    const mode_cfg =
        \\{"do_sample":true,"temperature":1.0,"top_p":0.95,"top_k":64,
        \\ "mode_sampling":{
        \\  "thinking":{"temperature":1.0,"top_p":0.95,"top_k":40,"min_p":0.05,"presence_penalty":0.25,"repetition_penalty":1.15},
        \\  "standard":{"temperature":0.6,"top_p":0.85,"top_k":20,"presence_penalty":1.25}
        \\ }}
    ;
    for ([_][]const u8{ "qwen4", "deepseek_v41", "mistral_large5", "glm5_next", "nemotron_h", "gemma4" }) |mt| {
        const thinking = (try family.resolveWithPenalties(a, mt, mode_cfg, .{}, true)).?;
        try t.expectEqual(@as(f64, 1.0), thinking.get("temperature").?.float);
        try t.expectEqual(@as(f64, 0.95), thinking.get("top_p").?.float);
        try t.expectEqual(@as(?i64, 40), thinking.get("top_k").?.int64());
        try t.expectEqual(@as(f64, 0.05), thinking.get("min_p").?.float);
        try t.expectEqual(@as(f64, 0.25), thinking.get("presence_penalty").?.float);
        try t.expect(thinking.get("repetition_penalty") == null);

        const auto = try family.startupAuto(a, mt, mode_cfg, .{}, true);
        try t.expect(auto.problem == null);
        try t.expect(auto.note != null and std.mem.indexOf(u8, auto.note.?, "repetition_penalty") != null);
        const std_set = auto.set.?;
        try t.expectEqual(@as(f64, 0.6), std_set.get("temperature").?.float);
        try t.expectEqual(@as(f64, 0.85), std_set.get("top_p").?.float);
        try t.expectEqual(@as(?i64, 20), std_set.get("top_k").?.int64());
        try t.expectEqual(@as(f64, 1.25), std_set.get("presence_penalty").?.float);
        try t.expect(std_set.get("min_p") == null or std.mem.eql(u8, mt, "mistral_large5"));

        // Explicit --instruct-sampling none disables mode_sampling.standard.
        const off = try family.startup(a, mt, mode_cfg, .{}, true, "none");
        try t.expect(off.set == null and off.problem == null);

        // Explicit --instruct-sampling card works for any family whose checkpoint defines mode_sampling.standard.
        const card = try family.startup(a, mt, mode_cfg, .{}, true, "card");
        try t.expect(card.set != null and card.problem == null);
        try t.expectEqual(@as(f64, 0.6), card.set.?.get("temperature").?.float);
    }

    // Engine without penalties strips mode_sampling penalties cleanly and reports a startup note.
    const no_pen_thinking = (try family.resolveWithPenalties(a, "gemma4", mode_cfg, .{}, false)).?;
    try t.expect(no_pen_thinking.get("presence_penalty") == null);
    const no_pen_auto = try family.startupAuto(a, "gemma4", mode_cfg, .{}, false);
    try t.expect(no_pen_auto.problem == null and no_pen_auto.set != null);
    try t.expect(no_pen_auto.set.?.get("presence_penalty") == null);
    try t.expect(std.mem.indexOf(u8, no_pen_auto.note.?, "mode_sampling.standard") != null);

    // Serve CLI flags override both thinking and standard modes (including --temperature 0).
    const cli_greedy = try family.startupAuto(a, "nemotron_h", mode_cfg, .{ .temperature = 0, .top_k = 10 }, true);
    try t.expectEqual(@as(f64, 0), cli_greedy.set.?.get("temperature").?.float);
    try t.expectEqual(@as(?i64, 10), cli_greedy.set.?.get("top_k").?.int64());

    // Invalid mode_sampling blocks fail closed in resolve, resolveInstruct, startup, and startupAuto.
    for ([_][]const u8{
        "{\"mode_sampling\":[]}",
        "{\"mode_sampling\":{\"unknown\":{}}}",
        "{\"mode_sampling\":{\"thinking\":{\"temperature\":-1}}}",
        "{\"mode_sampling\":{\"standard\":{\"top_k\":1.5}}}",
        "{\"mode_sampling\":{\"standard\":{\"top_p\":0}}}",
    }) |bad| {
        try t.expectError(error.InvalidModeSampling, family.resolve(a, "gemma4", bad, .{}));
        const res = try family.startupAuto(a, "gemma4", bad, .{}, true);
        try t.expect(res.set == null and res.problem != null);
    }
}

test "per-mode sampling: greedy standard mode overrides thinking temperature while explicit caller fields always win" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var text: late.DropLate = .{};
    var backend: late.Capture = .{};
    defer t.allocator.free(backend.prompt);
    var srv = try server.Server.init(t.allocator, t.io, backend.engine(), text.text(), .{
        .served_name = "m",
        .model_ids = &.{"m"},
        .use_drafts = false,
        .default_sampling = (try json.parse(a, "{\"temperature\":1.0,\"top_p\":0.95,\"top_k\":40}")).ok,
        .instruct_sampling = (try json.parse(a, "{\"temperature\":0,\"top_p\":0.8,\"top_k\":20,\"presence_penalty\":1.5}")).ok,
    }, null);
    defer srv.deinit();
    srv.info.penalties = true;
    var cx: errors.Cx = .{ .a = a };

    const omitted = (try json.parse(a, "{\"model\":\"m\",\"seed\":7}")).ok;
    const null_temp = (try json.parse(a, "{\"model\":\"m\",\"temperature\":null,\"seed\":7}")).ok;
    const explicit = (try json.parse(a, "{\"model\":\"m\",\"temperature\":0.4,\"seed\":7}")).ok;
    const bad = (try json.parse(a, "{\"model\":\"m\",\"min_p\":2}")).ok;

    // Thinking OFF with omitted or null temperature obeys standard mode's greedy temperature 0.
    try t.expect((try srv.resolveSampling(&cx, omitted, 0, &.{}, true)) == null);
    try t.expectEqualDeep(api.Penalties{}, try srv.resolvePenalties(&cx, omitted, true));
    try t.expect((try srv.resolveSampling(&cx, null_temp, 0, &.{}, true)) == null);

    // Thinking ON keeps thinking defaults; explicit caller temperature always wins; bad fields still refuse.
    const on = (try srv.resolveSampling(&cx, omitted, 0, &.{}, false)).?;
    try t.expectApproxEqAbs(@as(f64, 1.0), @as(f64, on.temperature), 1e-6);
    try t.expectEqual(@as(u32, 40), on.top_k);
    const chosen = (try srv.resolveSampling(&cx, explicit, 0, &.{}, true)).?;
    try t.expectApproxEqAbs(@as(f64, 0.4), @as(f64, chosen.temperature), 1e-6);
    try t.expectEqual(@as(u32, 20), chosen.top_k);
    try t.expectError(error.Refused, srv.resolveSampling(&cx, bad, 0, &.{}, true));
}

test "exact penalties and logit_bias: server resolution matches core mode_sampling digest and FP32 bit parity" {
    const ms = core.mode_sampling;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg_json =
        \\{"temperature":1.0,"top_p":0.95,"top_k":40,"min_p":0.05,
        \\ "mode_sampling":{
        \\  "thinking":{"temperature":1.0,"top_p":0.95,"top_k":40,"min_p":0.05,"presence_penalty":0.25},
        \\  "standard":{"temperature":0.7,"top_p":0.8,"top_k":20,"min_p":0.0,"presence_penalty":1.5,"frequency_penalty":0.5}
        \\ }}
    ;
    const card = try ms.parseGenerationConfig(a, cfg_json);
    const thinking_json = (try family.resolveWithPenalties(a, "qwen4", cfg_json, .{}, true)).?;
    const std_startup = try family.startupAuto(a, "qwen4", cfg_json, .{}, true);
    var text: late.DropLate = .{};
    var backend: late.Capture = .{};
    defer t.allocator.free(backend.prompt);
    var srv = try server.Server.init(t.allocator, t.io, backend.engine(), text.text(), .{
        .served_name = "m",
        .model_ids = &.{"m"},
        .use_drafts = false,
        .default_sampling = thinking_json,
        .instruct_sampling = std_startup.set,
    }, null);
    defer srv.deinit();
    srv.info.penalties = true;
    srv.info.repetition_penalty = true;

    var cx: errors.Cx = .{ .a = a };
    const cases = [_]struct { instruct: bool, mode: ms.Mode, req: []const u8, ov: ms.RequestOverrides }{
        .{ .instruct = false, .mode = .thinking, .req = "{\"seed\":1}", .ov = .{} },
        .{ .instruct = true, .mode = .standard, .req = "{\"seed\":1}", .ov = .{} },
        .{ .instruct = true, .mode = .standard, .req = "{\"seed\":1,\"temperature\":0.25,\"presence_penalty\":0,\"repetition_penalty\":1.1}", .ov = .{ .sampling = .{ .temperature = 0.25, .presence_penalty = 0, .repetition_penalty = 1.1 } } },
    };
    for (cases) |c| {
        const body = (try json.parse(a, c.req)).ok;
        const s = (try srv.resolveSampling(&cx, body, 0, &.{}, c.instruct)).?;
        const p = try srv.resolvePenalties(&cx, body, c.instruct);
        const from_srv: ms.ResolvedSampling = .{
            .temperature = s.temperature,
            .top_p = s.top_p,
            .top_k = s.top_k,
            .min_p = s.min_p,
            .repetition_penalty = p.repetition,
            .presence_penalty = p.presence,
            .frequency_penalty = p.frequency,
        };
        var from_core = try ms.resolve(a, c.ov, card, c.mode);
        defer from_core.deinit(a);
        try from_srv.assertDigest(try from_core.digest());
    }

    // Empty logit_bias is admitted as no-op while non-empty logit_bias refuses cleanly before submission.
    _ = try fields.parseNumbers(&cx, (try json.parse(a, "{\"logit_bias\":{}}")).ok);
    try t.expectError(error.Refused, fields.parseNumbers(&cx, (try json.parse(a, "{\"logit_bias\":{\"7\":1.5}}")).ok));

    // Exact FP32 penalty + canonical logit_bias parity across serial, cached, and drafted preparations.
    const biases = [_]ms.BiasEntry{ .{ .token_id = 3, .bias = -2.5 }, .{ .token_id = 1, .bias = 0.75 } };
    const rev_biases = [_]ms.BiasEntry{ .{ .token_id = 1, .bias = 0.75 }, .{ .token_id = 3, .bias = -2.5 } };
    var serial = try ms.resolve(a, .{ .sampling = .{ .repetition_penalty = 1.1 }, .logit_bias = &biases }, card, .standard);
    defer serial.deinit(a);
    var drafted = try ms.resolve(a, .{ .sampling = .{ .repetition_penalty = 1.1 }, .logit_bias = &rev_biases }, card, .standard);
    defer drafted.deinit(a);
    try drafted.assertDigest(try serial.digest());
    var row_a = [_]f32{ 0.5, -0.75, 2.0, 1.25 };
    var row_b = row_a;
    const seen = [_]bool{ true, true, false, true };
    const counts = [_]u32{ 2, 1, 0, 3 };
    try serial.apply(&row_a, &seen, &counts);
    try drafted.apply(&row_b, &seen, &counts);
    try t.expectEqualSlices(u8, std.mem.asBytes(&row_a), std.mem.asBytes(&row_b));
}

test "greedy instruct requests never leak thinking-mode penalties while explicit penalties win" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var text: late.DropLate = .{};
    var backend: late.Capture = .{};
    defer t.allocator.free(backend.prompt);
    const thinking = (try json.parse(a, "{\"temperature\":1.0,\"top_p\":0.95,\"top_k\":40,\"presence_penalty\":0.25,\"frequency_penalty\":0.1}")).ok;

    // Case 1: standard mode sets temperature 0; omitted/null temperature stays greedy with zero penalties.
    var greedy_std = try server.Server.init(t.allocator, t.io, backend.engine(), text.text(), .{
        .served_name = "m",
        .model_ids = &.{"m"},
        .use_drafts = false,
        .default_sampling = thinking,
        .instruct_sampling = (try json.parse(a, "{\"temperature\":0,\"top_p\":0.8,\"top_k\":20}")).ok,
    }, null);
    defer greedy_std.deinit();
    greedy_std.info.penalties = true;
    var cx: errors.Cx = .{ .a = a };
    const omitted = (try json.parse(a, "{\"model\":\"m\",\"seed\":7}")).ok;
    const null_temp = (try json.parse(a, "{\"model\":\"m\",\"temperature\":null,\"seed\":7}")).ok;
    const explicit_pen = (try json.parse(a, "{\"model\":\"m\",\"presence_penalty\":0.4,\"frequency_penalty\":0.2}")).ok;
    try t.expect((try greedy_std.resolveSampling(&cx, omitted, 0, &.{}, true)) == null);
    try t.expectEqualDeep(api.Penalties{}, try greedy_std.resolvePenalties(&cx, omitted, true));
    try t.expect((try greedy_std.resolveSampling(&cx, null_temp, 0, &.{}, true)) == null);
    try t.expectEqualDeep(api.Penalties{}, try greedy_std.resolvePenalties(&cx, null_temp, true));
    try t.expectEqualDeep(api.Penalties{ .presence = 0.4, .frequency = 0.2 }, try greedy_std.resolvePenalties(&cx, explicit_pen, true));
    // Thinking ON still receives thinking-mode defaults including its configured penalties.
    try t.expect((try greedy_std.resolveSampling(&cx, omitted, 0, &.{}, false)) != null);
    try t.expectEqualDeep(api.Penalties{ .presence = 0.25, .frequency = 0.1 }, try greedy_std.resolvePenalties(&cx, omitted, false));

    // Case 2: sampled standard mode with explicit temperature 0 never leaks thinking or standard penalties.
    var sampled_std = try server.Server.init(t.allocator, t.io, backend.engine(), text.text(), .{
        .served_name = "m",
        .model_ids = &.{"m"},
        .use_drafts = false,
        .default_sampling = thinking,
        .instruct_sampling = (try json.parse(a, "{\"temperature\":0.7,\"top_p\":0.8,\"top_k\":20,\"presence_penalty\":1.5}")).ok,
    }, null);
    defer sampled_std.deinit();
    sampled_std.info.penalties = true;
    const req_greedy = (try json.parse(a, "{\"model\":\"m\",\"temperature\":0}")).ok;
    const req_greedy_pen = (try json.parse(a, "{\"model\":\"m\",\"temperature\":0,\"presence_penalty\":0.4}")).ok;
    try t.expect((try sampled_std.resolveSampling(&cx, req_greedy, 0, &.{}, true)) == null);
    try t.expectEqualDeep(api.Penalties{}, try sampled_std.resolvePenalties(&cx, req_greedy, true));
    try t.expect((try sampled_std.resolveSampling(&cx, req_greedy_pen, 0, &.{}, true)) == null);
    try t.expectEqualDeep(api.Penalties{ .presence = 0.4 }, try sampled_std.resolvePenalties(&cx, req_greedy_pen, true));

    // startup validates mode_sampling under do_sample false and skips card note when standard sets 0.
    const bad_greedy = try family.startup(a, "qwen4", "{\"do_sample\":false,\"mode_sampling\":{\"unknown\":{}}}", .{}, true, "card");
    try t.expect(bad_greedy.set == null and bad_greedy.problem != null);
    const zero_card = try family.startup(a, "qwen4", "{\"mode_sampling\":{\"standard\":{\"temperature\":0.7,\"presence_penalty\":0}}}", .{}, false, "card");
    try t.expect(zero_card.set != null and zero_card.note == null and zero_card.problem == null);
}
