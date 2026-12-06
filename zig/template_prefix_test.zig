//! Byte stability of committed chat templates and native renderers as an agent transcript grows.
const std = @import("std");
const template = @import("src/core/template/template.zig");
const json = @import("json");
const deepseek = @import("src/families/deepseek_v41/serve/template.zig");
const kimi = @import("src/server/kimi_prompt.zig");
const t = std.testing;
const A = std.mem.Allocator;
const V = std.json.Value;

const transcript =
    \\[{"role":"system","content":"Keep answers brief; retain café and 世界 exactly."},
    \\{"role":"user","content":"Question one: read alpha."},
    \\{"role":"assistant","content":"Call alpha.","reasoning_content":"reason-alpha","tool_calls":[{"id":"call-a","type":"function","function":{"name":"lookup","arguments":{"key":"alpha"}}}]},
    \\{"role":"tool","tool_call_id":"call-a","name":"lookup","content":"Result alpha: café 世界."},
    \\{"role":"assistant","content":"Answer one.","reasoning_content":"reason-answer-one"},
    \\{"role":"user","content":"Question two: read beta."},
    \\{"role":"assistant","content":"Call beta.","reasoning_content":"reason-beta","tool_calls":[{"id":"call-b","type":"function","function":{"name":"lookup","arguments":{"key":"beta"}}}]},
    \\{"role":"tool","tool_call_id":"call-b","name":"lookup","content":"Result beta: line one.\nLine two."},
    \\{"role":"assistant","content":"Answer two.","reasoning_content":"reason-answer-two"},
    \\{"role":"user","content":"Question three: summarize."},
    \\{"role":"assistant","content":"Summary.","reasoning_content":"reason-summary"},
    \\{"role":"user","content":"Question four: finish."}]
;
const tool_json =
    \\[{"type":"function","function":{"name":"lookup","description":"Read a value; café 世界.","parameters":{"type":"object","properties":{"key":{"type":"string"}},"required":["key"]}}}]
;
const reasons = [_][]const u8{ "reason-alpha", "reason-answer-one", "reason-beta", "reason-answer-two", "reason-summary" };
const reason_at = [_]usize{ 2, 4, 6, 8, 10 };
const Policy = enum { stable, qwen_drop, dory_drop, lfm_drop, glm_drop };
const Fixture = struct { name: []const u8, source: []const u8, context: []const u8 = "{}", policy: Policy = .stable, medium: bool = false, off_hides_reasons: bool = false };
const fixtures = [_]Fixture{
    .{ .name = "ChatML control", .source = @embedFile("src/server/fixtures/control_tokens/chatml.jinja") },
    .{ .name = "DeepSeek control (not the native encoder)", .source = @embedFile("src/server/fixtures/control_tokens/deepseek.jinja") },
    .{ .name = "GLM control", .source = @embedFile("src/server/fixtures/control_tokens/glm.jinja") },
    .{ .name = "Inkling 2", .source = @embedFile("src/families/inkling2/fixtures/chat_template.jinja") },
    .{ .name = "Inkling 2 release", .source = @embedFile("src/families/inkling2/fixtures/release_chat_template.jinja") },
    .{ .name = "Qwen3.8 default", .source = @embedFile("src/server/fixtures/thinking/qwen38.jinja") },
    .{ .name = "Qwen3.8 drop", .source = @embedFile("src/server/fixtures/thinking/qwen38.jinja"), .context = "{\"preserve_thinking\":false}", .policy = .qwen_drop },
    .{ .name = "Dory default", .source = @embedFile("src/server/fixtures/dory/chat_template.jinja"), .policy = .dory_drop },
    .{ .name = "Dory medium", .source = @embedFile("src/server/fixtures/dory/chat_template.jinja"), .context = "{\"medium_effort\":true}", .policy = .dory_drop, .medium = true },
    .{ .name = "Dory keep", .source = @embedFile("src/server/fixtures/dory/chat_template.jinja"), .context = "{\"truncate_history_thinking\":false}" },
    .{ .name = "GLM-5.3 default", .source = @embedFile("src/server/fixtures/thinking/glm53.jinja") },
    .{ .name = "GLM-5.3 clear", .source = @embedFile("src/server/fixtures/thinking/glm53.jinja"), .context = "{\"clear_thinking\":true}", .policy = .glm_drop },
    .{ .name = "LFM2 default", .source = @embedFile("src/server/fixtures/thinking/lfm2.jinja"), .policy = .lfm_drop },
    .{ .name = "LFM2 keep", .source = @embedFile("src/server/fixtures/thinking/lfm2.jinja"), .context = "{\"preserve_thinking\":true}" },
    // the release's encoder writes no reasoning with thinking off; history stays a prefix either way
    .{ .name = "ERNIE 5.5", .source = @embedFile("src/families/ernie5_5/chat_template.jinja"), .off_hides_reasons = true },
};

fn parse(a: A, text: []const u8) !V {
    return std.json.parseFromSliceLeaky(V, a, text, .{});
}

fn prefix(messages: V, count: usize) V {
    var array = messages.array;
    array.items = array.items[0..count];
    array.capacity = count;
    return .{ .array = array };
}

// Expected edits are fixed strings from the checkpoint's history rule, never a stripped comparison of both renders.
fn edited(a: A, before: []const u8, policy: Policy, new_user: bool) ![]const u8 {
    if (policy == .stable or !new_user) return before;
    var expected = before;
    for (reasons) |reason| {
        const old = switch (policy) {
            .qwen_drop => try std.fmt.allocPrint(a, "<think>\n{s}\n</think>\n\n", .{reason}),
            .dory_drop => try std.fmt.allocPrint(a, "<think>\n{s}</think>", .{reason}),
            .lfm_drop, .glm_drop => try std.fmt.allocPrint(a, "<think>{s}</think>", .{reason}),
            .stable => unreachable,
        };
        expected = try std.mem.replaceOwned(u8, a, expected, old, if (policy == .qwen_drop or policy == .lfm_drop) "" else "<think></think>");
    }
    if (policy == .qwen_drop) {
        expected = try std.mem.replaceOwned(u8, a, expected, "<|im_start|>assistant\n<think>\n\n</think>\n\n", "<|im_start|>assistant\n");
    }
    if (policy == .lfm_drop) {
        expected = try std.mem.replaceOwned(u8, a, expected, "<|im_start|>assistant\n<think></think>", "<|im_start|>assistant\n");
    }
    return expected;
}

fn expectPrefix(expected: []const u8, after: []const u8) !void {
    if (after.len < expected.len) return error.HistoryShrank;
    try t.expectEqualStrings(expected, after[0..expected.len]);
}

fn expectReasons(text: []const u8, messages: V, count: usize, drops: bool, visible: bool) !void {
    var last_user: usize = 0;
    for (messages.array.items[0..count], 0..) |message, i| {
        if (std.mem.eql(u8, message.object.get("role").?.string, "user")) last_user = i;
    }
    for (reasons, reason_at) |reason, at| {
        const keep = visible and at < count and (!drops or at > last_user);
        try t.expectEqual(@as(usize, @intFromBool(keep)), std.mem.count(u8, text, reason));
    }
}

fn expectContent(text: []const u8, messages: V, count: usize) !void {
    for (messages.array.items[0..count]) |message| {
        const content = message.object.get("content").?.string;
        try t.expectEqual(@as(usize, 1), std.mem.count(u8, text, content));
    }
}

fn contextOf(a: A, fixture: Fixture, thinking: bool) !V {
    var context = try parse(a, fixture.context);
    try context.object.put(a, "bos_token", .{ .string = "<s>" });
    try context.object.put(a, "eos_token", .{ .string = "</s>" });
    try context.object.put(a, "enable_thinking", .{ .bool = thinking });
    return context;
}

test "prefix stability: every committed chat fixture retains history or makes only its specified thinking edit" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const messages = try parse(a, transcript);
    const tools = try parse(a, tool_json);
    for (fixtures) |fixture| {
        std.debug.print("prefix stability: {s}\n", .{fixture.name});
        var compiled = try template.compile(t.allocator, fixture.source, null);
        defer compiled.deinit();
        for ([_]bool{ true, false }) |thinking| {
            const context = try contextOf(a, fixture, thinking);
            var before: []const u8 = "";
            // Qwen requires a user query; every append is checked after the initial system/user pair.
            for (2..messages.array.items.len + 1) |count| {
                const history = prefix(messages, count);
                const out = try template.render(a, &compiled, history, tools, context, false, null);
                try t.expect(out.len > 0);
                try t.expect(std.mem.indexOf(u8, out, "Keep answers brief") != null);
                try t.expect(std.mem.indexOf(u8, out, "lookup") != null);
                try t.expectEqualStrings(out, try template.render(a, &compiled, history, tools, context, false, null));
                try expectReasons(out, messages, count, fixture.policy != .stable, thinking or !fixture.off_hides_reasons);
                try expectContent(out, messages, count);
                const new_user = std.mem.eql(u8, messages.array.items[count - 1].object.get("role").?.string, "user");
                var expected = try edited(a, before, fixture.policy, new_user);
                if (fixture.medium) {
                    try t.expectEqual(@as(usize, 1), std.mem.count(u8, out, "{reasoning effort: efficient}"));
                    if (new_user) expected = try std.mem.replaceOwned(u8, a, expected, "\n\n{reasoning effort: efficient}", "");
                }
                try expectPrefix(expected, out);
                // Generation openers are suffixes and must not become part of the retained completed history.
                const generation = try template.render(a, &compiled, history, tools, context, true, null);
                try expectPrefix(out, generation);
                try t.expectEqualStrings(generation, try template.render(a, &compiled, history, tools, context, true, null));
                if (count > 2) {
                    const previous = try template.render(a, &compiled, prefix(messages, count - 1), tools, context, false, null);
                    try t.expectEqualStrings(before, previous);
                }
                before = out;
            }
            // Recompiling must not change identical inputs after the compiled renderer has seen every shorter history.
            try t.expectEqualStrings(before, try template.renderChat(a, fixture.source, messages, tools, context, false, null));
        }
    }
}

fn nativeValue(a: A, value: V) !json.Value {
    const text = try std.json.Stringify.valueAlloc(a, value, .{});
    return switch (try json.parseText(a, text)) {
        .ok => |v| v,
        .err => error.BadTranscript,
    };
}

fn nativeRender(a: A, messages: json.Value, tools: json.Value, is_kimi: bool, thinking: bool, generation: bool) ![]const u8 {
    if (is_kimi) {
        const segments = try kimi.render(a, messages, .{ .tools = tools, .thinking = thinking, .add_generation_prompt = generation });
        var bytes: std.Io.Writer.Allocating = .init(a);
        for (segments) |segment| try bytes.writer.writeAll(segment.text);
        return bytes.written();
    }
    var problem: deepseek.Problem = .{};
    return deepseek.render(a, messages, .{ .tools = if (tools == .array) tools.array else &.{}, .thinking = thinking, .add_generation_prompt = generation }, &problem);
}

test "prefix stability: native DeepSeek and Kimi retain tool-enabled transcript bytes and repeat identically" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const messages = try parse(a, transcript);
    const tools = try nativeValue(a, try parse(a, tool_json));
    for ([_]bool{ false, true }) |is_kimi| {
        for ([_]bool{ true, false }) |thinking| {
            var before: []const u8 = "";
            for (2..messages.array.items.len + 1) |count| {
                const history = try nativeValue(a, prefix(messages, count));
                const out = try nativeRender(a, history, tools, is_kimi, thinking, false);
                try t.expect(out.len > 0);
                try expectReasons(out, messages, count, false, thinking);
                try expectContent(out, messages, count);
                try expectPrefix(before, out);
                try t.expectEqualStrings(out, try nativeRender(a, history, tools, is_kimi, thinking, false));
                const generation = try nativeRender(a, history, tools, is_kimi, thinking, true);
                try expectPrefix(out, generation);
                try t.expectEqualStrings(generation, try nativeRender(a, history, tools, is_kimi, thinking, true));
                if (count > 2) try t.expectEqualStrings(before, try nativeRender(a, try nativeValue(a, prefix(messages, count - 1)), tools, is_kimi, thinking, false));
                before = out;
            }
        }
    }
}

test "prefix stability: exact history oracle rejects changed system, answer, tool and extra thinking bytes" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const before = "system|<think>\nreason-alpha</think>|answer|tool";
    const expected = try edited(a, before, .dory_drop, true);
    try t.expectEqualStrings("system|<think></think>|answer|tool", expected);
    try expectPrefix(expected, try std.mem.concat(a, u8, &.{ expected, "|next" }));
    for ([_][]const u8{
        "System|<think></think>|answer|tool|next",
        "system|<think></think>|Answer|tool|next",
        "system|<think></think>|answer|Tool|next",
        "system|<think>extra</think>|answer|tool|next",
        "system|<think></think>|answer|too",
    }) |wrong| {
        try t.expect(!std.mem.startsWith(u8, wrong, expected));
    }
    try t.expectEqualStrings(before, try edited(a, before, .dory_drop, false));
    try t.expectEqualStrings(before, try edited(a, before, .stable, true));
}

test "prefix stability: native DeepSeek without tools drops all history thinking from the first render" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const messages = try parse(a,
        \\[{"role":"system","content":"Be brief."},{"role":"user","content":"Q1"},
        \\{"role":"assistant","content":"A1","reasoning_content":"discard-one"},
        \\{"role":"user","content":"Q2"},{"role":"assistant","content":"A2","reasoning_content":"discard-two"},
        \\{"role":"user","content":"Q3"}]
    );
    var before: []const u8 = "";
    for (2..messages.array.items.len + 1) |count| {
        const history = try nativeValue(a, prefix(messages, count));
        const out = try nativeRender(a, history, .null, false, true, false);
        try t.expect(std.mem.indexOf(u8, out, "discard-") == null);
        try expectPrefix(before, out);
        try t.expectEqualStrings(out, try nativeRender(a, history, .null, false, true, false));
        before = out;
    }
}

test "prefix stability: OCR templates have explicit non-chat contracts instead of a vacuous agent-history pass" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const messages = try parse(a, transcript);
    var diag: template.Diag = .{};
    defer if (diag.msg.len > 0) t.allocator.free(diag.msg);
    const parse_source = @embedFile("src/server/fixtures/nemotron_parse.jinja");
    try t.expectError(error.TemplateFailed, template.renderChat(t.allocator, parse_source, messages, .null, .null, false, &diag));
    try t.expect(diag.raised);
    try t.expectEqualStrings("Nemotron Parse requires one user message with one image", diag.msg);
    const source = @embedFile("src/families/uocr/chat_template.jinja");
    var context: V = .{ .object = .empty };
    try context.object.put(a, "bos_token", .{ .string = "<s>" });
    const first = try parse(a, "[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\"},{\"type\":\"text\",\"text\":\"Read first.\"}]}]");
    const second = try parse(a, "[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\"},{\"type\":\"text\",\"text\":\"Read first.\"}]},{\"role\":\"user\",\"content\":[{\"type\":\"image_url\"},{\"type\":\"text\",\"text\":\"Read second.\"}]}]");
    const one = try template.renderChat(a, source, first, .null, context, false, null);
    const two = try template.renderChat(a, source, second, .null, context, false, null);
    try t.expectEqualStrings("<s><PAGE><image>Read first.", one);
    try t.expectEqualStrings("<s><PAGE><image><PAGE><image>Read first.Read second.", two);
    try t.expect(!std.mem.startsWith(u8, two, one));
    try t.expectEqualStrings(two, try template.renderChat(a, source, second, .null, context, false, null));
}

test "prefix stability: every committed Jinja source belongs to the checked inventory" {
    const a = t.allocator;
    var dir = try std.Io.Dir.cwd().openDir(t.io, "zig/src", .{ .iterate = true });
    defer dir.close(t.io);
    var walker = try dir.walk(a);
    defer walker.deinit();
    var found: usize = 0;
    while (try walker.next(t.io)) |entry| {
        if (entry.kind != .file or !std.mem.endsWith(u8, entry.path, ".jinja")) continue;
        const source = try entry.dir.readFileAlloc(t.io, entry.basename, a, .limited(1 << 20));
        defer a.free(source);
        var covered = std.mem.eql(u8, source, @embedFile("src/server/fixtures/nemotron_parse.jinja")) or
            std.mem.eql(u8, source, @embedFile("src/families/uocr/chat_template.jinja"));
        for (fixtures) |fixture| covered = covered or std.mem.eql(u8, source, fixture.source);
        if (!covered) std.debug.print("prefix stability: add a history contract for {s}\n", .{entry.path});
        try t.expect(covered);
        found += 1;
    }
    try t.expect(found >= 11);
}

test "prefix stability: LFM2 removes only the specified old block including empty inline thinking" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const source = @embedFile("src/server/fixtures/thinking/lfm2.jinja");
    const messages = try parse(a,
        \\[{"role":"user","content":"Keep literal <think></think> in this user text."},
        \\{"role":"assistant","content":"<think></think>Answer empty."},
        \\{"role":"user","content":"Next question."}]
    );
    var context: V = .{ .object = .empty };
    try context.object.put(a, "bos_token", .{ .string = "<s>" });
    const before = try template.renderChat(a, source, prefix(messages, 2), .null, context, false, null);
    const after = try template.renderChat(a, source, messages, .null, context, false, null);
    const user = "<s><|im_start|>user\nKeep literal <think></think> in this user text.<|im_end|>\n";
    const old_assistant = "<|im_start|>assistant\n<think></think>Answer empty.<|im_end|>\n";
    const new_assistant = "<|im_start|>assistant\nAnswer empty.<|im_end|>\n";
    const expected = user ++ new_assistant;
    try t.expectEqualStrings(user ++ old_assistant, before);
    try t.expectEqualStrings(expected ++ "<|im_start|>user\nNext question.<|im_end|>\n", after);
    try t.expectEqualStrings(expected, try edited(a, before, .lfm_drop, true));
    try expectPrefix(expected, after);
    try t.expectEqualStrings(after, try template.renderChat(a, source, messages, .null, context, false, null));
    try context.object.put(a, "preserve_thinking", .{ .bool = true });
    try expectPrefix(before, try template.renderChat(a, source, messages, .null, context, false, null));
    const full = "system|<think>reason-alpha</think>|answer|tool";
    try t.expectEqualStrings("system||answer|tool", try edited(a, full, .lfm_drop, true));
    try t.expectEqualStrings(full, try edited(a, full, .lfm_drop, false));
    // A blanket empty-pair removal would change the user's literal text and must fail this exact prefix guard.
    const wrong = try std.mem.replaceOwned(u8, a, expected, "<think></think>", "");
    try t.expect(!std.mem.startsWith(u8, wrong, expected));
    const kept_empty = user ++ old_assistant ++ "next";
    try t.expect(!std.mem.startsWith(u8, kept_empty, expected));
    for (0..expected.len) |i| {
        const changed = try a.dupe(u8, expected ++ "next");
        changed[i] ^= 1;
        try t.expect(!std.mem.startsWith(u8, changed, expected));
    }
}

test "prefix stability: empty reasoning follows each checkpoint's exact history rule" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const messages = try parse(a,
        \\[{"role":"user","content":"Keep literal <think></think> in this user text."},
        \\{"role":"assistant","content":"Answer empty.","reasoning_content":""},
        \\{"role":"user","content":"Next question."}]
    );
    const Case = struct { fixture: Fixture, marker: []const u8, before_count: usize, after_count: usize };
    const cases = [_]Case{
        .{ .fixture = .{ .name = "Qwen empty drop", .source = @embedFile("src/server/fixtures/thinking/qwen38.jinja"), .context = "{\"preserve_thinking\":false}", .policy = .qwen_drop }, .marker = "<|im_start|>assistant\n<think>\n\n</think>\n\n", .before_count = 1, .after_count = 0 },
        .{ .fixture = .{ .name = "Dory empty", .source = @embedFile("src/server/fixtures/dory/chat_template.jinja"), .policy = .dory_drop }, .marker = "<|im_start|>assistant\n<think></think>", .before_count = 1, .after_count = 1 },
        .{ .fixture = .{ .name = "GLM empty clear", .source = @embedFile("src/server/fixtures/thinking/glm53.jinja"), .context = "{\"clear_thinking\":true}", .policy = .glm_drop }, .marker = "<|assistant|><think></think>", .before_count = 1, .after_count = 1 },
        .{ .fixture = .{ .name = "LFM2 empty", .source = @embedFile("src/server/fixtures/thinking/lfm2.jinja"), .policy = .lfm_drop }, .marker = "<|im_start|>assistant\n<think></think>", .before_count = 0, .after_count = 0 },
        .{ .fixture = .{ .name = "LFM2 empty keep", .source = @embedFile("src/server/fixtures/thinking/lfm2.jinja"), .context = "{\"preserve_thinking\":true}" }, .marker = "<|im_start|>assistant\n<think></think>", .before_count = 0, .after_count = 0 },
    };
    for (cases) |case| {
        const context = try contextOf(a, case.fixture, true);
        const before = try template.renderChat(a, case.fixture.source, prefix(messages, 2), .null, context, false, null);
        const after = try template.renderChat(a, case.fixture.source, messages, .null, context, false, null);
        try t.expectEqual(case.before_count, std.mem.count(u8, before, case.marker));
        try t.expectEqual(case.after_count, std.mem.count(u8, after, case.marker));
        try expectPrefix(try edited(a, before, case.fixture.policy, true), after);
        try expectContent(before, messages, 2);
        try expectContent(after, messages, 3);
        try t.expectEqualStrings(after, try template.renderChat(a, case.fixture.source, messages, .null, context, false, null));
    }
}
