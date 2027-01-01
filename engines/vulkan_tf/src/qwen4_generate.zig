//! Standalone Qwen4's greedy generation entry on the native Vulkan graph (TFP6 and bounded NVFP4 pool).
const std = @import("std");
const ultra = @import("qwen4_ultra");
const os = @import("os.zig");
const Tokenizer = @import("tokenizer.zig").Tokenizer;

pub const CliOptions = struct {
    prompt: []const u8 = "The capital of France is",
    chat: bool = false,
    thinking: bool = true,
    tokenizer_flag: ?[]const u8 = null,
    options: ultra.Options = .{ .context = 8192, .max_tokens = 16, .device = null, .budget = null },
};

pub const Print = struct {
    tokenizer: *const Tokenizer,
    ids: *std.ArrayList(u32),
    a: std.mem.Allocator,
    chat_end: ?u32,
    sink: ?*std.ArrayList(u8) = null,

    pub fn token(p: Print, id: u32) !bool {
        if (id == p.tokenizer.eos_id or (p.chat_end != null and id == p.chat_end.?)) return false;
        try p.ids.append(p.a, id);
        const piece = p.tokenizer.decodeToken(id);
        if (p.sink) |buf| {
            try buf.appendSlice(p.a, piece);
        } else {
            os.writeStdout(piece);
        }
        return true;
    }
};

/// A chat request's messages for one user turn holding `prompt`.
pub fn userTurn(a: std.mem.Allocator, prompt: []const u8) !std.json.Parsed(std.json.Value) {
    const quoted = try std.json.Stringify.valueAlloc(a, prompt, .{});
    defer a.free(quoted);
    const json = try std.fmt.allocPrint(a, "[{{\"role\":\"user\",\"content\":{s}}}]", .{quoted});
    defer a.free(json);
    return std.json.parseFromSlice(std.json.Value, a, json, .{});
}

/// Parses `vulkan_tf generate` flags for Qwen4 without touching any device or filesystem.
pub fn parseArgs(flags: []const [:0]const u8) !CliOptions {
    var cli: CliOptions = .{};
    var i: usize = 0;
    while (i < flags.len) : (i += 1) {
        const flag = flags[i];
        if (std.mem.eql(u8, flag, "--no-chat")) {
            cli.chat = false;
            continue;
        }
        if (std.mem.eql(u8, flag, "--chat")) {
            cli.chat = true;
            continue;
        }
        if (std.mem.eql(u8, flag, "--no-thinking")) {
            cli.thinking = false;
            continue;
        }
        if (std.mem.eql(u8, flag, "--no-prefix-cache")) {
            cli.options.enable_prefix_cache = false;
            continue;
        }
        if (i + 1 == flags.len) return error.Qwen4VulkanFlagValue;
        i += 1;
        const value = flags[i];
        if (std.mem.eql(u8, flag, "--prompt") or std.mem.eql(u8, flag, "-p")) {
            cli.prompt = value;
        } else if (std.mem.eql(u8, flag, "--qwen4-tokenizer")) {
            cli.tokenizer_flag = value;
        } else if (std.mem.eql(u8, flag, "--max-context")) {
            cli.options.context = try std.fmt.parseInt(usize, value, 10);
        } else if (std.mem.eql(u8, flag, "--max-tokens") or std.mem.eql(u8, flag, "-m")) {
            cli.options.max_tokens = try std.fmt.parseInt(usize, value, 10);
        } else if (std.mem.eql(u8, flag, "--window")) {
            cli.options.window = try std.fmt.parseInt(usize, value, 10);
        } else if (std.mem.eql(u8, flag, "--expert-cache-bytes")) {
            cli.options.expert_cache_bytes = try std.fmt.parseInt(u64, value, 10);
        } else if (std.mem.eql(u8, flag, "--device")) {
            cli.options.device = try std.fmt.parseInt(u32, value, 10);
        } else if (std.mem.eql(u8, flag, "--budget-gib")) {
            cli.options.budget = try std.math.mul(u64, 1 << 30, try std.fmt.parseInt(u64, value, 10));
        } else if (std.mem.eql(u8, flag, "--temp") or std.mem.eql(u8, flag, "--temperature")) {
            if (try std.fmt.parseFloat(f32, value) != 0) return error.Qwen4VulkanGreedyOnly;
        } else return error.Qwen4VulkanUnsupportedFlag;
    }
    return cli;
}

/// Encodes `prompt`: keeps raw `tokenizer.encode` when `--chat` is off so existing TFP6 callers stay unchanged.
pub fn encodePrompt(a: std.mem.Allocator, io: std.Io, dir: []const u8, tokenizer_dir: []const u8, tokenizer: *const Tokenizer, prompt: []const u8, chat: bool, thinking: bool) ![]u32 {
    if (!chat) return tokenizer.encode(a, prompt);
    var text = try ultra.Text.open(a, io, dir, tokenizer_dir);
    defer text.deinit();
    const messages = try userTurn(a, prompt);
    defer messages.deinit();
    return text.chatPrompt(a, messages.value, thinking);
}

pub const PoolSummary = struct {
    limit_bytes: u64 = 0,
    slots: usize = 0,
};

pub fn poolSummaryOf(session: anytype) PoolSummary {
    return .{
        .limit_bytes = session.expertPoolLimitBytes(),
        .slots = session.expertPoolSlots(),
    };
}

pub fn formatSummary(
    a: std.mem.Allocator,
    device: []const u8,
    prompt_len: usize,
    stats: ultra.Stats,
    pool: PoolSummary,
    reply_ids: []const u32,
) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(a);
    errdefer out.deinit();
    try out.writer.print(
        "device={s} prompt_ids={d} generated={d} prefill_ms={d:.1} decode_ms={d:.1} expert_cache_bytes={d} pool_slots={d} reply_ids:",
        .{ device, prompt_len, stats.generated, stats.prefill_ms, stats.decode_ms, pool.limit_bytes, pool.slots },
    );
    for (reply_ids) |id| try out.writer.print(" {d}", .{id});
    try out.writer.writeAll("\n");
    return out.toOwnedSlice();
}

pub fn runCore(a: std.mem.Allocator, io: std.Io, dir: []const u8, flags: []const [:0]const u8, problem: *ultra.Problem) !u8 {
    const cli = try parseArgs(flags);
    try ultra.checkCliExpertCache(a, io, dir, cli.options.expert_cache_bytes, problem);
    // the checkpoint's own tokenizer (or its tokenizer/ folder) first; --qwen4-tokenizer only where it has none
    const tokenizer_dir = try ultra.Text.tokenizerPath(a, io, dir, cli.tokenizer_flag);
    defer a.free(tokenizer_dir);
    var tokenizer = try Tokenizer.load(a, tokenizer_dir);
    defer tokenizer.deinit();
    const prompt_ids = try encodePrompt(a, io, dir, tokenizer_dir, &tokenizer, cli.prompt, cli.chat, cli.thinking);
    defer a.free(prompt_ids);
    if (prompt_ids.len == 0 or prompt_ids.len >= cli.options.context or cli.options.max_tokens == 0) return error.Qwen4VulkanPromptLength;
    const session = try ultra.Session.open(a, io, dir, cli.options, problem);
    defer session.close();
    var reply: std.ArrayList(u32) = .empty;
    defer reply.deinit(a);
    const stats = try session.generate(prompt_ids, cli.options.max_tokens, problem, Print{
        .tokenizer = &tokenizer,
        .ids = &reply,
        .a = a,
        .chat_end = tokenizer.tokenId(tokenizer.turnEndToken()),
    });
    os.writeStdout("\n");
    const summary = try formatSummary(a, session.name(), prompt_ids.len, stats, poolSummaryOf(session), reply.items);
    defer a.free(summary);
    os.writeStderr(summary);
    return 0;
}

pub fn run(a: std.mem.Allocator, io: std.Io, dir: []const u8, flags: []const [:0]const u8) !u8 {
    var problem: ultra.Problem = .{};
    return runCore(a, io, dir, flags, &problem) catch |err| {
        if (problem.len != 0) std.log.err("{s}", .{problem.name()});
        return err;
    };
}

const t = std.testing;

test "Vulkan NVFP4 pool CLI parses defaults, fixed expert limits, chat/thinking flags, and refusals" {
    const def = try parseArgs(&.{});
    try t.expect(!def.chat);
    try t.expect(def.thinking);
    try t.expectEqual(@as(usize, 8192), def.options.context);
    try t.expectEqual(@as(usize, 16), def.options.max_tokens);
    try t.expectEqual(@as(usize, 8), def.options.window);
    try t.expectEqual(@as(u64, 0), def.options.expert_cache_bytes);
    try t.expect(def.options.enable_prefix_cache);

    const run64 = try parseArgs(&.{
        "--chat",
        "--no-thinking",
        "--prompt",
        "Name one primary color in English.",
        "--max-tokens",
        "16",
        "--max-context",
        "1024",
        "--window",
        "1",
        "--no-prefix-cache",
        "--expert-cache-bytes",
        "113246208",
        "--budget-gib",
        "10",
        "--device",
        "0",
        "--temp",
        "0",
    });
    try t.expect(run64.chat);
    try t.expect(!run64.thinking);
    try t.expectEqualStrings("Name one primary color in English.", run64.prompt);
    try t.expectEqual(@as(usize, 16), run64.options.max_tokens);
    try t.expectEqual(@as(usize, 1024), run64.options.context);
    try t.expectEqual(@as(usize, 1), run64.options.window);
    try t.expect(!run64.options.enable_prefix_cache);
    try t.expectEqual(@as(u64, 113_246_208), run64.options.expert_cache_bytes);
    try t.expectEqual(@as(?u64, 10 * (1 << 30)), run64.options.budget);
    try t.expectEqual(@as(?u32, 0), run64.options.device);

    const run682 = try parseArgs(&.{ "--expert-cache-bytes", "1206779904" });
    try t.expectEqual(@as(u64, 1_206_779_904), run682.options.expert_cache_bytes);

    const no_chat = try parseArgs(&.{ "--chat", "--no-chat" });
    try t.expect(!no_chat.chat);

    try t.expectError(error.Qwen4VulkanGreedyOnly, parseArgs(&.{ "--temp", "0.5" }));
    try t.expectError(error.Qwen4VulkanUnsupportedFlag, parseArgs(&.{ "--unknown-flag", "1" }));
    try t.expectError(error.Qwen4VulkanFlagValue, parseArgs(&.{"--expert-cache-bytes"}));
}

test "Vulkan NVFP4 pool CLI preserves raw non-chat encoding, applies --no-thinking, and records exact reply ids" {
    const a = t.allocator;
    const tok_json =
        \\{"version":"1.0","model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2,"h":3,"i":4,"T":5,"U":6,"<|im_start|>":10,"<|im_end|>":11,"<think>":12,"</think>":13},"merges":[]},
        \\"added_tokens":[
        \\  {"id":10,"content":"<|im_start|>","special":true},
        \\  {"id":11,"content":"<|im_end|>","special":true},
        \\  {"id":12,"content":"<think>","special":true},
        \\  {"id":13,"content":"</think>","special":true}
        \\]}
    ;
    const tmpl =
        \\{% for m in messages %}<|im_start|>U{{ m.content }}<|im_end|>{% endfor %}<|im_start|>{% if enable_thinking %}<think>{% else %}<think></think>{% endif %}
    ;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "tokenizer.json", .data = tok_json });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "chat_template.jinja", .data = tmpl });
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(dir);

    var tok = try Tokenizer.load(a, dir);
    defer tok.deinit();
    tok.eos_id = 11;

    // Without --chat: raw tokenizer.encode preserves special tokens (<|im_start|> -> 10, <think> -> 12).
    const raw_ids = try encodePrompt(a, t.io, dir, dir, &tok, "<|im_start|><think>hi", false, true);
    defer a.free(raw_ids);
    try t.expectEqualSlices(u32, &.{ 10, 12, 3, 4 }, raw_ids);

    // With --chat: thinking=true emits <think> alone; --no-thinking (thinking=false) emits <think></think>.
    const think_ids = try encodePrompt(a, t.io, dir, dir, &tok, "hi", true, true);
    defer a.free(think_ids);
    const nothink_ids = try encodePrompt(a, t.io, dir, dir, &tok, "hi", true, false);
    defer a.free(nothink_ids);
    try t.expectEqualSlices(u32, &.{ 10, 6, 3, 4, 11, 10, 12 }, think_ids);
    try t.expectEqualSlices(u32, &.{ 10, 6, 3, 4, 11, 10, 12, 13 }, nothink_ids);

    // Print.token captures exact emitted ids, stops at eos/chat_end, and formatSummary prints limit, slots, and ids.
    var reply: std.ArrayList(u32) = .empty;
    defer reply.deinit(a);
    var out_text: std.ArrayList(u8) = .empty;
    defer out_text.deinit(a);
    const printer: Print = .{ .tokenizer = &tok, .ids = &reply, .a = a, .chat_end = 11, .sink = &out_text };
    try t.expect(try printer.token(3));
    try t.expect(try printer.token(4));
    try t.expect(!try printer.token(11));
    try t.expectEqualSlices(u32, &.{ 3, 4 }, reply.items);
    try t.expectEqualStrings("hi", out_text.items);

    const FakeSession = struct {
        pub fn expertPoolLimitBytes(_: @This()) u64 {
            return 113_246_208;
        }
        pub fn expertPoolSlots(_: @This()) usize {
            return 64;
        }
    };
    const pool_summary = poolSummaryOf(FakeSession{});
    try t.expectEqual(@as(u64, 113_246_208), pool_summary.limit_bytes);
    try t.expectEqual(@as(usize, 64), pool_summary.slots);

    const line = try formatSummary(
        a,
        "Adreno",
        raw_ids.len,
        .{ .generated = 2, .prefill_ms = 12.5, .decode_ms = 34.0 },
        pool_summary,
        reply.items,
    );
    defer a.free(line);
    try t.expectEqualStrings(
        "device=Adreno prompt_ids=4 generated=2 prefill_ms=12.5 decode_ms=34.0 expert_cache_bytes=113246208 pool_slots=64 reply_ids: 3 4\n",
        line,
    );

    const m = try userTurn(a, "Name one \"primary\" color in English.");
    defer m.deinit();
    const turn = m.value.array.items;
    try t.expectEqual(@as(usize, 1), turn.len);
    try t.expectEqualStrings("user", turn[0].object.get("role").?.string);
    try t.expectEqualStrings("Name one \"primary\" color in English.", turn[0].object.get("content").?.string);
}

test "Vulkan NVFP4 pool CLI refuses --expert-cache-bytes on packed and non-NVFP4 folders while admitting NVFP4" {
    const a = t.allocator;
    const bf16_cfg = "{\"model_type\":\"qwen4_moe\"}";
    const nvfp4_cfg = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"modelopt\",\"quant_algo\":\"MIXED_PRECISION\"}}";

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(dir);

    // Non-NVFP4 folder allows unset flag (0) and refuses explicit --expert-cache-bytes.
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = bf16_cfg });
    var p: ultra.Problem = .{};
    try ultra.checkCliExpertCache(a, t.io, dir, 0, &p);
    p = .{};
    try t.expectError(error.UnsupportedQwen4, ultra.checkCliExpertCache(a, t.io, dir, 113_246_208, &p));
    try t.expectEqualStrings("--expert-cache-bytes: this folder has no ModelOpt NVFP4 routed experts", p.name());

    // ModelOpt NVFP4 folder admits explicit --expert-cache-bytes.
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = nvfp4_cfg });
    p = .{};
    try ultra.checkCliExpertCache(a, t.io, dir, 113_246_208, &p);

    // Packed TFP6 folder allows unset flag (0) and refuses explicit --expert-cache-bytes.
    try tmp.dir.writeFile(t.io, .{ .sub_path = "moe_L00.tffp6", .data = "pack" });
    p = .{};
    try ultra.checkCliExpertCache(a, t.io, dir, 0, &p);
    p = .{};
    try t.expectError(error.UnsupportedQwen4, ultra.checkCliExpertCache(a, t.io, dir, 113_246_208, &p));
    try t.expectEqualStrings("--expert-cache-bytes: this folder serves packed experts, which have no byte limit", p.name());

    // Packed tffp5 folder also refuses explicit --expert-cache-bytes.
    var tmp_p5 = t.tmpDir(.{});
    defer tmp_p5.cleanup();
    try tmp_p5.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = nvfp4_cfg });
    try tmp_p5.dir.writeFile(t.io, .{ .sub_path = "moe_L00.tffp5", .data = "pack" });
    const dir_p5 = try tmp_p5.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(dir_p5);
    p = .{};
    try t.expectError(error.UnsupportedQwen4, ultra.checkCliExpertCache(a, t.io, dir_p5, 113_246_208, &p));
    try t.expectEqualStrings("--expert-cache-bytes: this folder serves packed experts, which have no byte limit", p.name());

    // Direct runCore() call must invoke checkCliExpertCache before opening tokenizer or Vulkan.
    p = .{};
    try t.expectError(error.UnsupportedQwen4, runCore(a, t.io, dir, &.{ "--expert-cache-bytes", "113246208" }, &p));
    try t.expectEqualStrings("--expert-cache-bytes: this folder serves packed experts, which have no byte limit", p.name());
    p = .{};
    try t.expectError(error.UnsupportedQwen4, runCore(a, t.io, dir_p5, &.{ "--expert-cache-bytes", "113246208" }, &p));
    try t.expectEqualStrings("--expert-cache-bytes: this folder serves packed experts, which have no byte limit", p.name());
}
