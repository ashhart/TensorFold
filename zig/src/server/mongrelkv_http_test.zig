//! HTTP pre-flight validation, CLI flag, cache_salt regression, cross-architecture gating, and /props tests.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const mk = @import("mongrelkv");
const cli = @import("cli.zig");
const server = @import("server.zig");
const openai = @import("openai.zig");
const anthropic_translate = @import("anthropic_translate.zig");
const responses_translate = @import("responses_translate.zig");
const cache_salt = @import("cache_salt.zig");
const errors = @import("errors.zig");
const testing = std.testing;

pub const FakeText = struct {
    const MT = @import("model_text.zig");
    const eos_arr = [_]u32{2};
    fn encode(ctx: *anyopaque, a: std.mem.Allocator, input_text: []const u8, _: bool) MT.Error![]u32 {
        _ = ctx;
        const out = try a.alloc(u32, @max(@as(usize, 1), input_text.len));
        for (out, 0..) |*slot, i| slot.* = if (i < input_text.len) input_text[i] else 1;
        return out;
    }
    fn decode(_: *anyopaque, a: std.mem.Allocator, ids: []const u32) std.mem.Allocator.Error![]u8 {
        const out = try a.alloc(u8, ids.len);
        for (out, ids) |*b, id| b.* = @truncate(id);
        return out;
    }
    fn tokenId(_: *anyopaque, _: []const u8) ?u32 {
        return null;
    }
    fn tokenString(_: *anyopaque, a: std.mem.Allocator, _: u32) std.mem.Allocator.Error![]u8 {
        return try a.dupe(u8, "");
    }
    fn vocabSize(_: *anyopaque) u32 {
        return 32000;
    }
    fn eosIds(_: *anyopaque) []const u32 {
        return &eos_arr;
    }
    fn render(_: *anyopaque, a: std.mem.Allocator, _: json.Value, _: MT.RenderOptions, _: *[]const u8) MT.Error!MT.Rendered {
        return .{ .text = try a.dupe(u8, "rendered-prompt") };
    }
    fn templateSource(_: *anyopaque) []const u8 {
        return "";
    }
    const vt: MT.Text.VTable = .{
        .encode = encode,
        .decode = decode,
        .token_id = tokenId,
        .token_string = tokenString,
        .vocab_size = vocabSize,
        .eos_ids = eosIds,
        .render = render,
        .template_source = templateSource,
    };
    pub fn text() MT.Text {
        return .{ .ctx = undefined, .vtable = &vt };
    }
};

pub const FakeEngine = struct {
    arch: mk.EngineArch = .gemma4,
    warm_turns: bool = false,
    cache_salt: bool = true,
    submit_count: u32 = 0,
    fn of(ctx: *anyopaque) *FakeEngine {
        return @ptrCast(@alignCast(ctx));
    }
    fn info(ctx: *anyopaque) api.Info {
        const self = of(ctx);
        return .{ .context_window = 4096, .prompt_cache = self.cache_salt, .warm_turns = self.warm_turns, .cache_salt = self.cache_salt, .reasoning = true, .mongrel_kv_arch = self.arch };
    }
    fn submit(ctx: *anyopaque, _: api.Id, _: *const api.Request, _: api.Sink) api.SubmitError!void {
        of(ctx).submit_count += 1;
    }
    fn cancel(_: *anyopaque, _: api.Id) void {}
    fn status(_: *anyopaque, _: *api.Status, _: []u32) void {}
    fn memory(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
    const vt: api.Engine.VTable = .{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory };
    pub fn engine(self: *FakeEngine) api.Engine {
        return .{ .ctx = self, .vtable = &vt };
    }
};

fn resolveConformanceDir(gpa: std.mem.Allocator) !?[]u8 {
    if (std.c.getenv("MONGRELKV_CONFORMANCE_DIR")) |p| return try gpa.dupe(u8, std.mem.span(p));
    const rel = "../mongrelkv/conformance";
    const probe = try std.fmt.allocPrintSentinel(gpa, "{s}/vectors.json", .{rel}, 0);
    defer gpa.free(probe);
    if (std.c.fopen(probe.ptr, "rb")) |f| {
        _ = std.c.fclose(f);
        return try gpa.dupe(u8, rel);
    }
    return null;
}

fn baselineStandardSaltHash(secret: *const @import("ids.zig").Key, part: []const u8) u64 {
    var h = secret.mac;
    h.update("tensorfold cache salt 1 field");
    const prior: u64 = 0;
    h.update(std.mem.asBytes(&prior));
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, part.len, .little);
    h.update(&len);
    h.update(part);
    const out = std.mem.readInt(u64, h.finalResult()[0..8], .little);
    return if (out == 0) 1 else out;
}

test "mongrelkv: CLI flags parse, default disabled, and guard missing values" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var u: cli.Usage = .{};
    const def = try cli.parse(a, &.{"model-dir"}, &u);
    try testing.expectEqual(@as(usize, 0), def.mongrel_kv_dirs.len);
    try testing.expect(def.mongrel_kv_hmac_key_file == null);
    try testing.expect(def.mongrel_kv_base_fingerprint == null);
    try testing.expect(def.mongrel_kv_system_prompt_sha256 == null);
    try testing.expect(!def.mongrel_kv_require_base_fingerprint);
    try testing.expect(!def.mongrel_kv_require_system_prompt_sha256);
    try testing.expect(!def.mongrel_kv_allow_inline);
    try testing.expect(!def.mongrel_kv_immutable_page_cache);

    // Repeatable --enable-mongrel-kv-dir with HMAC, fingerprint, prompt SHA, inline, and immutable cache flags.
    const hex64 = "e72ee908c9e5a8f5a3f9ff0aa8f17df2d9a840a401d5358cf93d97c440b5ac1b";
    const parsed = try cli.parse(a, &.{
        "--enable-mongrel-kv-dir",               "/tmp/a",
        "--enable-mongrel-kv-dir",               "/tmp/b",
        "--mongrel-kv-hmac-key-file",            "/tmp/key",
        "--mongrel-kv-base-fingerprint",         "/tmp/bfp.json",
        "--mongrel-kv-system-prompt-sha256",     hex64,
        "--mongrel-kv-require-base-fingerprint", "--mongrel-kv-require-system-prompt-sha256",
        "--mongrel-kv-allow-inline",             "--mongrel-kv-immutable-page-cache",
        "model-dir",
    }, &u);
    try testing.expectEqual(@as(usize, 2), parsed.mongrel_kv_dirs.len);
    try testing.expectEqualStrings("/tmp/a", parsed.mongrel_kv_dirs[0]);
    try testing.expectEqualStrings("/tmp/b", parsed.mongrel_kv_dirs[1]);
    try testing.expectEqualStrings("/tmp/key", parsed.mongrel_kv_hmac_key_file.?);
    try testing.expectEqualStrings("/tmp/bfp.json", parsed.mongrel_kv_base_fingerprint.?);
    try testing.expectEqualStrings(hex64, parsed.mongrel_kv_system_prompt_sha256.?);
    try testing.expect(parsed.mongrel_kv_require_base_fingerprint);
    try testing.expect(parsed.mongrel_kv_require_system_prompt_sha256);
    try testing.expect(parsed.mongrel_kv_allow_inline);
    try testing.expect(parsed.mongrel_kv_immutable_page_cache);

    try testing.expectError(error.Usage, cli.parse(a, &.{ "--enable-mongrel-kv-dir", "--port", "8080", "model-dir" }, &u));
    try testing.expectError(error.Usage, cli.parse(a, &.{ "--mongrel-kv-hmac-key-file", "/tmp/key", "model-dir" }, &u));
    try testing.expectError(error.Usage, cli.parse(a, &.{ "--mongrel-kv-base-fingerprint", "/tmp/bfp.json", "model-dir" }, &u));
    try testing.expectError(error.Usage, cli.parse(a, &.{ "--mongrel-kv-require-base-fingerprint", "model-dir" }, &u));
    try testing.expectError(error.Usage, cli.parse(a, &.{ "--mongrel-kv-require-system-prompt-sha256", "model-dir" }, &u));
    try testing.expectError(error.Usage, cli.parse(a, &.{ "--mongrel-kv-immutable-page-cache", "model-dir" }, &u));
    try testing.expectError(error.Usage, cli.parse(a, &.{ "--enable-mongrel-kv-dir", "/tmp/a", "--mongrel-kv-system-prompt-sha256", "not-hex", "model-dir" }, &u));
}

test "mongrelkv: cache_salt pins unchanged standard keys, rejects NUL, and isolates mongrelkv domain" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var cx: errors.Cx = .{ .a = arena.allocator() };
    const secret = @import("ids.zig").Key.of("test-secret");

    // Standard salts (including those starting with `mongrelkv:`) retain bit-identical keys to pre-PR main.
    for ([_][]const u8{
        "tenant-a",
        "session-42",
        "mongrelkv:abc",
        "standard:mongrelkv:abc",
        "prefix-mongrelkv:1",
        "MONGRELKV:upper",
    }) |raw_salt| {
        const body_txt = try std.fmt.allocPrint(cx.a, "{{\"cache_salt\":\"{s}\"}}", .{raw_salt});
        const got = try cache_salt.field(&secret, &cx, (try json.parse(cx.a, body_txt)).ok);
        try testing.expectEqual(baselineStandardSaltHash(&secret, raw_salt), got);
    }

    // Embedded NUL byte in standard cache_salt fails closed with HTTP 400.
    const nul_body = (try json.parse(cx.a, "{\"cache_salt\":\"tenant\\u0000evil\"}")).ok;
    try testing.expectError(error.Refused, cache_salt.field(&secret, &cx, nul_body));

    // Standard mongrelkv:X and standard:mongrelkv:X stay distinct and isolated from forMongrelKv.
    const norm_salt = "mongrelkv:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const forged_body = (try json.parse(cx.a, "{\"cache_salt\":\"" ++ norm_salt ++ "\"}")).ok;
    const escaped_body = (try json.parse(cx.a, "{\"cache_salt\":\"standard:" ++ norm_salt ++ "\"}")).ok;
    const std_forged = try cache_salt.field(&secret, &cx, forged_body);
    const std_escaped = try cache_salt.field(&secret, &cx, escaped_body);
    const mk_salt = cache_salt.forMongrelKv(&secret, norm_salt);
    try testing.expect(std_escaped != std_forged);
    try testing.expect(mk_salt != std_forged);
    try testing.expect(mk_salt != std_escaped);
}

test "mongrelkv: HTTP pre-flight validation across chat, completions, Messages, Responses and cross-arch gating" {
    const gpa = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    var fe: FakeEngine = .{ .arch = .gemma4 };
    var secret = @import("ids.zig").Key.of("test-secret");

    // 1. Disabled by default: normal request passes; mongrel_kv fails closed (HTTP 400).
    {
        var srv = try server.Server.init(gpa, testing.io, fe.engine(), FakeText.text(), .{
            .served_name = "m",
            .model_ids = &.{"m"},
            .tool_id_key = &secret,
        }, null);
        defer srv.deinit();
        var cx: errors.Cx = .{ .a = a };
        const plain_req = (try json.parse(a, "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}")).ok;
        const p_plain = try openai.plan(srv, &cx, true, plain_req, null, true);
        try testing.expect(p_plain.input.mongrel_kv == null);

        const mk_req = (try json.parse(a, "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"mongrel_kv\":{\"page_path\":\"positive/mkkv_v2_sparse_global_mixed.mkkv\"}}")).ok;
        try testing.expectError(error.Refused, openai.plan(srv, &cx, true, mk_req, null, true));
        try testing.expectEqual(@as(u16, 400), cx.status());
    }

    if (comptime !mk.build_enabled) return error.SkipZigTest;
    const conf_dir = (try resolveConformanceDir(gpa)) orelse return error.ConformanceDirMissing;
    defer gpa.free(conf_dir);
    var dirs = [_][]const u8{conf_dir};

    // 2. Enabled with bound HMAC + base_fingerprint policy on Gemma 4 using lossless BF16 page.
    {
        const sys_prompt = "You are a concise, faithful assistant answering from memory.";
        const hmac_key = "mongrelkv-conformance-bundle-key";
        var fx = try @import("mongrelkv_http_fixture.zig").setupBoundBf16(a, conf_dir, sys_prompt, hmac_key);
        defer fx.deinit(a);
        var bf16_dirs = [_][]const u8{fx.dir};
        const bfp_path = fx.bfp_path;

        var srv = try server.Server.init(gpa, testing.io, fe.engine(), FakeText.text(), .{
            .served_name = "m",
            .model_ids = &.{"m"},
            .enable_thinking = true,
            .tool_id_key = &secret,
            .mongrel_kv = .{
                .allowed_dirs = &bf16_dirs,
                .hmac_key_raw = hmac_key,
                .base_fingerprint_file = bfp_path,
                .runtime_oscar_rv_folded = true,
            },
        }, null);
        defer srv.deinit();

        const valid_chat_json = try std.fmt.allocPrint(a,
            \\{{"model":"m","messages":[{{"role":"system","content":"{s}"}},{{"role":"user","content":"hi"}}],"mongrel_kv":{{"page_path":"bound_bf16.mkkv","pos_offset":0}}}}
        , .{sys_prompt});
        var cx: errors.Cx = .{ .a = a };
        const p_ok = try openai.plan(srv, &cx, true, (try json.parse(a, valid_chat_json)).ok, null, true);
        try testing.expect(p_ok.input.mongrel_kv != null);
        try testing.expect(!p_ok.input.mongrel_kv.?.payload.mkkv.raw_wire_c_owned);
        try testing.expect(!p_ok.input.mongrel_kv.?.deferred_raw_c_owned);
        try testing.expect(p_ok.input.explicit_off);
        try testing.expect(p_ok.input.mongrel_kv_disable_cache_write);
        try testing.expect(p_ok.input.cache_salt != 0);

        const shifted_chat_json = try std.fmt.allocPrint(a,
            \\{{"model":"m","messages":[{{"role":"system","content":"{s}"}},{{"role":"user","content":"hi"}}],"mongrel_kv":{{"page_path":"bound_bf16.mkkv","pos_offset":12}}}}
        , .{sys_prompt});
        try testing.expectError(error.Refused, openai.plan(srv, &cx, true, (try json.parse(a, shifted_chat_json)).ok, null, true));
        try testing.expectEqual(@as(u16, 400), cx.status());

        const evil_chat_json =
            \\{"model":"m","messages":[{"role":"system","content":"WRONG PROMPT"},{"role":"user","content":"hi"}],"mongrel_kv":{"page_path":"bound_bf16.mkkv"}}
        ;
        try testing.expectError(error.Refused, openai.plan(srv, &cx, true, (try json.parse(a, evil_chat_json)).ok, null, true));
        try testing.expectEqual(@as(u16, 400), cx.status());

        const sess_chat_json = try std.fmt.allocPrint(a,
            \\{{"model":"m","session_id":"sess-1","messages":[{{"role":"system","content":"{s}"}},{{"role":"user","content":"hi"}}],"mongrel_kv":{{"page_path":"bound_bf16.mkkv"}}}}
        , .{sys_prompt});
        try testing.expectError(error.Refused, openai.plan(srv, &cx, true, (try json.parse(a, sess_chat_json)).ok, null, true));
        try testing.expectEqual(@as(u16, 400), cx.status());

        const cmpl_json =
            \\{"model":"m","prompt":"hello","mongrel_kv":{"page_path":"bound_bf16.mkkv"}}
        ;
        try testing.expectError(error.Refused, openai.plan(srv, &cx, false, (try json.parse(a, cmpl_json)).ok, null, true));

        const bad_thinks = [_][]const u8{
            "\"enable_thinking\":true",
            "\"enable_thinking\":\"false\"",
            "\"reasoning_effort\":\"high\"",
            "\"effort\":\"high\"",
            "\"effort_name\":\"xhigh\"",
            "\"thinking_budget\":64",
            "\"max_thinking_tokens\":32",
            "\"reasoning_budget_tokens\":64",
            "\"reasoning_max_tokens\":64",
            "\"chat_template_kwargs\":{\"reasoning_effort\":\"low\"}",
            "\"chat_template_kwargs\":{\"effort\":\"high\"}",
            "\"chat_template_kwargs\":{\"thinking_budget\":64}",
            "\"chat_template_kwargs\":{\"max_thinking_tokens\":64}",
            "\"chat_template_kwargs\":{\"preserve_thinking\":true}",
            "\"chat_template_kwargs\":{\"reasoning\":{\"effort\":\"high\"}}",
            "\"chat_template_kwargs\":{\"reasoning\":{}}",
            "\"thinking\":{}",
            "\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":16}",
            "\"thinking\":{\"type\":\"disabled\",\"budget_tokens\":16}",
            "\"output_config\":{\"effort\":\"high\"}",
            "\"reasoning\":{}",
            "\"reasoning\":{\"summary\":\"auto\"}",
            "\"reasoning\":{\"budget_tokens\":64}",
        };
        for (bad_thinks) |ctrl| {
            const bad_json = try std.fmt.allocPrint(a,
                \\{{"model":"m",{s},"messages":[{{"role":"system","content":"{s}"}},{{"role":"user","content":"hi"}}],"mongrel_kv":{{"page_path":"bound_bf16.mkkv"}}}}
            , .{ ctrl, sys_prompt });
            try testing.expectError(error.Refused, openai.plan(srv, &cx, true, (try json.parse(a, bad_json)).ok, null, true));
        }

        const bad_unknown_mk = try std.fmt.allocPrint(a,
            \\{{"model":"m","messages":[{{"role":"system","content":"{s}"}},{{"role":"user","content":"hi"}}],"mongrel_kv":{{"page_path":"bound_bf16.mkkv","expected_sha256":"0000000000000000000000000000000000000000000000000000000000000000"}}}}
        , .{sys_prompt});
        try testing.expectError(error.Refused, openai.plan(srv, &cx, true, (try json.parse(a, bad_unknown_mk)).ok, null, true));

        const mm_json = try std.fmt.allocPrint(a,
            \\{{"model":"m","messages":[{{"role":"system","content":"{s}"}},{{"role":"user","content":[{{"type":"image_url","image_url":{{"url":"data:image/png;base64,AA=="}}}}]}}],"mongrel_kv":{{"page_path":"bound_bf16.mkkv"}}}}
        , .{sys_prompt});
        try testing.expectError(error.Refused, openai.plan(srv, &cx, true, (try json.parse(a, mm_json)).ok, null, true));
        const mm_untyped = try std.fmt.allocPrint(a,
            \\{{"model":"m","messages":[{{"role":"system","content":"{s}"}},{{"role":"user","content":[{{"image_url":{{"url":"http://x"}}}}]}}],"mongrel_kv":{{"page_path":"bound_bf16.mkkv"}}}}
        , .{sys_prompt});
        try testing.expectError(error.Refused, openai.plan(srv, &cx, true, (try json.parse(a, mm_untyped)).ok, null, true));
        for ([_][]const u8{
            "{\"audio_url\":{\"url\":\"http://x\"}}",
            "{\"document\":{\"source\":{\"type\":\"base64\"}}}",
            "{\"file\":{\"file_data\":\"AA==\"}}",
        }) |mm_part| {
            const mm_extra = try std.fmt.allocPrint(a,
                \\{{"model":"m","messages":[{{"role":"system","content":"{s}"}},{{"role":"user","content":[{s}]}}],"mongrel_kv":{{"page_path":"bound_bf16.mkkv"}}}}
            , .{ sys_prompt, mm_part });
            try testing.expectError(error.Refused, openai.plan(srv, &cx, true, (try json.parse(a, mm_extra)).ok, null, true));
        }

        const anth_ok = try std.fmt.allocPrint(a,
            \\{{"model":"m","max_tokens":16,"system":"{s}","messages":[{{"role":"user","content":"hi"}}],"mongrel_kv":{{"page_path":"bound_bf16.mkkv"}}}}
        , .{sys_prompt});
        const anth_chat = try anthropic_translate.translate(&cx, (try json.parse(a, anth_ok)).ok, false);
        const p_anth = try openai.plan(srv, &cx, true, anth_chat, null, false);
        try testing.expect(p_anth.input.mongrel_kv != null);

        const anth_bad_think = try std.fmt.allocPrint(a,
            \\{{"model":"m","max_tokens":64,"system":"{s}","thinking":{{"type":"enabled","budget_tokens":16}},"messages":[{{"role":"user","content":"hi"}}],"mongrel_kv":{{"page_path":"bound_bf16.mkkv"}}}}
        , .{sys_prompt});
        const anth_chat_bad = try anthropic_translate.translate(&cx, (try json.parse(a, anth_bad_think)).ok, false);
        try testing.expectError(error.Refused, openai.plan(srv, &cx, true, anth_chat_bad, null, true));

        // /v1/messages output_config.effort and thinking disabled+budget>0 must fail closed.
        const anth_bad_oc = try std.fmt.allocPrint(a,
            \\{{"model":"m","max_tokens":64,"system":"{s}","output_config":{{"effort":"high"}},"messages":[{{"role":"user","content":"hi"}}],"mongrel_kv":{{"page_path":"bound_bf16.mkkv"}}}}
        , .{sys_prompt});
        const anth_chat_oc = try anthropic_translate.translate(&cx, (try json.parse(a, anth_bad_oc)).ok, false);
        try testing.expectError(error.Refused, openai.plan(srv, &cx, true, anth_chat_oc, null, true));

        const anth_bad_dis_budget = try std.fmt.allocPrint(a,
            \\{{"model":"m","max_tokens":64,"system":"{s}","thinking":{{"type":"disabled","budget_tokens":16}},"messages":[{{"role":"user","content":"hi"}}],"mongrel_kv":{{"page_path":"bound_bf16.mkkv"}}}}
        , .{sys_prompt});
        const anth_chat_db = try anthropic_translate.translate(&cx, (try json.parse(a, anth_bad_dis_budget)).ok, false);
        try testing.expectError(error.Refused, openai.plan(srv, &cx, true, anth_chat_db, null, true));

        const NoHistory = struct {
            pub fn conversation(_: @This(), _: *errors.Cx, _: json.Value) errors.Refused![]json.Value {
                return &.{};
            }
        };
        const resp_ok = try std.fmt.allocPrint(a,
            \\{{"model":"m","instructions":"{s}","input":"hi","mongrel_kv":{{"page_path":"bound_bf16.mkkv"}}}}
        , .{sys_prompt});
        const resp_tr = try responses_translate.translate(&cx, (try json.parse(a, resp_ok)).ok, NoHistory{});
        const p_resp = try openai.plan(srv, &cx, true, resp_tr.chat, null, true);
        try testing.expect(p_resp.input.mongrel_kv != null);

        const resp_bad_sum = try std.fmt.allocPrint(a,
            \\{{"model":"m","instructions":"{s}","input":"hi","reasoning":{{"summary":"auto"}},"mongrel_kv":{{"page_path":"bound_bf16.mkkv"}}}}
        , .{sys_prompt});
        const resp_tr_bad = try responses_translate.translate(&cx, (try json.parse(a, resp_bad_sum)).ok, NoHistory{});
        try testing.expectError(error.Refused, openai.plan(srv, &cx, true, resp_tr_bad.chat, null, true));

        const resp_bad_budget = try std.fmt.allocPrint(a,
            \\{{"model":"m","instructions":"{s}","input":"hi","reasoning":{{"budget_tokens":1000}},"mongrel_kv":{{"page_path":"bound_bf16.mkkv"}}}}
        , .{sys_prompt});
        const resp_tr_b = try responses_translate.translate(&cx, (try json.parse(a, resp_bad_budget)).ok, NoHistory{});
        try testing.expectError(error.Refused, openai.plan(srv, &cx, true, resp_tr_b.chat, null, true));

        const resp_bad_empty = try std.fmt.allocPrint(a,
            \\{{"model":"m","instructions":"{s}","input":"hi","reasoning":{{}},"mongrel_kv":{{"page_path":"bound_bf16.mkkv"}}}}
        , .{sys_prompt});
        const resp_tr_e = try responses_translate.translate(&cx, (try json.parse(a, resp_bad_empty)).ok, NoHistory{});
        try testing.expectError(error.Refused, openai.plan(srv, &cx, true, resp_tr_e.chat, null, true));

        // warm.replyWithStats skips background cold-text prefill when input.mongrel_kv != null.
        {
            const warm = @import("warm.zig");
            var fe_warm: FakeEngine = .{ .arch = .gemma4, .warm_turns = true };
            var srv_warm = try server.Server.init(gpa, testing.io, fe_warm.engine(), FakeText.text(), .{
                .served_name = "m",
                .model_ids = &.{"m"},
                .tool_id_key = &secret,
                .mongrel_kv = .{
                    .allowed_dirs = &bf16_dirs,
                    .hmac_key_raw = hmac_key,
                    .base_fingerprint_file = bfp_path,
                    .runtime_oscar_rv_folded = true,
                },
            }, null);
            defer srv_warm.deinit();
            var cx_w: errors.Cx = .{ .a = a };
            const p_w = try openai.plan(srv_warm, &cx_w, true, (try json.parse(a, valid_chat_json)).ok, null, true);
            const wp = warm.Prefix.bind(p_w.input, false, null, &cx_w, &.{ 1, 2 }, .{}, .{}, 0, false, true);
            try testing.expect(!wp.bound);
            const assistant_msg = (try json.parse(a, "{\"role\":\"assistant\",\"content\":\"ok\"}")).ok;
            warm.replyWithStats(srv_warm, p_w.input, assistant_msg, null, false, null, 2, false, wp, null);
            try testing.expectEqual(@as(u32, 0), fe_warm.submit_count);
        }

        const overflow_json = try std.fmt.allocPrint(a,
            \\{{"model":"m","messages":[{{"role":"system","content":"{s}"}},{{"role":"user","content":"hi"}}],"mongrel_kv":{{"page_path":"bound_bf16_off.mkkv","pos_offset":4092}}}}
        , .{sys_prompt});
        var cx_ov: errors.Cx = .{ .a = a };
        const p_ov = try openai.plan(srv, &cx_ov, true, (try json.parse(a, overflow_json)).ok, null, true);
        const NeverGone = struct {
            pub fn check(_: @This()) bool {
                return false;
            }
        };
        try testing.expectError(error.Refused, @import("chat.zig").prepare(srv, &cx_ov, p_ov.input, NeverGone{}));
        try testing.expectEqual(@as(u16, 400), cx_ov.status());
    }

    // 3. Cross-architecture gating and non-BF16 admission refusals.
    for ([_]struct { arch: mk.EngineArch, ok_path: ?[]const u8, bad_path: []const u8 }{
        .{ .arch = .gemma4, .ok_path = "positive/mkkv_v1_bf16.mkkv", .bad_path = "positive/mkkv_v2_mixed_l23q8_restq4.mkkv" },
        .{ .arch = .qwen4, .ok_path = null, .bad_path = "positive/mhsp_v1.mhsp" },
        .{ .arch = .nemotron, .ok_path = null, .bad_path = "positive/chsp_v1.chsp" },
        .{ .arch = .none, .ok_path = null, .bad_path = "positive/mkkv_v1_bf16.mkkv" },
    }) |tc| {
        fe.arch = tc.arch;
        var srv = try server.Server.init(gpa, testing.io, fe.engine(), FakeText.text(), .{
            .served_name = "m",
            .model_ids = &.{"m"},
            .tool_id_key = &secret,
            .mongrel_kv = .{ .allowed_dirs = &dirs },
        }, null);
        defer srv.deinit();
        var cx: errors.Cx = .{ .a = a };
        if (tc.ok_path) |op| {
            const body = try std.fmt.allocPrint(a, "{{\"model\":\"m\",\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}],\"mongrel_kv\":{{\"page_path\":\"{s}\"}}}}", .{op});
            const p = try openai.plan(srv, &cx, true, (try json.parse(a, body)).ok, null, true);
            try testing.expect(p.input.mongrel_kv != null);
        }
        const bad = try std.fmt.allocPrint(a, "{{\"model\":\"m\",\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}],\"mongrel_kv\":{{\"page_path\":\"{s}\"}}}}", .{tc.bad_path});
        try testing.expectError(error.Refused, openai.plan(srv, &cx, true, (try json.parse(a, bad)).ok, null, true));
    }
}

test "mongrelkv: GET /props reports dynamic MongrelKV and hybrid capabilities honestly" {
    const gpa = testing.allocator;
    const status_routes = @import("status_routes.zig");
    const auth_scope = @import("auth_scope.zig");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    try testing.expect(auth_scope.allows(.{ .read = true }, "GET", "/props"));
    try testing.expect(!auth_scope.allows(.{ .inference = true }, "GET", "/props"));

    var fe: FakeEngine = .{ .arch = .gemma4 };
    var secret = @import("ids.zig").Key.of("test-secret");
    var dirs = [_][]const u8{"/tmp"};

    const cases = [_]struct {
        arch: mk.EngineArch,
        enabled: bool,
        want_mk: bool,
        want_hybrid: bool,
        want_en: bool,
        want_fmt: []const u8,
        want_arch: []const u8,
    }{
        .{ .arch = .gemma4, .enabled = false, .want_mk = true, .want_hybrid = false, .want_en = false, .want_fmt = "mkkv", .want_arch = "gemma4" },
        .{ .arch = .gemma4, .enabled = true, .want_mk = true, .want_hybrid = false, .want_en = true, .want_fmt = "mkkv", .want_arch = "gemma4" },
        .{ .arch = .qwen4, .enabled = false, .want_mk = false, .want_hybrid = false, .want_en = false, .want_fmt = "", .want_arch = "unsupported" },
        .{ .arch = .nemotron, .enabled = false, .want_mk = false, .want_hybrid = false, .want_en = false, .want_fmt = "", .want_arch = "unsupported" },
        .{ .arch = .qwen4, .enabled = true, .want_mk = false, .want_hybrid = false, .want_en = false, .want_fmt = "", .want_arch = "unsupported" },
        .{ .arch = .nemotron, .enabled = true, .want_mk = false, .want_hybrid = false, .want_en = false, .want_fmt = "", .want_arch = "unsupported" },
        .{ .arch = .none, .enabled = false, .want_mk = false, .want_hybrid = false, .want_en = false, .want_fmt = "", .want_arch = "unsupported" },
    };
    for (cases) |tc| {
        if (!mk.build_enabled and tc.enabled) continue;
        fe.arch = tc.arch;
        var srv = try server.Server.init(gpa, testing.io, fe.engine(), FakeText.text(), .{
            .served_name = "m",
            .model_ids = &.{"m"},
            .tool_id_key = &secret,
            .mongrel_kv = if (tc.enabled) .{ .allowed_dirs = &dirs } else .{},
        }, null);
        defer srv.deinit();
        const pv = try status_routes.propsValue(srv, a);
        const want_mk = mk.build_enabled and tc.want_mk;
        const want_hybrid = mk.build_enabled and tc.want_hybrid;
        const want_en = mk.build_enabled and tc.want_en;
        const want_fmt = if (mk.build_enabled) tc.want_fmt else "";
        const want_arch = if (mk.build_enabled) tc.want_arch else "unsupported";
        try testing.expectEqual(want_mk, pv.get("supports_mongrel_kv").?.bool);
        try testing.expectEqual(want_hybrid, pv.get("supports_mongrel_kv_hybrid").?.bool);
        try testing.expectEqual(want_en, pv.get("mongrel_kv_enabled").?.bool);
        try testing.expectEqualStrings(want_fmt, pv.strField("mongrel_kv_format").?);
        try testing.expectEqualStrings(want_arch, pv.strField("mongrel_kv_arch").?);
    }
}

test "mongrelkv: chat.prepare allows MongrelKV requests when prompt cache and cache_salt are disabled (--prompt-cache-gib 0)" {
    const gpa = testing.allocator;
    const chat = @import("chat.zig");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    var fe: FakeEngine = .{ .arch = .gemma4, .cache_salt = false };
    var secret = @import("ids.zig").Key.of("test-secret");
    var srv = try server.Server.init(gpa, testing.io, fe.engine(), FakeText.text(), .{
        .served_name = "m",
        .model_ids = &.{"m"},
        .tool_id_key = &secret,
    }, null);
    defer srv.deinit();

    const NeverGone = struct {
        pub fn check(_: @This()) bool {
            return false;
        }
    };
    const mk_salt = cache_salt.forMongrelKv(&secret, "mongrelkv:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa");
    const staged: mk.StagedPage = .{
        .format = .mkkv,
        .payload = .{ .mkkv = .{ .n_tokens = 4, .is_sparse_global_only = true } },
        .n_tokens = 4,
        .is_sparse_global_only = true,
    };
    const body = (try json.parse(a, "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}")).ok;
    const msgs = body.get("messages").?;

    var cx_mk: errors.Cx = .{ .a = a };
    const prep = try chat.prepare(srv, &cx_mk, .{
        .fields = body,
        .messages = msgs,
        .max_tokens = 8,
        .cache_salt = mk_salt,
        .mongrel_kv = &staged,
        .mongrel_kv_disable_cache_write = true,
    }, NeverGone{});
    try testing.expect(prep.request.salted);
    try testing.expectEqual(mk_salt, prep.request.cache_salt);

    // Control: standard caller cache_salt still fails closed when backend cache_salt is false.
    var cx_std: errors.Cx = .{ .a = a };
    const std_salt = try cache_salt.field(&secret, &cx_std, (try json.parse(a, "{\"cache_salt\":\"tenant-a\"}")).ok);
    try testing.expectError(error.Refused, chat.prepare(srv, &cx_std, .{
        .fields = body,
        .messages = msgs,
        .max_tokens = 8,
        .cache_salt = std_salt,
    }, NeverGone{}));
    try testing.expectEqual(@as(u16, 400), cx_std.status());
}
