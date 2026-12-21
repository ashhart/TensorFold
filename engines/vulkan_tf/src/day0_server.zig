//! Automatic Day-0 Vulkan fallback routing, CLI commands, and `/v1/myelin/status` JSON telemetry.
const std = @import("std");
const admit = @import("day0_admit.zig");
const cfg_mod = @import("config.zig");
const df = @import("day0_forward.zig");
const dm = @import("day0_model.zig");
const dpc = @import("day0_prefix_cache.zig");
const gguf = @import("gguf.zig");
const gpu = @import("gpu.zig");
const model_mod = @import("model.zig");
const os = @import("os.zig");
const samp_mod = @import("sampler.zig");
const appendJsonEscaped = @import("server_request.zig").appendJsonEscaped;
const srv_mod = @import("server.zig");
const tok_mod = @import("tokenizer.zig");
const Allocator = std.mem.Allocator;

/// Returns official model-card sampling defaults for a Day-0 model_type (greedy fallback otherwise).
pub fn defaultSamplingParams(model_type: []const u8) samp_mod.SamplingParams {
    const d = admit.defaultSampling(model_type);
    return .{ .temperature = d.temperature, .top_p = d.top_p, .top_k = d.top_k };
}

/// Returns true when `model_dir` is a HuggingFace checkpoint needing zero-flag Day-0 auto-onboarding.
pub fn shouldFallbackDay0(a: Allocator, model_dir: []const u8) bool {
    if (gguf.isGgufPath(model_dir)) return false;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var why: []const u8 = "";
    const admitted_cfg = (dm.Day0Model.admitted(arena.allocator(), model_dir, &why) catch return false) orelse return false;
    if (!dm.checkRuntimeSupport(admitted_cfg, &why)) return false;
    const legacy_ok = blk: {
        _ = cfg_mod.ModelConfig.load(arena.allocator(), model_dir) catch break :blk false;
        break :blk true;
    };
    return !legacy_ok;
}

/// Renders `GET /v1/myelin/status` JSON telemetry for any ServerEngine backend.
pub fn renderMyelinStatus(a: Allocator, engine: *const srv_mod.ServerEngine) ![]u8 {
    if (engine.backend == .day0) {
        const m = engine.backend.day0;
        return m.tuner.renderStatusJson(a, engine.ctx.?.deviceName(), engine.model_name);
    }
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, "{\"enabled\":true,\"engine\":\"tensorfold-vulkan_tf\",\"mode\":\"baseline\",\"chip\":\"");
    try appendJsonEscaped(a, &out, if (engine.ctx) |c| c.deviceName() else "vulkan");
    try out.appendSlice(a, "\",\"model\":\"");
    try appendJsonEscaped(a, &out, engine.model_name);
    try out.appendSlice(
        a,
        "\",\"cache_hits\":0,\"summary\":{\"shapes\":0,\"evolved\":0,\"proven\":0,\"cache_hits\":0,\"compiled\":0,\"promoted\":0,\"rejected\":0,\"transfers\":0,\"exact_checks\":0,\"exact_passes\":0,\"overall_gain_pct\":0.00},\"shapes\":[]}",
    );
    return out.toOwnedSlice(a);
}

/// Lazily initializes the Day-0 Vulkan prefix cache unless opted out via `--no-prefix-cache`.
pub fn ensurePrefixCache(srv: *srv_mod.ServerEngine) ?*dpc.Day0PrefixCache {
    if (!srv.enable_prefix_cache or srv.backend != .day0) return null;
    const ctx = srv.ctx orelse return null;
    if (srv.day0_prefix_cache == null) {
        srv.day0_prefix_cache = dpc.Day0PrefixCache.init(srv.a, ctx) catch return null;
    }
    return &srv.day0_prefix_cache.?;
}

/// Executes a single chat/text completion on a Day-0 Vulkan model backend.
pub fn runCompletion(
    m: *dm.Day0Model,
    prompt_ids: []const u32,
    gen_opts: model_mod.GenOptions,
    cache: ?*dpc.Day0PrefixCache,
    cb: model_mod.TokenCallback,
    ud: ?*anyopaque,
) !model_mod.GenStats {
    return df.generateWithCache(m, prompt_ids, gen_opts, cache, cb, ud);
}

/// Zero-flag Day-0 HTTP server entry point (`vulkan_tf serve <DIR>`).
pub fn cmdServeDay0(a: Allocator, model_dir: []const u8, rest: []const [:0]const u8) !u8 {
    var host: []const u8 = "127.0.0.1";
    var port: u16 = 8080;
    var name: []const u8 = "tensorfold-vulkan-day0";
    var max_context: u32 = 8192;
    var dev_idx: ?u32 = null;
    var enable_prefix_cache: bool = true;

    var i: usize = 0;
    while (i < rest.len) : (i += 1) {
        if (std.mem.eql(u8, rest[i], "--host") and i + 1 < rest.len) {
            i += 1;
            host = rest[i];
        } else if (std.mem.eql(u8, rest[i], "--port") and i + 1 < rest.len) {
            i += 1;
            port = try std.fmt.parseInt(u16, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--name") and i + 1 < rest.len) {
            i += 1;
            name = rest[i];
        } else if (std.mem.eql(u8, rest[i], "--max-context") and i + 1 < rest.len) {
            i += 1;
            max_context = try std.fmt.parseInt(u32, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--device") and i + 1 < rest.len) {
            i += 1;
            dev_idx = try std.fmt.parseInt(u32, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--no-prefix-cache")) {
            enable_prefix_cache = false;
        }
    }

    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var why: []const u8 = "";
    const ac = (try dm.Day0Model.admitted(arena.allocator(), model_dir, &why)) orelse {
        os.writeStderr("Day-0 admission refused: ");
        os.writeStderr(why);
        os.writeStderr("\n");
        return 2;
    };

    var ctx = try gpu.Context.init(a, dev_idx);
    defer ctx.deinit();
    var tok = try tok_mod.Tokenizer.loadAuto(a, model_dir);
    defer tok.deinit();

    const m = try dm.Day0Model.load(a, &ctx, model_dir, ac, max_context, &why);
    defer m.deinit();

    var srv = srv_mod.ServerEngine.initDay0(a, &ctx, m, &tok, name);
    srv.enable_prefix_cache = enable_prefix_cache;
    defer srv.deinit();
    try srv.serveHost(host, port);
    return 0;
}

/// Zero-flag Day-0 CLI generation entry point (`vulkan_tf generate <DIR>`).
pub fn cmdGenerateDay0(a: Allocator, model_dir: []const u8, rest: []const [:0]const u8) !u8 {
    var prompt: []const u8 = "Hello!";
    var max_tokens: u32 = 256;
    var max_context: u32 = 8192;
    var use_chat = true;
    var dev_idx: ?u32 = null;
    var temp_override: ?f32 = null;
    var top_p_override: ?f32 = null;
    var top_k_override: ?u32 = null;

    var i: usize = 0;
    while (i < rest.len) : (i += 1) {
        if ((std.mem.eql(u8, rest[i], "--prompt") or std.mem.eql(u8, rest[i], "-p")) and i + 1 < rest.len) {
            i += 1;
            prompt = rest[i];
        } else if ((std.mem.eql(u8, rest[i], "--max-tokens") or std.mem.eql(u8, rest[i], "-m")) and i + 1 < rest.len) {
            i += 1;
            max_tokens = try std.fmt.parseInt(u32, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--max-context") and i + 1 < rest.len) {
            i += 1;
            max_context = try std.fmt.parseInt(u32, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--no-chat")) {
            use_chat = false;
        } else if (std.mem.eql(u8, rest[i], "--temp") and i + 1 < rest.len) {
            i += 1;
            temp_override = try std.fmt.parseFloat(f32, rest[i]);
        } else if (std.mem.eql(u8, rest[i], "--top-p") and i + 1 < rest.len) {
            i += 1;
            top_p_override = try std.fmt.parseFloat(f32, rest[i]);
        } else if (std.mem.eql(u8, rest[i], "--top-k") and i + 1 < rest.len) {
            i += 1;
            top_k_override = try std.fmt.parseInt(u32, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--device") and i + 1 < rest.len) {
            i += 1;
            dev_idx = try std.fmt.parseInt(u32, rest[i], 10);
        }
    }

    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var why: []const u8 = "";
    const ac = (try dm.Day0Model.admitted(arena.allocator(), model_dir, &why)) orelse return 2;
    var sp = defaultSamplingParams(ac.model_type);
    if (temp_override) |v| sp.temperature = v;
    if (top_p_override) |v| sp.top_p = v;
    if (top_k_override) |v| sp.top_k = v;

    var ctx = try gpu.Context.init(a, dev_idx);
    defer ctx.deinit();
    var tok = try tok_mod.Tokenizer.loadAuto(a, model_dir);
    defer tok.deinit();
    const m = try dm.Day0Model.load(a, &ctx, model_dir, ac, max_context, &why);
    defer m.deinit();

    const full_prompt = if (use_chat) try tok.formatChat(a, prompt, false) else try a.dupe(u8, prompt);
    defer a.free(full_prompt);
    const ids = try tok.encode(a, full_prompt);
    defer a.free(ids);

    const cb = struct {
        fn onTok(raw: ?*anyopaque, tid: u32) bool {
            const t: *const tok_mod.Tokenizer = @ptrCast(@alignCast(raw.?));
            os.writeStdout(t.decodeToken(tid));
            return true;
        }
    }.onTok;

    _ = try df.generate(m, ids, .{ .max_tokens = max_tokens, .sampling = sp, .stop_on_eos = true }, cb, &tok);
    os.writeStdout("\n");
    return 0;
}

/// Zero-flag Day-0 model benchmark entry point (`vulkan_tf model-bench <DIR>`).
pub fn cmdModelBenchDay0(a: Allocator, model_dir: []const u8, rest: []const [:0]const u8) !u8 {
    var prompt_len: usize = 128;
    var gen_tokens: usize = 64;
    var dev_idx: ?u32 = null;

    var i: usize = 0;
    while (i < rest.len) : (i += 1) {
        if (std.mem.eql(u8, rest[i], "--prompt-len") and i + 1 < rest.len) {
            i += 1;
            prompt_len = try std.fmt.parseInt(usize, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--tokens") and i + 1 < rest.len) {
            i += 1;
            gen_tokens = try std.fmt.parseInt(usize, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--device") and i + 1 < rest.len) {
            i += 1;
            dev_idx = try std.fmt.parseInt(u32, rest[i], 10);
        }
    }

    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var why: []const u8 = "";
    const ac = (try dm.Day0Model.admitted(arena.allocator(), model_dir, &why)) orelse return 2;

    var ctx = try gpu.Context.init(a, dev_idx);
    defer ctx.deinit();
    const max_ctx: u32 = @intCast(prompt_len + gen_tokens + 64);
    const m = try dm.Day0Model.load(a, &ctx, model_dir, ac, max_ctx, &why);
    defer m.deinit();

    const prompt = try a.alloc(u32, prompt_len);
    defer a.free(prompt);
    for (prompt, 0..) |*t, idx| t.* = @intCast((idx * 131 + 7) % @max(m.cfg.vocab, 1));

    const st_res = try df.generate(m, prompt, .{ .max_tokens = @intCast(gen_tokens), .stop_on_eos = false }, null, null);
    var out_buf: [256]u8 = undefined;
    if (std.fmt.bufPrint(&out_buf, "Day0 Prefill: {d} tok ({d:.2} ms) | Decode: {d} tok ({d:.1} tok/s)\n", .{
        st_res.prompt_tokens, st_res.prefill_ms, st_res.completion_tokens, st_res.tok_per_sec,
    })) |line| os.writeStdout(line) else |_| {}
    return 0;
}
