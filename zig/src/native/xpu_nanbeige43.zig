//! Nanbeige4.3-3B in the Intel GPU lane host: its INT4 release, its tested context, refusals before the device.
const std = @import("std");
const xpu = @import("xpu");
const api = @import("engine_api");
const nb = @import("nanbeige43_xpu");
const Allocator = std.mem.Allocator;

pub const model_type = "nanbeige";
pub const formats: []const []const u8 = &.{"compressed-tensors-int4-g32"};
pub const name = "xpu-nanbeige43";
pub const Engine = nb.engine.Engine;

/// The tested window, also the default: a larger --context is refused by name before the driver opens.
pub const default_context: i64 = nb.model.context_limit;

/// Streams the lane host runs: one until more are measured on the 7.6 GiB card (the default asks for eight).
pub const max_streams: u32 = 1;

/// The lane admits prompt + reply + 1 positions (xpu_lane.zig): the server's preflight leaves that slot too.
pub const window_reserve: i64 = 1;

/// Windows cut at any row give the same bits: states are kept and resumed anywhere, short prompts too.
pub const cache_rules: api.prompt_cache.Rules = .{ .min_prompt = 0, .min_gap = 64 };

pub fn promptRows(_: *const Engine) u32 {
    return nb.engine.prompt_rows;
}

/// What the startup line adds about the engine's settings.
pub fn note(a: Allocator, e: *const Engine) ![]const u8 {
    return std.fmt.allocPrint(a, ", INT4 release (int4 g32 and int8 g128 packed on the device), two passes, prompt windows of {d} rows, copy drafts of the lane core", .{e.window_rows});
}

/// Why `err` stops the open, by name; null for an error the lane host words itself.
pub fn explain(err: anyerror) ?[]const u8 {
    return switch (err) {
        error.NanbeigeXpuFormat, error.NanbeigeRequiresBf16 => "Nanbeige4.3-3B on the Intel GPU reads its INT4 release only " ++
            "(compressed-tensors int4 g32 asymmetric with int8 g128 symmetric modules); its BF16 release does not fit",
        error.NanbeigeContext => std.fmt.comptimePrint("Nanbeige4.3-3B on the Intel GPU supports --context from {d} (a prompt window) " ++
            "up to {d}", .{ nb.engine.prompt_rows, nb.model.context_limit }),
        error.NanbeigeQuantization, error.UnsupportedQuantization => "Nanbeige4.3-3B on the Intel GPU reads its INT4 release's " ++
            "compressed-tensors pack-quantized int4 g32 asymmetric and int8 g128 symmetric weights only",
        error.BadNanbeigeConfig, error.UnsupportedNanbeigeConfig => "expected the official Nanbeige4.3-3B two-pass config",
        error.NanbeigeSlidingWindow => "this config's sliding window (sliding_window, layer_types) hides key tokens (Nanbeige4.3-3B) " ++
            "on the Intel GPU attends to every key on every layer",
        error.NanbeigeExtraTensors, error.UnexpectedTensor, error.MissingTensor => "expected the tensors of the official " ++
            "Nanbeige4.3-3B INT4 release; the tensor is logged",
        else => null,
    };
}

/// config.json's admission and the context, before the driver opens; null when the checkpoint is served.
pub fn refuse(a: Allocator, io: std.Io, o: api.Open) ?[]const u8 {
    if (o.context) |w| if (w > nb.model.context_limit or w < nb.engine.prompt_rows) return explain(error.NanbeigeContext);
    if (o.drafter != null) return "Nanbeige4.3-3B on the Intel GPU drafts with the lane core's copies only: --drafter is not supported";
    if (o.kv8) return "Nanbeige4.3-3B on the Intel GPU keeps BF16 KV: --kv-cache fp8 is not supported";
    if (o.learn != null or o.spill != .off) return "Nanbeige4.3-3B on the Intel GPU keeps no prompt states on disk yet: " ++
        "serve without --prompt-cache-disk, --learn and --spill-gib";
    if (o.prompt_int8) return "Nanbeige4.3-3B on the Intel GPU runs prompts on BF16 activations: --prompt-precision int8 is not supported";
    if (o.lanes_fixed and o.lanes > max_streams) return std.fmt.comptimePrint("Nanbeige4.3-3B on the Intel GPU serves {d} stream " ++
        "(--parallel {d}): more are not measured to fit beside its weights", .{ max_streams, max_streams });
    const cannot = "Nanbeige4.3-3B: cannot read config.json";
    const path = std.fs.path.join(a, &.{ o.dir, "config.json" }) catch return cannot;
    defer a.free(path);
    const json = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20)) catch return cannot;
    defer a.free(json);
    // admission without its log line: a refusal here is the answer, not an error
    var detail: nb.Why = .{};
    var storage = nb.config.admitStorage(a, json, &detail) catch |e| {
        const what = explain(e) orelse cannot;
        if (detail.len == 0) return what;
        return std.fmt.allocPrint(a, "{s} ({s})", .{ what, detail.text() }) catch what;
    };
    defer storage.deinit();
    if (storage != .pack_quantized) return explain(error.NanbeigeXpuFormat);
    return null;
}

/// The engine for `o.dir`, or null with `problem` set (the caller releases the device).
pub fn init(a: Allocator, io: std.Io, ctx: *const xpu.Context, o: api.Open, window: usize, problem: *[]const u8) !?*Engine {
    return Engine.init(std.heap.page_allocator, io, ctx, o.dir, .{ .context = @intCast(window) }) catch |e| {
        problem.* = if (explain(e)) |why| why else try std.fmt.allocPrint(a, "the Intel GPU engine cannot load {s} ({s})", .{ o.dir, @errorName(e) });
        return null;
    };
}
