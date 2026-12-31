//! include/tensorfold.h on the Metal engine: mlxtf_* with one set of result codes and a stop that always holds.
const std = @import("std");
const c_api = @import("c_api.zig");
const c_api_generate = @import("c_api_generate.zig");
const rules = @import("c_api_rules.zig");
const safety = @import("c_api_safety.zig");

const root = @import("root");
/// Only qwen4_lib.zig brings the native Qwen4 engine; without it every folder opens as before.
const has_qwen4 = @hasDecl(root, "qwen4_ultra");
const Qwen4 = if (has_qwen4) @import("c_api_qwen4.zig").Engine(root.qwen4_ultra) else noreturn;
const Engine = union(enum) { mlx: *c_api.MlxTfEngine, qwen4: if (has_qwen4) *Qwen4 else noreturn };
const Options = c_api.MlxTfGenOptions;
const Stats = c_api.MlxTfStats;

comptime {
    if (@sizeOf(Options) != 56 or @sizeOf(Stats) != 56) @compileError("include/tensorfold.h: struct size");
}

pub export fn tensorfold_abi_version() callconv(.c) u32 {
    return rules.abi_version;
}

pub export fn tensorfold_version() callconv(.c) [*:0]const u8 {
    return c_api.mlxtf_version();
}

pub export fn tensorfold_backend() callconv(.c) [*:0]const u8 {
    return "metal";
}

pub export fn tensorfold_error_text(code: i32) callconv(.c) [*:0]const u8 {
    return rules.errorText(code);
}

fn open(a: std.mem.Allocator, model: []const u8, draft: ?[]const u8, max_context: u32) !*Engine {
    const engine = try a.create(Engine);
    errdefer a.destroy(engine);
    if (has_qwen4) {
        // no worker threads and no signal handlers: the process is the caller's
        const io = std.Io.Threaded.global_single_threaded.io();
        if (root.qwen4_ultra.matches(a, io, model)) {
            engine.* = .{ .qwen4 = try Qwen4.open(a, io, model, draft, max_context) };
            return engine;
        }
    }
    const hooks = c_api.LiveLoadHooks{};
    engine.* = .{ .mlx = try safety.loadEngineWith(c_api.MlxTfEngine, hooks, a, model, draft, null, max_context, 0, false) };
    return engine;
}

pub export fn tensorfold_open(
    model_path: ?[*:0]const u8,
    draft_path: ?[*:0]const u8,
    max_context: u32,
    out_error: ?*?[*:0]const u8,
) callconv(.c) ?*Engine {
    if (out_error) |p| p.* = null;
    const model = c_api.cSliceOpt(model_path) orelse {
        if (out_error) |p| p.* = "NoModelPath";
        return null;
    };
    return open(std.heap.smp_allocator, model, c_api.cSliceOpt(draft_path), max_context) catch |err| {
        if (out_error) |p| p.* = @errorName(err).ptr;
        return null;
    };
}

pub export fn tensorfold_close(engine: ?*Engine) callconv(.c) void {
    const e = engine orelse return;
    switch (e.*) {
        .mlx => |m| c_api.mlxtf_free(m),
        .qwen4 => |q| q.close(),
    }
    std.heap.smp_allocator.destroy(e);
}

pub export fn tensorfold_device_name(engine: ?*Engine) callconv(.c) [*:0]const u8 {
    const e = engine orelse return c_api.mlxtf_device_name(null);
    return switch (e.*) {
        .mlx => |m| c_api.mlxtf_device_name(m),
        .qwen4 => |q| @ptrCast(&q.device_cstr),
    };
}

pub export fn tensorfold_arch_name(engine: ?*Engine) callconv(.c) [*:0]const u8 {
    const e = engine orelse return c_api.mlxtf_arch_name(null);
    return switch (e.*) {
        .mlx => |m| c_api.mlxtf_arch_name(m),
        .qwen4 => "qwen4",
    };
}

pub export fn tensorfold_has_vision(engine: ?*Engine) callconv(.c) u8 {
    const e = engine orelse return 0;
    return switch (e.*) {
        .mlx => |m| c_api.mlxtf_has_vision(m),
        .qwen4 => 0,
    };
}

pub export fn tensorfold_generate(
    engine: ?*Engine,
    prompt: ?[*]const u8,
    prompt_len: usize,
    image_paths: ?[*]const ?[*:0]const u8,
    num_images: u32,
    options: ?*const Options,
    on_token: rules.TokenCb,
    user_data: ?*anyopaque,
    out_stats: ?*Stats,
) callconv(.c) i32 {
    const e = engine orelse return -1;
    if (options) |o| if (!rules.optionsValid(o.*)) return rules.bad_option;
    var gate = rules.Gate{ .on_token = on_token, .user_data = user_data };
    var stats = Stats{};
    const run = c_api_generate.mlxtf_generate_with_images;
    const rc = switch (e.*) {
        .mlx => |m| run(m, prompt, prompt_len, image_paths, num_images, options, rules.Gate.onToken, &gate, &stats),
        .qwen4 => |q| q.generate(prompt, prompt_len, num_images, if (options) |o| o.* else Options{}, &gate, &stats),
    };
    if (rc != 0) return rules.publicCode(rc);
    stats.completion_tokens = gate.delivered;
    if (out_stats) |out| out.* = stats;
    return 0;
}
