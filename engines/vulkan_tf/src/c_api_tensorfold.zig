//! include/tensorfold.h on the Vulkan engine: vktf_* with one set of result codes and a stop that always holds.
const std = @import("std");
const c_api = @import("c_api.zig");
const gguf = @import("gguf.zig");
const rules = @import("c_api_rules.zig");

const Engine = c_api.VkTfEngine;
const Options = c_api.VkTfGenOptions;
const Stats = c_api.VkTfStats;

comptime {
    if (@sizeOf(Options) != 56 or @sizeOf(Stats) != 56) @compileError("include/tensorfold.h: struct size");
}

pub export fn tensorfold_abi_version() callconv(.c) u32 {
    return rules.abi_version;
}

pub export fn tensorfold_version() callconv(.c) [*:0]const u8 {
    return c_api.vktf_version();
}

pub export fn tensorfold_backend() callconv(.c) [*:0]const u8 {
    return "vulkan";
}

pub export fn tensorfold_error_text(code: i32) callconv(.c) [*:0]const u8 {
    return rules.errorText(code);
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
    // Packing rounds a quantized GGUF again, to 4 bits, so ask for 16-bit weights. Inkling 2 is packed regardless.
    const no_pack: u8 = if (gguf.isGgufPath(model)) 1 else 0;
    return c_api.loadFullInternal(model, c_api.cSliceOpt(draft_path), max_context, -1, 0, no_pack) catch |err| {
        if (out_error) |p| p.* = @errorName(err).ptr;
        return null;
    };
}

pub export fn tensorfold_close(engine: ?*Engine) callconv(.c) void {
    c_api.vktf_free(engine);
}

pub export fn tensorfold_device_name(engine: ?*Engine) callconv(.c) [*:0]const u8 {
    return c_api.vktf_device_name(engine);
}

pub export fn tensorfold_arch_name(engine: ?*Engine) callconv(.c) [*:0]const u8 {
    return c_api.vktf_arch_name(engine);
}

pub export fn tensorfold_has_vision(engine: ?*Engine) callconv(.c) u8 {
    return c_api.vktf_has_vision(engine);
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
    if (engine == null) return -1;
    if (options) |o| if (!rules.optionsValid(o.*)) return rules.bad_option;
    var gate = rules.Gate{ .on_token = on_token, .user_data = user_data };
    var stats = Stats{};
    const paths: ?[*]const [*:0]const u8 = @ptrCast(image_paths);
    const run = c_api.vktf_generate_with_images;
    const rc = run(engine, prompt, prompt_len, paths, num_images, options, rules.Gate.onToken, &gate, &stats);
    if (rc != 0) return rules.publicCode(rc);
    stats.completion_tokens = gate.delivered;
    if (out_stats) |out| out.* = stats;
    return 0;
}

test "tensorfold c abi: NULL handles, paths, prompts and bad options refuse without a device" {
    var why: ?[*:0]const u8 = null;
    try std.testing.expect(tensorfold_open(null, null, 0, &why) == null);
    try std.testing.expectEqualStrings("NoModelPath", std.mem.span(why.?));
    try std.testing.expect(tensorfold_open("", null, 0, null) == null);
    tensorfold_close(null);
    try std.testing.expectEqual(@as(u8, 0), tensorfold_has_vision(null));
    try std.testing.expectEqual(@as(u32, 1), tensorfold_abi_version());

    // Each call below is refused before it reads an engine field other than vision.
    const call = tensorfold_generate;
    var fake: Engine = undefined;
    fake.vision = null;
    const images = [_]?[*:0]const u8{null};
    var stats = Stats{ .rounds = 77 };
    try std.testing.expectEqual(@as(i32, -1), call(null, "hi", 2, null, 0, null, null, null, &stats));
    try std.testing.expectEqual(@as(i32, -5), call(&fake, null, 4, null, 0, null, null, null, &stats));
    try std.testing.expectEqual(@as(i32, -7), call(&fake, "hi", 2, null, 1, null, null, null, &stats));
    try std.testing.expectEqual(@as(i32, -10), call(&fake, "hi", 2, &images, 1, null, null, null, &stats));
    const bad = Options{ .top_p = 0 };
    try std.testing.expectEqual(@as(i32, -8), call(&fake, "hi", 2, null, 0, &bad, null, null, &stats));
    try std.testing.expectEqual(@as(u32, 77), stats.rounds);
}
