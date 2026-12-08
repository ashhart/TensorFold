//! What a looped Qwen3.8-27B open refuses: the adapter on another Qwen3.5 family or without --loops, and --loop-passes.
const std = @import("std");
const api = @import("engine_api");
const qwen35 = @import("qwen35");
const refusal = @import("cuda_refusal.zig");

pub fn qwen27(comptime F: type, o: api.Open) ?[]const u8 {
    if (o.loops != null and o.loop_adapter == null and (F == qwen35.native or F == qwen35.native_moe)) return "--loops: this Qwen checkpoint has no recurrent loop (Looped Qwen3.8-27B takes --loop-adapter FILE)";
    if (o.loop_adapter != null and (F == qwen35.native_moe or F == qwen35.native_loop)) return "--loop-adapter: of the Qwen3.5 family only a dense Qwen3.8-27B runs a loop adapter; serve without it";
    if (o.loop_adapter != null and F == qwen35.native and o.loops == null) return "--loop-adapter on Qwen3.8-27B runs with --loops N (2 to 4): add --loops, or serve plain Qwen without the adapter";
    if ((o.loop_cd_omega != null or o.loop_cd_ref_first != null) and F == qwen35.native) return "--loop-cd-omega and --loop-cd-ref set Flash Next's overlay: Qwen3.8-27B's loop has no LoopCD; serve without them";
    if (o.loop_passes != null and F == qwen35.native) return "--loop-passes sets Flash Next's overlay passes: Qwen3.8-27B's loop count is --loops";
    return null;
}

test "SenseNova loop: --loop-adapter runs on a dense Qwen3.8-27B with --loops, takes no --loop-passes, and the other Qwen3.5 families have none" {
    const base: api.Open = .{ .dir = "d", .model_type = "qwen3_5" };
    var o = base;
    o.loops = 2;
    try std.testing.expectStringStartsWith(refusal.family(qwen35.native, o) orelse "", "--loops:");
    o.loop_adapter = "ckpt_200.safetensors";
    try std.testing.expect(refusal.family(qwen35.native, o) == null);
    o.learn_conversations = true;
    try std.testing.expect(refusal.family(qwen35.native, o) == null);
    o.learn_conversations = false;
    o.loop_passes = 2;
    try std.testing.expectStringStartsWith(refusal.family(qwen35.native, o) orelse "", "--loop-passes");
    o.loop_passes = null;
    o.loops = null;
    try std.testing.expectStringStartsWith(refusal.family(qwen35.native, o) orelse "", "--loop-adapter");
    o.loops = 3;
    try std.testing.expectStringStartsWith(refusal.family(qwen35.native_moe, o) orelse "", "--loop-adapter");
    try std.testing.expectStringStartsWith(refusal.family(qwen35.native_loop, o) orelse "", "--loop-adapter");
}
