//! PEFT LoRA (--lora) family refusal rules for native CUDA startup.
const api = @import("engine_api");
const qwen35 = @import("qwen35");

pub fn check(comptime F: type, o: api.Open) ?[]const u8 {
    if (o.lora == null) return null;
    if (F == qwen35.native_moe or F == qwen35.native_loop or !(@hasDecl(F, "Options") and @hasField(F.Options, "lora")))
        return "--lora loads a PEFT LoRA adapter on dense Qwen3.5 checkpoints; this CUDA family does not support --lora yet";
    if (o.tp > 1) return "--lora runs on one rank: serve without --tp";
    if (o.loop_adapter != null) return "--lora cannot be combined with --loop-adapter: serve with one adapter at a time";
    if (o.slide) return "--lora cannot be combined with --slide: serve without --slide or without --lora";
    return null;
}

test "CUDA LoRA refusal: admits dense Qwen3.5 and refuses MoE, loop, tp, loop_adapter, slide" {
    const std = @import("std");
    const base: api.Open = .{ .dir = "d", .model_type = "qwen3_5", .lora = "a" };
    try std.testing.expect(check(qwen35.native, base) == null);
    try std.testing.expect(check(qwen35.native_moe, base) != null);
    try std.testing.expect(check(qwen35.native_loop, base) != null);
    try std.testing.expect(check(qwen35.native, .{ .dir = "d", .model_type = "qwen3_5", .lora = "a", .tp = 2 }) != null);
    try std.testing.expect(check(qwen35.native, .{ .dir = "d", .model_type = "qwen3_5", .lora = "a", .loop_adapter = "l" }) != null);
    try std.testing.expect(check(qwen35.native, .{ .dir = "d", .model_type = "qwen3_5", .lora = "a", .slide = true }) != null);
}
