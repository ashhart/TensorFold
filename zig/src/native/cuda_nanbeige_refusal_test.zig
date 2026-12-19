//! Nanbeige4.3-3B on CUDA: each flag it does not serve is refused by name in `family`, before any device work.
const std = @import("std");
const api = @import("engine_api");
const refusal = @import("cuda_refusal.zig");
const F = @import("nanbeige43_cuda").native;

fn why(o: api.Open) []const u8 {
    return refusal.backend(o) orelse refusal.family(F, o) orelse "";
}

test "Nanbeige4.3-3B on CUDA: loop, rank, cache-format and prompt-precision flags are refused by name, --drafter taken" {
    const t = std.testing;
    const base: api.Open = .{ .dir = "d", .model_type = F.model_type };
    try t.expectEqualStrings("", why(base));
    var kept = base;
    kept.learn_conversations = true; // its kept states have a disk image (cuda_kept.zig)
    try t.expectEqualStrings("", why(kept));
    var o = base;
    o.loops = 3;
    try t.expectEqualStrings(F.loops_refusal, why(o));
    o = base;
    o.loop_adapter = "a.safetensors";
    try t.expectStringStartsWith(why(o), "--loop-adapter loads a Looped Qwen3.8-Flash-Next overlay");
    o = base;
    o.loop_passes = 3;
    try t.expectStringStartsWith(why(o), "--loop-passes");
    o = base;
    // its DFlash2 is bound at open (cuda_dense/dflash2.zig refuses another target's by name)
    o.drafter = "Nanbeige/Nanbeige4.3-3B-Dflash2";
    try t.expectEqualStrings("", why(o));
    try t.expect(F.takes_drafter);
    o = base;
    o.tp = 2;
    try t.expectEqualStrings(refusal.no_ranks, why(o));
    o = base;
    o.kv8 = true;
    try t.expectStringStartsWith(why(o), "--kv-cache fp8");
    o = base;
    o.prompt_int8 = true;
    try t.expectStringStartsWith(why(o), "--prompt-precision int8");
    o = base;
    o.rope_yarn = 4;
    try t.expectStringStartsWith(why(o), "--rope-yarn");
    o = base;
    o.mtp_drafts = 2;
    try t.expectStringStartsWith(why(o), "--mtp-drafts");
}

test "Nanbeige4.3-3B on CUDA: planning refuses --context past 8192 by name, before any device or open" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var problem: []const u8 = "";
    const asked: api.Open = .{ .dir = "absent", .model_type = F.model_type, .context = 16384 };
    const got = try @import("cuda_plan.zig").resolve(F, arena.allocator(), std.testing.io, asked, &problem);
    try std.testing.expect(got == null);
    try std.testing.expectEqualStrings("--context 16384 exceeds this model's 8192-token window", problem);
}
