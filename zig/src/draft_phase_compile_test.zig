pub fn anchors() usize {
    var out: usize = 0;
    inline for (.{
        &@import("families/inkling2/metal/dspark.zig").Drafter.init,
        &@import("families/inkling2/metal/small_dspark.zig").Drafter.init,
        &@import("families/inkling2/metal/dflash2.zig").Drafter.init,
        &@import("families/inkling2/metal_exl3/dspark.zig").Drafter.init,
        &@import("families/inkling2/metal_exl3/dflash2.zig").Drafter.init,
        &@import("families/ricursive/dflash2.zig").Drafter.init,
        &@import("families/minimax_m3/dspark.zig").Drafter.init,
        &@import("families/minimax_m3/dflash2.zig").Drafter.init,
        &@import("families/gemma4/dflash.zig").Drafter.init,
        &@import("families/gemma4/assistant.zig").Drafter.init,
        &@import("families/llama/model.zig").Model.load,
        &@import("families/glm/metal_dflash_load.zig").load,
        &@import("families/qwen27/dspine/runtime.zig").Model.load,
        &@import("families/qwen27/sn_mtp.zig").Mtp.init,
        &@import("families/qwen27/model.zig").Model.load,
        &@import("families/qwen27/dflash/runtime_backend.zig").Backend.init,
        &@import("families/hy4_flash/metal_draft.zig").Draft.open,
        &@import("families/flashnext/engine_load.zig").loadConfigured,
        &@import("families/flashnext/replay_buffers.zig").ropeBuf,
    }) |f| out ^= @intFromPtr(f);
    return out;
}

pub fn sourceChecks(a: @import("std").mem.Allocator) !void {
    const std = @import("std");
    const phase = @import("families/flashnext/phase.zig");
    const ks = @import("kernel_sources");
    for ([_][]const u8{ ks.flashnext_rotary_scalar, ks.flashnext_select, ks.flashnext_pool_pos }) |old| {
        const off = try phase.sourceMode(a, old, false);
        try std.testing.expectEqualStrings(old, off);
        const changed = try phase.sourceMode(a, old, true);
        defer a.free(changed);
        try std.testing.expect(std.mem.indexOf(u8, changed, "const ulong at = 35ul") != null);
        try std.testing.expect(std.mem.indexOf(u8, changed, "constant float* LOG2BASE") == null);
        try std.testing.expect(std.mem.indexOf(u8, changed, "precise::cos") == null);
    }
    const words = try phase.words(a, 32, 23.253496170043945, 1, 32768);
    defer a.free(words);
    try std.testing.expectEqual(@as(usize, 35 + 32 * 64), words.len);
    const pb = @import("families/flashnext/phase_budget.zig");
    const window = try phase.words(a, try pb.positions(16), 23.253496170043945, 1, 32768);
    defer a.free(window);
    try std.testing.expectEqual(try pb.bytes(true, 16), window.len * 4); // the load budget's charge is the table filled
    for ([_]usize{ 0, 7, 31 }) |pos| {
        const got = try @import("rope_freq").phase.at(pos, 1);
        try std.testing.expectEqual(got.cos, words[35 + pos * 64]);
        try std.testing.expectEqual(got.sin, words[35 + pos * 64 + 1]);
    }
}
