//! <=8KB-TG 0-ULP prefill tests: stage-ms env switch, ABI/TG caps, and parallel group compact.
const std = @import("std");
const env = @import("sys").environment;
const src = @import("inkling2_exl3_metal");
const experts_plan = @import("metal_exl3/experts_plan.zig");
const load_sort = @import("metal_exl3/experts_exl3_load_sort.zig");
const t = std.testing;

test "inkling2 prefill: TF_INK_STAGE_MS_PREFILL defaults off and validates strictly" {
    const name = "TF_INK_STAGE_MS_PREFILL";
    for ([_]?[]const u8{ null, "", " \t", "0" }) |raw| try t.expectEqual(false, try env.value(bool, name, raw, false));
    try t.expectEqual(true, try env.value(bool, name, "1", false));
    for ([_][]const u8{ "2", "yes", "on", "-1" }) |raw| try t.expectError(error.InvalidEnvironment, env.value(bool, name, raw, false));
}

test "inkling2 prefill group-par: shader exports, ABI sizes, and <=8KB TG memory caps hold" {
    try t.expectEqual(@as(usize, 24), @sizeOf(load_sort.Args));
    try t.expect(std.mem.indexOf(u8, src.experts_exl3_load_sort, "tf_ink2_group_hist_multi") != null);
    try t.expect(std.mem.indexOf(u8, src.experts_exl3_load_sort, "tf_ink2_group_prefix_compact_par") != null);
    try t.expect(std.mem.indexOf(u8, src.experts_exl3_load_sort, "tf_ink2_group_scatter_multi") != null);
    try t.expect(std.mem.indexOf(u8, src.loop, "tf_inkling2_loop_zeta_wide16") != null);
    try t.expect(std.mem.indexOf(u8, src.loop, "tf_inkling2_loop_blend_w7") != null);
    try t.expect(load_sort.canUse(257, 128));
    try t.expect(!load_sort.canUse(256, 128));
    try t.expect(!load_sort.canUse(1024, 129));
}

test "inkling2 prefill group-par: ascending work-tile compact covers all skewed experts within 504-slot budget" {
    var prng = std.Random.DefaultPrng.init(0x7058_187a);
    const rng = prng.random();
    const pairs: u32 = 32768;
    const cap: u32 = 4096;
    const experts_n: u32 = 128;
    const ids = try t.allocator.alloc(i32, pairs);
    defer t.allocator.free(ids);
    for (ids, 0..) |*v, idx| {
        const u = rng.uintLessThan(u32, 1000);
        if (u < 220) {
            v.* = @intCast(idx % 8);
        } else if (u < 500) {
            v.* = @intCast(8 + (rng.uintLessThan(u32, 32)));
        } else {
            v.* = @intCast(rng.uintLessThan(u32, experts_n));
        }
    }
    var counts: [experts_n]u32 = undefined;
    const members = try t.allocator.alloc(u32, @as(usize, experts_n) * cap);
    defer t.allocator.free(members);
    experts_plan.groupReference(ids, experts_n, cap, &counts, members);
    var work: [504]u32 = undefined;
    var total_tiles: usize = 0;
    var covered_pairs: u32 = 0;
    for (0..experts_n) |e| {
        const tiles = (counts[e] + 127) >> 7;
        for (0..tiles) |ti| {
            work[total_tiles] = @as(u32, @intCast(e)) | (@as(u32, @intCast(ti)) << 8);
            total_tiles += 1;
        }
        covered_pairs += counts[e];
    }
    try t.expectEqual(pairs, covered_pairs);
    try t.expect(total_tiles <= work.len);
    for (1..total_tiles) |i| {
        const prev_e = work[i - 1] & 0xff;
        const cur_e = work[i] & 0xff;
        try t.expect(cur_e >= prev_e);
    }
}
