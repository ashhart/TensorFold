//! PackJob packing test, moved out of xpu_engine.zig to keep that file within 600 lines.
const std = @import("std");
const ld = @import("xpu_load.zig");

test "flashnext xpu: PackJob packs 16-column coalesced DPAS tiles and zero-pads partial tail columns" {
    const n: usize = 19;
    const groups: usize = 2;
    const nb_total: usize = 2;
    var w_in: [n * groups * 4]u32 = undefined;
    var s_in: [n * groups]u16 = undefined;
    var b_in: [n * groups]u16 = undefined;
    for (0..n) |col| for (0..groups) |g| {
        s_in[col * groups + g] = @intCast(col * 10 + g + 1);
        b_in[col * groups + g] = @intCast(col * 20 + g + 3);
        for (0..4) |q| w_in[(col * groups + g) * 4 + q] = @intCast((col + 1) * 1000 + g * 100 + q);
    };
    var w_out: [nb_total * groups * 64]u32 = @splat(0xdeadbeef);
    var s_out: [nb_total * groups * 16]u16 = @splat(0xffff);
    var b_out: [nb_total * groups * 16]u16 = @splat(0xffff);
    const job: ld.PackJob = .{
        .w_in = std.mem.sliceAsBytes(&w_in),
        .s_in = std.mem.sliceAsBytes(&s_in),
        .b_in = std.mem.sliceAsBytes(&b_in),
        .w_out = &w_out,
        .s_out = &s_out,
        .b_out = &b_out,
        .n = n,
        .groups = groups,
        .nb_total = nb_total,
        .per = 1,
    };
    job.packRange(0, nb_total);
    for (0..nb_total) |nb| for (0..groups) |g| {
        const tg = nb * groups + g;
        for (0..16) |lane| {
            const col = nb * 16 + lane;
            if (col < n) {
                try std.testing.expectEqual(@as(u16, @intCast(col * 10 + g + 1)), s_out[tg * 16 + lane]);
                try std.testing.expectEqual(@as(u16, @intCast(col * 20 + g + 3)), b_out[tg * 16 + lane]);
                for (0..4) |q| try std.testing.expectEqual(@as(u32, @intCast((col + 1) * 1000 + g * 100 + q)), w_out[tg * 64 + q * 16 + lane]);
            } else {
                try std.testing.expectEqual(@as(u16, 0), s_out[tg * 16 + lane]);
                try std.testing.expectEqual(@as(u16, 0), b_out[tg * 16 + lane]);
                for (0..4) |q| try std.testing.expectEqual(@as(u32, 0), w_out[tg * 64 + q * 16 + lane]);
            }
        }
    };
}
