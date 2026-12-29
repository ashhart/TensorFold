const std = @import("std");
const t = std.testing;
extern fn tf_choose_host(seed: u64, k: c_int, kind: c_int, sorted: c_int, host_rows: *c_int) c_int;

const kinds = 8; // smooth, skewed, coarse, all tied, signed zeros, NaNs, +inf, -inf
test "TF_DSV41_CHOOSE=par: every row's token is vs_choose_kernel's" {
    var host_rows: c_int = 0;
    var seed: u64 = 1;
    for (0..kinds) |kind| for ([_]c_int{ 1, 5, 20, 64, 65, 300, 1000 }) |k| for (0..2) |sorted| for (0..if (k > 100) 4 else 16) |_| {
        seed += 1;
        t.expectEqual(@as(c_int, 0), tf_choose_host(seed, k, @intCast(kind), @intCast(sorted), &host_rows)) catch |e| {
            std.debug.print("seed {d} k {d} kind {d} sorted {d}\n", .{ seed, k, kind, sorted });
            return e;
        };
    };
    try t.expect(host_rows > 50); // rows the device leaves to the host came up
}
