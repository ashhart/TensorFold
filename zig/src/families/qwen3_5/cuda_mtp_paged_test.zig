//! Paged MTP admission: the target tap is charged once (#2939: in the lane's part outside the pool).
const std = @import("std");
const mtp = @import("cuda_mtp.zig");
const native = @import("cuda_native.zig");
const Cache = @import("cuda_cache.zig").Cache;
const E = @import("cuda_engine.zig").Engine;
const t = std.testing;

test "MTP on a pool lane: admission includes the target tap ring exactly once, paged fixed bytes" {
    var e: E = undefined;
    e.d = undefined;
    e.scratch_rows = 4096;
    e.kv8 = false;
    e.g = .{
        .hidden = 5120,
        .intermediate = 17408,
        .layers = 64,
        .q_heads = 24,
        .vocab = 248320,
        .kv_heads = 4,
        .k_heads = 1,
        .v_heads = 1,
        .eps = 1e-6,
        .tied = false,
        .context = 4096,
        .linear = @splat(false),
    };
    var d: mtp.Mtp = undefined;
    d.e = &e;
    d.capacity = 6144;
    d.tap = .{63};
    try d.initializeMemorySizes();
    const tap_bytes = 6144 * e.g.hidden * 2;
    try t.expectEqual(@as(usize, 60 * 1024 * 1024), tap_bytes);

    e.n_taps = d.taps().len;
    e.rollback_capable = false;
    var l: native.Lanes = .{ .gpa = t.allocator, .io = undefined, .e = &e, .capacity = d.capacity, .page_tokens = 256, .target = undefined, .mtp = &d };
    // #2939: a pool lane's tap ring sits outside the pool, in its fixed part, once
    const lane = @import("cuda_cache_lane.zig");
    e.n_taps = 0;
    const outside_without_tap = lane.outsideBytes(&e, l.ringBytes());
    e.n_taps = d.taps().len;
    const outside_with_tap = lane.outsideBytes(&e, l.ringBytes());
    try t.expectEqual(outside_without_tap + tap_bytes, outside_with_tap);
    const paged = native.pagedLayout(&l, d.stream_bytes).?;
    const table_bytes = ((d.capacity + native.window_rows + 255) / 256) * 4 + @import("cuda_cache.zig").States.bytes(e.g);
    try t.expectEqual(table_bytes + outside_with_tap, paged.fixed_bytes);
    try t.expectEqual(outside_with_tap, paged.outside);
}
