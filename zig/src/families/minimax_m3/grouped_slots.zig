//! The grouped expert pipelines' slots: made in order, and on an error only the slots made are released, once each.
const std = @import("std");

/// The kernels for slots 0, 1 and 2: 3, 4 and 8 bits (experts.metal).
pub const names = [3][:0]const u8{ "mm_experts_grouped_q3", "mm_experts_grouped_q4", "mm_experts_grouped_q8" };

/// Slots in use: Q3 and Q4 always, Q8 only with the TF_MINIMAX_Q8_GROUPED opt-in.
pub fn count(q8: bool) usize {
    return if (q8) 3 else 2;
}

/// Fills `out[0..count(q8)]` through `make`; a failed make releases the slots made and leaves the rest untouched.
pub fn create(comptime P: type, out: *[3]P, q8: bool, ctx: anytype, comptime make: fn (@TypeOf(ctx), [:0]const u8) anyerror!P) !void {
    var made: usize = 0;
    errdefer for (out[0..made]) |p| p.deinit();
    for (names[0..count(q8)], 0..) |n, i| {
        out[i] = try make(ctx, n);
        made += 1;
    }
}

/// Releases what `create` made.
pub fn release(comptime P: type, slots: *const [3]P, q8: bool) void {
    for (slots[0..count(q8)]) |p| p.deinit();
}

const Counts = struct { made: [3]u32 = @splat(0), freed: [3]u32 = @splat(0), stray: u32 = 0 };

/// A pipeline that records its release; `slot` null stands for a slot never made.
const Fake = struct {
    counts: *Counts,
    slot: ?usize,
    fn deinit(f: Fake) void {
        if (f.slot) |s| f.counts.freed[s] += 1 else f.counts.stray += 1;
    }
};

const Maker = struct {
    counts: *Counts,
    fail_at: ?usize,
    fn make(m: Maker, name: [:0]const u8) anyerror!Fake {
        const s = for (names, 0..) |n, i| {
            if (std.mem.eql(u8, n, name)) break i;
        } else unreachable;
        if (m.fail_at == s) return error.PipelineFailed;
        m.counts.made[s] += 1;
        return .{ .counts = m.counts, .slot = s };
    }
};

test "MiniMax-M3 Metal steps: grouped slots, a failed make releases each made slot once and never an unmade one" {
    for ([_]bool{ false, true }) |q8| {
        for (0..count(q8)) |fail| {
            var c: Counts = .{};
            var out: [3]Fake = @splat(.{ .counts = &c, .slot = null });
            try std.testing.expectError(error.PipelineFailed, create(Fake, &out, q8, Maker{ .counts = &c, .fail_at = fail }, Maker.make));
            for (0..3) |s| {
                try std.testing.expectEqual(@as(u32, @intFromBool(s < fail)), c.made[s]);
                try std.testing.expectEqual(c.made[s], c.freed[s]);
            }
            try std.testing.expectEqual(@as(u32, 0), c.stray);
        }
    }
}

test "MiniMax-M3 Metal steps: grouped slots, Q8 is made only with the opt-in, and release frees exactly what was made" {
    for ([_]bool{ false, true }) |q8| {
        var c: Counts = .{};
        var out: [3]Fake = @splat(.{ .counts = &c, .slot = null });
        try create(Fake, &out, q8, Maker{ .counts = &c, .fail_at = null }, Maker.make);
        try std.testing.expectEqual(@as(u32, @intFromBool(q8)), c.made[2]);
        try std.testing.expectEqual([3]u32{ 0, 0, 0 }, c.freed);
        release(Fake, &out, q8);
        try std.testing.expectEqual(c.made, c.freed);
        try std.testing.expectEqual(@as(u32, 0), c.stray);
    }
}
