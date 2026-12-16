//! Order CPU output reads after command-buffer completion, including the low-latency polling path.
const std = @import("std");
const builtin = @import("builtin");

var fallback: std.atomic.Value(u32) = .init(0);

pub fn fence() void {
    switch (builtin.cpu.arch) {
        .aarch64 => asm volatile ("dmb ish" ::: .{ .memory = true }),
        .x86, .x86_64 => asm volatile ("mfence" ::: .{ .memory = true }),
        else => _ = fallback.fetchAdd(0, .seq_cst),
    }
}

pub fn wait(cb: anytype, spin: bool) void {
    waitWith(cb, spin, fence);
}

fn waitWith(cb: anytype, spin: bool, after: anytype) void {
    if (spin) {
        const completed = @TypeOf(cb.status()).completed;
        while (@backingInt(cb.status()) < @backingInt(completed)) std.atomic.spinLoopHint();
    } else cb.wait();
    after();
}

test "finish boundary: completion precedes the fence in spin, wait and failed command paths" {
    const Fake = struct {
        status_reads: usize = 0,
        waited: bool = false,
        final: enum(u32) { pending = 3, completed = 4, failed = 5 } = .completed,
        var active: *@This() = undefined;
        var fenced = false;
        pub fn status(c: *@This()) @FieldType(@This(), "final") {
            c.status_reads += 1;
            return if (c.status_reads < 3) .pending else c.final;
        }
        pub fn wait(c: *@This()) void {
            c.waited = true;
        }
        fn after() void {
            std.debug.assert(active.waited or active.status_reads == 3);
            fenced = true;
        }
    };
    for ([_]bool{ false, true }) |spin| for ([_]bool{ false, true }) |failed| {
        var c: Fake = .{ .final = if (failed) .failed else .completed };
        Fake.active = &c;
        Fake.fenced = false;
        waitWith(&c, spin, Fake.after);
        try std.testing.expect(Fake.fenced);
        try std.testing.expectEqual(!spin, c.waited);
    };
    fence();
}
