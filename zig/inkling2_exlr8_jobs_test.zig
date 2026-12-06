//! exlr8_jobs.h compiled for the host against exlr8_jobs.zig's selection: the same jobs, members and scale offsets.
const std = @import("std");
const t = std.testing;
const jobs = @import("src/families/inkling2/exlr8_jobs.zig");

extern "c" fn ink2_exlr8_jobs_host(d: [*]const jobs.Descriptor, picks: [*]const i32, experts: u32, gu: [*]jobs.Job, down: [*]jobs.Job, members: [*]u32, suh: [*]u32, sv: [*]u32, slots: u32) void;

const n = jobs.window * jobs.top;
const Out = struct { gu: [n * 2 * jobs.units]jobs.Job, down: [n * jobs.blocks]jobs.Job, members: [2 * n]u32, suh: [n]u32, sv: [n]u32 };

test "Inkling 2 EXLR8 jobs header: the CUDA selection's host body writes what exlr8_jobs.select writes, 1 to 16 rows" {
    var prng: std.Random.DefaultPrng = .init(0x1d528dc9);
    const r = prng.random();
    const ds = try t.allocator.alloc(jobs.Descriptor, 128);
    defer t.allocator.free(ds);
    r.bytes(std.mem.sliceAsBytes(ds));
    for (ds) |*d| for (&d.gu) |*j| {
        j.y_col &= 0xFFFF; // real columns stay under 1152 a unit; the Zig add is checked
    };
    const want = try t.allocator.create(Out);
    defer t.allocator.destroy(want);
    const got = try t.allocator.create(Out);
    defer t.allocator.destroy(got);
    for ([_]usize{ 1, 2, 7, 16 }) |rows| {
        const s = rows * jobs.top;
        var picks: [n]i32 = undefined;
        for (picks[0..s]) |*p| p.* = r.intRangeLessThan(i32, 0, 128);
        try jobs.select(ds, picks[0..s], want.gu[0 .. s * 18], want.down[0 .. s * 18], want.members[0 .. 2 * s], want.suh[0..s], want.sv[0..s]);
        ink2_exlr8_jobs_host(ds.ptr, &picks, 128, &got.gu, &got.down, &got.members, &got.suh, &got.sv, @intCast(s));
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(want.gu[0 .. s * 18]), std.mem.sliceAsBytes(got.gu[0 .. s * 18]));
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(want.down[0 .. s * 18]), std.mem.sliceAsBytes(got.down[0 .. s * 18]));
        try t.expectEqualSlices(u32, want.members[0 .. 2 * s], got.members[0 .. 2 * s]);
        try t.expectEqualSlices(u32, want.suh[0..s], got.suh[0..s]);
        try t.expectEqualSlices(u32, want.sv[0..s], got.sv[0..s]);
    }
    // Invalid IDs still launch downstream: their complete slots must be safe descriptor-0 copies.
    for ([_]usize{ 1, 16 }) |rows| {
        const s = rows * jobs.top;
        var bad: [n]i32 = @splat(0);
        for (bad[0..s], 0..) |*id, i| id.* = switch (i % 5) {
            0 => -1,
            1 => 128,
            2 => std.math.minInt(i32),
            3 => std.math.maxInt(i32),
            else => 0,
        };
        const original = bad;
        @memset(std.mem.asBytes(got), 0xAB);
        @memset(std.mem.asBytes(want), 0xAB);
        const zero: [n]i32 = @splat(0);
        try jobs.select(ds, zero[0..s], want.gu[0 .. s * 18], want.down[0 .. s * 18], want.members[0 .. 2 * s], want.suh[0..s], want.sv[0..s]);
        ink2_exlr8_jobs_host(ds.ptr, &bad, 128, &got.gu, &got.down, &got.members, &got.suh, &got.sv, @intCast(s));
        try t.expectEqualSlices(u8, std.mem.asBytes(want), std.mem.asBytes(got));
        try t.expectEqualSlices(i32, &original, &bad);
    }
}
