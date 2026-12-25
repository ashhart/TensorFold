//! Schedule proofs: each element in one aligned chunk, no byte past the tensor, a bounded 3-stage pipeline.
const std = @import("std");
const schedule = @import("schedule.zig");
const Schedule = schedule.Schedule;

const sizes = [_]u64{ 0, 1, 2, 3, 5, 7, 15, 16, 17, 31, 63, 64, 65, 127, 1000, 1021, 4099, 65537 };
const chunk_bytes = [_]u64{ 64, 128, 192, 256, 4096 };

fn expectCovered(s: Schedule) !void {
    const gpa = std.testing.allocator;
    var seen = try std.DynamicBitSetUnmanaged.initEmpty(gpa, @intCast(s.cfg.elems));
    defer seen.deinit(gpa);
    var next: u64 = 0;
    for (0..s.chunks) |i| {
        const c = s.chunk(@intCast(i));
        if (c.elems == 0) return error.EmptyChunk;
        if (c.first != next) return error.GapOrOverlap; // chunks tile the elements in order
        if (c.offset % s.cfg.align_bytes != 0) return error.Misaligned;
        if (c.bytes > s.cfg.chunk_bytes or c.offset + c.bytes > s.tensorBytes()) return error.OutOfBounds;
        const size = s.cfg.elem.size();
        if (c.bytes != c.elems * size or c.offset != c.first * size) return error.ByteMismatch;
        if (i + 1 < s.chunks and c.elems != s.chunk_elems) return error.ShortInside;
        for (c.first..c.first + c.elems) |e| {
            if (seen.isSet(@intCast(e))) return error.ElementTwice;
            seen.set(@intCast(e));
            if (s.chunkOf(e) != i) return error.WrongChunkOf;
        }
        next = c.first + c.elems;
    }
    if (next != s.cfg.elems or seen.count() != s.cfg.elems) return error.ElementDropped;
}

fn expectPipeline(s: Schedule) !void {
    var received: u64 = 0;
    var reduced: u64 = 0;
    var published: u64 = 0;
    var t: u32 = 0;
    while (t < s.steps()) : (t += 1) {
        const st = s.step(t);
        if (st.receive) |c| {
            if (c != received) return error.ReceiveOrder;
            received += 1;
        }
        if (st.reduce) |c| {
            if (c != reduced or c >= received) return error.ReduceBeforeReceive;
            reduced += 1;
        }
        if (st.publish) |c| {
            if (c != published or c >= reduced) return error.PublishBeforeReduce;
            published += 1;
        }
        // chunks received and not yet published share no slot, and never number more than the stages
        const held = received - published + @intFromBool(st.publish != null);
        if (held > schedule.stages) return error.TooManyHeld;
        var used: u64 = 0;
        var c = published - @intFromBool(st.publish != null);
        while (c < received) : (c += 1) {
            const bit = @as(u64, 1) << @intCast(s.slotOf(@intCast(c)));
            if (used & bit != 0) return error.SlotShared;
            used |= bit;
        }
    }
    if (received != s.chunks or reduced != s.chunks or published != s.chunks) return error.Incomplete;
}

test "tp schedule: prime, odd, zero and tail sizes are covered once by aligned chunks, TP=2/4/8, f32 and bf16" {
    for (sizes) |n| for (chunk_bytes) |cb| for ([_]schedule.Elem{ .f32, .bf16 }) |e| for (schedule.worlds) |w| {
        for ([_]u32{ 4, 64 }) |a| {
            const cfg = schedule.Config{ .elems = n, .elem = e, .world = w, .chunk_bytes = cb, .align_bytes = a };
            const s = Schedule.init(cfg) catch |err| {
                try std.testing.expect(err == error.InvalidChunk and cb % a != 0);
                continue;
            };
            try expectCovered(s);
            try std.testing.expectEqual((n * e.size() + cb - 1) / cb, s.chunks);
        }
    };
}

test "tp schedule: chunks are received, reduced, then published a step apart, at most 3 held in distinct slots" {
    for (sizes) |n| for (chunk_bytes) |cb| for ([_]u32{ 3, 4, 7 }) |slots| {
        const s = try Schedule.init(.{ .elems = n, .world = 4, .chunk_bytes = cb, .slots = slots });
        try expectPipeline(s);
        try std.testing.expectEqual(if (s.chunks == 0) 0 else s.chunks + 2, s.steps());
    };
}

test "tp schedule: staging bytes are slots x world x the largest chunk, never more than the chunk size asks" {
    for (sizes) |n| for (schedule.worlds) |w| {
        const s = try Schedule.init(.{ .elems = n, .elem = .bf16, .world = w, .chunk_bytes = 256, .slots = 5 });
        try std.testing.expectEqual(5 * @as(u64, w) * @min(256, 2 * n), s.stagingBytes());
        try std.testing.expectEqual(2 * n, s.tensorBytes());
    };
}

test "tp schedule: bad worlds, alignments, chunk sizes and slot counts are refused" {
    const ok = schedule.Config{ .elems = 100, .world = 4, .chunk_bytes = 128 };
    for ([_]u8{ 0, 1, 3, 5, 6, 7, 9, 16 }) |w| {
        var c = ok;
        c.world = w;
        try std.testing.expectError(error.InvalidWorld, Schedule.init(c));
    }
    for ([_]u32{ 0, 2, 3, 48, 8192 }) |a| {
        var c = ok;
        c.align_bytes = a;
        try std.testing.expectError(error.InvalidAlign, Schedule.init(c));
    }
    for ([_]u64{ 0, 32, 100, 130 }) |cb| {
        var c = ok;
        c.chunk_bytes = cb;
        try std.testing.expectError(error.InvalidChunk, Schedule.init(c));
    }
    var c = ok;
    c.slots = 2;
    try std.testing.expectError(error.TooFewSlots, Schedule.init(c));
    c = ok;
    c.elems = std.math.maxInt(u64);
    try std.testing.expectError(error.TooLarge, Schedule.init(c));
}
