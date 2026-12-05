//! Real Mini launch bodies through the production cache/refresh wrappers and a recording CUDA driver.
const std = @import("std");
const cuda = @import("cuda");
const round = @import("loop_round.zig");
const fixture = @import("loop_graph_fixture.zig");
const rec = @import("loop_graph_recording.zig");
const t = std.testing;

fn direct(f: *fixture.Fixture, s: cuda.Stream, frame: *const round.Frame, record: bool) !rec.Trace {
    rec.executed = .{};
    try round.launches(&f.model, &f.kernels, s, frame, 0, frame.rows, record);
    return rec.executed;
}
fn compare(want: *const rec.Trace) !void {
    try t.expectEqual(want.n, rec.executed.n);
    try t.expectEqual(want.kernels, rec.executed.kernels);
    try t.expectEqualSlices([32]u8, want.words[0..want.n], rec.executed.words[0..rec.executed.n]);
}

test "Inkling decode graph records the real 48-visit round in direct order with every argument and copy" {
    const cases = [_][]const usize{ &.{1}, &.{ 1, 1, 1, 1 }, &.{4}, &.{ 1, 3, 2, 4 }, &.{ 16, 16, 16, 16 }, &.{ 16, 16, 16, 16, 16, 16, 16, 16 } };
    for (cases, 0..) |widths, ci| {
        rec.reset();
        var d = rec.driver();
        const s: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(1) };
        var f: fixture.Fixture = undefined;
        try f.init(&d);
        defer f.deinit();
        for ([_]usize{ 2047, 8191, 16383, 16384 }, 0..) |pos, step| {
            const frame = fixture.frame(widths, pos);
            const record = ci != 0;
            const want = try direct(&f, s, &frame, record);
            try t.expect(want.kernels > 1000 and want.n > want.kernels);
            if (step == 0) std.debug.print("Inkling recording: chains={d} rows={d} kernels={d} commands={d} key_bytes={d} wrapper_bytes={d}\n", .{ widths.len, frame.rows, want.kernels, want.n, @sizeOf(@import("loop_graphs.zig").Key), @sizeOf(cuda.graph_cache.CudaEngine.Held) });
            const before = rec.began;
            rec.executed = .{};
            if (step == 2) rec.replace = true;
            try round.runPrepared(&f.model, &f.kernels, s, &frame, 0, frame.rows, record);
            try compare(&want);
            try t.expectEqual(before + 1, rec.began);
            try t.expectEqual(@as(usize, 1), rec.live);
            try t.expectEqual(step + 1, rec.launches);
            try t.expectEqual(step, rec.updates);
            try t.expectEqual(@as(usize, 0), f.model.slot);
        }
    }
}

test "Inkling static graphs replay across positions and mark the newest rewind mode" {
    rec.reset();
    var d = rec.driver();
    const s: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(1) };
    var f: fixture.Fixture = undefined;
    try f.init(&d);
    defer f.deinit();
    f.model.graphs.static_replay = true;
    const widths: []const usize = &.{ 3, 5 };
    for ([_]usize{ 2047, 8191, 16383, 16384 }, 0..) |pos, step| {
        const frame = fixture.frame(widths, pos);
        const record = step != 2;
        const want = try direct(&f, s, &frame, record);
        for (frame.parts[0..frame.streams]) |part| f.model.recorded[part.slot] = !record;
        rec.executed = .{};
        try round.runPrepared(&f.model, &f.kernels, s, &frame, 0, frame.rows, record);
        try compare(&want);
        for (frame.parts[0..frame.streams]) |part| try t.expectEqual(record, f.model.recorded[part.slot]);
    }
    try t.expectEqual(@as(usize, 2), rec.began);
    try t.expectEqual(@as(usize, 0), rec.updates);
    try t.expectEqual(@as(usize, 4), rec.launches);
    const frame = fixture.frame(widths, 16385);
    f.model.s.logits += 0x1000;
    const want = try direct(&f, s, &frame, true);
    rec.executed = .{};
    try round.runPrepared(&f.model, &f.kernels, s, &frame, 0, frame.rows, true);
    try compare(&want);
    try t.expectEqual(@as(usize, 3), rec.began);
    f.model.s.hidden += 0x2000;
    const moved = try direct(&f, s, &frame, true);
    rec.executed = .{};
    try round.runPrepared(&f.model, &f.kernels, s, &frame, 0, frame.rows, true);
    try compare(&moved);
    try t.expectEqual(@as(usize, 4), rec.began);
    f.model.slots[frame.parts[0].slot].backup.ptr += 0x3000;
    const rewind = try direct(&f, s, &frame, true);
    rec.executed = .{};
    try round.runPrepared(&f.model, &f.kernels, s, &frame, 0, frame.rows, true);
    try compare(&rewind);
    try t.expectEqual(@as(usize, 5), rec.began);
}

test "Inkling static graphs retain the other lane's executable when alternating slots" {
    rec.reset();
    var d = rec.driver();
    const s: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(1) };
    var f: fixture.Fixture = undefined;
    try f.init(&d);
    defer f.deinit();
    f.model.graphs.static_replay = true;
    for ([_]usize{ 0, 1, 0, 1 }, 0..) |slot, step| {
        var frame = fixture.frame(&.{1}, 4096 + step);
        frame.parts[0].slot = slot;
        const want = try direct(&f, s, &frame, true);
        rec.executed = .{};
        try round.runPrepared(&f.model, &f.kernels, s, &frame, 0, 1, true);
        try compare(&want);
    }
    try t.expectEqual(@as(usize, 2), rec.began);
    try t.expectEqual(@as(usize, 4), rec.launches);
}

test "Inkling decode graph refresh keeps live cache pointers and target tap copies current" {
    rec.reset();
    var d = rec.driver();
    const s: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(1) };
    var f: fixture.Fixture = undefined;
    try f.init(&d);
    defer f.deinit();
    for (0..3) |i| {
        f.model.caches.ptr += 0x1000;
        if (i == 2) f.enableDSpark();
        f.model.taps = if (i == 0) 0 else 0x300000000;
        const frame = fixture.frame(&.{ 1, 3, 2, 4 }, 2000 + i);
        const want = try direct(&f, s, &frame, true);
        rec.executed = .{};
        try round.runPrepared(&f.model, &f.kernels, s, &frame, 0, frame.rows, true);
        try compare(&want);
        try t.expectEqual(@as(usize, 1), rec.live);
    }
    f.model.graphs.drop();
    try t.expectEqual(@as(usize, 0), rec.live);
}

test "Inkling decode graph capture and refresh refusals execute the complete direct body once" {
    for ([_]bool{ false, true }) |hit| {
        rec.reset();
        var d = rec.driver();
        const s: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(1) };
        var f: fixture.Fixture = undefined;
        try f.init(&d);
        defer f.deinit();
        const frame = fixture.frame(&.{ 1, 1, 1, 1 }, 4095);
        if (hit) try round.runPrepared(&f.model, &f.kernels, s, &frame, 0, frame.rows, true);
        const want = try direct(&f, s, &frame, true);
        rec.refuse = true;
        rec.executed = .{};
        try round.runPrepared(&f.model, &f.kernels, s, &frame, 0, frame.rows, true);
        try compare(&want);
        try t.expectEqual(@as(usize, 0), rec.live);
        const attempts = rec.began;
        rec.refuse = false;
        rec.executed = .{};
        try round.runPrepared(&f.model, &f.kernels, s, &frame, 0, frame.rows, true);
        try compare(&want);
        try t.expectEqual(attempts, rec.began);
    }
}

test "Inkling decode graph native entry stages current tokens and metadata outside capture" {
    rec.reset();
    var d = rec.driver();
    const s: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(1) };
    var f: fixture.Fixture = undefined;
    try f.init(&d);
    defer f.deinit();
    defer s.synchronize() catch unreachable;
    var tokens = [_]u32{ 1, 2, 3, 4 };
    var chains = [_]round.Chain{
        .{ .slot = 0, .p0 = 2047, .tokens = tokens[0..1] },
        .{ .slot = 2, .p0 = 8191, .tokens = tokens[1..4] },
    };
    for (0..3) |step| {
        tokens[0] += 1;
        chains[0].p0 += 1;
        rec.uploads = 0;
        rec.executed = .{};
        try round.forward(&f.model, &f.kernels, s, &chains, 0, 4, true);
        const want = rec.executed;
        const metadata = rec.upload_words;
        try t.expectEqual(@as(usize, 5), rec.uploads);
        rec.uploads = 0;
        rec.executed = .{};
        try f.model.forwardChains(&f.kernels, s, &chains, 0, 4, true);
        try compare(&want);
        try t.expectEqual(@as(usize, 5), rec.uploads);
        try t.expectEqualDeep(metadata, rec.upload_words);
        try t.expectEqual(step + 1, rec.began);
        try t.expectEqual(@as(usize, 1), rec.live);
    }
}

test "Inkling decode graph retains at most eight shapes and destroys them on drop" {
    rec.reset();
    var d = rec.driver();
    const s: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(1) };
    var f: fixture.Fixture = undefined;
    try f.init(&d);
    defer f.deinit();
    for (1..12) |rows| {
        const frame = fixture.frame(&.{rows}, 2048);
        try round.runPrepared(&f.model, &f.kernels, s, &frame, 0, rows, true);
        try t.expectEqual(@min(rows, 8), rec.live);
    }
    f.model.graphs.drop();
    try t.expectEqual(@as(usize, 0), rec.live);
}

test "Inkling decode graph unsupported shapes and disabled cache retain the exact direct body" {
    rec.reset();
    var d = rec.driver();
    const s: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(1) };
    var f: fixture.Fixture = undefined;
    try f.init(&d);
    defer f.deinit();
    const frame = fixture.frame(&.{17}, 2000);
    rec.executed = .{};
    try round.launches(&f.model, &f.kernels, s, &frame, 16, 1, false);
    const want = rec.executed;
    rec.executed = .{};
    try round.runPrepared(&f.model, &f.kernels, s, &frame, 16, 1, false);
    try compare(&want);
    try t.expectEqual(@as(usize, 0), rec.began);
    f.model.graphs.off = true;
    const small = fixture.frame(&.{1}, 2000);
    const expected = try direct(&f, s, &small, false);
    rec.executed = .{};
    try round.runPrepared(&f.model, &f.kernels, s, &small, 0, 1, false);
    try compare(&expected);
    try t.expectEqual(@as(usize, 0), rec.began);
}

test "Inkling decode graph argument witness rejects stale driver updates after a live output change" {
    rec.reset();
    var d = rec.driver();
    const s: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(1) };
    var f: fixture.Fixture = undefined;
    try f.init(&d);
    defer f.deinit();
    const first = fixture.frame(&.{1}, 2047);
    try round.runPrepared(&f.model, &f.kernels, s, &first, 0, 1, false);
    const next = fixture.frame(&.{1}, 16384);
    f.model.s.logits += 0x1000;
    const want = try direct(&f, s, &next, false);
    rec.stale = true;
    rec.executed = .{};
    try round.runPrepared(&f.model, &f.kernels, s, &next, 0, 1, false);
    try t.expectEqual(want.n, rec.executed.n);
    try t.expect(!std.mem.eql([32]u8, want.words[0..want.n], rec.executed.words[0..rec.executed.n]));
    rec.stale = false;
    rec.executed = .{};
    try round.runPrepared(&f.model, &f.kernels, s, &next, 0, 1, false);
    try compare(&want);
}

test "Inkling decode graph eviction waits for the stream before it frees the oldest graph" {
    rec.reset();
    var d = rec.driver();
    const s: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(1) };
    var f: fixture.Fixture = undefined;
    try f.init(&d);
    defer f.deinit();
    for (1..12) |rows| { // shapes nine to eleven each evict the oldest right after the last round's launch
        const frame = fixture.frame(&.{rows}, 2048);
        try round.runPrepared(&f.model, &f.kernels, s, &frame, 0, rows, true);
        try t.expect(rec.pending);
    }
    try t.expectEqual(@as(usize, 0), rec.unordered);
}

/// A sub-allocator's free is host bookkeeping: the span is reusable at once, so it must follow every pending launch.
const Taps = struct {
    var frees: usize = 0;
    var next: u64 = 0x500000000;
    fn alloc(_: *anyopaque, len: usize) ?u64 {
        const p = next;
        next += std.mem.alignForward(u64, len, 512);
        return p;
    }
    fn free(_: *anyopaque, _: u64) bool {
        rec.freeing();
        frees += 1;
        return true;
    }
};

test "Inkling decode graph tap clears wait for every pending launch before they free the tap buffers" {
    rec.reset();
    var d = rec.driver();
    const s: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(1) };
    var f: fixture.Fixture = undefined;
    try f.init(&d);
    defer f.deinit();
    f.enableDSpark();
    var ctx: u8 = 0;
    const before = cuda.memory.currentHook();
    cuda.memory.setHook(.{ .ctx = &ctx, .alloc = Taps.alloc, .free = Taps.free });
    defer cuda.memory.setHook(before);
    Taps.frees = 0;
    try f.model.prepareTaps();
    const frame = fixture.frame(&.{1}, 2048);
    try round.runPrepared(&f.model, &f.kernels, s, &frame, 0, 1, true); // its launches read the tap buffer
    try t.expect(rec.pending and rec.live == 1);
    f.model.clearTaps(); // a drafter's close
    try t.expect(Taps.frees == 1 and rec.live == 0 and f.model.taps_buf == null);
    try t.expectEqual(@as(usize, 0), rec.unordered);
    f.model.dflash2_active = true;
    try f.model.prepareDFlashTaps();
    try round.runPrepared(&f.model, &f.kernels, s, &frame, 0, 1, true);
    try t.expect(rec.pending and rec.live == 1);
    f.model.clearDFlashTaps();
    try t.expect(Taps.frees == 2 and rec.live == 0 and f.model.dflash2_taps_buf == null);
    try t.expectEqual(@as(usize, 0), rec.unordered);
}
