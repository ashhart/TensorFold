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
        try t.expectEqual(@as(usize, 6), rec.uploads);
        rec.uploads = 0;
        rec.executed = .{};
        try f.model.forwardChains(&f.kernels, s, &chains, 0, 4, true);
        try compare(&want);
        try t.expectEqual(@as(usize, 6), rec.uploads);
        try t.expectEqualDeep(metadata, rec.upload_words);
        try t.expectEqual(step + 1, rec.began);
        try t.expectEqual(@as(usize, 1), rec.live);
    }
}

test "Inkling conv table: streams on reordered sparse slots, each segment and its own history, one launch a site" {
    rec.reset();
    var d = rec.driver();
    const s: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(1) };
    var f: fixture.Fixture = undefined;
    try f.init(&d);
    defer f.deinit();
    defer s.synchronize() catch unreachable;
    const tokens = [_]u32{ 1, 2, 3, 4, 5, 6 };
    const chains = [_]round.Chain{
        .{ .slot = 9, .p0 = 2047, .tokens = tokens[0..1] },
        .{ .slot = 2, .p0 = 8191, .tokens = tokens[1..4] },
        .{ .slot = 5, .p0 = 100, .tokens = tokens[4..6] },
    };
    rec.uploads = 0;
    rec.convs = 0;
    rec.conv_table = @splat(0xa5);
    try round.forward(&f.model, &f.kernels, s, &chains, 0, 6, true); // direct: the recorder sees each launch
    try t.expectEqual(@as(usize, 6), rec.uploads);
    const max_slots = 16;
    var row0: i32 = 0;
    for (0..max_slots) |i| {
        const seg = std.mem.bytesToValue([4]i32, rec.conv_table[i * 16 ..][0..16]);
        const hist = std.mem.readInt(u64, rec.conv_table[max_slots * 16 + i * 8 ..][0..8], .little);
        if (i >= chains.len) {
            try t.expectEqual([4]i32{ 0, 0, 0, 0 }, seg);
            try t.expectEqual(@as(u64, 0), hist);
            continue;
        }
        const n: i32 = @intCast(chains[i].tokens.len);
        try t.expectEqual([4]i32{ row0, n, @intCast(chains[i].slot), 0 }, seg);
        try t.expectEqual(f.model.slots[chains[i].slot].hist.ptr, hist);
        row0 += n;
    }

    f.model.slot = 0;
    var sites: std.ArrayList(u64) = .empty; // every (visit, site)'s offset into a slot's history, as histOf gives it
    defer sites.deinit(t.allocator);
    for (0..f.model.w.p.n_visits) |v| for (0..4) |site| {
        try sites.append(t.allocator, f.model.histOf(@intCast(v), site) - f.model.slots[0].hist.ptr);
    };
    try t.expectEqual(sites.items.len, rec.convs);
    var used = try t.allocator.alloc(bool, sites.items.len);
    defer t.allocator.free(used);
    @memset(used, false);
    var zero_site = false;
    var later_site = false;
    for (rec.conv_args[0..rec.convs], rec.conv_grid_y[0..rec.convs]) |a, gy| {
        try t.expectEqual(@as(c_uint, chains.len), gy);
        try t.expectEqual(f.model.s.conv_segs, a.segs);
        try t.expectEqual(f.model.s.conv_segs + max_slots * 16, a.hists);
        try t.expectEqual(@as(i64, @intCast(f.model.stride() / 4)), a.state_stride);
        try t.expectEqual(@as(i32, 3), a.rows);
        const at = std.mem.indexOfScalar(u64, sites.items, a.hist) orelse return error.ConvSiteOffsetUnknown;
        try t.expect(!used[at]); // each site once a forward, at its own offset
        used[at] = true;
        zero_site = zero_site or a.hist == 0;
        later_site = later_site or a.hist != 0;
    }
    for (used) |present| try t.expect(present);
    try t.expect(zero_site and later_site);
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

fn completeConvs(f: *fixture.Fixture, record: bool) !void {
    const visits = f.model.w.p.n_visits;
    if (rec.convs != visits * 4) return error.MissingConvSite;
    var seen: [48 * 4]bool = @splat(false);
    f.model.slot = 0;
    for (rec.conv_args[0..rec.convs]) |a| {
        var found = false;
        for (0..visits) |v| for (0..4) |site| {
            if (a.state != f.model.convOf(@intCast(v), site)) continue;
            const at = v * 4 + site;
            if (seen[at]) return error.DuplicateConvSite;
            seen[at] = true;
            found = true;
            const hist = if (record) f.model.histOf(@intCast(v), site) - f.model.slots[0].hist.ptr else 0;
            if (a.hist != hist or a.hists != (if (record) f.model.s.conv_segs + 16 * 16 else @as(u64, 0))) return error.StaleConvHistory;
        };
        if (!found) return error.UnknownConvSite;
    }
    for (seen[0 .. visits * 4]) |present| if (!present) return error.MissingConvSite;
}

test "Inkling decode graph replay covers every conv site and refreshed private history table" {
    for ([_]bool{ false, true }) |record| {
        rec.reset();
        var d = rec.driver();
        const s: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(1) };
        var f: fixture.Fixture = undefined;
        try f.init(&d);
        defer f.deinit();
        defer s.synchronize() catch unreachable;
        const tokens = [_]u32{ 1, 2, 3, 4, 5, 6 };
        var chains = [_]round.Chain{
            .{ .slot = 9, .p0 = 2047, .tokens = tokens[0..1] },
            .{ .slot = 2, .p0 = 8191, .tokens = tokens[1..4] },
            .{ .slot = 5, .p0 = 100, .tokens = tokens[4..6] },
        };
        for (0..3) |step| {
            chains[0].p0 += 1;
            f.model.slots[9].hist.ptr += 0x1000;
            rec.uploads = 0;
            rec.convs = 0;
            try f.model.forwardChains(&f.kernels, s, &chains, 0, 6, record);
            try completeConvs(&f, record);
            try t.expectEqual(step + 1, rec.launches);
            try t.expectEqual(step, rec.updates);
            for (chains, 0..) |chain, i| {
                const hp = std.mem.readInt(u64, rec.conv_table[16 * 16 + i * 8 ..][0..8], .little);
                try t.expectEqual(f.model.slots[chain.slot].hist.ptr, hp);
            }
            rec.convs -= 1;
            try t.expectError(error.MissingConvSite, completeConvs(&f, record));
            rec.convs += 1;
            rec.conv_args[0] = rec.conv_args[1];
            try t.expectError(error.DuplicateConvSite, completeConvs(&f, record));
        }
    }
}
