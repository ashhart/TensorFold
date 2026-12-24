//! Semi-AR draft ring window: the admitted width and sink, their bytes, and the rows a walk reads at a frontier.
const std = @import("std");
const t = std.testing;
const ring = @import("semiar_ring.zig");
const c = @import("../semiar_config.zig");

test "Semi-AR ring: the BF16 window unless asked, and then only a known width with a full sink or none inside the window" {
    const stock = try ring.Layout.init(0, 0);
    try t.expectEqual(@as(u32, c.window_size), stock.window());
    try t.expect(!stock.quantized());
    try t.expectEqual(@as(usize, 0), stock.sinkRows(131072));
    for (ring.widths) |w| {
        const plain = try ring.Layout.init(w, 0);
        try t.expect(plain.quantized());
        try t.expectEqual(w, plain.window());
        if (w == c.window_size) {
            try t.expectError(error.SemiARRingWindowTooWide, ring.Layout.init(w, 64));
        } else {
            try t.expectEqual(@as(u32, 64), (try ring.Layout.init(w, 64)).sink);
        }
    }
    try t.expectError(error.SemiARRingSinkNeedsWindow, ring.Layout.init(0, 64));
    for ([_]u32{ 1, 64, 127, 129, 1000, 2047, 2049, 4096 }) |w| try t.expectError(error.SemiARRingUnsupportedWidth, ring.Layout.init(w, 0));
    for ([_]u32{ 1, 32, 63, 65, 128, 2048 }) |s| try t.expectError(error.SemiARRingUnsupportedSink, ring.Layout.init(1024, s));
    try t.expectError(error.SemiARRingUnsupportedWidth, ring.Layout.init(4096, 128));
}

test "Semi-AR ring: 1024+64 stores 11.489280 MB of FP8 planes where the BF16 window holds 41.943040 MB, 2048+0 21.626880 MB" {
    const stock = try ring.Layout.init(0, 0);
    try t.expectEqual(@as(usize, 41_943_040), stock.contextBytes(2048));
    try t.expectEqual(@as(usize, 20_971_520), stock.contextBytes(1024));
    try t.expectEqual(@as(usize, 20_480), ring.Layout.bf16Bytes(1));
    try t.expectEqual(stock.contextBytes(2048), ring.Layout.bf16Bytes(1) * 2048);
    try t.expectEqual(@as(usize, 2_112), ring.row_bytes);
    const narrow = try ring.Layout.init(1024, 64);
    try t.expectEqual(@as(usize, 11_489_280), narrow.planeBytes());
    try t.expectEqual(@as(usize, 11_489_280), narrow.contextBytes(1));
    try t.expectEqual(narrow.contextBytes(1), narrow.contextBytes(131072));
    const full = try ring.Layout.init(2048, 0);
    try t.expectEqual(@as(usize, 21_626_880), full.planeBytes());
    for (ring.widths) |w| for ([_]u32{ 0, 64 }) |s| {
        const l = ring.Layout.init(w, s) catch continue;
        try t.expectEqual((@as(usize, w) + @as(usize, s)) * c.layers_n * ring.row_bytes, l.planeBytes());
        try t.expect(l.planeBytes() < stock.contextBytes(2048));
    };
}

test "Semi-AR ring: a walk reads each committed position once, the sink rows outside the body, at every frontier" {
    for (ring.widths) |w| for ([_]u32{ 0, 64 }) |s| {
        const l = ring.Layout.init(w, s) catch continue;
        const full = @as(usize, l.window()) + s;
        for (0..600) |frontier| try covered(l, frontier, full);
        for ([_]usize{ 1087, 1088, 1089, 4096, 65535, 131072 }) |frontier| try covered(l, frontier, full);
        try t.expectEqual(full, l.contextRows(131072));
        try t.expectEqual(l.window(), l.bodyRows(131072));
    };
    try t.expectEqual(@as(usize, 22), (try ring.Layout.init(128, 64)).sinkRows(150));
    try t.expectEqual(@as(usize, 0), (try ring.Layout.init(256, 64)).sinkRows(150));
    try t.expectEqual(@as(usize, 44), (try ring.Layout.init(256, 64)).sinkRows(300));
    try t.expectEqual(@as(usize, 38), (try ring.Layout.init(512, 64)).sinkRows(550));
    try t.expectEqual(@as(usize, 64), (try ring.Layout.init(128, 64)).sinkRows(131072));
    try t.expectEqual(@as(usize, 0), (try ring.Layout.init(128, 64)).sinkRows(0));
}

/// Every row of the walk is a committed position, no two share one, and together they are the newest `full` or fewer.
fn covered(l: ring.Layout, frontier: usize, full: usize) !void {
    const total = l.contextRows(frontier);
    try t.expectEqual(@min(frontier, full), total);
    try t.expectEqual(l.bodyRows(frontier) + l.sinkRows(frontier), total);
    var seen = std.StaticBitSet(1 << 17).empty;
    for (0..total) |row| {
        const position = l.position(row, frontier);
        try t.expect(position < frontier);
        try t.expect(!seen.isSet(position));
        seen.set(position);
    }
    // Until the walk is full every committed position is live, and the sink only names positions outside the body.
    if (total == frontier) for (0..frontier) |position| try t.expect(seen.isSet(position));
    const sink = l.sinkRows(frontier);
    for (0..sink) |row| {
        try t.expectEqual(row, l.position(row, frontier));
        try t.expect(row < frontier - l.bodyRows(frontier));
    }
    // The body's slots are distinct, and below the width every position is its own slot.
    var slots = std.StaticBitSet(2048).empty;
    for (0..l.bodyRows(frontier)) |row| {
        const position = l.position(sink + row, frontier);
        try t.expectEqual(frontier - l.bodyRows(frontier) + row, position);
        try t.expect(!slots.isSet(l.slot(position)));
        slots.set(l.slot(position));
        if (frontier <= l.window()) try t.expectEqual(position, l.slot(position));
    }
}

test "Semi-AR ring: a sink row's key is rotated at its compressed slot, which is its own position until the sink fills" {
    for (ring.widths) |w| {
        const l = ring.Layout.init(w, 64) catch continue;
        const full: usize = @as(usize, w) + 64;
        for ([_]usize{ 0, 1, 63, 64, 65, w - 1, w, w + 1, w + 63, w + 64, w + 65, 2 * w + 64, 3 * w, 4096, 131072 }) |frontier| {
            const body = l.bodyRows(frontier);
            const sink = l.sinkRows(frontier);
            try t.expectEqual(@min(frontier -| body, 64), sink);
            try t.expect(body + sink <= frontier);
            if (frontier <= @as(usize, w)) try t.expectEqual(@as(usize, 0), sink);
            for (0..sink) |row| {
                try t.expectEqual(frontier - (body + sink) + row, l.sinkRotation(row, frontier));
                // The walk reads the sink contiguously behind the body: its own rows until full, then the window's age.
                if (frontier <= full) {
                    try t.expectEqual(row, l.sinkRotation(row, frontier));
                } else {
                    try t.expectEqual(frontier - full + row, l.sinkRotation(row, frontier));
                }
            }
            // A position joins the sink's rows once it leaves the body: the two never name one position twice.
            for (0..@min(64, frontier)) |position| try t.expectEqual(@as(usize, w) + position < frontier, position < sink);
        }
    }
}

test "Semi-AR ring: a commit writes each body slot once per turn and the sink rows only at the start, each once" {
    for (ring.widths) |w| for ([_]u32{ 0, 64 }) |s| {
        const l = ring.Layout.init(w, s) catch continue;
        var occupant: [2048]usize = @splat(std.math.maxInt(usize));
        var entered: [4096]usize = @splat(0);
        for (0..4096) |position| {
            const slot = l.slot(position);
            if (occupant[slot] != std.math.maxInt(usize)) try t.expectEqual(position - @as(usize, l.window()), occupant[slot]);
            occupant[slot] = position;
            try t.expectEqual(s != 0 and position < 64, l.entersSink(position));
            if (l.entersSink(position)) entered[position] += 1;
        }
        for (entered, 0..) |times, position| try t.expectEqual(@intFromBool(s != 0 and position < 64), times);
        if (s != 0) for (0..64) |row| try t.expect(l.entersSink(row));
    };
}
