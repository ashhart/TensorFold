const std = @import("std");
const d = @import("decode_depth.zig");
const p = @import("attention_plan.zig");
const t = std.testing;

test "wide global prompts never borrow other rows' slots or change decode selection" {
    const l = p.Layer.global(131072);
    const req = d.Request{ .decode = false, .original = true, .segments = 1 };
    for ([_]u32{ 513, 1023, 1024 }) |n| {
        for ([_]u32{ 1023, 1024, 1025, 16383, 16384, 16385, 32767, 32768, 32769, 65535, 65536, 65537 }) |live| {
            const r = p.Rows{ .rows = n, .last_pos = live - 1 };
            const chunks = (live + 16383) / 16384;
            const selected = d.selectPrompt(req, true, true, r, l, chunks, 64);
            try t.expect(d.selectServed(req, r, l, chunks, 64) == null);
            try t.expect(d.selectPrompt(req, true, true, r, l, chunks, chunks * 16 - 1) == null);
            if (live > 65536 or live < n) {
                try t.expect(selected == null);
                continue;
            }
            const got = selected.?;
            try t.expectEqual(chunks * 16, got.raw_stride);
            try t.expectEqual([3]u32{ if (n == 513) 13 else 24, 8, (live + 1023) / 1024 }, got.raw_grid);
            try t.expectEqual([3]u32{ n * 24, 1, 1 }, got.fold_grid);
        }
    }
    const rows = p.Rows{ .rows = 1024, .last_pos = 4095 };
    try t.expect(d.selectPrompt(req, false, true, rows, l, 1, 64) == null);
    try t.expect(d.selectPrompt(req, true, false, rows, l, 1, 64) == null);
    try t.expect(d.selectPrompt(req, true, true, rows, p.Layer.sliding(1024, 1024), 1, 64) == null);
    for ([_]u32{ 1, 16, 256, 512, 1025 }) |n|
        try t.expect(d.selectPrompt(req, true, true, .{ .rows = n, .last_pos = 4095 }, l, 1, 64) == null);
    for ([_]d.Request{
        .{ .decode = true, .original = true, .segments = 1 },
        .{ .decode = false, .original = false, .segments = 1 },
        .{ .decode = false, .original = true, .segments = 2 },
        .{ .decode = false, .original = true, .segments = 1, .pending_rows = 1 },
    }) |other| try t.expect(d.selectPrompt(other, true, true, rows, l, 1, 64) == null);
}

test "depth decode admits one-row global raw states from 1K through the allocated limit" {
    const l = p.Layer.global(65536);
    try t.expect(d.select(.{ .rows = 1, .last_pos = 1022 }, l, 1, 64) == null);
    for ([_]u32{ 1023, 1024, 2047, 4095, 7167, 8190, 8191, 8192, 16383, 16384, 32767, 65535 }) |pos| {
        const stride = p.slotsFor(l, @as(usize, pos) + 1);
        try t.expect(d.select(.{ .rows = 1, .last_pos = pos }, l, stride, 64) != null);
        const got = d.select(.{ .rows = 1, .last_pos = pos }, l, stride, 64).?;
        try t.expectEqual([3]u32{ 1, 8, pos / 1024 + 1 }, got.raw_grid);
        try t.expectEqual([3]u32{ 24, 1, 1 }, got.fold_grid);
        try t.expectEqual(stride * 16, got.raw_stride);
        try t.expectEqual(pos + 1, got.live_keys);
        try t.expect(got.raw_stride <= 64 and got.active_subs <= got.raw_stride);
    }
}

test "short depth replaces the served prompt route and keeps wider verification windows on their old paths" {
    const l = p.Layer.global(65536);
    const request = d.Request{ .decode = false, .pending_rows = 1, .original = true, .segments = 1 };
    for ([_]u32{ 1024, 2048, 4096, 7168 }) |keys| {
        const rows = p.Rows{ .rows = 1, .last_pos = keys - 1 };
        const old = try p.attend(rows, l, 1, 0);
        try t.expectEqual(p.Path.prompt, old.path);
        try t.expectEqual([3]u32{ 1, 8, 1 }, old.grid);
        try t.expect(d.selectServed(request, rows, l, 1, 64) != null);
        const launch = d.selectServed(request, rows, l, 1, 64).?;
        try t.expectEqual([3]u32{ 1, 8, keys / 1024 }, launch.raw_grid);
        try t.expectEqual(@as(u32, 1), launch.original_chunks);
    }
    for ([_]u32{ 2, 4, 8, 16 }) |rows| {
        const verify = d.Request{ .decode = false, .pending_rows = rows, .original = true, .segments = 1 };
        try t.expect(d.selectServed(verify, .{ .rows = rows, .last_pos = 2047 }, l, 1, 64) == null);
    }
}

test "depth decode refuses insufficient storage and leaves every other route unchanged" {
    const r = p.Rows{ .rows = 1, .last_pos = 16384 };
    const l = p.Layer.global(131072);
    try t.expect(d.select(r, l, 2, 31) == null);
    try t.expect(d.select(r, l, 1, 64) == null);
    try t.expect(d.select(.{ .rows = 1, .last_pos = 65536 }, l, 5, 64) == null);
    try t.expect(d.select(.{ .rows = 2, .last_pos = 16384 }, l, 2, 64) == null);
    try t.expect(d.select(.{ .rows = 1, .last_pos = 16384, .streams = 2 }, l, 2, 64) == null);
    try t.expect(d.select(.{ .rows = 1, .heads = 12, .kv_heads = 4, .last_pos = 16384 }, l, 2, 64) == null);
    try t.expect(d.select(r, p.Layer.sliding(1024, 1), 5, 64) == null);
}

test "depth decode borrows the row partial pool through the served context ceiling" {
    const l = p.Layer.global(1048576);
    const request = d.Request{ .decode = false, .pending_rows = 1, .original = true, .segments = 1 };
    for ([_]u32{ 65536, 65537, 131072, 1048576 }) |keys| {
        const stride = p.slotsFor(l, keys);
        const rows = p.Rows{ .rows = 1, .last_pos = keys - 1 };
        try t.expect(d.selectServed(request, rows, l, stride, 32 * 64) != null);
        const got = d.selectServed(request, rows, l, stride, 32 * 64).?;
        try t.expectEqual(stride * 16, got.raw_stride);
        try t.expectEqual((keys - 1) / 1024 + 1, got.active_subs);
        try t.expectEqual(keys, got.live_keys);
        try t.expectEqual([3]u32{ 1, 8, got.active_subs }, got.raw_grid);
        var visited: u32 = 0;
        for (0..got.original_chunks) |chunk_| {
            const chunk: u32 = @intCast(chunk_);
            const last: u32 = @min(@as(u32, 15), (keys - 1 - chunk * 16384) / 1024);
            for (0..last + 1) |sub| {
                try t.expectEqual(visited * 1024, chunk * 16384 + @as(u32, @intCast(sub)) * 1024);
                visited += 1;
            }
            try t.expect(chunk < (chunk + 1) * 16);
        }
        try t.expectEqual(got.active_subs, visited);
    }
    try t.expect(d.select(.{ .rows = 1, .last_pos = 1048576 }, l, 65, 2048) == null);
    try t.expect(d.select(.{ .rows = 1, .last_pos = 65536 }, l, 5, 79) == null);
}

test "depth capacity rounds by original chunks and never exceeds the allocated scratch" {
    for ([_]struct { keys: usize, raw: u32 }{
        .{ .keys = 65536, .raw = 64 },   .{ .keys = 65537, .raw = 80 },
        .{ .keys = 131072, .raw = 128 }, .{ .keys = 1048576, .raw = 1024 },
    }) |case| {
        try t.expectEqual(case.raw, d.capacity(case.keys, 2048));
        try t.expectEqual(@min(case.raw, 64), d.capacity(case.keys, 64));
    }
    try t.expectEqual(@as(u32, 0), d.capacity(0, 2048));
    try t.expectEqual(@as(u32, 0), d.capacity(1048577, 2048));
}

test "depth raw tiles match main's subchunk boundaries and in-place folds cannot overwrite unread states" {
    for (0..65536) |pos_| {
        const pos: u32 = @intCast(pos_);
        const stride = pos / p.global_chunk + 1;
        const got = d.geometry(pos, stride, 64).?;
        var visited: u32 = 0;
        for (0..got.original_chunks) |c_| {
            const c: u32 = @intCast(c_);
            const last: u32 = @min(@as(u32, 15), (pos - c * p.global_chunk) / 1024);
            for (0..last + 1) |u_| {
                const u: u32 = @intCast(u_);
                try t.expectEqual(visited * 1024, c * p.global_chunk + u * 1024);
                try t.expect(c <= c * 16 + u);
                visited += 1;
            }
            try t.expect(c < (c + 1) * 16);
        }
        try t.expectEqual(got.active_subs, visited);
    }
}
