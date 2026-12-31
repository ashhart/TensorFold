const std = @import("std");
const d = @import("decode_depth.zig");
const p = @import("attention_plan.zig");
const t = std.testing;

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

test "short depth replaces the served prompt route but a wider window needs its own slot budget" {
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

test "straight depth verification uses disjoint slots and exact per-row prefixes across raw and original boundaries" {
    const l = p.Layer.global(131072);
    for (2..17) |width| {
        const n: u32 = @intCast(width);
        for ([_]u32{ 1024, 2048, 4096, 5120, 8192, 16384, 32768, 49152, 65536 }) |edge| {
            for ([_]u32{ edge - n - 1, edge - n, edge - n + 1, edge - n / 2, edge - 1, edge, edge + 1 }) |first| {
                const live = first + n;
                const r = p.Rows{ .rows = n, .last_pos = live - 1 };
                const chunks = (live + 16383) / 16384;
                const stride = 16 * chunks;
                const slots = 24 * n * stride;
                var req = d.Request{ .decode = false, .pending_rows = n, .original = true, .segments = 1, .verify_slots = slots };
                const plan = d.selectServed(req, r, l, chunks, stride);
                if (first < 2048 or first > 65536) {
                    try t.expect(plan == null);
                    continue;
                }
                const launch = plan.?;
                try t.expectEqual([3]u32{ 1, 8, (live + 1023) / 1024 }, launch.raw_grid);
                try t.expectEqual([3]u32{ 24 * n, 1, 1 }, launch.fold_grid);
                try t.expectEqual(stride, launch.raw_stride);
                try t.expectEqual(chunks, launch.original_chunks);
                try t.expect(slots <= 32 * 24 * 64);
                var seen: [24 * 16 * 80]bool = @splat(false);
                for (0..8) |kv| for (0..3 * width) |pair| {
                    const rh = (pair / 3) * 24 + kv * 3 + pair % 3;
                    for (0..launch.raw_grid[2]) |u| {
                        if (u * 1024 > first + pair / 3) break;
                        const at = rh * launch.raw_stride + u;
                        try t.expect(at < slots and !seen[at]);
                        seen[at] = true;
                    }
                };
                for (0..launch.fold_grid[0]) |rh| {
                    const keys = first + rh / 24 + 1;
                    var end: usize = 0;
                    for (0..stride) |u| {
                        try t.expectEqual(u * 1024 < keys, seen[rh * stride + u]);
                        if (seen[rh * stride + u]) {
                            try t.expectEqual(end, u * 1024);
                            end = @min(keys, end + 1024);
                        }
                    }
                    try t.expectEqual(keys, end);
                }
                try t.expect(d.selectServed(req, r, l, chunks, stride - 1) == null);
                req.verify_slots -= 1;
                try t.expect(d.selectServed(req, r, l, chunks, 1024) == null);
            }
        }
    }
}

test "a pooled stride alone cannot enable verify depth on an ineligible request" {
    const l = p.Layer.global(32768);
    const req = d.Request{ .decode = false, .pending_rows = 8, .original = true, .segments = 1, .verify_slots = 3072 };
    const r = p.Rows{ .rows = 8, .last_pos = 4103 };
    try t.expect(d.selectServed(req, r, l, 1, 15) == null);
    try t.expect(d.selectServed(req, r, l, 2, 32) == null);
    try t.expect(d.selectServed(req, r, p.Layer.sliding(1024, 8), 1, 16) == null);
    inline for (.{ "streams", "heads", "kv_heads", "prompt" }, .{ 2, 12, 4, true }) |field, value| {
        var bad = r;
        @field(bad, field) = value;
        try t.expect(d.selectServed(req, bad, l, 1, 16) == null);
    }
    inline for (.{ "decode", "pending_rows", "pending_rows", "original", "segments", "verify_slots" }, .{ true, null, 7, false, 2, 0 }) |field, value| {
        var bad = req;
        @field(bad, field) = value;
        try t.expect(d.selectServed(bad, r, l, 1, 16) == null);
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
