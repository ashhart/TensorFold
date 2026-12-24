//! Exercise the local row views against whole HCA lists and the physical rank's allocation sizes.
const std = @import("std");
const t = std.testing;
const rows = @import("hca_rows.zig");
const state = @import("state.zig");

fn checkChunk(store: state.Store, p0: usize, n: usize) !void {
    const width: usize = store.width();
    const tok = try t.allocator.alloc(i32, n * width);
    defer t.allocator.free(tok);
    const cnt = try t.allocator.alloc(i32, n);
    defer t.allocator.free(cnt);
    try store.lists(p0, n, width, tok, cnt);
    const a = try rows.plan(n, width, 0);
    const b = try rows.plan(n, width, 1);
    try t.expectEqualSlices(rows.Transfer, a.transfers(), b.transfers());
    if (n <= 8) {
        for ([_]rows.Plan{ a, b }) |p| {
            try t.expect(!p.local);
            try t.expectEqual(n, p.count);
            try t.expectEqual(@as(usize, 0), p.first);
            try t.expectEqualSlices(rows.Transfer, &.{
                .{ .kind = .z_f32, .bytes = n * 512 * 16 * 4 },
                .{ .kind = .projection_f32, .bytes = n * 4096 * 4 },
            }, p.transfers());
        }
        return;
    }
    try t.expect(a.local and b.local);
    const slot = (n + 1) / 2; // an odd chunk's first rank finishes one row more
    try t.expectEqual(slot, a.count);
    try t.expectEqual(slot, b.first);
    try t.expectEqual(n, b.first + b.count);
    try t.expectEqualSlices(rows.Transfer, &.{.{ .kind = .hidden_bf16, .bytes = slot * 8192 }}, a.transfers());
    for ([_]rows.Plan{ a, b }, 0..) |p, rank| {
        try p.validate(n, width, rank);
        const m = p.count;
        try t.expectEqual(slot, p.slot);
        try t.expectEqual(rank * slot, p.first);
        try t.expectEqual(rank * slot * 4096 * 2, p.x);
        try t.expectEqual(rank * slot * 1024 * 2, p.qrn);
        try t.expectEqual(m * 32 * 512 * 2, p.o[1]);
        try t.expectEqual(m * 512 * 16 * 4, p.z_stride);
        try t.expectEqual(m * 4096 * 4, p.wb_stride);
        for (0..m) |r| {
            const absolute = p0 + rank * slot + r;
            try t.expectEqual(absolute, p0 + p.pos / 4 + r);
            const at = p.tok / 4 + r * width;
            const used: usize = @intCast(cnt[p.cnt / 4 + r]);
            const win = @min(128, absolute + 1);
            try t.expectEqual(win + (absolute + 1) / 128, used);
            for (tok[at..][0..win], 0..) |id, j| {
                const index = (absolute + 1 - win + j) % store.windowRing();
                try t.expectEqual(@as(i32, @intCast(store.compressed() + index)), id);
            }
            for (tok[at + win .. at + used], 0..) |id, j| try t.expectEqual(@as(i32, @intCast(j)), id);
        }
    }
}

test "HCA rows: sequential chunks, wrapped windows, compression and page boundaries" {
    const store: state.Store = .{ .positions = 40960, .chunk = 2048 };
    var pos: usize = 0;
    for ([_]usize{ 2048, 2047, 2048, 1857, 1280, 1024, 832, 256, 10, 1023, 9, 1 }) |n| {
        try checkChunk(store, pos, n);
        pos += n;
    }
    for ([_]usize{ 127, 128, 129, 511, 512, 513, 2174, 2175, 2176, 6144, 38912 }) |start| {
        try checkChunk(store, start, 2048);
    }
    for (1..9) |n| try checkChunk(store, 511, n);
    try checkChunk(.{ .positions = 40960, .chunk = 1024 }, 1150, 1024);
}

test "HCA rows: prompt tails and decoder steps keep the full store width" {
    const store: state.Store = .{ .positions = 40960, .chunk = 2048 };
    for ([_]usize{ 8000, 32000 }) |total| {
        for ([_]usize{ 2048, 1024 }) |step| {
            const tail = total % step;
            try checkChunk(store, total - tail - step, step);
            try checkChunk(store, total - tail, tail);
        }
    }
    var at: usize = 0;
    for ([_]usize{ 127, 1, 1, 382, 1, 1, 2048, 1024, 2048, 9 }) |n| {
        try checkChunk(store, at, n);
        at += n;
    }
}

test "HCA rows: reject shifted row, alias, whole-batch stride and mismatched exchange" {
    const good = try rows.plan(2048, 448, 1);
    inline for (.{ "pos", "tok", "cnt", "qrn", "x" }) |name| {
        var p = good;
        @field(p, name) = 0;
        try t.expectError(error.InvalidRows, p.validate(2048, 448, 1));
    }
    var alias = good;
    alias.o[1] = alias.o[0];
    try t.expectError(error.InvalidRows, alias.validate(2048, 448, 1));
    inline for (.{ "z_stride", "wb_stride" }) |name| {
        var p = good;
        @field(p, name) *= 2;
        try t.expectError(error.InvalidRows, p.validate(2048, 448, 1));
    }
    const odd = try rows.plan(2001, 448, 1);
    inline for (.{ "first", "count", "slot" }) |name| {
        var p = odd;
        @field(p, name) = if (@field(odd, name) == 1000) 1001 else 1000;
        try t.expectError(error.InvalidRows, p.validate(2001, 448, 1));
    }
    var mismatch = good;
    mismatch.ops[0].bytes *= 2;
    try t.expectError(error.InvalidRows, mismatch.validate(2048, 448, 1));
    try t.expectError(error.InvalidRows, rows.plan(0, 448, 1));
    try t.expectError(error.InvalidRows, rows.plan(2048, 448, 2));
    const left = try rows.plan(2048, 448, 0);
    var asymmetric = good;
    asymmetric.local = false;
    try t.expectError(error.InvalidRows, asymmetric.validate(2048, 448, 1));
    try t.expect(left.transfers().len != asymmetric.transfers().len);
}
