//! Exercise the local row views against whole HCA lists and the physical rank's allocation sizes.
const std = @import("std");
const t = std.testing;
const rows = @import("hca_rows.zig");
const state = @import("state.zig");
const hca = @import("hca.zig");
const cuda_hca = @import("cuda_hca.zig");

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
    var wide = good;
    wide.wb_stride *= 2;
    try t.expectError(error.InvalidRows, wide.validate(2048, 448, 1));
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

fn vendorAttend(q: []const f64, kv: []const f64, sink: f64, scale: f64, out: []f64) void {
    const n = kv.len / hca.head_dim;
    var full: [520]f64 = undefined;
    const scores = full[0..n];
    for (scores, 0..) |*s, j| {
        var dot: f64 = 0;
        for (0..hca.head_dim) |d| dot += q[d] * kv[j * hca.head_dim + d];
        s.* = dot * scale;
    }
    const all = full[0 .. n + 1];
    all[n] = sink;
    var top = -std.math.inf(f64);
    for (all) |v| top = @max(top, v);
    var den: f64 = 0;
    for (all) |*v| {
        v.* = @exp(v.* - top);
        den += v.*;
    }
    @memset(out, 0);
    for (all[0..n], 0..) |w, j| for (out, 0..) |*o, d| {
        o.* += (w / den) * kv[j * hca.head_dim + d];
    };
}

fn independentKeys(p: u64) u64 {
    const win: u64 = @min(p + 1, hca.window);
    const blocks: u64 = if (p < 127) 0 else (p - 127) / 128 + 1;
    return win + blocks;
}

test "HCA rows: causal key lists at 31 32 33 511 512 513 keys, solo and packed, with f64 sink attention oracle" {
    const alloc = t.allocator;
    const store: state.Store = .{ .positions = 49280, .chunk = 2048 };
    const w = store.width();
    try t.expectEqual(@as(u32, 513), w);
    const targets = [_]u64{ 30, 31, 32, 49150, 49151, 49278, 49279 };
    const counts = [_]u64{ 31, 32, 33, 511, 512, 512, 513 };
    var list: [hca.window + 512]i32 = undefined;
    var q: [hca.head_dim]f64 = @splat(1.0);
    const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(hca.head_dim)));
    var got: [hca.head_dim]f64 = undefined;
    var want: [hca.head_dim]f64 = undefined;
    var work: [2 * 513 + 1 + @max(513, hca.head_dim)]f64 = undefined;

    for (targets, counts) |p, want_count| {
        const blocks: u64 = if (p < 127) 0 else (p - 127) / 128 + 1;
        const win: u64 = @min(p + 1, 128);
        try t.expectEqual(want_count, independentKeys(p));
        try t.expectEqual(want_count, hca.keys(p));
        try t.expectEqual(win + blocks, hca.keys(p));
        const ws = hca.windowStart(p);
        try t.expectEqual(win, p + 1 - ws);
        try t.expectEqual(blocks, hca.compressedRows(p));
        // Exact capacity works; one-short list is refused before writing.
        try t.expectEqual(@as(usize, @intCast(want_count)), try store.keys(p, list[0..@intCast(want_count)]));
        try t.expectError(error.ListShort, store.keys(p, list[0..@intCast(want_count - 1)]));
        try t.expectError(error.StoreFull, store.keys(store.positions, list[0..@intCast(want_count)]));
        const n = try store.keys(p, &list);
        for (list[0..@intCast(win)], 0..) |k, i| {
            try t.expectEqual(@as(i32, @intCast(store.compressed() + (ws + i) % store.windowRing())), k);
        }
        for (list[@intCast(win)..n], 0..) |k, j| try t.expectEqual(@as(i32, @intCast(j)), k);

        // Last key dominant; compare hca.attend to an independent f64 sink-once oracle.
        const kv = try alloc.alloc(f64, n * hca.head_dim);
        defer alloc.free(kv);
        for (list[0..n], 0..) |index, j| for (0..hca.head_dim) |d| {
            const raw: i64 = @rem(@as(i64, @intCast(index)) * 13 + @as(i64, @intCast(d)) * 7, 17) - 8;
            kv[j * hca.head_dim + d] = if (j + 1 == n) 0.5 else @as(f64, @floatFromInt(raw)) * 1e-4;
        };
        const sink: f64 = 1.25;
        hca.attend(&q, kv, sink, scale, hca.exact, work[0..], &got);
        vendorAttend(&q, kv, sink, scale, &want);
        for (got, want) |g, v| try t.expectApproxEqAbs(v, g, 1e-11 * (1 + @abs(v)));
        // The unique last key dominates; dropping it changes the result by orders of magnitude.
        try t.expect(@abs(got[0]) > 0.45 and @abs(want[0]) > 0.45);

        // A legal permutation of the same key/value rows gives the same attention answer.
        var perm: [513]i32 = undefined;
        for (0..n) |j| perm[j] = list[n - 1 - j];
        const kv_rev = try alloc.alloc(f64, n * hca.head_dim);
        defer alloc.free(kv_rev);
        for (perm[0..n], 0..) |index, j| for (0..hca.head_dim) |d| {
            const raw: i64 = @rem(@as(i64, @intCast(index)) * 13 + @as(i64, @intCast(d)) * 7, 17) - 8;
            kv_rev[j * hca.head_dim + d] = if (index == list[n - 1]) 0.5 else @as(f64, @floatFromInt(raw)) * 1e-4;
        };
        hca.attend(&q, kv_rev, sink, scale, hca.exact, work[0..], &got);
        vendorAttend(&q, kv_rev, sink, scale, &want);
        for (got, want) |g, v| try t.expectApproxEqAbs(v, g, 1e-11 * (1 + @abs(v)));
    }

    // Packed rows equal solo rows, poison is cleared in unused entries, and one-short buffers refuse.
    for ([_]struct { u64, usize }{
        .{ 30, 3 },
        .{ 49150, 4 },
        .{ 49278, 2 },
    }) |pack| {
        const p0 = pack[0];
        const n = pack[1];
        const tok = try alloc.alloc(i32, n * w);
        defer alloc.free(tok);
        const cnt = try alloc.alloc(i32, n);
        defer alloc.free(cnt);
        @memset(tok, -7);
        @memset(cnt, -7);
        try store.lists(p0, n, w, tok, cnt);
        for (0..n) |r| {
            const p = p0 + r;
            const used = try store.keys(p, &list);
            try t.expectEqual(@as(i32, @intCast(used)), cnt[r]);
            try t.expectEqualSlices(i32, list[0..used], tok[r * w ..][0..used]);
            for (tok[r * w + used ..][0 .. w - used]) |x| try t.expectEqual(@as(i32, 0), x);
        }
        @memset(tok, -7);
        @memset(cnt, -7);
        try t.expectError(error.ListShort, store.lists(p0, n, w, tok[0 .. n * w - 1], cnt));
        try t.expectError(error.ListShort, store.lists(p0, n, w, tok, cnt[0 .. n - 1]));
        try t.expectEqual(@as(i32, -7), tok[0]);
    }
}

test "HCA rows: narrow compressor widths return HcaShape and multi-chunk requests refuse single-chunk rowsWith" {
    const no = error.HcaShape;
    try t.expectError(no, hca.check(.{ .rows = 1, .ts = 2 * hca.head_dim - 2 }));
    try t.expectError(no, hca.check(.{ .rows = 1, .ts = 2 * hca.head_dim + 1 }));
    try t.expectError(no, hca.check(.{ .rows = 1, .os = hca.head_dim - 2 }));
    try t.expectError(no, hca.check(.{ .rows = 1, .os = hca.head_dim + 1 }));
    try hca.check(.{ .rows = 1, .ts = 2 * hca.head_dim, .os = hca.head_dim });
    try hca.attnCheck(.{ .rows = 2, .heads = 64, .w = 8320, .nch = 1 });
    try t.expectError(no, hca.attnCheck(.{ .rows = 2, .heads = 64, .w = 8320, .nch = 18 }));
    try t.expectError(no, hca.attnCheck(.{ .rows = 1, .heads = 0, .w = 1, .nch = 1 }));
    try t.expectError(no, hca.attnCheck(.{ .rows = 1, .heads = 1, .w = 0, .nch = 1 }));
    try t.expectError(no, hca.attnCheck(.{ .rows = 1, .heads = 1, .w = 1, .nch = 0 }));
    const fn_: @import("cuda").Function = undefined;
    const stream: @import("cuda").Stream = undefined;
    try t.expectError(no, cuda_hca.rowsWith(fn_, stream, 0, 0, 0, 0, 0, 0, .{ .rows = 1, .heads = 1, .w = 513, .nch = 2 }, 1));
    try t.expectError(no, cuda_hca.rowsWith(fn_, stream, 0, 0, 0, 0, 0, 0, .{ .rows = 1, .heads = 1, .w = 513, .nch = 0 }, 1));
}
