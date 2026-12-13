//! Flash Next gfx12 WMMA indexer: the keys + select pair against the one-kernel indexer it replaces, bit for bit.
const std = @import("std");
const qsa = @import("../launches/flashnext_qsa.zig");
const rig = @import("rig.zig");
const fx = @import("flashnext.zig");
const Rig = rig.Rig;
const gpa = rig.gpa;
const ptr = fx.ptr;

const heads = 4;
const dims = 128;
const ratio = 4;
const top = 512;
const key_stride = top * ratio + ratio;

/// What the blocks' scores look like: the selection's radix levels, tie rules and zero cut each need their own.
const Fill = enum { random, peaked, ties, zero, flat, crowd, few };

fn fill(t: *const Rig, rng: *rig.Rng, how: Fill, q: []f32, p: []u16) void {
    for (q) |*x| x.* = fx.rnd(t, rng.unit());
    for (p) |*x| x.* = t.bits(rng.unit());
    const blocks = p.len / dims;
    switch (how) {
        .random => {},
        // a few blocks along one direction over low noise, stronger toward the recent end, as a prompt's keys are
        .peaked => {
            var dir: [dims]f32 = undefined;
            for (&dir) |*x| x.* = @floatCast(rng.normal());
            for (q, 0..) |*x, i| x.* = fx.rnd(t, @floatCast(rng.normal() + 0.5 * dir[i % dims]));
            for (0..blocks) |b| {
                const hot = rng.next() % 32 == 0;
                const gain: f32 = if (hot) 0.5 + @as(f32, @floatFromInt(b)) / @as(f32, @floatFromInt(blocks)) else 0;
                for (0..dims) |d| p[b * dims + d] = t.bits(@as(f32, @floatCast(0.2 * rng.normal())) + gain * dir[d]);
            }
        },
        // few distinct products: many exactly equal scores, and every third block scores zero
        .ties => {
            for (q) |*x| x.* = @floatFromInt(@as(i32, @intCast(rng.next() % 3)) - 1);
            for (p) |*x| x.* = t.bits(@as(f32, @floatFromInt(@as(i32, @intCast(rng.next() % 5)) - 2)) * 0.5);
            for (0..blocks) |b| if (b % 3 == 0) @memset(p[b * dims ..][0..dims], t.bits(0));
        },
        // every head's product negative: all scores zero, the lowest ids kept
        .zero => {
            for (q) |*x| x.* = -@abs(x.*);
            for (p) |*x| x.* = t.bits(@abs(rng.unit()));
        },
        // one block repeated: one nonzero score a row
        .flat => for (1..blocks) |b| @memcpy(p[b * dims ..][0..dims], p[0..dims]),
        // near-equal blocks: the scores crowd one radix bin, with exact ties among them
        .crowd => for (1..blocks) |b| {
            @memcpy(p[b * dims ..][0..dims], p[0..dims]);
            for (0..rng.next() % 4) |_| p[b * dims + rng.next() % dims] +%= if (rng.next() & 1 == 0) 1 else 0xffff;
        },
        // fewer positive scores than kept blocks: the cut is zero and zero-score blocks fill by id
        .few => {
            for (q) |*x| x.* = @abs(x.*);
            for (0..blocks) |b| {
                const live = rng.next() % 40 == 0;
                for (p[b * dims ..][0..dims]) |*x| x.* = t.bits(if (live) @abs(rng.unit()) else 0);
            }
        },
    }
}

/// Runs both indexers over `ends.len` rows (fp32 and 16-bit Q) and expects the same ids, counts and flags.
fn check(t: *Rig, rng: *rig.Rng, how: Fill, ends: []const i32) !void {
    const rows = ends.len;
    const complete = try gpa.alloc(i32, rows);
    defer gpa.free(complete);
    var blocks: usize = 1;
    for (complete, ends) |*c, e| {
        c.* = @divFloor(e, ratio);
        blocks = @max(blocks, @as(usize, @intCast(c.*)));
    }
    const stride = qsa.idxScoreStride(&t.on, blocks);
    const hq = try gpa.alloc(f32, rows * heads * dims);
    defer gpa.free(hq);
    const hp = try gpa.alloc(u16, blocks * dims);
    defer gpa.free(hp);
    fill(t, rng, how, hq, hp);
    const hq16 = try gpa.alloc(u16, hq.len);
    defer gpa.free(hq16);
    for (hq, hq16) |x, *o| o.* = t.bits(x);

    var dq = try t.upload(hq);
    defer dq.free();
    var dq16 = try t.upload(hq16);
    defer dq16.free();
    var dp = try t.upload(hp);
    defer dp.free();
    var dc = try t.upload(complete);
    defer dc.free();
    var de = try t.upload(ends);
    defer de.free();
    var scores = try t.alloc(qsa.idxScratchBytes(&t.on, rows, stride));
    defer scores.free();
    var out: [2][3]@TypeOf(scores) = undefined;
    const sizes = [3]usize{ rows * key_stride * 4, rows * 4, rows * 4 };
    for (&out) |*o| for (o, sizes) |*b, n| {
        b.* = try t.alloc(n);
    };
    defer for (&out) |*o| for (o) |*b| b.free();

    for ([_]bool{ false, true }) |use16| {
        const q = if (use16) ptr(?*const anyopaque, dq16) else ptr(?*const anyopaque, dq);
        for (&out) |*o| for (o) |*b| try b.fill8(0x5a);
        try qsa.idxPrefillWmma12Fused(
            &t.on,
            q,
            ptr(?*const anyopaque, dp),
            ptr(?[*]const i32, dc),
            ptr(?[*]const i32, de),
            ptr(?[*]i32, out[0][0]),
            key_stride,
            ptr(?[*]i32, out[0][1]),
            ptr(?[*]i32, out[0][2]),
            t.kind(),
            @intCast(rows),
            top,
            ratio,
            use16,
            t.stream.handle,
        );
        try qsa.idxPrefillWmma12(
            &t.on,
            q,
            ptr(?*const anyopaque, dp),
            ptr(?[*]const i32, dc),
            ptr(?[*]const i32, de),
            ptr(?[*]i32, out[1][0]),
            key_stride,
            ptr(?[*]i32, out[1][1]),
            ptr(?[*]i32, out[1][2]),
            t.kind(),
            @intCast(rows),
            top,
            ratio,
            use16,
            ptr(?*anyopaque, scores),
            @intCast(stride),
            .expanded,
            t.stream.handle,
        );
        try t.stream.synchronize();
        for (out[0], out[1], [_][]const u8{ "ids", "counts", "flags" }) |want, got, what| {
            const w = try rig.download(i32, want);
            defer gpa.free(w);
            const g = try rig.download(i32, got);
            defer gpa.free(g);
            const at = std.mem.indexOfDiff(i32, w, g) orelse continue;
            const per: usize = if (w.len == rows) 1 else key_stride;
            std.debug.print("indexer {t} {s}: row {d} of {d} (end {d}) at {d}: fused {d}, keys+select {d}\n", .{
                how, what, at / per, rows, ends[at / per], at % per, w[at], g[at],
            });
            return error.TestUnexpectedResult;
        }
        // Verify compact i32 and packed u16 block-id modes match fused output after expanding each block id.
        const w_ids = try rig.download(i32, out[0][0]);
        defer gpa.free(w_ids);
        const w_cnt = try rig.download(i32, out[0][1]);
        defer gpa.free(w_cnt);
        const w_flg = try rig.download(i32, out[0][2]);
        defer gpa.free(w_flg);
        const IdCompact = @import("../launches/flashnext_qsa.zig").IdCompact;
        for ([_]IdCompact{ .i32, .u16 }) |mode| {
            const c_stride: usize = if (mode == .u16) (top + 1) / 2 + ratio else top + ratio;
            var c_ids = try t.alloc(rows * c_stride * 4);
            defer c_ids.free();
            try c_ids.fill8(0x5a);
            try out[1][1].fill8(0x5a);
            try out[1][2].fill8(0x5a);
            try qsa.idxPrefillWmma12(
                &t.on,
                q,
                ptr(?*const anyopaque, dp),
                ptr(?[*]const i32, dc),
                ptr(?[*]const i32, de),
                ptr(?[*]i32, c_ids),
                @intCast(c_stride),
                ptr(?[*]i32, out[1][1]),
                ptr(?[*]i32, out[1][2]),
                t.kind(),
                @intCast(rows),
                top,
                ratio,
                use16,
                ptr(?*anyopaque, scores),
                @intCast(stride),
                mode,
                t.stream.handle,
            );
            try t.stream.synchronize();
            const g_cids = try rig.download(i32, c_ids);
            defer gpa.free(g_cids);
            const g_cnt = try rig.download(i32, out[1][1]);
            defer gpa.free(g_cnt);
            const g_flg = try rig.download(i32, out[1][2]);
            defer gpa.free(g_flg);
            try std.testing.expectEqualSlices(i32, w_cnt, g_cnt);
            try std.testing.expectEqualSlices(i32, w_flg, g_flg);
            const tail_off: usize = if (mode == .u16) (top + 1) / 2 else top;
            for (0..rows) |r| {
                if (w_flg[r] == 0) continue;
                const n_tot: usize = @intCast(w_cnt[r]);
                const tail = n_tot - top * ratio;
                const row_i32 = g_cids[r * c_stride ..][0..c_stride];
                const row_u16: []const u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(row_i32));
                for (0..top) |b| {
                    const bid: i32 = if (mode == .u16) @intCast(row_u16[b]) else row_i32[b];
                    for (0..ratio) |j| {
                        try std.testing.expectEqual(w_ids[r * key_stride + b * ratio + j], bid * ratio + @as(i32, @intCast(j)));
                    }
                }
                for (0..tail) |j| {
                    try std.testing.expectEqual(w_ids[r * key_stride + top * ratio + j], row_i32[tail_off + j]);
                }
            }
        }
    }
}

test "qsa prefill wmma12 indexer: keys + select equal the fused indexer's ids, counts and flags" {
    const t = try Rig.open(1 << 22);
    defer t.close();
    if (!qsa.qsaPrefillEligible(&t.on, t.kind(), 16, 2, 256, 4, 128, 512)) return error.SkipZigTest;
    var rng: rig.Rng = .{ .state = 0x51E7 };
    // dense rows, the first sparse rows, open-block tails and long windows, out of order across two row tiles
    const mixed = [_]i32{
        38135, 1,     2052,  40000, 2051,  2053, 33000, 2056, 4096, 2300,  20003, 5121,  3003,  8191, 12288, 38136,
        9000,  2055,  512,   16385, 31999, 2057, 6146,  7171, 2048, 39999, 24577, 10241, 2100,  4100, 28674, 36001,
        2060,  35003, 14002, 2064,  18001, 2200, 22222, 2500, 3000, 3500,  26000, 4500,  5000,  5500, 30001, 6000,
        6500,  7000,  7500,  8000,  8500,  9500, 10000, 1024, 2054, 11111, 13131, 15151, 17171, 2058, 19191, 21212,
        23232, 25252, 27272, 29292, 2059,  2047,
    };
    for (std.enums.values(Fill)) |how| try check(t, &rng, how, &mixed);
    // a served launch: consecutive rows of one prompt chunk, many row tiles a block segment
    var served: [1100]i32 = undefined;
    for (&served, 0..) |*e, r| e.* = @intCast(30000 + r + 1);
    for ([_]Fill{ .random, .peaked, .ties }) |how| try check(t, &rng, how, &served);
}
