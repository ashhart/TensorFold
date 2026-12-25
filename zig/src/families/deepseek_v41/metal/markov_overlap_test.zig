//! markov.zig's full-vocab chain over a recording Metal: one ask's top-K select beside it, the chain unchanged.
const std = @import("std");
const mtl = @import("metal");
const mkv = @import("markov.zig");

const testing = std.testing;
const Entry = mtl.Entry;
const vocab = 129280;
const dim = 7168;

const p: mkv.Pipelines = .{
    .z = .{ .name = "z" },
    .z_nax = .{ .name = "z_nax" },
    .pick = .{ .name = "pick" },
    .hid = .{ .name = "hid" },
    .topk_part = .{ .name = "topk_part" },
    .topk_merge = .{ .name = "topk_merge" },
    .chain_topk = .{ .name = "chain_topk" },
};
const t: mkv.Tables = .{ .buf = .{ .id = 0x1000_0000 }, .w2 = 0x100, .cw = 0x200 };
const logits: mkv.Ref = .{ .buf = .{ .id = 0x2000_0000 }, .off = 0x40 };
const hf: mkv.Ref = .{ .buf = .{ .id = 0x3000_0000 } };
const ids: mkv.Ref = .{ .buf = .{ .id = 0x4000_0000 }, .off = 0x80 };

fn chain(out: []Entry, asks: u32, rows: u32, topk: u32) []Entry {
    const o: mkv.Out = .{ .buf = .{ .id = 0x5000_0000 }, .topk = topk };
    mtl.reset();
    mkv.encode(&p, .{}, &t, &o, logits, hf, ids, vocab, dim, asks, rows);
    @memcpy(out[0..mtl.dispatches], mtl.log[0..mtl.dispatches]);
    return out[0..mtl.dispatches];
}

fn select(out: []Entry, rows: u32, topk: u32) []Entry {
    const o: mkv.Out = .{ .buf = .{ .id = 0x5000_0000 } };
    mtl.reset();
    mkv.encodeTopKSelect(&p, .{}, &o, logits, vocab, rows, topk);
    @memcpy(out[0..mtl.dispatches], mtl.log[0..mtl.dispatches]);
    return out[0..mtl.dispatches];
}

fn isSelect(d: Entry) bool {
    return std.mem.eql(u8, d.pipeline, "topk_part") or std.mem.eql(u8, d.pipeline, "topk_merge");
}

fn expectLaunch(want: Entry, got: Entry, barriers: bool) !void {
    try testing.expectEqualStrings(want.pipeline, got.pipeline);
    try testing.expectEqualSlices(usize, &want.buffers, &got.buffers);
    try testing.expectEqualSlices(u8, &want.args, &got.args);
    try testing.expectEqual(want.groups, got.groups);
    try testing.expectEqual(want.threads, got.threads);
    if (barriers) try testing.expectEqual(want.barriers, got.barriers);
}

test "markov overlap: only one ask of 1..16 rows with a top-K of 1..256 overlaps the select" {
    try testing.expect(mkv.overlapsTopK(1, 1, 1));
    try testing.expect(mkv.overlapsTopK(1, 6, 64));
    try testing.expect(mkv.overlapsTopK(1, mkv.max_rows, mkv.max_topk));
    try testing.expect(!mkv.overlapsTopK(0, 6, 64));
    try testing.expect(!mkv.overlapsTopK(2, 6, 64));
    try testing.expect(!mkv.overlapsTopK(16, 1, 64));
    try testing.expect(!mkv.overlapsTopK(1, 0, 64));
    try testing.expect(!mkv.overlapsTopK(1, mkv.max_rows + 1, 64));
    try testing.expect(!mkv.overlapsTopK(1, 6, 0));
    try testing.expect(!mkv.overlapsTopK(1, 6, mkv.max_topk + 1));
}

test "markov overlap: the chain's own launches, bindings and barriers are the same with and without the select" {
    var a: [96]Entry = undefined;
    var b: [96]Entry = undefined;
    for ([_]u32{ 1, 2, 3, 6, 16 }) |rows| for ([_]u32{ 1, 64, 256 }) |topk| {
        const plain = chain(&a, 1, rows, 0);
        const with = chain(&b, 1, rows, topk);
        try testing.expectEqual(plain.len + 2, with.len);
        var j: usize = 0;
        for (with) |d| {
            if (isSelect(d)) continue;
            try expectLaunch(plain[j], d, true);
            j += 1;
        }
        try testing.expectEqual(plain.len, j);
    };
}

test "markov overlap: the select is encodeTopKSelect's two launches, the merge behind a barrier after the part" {
    var a: [96]Entry = undefined;
    var b: [96]Entry = undefined;
    for ([_]u32{ 1, 2, 3, 6, 16 }) |rows| for ([_]u32{ 1, 64, 256 }) |topk| {
        const want = select(&a, rows, topk);
        try testing.expectEqual(@as(usize, 2), want.len);
        const with = chain(&b, 1, rows, topk);
        var part: ?usize = null;
        var merge: ?usize = null;
        for (with, 0..) |d, i| {
            if (std.mem.eql(u8, d.pipeline, "topk_part")) {
                try testing.expectEqual(@as(?usize, null), part);
                part = i;
            }
            if (std.mem.eql(u8, d.pipeline, "topk_merge")) {
                try testing.expectEqual(@as(?usize, null), merge);
                merge = i;
            }
        }
        const pi = part orelse return error.NoPart;
        const mi = merge orelse return error.NoMerge;
        try expectLaunch(want[0], with[pi], false);
        try expectLaunch(want[1], with[mi], false);
        // the part reads the logits the head left, as `hid` does; the merge reads what the part wrote
        try testing.expectEqualStrings("hid", with[0].pipeline);
        try testing.expectEqual(with[0].barriers, with[pi].barriers);
        try testing.expect(pi < mi);
        try testing.expect(with[mi].barriers > with[pi].barriers);
    };
}

test "markov overlap: several asks or no top-K launch the chain alone" {
    var a: [96]Entry = undefined;
    var b: [96]Entry = undefined;
    for ([_]u32{ 2, 3, 16 }) |asks| {
        const plain = chain(&a, asks, 6, 0);
        const with = chain(&b, asks, 6, 64);
        try testing.expectEqual(plain.len, with.len);
        for (plain, with) |x, y| try expectLaunch(x, y, true);
    }
    for (chain(&a, 1, 6, 0)) |d| try testing.expect(!isSelect(d));
}

test "markov overlap: with draft trees off no chain launches the select, whatever the top-K width" {
    var a: [96]Entry = undefined;
    var b: [96]Entry = undefined;
    for ([_]u32{ 1, 2, 3 }) |asks| for ([_]u32{ 1, 6, 16 }) |rows| for ([_]u32{ 0, 1, 64, 256 }) |topk| {
        try testing.expectEqual(@as(u32, 0), mkv.selectWidth(topk, false));
        try testing.expectEqual(topk, mkv.selectWidth(topk, true));
        const plain = chain(&a, asks, rows, 0);
        const off = chain(&b, asks, rows, mkv.selectWidth(topk, false));
        try testing.expectEqual(plain.len, off.len);
        for (plain, off) |x, y| try expectLaunch(x, y, true);
    };
}

test "markov overlap: finish reads the GPU candidates exactly when encode launched a select of that width" {
    var a: [96]Entry = undefined;
    for ([_]bool{ false, true }) |trees| for ([_]u32{ 1, 2, 3 }) |asks| for ([_]u32{ 1, 6, 16 }) |rows| {
        for ([_]u32{ 0, 1, 64, 256 }) |topk| {
            const width = mkv.selectWidth(topk, trees);
            var launched = false;
            for (chain(&a, asks, rows, width)) |d| launched = launched or isSelect(d);
            try testing.expectEqual(trees and asks == 1 and topk > 0, launched);
            for ([_]usize{ 0, 1, 64, 256 }) |k| {
                try testing.expectEqual(launched and k == width, mkv.readsSelect(width, asks, rows, k));
            }
        }
    };
}
