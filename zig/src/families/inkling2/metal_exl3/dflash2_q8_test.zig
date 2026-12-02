//! Host unit tests for Inkling 2 Mini DFlash2 Q4/Q8 packing and layout contracts.
const std = @import("std");
const dq = @import("dflash2_q8.zig");
const lane = @import("../../../core/lane_projection.zig");
const plan = @import("../dflash2_plan.zig");
const q8 = @import("../q8_pack.zig");
const linearLayout = dq.linearLayout;
const headLayout = dq.headLayout;
const packTileReg4 = dq.packTileReg4;

test "dflash2 q4 and q8 layouts validate for every Inkling 2 Mini DFlash2 shape" {
    for ([_][2]usize{ .{ 2304, 9216 }, .{ 10240, 2304 }, .{ 5120, 2304 }, .{ 6144, 2304 }, .{ 2304, 3072 }, .{ 2304, 4096 }, .{ 12288, 2304 }, .{ 13824, 2304 }, .{ 2304, 6144 }, .{ 2304, 6912 }, .{ 256, 2304 } }) |sh| {
        const l8 = linearLayout(sh[0], sh[1], 8);
        const l4 = linearLayout(sh[0], sh[1], 4);
        try l8.validate();
        try l4.validate();
        try std.testing.expectEqual(l8.weightWords() / 2, l4.weightWords());
        try std.testing.expectEqual(l8.metadataElements(), l4.metadataElements());
    }
    for ([_]usize{ 32768, 200058 }) |v| {
        const h8 = headLayout(v, 2304, 8);
        const h4 = headLayout(v, 2304, 4);
        try h8.validate();
        try h4.validate();
        try std.testing.expectEqual(h8.weightWords() / 2, h4.weightWords());
    }
}

test "packTileReg4 matches lane.pack and lane.regBlock bit for bit including tail padding" {
    const a = std.testing.allocator;
    const vocab: usize = 58;
    const k: usize = 128;
    const l = headLayout(vocab, k, 4);
    try l.validate();
    try std.testing.expectEqual(@as(usize, 64), l.n);
    const src_pad = try a.alloc(u16, l.n * k);
    defer a.free(src_pad);
    @memset(src_pad, 0);
    var prng = std.Random.DefaultPrng.init(0xdf24_7a11);
    const rnd = prng.random();
    for (0..vocab * k) |i| {
        const u: u32 = @bitCast(rnd.floatNorm(f32) * 0.1);
        src_pad[i] = @intCast((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
    }
    const ref_words = try a.alloc(u32, l.sourceWords());
    defer a.free(ref_words);
    const ref_s = try a.alloc(u16, l.n * (k / q8.group));
    defer a.free(ref_s);
    const ref_b = try a.alloc(u16, l.n * (k / q8.group));
    defer a.free(ref_b);
    plan.quantize4(src_pad, l.n, k, ref_words, ref_s, ref_b);
    const ref_w = try a.alloc(u32, l.weightWords());
    defer a.free(ref_w);
    const ref_sb = try a.alloc(u16, l.metadataElements());
    defer a.free(ref_sb);
    try lane.pack(l, ref_words, ref_s, ref_b, ref_w, ref_sb);
    var blk_out: [256]u32 = undefined;
    var at: usize = 0;
    while (at < ref_w.len) : (at += 256) {
        lane.regBlock(ref_w[at..][0..256], &blk_out);
        @memcpy(ref_w[at..][0..256], &blk_out);
    }

    const got_w = try a.alloc(u32, l.weightWords());
    defer a.free(got_w);
    const got_sb = try a.alloc(u16, l.metadataElements());
    defer a.free(got_sb);
    const ts = try a.alloc(u16, 32 * k);
    defer a.free(ts);
    const tw = try a.alloc(u32, 32 * (k / 8));
    defer a.free(tw);
    const tsc = try a.alloc(u16, 32 * (k / q8.group));
    defer a.free(tsc);
    const tb = try a.alloc(u16, 32 * (k / q8.group));
    defer a.free(tb);
    for (0..l.tileCount()) |tile| {
        try packTileReg4(src_pad[0 .. vocab * k], vocab, l.n, k, tile, ts, tw, tsc, tb, got_w, got_sb);
    }
    try std.testing.expectEqualSlices(u32, ref_w, got_w);
    try std.testing.expectEqualSlices(u16, ref_sb, got_sb);
    for (0..l.tileCount()) |tile| for (0..k / q8.group) |g| {
        const blk = got_w[(tile * (k / q8.group) + g) * 256 ..][0..256];
        for (0..32) |ln| for (0..8) |w| for (0..8) |j| {
            const q = j & 3;
            const kk = 4 * (ln & 1) + 8 * ((ln >> 3) & 1) + 16 * (2 * (w & 1) + (q >> 1)) + 2 * (q & 1) + (j >> 2);
            const col = ((ln >> 1) & 3) + 4 * ((ln >> 4) & 1) + 8 * (w >> 1);
            const row = tile * 32 + col;
            const want = (ref_words[row * (k / 8) + g * 8 + kk / 8] >> @intCast(4 * (kk % 8))) & 0xf;
            const got = (blk[(w >> 2) * 128 + ln * 4 + (w & 3)] >> @intCast(4 * j)) & 0xf;
            try std.testing.expectEqual(want, got);
        };
    };
}
