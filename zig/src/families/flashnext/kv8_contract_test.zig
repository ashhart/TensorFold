//! Flash Next qwen4_moe's e4m3 cache contract (#8042): layout bytes, codec vs brute force, estimate, refusal order.
const std = @import("std");
const shape = @import("cuda_shape.zig");
const k = @import("kv8_contract.zig");

const t = std.testing;
const q4 = k.Geom.of(shape.qwen4_moe);

test "Flash Next fp8 KV: bf16 is today's pages for both shapes, byte for byte" {
    for ([_]shape.Shape{ shape.flashnext, shape.qwen4_moe }) |s| {
        const g = k.Geom.of(s);
        const kv_row = s.kv_heads * s.head_dim * 2;
        const index_row = s.index_dim * 2;
        var tokens: usize = s.index_ratio;
        while (tokens <= 4096) : (tokens += s.index_ratio) {
            // cuda_pages.zig's layerBytes and offset, as main computes them
            try t.expectEqual(tokens * (2 * kv_row + index_row) + tokens / s.index_ratio * index_row, k.layerBytes(g, .bf16, tokens));
            try t.expectEqual(@as(usize, 0), k.offset(g, .bf16, tokens, 0, .key));
            try t.expectEqual(tokens * kv_row, k.offset(g, .bf16, tokens, 0, .value));
            try t.expectEqual(k.offset(g, .bf16, tokens, 0, .value), k.offset(g, .bf16, tokens, 0, .key_scale));
            try t.expectEqual(2 * tokens * kv_row, k.offset(g, .bf16, tokens, 0, .index));
            try t.expectEqual(2 * tokens * kv_row + tokens * index_row, k.offset(g, .bf16, tokens, 0, .pooled));
            try t.expectEqual(s.attn_n * k.layerBytes(g, .bf16, tokens), k.pageBytes(g, .bf16, tokens, s.attn_n));
        }
    }
}

test "Flash Next fp8 KV: qwen4_moe's fp8 page bytes, offsets and 16-byte alignment" {
    try t.expectEqual(@as(usize, 2368 * 256), k.layerBytes(q4, .bf16, 256));
    try t.expectEqual(@as(usize, 1360 * 256), k.layerBytes(q4, .fp8, 256));
    const want = [_]usize{ 0, 512, 520, 1032, 1040, 1296 };
    for ([_]k.Part{ .key, .key_scale, .value, .value_scale, .index, .pooled }, want) |p, w|
        try t.expectEqual(w * 256, k.offset(q4, .fp8, 256, 0, p));
    // layer 1, value scale of position 3, head 1: one f32 a head, heads within a position
    try t.expectEqual(1360 * 256 + 1032 * 256 + (3 * 2 + 1) * 4, k.at(q4, .fp8, 256, 1, .value_scale, 3, 1));
    try t.expectEqual(520 * 256 + 3 * 512 + 256, k.at(q4, .fp8, 256, 0, .value, 3, 1));
    var tokens: usize = 4;
    while (tokens <= 8192) : (tokens += 4) {
        var end: usize = 0;
        for ([_]k.Part{ .key, .key_scale, .value, .value_scale, .index, .pooled }) |p| {
            const o = k.offset(q4, .fp8, tokens, 0, p);
            try t.expectEqual(end, o); // parts are contiguous and in order
            try t.expectEqual(@as(usize, 0), o % 16);
            end = o + k.rowBytes(q4, .fp8, p) * k.rows(q4, p, tokens);
        }
        try t.expectEqual(end, k.layerBytes(q4, .fp8, tokens));
        try t.expectEqual(k.layerBytes(q4, .fp8, tokens), k.offset(q4, .fp8, tokens, 1, .key));
    }
}

fn nearest(x: f32) u8 {
    var best: u8 = 0;
    var dist: f32 = std.math.inf(f32);
    for (0..0x7f) |i| {
        const c: u8 = @intCast(i);
        const d = @abs(x - k.decode(c));
        if (d < dist or (d == dist and c & 1 == 0)) {
            best = c;
            dist = d;
        }
    }
    return best;
}

test "Flash Next fp8 KV: encode is the nearest e4m3, ties to even, for every bf16 and each midpoint" {
    for (0..0x43e0) |raw| { // every non-negative bf16 below 448
        const x = k.bf(@intCast(raw));
        try t.expectEqual(nearest(x), k.encode(x));
        try t.expectEqual(nearest(x) | 0x80, k.encode(-x));
    }
    for (0..0x7e) |i| { // the midpoint between each pair of neighbouring codes, and one f32 step to each side
        const lo = k.decode(@intCast(i));
        const mid = (lo + k.decode(@intCast(i + 1))) / 2;
        const even: u8 = if (i & 1 == 0) @intCast(i) else @intCast(i + 1);
        try t.expectEqual(even, k.encode(mid));
        try t.expectEqual(@as(u8, @intCast(i)), k.encode(std.math.nextAfter(f32, mid, 0)));
        try t.expectEqual(@as(u8, @intCast(i + 1)), k.encode(std.math.nextAfter(f32, mid, 1000)));
    }
    for (0..0x7f) |i| try t.expectEqual(@as(u8, @intCast(i)), k.encode(k.decode(@intCast(i))));
}

test "Flash Next fp8 KV: saturation, subnormals, signed zero and NaN" {
    try t.expectEqual(@as(u8, 0x7e), k.encode(448));
    try t.expectEqual(@as(u8, 0x7e), k.encode(464));
    try t.expectEqual(@as(u8, 0x7e), k.encode(1e30));
    try t.expectEqual(@as(u8, 0x7e), k.encode(std.math.inf(f32)));
    try t.expectEqual(@as(u8, 0xfe), k.encode(-std.math.inf(f32)));
    try t.expectEqual(@as(u8, 0xfe), k.encode(std.math.nextAfter(f32, -448, -1000)));
    try t.expectEqual(@as(u8, 0x7f), k.encode(std.math.nan(f32)));
    try t.expectEqual(@as(u8, 0x01), k.encode(0x1p-9));
    try t.expectEqual(@as(u8, 0x00), k.encode(0x1p-10)); // tie: zero is even
    try t.expectEqual(@as(u8, 0x02), k.encode(3 * 0x1p-10)); // tie: 2 is even
    try t.expectEqual(@as(u8, 0x08), k.encode(0x1p-6));
    try t.expectEqual(@as(u8, 0x00), k.encode(0x1p-140));
    try t.expectEqual(@as(u8, 0x80), k.encode(-0.0));
    try t.expect(std.math.isNan(k.decode(0x7f)) and std.math.isNan(k.decode(0xff)));
    try t.expectEqual(@as(f32, 448), k.decode(0x7e));
    try t.expectEqual(@as(f32, 0x1p-9), k.decode(0x01));
}

test "Flash Next fp8 KV: a head's row packs to exact bytes and a scale" {
    var row: [256]u16 = @splat(0);
    row[0] = 0x43e0; // 448
    row[1] = 0x3f80; // 1
    row[2] = 0xc000; // -2
    row[3] = 0x3b00; // 2^-9
    var out: [256]u8 = undefined;
    const scale = try k.packRow(&row, &out);
    try t.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(scale)));
    try t.expectEqualSlices(u8, &.{ 0x7e, 0x38, 0xc0, 0x01 }, out[0..4]);
    for (out[4..]) |c| try t.expectEqual(@as(u8, 0), c);
    // zeros keep their sign and scale 1
    const zeros = [_]u16{ 0x0000, 0x8000 };
    var z: [2]u8 = undefined;
    try t.expectEqual(@as(f32, 1), try k.packRow(&zeros, &z));
    try t.expectEqualSlices(u8, &.{ 0x00, 0x80 }, &z);
    try t.expectError(error.NonFiniteRow, k.packRow(&.{ 0x3f80, 0x7f80 }, &z));
    try t.expectError(error.NonFiniteRow, k.packRow(&.{ 0x7fc0, 0x3f80 }, &z));
    try t.expectError(error.BadRow, k.packRow(&.{0x3f80}, &z));
    try t.expectError(error.BadRow, k.packRow(&.{}, z[0..0]));
}

test "Flash Next fp8 KV: every finite bf16 magnitude packs to a finite scale and its row's largest code" {
    for (0..0x10000) |raw| {
        const bits: u16 = @intCast(raw);
        const x = k.bf(bits);
        if (!std.math.isFinite(x) or x == 0) continue;
        var c: [1]u8 = undefined;
        const scale = try k.packRow(&.{bits}, &c);
        try t.expect(std.math.isFinite(scale) and scale >= k.min_scale);
        const back = k.unpack(c[0], scale);
        try t.expect(std.math.isFinite(back) and std.math.signbit(back) == std.math.signbit(x));
        // above the scale floor the row's largest magnitude is 448 times its scale, within e4m3's half step
        if (@abs(x) >= k.e4m3_max * k.min_scale) {
            try t.expectEqual(@as(u8, 0x7e), c[0] & 0x7f);
            try t.expect(@abs(back - x) <= @abs(x) / 16);
        }
    }
}

test "Flash Next fp8 KV: one stream's estimate at 340k positions, contiguous and on pages" {
    const c: usize = 340 * 1024;
    const e = try k.estimate(q4, c, 0, 11, 0);
    try t.expectEqual(@as(u64, 9_068_871_680), e.bf16);
    try t.expectEqual(@as(u64, 5_208_473_600), e.fp8);
    try t.expectEqual(@as(u64, 3_860_398_080), e.saved);
    try t.expectEqual(@as(u32, 425), e.saved_permille);
    try t.expectEqual(e, try k.estimate(q4, c, 256, 11, 0)); // 1360 whole pages: the same bytes
    const ten = try k.estimate(q4, c, 0, 10, 1 << 30); // a stream's other bytes stay in both totals
    try t.expectEqual(@as(u64, 8_244_428_800 + (1 << 30)), ten.bf16);
    try t.expectEqual(@as(u64, 4_734_976_000 + (1 << 30)), ten.fp8);
    try t.expectEqual(@as(u64, 2368 * 256 * 10), (try k.estimate(q4, 5, 256, 10, 0)).bf16); // a part page counts whole
    try t.expectEqual(@as(u64, 2368 * 8 * 10), (try k.estimate(q4, 5, 0, 10, 0)).bf16); // whole indexer blocks
    try t.expectError(error.BadEstimate, k.estimate(q4, 0, 0, 10, 0));
    try t.expectError(error.BadEstimate, k.estimate(q4, q4.window + 1, 0, 10, 0));
    try t.expectError(error.BadEstimate, k.estimate(q4, c, 6, 10, 0));
    try t.expectError(error.BadEstimate, k.estimate(q4, c, 0, 0, 0));
    try t.expectError(error.BadEstimate, k.estimate(q4, c, 0, 10, std.math.maxInt(u64)));
}

test "Flash Next fp8 KV: bf16 admission is today's bytes and never refuses" {
    for ([_]shape.Shape{ shape.flashnext, shape.qwen4_moe }) |s| {
        const g = k.Geom.of(s);
        for ([_]usize{ 0, 3, 256 }) |tokens| {
            for ([_]bool{ false, true }) |drafts| {
                const per = if (tokens == 0) 4096 else tokens;
                const want = k.pageBytes(g, .bf16, per, s.attn_n + @intFromBool(drafts));
                try t.expectEqual(k.Admission{ .open = .{ .format = .bf16, .page_bytes = want } }, k.admit(s, .bf16, 4096, tokens, drafts));
            }
        }
    }
}

test "Flash Next fp8 KV: fp8 refusals come in order, and fp8 is refused until kernels read it" {
    const R = k.Refusal;
    try t.expectEqual(k.Admission{ .refuse = R.family }, k.admit(shape.flashnext, .fp8, 0, 6, true));
    try t.expectEqual(k.Admission{ .refuse = R.page_tokens }, k.admit(shape.qwen4_moe, .fp8, 0, 6, true));
    try t.expectEqual(k.Admission{ .refuse = R.page_tokens }, k.admit(shape.qwen4_moe, .fp8, 4096, q4.window + 4, false));
    try t.expectEqual(k.Admission{ .refuse = R.capacity }, k.admit(shape.qwen4_moe, .fp8, 0, 256, true));
    try t.expectEqual(k.Admission{ .refuse = R.capacity }, k.admit(shape.qwen4_moe, .fp8, q4.window + 1, 0, false));
    try t.expectEqual(k.Admission{ .refuse = R.kernels }, k.admit(shape.qwen4_moe, .fp8, 340 * 1024, 256, true));
    try t.expectEqual(k.Admission{ .refuse = R.kernels }, k.admit(shape.qwen4_moe, .fp8, 340 * 1024, 0, false));
    try t.expect(!k.kernels_ready);
    for ([_]R{ .family, .page_tokens, .capacity, .kernels }) |r| try t.expectStringStartsWith(k.text(r), "--kv-cache fp8: ");
}
