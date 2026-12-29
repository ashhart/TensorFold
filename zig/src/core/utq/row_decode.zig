//! Single-row BF16 decoder for uniform-rate `utq.v1` trellis tables (all 24 valid pairs).

const std = @import("std");
const fmt = @import("format.zig");
const luts = @import("luts.zig");
const oracle = @import("oracle.zig");

/// Decodes one row `row_id` of a uniform-rate trellis table into BF16 (`u16`) without allocating.
pub fn decodeRowBf16(
    tw_bytes: []const u8,
    scales_bytes: []const u8,
    signs_bytes: []const u8,
    row_id: usize,
    n_rt: usize,
    n_cb: usize,
    bpw_x2: u8,
    cb: luts.CodebookId,
    out_bf16: []u16,
) !void {
    if (!luts.validRateCodebook(bpw_x2, cb)) return error.InvalidRateCodebook;
    const k_cols = std.math.mul(usize, n_cb, fmt.tile_cols) catch return error.InvalidPayloadSize;
    const n_rows = std.math.mul(usize, n_rt, fmt.tile_rows) catch return error.InvalidPayloadSize;
    if (k_cols == 0 or k_cols % fmt.hadamard_block != 0 or out_bf16.len != k_cols) {
        return error.InvalidPayloadSize;
    }
    if (row_id >= n_rows) return error.TokenOutOfRange;
    if (n_rows > scales_bytes.len / 4 or k_cols / 8 > signs_bytes.len) return error.InvalidPayloadSize;
    const nw = fmt.tileWords(bpw_x2);
    const row_tile_bytes = std.math.mul(usize, n_cb, nw * 4) catch return error.InvalidPayloadSize;
    const total_tw = std.math.mul(usize, n_rt, row_tile_bytes) catch return error.InvalidPayloadSize;
    if (tw_bytes.len != total_tw) return error.InvalidPayloadSize;

    const rt = row_id / fmt.tile_rows;
    const lane: u5 = @intCast(row_id % fmt.tile_rows);
    const sr: f32 = @bitCast(std.mem.readInt(u32, scales_bytes[row_id * 4 ..][0..4], .little));
    const lut = luts.slice(cb);
    var tile_buf: [64]u32 = undefined;
    const tile_u32 = tile_buf[0..nw];
    var blk_buf: [fmt.hadamard_block]f64 = undefined;

    const tiles_per_blk = fmt.hadamard_block / fmt.tile_cols;
    const row_base = rt * row_tile_bytes;
    var cb_blk: usize = 0;
    while (cb_blk < n_cb) : (cb_blk += tiles_per_blk) {
        for (0..tiles_per_blk) |t| {
            const tile_raw = tw_bytes[row_base + (cb_blk + t) * nw * 4 ..][0 .. nw * 4];
            for (0..nw) |w| tile_u32[w] = std.mem.readInt(u32, tile_raw[w * 4 ..][0..4], .little);
            const states = fmt.unpackTileLaneStates(tile_u32, bpw_x2, lane);
            for (0..fmt.tile_cols) |c| {
                const q: i8 = lut[fmt.hashIndex(states[c], cb)];
                const w_raw: f32 = (@as(f32, @floatFromInt(q)) * fmt.inv_128_f32) * sr;
                blk_buf[t * fmt.tile_cols + c] = @floatCast(if (w_raw == 0.0) 0.0 else w_raw);
            }
        }
        try fmt.fwht128BlocksF64(&blk_buf);
        const col_base = cb_blk * fmt.tile_cols;
        for (0..fmt.hadamard_block) |i| {
            const val: f32 = @floatCast(blk_buf[i] * fmt.signsSignF64(signs_bytes, col_base + i));
            const rounded: u32 = @bitCast(oracle.bf16Round(val));
            out_bf16[col_base + i] = @truncate(rounded >> 16);
        }
    }
}

test "row_decode: decodeRowBf16 matches embeddingLookupF64 across 1.0, 3.0, 6.5, and 8.0 bpw" {
    const gpa = std.testing.allocator;
    const cases = [_]struct { bpw_x2: u8, cb: luts.CodebookId }{
        .{ .bpw_x2 = 2, .cb = .gauss128_i8 },
        .{ .bpw_x2 = 6, .cb = .gauss128_i8 },
        .{ .bpw_x2 = 13, .cb = .gauss512_i8 },
        .{ .bpw_x2 = 16, .cb = .gauss1024_i8 },
    };
    var scales: [64]f32 = undefined;
    for (&scales, 0..) |*s, i| s.* = 0.25 + @as(f32, @floatFromInt(i % 7)) * 0.125;
    const signs = [_]u32{ 0xA5A5_5A5A, 0x3C3C_C3C3, 0x0F0F_F0F0, 0x5555_AAAA, 0x9696_6969, 0xC3C3_3C3C, 0xF0F0_0F0F, 0xAAAA_5555 };
    const signs_bytes = std.mem.sliceAsBytes(&signs);
    const scales_bytes = std.mem.sliceAsBytes(&scales);

    for (cases) |tc| {
        const nw = fmt.tileWords(tc.bpw_x2);
        const words = try gpa.alloc(u32, 2 * 32 * nw);
        defer gpa.free(words);
        for (words, 0..) |*w, i| w.* = @truncate((i *% 2654435761) ^ (@as(usize, tc.bpw_x2) *% 0x9E37_79B9));
        const tw_bytes = std.mem.sliceAsBytes(words);

        const row_ids = [_]usize{ 0, 17, 31, 32, 49, 63 };
        const ref_rows = try fmt.embeddingLookupF64(gpa, tw_bytes, scales_bytes, signs_bytes, 2, 32, tc.bpw_x2, tc.cb, 64, 256, &row_ids);
        defer {
            for (ref_rows) |r| gpa.free(r);
            gpa.free(ref_rows);
        }
        var got: [256]u16 = undefined;
        for (row_ids, 0..) |rid, idx| {
            try decodeRowBf16(tw_bytes, scales_bytes, signs_bytes, rid, 2, 32, tc.bpw_x2, tc.cb, &got);
            for (0..256) |k| {
                const exp_u32: u32 = @bitCast(oracle.bf16Round(@floatCast(ref_rows[idx][k])));
                try std.testing.expectEqual(@as(u16, @truncate(exp_u32 >> 16)), got[k]);
            }
        }
    }
}
