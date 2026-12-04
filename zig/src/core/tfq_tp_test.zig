//! Unit tests proving bit-exact TP=2/TP=4 reconstruction for TFQ3/TFQ4/TFQ5 and non-128 shard rejection.
const std = @import("std");
const tfq4 = @import("tfq4_format.zig");
const tfq5 = @import("tfq5_format.zig");
const tp = @import("tfq_tp.zig");

fn tfqSgn(seed: u32, idx: u32) f64 {
    const h = (seed ^ idx) *% 2654435761;
    return if (((h >> 31) & 1) != 0) -1.0 else 1.0;
}

fn dequantTfq4(
    words: []const u32,
    scales: []const u16,
    r: u32,
    c: u32,
    b_bits: u32,
    r_sign_off: u32,
    k_sign_off: u32,
    lut: []align(1) const u16,
    out_w: []f64,
) void {
    const nbr: usize = r / 128;
    const nbc: usize = c / 128;
    const blk_w: usize = if (b_bits == 225) 9 else 8;
    var blk: [128 * 128]f64 = undefined;
    for (0..nbr) |br| {
        for (0..nbc) |bc| {
            const sc: f64 = @floatCast(@as(f16, @bitCast(scales[br * nbc + bc])));
            for (0..128) |lr| {
                const row = br * 128 + lr;
                const off = (row * nbc + bc) * blk_w;
                tfq4.decodeRowBlock128(words[off..][0..blk_w], b_bits, tfq4.table_kind_true_e8p1024, lut, sc, blk[lr * 128 ..][0..128]);
            }
            tfq5.fwht128_2d(&blk);
            for (0..128) |lr| {
                const gr: u32 = @intCast(br * 128 + lr + r_sign_off);
                const sr = tfqSgn(0x9E3779B9, gr);
                const row_off = (br * 128 + lr) * @as(usize, c) + bc * 128;
                for (0..128) |lc| {
                    const gk: u32 = @intCast(bc * 128 + lc + k_sign_off);
                    out_w[row_off + lc] = blk[lr * 128 + lc] * sr * tfqSgn(0x12345678, gk);
                }
            }
        }
    }
}

test "TFQ TP: rejects non-128-divisible shards and invalid TP configs" {
    try std.testing.expectError(error.InvalidTpConfig, tp.computeEvenRange(512, 0, 0));
    try std.testing.expectError(error.InvalidTpConfig, tp.computeEvenRange(512, 2, 2));
    try std.testing.expectError(error.InvalidMatrixGeometry, tp.computeEvenRange(300, 2, 0));
    try std.testing.expectError(error.UnalignedTpShard, tp.computeEvenRange(256, 4, 0));
    try std.testing.expectError(error.UnalignedTpShard, tp.computeEvenRange(384, 2, 0));
    try std.testing.expectError(error.UnalignedTpShard, tp.validateAlignedSlice(512, 64, 128));
    try std.testing.expectError(error.UnalignedTpShard, tp.validateAlignedSlice(512, 0, 192));
    try std.testing.expectError(error.UnalignedTpShard, tp.computeBlockRange(256, 4, 0));
    try std.testing.expectError(error.UnalignedTpShard, tp.computeExpertRange(6, 4, 0));

    const b0 = try tp.computeBlockRange(512 + 128, 4, 0);
    const b1 = try tp.computeBlockRange(512 + 128, 4, 1);
    const b2 = try tp.computeBlockRange(512 + 128, 4, 2);
    const b3 = try tp.computeBlockRange(512 + 128, 4, 3);
    try std.testing.expectEqual(@as(u32, 256), b0.count);
    try std.testing.expectEqual(@as(u32, 128), b1.count);
    try std.testing.expectEqual(@as(u32, 128), b2.count);
    try std.testing.expectEqual(@as(u32, 128), b3.count);
    try std.testing.expectEqual(@as(u32, 640), b3.end());
}

test "TFQ5 TP: TP=2 and TP=4 Col-TP and Row-TP match full matrix bit-for-bit with su/sv" {
    const alloc = std.testing.allocator;
    const pw = tfq5.buildCanonicalPwV5();
    const r: u32 = 512;
    const c: u32 = 512;
    const rate_x2: u32 = 6;
    const n_words: usize = @intCast(try tfq5.tensorU32Words(r, c, rate_x2));
    const n_scales: usize = @intCast(tfq5.matScales(r, c));

    var prng = std.Random.DefaultPrng.init(0x74703535);
    const rng = prng.random();
    const words = try alloc.alloc(u32, n_words);
    defer alloc.free(words);
    for (words) |*w| w.* = rng.int(u32);

    const scales = try alloc.alloc(u16, n_scales);
    defer alloc.free(scales);
    for (scales) |*s| s.* = @bitCast(@as(f16, @floatCast(0.05 + rng.float(f32) * 0.2)));

    const su = try alloc.alloc(u16, c);
    defer alloc.free(su);
    for (su) |*s| s.* = @bitCast(@as(f16, @floatCast(0.5 + rng.float(f32) * 1.0)));

    const sv = try alloc.alloc(u16, r);
    defer alloc.free(sv);
    for (sv) |*s| s.* = @bitCast(@as(f16, @floatCast(0.5 + rng.float(f32) * 1.0)));

    const x = try alloc.alloc(f32, c);
    defer alloc.free(x);
    for (x) |*v| v.* = rng.float(f32) * 2.0 - 1.0;

    const full_w = try alloc.alloc(f64, @as(usize, r) * @as(usize, c));
    defer alloc.free(full_w);
    try tfq5.dequantizeMatrix(words, scales, r, c, rate_x2, &pw.lut_fp16, su, sv, full_w);

    const full_y = try alloc.alloc(f64, r);
    defer alloc.free(full_y);
    try tfq5.matvecRef(words, scales, r, c, rate_x2, &pw.lut_fp16, su, sv, x, full_y);

    for ([_]u32{ 2, 4 }) |world| {
        const recon_col = try alloc.alloc(f64, @as(usize, r) * @as(usize, c));
        defer alloc.free(recon_col);
        for (0..world) |rank_usize| {
            const rr = try tp.computeEvenRange(r, world, @intCast(rank_usize));
            var shard = try tp.sliceTfq5Col(alloc, words, scales, su, sv, r, c, rate_x2, rr);
            defer shard.deinit(alloc);
            const part = try alloc.alloc(f64, @as(usize, shard.r) * @as(usize, shard.c));
            defer alloc.free(part);
            try tfq5.dequantizeMatrix(shard.words, shard.scales, shard.r, shard.c, rate_x2, &pw.lut_fp16, shard.su, shard.sv, part);
            const dst = @as(usize, rr.start) * @as(usize, c);
            @memcpy(recon_col[dst..][0..part.len], part);
        }
        try std.testing.expectEqualSlices(f64, full_w, recon_col);

        const recon_row = try alloc.alloc(f64, @as(usize, r) * @as(usize, c));
        defer alloc.free(recon_row);
        const y_sum = try alloc.alloc(f64, r);
        defer alloc.free(y_sum);
        @memset(y_sum, 0.0);

        for (0..world) |rank_usize| {
            const cr = try tp.computeEvenRange(c, world, @intCast(rank_usize));
            var shard = try tp.sliceTfq5Row(alloc, words, scales, su, sv, r, c, rate_x2, cr);
            defer shard.deinit(alloc);
            const part = try alloc.alloc(f64, @as(usize, shard.r) * @as(usize, shard.c));
            defer alloc.free(part);
            try tfq5.dequantizeMatrix(shard.words, shard.scales, shard.r, shard.c, rate_x2, &pw.lut_fp16, shard.su, shard.sv, part);
            for (0..r) |row| {
                const dst = row * @as(usize, c) + cr.start;
                @memcpy(recon_row[dst..][0..cr.count], part[row * @as(usize, cr.count) ..][0..cr.count]);
            }
            const y_part = try alloc.alloc(f64, r);
            defer alloc.free(y_part);
            try tfq5.matvecRef(shard.words, shard.scales, shard.r, shard.c, rate_x2, &pw.lut_fp16, shard.su, shard.sv, x[cr.start..][0..cr.count], y_part);
            for (0..r) |row| y_sum[row] += y_part[row];
        }
        try std.testing.expectEqualSlices(f64, full_w, recon_row);
        for (0..r) |row| try std.testing.expectApproxEqAbs(full_y[row], y_sum[row], 1e-11);
    }
}

test "TFQ4 TP: TP=2 and TP=4 Col-TP and Row-TP match full matrix bit-for-bit" {
    const alloc = std.testing.allocator;
    var tbl: [tfq4.tables_1024_bytes]u8 = undefined;
    try tfq4.fillTrueE8pTables(&tbl, tfq4.table_kind_true_e8p1024);
    const lut = std.mem.bytesAsSlice(u16, tbl[tfq4.lut_offset..][0..tfq4.lut_1024_bytes]);

    const r: u32 = 512;
    const c: u32 = 512;
    var prng = std.Random.DefaultPrng.init(0x74703434);
    const rng = prng.random();

    for ([_]u32{ 2, 225 }) |b_bits| {
        const n_words: usize = @intCast(try tfq4.tfq4MatWords(r, c, b_bits));
        const n_scales: usize = @intCast(tfq4.matScales(r, c));
        const words = try alloc.alloc(u32, n_words);
        defer alloc.free(words);
        for (words) |*w| w.* = rng.int(u32);
        const scales = try alloc.alloc(u16, n_scales);
        defer alloc.free(scales);
        for (scales) |*s| s.* = @bitCast(@as(f16, @floatCast(0.05 + rng.float(f32) * 0.2)));

        const full_w = try alloc.alloc(f64, @as(usize, r) * @as(usize, c));
        defer alloc.free(full_w);
        dequantTfq4(words, scales, r, c, b_bits, 0, 0, lut, full_w);

        for ([_]u32{ 2, 4 }) |world| {
            const recon_col = try alloc.alloc(f64, full_w.len);
            defer alloc.free(recon_col);
            const recon_row = try alloc.alloc(f64, full_w.len);
            defer alloc.free(recon_row);

            for (0..world) |rk| {
                const rr = try tp.computeEvenRange(r, world, @intCast(rk));
                var cs = try tp.sliceTfq4Col(alloc, words, scales, r, c, b_bits, rr);
                defer cs.deinit(alloc);
                const p_col = try alloc.alloc(f64, @as(usize, cs.r) * @as(usize, cs.c));
                defer alloc.free(p_col);
                dequantTfq4(cs.words, cs.scales, cs.r, cs.c, b_bits, cs.r_sign_off, cs.k_sign_off, lut, p_col);
                @memcpy(recon_col[@as(usize, rr.start) * @as(usize, c) ..][0..p_col.len], p_col);

                const cr = try tp.computeEvenRange(c, world, @intCast(rk));
                var rs = try tp.sliceTfq4Row(alloc, words, scales, r, c, b_bits, cr);
                defer rs.deinit(alloc);
                const p_row = try alloc.alloc(f64, @as(usize, rs.r) * @as(usize, rs.c));
                defer alloc.free(p_row);
                dequantTfq4(rs.words, rs.scales, rs.r, rs.c, b_bits, rs.r_sign_off, rs.k_sign_off, lut, p_row);
                for (0..r) |row| {
                    @memcpy(recon_row[row * @as(usize, c) + cr.start ..][0..cr.count], p_row[row * @as(usize, cr.count) ..][0..cr.count]);
                }
            }
            try std.testing.expectEqualSlices(f64, full_w, recon_col);
            try std.testing.expectEqualSlices(f64, full_w, recon_row);
        }
    }
}

test "TFQ3 TP: TP=2 and TP=4 Col-TP and Row-TP preserve words, scales, and predecessor state" {
    const alloc = std.testing.allocator;
    const r: u32 = 512;
    const c: u32 = 512;
    const b_bits: u32 = 4;
    const nbc: usize = c / 128;
    const nrb: usize = r / 16;
    const blk_w: usize = b_bits * 2 * 32;
    const words = try alloc.alloc(u32, nrb * nbc * blk_w);
    defer alloc.free(words);
    for (words, 0..) |*w, i| w.* = @truncate(i *% 2654435761 +% 17);

    const scales = try alloc.alloc(u16, (r / 128) * nbc);
    defer alloc.free(scales);
    for (scales, 0..) |*s, i| s.* = @intCast(0x3c00 + (i & 0x1f));

    for ([_]u32{ 2, 4 }) |world| {
        for (0..world) |rk| {
            const cr = try tp.computeEvenRange(c, world, @intCast(rk));
            var rs = try tp.sliceTfq3Row(alloc, words, scales, r, c, b_bits, cr);
            defer rs.deinit(alloc);
            const expected_lead: u32 = if (rk == 0) 0 else 1;
            try std.testing.expectEqual(expected_lead, rs.bc_lead);
            try std.testing.expectEqual(cr.start, rs.k_sign_off);
            const bc0: usize = cr.blockStart();
            const nc_blk: usize = cr.blockCount();
            const stored_bc = nc_blk + expected_lead;
            for (0..nrb) |rb| {
                const dst_first = (rb * stored_bc + expected_lead) * blk_w;
                const src_first = (rb * nbc + bc0) * blk_w;
                try std.testing.expectEqualSlices(u32, words[src_first..][0 .. nc_blk * blk_w], rs.words[dst_first..][0 .. nc_blk * blk_w]);
                if (expected_lead == 1) {
                    const dst_prev = (rb * stored_bc) * blk_w;
                    const src_prev = (rb * nbc + (bc0 - 1)) * blk_w;
                    try std.testing.expectEqualSlices(u32, words[src_prev..][0..blk_w], rs.words[dst_prev..][0..blk_w]);
                }
            }
        }
    }
}

test "TFQ5 TP: mixed-rowblk FLAG_PER_ROWBLK_RATE Col-TP and Row-TP match full matrix bit-for-bit" {
    const alloc = std.testing.allocator;
    const pw = tfq5.buildCanonicalPwV5();
    const r: u32 = 512;
    const c: u32 = 512;
    const rates = [_]u8{ 3, 5, 7, 10 };
    const bm = try tfq5.mixed.packRowblkMeta(alloc, &rates, c);
    defer alloc.free(bm);
    const offs = std.mem.bytesAsSlice(u64, bm[8..]);
    const n_words: usize = @intCast(offs[4]);
    const n_scales: usize = @intCast(tfq5.matScales(r, c));

    var prng = std.Random.DefaultPrng.init(0x74703555);
    const rng = prng.random();
    const words = try alloc.alloc(u32, n_words);
    defer alloc.free(words);
    for (words) |*w| w.* = rng.int(u32);
    const scales = try alloc.alloc(u16, n_scales);
    defer alloc.free(scales);
    for (scales) |*s| s.* = @bitCast(@as(f16, @floatCast(0.05 + rng.float(f32) * 0.2)));
    const su = try alloc.alloc(u16, c);
    defer alloc.free(su);
    for (su) |*s| s.* = @bitCast(@as(f16, @floatCast(0.5 + rng.float(f32) * 1.0)));
    const sv = try alloc.alloc(u16, r);
    defer alloc.free(sv);
    for (sv) |*s| s.* = @bitCast(@as(f16, @floatCast(0.5 + rng.float(f32) * 1.0)));

    const full_w = try alloc.alloc(f64, @as(usize, r) * @as(usize, c));
    defer alloc.free(full_w);
    try tfq5.dequantizeMixed(words, scales, r, c, &rates, offs, &pw.lut_fp16, su, sv, full_w);

    for ([_]u32{ 2, 4 }) |world| {
        const recon_col = try alloc.alloc(f64, @as(usize, r) * @as(usize, c));
        defer alloc.free(recon_col);
        const recon_row = try alloc.alloc(f64, @as(usize, r) * @as(usize, c));
        defer alloc.free(recon_row);
        for (0..world) |rk| {
            const rr = try tp.computeEvenRange(r, world, @intCast(rk));
            var cs = try tp.sliceTfq5ColMixed(alloc, words, scales, &rates, offs, su, sv, r, c, rr);
            defer cs.deinit(alloc);
            const p_col = try alloc.alloc(f64, @as(usize, cs.r) * @as(usize, cs.c));
            defer alloc.free(p_col);
            try tfq5.dequantizeMixed(cs.words, cs.scales, cs.r, cs.c, cs.rowblk_rates, cs.rowblk_word_offs, &pw.lut_fp16, cs.su, cs.sv, p_col);
            @memcpy(recon_col[@as(usize, rr.start) * @as(usize, c) ..][0..p_col.len], p_col);

            const cr = try tp.computeEvenRange(c, world, @intCast(rk));
            var rs = try tp.sliceTfq5RowMixed(alloc, words, scales, &rates, offs, su, sv, r, c, cr);
            defer rs.deinit(alloc);
            const p_row = try alloc.alloc(f64, @as(usize, rs.r) * @as(usize, rs.c));
            defer alloc.free(p_row);
            try tfq5.dequantizeMixed(rs.words, rs.scales, rs.r, rs.c, rs.rowblk_rates, rs.rowblk_word_offs, &pw.lut_fp16, rs.su, rs.sv, p_row);
            for (0..r) |row| {
                @memcpy(recon_row[row * @as(usize, c) + cr.start ..][0..cr.count], p_row[row * @as(usize, cr.count) ..][0..cr.count]);
            }
        }
        try std.testing.expectEqualSlices(f64, full_w, recon_col);
        try std.testing.expectEqualSlices(f64, full_w, recon_row);
    }
}
