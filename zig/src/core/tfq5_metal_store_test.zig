//! Synthetic unit tests for TFQ5 MoE rank sub-slicing and offset rebasing.
const std = @import("std");
const fmt = @import("tfq3_format");
const tfq5 = fmt.tfq5;
const tp = fmt.tfq_tp;
const store = @import("tfq5_metal_store.zig");
const rebaseMoeMetas = store.rebaseMoeMetas;

fn buildSyntheticMoeShard(
    alloc: std.mem.Allocator,
    num_experts: u32,
    hidden: u32,
    inter: u32,
    rates: [3]u32,
    with_susv: bool,
    with_shared: bool,
    reverse_order: bool,
) ![]u8 {
    var prng = std.Random.DefaultPrng.init(0x54465135_02);
    const rng = prng.random();
    const sc_cnt: u64 = tfq5.matScales(inter, hidden);
    const g_wc = try tfq5.tensorU32Words(inter, hidden, rates[0]);
    const u_wc = try tfq5.tensorU32Words(inter, hidden, rates[1]);
    const d_wc = try tfq5.tensorU32Words(hidden, inter, rates[2]);

    const num_tensors: usize = @as(usize, num_experts) * 3 + if (with_shared) @as(usize, 3) else 0;
    const total_scales: u64 = @as(u64, num_tensors) * sc_cnt;
    const total_words: u64 = @as(u64, num_experts + @as(u32, @intFromBool(with_shared))) * (g_wc + u_wc + d_wc);
    const per_exp_susv: u64 = if (with_susv) 3 * (@as(u64, hidden) + inter) else 0;
    const total_susv_halfs: u64 = @as(u64, num_experts + @as(u32, @intFromBool(with_shared))) * per_exp_susv;

    const off_meta: u64 = 64;
    const off_scales: u64 = tfq5.alignUp16k(off_meta + @as(u64, num_tensors) * @sizeOf(tfq5.Tfp5TensorMeta));
    const off_su_sv: u64 = tfq5.alignUp16k(off_scales + total_scales * 2);
    const off_weights: u64 = tfq5.alignUp16k(off_su_sv + total_susv_halfs * 2);
    const total_bytes: usize = @intCast(tfq5.alignUp16k(off_weights + total_words * 4));

    const buf = try alloc.alloc(u8, total_bytes);
    errdefer alloc.free(buf);
    @memset(buf, 0);

    const hdr: tfq5.Tfp5Header = .{
        .magic = tfq5.magic_tfp5,
        .version = tfq5.format_version,
        .num_tensors = @intCast(num_tensors),
        .flags = 0,
        .off_meta = off_meta,
        .off_scales = off_scales,
        .off_su_sv = off_su_sv,
        .off_weights = off_weights,
        .total_scale_halfs = total_scales,
        .total_weight_words = total_words,
    };
    @memcpy(buf[0..64], std.mem.asBytes(&hdr));

    const scales_u16 = std.mem.bytesAsSlice(u16, buf[@intCast(off_scales)..][0..@intCast(total_scales * 2)]);
    for (scales_u16) |*s| s.* = @bitCast(@as(f16, @floatCast(0.05 + rng.float(f32) * 0.2)));
    if (total_susv_halfs > 0) {
        const susv_u16 = std.mem.bytesAsSlice(u16, buf[@intCast(off_su_sv)..][0..@intCast(total_susv_halfs * 2)]);
        for (susv_u16) |*s| s.* = @bitCast(@as(f16, @floatCast(0.5 + rng.float(f32) * 1.0)));
    }
    const words_u32 = std.mem.bytesAsSlice(u32, buf[@intCast(off_weights)..][0..@intCast(total_words * 4)]);
    for (words_u32) |*w| w.* = rng.int(u32);

    var cur_meta: usize = 0;
    var cur_w: u64 = 0;
    var cur_sc: u32 = 0;
    var cur_sv: u32 = 0;

    const proj_names = [3][]const u8{ "gate", "up", "down" };
    const proj_wcs = [3]u64{ g_wc, u_wc, d_wc };
    for (0..num_experts) |idx| {
        const e: u32 = if (reverse_order) num_experts - 1 - @as(u32, @intCast(idx)) else @intCast(idx);
        for (0..3) |pi| {
            var meta: tfq5.Tfp5TensorMeta = std.mem.zeroes(tfq5.Tfp5TensorMeta);
            var nb: [56]u8 = undefined;
            const nm = try std.fmt.bufPrint(&nb, "e{d:0>3}.{s}", .{ e, proj_names[pi] });
            @memcpy(meta.name[0..nm.len], nm);
            meta.r = if (pi == 2) hidden else inter;
            meta.c = if (pi == 2) inter else hidden;
            meta.orig_r = meta.r;
            meta.orig_c = meta.c;
            meta.rate_x2 = rates[pi];
            meta.sc_off = cur_sc;
            cur_sc += @intCast(sc_cnt);
            if (with_susv) {
                meta.flags = tfq5.flag_has_su | tfq5.flag_has_sv;
                meta.su_off = cur_sv;
                cur_sv += meta.c;
                meta.sv_off = cur_sv;
                cur_sv += meta.r;
            } else {
                meta.su_off = tfq5.no_vec;
                meta.sv_off = tfq5.no_vec;
            }
            meta.word_off = cur_w;
            meta.word_count = proj_wcs[pi];
            cur_w += proj_wcs[pi];
            const wb = buf[@intCast(off_weights + meta.word_off * 4)..][0..@intCast(meta.word_count * 4)];
            meta.weight_xxh64 = std.hash.XxHash64.hash(0, wb);
            @memcpy(buf[@intCast(off_meta + cur_meta * 128)..][0..128], std.mem.asBytes(&meta));
            cur_meta += 1;
        }
    }
    if (with_shared) {
        for (0..3) |pi| {
            var meta: tfq5.Tfp5TensorMeta = std.mem.zeroes(tfq5.Tfp5TensorMeta);
            var nb: [56]u8 = undefined;
            const nm = try std.fmt.bufPrint(&nb, "shared.{s}", .{proj_names[pi]});
            @memcpy(meta.name[0..nm.len], nm);
            meta.r = if (pi == 2) hidden else inter;
            meta.c = if (pi == 2) inter else hidden;
            meta.orig_r = meta.r;
            meta.orig_c = meta.c;
            meta.rate_x2 = rates[pi];
            meta.sc_off = cur_sc;
            cur_sc += @intCast(sc_cnt);
            if (with_susv) {
                meta.flags = tfq5.flag_has_su | tfq5.flag_has_sv;
                meta.su_off = cur_sv;
                cur_sv += meta.c;
                meta.sv_off = cur_sv;
                cur_sv += meta.r;
            } else {
                meta.su_off = tfq5.no_vec;
                meta.sv_off = tfq5.no_vec;
            }
            meta.word_off = cur_w;
            meta.word_count = proj_wcs[pi];
            cur_w += proj_wcs[pi];
            const wb = buf[@intCast(off_weights + meta.word_off * 4)..][0..@intCast(meta.word_count * 4)];
            meta.weight_xxh64 = std.hash.XxHash64.hash(0, wb);
            @memcpy(buf[@intCast(off_meta + cur_meta * 128)..][0..128], std.mem.asBytes(&meta));
            cur_meta += 1;
        }
    }
    return buf;
}

test "rebaseMoeMetas: per-rank sub-slicing trims unused experts/shared tail and matches CPU f64 parity" {
    const alloc = std.testing.allocator;
    const pw = tfq5.buildCanonicalPwV5();
    const num_experts: u32 = 4;
    const hidden: u32 = 128;
    const inter: u32 = 256;

    var x: [hidden]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 64)) * 0.01;

    const cases = .{
        .{ [3]u32{ 9, 9, 9 }, true, true, false },
        .{ [3]u32{ 3, 6, 10 }, true, true, true },
        .{ [3]u32{ 8, 8, 8 }, false, false, false },
    };
    inline for (cases) |tc| {
        const buf = try buildSyntheticMoeShard(alloc, num_experts, hidden, inter, tc[0], tc[1], tc[2], tc[3]);
        defer alloc.free(buf);
        const shard = try tfq5.validateTfp5Shard(buf);
        const h = shard.header;

        const full_metas = try tfq5.mixed.buildMoeMetas(alloc, shard, num_experts, hidden, inter, 0, num_experts);
        defer alloc.free(full_metas);

        var y_full: [hidden]f64 = @splat(0.0);
        var y_tmp: [hidden]f64 = undefined;
        for (full_metas) |em| {
            try tfq5.mixed.moeExpertRef(alloc, shard.weights, shard.scales, shard.su_sv, em, hidden, inter, &pw.lut_fp16, &x, .swiglu_plain, 0, 0, &y_tmp);
            for (0..hidden) |i| y_full[i] += y_tmp[i];
        }

        for ([_]u32{ 1, 2, 4 }) |world| {
            for ([_]struct { w: usize, h: usize }{ .{ .w = tfq5.align_16k, .h = tfq5.align_16k }, .{ .w = 4, .h = 2 } }) |al| {
                var y_split: [hidden]f64 = @splat(0.0);
                for (0..world) |r_usize| {
                    const rank: u32 = @intCast(r_usize);
                    const range = try tp.computeExpertRange(num_experts, world, rank);
                    const rm = try tfq5.mixed.buildMoeMetas(alloc, shard, num_experts, hidden, inter, range.start, range.count);
                    defer alloc.free(rm);
                    const b = try rebaseMoeMetas(rm, hidden, inter, al.w, al.h);

                    try std.testing.expectEqual(@as(usize, 0), b.w_lo % al.w);
                    try std.testing.expectEqual(@as(usize, 0), (b.w_hi - b.w_lo) % al.w);
                    try std.testing.expectEqual(@as(usize, 0), b.s_lo % al.h);
                    try std.testing.expectEqual(@as(usize, 0), (b.s_hi - b.s_lo) % al.h);
                    try std.testing.expectEqual(!tc[1], b.dummy_susv);
                    try std.testing.expect(@as(usize, @intCast(h.off_weights)) + b.w_hi <= buf.len);
                    try std.testing.expect(@as(usize, @intCast(h.off_scales)) + b.s_hi <= @as(usize, @intCast(h.off_su_sv)));
                    if (!b.dummy_susv) {
                        try std.testing.expect(@as(usize, @intCast(h.off_su_sv)) + b.sv_hi <= @as(usize, @intCast(h.off_weights)));
                    } else {
                        for (rm) |em| {
                            try std.testing.expectEqual(tfq5.no_vec, em.gate_su_off);
                            try std.testing.expectEqual(tfq5.no_vec, em.down_sv_off);
                        }
                    }

                    // Ordered shards with world > 1 or shared tail shrink the weight slice below full shard.
                    const full_w_bytes: usize = @intCast(h.total_weight_words * 4);
                    if (!tc[3] and (world > 1 or tc[2]) and al.w == 4) {
                        try std.testing.expect(b.w_hi - b.w_lo < full_w_bytes);
                    }

                    const w_slice = std.mem.bytesAsSlice(u32, buf[@intCast(h.off_weights)..][b.w_lo..b.w_hi]);
                    const s_slice = std.mem.bytesAsSlice(u16, buf[@intCast(h.off_scales)..][b.s_lo..b.s_hi]);
                    const sv_slice: []align(1) const u16 = if (b.dummy_susv) &.{} else std.mem.bytesAsSlice(u16, buf[@intCast(h.off_su_sv)..][b.sv_lo..b.sv_hi]);
                    for (rm) |em| {
                        try tfq5.mixed.moeExpertRef(alloc, w_slice, s_slice, sv_slice, em, hidden, inter, &pw.lut_fp16, &x, .swiglu_plain, 0, 0, &y_tmp);
                        for (0..hidden) |i| y_split[i] += y_tmp[i];
                    }
                }
                for (0..hidden) |i| try std.testing.expectApproxEqAbs(y_full[i], y_split[i], 1e-12);
            }
        }
    }
}
