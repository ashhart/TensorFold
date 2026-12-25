//! Exact-activation FP16 EXL3 mul24 (0x00DCD12D, RDNA4 WMMA) 0-ULP GPU parity tests: dense, decode, groups, pack.
const std = @import("std");
const core = @import("core");
const rig = @import("rig.zig");
const exl3_test = @import("exl3.zig");
const exl3 = @import("../launches/exl3.zig");
const m24 = @import("../launches/exl3_mul24.zig");
const fmt = core.exl3_format;
const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

const had: f32 = 0.08838834764831845;

test "exl3 mul24: dense_f16 and mm16_f16 decode weights 0-ULP bit-exact vs unpackMul24 and match each other (K=4, K=6)" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    if (!t.on.dense.wmma12) return error.SkipZigTest;
    var rng: rig.Rng = .{ .state = 0x2418 };
    var dflags = try t.alloc(m24.flags_cap * 4);
    defer dflags.free();
    try dflags.fill8(0);

    for ([_]u8{ 8, 12 }) |halves| {
        const w = fmt.Width{ .halves = halves };
        const m: usize = 8;
        const k: usize = 512;
        const n: usize = 256;

        const suh = try exl3_test.randomHalves(&rng, k);
        defer gpa.free(suh);
        const svh = try exl3_test.randomHalves(&rng, n);
        defer gpa.free(svh);
        const svh_ones = try gpa.alloc(u16, n);
        defer gpa.free(svh_ones);
        @memset(svh_ones, rig.f16Bits(1.0));
        const words = try exl3_test.randomTrellis(&rng, w, k, n);
        defer gpa.free(words);

        // Identity rows (xh[r, r] = 1.0, 0.0 elsewhere) probe decoded weights directly: 0-ULP bit-exact vs unpackMul24.
        const wq = try gpa.alloc(f16, k * n);
        defer gpa.free(wq);
        fmt.unpackMul24(w, words, k / 16, n / 16, wq);
        const xh_id = try gpa.alloc(u16, m * k);
        defer gpa.free(xh_id);
        @memset(xh_id, 0);
        const probe_rows = [_]usize{ 0, 1, 15, 16, 127, 128, 255, 511 };
        const id_want = try gpa.alloc(u32, m * n);
        defer gpa.free(id_want);
        for (probe_rows, 0..) |kr, r| {
            xh_id[r * k + kr] = rig.f16Bits(1.0);
            for (0..n / 128) |nb| {
                var blk: [128]f32 = undefined;
                for (0..128) |j| blk[j] = @floatCast(wq[kr * n + nb * 128 + j]);
                exl3_test.fwht(&blk);
                for (0..128) |j| id_want[r * n + nb * 128 + j] = @bitCast(blk[j] * had * 1.0);
            }
        }

        const x = try gpa.alloc(u16, m * k);
        defer gpa.free(x);
        for (x) |*v| v.* = rig.bf16Bits(@floatCast(rng.normal()));

        var dsuh = try t.upload(suh);
        defer dsuh.free();
        var dsvh = try t.upload(svh);
        defer dsvh.free();
        var dsvh_ones = try t.upload(svh_ones);
        defer dsvh_ones.free();
        var dtr = try t.upload(words);
        defer dtr.free();
        var dxh_id = try t.upload(xh_id);
        defer dxh_id.free();
        var dx = try t.upload(x);
        defer dx.free();
        var dxh = try t.alloc(m * k * 2);
        defer dxh.free();
        var dy_dense = try t.alloc(m * n * 4);
        defer dy_dense.free();
        var dy_mm16 = try t.alloc(m * n * 4);
        defer dy_mm16.free();
        var dz = try t.alloc(2 * m * n * 4);
        defer dz.free();

        const st = exl3.stored(at(dtr), halves, n);

        // Identity weight-decode parity: both denseF16 and mm16F16 (rot=0, sk=1) match unpackMul24 + fwht 0-ULP.
        try m24.denseF16SubMs(&t.on, halves, .{
            .xh = at(dxh_id),
            .t = st.words,
            .stride_k = @intCast(st.stride_k),
            .stride_nb = @intCast(st.stride_nb),
            .svh = at(dsvh_ones),
            .y = at(dy_dense),
            .y_kind = 0,
            .m = m,
            .k = k,
            .n = n,
            .m0 = 0,
            .m_count = m,
            .nb0 = 0,
        }, t.stream.handle);
        try m24.mm16F16(&t.on, halves, .{
            .x = at(dxh_id),
            .suh = at(dsuh),
            .t = st.words,
            .stride_k = @intCast(st.stride_k),
            .stride_nb = @intCast(st.stride_nb),
            .svh = at(dsvh_ones),
            .y = at(dy_mm16),
            .z = at(dz),
            .flags = at(dflags),
            .n = n,
            .x_kind = 1,
            .y_kind = 0,
            .m = m,
            .k = k,
            .sk = 1,
            .rot = 0,
        }, t.stream.handle);
        try t.stream.synchronize();
        const got_id_dense = try rig.download(u32, dy_dense);
        defer gpa.free(got_id_dense);
        const got_id_mm16 = try rig.download(u32, dy_mm16);
        defer gpa.free(got_id_mm16);
        try std.testing.expectEqualSlices(u32, id_want, got_id_dense);
        try std.testing.expectEqualSlices(u32, id_want, got_id_mm16);

        // Random BF16 input parity: rotIn + denseF16 matches mm16F16 (rot=1, sk=1) 0-ULP bit-for-bit.
        try exl3.rotIn(&t.on, at(dx), 2, at(dsuh), at(dxh), m, k, t.stream.handle);
        try m24.denseF16SubMs(&t.on, halves, .{
            .xh = at(dxh),
            .t = st.words,
            .stride_k = @intCast(st.stride_k),
            .stride_nb = @intCast(st.stride_nb),
            .svh = at(dsvh),
            .y = at(dy_dense),
            .y_kind = 0,
            .m = m,
            .k = k,
            .n = n,
            .m0 = 0,
            .m_count = m,
            .nb0 = 0,
        }, t.stream.handle);
        try m24.mm16F16(&t.on, halves, .{
            .x = at(dx),
            .suh = at(dsuh),
            .t = st.words,
            .stride_k = @intCast(st.stride_k),
            .stride_nb = @intCast(st.stride_nb),
            .svh = at(dsvh),
            .y = at(dy_mm16),
            .z = at(dz),
            .flags = at(dflags),
            .n = n,
            .x_kind = 2,
            .y_kind = 0,
            .m = m,
            .k = k,
            .sk = 1,
            .rot = 1,
        }, t.stream.handle);
        try t.stream.synchronize();
        const got_f16 = try rig.download(u32, dy_dense);
        defer gpa.free(got_f16);
        const got_mm16 = try rig.download(u32, dy_mm16);
        defer gpa.free(got_mm16);
        try std.testing.expectEqualSlices(u32, got_f16, got_mm16);
    }
}

test "exl3 mul24: mm16F16Group (mixed K4+K6) and mm16List are bit-exact vs single kernels" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    if (!t.on.dense.wmma12) return error.SkipZigTest;
    var rng: rig.Rng = .{ .state = 0x9924 };
    var dflags = try t.alloc(m24.flags_cap * 4);
    defer dflags.free();
    try dflags.fill8(0);

    const m: usize = 8;
    const k: usize = 512;
    const n0: usize = 256;
    const n1: usize = 128;
    const w8 = fmt.Width{ .halves = 8 };
    const w12 = fmt.Width{ .halves = 12 };

    const suh0 = try exl3_test.randomHalves(&rng, k);
    defer gpa.free(suh0);
    const suh1 = try exl3_test.randomHalves(&rng, k);
    defer gpa.free(suh1);
    const svh0 = try exl3_test.randomHalves(&rng, n0);
    defer gpa.free(svh0);
    const svh1 = try exl3_test.randomHalves(&rng, n1);
    defer gpa.free(svh1);
    const t0_12 = try exl3_test.randomTrellis(&rng, w12, k, n0);
    defer gpa.free(t0_12);
    const t1_8 = try exl3_test.randomTrellis(&rng, w8, k, n1);
    defer gpa.free(t1_8);
    const x = try gpa.alloc(u16, m * k);
    defer gpa.free(x);
    for (x) |*v| v.* = rig.bf16Bits(@floatCast(rng.normal()));

    var dsuh0 = try t.upload(suh0);
    defer dsuh0.free();
    var dsuh1 = try t.upload(suh1);
    defer dsuh1.free();
    var dsvh0 = try t.upload(svh0);
    defer dsvh0.free();
    var dsvh1 = try t.upload(svh1);
    defer dsvh1.free();
    var dt0_12 = try t.upload(t0_12);
    defer dt0_12.free();
    var dt1_8 = try t.upload(t1_8);
    defer dt1_8.free();
    var dx = try t.upload(x);
    defer dx.free();
    var dref0 = try t.alloc(m * n0 * 2);
    defer dref0.free();
    var dref1 = try t.alloc(m * n1 * 2);
    defer dref1.free();
    var dy0 = try t.alloc(m * n0 * 2);
    defer dy0.free();
    var dy1 = try t.alloc(m * n1 * 2);
    defer dy1.free();
    var dz = try t.alloc(2 * m * (n0 + n1) * 4);
    defer dz.free();

    const st0 = exl3.stored(at(dt0_12), 12, n0);
    const st1 = exl3.stored(at(dt1_8), 8, n1);
    try m24.mm16F16(&t.on, 12, .{ .x = at(dx), .suh = at(dsuh0), .t = st0.words, .stride_k = @intCast(st0.stride_k), .stride_nb = @intCast(st0.stride_nb), .svh = at(dsvh0), .y = at(dref0), .z = at(dz), .flags = at(dflags), .n = n0, .x_kind = 2, .y_kind = 2, .m = m, .k = k, .sk = 2, .rot = 1 }, t.stream.handle);
    try m24.mm16F16(&t.on, 8, .{ .x = at(dx), .suh = at(dsuh1), .t = st1.words, .stride_k = @intCast(st1.stride_k), .stride_nb = @intCast(st1.stride_nb), .svh = at(dsvh1), .y = at(dref1), .z = at(dz), .flags = at(dflags), .n = n1, .x_kind = 2, .y_kind = 2, .m = m, .k = k, .sk = 2, .rot = 1 }, t.stream.handle);
    var mats: [4]m24.GroupMat = @splat(.{});
    mats[0] = .{ .suh = at(dsuh0), .t = st0.words, .stride_k = @intCast(st0.stride_k), .stride_nb = @intCast(st0.stride_nb), .svh = at(dsvh0), .y = at(dy0), .n = n0, .nb_off = 0, .k2 = 12 };
    mats[1] = .{ .suh = at(dsuh1), .t = st1.words, .stride_k = @intCast(st1.stride_k), .stride_nb = @intCast(st1.stride_nb), .svh = at(dsvh1), .y = at(dy1), .n = n1, .nb_off = n0 / 128, .k2 = 8 };
    try m24.mm16F16Group(&t.on, .{ .x = at(dx), .mats = mats, .z = at(dz), .flags = at(dflags), .count = 2, .x_kind = 2, .y_kind = 2, .m = m, .k = k, .sk = 2 }, (n0 + n1) / 128, t.stream.handle);
    const list_host = [_]i32{ 0, 1 };
    var dlist = try t.upload(list_host[0..]);
    defer dlist.free();
    var dy_list = try t.alloc(m * n0 * 2);
    defer dy_list.free();
    try m24.mm16List(&t.on, 12, .{ .x = at(dx), .suh = at(dsuh0), .t = st0.words, .stride_k = @intCast(st0.stride_k), .stride_nb = @intCast(st0.stride_nb), .svh = at(dsvh0), .y = at(dy_list), .z = at(dz), .flags = at(dflags), .n = n0, .x_kind = 2, .y_kind = 2, .m = m, .k = k, .sk = 2, .rot = 1 }, at(dlist), 2, t.stream.handle);
    try t.stream.synchronize();
    const r0 = try rig.download(u16, dref0);
    defer gpa.free(r0);
    const r1 = try rig.download(u16, dref1);
    defer gpa.free(r1);
    const g0 = try rig.download(u16, dy0);
    defer gpa.free(g0);
    const g1 = try rig.download(u16, dy1);
    defer gpa.free(g1);
    const gl0 = try rig.download(u16, dy_list);
    defer gpa.free(gl0);
    try std.testing.expectEqualSlices(u16, r0, g0);
    try std.testing.expectEqualSlices(u16, r1, g1);
    try std.testing.expectEqualSlices(u16, r0, gl0);
}

test "exl3 mul24: packMul24Nb matches raw bit-for-bit for mm16F16, denseF16, and prepackF16NbGroup on tested shapes" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    if (!t.on.dense.wmma12) return error.SkipZigTest;
    var rng: rig.Rng = .{ .state = 0x5A24 };
    var dflags = try t.alloc(m24.flags_cap * 4);
    defer dflags.free();
    try dflags.fill8(0);

    const m: usize = 8;
    const k: usize = 512;
    const n: usize = 256;
    const suh = try exl3_test.randomHalves(&rng, k);
    defer gpa.free(suh);
    const svh = try exl3_test.randomHalves(&rng, n);
    defer gpa.free(svh);
    const x = try gpa.alloc(u16, m * k);
    defer gpa.free(x);
    for (x) |*v| v.* = rig.bf16Bits(@floatCast(rng.normal()));

    var dsuh = try t.upload(suh);
    defer dsuh.free();
    var dsvh = try t.upload(svh);
    defer dsvh.free();
    var dx = try t.upload(x);
    defer dx.free();
    var dxh = try t.alloc(m * k * 2);
    defer dxh.free();
    var dy_raw = try t.alloc(m * n * 2);
    defer dy_raw.free();
    var dy_pk = try t.alloc(m * n * 2);
    defer dy_pk.free();
    var dz = try t.alloc(2 * m * n * 4);
    defer dz.free();
    try exl3.rotIn(&t.on, at(dx), 2, at(dsuh), at(dxh), m, k, t.stream.handle);

    for ([_]u8{ 8, 12 }) |halves| {
        const w = fmt.Width{ .halves = halves };
        const raw_words = try exl3_test.randomTrellis(&rng, w, k, n);
        defer gpa.free(raw_words);
        const pk_words = try gpa.alloc(i16, raw_words.len);
        defer gpa.free(pk_words);
        core.quant.exl3.packMul24Nb(std.mem.sliceAsBytes(raw_words), std.mem.sliceAsBytes(pk_words), k, n, halves);

        var dt_raw = try t.upload(raw_words);
        defer dt_raw.free();
        var dt_pk = try t.upload(pk_words);
        defer dt_pk.free();
        const st_raw = exl3.stored(at(dt_raw), halves, n);
        const mult: usize = if (halves == 8) 16 else 24;
        const pk_snb: c_longlong = @intCast(k * mult);

        try m24.mm16F16(&t.on, halves, .{ .x = at(dx), .suh = at(dsuh), .t = st_raw.words, .stride_k = @intCast(st_raw.stride_k), .stride_nb = @intCast(st_raw.stride_nb), .svh = at(dsvh), .y = at(dy_raw), .z = at(dz), .flags = at(dflags), .n = n, .x_kind = 2, .y_kind = 2, .m = m, .k = k, .sk = 2, .rot = 1 }, t.stream.handle);
        try m24.mm16F16(&t.on, halves, .{ .x = at(dx), .suh = at(dsuh), .t = at(dt_pk), .stride_k = @intCast(8 * 4 * @as(usize, halves)), .stride_nb = pk_snb, .svh = at(dsvh), .y = at(dy_pk), .z = at(dz), .flags = at(dflags), .n = n, .x_kind = 2, .y_kind = 2, .m = m, .k = k, .sk = 2, .rot = 1 }, t.stream.handle);
        try t.stream.synchronize();
        const r2 = try rig.download(u16, dy_raw);
        defer gpa.free(r2);
        const g2 = try rig.download(u16, dy_pk);
        defer gpa.free(g2);
        try std.testing.expectEqualSlices(u16, r2, g2);

        try m24.denseF16SubMs(&t.on, halves, .{ .xh = at(dxh), .t = st_raw.words, .stride_k = @intCast(st_raw.stride_k), .stride_nb = @intCast(st_raw.stride_nb), .svh = at(dsvh), .y = at(dy_raw), .y_kind = 2, .m = m, .k = k, .n = n, .m0 = 0, .m_count = m, .nb0 = 0 }, t.stream.handle);
        try m24.denseF16SubMs(&t.on, halves, .{ .xh = at(dxh), .t = at(dt_pk), .stride_k = @intCast(8 * 4 * @as(usize, halves)), .stride_nb = pk_snb, .svh = at(dsvh), .y = at(dy_pk), .y_kind = 2, .m = m, .k = k, .n = n, .m0 = 0, .m_count = m, .nb0 = 0 }, t.stream.handle);
        try t.stream.synchronize();
        const r4 = try rig.download(u16, dy_raw);
        defer gpa.free(r4);
        const g4 = try rig.download(u16, dy_pk);
        defer gpa.free(g4);
        try std.testing.expectEqualSlices(u16, r4, g4);

        var db_raw = try t.alloc(k * n * 2);
        defer db_raw.free();
        var db_pk = try t.alloc(k * n * 2);
        defer db_pk.free();
        try m24.prepackF16NbGroup(&t.on, halves, .{ .t = .{ st_raw.words, 0, 0, 0 }, .b = .{ at(db_raw), 0, 0, 0 }, .stride_k = .{ @intCast(st_raw.stride_k), 0, 0, 0 }, .n_nb = .{ n / 128, 0, 0, 0 }, .n_k16 = k / 16, .count = 1 }, t.stream.handle);
        try m24.prepackF16NbGroup(&t.on, halves, .{ .t = .{ at(dt_pk), 0, 0, 0 }, .b = .{ at(db_pk), 0, 0, 0 }, .stride_k = .{ @intCast(8 * 4 * @as(usize, halves)), 0, 0, 0 }, .n_nb = .{ n / 128, 0, 0, 0 }, .n_k16 = k / 16, .count = 1 }, t.stream.handle);
        try t.stream.synchronize();
        const r5 = try rig.download(u16, db_raw);
        defer gpa.free(r5);
        const g5 = try rig.download(u16, db_pk);
        defer gpa.free(g5);
        try std.testing.expectEqualSlices(u16, r5, g5);
    }
}
