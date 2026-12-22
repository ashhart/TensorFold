// Synthetic GPU EXL3 dense, FFN, and pruned MoE bit-exact row-invariance self-tests for NemoChonk CUDA.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const nc = @import("nemochonk_cuda");
const selftest = @import("selftest_cuda.zig");

const Ref = nc.kernels.Ref;
const fmt = core.exl3_format;
const bf16ToF32 = selftest.bf16ToF32;
const compareF32 = selftest.compareF32;
const compareBf16ToF32 = selftest.compareBf16ToF32;

fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    const lsb = (u >> 16) & 1;
    return @truncate((u +% 0x7FFF +% lsb) >> 16);
}

fn f32ToF16Bits(x: f32) u16 {
    return @bitCast(@as(f16, @floatCast(x)));
}

fn diffU16(a: []const u16, b: []const u16) usize {
    std.debug.assert(a.len == b.len);
    var n: usize = 0;
    for (a, b) |av, bv| if (av != bv) {
        n += 1;
    };
    return n;
}

fn diffF32Bits(a: []const f32, b: []const f32) usize {
    std.debug.assert(a.len == b.len);
    var n: usize = 0;
    for (a, b) |av, bv| if (@as(u32, @bitCast(av)) != @as(u32, @bitCast(bv))) {
        n += 1;
    };
    return n;
}

fn fwht128F64(v: *[128]f64) void {
    var len: usize = 1;
    while (len < 128) : (len <<= 1) {
        var i: usize = 0;
        while (i < 128) : (i += len * 2) {
            for (0..len) |j| {
                const a = v[i + j];
                const b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const sc: f64 = 1.0 / @sqrt(128.0);
    for (v) |*x| x.* *= sc;
}

fn unpackTransposedF16(gpa: std.mem.Allocator, bits: u8, trellis_bytes: []const u8, N: u32, K: u32) ![]f16 {
    const tr_i16 = std.mem.bytesAsSlice(i16, @as([]align(2) const u8, @alignCast(trellis_bytes)));
    const wq = try gpa.alloc(f16, @as(usize, K) * N);
    defer gpa.free(wq);
    fmt.unpack(.{ .halves = if (bits == 3) 6 else 8 }, .mcg, tr_i16, K / 16, N / 16, wq);
    const wt = try gpa.alloc(f16, @as(usize, N) * K);
    for (0..K) |ki| {
        const row = wq[ki * N ..][0..N];
        for (0..N) |ni| wt[ni * K + ki] = row[ni];
    }
    return wt;
}

fn refDenseF64(
    gpa: std.mem.Allocator,
    x_bf16: []const u16,
    suh_f16: []const f16,
    svh_f16: []const f16,
    w_deq_f16: []const f16,
    rows: u32,
    N: u32,
    K: u32,
) ![]f32 {
    const out = try gpa.alloc(f32, @as(usize, rows) * N);
    const x_rot = try gpa.alloc(f64, @as(usize, rows) * K);
    defer gpa.free(x_rot);
    for (0..rows) |r| {
        var b: usize = 0;
        while (b < K) : (b += 128) {
            var blk: [128]f64 = undefined;
            for (0..128) |j| blk[j] = @as(f64, bf16ToF32(x_bf16[r * K + b + j])) * @as(f64, @floatCast(suh_f16[b + j]));
            fwht128F64(&blk);
            for (0..128) |j| x_rot[r * K + b + j] = @as(f64, @floatCast(@as(f16, @floatCast(blk[j]))));
        }
    }
    const raw = try gpa.alloc(f64, N);
    defer gpa.free(raw);
    for (0..rows) |r| {
        for (0..N) |n| {
            var acc: f64 = 0;
            for (0..K) |ki| acc += x_rot[r * K + ki] * @as(f64, @floatCast(w_deq_f16[n * K + ki]));
            raw[n] = acc;
        }
        var b: usize = 0;
        while (b < N) : (b += 128) {
            var blk: [128]f64 = undefined;
            for (0..128) |j| blk[j] = raw[b + j];
            fwht128F64(&blk);
            for (0..128) |j| out[r * N + b + j] = @floatCast(blk[j] * @as(f64, @floatCast(svh_f16[b + j])));
        }
    }
    return out;
}

fn checkDenseAndFfn(gpa: std.mem.Allocator, d: *const cuda.Driver, stream: cuda.Stream, k: *const nc.kernels.Kernels, rng: *std.Random) !void {
    const K: u32 = 1024;
    const N: u32 = 1024;
    const max_r: u32 = 128;

    const h_x = try gpa.alloc(u16, max_r * K);
    defer gpa.free(h_x);
    for (h_x) |*v| v.* = f32ToBf16((rng.float(f32) - 0.5) * 2.0);
    var d_x = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(h_x));
    defer d_x.free();

    const h_suh = try gpa.alloc(f16, K);
    defer gpa.free(h_suh);
    const h_svh = try gpa.alloc(f16, N);
    defer gpa.free(h_svh);
    for (h_suh) |*v| v.* = @floatCast(if (rng.boolean()) @as(f32, 1.0) else -1.0);
    for (h_svh) |*v| v.* = @floatCast(0.5 + rng.float(f32));
    var d_suh = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(h_suh));
    defer d_suh.free();
    var d_svh = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(h_svh));
    defer d_svh.free();

    var d_x_rot = try cuda.DeviceBuffer.alloc(d, max_r * K * 2);
    defer d_x_rot.free();
    var d_sums = try cuda.DeviceBuffer.alloc(d, 1024 * N * 4);
    defer d_sums.free();
    var d_y = try cuda.DeviceBuffer.alloc(d, max_r * N * 2);
    defer d_y.free();
    var d_act = try cuda.DeviceBuffer.alloc(d, max_r * N * 2);
    defer d_act.free();
    const scr = nc.kernel_types.Exl3ScratchRefs{ .x_rot = Ref.fromBuf(d_x_rot), .sums = Ref.fromBuf(d_sums) };

    for ([_]u8{ 4, 3 }) |bits| {
        const tile_b: usize = if (bits == 4) 128 else 96;
        const tr_bytes = (K / 16) * (N / 16) * tile_b;
        const h_tr = try gpa.alignedAlloc(u8, .@"2", tr_bytes);
        defer gpa.free(h_tr);
        rng.bytes(h_tr);
        var d_tr = try cuda.DeviceBuffer.fromHost(d, h_tr);
        defer d_tr.free();

        const ew = nc.kernel_types.Exl3DenseWeight{
            .trellis = Ref.fromBuf(d_tr),
            .suh = Ref.fromBuf(d_suh),
            .svh = Ref.fromBuf(d_svh),
            .N = N,
            .K = K,
            .ks = @as(u64, N / 16) * tile_b,
            .ns = tile_b,
            .bits = bits,
        };

        // Decode trellis on CPU with core.exl3_format so FP64 reference is independent of GPU kernels.
        const h_deq = try unpackTransposedF16(gpa, bits, h_tr, N, K);
        defer gpa.free(h_deq);
        const h_ref = try refDenseF64(gpa, h_x, h_suh, h_svh, h_deq, max_r, N, K);
        defer gpa.free(h_ref);

        const h_y = try gpa.alloc(u16, max_r * N);
        defer gpa.free(h_y);
        const h_r16 = try gpa.alloc(u16, 16 * N);
        defer gpa.free(h_r16);
        try nc.kernels_exl3.Ops.dense(k, stream, Ref.fromBuf(d_x), ew, Ref.fromBuf(d_y), scr, 16, K, N);
        try stream.synchronize();
        try d_y.download(0, std.mem.sliceAsBytes(h_r16));

        // Verify dense EXL3 across decode (1,4,8,16), chunked (17,48), and exact p64 prefill (49,55,64,128).
        for ([_]u32{ 1, 4, 8, 16, 17, 48, 49, 55, 64, 128 }) |rows| {
            try nc.kernels_exl3.Ops.dense(k, stream, Ref.fromBuf(d_x), ew, Ref.fromBuf(d_y), scr, rows, K, N);
            try stream.synchronize();
            try d_y.download(0, std.mem.sliceAsBytes(h_y[0 .. rows * N]));
            const p = compareBf16ToF32(h_y[0 .. rows * N], h_ref[0 .. rows * N]);
            const cmp_r = @min(rows, 16);
            const diff_bits = diffU16(h_y[0 .. cmp_r * N], h_r16[0 .. cmp_r * N]);
            if (diff_bits != 0) {
                std.debug.print("  FAIL EXL3 k{d} dense drift at rows={d} vs rows=16: {d} differing bf16 elems\n", .{ bits, rows, diff_bits });
                return error.SelfTestFailed;
            }
            if (rows == 1 or rows == 16 or rows == 48 or rows == 49 or rows == 64 or rows == 128) {
                std.debug.print("  EXL3 k{d} dense rows={d:<3} vs FP64: cos={d:.6}, max_abs={d:.5}, rmse={d:.5}; vs r16 diff_bits={d}\n", .{
                    bits, rows, p.cos, p.max_abs, p.rmse, diff_bits,
                });
            }
            if (p.cos < 0.9999) return error.SelfTestFailed;
        }

        // Verify fused denseFfn bitwise equality across rows=1,4,8,16,48,49,64,128 (crossing 48/49 seam).
        const h_ffn_r16 = try gpa.alloc(u16, 16 * N);
        defer gpa.free(h_ffn_r16);
        const h_ffn_r16_f = try gpa.alloc(f32, 16 * N);
        defer gpa.free(h_ffn_r16_f);
        try nc.kernels_exl3.Ops.denseFfn(k, stream, Ref.fromBuf(d_x), ew, ew, Ref.fromBuf(d_y), scr, Ref.fromBuf(d_act), 16, 16.0);
        try stream.synchronize();
        try d_y.download(0, std.mem.sliceAsBytes(h_ffn_r16));
        for (h_ffn_r16, h_ffn_r16_f) |b, *fv| fv.* = bf16ToF32(b);

        for ([_]u32{ 1, 4, 8, 16, 48, 49, 64, 128 }) |rows| {
            try nc.kernels_exl3.Ops.denseFfn(k, stream, Ref.fromBuf(d_x), ew, ew, Ref.fromBuf(d_y), scr, Ref.fromBuf(d_act), rows, 16.0);
            try stream.synchronize();
            try d_y.download(0, std.mem.sliceAsBytes(h_y[0 .. rows * N]));
            const cmp_r = @min(rows, 16);
            const diff_bits = diffU16(h_y[0 .. cmp_r * N], h_ffn_r16[0 .. cmp_r * N]);
            const pf = compareBf16ToF32(h_y[0 .. cmp_r * N], h_ffn_r16_f[0 .. cmp_r * N]);
            if (rows == 1 or rows == 48 or rows == 49 or rows == 64 or rows == 128) {
                std.debug.print("  EXL3 k{d} denseFfn rows={d:<3} vs rows=16: cos={d:.6}, max_abs={d:.5}, diff_bits={d}\n", .{
                    bits, rows, pf.cos, pf.max_abs, diff_bits,
                });
            }
            if (diff_bits != 0) {
                std.debug.print("  FAIL EXL3 k{d} denseFfn rows={d} drifted from rows=16 ({d} differing bf16 elems)\n", .{ bits, rows, diff_bits });
                return error.SelfTestFailed;
            }
        }
    }
}

fn checkDenseServedSeam(gpa: std.mem.Allocator, d: *const cuda.Driver, stream: cuda.Stream, k: *const nc.kernels.Kernels, rng: *std.Random) !void {
    // Served Nano shapes covering splits=4 (768x3072), splits=2 (3072x3072), splits=1 (12288x3072) across strips.
    const shapes = [_]struct { n: u32, k: u32 }{
        .{ .n = 768, .k = 3072 },
        .{ .n = 3072, .k = 3072 },
        .{ .n = 12288, .k = 3072 },
    };
    const max_r: u32 = 1025;
    for (shapes) |sh| {
        const K = sh.k;
        const N = sh.n;
        const h_x = try gpa.alloc(u16, max_r * K);
        defer gpa.free(h_x);
        for (0..64) |r| for (0..K) |ki| {
            h_x[r * K + ki] = f32ToBf16((rng.float(f32) - 0.5) * 2.0);
        };
        for (64..max_r) |r| @memcpy(h_x[r * K ..][0..K], h_x[(r % 64) * K ..][0..K]);
        var d_x = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(h_x));
        defer d_x.free();

        const h_suh = try gpa.alloc(f16, K);
        defer gpa.free(h_suh);
        const h_svh = try gpa.alloc(f16, N);
        defer gpa.free(h_svh);
        for (h_suh) |*v| v.* = @floatCast(if (rng.boolean()) @as(f32, 1.0) else -1.0);
        for (h_svh) |*v| v.* = @floatCast(0.5 + rng.float(f32));
        var d_suh = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(h_suh));
        defer d_suh.free();
        var d_svh = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(h_svh));
        defer d_svh.free();

        var d_x_rot = try cuda.DeviceBuffer.alloc(d, max_r * K * 2);
        defer d_x_rot.free();
        var d_sums = try cuda.DeviceBuffer.alloc(d, 1024 * N * 4);
        defer d_sums.free();
        var d_y = try cuda.DeviceBuffer.alloc(d, max_r * N * 2);
        defer d_y.free();
        const scr = nc.kernel_types.Exl3ScratchRefs{ .x_rot = Ref.fromBuf(d_x_rot), .sums = Ref.fromBuf(d_sums) };

        for ([_]u8{ 4, 3 }) |bits| {
            const tile_b: usize = if (bits == 4) 128 else 96;
            const tr_bytes = (K / 16) * (N / 16) * tile_b;
            const h_tr = try gpa.alloc(u8, tr_bytes);
            defer gpa.free(h_tr);
            rng.bytes(h_tr);
            var d_tr = try cuda.DeviceBuffer.fromHost(d, h_tr);
            defer d_tr.free();
            const ew = nc.kernel_types.Exl3DenseWeight{
                .trellis = Ref.fromBuf(d_tr),
                .suh = Ref.fromBuf(d_suh),
                .svh = Ref.fromBuf(d_svh),
                .N = N,
                .K = K,
                .ks = @as(u64, N / 16) * tile_b,
                .ns = tile_b,
                .bits = bits,
            };

            const h_r1 = try gpa.alloc(u16, N);
            defer gpa.free(h_r1);
            try nc.kernels_exl3.Ops.dense(k, stream, Ref.fromBuf(d_x), ew, Ref.fromBuf(d_y), scr, 1, K, N);
            try stream.synchronize();
            try d_y.download(0, std.mem.sliceAsBytes(h_r1));

            const h_y = try gpa.alloc(u16, max_r * N);
            defer gpa.free(h_y);
            for ([_]u32{ 48, 49, 257, 513, 1025 }) |rows| {
                try nc.kernels_exl3.Ops.dense(k, stream, Ref.fromBuf(d_x), ew, Ref.fromBuf(d_y), scr, rows, K, N);
                try stream.synchronize();
                try d_y.download(0, std.mem.sliceAsBytes(h_y[0 .. rows * N]));
                const d0 = diffU16(h_y[0..N], h_r1);
                const tail_idx: usize = if (rows == 1025) 1024 else if (rows == 513) 512 else if (rows == 257) 256 else 0;
                const dt = diffU16(h_y[tail_idx * N ..][0..N], h_r1);
                if (rows == 48 or rows == 49 or rows == 1025) {
                    std.debug.print("  EXL3 k{d} served {d}x{d} rows={d:<4} vs r=1: row0 diff_bits={d}, tail(r{d}) diff_bits={d}\n", .{
                        bits, N, K, rows, d0, tail_idx, dt,
                    });
                }
                if (d0 != 0 or dt != 0) {
                    std.debug.print("  FAIL EXL3 k{d} served {d}x{d} rows={d} drifted (row0={d}, tail={d})\n", .{ bits, N, K, rows, d0, dt });
                    return error.SelfTestFailed;
                }
            }
        }
    }
}

fn checkPrunedMoe(gpa: std.mem.Allocator, d: *const cuda.Driver, stream: cuda.Stream, k: *const nc.kernels.Kernels, rng: *std.Random) !void {
    const E: u32 = 8;
    const L: u32 = 768;
    const topk: u32 = 2;
    const max_r: u32 = 65;
    const max_p: u32 = max_r * topk;
    const active_is = [E]u32{ 0, 1, 127, 128, 129, 255, 256, 384 };
    const padded_is = [E]u32{ 128, 128, 128, 128, 256, 256, 256, 384 };
    const max_pad: u32 = 384;

    const h_x = try gpa.alloc(u16, max_r * L);
    defer gpa.free(h_x);
    for (h_x) |*v| v.* = f32ToBf16((rng.float(f32) - 0.5) * 2.0);
    var d_x = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(h_x));
    defer d_x.free();

    const h_suh = try gpa.alloc(f16, L);
    defer gpa.free(h_suh);
    for (h_suh) |*v| v.* = @floatCast(if (rng.boolean()) @as(f32, 1.0) else -1.0);
    var d_w1_suh = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(h_suh));
    defer d_w1_suh.free();

    const h_tids = try gpa.alloc(u32, max_p);
    defer gpa.free(h_tids);
    const h_tw = try gpa.alloc(f32, max_p);
    defer gpa.free(h_tw);
    for (0..max_r) |r| {
        // Slot 0 hits expert 7 across all 65 rows (crossing bmax=64 split); slot 1 spans active_i 0..256.
        h_tids[r * topk + 0] = E - 1;
        h_tids[r * topk + 1] = @intCast(r % (E - 1));
        h_tw[r * topk + 0] = 0.6;
        h_tw[r * topk + 1] = 0.4;
    }
    var d_tids = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(h_tids));
    defer d_tids.free();
    var d_tw = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(h_tw));
    defer d_tw.free();

    var d_x_rot = try cuda.DeviceBuffer.alloc(d, max_r * L * 2);
    defer d_x_rot.free();
    var d_x_sorted = try cuda.DeviceBuffer.alloc(d, max_p * L * 2);
    defer d_x_sorted.free();
    var d_sums = try cuda.DeviceBuffer.alloc(d, 16 * topk * @max(L, max_pad) * 4);
    defer d_sums.free();
    var d_act_rot = try cuda.DeviceBuffer.alloc(d, max_p * max_pad * 2);
    defer d_act_rot.free();
    var d_xp_out = try cuda.DeviceBuffer.alloc(d, max_p * L * 2);
    defer d_xp_out.free();
    var d_buckets = try cuda.DeviceBuffer.alloc(d, (E + max_p / 8 + 64) * 16);
    defer d_buckets.free();
    var d_bpairs = try cuda.DeviceBuffer.alloc(d, max_p * 4);
    defer d_bpairs.free();
    var d_where = try cuda.DeviceBuffer.alloc(d, max_p * 4);
    defer d_where.free();
    var d_bcount = try cuda.DeviceBuffer.alloc(d, 64);
    defer d_bcount.free();
    var d_lat_sum = try cuda.DeviceBuffer.alloc(d, max_r * L * 4);
    defer d_lat_sum.free();
    const scr = nc.kernel_types.Exl3MoeScratchRefs{
        .x_rot = Ref.fromBuf(d_x_rot),
        .x_sorted = Ref.fromBuf(d_x_sorted),
        .sums = Ref.fromBuf(d_sums),
        .act_rot = Ref.fromBuf(d_act_rot),
        .xp_out = Ref.fromBuf(d_xp_out),
        .buckets = Ref.fromBuf(d_buckets),
        .bpairs = Ref.fromBuf(d_bpairs),
        .where = Ref.fromBuf(d_where),
        .bcount = Ref.fromBuf(d_bcount),
        .lat_sum = Ref.fromBuf(d_lat_sum),
    };

    for ([_]u8{ 4, 3 }) |bits| {
        const tile_b: usize = if (bits == 4) 128 else 96;
        const pair_b: usize = tile_b * 2;
        var total_b: usize = 0;
        for (padded_is) |pad| total_b += try nc.weights_exl3.checkedExpertSlabBytes(L, pad, tile_b);
        const h_slab = try gpa.alloc(u8, total_b);
        defer gpa.free(h_slab);
        rng.bytes(h_slab);

        var slab = try cuda.DeviceBuffer.alloc(d, total_b);
        defer slab.free();
        var descs: [E]nc.kernel_types.Exl3ExpertDesc = undefined;
        var off: usize = 0;
        for (0..E) |ei| {
            const pad: usize = padded_is[ei];
            const l_tiles: usize = L / 16;
            const p_tiles: usize = pad / 16;
            const tr_b = l_tiles * p_tiles * tile_b;
            const o_w1_tr = off;
            off = (off + tr_b + 255) & ~@as(usize, 255);
            const o_w2_tr = off;
            off = (off + tr_b + 255) & ~@as(usize, 255);
            const o_w1_sv = off;
            for (0..pad) |j| std.mem.writeInt(u16, h_slab[o_w1_sv + j * 2 ..][0..2], f32ToF16Bits(0.5 + 0.25 * @as(f32, @floatFromInt(j % 4))), .little);
            off = (off + pad * 2 + 255) & ~@as(usize, 255);
            const o_w2_su = off;
            for (0..pad) |j| std.mem.writeInt(u16, h_slab[o_w2_su + j * 2 ..][0..2], f32ToF16Bits(if (j % 2 == 0) 1.0 else -1.0), .little);
            off = (off + pad * 2 + 255) & ~@as(usize, 255);
            const o_w2_sv = off;
            for (0..L) |j| std.mem.writeInt(u16, h_slab[o_w2_sv + j * 2 ..][0..2], f32ToF16Bits(0.5 + 0.25 * @as(f32, @floatFromInt(j % 4))), .little);
            off = (off + L * 2 + 255) & ~@as(usize, 255);

            descs[ei] = .{
                .w1_trellis = slab.ptr + o_w1_tr,
                .w2_trellis = slab.ptr + o_w2_tr,
                .w1_svh = slab.ptr + o_w1_sv,
                .w2_suh = slab.ptr + o_w2_su,
                .w2_svh = slab.ptr + o_w2_sv,
                .active_i = active_is[ei],
                .padded_i = @intCast(pad),
                .w1_n_stride = l_tiles * pair_b,
                .w2_n_stride = p_tiles * pair_b,
            };
        }
        try slab.upload(0, h_slab);
        var d_tbl = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(&descs));
        defer d_tbl.free();

        const mw = nc.kernel_types.Exl3MoeWeight{
            .slab = slab,
            .table = d_tbl,
            .w1_suh = Ref.fromBuf(d_w1_suh),
            .max_padded_i = max_pad,
            .e_lo = 0,
            .e_count = E,
            .bits = bits,
        };

        const ref_r16 = try gpa.alloc(f32, 16 * L);
        defer gpa.free(ref_r16);
        try nc.kernels_exl3.Ops.routedMoeLocal(k, stream, Ref.fromBuf(d_x), Ref.fromBuf(d_tids), Ref.fromBuf(d_tw), &mw, scr, 16, L, E, topk, 16.0);
        try stream.synchronize();
        try d_lat_sum.download(0, std.mem.sliceAsBytes(ref_r16));

        // Also compute row 64 solo (rows=1) to verify the 65th row in the second p64 bucket is bitwise identical.
        const ref_row64 = try gpa.alloc(f32, L);
        defer gpa.free(ref_row64);
        try nc.kernels_exl3.Ops.routedMoeLocal(
            k,
            stream,
            Ref.fromBuf(d_x).at(64 * L * 2),
            Ref.fromBuf(d_tids).at(64 * topk * 4),
            Ref.fromBuf(d_tw).at(64 * topk * 4),
            &mw,
            scr,
            1,
            L,
            E,
            topk,
            16.0,
        );
        try stream.synchronize();
        try d_lat_sum.download(0, std.mem.sliceAsBytes(ref_row64));

        const got = try gpa.alloc(f32, max_r * L);
        defer gpa.free(got);
        for ([_]u32{ 1, 4, 8, 16, 17, 32, 49, 64, 65 }) |rows| {
            try nc.kernels_exl3.Ops.routedMoeLocal(k, stream, Ref.fromBuf(d_x), Ref.fromBuf(d_tids), Ref.fromBuf(d_tw), &mw, scr, rows, L, E, topk, 16.0);
            try stream.synchronize();
            try d_lat_sum.download(0, std.mem.sliceAsBytes(got[0 .. rows * L]));
            const cmp_r = @min(rows, 16);
            const diff_bits = diffF32Bits(got[0 .. cmp_r * L], ref_r16[0 .. cmp_r * L]);
            const p = compareF32(got[0 .. cmp_r * L], ref_r16[0 .. cmp_r * L]);
            const d64: usize = if (rows == 65) diffF32Bits(got[64 * L ..][0..L], ref_row64) else 0;
            std.debug.print("  EXL3 k{d} pruned MoE L={d} rows={d:<2} vs r16 (active_i=0..384): cos={d:.6}, max_abs={d:.6}, diff_bits={d}", .{
                bits, L, rows, p.cos, p.max_abs, diff_bits,
            });
            if (rows == 65) std.debug.print(", row64_vs_r1_diff_bits={d}", .{d64});
            std.debug.print("\n", .{});
            if (diff_bits != 0 or d64 != 0) {
                std.debug.print("  FAIL EXL3 k{d} MoE rows={d} drifted (diff_bits={d}, row64={d})\n", .{ bits, rows, diff_bits, d64 });
                return error.SelfTestFailed;
            }
        }
    }
}

pub fn run(gpa: std.mem.Allocator, d: *const cuda.Driver, stream: cuda.Stream, k: *nc.kernels.Kernels, rng: *std.Random) !void {
    // Confirm EXL3 modules remained unloaded during the entire BF16/MXFP4 selftest.
    if (k.exl3_loaded != null) return error.SelfTestFailed;
    try k.loadExl3(d);
    if (k.exl3_loaded == null) return error.SelfTestFailed;
    std.debug.print("  EXL3 lazy module init verified (unloaded during BF16/MXFP4, loaded on demand)\n", .{});
    try checkDenseAndFfn(gpa, d, stream, k, rng);
    try checkDenseServedSeam(gpa, d, stream, k, rng);
    try checkPrunedMoe(gpa, d, stream, k, rng);
}
