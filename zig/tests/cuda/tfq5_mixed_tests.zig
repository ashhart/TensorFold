//! CUDA TFQ5 mixed-rowblk (`FLAG_PER_ROWBLK_RATE`) and fused MoE (plus EP-in-TP=2/4) parity tests.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const fmt = cuda.tfq3_format;
const tf5fmt = fmt.tfq5;
const tp = fmt.tfq_tp;
const tf5 = cuda.tfq5;

fn cosine(a: []const f64, b: []const f64) f64 {
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    for (a, b) |x, y| {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    return if (na == 0 or nb == 0) 0 else dot / (@sqrt(na) * @sqrt(nb));
}

fn readF32Row(buf: []const u8, row: usize, stride: usize, n: usize, out: []f64) void {
    const base = row * stride * 4;
    for (0..n) |i| {
        const u = std.mem.readInt(u32, buf[base + i * 4 ..][0..4], .little);
        out[i] = @floatCast(@as(f32, @bitCast(u)));
    }
}

fn readBf16Row(buf: []const u8, row: usize, stride: usize, n: usize, out: []f64) void {
    const base = row * stride * 2;
    for (0..n) |i| {
        const b = std.mem.readInt(u16, buf[base + i * 2 ..][0..2], .little);
        out[i] = @floatCast(@as(f32, @bitCast(@as(u32, b) << 16)));
    }
}

/// 2-8 rows in one `matvecDecode` (the multi-row kernel) against each row's one-row launch, byte for byte (#6326).
pub fn expectRowsEqualSolo(gpu: check.Gpu, k5: *tf5.Kernels, stream: cuda.Stream, w: tf5.DenseWeight, x_bf16: u64, what: []const u8) !void {
    const a = gpu.gpa;
    const n: usize = w.n;
    var dy = try cuda.DeviceBuffer.alloc(gpu.d, 2 * 8 * n * 2);
    defer dy.free();
    const got = try a.alloc(u8, 2 * 8 * n * 2);
    defer a.free(got);
    defer k5.rows_per_block = null;
    for ([_]?u32{ null, 2, 3, 8 }) |per_block| for (2..9) |rows| {
        k5.rows_per_block = per_block;
        try k5.matvecDecode(stream, w, x_bf16, w.k, dy.ptr, n, rows, 0, false, false);
        k5.rows_per_block = null;
        for (0..rows) |r| try k5.matvecDecode(stream, w, x_bf16 + r * w.k * 2, w.k, dy.ptr + (8 + r) * n * 2, n, 1, 0, false, false);
        try stream.synchronize();
        try dy.download(0, got);
        const want = got[8 * n * 2 ..][0 .. rows * n * 2];
        if (std.mem.indexOfDiff(u8, got[0 .. rows * n * 2], want)) |at| {
            try check.expect(false, "TFQ5 {s}: {d} rows ({?d} a block) differ from one-row launches at byte {d}", .{ what, rows, per_block, at });
        }
    };
}

pub fn testMixedRowblkParity(
    gpu: check.Gpu,
    k5: *tf5.Kernels,
    tables: tf5.UploadedTables,
    stream: cuda.Stream,
    sm: u32,
) !void {
    const a = gpu.gpa;
    const n: u32 = 512;
    const k: u32 = 512;
    const rows: usize = 129;
    const ldo: usize = n + 64;
    const rates = [_]u8{ 3, 6, 9, 10 };
    const nbc: u64 = k >> 7;
    var offs: [rates.len + 1]u64 = undefined;
    offs[0] = 0;
    for (rates, 0..) |r, br| offs[br + 1] = offs[br] + nbc * 256 * @as(u64, r);
    const total_words: usize = @intCast(offs[rates.len]);
    const ns: usize = @intCast(tf5fmt.matScales(n, k));

    var prng = std.Random.DefaultPrng.init(0x43554D58);
    const rng = prng.random();
    const words = try a.alloc(u32, total_words);
    defer a.free(words);
    for (words) |*w| w.* = rng.int(u32);
    const scales = try a.alloc(u16, ns);
    defer a.free(scales);
    for (scales) |*s| s.* = @bitCast(@as(f16, @floatCast(0.04 + rng.float(f32) * 0.16)));
    const su = try a.alloc(u16, k);
    defer a.free(su);
    for (su) |*s| s.* = @bitCast(@as(f16, @floatCast(0.5 + rng.float(f32) * 1.0)));
    const sv = try a.alloc(u16, n);
    defer a.free(sv);
    for (sv) |*s| s.* = @bitCast(@as(f16, @floatCast(0.5 + rng.float(f32) * 1.0)));
    const x_f32 = try a.alloc(f32, rows * @as(usize, k));
    defer a.free(x_f32);
    const x_bf16 = try a.alloc(u16, x_f32.len);
    defer a.free(x_bf16);
    for (0..x_f32.len) |i| {
        const v = (rng.float(f32) * 2.0 - 1.0) * 1.25;
        const bits: u32 = @bitCast(v);
        const bf: u16 = @intCast((bits +% 0x7FFF +% ((bits >> 16) & 1)) >> 16);
        x_bf16[i] = bf;
        x_f32[i] = @bitCast(@as(u32, bf) << 16);
    }

    const pw = tf5fmt.buildCanonicalPwV5();
    const check_rows = [_]usize{ 0, 1, 16, 63, 64, 128 };
    var ref_rows: [check_rows.len][512]f64 = undefined;
    for (check_rows, 0..) |r_idx, ci| {
        try tf5fmt.matvecRefMixed(words, scales, n, k, &rates, &offs, &pw.lut_fp16, su, sv, x_f32[r_idx * k ..][0..k], &ref_rows[ci]);
    }

    var dw = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(words));
    defer dw.free();
    var ds = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(scales));
    defer ds.free();
    var dsu = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(su));
    defer dsu.free();
    var dsv = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(sv));
    defer dsv.free();
    var drates = try cuda.DeviceBuffer.fromHost(gpu.d, &rates);
    defer drates.free();
    var doffs = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(&offs));
    defer doffs.free();
    var dx_f32 = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(x_f32));
    defer dx_f32.free();
    var dx_bf16 = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(x_bf16));
    defer dx_bf16.free();
    var dy_f32 = try cuda.DeviceBuffer.alloc(gpu.d, rows * ldo * 4);
    defer dy_f32.free();
    var dy_bf16 = try cuda.DeviceBuffer.alloc(gpu.d, rows * ldo * 2);
    defer dy_bf16.free();

    const w: tf5.DenseWeight = .{
        .words = dw.ptr,
        .scales = ds.ptr,
        .lut_fp16 = tables.lutFp16Ptr(),
        .lut_e4m3 = tables.lutE4m3Ptr(),
        .su = dsu.ptr,
        .sv = dsv.ptr,
        .rowblk_rates = drates.ptr,
        .rowblk_word_offs = doffs.ptr,
        .n = n,
        .k = k,
        .rate_x2 = 0,
    };

    var got: [512]f64 = undefined;
    try k5.matvecDecode(stream, w, dx_f32.ptr, k, dy_f32.ptr, ldo, 2, 1, true, true);
    try stream.synchronize();
    const dec_bytes = try a.alloc(u8, 2 * ldo * 4);
    defer a.free(dec_bytes);
    try dy_f32.download(0, dec_bytes);
    readF32Row(dec_bytes, 0, ldo, n, &got);
    const cos_d1 = cosine(&got, &ref_rows[0]);
    try check.expect(cos_d1 >= 0.999999, "TFQ5 mixed decode split1: cos={d:.7}", .{cos_d1});

    try k5.matvecDecode(stream, w, dx_f32.ptr, k, dy_f32.ptr, ldo, 2, 4, true, true);
    try stream.synchronize();
    try dy_f32.download(0, dec_bytes);
    readF32Row(dec_bytes, 1, ldo, n, &got);
    const cos_d4 = cosine(&got, &ref_rows[1]);
    try check.expect(cos_d4 >= 0.999999, "TFQ5 mixed decode split4: cos={d:.7}", .{cos_d4});

    try k5.matvecDecode(stream, w, dx_bf16.ptr, k, dy_bf16.ptr, ldo, 2, 4, false, false);
    try stream.synchronize();
    const dec_bf = try a.alloc(u8, 2 * ldo * 2);
    defer a.free(dec_bf);
    try dy_bf16.download(0, dec_bf);
    readBf16Row(dec_bf, 0, ldo, n, &got);
    const cos_bf = cosine(&got, &ref_rows[0]);
    try check.expect(cos_bf >= 0.9998, "TFQ5 mixed decode bf16: cos={d:.6}", .{cos_bf});

    try k5.gemmPrefill(stream, w, dx_f32.ptr, k, dy_f32.ptr, ldo, rows, .fp16, true, true);
    try stream.synchronize();
    const pf16_bytes = try check.download(gpu, dy_f32);
    defer a.free(pf16_bytes);
    var min_f16: f64 = 1.0;
    for (check_rows, 0..) |r_idx, ci| {
        readF32Row(pf16_bytes, r_idx, ldo, n, &got);
        min_f16 = @min(min_f16, cosine(&got, &ref_rows[ci]));
    }
    try check.expect(min_f16 >= 0.99999, "TFQ5 mixed prefill fp16: min_cos={d:.7}", .{min_f16});

    try k5.gemmPrefill(stream, w, dx_f32.ptr, k, dy_f32.ptr, ldo, rows, .fp8, true, true);
    try stream.synchronize();
    const pf8_bytes = try check.download(gpu, dy_f32);
    defer a.free(pf8_bytes);
    var min_f8: f64 = 1.0;
    for (check_rows, 0..) |r_idx, ci| {
        readF32Row(pf8_bytes, r_idx, ldo, n, &got);
        min_f8 = @min(min_f8, cosine(&got, &ref_rows[ci]));
    }
    const req_f8: f64 = if (sm >= 89) 0.994 else 0.99999;
    try check.expect(min_f8 >= req_f8, "TFQ5 mixed prefill fp8: min_cos={d:.6}", .{min_f8});

    try expectRowsEqualSolo(gpu, k5, stream, w, dx_bf16.ptr, "mixed decode");

    var col_out: [512]f64 = undefined;
    var row_sum: [512]f64 = @splat(0.0);
    for (0..2) |rk| {
        const rr = try tp.computeEvenRange(n, 2, @intCast(rk));
        const ws = try w.sliceRows(rr.start, rr.count);
        var dy_c = try cuda.DeviceBuffer.alloc(gpu.d, rr.count * 4);
        defer dy_c.free();
        try k5.matvecDecode(stream, ws, dx_f32.ptr, k, dy_c.ptr, rr.count, 1, 2, true, true);
        try stream.synchronize();
        const cbytes = try check.download(gpu, dy_c);
        defer a.free(cbytes);
        readF32Row(cbytes, 0, rr.count, rr.count, col_out[rr.start..][0..rr.count]);

        const kr = try tp.computeEvenRange(k, 2, @intCast(rk));
        var rs = try tp.sliceTfq5RowMixed(a, words, scales, &rates, &offs, su, sv, n, k, kr);
        defer rs.deinit(a);
        var rw = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(rs.words));
        defer rw.free();
        var rsc = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(rs.scales));
        defer rsc.free();
        var rsu = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(rs.su.?));
        defer rsu.free();
        var rsv = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(rs.sv.?));
        defer rsv.free();
        var rr_d = try cuda.DeviceBuffer.fromHost(gpu.d, rs.rowblk_rates);
        defer rr_d.free();
        var ro_d = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(rs.rowblk_word_offs));
        defer ro_d.free();
        var dy_r = try cuda.DeviceBuffer.alloc(gpu.d, n * 4);
        defer dy_r.free();
        try k5.matvecDecode(stream, .{
            .words = rw.ptr,
            .scales = rsc.ptr,
            .lut_fp16 = tables.lutFp16Ptr(),
            .lut_e4m3 = tables.lutE4m3Ptr(),
            .su = rsu.ptr,
            .sv = rsv.ptr,
            .rowblk_rates = rr_d.ptr,
            .rowblk_word_offs = ro_d.ptr,
            .n = n,
            .k = kr.count,
            .rate_x2 = 0,
        }, dx_f32.ptr + @as(u64, kr.start) * 4, kr.count, dy_r.ptr, n, 1, 1, true, true);
        try stream.synchronize();
        const rbytes = try check.download(gpu, dy_r);
        defer a.free(rbytes);
        var tmp: [512]f64 = undefined;
        readF32Row(rbytes, 0, n, n, &tmp);
        for (0..n) |i| row_sum[i] += tmp[i];
    }
    const cos_col = cosine(&col_out, &ref_rows[0]);
    const cos_row = cosine(&row_sum, &ref_rows[0]);
    try check.expect(cos_col >= 0.999999 and cos_row >= 0.999999, "TFQ5 mixed TP=2: col={d:.7} row={d:.7}", .{ cos_col, cos_row });
    check.pass(
        "TFQ5 mixed [3,6,9,10]: dec1={d:.7} dec4={d:.7} bf16={d:.6} pf16={d:.7} pf8={d:.6} TP2(col={d:.7},row={d:.7})",
        .{ cos_d1, cos_d4, cos_bf, min_f16, min_f8, cos_col, cos_row },
    );
}

pub fn testMoeParity(
    gpu: check.Gpu,
    k5: *tf5.Kernels,
    tables: tf5.UploadedTables,
    stream: cuda.Stream,
) !void {
    const a = gpu.gpa;
    const dims: u32 = 256;
    const inter: u32 = 256;
    const num_experts: u32 = 4;
    const rows: usize = 3;
    const top_k: u32 = 2;
    try k5.reserveMoe(rows * top_k * inter);

    const expert_rates = [num_experts][3]u32{
        .{ 3, 6, 10 },
        .{ 5, 8, 4 },
        .{ 9, 3, 7 },
        .{ 4, 10, 5 },
    };
    var prng = std.Random.DefaultPrng.init(0x43554D4F);
    const rng = prng.random();
    var all_words: std.ArrayList(u32) = .empty;
    defer all_words.deinit(a);
    var all_scales: std.ArrayList(u16) = .empty;
    defer all_scales.deinit(a);
    var all_su_sv: std.ArrayList(u16) = .empty;
    defer all_su_sv.deinit(a);
    var metas: [num_experts]tf5fmt.ExpertMeta = undefined;

    for (0..num_experts) |e| {
        const er = expert_rates[e];
        const gw_off: u64 = @intCast(all_words.items.len);
        const gs_off: u32 = @intCast(all_scales.items.len);
        for (0..@as(usize, @intCast(try tf5fmt.tensorU32Words(inter, dims, er[0])))) |_| try all_words.append(a, rng.int(u32));
        for (0..@as(usize, @intCast(tf5fmt.matScales(inter, dims)))) |_| try all_scales.append(a, @bitCast(@as(f16, @floatCast(0.03 + rng.float(f32) * 0.10))));

        const uw_off: u64 = @intCast(all_words.items.len);
        const us_off: u32 = @intCast(all_scales.items.len);
        for (0..@as(usize, @intCast(try tf5fmt.tensorU32Words(inter, dims, er[1])))) |_| try all_words.append(a, rng.int(u32));
        for (0..@as(usize, @intCast(tf5fmt.matScales(inter, dims)))) |_| try all_scales.append(a, @bitCast(@as(f16, @floatCast(0.03 + rng.float(f32) * 0.10))));

        const dw_off: u64 = @intCast(all_words.items.len);
        const ds_off: u32 = @intCast(all_scales.items.len);
        for (0..@as(usize, @intCast(try tf5fmt.tensorU32Words(dims, inter, er[2])))) |_| try all_words.append(a, rng.int(u32));
        for (0..@as(usize, @intCast(tf5fmt.matScales(dims, inter)))) |_| try all_scales.append(a, @bitCast(@as(f16, @floatCast(0.03 + rng.float(f32) * 0.10))));

        const gsu: u32 = @intCast(all_su_sv.items.len);
        for (0..dims) |_| try all_su_sv.append(a, @bitCast(@as(f16, @floatCast(0.6 + rng.float(f32) * 0.8))));
        const gsv: u32 = @intCast(all_su_sv.items.len);
        for (0..inter) |_| try all_su_sv.append(a, @bitCast(@as(f16, @floatCast(0.6 + rng.float(f32) * 0.8))));
        const usu: u32 = @intCast(all_su_sv.items.len);
        for (0..dims) |_| try all_su_sv.append(a, @bitCast(@as(f16, @floatCast(0.6 + rng.float(f32) * 0.8))));
        const usv: u32 = @intCast(all_su_sv.items.len);
        for (0..inter) |_| try all_su_sv.append(a, @bitCast(@as(f16, @floatCast(0.6 + rng.float(f32) * 0.8))));
        const dsu: u32 = @intCast(all_su_sv.items.len);
        for (0..inter) |_| try all_su_sv.append(a, @bitCast(@as(f16, @floatCast(0.6 + rng.float(f32) * 0.8))));
        const dsv: u32 = @intCast(all_su_sv.items.len);
        for (0..dims) |_| try all_su_sv.append(a, @bitCast(@as(f16, @floatCast(0.6 + rng.float(f32) * 0.8))));

        metas[e] = .{
            .gate_word_off = gw_off,
            .up_word_off = uw_off,
            .down_word_off = dw_off,
            .gate_sc_off = gs_off,
            .up_sc_off = us_off,
            .down_sc_off = ds_off,
            .gate_su_off = gsu,
            .gate_sv_off = gsv,
            .up_su_off = usu,
            .up_sv_off = usv,
            .down_su_off = dsu,
            .down_sv_off = dsv,
            .gate_rate_x2 = er[0],
            .up_rate_x2 = er[1],
            .down_rate_x2 = er[2],
            .flags = 0x3F,
        };
    }

    const x = try a.alloc(f32, rows * dims);
    defer a.free(x);
    for (x) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.8;
    const picks = [_]i32{ 0, 2, 1, 3, 2, 0 };

    var dw = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(all_words.items));
    defer dw.free();
    var ds = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(all_scales.items));
    defer ds.free();
    var dss = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(all_su_sv.items));
    defer dss.free();
    var dm = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(&metas));
    defer dm.free();
    var dx = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(x));
    defer dx.free();
    var dp = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(&picks));
    defer dp.free();
    var dp_own = try cuda.DeviceBuffer.alloc(gpu.d, @sizeOf(@TypeOf(picks)));
    defer dp_own.free();
    var dey = try cuda.DeviceBuffer.alloc(gpu.d, rows * top_k * dims * 4);
    defer dey.free();

    const layer: tf5.MoeLayer = .{
        .words = dw.ptr,
        .scales = ds.ptr,
        .su_sv = dss.ptr,
        .metas = dm.ptr,
        .lut_fp16 = tables.lutFp16Ptr(),
        .dims = dims,
        .inter = inter,
        .experts = num_experts,
    };

    const pw = tf5fmt.buildCanonicalPwV5();
    const ModeCfg = struct { mode: tf5fmt.MoeActMode, p0: f32, p1: f32, name: []const u8 };
    const modes = [_]ModeCfg{
        .{ .mode = .swiglu_clamp, .p0 = 7.0, .p1 = 0.0, .name = "glm_clamp" },
        .{ .mode = .swiglu_plain, .p0 = 0.0, .p1 = 0.0, .name = "swiglu" },
        .{ .mode = .swiglu_softcap, .p0 = 4.0, .p1 = 25.0, .name = "inkling2_softcap" },
    };

    var ref_out: [256]f64 = undefined;
    var got: [256]f64 = undefined;
    for (modes) |mc| {
        if (mc.mode == .swiglu_softcap) {
            try k5.moeSoftcap(stream, layer, dx.ptr, dims, dp.ptr, top_k, dey.ptr, top_k, rows, top_k, mc.p0, mc.p1, true, true);
        } else {
            try k5.moe(stream, layer, dx.ptr, dims, dp.ptr, top_k, dey.ptr, top_k, rows, top_k, mc.p0, mc.mode, true, true);
        }
        try stream.synchronize();
        const bytes = try check.download(gpu, dey);
        defer a.free(bytes);
        var min_cos: f64 = 1.0;
        for (0..rows) |r| {
            for (0..top_k) |s| {
                const slot = r * top_k + s;
                const eid: usize = @intCast(picks[slot]);
                try tf5fmt.mixed.moeExpertRef(a, all_words.items, all_scales.items, all_su_sv.items, metas[eid], dims, inter, &pw.lut_fp16, x[r * dims ..][0..dims], mc.mode, mc.p0, mc.p1, &ref_out);
                readF32Row(bytes, slot, dims, dims, &got);
                min_cos = @min(min_cos, cosine(&got, &ref_out));
            }
        }
        try check.expect(min_cos >= 0.999999, "CUDA TFQ5 MoE {s}: min_cos={d:.7}", .{ mc.name, min_cos });
        check.pass("CUDA TFQ5 MoE ({s}, 4 mixed experts): min_cos={d:.7}", .{ mc.name, min_cos });
    }

    for ([_]usize{ 2, 4 }) |world| {
        var sum_ep: [rows * top_k][256]f64 = @splat(@as([256]f64, @splat(0.0)));
        for (0..world) |rk| {
            const part = try tf5.expertSlice(num_experts, world, rk);
            var dm_sub = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(metas[part.first .. part.first + part.count]));
            defer dm_sub.free();
            var sub = layer;
            sub.metas = dm_sub.ptr;
            sub.experts = @intCast(part.count);
            try k5.remapOwnPicks(stream, dp.ptr, dp_own.ptr, @intCast(rows * top_k), @intCast(part.first), @intCast(part.count));
            try k5.moeSoftcap(stream, sub, dx.ptr, dims, dp_own.ptr, top_k, dey.ptr, top_k, rows, top_k, 4.0, 25.0, true, true);
            try stream.synchronize();
            const bytes = try check.download(gpu, dey);
            defer a.free(bytes);
            for (0..rows * top_k) |slot| {
                readF32Row(bytes, slot, dims, dims, &got);
                for (0..dims) |i| sum_ep[slot][i] += got[i];
            }
        }
        var min_ep: f64 = 1.0;
        for (0..rows) |r| {
            for (0..top_k) |s| {
                const slot = r * top_k + s;
                const eid: usize = @intCast(picks[slot]);
                try tf5fmt.mixed.moeExpertRef(a, all_words.items, all_scales.items, all_su_sv.items, metas[eid], dims, inter, &pw.lut_fp16, x[r * dims ..][0..dims], .swiglu_softcap, 4.0, 25.0, &ref_out);
                min_ep = @min(min_ep, cosine(&sum_ep[slot], &ref_out));
            }
        }
        try check.expect(min_ep >= 0.999999, "CUDA TFQ5 MoE EP-in-TP={d}: min_cos={d:.7}", .{ world, min_ep });
        check.pass("CUDA TFQ5 MoE EP-in-TP={d} (softcap): min_cos={d:.7}", .{ world, min_ep });
    }
}
