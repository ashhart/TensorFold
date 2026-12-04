//! Metal TFQ5 mixed-rowblk (`FLAG_PER_ROWBLK_RATE`) and fused MoE parity checks against fp64 CPU references.
const std = @import("std");
const mtl = @import("metal");
const fmt = @import("tfq3_format");
const tf5 = fmt.tfq5;
const tp = fmt.tfq_tp;
const m5 = @import("exlr8_metal").tfq5;

fn uploadBytes(device: mtl.Device, raw: []const u8) !mtl.Buffer {
    const b = try device.buffer(@max(raw.len, 16), mtl.ResourceOptions.shared);
    if (raw.len > 0) @memcpy(b.contents()[0..raw.len], raw);
    return b;
}

fn allocZeros(device: mtl.Device, len: usize) !mtl.Buffer {
    const b = try device.buffer(@max(len, 16), mtl.ResourceOptions.shared);
    @memset(b.contents()[0..b.length()], 0);
    return b;
}

fn submit(cb: mtl.CommandBuffer) !void {
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.debug.print("GPU failure: {s}\n", .{msg});
        return error.GpuFailure;
    }
}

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

fn readF32Row(buf: mtl.Buffer, row: usize, stride: usize, n: usize, out: []f64) void {
    const s = buf.slice(f32, (row + 1) * stride);
    for (0..n) |i| out[i] = @floatCast(s[row * stride + i]);
}

fn readBf16Row(buf: mtl.Buffer, row: usize, stride: usize, n: usize, out: []f64) void {
    const s = buf.slice(u16, (row + 1) * stride);
    for (0..n) |i| out[i] = @floatCast(@as(f32, @bitCast(@as(u32, s[row * stride + i]) << 16)));
}

pub fn checkMixedRowblkParity(
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    pipes: *const m5.Pipelines,
    lut_buf: mtl.Buffer,
    pw: *const tf5.PwV5Tables,
) !void {
    const n: u32 = 512;
    const k: u32 = 512;
    const rows: u32 = 129;
    const ldo: u32 = n + 64;
    const rates = [_]u8{ 3, 6, 9, 10 };
    const nbc: u64 = k >> 7;
    var offs: [rates.len + 1]u64 = undefined;
    offs[0] = 0;
    for (rates, 0..) |r, br| offs[br + 1] = offs[br] + nbc * 256 * @as(u64, r);
    const total_words: usize = @intCast(offs[rates.len]);
    const ns: usize = @intCast(tf5.matScales(n, k));

    var prng = std.Random.DefaultPrng.init(0x54464D58);
    const rng = prng.random();
    const words = try gpa.alloc(u32, total_words);
    defer gpa.free(words);
    for (words) |*w| w.* = rng.int(u32);
    const scales = try gpa.alloc(u16, ns);
    defer gpa.free(scales);
    for (scales) |*s| s.* = @bitCast(@as(f16, @floatCast(0.04 + rng.float(f32) * 0.16)));
    const su = try gpa.alloc(u16, k);
    defer gpa.free(su);
    for (su) |*s| s.* = @bitCast(@as(f16, @floatCast(0.5 + rng.float(f32) * 1.0)));
    const sv = try gpa.alloc(u16, n);
    defer gpa.free(sv);
    for (sv) |*s| s.* = @bitCast(@as(f16, @floatCast(0.5 + rng.float(f32) * 1.0)));

    const x_f32 = try gpa.alloc(f32, @as(usize, rows) * @as(usize, k));
    defer gpa.free(x_f32);
    const x_bf16 = try gpa.alloc(u16, x_f32.len);
    defer gpa.free(x_bf16);
    for (0..x_f32.len) |i| {
        const v = (rng.float(f32) * 2.0 - 1.0) * 1.25;
        const bits: u32 = @bitCast(v);
        const bf: u16 = @intCast((bits +% 0x7FFF +% ((bits >> 16) & 1)) >> 16);
        x_bf16[i] = bf;
        x_f32[i] = @bitCast(@as(u32, bf) << 16);
    }

    const check_rows = [_]usize{ 0, 3, 16, 63, 64, 128 };
    var ref_rows: [check_rows.len][512]f64 = undefined;
    for (check_rows, 0..) |r_idx, ci| {
        try tf5.matvecRefMixed(words, scales, n, k, &rates, &offs, &pw.lut_fp16, su, sv, x_f32[r_idx * k ..][0..k], &ref_rows[ci]);
    }

    const bw = try uploadBytes(device, std.mem.sliceAsBytes(words));
    defer bw.deinit();
    const bs = try uploadBytes(device, std.mem.sliceAsBytes(scales));
    defer bs.deinit();
    const bsu = try uploadBytes(device, std.mem.sliceAsBytes(su));
    defer bsu.deinit();
    const bsv = try uploadBytes(device, std.mem.sliceAsBytes(sv));
    defer bsv.deinit();
    const brates = try uploadBytes(device, &rates);
    defer brates.deinit();
    const boffs = try uploadBytes(device, std.mem.sliceAsBytes(&offs));
    defer boffs.deinit();
    const bx_f32 = try uploadBytes(device, std.mem.sliceAsBytes(x_f32));
    defer bx_f32.deinit();
    const bx_bf16 = try uploadBytes(device, std.mem.sliceAsBytes(x_bf16));
    defer bx_bf16.deinit();
    const bxrot = try allocZeros(device, @as(usize, rows) * @as(usize, k) * 2);
    defer bxrot.deinit();
    const bpart = try allocZeros(device, 4 * @as(usize, n) * 4 * 4);
    defer bpart.deinit();
    const by_f32 = try allocZeros(device, @as(usize, rows) * @as(usize, ldo) * 4);
    defer by_f32.deinit();
    const by_bf16 = try allocZeros(device, @as(usize, rows) * @as(usize, ldo) * 2);
    defer by_bf16.deinit();

    const w: m5.Weight = .{
        .words = .{ .buf = bw },
        .scales = .{ .buf = bs },
        .lut_fp16 = .{ .buf = lut_buf },
        .su = .{ .buf = bsu },
        .sv = .{ .buf = bsv },
        .rowblk_rates = .{ .buf = brates },
        .rowblk_word_offs = .{ .buf = boffs },
        .n = n,
        .k = k,
        .rate_x2 = 0,
    };

    var got: [512]f64 = undefined;
    {
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        try m5.encodeDecode(pipes, e, w, .{ .buf = bx_f32 }, .{ .buf = by_f32 }, null, 1, k, ldo, 1, true, true);
        e.end();
        try submit(cb);
    }
    readF32Row(by_f32, 0, ldo, n, &got);
    const cos_d1 = cosine(&got, &ref_rows[0]);
    if (cos_d1 < 0.999999) return error.Tfq5MetalMixedParityFailed;

    {
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        try m5.encodeDecode(pipes, e, w, .{ .buf = bx_f32 }, .{ .buf = by_f32 }, .{ .buf = bpart }, 4, k, ldo, 4, true, true);
        e.end();
        try submit(cb);
    }
    readF32Row(by_f32, 3, ldo, n, &got);
    const cos_d4 = cosine(&got, &ref_rows[1]);
    if (cos_d4 < 0.999999) return error.Tfq5MetalMixedParityFailed;

    {
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        try m5.encodeDecode(pipes, e, w, .{ .buf = bx_bf16 }, .{ .buf = by_bf16 }, .{ .buf = bpart }, 4, k, ldo, 4, false, false);
        e.end();
        try submit(cb);
    }
    readBf16Row(by_bf16, 0, ldo, n, &got);
    const cos_bf = cosine(&got, &ref_rows[0]);
    if (cos_bf < 0.9998) return error.Tfq5MetalMixedParityFailed;

    {
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        try m5.encodePromptNax(pipes, e, w, .{ .buf = bx_f32 }, .{ .buf = bxrot }, .{ .buf = by_f32 }, rows, k, ldo, true, true);
        e.end();
        try submit(cb);
    }
    var min_nax: f64 = 1.0;
    for (check_rows, 0..) |r_idx, ci| {
        readF32Row(by_f32, r_idx, ldo, n, &got);
        min_nax = @min(min_nax, cosine(&got, &ref_rows[ci]));
    }
    if (min_nax < 0.99999) return error.Tfq5MetalMixedParityFailed;

    var col_y: [512]f64 = undefined;
    var row_y: [512]f64 = @splat(0.0);
    for (0..2) |rk| {
        const rr = try tp.computeEvenRange(n, 2, @intCast(rk));
        var cs = try tp.sliceTfq5ColMixed(gpa, words, scales, &rates, &offs, su, sv, n, k, rr);
        defer cs.deinit(gpa);
        const cw = try uploadBytes(device, std.mem.sliceAsBytes(cs.words));
        defer cw.deinit();
        const csc = try uploadBytes(device, std.mem.sliceAsBytes(cs.scales));
        defer csc.deinit();
        const csu = try uploadBytes(device, std.mem.sliceAsBytes(cs.su.?));
        defer csu.deinit();
        const csv = try uploadBytes(device, std.mem.sliceAsBytes(cs.sv.?));
        defer csv.deinit();
        const cr = try uploadBytes(device, cs.rowblk_rates);
        defer cr.deinit();
        const co = try uploadBytes(device, std.mem.sliceAsBytes(cs.rowblk_word_offs));
        defer co.deinit();
        const cy = try allocZeros(device, @as(usize, cs.r) * 4);
        defer cy.deinit();
        {
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            try m5.encodeDecode(pipes, e, .{
                .words = .{ .buf = cw },
                .scales = .{ .buf = csc },
                .lut_fp16 = .{ .buf = lut_buf },
                .su = .{ .buf = csu },
                .sv = .{ .buf = csv },
                .rowblk_rates = .{ .buf = cr },
                .rowblk_word_offs = .{ .buf = co },
                .n = cs.r,
                .k = cs.c,
                .rate_x2 = 0,
            }, .{ .buf = bx_f32 }, .{ .buf = cy }, .{ .buf = bpart }, 1, k, cs.r, 2, true, true);
            e.end();
            try submit(cb);
        }
        readF32Row(cy, 0, cs.r, cs.r, col_y[rr.start..][0..rr.count]);

        const kr = try tp.computeEvenRange(k, 2, @intCast(rk));
        var rs = try tp.sliceTfq5RowMixed(gpa, words, scales, &rates, &offs, su, sv, n, k, kr);
        defer rs.deinit(gpa);
        const rw = try uploadBytes(device, std.mem.sliceAsBytes(rs.words));
        defer rw.deinit();
        const rsc = try uploadBytes(device, std.mem.sliceAsBytes(rs.scales));
        defer rsc.deinit();
        const rsu = try uploadBytes(device, std.mem.sliceAsBytes(rs.su.?));
        defer rsu.deinit();
        const rsv = try uploadBytes(device, std.mem.sliceAsBytes(rs.sv.?));
        defer rsv.deinit();
        const rrates = try uploadBytes(device, rs.rowblk_rates);
        defer rrates.deinit();
        const roffs = try uploadBytes(device, std.mem.sliceAsBytes(rs.rowblk_word_offs));
        defer roffs.deinit();
        const ry = try allocZeros(device, @as(usize, n) * 4);
        defer ry.deinit();
        {
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            try m5.encodeDecode(pipes, e, .{
                .words = .{ .buf = rw },
                .scales = .{ .buf = rsc },
                .lut_fp16 = .{ .buf = lut_buf },
                .su = .{ .buf = rsu },
                .sv = .{ .buf = rsv },
                .rowblk_rates = .{ .buf = rrates },
                .rowblk_word_offs = .{ .buf = roffs },
                .n = n,
                .k = kr.count,
                .rate_x2 = 0,
            }, .{ .buf = bx_f32, .off = @as(usize, kr.start) * 4 }, .{ .buf = ry }, null, 1, kr.count, n, 1, true, true);
            e.end();
            try submit(cb);
        }
        var tmp: [512]f64 = undefined;
        readF32Row(ry, 0, n, n, &tmp);
        for (0..n) |i| row_y[i] += tmp[i];
    }
    const cos_col = cosine(&col_y, &ref_rows[0]);
    const cos_row = cosine(&row_y, &ref_rows[0]);
    if (cos_col < 0.999999 or cos_row < 0.999999) return error.Tfq5MetalMixedTpParityFailed;

    std.debug.print(
        "PASS Metal TFQ5 mixed [3,6,9,10]: dec1={d:.7} dec4_sk4={d:.7} bf16={d:.6} nax_bm64={d:.7} TP2(col={d:.7},row={d:.7})\n",
        .{ cos_d1, cos_d4, cos_bf, min_nax, cos_col, cos_row },
    );
}

pub fn checkMoeParity(
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    lut_buf: mtl.Buffer,
    pw: *const tf5.PwV5Tables,
) !void {
    var mp = try m5.MoePipelines.load(device);
    defer mp.deinit();

    const dims: u32 = 256;
    const inter: u32 = 256;
    const num_experts: u32 = 4;
    const rows: u32 = 3;
    const top_k: u32 = 2;
    const expert_rates = [num_experts][3]u32{
        .{ 3, 6, 10 },
        .{ 5, 8, 4 },
        .{ 9, 3, 7 },
        .{ 4, 10, 5 },
    };

    var prng = std.Random.DefaultPrng.init(0x54464D4F);
    const rng = prng.random();
    var all_words: std.ArrayList(u32) = .empty;
    defer all_words.deinit(gpa);
    var all_scales: std.ArrayList(u16) = .empty;
    defer all_scales.deinit(gpa);
    var all_su_sv: std.ArrayList(u16) = .empty;
    defer all_su_sv.deinit(gpa);
    var metas: [num_experts]tf5.ExpertMeta = undefined;

    for (0..num_experts) |e| {
        const er = expert_rates[e];
        const gw_off: u64 = @intCast(all_words.items.len);
        const gw_len: usize = @intCast(try tf5.tensorU32Words(inter, dims, er[0]));
        const gs_off: u32 = @intCast(all_scales.items.len);
        const gs_len: usize = @intCast(tf5.matScales(inter, dims));
        for (0..gw_len) |_| try all_words.append(gpa, rng.int(u32));
        for (0..gs_len) |_| try all_scales.append(gpa, @bitCast(@as(f16, @floatCast(0.03 + rng.float(f32) * 0.10))));

        const uw_off: u64 = @intCast(all_words.items.len);
        const uw_len: usize = @intCast(try tf5.tensorU32Words(inter, dims, er[1]));
        const us_off: u32 = @intCast(all_scales.items.len);
        const us_len: usize = @intCast(tf5.matScales(inter, dims));
        for (0..uw_len) |_| try all_words.append(gpa, rng.int(u32));
        for (0..us_len) |_| try all_scales.append(gpa, @bitCast(@as(f16, @floatCast(0.03 + rng.float(f32) * 0.10))));

        const dw_off: u64 = @intCast(all_words.items.len);
        const dw_len: usize = @intCast(try tf5.tensorU32Words(dims, inter, er[2]));
        const ds_off: u32 = @intCast(all_scales.items.len);
        const ds_len: usize = @intCast(tf5.matScales(dims, inter));
        for (0..dw_len) |_| try all_words.append(gpa, rng.int(u32));
        for (0..ds_len) |_| try all_scales.append(gpa, @bitCast(@as(f16, @floatCast(0.03 + rng.float(f32) * 0.10))));

        const gsu: u32 = @intCast(all_su_sv.items.len);
        for (0..dims) |_| try all_su_sv.append(gpa, @bitCast(@as(f16, @floatCast(0.6 + rng.float(f32) * 0.8))));
        const gsv: u32 = @intCast(all_su_sv.items.len);
        for (0..inter) |_| try all_su_sv.append(gpa, @bitCast(@as(f16, @floatCast(0.6 + rng.float(f32) * 0.8))));
        const usu: u32 = @intCast(all_su_sv.items.len);
        for (0..dims) |_| try all_su_sv.append(gpa, @bitCast(@as(f16, @floatCast(0.6 + rng.float(f32) * 0.8))));
        const usv: u32 = @intCast(all_su_sv.items.len);
        for (0..inter) |_| try all_su_sv.append(gpa, @bitCast(@as(f16, @floatCast(0.6 + rng.float(f32) * 0.8))));
        const dsu: u32 = @intCast(all_su_sv.items.len);
        for (0..inter) |_| try all_su_sv.append(gpa, @bitCast(@as(f16, @floatCast(0.6 + rng.float(f32) * 0.8))));
        const dsv: u32 = @intCast(all_su_sv.items.len);
        for (0..dims) |_| try all_su_sv.append(gpa, @bitCast(@as(f16, @floatCast(0.6 + rng.float(f32) * 0.8))));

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

    const x = try gpa.alloc(f32, @as(usize, rows) * dims);
    defer gpa.free(x);
    for (x) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.8;
    const picks = [_]i32{ 0, 2, 1, 3, 2, 0 };

    const bw = try uploadBytes(device, std.mem.sliceAsBytes(all_words.items));
    defer bw.deinit();
    const bs = try uploadBytes(device, std.mem.sliceAsBytes(all_scales.items));
    defer bs.deinit();
    const bss = try uploadBytes(device, std.mem.sliceAsBytes(all_su_sv.items));
    defer bss.deinit();
    const bm = try uploadBytes(device, std.mem.sliceAsBytes(&metas));
    defer bm.deinit();
    const bx = try uploadBytes(device, std.mem.sliceAsBytes(x));
    defer bx.deinit();
    const bp = try uploadBytes(device, std.mem.sliceAsBytes(&picks));
    defer bp.deinit();
    const bp_own = try allocZeros(device, @sizeOf(@TypeOf(picks)));
    defer bp_own.deinit();
    const bact = try allocZeros(device, @as(usize, rows) * top_k * inter * 4);
    defer bact.deinit();
    const bey = try allocZeros(device, @as(usize, rows) * top_k * dims * 4);
    defer bey.deinit();

    const layer: m5.MoeLayer = .{
        .words = .{ .buf = bw },
        .scales = .{ .buf = bs },
        .su_sv = .{ .buf = bss },
        .metas = .{ .buf = bm },
        .lut_fp16 = .{ .buf = lut_buf },
        .dims = dims,
        .inter = inter,
        .num_experts = num_experts,
    };

    const ModeCfg = struct { mode: tf5.MoeActMode, p0: f32, p1: f32, name: []const u8 };
    const modes = [_]ModeCfg{
        .{ .mode = .swiglu_clamp, .p0 = 7.0, .p1 = 0.0, .name = "glm_clamp" },
        .{ .mode = .swiglu_plain, .p0 = 0.0, .p1 = 0.0, .name = "swiglu" },
        .{ .mode = .swiglu_softcap, .p0 = 4.0, .p1 = 25.0, .name = "inkling2_softcap" },
    };

    var ref_out: [256]f64 = undefined;
    var got: [256]f64 = undefined;
    for (modes) |mc| {
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        try m5.encodeMoe(
            &mp,
            e,
            layer,
            .{ .buf = bx },
            dims,
            .{ .buf = bp },
            top_k,
            .{ .buf = bact },
            .{ .buf = bey },
            top_k,
            rows,
            top_k,
            mc.mode,
            mc.p0,
            mc.p1,
            true,
            true,
            true,
        );
        e.end();
        try submit(cb);

        var min_cos: f64 = 1.0;
        for (0..rows) |r| {
            for (0..top_k) |s| {
                const slot = r * top_k + s;
                const eid: usize = @intCast(picks[slot]);
                try tf5.mixed.moeExpertRef(
                    gpa,
                    all_words.items,
                    all_scales.items,
                    all_su_sv.items,
                    metas[eid],
                    dims,
                    inter,
                    &pw.lut_fp16,
                    x[r * dims ..][0..dims],
                    mc.mode,
                    mc.p0,
                    mc.p1,
                    &ref_out,
                );
                readF32Row(bey, slot, dims, dims, &got);
                min_cos = @min(min_cos, cosine(&got, &ref_out));
            }
        }
        if (min_cos < 0.999999) return error.Tfq5MetalMoeParityFailed;
        std.debug.print("PASS Metal TFQ5 MoE ({s}, 4 mixed experts): min_cos={d:.7}\n", .{ mc.name, min_cos });
    }

    var sum_ep: [rows * top_k][256]f64 = @splat(@as([256]f64, @splat(0.0)));
    for (0..2) |rk| {
        const first: u32 = @intCast(rk * 2);
        const count: u32 = 2;
        const bm_sub = try uploadBytes(device, std.mem.sliceAsBytes(metas[first .. first + count]));
        defer bm_sub.deinit();
        var sub_layer = layer;
        sub_layer.metas = .{ .buf = bm_sub };
        sub_layer.num_experts = count;
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        m5.encodeOwnPicks(&mp, e, .{ .buf = bp }, .{ .buf = bp_own }, rows * top_k, first, count);
        e.barrier();
        try m5.encodeMoe(
            &mp,
            e,
            sub_layer,
            .{ .buf = bx },
            dims,
            .{ .buf = bp_own },
            top_k,
            .{ .buf = bact },
            .{ .buf = bey },
            top_k,
            rows,
            top_k,
            .swiglu_softcap,
            4.0,
            25.0,
            true,
            true,
            true,
        );
        e.end();
        try submit(cb);
        for (0..rows * top_k) |slot| {
            readF32Row(bey, slot, dims, dims, &got);
            for (0..dims) |i| sum_ep[slot][i] += got[i];
        }
    }
    var min_ep: f64 = 1.0;
    for (0..rows) |r| {
        for (0..top_k) |s| {
            const slot = r * top_k + s;
            const eid: usize = @intCast(picks[slot]);
            try tf5.mixed.moeExpertRef(
                gpa,
                all_words.items,
                all_scales.items,
                all_su_sv.items,
                metas[eid],
                dims,
                inter,
                &pw.lut_fp16,
                x[r * dims ..][0..dims],
                .swiglu_softcap,
                4.0,
                25.0,
                &ref_out,
            );
            min_ep = @min(min_ep, cosine(&sum_ep[slot], &ref_out));
        }
    }
    if (min_ep < 0.999999) return error.Tfq5MetalMoeEpParityFailed;
    std.debug.print("PASS Metal TFQ5 MoE EP-in-TP=2 (softcap): min_cos={d:.7}\n", .{min_ep});
}
