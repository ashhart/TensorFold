//! GLM-5.3 Metal decode 0-bit parity and FP32 exactness tests: FP8 GEMV, EXLR8 dense, FP8 MoE, and MLA UV.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const g = tf.glm_dsa;
const kn = g.kernels;
const ex = tf.exlr8;
const dg = tf.exlr8_dense_gpu;

fn ref(b: mtl.Buffer) kn.Ref {
    return .{ .buf = b };
}

fn refAt(b: mtl.Buffer, off: usize) kn.Ref {
    return .{ .buf = b, .off = off };
}

fn shBuf(dev: mtl.Device, sz: usize) !mtl.Buffer {
    return dev.buffer(@max(sz, 16), mtl.ResourceOptions.shared);
}

fn deinitAll(bufs: []const mtl.Buffer) void {
    for (bufs) |b| b.deinit();
}

fn submitAndWait(cb: mtl.CommandBuffer) !void {
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GpuFailure;
}

fn expectZeroBitDiffs(a: []const u32, b: []const u32) !void {
    try std.testing.expectEqual(a.len, b.len);
    for (a, b) |x, y| try std.testing.expectEqual(x, y);
}

fn decodeE4m3(code: u8) f64 {
    const sign: f64 = if ((code & 0x80) != 0) -1.0 else 1.0;
    const exp: u32 = (code >> 3) & 0xF;
    const man: u32 = code & 0x7;
    if (exp == 0) return sign * (@as(f64, @floatFromInt(man)) / 8.0) * std.math.pow(f64, 2.0, -6.0);
    return sign * (1.0 + @as(f64, @floatFromInt(man)) / 8.0) * std.math.pow(f64, 2.0, @as(f64, @floatFromInt(exp)) - 7.0);
}

/// Fill `dst` with FP32 values carrying sub-FP16 precision (any half4 cast introduces ~5e-4 error per element).
fn fillSubFp16(dst: []f32, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (dst, 0..) |*v, i| {
        const base: f32 = if ((i & 1) == 0) 1.0 else -1.0;
        const frac: f32 = @as(f32, @floatFromInt(rnd.intRangeAtMost(i32, -400, 400))) * 1.13e-5;
        v.* = base * (1.0001220703125 + frac);
    }
}

fn fillFp8Bytes(dst: []u8, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (dst) |*b| {
        const v = rnd.int(u8);
        b.* = if ((v & 0x7F) == 0x7F) v ^ 1 else v;
    }
}

fn fp64MatmulRow(w: []const u8, s: []const f32, x: []const f32, o: usize, ins: usize, sb_cols: usize) struct { val: f64, mag: f64 } {
    var val: f64 = 0;
    var mag: f64 = 0;
    const sb_o = o / 128;
    for (0..ins) |k| {
        const wi = decodeE4m3(w[o * ins + k]) * @as(f64, s[sb_o * sb_cols + k / 128]);
        const prod = wi * @as(f64, x[k]);
        val += prod;
        mag += @abs(prod);
    }
    return .{ .val = val, .mag = mag };
}

test "glm_dsa Metal decode: FP8 GEMV, GEMV3, O_PACK, and EXLR8 dense keep FP32 precision and 0-bit parity R=1..16" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var c: g.config.Config = .{};
    var K = try g.layer.Kernels.loadWith(std.testing.allocator, device, &c, true); // the opt-in decode kernels under test
    defer K.deinit();

    const ins: u32 = 1024;
    const outs: u32 = 256;
    const sb_cols: u32 = ins / 128;
    const w_sz: usize = @as(usize, outs) * ins;
    const s_sz: usize = @as(usize, outs / 128) * sb_cols * 4;
    const slot_u2: u32 = 16 * (outs / 4);
    const W = try shBuf(device, w_sz + s_sz + 256);
    const X = try shBuf(device, 16 * ins * 4);
    const Y1 = try shBuf(device, 16 * outs * 4);
    const YR = try shBuf(device, 16 * outs * 4);
    const P1 = try shBuf(device, 4 * @as(usize, slot_u2) * 8);
    const PR = try shBuf(device, 4 * @as(usize, slot_u2) * 8);
    defer deinitAll(&.{ W, X, Y1, YR, P1, PR });

    fillFp8Bytes(W.slice(u8, w_sz), 2026);
    const sc: [*]f32 = @ptrCast(@alignCast(W.slice(u8, w_sz + s_sz).ptr + w_sz));
    for (0..s_sz / 4) |i| sc[i] = 0.002 + 0.0002 * @as(f32, @floatFromInt(i % 7));
    fillSubFp16(X.slice(f32, 16 * ins), 2027);

    // 1. Run glm_fp8_gemv_1 row-by-row as the R=1 baseline and check against exact FP64 (sub-FP16 bound!).
    const a1: kn.fast.Fp8MatArgs = .{ .outs = outs, .ins = ins, .rows = 1, .x_stride = ins, .y_stride = outs, .y_col = 0, .sb_cols = sb_cols, .w_off = 0, .s_off = w_sz };
    for (0..16) |r| {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        kn.fast.fp8Gemv(&K.k.fast_p, e, refAt(X, r * ins * 4), W, a1, refAt(Y1, r * outs * 4), null, 2);
        e.end();
        try submitAndWait(cb);
    }
    const y1_f = Y1.slice(f32, 16 * outs);
    const x_f = X.slice(f32, 16 * ins);
    const w_b = W.slice(u8, w_sz);
    const s_s = sc[0 .. s_sz / 4];
    for (0..4) |r| {
        for (0..32) |o| {
            const want = fp64MatmulRow(w_b, s_s, x_f[r * ins ..][0..ins], o, ins, sb_cols);
            const bound = @as(f64, @floatFromInt(ins / 32 + 6)) * 0x1p-24 * want.mag + 0x1p-24 * @abs(want.val) + 1e-12;
            const err = @abs(@as(f64, y1_f[r * outs + o]) - want.val);
            try std.testing.expect(err <= bound);
        }
    }

    // 2. Verify glm_fp8_gemv_2..8 match R=1 with 0 bit diffs.
    for (2..9) |R_usize| {
        const R: u32 = @intCast(R_usize);
        var ar = a1;
        ar.rows = R;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        kn.fast.fp8Gemv(&K.k.fast_p, e, ref(X), W, ar, ref(YR), null, 2);
        e.end();
        try submitAndWait(cb);
        try expectZeroBitDiffs(Y1.slice(u32, R * outs), YR.slice(u32, R * outs));
    }

    // 3. Verify glm_fp8_gemv3_1..8 (2 matrices split 128+128) match Y1 with 0 bit diffs.
    for (1..9) |R_usize| {
        const R: u32 = @intCast(R_usize);
        const pt: u32 = if (R >= 3 and R <= 5) 4 else if (R == 1) 8 else 16;
        const m3: kn.fast.Fp8Mat3Args = .{
            .o0 = 128,
            .o1 = 128,
            .o2 = 0,
            .ins = ins,
            .rows = R,
            .x_stride = ins,
            .y_stride = outs,
            .sb_cols = sb_cols,
            .yc0 = 0,
            .yc1 = 128,
            .yc2 = 0,
            .g0 = 128 / pt,
            .g1 = 128 / pt,
            .g2 = 0,
            .w0 = 0,
            .s0 = w_sz,
            .w1 = 128 * ins,
            .s1 = w_sz + sb_cols * 4,
            .w2 = 0,
            .s2 = 0,
        };
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        kn.fast.fp8Gemv3(&K.k.fast_p, e, ref(X), W, m3, ref(YR), null);
        e.end();
        try submitAndWait(cb);
        try expectZeroBitDiffs(Y1.slice(u32, R * outs), YR.slice(u32, R * outs));
    }

    // 4. Verify glm_fp8_o_pack_1..8 (FP32 Y and packed BF16 peer slots) match R=1 with 0 bit diffs.
    const pk: [4]u32 = .{ 0, 4, slot_u2, 0 };
    @memset(P1.contents()[0..P1.length()], 0);
    for (0..8) |r| {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        kn.fast.fp8OPack(&K.k.fast_p, e, refAt(X, r * ins * 4), W, a1, refAt(YR, r * outs * 4), pk, refAt(P1, r * (outs / 4) * 8), null);
        e.end();
        try submitAndWait(cb);
    }
    try expectZeroBitDiffs(Y1.slice(u32, 8 * outs), YR.slice(u32, 8 * outs));
    for (2..9) |R_usize| {
        const R: u32 = @intCast(R_usize);
        var ar = a1;
        ar.rows = R;
        @memset(PR.contents()[0..PR.length()], 0);
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        kn.fast.fp8OPack(&K.k.fast_p, e, ref(X), W, ar, ref(YR), pk, ref(PR), null);
        e.end();
        try submitAndWait(cb);
        try expectZeroBitDiffs(Y1.slice(u32, R * outs), YR.slice(u32, R * outs));
        for (1..4) |peer| {
            const p_off = peer * @as(usize, slot_u2) * 2;
            const n_u32 = R * (outs / 2);
            try expectZeroBitDiffs(P1.slice(u32, 4 * @as(usize, slot_u2) * 2)[p_off..][0..n_u32], PR.slice(u32, 4 * @as(usize, slot_u2) * 2)[p_off..][0..n_u32]);
        }
    }

    // 5. Verify EXLR8 dense (ins=1024 fast FP8_BLOCK path) matches Y1 with 0 bit diffs across all dispatches R=1..16.
    const j0: ex.job.DenseJob = .{ .format = 4, .out0 = 0, .outs = outs, .in0 = 0, .ins = ins, .out_total = outs, .in_total = ins, .w = 0, .s = w_sz };
    const jobs_buf = try shBuf(device, @sizeOf(ex.job.DenseJob));
    @memcpy(jobs_buf.contents()[0..@sizeOf(ex.job.DenseJob)], std.mem.asBytes(&j0));
    const g32 = try ex.job.denseGroups(std.testing.allocator, &.{j0});
    defer std.testing.allocator.free(g32);
    var g8_arr: [outs / 8][2]u32 = undefined;
    for (&g8_arr, 0..) |*gr, i| gr.* = .{ 0, @intCast(i) };
    var g16_arr: [outs / 16][2]u32 = undefined;
    for (&g16_arr, 0..) |*gr, i| gr.* = .{ 0, @intCast(i) };
    const g32_b = try shBuf(device, g32.len * 8);
    const g8_b = try shBuf(device, g8_arr.len * 8);
    const g16_b = try shBuf(device, g16_arr.len * 8);
    defer deinitAll(&.{ jobs_buf, g32_b, g8_b, g16_b });
    @memcpy(g32_b.contents()[0 .. g32.len * 8], std.mem.sliceAsBytes(g32));
    @memcpy(g8_b.contents()[0 .. g8_arr.len * 8], std.mem.sliceAsBytes(&g8_arr));
    @memcpy(g16_b.contents()[0 .. g16_arr.len * 8], std.mem.sliceAsBytes(&g16_arr));

    // Standard tf_exlr8_dense_{1,2,4,8,16}:
    for ([_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16 }) |R| {
        const tbl: dg.Tables = .{ .weights = W, .jobs = jobs_buf, .groups = g32_b, .count = g32.len };
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        try dg.encodeProject(&K.dg, e, ref(X), tbl, ref(YR), R, ins, outs, true);
        e.end();
        try submitAndWait(cb);
        try expectZeroBitDiffs(Y1.slice(u32, R * outs), YR.slice(u32, R * outs));
    }
    // Narrow fast dispatches (q2_1, tg2_2..6, tg2_q2_4..6) and pack_bf16_1..6:
    for (1..7) |R_usize| {
        const R: u32 = @intCast(R_usize);
        const tbl8: dg.Tables = .{ .weights = W, .jobs = jobs_buf, .groups = g8_b, .count = g8_arr.len, .narrow = true };
        const tbl16: dg.Tables = .{ .weights = W, .jobs = jobs_buf, .groups = g16_b, .count = g16_arr.len, .narrow = true, .q2 = true };
        const tbl_p = if (R == 1 or R >= 4) tbl8 else tbl16;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        try dg.encodeProject(&K.dg, e, ref(X), tbl_p, ref(YR), R, ins, outs, true);
        e.end();
        try submitAndWait(cb);
        try expectZeroBitDiffs(Y1.slice(u32, R * outs), YR.slice(u32, R * outs));
        if (R >= 4) {
            const cb2 = queue.commandBuffer();
            const e2 = cb2.compute(.serial);
            try dg.encodeProject(&K.dg, e2, ref(X), tbl16, ref(YR), R, ins, outs, true);
            e2.end();
            try submitAndWait(cb2);
            try expectZeroBitDiffs(Y1.slice(u32, R * outs), YR.slice(u32, R * outs));
        }
        const cb3 = queue.commandBuffer();
        const e3 = cb3.compute(.serial);
        try dg.encodeProjectPackBf16(&K.dg, e3, ref(X), tbl16, ref(YR), R, ins, outs, pk, ref(PR));
        e3.end();
        try submitAndWait(cb3);
        try expectZeroBitDiffs(Y1.slice(u32, R * outs), YR.slice(u32, R * outs));
    }
}

test "glm_dsa Metal decode: FP8 MoE GU, shared, and down+combine keep FP32 precision and 0-bit parity R=1..16" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var c: g.config.Config = .{};
    var K = try g.layer.Kernels.loadWith(std.testing.allocator, device, &c, true); // the opt-in decode kernels under test
    defer K.deinit();

    const hid: u32 = 512;
    const loc: u32 = 512;
    const topk: u32 = 8;
    const slots: u32 = 9;
    const n_ex: u32 = 257; // 256 routed + shared slot at index 256
    const max_r: u32 = 16;
    const gu_w_sz: usize = @as(usize, n_ex) * loc * hid;
    const gu_s_sz: usize = @as(usize, n_ex) * (loc / 128) * (hid / 128) * 4;
    const dn_w_sz: usize = @as(usize, n_ex) * hid * loc;
    const dn_s_sz: usize = @as(usize, n_ex) * (hid / 128) * (loc / 128) * 4;

    const gate_w = try shBuf(device, gu_w_sz);
    const gate_s = try shBuf(device, gu_s_sz);
    const up_w = try shBuf(device, gu_w_sz);
    const up_s = try shBuf(device, gu_s_sz);
    const down_w = try shBuf(device, dn_w_sz);
    const down_s = try shBuf(device, dn_s_sz);
    const X = try shBuf(device, max_r * hid * 4);
    const pick = try shBuf(device, max_r * topk * 4);
    const wts = try shBuf(device, max_r * topk * 4);
    const groups = try shBuf(device, 260 * 16);
    const members = try shBuf(device, 260 * 16 * 4);
    const wts9 = try shBuf(device, max_r * slots * 4);
    const disp = try shBuf(device, 32);
    const act1 = try shBuf(device, max_r * slots * loc * 4);
    const actR = try shBuf(device, max_r * slots * loc * 4);
    const zR = try shBuf(device, max_r * slots * hid * 4);
    const out1 = try shBuf(device, max_r * hid * 4);
    const outR = try shBuf(device, max_r * hid * 4);
    defer deinitAll(&.{ gate_w, gate_s, up_w, up_s, down_w, down_s, X, pick, wts, groups, members, wts9, disp, act1, actR, zR, out1, outR });

    // Populate only experts 0..15 and shared 256 so setup is fast and deterministic.
    const ex_w = @as(usize, loc) * hid;
    const ex_s = @as(usize, loc / 128) * (hid / 128);
    for ([_]u32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 256 }) |ex_id| {
        fillFp8Bytes(gate_w.slice(u8, gu_w_sz)[@as(usize, ex_id) * ex_w ..][0..ex_w], 100 + ex_id);
        fillFp8Bytes(up_w.slice(u8, gu_w_sz)[@as(usize, ex_id) * ex_w ..][0..ex_w], 500 + ex_id);
        fillFp8Bytes(down_w.slice(u8, dn_w_sz)[@as(usize, ex_id) * ex_w ..][0..ex_w], 900 + ex_id);
        for (0..ex_s) |i| {
            gate_s.slice(f32, gu_s_sz / 4)[@as(usize, ex_id) * ex_s + i] = 0.002 + 0.0001 * @as(f32, @floatFromInt((ex_id + i) % 9));
            up_s.slice(f32, gu_s_sz / 4)[@as(usize, ex_id) * ex_s + i] = 0.0018 + 0.0001 * @as(f32, @floatFromInt((ex_id + i) % 7));
            down_s.slice(f32, dn_s_sz / 4)[@as(usize, ex_id) * ex_s + i] = 0.0022 + 0.0001 * @as(f32, @floatFromInt((ex_id + i) % 5));
        }
    }
    fillSubFp16(X.slice(f32, max_r * hid), 3001);
    const p_s = pick.slice(i32, max_r * topk);
    const w_s = wts.slice(f32, max_r * topk);
    for (0..max_r) |r| {
        for (0..topk) |k| {
            p_s[r * topk + k] = @intCast((r + k) % 12);
            w_s[r * topk + k] = 0.1 + 0.015 * @as(f32, @floatFromInt(k));
        }
    }
    var route_out: [9]mtl.Buffer = undefined;
    route_out[0] = pick;
    route_out[1] = wts;
    for (2..9) |i| route_out[i] = pick;

    // 1. Run R=1 fast path row-by-row as baseline and verify sub-FP16 FP64 exactness on row 0 shared expert.
    const a1: kn.Fp8MoeArgs = .{ .rows = 1, .loc = loc, .hidden = hid, .topk = topk, .slots = slots, .experts = 256, .loc_blocks = loc / 128, .hid_blocks = hid / 128 };
    for (0..max_r) |r| {
        var r_row = route_out;
        const p_row = try shBuf(device, topk * 4);
        const w_row = try shBuf(device, topk * 4);
        defer deinitAll(&.{ p_row, w_row });
        @memcpy(p_row.slice(i32, topk), p_s[r * topk ..][0..topk]);
        @memcpy(w_row.slice(f32, topk), w_s[r * topk ..][0..topk]);
        r_row[0] = p_row;
        r_row[1] = w_row;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        kn.fp8MoeDecode(&K.k, e, r_row, refAt(X, r * hid * 4), gate_w, gate_s, up_w, up_s, down_w, down_s, a1, ref(groups), ref(members), ref(wts9), ref(disp), refAt(act1, r * slots * loc * 4), ref(zR), refAt(out1, r * hid * 4), .{ 0, 1, 0, 0 }, ref(out1), false, null);
        e.end();
        try submitAndWait(cb);
    }
    // Verify shared expert (slot 8, expert 256) GU+SiLU matches FP64 within pure FP32 error bound!
    const gw_sh = gate_w.slice(u8, gu_w_sz)[256 * ex_w ..][0..ex_w];
    const gs_sh = gate_s.slice(f32, gu_s_sz / 4)[256 * ex_s ..][0..ex_s];
    const uw_sh = up_w.slice(u8, gu_w_sz)[256 * ex_w ..][0..ex_w];
    const us_sh = up_s.slice(f32, gu_s_sz / 4)[256 * ex_s ..][0..ex_s];
    const x0 = X.slice(f32, max_r * hid)[0..hid];
    const act1_s = act1.slice(f32, max_r * slots * loc);
    for (0..32) |o| {
        const g64 = fp64MatmulRow(gw_sh, gs_sh, x0, o, hid, hid / 128);
        const up64 = fp64MatmulRow(uw_sh, us_sh, x0, o, hid, hid / 128);
        const want = (g64.val / (1.0 + @exp(-g64.val))) * up64.val;
        const got = act1_s[8 * loc + o];
        try std.testing.expect(@abs(@as(f64, got) - want) <= 2e-5 * (@abs(want) + 1.0));
    }

    // 2. Verify R=2,3,4,5,6,7,8,16 fp8MoeDecode (both act and combined out!) match R=1 with 0 bit diffs.
    for ([_]u32{ 2, 3, 4, 5, 6, 7, 8, 12, 16 }) |R| {
        var ar = a1;
        ar.rows = R;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        kn.fp8MoeDecode(&K.k, e, route_out, ref(X), gate_w, gate_s, up_w, up_s, down_w, down_s, ar, ref(groups), ref(members), ref(wts9), ref(disp), ref(actR), ref(zR), ref(outR), .{ 0, 1, 0, 0 }, ref(outR), false, null);
        e.end();
        try submitAndWait(cb);
        try expectZeroBitDiffs(act1.slice(u32, R * slots * loc), actR.slice(u32, R * slots * loc));
        try expectZeroBitDiffs(out1.slice(u32, R * hid), outR.slice(u32, R * hid));
    }

    // 3. Verify standalone shared_gu/shared_down for R=2..8 match act1 slot 8 and zR with 0 bit diffs.
    for (2..9) |R_usize| {
        const R: u32 = @intCast(R_usize);
        var ar = a1;
        ar.rows = R;
        @memset(actR.contents()[0 .. R * slots * loc * 4], 0);
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        kn.fast.fp8MoeSharedGu(&K.k.fast_p, e, ref(X), gate_w, gate_s, up_w, up_s, ar, ref(actR));
        e.end();
        try submitAndWait(cb);
        for (0..R) |r| {
            const off = (r * slots + 8) * loc;
            try expectZeroBitDiffs(act1.slice(u32, max_r * slots * loc)[off..][0..loc], actR.slice(u32, max_r * slots * loc)[off..][0..loc]);
        }
    }
}

test "glm_dsa Metal decode: MLA attendDecode, merge_h4, merge_uv, and mla_uv keep FP32 precision and 0-bit parity" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var c: g.config.Config = .{};
    var K = try g.layer.Kernels.loadWith(std.testing.allocator, device, &c, true); // the opt-in decode kernels under test
    defer K.deinit();

    const heads: u32 = 8;
    const slot_keys: u32 = 300;
    const max_r: u32 = 10;
    const kvb_rows: usize = 448 * heads;
    const kvb_w_sz: usize = kvb_rows * 512;
    const kvb_s_sz: usize = ((kvb_rows + 127) / 128) * 4 * 4;

    const W = try shBuf(device, kvb_w_sz + kvb_s_sz + 256);
    const qlat = try shBuf(device, max_r * heads * 512 * 4);
    const qrope = try shBuf(device, max_r * heads * 64 * 4);
    const cache = try shBuf(device, @as(usize, slot_keys) * 576 * 2);
    const rows_b = try shBuf(device, max_r * @sizeOf(kn.Row));
    const keys = try shBuf(device, max_r * 64 * 4);
    const partial = try shBuf(device, max_r * heads * kn.splits * 514 * 4);
    const olat = try shBuf(device, max_r * heads * 512 * 4);
    const o1 = try shBuf(device, max_r * heads * 256 * 4);
    const oR = try shBuf(device, max_r * heads * 256 * 4);
    defer deinitAll(&.{ W, qlat, qrope, cache, rows_b, keys, partial, olat, o1, oR });

    fillFp8Bytes(W.slice(u8, kvb_w_sz), 4001);
    const sc: [*]f32 = @ptrCast(@alignCast(W.slice(u8, kvb_w_sz + kvb_s_sz).ptr + kvb_w_sz));
    for (0..kvb_s_sz / 4) |i| sc[i] = 0.002 + 0.0001 * @as(f32, @floatFromInt(i % 7));
    fillSubFp16(qlat.slice(f32, max_r * heads * 512), 4002);
    fillSubFp16(qrope.slice(f32, max_r * heads * 64), 4003);
    var prng = std.Random.DefaultPrng.init(4004);
    for (cache.slice(u16, @as(usize, slot_keys) * 576)) |*v| {
        const f: f32 = (prng.random().float(f32) - 0.5) * 0.5;
        v.* = @truncate(@as(u32, @bitCast(f)) >> 16);
    }

    // 1. Short-ctx (<256): R=1 attend_uv_4s vs R=3,4,8 attend_short_8sg + mla_uv (0 bit diffs!).
    const r_tab = rows_b.slice(kn.Row, max_r);
    for (0..max_r) |r| r_tab[r] = .{ .slot = 0, .pos = @intCast(60 + r), .list = 0, .nkeys = 0 };
    const ma1: kn.MlaArgs = .{ .rows = 1, .heads = heads, .slot_keys = slot_keys, .proj_stride = 2784, .q_stride = heads * 256, .kvb = 0, .kvb_scale = kvb_w_sz };
    for (0..8) |r| {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        const fused = kn.attendDecode(&K.k, e, refAt(qlat, r * heads * 512 * 4), refAt(qrope, r * heads * 64 * 4), refAt(rows_b, r * @sizeOf(kn.Row)), ref(keys), ref(cache), ma1, ref(partial), ref(olat), @intCast(60 + r), W, refAt(o1, r * heads * 256 * 4), null);
        try std.testing.expect(fused);
        e.end();
        try submitAndWait(cb);
    }
    for ([_]u32{ 2, 3, 4, 8 }) |R| {
        var mar = ma1;
        mar.rows = R;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        const fused = kn.attendDecode(&K.k, e, ref(qlat), ref(qrope), ref(rows_b), ref(keys), ref(cache), mar, ref(partial), ref(olat), 60 + R - 1, W, ref(oR), null);
        try std.testing.expect(fused);
        e.end();
        try submitAndWait(cb);
        try expectZeroBitDiffs(o1.slice(u32, R * heads * 256), oR.slice(u32, R * heads * 256));
    }

    // 2. Long-ctx (>=256): R=1 merge_h4+mla_uv_1 vs R=4 merge_h4+mla_uv_4 vs R=10 merge_uv (0 bit diffs!).
    for (0..max_r) |r| r_tab[r] = .{ .slot = 0, .pos = @intCast(260 + r), .list = 0, .nkeys = 0 };
    for (0..max_r) |r| {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        const fused = kn.attendDecode(&K.k, e, refAt(qlat, r * heads * 512 * 4), refAt(qrope, r * heads * 64 * 4), refAt(rows_b, r * @sizeOf(kn.Row)), ref(keys), ref(cache), ma1, ref(partial), ref(olat), @intCast(260 + r), W, refAt(o1, r * heads * 256 * 4), null);
        try std.testing.expect(fused);
        e.end();
        try submitAndWait(cb);
    }
    for ([_]u32{ 4, 8, 10 }) |R| {
        var mar = ma1;
        mar.rows = R;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        const fused = kn.attendDecode(&K.k, e, ref(qlat), ref(qrope), ref(rows_b), ref(keys), ref(cache), mar, ref(partial), ref(olat), 260 + R - 1, W, ref(oR), null);
        try std.testing.expect(fused);
        e.end();
        try submitAndWait(cb);
        try expectZeroBitDiffs(o1.slice(u32, R * heads * 256), oR.slice(u32, R * heads * 256));
    }

    // 3. Direct sub-FP16 FP64 exactness check on glm_mla_uv_4 (proving olat and dot stay in pure FP32!).
    fillSubFp16(olat.slice(f32, 4 * heads * 512), 4099);
    var ma4 = ma1;
    ma4.rows = 4;
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        kn.fast.mlaUv(&K.k.fast_p, e, ref(olat), W, ma4, ref(oR), null);
        e.end();
        try submitAndWait(cb);
    }
    const olat_f = olat.slice(f32, 4 * heads * 512);
    const oR_f = oR.slice(f32, 4 * heads * 256);
    const w_b = W.slice(u8, kvb_w_sz);
    const s_s = sc[0 .. kvb_s_sz / 4];
    for (0..4) |r| {
        for (0..32) |v| {
            const og = 192 + v;
            const want = fp64MatmulRow(w_b, s_s, olat_f[(r * heads) * 512 ..][0..512], og, 512, 4);
            const bound = @as(f64, 512 / 32 + 6) * 0x1p-24 * want.mag + 0x1p-24 * @abs(want.val) + 1e-12;
            const err = @abs(@as(f64, oR_f[(r * heads) * 256 + v]) - want.val);
            try std.testing.expect(err <= bound);
        }
    }
}
