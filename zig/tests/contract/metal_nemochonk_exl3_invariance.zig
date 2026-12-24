//! Bitwise row-count invariance (diff_bits == 0) across Metal 4 EXL3 dense, FFN, and pruned MoE seams.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const nc_lib = @import("nemochonk_metallib");
const ref = @import("metal_nemochonk_exl3_ref.zig");

const c = contract.spec;
const shared_opts = mtl.ResourceOptions.shared;

fn diffU16(a: []const u16, b: []const u16) usize {
    var n: usize = 0;
    for (a, b) |av, bv| if (av != bv) {
        n += 1;
    };
    return n;
}

fn align16(n: usize) usize {
    return (n + 15) & ~@as(usize, 15);
}

fn commitWait(cb: mtl.CommandBuffer) !void {
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.debug.print("FAIL nemochonk exl3 invariance GPU error: {s}\n", .{msg});
        return error.GpuFailed;
    }
}

fn checkDenseAndFfn(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, lib: mtl.Library, rng: std.Random) !usize {
    const p_rot_in = try mtl.Pipeline.init(device, lib, "nc_exl3_rot_in", false);
    defer p_rot_in.deinit();
    const p_rot_out = try mtl.Pipeline.init(device, lib, "nc_exl3_rot_out", false);
    defer p_rot_out.deinit();
    const p_relu2 = try mtl.Pipeline.init(device, lib, "nc_exl3_rot_out_relu2_rot_in", false);
    defer p_relu2.deinit();
    const p_gemm_out = try mtl.Pipeline.init(device, lib, "nc_exl3_fp16_gemm_out", false);
    defer p_gemm_out.deinit();
    const p_gemm_relu = try mtl.Pipeline.init(device, lib, "nc_exl3_fp16_gemm_relu2_rot", false);
    defer p_gemm_relu.deinit();

    const shapes = [_]struct { n: u32, k: u32 }{
        .{ .n = 768, .k = 3072 },
        .{ .n = 3072, .k = 3072 },
        .{ .n = 12288, .k = 3072 },
        .{ .n = 3072, .k = 12288 },
    };
    const test_rows = [_]u32{ 1, 2, 4, 8, 16, 32, 33, 48, 55, 57, 64, 128, 129 };
    const max_r: u32 = 129;
    var fails: usize = 0;

    for ([_]u8{ 4, 3 }) |bits| {
        const tile_b: usize = if (bits == 3) 96 else 128;
        const pair_b: u64 = tile_b * 2;
        const p_deq = try mtl.Pipeline.init(device, lib, if (bits == 3) "nc_exl3_k3_deq_f16" else "nc_exl3_k4_deq_f16", false);
        defer p_deq.deinit();
        var p_sm: [6]mtl.Pipeline = undefined;
        var p_sk: [6]mtl.Pipeline = undefined;
        const ms = [_][]const u8{ "1", "2", "4", "8", "16", "32" };
        for (ms, 0..) |m, i| {
            var nb: [48]u8 = undefined;
            p_sm[i] = try mtl.Pipeline.init(device, lib, try ref.fmtZ(&nb, "nc_exl3_k{d}_m{s}", .{ bits, m }), false);
            p_sk[i] = try mtl.Pipeline.init(device, lib, try ref.fmtZ(&nb, "nc_exl3_k{d}_sk4_m{s}", .{ bits, m }), false);
        }
        defer for (p_sm) |pl| pl.deinit();
        defer for (p_sk) |pl| pl.deinit();

        for (shapes) |sh| {
            const N = sh.n;
            const K = sh.k;
            const b_x = try device.buffer(@as(usize, max_r) * K * 2, shared_opts);
            defer b_x.deinit();
            const hx = b_x.slice(u16, @as(usize, max_r) * K);
            for (0..K) |ki| hx[ki] = c.toBf16((rng.float(f32) * 2.0 - 1.0) * 1.5);
            // Repeat row 0 across rows 1..128 so we also verify identical-row invariance at tail index 128.
            for (1..max_r) |r| @memcpy(hx[r * K ..][0..K], hx[0..K]);

            const b_suh = try device.buffer(@as(usize, K) * 2, shared_opts);
            defer b_suh.deinit();
            const b_svh = try device.buffer(@as(usize, N) * 2, shared_opts);
            defer b_svh.deinit();
            for (b_suh.slice(f16, K)) |*v| v.* = @floatCast(if (rng.boolean()) @as(f32, 1.0) else -1.0);
            for (b_svh.slice(f16, N)) |*v| v.* = @floatCast(0.5 + rng.float(f32));

            const raw = try a.alignedAlloc(u8, .@"2", @as(usize, K / 16) * (N / 16) * tile_b);
            defer a.free(raw);
            rng.bytes(raw);
            const rep = try ref.pairRepack(a, raw, K, N, tile_b);
            defer a.free(rep);
            const b_tr = try device.buffer(rep.len, shared_opts);
            defer b_tr.deinit();
            @memcpy(b_tr.contents()[0..rep.len], rep);

            const b_xrot = try device.buffer(@as(usize, max_r) * K * 2, shared_opts);
            defer b_xrot.deinit();
            const b_sums = try device.buffer(@as(usize, 4) * 32 * N * 4, shared_opts);
            defer b_sums.deinit();
            const b_deq = try device.buffer(@as(usize, N) * K * 2, shared_opts);
            defer b_deq.deinit();
            const b_y = try device.buffer(@as(usize, max_r) * N * 2, shared_opts);
            defer b_y.deinit();

            const ref_r1 = try a.alloc(u16, N);
            defer a.free(ref_r1);
            const sk4 = ref.useSk4(N, K);
            const da = ref.DenseArgs{ .rows = 1, .n = N, .k = K, .ks = pair_b, .ns = (K / 16) * pair_b };

            for (test_rows) |rows| {
                var da_r = da;
                da_r.rows = rows;
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                const cb = queue.commandBuffer();
                const e = cb.compute(.serial);
                e.setPipeline(p_rot_in);
                e.setBuffer(b_x, 0, 0);
                e.setBuffer(b_suh, 0, 1);
                e.setBuffer(b_xrot, 0, 2);
                e.setValue(ref.RotInArgs{ .rows = rows, .k = K, .x_stride = K }, 3);
                e.dispatchGroups(mtl.Size.of((K / 128 + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));
                if (rows > 32) {
                    e.setPipeline(p_deq);
                    e.setBuffer(b_tr, 0, 0);
                    e.setBuffer(b_deq, 0, 1);
                    e.setValue(da_r, 2);
                    e.dispatchGroups(mtl.Size.of(N / 32, (K / 16 + 3) / 4, 1), mtl.Size.of(128, 1, 1));
                    const tn = (N + 127) / 128;
                    const tm = (rows + 63) / 64;
                    const ga = ref.Fp16GemmArgs{ .rows = rows, .n = N, .k = K, .swz = 0, .tn = tn, .tm = tm, .y_stride = N, .pad1 = 0, .pad2 = if (sk4) 1 else 0 };
                    e.setPipeline(p_gemm_out);
                    e.setBuffer(b_xrot, 0, 0);
                    e.setBuffer(b_deq, 0, 1);
                    e.setBuffer(b_svh, 0, 2);
                    e.setBuffer(b_y, 0, 3);
                    e.setValue(ga, 4);
                    e.dispatchGroups(mtl.Size.of(tn, tm, 1), mtl.Size.of(256, 1, 1));
                } else {
                    const rb: usize = if (rows <= 1) 0 else if (rows <= 2) 1 else if (rows <= 4) 2 else if (rows <= 8) 3 else if (rows <= 16) 4 else 5;
                    e.setPipeline(if (sk4) p_sk[rb] else p_sm[rb]);
                    e.setBuffer(b_xrot, 0, 0);
                    e.setBuffer(b_tr, 0, 1);
                    e.setBuffer(b_sums, 0, 2);
                    e.setValue(da_r, 3);
                    e.dispatchGroups(mtl.Size.of(N / 32, 1, if (sk4) 4 else 1), mtl.Size.of(256, 1, 1));
                    e.setPipeline(p_rot_out);
                    e.setBuffer(b_sums, 0, 0);
                    e.setBuffer(b_svh, 0, 1);
                    e.setBuffer(b_y, 0, 2);
                    e.setValue(ref.RotOutArgs{ .rows = rows, .n = N, .y_stride = N, .splits = if (sk4) 4 else 1 }, 3);
                    e.dispatchGroups(mtl.Size.of((N / 128 + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));
                }
                e.end();
                try commitWait(cb);
                const got = b_y.slice(u16, @as(usize, rows) * N);
                if (rows == 1) {
                    @memcpy(ref_r1, got[0..N]);
                } else {
                    var worst_r: usize = 0;
                    var worst_d: usize = 0;
                    for (0..rows) |r| {
                        const dr = diffU16(got[r * N ..][0..N], ref_r1);
                        if (dr > worst_d) {
                            worst_d = dr;
                            worst_r = r;
                        }
                    }
                    if (worst_d != 0) {
                        std.debug.print("FAIL nemochonk exl3 dense k{d} {d}x{d} rows={d}: row={d} diff={d}\n", .{ bits, N, K, rows, worst_r, worst_d });
                        fails += 1;
                    }
                }
            }

            // Also verify fused W1 relu2+rot_in -> W2 seam across rows=1..129 on square 3072x3072.
            if (N == 3072 and K == 3072) {
                const b_act = try device.buffer(@as(usize, max_r) * N * 2, shared_opts);
                defer b_act.deinit();
                for (test_rows) |rows| {
                    var da_r = da;
                    da_r.rows = rows;
                    const pool = mtl.objc.Pool.push();
                    defer pool.pop();
                    const cb = queue.commandBuffer();
                    const e = cb.compute(.serial);
                    e.setPipeline(p_rot_in);
                    e.setBuffer(b_x, 0, 0);
                    e.setBuffer(b_suh, 0, 1);
                    e.setBuffer(b_xrot, 0, 2);
                    e.setValue(ref.RotInArgs{ .rows = rows, .k = K, .x_stride = K }, 3);
                    e.dispatchGroups(mtl.Size.of((K / 128 + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));
                    if (rows > 32) {
                        e.setPipeline(p_deq);
                        e.setBuffer(b_tr, 0, 0);
                        e.setBuffer(b_deq, 0, 1);
                        e.setValue(da_r, 2);
                        e.dispatchGroups(mtl.Size.of(N / 32, (K / 16 + 3) / 4, 1), mtl.Size.of(128, 1, 1));
                        const tn = (N + 127) / 128;
                        const tm = (rows + 63) / 64;
                        const ga1 = ref.Fp16GemmArgs{ .rows = rows, .n = N, .k = K, .swz = 0, .tn = tn, .tm = tm, .pad1 = 0, .clamp_scale = 16.0, .pad2 = 1 };
                        e.setPipeline(p_gemm_relu);
                        e.setBuffer(b_xrot, 0, 0);
                        e.setBuffer(b_deq, 0, 1);
                        e.setBuffer(b_svh, 0, 2);
                        e.setBuffer(b_suh, 0, 3);
                        e.setBuffer(b_act, 0, 4);
                        e.setValue(ga1, 5);
                        e.dispatchGroups(mtl.Size.of(tn, tm, 1), mtl.Size.of(256, 1, 1));
                        const ga2 = ref.Fp16GemmArgs{ .rows = rows, .n = N, .k = K, .swz = 0, .tn = tn, .tm = tm, .y_stride = N, .pad1 = 0, .pad2 = 1 };
                        e.setPipeline(p_gemm_out);
                        e.setBuffer(b_act, 0, 0);
                        e.setBuffer(b_deq, 0, 1);
                        e.setBuffer(b_svh, 0, 2);
                        e.setBuffer(b_y, 0, 3);
                        e.setValue(ga2, 4);
                        e.dispatchGroups(mtl.Size.of(tn, tm, 1), mtl.Size.of(256, 1, 1));
                    } else {
                        const rb: usize = if (rows <= 1) 0 else if (rows <= 2) 1 else if (rows <= 4) 2 else if (rows <= 8) 3 else if (rows <= 16) 4 else 5;
                        e.setPipeline(p_sk[rb]);
                        e.setBuffer(b_xrot, 0, 0);
                        e.setBuffer(b_tr, 0, 1);
                        e.setBuffer(b_sums, 0, 2);
                        e.setValue(da_r, 3);
                        e.dispatchGroups(mtl.Size.of(N / 32, 1, 4), mtl.Size.of(256, 1, 1));
                        e.setPipeline(p_relu2);
                        e.setBuffer(b_sums, 0, 0);
                        e.setBuffer(b_svh, 0, 1);
                        e.setBuffer(b_suh, 0, 2);
                        e.setBuffer(b_act, 0, 3);
                        e.setValue(ref.Relu2RotArgs{ .rows = rows, .n = N, .splits = 4, .clamp_scale = 16.0 }, 4);
                        e.dispatchGroups(mtl.Size.of((N / 128 + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));
                        e.setPipeline(p_sk[rb]);
                        e.setBuffer(b_act, 0, 0);
                        e.setBuffer(b_tr, 0, 1);
                        e.setBuffer(b_sums, 0, 2);
                        e.setValue(da_r, 3);
                        e.dispatchGroups(mtl.Size.of(N / 32, 1, 4), mtl.Size.of(256, 1, 1));
                        e.setPipeline(p_rot_out);
                        e.setBuffer(b_sums, 0, 0);
                        e.setBuffer(b_svh, 0, 1);
                        e.setBuffer(b_y, 0, 2);
                        e.setValue(ref.RotOutArgs{ .rows = rows, .n = N, .y_stride = N, .splits = 4 }, 3);
                        e.dispatchGroups(mtl.Size.of((N / 128 + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));
                    }
                    e.end();
                    try commitWait(cb);
                    const got = b_y.slice(u16, @as(usize, rows) * N);
                    if (rows == 1) {
                        @memcpy(ref_r1, got[0..N]);
                    } else {
                        var worst_r: usize = 0;
                        var worst_d: usize = 0;
                        for (0..rows) |r| {
                            const dr = diffU16(got[r * N ..][0..N], ref_r1);
                            if (dr > worst_d) {
                                worst_d = dr;
                                worst_r = r;
                            }
                        }
                        if (worst_d != 0) {
                            std.debug.print("FAIL nemochonk exl3 denseFfn k{d} rows={d}: row={d} diff={d}\n", .{ bits, rows, worst_r, worst_d });
                            fails += 1;
                        }
                    }
                }
            }
        }
    }
    return fails;
}

fn checkPrunedMoe(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, lib: mtl.Library, rng: std.Random) !usize {
    const p_rot_in = try mtl.Pipeline.init(device, lib, "nc_exl3_rot_in", false);
    defer p_rot_in.deinit();
    const p_bucket = try mtl.Pipeline.init(device, lib, "nc_xp_exl3_bucket", false);
    defer p_bucket.deinit();
    const p_gather = try mtl.Pipeline.init(device, lib, "nc_xp_exl3_gather_x", false);
    defer p_gather.deinit();
    const p_w2_out = try mtl.Pipeline.init(device, lib, "nc_xp_exl3_w2_out", false);
    defer p_w2_out.deinit();
    const p_combine = try mtl.Pipeline.init(device, lib, "nc_xp_exl3_combine_norm_bf16", false);
    defer p_combine.deinit();

    const E: u32 = 8;
    const L: u32 = 768;
    const topk: u32 = 2;
    const max_r: u32 = 129;
    const max_p: u32 = max_r * topk;
    const active_is = [E]u32{ 0, 1, 127, 128, 129, 255, 256, 384 };
    const padded_is = [E]u32{ 128, 128, 128, 128, 256, 256, 256, 384 };
    const max_pad: u32 = 384;
    const test_rows = [_]u32{ 1, 2, 8, 16, 17, 32, 33, 55, 57, 64, 128, 129 };
    var fails: usize = 0;

    const b_x = try device.buffer(@as(usize, max_r) * L * 2, shared_opts);
    defer b_x.deinit();
    const hx = b_x.slice(u16, @as(usize, max_r) * L);
    for (0..L) |li| hx[li] = c.toBf16((rng.float(f32) * 2.0 - 1.0) * 1.5);
    for (1..max_r) |r| @memcpy(hx[r * L ..][0..L], hx[0..L]);

    const b_suh = try device.buffer(@as(usize, L) * 2, shared_opts);
    defer b_suh.deinit();
    const b_norm = try device.buffer(@as(usize, L) * 2, shared_opts);
    defer b_norm.deinit();
    for (b_suh.slice(f16, L)) |*v| v.* = @floatCast(if (rng.boolean()) @as(f32, 1.0) else -1.0);
    for (b_norm.slice(u16, L)) |*v| v.* = c.toBf16(0.5 + rng.float(f32));

    const b_tids = try device.buffer(@as(usize, max_p) * 4, shared_opts);
    defer b_tids.deinit();
    const b_tw = try device.buffer(@as(usize, max_p) * 4, shared_opts);
    defer b_tw.deinit();
    const htids = b_tids.slice(u32, max_p);
    const htw = b_tw.slice(f32, max_p);
    // All 129 rows hit expert 7 (two bmax=128 buckets) and expert 3 (matching row 0 & tail row 128).
    for (0..max_r) |r| {
        htids[r * topk + 0] = 7;
        htids[r * topk + 1] = if (r == 0 or r == max_r - 1) 3 else @intCast(r % 7);
        htw[r * topk + 0] = 0.6;
        htw[r * topk + 1] = 0.4;
    }

    const b_xrot = try device.buffer(@as(usize, max_r) * L * 2, shared_opts);
    defer b_xrot.deinit();
    const b_xsort = try device.buffer(@as(usize, max_p) * L * 2, shared_opts);
    defer b_xsort.deinit();
    const b_act = try device.buffer(@as(usize, max_p) * max_pad * 2, shared_opts);
    defer b_act.deinit();
    const b_sums = try device.buffer(@as(usize, max_p) * L * 4, shared_opts);
    defer b_sums.deinit();
    const b_xpout = try device.buffer(@as(usize, max_p) * L * 2, shared_opts);
    defer b_xpout.deinit();
    const b_bkt = try device.buffer((E + max_p / 8 + 64) * 16, shared_opts);
    defer b_bkt.deinit();
    const b_bp = try device.buffer(@as(usize, max_p) * 4, shared_opts);
    defer b_bp.deinit();
    const b_wh = try device.buffer(@as(usize, max_p) * 4, shared_opts);
    defer b_wh.deinit();
    const b_bc = try device.buffer(16, shared_opts);
    defer b_bc.deinit();
    const b_ind = try device.buffer(64, shared_opts);
    defer b_ind.deinit();
    const b_out = try device.buffer(@as(usize, max_r) * L * 2, shared_opts);
    defer b_out.deinit();

    for ([_]u8{ 4, 3 }) |bits| {
        const k3 = (bits == 3);
        const tile_b: usize = if (k3) 96 else 128;
        const pair_b: usize = tile_b * 2;
        const pref = if (k3) "nc_xp_exl3_k3_" else "nc_xp_exl3_";
        const ms = [_][]const u8{ "1", "8", "16", "32" };
        var pw1: [4]mtl.Pipeline = undefined;
        var pw2: [4]mtl.Pipeline = undefined;
        for (ms, 0..) |m, i| {
            var nb: [48]u8 = undefined;
            pw1[i] = try mtl.Pipeline.init(device, lib, try ref.fmtZ(&nb, "{s}w1_act_m{s}", .{ pref, m }), false);
            pw2[i] = try mtl.Pipeline.init(device, lib, try ref.fmtZ(&nb, "{s}w2_m{s}", .{ pref, m }), false);
        }
        defer for (pw1) |pl| pl.deinit();
        defer for (pw2) |pl| pl.deinit();
        const pw1_p = try mtl.Pipeline.init(device, lib, if (k3) "nc_xp_exl3_k3_w1_p128_act" else "nc_xp_exl3_w1_p128_act", false);
        defer pw1_p.deinit();
        const pw2_p = try mtl.Pipeline.init(device, lib, if (k3) "nc_xp_exl3_k3_w2_p128_out" else "nc_xp_exl3_w2_p128_out", false);
        defer pw2_p.deinit();

        var total_b: usize = 0;
        for (padded_is) |pad| {
            const tr_b = (L / 16) * (@as(usize, pad) / 16) * tile_b;
            total_b += align16(tr_b) * 2 + align16(@as(usize, pad) * 2) * 2 + align16(L * 2);
        }
        const b_slab = try device.buffer(align16(total_b), shared_opts);
        defer b_slab.deinit();
        const slab = b_slab.contents()[0..align16(total_b)];
        rng.bytes(slab);
        const b_tbl = try device.buffer(E * @sizeOf(ref.ExpertDesc), shared_opts);
        defer b_tbl.deinit();
        const descs = b_tbl.slice(ref.ExpertDesc, E);
        const base_addr = b_slab.gpuAddress();
        var off: usize = 0;
        for (0..E) |ei| {
            const pad: usize = padded_is[ei];
            const tr_b = (L / 16) * (pad / 16) * tile_b;
            const o1 = off;
            off = align16(o1 + tr_b);
            const o2 = off;
            off = align16(o2 + tr_b);
            const osv1 = off;
            for (0..pad) |j| std.mem.writeInt(u16, slab[osv1 + j * 2 ..][0..2], @bitCast(@as(f16, @floatCast(0.5 + 0.25 * @as(f32, @floatFromInt(j % 4))))), .little);
            off = align16(osv1 + pad * 2);
            const osu2 = off;
            for (0..pad) |j| std.mem.writeInt(u16, slab[osu2 + j * 2 ..][0..2], @bitCast(@as(f16, if (j % 2 == 0) 1.0 else -1.0)), .little);
            off = align16(osu2 + pad * 2);
            const osv2 = off;
            for (0..L) |j| std.mem.writeInt(u16, slab[osv2 + j * 2 ..][0..2], @bitCast(@as(f16, @floatCast(0.5 + 0.25 * @as(f32, @floatFromInt(j % 4))))), .little);
            off = align16(osv2 + L * 2);
            descs[ei] = .{
                .w1_trellis = base_addr + o1,
                .w2_trellis = base_addr + o2,
                .w1_svh = base_addr + osv1,
                .w2_suh = base_addr + osu2,
                .w2_svh = base_addr + osv2,
                .active_i = active_is[ei],
                .padded_i = padded_is[ei],
                .w1_n_stride = (L / 16) * pair_b,
                .w2_n_stride = (pad / 16) * pair_b,
            };
        }

        const ref_r1 = try a.alloc(u16, L);
        defer a.free(ref_r1);
        for (test_rows) |rows| {
            const pairs = rows * topk;
            const ma = ref.MoeArgs{ .rows = rows, .latent = L, .max_inter = max_pad, .experts = E, .topk = topk, .bucketed = if (rows > 1) 1 else 0, .clamp_scale = 16.0 };
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            e.useResource(b_slab, 1);
            e.setPipeline(p_rot_in);
            e.setBuffer(b_x, 0, 0);
            e.setBuffer(b_suh, 0, 1);
            e.setBuffer(b_xrot, 0, 2);
            e.setValue(ref.RotInArgs{ .rows = rows, .k = L, .x_stride = L }, 3);
            e.dispatchGroups(mtl.Size.of((L / 128 + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));
            if (rows >= 2) {
                e.setPipeline(p_bucket);
                e.setBuffer(b_tids, 0, 0);
                e.setBuffer(b_bkt, 0, 1);
                e.setBuffer(b_bp, 0, 2);
                e.setBuffer(b_wh, 0, 3);
                e.setBuffer(b_bc, 0, 4);
                e.setBuffer(b_ind, 0, 5);
                e.setValue(ma, 6);
                e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
                e.setPipeline(p_gather);
                e.setBuffer(b_xrot, 0, 0);
                e.setBuffer(b_bp, 0, 1);
                e.setBuffer(b_xsort, 0, 2);
                e.setValue(ma, 3);
                e.dispatchGroups(mtl.Size.of((pairs + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
            }
            if (rows == 1) {
                e.setPipeline(pw1[0]);
                e.setBuffer(b_xrot, 0, 0);
                e.setBuffer(b_tbl, 0, 1);
                e.setBuffer(b_tids, 0, 2);
                e.setBuffer(b_bkt, 0, 3);
                e.setBuffer(b_bc, 0, 4);
                e.setBuffer(b_act, 0, 5);
                e.setValue(ma, 6);
                e.dispatchGroups(mtl.Size.of((max_pad + 127) / 128, topk, 1), mtl.Size.of(256, 1, 1));
            } else if (rows <= 32) {
                e.setPipeline(pw1[if (rows <= 8) 1 else if (rows <= 16) 2 else 3]);
                e.setBuffer(b_xsort, 0, 0);
                e.setBuffer(b_tbl, 0, 1);
                e.setBuffer(b_tids, 0, 2);
                e.setBuffer(b_bkt, 0, 3);
                e.setBuffer(b_bc, 0, 4);
                e.setBuffer(b_act, 0, 5);
                e.setValue(ma, 6);
                e.dispatchIndirect(b_ind, 32, mtl.Size.of(256, 1, 1));
            } else {
                e.setPipeline(pw1_p);
                e.setBuffer(b_xsort, 0, 0);
                e.setBuffer(b_tbl, 0, 1);
                e.setBuffer(b_bkt, 0, 2);
                e.setBuffer(b_bc, 0, 3);
                e.setBuffer(b_act, 0, 4);
                e.setValue(ma, 5);
                e.dispatchIndirect(b_ind, 32, mtl.Size.of(256, 1, 1));
            }
            if (rows == 1) {
                e.setPipeline(pw2[0]);
                e.setBuffer(b_act, 0, 0);
                e.setBuffer(b_tbl, 0, 1);
                e.setBuffer(b_tids, 0, 2);
                e.setBuffer(b_bkt, 0, 3);
                e.setBuffer(b_bc, 0, 4);
                e.setBuffer(b_sums, 0, 5);
                e.setValue(ma, 6);
                e.dispatchGroups(mtl.Size.of(L / 32, topk, 1), mtl.Size.of(256, 1, 1));
            } else if (rows <= 32) {
                e.setPipeline(pw2[if (rows <= 8) 1 else if (rows <= 16) 2 else 3]);
                e.setBuffer(b_act, 0, 0);
                e.setBuffer(b_tbl, 0, 1);
                e.setBuffer(b_tids, 0, 2);
                e.setBuffer(b_bkt, 0, 3);
                e.setBuffer(b_bc, 0, 4);
                e.setBuffer(b_sums, 0, 5);
                e.setValue(ma, 6);
                e.dispatchIndirect(b_ind, 16, mtl.Size.of(256, 1, 1));
            } else {
                e.setPipeline(pw2_p);
                e.setBuffer(b_act, 0, 0);
                e.setBuffer(b_tbl, 0, 1);
                e.setBuffer(b_bkt, 0, 2);
                e.setBuffer(b_bc, 0, 3);
                e.setBuffer(b_sums, 0, 4);
                e.setValue(ma, 5);
                e.dispatchIndirect(b_ind, 48, mtl.Size.of(256, 1, 1));
            }
            if (rows <= 32) {
                e.setPipeline(p_w2_out);
                e.setBuffer(b_sums, 0, 0);
                e.setBuffer(b_tbl, 0, 1);
                e.setBuffer(b_tids, 0, 2);
                e.setBuffer(b_bp, 0, 3);
                e.setBuffer(b_xpout, 0, 4);
                e.setValue(ma, 5);
                e.dispatchGroups(mtl.Size.of(L / 128, pairs, 1), mtl.Size.of(32, 1, 1));
            }
            e.setPipeline(p_combine);
            e.setBuffer(if (rows > 32) b_sums else b_xpout, 0, 0);
            e.setBuffer(b_tids, 0, 1);
            e.setBuffer(b_wh, 0, 2);
            e.setBuffer(b_tw, 0, 3);
            e.setBuffer(b_norm, 0, 4);
            e.setBuffer(b_out, 0, 5);
            e.setValue(ma, 6);
            e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(128, 1, 1));
            e.end();
            try commitWait(cb);
            const got = b_out.slice(u16, @as(usize, rows) * L);
            if (rows == 1) {
                @memcpy(ref_r1, got[0..L]);
            } else {
                const d0 = diffU16(got[0..L], ref_r1);
                const dt = if (rows == max_r) diffU16(got[@as(usize, rows - 1) * L ..][0..L], ref_r1) else 0;
                if (d0 != 0 or dt != 0) {
                    std.debug.print("FAIL nemochonk exl3 pruned_moe k{d} rows={d}: row0_diff={d} tail_diff={d}\n", .{ bits, rows, d0, dt });
                    fails += 1;
                }
            }
        }
    }
    return fails;
}

pub fn run(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, only: ?[]const u8, seed: u64) !usize {
    if (!device.tensorUnits()) return 0;
    if (only) |needle| if (std.mem.indexOf(u8, "nemochonk exl3 nax", needle) == null) return 0;
    const lib = try mtl.Library.fromBytes(device, nc_lib.bytes);
    defer lib.deinit();
    var prng = std.Random.DefaultPrng.init(seed ^ 0x5EED_E313);
    const rng = prng.random();
    var fails: usize = 0;
    fails += try checkDenseAndFfn(a, device, queue, lib, rng);
    fails += try checkPrunedMoe(a, device, queue, lib, rng);
    std.debug.print("{s} nemochonk exl3 row-invariance: dense (768/3072/12288), denseFfn, and pruned MoE (rows 1..129, k4+k3) diff_bits==0 ({d} problems)\n", .{
        if (fails == 0) "PASS" else "FAIL",
        fails,
    });
    return fails;
}
