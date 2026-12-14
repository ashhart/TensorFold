//! Part 5 of 7 of bench.zig: benchExtHostAndDma to verifyTransformerOps.
const gpu = @import("gpu.zig");
const os = @import("os.zig");
const kops = @import("kernels_ops.zig");
const samp = @import("sampler.zig");
const ceilDiv = kops.ceilDiv;
const bf16ToF32 = @import("bench_01.zig").bf16ToF32;
const f16BitsToF32 = @import("bench_01.zig").f16BitsToF32;
const f32ToBf16 = @import("bench_01.zig").f32ToBf16;
const f32ToF16Bits = @import("bench_01.zig").f32ToF16Bits;
const outPrint = @import("bench_01.zig").outPrint;
const passStr = @import("bench_01.zig").passStr;
const randF32 = @import("bench_01.zig").randF32;
const std = @import("bench_01.zig").std;
const verifyGdnStep = @import("bench_06.zig").verifyGdnStep;

pub fn benchExtHostAndDma(a: std.mem.Allocator, ctx: *gpu.Context) !bool {
    var all_ok = true;

    // 7a. Zero-copy VK_EXT_external_memory_host verification.
    if (ctx.caps.has_ext_host_mem) {
        const align_req: usize = @intCast(@max(ctx.caps.min_host_ptr_align, os.pageSize()));
        const test_elems: usize = 65536;
        const test_bytes: usize = ((test_elems * 4 + align_req - 1) / align_req) * align_req;
        const raw = try a.alloc(u8, test_bytes + align_req);
        defer a.free(raw);
        const base_addr = (@intFromPtr(raw.ptr) + align_req - 1) & ~(align_req - 1);
        const aligned_ptr: [*]u8 = @ptrFromInt(base_addr);
        const host_f32: [*]f32 = @ptrCast(@alignCast(aligned_ptr));
        for (0..test_elems) |i| host_f32[i] = @as(f32, @floatFromInt(i % 251)) * 0.25 - 10.0;

        const ext_buf = ctx.tryAllocBufferNoCopy(aligned_ptr, test_bytes) orelse
            try ctx.allocBufferNoCopy(aligned_ptr, test_bytes);
        defer ctx.freeBuffer(ext_buf);

        const spv_add = try kops.buildResidualAdd(a);
        defer a.free(spv_add);
        const p_add = try ctx.createPipeline(spv_add, "residual_add", false);
        defer ctx.destroyPipeline(p_add);

        const out_buf = try ctx.allocDeviceBuffer(test_elems * 4);
        defer ctx.freeBuffer(out_buf);

        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_add);
        enc.setBuffer(ext_buf, 0, 0);
        enc.setBuffer(ext_buf, 0, 1);
        enc.setBuffer(out_buf, 0, 2);
        enc.setU32Pair(@intCast(test_elems), 0, 3);
        enc.dispatchGroups(ceilDiv(@intCast(test_elems), kops.vec_wg_size), 1, 1);
        enc.end();
        try cb.commit();
        try ctx.waitIdle();

        const got = try a.alloc(f32, test_elems);
        defer a.free(got);
        try ctx.download(out_buf, 0, std.mem.sliceAsBytes(got));

        var max_err: f32 = 0.0;
        for (0..test_elems) |i| {
            const e = @abs(got[i] - host_f32[i] * 2.0);
            if (e > max_err) max_err = e;
        }
        const ok = max_err < 1e-5;
        if (!ok) all_ok = false;
        outPrint("[7a] ExtHostMem ZeroCopy ({d} KiB, ext_imported={}, device_local={}): max_err={e:.2} [{s}]\n", .{
            test_bytes / 1024, ext_buf.external_host, ext_buf.device_local, max_err, passStr(ok),
        });
    } else {
        outPrint("[7a] ExtHostMem ZeroCopy : SKIPPED (VK_EXT_external_memory_host unavailable)\n", .{});
    }

    // 7b. Dedicated DMA Transfer Queue bandwidth.
    const dma_bytes: usize = 64 * 1024 * 1024;
    const src_buf = try ctx.allocDeviceBuffer(dma_bytes);
    defer ctx.freeBuffer(src_buf);
    const dst_buf = try ctx.allocDeviceBuffer(dma_bytes);
    defer ctx.freeBuffer(dst_buf);

    const dma_ns = try ctx.dmaCopyBenchNs(dst_buf, src_buf, dma_bytes, 10);
    const dma_ms = dma_ns / 1e6;
    const dma_gbps = if (dma_ns > 0.0) (2.0 * @as(f64, @floatFromInt(dma_bytes))) / dma_ns else 0.0;
    const q_label: []const u8 = if (ctx.caps.transfer_family != null) "dedicated SDMA" else "compute queue";
    outPrint("[7b] DMA Transfer Copy   (64 MiB, {s}): {d:6.3} ms | {d:6.1} GB/s (R+W)\n", .{
        q_label, dma_ms, dma_gbps,
    });

    return all_ok;
}

pub fn verifyTransformerOps(a: std.mem.Allocator, ctx: *gpu.Context, p_gqa_dec: gpu.Pipeline) !bool {
    var all_ok = true;
    var rng = samp.Rng.init(0x0F5C_CAFE);

    // 8a. RMSNorm (bf16 weight with plus_one=true).
    {
        const rows: u32 = 4;
        const dim: u32 = 1024;
        const eps: f32 = 1e-6;
        const x_h = try a.alloc(f32, rows * dim);
        defer a.free(x_h);
        for (x_h) |*v| v.* = randF32(&rng, -2.0, 2.0);
        const w_h = try a.alloc(u16, dim);
        defer a.free(w_h);
        for (w_h) |*v| v.* = f32ToBf16(randF32(&rng, -0.3, 0.3));

        const x_b = try ctx.allocDeviceBuffer(x_h.len * 4);
        defer ctx.freeBuffer(x_b);
        const w_b = try ctx.allocDeviceBuffer(w_h.len * 2);
        defer ctx.freeBuffer(w_b);
        const o_b = try ctx.allocDeviceBuffer(x_h.len * 4);
        defer ctx.freeBuffer(o_b);
        try ctx.upload(x_b, 0, std.mem.sliceAsBytes(x_h));
        try ctx.upload(w_b, 0, std.mem.sliceAsBytes(w_h));

        const spv = try kops.buildRmsNorm(a, .bf16);
        defer a.free(spv);
        const pipe = try ctx.createPipeline(spv, "rms_norm_bf16", false);
        defer ctx.destroyPipeline(pipe);

        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(pipe);
        enc.setBuffer(x_b, 0, 0);
        enc.setBuffer(w_b, 0, 1);
        enc.setBuffer(o_b, 0, 2);
        enc.setU32Pair(dim, rows, 3);
        enc.setF32U32(eps, kops.RMS_FLAG_PLUS_ONE, 4);
        enc.dispatchGroups(rows, 1, 1);
        enc.end();
        try cb.commit();
        try ctx.waitIdle();

        const got = try a.alloc(f32, x_h.len);
        defer a.free(got);
        try ctx.download(o_b, 0, std.mem.sliceAsBytes(got));

        var max_err: f32 = 0.0;
        for (0..rows) |r| {
            var sq: f64 = 0.0;
            for (0..dim) |d| {
                const v = @as(f64, x_h[r * dim + d]);
                sq += v * v;
            }
            const inv = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(dim)) + eps);
            for (0..dim) |d| {
                const ref: f32 = @floatCast(@as(f64, x_h[r * dim + d]) * inv * (@as(f64, bf16ToF32(w_h[d])) + 1.0));
                const e = @abs(got[r * dim + d] - ref);
                if (e > max_err) max_err = e;
            }
        }
        const ok = max_err < 1e-4;
        if (!ok) all_ok = false;
        outPrint("[8a] Op Check RMSNorm    (4x1024, bf16+1) : max_err={e:.2} [{s}]\n", .{ max_err, passStr(ok) });
    }

    // 8b. SwiGLU.
    {
        const n: u32 = 4096;
        const g_h = try a.alloc(f32, n);
        defer a.free(g_h);
        const u_h = try a.alloc(f32, n);
        defer a.free(u_h);
        for (0..n) |i| {
            g_h[i] = randF32(&rng, -4.0, 4.0);
            u_h[i] = randF32(&rng, -2.0, 2.0);
        }
        const g_b = try ctx.allocDeviceBuffer(n * 4);
        defer ctx.freeBuffer(g_b);
        const u_b = try ctx.allocDeviceBuffer(n * 4);
        defer ctx.freeBuffer(u_b);
        const o_b = try ctx.allocDeviceBuffer(n * 4);
        defer ctx.freeBuffer(o_b);
        try ctx.upload(g_b, 0, std.mem.sliceAsBytes(g_h));
        try ctx.upload(u_b, 0, std.mem.sliceAsBytes(u_h));

        const spv = try kops.buildSwiGlu(a);
        defer a.free(spv);
        const pipe = try ctx.createPipeline(spv, "swiglu", false);
        defer ctx.destroyPipeline(pipe);

        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(pipe);
        enc.setBuffer(g_b, 0, 0);
        enc.setBuffer(u_b, 0, 1);
        enc.setBuffer(o_b, 0, 2);
        enc.setU32Pair(n, 0, 3);
        enc.dispatchGroups(ceilDiv(n, kops.vec_wg_size), 1, 1);
        enc.end();
        try cb.commit();
        try ctx.waitIdle();

        const got = try a.alloc(f32, n);
        defer a.free(got);
        try ctx.download(o_b, 0, std.mem.sliceAsBytes(got));

        var max_err: f32 = 0.0;
        for (0..n) |i| {
            const g: f64 = g_h[i];
            const ref: f32 = @floatCast((g / (1.0 + @exp(-g))) * @as(f64, u_h[i]));
            const e = @abs(got[i] - ref);
            if (e > max_err) max_err = e;
        }
        const ok = max_err < 1e-4;
        if (!ok) all_ok = false;
        outPrint("[8b] Op Check SwiGLU     (4096)           : max_err={e:.2} [{s}]\n", .{ max_err, passStr(ok) });
    }

    // 8c. RoPE + KV Write + GQA Decode Attention.
    {
        const nh: u32 = 8;
        const nkv: u32 = 2;
        const hd: u32 = 128;
        const rdims: u32 = 64;
        const kv_len: u32 = 16;
        const max_seq: u32 = 32;
        const eps: f32 = 1e-6;

        const inv_f = try a.alloc(f32, rdims / 2);
        defer a.free(inv_f);
        for (0..rdims / 2) |i| {
            inv_f[i] = @floatCast(1.0 / std.math.pow(f64, 1000000.0, (2.0 * @as(f64, @floatFromInt(i))) / @as(f64, @floatFromInt(rdims))));
        }

        const q_h = try a.alloc(f32, kv_len * nh * hd);
        defer a.free(q_h);
        const k_h = try a.alloc(f32, kv_len * nkv * hd);
        defer a.free(k_h);
        const v_h = try a.alloc(f32, kv_len * nkv * hd);
        defer a.free(v_h);
        for (q_h) |*x| x.* = randF32(&rng, -1.0, 1.0);
        for (k_h) |*x| x.* = randF32(&rng, -1.0, 1.0);
        for (v_h) |*x| x.* = randF32(&rng, -1.0, 1.0);

        const qn_h = try a.alloc(f32, hd);
        defer a.free(qn_h);
        const kn_h = try a.alloc(f32, hd);
        defer a.free(kn_h);
        for (0..hd) |d| {
            qn_h[d] = randF32(&rng, 0.5, 1.5);
            kn_h[d] = randF32(&rng, 0.5, 1.5);
        }

        const q_b = try ctx.allocDeviceBuffer(q_h.len * 4);
        defer ctx.freeBuffer(q_b);
        const k_b = try ctx.allocDeviceBuffer(k_h.len * 4);
        defer ctx.freeBuffer(k_b);
        const v_b = try ctx.allocDeviceBuffer(v_h.len * 4);
        defer ctx.freeBuffer(v_b);
        const kc_b = try ctx.allocDeviceBuffer(max_seq * nkv * hd * 2);
        defer ctx.freeBuffer(kc_b);
        const vc_b = try ctx.allocDeviceBuffer(max_seq * nkv * hd * 2);
        defer ctx.freeBuffer(vc_b);
        const qn_b = try ctx.allocDeviceBuffer(hd * 4);
        defer ctx.freeBuffer(qn_b);
        const kn_b = try ctx.allocDeviceBuffer(hd * 4);
        defer ctx.freeBuffer(kn_b);
        const inv_b = try ctx.allocDeviceBuffer(inv_f.len * 4);
        defer ctx.freeBuffer(inv_b);
        const out_b = try ctx.allocDeviceBuffer(nh * hd * 4);
        defer ctx.freeBuffer(out_b);

        try ctx.upload(q_b, 0, std.mem.sliceAsBytes(q_h));
        try ctx.upload(k_b, 0, std.mem.sliceAsBytes(k_h));
        try ctx.upload(v_b, 0, std.mem.sliceAsBytes(v_h));
        try ctx.upload(qn_b, 0, std.mem.sliceAsBytes(qn_h));
        try ctx.upload(kn_b, 0, std.mem.sliceAsBytes(kn_h));
        try ctx.upload(inv_b, 0, std.mem.sliceAsBytes(inv_f));

        const spv_rk = try kops.buildRopeKvWrite(a);
        defer a.free(spv_rk);
        const p_rk = try ctx.createPipeline(spv_rk, "rope_kv_write", false);
        defer ctx.destroyPipeline(p_rk);

        const p_gqa = p_gqa_dec;

        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        const rp = kops.RopeParams{
            .n_heads = nh,
            .n_kv_heads = nkv,
            .head_dim = hd,
            .rope_dims = rdims,
            .pos = 0,
            .seq_len = kv_len,
            .max_seq = max_seq,
            .flags = 0,
            .rope_theta = 1000000.0,
            .eps = eps,
            .norm_dtype = 0,
            .rope_mscale = 1.0,
        };
        const ap = kops.AttnParams{
            .n_heads = nh,
            .n_kv_heads = nkv,
            .head_dim = hd,
            .kv_len = kv_len,
            .max_seq = max_seq,
            .sliding_window = 0,
            .scale = scale,
            .softcap = 0.0,
        };

        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_rk);
        enc.setBuffer(q_b, 0, 0);
        enc.setBuffer(k_b, 0, 1);
        enc.setBuffer(v_b, 0, 2);
        enc.setBuffer(kc_b, 0, 3);
        enc.setBuffer(vc_b, 0, 4);
        enc.setBuffer(qn_b, 0, 5);
        enc.setBuffer(kn_b, 0, 6);
        enc.setValue(rp, 7);
        enc.setBuffer(inv_b, 0, 8);
        enc.dispatchGroups(nh + nkv, kv_len, 1);
        enc.barrier();

        // Decode attention using the final token's Q against all kv_len cached K/V slots.
        enc.setPipeline(p_gqa);
        enc.setBuffer(q_b, @as(usize, kv_len - 1) * nh * hd * 4, 0);
        enc.setBuffer(kc_b, 0, 1);
        enc.setBuffer(vc_b, 0, 2);
        enc.setBuffer(out_b, 0, 3);
        enc.setAddr(0, 4);
        enc.setValue(ap, 5);
        enc.setU32Pair(0, 0, 7);
        enc.dispatchGroups(nh, 1, 1);
        enc.end();
        try cb.commit();
        try ctx.waitIdle();

        const got_out = try a.alloc(f32, nh * hd);
        defer a.free(got_out);
        try ctx.download(out_b, 0, std.mem.sliceAsBytes(got_out));

        // CPU reference for Q/K norm + partial RoPE + FP16 KV + GQA decode attention.
        const q_ref = try a.alloc(f32, nh * hd);
        defer a.free(q_ref);
        const kc_ref = try a.alloc(f32, kv_len * nkv * hd);
        defer a.free(kc_ref);
        const vc_ref = try a.alloc(f32, kv_len * nkv * hd);
        defer a.free(vc_ref);

        for (0..kv_len) |t| {
            for (0..nkv) |kh| {
                const src = k_h[(t * nkv + kh) * hd ..][0..hd];
                var tmp: [128]f32 = undefined;
                var sq: f64 = 0.0;
                for (0..hd) |d| sq += @as(f64, src[d]) * @as(f64, src[d]);
                const inv: f32 = @floatCast(1.0 / @sqrt(sq / @as(f64, @floatFromInt(hd)) + eps));
                for (0..hd) |d| tmp[d] = src[d] * inv * kn_h[d];
                for (0..rdims / 2) |ri| {
                    const ang = @as(f32, @floatFromInt(t)) * inv_f[ri];
                    const cs = @cos(ang);
                    const sn = @sin(ang);
                    const a0 = tmp[ri];
                    const b0 = tmp[ri + rdims / 2];
                    tmp[ri] = a0 * cs - b0 * sn;
                    tmp[ri + rdims / 2] = b0 * cs + a0 * sn;
                }
                for (0..hd) |d| {
                    kc_ref[(t * nkv + kh) * hd + d] = f16BitsToF32(f32ToF16Bits(tmp[d]));
                    vc_ref[(t * nkv + kh) * hd + d] = f16BitsToF32(f32ToF16Bits(v_h[(t * nkv + kh) * hd + d]));
                }
            }
        }
        const t_last = kv_len - 1;
        for (0..nh) |h| {
            const src = q_h[(t_last * nh + h) * hd ..][0..hd];
            var tmp: [128]f32 = undefined;
            var sq: f64 = 0.0;
            for (0..hd) |d| sq += @as(f64, src[d]) * @as(f64, src[d]);
            const inv: f32 = @floatCast(1.0 / @sqrt(sq / @as(f64, @floatFromInt(hd)) + eps));
            for (0..hd) |d| tmp[d] = src[d] * inv * qn_h[d];
            for (0..rdims / 2) |ri| {
                const ang = @as(f32, @floatFromInt(t_last)) * inv_f[ri];
                const cs = @cos(ang);
                const sn = @sin(ang);
                const a0 = tmp[ri];
                const b0 = tmp[ri + rdims / 2];
                tmp[ri] = a0 * cs - b0 * sn;
                tmp[ri + rdims / 2] = b0 * cs + a0 * sn;
            }
            @memcpy(q_ref[h * hd ..][0..hd], tmp[0..hd]);
        }

        var max_err: f32 = 0.0;
        const ratio = nh / nkv;
        for (0..nh) |h| {
            const kh = h / ratio;
            var scores: [16]f64 = undefined;
            var max_s: f64 = -std.math.inf(f64);
            for (0..kv_len) |t| {
                var dot: f64 = 0.0;
                for (0..hd) |d| dot += @as(f64, q_ref[h * hd + d]) * @as(f64, kc_ref[(t * nkv + kh) * hd + d]);
                scores[t] = dot * scale;
                if (scores[t] > max_s) max_s = scores[t];
            }
            var sum_e: f64 = 0.0;
            for (0..kv_len) |t| {
                scores[t] = @exp(scores[t] - max_s);
                sum_e += scores[t];
            }
            for (0..hd) |d| {
                var acc: f64 = 0.0;
                for (0..kv_len) |t| acc += (scores[t] / sum_e) * @as(f64, vc_ref[(t * nkv + kh) * hd + d]);
                const e = @abs(got_out[h * hd + d] - @as(f32, @floatCast(acc)));
                if (e > max_err) max_err = e;
            }
        }
        const ok = max_err < 2e-3;
        if (!ok) all_ok = false;
        outPrint("[8c] Op Check RoPE+KV+GQA (8h/2kv, T=16)  : max_err={e:.2} [{s}]\n", .{ max_err, passStr(ok) });
    }

    // 8d. GDN Step (conv1d_silu + recurrence + norm_gate, seq_len=2).
    try verifyGdnStep(.{ .a = a, .ctx = ctx, .all_ok = &all_ok, .rng = &rng });

    // 8e. GPU Argmax.
    {
        const vocab: u32 = 65536;
        const logits_h = try a.alloc(f32, vocab);
        defer a.free(logits_h);
        for (logits_h) |*v| v.* = randF32(&rng, -15.0, 10.0);
        const want_id: u32 = 43219;
        logits_h[want_id] = 42.5;
        logits_h[1234] = std.math.nan(f32);
        logits_h[5678] = std.math.inf(f32);

        const l_b = try ctx.allocDeviceBuffer(vocab * 4);
        defer ctx.freeBuffer(l_b);
        const o_b = try ctx.allocHostBuffer(64);
        defer ctx.freeBuffer(o_b);
        try ctx.upload(l_b, 0, std.mem.sliceAsBytes(logits_h));

        const spv = try kops.buildArgmaxF32(a);
        defer a.free(spv);
        const pipe = try ctx.createPipeline(spv, "argmax_f32", false);
        defer ctx.destroyPipeline(pipe);

        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(pipe);
        enc.setBuffer(l_b, 0, 0);
        enc.setBuffer(o_b, 0, 1);
        enc.setU32Pair(vocab, 1, 2);
        enc.dispatchGroups(1, 1, 1);
        enc.end();
        try cb.commit();
        try ctx.waitIdle();

        var got_id: u32 = 0;
        try ctx.download(o_b, 0, std.mem.asBytes(&got_id));
        const ok = (got_id == want_id);
        if (!ok) all_ok = false;
        outPrint("[8e] Op Check GPU Argmax (vocab=65536)    : got={d} want={d} [{s}]\n", .{ got_id, want_id, passStr(ok) });
    }

    return all_ok;
}
