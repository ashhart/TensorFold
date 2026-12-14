//! bench implementation.
const std = @import("std");
const gpu = @import("gpu.zig");
const kops = @import("kernels_ops.zig");
const samp = @import("sampler.zig");
const module_owner = @import("bench.zig");
const bf16ToF32 = module_owner.bf16ToF32;
const ceilDiv = module_owner.ceilDiv;
const f16BitsToF32 = module_owner.f16BitsToF32;
const f32ToBf16 = module_owner.f32ToBf16;
const f32ToF16Bits = module_owner.f32ToF16Bits;
const outPrint = module_owner.outPrint;
const passStr = module_owner.passStr;
const randF32 = module_owner.randF32;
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
    {
        const nk: u32 = 2;
        const nv: u32 = 4;
        const dk: u32 = 64;
        const dv: u32 = 64;
        const seq: u32 = 2;
        const qkv_dim: u32 = 2 * nk * dk + nv * dv;
        const val_dim: u32 = nv * dv;
        const eps: f32 = 1e-6;
        const qkv_in_h = try a.alloc(f32, seq * qkv_dim);
        defer a.free(qkv_in_h);
        const z_h = try a.alloc(f32, seq * val_dim);
        defer a.free(z_h);
        const a_h = try a.alloc(f32, seq * nv);
        defer a.free(a_h);
        const b_h = try a.alloc(f32, seq * nv);
        defer a.free(b_h);
        const conv_w_h = try a.alloc(f32, qkv_dim * 4);
        defer a.free(conv_w_h);
        const a_log_h = try a.alloc(f32, nv);
        defer a.free(a_log_h);
        const dt_bias_h = try a.alloc(f32, nv);
        defer a.free(dt_bias_h);
        const norm_w_h = try a.alloc(f32, dv);
        defer a.free(norm_w_h);
        for (qkv_in_h) |*x| x.* = randF32(&rng, -0.5, 0.5);
        for (z_h) |*x| x.* = randF32(&rng, -1.0, 1.0);
        for (a_h) |*x| x.* = randF32(&rng, -1.0, 1.0);
        for (b_h) |*x| x.* = randF32(&rng, -1.0, 1.0);
        for (conv_w_h) |*x| x.* = randF32(&rng, -0.4, 0.4);
        for (a_log_h) |*x| x.* = randF32(&rng, -2.0, 0.0);
        for (dt_bias_h) |*x| x.* = randF32(&rng, -0.5, 0.5);
        for (norm_w_h) |*x| x.* = randF32(&rng, 0.5, 1.5);
        const qkv_in_b = try ctx.allocDeviceBuffer(qkv_in_h.len * 4);
        defer ctx.freeBuffer(qkv_in_b);
        const conv_st_b = try ctx.allocDeviceBuffer(3 * qkv_dim * 4);
        defer ctx.freeBuffer(conv_st_b);
        const conv_w_b = try ctx.allocDeviceBuffer(conv_w_h.len * 4);
        defer ctx.freeBuffer(conv_w_b);
        const qkv_out_b = try ctx.allocDeviceBuffer(qkv_in_h.len * 4);
        defer ctx.freeBuffer(qkv_out_b);
        const a_b = try ctx.allocDeviceBuffer(a_h.len * 4);
        defer ctx.freeBuffer(a_b);
        const b_b = try ctx.allocDeviceBuffer(b_h.len * 4);
        defer ctx.freeBuffer(b_b);
        const alog_b = try ctx.allocDeviceBuffer(a_log_h.len * 4);
        defer ctx.freeBuffer(alog_b);
        const dtb_b = try ctx.allocDeviceBuffer(dt_bias_h.len * 4);
        defer ctx.freeBuffer(dtb_b);
        const st_b = try ctx.allocDeviceBuffer(nv * dv * dk * 4);
        defer ctx.freeBuffer(st_b);
        const scan_b = try ctx.allocDeviceBuffer(seq * val_dim * 4);
        defer ctx.freeBuffer(scan_b);
        const z_b = try ctx.allocDeviceBuffer(z_h.len * 4);
        defer ctx.freeBuffer(z_b);
        const nw_b = try ctx.allocDeviceBuffer(norm_w_h.len * 4);
        defer ctx.freeBuffer(nw_b);
        const out_b = try ctx.allocDeviceBuffer(seq * val_dim * 4);
        defer ctx.freeBuffer(out_b);
        const zeros_conv = try a.alloc(f32, 3 * qkv_dim);
        defer a.free(zeros_conv);
        @memset(zeros_conv, 0.0);
        const zeros_st = try a.alloc(f32, nv * dv * dk);
        defer a.free(zeros_st);
        @memset(zeros_st, 0.0);
        try ctx.upload(qkv_in_b, 0, std.mem.sliceAsBytes(qkv_in_h));
        try ctx.upload(conv_st_b, 0, std.mem.sliceAsBytes(zeros_conv));
        try ctx.upload(conv_w_b, 0, std.mem.sliceAsBytes(conv_w_h));
        try ctx.upload(a_b, 0, std.mem.sliceAsBytes(a_h));
        try ctx.upload(b_b, 0, std.mem.sliceAsBytes(b_h));
        try ctx.upload(alog_b, 0, std.mem.sliceAsBytes(a_log_h));
        try ctx.upload(dtb_b, 0, std.mem.sliceAsBytes(dt_bias_h));
        try ctx.upload(st_b, 0, std.mem.sliceAsBytes(zeros_st));
        try ctx.upload(z_b, 0, std.mem.sliceAsBytes(z_h));
        try ctx.upload(nw_b, 0, std.mem.sliceAsBytes(norm_w_h));
        const spv_c = try kops.buildGdnConv1dSilu(a);
        defer a.free(spv_c);
        const p_c = try ctx.createPipeline(spv_c, "gdn_conv1d_silu", false);
        defer ctx.destroyPipeline(p_c);
        const spv_r = try kops.buildGdnRecurrence(a);
        defer a.free(spv_r);
        const p_r = try ctx.createPipeline(spv_r, "gdn_recurrence", true);
        defer ctx.destroyPipeline(p_r);
        const spv_n = try kops.buildGdnNormGate(a);
        defer a.free(spv_n);
        const p_n = try ctx.createPipeline(spv_n, "gdn_norm_gate", true);
        defer ctx.destroyPipeline(p_n);
        const grp = kops.GdnRecurrenceParams{
            .nk = nk,
            .nv = nv,
            .dk = dk,
            .dv = dv,
            .seq_len = seq,
            .qkv_stride = 0,
            .a_stride = 0,
            .b_stride = 0,
            .dt_bias_dtype = 0,
            .flags = 0,
        };
        const gnp = kops.GdnNormGateParams{
            .nv = nv,
            .dv = dv,
            .seq_len = seq,
            .z_stride = 0,
            .w_dtype = 0,
            .flags = 0,
            .eps = eps,
        };
        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_c);
        enc.setBuffer(qkv_in_b, 0, 0);
        enc.setBuffer(conv_st_b, 0, 1);
        enc.setBuffer(conv_w_b, 0, 2);
        enc.setBuffer(qkv_out_b, 0, 3);
        enc.setU32Pair(qkv_dim, seq, 4);
        enc.setU32Pair(0, 0, 5);
        enc.dispatchGroups(ceilDiv(qkv_dim, kops.vec_wg_size), 1, 1);
        enc.barrier();
        enc.setPipeline(p_r);
        enc.setBuffer(qkv_out_b, 0, 0);
        enc.setBuffer(a_b, 0, 1);
        enc.setBuffer(b_b, 0, 2);
        enc.setBuffer(alog_b, 0, 3);
        enc.setBuffer(dtb_b, 0, 4);
        enc.setBuffer(st_b, 0, 5);
        enc.setBuffer(scan_b, 0, 6);
        enc.setValue(grp, 7);
        enc.dispatchGroups(ceilDiv(dv, 4), nv, 1);
        enc.barrier();
        enc.setPipeline(p_n);
        enc.setBuffer(scan_b, 0, 0);
        enc.setBuffer(z_b, 0, 1);
        enc.setBuffer(nw_b, 0, 2);
        enc.setBuffer(out_b, 0, 3);
        enc.setValue(gnp, 4);
        enc.dispatchGroups(nv, seq, 1);
        enc.end();
        try cb.commit();
        try ctx.waitIdle();
        const got = try a.alloc(f32, seq * val_dim);
        defer a.free(got);
        try ctx.download(out_b, 0, std.mem.sliceAsBytes(got));
        // Exact CPU GDN reference.
        const conv_cpu = try a.alloc(f32, seq * qkv_dim);
        defer a.free(conv_cpu);
        for (0..qkv_dim) |ch| {
            var h0: f64 = 0.0;
            var h1: f64 = 0.0;
            var h2: f64 = 0.0;
            const w0: f64 = conv_w_h[ch * 4];
            const w1: f64 = conv_w_h[ch * 4 + 1];
            const w2: f64 = conv_w_h[ch * 4 + 2];
            const w3: f64 = conv_w_h[ch * 4 + 3];
            for (0..seq) |r| {
                const x: f64 = qkv_in_h[r * qkv_dim + ch];
                const acc = h0 * w0 + h1 * w1 + h2 * w2 + x * w3;
                conv_cpu[r * qkv_dim + ch] = @floatCast(acc / (1.0 + @exp(-acc)));
                h0 = h1;
                h1 = h2;
                h2 = x;
            }
        }
        const st_cpu = try a.alloc(f64, nv * dv * dk);
        defer a.free(st_cpu);
        @memset(st_cpu, 0.0);
        const scan_cpu = try a.alloc(f64, seq * val_dim);
        defer a.free(scan_cpu);
        const ratio = nv / nk;
        for (0..nv) |vh| {
            const kh = vh / ratio;
            const exp_a = @exp(@as(f64, a_log_h[vh]));
            for (0..seq) |r| {
                var qv: [64]f64 = undefined;
                var kv: [64]f64 = undefined;
                var sq_q: f64 = 0.0;
                var sq_k: f64 = 0.0;
                for (0..dk) |d| {
                    qv[d] = conv_cpu[r * qkv_dim + kh * dk + d];
                    kv[d] = conv_cpu[r * qkv_dim + nk * dk + kh * dk + d];
                    sq_q += qv[d] * qv[d];
                    sq_k += kv[d] * kv[d];
                }
                const dk_f: f64 = @floatFromInt(dk);
                const sq_scale = (1.0 / @sqrt(sq_q / dk_f + 1e-6)) / dk_f;
                const sk_scale = (1.0 / @sqrt(sq_k / dk_f + 1e-6)) / @sqrt(dk_f);
                for (0..dk) |d| {
                    qv[d] *= sq_scale;
                    kv[d] *= sk_scale;
                }
                const shifted: f64 = @as(f64, a_h[r * nv + vh]) + @as(f64, dt_bias_h[vh]);
                const sp = @max(shifted, 0.0) + @log(1.0 + @exp(-@abs(shifted)));
                const forget = @exp(-exp_a * sp);
                const mix = 1.0 / (1.0 + @exp(-@as(f64, b_h[r * nv + vh])));
                for (0..dv) |col| {
                    const s_row = st_cpu[(vh * dv + col) * dk ..][0..dk];
                    var rem: f64 = 0.0;
                    for (0..dk) |d| {
                        s_row[d] *= forget;
                        rem += s_row[d] * kv[d];
                    }
                    const vv: f64 = conv_cpu[r * qkv_dim + 2 * nk * dk + vh * dv + col];
                    const corr = (vv - rem) * mix;
                    var yv: f64 = 0.0;
                    for (0..dk) |d| {
                        s_row[d] += kv[d] * corr;
                        yv += s_row[d] * qv[d];
                    }
                    scan_cpu[(r * nv + vh) * dv + col] = yv;
                }
            }
        }
        var max_err: f32 = 0.0;
        for (0..seq) |r| {
            for (0..nv) |vh| {
                var sq: f64 = 0.0;
                for (0..dv) |d| {
                    const v = scan_cpu[(r * nv + vh) * dv + d];
                    sq += v * v;
                }
                const inv = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(dv)) + eps);
                for (0..dv) |d| {
                    const zv: f64 = z_h[(r * nv + vh) * dv + d];
                    const silu_z = zv / (1.0 + @exp(-zv));
                    const ref: f32 = @floatCast(scan_cpu[(r * nv + vh) * dv + d] * inv * @as(f64, norm_w_h[d]) * silu_z);
                    const e = @abs(got[(r * nv + vh) * dv + d] - ref);
                    if (e > max_err) max_err = e;
                }
            }
        }
        const ok = max_err < 1e-3;
        if (!ok) all_ok = false;
        outPrint("[8d] Op Check GDN Step   (2k/4v, dk=64)   : max_err={e:.2} [{s}]\n", .{ max_err, passStr(ok) });
    }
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
