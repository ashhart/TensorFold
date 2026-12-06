//! Part 6 of 7 of bench.zig: verifyGdnStep to printOneIsa.
const gpu = @import("gpu.zig");
const os = @import("os.zig");
const kops = @import("kernels_ops.zig");
const samp = @import("sampler.zig");
const ceilDiv = kops.ceilDiv;
const f16BitsToF32 = @import("bench_01.zig").f16BitsToF32;
const f32ToF16Bits = @import("bench_01.zig").f32ToF16Bits;
const outPrint = @import("bench_01.zig").outPrint;
const passStr = @import("bench_01.zig").passStr;
const randF32 = @import("bench_01.zig").randF32;
const std = @import("bench_01.zig").std;

pub fn verifyGdnStep(c: anytype) !void {
    const a = c.a;
    const ctx = c.ctx;
    const all_ok = c.all_ok;
    const rng = c.rng;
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

        for (qkv_in_h) |*x| x.* = randF32(rng, -0.5, 0.5);
        for (z_h) |*x| x.* = randF32(rng, -1.0, 1.0);
        for (a_h) |*x| x.* = randF32(rng, -1.0, 1.0);
        for (b_h) |*x| x.* = randF32(rng, -1.0, 1.0);
        for (conv_w_h) |*x| x.* = randF32(rng, -0.4, 0.4);
        for (a_log_h) |*x| x.* = randF32(rng, -2.0, 0.0);
        for (dt_bias_h) |*x| x.* = randF32(rng, -0.5, 0.5);
        for (norm_w_h) |*x| x.* = randF32(rng, 0.5, 1.5);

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
        if (!ok) all_ok.* = false;
        outPrint("[8d] Op Check GDN Step   (2k/4v, dk=64)   : max_err={e:.2} [{s}]\n", .{ max_err, passStr(ok) });
    }
}

pub fn benchGqaDecodeAttn(a: std.mem.Allocator, ctx: *gpu.Context, p_gqa: gpu.Pipeline, nh: u32, nkv: u32, hd: u32, kv_len: u32) !bool {
    var rng = samp.Rng.init(0x60A0_0512);
    const q_stride = hd * 2;
    const q_h = try a.alloc(f32, nh * q_stride);
    defer a.free(q_h);
    const kc_h = try a.alloc(u16, kv_len * nkv * hd);
    defer a.free(kc_h);
    const vc_h = try a.alloc(u16, kv_len * nkv * hd);
    defer a.free(vc_h);

    for (q_h) |*v| v.* = randF32(&rng, -1.0, 1.0);
    for (kc_h) |*v| v.* = f32ToF16Bits(randF32(&rng, -1.0, 1.0));
    for (vc_h) |*v| v.* = f32ToF16Bits(randF32(&rng, -1.0, 1.0));

    const q_b = try ctx.allocDeviceBuffer(q_h.len * 4);
    defer ctx.freeBuffer(q_b);
    const kc_b = try ctx.allocDeviceBuffer(kc_h.len * 2);
    defer ctx.freeBuffer(kc_b);
    const vc_b = try ctx.allocDeviceBuffer(vc_h.len * 2);
    defer ctx.freeBuffer(vc_b);
    const out_b = try ctx.allocDeviceBuffer(@as(usize, nh) * hd * 4);
    defer ctx.freeBuffer(out_b);

    try ctx.upload(q_b, 0, std.mem.sliceAsBytes(q_h));
    try ctx.upload(kc_b, 0, std.mem.sliceAsBytes(kc_h));
    try ctx.upload(vc_b, 0, std.mem.sliceAsBytes(vc_h));

    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const ap = kops.AttnParams{
        .n_heads = nh,
        .n_kv_heads = nkv,
        .head_dim = hd,
        .kv_len = kv_len,
        .max_seq = kv_len,
        .sliding_window = 0,
        .scale = scale,
        .softcap = 0.0,
    };
    const gate_addr = q_b.gpu_addr + @as(u64, hd) * 4;

    for (0..3) |_| {
        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_gqa);
        enc.setBuffer(q_b, 0, 0);
        enc.setBuffer(kc_b, 0, 1);
        enc.setBuffer(vc_b, 0, 2);
        enc.setBuffer(out_b, 0, 3);
        enc.setAddr(gate_addr, 4);
        enc.setValue(ap, 5);
        enc.setU32Pair(kops.ATTN_FLAG_Q_STRIDED_GATE, 0, 7);
        enc.dispatchGroups(nh, 1, 1);
        enc.end();
        try cb.commit();
        try ctx.waitIdle();
    }

    const iters: u32 = 40;
    const cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();
    enc.writeTimestamp(0);
    for (0..iters) |_| {
        enc.setPipeline(p_gqa);
        enc.setBuffer(q_b, 0, 0);
        enc.setBuffer(kc_b, 0, 1);
        enc.setBuffer(vc_b, 0, 2);
        enc.setBuffer(out_b, 0, 3);
        enc.setAddr(gate_addr, 4);
        enc.setValue(ap, 5);
        enc.setU32Pair(kops.ATTN_FLAG_Q_STRIDED_GATE, 0, 7);
        enc.dispatchGroups(nh, 1, 1);
        enc.barrier();
    }
    enc.writeTimestamp(1);
    enc.end();
    try cb.commit();
    try ctx.waitIdle();

    var ts: [2]u64 = .{ 0, 0 };
    try ctx.readTimestampNs(0, 2, &ts);
    const avg_ns: f64 = @as(f64, @floatFromInt(ts[1] -| ts[0])) / @as(f64, @floatFromInt(iters));
    const unique_bytes: f64 = @floatFromInt(kc_h.len * 2 + vc_h.len * 2 + q_h.len * 4 + @as(usize, nh) * hd * 4);
    const read_bytes: f64 = @floatFromInt(2 * @as(usize, kv_len) * nh * hd * 2);
    const kv_gbps = if (avg_ns > 0.0) unique_bytes / avg_ns else 0.0;
    const eff_gbps = if (avg_ns > 0.0) read_bytes / avg_ns else 0.0;

    const got = try a.alloc(f32, @as(usize, nh) * hd);
    defer a.free(got);
    try ctx.download(out_b, 0, std.mem.sliceAsBytes(got));

    const scores = try a.alloc(f64, kv_len);
    defer a.free(scores);

    var max_err: f32 = 0.0;
    const ratio = nh / nkv;
    for (0..nh) |h| {
        const kh = h / ratio;
        var max_s: f64 = -std.math.inf(f64);
        for (0..kv_len) |t| {
            var dot: f64 = 0.0;
            const k_row = kc_h[(t * nkv + kh) * hd ..][0..hd];
            const q_row = q_h[h * q_stride ..][0..hd];
            for (0..hd) |d| dot += @as(f64, q_row[d]) * @as(f64, f16BitsToF32(k_row[d]));
            scores[t] = dot * scale;
            if (scores[t] > max_s) max_s = scores[t];
        }
        var sum_e: f64 = 0.0;
        for (0..kv_len) |t| {
            scores[t] = @exp(scores[t] - max_s);
            sum_e += scores[t];
        }
        const gate_row = q_h[h * q_stride + hd ..][0..hd];
        for (0..hd) |d| {
            var acc: f64 = 0.0;
            for (0..kv_len) |t| acc += (scores[t] / sum_e) * @as(f64, f16BitsToF32(vc_h[(t * nkv + kh) * hd + d]));
            const g: f64 = gate_row[d];
            const sig = 1.0 / (1.0 + @exp(-g));
            const ref: f32 = @floatCast(acc * sig);
            const e = @abs(got[h * hd + d] - ref);
            if (e > max_err) max_err = e;
        }
    }
    const ok = max_err < 1e-3 and std.math.isFinite(max_err);
    outPrint("[8f] GQA Decode Wave32   ({d}h/{d}kv,hd={d},T={d}): {d:6.3} ms | {d:6.1} GB/s KV ({d:6.1} GB/s head) | max_err={e:.2} [{s}]\n", .{
        nh, nkv, hd, kv_len, avg_ns / 1e6, kv_gbps, eff_gbps, max_err, passStr(ok),
    });
    return ok;
}

pub fn dumpIsaSection(a: std.mem.Allocator, ctx: *gpu.Context, p_q4: gpu.Pipeline, p_f16: gpu.Pipeline, p_wmma_nt: ?gpu.Pipeline, p_wmma_q4: ?gpu.Pipeline, p_wmma_qk4_m16: ?gpu.Pipeline, p_gqa: gpu.Pipeline, full_isa: bool) void {
    outPrint("------------------------------------------------------------------------\n", .{});
    if (!ctx.caps.has_exec_props) {
        outPrint("[9] RDNA ISA / Pipeline Stats: SKIPPED (VK_KHR_pipeline_executable_properties unavailable)\n", .{});
        return;
    }
    outPrint("[9] Live Pipeline Executable Stats & ISA ({s})\n", .{if (full_isa) "full disassembly" else "summary, pass --isa for full dump"});
    printOneIsa(a, ctx, p_q4, full_isa);
    printOneIsa(a, ctx, p_f16, full_isa);
    if (p_wmma_nt) |pw| printOneIsa(a, ctx, pw, full_isa);
    if (p_wmma_q4) |pw| printOneIsa(a, ctx, pw, full_isa);
    if (p_wmma_qk4_m16) |pw| printOneIsa(a, ctx, pw, full_isa);
    printOneIsa(a, ctx, p_gqa, full_isa);
}

pub fn printOneIsa(a: std.mem.Allocator, ctx: *gpu.Context, p: gpu.Pipeline, full_isa: bool) void {
    const dump = ctx.dumpPipelineIsa(p, a) orelse return;
    defer a.free(dump);
    if (full_isa) {
        os.writeStdout(dump);
        return;
    }
    // Print only header and statistic lines (stop before raw IR/ISA text blocks).
    var it = std.mem.splitScalar(u8, dump, '\n');
    while (it.next()) |line| {
        if (std.mem.startsWith(u8, line, "--- ")) {
            outPrint("  {s}\n", .{line});
            break;
        }
        if (line.len > 0) outPrint("{s}\n", .{line});
    }
}
