//! Strict 0-ULP GPU verification harnesses for Day-0 fused SwiGLU GEMM, GQA prefill, and MoE kernels.
const std = @import("std");
const mtl = @import("metal");
const ok = @import("open_kernels.zig");
const ov = @import("open_verify.zig");
const quant = @import("open_verify_day0_quant.zig");
const dpk = @import("day0_prefill_kernels.zig");
const dqk = @import("day0_quant_kernels.zig");

const max_single_weight_bytes = quant.max_single_weight_bytes;
const max_dual_weight_bytes = quant.max_dual_weight_bytes;
const capNByBudget = quant.capNByBudget;

pub fn verifyDay0GemmGateUp(
    device: mtl.Device,
    queue: mtl.Queue,
    key: ok.OpenKey,
    exact_ref: mtl.Pipeline,
    bench_base: mtl.Pipeline,
    base_launch: ok.LaunchSpec,
    cand: mtl.Pipeline,
    cand_launch: ok.LaunchSpec,
) !ok.OpenEvalOutcome {
    const m_bench: u32 = 64;
    const m_tail: u32 = 16;
    const k: u32 = if (key.k >= 64) key.k else 1536;
    const n: u32 = capNByBudget(key.n, 2048, @as(usize, k) * 2, max_dual_weight_bytes);
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const x_buf = try device.buffer(@as(usize, m_bench) * k * 2, opts);
    defer x_buf.deinit();
    const wg_buf = try device.buffer(@as(usize, n) * k * 2, opts);
    defer wg_buf.deinit();
    const wu_buf = try device.buffer(@as(usize, n) * k * 2, opts);
    defer wu_buf.deinit();
    const out_bytes = @as(usize, m_bench) * n * 2;
    const r_out = try device.buffer(out_bytes, opts);
    defer r_out.deinit();
    const c_out = try device.buffer(out_bytes, opts);
    defer c_out.deinit();
    ov.fillBf16(x_buf.contents()[0 .. @as(usize, m_bench) * k * 2], 0x4141_5252);
    ov.fillBf16(wg_buf.contents()[0 .. @as(usize, n) * k * 2], 0x6363_7474);
    ov.fillBf16(wu_buf.contents()[0 .. @as(usize, n) * k * 2], 0x8585_9696);

    const Runner = struct {
        queue: mtl.Queue,
        x: mtl.Buffer,
        wg: mtl.Buffer,
        wu: mtl.Buffer,
        args: dpk.GemmArgs,
        pub fn run(s: @This(), pipe: mtl.Pipeline, l: ok.LaunchSpec, out: mtl.Buffer, _: mtl.Buffer, _: mtl.Buffer, reps: usize) !f64 {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = s.queue.commandBuffer();
            const e = cb.compute(.serial);
            e.setPipeline(pipe);
            if (l.tgem_bytes > 0) e.setThreadgroupMemory(l.tgem_bytes, 0);
            const tg = l.resolveTg(128, 1, 1);
            const tm = l.resolveTileM(32);
            const tn = l.resolveTileN(64);
            for (0..reps) |_| {
                e.setBuffer(s.x, 0, 0);
                e.setBuffer(s.wg, 0, 1);
                e.setBuffer(s.wu, 0, 2);
                e.setBuffer(out, 0, 3);
                e.setValue(s.args, 4);
                e.dispatchGroups(mtl.Size.of((s.args.n + tn - 1) / tn, (s.args.m + tm - 1) / tm, 1), tg);
            }
            return ov.finishTimed(cb, e, reps);
        }
    };

    // 1. Verify partial-tile M bounds at m = 16 and sentinel tail bytes untouched.
    const tail_bytes = @as(usize, m_tail) * n * 2;
    const r_tail: Runner = .{ .queue = queue, .x = x_buf, .wg = wg_buf, .wu = wu_buf, .args = .{ .m = m_tail, .n = n, .k = k, .has_bias = 0 } };
    @memset(r_out.contents()[0..out_bytes], 0x5a);
    @memset(c_out.contents()[0..out_bytes], 0xa5);
    _ = try r_tail.run(exact_ref, .{}, r_out, r_out, r_out, 1);
    _ = try r_tail.run(cand, cand_launch, c_out, c_out, c_out, 1);
    if (!std.mem.eql(u8, r_out.contents()[0..tail_bytes], c_out.contents()[0..tail_bytes])) {
        return .{ .passed_exact = false, .bit_exact = false, .max_abs_err = ov.maxDiffBf16(r_out.contents()[0..tail_bytes], c_out.contents()[0..tail_bytes]) };
    }
    for (c_out.contents()[tail_bytes..out_bytes]) |byte| {
        if (byte != 0xa5) return .{ .passed_exact = false, .bit_exact = false, .max_abs_err = std.math.inf(f32) };
    }

    // 2. Verify full prefill chunk at m = 64 + A-B-B-A benchmark.
    const r: Runner = .{ .queue = queue, .x = x_buf, .wg = wg_buf, .wu = wu_buf, .args = .{ .m = m_bench, .n = n, .k = k, .has_bias = 0 } };
    return ov.verifySingleOut(r, exact_ref, bench_base, base_launch, cand, cand_launch, r_out, c_out, out_bytes);
}

pub fn verifyDay0GqaPrefill(
    device: mtl.Device,
    queue: mtl.Queue,
    key: ok.OpenKey,
    exact_ref: mtl.Pipeline,
    bench_base: mtl.Pipeline,
    base_launch: ok.LaunchSpec,
    cand: mtl.Pipeline,
    cand_launch: ok.LaunchSpec,
) !ok.OpenEvalOutcome {
    const hd: u32 = @min(@max(key.k, 32), 256);
    const heads: u32 = @min(@max(key.n, 2), 32);
    const kv_heads: u32 = if (heads >= 4 and heads % 4 == 0) heads / 4 else if (heads >= 2 and heads % 2 == 0) heads / 2 else 1;
    const m: u32 = 16;
    const max_seq: u32 = 64;
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const q_bytes = @as(usize, m) * heads * hd * 2;
    const kv_bytes = @as(usize, kv_heads) * max_seq * hd * 2;
    const q_buf = try device.buffer(q_bytes, opts);
    defer q_buf.deinit();
    const k_buf = try device.buffer(kv_bytes, opts);
    defer k_buf.deinit();
    const v_buf = try device.buffer(kv_bytes, opts);
    defer v_buf.deinit();
    const r_out = try device.buffer(q_bytes, opts);
    defer r_out.deinit();
    const c_out = try device.buffer(q_bytes, opts);
    defer c_out.deinit();
    ov.fillBf16(q_buf.contents()[0..q_bytes], 0x2211_3344);
    ov.fillBf16(k_buf.contents()[0..kv_bytes], 0x5566_7788);
    ov.fillBf16(v_buf.contents()[0..kv_bytes], 0x99aa_bbcc);

    const args: dpk.AttnPrefillArgs = .{
        .heads = heads,
        .kv_heads = kv_heads,
        .head_dim = hd,
        .start_pos = 16,
        .m = m,
        .max_seq = max_seq,
        .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd))),
        .window = 0,
        .softcap = 30.0,
    };
    const Runner = struct {
        queue: mtl.Queue,
        q: mtl.Buffer,
        k: mtl.Buffer,
        v: mtl.Buffer,
        args: dpk.AttnPrefillArgs,
        pub fn run(s: @This(), pipe: mtl.Pipeline, l: ok.LaunchSpec, out: mtl.Buffer, _: mtl.Buffer, _: mtl.Buffer, reps: usize) !f64 {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = s.queue.commandBuffer();
            const e = cb.compute(.serial);
            e.setPipeline(pipe);
            if (l.tgem_bytes > 0) e.setThreadgroupMemory(l.tgem_bytes, 0);
            for (0..reps) |_| {
                e.setBuffer(s.q, 0, 0);
                e.setBuffer(s.k, 0, 1);
                e.setBuffer(s.v, 0, 2);
                e.setBuffer(out, 0, 3);
                e.setValue(s.args, 4);
                e.dispatchGroups(mtl.Size.of(s.args.heads, s.args.m, 1), l.resolveTg(128, 1, 1));
            }
            return ov.finishTimed(cb, e, reps);
        }
    };
    const r: Runner = .{ .queue = queue, .q = q_buf, .k = k_buf, .v = v_buf, .args = args };
    return ov.verifySingleOut(r, exact_ref, bench_base, base_launch, cand, cand_launch, r_out, c_out, q_bytes);
}

pub fn verifyDay0MoeBf16(
    device: mtl.Device,
    queue: mtl.Queue,
    key: ok.OpenKey,
    exact_ref: mtl.Pipeline,
    bench_base: mtl.Pipeline,
    base_launch: ok.LaunchSpec,
    cand: mtl.Pipeline,
    cand_launch: ok.LaunchSpec,
) !ok.OpenEvalOutcome {
    const k: u32 = if (key.k >= 64) key.k else 1536;
    const experts: u32 = 2;
    const n: u32 = capNByBudget(key.n, 1024, @as(usize, k) * 2 * experts, max_single_weight_bytes);
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const w_stride: usize = @as(usize, n) * k;
    const x_buf = try device.buffer(@as(usize, k) * 2, opts);
    defer x_buf.deinit();
    const w_buf = try device.buffer(w_stride * experts * 2, opts);
    defer w_buf.deinit();
    const ids_buf = try device.buffer(16, opts);
    defer ids_buf.deinit();
    const r_out = try device.buffer(@as(usize, n) * 2, opts);
    defer r_out.deinit();
    const c_out = try device.buffer(@as(usize, n) * 2, opts);
    defer c_out.deinit();
    ov.fillBf16(x_buf.contents()[0 .. @as(usize, k) * 2], 0x1020_3040);
    ov.fillBf16(w_buf.contents()[0 .. w_stride * experts * 2], 0x5060_7080);
    ids_buf.slice(u32, 4)[0] = 1;
    ids_buf.slice(u32, 4)[1] = 0;

    const args: dqk.MoeLinearArgs = .{ .n = n, .k = k, .bits = 16, .group = 64, .slot = 0, .w_stride_elems = w_stride, .sb_stride_elems = 0 };
    const Runner = struct {
        queue: mtl.Queue,
        x: mtl.Buffer,
        w: mtl.Buffer,
        ids: mtl.Buffer,
        args: dqk.MoeLinearArgs,
        pub fn run(s: @This(), pipe: mtl.Pipeline, l: ok.LaunchSpec, out: mtl.Buffer, _: mtl.Buffer, _: mtl.Buffer, reps: usize) !f64 {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = s.queue.commandBuffer();
            const e = cb.compute(.serial);
            e.setPipeline(pipe);
            if (l.tgem_bytes > 0) e.setThreadgroupMemory(l.tgem_bytes, 0);
            const tg = l.resolveTg(128, 1, 1);
            const sgs: u32 = @max(1, @as(u32, @intCast(tg.width / 32)));
            const rows_per_tg = sgs * @max(1, l.cols_per_sg);
            for (0..reps) |_| {
                e.setBuffer(s.x, 0, 0);
                e.setBuffer(s.w, 0, 1);
                e.setBuffer(s.ids, 0, 2);
                e.setBuffer(out, 0, 3);
                e.setValue(s.args, 4);
                e.dispatchGroups(mtl.Size.of((s.args.n + rows_per_tg - 1) / rows_per_tg, 1, 1), tg);
            }
            return ov.finishTimed(cb, e, reps);
        }
    };
    const r: Runner = .{ .queue = queue, .x = x_buf, .w = w_buf, .ids = ids_buf, .args = args };
    return ov.verifySingleOut(r, exact_ref, bench_base, base_launch, cand, cand_launch, r_out, c_out, @as(usize, n) * 2);
}
