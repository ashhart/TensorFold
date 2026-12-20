//! Strict 0-ULP GPU verification harnesses for Day-0 Universal Block Graph Open Kernels.
const std = @import("std");
const mtl = @import("metal");
const ok = @import("open_kernels.zig");
const ov = @import("open_verify.zig");
const quant = @import("open_verify_day0_quant.zig");
const hw = @import("open_verify_day0_hw.zig");

pub const verifyDay0Qmv = quant.verifyDay0Qmv;
pub const verifyDay0QmvGateUp = quant.verifyDay0QmvGateUp;
pub const verifyDay0Qmm = quant.verifyDay0Qmm;
pub const verifyDay0GemmGateUp = hw.verifyDay0GemmGateUp;
pub const verifyDay0GqaPrefill = hw.verifyDay0GqaPrefill;
pub const verifyDay0MoeBf16 = hw.verifyDay0MoeBf16;

const Day0NormArgs = extern struct { hidden: u32, rows: u32, eps: f32 };
const Day0GemvArgs = extern struct { n: u32, k: u32, has_bias: u32 };
const Day0GemmArgs = extern struct { m: u32, n: u32, k: u32, has_bias: u32 };
const max_single_weight_bytes = quant.max_single_weight_bytes;
const max_dual_weight_bytes = quant.max_dual_weight_bytes;
const capNByBudget = quant.capNByBudget;

pub fn verifyDay0AddNorm(
    device: mtl.Device,
    queue: mtl.Queue,
    key: ok.OpenKey,
    exact_ref: mtl.Pipeline,
    bench_base: mtl.Pipeline,
    base_launch: ok.LaunchSpec,
    cand: mtl.Pipeline,
    cand_launch: ok.LaunchSpec,
) !ok.OpenEvalOutcome {
    const h: u32 = if (key.k >= 64) key.k else 1536;
    const check_rows: u32 = 4;
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const row_bytes = @as(usize, h) * 2;
    const multi_bytes = @as(usize, check_rows) * row_bytes;
    const a_buf = try device.buffer(multi_bytes, opts);
    defer a_buf.deinit();
    const b_buf = try device.buffer(multi_bytes, opts);
    defer b_buf.deinit();
    const w_buf = try device.buffer(row_bytes, opts);
    defer w_buf.deinit();
    const ro1 = try device.buffer(multi_bytes, opts);
    defer ro1.deinit();
    const ro2 = try device.buffer(multi_bytes, opts);
    defer ro2.deinit();
    const co1 = try device.buffer(multi_bytes, opts);
    defer co1.deinit();
    const co2 = try device.buffer(multi_bytes, opts);
    defer co2.deinit();
    ov.fillBf16(a_buf.contents()[0..multi_bytes], 0x1010_2020);
    ov.fillBf16(b_buf.contents()[0..multi_bytes], 0x3030_4040);
    ov.fillBf16(w_buf.contents()[0..row_bytes], 0x5050_6060);

    const Runner = struct {
        queue: mtl.Queue,
        a: mtl.Buffer,
        b: mtl.Buffer,
        w: mtl.Buffer,
        args: Day0NormArgs,
        pub fn run(s: @This(), pipe: mtl.Pipeline, l: ok.LaunchSpec, o1: mtl.Buffer, o2: mtl.Buffer, _: mtl.Buffer, reps: usize) !f64 {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = s.queue.commandBuffer();
            const e = cb.compute(.serial);
            e.setPipeline(pipe);
            if (l.tgem_bytes > 0) e.setThreadgroupMemory(l.tgem_bytes, 0);
            for (0..reps) |_| {
                e.setBuffer(s.a, 0, 0);
                e.setBuffer(s.b, 0, 1);
                e.setBuffer(s.w, 0, 2);
                e.setBuffer(o1, 0, 3);
                e.setBuffer(o2, 0, 4);
                e.setValue(s.args, 5);
                e.dispatchGroups(mtl.Size.of(1, s.args.rows, 1), l.resolveTg(256, 1, 1));
            }
            return ov.finishTimed(cb, e, reps);
        }
    };

    // Multi-row exactness check (prefill safety)
    const r_multi: Runner = .{ .queue = queue, .a = a_buf, .b = b_buf, .w = w_buf, .args = .{ .hidden = h, .rows = check_rows, .eps = 1e-6 } };
    @memset(ro1.contents()[0..multi_bytes], 0x5a);
    @memset(ro2.contents()[0..multi_bytes], 0x5a);
    @memset(co1.contents()[0..multi_bytes], 0xa5);
    @memset(co2.contents()[0..multi_bytes], 0xa5);
    _ = try r_multi.run(exact_ref, .{}, ro1, ro2, ro2, 1);
    _ = try r_multi.run(cand, cand_launch, co1, co2, co2, 1);
    const eq_m = std.mem.eql(u8, ro1.contents()[0..multi_bytes], co1.contents()[0..multi_bytes]) and std.mem.eql(u8, ro2.contents()[0..multi_bytes], co2.contents()[0..multi_bytes]);
    if (!eq_m) return .{ .passed_exact = false, .bit_exact = false, .max_abs_err = @max(ov.maxDiffBf16(ro1.contents()[0..multi_bytes], co1.contents()[0..multi_bytes]), ov.maxDiffBf16(ro2.contents()[0..multi_bytes], co2.contents()[0..multi_bytes])) };

    // Single-row exactness check + A-B-B-A benchmark (hot decode path)
    const r: Runner = .{ .queue = queue, .a = a_buf, .b = b_buf, .w = w_buf, .args = .{ .hidden = h, .rows = 1, .eps = 1e-6 } };
    @memset(ro1.contents()[0..row_bytes], 0x5a);
    @memset(ro2.contents()[0..row_bytes], 0x5a);
    @memset(co1.contents()[0..row_bytes], 0xa5);
    @memset(co2.contents()[0..row_bytes], 0xa5);
    _ = try r.run(exact_ref, .{}, ro1, ro2, ro2, 1);
    _ = try r.run(cand, cand_launch, co1, co2, co2, 1);
    const eq = std.mem.eql(u8, ro1.contents()[0..row_bytes], co1.contents()[0..row_bytes]) and std.mem.eql(u8, ro2.contents()[0..row_bytes], co2.contents()[0..row_bytes]);
    if (!eq) return .{ .passed_exact = false, .bit_exact = false, .max_abs_err = @max(ov.maxDiffBf16(ro1.contents()[0..row_bytes], co1.contents()[0..row_bytes]), ov.maxDiffBf16(ro2.contents()[0..row_bytes], co2.contents()[0..row_bytes])) };

    // Adversarial high-dynamic-range outlier pass (catches non-associative FP32 reduction order drift).
    const a_words: []u16 = @alignCast(std.mem.bytesAsSlice(u16, a_buf.contents()[0..row_bytes]));
    const b_words: []u16 = @alignCast(std.mem.bytesAsSlice(u16, b_buf.contents()[0..row_bytes]));
    for (0..h) |idx| {
        const av: f32 = if ((idx % 17) == 0) 18.5 else if ((idx % 3) == 0) -0.015625 else 0.125;
        const bv: f32 = if ((idx % 19) == 0) -14.25 else 0.0078125;
        a_words[idx] = @truncate(@as(u32, @bitCast(av)) >> 16);
        b_words[idx] = @truncate(@as(u32, @bitCast(bv)) >> 16);
    }
    const r_adv: Runner = .{ .queue = queue, .a = a_buf, .b = b_buf, .w = w_buf, .args = .{ .hidden = h, .rows = 1, .eps = 1e-5 } };
    @memset(ro1.contents()[0..row_bytes], 0x5a);
    @memset(ro2.contents()[0..row_bytes], 0x5a);
    @memset(co1.contents()[0..row_bytes], 0xa5);
    @memset(co2.contents()[0..row_bytes], 0xa5);
    _ = try r_adv.run(exact_ref, .{}, ro1, ro2, ro2, 1);
    _ = try r_adv.run(cand, cand_launch, co1, co2, co2, 1);
    const eq_adv = std.mem.eql(u8, ro1.contents()[0..row_bytes], co1.contents()[0..row_bytes]) and std.mem.eql(u8, ro2.contents()[0..row_bytes], co2.contents()[0..row_bytes]);
    if (!eq_adv) return .{ .passed_exact = false, .bit_exact = false, .max_abs_err = @max(ov.maxDiffBf16(ro1.contents()[0..row_bytes], co1.contents()[0..row_bytes]), ov.maxDiffBf16(ro2.contents()[0..row_bytes], co2.contents()[0..row_bytes])) };
    ov.fillBf16(a_buf.contents()[0..row_bytes], 0x1010_2020);
    ov.fillBf16(b_buf.contents()[0..row_bytes], 0x3030_4040);
    return ov.abbaOpen(r, exact_ref, bench_base, base_launch, cand, cand_launch, ro1, ro2, ro2, co1, co2, co2);
}

pub fn verifyDay0SiluMul(
    device: mtl.Device,
    queue: mtl.Queue,
    key: ok.OpenKey,
    exact_ref: mtl.Pipeline,
    bench_base: mtl.Pipeline,
    base_launch: ok.LaunchSpec,
    cand: mtl.Pipeline,
    cand_launch: ok.LaunchSpec,
) !ok.OpenEvalOutcome {
    const n: u32 = if (key.k >= 64) key.k else 8960;
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const bytes = @as(usize, n) * 2;
    const g_buf = try device.buffer(bytes, opts);
    defer g_buf.deinit();
    const u_buf = try device.buffer(bytes, opts);
    defer u_buf.deinit();
    const r_out = try device.buffer(bytes, opts);
    defer r_out.deinit();
    const c_out = try device.buffer(bytes, opts);
    defer c_out.deinit();
    ov.fillBf16(g_buf.contents()[0..bytes], 0x7070_8080);
    ov.fillBf16(u_buf.contents()[0..bytes], 0x9090_a0a0);
    const Runner = struct {
        queue: mtl.Queue,
        g: mtl.Buffer,
        u: mtl.Buffer,
        n: u32,
        pub fn run(s: @This(), pipe: mtl.Pipeline, l: ok.LaunchSpec, out: mtl.Buffer, _: mtl.Buffer, _: mtl.Buffer, reps: usize) !f64 {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = s.queue.commandBuffer();
            const e = cb.compute(.serial);
            e.setPipeline(pipe);
            if (l.tgem_bytes > 0) e.setThreadgroupMemory(l.tgem_bytes, 0);
            for (0..reps) |_| {
                e.setBuffer(s.g, 0, 0);
                e.setBuffer(s.u, 0, 1);
                e.setBuffer(out, 0, 2);
                e.setValue(s.n, 3);
                e.dispatchThreads(mtl.Size.of(s.n, 1, 1), l.resolveTg(256, 1, 1));
            }
            return ov.finishTimed(cb, e, reps);
        }
    };
    const r: Runner = .{ .queue = queue, .g = g_buf, .u = u_buf, .n = n };
    return ov.verifySingleOut(r, exact_ref, bench_base, base_launch, cand, cand_launch, r_out, c_out, bytes);
}

pub fn verifyDay0Gemv(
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
    const n: u32 = capNByBudget(key.n, 1536, @as(usize, k) * 2, max_single_weight_bytes);
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const x_buf = try device.buffer(@as(usize, k) * 2, opts);
    defer x_buf.deinit();
    const w_buf = try device.buffer(@as(usize, n) * k * 2, opts);
    defer w_buf.deinit();
    const b_buf = try device.buffer(@as(usize, n) * 2, opts);
    defer b_buf.deinit();
    const r_out = try device.buffer(@as(usize, n) * 2, opts);
    defer r_out.deinit();
    const c_out = try device.buffer(@as(usize, n) * 2, opts);
    defer c_out.deinit();
    ov.fillBf16(x_buf.contents()[0 .. @as(usize, k) * 2], 0x1234_5678);
    ov.fillBf16(w_buf.contents()[0 .. @as(usize, n) * k * 2], 0x8765_4321);
    ov.fillBf16(b_buf.contents()[0 .. @as(usize, n) * 2], 0x2468_1357);
    const args: Day0GemvArgs = .{ .n = n, .k = k, .has_bias = 1 };

    const Runner = struct {
        queue: mtl.Queue,
        x: mtl.Buffer,
        w: mtl.Buffer,
        b: mtl.Buffer,
        args: Day0GemvArgs,
        pub fn run(s: @This(), pipe: mtl.Pipeline, l: ok.LaunchSpec, out: mtl.Buffer, _: mtl.Buffer, _: mtl.Buffer, reps: usize) !f64 {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = s.queue.commandBuffer();
            const e = cb.compute(.serial);
            e.setPipeline(pipe);
            if (l.tgem_bytes > 0) e.setThreadgroupMemory(l.tgem_bytes, 0);
            const tg = l.resolveTg(128, 1, 1);
            const sgs = @max(@as(u32, 1), @as(u32, @intCast(tg.width / 32)));
            const rows_per_tg = sgs * @max(@as(u32, 1), l.cols_per_sg);
            const groups = (s.args.n + rows_per_tg - 1) / rows_per_tg;
            for (0..reps) |_| {
                e.setBuffer(s.x, 0, 0);
                e.setBuffer(s.w, 0, 1);
                e.setBuffer(s.b, 0, 2);
                e.setBuffer(out, 0, 3);
                e.setValue(s.args, 4);
                e.dispatchGroups(mtl.Size.of(groups, 1, 1), tg);
            }
            return ov.finishTimed(cb, e, reps);
        }
    };
    const r: Runner = .{ .queue = queue, .x = x_buf, .w = w_buf, .b = b_buf, .args = args };
    return ov.verifySingleOut(r, exact_ref, bench_base, base_launch, cand, cand_launch, r_out, c_out, @as(usize, n) * 2);
}

pub fn verifyDay0GateUp(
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
    const n: u32 = capNByBudget(key.n, 2048, @as(usize, k) * 2, max_dual_weight_bytes);
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const x_buf = try device.buffer(@as(usize, k) * 2, opts);
    defer x_buf.deinit();
    const wg_buf = try device.buffer(@as(usize, n) * k * 2, opts);
    defer wg_buf.deinit();
    const wu_buf = try device.buffer(@as(usize, n) * k * 2, opts);
    defer wu_buf.deinit();
    const r_out = try device.buffer(@as(usize, n) * 2, opts);
    defer r_out.deinit();
    const c_out = try device.buffer(@as(usize, n) * 2, opts);
    defer c_out.deinit();
    ov.fillBf16(x_buf.contents()[0 .. @as(usize, k) * 2], 0x1357_2468);
    ov.fillBf16(wg_buf.contents()[0 .. @as(usize, n) * k * 2], 0x8642_7531);
    ov.fillBf16(wu_buf.contents()[0 .. @as(usize, n) * k * 2], 0x2468_9753);
    const args: Day0GemvArgs = .{ .n = n, .k = k, .has_bias = 0 };

    const Runner = struct {
        queue: mtl.Queue,
        x: mtl.Buffer,
        wg: mtl.Buffer,
        wu: mtl.Buffer,
        args: Day0GemvArgs,
        pub fn run(s: @This(), pipe: mtl.Pipeline, l: ok.LaunchSpec, out: mtl.Buffer, _: mtl.Buffer, _: mtl.Buffer, reps: usize) !f64 {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = s.queue.commandBuffer();
            const e = cb.compute(.serial);
            e.setPipeline(pipe);
            if (l.tgem_bytes > 0) e.setThreadgroupMemory(l.tgem_bytes, 0);
            const tg = l.resolveTg(64, 1, 1);
            const sgs = @max(@as(u32, 1), @as(u32, @intCast(tg.width / 32)));
            const rows_per_tg = sgs * @max(@as(u32, 1), l.cols_per_sg);
            const groups = (s.args.n + rows_per_tg - 1) / rows_per_tg;
            for (0..reps) |_| {
                e.setBuffer(s.x, 0, 0);
                e.setBuffer(s.wg, 0, 1);
                e.setBuffer(s.wu, 0, 2);
                e.setBuffer(out, 0, 3);
                e.setValue(s.args, 4);
                e.dispatchGroups(mtl.Size.of(groups, 1, 1), tg);
            }
            return ov.finishTimed(cb, e, reps);
        }
    };
    const r: Runner = .{ .queue = queue, .x = x_buf, .wg = wg_buf, .wu = wu_buf, .args = args };
    return ov.verifySingleOut(r, exact_ref, bench_base, base_launch, cand, cand_launch, r_out, c_out, @as(usize, n) * 2);
}

pub fn verifyDay0Gemm(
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
    const n: u32 = capNByBudget(key.n, 1536, @as(usize, k) * 2, max_single_weight_bytes);
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const x_buf = try device.buffer(@as(usize, m_bench) * k * 2, opts);
    defer x_buf.deinit();
    const w_buf = try device.buffer(@as(usize, n) * k * 2, opts);
    defer w_buf.deinit();
    const b_buf = try device.buffer(@as(usize, n) * 2, opts);
    defer b_buf.deinit();
    const out_bytes = @as(usize, m_bench) * n * 2;
    const r_out = try device.buffer(out_bytes, opts);
    defer r_out.deinit();
    const c_out = try device.buffer(out_bytes, opts);
    defer c_out.deinit();
    ov.fillBf16(x_buf.contents()[0 .. @as(usize, m_bench) * k * 2], 0x3141_5926);
    ov.fillBf16(w_buf.contents()[0 .. @as(usize, n) * k * 2], 0x2718_2818);
    ov.fillBf16(b_buf.contents()[0 .. @as(usize, n) * 2], 0x1618_0339);

    const Runner = struct {
        queue: mtl.Queue,
        x: mtl.Buffer,
        w: mtl.Buffer,
        b: mtl.Buffer,
        args: Day0GemmArgs,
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
                e.setBuffer(s.w, 0, 1);
                e.setBuffer(s.b, 0, 2);
                e.setBuffer(out, 0, 3);
                e.setValue(s.args, 4);
                e.dispatchGroups(mtl.Size.of((s.args.n + tn - 1) / tn, (s.args.m + tm - 1) / tm, 1), tg);
            }
            return ov.finishTimed(cb, e, reps);
        }
    };

    // 1. Verify partial-tile M bounds at m = 16 (and verify sentinel bytes past m=16 are untouched!)
    const tail_bytes = @as(usize, m_tail) * n * 2;
    const r_tail: Runner = .{ .queue = queue, .x = x_buf, .w = w_buf, .b = b_buf, .args = .{ .m = m_tail, .n = n, .k = k, .has_bias = 1 } };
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

    // 2. Verify full prefill chunk at m = 64 + A-B-B-A benchmark
    const r: Runner = .{ .queue = queue, .x = x_buf, .w = w_buf, .b = b_buf, .args = .{ .m = m_bench, .n = n, .k = k, .has_bias = 1 } };
    return ov.verifySingleOut(r, exact_ref, bench_base, base_launch, cand, cand_launch, r_out, c_out, out_bytes);
}
