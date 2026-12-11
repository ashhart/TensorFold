//! Strict 0-ULP GPU verification harnesses for Day-0 Universal Block Graph Open Kernels.
const std = @import("std");
const mtl = @import("metal");
const ok = @import("open_kernels.zig");
const ov = @import("open_verify.zig");

const Day0NormArgs = extern struct { hidden: u32, rows: u32, eps: f32 };
const Day0GemvArgs = extern struct { n: u32, k: u32, has_bias: u32 };
const Day0GemmArgs = extern struct { m: u32, n: u32, k: u32, has_bias: u32 };
const Day0QmvArgs = extern struct { n: u32, k: u32, bits: u32, group: u32, has_bias: u32 };
const Day0QmmArgs = extern struct { m: u32, n: u32, k: u32, bits: u32, group: u32, has_bias: u32 };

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
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const bytes = @as(usize, h) * 2;
    const a_buf = try device.buffer(bytes, opts);
    defer a_buf.deinit();
    const b_buf = try device.buffer(bytes, opts);
    defer b_buf.deinit();
    const w_buf = try device.buffer(bytes, opts);
    defer w_buf.deinit();
    const ro1 = try device.buffer(bytes, opts);
    defer ro1.deinit();
    const ro2 = try device.buffer(bytes, opts);
    defer ro2.deinit();
    const co1 = try device.buffer(bytes, opts);
    defer co1.deinit();
    const co2 = try device.buffer(bytes, opts);
    defer co2.deinit();
    ov.fillBf16(a_buf.contents()[0..bytes], 0x1010_2020);
    ov.fillBf16(b_buf.contents()[0..bytes], 0x3030_4040);
    ov.fillBf16(w_buf.contents()[0..bytes], 0x5050_6060);
    const args: Day0NormArgs = .{ .hidden = h, .rows = 1, .eps = 1e-6 };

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
    const r: Runner = .{ .queue = queue, .a = a_buf, .b = b_buf, .w = w_buf, .args = args };
    @memset(ro1.contents()[0..bytes], 0x5a);
    @memset(ro2.contents()[0..bytes], 0x5a);
    @memset(co1.contents()[0..bytes], 0xa5);
    @memset(co2.contents()[0..bytes], 0xa5);
    _ = try r.run(exact_ref, .{}, ro1, ro2, ro2, 1);
    _ = try r.run(cand, cand_launch, co1, co2, co2, 1);
    const eq = std.mem.eql(u8, ro1.contents()[0..bytes], co1.contents()[0..bytes]) and std.mem.eql(u8, ro2.contents()[0..bytes], co2.contents()[0..bytes]);
    if (!eq) return .{ .passed_exact = false, .bit_exact = false, .max_abs_err = @max(ov.maxDiffBf16(ro1.contents()[0..bytes], co1.contents()[0..bytes]), ov.maxDiffBf16(ro2.contents()[0..bytes], co2.contents()[0..bytes])) };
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
    const n: u32 = if (key.n >= 64) @min(key.n, 4096) else 1536;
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
            const groups = (s.args.n + sgs - 1) / sgs;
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
    const n: u32 = if (key.n >= 64) @min(key.n, 4096) else 2048;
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
            const groups = (s.args.n + sgs - 1) / sgs;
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
    const m: u32 = 64;
    const k: u32 = if (key.k >= 64) key.k else 1536;
    const n: u32 = if (key.n >= 64) @min(key.n, 4096) else 1536;
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const x_buf = try device.buffer(@as(usize, m) * k * 2, opts);
    defer x_buf.deinit();
    const w_buf = try device.buffer(@as(usize, n) * k * 2, opts);
    defer w_buf.deinit();
    const b_buf = try device.buffer(@as(usize, n) * 2, opts);
    defer b_buf.deinit();
    const out_bytes = @as(usize, m) * n * 2;
    const r_out = try device.buffer(out_bytes, opts);
    defer r_out.deinit();
    const c_out = try device.buffer(out_bytes, opts);
    defer c_out.deinit();
    ov.fillBf16(x_buf.contents()[0 .. @as(usize, m) * k * 2], 0x3141_5926);
    ov.fillBf16(w_buf.contents()[0 .. @as(usize, n) * k * 2], 0x2718_2818);
    ov.fillBf16(b_buf.contents()[0 .. @as(usize, n) * 2], 0x1618_0339);
    const args: Day0GemmArgs = .{ .m = m, .n = n, .k = k, .has_bias = 1 };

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
            for (0..reps) |_| {
                e.setBuffer(s.x, 0, 0);
                e.setBuffer(s.w, 0, 1);
                e.setBuffer(s.b, 0, 2);
                e.setBuffer(out, 0, 3);
                e.setValue(s.args, 4);
                e.dispatchGroups(mtl.Size.of((s.args.n + 63) / 64, (s.args.m + 31) / 32, 1), tg);
            }
            return ov.finishTimed(cb, e, reps);
        }
    };
    const r: Runner = .{ .queue = queue, .x = x_buf, .w = w_buf, .b = b_buf, .args = args };
    return ov.verifySingleOut(r, exact_ref, bench_base, base_launch, cand, cand_launch, r_out, c_out, out_bytes);
}

pub fn verifyDay0Qmv(
    device: mtl.Device,
    queue: mtl.Queue,
    key: ok.OpenKey,
    exact_ref: mtl.Pipeline,
    bench_base: mtl.Pipeline,
    base_launch: ok.LaunchSpec,
    cand: mtl.Pipeline,
    cand_launch: ok.LaunchSpec,
) !ok.OpenEvalOutcome {
    const bits: u32 = if (key.xs) 4 else 8;
    const group: u32 = 64;
    const k: u32 = if (key.k >= 64) key.k else 1536;
    const n: u32 = if (key.n >= 64) @min(key.n, 4096) else 1536;
    const nw: usize = if (bits == 4) k / 8 else k / 4;
    const ng: usize = k / group;
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const x_buf = try device.buffer(@as(usize, k) * 2, opts);
    defer x_buf.deinit();
    const w_buf = try device.buffer(@as(usize, n) * nw * 4, opts);
    defer w_buf.deinit();
    const s_buf = try device.buffer(@as(usize, n) * ng * 2, opts);
    defer s_buf.deinit();
    const b_buf = try device.buffer(@as(usize, n) * ng * 2, opts);
    defer b_buf.deinit();
    const bias_buf = try device.buffer(@as(usize, n) * 2, opts);
    defer bias_buf.deinit();
    const r_out = try device.buffer(@as(usize, n) * 2, opts);
    defer r_out.deinit();
    const c_out = try device.buffer(@as(usize, n) * 2, opts);
    defer c_out.deinit();
    ov.fillBf16(x_buf.contents()[0 .. @as(usize, k) * 2], 0x1122_3344);
    for (w_buf.contents()[0 .. @as(usize, n) * nw * 4], 0..) |*byte, idx| byte.* = @truncate(idx *% 37 +% 13);
    ov.fillBf16(s_buf.contents()[0 .. @as(usize, n) * ng * 2], 0x5566_7788);
    ov.fillBf16(b_buf.contents()[0 .. @as(usize, n) * ng * 2], 0x99aa_bbcc);
    ov.fillBf16(bias_buf.contents()[0 .. @as(usize, n) * 2], 0xddee_ff01);
    const args: Day0QmvArgs = .{ .n = n, .k = k, .bits = bits, .group = group, .has_bias = 1 };

    const Runner = struct {
        queue: mtl.Queue,
        x: mtl.Buffer,
        w: mtl.Buffer,
        s: mtl.Buffer,
        b: mtl.Buffer,
        bias: mtl.Buffer,
        args: Day0QmvArgs,
        pub fn run(self: @This(), pipe: mtl.Pipeline, l: ok.LaunchSpec, out: mtl.Buffer, _: mtl.Buffer, _: mtl.Buffer, reps: usize) !f64 {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = self.queue.commandBuffer();
            const e = cb.compute(.serial);
            e.setPipeline(pipe);
            if (l.tgem_bytes > 0) e.setThreadgroupMemory(l.tgem_bytes, 0);
            const tg = l.resolveTg(128, 1, 1);
            const sgs = @max(@as(u32, 1), @as(u32, @intCast(tg.width / 32)));
            const groups = (self.args.n + sgs - 1) / sgs;
            for (0..reps) |_| {
                e.setBuffer(self.x, 0, 0);
                e.setBuffer(self.w, 0, 1);
                e.setBuffer(self.s, 0, 2);
                e.setBuffer(self.b, 0, 3);
                e.setBuffer(self.bias, 0, 4);
                e.setBuffer(out, 0, 5);
                e.setValue(self.args, 6);
                e.dispatchGroups(mtl.Size.of(groups, 1, 1), tg);
            }
            return ov.finishTimed(cb, e, reps);
        }
    };
    const r: Runner = .{ .queue = queue, .x = x_buf, .w = w_buf, .s = s_buf, .b = b_buf, .bias = bias_buf, .args = args };
    return ov.verifySingleOut(r, exact_ref, bench_base, base_launch, cand, cand_launch, r_out, c_out, @as(usize, n) * 2);
}

pub fn verifyDay0Qmm(
    device: mtl.Device,
    queue: mtl.Queue,
    key: ok.OpenKey,
    exact_ref: mtl.Pipeline,
    bench_base: mtl.Pipeline,
    base_launch: ok.LaunchSpec,
    cand: mtl.Pipeline,
    cand_launch: ok.LaunchSpec,
) !ok.OpenEvalOutcome {
    const bits: u32 = if (key.xs) 4 else 8;
    const group: u32 = 64;
    const m: u32 = 32;
    const k: u32 = if (key.k >= 64) key.k else 1536;
    const n: u32 = if (key.n >= 64) @min(key.n, 2048) else 1536;
    const nw: usize = if (bits == 4) k / 8 else k / 4;
    const ng: usize = k / group;
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const x_buf = try device.buffer(@as(usize, m) * k * 2, opts);
    defer x_buf.deinit();
    const w_buf = try device.buffer(@as(usize, n) * nw * 4, opts);
    defer w_buf.deinit();
    const s_buf = try device.buffer(@as(usize, n) * ng * 2, opts);
    defer s_buf.deinit();
    const b_buf = try device.buffer(@as(usize, n) * ng * 2, opts);
    defer b_buf.deinit();
    const bias_buf = try device.buffer(@as(usize, n) * 2, opts);
    defer bias_buf.deinit();
    const out_bytes = @as(usize, m) * n * 2;
    const r_out = try device.buffer(out_bytes, opts);
    defer r_out.deinit();
    const c_out = try device.buffer(out_bytes, opts);
    defer c_out.deinit();
    ov.fillBf16(x_buf.contents()[0 .. @as(usize, m) * k * 2], 0x2233_4455);
    for (w_buf.contents()[0 .. @as(usize, n) * nw * 4], 0..) |*byte, idx| byte.* = @truncate(idx *% 41 +% 7);
    ov.fillBf16(s_buf.contents()[0 .. @as(usize, n) * ng * 2], 0x6677_8899);
    ov.fillBf16(b_buf.contents()[0 .. @as(usize, n) * ng * 2], 0xaabb_ccdd);
    ov.fillBf16(bias_buf.contents()[0 .. @as(usize, n) * 2], 0xeeff_0102);
    const args: Day0QmmArgs = .{ .m = m, .n = n, .k = k, .bits = bits, .group = group, .has_bias = 1 };

    const Runner = struct {
        queue: mtl.Queue,
        x: mtl.Buffer,
        w: mtl.Buffer,
        s: mtl.Buffer,
        b: mtl.Buffer,
        bias: mtl.Buffer,
        args: Day0QmmArgs,
        pub fn run(self: @This(), pipe: mtl.Pipeline, l: ok.LaunchSpec, out: mtl.Buffer, _: mtl.Buffer, _: mtl.Buffer, reps: usize) !f64 {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = self.queue.commandBuffer();
            const e = cb.compute(.serial);
            e.setPipeline(pipe);
            if (l.tgem_bytes > 0) e.setThreadgroupMemory(l.tgem_bytes, 0);
            const tg = l.resolveTg(128, 1, 1);
            const sgs = @max(@as(u32, 1), @as(u32, @intCast(tg.width / 32)));
            for (0..reps) |_| {
                e.setBuffer(self.x, 0, 0);
                e.setBuffer(self.w, 0, 1);
                e.setBuffer(self.s, 0, 2);
                e.setBuffer(self.b, 0, 3);
                e.setBuffer(self.bias, 0, 4);
                e.setBuffer(out, 0, 5);
                e.setValue(self.args, 6);
                e.dispatchGroups(mtl.Size.of((self.args.n + sgs - 1) / sgs, (self.args.m + 3) / 4, 1), tg);
            }
            return ov.finishTimed(cb, e, reps);
        }
    };
    const r: Runner = .{ .queue = queue, .x = x_buf, .w = w_buf, .s = s_buf, .b = b_buf, .bias = bias_buf, .args = args };
    return ov.verifySingleOut(r, exact_ref, bench_base, base_launch, cand, cand_launch, r_out, c_out, out_bytes);
}
