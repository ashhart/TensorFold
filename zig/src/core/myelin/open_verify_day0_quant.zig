//! Quantized Day-0 Open Kernel strict 0-ULP GPU verification harnesses (QMV, QMV Gate+Up, QMM).
const std = @import("std");
const mtl = @import("metal");
const ok = @import("open_kernels.zig");
const ov = @import("open_verify.zig");

const Day0QmvArgs = extern struct { n: u32, k: u32, bits: u32, group: u32, has_bias: u32 };
const Day0QmmArgs = extern struct { m: u32, n: u32, k: u32, bits: u32, group: u32, has_bias: u32 };

pub const max_single_weight_bytes: usize = 16 << 20;
pub const max_dual_weight_bytes: usize = 8 << 20;
pub const max_qmm_weight_bytes: usize = 4 << 20;

const QuantParams = struct { bits: u32, group: u32 };

fn resolveQuantParams(key: ok.OpenKey) !QuantParams {
    const bits: u32 = if (key.bits > 0) key.bits else if (key.xs) 4 else 8;
    const group: u32 = if (key.group > 0) key.group else 64;
    const valid_bits = (bits == 2 or bits == 3 or bits == 4 or bits == 6 or bits == 8);
    const valid_group = (group == 32 or group == 64 or group == 128);
    if (!valid_bits or !valid_group) return error.BadOpenWidth;
    return .{ .bits = bits, .group = group };
}

pub fn capNByBudget(raw_n: u32, def_n: u32, row_bytes: usize, max_bytes: usize) u32 {
    const target_n = if (raw_n >= 64) raw_n else def_n;
    if (row_bytes == 0) return target_n;
    if (@as(usize, target_n) * row_bytes <= max_bytes) return target_n;
    const fit: u32 = @intCast(@max(@as(usize, 64), max_bytes / row_bytes));
    return @max(@as(u32, 64), (fit / 64) * 64);
}

fn resolveQmmTileM(l: ok.LaunchSpec) u32 {
    if (l.has_tile and l.tile_m > 0) return l.tile_m;
    if (l.tile_m >= 1 and l.tile_m <= 16) return l.tile_m;
    return 4;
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
    const qp = try resolveQuantParams(key);
    const k: u32 = if (key.k >= 64) key.k else 1536;
    if (k % qp.group != 0 or (@as(usize, k) * qp.bits) % 32 != 0) return error.BadOpenWidth;
    const nw: usize = (@as(usize, k) * qp.bits) / 32;
    const ng: usize = k / qp.group;
    const n: u32 = capNByBudget(key.n, 1536, nw * 4, max_qmm_weight_bytes);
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
    const args: Day0QmvArgs = .{ .n = n, .k = k, .bits = qp.bits, .group = qp.group, .has_bias = 1 };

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
            const rows_per_tg = sgs * @max(@as(u32, 1), l.cols_per_sg);
            const groups = (self.args.n + rows_per_tg - 1) / rows_per_tg;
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

pub fn verifyDay0QmvGateUp(
    device: mtl.Device,
    queue: mtl.Queue,
    key: ok.OpenKey,
    exact_ref: mtl.Pipeline,
    bench_base: mtl.Pipeline,
    base_launch: ok.LaunchSpec,
    cand: mtl.Pipeline,
    cand_launch: ok.LaunchSpec,
) !ok.OpenEvalOutcome {
    const qp = try resolveQuantParams(key);
    const k: u32 = if (key.k >= 64) key.k else 1536;
    if (k % qp.group != 0 or (@as(usize, k) * qp.bits) % 32 != 0) return error.BadOpenWidth;
    const nw: usize = (@as(usize, k) * qp.bits) / 32;
    const ng: usize = k / qp.group;
    const n: u32 = capNByBudget(key.n, 2048, nw * 4, max_dual_weight_bytes);
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const x_buf = try device.buffer(@as(usize, k) * 2, opts);
    defer x_buf.deinit();
    const wg_buf = try device.buffer(@as(usize, n) * nw * 4, opts);
    defer wg_buf.deinit();
    const sg_buf = try device.buffer(@as(usize, n) * ng * 2, opts);
    defer sg_buf.deinit();
    const bg_buf = try device.buffer(@as(usize, n) * ng * 2, opts);
    defer bg_buf.deinit();
    const wu_buf = try device.buffer(@as(usize, n) * nw * 4, opts);
    defer wu_buf.deinit();
    const su_buf = try device.buffer(@as(usize, n) * ng * 2, opts);
    defer su_buf.deinit();
    const bu_buf = try device.buffer(@as(usize, n) * ng * 2, opts);
    defer bu_buf.deinit();
    const r_out = try device.buffer(@as(usize, n) * 2, opts);
    defer r_out.deinit();
    const c_out = try device.buffer(@as(usize, n) * 2, opts);
    defer c_out.deinit();
    ov.fillBf16(x_buf.contents()[0 .. @as(usize, k) * 2], 0x1357_9bdf);
    for (wg_buf.contents()[0 .. @as(usize, n) * nw * 4], 0..) |*byte, idx| byte.* = @truncate(idx *% 37 +% 19);
    ov.fillBf16(sg_buf.contents()[0 .. @as(usize, n) * ng * 2], 0x2468_ace1);
    ov.fillBf16(bg_buf.contents()[0 .. @as(usize, n) * ng * 2], 0x9e37_79b9);
    for (wu_buf.contents()[0 .. @as(usize, n) * nw * 4], 0..) |*byte, idx| byte.* = @truncate(idx *% 53 +% 7);
    ov.fillBf16(su_buf.contents()[0 .. @as(usize, n) * ng * 2], 0x517c_c1b7);
    ov.fillBf16(bu_buf.contents()[0 .. @as(usize, n) * ng * 2], 0x3c6e_f372);
    const args: Day0QmvArgs = .{ .n = n, .k = k, .bits = qp.bits, .group = qp.group, .has_bias = 0 };

    const Runner = struct {
        queue: mtl.Queue,
        x: mtl.Buffer,
        wg: mtl.Buffer,
        sg: mtl.Buffer,
        bg: mtl.Buffer,
        wu: mtl.Buffer,
        su: mtl.Buffer,
        bu: mtl.Buffer,
        args: Day0QmvArgs,
        pub fn run(self: @This(), pipe: mtl.Pipeline, l: ok.LaunchSpec, out: mtl.Buffer, _: mtl.Buffer, _: mtl.Buffer, reps: usize) !f64 {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = self.queue.commandBuffer();
            const e = cb.compute(.serial);
            e.setPipeline(pipe);
            if (l.tgem_bytes > 0) e.setThreadgroupMemory(l.tgem_bytes, 0);
            const tg = l.resolveTg(64, 1, 1);
            const sgs = @max(@as(u32, 1), @as(u32, @intCast(tg.width / 32)));
            const rows_per_tg = sgs * @max(@as(u32, 1), l.cols_per_sg);
            const groups = (self.args.n + rows_per_tg - 1) / rows_per_tg;
            for (0..reps) |_| {
                e.setBuffer(self.x, 0, 0);
                e.setBuffer(self.wg, 0, 1);
                e.setBuffer(self.sg, 0, 2);
                e.setBuffer(self.bg, 0, 3);
                e.setBuffer(self.wu, 0, 4);
                e.setBuffer(self.su, 0, 5);
                e.setBuffer(self.bu, 0, 6);
                e.setBuffer(out, 0, 7);
                e.setValue(self.args, 8);
                e.dispatchGroups(mtl.Size.of(groups, 1, 1), tg);
            }
            return ov.finishTimed(cb, e, reps);
        }
    };
    const r: Runner = .{ .queue = queue, .x = x_buf, .wg = wg_buf, .sg = sg_buf, .bg = bg_buf, .wu = wu_buf, .su = su_buf, .bu = bu_buf, .args = args };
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
    const qp = try resolveQuantParams(key);
    const m_bench: u32 = 32;
    const m_tail: u32 = 5;
    const k: u32 = if (key.k >= 64) key.k else 1536;
    if (k % qp.group != 0 or (@as(usize, k) * qp.bits) % 32 != 0) return error.BadOpenWidth;
    const nw: usize = (@as(usize, k) * qp.bits) / 32;
    const ng: usize = k / qp.group;
    const n: u32 = capNByBudget(key.n, 1536, nw * 4, max_qmm_weight_bytes);
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const x_buf = try device.buffer(@as(usize, m_bench) * k * 2, opts);
    defer x_buf.deinit();
    const w_buf = try device.buffer(@as(usize, n) * nw * 4, opts);
    defer w_buf.deinit();
    const s_buf = try device.buffer(@as(usize, n) * ng * 2, opts);
    defer s_buf.deinit();
    const b_buf = try device.buffer(@as(usize, n) * ng * 2, opts);
    defer b_buf.deinit();
    const bias_buf = try device.buffer(@as(usize, n) * 2, opts);
    defer bias_buf.deinit();
    const out_bytes = @as(usize, m_bench) * n * 2;
    const r_out = try device.buffer(out_bytes, opts);
    defer r_out.deinit();
    const c_out = try device.buffer(out_bytes, opts);
    defer c_out.deinit();
    ov.fillBf16(x_buf.contents()[0 .. @as(usize, m_bench) * k * 2], 0x2233_4455);
    for (w_buf.contents()[0 .. @as(usize, n) * nw * 4], 0..) |*byte, idx| byte.* = @truncate(idx *% 41 +% 7);
    ov.fillBf16(s_buf.contents()[0 .. @as(usize, n) * ng * 2], 0x6677_8899);
    ov.fillBf16(b_buf.contents()[0 .. @as(usize, n) * ng * 2], 0xaabb_ccdd);
    ov.fillBf16(bias_buf.contents()[0 .. @as(usize, n) * 2], 0xeeff_0102);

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
            const cols_per_tg = sgs * @max(@as(u32, 1), l.cols_per_sg);
            const bm = resolveQmmTileM(l);
            for (0..reps) |_| {
                e.setBuffer(self.x, 0, 0);
                e.setBuffer(self.w, 0, 1);
                e.setBuffer(self.s, 0, 2);
                e.setBuffer(self.b, 0, 3);
                e.setBuffer(self.bias, 0, 4);
                e.setBuffer(out, 0, 5);
                e.setValue(self.args, 6);
                e.dispatchGroups(mtl.Size.of((self.args.n + cols_per_tg - 1) / cols_per_tg, (self.args.m + bm - 1) / bm, 1), tg);
            }
            return ov.finishTimed(cb, e, reps);
        }
    };

    // 1. Verify non-aligned tail rows at m = 5 (tests both tile_m=4 and tile_m=8 bounds clamping!)
    const tail_bytes = @as(usize, m_tail) * n * 2;
    const r_tail: Runner = .{ .queue = queue, .x = x_buf, .w = w_buf, .s = s_buf, .b = b_buf, .bias = bias_buf, .args = .{ .m = m_tail, .n = n, .k = k, .bits = qp.bits, .group = qp.group, .has_bias = 1 } };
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

    // 2. Verify full batch at m = 32 + A-B-B-A benchmark
    const r: Runner = .{ .queue = queue, .x = x_buf, .w = w_buf, .s = s_buf, .b = b_buf, .bias = bias_buf, .args = .{ .m = m_bench, .n = n, .k = k, .bits = qp.bits, .group = qp.group, .has_bias = 1 } };
    var out = try ov.verifySingleOut(r, exact_ref, bench_base, base_launch, cand, cand_launch, r_out, c_out, out_bytes);
    if (out.passed_exact) out.verified_rows = ok.VerifiedRows.of(&.{ m_tail, m_bench });
    return out;
}
