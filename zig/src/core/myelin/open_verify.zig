//! Strict 0-ULP multi-buffer GPU verification & interleaved A-B-B-A benchmarking for all Open Kernel classes.
const std = @import("std");
const mtl = @import("metal");
const ok = @import("open_kernels.zig");
const day0 = @import("open_verify_day0.zig");

const TfDeltaParams = extern struct {
    rows: u32,
    nk: u32,
    nv: u32,
    dk: u32,
    dv: u32,
    taps: u32,
    slots: u32,
    weight_flags: u32,
    eps: f32,
    zba_stride: u32,
    advance: u32,
};
const HeadArgs = extern struct { width: u32, rows: u32, stride: u32, activation: u32, gain: u32, eps: f32 };
const RopeArgs = extern struct { width: u32, heads: u32, rows: u32, rotary: u32, activation: u32, theta: f32, h_end: u32, w_end: u32, plane: u32 };
const GateArgs = extern struct { width: u32, heads: u32, rows: u32, activation: u32 };
const GluArgs = extern struct { width: i32 };

/// Verifies strict 0-ULP GPU memcmp exactness + A-B-B-A real hardware timing, honoring declarative LaunchSpec.
pub fn verifyAndBenchOpen(
    device: mtl.Device,
    queue: mtl.Queue,
    key: ok.OpenKey,
    exact_ref: mtl.Pipeline,
    bench_base: mtl.Pipeline,
    base_launch: ok.LaunchSpec,
    cand: mtl.Pipeline,
    cand_launch: ok.LaunchSpec,
) !ok.OpenEvalOutcome {
    return switch (key.kind) {
        .norm_xs, .norm_input, .mlp_xs, .xsum => verifyQ27Helper(device, queue, key, exact_ref, bench_base, base_launch, cand, cand_launch),
        .gdn_post => verifyGdnPost(device, queue, key, exact_ref, bench_base, base_launch, cand, cand_launch),
        .attn_norm => verifyAttnNorm(device, queue, key, exact_ref, bench_base, base_launch, cand, cand_launch),
        .attn_rope => verifyAttnRope(device, queue, key, exact_ref, bench_base, base_launch, cand, cand_launch),
        .attn_gate => verifyAttnGate(device, queue, key, exact_ref, bench_base, base_launch, cand, cand_launch),
        .moe_glu => verifyMoeGlu(device, queue, key, exact_ref, bench_base, base_launch, cand, cand_launch),
        .day0_add_norm => day0.verifyDay0AddNorm(device, queue, key, exact_ref, bench_base, base_launch, cand, cand_launch),
        .day0_silu_mul => day0.verifyDay0SiluMul(device, queue, key, exact_ref, bench_base, base_launch, cand, cand_launch),
        .day0_gemv => day0.verifyDay0Gemv(device, queue, key, exact_ref, bench_base, base_launch, cand, cand_launch),
        .day0_gate_up => day0.verifyDay0GateUp(device, queue, key, exact_ref, bench_base, base_launch, cand, cand_launch),
        .day0_gemm => day0.verifyDay0Gemm(device, queue, key, exact_ref, bench_base, base_launch, cand, cand_launch),
        .day0_qmv => day0.verifyDay0Qmv(device, queue, key, exact_ref, bench_base, base_launch, cand, cand_launch),
        .day0_qmm => day0.verifyDay0Qmm(device, queue, key, exact_ref, bench_base, base_launch, cand, cand_launch),
        .day0_qmv_gate_up => day0.verifyDay0QmvGateUp(device, queue, key, exact_ref, bench_base, base_launch, cand, cand_launch),
        .day0_gemm_gate_up => day0.verifyDay0GemmGateUp(device, queue, key, exact_ref, bench_base, base_launch, cand, cand_launch),
        .day0_gqa_prefill => day0.verifyDay0GqaPrefill(device, queue, key, exact_ref, bench_base, base_launch, cand, cand_launch),
        .day0_moe_bf16 => day0.verifyDay0MoeBf16(device, queue, key, exact_ref, bench_base, base_launch, cand, cand_launch),
    };
}

fn verifyQ27Helper(
    device: mtl.Device,
    queue: mtl.Queue,
    key: ok.OpenKey,
    exact_ref: mtl.Pipeline,
    bench_base: mtl.Pipeline,
    base_launch: ok.LaunchSpec,
    cand: mtl.Pipeline,
    cand_launch: ok.LaunchSpec,
) !ok.OpenEvalOutcome {
    const rows: u32 = 1;
    const mp: u32 = 16;
    const width: usize = if (key.kind == .mlp_xs) key.n else key.k;
    if (width == 0 or width % 64 != 0) return error.BadOpenWidth;
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const in_elems: usize = if (key.kind == .mlp_xs) @as(usize, mp) * 2 * width else @as(usize, mp) * width;
    const in_a = try device.buffer(in_elems * 2, opts);
    defer in_a.deinit();
    const in_b = try device.buffer(@as(usize, mp) * width * 2, opts);
    defer in_b.deinit();
    const wt = try device.buffer(width * 2, opts);
    defer wt.deinit();
    const eps_buf = try device.buffer(4, opts);
    defer eps_buf.deinit();
    const dims_buf = try device.buffer(8, opts);
    defer dims_buf.deinit();
    fillBf16(in_a.contents()[0 .. in_elems * 2], 0x1357_9bdf);
    fillBf16(in_b.contents()[0 .. @as(usize, mp) * width * 2], 0x2468_ace1);
    fillBf16(wt.contents()[0 .. width * 2], 0x9e37_79b9);
    @as(*f32, @ptrCast(@alignCast(eps_buf.contents()))).* = 1e-6;
    const dims_ptr: [*]i32 = @ptrCast(@alignCast(dims_buf.contents()));
    dims_ptr[0] = @intCast(rows);
    dims_ptr[1] = @intCast(mp);

    const out_bytes = @as(usize, mp) * width * 2;
    const xs_bytes = (width / 64) * @as(usize, mp) * 4;
    const ro1 = try device.buffer(out_bytes, opts);
    defer ro1.deinit();
    const ro2 = try device.buffer(out_bytes, opts);
    defer ro2.deinit();
    const rxs = try device.buffer(xs_bytes, opts);
    defer rxs.deinit();
    const co1 = try device.buffer(out_bytes, opts);
    defer co1.deinit();
    const co2 = try device.buffer(out_bytes, opts);
    defer co2.deinit();
    const cxs = try device.buffer(xs_bytes, opts);
    defer cxs.deinit();
    @memset(ro1.contents()[0..out_bytes], 0x5a);
    @memset(ro2.contents()[0..out_bytes], 0x5a);
    @memset(rxs.contents()[0..xs_bytes], 0x5a);
    @memset(co1.contents()[0..out_bytes], 0xa5);
    @memset(co2.contents()[0..out_bytes], 0xa5);
    @memset(cxs.contents()[0..xs_bytes], 0xa5);

    const Runner = struct {
        queue: mtl.Queue,
        key: ok.OpenKey,
        in_a: mtl.Buffer,
        in_b: mtl.Buffer,
        wt: mtl.Buffer,
        eps: mtl.Buffer,
        dims: mtl.Buffer,
        rows: u32,
        mp: u32,
        fn run(s: @This(), pipe: mtl.Pipeline, l: ok.LaunchSpec, o1: mtl.Buffer, o2: mtl.Buffer, xs: mtl.Buffer, reps: usize) !f64 {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = s.queue.commandBuffer();
            const e = cb.compute(.serial);
            e.setPipeline(pipe);
            if (l.tgem_bytes > 0) e.setThreadgroupMemory(l.tgem_bytes, 0);
            const dis_rows: u32 = if (s.key.xs) s.mp else s.rows;
            for (0..reps) |_| switch (s.key.kind) {
                .norm_xs => {
                    bindBufs(e, .{ s.in_a, s.in_b, s.wt, s.eps, s.dims, o1, o2, xs });
                    e.dispatchGroups(mtl.Size.of(1, dis_rows, 1), l.resolveTg(s.key.k / 16, 1, 1));
                },
                .norm_input => {
                    bindBufs(e, .{ s.in_a, s.wt, s.eps, s.dims, o1, xs });
                    e.dispatchGroups(mtl.Size.of(1, dis_rows, 1), l.resolveTg(s.key.k / 16, 1, 1));
                },
                .mlp_xs => {
                    e.setBuffer(s.in_a, 0, 0);
                    e.setBuffer(s.in_a, @as(usize, s.key.n) * 2, 1);
                    e.setBuffer(s.dims, 0, 2);
                    e.setBuffer(o1, 0, 3);
                    e.setBuffer(xs, 0, 4);
                    e.dispatchGroups(mtl.Size.of(s.key.n / 64, dis_rows, 1), l.resolveTg(64, 1, 1));
                },
                .xsum => {
                    bindBufs(e, .{ s.in_a, s.dims, xs });
                    e.dispatchThreads(mtl.Size.of(s.key.k / 64, s.mp, 1), l.resolveTg(@min(s.key.k / 64, 256), 1, 1));
                },
                else => unreachable,
            };
            return finishTimed(cb, e, reps);
        }
    };
    const r: Runner = .{ .queue = queue, .key = key, .in_a = in_a, .in_b = in_b, .wt = wt, .eps = eps_buf, .dims = dims_buf, .rows = rows, .mp = mp };
    _ = try r.run(exact_ref, .{}, ro1, ro2, rxs, 1);
    _ = try r.run(cand, cand_launch, co1, co2, cxs, 1);

    const o1_len = @as(usize, rows) * width * 2;
    const eq1 = if (key.kind == .xsum) true else std.mem.eql(u8, ro1.contents()[0..o1_len], co1.contents()[0..o1_len]);
    const eq2 = if (key.kind == .norm_xs) std.mem.eql(u8, ro2.contents()[0..o1_len], co2.contents()[0..o1_len]) else true;
    const eq_xs = if (key.xs or key.kind == .xsum) std.mem.eql(u8, rxs.contents()[0..xs_bytes], cxs.contents()[0..xs_bytes]) else true;
    if (!(eq1 and eq2 and eq_xs)) {
        const e1 = if (!eq1) maxDiffBf16(ro1.contents()[0..o1_len], co1.contents()[0..o1_len]) else 0;
        const e2 = if (!eq2) maxDiffBf16(ro2.contents()[0..o1_len], co2.contents()[0..o1_len]) else 0;
        const e3 = if (!eq_xs) maxDiffF32(rxs.contents()[0..xs_bytes], cxs.contents()[0..xs_bytes]) else 0;
        return .{ .passed_exact = false, .bit_exact = false, .max_abs_err = @max(e1, @max(e2, e3)) };
    }
    return abbaOpen(r, exact_ref, bench_base, base_launch, cand, cand_launch, ro1, ro2, rxs, co1, co2, cxs);
}

fn verifyGdnPost(
    device: mtl.Device,
    queue: mtl.Queue,
    key: ok.OpenKey,
    exact_ref: mtl.Pipeline,
    bench_base: mtl.Pipeline,
    base_launch: ok.LaunchSpec,
    cand: mtl.Pipeline,
    cand_launch: ok.LaunchSpec,
) !ok.OpenEvalOutcome {
    const dv: u32 = if (key.k >= 32) key.k else 128;
    const nv: u32 = if (key.n > 0) key.n else 48;
    const rows: u32 = 1;
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const act_bytes = @as(usize, rows) * nv * dv * 2;
    const rec = try device.buffer(act_bytes, opts);
    defer rec.deinit();
    const gate = try device.buffer(act_bytes, opts);
    defer gate.deinit();
    const norm = try device.buffer(@as(usize, dv) * 2, opts);
    defer norm.deinit();
    const r_out = try device.buffer(act_bytes, opts);
    defer r_out.deinit();
    const c_out = try device.buffer(act_bytes, opts);
    defer c_out.deinit();
    fillBf16(rec.contents()[0..act_bytes], 0x3141_5926);
    fillBf16(gate.contents()[0..act_bytes], 0x2718_2818);
    fillBf16(norm.contents()[0 .. @as(usize, dv) * 2], 0x1618_0339);
    const params: TfDeltaParams = .{ .rows = rows, .nk = 16, .nv = nv, .dk = dv, .dv = dv, .taps = 4, .slots = 1, .weight_flags = 0, .eps = 1e-6, .zba_stride = 0, .advance = 1 };

    const Runner = struct {
        queue: mtl.Queue,
        rec: mtl.Buffer,
        gate: mtl.Buffer,
        norm: mtl.Buffer,
        params: TfDeltaParams,
        fn run(s: @This(), pipe: mtl.Pipeline, l: ok.LaunchSpec, out: mtl.Buffer, _: mtl.Buffer, _: mtl.Buffer, reps: usize) !f64 {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = s.queue.commandBuffer();
            const e = cb.compute(.serial);
            e.setPipeline(pipe);
            if (l.tgem_bytes > 0) e.setThreadgroupMemory(l.tgem_bytes, 0);
            for (0..reps) |_| {
                e.setBuffer(s.rec, 0, 0);
                e.setBuffer(s.gate, 0, 1);
                e.setBuffer(s.norm, 0, 2);
                e.setValue(s.params, 3);
                e.setBuffer(out, 0, 4);
                e.dispatchGroups(mtl.Size.of(1, s.params.nv, s.params.rows), l.resolveTg(32, 1, 1));
            }
            return finishTimed(cb, e, reps);
        }
    };
    const r: Runner = .{ .queue = queue, .rec = rec, .gate = gate, .norm = norm, .params = params };
    return verifySingleOut(r, exact_ref, bench_base, base_launch, cand, cand_launch, r_out, c_out, act_bytes);
}

fn verifyAttnNorm(
    device: mtl.Device,
    queue: mtl.Queue,
    key: ok.OpenKey,
    exact_ref: mtl.Pipeline,
    bench_base: mtl.Pipeline,
    base_launch: ok.LaunchSpec,
    cand: mtl.Pipeline,
    cand_launch: ok.LaunchSpec,
) !ok.OpenEvalOutcome {
    const dim: u32 = if (key.k >= 32) key.k else 256;
    const heads: u32 = if (key.n > 0) key.n else 24;
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const in_bytes = @as(usize, heads) * dim * 2;
    const x_buf = try device.buffer(in_bytes, opts);
    defer x_buf.deinit();
    const w_buf = try device.buffer(@as(usize, dim) * 2, opts);
    defer w_buf.deinit();
    const r_out = try device.buffer(in_bytes, opts);
    defer r_out.deinit();
    const c_out = try device.buffer(in_bytes, opts);
    defer c_out.deinit();
    fillBf16(x_buf.contents()[0..in_bytes], 0x55aa_1234);
    fillBf16(w_buf.contents()[0 .. @as(usize, dim) * 2], 0xaa55_4321);
    const args: HeadArgs = .{ .width = dim, .rows = heads, .stride = dim, .activation = 0, .gain = 0, .eps = 1e-6 };

    const Runner = struct {
        queue: mtl.Queue,
        x: mtl.Buffer,
        w: mtl.Buffer,
        args: HeadArgs,
        fn run(s: @This(), pipe: mtl.Pipeline, l: ok.LaunchSpec, out: mtl.Buffer, _: mtl.Buffer, _: mtl.Buffer, reps: usize) !f64 {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = s.queue.commandBuffer();
            const e = cb.compute(.serial);
            e.setPipeline(pipe);
            if (l.tgem_bytes > 0) e.setThreadgroupMemory(l.tgem_bytes, 0);
            for (0..reps) |_| {
                e.setBuffer(s.x, 0, 0);
                e.setBuffer(s.w, 0, 1);
                e.setValue(s.args, 2);
                e.setBuffer(out, 0, 3);
                e.dispatchGroups(mtl.Size.of(s.args.rows, 1, 1), l.resolveTg(64, 1, 1));
            }
            return finishTimed(cb, e, reps);
        }
    };
    const r: Runner = .{ .queue = queue, .x = x_buf, .w = w_buf, .args = args };
    return verifySingleOut(r, exact_ref, bench_base, base_launch, cand, cand_launch, r_out, c_out, in_bytes);
}

fn verifyAttnRope(
    device: mtl.Device,
    queue: mtl.Queue,
    key: ok.OpenKey,
    exact_ref: mtl.Pipeline,
    bench_base: mtl.Pipeline,
    base_launch: ok.LaunchSpec,
    cand: mtl.Pipeline,
    cand_launch: ok.LaunchSpec,
) !ok.OpenEvalOutcome {
    const dim: u32 = if (key.k >= 32) key.k else 256;
    const heads: u32 = if (key.n > 0) key.n else 24;
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const bytes = @as(usize, heads) * dim * 2;
    const x_buf = try device.buffer(bytes, opts);
    defer x_buf.deinit();
    const pos_buf = try device.buffer(16, opts);
    defer pos_buf.deinit();
    const r_out = try device.buffer(bytes, opts);
    defer r_out.deinit();
    const c_out = try device.buffer(bytes, opts);
    defer c_out.deinit();
    fillBf16(x_buf.contents()[0..bytes], 0x7777_8888);
    @as(*i32, @ptrCast(@alignCast(pos_buf.contents()))).* = 37;
    const args: RopeArgs = .{ .width = dim, .heads = heads, .rows = 1, .rotary = dim / 4, .activation = 0, .theta = 10_000_000.0, .h_end = 0, .w_end = 0, .plane = 1 };

    const Runner = struct {
        queue: mtl.Queue,
        x: mtl.Buffer,
        pos: mtl.Buffer,
        args: RopeArgs,
        fn run(s: @This(), pipe: mtl.Pipeline, l: ok.LaunchSpec, out: mtl.Buffer, _: mtl.Buffer, _: mtl.Buffer, reps: usize) !f64 {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = s.queue.commandBuffer();
            const e = cb.compute(.serial);
            e.setPipeline(pipe);
            if (l.tgem_bytes > 0) e.setThreadgroupMemory(l.tgem_bytes, 0);
            for (0..reps) |_| {
                e.setBuffer(s.x, 0, 0);
                e.setBuffer(s.pos, 0, 1);
                e.setValue(s.args, 2);
                e.setBuffer(out, 0, 3);
                e.dispatchThreads(mtl.Size.of(s.args.width, s.args.heads, s.args.rows), l.resolveTg(32, 1, 1));
            }
            return finishTimed(cb, e, reps);
        }
    };
    const r: Runner = .{ .queue = queue, .x = x_buf, .pos = pos_buf, .args = args };
    return verifySingleOut(r, exact_ref, bench_base, base_launch, cand, cand_launch, r_out, c_out, bytes);
}

fn verifyAttnGate(
    device: mtl.Device,
    queue: mtl.Queue,
    key: ok.OpenKey,
    exact_ref: mtl.Pipeline,
    bench_base: mtl.Pipeline,
    base_launch: ok.LaunchSpec,
    cand: mtl.Pipeline,
    cand_launch: ok.LaunchSpec,
) !ok.OpenEvalOutcome {
    const dim: u32 = if (key.k >= 32) key.k else 256;
    const heads: u32 = if (key.n > 0) key.n else 24;
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const bytes = @as(usize, heads) * dim * 2;
    const o_buf = try device.buffer(bytes, opts);
    defer o_buf.deinit();
    const qg_buf = try device.buffer(bytes * 2, opts);
    defer qg_buf.deinit();
    const r_out = try device.buffer(bytes, opts);
    defer r_out.deinit();
    const c_out = try device.buffer(bytes, opts);
    defer c_out.deinit();
    fillBf16(o_buf.contents()[0..bytes], 0x1111_2222);
    fillBf16(qg_buf.contents()[0 .. bytes * 2], 0x3333_4444);
    const args: GateArgs = .{ .width = dim, .heads = heads, .rows = 1, .activation = 0 };

    const Runner = struct {
        queue: mtl.Queue,
        o: mtl.Buffer,
        qg: mtl.Buffer,
        args: GateArgs,
        fn run(s: @This(), pipe: mtl.Pipeline, l: ok.LaunchSpec, out: mtl.Buffer, _: mtl.Buffer, _: mtl.Buffer, reps: usize) !f64 {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = s.queue.commandBuffer();
            const e = cb.compute(.serial);
            e.setPipeline(pipe);
            if (l.tgem_bytes > 0) e.setThreadgroupMemory(l.tgem_bytes, 0);
            for (0..reps) |_| {
                e.setBuffer(s.o, 0, 0);
                e.setBuffer(s.qg, 0, 1);
                e.setValue(s.args, 2);
                e.setBuffer(out, 0, 3);
                e.dispatchThreads(mtl.Size.of(s.args.width, s.args.heads, s.args.rows), l.resolveTg(32, 1, 1));
            }
            return finishTimed(cb, e, reps);
        }
    };
    const r: Runner = .{ .queue = queue, .o = o_buf, .qg = qg_buf, .args = args };
    return verifySingleOut(r, exact_ref, bench_base, base_launch, cand, cand_launch, r_out, c_out, bytes);
}

fn verifyMoeGlu(
    device: mtl.Device,
    queue: mtl.Queue,
    key: ok.OpenKey,
    exact_ref: mtl.Pipeline,
    bench_base: mtl.Pipeline,
    base_launch: ok.LaunchSpec,
    cand: mtl.Pipeline,
    cand_launch: ok.LaunchSpec,
) !ok.OpenEvalOutcome {
    const width: u32 = if (key.k >= 64) key.k else 1024;
    const slots: u32 = if (key.n > 0) key.n else 9; // the dispatch's own slot count, which its key carries
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const bytes = @as(usize, slots) * width * 2;
    const g_buf = try device.buffer(bytes, opts);
    defer g_buf.deinit();
    const u_buf = try device.buffer(bytes, opts);
    defer u_buf.deinit();
    const r_out = try device.buffer(bytes, opts);
    defer r_out.deinit();
    const c_out = try device.buffer(bytes, opts);
    defer c_out.deinit();
    fillBf16(g_buf.contents()[0..bytes], 0xaaaa_1111);
    fillBf16(u_buf.contents()[0..bytes], 0xbbbb_2222);
    const args: GluArgs = .{ .width = @intCast(width) };

    const Runner = struct {
        queue: mtl.Queue,
        g: mtl.Buffer,
        u: mtl.Buffer,
        args: GluArgs,
        slots: u32,
        fn run(s: @This(), pipe: mtl.Pipeline, l: ok.LaunchSpec, out: mtl.Buffer, _: mtl.Buffer, _: mtl.Buffer, reps: usize) !f64 {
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
                e.setValue(s.args, 3);
                e.dispatchThreads(mtl.Size.of(@intCast(s.args.width), s.slots, 1), l.resolveTg(256, 1, 1));
            }
            return finishTimed(cb, e, reps);
        }
    };
    const r: Runner = .{ .queue = queue, .g = g_buf, .u = u_buf, .args = args, .slots = slots };
    return verifySingleOut(r, exact_ref, bench_base, base_launch, cand, cand_launch, r_out, c_out, bytes);
}

pub fn verifySingleOut(
    runner: anytype,
    exact_ref: mtl.Pipeline,
    bench_base: mtl.Pipeline,
    base_launch: ok.LaunchSpec,
    cand: mtl.Pipeline,
    cand_launch: ok.LaunchSpec,
    r_out: mtl.Buffer,
    c_out: mtl.Buffer,
    out_bytes: usize,
) !ok.OpenEvalOutcome {
    @memset(r_out.contents()[0..out_bytes], 0x5a);
    @memset(c_out.contents()[0..out_bytes], 0xa5);
    _ = try runner.run(exact_ref, .{}, r_out, r_out, r_out, 1);
    _ = try runner.run(cand, cand_launch, c_out, c_out, c_out, 1);
    if (!std.mem.eql(u8, r_out.contents()[0..out_bytes], c_out.contents()[0..out_bytes])) {
        return .{ .passed_exact = false, .bit_exact = false, .max_abs_err = maxDiffBf16(r_out.contents()[0..out_bytes], c_out.contents()[0..out_bytes]) };
    }
    return abbaOpen(runner, exact_ref, bench_base, base_launch, cand, cand_launch, r_out, r_out, r_out, c_out, c_out, c_out);
}

pub fn abbaOpen(
    runner: anytype,
    exact_ref: mtl.Pipeline,
    bench_base: mtl.Pipeline,
    base_launch: ok.LaunchSpec,
    cand: mtl.Pipeline,
    cand_launch: ok.LaunchSpec,
    ro1: mtl.Buffer,
    ro2: mtl.Buffer,
    rxs: mtl.Buffer,
    co1: mtl.Buffer,
    co2: mtl.Buffer,
    cxs: mtl.Buffer,
) !ok.OpenEvalOutcome {
    const warm = try runner.run(bench_base, base_launch, ro1, ro2, rxs, 16);
    const reps: usize = if (warm > 0 and warm < 0.005) @min(@as(usize, 512), @max(@as(usize, 16), @as(usize, @intFromFloat(@ceil(0.005 / warm * 16.0))))) else 16;
    _ = try runner.run(bench_base, base_launch, ro1, ro2, rxs, reps);
    _ = try runner.run(cand, cand_launch, co1, co2, cxs, reps);
    var a_s: [4]f64 = undefined;
    var b_s: [4]f64 = undefined;
    for (0..2) |rd| {
        a_s[rd * 2] = try runner.run(bench_base, base_launch, ro1, ro2, rxs, reps);
        b_s[rd * 2] = try runner.run(cand, cand_launch, co1, co2, cxs, reps);
        b_s[rd * 2 + 1] = try runner.run(cand, cand_launch, co1, co2, cxs, reps);
        a_s[rd * 2 + 1] = try runner.run(bench_base, base_launch, ro1, ro2, rxs, reps);
    }
    var wins: usize = 0;
    for (0..4) |i| if (b_s[i] < a_s[i]) {
        wins += 1;
    };
    const base_us = median4(a_s) * 1e6;
    const cand_us = median4(b_s) * 1e6;
    const raw_gain = if (base_us > 0) (base_us - cand_us) / base_us * 100.0 else 0;
    return .{
        .passed_exact = true,
        .bit_exact = true,
        .baseline_us = base_us,
        .candidate_us = cand_us,
        .gain_pct = if (wins >= 3) raw_gain else @min(raw_gain, 0),
        .base_tgem = @intCast(exact_ref.staticThreadgroupBytes()),
        .cand_tgem = @intCast(cand.staticThreadgroupBytes() + cand_launch.tgem_bytes),
        .base_occ = @intCast(exact_ref.maxThreads()),
        .cand_occ = @intCast(cand.maxThreads()),
    };
}

pub fn finishTimed(cb: mtl.CommandBuffer, e: mtl.ComputeEncoder, reps: usize) !f64 {
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.MyelinGpuFailure;
    return cb.gpuSeconds() / @as(f64, @floatFromInt(reps));
}

fn bindBufs(e: mtl.ComputeEncoder, bufs: anytype) void {
    inline for (bufs, 0..) |b, i| e.setBuffer(b, 0, i);
}

pub fn fillBf16(bytes: []u8, seed: u64) void {
    const vals: []u16 = @alignCast(std.mem.bytesAsSlice(u16, bytes));
    var s = seed;
    for (vals) |*v| {
        v.* = @import("exact.zig").wideBf16(&s); // exponents 2^-12 to 2^12, so order changes show
    }
}

pub fn maxDiffBf16(a_bytes: []const u8, b_bytes: []const u8) f32 {
    const a: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, a_bytes));
    const b: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, b_bytes));
    var worst: f32 = 0;
    for (a, b) |xu, yu| {
        const x: f32 = @bitCast(@as(u32, xu) << 16);
        const y: f32 = @bitCast(@as(u32, yu) << 16);
        if (!std.math.isFinite(x) or !std.math.isFinite(y)) return std.math.inf(f32);
        worst = @max(worst, @abs(x - y));
    }
    return worst;
}

fn maxDiffF32(a_bytes: []const u8, b_bytes: []const u8) f32 {
    const a: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, a_bytes));
    const b: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, b_bytes));
    var worst: f32 = 0;
    for (a, b) |x, y| {
        if (!std.math.isFinite(x) or !std.math.isFinite(y)) return std.math.inf(f32);
        worst = @max(worst, @abs(x - y));
    }
    return worst;
}

fn median4(v: [4]f64) f64 {
    var s = v;
    std.mem.sort(f64, &s, {}, std.sort.asc(f64));
    return 0.5 * (s[1] + s[2]);
}
