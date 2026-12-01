//! Live Metal 4 Op-Fusion Megakernel Synthesizer & 0-ULP Block-Oracle GPU Verifier.
const std = @import("std");
const mtl = @import("metal");
const pol = @import("policy.zig");
const rc = @import("receipts.zig");
const Allocator = std.mem.Allocator;

pub const FusionPass = enum(u8) {
    fuse_add_norm_xs = 0,
    fuse_silu_mul_xs = 1,

    pub fn fromName(s: []const u8) ?FusionPass {
        if (std.mem.eql(u8, s, "fuse_add_norm_xs")) return .fuse_add_norm_xs;
        if (std.mem.eql(u8, s, "fuse_silu_mul_xs")) return .fuse_silu_mul_xs;
        return null;
    }
};

pub const FusionProof = struct {
    ok: bool = false,
    pass_id: []const u8 = "",
    width: u32 = 0,
    compile_ms: f64 = 0,
    oracle_dispatches: u32 = 0,
    fused_dispatches: u32 = 1,
    oracle_us: f64 = 0,
    fused_us: f64 = 0,
    gain_pct: f64 = 0,
    bit_exact: bool = false,
    max_abs_err: f32 = 0,
    oracle_tgem: u32 = 0,
    fused_tgem: u32 = 0,
    fused_occ: u32 = 0,
    code_sha256: [64]u8 = @splat('0'),
    tx_id: u64 = 0,
    source_owned: ?[]u8 = null,
    note_buf: [160]u8 = @splat(0),
    note_len: u8 = 0,

    pub fn deinit(p: *FusionProof, gpa: Allocator) void {
        if (p.source_owned) |s| gpa.free(s);
        p.source_owned = null;
    }

    pub fn setNote(p: *FusionProof, s: []const u8) void {
        pol.copyTrunc(&p.note_buf, &p.note_len, s);
    }
};

/// Synthesizes unfused Day-0 Block Oracle vs Fused Megakernel Metal 4 and verifies 0-ULP + A-B-B-A GPU gain.
pub fn runFusionProof(gpa: Allocator, io: std.Io, device: mtl.Device, queue: mtl.Queue, pass: FusionPass, width: u32) !FusionProof {
    return switch (pass) {
        .fuse_add_norm_xs => verifyAddNormXs(gpa, io, device, queue, if (width >= 64 and width % 64 == 0) width else 5120),
        .fuse_silu_mul_xs => verifySiluMulXs(gpa, io, device, queue, if (width >= 64 and width % 64 == 0) width else 17408),
    };
}

fn verifyAddNormXs(gpa: Allocator, io: std.Io, device: mtl.Device, queue: mtl.Queue, k_width: u32) !FusionProof {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var out: FusionProof = .{ .pass_id = "fuse_add_norm_xs", .width = k_width, .oracle_dispatches = 3, .fused_dispatches = 1 };

    const t0 = std.Io.Clock.awake.now(io).toNanoseconds();
    const oracle_src = try std.fmt.allocPrint(gpa, oracle_add_norm_tmpl, .{k_width});
    defer gpa.free(oracle_src);
    const fused_src = try std.fmt.allocPrint(gpa, fused_add_norm_tmpl, .{k_width});
    errdefer gpa.free(fused_src);

    const o_lib = try mtl.Library.fromSource(device, oracle_src, mtl.CompileOptions.mlx());
    defer o_lib.deinit();
    const p_add = try mtl.Pipeline.init(device, o_lib, "oracle_add", false);
    defer p_add.deinit();
    const p_norm = try mtl.Pipeline.init(device, o_lib, "oracle_rms_norm", false);
    defer p_norm.deinit();
    const p_xs = try mtl.Pipeline.init(device, o_lib, "oracle_xsum", false);
    defer p_xs.deinit();

    const f_lib = try mtl.Library.fromSource(device, fused_src, mtl.CompileOptions.mlx());
    defer f_lib.deinit();
    const p_fused = try mtl.Pipeline.init(device, f_lib, "myelin_fused_add_norm_xs", false);
    defer p_fused.deinit();

    out.compile_ms = @as(f64, @floatFromInt(@max(0, std.Io.Clock.awake.now(io).toNanoseconds() - t0))) / 1e6;
    out.code_sha256 = rc.sha256Hex(fused_src);
    out.oracle_tgem = @intCast(p_norm.staticThreadgroupBytes());
    out.fused_tgem = @intCast(p_fused.staticThreadgroupBytes());
    out.fused_occ = @intCast(p_fused.maxThreads());

    const rows: u32 = 1;
    const mp: u32 = 16;
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const act_bytes = @as(usize, mp) * k_width * 2;
    const xs_bytes = (k_width / 64) * @as(usize, mp) * 4;
    const h_buf = try device.buffer(act_bytes, opts);
    defer h_buf.deinit();
    const r_buf = try device.buffer(act_bytes, opts);
    defer r_buf.deinit();
    const w_buf = try device.buffer(@as(usize, k_width) * 2, opts);
    defer w_buf.deinit();
    const eps_buf = try device.buffer(4, opts);
    defer eps_buf.deinit();
    const dims_buf = try device.buffer(8, opts);
    defer dims_buf.deinit();
    const o_ho = try device.buffer(act_bytes, opts);
    defer o_ho.deinit();
    const o_xo = try device.buffer(act_bytes, opts);
    defer o_xo.deinit();
    const o_xs = try device.buffer(xs_bytes, opts);
    defer o_xs.deinit();
    const f_ho = try device.buffer(act_bytes, opts);
    defer f_ho.deinit();
    const f_xo = try device.buffer(act_bytes, opts);
    defer f_xo.deinit();
    const f_xs = try device.buffer(xs_bytes, opts);
    defer f_xs.deinit();

    fillBf16(h_buf.contents()[0..act_bytes], 0x1020_3040);
    fillBf16(r_buf.contents()[0..act_bytes], 0x5060_7080);
    fillBf16(w_buf.contents()[0 .. @as(usize, k_width) * 2], 0x90a0_b0c0);
    @as(*f32, @ptrCast(@alignCast(eps_buf.contents()))).* = 1e-6;
    const dp: [*]i32 = @ptrCast(@alignCast(dims_buf.contents()));
    dp[0] = @intCast(rows);
    dp[1] = @intCast(mp);

    _ = try runOracleAddNorm(queue, p_add, p_norm, p_xs, h_buf, r_buf, w_buf, eps_buf, dims_buf, o_ho, o_xo, o_xs, k_width, rows, mp, 1);
    _ = try runFusedAddNorm(queue, p_fused, h_buf, r_buf, w_buf, eps_buf, dims_buf, f_ho, f_xo, f_xs, k_width, mp, 1);

    const row_bytes = @as(usize, rows) * k_width * 2;
    const eq = std.mem.eql(u8, o_ho.contents()[0..row_bytes], f_ho.contents()[0..row_bytes]) and
        std.mem.eql(u8, o_xo.contents()[0..row_bytes], f_xo.contents()[0..row_bytes]) and
        std.mem.eql(u8, o_xs.contents()[0..xs_bytes], f_xs.contents()[0..xs_bytes]);
    out.bit_exact = eq;
    if (!eq) {
        out.setNote("Fused add+norm+xs diverged from Day-0 Block Oracle");
        gpa.free(fused_src);
        return out;
    }

    const reps: usize = 128;
    _ = try runOracleAddNorm(queue, p_add, p_norm, p_xs, h_buf, r_buf, w_buf, eps_buf, dims_buf, o_ho, o_xo, o_xs, k_width, rows, mp, reps);
    _ = try runFusedAddNorm(queue, p_fused, h_buf, r_buf, w_buf, eps_buf, dims_buf, f_ho, f_xo, f_xs, k_width, mp, reps);
    var a_s: [4]f64 = undefined;
    var b_s: [4]f64 = undefined;
    for (0..2) |rd| {
        a_s[rd * 2] = try runOracleAddNorm(queue, p_add, p_norm, p_xs, h_buf, r_buf, w_buf, eps_buf, dims_buf, o_ho, o_xo, o_xs, k_width, rows, mp, reps);
        b_s[rd * 2] = try runFusedAddNorm(queue, p_fused, h_buf, r_buf, w_buf, eps_buf, dims_buf, f_ho, f_xo, f_xs, k_width, mp, reps);
        b_s[rd * 2 + 1] = try runFusedAddNorm(queue, p_fused, h_buf, r_buf, w_buf, eps_buf, dims_buf, f_ho, f_xo, f_xs, k_width, mp, reps);
        a_s[rd * 2 + 1] = try runOracleAddNorm(queue, p_add, p_norm, p_xs, h_buf, r_buf, w_buf, eps_buf, dims_buf, o_ho, o_xo, o_xs, k_width, rows, mp, reps);
    }
    out.oracle_us = median4(a_s) * 1e6;
    out.fused_us = median4(b_s) * 1e6;
    out.gain_pct = if (out.oracle_us > 0) (out.oracle_us - out.fused_us) / out.oracle_us * 100.0 else 0;
    out.ok = true;
    out.source_owned = fused_src;
    var nb: [160]u8 = undefined;
    out.setNote(std.fmt.bufPrint(&nb, "Verified 3-op -> 1-op fused add+norm+xs vs Day-0 oracle ({d:.2} -> {d:.2} us, {s}{d:.1}%, 0-ULP)", .{ out.oracle_us, out.fused_us, if (out.gain_pct >= 0) "+" else "", out.gain_pct }) catch "Verified fused add+norm+xs");
    return out;
}

fn verifySiluMulXs(gpa: Allocator, io: std.Io, device: mtl.Device, queue: mtl.Queue, n_width: u32) !FusionProof {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var out: FusionProof = .{ .pass_id = "fuse_silu_mul_xs", .width = n_width, .oracle_dispatches = 2, .fused_dispatches = 1 };

    const t0 = std.Io.Clock.awake.now(io).toNanoseconds();
    const oracle_src = try std.fmt.allocPrint(gpa, oracle_silu_tmpl, .{n_width});
    defer gpa.free(oracle_src);
    const fused_src = try std.fmt.allocPrint(gpa, fused_silu_tmpl, .{n_width});
    errdefer gpa.free(fused_src);

    const o_lib = try mtl.Library.fromSource(device, oracle_src, mtl.CompileOptions.mlx());
    defer o_lib.deinit();
    const p_silu = try mtl.Pipeline.init(device, o_lib, "oracle_silu_mul", false);
    defer p_silu.deinit();
    const p_xs = try mtl.Pipeline.init(device, o_lib, "oracle_silu_xs", false);
    defer p_xs.deinit();

    const f_lib = try mtl.Library.fromSource(device, fused_src, mtl.CompileOptions.mlx());
    defer f_lib.deinit();
    const p_fused = try mtl.Pipeline.init(device, f_lib, "myelin_fused_silu_xs", false);
    defer p_fused.deinit();

    out.compile_ms = @as(f64, @floatFromInt(@max(0, std.Io.Clock.awake.now(io).toNanoseconds() - t0))) / 1e6;
    out.code_sha256 = rc.sha256Hex(fused_src);
    out.oracle_tgem = @intCast(p_silu.staticThreadgroupBytes());
    out.fused_tgem = @intCast(p_fused.staticThreadgroupBytes());
    out.fused_occ = @intCast(p_fused.maxThreads());

    const rows: u32 = 1;
    const mp: u32 = 16;
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const in_bytes = @as(usize, mp) * 2 * n_width * 2;
    const out_bytes = @as(usize, mp) * n_width * 2;
    const xs_bytes = (n_width / 64) * @as(usize, mp) * 4;
    const gu_buf = try device.buffer(in_bytes, opts);
    defer gu_buf.deinit();
    const dims_buf = try device.buffer(8, opts);
    defer dims_buf.deinit();
    const o_h = try device.buffer(out_bytes, opts);
    defer o_h.deinit();
    const o_xs = try device.buffer(xs_bytes, opts);
    defer o_xs.deinit();
    const f_h = try device.buffer(out_bytes, opts);
    defer f_h.deinit();
    const f_xs = try device.buffer(xs_bytes, opts);
    defer f_xs.deinit();

    fillBf16(gu_buf.contents()[0..in_bytes], 0x2244_6688);
    const dp: [*]i32 = @ptrCast(@alignCast(dims_buf.contents()));
    dp[0] = @intCast(rows);
    dp[1] = @intCast(mp);

    _ = try runOracleSilu(queue, p_silu, p_xs, gu_buf, dims_buf, o_h, o_xs, n_width, rows, mp, 1);
    _ = try runFusedSilu(queue, p_fused, gu_buf, dims_buf, f_h, f_xs, n_width, mp, 1);

    const row_bytes = @as(usize, rows) * n_width * 2;
    const eq = std.mem.eql(u8, o_h.contents()[0..row_bytes], f_h.contents()[0..row_bytes]) and
        std.mem.eql(u8, o_xs.contents()[0..xs_bytes], f_xs.contents()[0..xs_bytes]);
    out.bit_exact = eq;
    if (!eq) {
        out.setNote("Fused silu+xs diverged from Day-0 Block Oracle");
        gpa.free(fused_src);
        return out;
    }

    const reps: usize = 128;
    _ = try runOracleSilu(queue, p_silu, p_xs, gu_buf, dims_buf, o_h, o_xs, n_width, rows, mp, reps);
    _ = try runFusedSilu(queue, p_fused, gu_buf, dims_buf, f_h, f_xs, n_width, mp, reps);
    var a_s: [4]f64 = undefined;
    var b_s: [4]f64 = undefined;
    for (0..2) |rd| {
        a_s[rd * 2] = try runOracleSilu(queue, p_silu, p_xs, gu_buf, dims_buf, o_h, o_xs, n_width, rows, mp, reps);
        b_s[rd * 2] = try runFusedSilu(queue, p_fused, gu_buf, dims_buf, f_h, f_xs, n_width, mp, reps);
        b_s[rd * 2 + 1] = try runFusedSilu(queue, p_fused, gu_buf, dims_buf, f_h, f_xs, n_width, mp, reps);
        a_s[rd * 2 + 1] = try runOracleSilu(queue, p_silu, p_xs, gu_buf, dims_buf, o_h, o_xs, n_width, rows, mp, reps);
    }
    out.oracle_us = median4(a_s) * 1e6;
    out.fused_us = median4(b_s) * 1e6;
    out.gain_pct = if (out.oracle_us > 0) (out.oracle_us - out.fused_us) / out.oracle_us * 100.0 else 0;
    out.ok = true;
    out.source_owned = fused_src;
    var nb: [160]u8 = undefined;
    out.setNote(std.fmt.bufPrint(&nb, "Verified 2-op -> 1-op fused SwiGLU+xsum vs Day-0 oracle ({d:.2} -> {d:.2} us, {s}{d:.1}%, 0-ULP)", .{ out.oracle_us, out.fused_us, if (out.gain_pct >= 0) "+" else "", out.gain_pct }) catch "Verified fused SwiGLU+xsum");
    return out;
}

fn runOracleAddNorm(q: mtl.Queue, p_add: mtl.Pipeline, p_norm: mtl.Pipeline, p_xs: mtl.Pipeline, h: mtl.Buffer, r: mtl.Buffer, wt: mtl.Buffer, eps: mtl.Buffer, dims: mtl.Buffer, ho: mtl.Buffer, xo: mtl.Buffer, xs: mtl.Buffer, k: u32, rows: u32, mp: u32, reps: usize) !f64 {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = q.commandBuffer();
    const e = cb.compute(.serial);
    for (0..reps) |_| {
        e.setPipeline(p_add);
        e.setBuffer(h, 0, 0);
        e.setBuffer(r, 0, 1);
        e.setBuffer(ho, 0, 2);
        e.dispatchThreads(mtl.Size.of(k, rows, 1), mtl.Size.of(256, 1, 1));
        e.setPipeline(p_norm);
        e.setBuffer(ho, 0, 0);
        e.setBuffer(wt, 0, 1);
        e.setBuffer(eps, 0, 2);
        e.setBuffer(xo, 0, 3);
        e.dispatchGroups(mtl.Size.of(1, rows, 1), mtl.Size.of(k / 16, 1, 1));
        e.setPipeline(p_xs);
        e.setBuffer(xo, 0, 0);
        e.setBuffer(dims, 0, 1);
        e.setBuffer(xs, 0, 2);
        e.dispatchThreads(mtl.Size.of(k / 64, mp, 1), mtl.Size.of(@min(k / 64, 256), 1, 1));
    }
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.MyelinGpuFailure;
    return cb.gpuSeconds() / @as(f64, @floatFromInt(reps));
}

fn runFusedAddNorm(q: mtl.Queue, p: mtl.Pipeline, h: mtl.Buffer, r: mtl.Buffer, wt: mtl.Buffer, eps: mtl.Buffer, dims: mtl.Buffer, ho: mtl.Buffer, xo: mtl.Buffer, xs: mtl.Buffer, k: u32, mp: u32, reps: usize) !f64 {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = q.commandBuffer();
    const e = cb.compute(.serial);
    e.setPipeline(p);
    for (0..reps) |_| {
        e.setBuffer(h, 0, 0);
        e.setBuffer(r, 0, 1);
        e.setBuffer(wt, 0, 2);
        e.setBuffer(eps, 0, 3);
        e.setBuffer(dims, 0, 4);
        e.setBuffer(ho, 0, 5);
        e.setBuffer(xo, 0, 6);
        e.setBuffer(xs, 0, 7);
        e.dispatchGroups(mtl.Size.of(1, mp, 1), mtl.Size.of(k / 16, 1, 1));
    }
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.MyelinGpuFailure;
    return cb.gpuSeconds() / @as(f64, @floatFromInt(reps));
}

fn runOracleSilu(q: mtl.Queue, p_silu: mtl.Pipeline, p_xs: mtl.Pipeline, gu: mtl.Buffer, dims: mtl.Buffer, hout: mtl.Buffer, xs: mtl.Buffer, n: u32, rows: u32, mp: u32, reps: usize) !f64 {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = q.commandBuffer();
    const e = cb.compute(.serial);
    for (0..reps) |_| {
        e.setPipeline(p_silu);
        e.setBuffer(gu, 0, 0);
        e.setBuffer(gu, @as(usize, n) * 2, 1);
        e.setBuffer(hout, 0, 2);
        e.dispatchThreads(mtl.Size.of(n, rows, 1), mtl.Size.of(256, 1, 1));
        e.setPipeline(p_xs);
        e.setBuffer(hout, 0, 0);
        e.setBuffer(dims, 0, 1);
        e.setBuffer(xs, 0, 2);
        e.dispatchThreads(mtl.Size.of(n / 64, mp, 1), mtl.Size.of(@min(n / 64, 256), 1, 1));
    }
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.MyelinGpuFailure;
    return cb.gpuSeconds() / @as(f64, @floatFromInt(reps));
}

fn runFusedSilu(q: mtl.Queue, p: mtl.Pipeline, gu: mtl.Buffer, dims: mtl.Buffer, hout: mtl.Buffer, xs: mtl.Buffer, n: u32, mp: u32, reps: usize) !f64 {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = q.commandBuffer();
    const e = cb.compute(.serial);
    e.setPipeline(p);
    for (0..reps) |_| {
        e.setBuffer(gu, 0, 0);
        e.setBuffer(gu, @as(usize, n) * 2, 1);
        e.setBuffer(dims, 0, 2);
        e.setBuffer(hout, 0, 3);
        e.setBuffer(xs, 0, 4);
        e.dispatchThreads(mtl.Size.of(n / 64, mp, 1), mtl.Size.of(@min(n / 64, 256), 1, 1));
    }
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.MyelinGpuFailure;
    return cb.gpuSeconds() / @as(f64, @floatFromInt(reps));
}

pub fn renderProofJson(a: Allocator, p: *const FusionProof) ![]u8 {
    var w: std.Io.Writer.Allocating = .init(a);
    errdefer w.deinit();
    const o = &w.writer;
    try o.print("{{\"ok\":{},\"pass_id\":\"{s}\",\"width\":{d},\"compile_ms\":{d:.1},\"oracle_dispatches\":{d},\"fused_dispatches\":{d},\"oracle_us\":{d:.2},\"fused_us\":{d:.2},\"gain_pct\":{d:.2},\"bit_exact\":{},\"oracle_tgem\":{d},\"fused_tgem\":{d},\"fused_occ\":{d},\"tx_id\":{d},\"code_sha256\":\"{s}\",\"note\":", .{
        p.ok,        p.pass_id,  p.width,       p.compile_ms, p.oracle_dispatches, p.fused_dispatches,
        p.oracle_us, p.fused_us, p.gain_pct,    p.bit_exact,  p.oracle_tgem,       p.fused_tgem,
        p.fused_occ, p.tx_id,    p.code_sha256,
    });
    try pol.writeJsonString(o, p.note_buf[0..p.note_len]);
    try o.writeByte('}');
    return w.toOwnedSlice();
}

fn fillBf16(bytes: []u8, seed: u64) void {
    const vals: []u16 = @alignCast(std.mem.bytesAsSlice(u16, bytes));
    var s = seed;
    for (vals) |*v| {
        s = s *% 6364136223846793005 +% 1442695040888963407;
        const unit: f32 = (@as(f32, @floatFromInt((s >> 40) & 0xFFFF)) / 32768.0) - 1.0;
        const bits: u32 = @bitCast(unit * 0.75);
        v.* = @intCast(bits >> 16);
    }
}

fn median4(v: [4]f64) f64 {
    var s = v;
    std.mem.sort(f64, &s, {}, std.sort.asc(f64));
    return 0.5 * (s[1] + s[2]);
}

const oracle_add_norm_tmpl =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\constant constexpr int K = {d};
    \\kernel void oracle_add(const device bfloat* H [[buffer(0)]], const device bfloat* R [[buffer(1)]], device bfloat* HO [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {{
    \\  const int idx = int(gid.y) * K + int(gid.x);
    \\  HO[idx] = bfloat(float(H[idx]) + float(R[idx]));
    \\}}
    \\kernel void oracle_rms_norm(const device bfloat* HO [[buffer(0)]], const device bfloat* Wt [[buffer(1)]], const constant float* eps [[buffer(2)]], device bfloat* XO [[buffer(3)]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint3 tid [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]]) {{
    \\  constexpr int E = 16; constexpr int TPG = K / E;
    \\  threadgroup float red[TPG / 32];
    \\  const int base = int(tgid.y) * K + int(tid.x) * E;
    \\  float hv[E]; float ss = 0.0f;
    \\  for (int i = 0; i < E; i++) {{ hv[i] = float(HO[base + i]); ss = fma(hv[i], hv[i], ss); }}
    \\  ss = simd_sum(ss);
    \\  if (lane == 0) red[sg] = ss;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  float total = 0.0f; for (int i = 0; i < TPG / 32; i++) total += red[i];
    \\  const float inv = metal::rsqrt(total / float(K) + eps[0]);
    \\  for (int i = 0; i < E; i++) XO[base + i] = bfloat(float(Wt[int(tid.x) * E + i]) * (hv[i] * inv));
    \\}}
    \\kernel void oracle_xsum(const device bfloat* X [[buffer(0)]], const device int32_t* dims [[buffer(1)]], device float* XS [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {{
    \\  const int M = dims[0], MP = dims[1];
    \\  if (int(gid.y) >= M) {{ XS[int(gid.x) * MP + int(gid.y)] = 0.0f; return; }}
    \\  const int base = int(gid.y) * K + int(gid.x) * 64;
    \\  float acc = 0.0f; for (int i = 0; i < 64; i++) acc += float(X[base + i]);
    \\  XS[int(gid.x) * MP + int(gid.y)] = acc;
    \\}}
;

const fused_add_norm_tmpl =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\constant constexpr int K = {d};
    \\kernel void myelin_fused_add_norm_xs(const device bfloat* H [[buffer(0)]], const device bfloat* R [[buffer(1)]], const device bfloat* Wt [[buffer(2)]], const constant float* eps [[buffer(3)]], const device int32_t* dims [[buffer(4)]], device bfloat* HO [[buffer(5)]], device bfloat* XO [[buffer(6)]], device float* XS [[buffer(7)]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint3 tid [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]]) {{
    \\  const uint t = tid.x, m = tgid.y;
    \\  const int M = dims[0], MP = dims[1];
    \\  constexpr int E = 16; constexpr int TPG = K / E;
    \\  threadgroup float red[TPG / 32];
    \\  if (int(m) >= M) {{ if ((t & 3) == 0) XS[(t >> 2) * MP + m] = 0.0f; return; }}
    \\  const int base = int(m) * K + int(t) * E;
    \\  float hv[E]; float ss = 0.0f;
    \\  for (int i = 0; i < E; i++) {{
    \\    bfloat h = bfloat(float(H[base + i]) + float(R[base + i]));
    \\    HO[base + i] = h; hv[i] = float(h); ss = fma(hv[i], hv[i], ss);
    \\  }}
    \\  ss = simd_sum(ss);
    \\  if (lane == 0) red[sg] = ss;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  float total = 0.0f; for (int i = 0; i < TPG / 32; i++) total += red[i];
    \\  const float inv = metal::rsqrt(total / float(K) + eps[0]);
    \\  float xv[E];
    \\  for (int i = 0; i < E; i++) {{
    \\    const bfloat x = bfloat(float(Wt[int(t) * E + i]) * (hv[i] * inv));
    \\    XO[base + i] = x; xv[i] = float(x);
    \\  }}
    \\  float gs = 0.0f;
    \\  for (uint turn = 0; turn < 4; turn++) {{
    \\    if ((t & 3) == turn) for (int i = 0; i < E; i++) gs += xv[i];
    \\    gs = simd_shuffle(gs, ushort((lane & ~3u) | turn));
    \\  }}
    \\  if ((t & 3) == 0) XS[(t >> 2) * MP + m] = gs;
    \\}}
;

const oracle_silu_tmpl =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\constant constexpr int N = {d};
    \\kernel void oracle_silu_mul(const device bfloat* GATE [[buffer(0)]], const device bfloat* UP [[buffer(1)]], device bfloat* HOUT [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {{
    \\  const int e = int(gid.y) * N + int(gid.x);
    \\  const int fused = int(gid.y) * 2 * N + int(gid.x);
    \\  const float gf = float(GATE[fused]);
    \\  HOUT[e] = bfloat(gf / (1.0f + metal::exp(-gf)) * float(UP[fused]));
    \\}}
    \\kernel void oracle_silu_xs(const device bfloat* X [[buffer(0)]], const device int32_t* dims [[buffer(1)]], device float* XS [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {{
    \\  const int M = dims[0], MP = dims[1];
    \\  if (int(gid.y) >= M) {{ XS[int(gid.x) * MP + int(gid.y)] = 0.0f; return; }}
    \\  const int base = int(gid.y) * N + int(gid.x) * 64;
    \\  float acc = 0.0f; for (int i = 0; i < 64; i++) acc += float(X[base + i]);
    \\  XS[int(gid.x) * MP + int(gid.y)] = acc;
    \\}}
;

const fused_silu_tmpl =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\constant constexpr int N = {d};
    \\kernel void myelin_fused_silu_xs(const device bfloat* GATE [[buffer(0)]], const device bfloat* UP [[buffer(1)]], const device int32_t* dims [[buffer(2)]], device bfloat* HOUT [[buffer(3)]], device float* XS [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {{
    \\  const int g = int(gid.x), m = int(gid.y);
    \\  const int M = dims[0], MP = dims[1];
    \\  if (m >= M) {{ XS[g * MP + m] = 0.0f; return; }}
    \\  const int base = m * N + g * 64;
    \\  const int fbase = m * 2 * N + g * 64;
    \\  float acc = 0.0f;
    \\  for (int i = 0; i < 64; i++) {{
    \\    const float gf = float(GATE[fbase + i]);
    \\    const bfloat h = bfloat(gf / (1.0f + metal::exp(-gf)) * float(UP[fbase + i]));
    \\    HOUT[base + i] = h;
    \\    acc += float(h);
    \\  }}
    \\  XS[g * MP + m] = acc;
    \\}}
;
