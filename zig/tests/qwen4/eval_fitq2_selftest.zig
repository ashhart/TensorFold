//! Live Metal GPU verification of all 6 FITQ 2.0 kernels and all 16 codes against CPU/FP64 oracles.
const std = @import("std");
const M = @import("metal");
const tf = @import("tensorfold");
const ks = @import("kernel_sources");
const plan = M.fitq2_plan;
const codes = tf.fitq.v2.codes;

fn bf16FromF32(v: f32) u16 {
    return tf.quant.convert.bf16(v);
}

fn f32FromBf16(u: u16) f32 {
    return @bitCast(@as(u32, u) << 16);
}

fn nextRand(state: *u64) u32 {
    var x = state.*;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    state.* = x;
    return @truncate(x);
}

fn fillRandomBytes(dst: []u8, seed: u64) void {
    var st = seed +% 0x9E3779B97F4A7C15;
    var i: usize = 0;
    while (i + 4 <= dst.len) : (i += 4) std.mem.writeInt(u32, dst[i..][0..4], nextRand(&st), .little);
    while (i < dst.len) : (i += 1) dst[i] = @truncate(nextRand(&st));
}

fn fillRandomScales(dst: []u8, n: usize, seed: u64, lo: f32, hi: f32) void {
    var st = seed +% 0xD1B54A32D192ED03;
    for (0..n) |i| {
        const u: f32 = @as(f32, @floatFromInt(nextRand(&st) & 0xFFFFFF)) / @as(f32, 1 << 24);
        const s: f32 = lo + u * (hi - lo);
        std.mem.writeInt(u32, dst[4 * i ..][0..4], @bitCast(s), .little);
    }
}

fn fillRandomBf16(dst: []u16, seed: u64, scale: f32) void {
    var st = seed +% 0xBF58476D1CE4E5B9;
    for (dst) |*v| {
        const u: f32 = @as(f32, @floatFromInt(nextRand(&st) & 0xFFFFFF)) / @as(f32, 1 << 24) - 0.5;
        v.* = bf16FromF32(u * scale);
    }
}

fn align256(v: usize) usize {
    return std.mem.alignForward(usize, v, 256);
}

fn codeUnit(c: u32) f32 {
    if (c == plan.plain8_code) return 1.0;
    const cc: codes.Code = @fromBackingInt(@intCast(c));
    return cc.spec().unit32();
}

const Pipes = struct {
    device: M.Device,
    queue: M.Queue,
    dequant: M.Pipeline,
    rot_in: M.Pipeline,
    dense: M.Pipeline,
    moe: M.Pipeline,
    moe_gu_swiglu: M.Pipeline,
    moe_mix: M.Pipeline,

    fn init() !Pipes {
        const device = try M.Device.init();
        errdefer device.deinit();
        const queue = try device.queue();
        errdefer queue.deinit();
        const lib = try M.Library.fromSource(device, ks.core_fitq2_kernels, .{
            .language = M.types.languageVersion(3, 2),
            .math_functions = .precise,
        });
        defer lib.deinit();
        var ps: [plan.entries.len]M.Pipeline = undefined;
        var ready: usize = 0;
        errdefer for (ps[0..ready]) |p| p.deinit();
        for (plan.entries, 0..) |e, i| {
            ps[i] = try M.Pipeline.init(device, lib, e.symbol, false);
            ready += 1;
        }
        return .{
            .device = device,
            .queue = queue,
            .dequant = ps[0],
            .rot_in = ps[1],
            .dense = ps[2],
            .moe = ps[3],
            .moe_gu_swiglu = ps[4],
            .moe_mix = ps[5],
        };
    }

    fn deinit(p: *Pipes) void {
        p.moe_mix.deinit();
        p.moe_gu_swiglu.deinit();
        p.moe.deinit();
        p.dense.deinit();
        p.rot_in.deinit();
        p.dequant.deinit();
        p.queue.deinit();
        p.device.deinit();
    }
};

fn buildPackedMatrix(
    a: std.mem.Allocator,
    code: u32,
    n: u32,
    k: u32,
    rot_in: u32,
    rot_out: u32,
    flags: u32,
    seed: u64,
    shared_si: ?[]const u8,
) !struct { buf: []u8, desc: plan.Desc, payload: []const u8, s_row: []const u8, sign_in: []const u8, sign_out: []const u8 } {
    const p_len: usize = @intCast(try plan.payloadBytes(code, n, k));
    const s_len: usize = @intCast(try plan.scaleBytes(n));
    const si_len: usize = if (rot_in > 1) @intCast(plan.signBytes(k)) else 0;
    const so_len: usize = if (rot_out > 1) @intCast(plan.signBytes(n)) else 0;
    const s_off = align256(p_len);
    const si_off = align256(s_off + s_len);
    const so_off = align256(si_off + si_len);
    const total = align256(so_off + so_len);
    const buf = try a.alloc(u8, total);
    @memset(buf, 0);
    fillRandomBytes(buf[0..p_len], seed + 1);
    const s_scale: f32 = if (code == plan.plain8_code) 0.002 else 0.03;
    fillRandomScales(buf[s_off..][0..s_len], n, seed + 2, s_scale * 0.5, s_scale);
    if (si_len > 0) {
        if (shared_si) |src| @memcpy(buf[si_off..][0..si_len], src[0..si_len]) else fillRandomBytes(buf[si_off..][0..si_len], seed + 3);
    }
    if (so_len > 0) fillRandomBytes(buf[so_off..][0..so_len], seed + 4);
    const desc: plan.Desc = .{
        .payload_off = 0,
        .s_row_off = s_off,
        .sign_in_off = if (si_len > 0) si_off else 0,
        .sign_out_off = if (so_len > 0) so_off else 0,
        .n = n,
        .k = k,
        .code = code,
        .rot_in = rot_in,
        .rot_out = rot_out,
        .unit = codeUnit(code),
        .flags = flags,
        .pad = 0,
    };
    _ = try plan.validateDesc(desc, total);
    return .{
        .buf = buf,
        .desc = desc,
        .payload = buf[0..p_len],
        .s_row = buf[s_off..][0..s_len],
        .sign_in = buf[si_off..][0..si_len],
        .sign_out = buf[so_off..][0..so_len],
    };
}

fn verifyDequantAllCodes(a: std.mem.Allocator, p: *Pipes) !void {
    const n: u32 = 32;
    const k: u32 = 32;
    const q_buf = try p.device.buffer(n * k, M.ResourceOptions.shared);
    defer q_buf.deinit();
    const w_buf = try p.device.buffer(n * k * 4, M.ResourceOptions.shared);
    defer w_buf.deinit();
    const d_buf = try p.device.buffer(@sizeOf(plan.Desc), M.ResourceOptions.shared);
    defer d_buf.deinit();
    const ref_w = try a.alloc(f32, n * k);
    defer a.free(ref_w);

    for (0..plan.code_count) |ci| {
        const code: u32 = @intCast(ci);
        const m = try buildPackedMatrix(a, code, n, k, 1, 1, 0, 1000 + ci * 17, null);
        defer a.free(m.buf);
        const w_dev = try p.device.buffer(m.buf.len, M.ResourceOptions.shared);
        defer w_dev.deinit();
        @memcpy(w_dev.contents()[0..m.buf.len], m.buf);
        d_buf.slice(plan.Desc, 1)[0] = m.desc;

        const ext = try plan.validateDequantDispatch(d_buf.slice(plan.Desc, 1), 0, m.buf.len, q_buf.length(), w_buf.length());
        const cb = p.queue.commandBuffer();
        const enc = cb.compute(.serial);
        enc.setPipeline(p.dequant);
        enc.setBuffer(w_dev, 0, 0);
        enc.setBuffer(d_buf, 0, 1);
        enc.setBuffer(q_buf, 0, 2);
        enc.setBuffer(w_buf, 0, 3);
        const idx: u32 = 0;
        enc.setBytes(std.mem.asBytes(&idx), 4);
        enc.dispatchThreads(.{ .width = ext.threads_grid[0], .height = ext.threads_grid[1], .depth = 1 }, .{ .width = 16, .height = 8, .depth = 1 });
        enc.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) return error.MetalCommandFailed;

        const opt_code: ?codes.Code = if (code == plan.plain8_code) null else @fromBackingInt(@intCast(code));
        codes.decodeMatrixRotated(opt_code, m.payload, m.s_row, n, k, m.desc.unit, ref_w);
        const got_q = q_buf.contents()[0 .. n * k];
        const got_w = w_buf.slice(f32, n * k);

        if (opt_code) |cc| {
            const tile_bytes = @as(usize, cc.spec().W) * 4;
            const tn = n / 16;
            const tk = k / 16;
            var tile: [256]u8 = undefined;
            for (0..tk) |tki| for (0..tn) |tni| {
                const off = (tki * tn + tni) * tile_bytes;
                codes.decodeTile(cc, m.payload[off..][0..tile_bytes], &tile);
                for (0..16) |rr| for (0..16) |rc| {
                    const row = 16 * tni + rr;
                    const col = 16 * tki + rc;
                    if (got_q[row * k + col] != tile[16 * rr + rc]) return error.DequantQMismatch;
                };
            };
        } else {
            if (!std.mem.eql(u8, got_q, m.payload)) return error.DequantQMismatch;
        }
        for (0..n * k) |i| {
            if (@as(u32, @bitCast(got_w[i])) != @as(u32, @bitCast(ref_w[i]))) return error.DequantWMismatch;
        }
    }
    std.debug.print("selftest[fitq2-dequant-16-codes]: ALL 16 codes (fq0p5..fq6 + plain8) bit-exact on Metal GPU\n", .{});
}

fn verifyDenseRowInvariantAndOracle(a: std.mem.Allocator, p: *Pipes) !void {
    const Case = struct { code: u32, n: u32, k: u32, rot_in: u32, rot_out: u32 };
    const cases = [_]Case{
        .{ .code = 0, .n = 256, .k = 256, .rot_in = 128, .rot_out = 128 },
        .{ .code = 6, .n = 256, .k = 512, .rot_in = 256, .rot_out = 256 },
        .{ .code = 10, .n = 256, .k = 256, .rot_in = 128, .rot_out = 128 },
        .{ .code = 14, .n = 128, .k = 256, .rot_in = 128, .rot_out = 128 },
        .{ .code = 15, .n = 256, .k = 256, .rot_in = 128, .rot_out = 128 },
        .{ .code = 10, .n = 128, .k = 128, .rot_in = 1, .rot_out = 1 },
    };
    const m_batch: u32 = 17;
    var worst_diff: f32 = 0;

    for (cases, 0..) |cs, ci| {
        const m = try buildPackedMatrix(a, cs.code, cs.n, cs.k, cs.rot_in, cs.rot_out, 0, 2000 + ci * 31, null);
        defer a.free(m.buf);
        const w_dev = try p.device.buffer(m.buf.len, M.ResourceOptions.shared);
        defer w_dev.deinit();
        @memcpy(w_dev.contents()[0..m.buf.len], m.buf);
        const d_dev = try p.device.buffer(2 * @sizeOf(plan.Desc), M.ResourceOptions.shared);
        defer d_dev.deinit();
        var d_pre = m.desc;
        d_pre.flags = plan.flag_input_rotated;
        d_dev.slice(plan.Desc, 2)[0] = m.desc;
        d_dev.slice(plan.Desc, 2)[1] = d_pre;

        const x_dev = try p.device.buffer(m_batch * cs.k * 2, M.ResourceOptions.shared);
        defer x_dev.deinit();
        fillRandomBf16(x_dev.slice(u16, m_batch * cs.k), 3000 + ci * 13, 1.0);
        const x_rot = try p.device.buffer(m_batch * cs.k * 4, M.ResourceOptions.shared);
        defer x_rot.deinit();
        const y_m1 = try p.device.buffer(m_batch * cs.n * 2, M.ResourceOptions.shared);
        defer y_m1.deinit();
        const y_m17 = try p.device.buffer(m_batch * cs.n * 2, M.ResourceOptions.shared);
        defer y_m17.deinit();
        const y_pre = try p.device.buffer(m_batch * cs.n * 2, M.ResourceOptions.shared);
        defer y_pre.deinit();

        const tg = M.Size{ .width = plan.threads, .height = 1, .depth = 1 };
        const cb = p.queue.commandBuffer();
        const enc = cb.compute(.serial);
        for (0..m_batch) |row| {
            const c1: plan.Call = .{ .tokens = 1, .topk = 1, .num_experts = 1, .desc_base = 0, .desc_stride = 1, .up_desc_base = 0, .x_stride = cs.k, .y_stride = cs.n };
            const d1 = try plan.validateDenseDispatch(d_dev.slice(plan.Desc, 2), c1, m.buf.len, cs.k * 2, cs.n * 2);
            enc.setPipeline(p.dense);
            enc.setBuffer(w_dev, 0, 0);
            enc.setBuffer(d_dev, 0, 1);
            enc.setBuffer(x_dev, row * cs.k * 2, 2);
            enc.setBuffer(y_m1, row * cs.n * 2, 3);
            enc.setBytes(std.mem.asBytes(&c1), 4);
            enc.dispatchGroups(.{ .width = d1.groups[0], .height = d1.groups[1], .depth = 1 }, tg);
            enc.barrier();
        }
        const c17: plan.Call = .{ .tokens = m_batch, .topk = 1, .num_experts = 1, .desc_base = 0, .desc_stride = 1, .up_desc_base = 0, .x_stride = cs.k, .y_stride = cs.n };
        const d17 = try plan.validateDenseDispatch(d_dev.slice(plan.Desc, 2), c17, m.buf.len, x_dev.length(), y_m17.length());
        enc.setPipeline(p.dense);
        enc.setBuffer(w_dev, 0, 0);
        enc.setBuffer(d_dev, 0, 1);
        enc.setBuffer(x_dev, 0, 2);
        enc.setBuffer(y_m17, 0, 3);
        enc.setBytes(std.mem.asBytes(&c17), 4);
        enc.dispatchGroups(.{ .width = d17.groups[0], .height = d17.groups[1], .depth = 1 }, tg);
        enc.barrier();

        if (cs.rot_in > 1) {
            const rc: plan.RotCall = .{ .tokens = m_batch, .k = cs.k, .rot_in = cs.rot_in, .x_stride = cs.k };
            const rdisp = try plan.validateRotDispatch(rc, x_dev.length(), m.sign_in.len, x_rot.length());
            enc.setPipeline(p.rot_in);
            enc.setBuffer(x_dev, 0, 0);
            enc.setBuffer(w_dev, @intCast(m.desc.sign_in_off), 1);
            enc.setBuffer(x_rot, 0, 2);
            enc.setBytes(std.mem.asBytes(&rc), 3);
            enc.dispatchGroups(.{ .width = rdisp.groups[0], .height = rdisp.groups[1], .depth = 1 }, tg);
            enc.barrier();
            var cp = c17;
            cp.desc_base = 1;
            const dp = try plan.validateDenseDispatch(d_dev.slice(plan.Desc, 2), cp, m.buf.len, x_rot.length(), y_pre.length());
            enc.setPipeline(p.dense);
            enc.setBuffer(w_dev, 0, 0);
            enc.setBuffer(d_dev, 0, 1);
            enc.setBuffer(x_rot, 0, 2);
            enc.setBuffer(y_pre, 0, 3);
            enc.setBytes(std.mem.asBytes(&cp), 4);
            enc.dispatchGroups(.{ .width = dp.groups[0], .height = dp.groups[1], .depth = 1 }, tg);
            enc.barrier();
        }
        enc.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) return error.MetalCommandFailed;

        const out1 = y_m1.slice(u16, m_batch * cs.n);
        const out17 = y_m17.slice(u16, m_batch * cs.n);
        if (!std.mem.eql(u16, out1, out17)) return error.DenseRowInvarianceFailed;
        if (cs.rot_in > 1 and !std.mem.eql(u16, out1, y_pre.slice(u16, m_batch * cs.n))) return error.DensePreRotParityFailed;

        const w_orig = try a.alloc(f32, cs.n * cs.k);
        defer a.free(w_orig);
        const w_f64 = try a.alloc(f64, cs.n * cs.k);
        defer a.free(w_f64);
        const opt_code: ?codes.Code = if (cs.code == plan.plain8_code) null else @fromBackingInt(@intCast(cs.code));
        codes.decodeMatrixOriginal(opt_code, m.payload, m.s_row, m.sign_in, m.sign_out, cs.n, cs.k, cs.rot_in, cs.rot_out, m.desc.unit, w_orig, w_f64);
        const xv = x_dev.slice(u16, m_batch * cs.k);
        for (0..m_batch) |row| for (0..cs.n) |rn| {
            var acc: f64 = 0;
            for (0..cs.k) |ck| acc += @as(f64, f32FromBf16(xv[row * cs.k + ck])) * @as(f64, w_orig[rn * cs.k + ck]);
            const got = f32FromBf16(out17[row * cs.n + rn]);
            const ref = f32FromBf16(bf16FromF32(@floatCast(acc)));
            const diff = @abs(got - ref);
            worst_diff = @max(worst_diff, diff);
            if (diff > @max(@as(f32, 0.05), @abs(ref) * 0.02)) return error.DenseOracleMismatch;
        };
    }
    std.debug.print("selftest[fitq2-dense-m1-vs-m17-vs-prerot]: 0-ULP bit-exact across 6 configs, max_oracle_diff={d:.6}\n", .{worst_diff});
}

fn verifyMoePipelineAndOracle(a: std.mem.Allocator, p: *Pipes) !void {
    const tokens: u32 = 5;
    const topk: u32 = 4;
    const ne: u32 = 8;
    const hidden: u32 = 256;
    const inter: u32 = 256;
    const rot: u32 = 128;
    const exp_codes = [ne]u32{ 0, 4, 6, 8, 10, 12, 14, 15 };
    var shared_si: [32]u8 = undefined;
    fillRandomBytes(&shared_si, 4444);

    const max_dim: usize = @max(hidden, inter);
    const w_f64 = try a.alloc(f64, max_dim * max_dim);
    defer a.free(w_f64);
    var g_orig: [ne][]f32 = undefined;
    var u_orig: [ne][]f32 = undefined;
    var d_orig: [ne][]f32 = undefined;
    for (0..ne) |e| {
        g_orig[e] = try a.alloc(f32, inter * hidden);
        u_orig[e] = try a.alloc(f32, inter * hidden);
        d_orig[e] = try a.alloc(f32, hidden * inter);
    }
    defer for (0..ne) |e| {
        a.free(g_orig[e]);
        a.free(u_orig[e]);
        a.free(d_orig[e]);
    };

    var blob: std.ArrayList(u8) = .empty;
    defer blob.deinit(a);
    const descs_bytes = align256(3 * ne * @sizeOf(plan.Desc));
    try blob.appendNTimes(a, 0, descs_bytes);
    const si_off = blob.items.len;
    try blob.appendSlice(a, &shared_si);
    try blob.appendNTimes(a, 0, align256(blob.items.len) - blob.items.len);

    var host_descs: [3 * ne]plan.Desc = undefined;
    for (0..ne) |e| {
        const c = exp_codes[e];
        const opt_c: ?codes.Code = if (c == plan.plain8_code) null else @fromBackingInt(@intCast(c));
        const parts = [_]struct { idx: usize, n: u32, k: u32, flags: u32, si: ?[]const u8, dst: []f32, seed: u64 }{
            .{ .idx = e, .n = inter, .k = hidden, .flags = plan.flag_input_rotated, .si = &shared_si, .dst = g_orig[e], .seed = 5000 + e * 3 },
            .{ .idx = ne + e, .n = inter, .k = hidden, .flags = plan.flag_input_rotated, .si = &shared_si, .dst = u_orig[e], .seed = 5001 + e * 3 },
            .{ .idx = 2 * ne + e, .n = hidden, .k = inter, .flags = plan.flag_slot_input, .si = null, .dst = d_orig[e], .seed = 5002 + e * 3 },
        };
        for (parts) |pt| {
            const mat = try buildPackedMatrix(a, c, pt.n, pt.k, rot, rot, pt.flags, pt.seed, pt.si);
            defer a.free(mat.buf);
            codes.decodeMatrixOriginal(opt_c, mat.payload, mat.s_row, mat.sign_in, mat.sign_out, pt.n, pt.k, rot, rot, mat.desc.unit, pt.dst, w_f64);
            const base = blob.items.len;
            try blob.appendSlice(a, mat.buf);
            var desc = mat.desc;
            desc.payload_off += base;
            desc.s_row_off += base;
            desc.sign_in_off = if (pt.si != null) si_off else desc.sign_in_off + base;
            desc.sign_out_off += base;
            host_descs[pt.idx] = desc;
        }
    }
    @memcpy(blob.items[0 .. 3 * ne * @sizeOf(plan.Desc)], std.mem.sliceAsBytes(&host_descs));

    const w_dev = try p.device.buffer(blob.items.len, M.ResourceOptions.shared);
    defer w_dev.deinit();
    @memcpy(w_dev.contents()[0..blob.items.len], blob.items);
    const x_dev = try p.device.buffer(tokens * hidden * 2, M.ResourceOptions.shared);
    defer x_dev.deinit();
    fillRandomBf16(x_dev.slice(u16, tokens * hidden), 6001, 0.8);
    const sh_dev = try p.device.buffer(tokens * hidden * 2, M.ResourceOptions.shared);
    defer sh_dev.deinit();
    fillRandomBf16(sh_dev.slice(u16, tokens * hidden), 6002, 0.5);
    const gt_dev = try p.device.buffer(tokens * 2, M.ResourceOptions.shared);
    defer gt_dev.deinit();
    fillRandomBf16(gt_dev.slice(u16, tokens), 6003, 1.5);
    const wt_dev = try p.device.buffer(tokens * topk * 2, M.ResourceOptions.shared);
    defer wt_dev.deinit();
    const rt_dev = try p.device.buffer(tokens * topk * 4, M.ResourceOptions.shared);
    defer rt_dev.deinit();
    const rt_host = rt_dev.slice(u32, tokens * topk);
    const wt_host = wt_dev.slice(u16, tokens * topk);
    for (0..tokens) |t| for (0..topk) |s| {
        rt_host[t * topk + s] = @intCast((t * 3 + s * 2) % ne);
        wt_host[t * topk + s] = bf16FromF32(0.1 + 0.1 * @as(f32, @floatFromInt(s)));
    };

    const x_rot = try p.device.buffer(tokens * hidden * 4, M.ResourceOptions.shared);
    defer x_rot.deinit();
    const acts = try p.device.buffer(tokens * topk * inter * 2, M.ResourceOptions.shared);
    defer acts.deinit();
    const down = try p.device.buffer(tokens * topk * hidden * 2, M.ResourceOptions.shared);
    defer down.deinit();
    const y_batch = try p.device.buffer(tokens * hidden * 2, M.ResourceOptions.shared);
    defer y_batch.deinit();
    const y_serial = try p.device.buffer(tokens * hidden * 2, M.ResourceOptions.shared);
    defer y_serial.deinit();

    const tg = M.Size{ .width = plan.threads, .height = 1, .depth = 1 };
    const cb = p.queue.commandBuffer();
    const enc = cb.compute(.serial);
    const rc_b: plan.RotCall = .{ .tokens = tokens, .k = hidden, .rot_in = rot, .x_stride = hidden };
    const rd_b = try plan.validateRotDispatch(rc_b, x_dev.length(), shared_si.len, x_rot.length());
    enc.setPipeline(p.rot_in);
    enc.setBuffer(x_dev, 0, 0);
    enc.setBuffer(w_dev, si_off, 1);
    enc.setBuffer(x_rot, 0, 2);
    enc.setBytes(std.mem.asBytes(&rc_b), 3);
    enc.dispatchGroups(.{ .width = rd_b.groups[0], .height = rd_b.groups[1], .depth = 1 }, tg);
    enc.barrier();

    const gu_b: plan.Call = .{ .tokens = tokens, .topk = topk, .num_experts = ne, .desc_base = 0, .desc_stride = 1, .up_desc_base = ne, .x_stride = hidden, .y_stride = inter };
    const gd_b = try plan.validateMoeDispatch(&host_descs, gu_b, blob.items.len, x_rot.length(), acts.length(), rt_dev.length(), rt_host, true);
    enc.setPipeline(p.moe_gu_swiglu);
    enc.setBuffer(w_dev, 0, 0);
    enc.setBuffer(w_dev, 0, 1);
    enc.setBuffer(x_rot, 0, 2);
    enc.setBuffer(acts, 0, 3);
    enc.setBuffer(rt_dev, 0, 4);
    enc.setBytes(std.mem.asBytes(&gu_b), 5);
    enc.dispatchGroups(.{ .width = gd_b.groups[0], .height = gd_b.groups[1], .depth = gd_b.groups[2] }, tg);
    enc.barrier();

    const dn_b: plan.Call = .{ .tokens = tokens, .topk = topk, .num_experts = ne, .desc_base = 2 * ne, .desc_stride = 1, .up_desc_base = 0, .x_stride = inter, .y_stride = hidden };
    const dd_b = try plan.validateMoeDispatch(&host_descs, dn_b, blob.items.len, acts.length(), down.length(), rt_dev.length(), rt_host, false);
    enc.setPipeline(p.moe);
    enc.setBuffer(w_dev, 0, 0);
    enc.setBuffer(w_dev, 0, 1);
    enc.setBuffer(acts, 0, 2);
    enc.setBuffer(down, 0, 3);
    enc.setBuffer(rt_dev, 0, 4);
    enc.setBytes(std.mem.asBytes(&dn_b), 5);
    enc.dispatchGroups(.{ .width = dd_b.groups[0], .height = dd_b.groups[1], .depth = dd_b.groups[2] }, tg);
    enc.barrier();

    const mx_b: plan.MixCall = .{ .hidden = hidden, .topk = topk, .tokens = tokens };
    const md_b = try plan.validateMixDispatch(mx_b, down.length(), wt_dev.length(), sh_dev.length(), gt_dev.length(), y_batch.length());
    enc.setPipeline(p.moe_mix);
    enc.setBuffer(down, 0, 0);
    enc.setBuffer(wt_dev, 0, 1);
    enc.setBuffer(sh_dev, 0, 2);
    enc.setBuffer(gt_dev, 0, 3);
    enc.setBuffer(y_batch, 0, 4);
    enc.setBytes(std.mem.asBytes(&mx_b), 5);
    enc.dispatchGroups(.{ .width = md_b.groups[0], .height = md_b.groups[1], .depth = 1 }, tg);
    enc.barrier();

    for (0..tokens) |t| {
        const rc1: plan.RotCall = .{ .tokens = 1, .k = hidden, .rot_in = rot, .x_stride = hidden };
        enc.setPipeline(p.rot_in);
        enc.setBuffer(x_dev, t * hidden * 2, 0);
        enc.setBuffer(w_dev, si_off, 1);
        enc.setBuffer(x_rot, 0, 2);
        enc.setBytes(std.mem.asBytes(&rc1), 3);
        enc.dispatchGroups(.{ .width = hidden / rot, .height = 1, .depth = 1 }, tg);
        enc.barrier();
        const gu1: plan.Call = .{ .tokens = 1, .topk = topk, .num_experts = ne, .desc_base = 0, .desc_stride = 1, .up_desc_base = ne, .x_stride = hidden, .y_stride = inter };
        enc.setPipeline(p.moe_gu_swiglu);
        enc.setBuffer(w_dev, 0, 0);
        enc.setBuffer(w_dev, 0, 1);
        enc.setBuffer(x_rot, 0, 2);
        enc.setBuffer(acts, 0, 3);
        enc.setBuffer(rt_dev, t * topk * 4, 4);
        enc.setBytes(std.mem.asBytes(&gu1), 5);
        enc.dispatchGroups(.{ .width = inter / rot, .height = 1, .depth = topk }, tg);
        enc.barrier();
        const dn1: plan.Call = .{ .tokens = 1, .topk = topk, .num_experts = ne, .desc_base = 2 * ne, .desc_stride = 1, .up_desc_base = 0, .x_stride = inter, .y_stride = hidden };
        enc.setPipeline(p.moe);
        enc.setBuffer(w_dev, 0, 0);
        enc.setBuffer(w_dev, 0, 1);
        enc.setBuffer(acts, 0, 2);
        enc.setBuffer(down, 0, 3);
        enc.setBuffer(rt_dev, t * topk * 4, 4);
        enc.setBytes(std.mem.asBytes(&dn1), 5);
        enc.dispatchGroups(.{ .width = hidden / rot, .height = 1, .depth = topk }, tg);
        enc.barrier();
        const mx1: plan.MixCall = .{ .hidden = hidden, .topk = topk, .tokens = 1 };
        enc.setPipeline(p.moe_mix);
        enc.setBuffer(down, 0, 0);
        enc.setBuffer(wt_dev, t * topk * 2, 1);
        enc.setBuffer(sh_dev, t * hidden * 2, 2);
        enc.setBuffer(gt_dev, t * 2, 3);
        enc.setBuffer(y_serial, t * hidden * 2, 4);
        enc.setBytes(std.mem.asBytes(&mx1), 5);
        enc.dispatchGroups(.{ .width = (hidden + 127) / 128, .height = 1, .depth = 1 }, tg);
        enc.barrier();
    }
    enc.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.MetalCommandFailed;

    const yb = y_batch.slice(u16, tokens * hidden);
    const ys = y_serial.slice(u16, tokens * hidden);
    if (!std.mem.eql(u16, yb, ys)) return error.MoeRowInvarianceFailed;

    var max_diff: f32 = 0;
    const xh = x_dev.slice(u16, tokens * hidden);
    const shh = sh_dev.slice(u16, tokens * hidden);
    const gth = gt_dev.slice(u16, tokens);
    var act_cpu: [topk][inter]f32 = undefined;
    for (0..tokens) |t| {
        for (0..topk) |s| {
            const e = rt_host[t * topk + s];
            for (0..inter) |ri| {
                var ga: f64 = 0;
                var ua: f64 = 0;
                for (0..hidden) |ck| {
                    const xv: f64 = f32FromBf16(xh[t * hidden + ck]);
                    ga += xv * @as(f64, g_orig[e][ri * hidden + ck]);
                    ua += xv * @as(f64, u_orig[e][ri * hidden + ck]);
                }
                const gb = f32FromBf16(bf16FromF32(@floatCast(ga)));
                const ub = f32FromBf16(bf16FromF32(@floatCast(ua)));
                const silu = f32FromBf16(bf16FromF32(gb / (1.0 + @exp(-gb))));
                act_cpu[s][ri] = f32FromBf16(bf16FromF32(silu * ub));
            }
        }
        const sig = f32FromBf16(bf16FromF32(1.0 / (1.0 + @exp(-f32FromBf16(gth[t])))));
        for (0..hidden) |d| {
            var sum: f32 = 0;
            for (0..topk) |s| {
                const e = rt_host[t * topk + s];
                var da: f64 = 0;
                for (0..inter) |ri| da += @as(f64, act_cpu[s][ri]) * @as(f64, d_orig[e][d * inter + ri]);
                const dv = f32FromBf16(bf16FromF32(@floatCast(da)));
                const wv = f32FromBf16(wt_host[t * topk + s]);
                sum += f32FromBf16(bf16FromF32(dv * wv));
            }
            const gated = f32FromBf16(bf16FromF32(f32FromBf16(shh[t * hidden + d]) * sig));
            const ref = f32FromBf16(bf16FromF32(f32FromBf16(bf16FromF32(sum)) + gated));
            const got = f32FromBf16(yb[t * hidden + d]);
            const diff = @abs(got - ref);
            max_diff = @max(max_diff, diff);
            if (diff > @max(@as(f32, 0.05), @abs(ref) * 0.03)) return error.MoeOracleMismatch;
        }
    }
    std.debug.print("selftest[fitq2-moe-gu-down-mix]: M=1 vs M=5 0-ULP bit-exact, max_oracle_diff={d:.6}\n", .{max_diff});
}

pub fn runAll(a: std.mem.Allocator) !void {
    const pool = M.objc.Pool.push();
    defer pool.pop();
    var pipes = try Pipes.init();
    defer pipes.deinit();
    try verifyDequantAllCodes(a, &pipes);
    try verifyDenseRowInvariantAndOracle(a, &pipes);
    try verifyMoePipelineAndOracle(a, &pipes);
}
