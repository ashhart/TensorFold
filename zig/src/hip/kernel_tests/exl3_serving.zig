//! HIP EXL3 serving ops on the GPU: ops.project (trellis and fp16 plain) and moe.run through moe_exl3.
const std = @import("std");
const core = @import("core");
const rig = @import("rig.zig");
const base = @import("exl3.zig");
const launches = @import("../launches/exl3.zig");
const ops = @import("../ops/ops.zig");
const moe = @import("../moe.zig");
const moe_exl3 = @import("../moe_exl3.zig");
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;
const runtime = @import("../runtime.zig");

const fmt = core.exl3_format;
const quant = core.quant;
const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

pub const TrellisBuf = struct {
    t: DeviceBuffer,
    suh: DeviceBuffer,
    svh: DeviceBuffer,
    proj: quant.Projection,

    pub fn upload(r: *Rig, rng: *rig.Rng, halves: u8, experts: u32, k: usize, n: usize) !TrellisBuf {
        const w = fmt.Width{ .halves = halves };
        const stack = try base.randomTrellis(rng, w, k * experts, n);
        defer gpa.free(stack);
        const suh = try base.randomHalves(rng, experts * k);
        defer gpa.free(suh);
        const svh = try base.randomHalves(rng, experts * n);
        defer gpa.free(svh);
        var dt = try r.upload(stack);
        errdefer dt.free();
        var dsuh = try r.upload(suh);
        errdefer dsuh.free();
        var dsvh = try r.upload(svh);
        errdefer dsvh.free();
        return .{
            .t = dt,
            .suh = dsuh,
            .svh = dsvh,
            .proj = .{ .n = @intCast(n), .k = @intCast(k), .exl3 = .{
                .trellis = at(dt),
                .suh = at(dsuh),
                .svh = at(dsvh),
                .halves = halves,
                .experts = experts,
            } },
        };
    }

    pub fn free(b: *TrellisBuf) void {
        b.svh.free();
        b.suh.free();
        b.t.free();
    }
};

fn readF32(r: *Rig, ptr: u64, count: usize) ![]f32 {
    const out = try gpa.alloc(f32, count);
    errdefer gpa.free(out);
    try runtime.check(r.r.api.hipMemcpyDtoH(std.mem.sliceAsBytes(out).ptr, @ptrFromInt(ptr), count * 4));
    return out;
}

fn readU16(r: *Rig, ptr: u64, count: usize) ![]u16 {
    const out = try gpa.alloc(u16, count);
    errdefer gpa.free(out);
    try runtime.check(r.r.api.hipMemcpyDtoH(std.mem.sliceAsBytes(out).ptr, @ptrFromInt(ptr), count * 2));
    return out;
}

test "ops.project dispatches EXL3 trellis and fp16 plain linears identically to their launches" {
    const t = try Rig.open(8 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0xE3A401 };
    const rows = 4;
    const k = 256;
    const n = 256;
    var mat = try TrellisBuf.upload(t, &rng, 8, 1, k, n);
    defer mat.free();
    const x_bf = try gpa.alloc(u16, rows * k);
    defer gpa.free(x_bf);
    for (x_bf) |*v| v.* = rig.bf16Bits(rng.unit() * 1.5);
    var dx = try t.upload(x_bf);
    defer dx.free();

    const o = t.ops(&t.on);
    const y_bf = try o.project(.{ .ptr = at(dx), .kind = .bf16 }, mat.proj, rows, false);
    const y_f32 = try o.project(.{ .ptr = at(dx), .kind = .bf16 }, mat.proj, rows, true);
    try t.stream.synchronize();
    const got_bf = try readU16(t, y_bf.ptr, rows * n);
    defer gpa.free(got_bf);
    const got_f32 = try readF32(t, y_f32.ptr, rows * n);
    defer gpa.free(got_f32);

    var dxh = try t.alloc(rows * k * 2);
    defer dxh.free();
    var ref_bf = try t.alloc(rows * n * 2);
    defer ref_bf.free();
    var ref_f32 = try t.alloc(rows * n * 4);
    defer ref_f32.free();
    const h = mat.proj.exl3.?;
    try launches.rotIn(&t.on, at(dx), 2, h.suh, at(dxh), rows, k, t.stream.handle);
    try launches.linear(&t.on, at(dxh), launches.stored(h.trellis, h.halves, n), h.svh, at(ref_bf), 2, rows, k, n, t.stream.handle);
    try launches.linear(&t.on, at(dxh), launches.stored(h.trellis, h.halves, n), h.svh, at(ref_f32), 0, rows, k, n, t.stream.handle);
    try t.stream.synchronize();
    const want_bf = try rig.download(u16, ref_bf);
    defer gpa.free(want_bf);
    const want_f32 = try rig.download(f32, ref_f32);
    defer gpa.free(want_f32);
    try std.testing.expectEqualSlices(u16, want_bf, got_bf);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want_f32), std.mem.sliceAsBytes(got_f32));

    // EXL3 plain fp16 linear via ops.project
    const w_f16 = try base.randomHalves(&rng, 64 * k);
    defer gpa.free(w_f16);
    var dw = try t.upload(w_f16);
    defer dw.free();
    const plain_proj: quant.Projection = .{ .n = 64, .k = k, .handle = .{ .dense = .{ .weight = at(dw), .dtype = .f16 } } };
    const yp = try o.project(.{ .ptr = at(dx), .kind = .bf16 }, plain_proj, rows, true);
    var ref_p = try t.alloc(rows * 64 * 4);
    defer ref_p.free();
    try launches.plain(&t.on, at(dx), 2, at(dw), at(ref_p), 0, rows, 64, k, t.stream.handle);
    try t.stream.synchronize();
    const got_p = try readF32(t, yp.ptr, rows * 64);
    defer gpa.free(got_p);
    const want_p = try rig.download(f32, ref_p);
    defer gpa.free(want_p);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want_p), std.mem.sliceAsBytes(got_p));
}

test "moe.run EXL3 independent formula accuracy and TP remap parity" {
    const t = try Rig.open(16 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0xE3A402 };
    const rows = 3;
    const d = 256;
    const w = 128;
    const experts: u32 = 4;
    const top_k = 2;

    var r_gate = try TrellisBuf.upload(t, &rng, 8, experts, d, w);
    defer r_gate.free();
    var r_up = try TrellisBuf.upload(t, &rng, 8, experts, d, w);
    defer r_up.free();
    var r_down = try TrellisBuf.upload(t, &rng, 8, experts, w, d);
    defer r_down.free();
    var s_gate = try TrellisBuf.upload(t, &rng, 8, 1, d, w);
    defer s_gate.free();
    var s_up = try TrellisBuf.upload(t, &rng, 8, 1, d, w);
    defer s_up.free();
    var s_down = try TrellisBuf.upload(t, &rng, 8, 1, w, d);
    defer s_down.free();

    const router = try gpa.alloc(f32, (experts + 1) * d);
    defer gpa.free(router);
    for (router) |*v| v.* = rng.unit() * 0.25;
    var drouter = try t.upload(router);
    defer drouter.free();
    const x_bf = try gpa.alloc(u16, rows * d);
    defer gpa.free(x_bf);
    for (x_bf) |*v| v.* = rig.bf16Bits(rng.unit() * 0.5);
    var dx = try t.upload(x_bf);
    defer dx.free();

    const stacks: moe_exl3.Stacks = .{
        .routed = .{ .gate = r_gate.proj, .up = r_up.proj, .down = r_down.proj },
        .shared = .{ .gate = s_gate.proj, .up = s_up.proj, .down = s_down.proj },
    };
    const rcfg: moe.Routed = .{
        .rows32 = at(drouter),
        .top_k = top_k,
        .rows = experts + 1,
        .exact = true,
        .experts = .{ .fused = r_gate.proj, .down = r_down.proj, .count = experts, .width = w, .dims = d, .exl3 = stacks },
    };
    const o = t.ops(&t.on);
    try std.testing.expectError(error.BadShape, moe.run(o, .bf16, rcfg, .{ .ptr = at(dx), .kind = .bf16 }, 0, false));
    try std.testing.expectError(error.BadShape, moe.parts(o, .bf16, rcfg, .{ .ptr = at(dx), .kind = .bf16 }, rows));

    const out = try moe.run(o, .bf16, rcfg, .{ .ptr = at(dx), .kind = .bf16 }, rows, false);
    try t.stream.synchronize();
    const got = try readU16(t, out.ptr, rows * d);
    defer gpa.free(got);

    // Reference: route via moeRouterRows + moeSelect, run each picked expert and shared expert through ops.project
    t.arena.reset();
    const slots = top_k + 1;
    const logits_ptr = try o.arena.of(f32, rows * (experts + 1));
    const pick_ptr = try o.arena.of(i32, rows * slots);
    const wts_ptr = try o.arena.of(f32, rows * slots);
    try o.moeRouterRows(.{ .ptr = at(dx), .kind = .bf16 }, at(drouter), 0, logits_ptr, rows, d, experts + 1);
    try o.moeSelect(logits_ptr, pick_ptr, wts_ptr, null, 0, rows, experts, top_k);
    try t.stream.synchronize();
    const picks = try gpa.alloc(i32, rows * slots);
    defer gpa.free(picks);
    try runtime.check(t.r.api.hipMemcpyDtoH(std.mem.sliceAsBytes(picks).ptr, @ptrFromInt(pick_ptr), picks.len * 4));
    const wts = try readF32(t, wts_ptr, rows * slots);
    defer gpa.free(wts);

    const runOne = struct {
        fn expert(r_rig: *Rig, x_ptr: u64, gp: quant.Projection, up: quant.Projection, dp: quant.Projection, e: usize) ![]f32 {
            r_rig.arena.reset();
            const op = r_rig.ops(&r_rig.on);
            const g_ex = gp.exl3.?;
            const u_ex = up.exl3.?;
            const d_ex = dp.exl3.?;
            const g_step = launches.expertWords(g_ex.halves, gp.k, gp.n) * 4;
            const d_step = launches.expertWords(d_ex.halves, dp.k, dp.n) * 4;
            const g1: quant.Projection = .{ .n = gp.n, .k = gp.k, .exl3 = .{
                .trellis = g_ex.trellis + e * g_step,
                .suh = g_ex.suh + e * gp.k * 2,
                .svh = g_ex.svh + e * gp.n * 2,
                .halves = g_ex.halves,
            } };
            const up1: quant.Projection = .{ .n = up.n, .k = up.k, .exl3 = .{
                .trellis = u_ex.trellis + e * g_step,
                .suh = u_ex.suh + e * up.k * 2,
                .svh = u_ex.svh + e * up.n * 2,
                .halves = u_ex.halves,
            } };
            const d1: quant.Projection = .{ .n = dp.n, .k = dp.k, .exl3 = .{
                .trellis = d_ex.trellis + e * d_step,
                .suh = d_ex.suh + e * dp.k * 2,
                .svh = d_ex.svh + e * dp.n * 2,
                .halves = d_ex.halves,
            } };
            const g_out = try op.project(.{ .ptr = x_ptr, .kind = .bf16 }, g1, 1, true);
            const u_out = try op.project(.{ .ptr = x_ptr, .kind = .bf16 }, up1, 1, true);
            try r_rig.stream.synchronize();
            const gv = try readF32(r_rig, g_out.ptr, gp.n);
            defer gpa.free(gv);
            const uv = try readF32(r_rig, u_out.ptr, up.n);
            defer gpa.free(uv);
            const act = try gpa.alloc(u16, gp.n);
            defer gpa.free(act);
            for (act, gv, uv) |*a, g_val, u_val| {
                const silu: f32 = g_val / (1.0 + @exp(-g_val));
                a.* = @bitCast(@as(f16, @floatCast(silu * u_val)));
            }
            var dact = try r_rig.upload(act);
            defer dact.free();
            const y_out = try op.project(.{ .ptr = at(dact), .kind = .f16 }, d1, 1, true);
            try r_rig.stream.synchronize();
            return readF32(r_rig, y_out.ptr, dp.n);
        }
    }.expert;

    var max_rel: f64 = 0;
    var max_abs: f64 = 0;
    var peak: f64 = 0;
    var bad_ulps: usize = 0;
    for (0..rows) |r_idx| {
        const x_row = at(dx) + r_idx * d * 2;
        const sh = try runOne(t, x_row, s_gate.proj, s_up.proj, s_down.proj, 0);
        defer gpa.free(sh);
        var acc: [d]f32 = @splat(0);
        for (0..top_k) |s_idx| {
            const p = r_idx * slots + s_idx;
            const e: usize = @intCast(picks[p]);
            const ev = try runOne(t, x_row, r_gate.proj, r_up.proj, r_down.proj, e);
            defer gpa.free(ev);
            for (&acc, ev) |*a, v| a.* += wts[p] * v;
        }
        const sg = wts[r_idx * slots + top_k];
        for (&acc, sh, 0..) |a, sv, c| {
            const want_f32: f32 = a + sg * sv;
            const want_bf = rig.bf16Bits(want_f32);
            const have_bf = got[r_idx * d + c];
            const diff_u: i32 = @as(i32, have_bf) - @as(i32, want_bf);
            if (@abs(diff_u) > 1) bad_ulps += 1;
            const want: f64 = @floatCast(want_f32);
            const have = rig.bf16Value(have_bf);
            const err = @abs(have - want);
            max_abs = @max(max_abs, err);
            peak = @max(peak, @abs(want));
            max_rel = @max(max_rel, err / @max(@abs(want), 1.0));
        }
    }
    if (bad_ulps > 0 or max_rel > 1e-2) {
        std.debug.print("moe_exl3: bad_ulps={d} max_abs={e:.3} max_rel={e:.3} peak={e:.3}\n", .{ bad_ulps, max_abs, max_rel, peak });
        return error.TestUnexpectedResult;
    }

    // Two-rank TP remap: split routed experts across 2 ranks (rank 0 holds shared) and verify summed fp32 shares.
    const half: u32 = experts / 2;
    const remap0 = [_]i32{ 0, 1, -1, -1, -1 };
    const remap1 = [_]i32{ -1, -1, 0, 1, -1 };
    var dremap0 = try t.upload(&remap0);
    defer dremap0.free();
    var dremap1 = try t.upload(&remap1);
    defer dremap1.free();
    const sliceRank = struct {
        fn part(proj: quant.Projection, off: usize, cnt: u32) quant.Projection {
            const ex = proj.exl3.?;
            const step = launches.expertWords(ex.halves, proj.k, proj.n) * 4;
            return .{ .n = proj.n, .k = proj.k, .exl3 = .{
                .trellis = ex.trellis + off * step,
                .suh = ex.suh + off * proj.k * 2,
                .svh = ex.svh + off * proj.n * 2,
                .halves = ex.halves,
                .experts = cnt,
            } };
        }
    }.part;
    var r0 = rcfg;
    r0.remap = at(dremap0);
    r0.experts.count = half;
    r0.experts.exl3 = .{
        .routed = .{ .gate = sliceRank(r_gate.proj, 0, half), .up = sliceRank(r_up.proj, 0, half), .down = sliceRank(r_down.proj, 0, half) },
        .shared = stacks.shared,
    };
    var r1 = rcfg;
    r1.remap = at(dremap1);
    r1.experts.count = half;
    r1.experts.exl3 = .{
        .routed = .{ .gate = sliceRank(r_gate.proj, half, half), .up = sliceRank(r_up.proj, half, half), .down = sliceRank(r_down.proj, half, half) },
        .shared = null,
    };
    t.arena.reset();
    const s0 = try moe.run(o, .bf16, r0, .{ .ptr = at(dx), .kind = .bf16 }, rows, false);
    try std.testing.expectEqual(ops.Kind.f32, s0.kind);
    try t.stream.synchronize();
    const share0 = try readF32(t, s0.ptr, rows * d);
    defer gpa.free(share0);
    t.arena.reset();
    const s1 = try moe.run(o, .bf16, r1, .{ .ptr = at(dx), .kind = .bf16 }, rows, false);
    try std.testing.expectEqual(ops.Kind.f32, s1.kind);
    try t.stream.synchronize();
    const share1 = try readF32(t, s1.ptr, rows * d);
    defer gpa.free(share1);
    var tp_bad: usize = 0;
    for (share0, share1, got) |a0, a1, want_bf| {
        const tp_bf = rig.bf16Bits(a0 + a1);
        const diff_u: i32 = @as(i32, tp_bf) - @as(i32, want_bf);
        if (@abs(diff_u) > 1) tp_bad += 1;
    }
    try std.testing.expectEqual(@as(usize, 0), tp_bad);
}

test {
    _ = @import("exl3_serial.zig");
}
