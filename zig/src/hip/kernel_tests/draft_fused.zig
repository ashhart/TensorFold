//! Bit-exact GPU parity of the fused BF16 DFlash2 drafter kernels against their unfused ops/act and ops/rope paths.
const std = @import("std");
const rig = @import("rig.zig");
const draft = @import("../ops/draft.zig");
const subgrid = @import("draft_subgrid.zig");
const Tensor = @import("../ops/types.zig").Tensor;
const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

fn fillRandomBf16(t: *const Rig, rng: *rig.Rng, n: usize, scale: f32) ![]u16 {
    const out = try gpa.alloc(u16, n);
    for (out) |*h| h.* = subgrid.bitsOf(t, rng.unit() * scale);
    return out;
}

fn fillRandomF32(rng: *rig.Rng, n: usize, lo: f32, span: f32) ![]f32 {
    const out = try gpa.alloc(f32, n);
    for (out) |*v| v.* = lo + (rng.unit() * 0.5 + 0.5) * span;
    return out;
}

test "tf_draft_rms matches unfused o.rms bit-for-bit including the D=256 stride-32 witness" {
    const t = try Rig.open(4 << 20);
    defer t.close();
    if (!t.bf16 or !draft.fastBf16Fits(256)) return error.SkipZigTest;
    const o = t.ops(&t.on);

    // D=256 witness (1 at 0, 2^-12 at 32 & 96), w[0]=1+3*2^-8: prior rounds 0x4182, FMA/contig-8 flips 0x4181.
    const wd: usize = 256;
    const wx = try gpa.alloc(u16, wd);
    defer gpa.free(wx);
    @memset(wx, 0);
    wx[0] = subgrid.bitsOf(t, 1.0);
    wx[32] = subgrid.bitsOf(t, 0x1p-12);
    wx[96] = subgrid.bitsOf(t, 0x1p-12);
    const ww = try gpa.alloc(f32, wd);
    defer gpa.free(ww);
    @memset(ww, 1.0);
    ww[0] = 1.0 + 3.0 * 0x1p-8;
    var dwx = try t.upload(wx);
    defer dwx.free();
    var dww = try t.upload(ww);
    defer dww.free();
    var out_ref = try t.alloc(wd * 2);
    defer out_ref.free();
    var out_fused = try t.alloc(wd * 2);
    defer out_fused.free();
    try o.rms(.{ .ptr = at(dwx), .kind = .bf16 }, at(dww), .{ .ptr = at(out_ref), .kind = .bf16 }, 1, wd, 0.0);
    try draft.rms(o, .{ .ptr = at(dwx), .kind = .bf16 }, at(dww), .{ .ptr = at(out_fused), .kind = .bf16 }, 1, wd, 0.0);
    try t.stream.synchronize();
    const got_ref = try rig.download(u16, out_ref);
    defer gpa.free(got_ref);
    const got_fused = try rig.download(u16, out_fused);
    defer gpa.free(got_fused);
    try std.testing.expectEqual(@as(u16, 0x4182), got_ref[0]);
    try std.testing.expectEqualSlices(u16, got_ref, got_fused);

    var rng: rig.Rng = .{ .state = 0xDF01 };
    for ([_]usize{ 256, 5120 }) |d| {
        const rows: usize = 4;
        const x = try fillRandomBf16(t, &rng, rows * d, 3.0);
        defer gpa.free(x);
        const w = try fillRandomF32(&rng, d, 0.5, 1.0);
        defer gpa.free(w);
        var dx = try t.upload(x);
        defer dx.free();
        var dw = try t.upload(w);
        defer dw.free();
        var r_buf = try t.alloc(rows * d * 2);
        defer r_buf.free();
        var f_buf = try t.alloc(rows * d * 2);
        defer f_buf.free();
        try o.rms(.{ .ptr = at(dx), .kind = .bf16 }, at(dw), .{ .ptr = at(r_buf), .kind = .bf16 }, rows, d, 1e-6);
        try draft.rms(o, .{ .ptr = at(dx), .kind = .bf16 }, at(dw), .{ .ptr = at(f_buf), .kind = .bf16 }, rows, d, 1e-6);
        try t.stream.synchronize();
        const r_out = try rig.download(u16, r_buf);
        defer gpa.free(r_out);
        const f_out = try rig.download(u16, f_buf);
        defer gpa.free(f_out);
        try std.testing.expectEqualSlices(u16, r_out, f_out);
    }
}

test "tf_draft_dyn_conv_rms and tf_draft_dyn_conv_mask_rms match unfused conv + mask + o.rms bit-for-bit" {
    const t = try Rig.open(4 << 20);
    defer t.close();
    if (!t.bf16 or !draft.fastBf16Fits(512)) return error.SkipZigTest;
    const o = t.ops(&t.on);
    var rng: rig.Rng = .{ .state = 0xDF02 };
    const streams: usize = 2;
    const block: usize = 8;
    const rows = streams * block;
    const d: usize = 512;
    const group: usize = 16;
    const groups = d / group;
    const eps: f32 = 1e-6;

    const x = try fillRandomBf16(t, &rng, rows * d, 2.0);
    defer gpa.free(x);
    const dyn = try fillRandomBf16(t, &rng, rows * 4 * groups, 1.0);
    defer gpa.free(dyn);
    const res = try fillRandomBf16(t, &rng, rows * d, 3.0);
    defer gpa.free(res);
    const base = try fillRandomF32(&rng, 4 * d, -0.5, 1.0);
    defer gpa.free(base);
    const w = try fillRandomF32(&rng, d, 0.5, 1.0);
    defer gpa.free(w);

    var dx = try t.upload(x);
    defer dx.free();
    var ddyn = try t.upload(dyn);
    defer ddyn.free();
    var dres = try t.upload(res);
    defer dres.free();
    var dbase = try t.upload(base);
    defer dbase.free();
    var dw = try t.upload(w);
    defer dw.free();

    var h_ref = try t.alloc(rows * d * 2);
    defer h_ref.free();
    var x_ref = try t.alloc(rows * d * 2);
    defer x_ref.free();
    var h_fused = try t.alloc(rows * d * 2);
    defer h_fused.free();
    var x_fused = try t.alloc(rows * d * 2);
    defer x_fused.free();

    const xt: Tensor = .{ .ptr = at(dx), .kind = .bf16 };
    const dynt: Tensor = .{ .ptr = at(ddyn), .kind = .bf16 };
    const rest: Tensor = .{ .ptr = at(dres), .kind = .bf16 };
    try draft.dynConv(o, xt, dynt, at(dbase), rest, .{ .ptr = at(h_ref), .kind = .bf16 }, rows, d, group, 1, block);
    try o.rms(.{ .ptr = at(h_ref), .kind = .bf16 }, at(dw), .{ .ptr = at(x_ref), .kind = .bf16 }, rows, d, eps);
    try draft.dynConvRms(o, xt, dynt, at(dbase), rest, at(dw), .{ .ptr = at(h_fused), .kind = .bf16 }, .{ .ptr = at(x_fused), .kind = .bf16 }, rows, d, group, block, eps);

    const out_rows = streams * (block - 1);
    var m_tmp = try t.alloc(out_rows * d * 2);
    defer m_tmp.free();
    var m_ref = try t.alloc(out_rows * d * 2);
    defer m_ref.free();
    var m_fused = try t.alloc(out_rows * d * 2);
    defer m_fused.free();
    try draft.maskRows(o, .{ .ptr = at(h_ref), .kind = .bf16 }, .{ .ptr = at(m_tmp), .kind = .bf16 }, streams, d, block);
    try o.rms(.{ .ptr = at(m_tmp), .kind = .bf16 }, at(dw), .{ .ptr = at(m_ref), .kind = .bf16 }, out_rows, d, eps);
    try draft.dynConvMaskRms(o, xt, dynt, at(dbase), rest, at(dw), .{ .ptr = at(m_fused), .kind = .bf16 }, streams, d, group, block, eps);
    try t.stream.synchronize();

    const gh_ref = try rig.download(u16, h_ref);
    defer gpa.free(gh_ref);
    const gh_fused = try rig.download(u16, h_fused);
    defer gpa.free(gh_fused);
    const gx_ref = try rig.download(u16, x_ref);
    defer gpa.free(gx_ref);
    const gx_fused = try rig.download(u16, x_fused);
    defer gpa.free(gx_fused);
    const gm_ref = try rig.download(u16, m_ref);
    defer gpa.free(gm_ref);
    const gm_fused = try rig.download(u16, m_fused);
    defer gpa.free(gm_fused);
    try std.testing.expectEqualSlices(u16, gh_ref, gh_fused);
    try std.testing.expectEqualSlices(u16, gx_ref, gx_fused);
    try std.testing.expectEqualSlices(u16, gm_ref, gm_fused);
}

test "tf_draft_qk_rope matches unfused o.qkRope bit-for-bit across small and large positions" {
    const t = try Rig.open(4 << 20);
    defer t.close();
    if (!t.bf16 or !draft.fastBf16Fits(128)) return error.SkipZigTest;
    const o = t.ops(&t.on);
    var rng: rig.Rng = .{ .state = 0xDF03 };
    const rows: usize = 4;
    const q_heads: usize = 32;
    const kv_heads: usize = 8;
    const hd: usize = draft.head;
    const eps: f32 = 1e-6;
    const theta: f32 = 1_000_000.0;

    const q = try fillRandomBf16(t, &rng, rows * q_heads * hd, 2.5);
    defer gpa.free(q);
    const k = try fillRandomBf16(t, &rng, rows * kv_heads * hd, 2.5);
    defer gpa.free(k);
    const qw = try fillRandomF32(&rng, hd, 0.5, 1.0);
    defer gpa.free(qw);
    const kw = try fillRandomF32(&rng, hd, 0.5, 1.0);
    defer gpa.free(kw);
    const pos = [_]i32{ 0, 17, 2048, 32768 };

    var dq = try t.upload(q);
    defer dq.free();
    var dk = try t.upload(k);
    defer dk.free();
    var dqw = try t.upload(qw);
    defer dqw.free();
    var dkw = try t.upload(kw);
    defer dkw.free();
    var dpos = try t.upload(&pos);
    defer dpos.free();

    var q_ref = try t.alloc(rows * q_heads * hd * 4);
    defer q_ref.free();
    var k_ref = try t.alloc(rows * kv_heads * hd * 4);
    defer k_ref.free();
    var q_fused = try t.alloc(rows * q_heads * hd * 4);
    defer q_fused.free();
    var k_fused = try t.alloc(rows * kv_heads * hd * 4);
    defer k_fused.free();

    try o.qkRope(.{ .ptr = at(dq), .kind = .bf16 }, q_heads * hd, hd, at(dqw), eps, rows, q_heads, hd, hd, theta, at(dpos), at(q_ref), null, 0);
    try o.qkRope(.{ .ptr = at(dk), .kind = .bf16 }, kv_heads * hd, hd, at(dkw), eps, rows, kv_heads, hd, hd, theta, at(dpos), at(k_ref), null, 0);
    try draft.qkRope(o, .{ .ptr = at(dq), .kind = .bf16 }, .{ .ptr = at(dk), .kind = .bf16 }, at(dqw), at(dkw), eps, rows, q_heads, kv_heads, theta, at(dpos), at(q_fused), at(k_fused));
    try t.stream.synchronize();

    const gq_ref = try rig.download(u32, q_ref);
    defer gpa.free(gq_ref);
    const gq_fused = try rig.download(u32, q_fused);
    defer gpa.free(gq_fused);
    const gk_ref = try rig.download(u32, k_ref);
    defer gpa.free(gk_ref);
    const gk_fused = try rig.download(u32, k_fused);
    defer gpa.free(gk_fused);
    try std.testing.expectEqualSlices(u32, gq_ref, gq_fused);
    try std.testing.expectEqualSlices(u32, gk_ref, gk_fused);
}
