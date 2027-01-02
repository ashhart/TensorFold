//! GPU byte tests of the gfx12 opt-in DFlash2 WMMA12 tiles, packed_w12 layout, and fused conv/RMS passes vs parts.
const std = @import("std");
const rig = @import("rig.zig");
const draft = @import("../ops/draft.zig");
const Tensor = @import("../ops/types.zig").Tensor;
const Projection = @import("core").quant.Projection;
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;
const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

const eps: f32 = 1e-6;

fn rand16(rng: *rig.Rng, n: usize, scale: f32) ![]u16 {
    const out = try gpa.alloc(u16, n);
    for (out) |*x| x.* = rig.bf16Bits(rng.unit() * scale);
    return out;
}

fn randF32(rng: *rig.Rng, n: usize, bias: f32, scale: f32) ![]f32 {
    const out = try gpa.alloc(f32, n);
    for (out) |*x| x.* = bias + rng.unit() * scale;
    return out;
}

fn view(t: *Rig, ptr: u64, len: usize) DeviceBuffer {
    return .{ .r = &t.r, .ptr = @ptrFromInt(ptr), .len = len };
}

fn expectSame(a: DeviceBuffer, b: DeviceBuffer) !void {
    const x = try rig.download(u16, a);
    defer gpa.free(x);
    const y = try rig.download(u16, b);
    defer gpa.free(y);
    try std.testing.expectEqualSlices(u16, x, y);
}

fn expectSameSlice(t: *Rig, a: u64, b: u64, count: usize) !void {
    try expectSame(view(t, a, count * 2), view(t, b, count * 2));
}

fn makeProj(r: *Rig, g: *rig.Rng, n_out: usize, k_in: usize, out_bufs: *[3]DeviceBuffer) !Projection {
    const words = try gpa.alloc(u32, n_out * k_in / 8);
    defer gpa.free(words);
    for (words) |*w| w.* = @truncate(g.next());
    const scales = try rand16(g, n_out * k_in / 64, 0.02);
    defer gpa.free(scales);
    const biases = try rand16(g, n_out * k_in / 64, 0.1);
    defer gpa.free(biases);
    out_bufs[0] = try r.upload(words);
    out_bufs[1] = try r.upload(scales);
    out_bufs[2] = try r.upload(biases);
    return .{ .n = @intCast(n_out), .k = @intCast(k_in), .handle = .{ .mlx = .{ .words = at(out_bufs[0]), .scale = at(out_bufs[1]), .bias = at(out_bufs[2]), .tables = .bf16, .bits = 4, .group = 64 } } };
}

fn uploadPackedPair(t: *Rig, rng: *rig.Rng, n: usize, k: usize, bufs: *[6]DeviceBuffer) !struct { Projection, Projection } {
    const groups = k / 64;
    const words = try gpa.alloc(u32, n * k / 8);
    defer gpa.free(words);
    for (words) |*w| w.* = @truncate(rng.next());
    const scales = try rand16(rng, n * groups, 0.02);
    defer gpa.free(scales);
    const biases = try rand16(rng, n * groups, 0.1);
    defer gpa.free(biases);
    const pw = try gpa.alloc(u32, words.len);
    defer gpa.free(pw);
    const ps = try gpa.alloc(u16, scales.len);
    defer gpa.free(ps);
    const pb = try gpa.alloc(u16, biases.len);
    defer gpa.free(pb);
    for (0..n / 16) |nt| for (0..groups) |g| {
        for (0..2) |rh| for (0..16) |cl| {
            const dst = ((nt * groups + g) * 32 + rh * 16 + cl) * 4;
            @memcpy(pw[dst..][0..4], words[(nt * 16 + cl) * (k / 8) + g * 8 + rh * 4 ..][0..4]);
        };
        for (0..16) |cl| {
            ps[(nt * groups + g) * 16 + cl] = scales[(nt * 16 + cl) * groups + g];
            pb[(nt * groups + g) * 16 + cl] = biases[(nt * 16 + cl) * groups + g];
        }
    };
    bufs.* = .{ try t.upload(words), try t.upload(scales), try t.upload(biases), try t.upload(pw), try t.upload(ps), try t.upload(pb) };
    return .{
        .{ .n = @intCast(n), .k = @intCast(k), .handle = .{ .mlx = .{ .words = at(bufs[0]), .scale = at(bufs[1]), .bias = at(bufs[2]), .tables = .bf16, .bits = 4, .group = 64 } } },
        .{ .n = @intCast(n), .k = @intCast(k), .handle = .{ .mlx = .{ .words = at(bufs[3]), .scale = at(bufs[4]), .bias = at(bufs[5]), .tables = .bf16, .bits = 4, .group = 64, .packed_w12 = true } } },
    };
}

test "the WMMA gate/up pair with silu as its epilogue equals the group launch then siluMul" {
    const t = try Rig.open(1 << 26);
    defer t.close();
    if (t.on.affine.wmma12 == null) return error.SkipZigTest;
    var o = t.ops(&t.on);
    o.draft = true;
    var rng: rig.Rng = .{ .state = 0xD7A3 };
    const n = 512;
    const k = 2048;
    const most = 32;
    const hx = try rand16(&rng, most * k, 1.0);
    defer gpa.free(hx);
    var dx = try t.upload(hx);
    defer dx.free();
    var ps: [2]Projection = undefined;
    var bufs: [6]DeviceBuffer = undefined;
    defer for (&bufs) |*b| b.free();
    for (&ps, 0..) |*p, i| p.* = try makeProj(t, &rng, n, k, bufs[3 * i ..][0..3]);
    for ([_]usize{ 1, 7, 16, 24 }) |m| {
        t.arena.reset();
        const x: Tensor = .{ .ptr = at(dx), .kind = .bf16 };
        var outs: [4]Tensor = undefined;
        if (!try o.projectGroup(x, &ps, m, &outs)) return error.SkipZigTest;
        const ref: Tensor = .{ .ptr = try o.arena.take(m * n * 2), .kind = .bf16 };
        try o.siluMul(outs[0], outs[1], ref, m * n);
        const got = (try o.projectPairSilu(x, ps[0], ps[1], m)) orelse return error.SkipZigTest;
        try t.stream.synchronize();
        try expectSameSlice(t, ref.ptr, got.ptr, m * n);
    }
}

test "fused WMMA conv/rms/dynconv launches match unfused project + dynConv + rms byte for byte" {
    const t = try Rig.open(1 << 26);
    defer t.close();
    if (t.on.affine.wmma12 == null) return error.SkipZigTest;
    var o = t.ops(&t.on);
    o.draft = true;
    var rng: rig.Rng = .{ .state = 0xD7A5 };
    const m = 8;
    const block = 8;
    const d = 1024;
    const group = 16;
    const groups = d / group;
    const dyn_n = 4 * groups;
    var pbufs: [3]DeviceBuffer = undefined;
    const down_p = try makeProj(t, &rng, d, d, &pbufs);
    defer for (&pbufs) |*b| b.free();
    var cbufs: [3]DeviceBuffer = undefined;
    const conv_p = try makeProj(t, &rng, dyn_n, d, &cbufs);
    defer for (&cbufs) |*b| b.free();

    const hact = try rand16(&rng, m * d, 0.8);
    defer gpa.free(hact);
    const hpdyn = try rand16(&rng, m * dyn_n, 0.4);
    defer gpa.free(hpdyn);
    const hres = try rand16(&rng, m * d, 0.8);
    defer gpa.free(hres);
    const hpbase = try randF32(&rng, 4 * d, 0.0, 0.4);
    defer gpa.free(hpbase);
    const hcbase = try randF32(&rng, 4 * d, 0.0, 0.4);
    defer gpa.free(hcbase);
    const hnw = try randF32(&rng, d, 1.0, 0.2);
    defer gpa.free(hnw);
    var dact = try t.upload(hact);
    defer dact.free();
    var dpdyn = try t.upload(hpdyn);
    defer dpdyn.free();
    var dres = try t.upload(hres);
    defer dres.free();
    var dpbase = try t.upload(hpbase);
    defer dpbase.free();
    var dcbase = try t.upload(hcbase);
    defer dcbase.free();
    var dnw = try t.upload(hnw);
    defer dnw.free();

    t.arena.reset();
    const act: Tensor = .{ .ptr = at(dact), .kind = .bf16 };
    const pdyn: Tensor = .{ .ptr = at(dpdyn), .kind = .bf16 };
    const res: Tensor = .{ .ptr = at(dres), .kind = .bf16 };
    const down_ref = try o.project(act, down_p, m, false);
    const h_ref: Tensor = .{ .ptr = try o.arena.take(m * d * 2), .kind = .bf16 };
    const x_ref: Tensor = .{ .ptr = try o.arena.take(m * d * 2), .kind = .bf16 };
    try draft.dynConv(o, down_ref, pdyn, at(dpbase), res, h_ref, m, d, group, 1, block);
    try o.rms(h_ref, at(dnw), x_ref, m, d, eps);
    const dyn_ref = try o.project(x_ref, conv_p, m, false);
    const xin_ref: Tensor = .{ .ptr = try o.arena.take(m * d * 2), .kind = .bf16 };
    try draft.dynConv(o, x_ref, dyn_ref, at(dcbase), null, xin_ref, m, d, group, 0, block);

    // 1. projectN1RmsDynConv
    const h_got: Tensor = .{ .ptr = try o.arena.take(m * d * 2), .kind = .bf16 };
    const x_got: Tensor = .{ .ptr = try o.arena.take(m * d * 2), .kind = .bf16 };
    const xin_got: Tensor = .{ .ptr = try o.arena.take(m * d * 2), .kind = .bf16 };
    const dyn_got = (try draft.projectN1RmsDynConv(o, act, down_p, pdyn, at(dpbase), res, at(dnw), h_got, x_got, conv_p, at(dcbase), xin_got, null, m, d, group, block, eps)) orelse return error.SkipZigTest;
    try t.stream.synchronize();
    try expectSameSlice(t, h_ref.ptr, h_got.ptr, m * d);
    try expectSameSlice(t, x_ref.ptr, x_got.ptr, m * d);
    try expectSameSlice(t, xin_ref.ptr, xin_got.ptr, m * d);
    const dr = try rig.download(u16, view(t, dyn_ref.ptr, m * dyn_n * 2));
    defer gpa.free(dr);
    const dg = try rig.download(u16, view(t, dyn_got.ptr, m * dyn_n * 2));
    defer gpa.free(dg);
    for (0..m) |r| try std.testing.expectEqualSlices(u16, dr[r * dyn_n + 2 * groups ..][0 .. 2 * groups], dg[r * dyn_n + 2 * groups ..][0 .. 2 * groups]);

    // 2. rmsProjectDynConv (no prev conv: RMS of down_ref -> conv_p -> dynConv b0)
    const x2_ref: Tensor = .{ .ptr = try o.arena.take(m * d * 2), .kind = .bf16 };
    try o.rms(down_ref, at(dnw), x2_ref, m, d, eps);
    const dyn2_ref = try o.project(x2_ref, conv_p, m, false);
    const xin2_ref: Tensor = .{ .ptr = try o.arena.take(m * d * 2), .kind = .bf16 };
    try draft.dynConv(o, x2_ref, dyn2_ref, at(dcbase), null, xin2_ref, m, d, group, 0, block);
    const x2_got: Tensor = .{ .ptr = try o.arena.take(m * d * 2), .kind = .bf16 };
    const xin2_got: Tensor = .{ .ptr = try o.arena.take(m * d * 2), .kind = .bf16 };
    _ = (try draft.rmsProjectDynConv(o, down_ref, at(dnw), x2_got, conv_p, at(dcbase), xin2_got, null, m, d, group, block, eps)) orelse return error.SkipZigTest;
    try t.stream.synchronize();
    try expectSameSlice(t, x2_ref.ptr, x2_got.ptr, m * d);
    try expectSameSlice(t, xin2_ref.ptr, xin2_got.ptr, m * d);

    // 3. projectN1RmsTail with skip_first=true (last-layer final_norm + maskRows)
    const packed_ref: Tensor = .{ .ptr = try o.arena.take((block - 1) * d * 2), .kind = .bf16 };
    try draft.maskRows(o, x_ref, packed_ref, 1, d, block);
    const packed_got: Tensor = .{ .ptr = try o.arena.take((block - 1) * d * 2), .kind = .bf16 };
    if (!try draft.projectN1RmsTail(o, act, down_p, pdyn, at(dpbase), res, at(dnw), null, packed_got, m, d, group, block, true, eps)) return error.SkipZigTest;
    try t.stream.synchronize();
    try expectSameSlice(t, packed_ref.ptr, packed_got.ptr, (block - 1) * d);

    // 4. projectN1RmsTail with plain RMS (no prev conv, skip_first=false, absorb fc+hidden_norm)
    const fc_got: Tensor = .{ .ptr = try o.arena.take(m * d * 2), .kind = .bf16 };
    if (!try draft.projectN1RmsTail(o, act, down_p, null, 0, null, at(dnw), null, fc_got, m, d, 0, 0, false, eps)) return error.SkipZigTest;
    try t.stream.synchronize();
    try expectSameSlice(t, x2_ref.ptr, fc_got.ptr, m * d);
}

test "packed_w12 layout matches unpacked affine_wmma12 byte for byte across project, projectInto, group, and pairSilu" {
    const t = try Rig.open(1 << 26);
    defer t.close();
    if (t.on.affine.wmma12 == null) return error.SkipZigTest;
    var o = t.ops(&t.on);
    o.draft = true;
    var rng: rig.Rng = .{ .state = 0xD7A6 };
    const m = 12;
    const n = 256;
    const k = 1024;
    const hx = try rand16(&rng, m * k, 1.0);
    defer gpa.free(hx);
    var dx = try t.upload(hx);
    defer dx.free();
    var plain: [2]Projection = undefined;
    var packed_p: [2]Projection = undefined;
    var bufs: [12]DeviceBuffer = undefined;
    defer for (&bufs) |*b| b.free();
    for (0..2) |i| plain[i], packed_p[i] = try uploadPackedPair(t, &rng, n, k, bufs[6 * i ..][0..6]);
    const x: Tensor = .{ .ptr = at(dx), .kind = .bf16 };
    t.arena.reset();
    const s_ref = try o.project(x, plain[0], m, false);
    const s_got = try o.project(x, packed_p[0], m, false);
    const into_ref: Tensor = .{ .ptr = try o.arena.take(m * n * 2), .kind = .bf16 };
    const into_got: Tensor = .{ .ptr = try o.arena.take(m * n * 2), .kind = .bf16 };
    try std.testing.expect(try o.projectInto(x, plain[0], m, into_ref));
    try std.testing.expect(try o.projectInto(x, packed_p[0], m, into_got));
    var g_ref: [4]Tensor = undefined;
    var g_got: [4]Tensor = undefined;
    if (!try o.projectGroup(x, &plain, m, &g_ref)) return error.SkipZigTest;
    if (!try o.projectGroup(x, &packed_p, m, &g_got)) return error.SkipZigTest;
    const p_ref = (try o.projectPairSilu(x, plain[0], plain[1], m)) orelse return error.SkipZigTest;
    const p_got = (try o.projectPairSilu(x, packed_p[0], packed_p[1], m)) orelse return error.SkipZigTest;
    try t.stream.synchronize();
    try expectSameSlice(t, s_ref.ptr, s_got.ptr, m * n);
    try expectSameSlice(t, s_ref.ptr, into_ref.ptr, m * n);
    try expectSameSlice(t, into_ref.ptr, into_got.ptr, m * n);
    try expectSameSlice(t, g_ref[0].ptr, g_got[0].ptr, m * n);
    try expectSameSlice(t, g_ref[1].ptr, g_got[1].ptr, m * n);
    try expectSameSlice(t, p_ref.ptr, p_got.ptr, m * n);
}

test "packed_w12 partial-column tile (M=21, N=48, K=4096) matches unpacked via go and direct NT=2 launch" {
    const t = try Rig.open(1 << 26);
    defer t.close();
    const fs = if (t.on.affine.wmma12) |*f| f else return error.SkipZigTest;
    var o = t.ops(&t.on);
    o.draft = true;
    var rng: rig.Rng = .{ .state = 0xD7A7 };
    const m = 21;
    const n = 48;
    const k = 4096;
    const hx = try rand16(&rng, m * k, 1.0);
    defer gpa.free(hx);
    var dx = try t.upload(hx);
    defer dx.free();
    var bufs: [6]DeviceBuffer = undefined;
    defer for (&bufs) |*b| b.free();
    const plain, const pk = try uploadPackedPair(t, &rng, n, k, &bufs);
    const x: Tensor = .{ .ptr = at(dx), .kind = .bf16 };
    t.arena.reset();
    const ref = try o.project(x, plain, m, false);
    const got = try o.project(x, pk, m, false);
    var direct = try t.alloc(m * n * 2);
    defer direct.free();
    const affine_l = @import("../launches/affine.zig");
    const hl = @import("../launch.zig");
    const arg: affine_l.Arg = .{ .x = at(dx), .words = at(bufs[3]), .scale = .{ .p = at(bufs[4]), .kind = 3 }, .bias = .{ .p = at(bufs[5]), .kind = 3 }, .out = 0, .out16 = at(direct), .m = m, .n = n, .k = k, .bits = 4, .group = 64, .fp16 = 0 };
    var args: hl.Args = .{};
    try args.add(arg);
    try args.add(affine_l.StreamSides{});
    try hl.launch(fs.f[1][1][1].?, .{ .grid = .{ .x = 2 }, .block = .{ .x = 256 } }, t.stream, &args);
    try t.stream.synchronize();
    try expectSameSlice(t, ref.ptr, got.ptr, m * n);
    try expectSameSlice(t, ref.ptr, at(direct), m * n);
}
