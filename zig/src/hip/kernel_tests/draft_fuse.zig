//! GPU byte tests of the drafter's fused launches (absorb pass, rotating attention, WMMA tiles/dynconv) vs parts.
const std = @import("std");
const rig = @import("rig.zig");
const draft_l = @import("../launches/draft.zig");
const draft = @import("../ops/draft.zig");
const Tensor = @import("../ops/types.zig").Tensor;
const Projection = @import("core").quant.Projection;
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;
const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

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

const kvh = 2;
const hd = 128;
const heads = 16;
const eps: f32 = 1e-6;
const theta: f32 = 10000000.0;

test "every layer's absorb in one pass launch equals absorbKv a layer, a stream at a time" {
    const t = try Rig.open(1 << 24);
    defer t.close();
    const o = t.ops(&t.on);
    var rng: rig.Rng = .{ .state = 0xD7A1 };
    const layers = 3;
    const ring_rows = 64;
    const kvw = kvh * hd;
    const n = [_]usize{ 3, 5 };
    const put = [_]u64{ 61, 7 };
    const rows = n[0] + n[1];
    const hkv = try rand16(&rng, rows * layers * 2 * kvw, 1.5);
    defer gpa.free(hkv);
    const hnorm = try randF32(&rng, layers * hd, 1.0, 0.25);
    defer gpa.free(hnorm);
    var hpos: [rows]i32 = undefined;
    for (0..rows) |i| hpos[i] = @intCast(if (i < n[0]) put[0] + i else put[1] + i - n[0]);
    var dkv = try t.upload(hkv);
    defer dkv.free();
    var dnorm = try t.upload(hnorm);
    defer dnorm.free();
    var dpos = try t.upload(&hpos);
    defer dpos.free();
    const ring_layer = 2 * ring_rows * kvw * 2;
    var ref = [2]DeviceBuffer{ try t.alloc(layers * ring_layer), try t.alloc(layers * ring_layer) };
    defer for (&ref) |*r| r.free();
    var got = [2]DeviceBuffer{ try t.alloc(layers * ring_layer), try t.alloc(layers * ring_layer) };
    defer for (&got) |*r| r.free();
    for (ref, got) |a, b| {
        try a.fill8(0x55);
        try b.fill8(0x55);
    }
    var row0: usize = 0;
    var keys = try t.alloc(rows * kvw * 2);
    defer keys.free();
    var values = try t.alloc(rows * kvw * 2);
    defer values.free();
    for (0..2) |s| {
        for (0..layers) |z| {
            for (0..n[s]) |r| {
                const src = hkv[((row0 + r) * layers + z) * 2 * kvw ..];
                try keys.upload(r * kvw * 2, std.mem.sliceAsBytes(src[0..kvw]));
                try values.upload(r * kvw * 2, std.mem.sliceAsBytes(src[kvw .. 2 * kvw]));
            }
            const k: Tensor = .{ .ptr = at(keys), .kind = .bf16 };
            const v: Tensor = .{ .ptr = at(values), .kind = .bf16 };
            const ring = at(ref[s]) + z * ring_layer;
            try draft.absorbKv(o, k, v, at(dnorm) + z * hd * 4, at(dpos) + 4 * row0, ring, ring + ring_layer / 2, n[s], kvh, put[s], ring_rows, theta, eps);
            try t.stream.synchronize();
        }
        row0 += n[s];
    }
    var p: draft.Pass = .{};
    for (0..2) |s| p.add(at(got[s]), at(got[s]) + ring_layer / 2, put[s], ring_rows, n[s]);
    try draft.absorbKvPass(o, .{ .ptr = at(dkv), .kind = .bf16 }, at(dnorm), at(dpos), p, layers, ring_layer, kvh, ring_rows, theta, eps);
    try t.stream.synchronize();
    for (ref, got) |a, b| try expectSame(a, b);
}

test "gatherPass and ringPutPass equal per-stream gatherTaps and ringPut" {
    const t = try Rig.open(1 << 24);
    defer t.close();
    const o = t.ops(&t.on);
    var rng: rig.Rng = .{ .state = 0xD7A0 };
    const ring_rows = 32;
    const width = 256;
    const n = [_]usize{ 3, 4 };
    const start = [_]u64{ 30, 5 };
    const total = n[0] + n[1];
    const hr0 = try rand16(&rng, ring_rows * width, 1.0);
    defer gpa.free(hr0);
    const hr1 = try rand16(&rng, ring_rows * width, 1.0);
    defer gpa.free(hr1);
    var r0 = try t.upload(hr0);
    defer r0.free();
    var r1 = try t.upload(hr1);
    defer r1.free();
    var out_ref = try t.alloc(total * width * 2);
    defer out_ref.free();
    var out_got = try t.alloc(total * width * 2);
    defer out_got.free();
    try draft.gatherTaps(o, at(r0), ring_rows, start[0], n[0], width, at(out_ref));
    try draft.gatherTaps(o, at(r1), ring_rows, start[1], n[1], width, at(out_ref) + n[0] * width * 2);
    var gp: draft.Pass = .{};
    gp.add(at(r0), 0, start[0], ring_rows, n[0]);
    gp.add(at(r1), 0, start[1], ring_rows, n[1]);
    try draft.gatherPass(o, gp, width, at(out_got));
    try t.stream.synchronize();
    try expectSame(out_ref, out_got);

    const k32 = try randF32(&rng, total * width, 0.0, 2.0);
    defer gpa.free(k32);
    const v16 = try rand16(&rng, total * width, 1.0);
    defer gpa.free(v16);
    var dk32 = try t.upload(k32);
    defer dk32.free();
    var dv16 = try t.upload(v16);
    defer dv16.free();
    var kr_ref = [2]DeviceBuffer{ try t.alloc(ring_rows * width * 2), try t.alloc(ring_rows * width * 2) };
    defer for (&kr_ref) |*b| b.free();
    var vr_ref = [2]DeviceBuffer{ try t.alloc(ring_rows * width * 2), try t.alloc(ring_rows * width * 2) };
    defer for (&vr_ref) |*b| b.free();
    var kr_got = [2]DeviceBuffer{ try t.alloc(ring_rows * width * 2), try t.alloc(ring_rows * width * 2) };
    defer for (&kr_got) |*b| b.free();
    var vr_got = [2]DeviceBuffer{ try t.alloc(ring_rows * width * 2), try t.alloc(ring_rows * width * 2) };
    defer for (&vr_got) |*b| b.free();
    for (0..2) |i| {
        try kr_ref[i].fill8(0x33);
        try vr_ref[i].fill8(0x44);
        try kr_got[i].fill8(0x33);
        try vr_got[i].fill8(0x44);
    }
    try draft.ringPut(o, at(dk32), .{ .ptr = at(dv16), .kind = .bf16 }, at(kr_ref[0]), at(vr_ref[0]), n[0], width, start[0], ring_rows);
    try draft.ringPut(o, at(dk32) + n[0] * width * 4, .{ .ptr = at(dv16) + n[0] * width * 2, .kind = .bf16 }, at(kr_ref[1]), at(vr_ref[1]), n[1], width, start[1], ring_rows);
    var rp: draft.Pass = .{};
    rp.add(at(kr_got[0]), at(vr_got[0]), start[0], ring_rows, n[0]);
    rp.add(at(kr_got[1]), at(vr_got[1]), start[1], ring_rows, n[1]);
    try draft.ringPutPass(o, at(dk32), .{ .ptr = at(dv16), .kind = .bf16 }, rp, width, ring_rows);
    try t.stream.synchronize();
    for (0..2) |i| {
        try expectSame(kr_ref[i], kr_got[i]);
        try expectSame(vr_ref[i], vr_got[i]);
    }
}

test "dynConvRms matches dynConv + maskRows + rms byte for byte" {
    const t = try Rig.open(1 << 24);
    defer t.close();
    const o = t.ops(&t.on);
    var rng: rig.Rng = .{ .state = 0xD7A4 };
    const streams = 2;
    const block = 8;
    const rows = streams * block;
    const d = 1024;
    const group = 16;
    const hx = try rand16(&rng, rows * d, 1.0);
    defer gpa.free(hx);
    const hdyn = try rand16(&rng, rows * 4 * (d / group), 0.5);
    defer gpa.free(hdyn);
    const hres = try rand16(&rng, rows * d, 1.0);
    defer gpa.free(hres);
    const hbase = try randF32(&rng, 4 * d, 0.0, 0.5);
    defer gpa.free(hbase);
    const hnw = try randF32(&rng, d, 1.0, 0.2);
    defer gpa.free(hnw);
    var dx = try t.upload(hx);
    defer dx.free();
    var ddyn = try t.upload(hdyn);
    defer ddyn.free();
    var dres = try t.upload(hres);
    defer dres.free();
    var dbase = try t.upload(hbase);
    defer dbase.free();
    var dnw = try t.upload(hnw);
    defer dnw.free();

    var href = try t.alloc(rows * d * 2);
    defer href.free();
    var hgot = try t.alloc(rows * d * 2);
    defer hgot.free();
    var xref = try t.alloc(rows * d * 2);
    defer xref.free();
    var xgot = try t.alloc(rows * d * 2);
    defer xgot.free();
    const xt: Tensor = .{ .ptr = at(dx), .kind = .bf16 };
    const dt: Tensor = .{ .ptr = at(ddyn), .kind = .bf16 };
    const rt: Tensor = .{ .ptr = at(dres), .kind = .bf16 };
    try draft.dynConv(o, xt, dt, at(dbase), rt, .{ .ptr = at(href), .kind = .bf16 }, rows, d, group, 1, block);
    try o.rms(.{ .ptr = at(href), .kind = .bf16 }, at(dnw), .{ .ptr = at(xref), .kind = .bf16 }, rows, d, eps);
    try draft.dynConvRms(o, xt, dt, at(dbase), rt, at(dnw), .{ .ptr = at(hgot), .kind = .bf16 }, .{ .ptr = at(xgot), .kind = .bf16 }, rows, d, group, 1, block, false, eps);
    try t.stream.synchronize();
    try expectSame(href, hgot);
    try expectSame(xref, xgot);

    const out_rows = streams * (block - 1);
    var masked = try t.alloc(out_rows * d * 2);
    defer masked.free();
    var mref = try t.alloc(out_rows * d * 2);
    defer mref.free();
    var mgot = try t.alloc(out_rows * d * 2);
    defer mgot.free();
    try draft.maskRows(o, .{ .ptr = at(href), .kind = .bf16 }, .{ .ptr = at(masked), .kind = .bf16 }, streams, d, block);
    try o.rms(.{ .ptr = at(masked), .kind = .bf16 }, at(dnw), .{ .ptr = at(mref), .kind = .bf16 }, out_rows, d, eps);
    try draft.dynConvRms(o, xt, dt, at(dbase), rt, at(dnw), null, .{ .ptr = at(mgot), .kind = .bf16 }, rows, d, group, 1, block, true, eps);
    try t.stream.synchronize();
    try expectSame(mref, mgot);
}

test "the rotating drafter attention equals qkRope then attention, and WMMA matches scalar" {
    const t = try Rig.open(1 << 24);
    defer t.close();
    const o = t.ops(&t.on);
    var rng: rig.Rng = .{ .state = 0xD7A2 };
    const streams = 2;
    const block = 8;
    const rows = streams * block;
    const w_ring = 1024;
    const kvw = kvh * hd;
    const hq = try rand16(&rng, rows * heads * hd, 1.5);
    defer gpa.free(hq);
    const hk = try rand16(&rng, rows * kvw, 1.5);
    defer gpa.free(hk);
    const hv = try rand16(&rng, rows * kvw, 1.0);
    defer gpa.free(hv);
    const hring = try rand16(&rng, 2 * w_ring * kvw, 1.0);
    defer gpa.free(hring);
    const hqn = try randF32(&rng, hd, 1.0, 0.25);
    defer gpa.free(hqn);
    const hkn = try randF32(&rng, hd, 1.0, 0.25);
    defer gpa.free(hkn);
    var hpos: [rows]i32 = undefined;
    for (0..rows) |i| hpos[i] = @intCast(300 + i);
    var hmask: [rows]u32 = undefined;
    for (0..rows) |i| hmask[i] = @truncate((@as(u64, 2) << @intCast(i % block)) - 1);
    var dq = try t.upload(hq);
    defer dq.free();
    var dk = try t.upload(hk);
    defer dk.free();
    var dv = try t.upload(hv);
    defer dv.free();
    var dring = try t.upload(hring);
    defer dring.free();
    var dqn = try t.upload(hqn);
    defer dqn.free();
    var dkn = try t.upload(hkn);
    defer dkn.free();
    var dpos = try t.upload(&hpos);
    defer dpos.free();
    var dmask = try t.upload(&hmask);
    defer dmask.free();
    var q32 = try t.alloc(rows * heads * hd * 4);
    defer q32.free();
    var k32 = try t.alloc(rows * kvw * 4);
    defer k32.free();
    var dparts = try t.alloc(draft_l.Partials.bytes(rows, heads));
    defer dparts.free();
    var out_r = try t.alloc(rows * heads * hd * 2);
    defer out_r.free();
    var out_g = try t.alloc(rows * heads * hd * 2);
    defer out_g.free();
    var out_s = try t.alloc(rows * heads * hd * 2);
    defer out_s.free();
    const parts = draft_l.Partials.at(at(dparts), rows, heads);
    const q: Tensor = .{ .ptr = at(dq), .kind = .bf16 };
    const k: Tensor = .{ .ptr = at(dk), .kind = .bf16 };
    const v: Tensor = .{ .ptr = at(dv), .kind = .bf16 };
    try draft.qkRope(o, q, k, at(dqn), at(dkn), at(dpos), at(q32), at(k32), rows, heads, kvh, theta, eps);
    for ([_][2]i64{ .{ 11, 20 }, .{ 130, 305 }, .{ 900, 1015 } }) |lens| {
        const segs = [_]draft_l.Segment{
            .{ .ring = at(dring), .begin = 0, .position = lens[0] },
            .{ .ring = at(dring), .begin = 5, .position = lens[1] },
        };
        var dsegs = try t.upload(&segs);
        defer dsegs.free();
        const shape: draft_l.Attention = .{ .rows = rows, .block_rows = block, .heads = heads, .kv_heads = kvh, .ring_rows = w_ring, .window = w_ring, .layer = 0 };
        for ([_]?u64{ null, at(dmask) }) |mask| {
            const ot: Tensor = .{ .ptr = at(out_g), .kind = .bf16 };
            try draft.attention(o, at(q32), at(k32), v, mask, at(dsegs), shape, parts, .{ .ptr = at(out_r), .kind = .bf16 });
            try draft_l.attentionWith(.scalar, &t.on, at(q32), at(k32), at(dv), mask orelse 0, at(dsegs), 2, shape, parts, at(out_s), t.stream.handle);
            if (!try draft.attentionRope(o, q, k, v, .{ at(dqn), at(dkn) }, at(dpos), theta, eps, mask, at(dsegs), shape, parts, ot)) return error.SkipZigTest;
            try t.stream.synchronize();
            try expectSame(out_r, out_g);
            const w_out = try rig.download(u16, out_g);
            defer gpa.free(w_out);
            const s_out = try rig.download(u16, out_s);
            defer gpa.free(s_out);
            var max_diff: f32 = 0;
            for (w_out, s_out) |a, b| {
                const fa: f32 = @bitCast(@as(u32, a) << 16);
                const fb: f32 = @bitCast(@as(u32, b) << 16);
                max_diff = @max(max_diff, @abs(fa - fb));
            }
            try std.testing.expect(max_diff < 0.02);
        }
    }
}

test "the WMMA gate/up pair with silu as its epilogue equals the group launch then siluMul" {
    const t = try Rig.open(1 << 26);
    defer t.close();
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
    for (&ps, 0..) |*p, i| {
        const words = try gpa.alloc(u32, n * k / 8);
        defer gpa.free(words);
        for (words) |*w| w.* = @truncate(rng.next());
        const scales = try rand16(&rng, n * k / 64, 0.02);
        defer gpa.free(scales);
        const biases = try rand16(&rng, n * k / 64, 0.1);
        defer gpa.free(biases);
        bufs[3 * i] = try t.upload(words);
        bufs[3 * i + 1] = try t.upload(scales);
        bufs[3 * i + 2] = try t.upload(biases);
        p.* = .{ .n = n, .k = k, .handle = .{ .mlx = .{ .words = at(bufs[3 * i]), .scale = at(bufs[3 * i + 1]), .bias = at(bufs[3 * i + 2]), .tables = .bf16, .bits = 4, .group = 64 } } };
    }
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
    var o = t.ops(&t.on);
    o.draft = true;
    var rng: rig.Rng = .{ .state = 0xD7A5 };
    const m = 8;
    const block = 8;
    const d = 1024;
    const group = 16;
    const dyn_n = 4 * (d / group);
    const makeProj = struct {
        fn build(r: *Rig, g: *rig.Rng, n_out: usize, k_in: usize, out_bufs: *[3]DeviceBuffer) !Projection {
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
    }.build;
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

    // Unfused reference: down -> dynConv(b1)+res -> rms -> conv_p -> dynConv(b0)
    t.arena.reset();
    const down_ref = try o.project(.{ .ptr = at(dact), .kind = .bf16 }, down_p, m, false);
    const h_ref: Tensor = .{ .ptr = try o.arena.take(m * d * 2), .kind = .bf16 };
    const x_ref: Tensor = .{ .ptr = try o.arena.take(m * d * 2), .kind = .bf16 };
    try draft.dynConv(o, down_ref, .{ .ptr = at(dpdyn), .kind = .bf16 }, at(dpbase), .{ .ptr = at(dres), .kind = .bf16 }, h_ref, m, d, group, 1, block);
    try o.rms(h_ref, at(dnw), x_ref, m, d, eps);
    const dyn_ref = try o.project(x_ref, conv_p, m, false);
    const xin_ref: Tensor = .{ .ptr = try o.arena.take(m * d * 2), .kind = .bf16 };
    try draft.dynConv(o, x_ref, dyn_ref, at(dcbase), null, xin_ref, m, d, group, 0, block);

    // Fused projectN1RmsDynConv
    const h_got: Tensor = .{ .ptr = try o.arena.take(m * d * 2), .kind = .bf16 };
    const x_got: Tensor = .{ .ptr = try o.arena.take(m * d * 2), .kind = .bf16 };
    const xin_got: Tensor = .{ .ptr = try o.arena.take(m * d * 2), .kind = .bf16 };
    const dyn_got = (try draft.projectN1RmsDynConv(o, .{ .ptr = at(dact), .kind = .bf16 }, down_p, .{ .ptr = at(dpdyn), .kind = .bf16 }, at(dpbase), .{ .ptr = at(dres), .kind = .bf16 }, at(dnw), h_got, x_got, conv_p, at(dcbase), xin_got, null, m, d, group, block, eps)) orelse return error.SkipZigTest;
    try t.stream.synchronize();
    try expectSameSlice(t, h_ref.ptr, h_got.ptr, m * d);
    try expectSameSlice(t, x_ref.ptr, x_got.ptr, m * d);
    try expectSameSlice(t, xin_ref.ptr, xin_got.ptr, m * d);
    // Check branch=1 slice of dyn matches (projectN1RmsDynConv writes b1 into dyn[2*groups..4*groups])
    const groups = d / group;
    const dr = try rig.download(u16, view(t, dyn_ref.ptr, m * dyn_n * 2));
    defer gpa.free(dr);
    const dg = try rig.download(u16, view(t, dyn_got.ptr, m * dyn_n * 2));
    defer gpa.free(dg);
    for (0..m) |r| {
        const off = r * dyn_n + 2 * groups;
        try std.testing.expectEqualSlices(u16, dr[off..][0 .. 2 * groups], dg[off..][0 .. 2 * groups]);
    }

    // Fused projectN1RmsTail (skip_first=true)
    const masked: Tensor = .{ .ptr = try o.arena.take((block - 1) * d * 2), .kind = .bf16 };
    const tail_ref: Tensor = .{ .ptr = try o.arena.take((block - 1) * d * 2), .kind = .bf16 };
    const tail_got: Tensor = .{ .ptr = try o.arena.take((block - 1) * d * 2), .kind = .bf16 };
    try draft.maskRows(o, h_ref, masked, 1, d, block);
    try o.rms(masked, at(dnw), tail_ref, block - 1, d, eps);
    const ok_tail = try draft.projectN1RmsTail(o, .{ .ptr = at(dact), .kind = .bf16 }, down_p, .{ .ptr = at(dpdyn), .kind = .bf16 }, at(dpbase), .{ .ptr = at(dres), .kind = .bf16 }, at(dnw), null, tail_got, m, d, group, block, true, eps);
    if (!ok_tail) return error.SkipZigTest;
    try t.stream.synchronize();
    try expectSameSlice(t, tail_ref.ptr, tail_got.ptr, (block - 1) * d);
}

fn uploadPackedPair(t: *Rig, rng: *rig.Rng, n: usize, k: usize, bufs: *[6]DeviceBuffer) ![2]Projection {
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

test "packed_w12 layout matches unpacked affine_wmma12 byte for byte across project, group, and pairSilu" {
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
    var g_ref: [4]Tensor = undefined;
    var g_got: [4]Tensor = undefined;
    if (!try o.projectGroup(x, &plain, m, &g_ref)) return error.SkipZigTest;
    if (!try o.projectGroup(x, &packed_p, m, &g_got)) return error.SkipZigTest;
    const p_ref = (try o.projectPairSilu(x, plain[0], plain[1], m)) orelse return error.SkipZigTest;
    const p_got = (try o.projectPairSilu(x, packed_p[0], packed_p[1], m)) orelse return error.SkipZigTest;
    try t.stream.synchronize();
    try expectSameSlice(t, s_ref.ptr, s_got.ptr, m * n);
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
