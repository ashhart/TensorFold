//! GPU bit-exactness test: the wide W4A8 fused HC-write GEMM (dense_hc_wide) vs the prepacked dense_hc_pre kernel.

const std = @import("std");
const core = @import("core");
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;
const rig = @import("rig.zig");
const h = @import("exl3_prefill.zig");
const w4a8 = @import("../launches/exl3_w4a8.zig");
const ptw1 = @import("../launches/exl3_w4a8_ptw1.zig");
const fmt = core.exl3_format;

const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

fn dl(t: *Rig, b: DeviceBuffer, dst: anytype) !void {
    try t.stream.synchronize();
    try b.download(0, std.mem.sliceAsBytes(dst));
}

test "exl3 w4a8 ptw1 dense_hc_wide matches dense_hc_pre bit-for-bit (bf16 fast and f16 general HC writes)" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    if (!t.on.exl3_prefill_on) return;

    var rng: rig.Rng = .{ .state = 0xC0DE5 };
    const m: usize = 781;
    const k: usize = 1024;
    const n: usize = 640;
    const streams: usize = 4;
    const halves: u32 = 16;
    const w = fmt.Width{ .halves = halves };

    const x = try h.randomBf16(&rng, m * k);
    defer gpa.free(x);
    const suh = try h.randomHalves(&rng, k);
    defer gpa.free(suh);
    const svh = try h.randomHalves(&rng, n);
    defer gpa.free(svh);
    const tr = try h.randomTrellis(&rng, w, k, n);
    defer gpa.free(tr);
    var dx = try t.upload(x);
    defer dx.free();
    var dsuh = try t.upload(suh);
    defer dsuh.free();
    var dsvh = try t.upload(svh);
    defer dsvh.free();
    var dt = try t.upload(tr);
    defer dt.free();
    var dxq = try t.alloc(m * k);
    defer dxq.free();
    var dxsc = try t.alloc(m * 4);
    defer dxsc.free();
    var dxsm = try t.alloc(m * 4);
    defer dxsm.free();
    _ = try w4a8.rotInGroupSubMs(&t.on, .{
        .x = at(dx),
        .x_kind = 2,
        .suh = .{ at(dsuh), 0, 0, 0 },
        .xq = .{ at(dxq), 0, 0, 0 },
        .x_scale = .{ at(dxsc), 0, 0, 0 },
        .x_sum = .{ at(dxsm), 0, 0, 0 },
        .count = 1,
        .m = m,
        .k = k,
        .m0 = 0,
    }, t.stream.handle);

    var dq_k = try t.alloc(k * n);
    defer dq_k.free();
    try ptw1.prepack(&t.on, halves, at(dt), at(dq_k), k, n, t.stream.handle);
    var dq_nb = try t.alloc(k * n);
    defer dq_nb.free();
    const st = h.stridesOf(w, k, n, false);
    try ptw1.prepackNbGroup(&t.on, halves, .{
        .t = .{ at(dt), 0, 0, 0 },
        .q = .{ at(dq_nb), 0, 0, 0 },
        .stride_k = .{ st[0], 0, 0, 0 },
        .n_nb = .{ @intCast(n / 128), 0, 0, 0 },
        .n_k32 = @intCast(k / 32),
        .count = 1,
    }, t.stream.handle);

    const inj_bf = try h.randomBf16(&rng, m * streams);
    defer gpa.free(inj_bf);
    const inj_f16 = try h.randomHalves(&rng, m * streams);
    defer gpa.free(inj_f16);
    const h_bf = try h.randomBf16(&rng, m * streams * n);
    defer gpa.free(h_bf);
    const h_f16 = try h.randomHalves(&rng, m * streams * n);
    defer gpa.free(h_f16);
    const parts = m * streams * (n / 128);
    const h_a = try gpa.alloc(u16, m * streams * n);
    defer gpa.free(h_a);
    const h_b = try gpa.alloc(u16, m * streams * n);
    defer gpa.free(h_b);
    const p_a = try gpa.alloc(f32, parts);
    defer gpa.free(p_a);
    const p_b = try gpa.alloc(f32, parts);
    defer gpa.free(p_b);

    for ([_]c_int{ 2, 1 }) |kind| {
        const h_init = if (kind == 2) h_bf else h_f16;
        var dinj = try t.upload(if (kind == 2) inj_bf else inj_f16);
        defer dinj.free();
        var dh_a = try t.upload(h_init);
        defer dh_a.free();
        var dh_b = try t.upload(h_init);
        defer dh_b.free();
        var dp_a = try t.alloc(parts * 4);
        defer dp_a.free();
        var dp_b = try t.alloc(parts * 4);
        defer dp_b.free();
        const pst = ptw1.prepackedStrides(n);
        var hc: ptw1.DenseHcArgs = .{
            .xq = at(dxq),
            .x_scale = at(dxsc),
            .x_sum = at(dxsm),
            .t = at(dq_k),
            .stride_k = pst.stride_k,
            .stride_nb = pst.stride_nb,
            .svh = at(dsvh),
            .h = at(dh_a),
            .inject = at(dinj),
            .part_sq = at(dp_a),
            .kind = kind,
            .streams = streams,
            .m = m,
            .k = k,
            .n = n,
            .m0 = 0,
            .m_count = m,
            .nb0 = 0,
        };
        _ = try ptw1.denseHcSubMs(&t.on, halves, true, hc, t.stream.handle);
        hc.t = at(dq_nb);
        hc.stride_k = 1024;
        hc.stride_nb = @intCast((k / 32) * 1024);
        hc.h = at(dh_b);
        hc.part_sq = at(dp_b);
        _ = try ptw1.denseHcWideSubMs(&t.on, hc, t.stream.handle);
        try dl(t, dh_a, h_a);
        try dl(t, dh_b, h_b);
        try dl(t, dp_a, p_a);
        try dl(t, dp_b, p_b);
        try std.testing.expect(!std.mem.eql(u16, h_a, h_init));
        try std.testing.expectEqualSlices(u16, h_a, h_b);
        try std.testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(p_a)), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(p_b)));
    }
}
