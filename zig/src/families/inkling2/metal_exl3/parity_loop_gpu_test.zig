//! Metal GPU byte-equality parity tests and planted controls for OTF prefill loop (1a) and decode loop w8 (1c).
const std = @import("std");
const mtl = @import("metal");
const src = @import("inkling2_exl3_metal");
const ksrc = @import("kernel_sources");
const loop = @import("loop.zig");
const decode_loop_w8 = @import("decode_loop_w8.zig");
const decode_prep_w10 = @import("decode_prep_w10.zig");
const profile = @import("profile.zig");
const u = @import("parity_gpu_util_test.zig");

const H: usize = loop.hidden;
const RANK: usize = loop.rank;
const ENTRIES: usize = loop.message_entries;

const NormArgs = extern struct { rows: u32, width: u32, heads: u32 = 0, bits: u32 = 0, group: u32 = 0, eps: f32 = 1e-6 };

fn loadSpNorm(device: mtl.Device) !mtl.Pipeline {
    const lib = try mtl.Library.fromSource(device, ksrc.spark25_glue, .{
        .language = mtl.CompileOptions.mlx().language,
        .math_functions = .precise,
    });
    defer lib.deinit();
    return mtl.Pipeline.init(device, lib, "sp_norm", false);
}

fn encodeSpNorm(pipe: mtl.Pipeline, e: mtl.ComputeEncoder, x: mtl.Buffer, w: mtl.Buffer, out: mtl.Buffer, rows: u32) void {
    e.setPipeline(pipe);
    e.setBuffer(x, 0, 0);
    e.setBuffer(w, 0, 1);
    e.setValue(NormArgs{ .rows = rows, .width = @intCast(H) }, 2);
    e.setBuffer(out, 0, 3);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

fn runOtfLoopCase(
    device: mtl.Device,
    queue: mtl.Queue,
    lp: *const loop.Pipelines,
    rows: u32,
    shared_h: bool,
    roles: usize,
    entry0: u32,
) !bool {
    const r: usize = rows;
    const bank0 = try u.fillBufBf16(device, r * H, 0x1a01 + rows, 0.75);
    defer bank0.deinit();
    const bank1 = try u.fillBufBf16(device, r * H, 0x1a02 + rows, 0.75);
    defer bank1.deinit();
    const q_mlp = try u.fillBufF32(device, 24 * H, 0x1a03, 0.25);
    defer q_mlp.deinit();
    const kv = try u.fillBufF32(device, 24 * H, 0x1a04, 0.25);
    defer kv.deinit();

    var hs: [3]mtl.Buffer = undefined;
    var downs: [3]mtl.Buffer = undefined;
    var forgets: [3]mtl.Buffer = undefined;
    var gains: [3]mtl.Buffer = undefined;
    var out_ref: [3]mtl.Buffer = undefined;
    var out_otf: [3]mtl.Buffer = undefined;
    for (0..roles) |ro| {
        hs[ro] = try u.fillBufF32(device, r * H, 0x1a10 + ro * 7 + rows, 0.9);
        downs[ro] = try u.fillBufBf16(device, RANK * 2 * H, 0x1a20 + ro * 7, 0.125);
        forgets[ro] = try u.fillBufBf16(device, H * RANK, 0x1a30 + ro * 7, 0.125);
        gains[ro] = try u.fillBufBf16(device, H * RANK, 0x1a40 + ro * 7, 0.125);
        out_ref[ro] = try u.makeShared(device, r * H * 4);
        out_otf[ro] = try u.makeShared(device, r * H * 4);
    }
    defer for (0..roles) |ro| {
        out_otf[ro].deinit();
        out_ref[ro].deinit();
        gains[ro].deinit();
        forgets[ro].deinit();
        downs[ro].deinit();
        hs[ro].deinit();
    };

    const msg_full = try u.makePrivate(device, r * ENTRIES * H * 4);
    defer msg_full.deinit();
    const msg_w = try u.makePrivate(device, r * ENTRIES * 8);
    defer msg_w.deinit();

    var ref_items: [3]loop.Gate = undefined;
    var otf_items: [3]loop.Gate = undefined;
    for (0..roles) |ro| {
        const h_buf = if (shared_h) hs[0] else hs[ro];
        ref_items[ro] = .{
            .h = .{ .buf = h_buf },
            .m = .{ .buf = msg_full, .off = (@as(usize, entry0) + ro) * H * 4 },
            .down = .{ .buf = downs[ro] },
            .forget = .{ .buf = forgets[ro] },
            .gain = .{ .buf = gains[ro] },
            .out = .{ .buf = out_ref[ro] },
        };
        otf_items[ro] = .{
            .h = .{ .buf = h_buf },
            .m = .{ .buf = msg_w },
            .down = .{ .buf = downs[ro] },
            .forget = .{ .buf = forgets[ro] },
            .gain = .{ .buf = gains[ro] },
            .out = .{ .buf = out_otf[ro] },
        };
    }

    const cb_ref = queue.commandBuffer();
    const e_ref = cb_ref.compute(.concurrent);
    loop.crossPassMessageAttention(lp, e_ref, .{ .buf = bank0 }, .{ .buf = bank1 }, .{ .buf = q_mlp }, .{ .buf = kv }, .{ .buf = msg_full }, rows);
    e_ref.barrier();
    loop.gatesEach(lp, e_ref, ref_items[0..roles], rows, @intCast(ENTRIES * H));
    e_ref.end();
    try u.commitAndWait(cb_ref);

    const cb_otf = queue.commandBuffer();
    const e_otf = cb_otf.compute(.concurrent);
    loop.crossPassMessageWeights(lp, e_otf, .{ .buf = bank0 }, .{ .buf = bank1 }, .{ .buf = q_mlp }, .{ .buf = kv }, .{ .buf = msg_w }, rows);
    e_otf.barrier();
    loop.gatesEachOtf(lp, e_otf, otf_items[0..roles], .{ .buf = bank0 }, .{ .buf = bank1 }, .{ .buf = msg_w }, entry0, rows);
    e_otf.end();
    try u.commitAndWait(cb_otf);

    for (0..roles) |ro| {
        if (!u.bytesEqual(out_ref[ro], out_otf[ro], r * H * 4)) return false;
    }
    return true;
}

test "inkling2 exl3 parity 1a: OTF loop messages match materialized path across 65, 67, and 4096 rows plus control" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();

    var prof = profile.Profile.bare();
    prof.prefill_loop_w7 = true;
    var lp = try loop.Pipelines.loadWith(device, 4096, prof);
    defer lp.deinit();
    try std.testing.expect(lp.messages_w7 != null);
    try std.testing.expect(lp.gates_zeta_r4 != null and lp.gates_zeta_r4_sh3 != null and lp.blend_64x96 != null);
    try std.testing.expect(lp.canOtf() and lp.gates_zeta_r4_sh3_otf != null);

    // Covers threshold 65, non-multiple-of-4 (67), and full 4096 chunk on both r4 and sh3 OTF kernels.
    for ([_]u32{ 65, 67, 4096 }) |rows| {
        try std.testing.expect(try runOtfLoopCase(device, queue, &lp, rows, true, 3, 20));
        try std.testing.expect(try runOtfLoopCase(device, queue, &lp, rows, false, 1, 23));
    }
    try std.testing.expect(try runOtfLoopCase(device, queue, &lp, 67, false, 3, 8));

    // Planted control: swap softmax bank weights in tf_inkling2_loop_messages_weights and confirm mismatch.
    const a = std.testing.allocator;
    const bad_src = try u.replaceOnce(
        a,
        src.loop,
        "dst[layer * 4u + t] = float2(precise::divide(e0, den), precise::divide(e1, den));",
        "dst[layer * 4u + t] = float2(precise::divide(e1, den), precise::divide(e0, den));",
    );
    defer a.free(bad_src);
    const bad_lib = try mtl.Library.fromSource(device, bad_src, mtl.CompileOptions.mlx());
    defer bad_lib.deinit();
    const bad_mw = try mtl.Pipeline.init(device, bad_lib, "tf_inkling2_loop_messages_weights", false);
    defer bad_mw.deinit();
    var lp_ctl = lp;
    lp_ctl.messages_weights = bad_mw;
    try std.testing.expect(!try runOtfLoopCase(device, queue, &lp_ctl, 65, true, 3, 20));
    try std.testing.expect(!try runOtfLoopCase(device, queue, &lp_ctl, 67, false, 1, 23));
    std.debug.print("PASS inkling2 exl3 parity 1a: OTF loop messages match across rows=65,67,4096 (r4+sh3), control red=true\n", .{});
}

fn runDecodeLoopW8Case(
    device: mtl.Device,
    queue: mtl.Queue,
    lp: *const loop.Pipelines,
    w8: *const decode_loop_w8.Pipelines,
    pw10: *const decode_prep_w10.Pipelines,
    sp_norm: mtl.Pipeline,
    rows: u32,
    roles: usize,
    use_ar_gate_split: bool,
) !bool {
    const r: usize = rows;
    const m_stride: u32 = @intCast(ENTRIES * H);
    const sources_n: u32 = 4;

    const blocks = try u.fillBufBf16(device, r * 4 * H, 0x1c01 + rows, 0.7);
    defer blocks.deinit();
    const partial = try u.fillBufBf16(device, r * H, 0x1c02 + rows, 0.7);
    defer partial.deinit();
    const queries = try u.fillBufF32(device, roles * H, 0x1c03 + roles, 0.25);
    defer queries.deinit();
    const ar_ref = try u.makeShared(device, roles * r * H * 4);
    defer ar_ref.deinit();
    const ar_got = try u.makeShared(device, roles * r * H * 4);
    defer ar_got.deinit();

    const msg_buf = try u.fillBufF32(device, r * ENTRIES * H, 0x1c05 + rows, 0.65);
    defer msg_buf.deinit();
    var hs: [3]mtl.Buffer = undefined;
    var downs: [3]mtl.Buffer = undefined;
    var forgets: [3]mtl.Buffer = undefined;
    var gains: [3]mtl.Buffer = undefined;
    var norm_ws: [3]mtl.Buffer = undefined;
    var gated_ref: [3]mtl.Buffer = undefined;
    var gated_got: [3]mtl.Buffer = undefined;
    var out_ref: [3]mtl.Buffer = undefined;
    var out_got: [3]mtl.Buffer = undefined;
    for (0..roles) |ro| {
        hs[ro] = try u.fillBufF32(device, r * H, 0x1c10 + ro * 11 + rows, 0.85);
        downs[ro] = try u.fillBufBf16(device, RANK * 2 * H, 0x1c20 + ro * 11, 0.125);
        forgets[ro] = try u.fillBufBf16(device, H * RANK, 0x1c30 + ro * 11, 0.125);
        gains[ro] = try u.fillBufBf16(device, H * RANK, 0x1c40 + ro * 11, 0.125);
        norm_ws[ro] = try u.fillBufBf16(device, H, 0x1c50 + ro * 11, 1.25);
        gated_ref[ro] = try u.makeShared(device, r * H * 4);
        gated_got[ro] = try u.makeShared(device, r * H * 4);
        out_ref[ro] = try u.makeShared(device, r * H * 2);
        out_got[ro] = try u.makeShared(device, r * H * 2);
    }
    defer for (0..roles) |ro| {
        out_got[ro].deinit();
        out_ref[ro].deinit();
        gated_got[ro].deinit();
        gated_ref[ro].deinit();
        norm_ws[ro].deinit();
        gains[ro].deinit();
        forgets[ro].deinit();
        downs[ro].deinit();
        hs[ro].deinit();
    };

    var ref_items: [3]loop.Gate = undefined;
    var w8_items: [3]decode_loop_w8.RoleItem = undefined;
    for (0..roles) |ro| {
        const h_ref_buf: mtl.Buffer = if (use_ar_gate_split) ar_ref else hs[ro];
        const h_got_buf: mtl.Buffer = if (use_ar_gate_split) ar_got else hs[ro];
        const h_off: usize = if (use_ar_gate_split) ro * r * H * 4 else 0;
        const m_off: usize = (8 + ro) * H * 4;
        ref_items[ro] = .{
            .h = .{ .buf = h_ref_buf, .off = h_off },
            .m = .{ .buf = msg_buf, .off = m_off },
            .down = .{ .buf = downs[ro] },
            .forget = .{ .buf = forgets[ro] },
            .gain = .{ .buf = gains[ro] },
            .out = .{ .buf = gated_ref[ro] },
        };
        w8_items[ro] = .{
            .h = .{ .buf = h_got_buf, .off = h_off },
            .m = .{ .buf = msg_buf, .off = m_off },
            .down = .{ .buf = downs[ro] },
            .forget = .{ .buf = forgets[ro] },
            .gain = .{ .buf = gains[ro] },
            .gated = .{ .buf = gated_got[ro] },
            .norm_w = .{ .buf = norm_ws[ro] },
            .out = .{ .buf = out_got[ro] },
        };
    }

    const cb_ref = queue.commandBuffer();
    const e_ref = cb_ref.compute(.concurrent);
    if (use_ar_gate_split) {
        pw10.encodeArMix(e_ref, .{ .buf = blocks }, .{ .buf = partial }, .{ .buf = queries }, .{ .buf = ar_ref }, sources_n, @intCast(roles), rows, true);
        e_ref.barrier();
    }
    loop.gatesEach(lp, e_ref, ref_items[0..roles], rows, m_stride);
    e_ref.barrier();
    for (0..roles) |ro| encodeSpNorm(sp_norm, e_ref, gated_ref[ro], norm_ws[ro], out_ref[ro], rows);
    e_ref.end();
    try u.commitAndWait(cb_ref);

    const cb_got = queue.commandBuffer();
    const e_got = cb_got.compute(.concurrent);
    if (use_ar_gate_split) {
        if (rows <= 4) {
            pw10.encodeArMix(e_got, .{ .buf = blocks }, .{ .buf = partial }, .{ .buf = queries }, .{ .buf = ar_got }, sources_n, @intCast(roles), rows, true);
            e_got.barrier();
            w8.encodeLoopRoles(lp, e_got, w8_items[0..roles], rows, m_stride);
        } else {
            const m0: decode_prep_w10.Ref = .{ .buf = msg_buf, .off = 8 * H * 4 };
            const m1: decode_prep_w10.Ref = if (roles > 1) .{ .buf = msg_buf, .off = 9 * H * 4 } else m0;
            const m2: decode_prep_w10.Ref = if (roles > 2) .{ .buf = msg_buf, .off = 10 * H * 4 } else m0;
            pw10.encodeArMixGates(lp, e_got, .{ .buf = blocks }, .{ .buf = partial }, .{ .buf = queries }, .{ .buf = ar_got }, m0, m1, m2, sources_n, @intCast(roles), rows, m_stride);
            e_got.barrier();
            w8.encodeLoopAfterGates(lp, e_got, w8_items[0..roles], rows, m_stride);
        }
    } else {
        w8.encodeLoopRoles(lp, e_got, w8_items[0..roles], rows, m_stride);
    }
    e_got.end();
    try u.commitAndWait(cb_got);

    for (0..roles) |ro| {
        if (!u.bytesEqual(gated_ref[ro], gated_got[ro], r * H * 4)) return false;
        if (!u.bytesEqual(out_ref[ro], out_got[ro], r * H * 2)) return false;
    }
    return true;
}

test "inkling2 exl3 parity 1c: decode loop blend_ss and norm_roles match replaced kernels across 1..64 rows and 1..3 roles" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();

    var lp = try loop.Pipelines.loadFor(device, 64);
    defer lp.deinit();
    var w8 = (try decode_loop_w8.Pipelines.loadIf(device, true)).?;
    defer w8.deinit();
    var pw10 = try decode_prep_w10.Pipelines.load(device);
    defer pw10.deinit();
    const sp_norm = try loadSpNorm(device);
    defer sp_norm.deinit();

    const row_cases = [_]u32{ 1, 2, 4, 5, 8, 9, 16, 32, 64 };
    for (row_cases) |rows| {
        for ([_]usize{ 1, 2, 3 }) |roles| {
            try std.testing.expect(try runDecodeLoopW8Case(device, queue, &lp, &w8, &pw10, sp_norm, rows, roles, false));
        }
        // Exercise the rows <= 4 vs rows > 4 split (encodeLoopRoles vs encodeArMixGates + encodeLoopAfterGates).
        try std.testing.expect(try runDecodeLoopW8Case(device, queue, &lp, &w8, &pw10, sp_norm, rows, 3, true));
    }

    // Planted controls: perturb ss_lane in blend_ss_w8 (norm mismatch) and blend sign (gated mismatch).
    const a = std.testing.allocator;
    const bad_ss_src = try u.replaceOnce(a, src.decode_loop_w8, "ss = fma(v, v, ss);", "ss = fma(v, v * 1.0078125f, ss);");
    defer a.free(bad_ss_src);
    const bad_ss_lib = try mtl.Library.fromSource(device, bad_ss_src, .{
        .language = mtl.CompileOptions.mlx().language,
        .math_functions = .precise,
    });
    defer bad_ss_lib.deinit();
    const bad_ss_pipe = try mtl.Pipeline.init(device, bad_ss_lib, "tf_ink2_loop_blend_ss_w8", false);
    defer bad_ss_pipe.deinit();
    var w8_ctl = w8;
    w8_ctl.blend_ss_w8 = bad_ss_pipe;
    try std.testing.expect(!try runDecodeLoopW8Case(device, queue, &lp, &w8_ctl, &pw10, sp_norm, 5, 3, false));
    try std.testing.expect(!try runDecodeLoopW8Case(device, queue, &lp, &w8_ctl, &pw10, sp_norm, 4, 3, true));
    std.debug.print("PASS inkling2 exl3 parity 1c: decode loop blend_ss+norm_roles match across rows=1..64 roles=1..3, control red=true\n", .{});
}
