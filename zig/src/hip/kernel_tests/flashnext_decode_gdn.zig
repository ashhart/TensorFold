//! Live GPU bit-exact parity tests for Flash Next exact FP32 GDN (C=32) and deferred anchor verify/flush.
const std = @import("std");
const rig = @import("rig.zig");
const fx = @import("flashnext.zig");
const hip = @import("../root.zig");
const Rig = rig.Rig;
const gpa = rig.gpa;
const ptr = fx.ptr;
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;
const anchor_l = @import("../launches/anchor.zig");

fn randF32(rng: *rig.Rng, n: usize, bias: f32, scale: f32) ![]f32 {
    const out = try gpa.alloc(f32, n);
    for (out) |*x| x.* = bias + rng.unit() * scale;
    return out;
}

fn randBf16(rng: *rig.Rng, n: usize, scale: f32) ![]u16 {
    const out = try gpa.alloc(u16, n);
    for (out) |*x| x.* = rig.bf16Bits(rng.unit() * scale);
    return out;
}

fn randF16(rng: *rig.Rng, n: usize, scale: f32) ![]u16 {
    const out = try gpa.alloc(u16, n);
    for (out) |*x| x.* = rig.f16Bits(rng.unit() * scale);
    return out;
}

test "A7 GDN exact FP32 C=32 fused conv+a/b+plan1+gnorm matches C=1 bit-for-bit" {
    const t = try Rig.open(1 << 25);
    defer t.close();
    const C: usize = 32;
    const kh: usize = 4;
    const vh: usize = 8;
    const dk: usize = 128;
    const dv: usize = 128;
    const conv_k: usize = 4;
    const kept: usize = conv_k - 1;
    const hidden: usize = 256;
    const kw = kh * dk;
    const vw = vh * dv;
    const ch = 2 * kw + vw;
    const eps: f32 = 1e-6;
    const st = t.stream.handle;
    var rng: rig.Rng = .{ .state = 0xA76D401 };

    const h_x = try randBf16(&rng, C * ch, 0.8);
    defer gpa.free(h_x);
    const h_xin = try randBf16(&rng, C * hidden, 0.5);
    defer gpa.free(h_xin);
    const h_z = try randBf16(&rng, C * vw, 1.0);
    defer gpa.free(h_z);
    const h_wa = try randF16(&rng, vh * hidden, 0.25);
    defer gpa.free(h_wa);
    const h_wb = try randF16(&rng, vh * hidden, 0.25);
    defer gpa.free(h_wb);
    const h_wconv = try randF32(&rng, ch * conv_k, 0.0, 0.5);
    defer gpa.free(h_wconv);
    const h_qw = try randF32(&rng, dk, 0.1, 0.02);
    defer gpa.free(h_qw);
    const h_kw = try randF32(&rng, dk, 0.1, 0.02);
    defer gpa.free(h_kw);
    const h_alog = try randF32(&rng, vh, -1.0, 0.4);
    defer gpa.free(h_alog);
    const h_dt = try randF32(&rng, vh, -0.5, 0.4);
    defer gpa.free(h_dt);
    const h_nw = try randF32(&rng, dv, 1.0, 0.2);
    defer gpa.free(h_nw);
    const h_c0 = try randF32(&rng, C * kept * ch, 0.0, 0.5);
    defer gpa.free(h_c0);
    const h_s0 = try randF32(&rng, C * vh * dv * dk, 0.0, 0.2);
    defer gpa.free(h_s0);

    var d_x = try t.upload(h_x);
    defer d_x.free();
    var d_xin = try t.upload(h_xin);
    defer d_xin.free();
    var d_z = try t.upload(h_z);
    defer d_z.free();
    var d_wa = try t.upload(h_wa);
    defer d_wa.free();
    var d_wb = try t.upload(h_wb);
    defer d_wb.free();
    var d_wconv = try t.upload(h_wconv);
    defer d_wconv.free();
    var d_qw = try t.upload(h_qw);
    defer d_qw.free();
    var d_kw = try t.upload(h_kw);
    defer d_kw.free();
    var d_alog = try t.upload(h_alog);
    defer d_alog.free();
    var d_dt = try t.upload(h_dt);
    defer d_dt.free();
    var d_nw = try t.upload(h_nw);
    defer d_nw.free();

    var d_c_ref = try t.upload(h_c0);
    defer d_c_ref.free();
    var d_s_ref = try t.upload(h_s0);
    defer d_s_ref.free();
    var d_c_bat = try t.upload(h_c0);
    defer d_c_bat.free();
    var d_s_bat = try t.upload(h_s0);
    defer d_s_bat.free();
    var d_y_ref = try t.alloc(C * vw * 4);
    defer d_y_ref.free();
    var d_out_ref = try t.alloc(C * vw * 2);
    defer d_out_ref.free();
    var d_out_bat = try t.alloc(C * vw * 2);
    defer d_out_bat.free();

    // Plan buffers: first[C], count[C], ptr[C] (u64), desc[C][4] (u64)
    const p_first: [C]i32 = @splat(0);
    var first_bat: [C]i32 = undefined;
    var count_bat: [C]i32 = undefined;
    for (0..C) |i| {
        first_bat[i] = @intCast(i);
        count_bat[i] = 1;
    }
    var d_first_bat = try t.upload(&first_bat);
    defer d_first_bat.free();
    var d_count_bat = try t.upload(&count_bat);
    defer d_count_bat.free();
    var h_descs_bat: [C * 4]u64 = @splat(0);
    var h_ptrs_bat: [C]u64 = undefined;
    for (0..C) |i| {
        h_descs_bat[i * 4 + 2] = d_c_bat.base() + i * kept * ch * 4;
        h_descs_bat[i * 4 + 3] = d_s_bat.base() + i * vh * dv * dk * 4;
    }
    var d_descs_bat = try t.upload(&h_descs_bat);
    defer d_descs_bat.free();
    for (0..C) |i| h_ptrs_bat[i] = d_descs_bat.base() + i * 4 * 8;
    var d_ptrs_bat = try t.upload(&h_ptrs_bat);
    defer d_ptrs_bat.free();

    // Batched C=32 launch: tf_gdn_conv_plan1_128_b1 with fused gnorm_out
    try t.on.planGdnConvSingle(.{
        .x = d_x.base(),
        .kind = 2,
        .weight = d_wconv.base(),
        .qw = d_qw.base(),
        .kw_w = d_kw.base(),
        .eps = eps,
        .x_in = d_xin.base(),
        .ga = d_wa.base(),
        .gb = d_wb.base(),
        .a_log = d_alog.base(),
        .dt_bias = d_dt.base(),
        .y = 0,
        .flags = t.on.fnx_dec.flags,
        .plan = .{ .first = d_first_bat.base(), .count = d_count_bat.base(), .desc = d_ptrs_bat.base() },
        .layer = 0,
        .channels = @intCast(ch),
        .kernel = @intCast(conv_k),
        .key_heads = @intCast(kh),
        .value_heads = @intCast(vh),
        .dv = @intCast(dv),
        .x_k = @intCast(hidden),
        .norm_w = d_nw.base(),
        .z_gate = d_z.base(),
        .out = d_out_bat.base(),
        .norm_eps = eps,
        .sigmoid_gate = 1,
    }, C, st);

    // Reference C=1 path: 32 independent single-slot tf_gdn_conv_plan1_128 + tf_gnorm_out calls
    var d_f1 = try t.upload(p_first[0..1]);
    defer d_f1.free();
    var d_cnt1 = try t.upload(count_bat[0..1]);
    defer d_cnt1.free();
    var h_descs_ref: [C * 4]u64 = @splat(0);
    var h_ptrs_ref: [C]u64 = undefined;
    for (0..C) |i| {
        h_descs_ref[i * 4 + 2] = d_c_ref.base() + i * kept * ch * 4;
        h_descs_ref[i * 4 + 3] = d_s_ref.base() + i * vh * dv * dk * 4;
    }
    var d_descs_ref = try t.upload(&h_descs_ref);
    defer d_descs_ref.free();
    for (0..C) |i| h_ptrs_ref[i] = d_descs_ref.base() + i * 4 * 8;
    var d_ptrs_ref = try t.upload(&h_ptrs_ref);
    defer d_ptrs_ref.free();
    for (0..C) |i| {
        try t.on.planGdnConvSingle(.{
            .x = d_x.base() + i * ch * 2,
            .kind = 2,
            .weight = d_wconv.base(),
            .qw = d_qw.base(),
            .kw_w = d_kw.base(),
            .eps = eps,
            .x_in = d_xin.base() + i * hidden * 2,
            .ga = d_wa.base(),
            .gb = d_wb.base(),
            .a_log = d_alog.base(),
            .dt_bias = d_dt.base(),
            .y = d_y_ref.base() + i * vw * 4,
            .flags = t.on.fnx_dec.flags,
            .plan = .{ .first = d_f1.base(), .count = d_cnt1.base(), .desc = d_ptrs_ref.base() + i * 8 },
            .layer = 0,
            .channels = @intCast(ch),
            .kernel = @intCast(conv_k),
            .key_heads = @intCast(kh),
            .value_heads = @intCast(vh),
            .dv = @intCast(dv),
            .x_k = @intCast(hidden),
        }, 1, st);
    }
    try t.on.tf_gnorm_out(ptr(?[*]const f32, d_y_ref), ptr(?[*]const f32, d_nw), ptr(?*const anyopaque, d_z), ptr(?*anyopaque, d_out_ref), 2, @intCast(C * vh), @intCast(dv), eps, 1, st);
    try t.stream.synchronize();

    const out_ref = try rig.download(u16, d_out_ref);
    defer gpa.free(out_ref);
    const out_bat = try rig.download(u16, d_out_bat);
    defer gpa.free(out_bat);
    try std.testing.expectEqualSlices(u16, out_ref, out_bat);

    const c_ref = try rig.download(u32, d_c_ref);
    defer gpa.free(c_ref);
    const c_bat = try rig.download(u32, d_c_bat);
    defer gpa.free(c_bat);
    try std.testing.expectEqualSlices(u32, c_ref, c_bat);

    const s_ref = try rig.download(u32, d_s_ref);
    defer gpa.free(s_ref);
    const s_bat = try rig.download(u32, d_s_bat);
    defer gpa.free(s_bat);
    try std.testing.expectEqualSlices(u32, s_ref, s_bat);
}

test "A7 GDN deferred anchor fused verify + flush matches split ring + anchor bit-for-bit" {
    const t = try Rig.open(1 << 25);
    defer t.close();
    const slots: usize = 4;
    const M: usize = 4;
    const rows = slots * M;
    const kh: usize = 4;
    const vh: usize = 8;
    const dk: usize = 128;
    const dv: usize = 128;
    const conv_k: usize = 4;
    const kept: usize = conv_k - 1;
    const max_w: usize = 16;
    const kw = kh * dk;
    const vw = vh * dv;
    const ch = 2 * kw + vw;
    const eps: f32 = 1e-6;
    const st = t.stream.handle;
    var rng: rig.Rng = .{ .state = 0xA7A4C02 };

    const h_x = try randBf16(&rng, rows * ch, 0.7);
    defer gpa.free(h_x);
    const h_a = try randBf16(&rng, rows * vh, 0.5);
    defer gpa.free(h_a);
    const h_b = try randBf16(&rng, rows * vh, 0.5);
    defer gpa.free(h_b);
    const h_wc = try randF32(&rng, ch * conv_k, 0.0, 0.4);
    defer gpa.free(h_wc);
    const h_qw = try randF32(&rng, dk, 0.1, 0.02);
    defer gpa.free(h_qw);
    const h_kw = try randF32(&rng, dk, 0.1, 0.02);
    defer gpa.free(h_kw);
    const h_al = try randF32(&rng, vh, -1.0, 0.3);
    defer gpa.free(h_al);
    const h_dt = try randF32(&rng, vh, -0.4, 0.3);
    defer gpa.free(h_dt);
    const h_c0 = try randF32(&rng, slots * kept * ch, 0.0, 0.5);
    defer gpa.free(h_c0);
    const h_s0 = try randF32(&rng, slots * vh * dv * dk, 0.0, 0.2);
    defer gpa.free(h_s0);

    var d_x = try t.upload(h_x);
    defer d_x.free();
    var d_a = try t.upload(h_a);
    defer d_a.free();
    var d_b = try t.upload(h_b);
    defer d_b.free();
    var d_wc = try t.upload(h_wc);
    defer d_wc.free();
    var d_qw = try t.upload(h_qw);
    defer d_qw.free();
    var d_kw = try t.upload(h_kw);
    defer d_kw.free();
    var d_al = try t.upload(h_al);
    defer d_al.free();
    var d_dt = try t.upload(h_dt);
    defer d_dt.free();

    const kept_w = kw + vw + 2 * vh;
    const kept_bytes = 4 * max_w * kept_w;
    const samp_bytes = 4 * max_w * ch;

    // Two identical slot sets: A = split_ring + gdn_anchor, B = fused gdn_conv_anchor_m8
    var d_ca = try t.upload(h_c0);
    defer d_ca.free();
    var d_sa = try t.upload(h_s0);
    defer d_sa.free();
    var d_cb = try t.upload(h_c0);
    defer d_cb.free();
    var d_sb = try t.upload(h_s0);
    defer d_sb.free();
    var d_ka0 = try t.alloc(slots * kept_bytes);
    defer d_ka0.free();
    var d_ka1 = try t.alloc(slots * kept_bytes);
    defer d_ka1.free();
    var d_smpa = try t.alloc(slots * samp_bytes);
    defer d_smpa.free();
    var d_kb0 = try t.alloc(slots * kept_bytes);
    defer d_kb0.free();
    var d_kb1 = try t.alloc(slots * kept_bytes);
    defer d_kb1.free();
    var d_smpb = try t.alloc(slots * samp_bytes);
    defer d_smpb.free();
    var d_qn = try t.alloc(rows * kw * 4);
    defer d_qn.free();
    var d_ya = try t.alloc(rows * vw * 4);
    defer d_ya.free();
    var d_yb = try t.alloc(rows * vw * 4);
    defer d_yb.free();

    const first = [_]i32{ 0, 4, 8, 12 };
    const count = [_]i32{ 4, 4, 4, 4 };
    const prev0 = [_]i32{ 0, 0, 0, 0 };
    const prev1 = [_]i32{ 2, 1, 3, 2 };
    var pidx: [slots * max_w]i32 = @splat(0);
    for (0..slots) |si| for (0..max_w) |k| {
        pidx[si * max_w + k] = @intCast(k);
    };
    var d_first = try t.upload(&first);
    defer d_first.free();
    var d_count = try t.upload(&count);
    defer d_count.free();
    var d_prev = try t.upload(&prev0);
    defer d_prev.free();
    var d_pidx = try t.upload(&pidx);
    defer d_pidx.free();

    var as_a: [slots]anchor_l.AnchorSlot = undefined;
    var as_b: [slots]anchor_l.AnchorSlot = undefined;
    for (0..slots) |si| {
        as_a[si] = .{ .conv = d_ca.base() + si * kept * ch * 4, .state = d_sa.base() + si * vh * dv * dk * 4, .samples = d_smpa.base() + si * samp_bytes, .prev_kept = d_ka1.base() + si * kept_bytes, .cur_kept = d_ka0.base() + si * kept_bytes };
        as_b[si] = .{ .conv = d_cb.base() + si * kept * ch * 4, .state = d_sb.base() + si * vh * dv * dk * 4, .samples = d_smpb.base() + si * samp_bytes, .prev_kept = d_kb1.base() + si * kept_bytes, .cur_kept = d_kb0.base() + si * kept_bytes };
    }
    var d_asa = try t.upload(&as_a);
    defer d_asa.free();
    var d_asb = try t.upload(&as_b);
    defer d_asb.free();

    // Round 1 (prev_n = 0), then Round 2 (ping-pong swap + prev_n = {2, 1, 3, 2})
    for (0..2) |rd| {
        if (rd == 1) {
            try t.stream.synchronize();
            for (0..slots) |si| {
                std.mem.swap(u64, &as_a[si].prev_kept, &as_a[si].cur_kept);
                std.mem.swap(u64, &as_b[si].prev_kept, &as_b[si].cur_kept);
            }
            try hip.raw.upload(d_asa, 0, std.mem.sliceAsBytes(&as_a), st);
            try hip.raw.upload(d_asb, 0, std.mem.sliceAsBytes(&as_b), st);
            try hip.raw.upload(d_prev, 0, std.mem.sliceAsBytes(&prev1), st);
        }
        const rra: anchor_l.AnchorRound = .{ .first = d_first.base(), .count = d_count.base(), .prev_n = d_prev.base(), .prev_idx = d_pidx.base(), .layer_slots = d_asa.base() };
        const rrb: anchor_l.AnchorRound = .{ .first = d_first.base(), .count = d_count.base(), .prev_n = d_prev.base(), .prev_idx = d_pidx.base(), .layer_slots = d_asb.base() };
        try t.on.convSplitRing(.{
            .x = d_x.base(),
            .kind = 2,
            .weight = d_wc.base(),
            .qn = d_qn.base(),
            .channels = @intCast(ch),
            .kernel = @intCast(conv_k),
            .kw = @intCast(kw),
            .vw = @intCast(vw),
            .qw = d_qw.base(),
            .kw_w = d_kw.base(),
            .eps = eps,
            .norm = 128,
            .ga = d_a.base(),
            .gb = d_b.base(),
            .a_log = d_al.base(),
            .dt_bias = d_dt.base(),
            .heads = @intCast(vh),
            .li = 0,
            .slots = @intCast(slots),
            .max_window = max_w,
            .round = rra,
        }, st);
        try t.on.planGdnAnchor(d_qn.base(), d_ya.base(), rra, 0, slots, kh, vh, dv, max_w, st);
        try t.on.planGdnConvAnchor(.{
            .x = d_x.base(),
            .kind = 2,
            .weight = d_wc.base(),
            .qw = d_qw.base(),
            .kw_w = d_kw.base(),
            .eps = eps,
            .ga = d_a.base(),
            .gb = d_b.base(),
            .a_log = d_al.base(),
            .dt_bias = d_dt.base(),
            .y = d_yb.base(),
            .flags = t.on.fnx_dec.flags,
            .round = rrb,
            .li = 0,
            .slots = @intCast(slots),
            .max_window = max_w,
            .channels = @intCast(ch),
            .kernel = @intCast(conv_k),
            .key_heads = @intCast(kh),
            .value_heads = @intCast(vh),
            .dv = @intCast(dv),
        }, 8, st);
        if (rd == 0) {
            // Compare slot zero to serial decode: both anchor kernels can share the same rounding error.
            var conv = try t.upload(h_c0[0 .. kept * ch]);
            defer conv.free();
            var state = try t.upload(h_s0[0 .. vh * dv * dk]);
            defer state.free();
            var k = try t.alloc(M * kw * 4);
            defer k.free();
            var v = try t.alloc(M * vw * 4);
            defer v.free();
            var gate = try t.alloc(M * vh * 4);
            defer gate.free();
            var beta = try t.alloc(M * vh * 4);
            defer beta.free();
            var y = try t.alloc(M * vw * 4);
            defer y.free();
            try t.on.tf_conv_split(.{
                .x = d_x.base(),
                .kind = 2,
                .weight = d_wc.base(),
                .state = conv.base(),
                .qn = d_qn.base(),
                .kn = k.base(),
                .v = v.base(),
                .channels = ch,
                .kernel = conv_k,
                .rows = M,
                .kw = kw,
                .vw = vw,
                .qw = d_qw.base(),
                .kw_w = d_kw.base(),
                .eps = eps,
                .norm = 128,
                .ga = d_a.base(),
                .gb = d_b.base(),
                .a_log = d_al.base(),
                .dt_bias = d_dt.base(),
                .gate = gate.base(),
                .beta = beta.base(),
                .gcount = M * vh,
                .heads = vh,
            }, st);
            try t.on.tf_gated_delta(ptr(?[*]const f32, d_qn), ptr(?[*]const f32, k), ptr(?[*]const f32, v), ptr(?[*]const f32, gate), ptr(?[*]const f32, beta), ptr(?[*]f32, state), ptr(?[*]f32, y), 1, M, kh, vh, dk, dv, st, null);
            try t.stream.synchronize();
            const serial = try rig.download(u32, y);
            defer gpa.free(serial);
            var actual: [M * vw]u32 = undefined;

            // The one-row fused path must also agree when the next window switches to a tree.
            try conv.upload(0, std.mem.sliceAsBytes(h_c0[0 .. kept * ch]));
            try state.upload(0, std.mem.sliceAsBytes(h_s0[0 .. vh * dv * dk]));
            var desc = try t.upload(&[_]u64{ 0, 0, conv.base(), state.base() });
            defer desc.free();
            var descs = try t.upload(&[_]u64{desc.base()});
            defer descs.free();
            var one = try t.upload(&[_]i32{1});
            defer one.free();
            try t.on.planGdnConvSingle(.{
                .x = d_x.base(),
                .kind = 2,
                .weight = d_wc.base(),
                .qw = d_qw.base(),
                .kw_w = d_kw.base(),
                .eps = eps,
                .ga = d_a.base(),
                .gb = d_b.base(),
                .a_log = d_al.base(),
                .dt_bias = d_dt.base(),
                .y = y.base(),
                .flags = t.on.fnx_dec.flags,
                .plan = .{ .first = d_first.base(), .count = one.base(), .desc = descs.base() },
                .channels = ch,
                .kernel = conv_k,
                .key_heads = kh,
                .value_heads = vh,
                .dv = dv,
            }, 1, st);
            try t.stream.synchronize();
            try y.download(0, std.mem.sliceAsBytes(actual[0..vw]));
            try std.testing.expectEqualSlices(u32, serial[0..vw], actual[0..vw]);
            for ([_]DeviceBuffer{ d_ya, d_yb }) |got| {
                try got.download(0, std.mem.sliceAsBytes(&actual));
                try std.testing.expectEqualSlices(u32, serial, &actual);
            }
        }
    }
    // Flush final kept rows into live conv & FP32 GDN states
    try t.stream.synchronize();
    for (0..slots) |si| {
        std.mem.swap(u64, &as_a[si].prev_kept, &as_a[si].cur_kept);
        std.mem.swap(u64, &as_b[si].prev_kept, &as_b[si].cur_kept);
    }
    try hip.raw.upload(d_asa, 0, std.mem.sliceAsBytes(&as_a), st);
    try hip.raw.upload(d_asb, 0, std.mem.sliceAsBytes(&as_b), st);
    const rra_f: anchor_l.AnchorRound = .{ .first = d_first.base(), .count = d_count.base(), .prev_n = d_prev.base(), .prev_idx = d_pidx.base(), .layer_slots = d_asa.base() };
    const rrb_f: anchor_l.AnchorRound = .{ .first = d_first.base(), .count = d_count.base(), .prev_n = d_prev.base(), .prev_idx = d_pidx.base(), .layer_slots = d_asb.base() };
    try t.on.convFlushRing(rra_f, slots, 1, ch, kept, max_w, st);
    try t.on.planGdnAnchorFlush(rra_f, slots, 1, kh, vh, dv, max_w, st);
    try t.on.convFlushRing(rrb_f, slots, 1, ch, kept, max_w, st);
    try t.on.planGdnAnchorFlush(rrb_f, slots, 1, kh, vh, dv, max_w, st);
    try t.stream.synchronize();

    const ya = try rig.download(u32, d_ya);
    defer gpa.free(ya);
    const yb = try rig.download(u32, d_yb);
    defer gpa.free(yb);
    try std.testing.expectEqualSlices(u32, ya, yb);

    const ca = try rig.download(u32, d_ca);
    defer gpa.free(ca);
    const cb = try rig.download(u32, d_cb);
    defer gpa.free(cb);
    try std.testing.expectEqualSlices(u32, ca, cb);

    const sa = try rig.download(u32, d_sa);
    defer gpa.free(sa);
    const sb = try rig.download(u32, d_sb);
    defer gpa.free(sb);
    try std.testing.expectEqualSlices(u32, sa, sb);
}
