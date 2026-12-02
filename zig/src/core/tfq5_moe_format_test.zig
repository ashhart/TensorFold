//! Synthetic two-projection and gated TFQ expert shard compatibility.
const std = @import("std");
const tfq5 = @import("tfq5_format.zig");

fn buildSyntheticMoeShard(
    alloc: std.mem.Allocator,
    num_experts: u32,
    hidden: u32,
    inter: u32,
    has_gate: bool,
    seed: u64,
) ![]u8 {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();

    const projs_per_expert: usize = if (has_gate) 3 else 2;
    const total_tensors: usize = @as(usize, num_experts) * projs_per_expert;
    const sc_gu: usize = @intCast(tfq5.matScales(inter, hidden));
    const sc_dn: usize = @intCast(tfq5.matScales(hidden, inter));

    var metas = try alloc.alloc(tfq5.Tfp5TensorMeta, total_tensors);
    defer alloc.free(metas);
    var scales_list: std.ArrayList(u16) = .empty;
    defer scales_list.deinit(alloc);
    var susv_list: std.ArrayList(u16) = .empty;
    defer susv_list.deinit(alloc);
    var words_list: std.ArrayList(u32) = .empty;
    defer words_list.deinit(alloc);

    const rates = [_]u32{ 4, 6, 8, 5 };
    var mi: usize = 0;
    for (0..num_experts) |e| {
        const rate_up: u32 = rates[e % rates.len];
        const rate_dn: u32 = rates[(e + 1) % rates.len];
        const rate_gt: u32 = rates[(e + 2) % rates.len];

        const Spec = struct { suffix: []const u8, r: u32, c: u32, rate: u32, sc_n: usize };
        const specs_3 = [_]Spec{
            .{ .suffix = "gate", .r = inter, .c = hidden, .rate = rate_gt, .sc_n = sc_gu },
            .{ .suffix = "up", .r = inter, .c = hidden, .rate = rate_up, .sc_n = sc_gu },
            .{ .suffix = "down", .r = hidden, .c = inter, .rate = rate_dn, .sc_n = sc_dn },
        };
        const specs_2 = [_]Spec{
            .{ .suffix = "up", .r = inter, .c = hidden, .rate = rate_up, .sc_n = sc_gu },
            .{ .suffix = "down", .r = hidden, .c = inter, .rate = rate_dn, .sc_n = sc_dn },
        };
        const specs: []const Spec = if (has_gate) &specs_3 else &specs_2;

        for (specs) |sp| {
            const wc: usize = @intCast(try tfq5.tensorU32Words(sp.r, sp.c, sp.rate));
            const w_off: u64 = words_list.items.len;
            try words_list.ensureUnusedCapacity(alloc, wc);
            for (0..wc) |_| words_list.appendAssumeCapacity(rng.int(u32));

            const sc_off: u32 = @intCast(scales_list.items.len);
            try scales_list.ensureUnusedCapacity(alloc, sp.sc_n);
            for (0..sp.sc_n) |_| scales_list.appendAssumeCapacity(@bitCast(@as(f16, @floatCast(0.05 + rng.float(f32) * 0.1))));

            const su_off: u32 = @intCast(susv_list.items.len);
            try susv_list.ensureUnusedCapacity(alloc, sp.c);
            for (0..sp.c) |_| susv_list.appendAssumeCapacity(@bitCast(@as(f16, @floatCast(0.75 + rng.float(f32) * 0.5))));

            const sv_off: u32 = @intCast(susv_list.items.len);
            try susv_list.ensureUnusedCapacity(alloc, sp.r);
            for (0..sp.r) |_| susv_list.appendAssumeCapacity(@bitCast(@as(f16, @floatCast(0.75 + rng.float(f32) * 0.5))));

            var m = std.mem.zeroes(tfq5.Tfp5TensorMeta);
            const nm = std.fmt.bufPrint(&m.name, "e{d:0>3}.{s}", .{ e, sp.suffix }) catch unreachable;
            _ = nm;
            m.r = sp.r;
            m.c = sp.c;
            m.orig_r = sp.r;
            m.orig_c = sp.c;
            m.rate_x2 = sp.rate;
            m.flags = tfq5.flag_has_su | tfq5.flag_has_sv;
            m.sc_off = sc_off;
            m.su_off = su_off;
            m.sv_off = sv_off;
            m.word_off = w_off;
            m.word_count = wc;
            m.weight_xxh64 = std.hash.XxHash64.hash(0, std.mem.sliceAsBytes(words_list.items[@intCast(w_off)..][0..wc]));
            metas[mi] = m;
            mi += 1;
        }
    }

    const off_meta: u64 = 64;
    const off_scales: u64 = tfq5.alignUp16k(off_meta + @as(u64, total_tensors) * 128);
    const off_su_sv: u64 = tfq5.alignUp16k(off_scales + @as(u64, scales_list.items.len) * 2);
    const off_weights: u64 = tfq5.alignUp16k(off_su_sv + @as(u64, susv_list.items.len) * 2);
    const total_size: usize = @intCast(tfq5.alignUp16k(off_weights + @as(u64, words_list.items.len) * 4));

    const buf = try alloc.alloc(u8, total_size);
    @memset(buf, 0);
    const hdr: tfq5.Tfp5Header = .{
        .magic = tfq5.magic_tfp5,
        .version = tfq5.format_version,
        .num_tensors = @intCast(total_tensors),
        .flags = 0,
        .off_meta = off_meta,
        .off_scales = off_scales,
        .off_su_sv = off_su_sv,
        .off_weights = off_weights,
        .total_scale_halfs = scales_list.items.len,
        .total_weight_words = words_list.items.len,
    };
    @memcpy(buf[0..64], std.mem.asBytes(&hdr));
    @memcpy(buf[@intCast(off_meta)..][0 .. total_tensors * 128], std.mem.sliceAsBytes(metas));
    @memcpy(buf[@intCast(off_scales)..][0 .. scales_list.items.len * 2], std.mem.sliceAsBytes(scales_list.items));
    @memcpy(buf[@intCast(off_su_sv)..][0 .. susv_list.items.len * 2], std.mem.sliceAsBytes(susv_list.items));
    @memcpy(buf[@intCast(off_weights)..][0 .. words_list.items.len * 4], std.mem.sliceAsBytes(words_list.items));
    return buf;
}

test "TFQ5: 2-projection Ergo MoE (has_gate=false) and 3-projection SwiGLU MoE shard parsing and CPU ref" {
    const alloc = std.testing.allocator;
    const pw = tfq5.buildCanonicalPwV5();
    const num_experts: u32 = 4;
    const hidden: u32 = 128;
    const inter: u32 = 128;

    // 1. 2-projection Ergo shard (e000.up + e000.down, no gate)
    const ergo_raw = try buildSyntheticMoeShard(alloc, num_experts, hidden, inter, false, 0x4552474F);
    defer alloc.free(ergo_raw);
    const ergo_shard = try tfq5.validateTfp5Shard(ergo_raw);
    try std.testing.expectEqual(false, try tfq5.mixed.shardHasGate(ergo_shard, num_experts));

    const ergo_metas = try tfq5.mixed.buildMoeMetas(alloc, ergo_shard, num_experts, hidden, inter, 0, num_experts);
    defer alloc.free(ergo_metas);
    const ergo_ud = try tfq5.mixed.buildMoeMetasUpDown(alloc, ergo_shard, num_experts, hidden, inter, 1, 2);
    defer alloc.free(ergo_ud);
    try std.testing.expectEqual(@as(usize, 2), ergo_ud.len);
    for (ergo_metas) |em| {
        try std.testing.expect(!em.hasGate());
        try std.testing.expectEqual(@as(u32, 0), em.gate_rate_x2);
        try std.testing.expectEqual(@as(u64, 0), em.gate_word_off);
        try std.testing.expectEqual(@as(u32, 0), em.gate_sc_off);
        try std.testing.expectEqual(@as(u32, 0), em.flags & 0b11);
        try std.testing.expect(tfq5.validRateX2(em.up_rate_x2));
        try std.testing.expect(tfq5.validRateX2(em.down_rate_x2));
    }
    try std.testing.expectEqualDeep(ergo_metas[1], ergo_ud[0]);
    try std.testing.expectEqualDeep(ergo_metas[2], ergo_ud[1]);

    // Verify moeExpertRef(.relu2) matches manual up -> bf16(relu(f32(u))^2) -> down
    var x: [128]f32 = undefined;
    for (0..128) |i| x[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 64)) * 0.02;
    var y_ergo: [128]f64 = undefined;
    try tfq5.mixed.moeExpertRef(alloc, ergo_shard.weights, ergo_shard.scales, ergo_shard.su_sv, ergo_metas[2], hidden, inter, &pw.lut_fp16, &x, .relu2, 0.0, 0.0, &y_ergo);
    // SwiGLU mode must fail on gate-less expert metadata
    try std.testing.expectError(error.InvalidTfq5Geometry, tfq5.mixed.moeExpertRef(alloc, ergo_shard.weights, ergo_shard.scales, ergo_shard.su_sv, ergo_metas[2], hidden, inter, &pw.lut_fp16, &x, .swiglu_plain, 0.0, 0.0, &y_ergo));

    // Manual verification of expert 2
    const em2 = ergo_metas[2];
    const u_wc: usize = @intCast(try tfq5.tensorU32Words(inter, hidden, em2.up_rate_x2));
    const d_wc: usize = @intCast(try tfq5.tensorU32Words(hidden, inter, em2.down_rate_x2));
    var u_ref: [128]f64 = undefined;
    try tfq5.matvecRef(ergo_shard.weights[@intCast(em2.up_word_off)..][0..u_wc], ergo_shard.scales[em2.up_sc_off..][0..1], inter, hidden, em2.up_rate_x2, &pw.lut_fp16, ergo_shard.su_sv[em2.up_su_off..][0..hidden], ergo_shard.su_sv[em2.up_sv_off..][0..inter], &x, &u_ref);
    var act_ref: [128]f32 = undefined;
    for (0..128) |i| {
        const uf: f32 = @floatCast(u_ref[i]);
        const r: f32 = @max(uf, 0.0);
        act_ref[i] = @floatCast(tfq5.mixed.roundBf16F64(@as(f64, r * r)));
    }
    var y_manual: [128]f64 = undefined;
    try tfq5.matvecRef(ergo_shard.weights[@intCast(em2.down_word_off)..][0..d_wc], ergo_shard.scales[em2.down_sc_off..][0..1], hidden, inter, em2.down_rate_x2, &pw.lut_fp16, ergo_shard.su_sv[em2.down_su_off..][0..inter], ergo_shard.su_sv[em2.down_sv_off..][0..hidden], &act_ref, &y_manual);
    for (0..128) |i| try std.testing.expectApproxEqAbs(y_manual[i], y_ergo[i], 1e-12);

    // Reject stray .gate tensor masquerading in a 2-projection shard
    const bad_ergo = try alloc.dupe(u8, ergo_raw);
    defer alloc.free(bad_ergo);
    const m0: *align(1) tfq5.Tfp5TensorMeta = @ptrCast(bad_ergo[64..][0..128]);
    @memset(&m0.name, 0);
    @memcpy(m0.name[0.."e000.gate".len], "e000.gate");
    const bad_shard = try tfq5.validateTfp5Shard(bad_ergo);
    try std.testing.expectError(error.InvalidTfq5Shard, tfq5.mixed.buildMoeMetas(alloc, bad_shard, num_experts, hidden, inter, 0, num_experts));

    // 2. 3-projection SwiGLU shard remains 100% backwards-compatible
    const swiglu_raw = try buildSyntheticMoeShard(alloc, num_experts, hidden, inter, true, 0x53574947);
    defer alloc.free(swiglu_raw);
    const swiglu_shard = try tfq5.validateTfp5Shard(swiglu_raw);
    try std.testing.expectEqual(true, try tfq5.mixed.shardHasGate(swiglu_shard, num_experts));
    try std.testing.expectError(error.InvalidTfq5Shard, tfq5.mixed.buildMoeMetasUpDown(alloc, swiglu_shard, num_experts, hidden, inter, 0, num_experts));
    const swiglu_metas = try tfq5.mixed.buildMoeMetas(alloc, swiglu_shard, num_experts, hidden, inter, 0, num_experts);
    defer alloc.free(swiglu_metas);
    for (swiglu_metas) |em| try std.testing.expect(em.hasGate());
    var y_swi: [128]f64 = undefined;
    try tfq5.mixed.moeExpertRef(alloc, swiglu_shard.weights, swiglu_shard.scales, swiglu_shard.su_sv, swiglu_metas[0], hidden, inter, &pw.lut_fp16, &x, .swiglu_plain, 0.0, 0.0, &y_swi);
    for (y_swi) |v| try std.testing.expect(std.math.isFinite(v));
}
