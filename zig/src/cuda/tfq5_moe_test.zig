//! Synthetic TFQ expert compaction across two and three projections.
const std = @import("std");
const tfq5 = @import("tfq3_format.zig").tfq5;
const moe = @import("tfq5_moe.zig");
const expertSlice = moe.expertSlice;
const compactMoeSlice = moe.compactMoeSlice;

fn buildTestMoeShard(
    alloc: std.mem.Allocator,
    num_experts: u32,
    dims: u32,
    inter: u32,
    has_gate: bool,
    seed: u64,
) ![]u8 {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const per_e: usize = if (has_gate) 3 else 2;
    const total: usize = @as(usize, num_experts) * per_e;
    const sc_gu: usize = @intCast(tfq5.matScales(inter, dims));
    const sc_dn: usize = @intCast(tfq5.matScales(dims, inter));

    const metas = try alloc.alloc(tfq5.Tfp5TensorMeta, total);
    defer alloc.free(metas);
    var scales: std.ArrayList(u16) = .empty;
    defer scales.deinit(alloc);
    var susv: std.ArrayList(u16) = .empty;
    defer susv.deinit(alloc);
    var words: std.ArrayList(u32) = .empty;
    defer words.deinit(alloc);

    const rates = [_]u32{ 6, 4, 8, 5 };
    var mi: usize = 0;
    for (0..num_experts) |e| {
        const Spec = struct { suffix: []const u8, r: u32, c: u32, rate: u32, sc_n: usize };
        const s3 = [_]Spec{
            .{ .suffix = "gate", .r = inter, .c = dims, .rate = rates[(e + 2) % rates.len], .sc_n = sc_gu },
            .{ .suffix = "up", .r = inter, .c = dims, .rate = rates[e % rates.len], .sc_n = sc_gu },
            .{ .suffix = "down", .r = dims, .c = inter, .rate = rates[(e + 1) % rates.len], .sc_n = sc_dn },
        };
        const s2 = [_]Spec{
            .{ .suffix = "up", .r = inter, .c = dims, .rate = rates[e % rates.len], .sc_n = sc_gu },
            .{ .suffix = "down", .r = dims, .c = inter, .rate = rates[(e + 1) % rates.len], .sc_n = sc_dn },
        };
        const specs: []const Spec = if (has_gate) &s3 else &s2;
        for (specs) |sp| {
            const wc: usize = @intCast(try tfq5.tensorU32Words(sp.r, sp.c, sp.rate));
            const w_off: u64 = words.items.len;
            try words.ensureUnusedCapacity(alloc, wc);
            for (0..wc) |_| words.appendAssumeCapacity(rng.int(u32));

            const sc_off: u32 = @intCast(scales.items.len);
            try scales.ensureUnusedCapacity(alloc, sp.sc_n);
            for (0..sp.sc_n) |_| scales.appendAssumeCapacity(@bitCast(@as(f16, @floatCast(0.04 + rng.float(f32) * 0.12))));

            const su_off: u32 = @intCast(susv.items.len);
            try susv.ensureUnusedCapacity(alloc, sp.c);
            for (0..sp.c) |_| susv.appendAssumeCapacity(@bitCast(@as(f16, @floatCast(0.7 + rng.float(f32) * 0.6))));

            const sv_off: u32 = @intCast(susv.items.len);
            try susv.ensureUnusedCapacity(alloc, sp.r);
            for (0..sp.r) |_| susv.appendAssumeCapacity(@bitCast(@as(f16, @floatCast(0.7 + rng.float(f32) * 0.6))));

            var m = std.mem.zeroes(tfq5.Tfp5TensorMeta);
            _ = std.fmt.bufPrint(&m.name, "e{d:0>3}.{s}", .{ e, sp.suffix }) catch unreachable;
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
            m.weight_xxh64 = std.hash.XxHash64.hash(0, std.mem.sliceAsBytes(words.items[@intCast(w_off)..][0..wc]));
            metas[mi] = m;
            mi += 1;
        }
    }

    const off_meta: u64 = 64;
    const off_scales: u64 = tfq5.alignUp16k(off_meta + @as(u64, total) * 128);
    const off_su_sv: u64 = tfq5.alignUp16k(off_scales + @as(u64, scales.items.len) * 2);
    const off_weights: u64 = tfq5.alignUp16k(off_su_sv + @as(u64, susv.items.len) * 2);
    const size: usize = @intCast(tfq5.alignUp16k(off_weights + @as(u64, words.items.len) * 4));
    const buf = try alloc.alloc(u8, size);
    @memset(buf, 0);
    const hdr: tfq5.Tfp5Header = .{
        .magic = tfq5.magic_tfp5,
        .version = tfq5.format_version,
        .num_tensors = @intCast(total),
        .flags = 0,
        .off_meta = off_meta,
        .off_scales = off_scales,
        .off_su_sv = off_su_sv,
        .off_weights = off_weights,
        .total_scale_halfs = scales.items.len,
        .total_weight_words = words.items.len,
    };
    @memcpy(buf[0..64], std.mem.asBytes(&hdr));
    @memcpy(buf[@intCast(off_meta)..][0 .. total * 128], std.mem.sliceAsBytes(metas));
    @memcpy(buf[@intCast(off_scales)..][0 .. scales.items.len * 2], std.mem.sliceAsBytes(scales.items));
    @memcpy(buf[@intCast(off_su_sv)..][0 .. susv.items.len * 2], std.mem.sliceAsBytes(susv.items));
    @memcpy(buf[@intCast(off_weights)..][0 .. words.items.len * 4], std.mem.sliceAsBytes(words.items));
    return buf;
}

test "CUDA TFQ5: 2-projection Ergo MoE (has_gate=false) and 3-projection SwiGLU EP-in-TP compaction parity" {
    const gpa = std.testing.allocator;
    const pw = tfq5.buildCanonicalPwV5();
    const total_experts: u32 = 4;
    const dims: u32 = 128;
    const inter: u32 = 128;

    var x: [128]f32 = undefined;
    for (0..128) |i| x[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 64)) * 0.015;

    for ([_]bool{ false, true }) |has_gate| {
        const mode: tfq5.MoeActMode = if (has_gate) .swiglu_plain else .relu2;
        const raw = try buildTestMoeShard(gpa, total_experts, dims, inter, has_gate, if (has_gate) 0x3333 else 0x2222);
        defer gpa.free(raw);
        const parsed = try tfq5.validateTfp5Shard(raw);
        const full_metas = try tfq5.mixed.buildMoeMetas(gpa, parsed, total_experts, dims, inter, 0, total_experts);
        defer gpa.free(full_metas);

        for ([_]usize{ 1, 2, 4 }) |world| {
            var covered: usize = 0;
            for (0..world) |rank| {
                const part = try expertSlice(total_experts, world, rank);
                covered += part.count;
                var sl = try compactMoeSlice(gpa, parsed, total_experts, dims, inter, @intCast(part.first), @intCast(part.count));
                defer sl.deinit(gpa);
                try std.testing.expectEqual(has_gate, sl.has_gate);
                try std.testing.expectEqual(part.count, sl.metas.len);

                const c_w = std.mem.bytesAsSlice(u32, sl.words);
                const c_sc = std.mem.bytesAsSlice(u16, sl.scales);
                const c_susv = std.mem.bytesAsSlice(u16, sl.su_sv);

                for (0..part.count) |li| {
                    const global_e = part.first + li;
                    if (!has_gate) {
                        try std.testing.expect(!sl.metas[li].hasGate());
                        try std.testing.expectEqual(@as(u32, 0), sl.metas[li].gate_rate_x2);
                        try std.testing.expectEqual(@as(u64, 0), sl.metas[li].gate_word_off);
                        try std.testing.expectEqual(@as(u32, 0), sl.metas[li].gate_sc_off);
                        try std.testing.expectEqual(@as(u32, 0), sl.metas[li].flags & 0b11);
                    } else {
                        try std.testing.expect(sl.metas[li].hasGate());
                    }

                    var y_full: [128]f64 = undefined;
                    var y_comp: [128]f64 = undefined;
                    try tfq5.mixed.moeExpertRef(gpa, parsed.weights, parsed.scales, parsed.su_sv, full_metas[global_e], dims, inter, &pw.lut_fp16, &x, mode, 0.0, 0.0, &y_full);
                    try tfq5.mixed.moeExpertRef(gpa, c_w, c_sc, c_susv, sl.metas[li], dims, inter, &pw.lut_fp16, &x, mode, 0.0, 0.0, &y_comp);
                    for (0..128) |i| try std.testing.expectApproxEqAbs(y_full[i], y_comp[i], 1e-12);
                }
            }
            try std.testing.expectEqual(@as(usize, total_experts), covered);
        }
    }
}
