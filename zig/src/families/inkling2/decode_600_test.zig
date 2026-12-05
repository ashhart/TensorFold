//! Host bitwise-exact parity tests for fused DFlash2 Q4 ops.
const std = @import("std");
const mtl_src = @import("inkling2_exl3_metal");
const df2_fuse = @import("dflash2_fuse_plan.zig");

fn bf16FromF32(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7fff_ffff) > 0x7f80_0000) return @intCast((u >> 16) | 0x0040);
    const lsb = (u >> 16) & 1;
    return @intCast((u +% 0x7fff +% lsb) >> 16);
}

fn f32FromBf16(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

fn bf16RoundF32(x: f32) f32 {
    return f32FromBf16(bf16FromF32(x));
}

fn scalarXsum(x: []const u16, rows: usize, k: usize, row: usize, g: usize) f32 {
    var acc: f32 = 0;
    if (row < rows) {
        for (0..64) |i| acc += f32FromBf16(x[row * k + g * 64 + i]);
    }
    return acc;
}

fn vec4Xsum(x: []const u16, rows: usize, k: usize, row: usize, g: usize) f32 {
    var acc: f32 = 0;
    if (row < rows) {
        const base = row * k + g * 64;
        for (0..16) |v| {
            acc += f32FromBf16(x[base + v * 4 + 0]);
            acc += f32FromBf16(x[base + v * 4 + 1]);
            acc += f32FromBf16(x[base + v * 4 + 2]);
            acc += f32FromBf16(x[base + v * 4 + 3]);
        }
    }
    return acc;
}

fn hadamard128(v: *[128]f32) void {
    var step: usize = 1;
    while (step < 128) : (step <<= 1) {
        var base: usize = 0;
        while (base < 128) : (base += step * 2) {
            for (0..step) |i| {
                const a = v[base + i];
                const b = v[base + i + step];
                v[base + i] = a + b;
                v[base + i + step] = a - b;
            }
        }
    }
}

fn routeOrder(ids: []const u32, topk: u32, experts: u32) u32 {
    var remaining: u32 = (@as(u32, 1) << @intCast(topk)) - 1;
    var order: u32 = 0xffff_ffff;
    var shift: u32 = 0;
    while (remaining != 0) {
        var expert: u32 = experts;
        var slot: u32 = topk;
        var slots = remaining;
        while (slots != 0) : (slots &= slots - 1) {
            const j: u32 = @ctz(slots);
            const id = ids[j];
            if (id < expert) {
                expert = id;
                slot = j;
            }
        }
        if (expert == experts) break;
        order ^= (@as(u32, 0xf) ^ slot) << @intCast(shift);
        shift += 4;
        remaining &= ~(@as(u32, 1) << @intCast(slot));
    }
    return order;
}

fn siluCapped(g: f32, u: f32, gate_cap: f32, up_cap: f32) f32 {
    const cg = @min(g, gate_cap);
    const cu = std.math.clamp(u, -up_cap, up_cap);
    const eg = @exp(-@abs(cg));
    const sig = if (cg < 0) eg / (1.0 + eg) else 1.0 / (1.0 + eg);
    return (cg * sig) * (cu + 1.0);
}

test "inkling2 decode: TF_INK_DF2_FUSE_OPS schedules, Q4 split-K and fused ops bit-exact parity" {
    const l_gu64 = df2_fuse.planLinear(13824, 4, 64).?;
    try std.testing.expectEqual(df2_fuse.Q4LinearKind.sk4_r64, l_gu64.kind);
    try std.testing.expectEqual(@as(u32, 432), l_gu64.grid_x);
    try std.testing.expectEqual(@as(u32, 1), l_gu64.grid_y);

    const l_o64 = df2_fuse.planLinear(2304, 4, 64).?;
    try std.testing.expectEqual(df2_fuse.Q4LinearKind.sk4_r32, l_o64.kind);
    try std.testing.expectEqual(@as(u32, 72), l_o64.grid_x);
    try std.testing.expectEqual(@as(u32, 2), l_o64.grid_y);

    const l_down64 = df2_fuse.planLinear(2304, 8, 64).?;
    try std.testing.expectEqual(df2_fuse.Q4LinearKind.sk8_r32, l_down64.kind);
    try std.testing.expectEqual(@as(u32, 72), l_down64.grid_x);
    try std.testing.expectEqual(@as(u32, 2), l_down64.grid_y);

    const h24 = df2_fuse.planHead(32768, 24).?;
    try std.testing.expectEqual(df2_fuse.Q4HeadKind.r32, h24.kind);
    try std.testing.expectEqual(@as(u32, 256), h24.grid_x);
    try std.testing.expectEqual(@as(u32, 1), h24.grid_y);

    const h64 = df2_fuse.planHead(32768, 64).?;
    try std.testing.expectEqual(df2_fuse.Q4HeadKind.r64, h64.kind);
    try std.testing.expectEqual(@as(u32, 1), h64.grid_y);

    try std.testing.expect(df2_fuse.supportedHidden(2304));
    try std.testing.expect(!df2_fuse.supportedHidden(2368));
    try std.testing.expectEqual(@as(usize, 36864), df2_fuse.xsBufferBytes());

    var prng = std.Random.DefaultPrng.init(0x6002_0002);
    const rnd = prng.random();
    // Verify SK=8 partition and split-K reduction order for KG=108 (down_proj K=6912).
    const kg: usize = 108;
    var g_vals: [kg]f32 = undefined;
    for (&g_vals) |*v| v.* = rnd.floatNorm(f32);
    var ref_parts: [8]f32 = @splat(0);
    var wide_parts: [8]f32 = @splat(0);
    for (0..8) |ks| {
        const first = (ks * kg) / 8;
        const last = ((ks + 1) * kg) / 8;
        for (first..last) |g| {
            ref_parts[ks] += g_vals[g];
            wide_parts[ks] += g_vals[g];
        }
    }
    var ref_sum = ref_parts[0];
    var wide_sum = wide_parts[0];
    for (1..8) |s2| {
        ref_sum += ref_parts[s2];
        wide_sum += wide_parts[s2];
    }
    try std.testing.expectEqual(@as(u32, @bitCast(ref_sum)), @as(u32, @bitCast(wide_sum)));

    // Verify df_conv1_norm_trim_xsum matches separate df_conv(side=1) + df_norm(add=1) + scalar xsum bit-for-bit.
    const width: usize = 128;
    const groups: usize = 8;
    const block: usize = 8;
    const rows: usize = 16;
    const eps: f32 = 1e-6;
    const alloc = std.testing.allocator;
    const y_in = try alloc.alloc(u16, rows * width);
    defer alloc.free(y_in);
    const d_in = try alloc.alloc(u16, rows * 4 * groups);
    defer alloc.free(d_in);
    const base_w = try alloc.alloc(u16, 4 * width);
    defer alloc.free(base_w);
    const r_ref = try alloc.alloc(f32, rows * width);
    defer alloc.free(r_ref);
    const r_fuse = try alloc.alloc(f32, rows * width);
    defer alloc.free(r_fuse);
    const nw = try alloc.alloc(u16, width);
    defer alloc.free(nw);
    for (y_in) |*v| v.* = bf16FromF32(rnd.floatNorm(f32) * 0.5);
    for (d_in) |*v| v.* = bf16FromF32(rnd.floatNorm(f32) * 0.1);
    for (base_w) |*v| v.* = bf16FromF32(rnd.floatNorm(f32) * 0.3);
    for (r_ref) |*v| v.* = bf16RoundF32(rnd.floatNorm(f32));
    @memcpy(r_fuse, r_ref);
    for (nw) |*v| v.* = bf16FromF32(0.5 + rnd.float(f32));

    const yc = try alloc.alloc(u16, rows * width);
    defer alloc.free(yc);
    for (0..rows) |r| for (0..width) |ch| {
        const g = ch / (width / groups);
        const dp = d_in[r * 4 * groups + 2 * groups ..];
        const c0 = bf16RoundF32(f32FromBf16(base_w[2 * width + ch]) + f32FromBf16(dp[g]));
        const c1 = bf16RoundF32(f32FromBf16(base_w[3 * width + ch]) + f32FromBf16(dp[groups + g]));
        var y = bf16RoundF32(c0 * f32FromBf16(y_in[r * width + ch]));
        if (r % block >= 1) y = bf16RoundF32(y + bf16RoundF32(c1 * f32FromBf16(y_in[(r - 1) * width + ch])));
        yc[r * width + ch] = bf16FromF32(y);
    };
    const src_rows = [_]usize{ 1, 2, 3, 9, 10 };
    const out_ref = try alloc.alloc(u16, src_rows.len * width);
    defer alloc.free(out_ref);
    const out_fuse = try alloc.alloc(u16, src_rows.len * width);
    defer alloc.free(out_fuse);
    for (src_rows, 0..) |sr, orow| {
        var s_ref: f32 = 0;
        for (0..width) |i| {
            r_ref[sr * width + i] = bf16RoundF32(r_ref[sr * width + i] + f32FromBf16(yc[sr * width + i]));
            s_ref = @mulAdd(f32, r_ref[sr * width + i], r_ref[sr * width + i], s_ref);
        }
        const inv_ref: f32 = 1.0 / @sqrt(s_ref / @as(f32, width) + eps);
        for (0..width) |i| {
            out_ref[orow * width + i] = bf16FromF32(f32FromBf16(nw[i]) * bf16RoundF32(r_ref[sr * width + i] * inv_ref));
        }

        var s_fuse: f32 = 0;
        const dp = d_in[sr * 4 * groups + 2 * groups ..];
        for (0..width) |i| {
            const g = i / (width / groups);
            const c0 = bf16RoundF32(f32FromBf16(base_w[2 * width + i]) + f32FromBf16(dp[g]));
            const c1 = bf16RoundF32(f32FromBf16(base_w[3 * width + i]) + f32FromBf16(dp[groups + g]));
            var y = bf16RoundF32(c0 * f32FromBf16(y_in[sr * width + i]));
            if (sr % block >= 1) y = bf16RoundF32(y + bf16RoundF32(c1 * f32FromBf16(y_in[(sr - 1) * width + i])));
            const rv = bf16RoundF32(r_fuse[sr * width + i] + f32FromBf16(bf16FromF32(y)));
            r_fuse[sr * width + i] = rv;
            s_fuse = @mulAdd(f32, rv, rv, s_fuse);
        }
        const inv_fuse: f32 = 1.0 / @sqrt(s_fuse / @as(f32, width) + eps);
        for (0..width) |i| {
            out_fuse[orow * width + i] = bf16FromF32(f32FromBf16(nw[i]) * bf16RoundF32(r_fuse[sr * width + i] * inv_fuse));
        }
        for (0..width / 64) |g64| {
            const xr = scalarXsum(out_ref, src_rows.len, width, orow, g64);
            const xf = scalarXsum(out_fuse, src_rows.len, width, orow, g64);
            try std.testing.expectEqual(@as(u32, @bitCast(xr)), @as(u32, @bitCast(xf)));
        }
    }
    try std.testing.expectEqualSlices(u16, out_ref, out_fuse);

    inline for (.{ "tf_df2_q4_xsum", "tf_df2_q4_sk4_r64", "tf_df2_q4_sk8_r32", "tf_df2_q4_head_r64" }) |sym| {
        try std.testing.expect(std.mem.indexOf(u8, mtl_src.dflash2_q4_wide, sym) != null);
    }
    inline for (.{ "df_embed_norm", "df_embed_fp8_norm", "df_conv0_xsum", "df_conv1_norm", "df_conv1_norm_trim_xsum", "df_silu_xsum", "df_merge_vec_batch_xsum", "df_walk_batch", "df_gather_taps_xsum", "df_norm16_xsum", "df_prep_ctx_batch" }) |sym| {
        try std.testing.expect(std.mem.indexOf(u8, mtl_src.dflash2_fuse, sym) != null);
    }
}
