//! Host-checkable planted source controls and Gate 5 limits for Inkling 2 Small Metal 4 NAX kernels.
const std = @import("std");

pub const Edit = struct { from: []const u8, to: []const u8 };

pub const LimitSpec = struct {
    name: [:0]const u8,
    threads: usize,
    tg_memory: usize,
};

pub const F32Control = enum {
    logits_cap,
    router_bias,
    router_nan_fallback,
    ar_norm_scale,
    dense_prefill_drop,
    conv_static_div,
    mlp_partial_drop,
    q4_drop_bias,
};

pub const Exl3Control = enum {
    conv_dynamic_div,
    exl3_sm_drop,
    exl3_prefill_drop,
};

pub const Q8Control = enum {
    q8_dense_drop_scale,
    q8_deq_drop_scale,
    dspark_logits_cap,
};

pub const f32_limits = [_]LimitSpec{
    .{ .name = "tf_ink2_small_logits_units_1", .threads = 256, .tg_memory = 1024 },
    .{ .name = "tf_ink2_small_logits_units_16", .threads = 256, .tg_memory = 16384 },
    .{ .name = "tf_ink2_small_router_f32_1", .threads = 256, .tg_memory = 1024 },
    .{ .name = "tf_ink2_small_router_f32_16", .threads = 256, .tg_memory = 16384 },
    .{ .name = "tf_ink2_small_router_f32_64", .threads = 256, .tg_memory = 16384 },
    .{ .name = "tf_ink2_small_router_decode", .threads = 256, .tg_memory = 0 },
    .{ .name = "tf_ink2_small_router_topk", .threads = 256, .tg_memory = 800 },
    .{ .name = "tf_ink2_small_ar_norm", .threads = 192, .tg_memory = 512 },
    .{ .name = "tf_ink2_small_dense_prefill", .threads = 256, .tg_memory = 12288 },
    .{ .name = "tf_ink2_small_dspark_kappa_fast", .threads = 256, .tg_memory = 0 },
    .{ .name = "tf_ink2_small_attn_gqa2", .threads = 32, .tg_memory = 0 },
    .{ .name = "tf_ink2_small_conv_static_fused", .threads = 256, .tg_memory = 0 },
    .{ .name = "tf_ink2_small_q4_gemm_8", .threads = 256, .tg_memory = 8192 },
    .{ .name = "tf_ink2_small_q4_gemm_16", .threads = 256, .tg_memory = 16384 },
    .{ .name = "tf_ink2_small_mlp_partial_widen", .threads = 256, .tg_memory = 0 },
};

pub const exl3_limits = [_]LimitSpec{
    .{ .name = "tf_ink2_small_exl3_group_compact", .threads = 256, .tg_memory = 1536 },
    .{ .name = "tf_ink2_small_exl3_sm_m1", .threads = 256, .tg_memory = 3072 },
    .{ .name = "tf_ink2_small_exl3_sm_m2", .threads = 256, .tg_memory = 3072 },
    .{ .name = "tf_ink2_small_exl3_sm_m4", .threads = 256, .tg_memory = 4096 },
    .{ .name = "tf_ink2_small_exl3_sm_m8", .threads = 256, .tg_memory = 8192 },
    .{ .name = "tf_ink2_small_exl3_sm_m16", .threads = 256, .tg_memory = 16384 },
    .{ .name = "tf_ink2_small_exl3_prefill", .threads = 256, .tg_memory = 14848 },
    .{ .name = "tf_ink2_small_exl3_swiglu_rot", .threads = 64, .tg_memory = 1280 },
    .{ .name = "tf_ink2_small_conv_dynamic_fused", .threads = 256, .tg_memory = 128 },
    .{ .name = "tf_ink2_small_exl3_group_sorted", .threads = 256, .tg_memory = 3136 },
    .{ .name = "tf_ink2_small_exl3_rot_in_sorted", .threads = 256, .tg_memory = 0 },
    .{ .name = "tf_ink2_small_exl3_swiglu_rot_sorted", .threads = 256, .tg_memory = 2048 },
};

pub const q8_limits = [_]LimitSpec{
    .{ .name = "tf_ink2_small_quant_q8", .threads = 256, .tg_memory = 0 },
    .{ .name = "tf_ink2_small_q8_dense_1", .threads = 256, .tg_memory = 1024 },
    .{ .name = "tf_ink2_small_q8_dense_8", .threads = 256, .tg_memory = 8192 },
    .{ .name = "tf_ink2_small_q8_dense_16", .threads = 256, .tg_memory = 16384 },
    .{ .name = "tf_ink2_small_q8_dense6_1", .threads = 256, .tg_memory = 1024 },
    .{ .name = "tf_ink2_small_q8_dense6_8", .threads = 256, .tg_memory = 8192 },
    .{ .name = "tf_ink2_small_q8_dense6_16", .threads = 256, .tg_memory = 16384 },
    .{ .name = "tf_ink2_small_q8_logits_1", .threads = 256, .tg_memory = 1024 },
    .{ .name = "tf_ink2_small_q8_logits_8", .threads = 256, .tg_memory = 8192 },
    .{ .name = "tf_ink2_small_q8_logits_16", .threads = 256, .tg_memory = 16384 },
    .{ .name = "tf_ink2_small_q8_deq_bf16", .threads = 256, .tg_memory = 0 },
    .{ .name = "tf_ink2_small_bf16_dyn", .threads = 128, .tg_memory = 0 },
    .{ .name = "tf_ink2_small_bf16_dyn3", .threads = 128, .tg_memory = 0 },
    .{ .name = "tf_ink2_small_dspark_logits_q8", .threads = 256, .tg_memory = 8320 },
};

fn f32Edit(ctl: F32Control) Edit {
    return switch (ctl) {
        .logits_cap => .{
            .from = "return 30.0f * precise::tanh(precise::divide(x, 30.0f));",
            .to = "return x;",
        },
        .router_bias => .{
            .from = "float k0 = s0 + bias[e0];",
            .to = "float k0 = s0;",
        },
        .router_nan_fallback => .{
            .from = "if (any_nan) {",
            .to = "if (false) {",
        },
        .ar_norm_scale => .{
            .from = "eff[s] = (dp * means[s]) * 0x1.e2b7dep-7f;",
            .to = "eff[s] = dp * means[s];",
        },
        .dense_prefill_drop => .{
            .from = "op.run(left, right, acc0);",
            .to = "acc0[0] += 1.0f;",
        },
        .conv_static_div => .{
            .from = "out[ulong(r) * C + c] = bfloat(precise::divide(sum, inv_s5));",
            .to = "out[ulong(r) * C + c] = bfloat(sum);",
        },
        .mlp_partial_drop => .{
            .from = "const bfloat bf = bfloat(partial[i] + float(mlp_conv[i]));",
            .to = "const bfloat bf = bfloat(partial[i]);",
        },
        .q4_drop_bias => .{
            .from = "const half4 wv = fma((SC), half4((U) & 0xfu, ((U) >> 4u) & 0xfu, ((U) >> 8u) & 0xfu, (U) >> 12u), (BI));",
            .to = "const half4 wv = (SC) * half4((U) & 0xfu, ((U) >> 4u) & 0xfu, ((U) >> 8u) & 0xfu, (U) >> 12u);",
        },
    };
}

fn exl3Edit(ctl: Exl3Control) Edit {
    return switch (ctl) {
        .conv_dynamic_div => .{
            .from = "out[ulong(r) * C + c] = bfloat(precise::divide(sum, 3.0f));",
            .to = "out[ulong(r) * C + c] = bfloat(sum);",
        },
        .exl3_sm_drop => .{
            .from = "for (uint o = 1u; o < 8u; ++o) v += part[(o * MAX_M + sg) * 32u + lane];",
            .to = "for (uint o = 1u; o < 4u; ++o) v += part[(o * MAX_M + sg) * 32u + lane];",
        },
        .exl3_prefill_drop => .{
            .from = "SMALL_PF_STORE(acc0, r_base0);",
            .to = "SMALL_PF_STORE(acc1, r_base0);",
        },
    };
}

fn q8Edit(ctl: Q8Control) Edit {
    return switch (ctl) {
        .q8_dense_drop_scale => .{
            .from = "const bfloat4 b0 = bfloat4(float4(as_type<char4>(pk0[sub])) * sc0);",
            .to = "const bfloat4 b0 = bfloat4(float4(as_type<char4>(pk0[sub])) * (sc0 * 0.5f));",
        },
        .q8_deq_drop_scale => .{
            .from = "*(device bfloat4*)(out)       = bfloat4(float4(as_type<char4>(pk.x)) * sc);",
            .to = "*(device bfloat4*)(out)       = bfloat4(float4(as_type<char4>(pk.x)));",
        },
        .dspark_logits_cap => .{
            .from = "const bfloat capped = bfloat(30.0f * tanh(float(logit) / 30.0f));",
            .to = "const bfloat capped = logit;",
        },
    };
}

pub fn applyExact(a: std.mem.Allocator, production: []const u8, e: Edit) ![]u8 {
    if (std.mem.count(u8, production, e.from) != 1) return error.ControlEditMissing;
    return std.mem.replaceOwned(u8, a, production, e.from, e.to);
}

pub fn f32Source(a: std.mem.Allocator, production: []const u8, ctl: F32Control) ![]u8 {
    return applyExact(a, production, f32Edit(ctl));
}

pub fn exl3Source(a: std.mem.Allocator, production: []const u8, ctl: Exl3Control) ![]u8 {
    return applyExact(a, production, exl3Edit(ctl));
}

pub fn q8Source(a: std.mem.Allocator, production: []const u8, ctl: Q8Control) ![]u8 {
    return applyExact(a, production, q8Edit(ctl));
}

pub fn f32Name(ctl: F32Control) []const u8 {
    return switch (ctl) {
        inline else => |k| "control: metal inkling2 small_nax " ++ @tagName(k),
    };
}

pub fn exl3Name(ctl: Exl3Control) []const u8 {
    return switch (ctl) {
        inline else => |k| "control: metal inkling2 small_nax " ++ @tagName(k),
    };
}

pub fn q8Name(ctl: Q8Control) []const u8 {
    return switch (ctl) {
        inline else => |k| "control: metal inkling2 small_nax " ++ @tagName(k),
    };
}

test "every Small NAX F32 and EXL3 control applies strictly once and refuses missing or doubled sources" {
    const f32_src = @import("inkling2_small_f32_kernels").dense_f32_suffix;
    const exl3_a = @import("inkling2_small_exl3_kernels").exl3_small_suffix;
    const exl3_b = @import("inkling2_small_exl3_prefill").exl3_prefill_suffix;
    const a = std.testing.allocator;
    const exl3_src = try std.mem.concat(a, u8, &.{ exl3_a, exl3_b });
    defer a.free(exl3_src);
    const f32_twice = try std.mem.concat(a, u8, &.{ f32_src, f32_src });
    defer a.free(f32_twice);
    const exl3_twice = try std.mem.concat(a, u8, &.{ exl3_src, exl3_src });
    defer a.free(exl3_twice);

    for (std.enums.values(F32Control)) |ctl| {
        const changed = try f32Source(a, f32_src, ctl);
        defer a.free(changed);
        try std.testing.expectError(error.ControlEditMissing, f32Source(a, changed, ctl));
        try std.testing.expectError(error.ControlEditMissing, f32Source(a, "", ctl));
        try std.testing.expectError(error.ControlEditMissing, f32Source(a, f32_twice, ctl));
    }
    for (std.enums.values(Exl3Control)) |ctl| {
        const changed = try exl3Source(a, exl3_src, ctl);
        defer a.free(changed);
        try std.testing.expectError(error.ControlEditMissing, exl3Source(a, changed, ctl));
        try std.testing.expectError(error.ControlEditMissing, exl3Source(a, "", ctl));
        try std.testing.expectError(error.ControlEditMissing, exl3Source(a, exl3_twice, ctl));
    }
}
