//! Every registry name walks the actual launch resolver without compiling or loading a shader.
const std = @import("std");
const registry = @import("contract").registry;
const launches = @import("metal_limits.zig");

test "Metal launch map: every registered launch and control has a resolver branch" {
    var missing: usize = 0;
    for ([_][]const @import("contract").limits.MetalLaunch{ &registry.all_metal, &registry.metal_controls }) |list| {
        for (list) |d| launches.requireMapped(d) catch |err| {
            std.debug.print("UNMAPPED {s}: {t}\n", .{ d.name, err });
            missing += 1;
        };
    }
    std.debug.print("Metal launch map: {d} registered launches, {d} controls, {d} missing\n", .{ registry.all_metal.len, registry.metal_controls.len, missing });
    try std.testing.expectEqual(@as(usize, 0), missing);
}

test "Metal launch map: every DSpark limit pipeline has a resolver branch" {
    var count: usize = 0;
    for (registry.all_metal) |d| {
        if (!std.mem.startsWith(u8, d.name, "metal inkling2 dspark ")) continue;
        try launches.requireMapped(d);
        count += 1;
    }
    try std.testing.expectEqual(@as(usize, 12), count);
}

test "Metal launch map: unknown registrations stay errors on every chip" {
    try std.testing.expectError(error.UnknownLaunch, launches.requireMapped(.{ .name = "unregistered family missing_kernel", .threads = 32, .tg_memory = 0 }));
}

test {
    _ = @import("metal_support.zig");
    _ = @import("metal_muse_glimmer_mapping_test.zig");
}

test "TFQ3 prefill keeps accumulation under the threadgroup-memory cliff" {
    try @import("mlx_tf_kernels").tfq3_split_prefill_contract.check();
}

test "Metal launch map: Inkling 2 EXL3 tensor-unit launches follow their loaders" {
    var dspark_units: usize = 0;
    var dspark_base: usize = 0;
    var units: usize = 0;
    var pre_m5: usize = 0;
    for (registry.all_metal) |d| {
        const dspark = std.mem.startsWith(u8, d.name, "metal inkling2_exl3 dspark_");
        if (!dspark and !std.mem.startsWith(u8, d.name, "metal inkling2 exl3_units ")) continue;
        try launches.requireMapped(d);
        try std.testing.expect(launches.supported(.{ .units = true }, d, false));
        const only = !launches.supported(.{ .units = false }, d, false);
        if (dspark) {
            try std.testing.expectEqual(std.mem.startsWith(u8, d.name, "metal inkling2_exl3 dspark_units "), only);
            if (only) dspark_units += 1 else dspark_base += 1;
        } else {
            // The records mark a launch with no M1/M2 compile; for exl3_units that is the tensor-unit source.
            try std.testing.expectEqual(!d.offline, only);
            if (only) units += 1 else pre_m5 += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 2), dspark_units);
    try std.testing.expectEqual(@as(usize, 14), dspark_base);
    try std.testing.expectEqual(@as(usize, 24), units);
    try std.testing.expectEqual(@as(usize, 9), pre_m5);
}

test "Metal launch map: LFM2 masked prompt follows its loader on each device class" {
    var masked: usize = 0;
    for (registry.all_metal) |d| {
        if (!std.mem.startsWith(u8, d.name, "lfm2 masked prompt ")) continue;
        masked += 1;
        try launches.requireMapped(d);
        try std.testing.expect(!launches.supported(.{ .units = false }, d, false));
        try std.testing.expect(launches.supported(.{ .units = true }, d, false));
    }
    try std.testing.expect(masked > 0);
    const base = @import("contract").limits.MetalLaunch{ .name = "metal lfm2 lfm2_embed_b4", .threads = 32, .tg_memory = 0 };
    try launches.requireMapped(base);
    try std.testing.expect(launches.supported(.{ .units = false }, base, false));
}

test "Metal launch map: DeepSeek-V4.1 tensor-unit expert launches follow their loader" {
    var units: usize = 0;
    var simd: usize = 0;
    for (registry.all_metal) |d| {
        if (std.mem.startsWith(u8, d.name, "dsv41 xmma units ")) {
            units += 1;
            try launches.requireMapped(d);
            try std.testing.expect(!launches.supported(.{ .units = false }, d, false));
            try std.testing.expect(launches.supported(.{ .units = true }, d, false));
        } else if (std.mem.startsWith(u8, d.name, "dsv41 xmma ")) {
            simd += 1;
            try launches.requireMapped(d);
            try std.testing.expect(launches.supported(.{ .units = false }, d, false));
        }
    }
    try std.testing.expectEqual(@as(usize, 4), units);
    try std.testing.expectEqual(@as(usize, 4), simd);
}

test "Metal launch map: paged prompt variants follow M5 and simdgroup eligibility" {
    var count: usize = 0;
    for (registry.all_metal) |d| {
        if (!std.mem.startsWith(u8, d.name, "qwen27 prompt ")) continue;
        count += 1;
        const units = std.mem.indexOf(u8, d.name, " m5 ") != null or std.mem.indexOf(u8, d.name, " tensor ") != null;
        try launches.requireMapped(d);
        try std.testing.expectEqual(!units, launches.supported(.{ .units = false }, d, false));
        try std.testing.expectEqual(units, launches.supported(.{ .units = true }, d, false));
    }
    try std.testing.expectEqual(@as(usize, 36), count);
}

test "Metal launch map: Inkling2 MMA launches resolve and support all Metal GPUs" {
    var count: usize = 0;
    for (registry.all_metal) |d| {
        if (!std.mem.startsWith(u8, d.name, "metal inkling2 mma ")) continue;
        count += 1;
        try launches.requireMapped(d);
        try std.testing.expect(launches.supported(.{ .units = false }, d, false));
        try std.testing.expect(launches.supported(.{ .units = true }, d, false));
    }
    try std.testing.expectEqual(@as(usize, 8), count);
}

test "Metal launch map: every expert tensor-unit launch is M5-only and resolves" {
    var count: usize = 0;
    for (registry.all_metal) |launch| {
        if (!std.mem.startsWith(u8, launch.name, "metal inkling2 units ")) continue;
        try launches.requireMapped(launch);
        try std.testing.expect(!launches.supported(.{ .units = false }, launch, false));
        try std.testing.expect(launches.supported(.{ .units = true }, launch, false));
        count += 1;
    }
    try std.testing.expectEqual(@as(usize, 10), count);
}

test "Metal launch map: Flash Next ANE pack and merge resolve on every GPU and other functions are refused" {
    var count: usize = 0;
    for (registry.all_metal) |d| {
        if (!std.mem.startsWith(u8, d.name, "flashnext ane ")) continue;
        count += 1;
        try launches.requireMapped(d);
        try std.testing.expect(launches.supported(.{ .units = false }, d, false));
        try std.testing.expect(launches.supported(.{ .units = true }, d, false));
    }
    try std.testing.expectEqual(@as(usize, 2), count);
    try std.testing.expectError(error.UnknownLaunch, launches.requireMapped(.{ .name = "flashnext ane fnext_ane_other", .threads = 64, .tg_memory = 0 }));
}
test "Metal launch map: Qwen4 expert blocks, grouped router and check kernels follow their loader" {
    const want = [_]struct { []const u8, u32 }{
        .{ "qwen4-native blocks tfq6_block_quant", 32 },           .{ "qwen4-native blocks tfq6_block_dot", 128 },
        .{ "qwen4-native blocks tfq6_block_gate_up", 32 },         .{ "qwen4-native blocks tfq6_block_down", 32 },
        .{ "qwen4-native group q4_route_group", 1024 },            .{ "qwen4-native group bad_nan q4_route_group", 1024 },
        .{ "qwen4-native group bad_repeat q4_route_group", 1024 }, .{ "qwen4-native group bad_tail q4_route_group", 1024 },
        .{ "qwen4-native group bad_sums q4_route_group", 1024 },   .{ "qwen4-native group q4_check_keep", 32 },
        .{ "qwen4-native group q4_check_count", 32 },
    };
    for (want) |w| {
        var found: usize = 0;
        for (registry.all_metal) |d| if (std.mem.eql(u8, d.name, w[0])) {
            found += 1;
            try std.testing.expectEqual(w[1], d.threads);
            try std.testing.expectEqual(w[1], d.reserved);
            try launches.requireMapped(d);
            try std.testing.expect(launches.supported(.{ .units = false }, d, false));
            try std.testing.expectEqual(!std.mem.startsWith(u8, d.name, "qwen4-native blocks "), launches.supported(.{ .units = true }, d, false));
        };
        try std.testing.expectEqual(@as(usize, 1), found);
    }
}

test "Metal launch map: every DSpark tensor-unit launch is M5-only and resolves" {
    var count: usize = 0;
    for (registry.all_metal) |launch| {
        if (!std.mem.startsWith(u8, launch.name, "metal inkling2 dspark_units ")) continue;
        try launches.requireMapped(launch);
        try std.testing.expect(!launches.supported(.{ .units = false }, launch, false));
        try std.testing.expect(launches.supported(.{ .units = true }, launch, false));
        count += 1;
    }
    try std.testing.expectEqual(@as(usize, 2), count);
}

test "Metal launch map: Qwen4 Metal 4 NAX launches are M5-only and non-NAX launches support M1-M5" {
    var nax_count: usize = 0;
    var base_count: usize = 0;
    var q8_count: usize = 0;
    var df_nax_count: usize = 0;
    var df_base_count: usize = 0;
    for (registry.all_metal) |d| {
        if (std.mem.startsWith(u8, d.name, "qwen4-native nax ")) {
            try launches.requireMapped(d);
            try std.testing.expect(!launches.supported(.{ .units = false }, d, false));
            try std.testing.expect(launches.supported(.{ .units = true }, d, false));
            nax_count += 1;
        } else if (std.mem.startsWith(u8, d.name, "qwen4-native dflash2 nax ")) {
            try launches.requireMapped(d);
            try std.testing.expect(!launches.supported(.{ .units = false }, d, false));
            try std.testing.expect(launches.supported(.{ .units = true }, d, false));
            df_nax_count += 1;
        } else if (std.mem.startsWith(u8, d.name, "qwen4-native dflash2 q8 ") or std.mem.startsWith(u8, d.name, "qwen4-native dflash2 q6 ")) {
            try launches.requireMapped(d);
            try std.testing.expect(launches.supported(.{ .units = false }, d, false));
            try std.testing.expect(launches.supported(.{ .units = true }, d, false));
            df_base_count += 1;
        } else if (std.mem.startsWith(u8, d.name, "qwen4-native q8 ")) {
            try launches.requireMapped(d);
            try std.testing.expect(launches.supported(.{ .units = false }, d, false));
            try std.testing.expect(launches.supported(.{ .units = true }, d, false));
            q8_count += 1;
        } else if (std.mem.startsWith(u8, d.name, "qwen4-native bf16 ") or std.mem.startsWith(u8, d.name, "qwen4-native gdn-fast ") or std.mem.startsWith(u8, d.name, "qwen4-native ple-batch ") or std.mem.startsWith(u8, d.name, "qwen4-native qsa-batch ") or std.mem.startsWith(u8, d.name, "qwen4-native exl3") or std.mem.startsWith(u8, d.name, "qwen4-native draw ") or std.mem.startsWith(u8, d.name, "qwen4-native lm-head-argmax-p2 ")) {
            try launches.requireMapped(d);
            try std.testing.expect(launches.supported(.{ .units = false }, d, false));
            try std.testing.expect(launches.supported(.{ .units = true }, d, false));
            base_count += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 81), nax_count);
    try std.testing.expectEqual(@as(usize, 41), q8_count);
    try std.testing.expectEqual(@as(usize, 56), base_count);
    try std.testing.expectEqual(@as(usize, 1), df_nax_count);
    try std.testing.expectEqual(@as(usize, 11), df_base_count);
}

test "Metal launch map: the opt-in EXL3 fast decode launches are mapped on M3 and M5" {
    var count: usize = 0;
    for (registry.all_metal) |d| {
        if (!std.mem.startsWith(u8, d.name, "dsv41 exl3 fast decode ")) continue;
        count += 1;
        try launches.requireMapped(d);
        const fused = std.mem.indexOf(u8, d.name, "decode_out_") != null;
        try std.testing.expectEqual(@as(u32, if (fused) 512 else 256), d.threads);
        try std.testing.expectEqual(@as(u32, if (fused) 512 else 256), d.reserved);
        const rows: u32 = if (std.mem.endsWith(u8, d.name, "_r1")) 1 else if (std.mem.endsWith(u8, d.name, "_r2")) 2 else 4;
        try std.testing.expectEqual(rows * (if (fused) @as(u32, 4096) else 2048), d.tg_memory);
        try std.testing.expect(d.offline);
        try std.testing.expect(launches.supported(.{ .units = false }, d, false));
        try std.testing.expect(launches.supported(.{ .units = true }, d, false));
    }
    try std.testing.expectEqual(@as(usize, 6), count);
}

test "Metal launch map: all three EXL3 split stages are mapped on M3 and M5" {
    var count: usize = 0;
    for (registry.all_metal) |d| {
        if (!std.mem.startsWith(u8, d.name, "dsv41 exl3 row tf_exl3_matmul_row_")) continue;
        if (std.mem.indexOf(u8, d.name, "row_walk") != null) continue;
        count += 1;
        try launches.requireMapped(d);
        try std.testing.expectEqual(@as(u32, 32), d.threads);
        try std.testing.expectEqual(@as(u32, 32), d.reserved);
        try std.testing.expectEqual(@as(u32, 0), d.tg_memory);
        try std.testing.expect(d.offline);
        try std.testing.expect(launches.supported(.{ .units = false }, d, false));
        try std.testing.expect(launches.supported(.{ .units = true }, d, false));
    }
    try std.testing.expectEqual(@as(usize, 3), count);
}

test "Metal launch map: both EXL3 fused rotate_in walk kernels are mapped on M3 and M5" {
    var count: usize = 0;
    for (registry.all_metal) |d| {
        if (!std.mem.startsWith(u8, d.name, "dsv41 exl3 row tf_exl3_matmul_row_walk_rot")) continue;
        count += 1;
        try launches.requireMapped(d);
        try std.testing.expectEqual(@as(u32, 1024), d.threads);
        try std.testing.expectEqual(@as(u32, 1024), d.reserved);
        try std.testing.expectEqual(@as(u32, 16384), d.tg_memory);
        try std.testing.expect(d.offline);
        try std.testing.expect(launches.supported(.{ .units = false }, d, false));
        try std.testing.expect(launches.supported(.{ .units = true }, d, false));
    }
    try std.testing.expectEqual(@as(usize, 2), count);
}

test "Metal launch map: the 32-row EXL3 prefill is mapped on M3 and M5" {
    var count: usize = 0;
    for (registry.all_metal) |d| {
        if (!std.mem.startsWith(u8, d.name, "dsv41 exl3 row tf_exl3_matmul_prefill")) continue;
        count += 1;
        try launches.requireMapped(d);
        try std.testing.expectEqual(@as(u32, 128), d.threads);
        try std.testing.expectEqual(@as(u32, 128), d.reserved);
        try std.testing.expectEqual(@as(u32, 3072), d.tg_memory);
        try std.testing.expect(d.offline);
        try std.testing.expect(launches.supported(.{ .units = false }, d, false));
        try std.testing.expect(launches.supported(.{ .units = true }, d, false));
    }
    try std.testing.expectEqual(@as(usize, 1), count);
}

test "Metal launch map: both EXL3 one-pass walk kernels are mapped on M3 and M5" {
    var count: usize = 0;
    for (registry.all_metal) |d| {
        if (!std.mem.startsWith(u8, d.name, "dsv41 exl3 row tf_exl3_matmul_row_walk")) continue;
        if (std.mem.indexOf(u8, d.name, "_rot") != null) continue;
        count += 1;
        try launches.requireMapped(d);
        try std.testing.expectEqual(@as(u32, 1024), d.threads);
        try std.testing.expectEqual(@as(u32, 1024), d.reserved);
        try std.testing.expectEqual(@as(u32, 4096), d.tg_memory);
        try std.testing.expect(d.offline);
        try std.testing.expect(launches.supported(.{ .units = false }, d, false));
        try std.testing.expect(launches.supported(.{ .units = true }, d, false));
    }
    try std.testing.expectEqual(@as(usize, 2), count);
}

test "Metal launch map: the three EXL3 multi-row walk kernels are mapped on M3 and M5" {
    var count: usize = 0;
    for (registry.all_metal) |d| {
        if (!std.mem.startsWith(u8, d.name, "dsv41 exl3 row tf_exl3_matmul_rows_walk")) continue;
        count += 1;
        try launches.requireMapped(d);
        try std.testing.expectEqual(@as(u32, 1024), d.threads);
        try std.testing.expectEqual(@as(u32, 1024), d.reserved);
        try std.testing.expectEqual(@as(u32, 4096), d.tg_memory);
        try std.testing.expect(d.offline);
        try std.testing.expect(launches.supported(.{ .units = false }, d, false));
        try std.testing.expect(launches.supported(.{ .units = true }, d, false));
    }
    try std.testing.expectEqual(@as(usize, 3), count);
}

test "Metal launch map: Ozaki-II dense and B2 MoE launches are M5-only and small-row launches are Metal 3.2" {
    var dense_count: usize = 0;
    var small_count: usize = 0;
    var moe_count: usize = 0;
    var moe_small_count: usize = 0;
    for (registry.all_metal) |d| {
        if (std.mem.startsWith(u8, d.name, "dsv41 exl3 ozaki dense ")) {
            dense_count += 1;
            try launches.requireMapped(d);
            try std.testing.expectEqual(d.threads, d.reserved);
            try std.testing.expect(!d.offline);
            try std.testing.expect(!launches.supported(.{ .units = false }, d, false));
            try std.testing.expect(launches.supported(.{ .units = true }, d, false));
        } else if (std.mem.startsWith(u8, d.name, "dsv41 exl3 ozaki small ")) {
            small_count += 1;
            try launches.requireMapped(d);
            try std.testing.expectEqual(d.threads, d.reserved);
            try std.testing.expect(d.offline);
            try std.testing.expect(launches.supported(.{ .units = false }, d, false));
            try std.testing.expect(launches.supported(.{ .units = true }, d, false));
        } else if (std.mem.startsWith(u8, d.name, "dsv41 exl3 ozaki moe small ")) {
            moe_small_count += 1;
            try launches.requireMapped(d);
            try std.testing.expectEqual(d.threads, d.reserved);
            try std.testing.expect(d.offline);
            try std.testing.expect(launches.supported(.{ .units = false }, d, false));
            try std.testing.expect(launches.supported(.{ .units = true }, d, false));
        } else if (std.mem.startsWith(u8, d.name, "dsv41 exl3 ozaki moe ")) {
            moe_count += 1;
            try launches.requireMapped(d);
            try std.testing.expectEqual(d.threads, d.reserved);
            try std.testing.expect(!d.offline);
            try std.testing.expect(!launches.supported(.{ .units = false }, d, false));
            try std.testing.expect(launches.supported(.{ .units = true }, d, false));
        }
    }
    try std.testing.expectEqual(@as(usize, 24), dense_count);
    try std.testing.expectEqual(@as(usize, 52), small_count);
    try std.testing.expectEqual(@as(usize, 14), moe_count);
    try std.testing.expectEqual(@as(usize, 11), moe_small_count);
}

test "Metal launch map: the opt-in EXL3 TensorOps prefill launches are M5-only and mapped" {
    var count: usize = 0;
    for (registry.all_metal) |d| {
        if (!std.mem.startsWith(u8, d.name, "dsv41 exl3 tensorops ")) continue;
        count += 1;
        try launches.requireMapped(d);
        try std.testing.expectEqual(d.threads, d.reserved);
        try std.testing.expect(!d.offline);
        try std.testing.expect(!launches.supported(.{ .units = false }, d, false));
        try std.testing.expect(launches.supported(.{ .units = true }, d, false));
    }
    try std.testing.expectEqual(@as(usize, 49), count);
}

test "Metal launch map: the opt-in TF_DSV41_EXL3_EXACT launches are mapped, the tensor-unit nine M5-only" {
    var count: usize = 0;
    for (registry.all_metal) |d| {
        if (!std.mem.startsWith(u8, d.name, "dsv41 exl3 exact ")) continue;
        count += 1;
        try launches.requireMapped(d);
        try std.testing.expectEqual(d.threads, d.reserved);
        const units = std.mem.startsWith(u8, d.name, "dsv41 exl3 exact units ");
        try std.testing.expectEqual(!units, d.offline);
        try std.testing.expectEqual(!units, launches.supported(.{ .units = false }, d, false));
        try std.testing.expect(launches.supported(.{ .units = true }, d, false));
    }
    try std.testing.expectEqual(@as(usize, 11), count);
}

test "Metal launch map: the opt-in TF_DSV41_EXL3_ROUND launches are mapped, the tensor-unit ten M5-only" {
    var count: usize = 0;
    for (registry.all_metal) |d| {
        if (!std.mem.startsWith(u8, d.name, "dsv41 exl3 round ")) continue;
        count += 1;
        try launches.requireMapped(d);
        try std.testing.expectEqual(d.threads, d.reserved);
        const units = std.mem.startsWith(u8, d.name, "dsv41 exl3 round units ");
        try std.testing.expectEqual(!units, d.offline);
        try std.testing.expectEqual(!units, launches.supported(.{ .units = false }, d));
        try std.testing.expect(launches.supported(.{ .units = true }, d));
    }
    try std.testing.expectEqual(@as(usize, 11), count);
}

test "Metal launch map: DeepSeek-V4.1 NAX attention launches are M5-only and mapped" {
    var count: usize = 0;
    for (registry.all_metal) |d| {
        if (!std.mem.startsWith(u8, d.name, "dsv41 attn nax ")) continue;
        count += 1;
        try launches.requireMapped(d);
        try std.testing.expectEqual(@as(u32, 128), d.threads);
        try std.testing.expectEqual(@as(u32, 128), d.reserved);
        try std.testing.expectEqual(@as(u32, 8320), d.tg_memory);
        try std.testing.expect(!d.offline);
        try std.testing.expect(!launches.supported(.{ .units = false }, d, false));
        try std.testing.expect(launches.supported(.{ .units = true }, d, false));
    }
    try std.testing.expectEqual(@as(usize, 2), count);
}

test "Metal launch map: gguf row projection launches resolve on every Metal GPU" {
    var count: usize = 0;
    for (registry.all_metal) |d| {
        if (!std.mem.startsWith(u8, d.name, "gguf row projection ")) continue;
        count += 1;
        try launches.requireMapped(d);
        try std.testing.expectEqual(@as(u32, 64), d.threads);
        try std.testing.expectEqual(@as(u32, 64), d.reserved);
        try std.testing.expectEqual(@as(u32, 0), d.tg_memory);
        try std.testing.expect(launches.supported(.{ .units = false }, d, false));
        try std.testing.expect(launches.supported(.{ .units = true }, d, false));
    }
    try std.testing.expectEqual(@as(usize, 12), count);
}

test "Metal launch map: Qwen4 zero-sync MTP chain and adaptive QSA split-K support M1-M5" {
    var mtp_count: usize = 0;
    var splitk_count: usize = 0;
    for (registry.all_metal) |d| {
        if (std.mem.startsWith(u8, d.name, "qwen4-native mtp-chain ")) {
            try launches.requireMapped(d);
            try std.testing.expect(launches.supported(.{ .units = false }, d, false));
            try std.testing.expect(launches.supported(.{ .units = true }, d, false));
            mtp_count += 1;
        } else if (std.mem.startsWith(u8, d.name, "qwen4-native qsa-splitk ")) {
            try launches.requireMapped(d);
            try std.testing.expect(launches.supported(.{ .units = false }, d, false));
            try std.testing.expect(launches.supported(.{ .units = true }, d, false));
            splitk_count += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 4), mtp_count);
    try std.testing.expectEqual(@as(usize, 2), splitk_count);
}

test "Metal launch map: Qwen4 zero-copy safetensors MoE kernels support M1-M5" {
    var sf_count: usize = 0;
    for (registry.all_metal) |d| {
        if (!std.mem.startsWith(u8, d.name, "qwen4-native sf-moe ")) continue;
        try launches.requireMapped(d);
        try std.testing.expectEqual(d.threads, d.reserved);
        try std.testing.expectEqual(@as(u32, 0), d.tg_memory);
        try std.testing.expect(launches.supported(.{ .units = false }, d, false));
        try std.testing.expect(launches.supported(.{ .units = true }, d, false));
        sf_count += 1;
    }
    try std.testing.expectEqual(@as(usize, 10), sf_count);
}

test "Metal launch map: NemoChonk fast wide-residual launches map and support M1-M5" {
    var count: usize = 0;
    for (registry.all_metal) |d| {
        if (!std.mem.startsWith(u8, d.name, "nemochonk wide ")) continue;
        try launches.requireMapped(d);
        try std.testing.expectEqual(@as(u32, 256), d.threads);
        try std.testing.expectEqual(@as(u32, 256), d.reserved);
        try std.testing.expectEqual(@as(u32, 64), d.tg_memory);
        try std.testing.expect(d.offline);
        try std.testing.expect(launches.supported(.{ .units = false }, d, false));
        try std.testing.expect(launches.supported(.{ .units = true }, d, false));
        count += 1;
    }
    try std.testing.expectEqual(@as(usize, 2), count);
}

test "Metal launch map: NemoChonk GDP fast decode launch maps and supports M1-M5" {
    var count: usize = 0;
    for (registry.all_metal) |d| {
        if (!std.mem.startsWith(u8, d.name, "nemochonk gdp ")) continue;
        try launches.requireMapped(d);
        try std.testing.expectEqual(@as(u32, 512), d.threads);
        try std.testing.expectEqual(@as(u32, 512), d.reserved);
        try std.testing.expectEqual(@as(u32, 6784), d.tg_memory);
        try std.testing.expect(d.offline);
        try std.testing.expect(launches.supported(.{ .units = false }, d, false));
        try std.testing.expect(launches.supported(.{ .units = true }, d, false));
        count += 1;
    }
    try std.testing.expectEqual(@as(usize, 1), count);
}

test "Metal launch map: NemoChonk DSA long launches support M1-M5" {
    var long_count: usize = 0;
    for (registry.all_metal) |d| {
        if (!std.mem.startsWith(u8, d.name, "metal nemochonk dsa long ")) continue;
        try launches.requireMapped(d);
        try std.testing.expect(d.offline);
        try std.testing.expect(launches.supported(.{ .units = false }, d, false));
        try std.testing.expect(launches.supported(.{ .units = true }, d, false));
        long_count += 1;
    }
    try std.testing.expectEqual(@as(usize, 8), long_count);
}

test "Metal launch map: NemoChonk EXL3 launches map (7 Metal 3 M1-M5 + 48 Metal 4 NAX M5-only)" {
    var m3_count: usize = 0;
    var nax_count: usize = 0;
    for (registry.all_metal) |d| {
        if (!std.mem.startsWith(u8, d.name, "nemochonk exl3 ")) continue;
        try launches.requireMapped(d);
        try std.testing.expectEqual(d.threads, d.reserved);
        if (std.mem.startsWith(u8, d.name, "nemochonk exl3 nax ")) {
            try std.testing.expect(!d.offline);
            try std.testing.expect(!launches.supported(.{ .units = false }, d, false));
            try std.testing.expect(launches.supported(.{ .units = true }, d, false));
            nax_count += 1;
        } else {
            try std.testing.expect(d.offline);
            try std.testing.expect(launches.supported(.{ .units = false }, d, false));
            try std.testing.expect(launches.supported(.{ .units = true }, d, false));
            m3_count += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 7), m3_count);
    try std.testing.expectEqual(@as(usize, 48), nax_count);
}

test "Metal launch map: Muse Glimmer NAX prefill attention launches are M5-only and resolve" {
    var count: usize = 0;
    var full_tg: u32 = 0;
    var slide_tg: u32 = 0;
    for (registry.all_metal) |d| {
        if (!std.mem.startsWith(u8, d.name, "muse_glimmer attn nax ")) continue;
        try launches.requireMapped(d);
        try std.testing.expectEqual(@as(u32, 128), d.threads);
        try std.testing.expectEqual(@as(u32, 128), d.reserved);
        try std.testing.expect(!d.offline);
        try std.testing.expect(!launches.supported(.{ .units = false }, d, false));
        try std.testing.expect(launches.supported(.{ .units = true }, d, false));
        if (std.mem.endsWith(u8, d.name, "_full")) full_tg = d.tg_memory else slide_tg = d.tg_memory;
        count += 1;
    }
    try std.testing.expectEqual(@as(usize, 2), count);
    try std.testing.expectEqual(@as(u32, 8192), slide_tg - full_tg);
}

test "Metal launch map: Muse Glimmer DFlash-2 batched Q8 NAX launches are M5-only and mapped" {
    var count: usize = 0;
    for (registry.all_metal) |d| {
        if (!std.mem.startsWith(u8, d.name, "muse_glimmer exl3 dfq8_nax ")) continue;
        count += 1;
        try launches.requireMapped(d);
        try std.testing.expectEqual(@as(u32, 256), d.threads);
        try std.testing.expectEqual(@as(u32, 256), d.reserved);
        try std.testing.expect(!d.offline);
        try std.testing.expect(!launches.supported(.{ .units = false }, d, false));
        try std.testing.expect(launches.supported(.{ .units = true }, d, false));
    }
    try std.testing.expectEqual(@as(usize, 5), count);
}

test "Metal launch map: only optional Metal 4.1 FP8 records require the compiler feature" {
    const needs = @import("metal_family_limits.zig").needsFp8Nax41;
    var count: usize = 0;
    for (registry.all_metal) |d| {
        if (needs(d.name)) count += 1;
        try std.testing.expectEqual(std.mem.indexOf(u8, d.name, "_nax41") != null, needs(d.name));
    }
    try std.testing.expectEqual(@as(usize, 22), count);
}

test "Dory native FP8 head loader accepts each shader at its declared threadgroup cap" {
    const dory = @import("kernel_sources");
    const pipelines = dory.dory_fp8_head_nax41;
    try std.testing.expectEqualDeep([4][:0]const u8{
        "tf_dory_fp8_head_nax41_r8",
        "tf_dory_fp8_head_nax41_r16",
        "tf_dory_fp8_head_nax41_r32",
        "tf_dory_fp8_head_nax41_r64",
    }, pipelines.names);
    try std.testing.expectEqual([4]usize{ 32, 32, 32, 64 }, pipelines.threads);
    for (pipelines.names, pipelines.threads) |name, required| {
        var buf: [160]u8 = undefined;
        const declaration = try std.fmt.bufPrint(&buf, "max_total_threads_per_threadgroup({d})]] void {s}(", .{ required, name });
        try std.testing.expect(std.mem.indexOf(u8, dory.dory_fp8_head_nax, declaration) != null);
    }
}
