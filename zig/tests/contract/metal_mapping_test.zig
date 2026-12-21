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
}

test "Metal launch map: LFM2 masked prompt follows its loader on each device class" {
    var masked: usize = 0;
    for (registry.all_metal) |d| {
        if (!std.mem.startsWith(u8, d.name, "lfm2 masked prompt ")) continue;
        masked += 1;
        try launches.requireMapped(d);
        try std.testing.expect(!launches.supported(.{ .units = false }, d));
        try std.testing.expect(launches.supported(.{ .units = true }, d));
    }
    try std.testing.expect(masked > 0);
    const base = @import("contract").limits.MetalLaunch{ .name = "metal lfm2 lfm2_embed_b4", .threads = 32, .tg_memory = 0 };
    try launches.requireMapped(base);
    try std.testing.expect(launches.supported(.{ .units = false }, base));
}

test "Metal launch map: DeepSeek-V4.1 tensor-unit expert launches follow their loader" {
    var units: usize = 0;
    var simd: usize = 0;
    for (registry.all_metal) |d| {
        if (std.mem.startsWith(u8, d.name, "dsv41 xmma units ")) {
            units += 1;
            try launches.requireMapped(d);
            try std.testing.expect(!launches.supported(.{ .units = false }, d));
            try std.testing.expect(launches.supported(.{ .units = true }, d));
        } else if (std.mem.startsWith(u8, d.name, "dsv41 xmma ")) {
            simd += 1;
            try launches.requireMapped(d);
            try std.testing.expect(launches.supported(.{ .units = false }, d));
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
        try std.testing.expectEqual(!units, launches.supported(.{ .units = false }, d));
        try std.testing.expectEqual(units, launches.supported(.{ .units = true }, d));
    }
    try std.testing.expectEqual(@as(usize, 36), count);
}

test "Metal launch map: Inkling2 MMA launches resolve and support all Metal GPUs" {
    var count: usize = 0;
    for (registry.all_metal) |d| {
        if (!std.mem.startsWith(u8, d.name, "metal inkling2 mma ")) continue;
        count += 1;
        try launches.requireMapped(d);
        try std.testing.expect(launches.supported(.{ .units = false }, d));
        try std.testing.expect(launches.supported(.{ .units = true }, d));
    }
    try std.testing.expectEqual(@as(usize, 8), count);
}

test "Metal launch map: every expert tensor-unit launch is M5-only and resolves" {
    var count: usize = 0;
    for (registry.all_metal) |launch| {
        if (!std.mem.startsWith(u8, launch.name, "metal inkling2 units ")) continue;
        try launches.requireMapped(launch);
        try std.testing.expect(!launches.supported(.{ .units = false }, launch));
        try std.testing.expect(launches.supported(.{ .units = true }, launch));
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
        try std.testing.expect(launches.supported(.{ .units = false }, d));
        try std.testing.expect(launches.supported(.{ .units = true }, d));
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
            try std.testing.expect(launches.supported(.{ .units = false }, d));
            try std.testing.expectEqual(!std.mem.startsWith(u8, d.name, "qwen4-native blocks "), launches.supported(.{ .units = true }, d));
        };
        try std.testing.expectEqual(@as(usize, 1), found);
    }
}

test "Metal launch map: every DSpark tensor-unit launch is M5-only and resolves" {
    var count: usize = 0;
    for (registry.all_metal) |launch| {
        if (!std.mem.startsWith(u8, launch.name, "metal inkling2 dspark_units ")) continue;
        try launches.requireMapped(launch);
        try std.testing.expect(!launches.supported(.{ .units = false }, launch));
        try std.testing.expect(launches.supported(.{ .units = true }, launch));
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
            try std.testing.expect(!launches.supported(.{ .units = false }, d));
            try std.testing.expect(launches.supported(.{ .units = true }, d));
            nax_count += 1;
        } else if (std.mem.startsWith(u8, d.name, "qwen4-native dflash2 nax ")) {
            try launches.requireMapped(d);
            try std.testing.expect(!launches.supported(.{ .units = false }, d));
            try std.testing.expect(launches.supported(.{ .units = true }, d));
            df_nax_count += 1;
        } else if (std.mem.startsWith(u8, d.name, "qwen4-native dflash2 q8 ") or std.mem.startsWith(u8, d.name, "qwen4-native dflash2 q6 ")) {
            try launches.requireMapped(d);
            try std.testing.expect(launches.supported(.{ .units = false }, d));
            try std.testing.expect(launches.supported(.{ .units = true }, d));
            df_base_count += 1;
        } else if (std.mem.startsWith(u8, d.name, "qwen4-native q8 ")) {
            try launches.requireMapped(d);
            try std.testing.expect(launches.supported(.{ .units = false }, d));
            try std.testing.expect(launches.supported(.{ .units = true }, d));
            q8_count += 1;
        } else if (std.mem.startsWith(u8, d.name, "qwen4-native bf16 ") or std.mem.startsWith(u8, d.name, "qwen4-native gdn-fast ") or std.mem.startsWith(u8, d.name, "qwen4-native ple-batch ") or std.mem.startsWith(u8, d.name, "qwen4-native qsa-batch ") or std.mem.startsWith(u8, d.name, "qwen4-native exl3") or std.mem.startsWith(u8, d.name, "qwen4-native draw ")) {
            try launches.requireMapped(d);
            try std.testing.expect(launches.supported(.{ .units = false }, d));
            try std.testing.expect(launches.supported(.{ .units = true }, d));
            base_count += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 65), nax_count);
    try std.testing.expectEqual(@as(usize, 41), q8_count);
    try std.testing.expectEqual(@as(usize, 51), base_count);
    try std.testing.expectEqual(@as(usize, 1), df_nax_count);
    try std.testing.expectEqual(@as(usize, 11), df_base_count);
}

test "Metal launch map: the 14 EXL3 fast decode launches are mapped on M3 and M5" {
    const Want = struct { name: []const u8, threads: u32, tg: u32 };
    const want = [_]Want{
        .{ .name = "dsv41 exl3 fast decode tf_exl3_fast_decode_r1", .threads = 256, .tg = 2048 },
        .{ .name = "dsv41 exl3 fast decode tf_exl3_fast_decode_r2", .threads = 256, .tg = 4096 },
        .{ .name = "dsv41 exl3 fast decode tf_exl3_fast_decode_r4", .threads = 256, .tg = 8192 },
        .{ .name = "dsv41 exl3 fast decode tf_exl3_fast_decode_out_r1", .threads = 512, .tg = 4096 },
        .{ .name = "dsv41 exl3 fast decode tf_exl3_fast_decode_out_r2", .threads = 512, .tg = 8192 },
        .{ .name = "dsv41 exl3 fast decode tf_exl3_fast_decode_out_r4", .threads = 512, .tg = 16384 },
        .{ .name = "dsv41 exl3 fast decode plain_fp32 tf_exl3_fast_decode_r1", .threads = 256, .tg = 2048 },
        .{ .name = "dsv41 exl3 fast decode plain_fp32 tf_exl3_fast_decode_r2", .threads = 256, .tg = 4096 },
        .{ .name = "dsv41 exl3 fast decode plain_fp32 tf_exl3_fast_decode_r4", .threads = 256, .tg = 8192 },
        .{ .name = "dsv41 exl3 fast decode plain_fp32 tf_exl3_fast_decode_r8", .threads = 256, .tg = 16384 },
        .{ .name = "dsv41 exl3 fast decode plain_fp32 tf_exl3_fast_decode_out_r1", .threads = 512, .tg = 4096 },
        .{ .name = "dsv41 exl3 fast decode plain_fp32 tf_exl3_fast_decode_out_r2", .threads = 512, .tg = 8192 },
        .{ .name = "dsv41 exl3 fast decode plain_fp32 tf_exl3_fast_decode_out_r4", .threads = 512, .tg = 16384 },
        .{ .name = "dsv41 exl3 fast decode plain_fp32 tf_exl3_fast_decode_out_r8", .threads = 512, .tg = 16384 },
    };
    var seen: [want.len]bool = @splat(false);
    var count: usize = 0;
    for (registry.all_metal) |d| {
        if (!std.mem.startsWith(u8, d.name, "dsv41 exl3 fast decode ")) continue;
        count += 1;
        var found = false;
        for (want, 0..) |w, i| {
            if (!std.mem.eql(u8, d.name, w.name)) continue;
            try std.testing.expect(!seen[i]);
            seen[i] = true;
            try std.testing.expectEqual(w.threads, d.threads);
            try std.testing.expectEqual(w.threads, d.reserved);
            try std.testing.expectEqual(w.tg, d.tg_memory);
            try launches.requireMapped(d);
            try std.testing.expect(d.offline);
            try std.testing.expect(launches.supported(.{ .units = false }, d));
            try std.testing.expect(launches.supported(.{ .units = true }, d));
            found = true;
        }
        try std.testing.expect(found);
    }
    for (seen) |s| try std.testing.expect(s);
    try std.testing.expectEqual(@as(usize, 14), count);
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
        try std.testing.expect(launches.supported(.{ .units = false }, d));
        try std.testing.expect(launches.supported(.{ .units = true }, d));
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
        try std.testing.expect(launches.supported(.{ .units = false }, d));
        try std.testing.expect(launches.supported(.{ .units = true }, d));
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
        try std.testing.expect(launches.supported(.{ .units = false }, d));
        try std.testing.expect(launches.supported(.{ .units = true }, d));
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
        try std.testing.expect(launches.supported(.{ .units = false }, d));
        try std.testing.expect(launches.supported(.{ .units = true }, d));
    }
    try std.testing.expectEqual(@as(usize, 2), count);
}

test "Metal launch map: the opt-in EXL3 TensorOps prefill launches are M5-only and mapped" {
    var count: usize = 0;
    for (registry.all_metal) |d| {
        if (!std.mem.startsWith(u8, d.name, "dsv41 exl3 tensorops ")) continue;
        count += 1;
        try launches.requireMapped(d);
        try std.testing.expectEqual(d.threads, d.reserved);
        try std.testing.expect(!d.offline);
        try std.testing.expect(!launches.supported(.{ .units = false }, d));
        try std.testing.expect(launches.supported(.{ .units = true }, d));
    }
    try std.testing.expectEqual(@as(usize, 49), count);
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
        try std.testing.expect(launches.supported(.{ .units = false }, d));
        try std.testing.expect(launches.supported(.{ .units = true }, d));
    }
    try std.testing.expectEqual(@as(usize, 12), count);
}

test "Metal launch map: Qwen4 zero-sync MTP chain and adaptive QSA split-K support M1-M5" {
    var mtp_count: usize = 0;
    var splitk_count: usize = 0;
    for (registry.all_metal) |d| {
        if (std.mem.startsWith(u8, d.name, "qwen4-native mtp-chain ")) {
            try launches.requireMapped(d);
            try std.testing.expect(launches.supported(.{ .units = false }, d));
            try std.testing.expect(launches.supported(.{ .units = true }, d));
            mtp_count += 1;
        } else if (std.mem.startsWith(u8, d.name, "qwen4-native qsa-splitk ")) {
            try launches.requireMapped(d);
            try std.testing.expect(launches.supported(.{ .units = false }, d));
            try std.testing.expect(launches.supported(.{ .units = true }, d));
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
        try std.testing.expect(launches.supported(.{ .units = false }, d));
        try std.testing.expect(launches.supported(.{ .units = true }, d));
        sf_count += 1;
    }
    try std.testing.expectEqual(@as(usize, 10), sf_count);
}
