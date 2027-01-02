//! UTQ CUDA kernel launch limits (image "utq"); cubin resource measurements stay pending until measured per SM.
const std = @import("std");
const registry = @import("registry.zig");

const R = registry.CudaRecord;

const Pair = struct { cb: u8, r: u8 };
const pairs = [_]Pair{
    .{ .cb = 0, .r = 3 }, .{ .cb = 0, .r = 4 }, .{ .cb = 0, .r = 5 },  .{ .cb = 0, .r = 6 },  .{ .cb = 0, .r = 7 },
    .{ .cb = 1, .r = 8 }, .{ .cb = 1, .r = 9 }, .{ .cb = 1, .r = 10 }, .{ .cb = 1, .r = 11 }, .{ .cb = 1, .r = 12 },
    .{ .cb = 2, .r = 8 }, .{ .cb = 2, .r = 9 }, .{ .cb = 2, .r = 10 }, .{ .cb = 2, .r = 11 }, .{ .cb = 2, .r = 12 },
};

const Spec = struct { prefix: []const u8, suffix: []const u8, threads: u32 };
const pair_specs = [_]Spec{
    .{ .prefix = "utq_dec_sk_", .suffix = "_b1", .threads = 128 },
    .{ .prefix = "utq_dense_dec_", .suffix = "_b1", .threads = 256 },
    .{ .prefix = "utq_pre_bf16_", .suffix = "", .threads = 256 },
    .{ .prefix = "utq_deq_bf16_", .suffix = "", .threads = 128 },
    .{ .prefix = "utq_dense_rot1_", .suffix = "_b1", .threads = 128 },
    .{ .prefix = "utq_dense_rot2_", .suffix = "_b1", .threads = 256 },
    .{ .prefix = "utq_moe_gu_", .suffix = "_b1", .threads = 128 },
    .{ .prefix = "utq_moe_down_", .suffix = "_b1", .threads = 128 },
};

fn rec(comptime sym: [:0]const u8, threads: u32) R {
    return .{
        .launch = .{ .name = "utq " ++ sym, .symbol = sym, .image = "utq", .threads = threads, .min_sm = 80 },
        .usage = registry.none,
        .later_pending = true,
    };
}

fn hcnRec(comptime sym: [:0]const u8, threads: u32) R {
    return .{
        .launch = .{ .name = "qwen4_projection " ++ sym, .symbol = sym, .image = "qwen4_projection", .threads = threads },
        .usage = registry.none,
        .later_pending = true,
    };
}

const common = [_]R{
    rec("utq_mixed_lookup_64", 256),
    rec("utq_mixed_grouped_64", 256),
    rec("utq_prefill_mixed_bf16", 256),
    rec("utq_batch_b2_w4", 128),
    rec("utq_batch_b4_w4", 128),
    rec("utq_batch_b4_w8", 256),
    rec("utq_batch_b8_w8", 256),
    rec("utq_prep_bf16_su", 128),
    rec("utq_prep_dense_bf16", 128),
    rec("utq_bf16_gemm_scaled", 256),
    rec("utq_bf16_gemm_scaled_64", 256),
    rec("utq_dense_splitk_reduce_swiglu_bf16", 256),
    rec("utq_bf16_pair_m1", 64),
    rec("utq_bf16_pair_m8", 64),
    rec("utq_route_ranked", 256),
    rec("utq_splitk_reduce_f32", 256),
    rec("utq_dense_splitk_reduce_bf16", 256),
    rec("utq_build_expert_tiles", 256),
    rec("utq_swiglu_bf16", 256),
    rec("utq_splitk_reduce_swiglu_bf16", 256),
    rec("utq_qwen4_mix", 128),
    rec("utq_int8_gs64_bf16", 128),
    rec("utq_int8_gs64_splitk", 128),
    rec("utq_int8_gs64_splitk_reduce", 128),
    rec("utq_int8_gs64_tc_bf16", 256),
};

pub const qwen4_hcn_gs64 = [_]R{
    hcnRec("tf_qwen4_hcn_downinj_gs64_m1", 256),
    hcnRec("tf_qwen4_hcn_upmix_gs64_m1", 128),
};

const pair_records = blk: {
    @setEvalBranchQuota(500_000);
    var out: [pairs.len * pair_specs.len]R = undefined;
    var i: usize = 0;
    for (pairs) |p| {
        for (pair_specs) |s| {
            const sym = std.fmt.comptimePrint("{s}cb{d}_r{d}{s}", .{ s.prefix, p.cb, p.r, s.suffix });
            out[i] = rec(sym, s.threads);
            i += 1;
        }
    }
    break :blk out;
};

pub const cuda = common ++ pair_records;

test "UTQ CUDA launch records cover every UTQ and HCN gs64 kernel and fit five SMs under nvcc 13.2" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 145), cuda.len);
    try t.expectEqual(@as(usize, 2), qwen4_hcn_gs64.len);
    for (cuda) |r| {
        try t.expectEqualStrings("utq", r.launch.image);
        try t.expectEqual(@as(u32, 80), r.launch.min_sm);
        try t.expect(r.later_pending);
        for (r.usage) |u| try t.expectEqual(@as(u32, 0), u.regs);
        var measured = r;
        measured.usage = registry.usageFor(r, .{ .major = 13, .minor = 2 });
        try t.expectEqual(@as(usize, 0), try registry.checkCuda(t.allocator, &.{measured}, true));
    }
    for (qwen4_hcn_gs64) |r| {
        try t.expectEqualStrings("qwen4_projection", r.launch.image);
        try t.expect(r.later_pending);
        for (r.usage) |u| try t.expectEqual(@as(u32, 0), u.regs);
        var measured = r;
        measured.usage = registry.usageFor(r, .{ .major = 13, .minor = 2 });
        try t.expectEqual(@as(usize, 0), try registry.checkCuda(t.allocator, &.{measured}, true));
    }
    var seen: usize = 0;
    for (registry.cuda_pending) |r| {
        if (std.mem.eql(u8, r.launch.image, "utq")) seen += 1;
    }
    try t.expectEqual(cuda.len, seen);
}
