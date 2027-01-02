//! Clef-2 SM121 product library, nvcc 13.0.88. Static bytes exclude Blackwell's reserved 1 KiB.
const std = @import("std");
const registry = @import("registry.zig");
const limits = @import("limits.zig");

const Entry = struct {
    name: []const u8,
    symbol: [:0]const u8,
    threads: u32,
    regs: u32,
    static: u32 = 0,
};

// One entry per emitted specialization. normalize uses 64 or 128 threads.
const entries = [_]Entry{
    .{ .name = "ple.gate", .symbol = "_ZN4clef10ple_detail4gateEPK13__nv_bfloat16S3_S3_Pf", .threads = 32, .regs = 44, .static = 1024 },
    .{ .name = "ple.fused", .symbol = "_ZN4clef10ple_detail5fusedEPK13__nv_bfloat16PKfS3_S3_S3_S3_PfPS1_", .threads = 32, .regs = 40, .static = 1024 },
    .{ .name = "ple.conv", .symbol = "_ZN4clef10ple_detail4convEPK13__nv_bfloat16S3_Pf", .threads = 256, .regs = 18 },
    .{ .name = "ple.norm_bf16", .symbol = "_ZN4clef10ple_detail4normI13__nv_bfloat16EEvPKT_PKS2_PS2_", .threads = 32, .regs = 39, .static = 1024 },
    .{ .name = "ple.norm_f32", .symbol = "_ZN4clef10ple_detail4normIfEEvPKT_PK13__nv_bfloat16PS5_", .threads = 32, .regs = 40, .static = 1024 },
    .{ .name = "expert.normalize", .symbol = "_ZN4clef13expert_detail9normalizeEPKfPK13__nv_bfloat16PfPS3_b", .threads = 128, .regs = 40, .static = 1024 },
    .{ .name = "expert.normalize_warp", .symbol = "_ZN4clef13expert_detail14normalize_warpEPKfPK13__nv_bfloat16PfPS3_i", .threads = 256, .regs = 24 },
    .{ .name = "expert.activate", .symbol = "_ZN4clef13expert_detail8activateEP13__nv_bfloat16S2_i", .threads = 256, .regs = 18 },
    .{ .name = "expert.gated", .symbol = "_ZN4clef13expert_detail5gatedEPK13__nv_bfloat16S3_PS1_i", .threads = 512, .regs = 17 },
    .{ .name = "expert.route", .symbol = "_ZN4clef13expert_detail5routeEPK13__nv_bfloat16PiPS1_S4_", .threads = 32, .regs = 38, .static = 1024 },
    .{ .name = "expert.positions", .symbol = "_ZN4clef13expert_detail9positionsEPKiS2_Pii", .threads = 32, .regs = 24 },
    .{ .name = "expert.gather", .symbol = "_ZN4clef13expert_detail6gatherEPK13__nv_bfloat16PKiPS1_", .threads = 256, .regs = 40 },
    .{ .name = "expert.unpack", .symbol = "_ZN4clef13expert_detail6unpackEPK13__nv_bfloat16PS1_i", .threads = 256, .regs = 11 },
    .{ .name = "expert.combine_bf16", .symbol = "_ZN4clef13expert_detail7combineI13__nv_bfloat16EEvPKS2_PKfPT_b", .threads = 256, .regs = 17 },
    .{ .name = "expert.combine_f32", .symbol = "_ZN4clef13expert_detail7combineIfEEvPK13__nv_bfloat16PKfPT_b", .threads = 256, .regs = 17 },
    .{ .name = "expert.combine_fused_bf16", .symbol = "_ZN4clef13expert_detail13combine_fusedI13__nv_bfloat16EEvPKS2_PKfS6_S4_PT_b", .threads = 256, .regs = 22 },
    .{ .name = "expert.combine_fused_f32", .symbol = "_ZN4clef13expert_detail13combine_fusedIfEEvPK13__nv_bfloat16PKfS6_S4_PT_b", .threads = 256, .regs = 22 },
    .{ .name = "expert.reduce_f32", .symbol = "_ZN4clef13expert_detail6reduceIfEEvPK13__nv_bfloat16S4_PKiS4_S4_PT_", .threads = 256, .regs = 36 },
    .{ .name = "expert.reduce_bf16", .symbol = "_ZN4clef13expert_detail6reduceI13__nv_bfloat16EEvPKS2_S4_PKiS4_S4_PT_", .threads = 256, .regs = 36 },
    .{ .name = "expert.reduce_part", .symbol = "_ZN4clef13expert_detail11reduce_partEPK13__nv_bfloat16S3_PKiS5_iiS3_S3_iiPS1_", .threads = 256, .regs = 36 },
    .{ .name = "delta.decay", .symbol = "_ZN4clef12delta_detail5decayEPK13__nv_bfloat16S3_S3_Pfii", .threads = 64, .regs = 16, .static = 1024 },
    .{ .name = "delta.prepare", .symbol = "_ZN4clef12delta_detail7prepareEPK13__nv_bfloat16S3_S3_PKfPS1_S6_S6_S6_S6_PfS7_ii", .threads = 128, .regs = 51 },
    .{ .name = "delta.triangular", .symbol = "_ZN4clef12delta_detail10triangularEPK13__nv_bfloat16PS1_PKfPfS7_S7_PS6_PS7_", .threads = 256, .regs = 18 },
    .{ .name = "delta.cast_read", .symbol = "_ZN4clef12delta_detail9cast_readEPKfP13__nv_bfloat16", .threads = 256, .regs = 10 },
    .{ .name = "delta.correct", .symbol = "_ZN4clef12delta_detail7correctEPKfP13__nv_bfloat16", .threads = 256, .regs = 10 },
    .{ .name = "delta.accumulate", .symbol = "_ZN4clef12delta_detail10accumulateEPfP13__nv_bfloat16PKS2_PKf", .threads = 256, .regs = 16 },
    .{ .name = "delta.finish", .symbol = "_ZN4clef12delta_detail6finishEPK13__nv_bfloat16S3_PS1_S3_ii", .threads = 128, .regs = 24 },
    .{ .name = "full_attn.rotary", .symbol = "_ZN4clef9full_attn6rotaryEP13__nv_bfloat16i", .threads = 256, .regs = 25 },
    .{ .name = "full_attn.prepare", .symbol = "_ZN4clef9full_attn7prepareEPK13__nv_bfloat16S3_S3_S3_S3_S3_PS1_S4_S4_i", .threads = 256, .regs = 24, .static = 2048 },
    .{ .name = "full_attn.index_vectors", .symbol = "_ZN4clef9full_attn13index_vectorsEPK13__nv_bfloat16S3_S3_S3_PS1_S4_i", .threads = 128, .regs = 32, .static = 1024 },
    .{ .name = "full_attn.select_groups", .symbol = "_ZN4clef9full_attn13select_groupsEPK13__nv_bfloat16Phi", .threads = 256, .regs = 64, .static = 10240 },
    .{ .name = "full_attn.softmax", .symbol = "_ZN4clef9full_attn7softmaxEPKfPKhP13__nv_bfloat16P6float4ii", .threads = 256, .regs = 31 },
    .{ .name = "full_attn.combine", .symbol = "_ZN4clef9full_attn7combineEPKfPK6float4PfPK13__nv_bfloat16PS7_ii", .threads = 256, .regs = 22 },
    .{ .name = "full_attn.tile_mma_score", .symbol = "_ZN4clef9full_attn8tile_mmaILb1EEEvPK13__nv_bfloat16S4_Pfii", .threads = 128, .regs = 33 },
    .{ .name = "full_attn.tile_mma_value", .symbol = "_ZN4clef9full_attn8tile_mmaILb0EEEvPK13__nv_bfloat16S4_Pfii", .threads = 128, .regs = 44 },
    .{ .name = "residual.embed", .symbol = "_ZN4clef8residual5embedEPK13__nv_bfloat16Pf", .threads = 256, .regs = 10 },
    .{ .name = "residual.add", .symbol = "_ZN4clef8residual3addEPfPKf", .threads = 256, .regs = 10 },
    .{ .name = "residual.cast", .symbol = "_ZN4clef8residual4castEPKfP13__nv_bfloat16", .threads = 256, .regs = 10 },
    .{ .name = "residual.inject_bf16", .symbol = "_ZN4clef8residual6injectI13__nv_bfloat16EEvPfPKT_PKS2_b", .threads = 256, .regs = 14 },
    .{ .name = "residual.inject_f32", .symbol = "_ZN4clef8residual6injectIfEEvPfPKT_PK13__nv_bfloat16b", .threads = 256, .regs = 16 },
    .{ .name = "expert.inject_normalize_bf16", .symbol = "_ZN4clef13expert_detail16inject_normalizeI13__nv_bfloat16EEvPfPKT_PKS2_bS8_S3_PS2_iS8_S9_", .threads = 256, .regs = 96, .static = 1024 },
    .{ .name = "expert.inject_normalize_f32", .symbol = "_ZN4clef13expert_detail16inject_normalizeIfEEvPfPKT_PK13__nv_bfloat16bS8_S2_PS6_iS8_S9_", .threads = 256, .regs = 96, .static = 1024 },
    .{ .name = "mx8.quantize", .symbol = "_ZN4clef3mx88quantizeEPK13__nv_bfloat16PhS4_iibb", .threads = 256, .regs = 20 },
    .{ .name = "mx8.plan", .symbol = "_ZN4clef3mx84planILi256EEEvPKiPiP4int4S4_iS4_ii", .threads = 256, .regs = 34, .static = 3072 },
    .{ .name = "mx8.positions", .symbol = "_ZN4clef3mx89positionsEPKiS2_PiS3_S3_i", .threads = 256, .regs = 18 },
    .{ .name = "mx8.gemm", .symbol = "_ZN4clef3mx84gemmILb0ELi256ELb0EEEvPKhS3_PKiNS0_6MatrixEPK4int4S5_iiPhSA_P13__nv_bfloat16", .threads = 256, .regs = 190 },
    .{ .name = "mx8.gemm_gated", .symbol = "_ZN4clef3mx84gemmILb1ELi256ELb0EEEvPKhS3_PKiNS0_6MatrixEPK4int4S5_iiPhSA_P13__nv_bfloat16", .threads = 256, .regs = 190 },
    .{ .name = "full_attn.flash", .symbol = "_ZN4clef9full_attn10flash_impl12flash_kernelILi8ELi32ELb0EEEvPK13__nv_bfloat16S5_S5_S5_PKhPS3_iiii", .threads = 256, .regs = 254 },
    .{ .name = "delta.fused_chunks", .symbol = "_ZN4clef18fused_delta_detail6chunksILi1EEEvPK13__nv_bfloat16S4_S4_S4_S4_S4_S4_PS2_Phii", .threads = 256, .regs = 255 },
    .{ .name = "delta.fused_chunks_p2", .symbol = "_ZN4clef18fused_delta_detail6chunksILi2EEEvPK13__nv_bfloat16S4_S4_S4_S4_S4_S4_PS2_Phii", .threads = 256, .regs = 255 },
    .{ .name = "delta.fused_chunks_p4", .symbol = "_ZN4clef18fused_delta_detail6chunksILi4EEEvPK13__nv_bfloat16S4_S4_S4_S4_S4_S4_PS2_Phii", .threads = 256, .regs = 255 },
    .{ .name = "mx8.quantize4", .symbol = "_ZN4clef3mx89quantize4EPK13__nv_bfloat16PhS4_iib", .threads = 256, .regs = 27 },
    .{ .name = "mx8.gemm_w4", .symbol = "_ZN4clef3mx84gemmILb0ELi256ELb1EEEvPKhS3_PKiNS0_6MatrixEPK4int4S5_iiPhSA_P13__nv_bfloat16", .threads = 256, .regs = 192 },
    .{ .name = "mx8.gemm_gated_w4", .symbol = "_ZN4clef3mx84gemmILb1ELi256ELb1EEEvPKhS3_PKiNS0_6MatrixEPK4int4S5_iiPhSA_P13__nv_bfloat16", .threads = 256, .regs = 192 },
    .{ .name = "mix_fast.down_bf16_32", .symbol = "_ZN4clef8mix_fast8mix_downI13__nv_bfloat16Li32EEEvPfPKT_PKS2_bS8_S8_S8_S3_PS2_S9_i", .threads = 256, .regs = 157, .static = 1024 },
    .{ .name = "mix_fast.down_bf16_64", .symbol = "_ZN4clef8mix_fast8mix_downI13__nv_bfloat16Li64EEEvPfPKT_PKS2_bS8_S8_S8_S3_PS2_S9_i", .threads = 512, .regs = 128, .static = 1024 },
    .{ .name = "mix_fast.down_f32_32", .symbol = "_ZN4clef8mix_fast8mix_downIfLi32EEEvPfPKT_PK13__nv_bfloat16bS8_S8_S8_S2_PS6_S9_i", .threads = 256, .regs = 159, .static = 1024 },
    .{ .name = "mix_fast.down_f32_64", .symbol = "_ZN4clef8mix_fast8mix_downIfLi64EEEvPfPKT_PK13__nv_bfloat16bS8_S8_S8_S2_PS6_S9_i", .threads = 512, .regs = 128, .static = 1024 },
    .{ .name = "mix_fast.up_combine", .symbol = "_ZN4clef8mix_fast14mix_up_combineI13__nv_bfloat16EEvPKS2_S4_PKfS6_S4_PT_ib", .threads = 512, .regs = 128 },
};

/// Resolve contract probes against the same mangled CUDA symbols as the limits audit.
pub fn symbol(comptime name: []const u8) [:0]const u8 {
    return comptime blk: {
        for (entries) |e| if (std.mem.eql(u8, e.name, name)) break :blk e.symbol;
        @compileError("unknown Clef-2 CUDA kernel: " ++ name);
    };
}

/// Dynamic shared bytes the launcher raises the limit to: mx8::launch's Shape<256, W4>::SMEM.
fn dynamic(name: []const u8) u32 {
    if (!std.mem.startsWith(u8, name, "mx8.gemm")) return 0;
    return if (std.mem.endsWith(u8, name, "_w4")) 82944 else 95232;
}

/// __launch_bounds__ threads: mx8::gemm's Shape<256>::THREADS.
fn bound(name: []const u8) u32 {
    return if (std.mem.startsWith(u8, name, "mx8.gemm")) 256 else 0;
}

/// Other launches whose loaders raise the shared-memory limit, with the __launch_bounds__ they declare.
const Wide = struct { name: []const u8, dynamic: u32, bound: u32, cluster: u32 = 1 };
const wide = [_]Wide{
    .{ .name = "full_attn.flash", .dynamic = 98580, .bound = 256 },
    .{ .name = "delta.fused_chunks", .dynamic = 99840, .bound = 256, .cluster = 3 },
    .{ .name = "delta.fused_chunks_p2", .dynamic = 99840, .bound = 256, .cluster = 6 },
    .{ .name = "delta.fused_chunks_p4", .dynamic = 91648, .bound = 256, .cluster = 12 },
    .{ .name = "mix_fast.down_bf16_32", .dynamic = 71680, .bound = 256 },
    .{ .name = "mix_fast.down_bf16_64", .dynamic = 75776, .bound = 512 },
    .{ .name = "mix_fast.down_f32_32", .dynamic = 71680, .bound = 256 },
    .{ .name = "mix_fast.down_f32_64", .dynamic = 75776, .bound = 512 },
    .{ .name = "mix_fast.up_combine", .dynamic = 81920, .bound = 512 },
};

fn launchDynamic(name: []const u8) u32 {
    for (wide) |w| if (std.mem.eql(u8, w.name, name)) return w.dynamic;
    return dynamic(name);
}

fn launchBound(name: []const u8) u32 {
    for (wide) |w| if (std.mem.eql(u8, w.name, name)) return w.bound;
    return bound(name);
}

/// CTAs a cluster, for launches that take one.
fn launchCluster(name: []const u8) u32 {
    for (wide) |w| if (std.mem.eql(u8, w.name, name)) return w.cluster;
    return 1;
}

pub const records = blk: {
    @setEvalBranchQuota(100_000);
    var result: [entries.len]registry.CudaRecord = undefined;
    for (entries, 0..) |e, i| {
        var usage = registry.none;
        for (limits.sms, 0..) |target, j| {
            if (target.sm == 121) usage[j] = .{ .regs = e.regs, .static = e.static, .bound = launchBound(e.name) };
        }
        result[i] = .{
            .launch = .{ .name = "clef_cuda " ++ e.name, .symbol = e.symbol, .image = "clef_cuda", .threads = e.threads, .dynamic = launchDynamic(e.name), .opt_in = launchDynamic(e.name) > 48 * 1024, .cluster = launchCluster(e.name), .min_sm = 121, .max_sm = 121 },
            .usage = usage,
            .later_pending = true,
        };
    }
    break :blk result;
};
