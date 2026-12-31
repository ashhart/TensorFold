//! Runtime-compiled Metal kernel sources for lossless Ling-3.1/3.2/3.3 (re-exports ling/sources.zig).
const std = @import("std");
const ling = @import("ling/sources.zig");

pub const route = ling.route;
pub const mla = ling.mla;
pub const ops = ling.ops;
pub const bf16_proj = ling.bf16_proj;
pub const bf16_nax = ling.bf16_nax;
pub const mla_nax_proj = ling.mla_nax_proj;
pub const csa_indexer = ling.csa_indexer;
pub const moe_fp8_nax = ling.moe_fp8_nax;
pub const moe_bf16_nax = ling.moe_bf16_nax;
pub const moe_exl3_nax = ling.moe_exl3_nax;
pub const moe_fitq2 = ling.moe_fitq2;
pub const ling_kda = ling.ling_kda;
pub const bikda = ling.bikda;
pub const dspark = ling.dspark;
pub const nemotron_sample = @embedFile("nemotron/nemotron_sample.metal");
/// The shared dense TFQ6 kernels (input rotation, one-row A16 decoders), then Ling's own multi-row and split ones.
pub const tfq6_dense = @embedFile("tfq6/tfq6.metal") ++ @embedFile("tfq6/tfq6_part1.metal") ++
    @embedFile("tfq6/tfq6_part2.metal") ++ "\n" ++ ling.tfq6_dense;
/// The shared TFQ6 routed-expert decoders with FP32 block sums, Ling's rate choice, own steps and window decoders.
pub const tfq6_moe = ling.tfq6_sums32 ++ "\n" ++
    @embedFile("deepseek_v41/tfq6_common.metal") ++ "\n" ++ ling.tfq6_rate5 ++ "\n" ++
    @embedFile("deepseek_v41/tfq6_dec_1sg.metal") ++ "\n" ++
    @embedFile("deepseek_v41/tfq6_dec_split.metal") ++ "\n" ++ ling.tfq6_moe ++ "\n" ++ ling.tfq6_window ++
    "\n" ++ ling.tfq6_window_dense;

pub const core_fp4_e8m0 = @embedFile("core/fp4_e8m0.h");
pub const kimi_common = @embedFile("kimi/kimi_common.h");
pub const kimi_dense = @embedFile("kimi/dense.metal");
pub const kimi_dense_mma = @embedFile("kimi/dense_mma.metal");
pub const kimi_norms = @embedFile("kimi/norms.metal");
pub const kimi_mla = @embedFile("kimi/mla.metal");

/// Prepend kimi_common.h to a single Kimi-ABI .metal translation unit for runtime compilation.
pub fn withKimiCommon(a: std.mem.Allocator, src: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    for ([_][]const u8{ kimi_common, src }) |part| {
        var it = std.mem.splitScalar(u8, part, '\n');
        while (it.next()) |line| {
            const trimmed = std.mem.trim(u8, line, " \t\r");
            if (std.mem.eql(u8, trimmed, "#pragma once")) continue;
            if (std.mem.eql(u8, trimmed, "#include \"kimi_common.h\"")) continue;
            if (std.mem.eql(u8, trimmed, "#include \"../core/fp4_e8m0.h\"")) {
                try out.appendSlice(a, core_fp4_e8m0);
                try out.append(a, '\n');
                continue;
            }
            try out.appendSlice(a, line);
            try out.append(a, '\n');
        }
        try out.append(a, '\n');
    }
    return out.toOwnedSlice(a);
}
