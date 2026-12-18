//! Self-contained runtime-compiled Metal kernel sources for Ling-3.1/3.2 (Kimi + Ling + Qwen4 NAX EXL3).
const std = @import("std");

pub const route = @embedFile("ling/route.metal");
pub const mla = @embedFile("ling/mla.metal");
pub const ops = @embedFile("ling/ops.metal");
pub const quant = @embedFile("ling/quant_proj.metal") ++ "\n" ++
    @embedFile("ling/quant_proj_q4.metal") ++ "\n" ++
    @embedFile("ling/quant_proj_bf16_q4g64.metal");
pub const bf16_nax = @embedFile("ling/bf16_nax.metal") ++ "\n" ++
    @embedFile("ling/bf16_nax_q4g64.metal");
pub const mla_nax = @embedFile("ling/mla_nax.metal") ++ "\n" ++
    @embedFile("ling/mla_nax_decode.metal") ++ "\n" ++
    @embedFile("ling/mla_nax_v2.metal");
pub const kda_chunk_nax = @embedFile("ling/kda_chunk_nax.metal");
pub const nax = @embedFile("ling/moe_exl3_nax.metal") ++ "\n" ++
    @embedFile("ling/moe_exl3_nax_prefill.metal") ++ "\n" ++
    @embedFile("ling/moe_exl3_nax_8sg.metal");
pub const dflash2 = @embedFile("ling/dflash2.metal");
pub const dflash2_q8 = @embedFile("ling/dflash2_q8.metal");
pub const dflash2_q6_nax = @embedFile("ling/dflash2_q6_nax.metal");
pub const nemotron_sample = @embedFile("nemotron_sample.metal");

pub const kimi_common = @embedFile("kimi/kimi_common.h");
pub const kimi_dense = @embedFile("kimi/dense.metal");
pub const kimi_dense_mma = @embedFile("kimi/dense_mma.metal");
pub const kimi_norms = @embedFile("kimi/norms.metal");
pub const kimi_kda = @embedFile("kimi/kda.metal");
pub const kimi_mla = @embedFile("kimi/mla.metal");

/// Prepend kimi_common.h to a single Kimi .metal translation unit for runtime compilation.
pub fn withKimiCommon(a: std.mem.Allocator, src: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    for ([_][]const u8{ kimi_common, src }) |part| {
        var it = std.mem.splitScalar(u8, part, '\n');
        while (it.next()) |line| {
            const trimmed = std.mem.trim(u8, line, " \t\r");
            if (std.mem.eql(u8, trimmed, "#pragma once")) continue;
            if (std.mem.eql(u8, trimmed, "#include \"kimi_common.h\"")) continue;
            try out.appendSlice(a, line);
            try out.append(a, '\n');
        }
        try out.append(a, '\n');
    }
    return out.toOwnedSlice(a);
}
