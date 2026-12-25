//! Self-contained runtime-compiled Metal kernel sources for lossless Ling-3.1/3.2/3.3.
const std = @import("std");

pub const route = @embedFile("ling/route.metal");
pub const mla = @embedFile("ling/mla.metal");
pub const ops = @embedFile("ling/ops.metal");
pub const bf16_proj = @embedFile("ling/bf16_proj.metal");
pub const bf16_nax = @embedFile("ling/bf16_nax.metal");
pub const mla_nax_prefill = @embedFile("ling/mla_nax_prefill.metal");
pub const mla_nax_decode = @embedFile("ling/mla_nax_decode.metal");
pub const mla_nax_proj = @embedFile("ling/mla_nax_proj.metal");
pub const kda_chunk_nax = @embedFile("ling/kda_chunk_nax.metal");
pub const csa_indexer = @embedFile("ling/csa_indexer.metal");
pub const moe_fp8_nax = @embedFile("ling/moe_fp8_nax.metal");
pub const ling_kda = @embedFile("ling/kda.metal");
pub const nemotron_sample = @embedFile("nemotron/nemotron_sample.metal");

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
