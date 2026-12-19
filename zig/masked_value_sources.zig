//! Test-only access to existing source files; production kernels remain owned by their families.
const std = @import("std");
const kimi_common_raw = @embedFile("kernels/metal/kimi/kimi_common.h");
const core_fp4_e8m0 = @embedFile("kernels/metal/core/fp4_e8m0.h");

fn inlineHeader(comptime text: []const u8, comptime directive: []const u8, comptime header: []const u8) []const u8 {
    comptime {
        const idx = std.mem.indexOf(u8, text, directive) orelse @compileError("missing include directive");
        return text[0..idx] ++ header ++ text[idx + directive.len ..];
    }
}

pub const kimi_common = inlineHeader(kimi_common_raw, "#include \"../core/fp4_e8m0.h\"", core_fp4_e8m0);
pub const kimi_mla = @embedFile("kernels/metal/kimi/mla.metal");
const sources = @import("kernel_sources");
pub const lfm3_attention = if (@hasDecl(sources, "lfm3_attention")) sources.lfm3_attention else "";
