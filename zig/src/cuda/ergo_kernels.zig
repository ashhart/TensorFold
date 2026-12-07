//! Embedded Amazon-FMR/Ergo (`ErgoForCausalLM`) + 2-projection TFQ MoE CUDA C kernel source and symbol registry.
const std = @import("std");

/// Symbols built into `kernels.ergo` (`zig/kernels/cuda/ergo.cu`).
pub const ergo_fatbin_symbols = [_][:0]const u8{
    "ergo_residual_norm_f32_bf16_k",
    "ergo_qk_norm_interleaved_rope_k",
    "ergo_qk_norm_nope_k",
    "ergo_sigmoid_topk_router_k",
    "ergo_relu2_bf16_k",
    "ergo_expert_rmsnorm_weighted_sum_bf16_k",
};

/// Symbols built into `kernels.tfq5` (`zig/kernels/cuda/tfq5_moe.cuh`).
pub const tfq5_moe_ergo_symbols = [_][:0]const u8{
    "tfq5_moe_ergo_up_relu2_bf16_k",
    "tfq5_moe_ergo_down_rmsnorm_sum_bf16_k",
};

/// All 8 Ergo serving & 2-projection TFQ5 MoE CUDA kernel entry symbols.
pub const entry_symbols = ergo_fatbin_symbols ++ tfq5_moe_ergo_symbols;

pub const SourceError = error{
    MissingEntrySymbol,
    UnbalancedBraces,
    UnbalancedParens,
    UnbalancedBrackets,
    UnterminatedComment,
    UnterminatedString,
};

/// Validates that `src` defines every required `extern "C" __global__` entry symbol and has balanced delimiters.
pub fn validateKernelSource(src: []const u8) SourceError!void {
    var braces: i64 = 0;
    var parens: i64 = 0;
    var brackets: i64 = 0;
    var i: usize = 0;
    while (i < src.len) {
        const c = src[i];
        if (c == '/' and i + 1 < src.len and src[i + 1] == '/') {
            i += 2;
            while (i < src.len and src[i] != '\n') : (i += 1) {}
            continue;
        }
        if (c == '/' and i + 1 < src.len and src[i + 1] == '*') {
            i += 2;
            var closed = false;
            while (i + 1 < src.len) : (i += 1) {
                if (src[i] == '*' and src[i + 1] == '/') {
                    i += 2;
                    closed = true;
                    break;
                }
            }
            if (!closed) return error.UnterminatedComment;
            continue;
        }
        if (c == '"' or c == '\'') {
            const quote = c;
            i += 1;
            var closed = false;
            while (i < src.len) : (i += 1) {
                if (src[i] == '\\' and i + 1 < src.len) {
                    i += 1;
                    continue;
                }
                if (src[i] == quote) {
                    i += 1;
                    closed = true;
                    break;
                }
            }
            if (!closed) return error.UnterminatedString;
            continue;
        }
        switch (c) {
            '{' => braces += 1,
            '}' => {
                braces -= 1;
                if (braces < 0) return error.UnbalancedBraces;
            },
            '(' => parens += 1,
            ')' => {
                parens -= 1;
                if (parens < 0) return error.UnbalancedParens;
            },
            '[' => brackets += 1,
            ']' => {
                brackets -= 1;
                if (brackets < 0) return error.UnbalancedBrackets;
            },
            else => {},
        }
        i += 1;
    }
    if (braces != 0) return error.UnbalancedBraces;
    if (parens != 0) return error.UnbalancedParens;
    if (brackets != 0) return error.UnbalancedBrackets;

    for (entry_symbols) |sym| {
        var needle_buf: [128]u8 = undefined;
        const needle = std.fmt.bufPrint(&needle_buf, "void {s}(", .{sym}) catch return error.MissingEntrySymbol;
        const pos = std.mem.indexOf(u8, src, needle) orelse return error.MissingEntrySymbol;
        const win_start = if (pos > 96) pos - 96 else 0;
        const prefix = src[win_start..pos];
        if (std.mem.indexOf(u8, prefix, "extern \"C\"") == null or std.mem.indexOf(u8, prefix, "__global__") == null) {
            return error.MissingEntrySymbol;
        }
    }
}

const block_open = [_]u8{ '/', '*' };
const block_close = [_]u8{ '*', '/' };

/// `text`'s code as nvcc reads it: comments and trailing spaces dropped, blank lines left out.
fn code(a: std.mem.Allocator, text: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var block = false;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw| {
        var line: std.ArrayList(u8) = .empty;
        defer line.deinit(a);
        var i: usize = 0;
        while (i < raw.len) {
            if (block) {
                if (std.mem.startsWith(u8, raw[i..], &block_close)) {
                    block = false;
                    i += 2;
                } else i += 1;
            } else if (std.mem.startsWith(u8, raw[i..], &block_open)) {
                block = true;
                i += 2;
            } else if (std.mem.startsWith(u8, raw[i..], "//")) break else {
                try line.append(a, raw[i]);
                i += 1;
            }
        }
        const kept = std.mem.trimEnd(u8, line.items, " \t\r");
        if (std.mem.trim(u8, kept, " \t").len == 0) continue;
        try out.appendSlice(a, kept);
        try out.append(a, '\n');
    }
    return out.toOwnedSlice(a);
}

/// The glue copy is the code nvcc compiles into the ergo image (no host compiler); the MoE copy needs a CUDA compile.
pub fn sameAsCompiled(a: std.mem.Allocator, glue: []const u8, ergo_cu: []const u8) (error{GlueDiffersFromCompiled} || std.mem.Allocator.Error)!void {
    const g = try code(a, glue);
    defer a.free(g);
    const cu = try code(a, ergo_cu);
    defer a.free(cu);
    if (!std.mem.eql(u8, g, cu)) return error.GlueDiffersFromCompiled;
}

/// Complete self-contained CUDA C source for all 8 Amazon-FMR/Ergo serving & 2-projection TFQ5 MoE kernels.
pub const glue_source = @import("ergo_glue_source.zig").text;
pub const moe_source = @import("ergo_moe_source.zig").text;
pub const cuda_source: [:0]const u8 = glue_source ++ "\n" ++ moe_source;

test "CUDA Ergo: embedded CUDA C kernel source defines all 8 symbols with balanced syntax" {
    try validateKernelSource(cuda_source);
    try std.testing.expectEqual(@as(usize, 8), entry_symbols.len);
    try std.testing.expectError(error.UnbalancedBraces, validateKernelSource("extern \"C\" __global__ void foo() {{"));
    try std.testing.expectError(error.MissingEntrySymbol, validateKernelSource("extern \"C\" __global__ void other_k() {}"));
}
