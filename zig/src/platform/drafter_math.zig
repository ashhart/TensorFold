//! Precision policy shared by CUDA build commands and Metal runtime compilation.
const std = @import("std");
pub const Error = error{FastMathDraftRope};
pub fn relevant(name: []const u8, source: []const u8) bool {
    for ([_][]const u8{ "draft", "dflash", "dspark", "mtp", "rope", "rotary" }) |key| {
        for ([_][]const u8{ name, source }) |text| {
            var at: usize = 0;
            while (std.ascii.findIgnoreCase(text[at..], key)) |found| {
                const index = at + found;
                if (index == 0 or !std.ascii.isAlphabetic(text[index - 1])) return true;
                at = index + key.len;
            }
        }
    }
    return false;
}
pub fn options(name: []const u8, source: []const u8, flags: []const []const u8) Error!void {
    if (!relevant(name, source)) return;
    for (flags) |flag| {
        if (std.mem.eql(u8, flag, "-fmetal-math-mode=fast")) return error.FastMathDraftRope;
        for ([_][]const u8{ "--use_fast_math", "-use_fast_math", "-ffast-math", "-Ofast", "-cl-fast-relaxed-math", "-fmetal-fast-math" }) |bad| {
            var tokens = std.mem.tokenizeAny(u8, flag, " ,=\t");
            while (tokens.next()) |token| if (std.mem.eql(u8, token, bad)) return error.FastMathDraftRope;
        }
    }
}
pub fn metal(source: []const u8, fast: bool) Error!void {
    if (fast and relevant("", source)) return error.FastMathDraftRope;
}
pub fn assignments(source: []const u8) Error!void {
    var compact: [4096]u8 = undefined;
    var used: usize = 0;
    for (source) |c| {
        if (std.ascii.isWhitespace(c)) continue;
        compact[used] = c;
        used += 1;
        for ([_][]const u8{ "fastMathEnabled=true", "fastMathEnabled=YES", "setFastMathEnabled:\",.{true}", "setFastMathEnabled:\",.{YES}" }) |bad| {
            if (std.mem.endsWith(u8, compact[0..used], bad)) return error.FastMathDraftRope;
        }
        if (used == compact.len) {
            @memmove(compact[0..128], compact[used - 128 .. used]);
            used = 128;
        }
    }
}
test "drafter math: planted CUDA and Metal fast-math options are refused" {
    const t = std.testing;
    for ([_][]const u8{ "--use_fast_math", "-ffast-math", "-Ofast", "--use_fast_math=true", "-Xcompiler=-ffast-math", "-Xcompiler=-O2,-ffast-math", "-fmetal-math-mode=fast" }) |bad| {
        try t.expectError(error.FastMathDraftRope, options("dflash2.cu", "", &.{bad}));
        try t.expectError(error.FastMathDraftRope, options("target.cu", "void rope() {}", &.{bad}));
    }
    for ([_][]const u8{ "fastMathEnabled = true", "fastMathEnabled = YES", "fastMathEnabled\n= true" }) |bad| try t.expectError(error.FastMathDraftRope, assignments(bad));
    try t.expectError(error.FastMathDraftRope, metal("kernel void draft() {}", true));
    try options("tfq3.cu", "quantized_projection", &.{"--use_fast_math"});
    try options("dflash2.cu", "", &.{ "-O3", "--fmad=false" });
    try assignments("fastMathEnabled = false");
    try metal("kernel void rope() {}", false);
}
