//! The host's scalar decoders against the contract of quantized weights: every code, scale byte and trellis state.
const std = @import("std");
const quant = @import("contract.zig").quant;
const fp8 = @import("quant/fp8.zig");
const nvfp4 = @import("quant/nvfp4.zig");
const exl3 = @import("exl3_format.zig");
const exlr8 = @import("exlr8_codec.zig");
const ue8m0 = @import("ue8m0_codec/ue8m0.zig");
const bf16 = @import("bf16_round");
const T = std.testing;

/// Equal bits, a zero's sign included, or both NaN.
fn expectSingle(want: quant.Exact, got: f32) !void {
    const word: u32 = @bitCast(got);
    if (!quant.fp32.same(want.round(quant.fp32), word)) try T.expectEqual(want.round(quant.fp32), word);
}

fn expectDouble(want: quant.Exact, got: f64) !void {
    const word: u64 = @bitCast(got);
    if (!quant.fp64.same(want.round(quant.fp64), word)) try T.expectEqual(want.round(quant.fp64), word);
}

test "quant decoders: every E4M3 and E2M1 code and every UE8M0 byte" {
    for (0..256) |i| {
        const code: u8 = @intCast(i);
        try expectDouble(quant.e4m3(code), fp8.e4m3(code));
        try expectSingle(quant.e4m3(code), exlr8.e4m3Value(code));
        if (code < 16) try expectDouble(quant.e2m1(code), nvfp4.e2m1(code));
        // the codec stores 255, the format's NaN, as a mark beside the number
        try T.expectEqual(code == 255, ue8m0.isSentinel(code));
        if (code < 255) try expectSingle(quant.ue8m0(code), ue8m0.decodeF32(code));
    }
}

test "quant decoders: every MXFP8 and MXFP4 weight, scaled and rounded to bf16" {
    for (0..255) |s| for (0..256) |c| {
        const scale: u8 = @intCast(s);
        const code: u8 = @intCast(c);
        const eight = quant.mxfp8(code, scale);
        const four = quant.mxfp4(code, scale);
        try expectSingle(eight, exlr8.scaleQuantized(quant.e4m3(code).toF32(), scale));
        try expectSingle(four, exlr8.scaleQuantized(quant.e2m1(code).toF32(), scale));
        try T.expect(quant.bf16.same(eight.round(quant.bf16), bf16.bits(eight.toF32())));
        try T.expect(quant.bf16.same(eight.round(quant.bf16), bf16.bits(@floatCast(bf16.bf16(eight.toF64())))));
    };
}

test "quant decoders: every EXL3 state under every codebook" {
    for (0..65536) |s| {
        const state: u16 = @intCast(s);
        for ([_]exl3.Codebook{ .inst3, .mcg, .mul1 }, [_]quant.exl3.Book{ .inst3, .mcg, .mul1 }) |codebook, book| {
            const got: u16 = @bitCast(exl3.codebookValue(codebook, state));
            try T.expectEqual(quant.exl3.word(book, state), got);
        }
        const step: f64 = @floatFromInt(exl3.mul24Int8(state));
        const got: u16 = @bitCast(@as(f16, @floatCast(step * exl3.Mul24GridStep)));
        try T.expectEqual(quant.exl3.word(.mul24, state), got);
    }
}
