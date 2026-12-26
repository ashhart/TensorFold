//! Planted faults for the TFP6 expert-block kernel contract: each edits the runtime block library in exactly one place.
const std = @import("std");
pub const source = @import("metal_tfq6_sources.zig").block_source;

pub const Control = enum { production, quant_scale, dot_index, dot_one, gate_up_order, gate_up_scales, down_order, expert_bound, nan_zero, nan_payload };

/// The one text a control replaces and its replacement; production edits nothing.
fn edit(control: Control) ?[2][]const u8 {
    return switch (control) {
        .production => null,
        // a scale one step off: every quantized row and its scale differ
        .quant_scale => .{ "float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;\n    float inv_sc = (amax > 0.0f) ? (1.0f / sc) : 0.0f;\n    dst[lane]       = int8_t(clamp(rint(vx.x * inv_sc)", "float sc = (amax > 0.0f) ? (amax / 126.0f) : 0.0f;\n    float inv_sc = (amax > 0.0f) ? (1.0f / sc) : 0.0f;\n    dst[lane]       = int8_t(clamp(rint(vx.x * inv_sc)" },
        // block dots stored under the mirrored column block, so each meets another block's scales
        .dot_index => .{ "* n_bc + bc] = acc[m];", "* n_bc + (n_bc - 1u - bc)] = acc[m];" },
        // Drop the last eight weights only when the one-row path runs.
        .dot_one => .{ "sum = tfq6_fma8_exact(w2, w3, xp[2], xp[3], sum);", "if (t != 7u) sum = tfq6_fma8_exact(w2, w3, xp[2], xp[3], sum);" },
        // gate and up summed from the last column block down: a different FP32 rounding chain
        .gate_up_order => .{ "    for (uint bc = 0u; bc < n_bc; ++bc) {\n        float wsc_g", "    for (uint bc0 = 0u; bc0 < n_bc; ++bc0) {\n        const uint bc = n_bc - 1u - bc0;\n        float wsc_g" },
        // up read with the gate's block scales
        .gate_up_scales => .{ "        float wsc_u = float(sc_u[bc]) * unit_u;\n        float cu = wsc_u * xu[bc];", "        float wsc_u = float(sc_g[bc]) * unit_u;\n        float cu = wsc_u * xu[bc];" },
        // down summed from the last column block down
        .down_order => .{ "    for (uint bc = 0u; bc < n_bc; ++bc) {\n        float wsc = ", "    for (uint bc0 = 0u; bc0 < n_bc; ++bc0) {\n        const uint bc = n_bc - 1u - bc0;\n        float wsc = " },
        // a pick equal to the routed count runs as an expert, where bucketing skips it
        .expert_bound => .{ "return e < p.experts ? e : TFQ6_BLOCK_NONE;", "return e <= p.experts ? e : TFQ6_BLOCK_NONE;" },
        // NaN activations written as zero
        .nan_zero => .{ "    device bfloat* out = unit < routed ? ACT_OUT", "    act = select(act, float4(0.0f), isnan(act));\n    device bfloat* out = unit < routed ? ACT_OUT" },
        // Only a stored NaN's payload changes; every finite and infinite word stays untouched.
        .nan_payload => .{ "    tfq6_store4_padded(out, r0, n, lane, act, 0u);", "    tfq6_store4_padded(out, r0, n, lane, act, 0u);\n    for (uint i = 0u; i < 4u; ++i) {\n        uint j = r0 + lane + 32u * i;\n        if (j >= n) continue;\n        ushort bits = as_type<ushort>(out[j]);\n        if ((bits & 0x7f80u) == 0x7f80u && (bits & 0x7fu) != 0u)\n            out[j] = as_type<bfloat>(ushort(bits ^ ((bits & 0x7fu) == 1u ? 2u : 1u)));\n    }" },
    };
}

/// The block library with `control` planted; production is the runtime library's exact bytes.
pub fn text(a: std.mem.Allocator, control: Control) ![]u8 {
    const pair = edit(control) orelse return a.dupe(u8, source);
    if (std.mem.count(u8, source, pair[0]) != 1) return error.Qwen4BlockControlMissing;
    return std.mem.replaceOwned(u8, a, source, pair[0], pair[1]);
}

test "Qwen4 TFP6 block controls: each fault edits the runtime library once, production is unchanged" {
    const a = std.testing.allocator;
    for (std.enums.values(Control)) |control| {
        const planted = try text(a, control);
        defer a.free(planted);
        try @import("metal_control.zig").audit(planted);
        try std.testing.expectEqual(control == .production, std.mem.eql(u8, planted, source));
    }
    const blocks = source[std.mem.indexOf(u8, source, "struct Tfq6Blocks {").?..];
    for ([_][]const u8{ "tfq6_block_quant", "tfq6_block_dot", "tfq6_block_gate_up", "tfq6_block_down" }) |name| {
        var buf: [64]u8 = undefined;
        const at = std.mem.indexOf(u8, blocks, try std.fmt.bufPrint(&buf, "void {s}(", .{name})) orelse return error.TestUnexpectedResult;
        const body = blocks[at..][0..std.mem.indexOf(u8, blocks[at..], "\n}\n").?];
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, body, "tfq6_block_grid("));
    }
}

/// The block quantizer's FP32 words as the batched one's int8 bytes; unwritten stays 0xff, any other word is -128.
pub fn quantBytes(words: []const u32, out: []u8) void {
    for (words, out) |word, *byte| {
        const x: f32 = @bitCast(word);
        const whole = @abs(x) <= 127 and x == @trunc(x) and word != 0x80000000;
        byte.* = if (word == 0xffffffff) 0xff else if (whole) @bitCast(@as(i8, @intFromFloat(x))) else 0x80;
    }
}

test "Qwen4 TFP6 blocks: quantized FP32 words become the batched quantizer's int8 bytes or a byte it never stores" {
    const words = [_]u32{ @bitCast(@as(f32, -127)), @bitCast(@as(f32, -1)), 0, @bitCast(@as(f32, 127)), 0xffffffff, @bitCast(@as(f32, 128)), @bitCast(@as(f32, 0.5)), 0x80000000, 0x7fc00000 };
    var bytes: [words.len]u8 = undefined;
    quantBytes(&words, &bytes);
    try std.testing.expectEqualSlices(u8, &.{ 0x81, 0xff, 0, 0x7f, 0xff, 0x80, 0x80, 0x80, 0x80 }, &bytes);
}

/// Non-finite replacement outputs, including the quantizer's separate FP32 scale words.
pub fn compare(got: []const u8, want: []const u8, quant_bytes: ?usize) ?[]const u8 {
    var planted = false;
    if (quant_bytes) |bytes| {
        if (!std.mem.eql(u8, got[0..bytes], want[0..bytes])) return "quantized rows differ from the batched quantizer's";
        const x = std.mem.bytesAsSlice(u32, got[bytes..]);
        const y = std.mem.bytesAsSlice(u32, want[bytes..]);
        for (x, y) |u, v| {
            planted = planted or (v & 0x7f800000) == 0x7f800000;
            if (u != v) return "row scales differ from the batched quantizer's";
        }
    } else {
        const x = std.mem.bytesAsSlice(u16, got);
        const y = std.mem.bytesAsSlice(u16, want);
        for (x, y) |u, v| {
            planted = planted or (v & 0x7f80) == 0x7f80;
            if (u != v) return "outputs differ from the batched kernels'";
        }
    }
    return if (planted) null else "the planted non-finite values reach no output";
}

test "Qwen4 TFP6 blocks: FP32 NaN payload control fails the nonfinite gate" {
    const want = [_]u32{ 0, 0x7f800000, 0xff800000, 0x7fc00000, 0xffc00000, 0x7f800001 };
    var got = want;
    try std.testing.expectEqual(@as(?[]const u8, null), compare(std.mem.asBytes(&got), std.mem.asBytes(&want), 0));
    for ([_]usize{ 3, 4, 5 }) |i| {
        got = want;
        got[i] ^= if (i == 5) 2 else 1;
        try std.testing.expectEqualStrings("row scales differ from the batched quantizer's", compare(std.mem.asBytes(&got), std.mem.asBytes(&want), 0) orelse return error.NanPayloadAccepted);
    }
}

test "Qwen4 TFP6 blocks: BF16 NaN payload control fails the nonfinite gate" {
    const want = [_]u16{ 0, 0x7f80, 0xff80, 0x7fc0, 0xffc0, 0x7f81 };
    var got = want;
    try std.testing.expectEqual(@as(?[]const u8, null), compare(std.mem.asBytes(&got), std.mem.asBytes(&want), null));
    for ([_]usize{ 3, 4, 5 }) |i| {
        got = want;
        got[i] ^= if (i == 5) 2 else 1;
        try std.testing.expectEqualStrings("outputs differ from the batched kernels'", compare(std.mem.asBytes(&got), std.mem.asBytes(&want), null) orelse return error.NanPayloadAccepted);
    }
}
