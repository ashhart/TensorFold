//! Planted faults for the TFP6 expert-block kernel contract: each edits the runtime block library in exactly one place.
const std = @import("std");
pub const source = @import("metal_tfq6_sources.zig").block_source;

pub const Control = enum { production, quant_scale, dot_index, gate_up_order, gate_up_scales, down_order, expert_bound, nan_zero };

/// The one text a control replaces and its replacement; production edits nothing.
fn edit(control: Control) ?[2][]const u8 {
    return switch (control) {
        .production => null,
        // a scale one step off: every quantized row and its scale differ
        .quant_scale => .{ "float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;\n    float inv_sc = (amax > 0.0f) ? (1.0f / sc) : 0.0f;\n    dst[lane]       = int8_t(clamp(rint(vx.x * inv_sc)", "float sc = (amax > 0.0f) ? (amax / 126.0f) : 0.0f;\n    float inv_sc = (amax > 0.0f) ? (1.0f / sc) : 0.0f;\n    dst[lane]       = int8_t(clamp(rint(vx.x * inv_sc)" },
        // block dots stored under the mirrored column block, so each meets another block's scales
        .dot_index => .{ "* n_bc + bc] = acc[m];", "* n_bc + (n_bc - 1u - bc)] = acc[m];" },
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
