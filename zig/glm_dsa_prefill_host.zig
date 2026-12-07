//! Actual default prompt dispatch versus the F32 predecessor at both precision seams, without a GPU.
const std = @import("std");
const mtl = @import("metal");
const pp = @import("src/core/exlr8_prompt.zig");
const dg = @import("src/core/exlr8_dense_gpu.zig");
const env = @import("sys").environment;
const Ref = @import("src/core/exlr8_projection.zig").Ref;
const c = @import("src/families/glm_dsa/config.zig");

fn pipes() pp.Pipelines {
    var p: pp.Pipelines = undefined;
    const info = @typeInfo(pp.Pipelines).@"struct";
    inline for (info.field_names, info.field_types, 0..) |name, T, i| {
        if (T == bool) @field(p, name) = true else @field(p, name) = @intCast(i + 1);
    }
    return p;
}

test "GLM DSA precision: unset blank and zero preserve F32 dispatch at rows 127 128 129 and 255 256 257" {
    const p = pipes();
    const x: Ref = .{ .buf = mtl.Buffer{ .id = 1 } };
    const y: Ref = .{ .buf = mtl.Buffer{ .id = 2 } };
    const scratch: Ref = .{ .buf = mtl.Buffer{ .id = 3 } };
    for ([_]?[]const u8{ null, "", "  ", "0" }) |raw| {
        const fast = try env.value(bool, "TF_GLM_DSA_FAST_PREFILL", raw, false);
        try std.testing.expect(!fast);
        try std.testing.expect(!(c.Config{}).fast_prefill);
        for ([_]u32{ 4, 6, 7 }) |format| for ([_]usize{ 1, 4 }) |streams| {
            const tables: dg.Tables = .{ .weights = .{ .id = format }, .jobs = .{ .id = 5 }, .groups = .{ .id = 6 }, .count = 8, .m4_allowed = fast, .m4_njobs = 1, .m4_ins = 512, .m4_outs = 256, .m4_i8 = true };
            for ([_]usize{ 127, 128, 129, 255, 256, 257 }) |rows| for (0..streams) |_| {
                var old: mtl.Record = .{};
                var current: mtl.Record = .{};
                try pp.encodeDense(&p, .{ .r = &old }, x, tables, y, rows, 512, 256, true);
                try pp.encodeDenseM4(&p, .{ .r = &current }, x, tables, y, scratch, scratch, rows, 512, 256, true);
                try std.testing.expectEqual(@as(usize, 1), old.n);
                try std.testing.expectEqual(p.dense, old.passes[0].pipe);
                try std.testing.expectEqual(@as(usize, 64), old.passes[0].threads.width);
                try std.testing.expectEqual((rows + 31) / 32, old.passes[0].grid.height);
                try std.testing.expectEqual(old.n, current.n);
                try std.testing.expectEqualDeep(old.passes[0..old.n], current.passes[0..current.n]);
                try std.testing.expect(!pp.m4Ready(&p, tables, scratch, scratch, rows));
                try std.testing.expect(!pp.m4I8Ready(&p, tables, scratch, scratch, rows));
            };
        };
    }
}

test "GLM DSA precision: explicit one enables both rounding seams and invalid values refuse" {
    const p = pipes();
    const scratch: Ref = .{ .buf = mtl.Buffer{ .id = 3 } };
    const tables: dg.Tables = .{ .weights = .{ .id = 4 }, .jobs = .{ .id = 5 }, .groups = .{ .id = 6 }, .count = 8, .m4_allowed = try env.value(bool, "TF_GLM_DSA_FAST_PREFILL", "1", false), .m4_njobs = 1, .m4_ins = 512, .m4_outs = 256, .m4_i8 = true };
    try std.testing.expect(!pp.m4Ready(&p, tables, scratch, scratch, 127));
    try std.testing.expect(pp.m4Ready(&p, tables, scratch, scratch, 128));
    try std.testing.expect(pp.m4Ready(&p, tables, scratch, scratch, 129));
    try std.testing.expect(!pp.m4I8Ready(&p, tables, scratch, scratch, 255));
    try std.testing.expect(pp.m4I8Ready(&p, tables, scratch, scratch, 256));
    try std.testing.expect(pp.m4I8Ready(&p, tables, scratch, scratch, 257));
    for ([_][]const u8{ "true", "2", "-1", "1x" }) |raw|
        try std.testing.expectError(error.InvalidEnvironment, env.value(bool, "TF_GLM_DSA_FAST_PREFILL", raw, false));
}

test "GLM DSA precision: finite source witnesses distinguish both opt-in conversions" {
    const x: f32 = 1 + 0x1p-10;
    const u: u32 = @bitCast(x);
    const narrowed: f32 = @bitCast((u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000);
    try std.testing.expectEqual(@as(u32, 0x3f802000), u);
    try std.testing.expectEqual(@as(f32, 1), narrowed);
    const old: f32 = 0x1p-10;
    const code = @round(old * 127);
    try std.testing.expectEqual(@as(f32, 0), code);
    try std.testing.expectEqual(@as(u32, 0x3a800000), @as(u32, @bitCast(old)));
}

test "GLM DSA precision: stored TFQ5 prompt experts keep the stored LUT and FP16 activations unless the opt-in is set" {
    for ([_]?[]const u8{ null, "", "  ", "0" }) |raw| {
        const config: c.Config = .{ .fast_prefill = try env.value(bool, "TF_GLM_DSA_FAST_PREFILL", raw, false) };
        for ([_]bool{ false, true }) |tensor_units| try std.testing.expect(!config.tfq5PromptInt8(tensor_units));
    }
    const opted: c.Config = .{ .fast_prefill = try env.value(bool, "TF_GLM_DSA_FAST_PREFILL", "1", false) };
    try std.testing.expect(opted.tfq5PromptInt8(true));
    try std.testing.expect(!opted.tfq5PromptInt8(false)); // the INT8 kernels need tensor units
    // the loader builds the INT8 prompt kernels from that answer alone, and the layer passes it in
    const loader = @embedFile("src/core/tfq5_metal_moe.zig");
    const once = struct {
        fn in(text: []const u8, needle: []const u8) !void {
            try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, text, needle));
        }
    }.in;
    try once(loader, "const units = int8_prompt and device.tensorUnits();");
    try once(loader, "frags.precision.source(gpa, units, sources.core_tfq5_moe_fast, sources.nax, false)");
    try once(loader, ".has_nax = units,");
    try once(loader, "device.tensorUnits()");
    try once(@embedFile("src/families/glm_dsa/layer.zig"), "tf5f.FastPipelines.load(gpa, device, c.tfq5PromptInt8(device.tensorUnits()))");
    // in the kernels the INT8 LUT and activations exist only without TF_SIMD_FRAGS, the text the default never builds
    const kernels = @embedFile("kernels/metal/core/tfq5_moe_fast_nax.metal");
    const int8_arm = std.mem.indexOf(u8, kernels, "#ifndef TF_SIMD_FRAGS").?;
    const stored_arm = std.mem.indexOfPos(u8, kernels, int8_arm, "#else").?;
    const lut = std.mem.indexOf(u8, kernels, "sm.lut[i] = lut_i8[i];").?;
    try std.testing.expect(int8_arm < lut and lut < stored_arm);
    try once(kernels[stored_arm..], "tfq5mf_nax_prompt_impl<RATE_X2, 32, 8, IS_DOWN>(words, scales, nullptr, metas, lut2048, reinterpret_cast<const device half*>(x_rot_raw)");
}
