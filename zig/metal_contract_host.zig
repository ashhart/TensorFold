//! Production family contract catalogues and host-owned fixtures without a Metal device.
const std = @import("std");
const mtl = @import("metal");
const c = @import("contract").spec;
pub const llama = @import("src/families/llama/llama.zig");
pub const qwen27 = @import("src/families/qwen27/qwen27.zig");
pub const row_projection = @import("src/core/row_projection.zig");
pub const frags = @import("src/core/frags.zig");
pub const affine_mm = @import("src/core/affine_mm.zig");
pub const lane_projection = @import("src/core/lane_projection.zig");
// the core pieces native/fit_llama.zig reads from `tensorfold`, so its tests run against the live Llama budget
pub const kv_pool = @import("src/core/kv_pool.zig");
pub const low_memory_plan = @import("src/core/low_memory_plan.zig");
pub const fit_request = @import("src/core/fit_request.zig");
pub const fit_domains = @import("src/core/fit_domains.zig");
pub const fit_receipt = @import("src/core/fit_receipt.zig");
pub const fit_contract = @import("src/core/fit_contract.zig");
pub const checkpoint_host = @import("src/core/checkpoint.zig");
pub const safetensors = @import("src/core/safetensors.zig");

test {
    _ = @import("src/native/fit_llama_test.zig");
}

test "Metal family contract: llama registrations cover the loader including QKV bias" {
    try @import("tests/contract/metal_llama_all.zig").requireComplete();
}

test "Metal family contract: QKV bias reference broadcasts distinct bands across rows" {
    const glue = @import("tests/contract/metal_llama.zig");
    const which = std.meta.stringToEnum(glue.Which, "qkv_bias") orelse return error.MissingBiasContract;
    const a = std.testing.allocator;
    const w = 6 * glue.DH;
    const x = try a.alloc(u16, 3 * w);
    defer a.free(x);
    const biases = try a.alloc(u16, w);
    defer a.free(biases);
    for (biases, 0..) |*v, i| v.* = c.toBf16(if (i < 4 * glue.DH) 1 else if (i < 5 * glue.DH) 2 else 4);
    for (x, 0..) |*v, i| v.* = c.toBf16(@floatFromInt(i / w));
    var p = glue.Glue{ .a = a, .rig = .{ .a = a, .device = undefined, .queue = undefined }, .which = which, .mutation = .none, .lib = undefined, .pipe = undefined, .shape = .{ .rows = 3, .n = 4, .k = w }, .x = x, .table = biases };
    const values = try a.alloc(f64, 6 * w);
    defer a.free(values);
    try p.reference(values[0 .. 3 * w], values[3 * w ..]);
    for (values[0 .. 3 * w], 0..) |v, i| try std.testing.expectEqual(@as(f64, @floatFromInt(i / w)) + c.fromBf16(biases[i % w]), v);
    biases[0] = c.toBf16(std.math.nan(f32));
    biases[4 * glue.DH] = c.toBf16(std.math.inf(f32));
    biases[5 * glue.DH] = c.toBf16(-std.math.inf(f32));
    try p.reference(values[0 .. 3 * w], values[3 * w ..]);
    for (0..3) |row| {
        try std.testing.expect(std.math.isNan(values[row * w]));
        try std.testing.expectEqual(std.math.inf(f64), values[row * w + 4 * glue.DH]);
        try std.testing.expectEqual(-std.math.inf(f64), values[row * w + 5 * glue.DH]);
    }
    try std.testing.expectEqualStrings("ll_add_qkv_bias", glue.function(which));
    try std.testing.expect(glue.spec(which).in_place);
    _ = mtl;
}

test "Metal family contract: QKV control edits only the bias sign and refuses missing anchors" {
    const controls = @import("tests/contract/metal_llama_controls.zig");
    const mutation = std.meta.stringToEnum(controls.Mutation, "qkv_bias_wrong_sign") orelse return error.MissingBiasControl;
    const a = std.testing.allocator;
    const plain = @import("kernel_sources").llama_glue;
    const edited = try controls.apply(a, plain, mutation);
    defer a.free(edited);
    const restored = try std.mem.replaceOwned(u8, a, edited, "QKV[i] = bfloat(float(QKV[i]) - b);", "QKV[i] = bfloat(float(QKV[i]) + b);");
    defer a.free(restored);
    try std.testing.expectEqualStrings(plain, restored);
    try std.testing.expectError(error.ControlEditMissing, controls.apply(a, "", mutation));
    try std.testing.expectError(error.ControlEditMissing, controls.apply(a, edited, mutation));
    try std.testing.expectEqual(c.Gate.shapes, mutation.gate().?);
}

test "Metal family contract: Qwen27 suite frees allocated precision fixtures once" {
    const a = std.testing.allocator;
    const stack = @import("tests/contract/metal_q27_stack.zig");
    const sums = @import("tests/contract/metal_q27_sums.zig");
    mtl.reset();
    var suite = stack.Suite{};
    try suite.projections.ensureTotalCapacity(a, 2);
    try suite.scans.ensureTotalCapacity(a, 2);
    try suite.glues.ensureTotalCapacity(a, 2);
    for ([_]@import("contract").q27_stack_sums.Kind{ .conv, .norm, .xs }) |kind| {
        const name = try a.dupe(u8, "precision fixture");
        try suite.names.append(a, name);
        const p = try a.create(sums.Probe);
        p.* = sums.Probe.init(a, .{}, .{}, kind, false, name);
        try p.raw.ins.ensureTotalCapacity(a, 2);
        try p.raw.lens.ensureTotalCapacity(a, 2);
        try p.raw.joined.appendSlice(a, "output bytes");
        try suite.precision.append(a, p);
    }
    suite.deinit(a);
    try std.testing.expectEqual(@as(usize, 0), mtl.made);
    try std.testing.expectEqual(@as(usize, 0), mtl.libraries);
    try std.testing.expectEqual(@as(usize, 0), mtl.pipes);
}

test "Metal family contract: dsv41 tensorops moe gate takes the fast routed kernels' bytes, not a tolerance" {
    const moe = @import("tests/contract/metal_dsv41_exl3_tensorops_moe.zig");
    try std.testing.expect(moe.spec(.{}, "probe").replaces != null);
    try std.testing.expect(@hasDecl(moe.Proj, "replaced") and !@hasDecl(moe.Proj, "bounds"));
    var want: [8]u8 = undefined;
    for ([_]u16{ 0x3f80, 0xc000, 0x7fc0, 0x7f80 }, 0..) |v, i| std.mem.writeInt(u16, want[2 * i ..][0..2], v, .little);
    try std.testing.expectEqual(@as(?[]const u8, null), moe.inexact(moe.diffBytes(&want, &want, 4)));
    var got = want;
    std.mem.writeInt(u16, got[4..6], 0x7fc1, .little);
    try std.testing.expectEqual(@as(?[]const u8, null), moe.inexact(moe.diffBytes(&got, &want, 4)));
    for ([_][2]u16{ .{ 0, 0x3f81 }, .{ 1, 0xc001 }, .{ 0, 0xbf80 }, .{ 3, 0xff80 }, .{ 1, 0x7fc0 } }) |change| {
        got = want;
        std.mem.writeInt(u16, got[2 * change[0] ..][0..2], change[1], .little);
        try std.testing.expect(moe.inexact(moe.diffBytes(&got, &want, 4)) != null);
    }
}

test "Metal family contract: dsv41 tensorops dense and shared outputs take their predecessors' complete bytes" {
    const exact = @import("tests/contract/exl3_exact_bytes.zig");
    const dense = @import("tests/contract/metal_dsv41_exl3_tensorops.zig");
    const a = std.testing.allocator;
    for ([_]c.Elem{ .bf16, .f32 }) |out| try std.testing.expect(dense.specOut(out, "probe").replaces != null);
    try std.testing.expect(@hasDecl(dense.Proj, "replaced") and !@hasDecl(dense.Proj, "bounds"));
    var want: [12]u8 = undefined;
    for ([_]u16{ 0x3f80, 0xc000, 0x7fc0, 0x0001, 0x8000, 0x4049 }, 0..) |v, i| std.mem.writeInt(u16, want[2 * i ..][0..2], v, .little);
    try std.testing.expectEqual(@as(usize, 0), try exact.differing(&want, &want));
    try exact.require(a, &want, &want);
    for (0..6) |w| for ([_]u16{ 1, 0x8000, 0x0040 }) |bit| {
        var got = want;
        std.mem.writeInt(u16, got[2 * w ..][0..2], std.mem.readInt(u16, want[2 * w ..][0..2], .little) ^ bit, .little);
        try std.testing.expectEqual(@as(usize, 1), try exact.differing(&got, &want));
        try std.testing.expectError(error.PredecessorBytesDiffer, exact.require(a, &got, &want));
    };
    try std.testing.expectError(error.PredecessorBytesUnmatched, exact.differing(want[0..10], &want));
    try std.testing.expectError(error.PredecessorBytesUnmatched, exact.differing(want[0..0], want[0..0]));
    try std.testing.expectError(error.PredecessorBytesUnmatched, exact.differing(want[0..3], want[0..3]));
}

comptime {
    _ = @import("tests/contract/metal_affine_host_test.zig");
}
