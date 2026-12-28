//! Ling-3.3 absorbed w_kc/w_vc loader: requires exact BF16 dtype and 3D axis shapes without silent rounding.
const std = @import("std");
const t = std.testing;
const core = @import("core");
const config = @import("config.zig");
const synth = @import("synth.zig");
const weights = @import("weights.zig");
const fake = @import("fake_driver.zig");

const fixture = core.checkpoint_fixture;

fn makeBf16Bytes(a: std.mem.Allocator, vals: []const u16) ![]u8 {
    const out = try a.alloc(u8, vals.len * 2);
    for (vals, 0..) |v, i| std.mem.writeInt(u16, out[2 * i ..][0..2], v, .little);
    return out;
}

fn makeF32Bytes(a: std.mem.Allocator, vals: []const f32) ![]u8 {
    const out = try a.alloc(u8, vals.len * 4);
    for (vals, 0..) |v, i| std.mem.writeInt(u32, out[4 * i ..][0..4], @bitCast(v), .little);
    return out;
}

fn makeF16Bytes(a: std.mem.Allocator, vals: []const f16) ![]u8 {
    const out = try a.alloc(u8, vals.len * 2);
    for (vals, 0..) |v, i| std.mem.writeInt(u16, out[2 * i ..][0..2], @bitCast(v), .little);
    return out;
}

fn runCase(
    kc_dtype: []const u8,
    kc_shape: []const usize,
    kc_bytes: []const u8,
    vc_dtype: []const u8,
    vc_shape: []const usize,
    vc_bytes: []const u8,
    span: weights.cuts.Span,
) !struct { wk: []u16, wv: []u16 } {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var why: config.Why = .{};
    var c = try config.parse(a, try synth.configJson(a, .bf16, 2), &why);
    c.mla_heads = 2;
    c.nope = 2;
    c.kv_lora = 3;
    c.v_dim = 4;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const entries = [_]fixture.Entry{
        .{ .name = "model.layers.0.attention.w_kc", .dtype = kc_dtype, .shape = kc_shape, .bytes = kc_bytes },
        .{ .name = "model.layers.0.attention.w_vc", .dtype = vc_dtype, .shape = vc_shape, .bytes = vc_bytes },
    };
    try fixture.write(a, t.io, tmp.dir, "model.safetensors", &entries);
    var ck = try core.Checkpoint.openModel(t.allocator, t.io, try tmp.dir.realPathFileAlloc(t.io, ".", a));
    defer ck.close();
    const d = fake.driver();
    fake.reset(null, 4);
    var store: weights.Store = .{ .gpa = t.allocator, .d = &d };
    defer store.deinit();
    var r: weights.proj.Reader = .{ .gpa = t.allocator, .stream = undefined, .pack = undefined, .ck = &ck, .c = &c, .store = &store };
    const got = try weights.loadAbsorbedWkcWvc(&r, 0, span);
    _ = got;
    try t.expectEqual(@as(usize, 2), store.buffers.items.len);
    const wk = try t.allocator.alloc(u16, span.len() * c.nope * c.kv_lora);
    errdefer t.allocator.free(wk);
    const wv = try t.allocator.alloc(u16, span.len() * c.v_dim * c.kv_lora);
    errdefer t.allocator.free(wv);
    try store.buffers.items[0].download(0, std.mem.sliceAsBytes(wk));
    try store.buffers.items[1].download(0, std.mem.sliceAsBytes(wv));
    return .{ .wk = wk, .wv = wv };
}

test "loadAbsorbedWkcWvc refuses FP32 and F16 precision instead of silently rounding to BF16" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const kc_f32_vals: [2 * 2 * 3]f32 = @splat(1.00390625);
    const vc_bf16_vals: [2 * 3 * 4]u16 = @splat(0x3F80);
    const kc_bf16_vals: [2 * 2 * 3]u16 = @splat(0x3F80);
    const vc_f32_vals: [2 * 3 * 4]f32 = @splat(1.00390625);
    const kc_f16_vals: [2 * 2 * 3]f16 = @splat(1.5);
    const vc_f16_vals: [2 * 3 * 4]f16 = @splat(1.5);

    try t.expectError(error.UnexpectedTensor, runCase(
        "F32",
        &.{ 2, 2, 3 },
        try makeF32Bytes(a, &kc_f32_vals),
        "BF16",
        &.{ 2, 3, 4 },
        try makeBf16Bytes(a, &vc_bf16_vals),
        .{ .lo = 0, .hi = 2 },
    ));
    try t.expectError(error.UnexpectedTensor, runCase(
        "BF16",
        &.{ 2, 2, 3 },
        try makeBf16Bytes(a, &kc_bf16_vals),
        "F32",
        &.{ 2, 3, 4 },
        try makeF32Bytes(a, &vc_f32_vals),
        .{ .lo = 0, .hi = 2 },
    ));
    try t.expectError(error.UnexpectedTensor, runCase(
        "F16",
        &.{ 2, 2, 3 },
        try makeF16Bytes(a, &kc_f16_vals),
        "BF16",
        &.{ 2, 3, 4 },
        try makeBf16Bytes(a, &vc_bf16_vals),
        .{ .lo = 0, .hi = 2 },
    ));
    try t.expectError(error.UnexpectedTensor, runCase(
        "BF16",
        &.{ 2, 2, 3 },
        try makeBf16Bytes(a, &kc_bf16_vals),
        "F16",
        &.{ 2, 3, 4 },
        try makeF16Bytes(a, &vc_f16_vals),
        .{ .lo = 0, .hi = 2 },
    ));
}

test "loadAbsorbedWkcWvc refuses swapped axes and wrong rank with identical element counts" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const kc_ones: [2 * 2 * 3]u16 = @splat(0x3F80);
    const vc_ones: [2 * 3 * 4]u16 = @splat(0x3F80);
    const kc_bytes = try makeBf16Bytes(a, &kc_ones);
    const vc_bytes = try makeBf16Bytes(a, &vc_ones);

    // Swapped [H, kv_lora, nope] for w_kc.
    try t.expectError(error.UnexpectedTensor, runCase("BF16", &.{ 2, 3, 2 }, kc_bytes, "BF16", &.{ 2, 3, 4 }, vc_bytes, .{ .lo = 0, .hi = 2 }));
    // Swapped [H, v_dim, kv_lora] for w_vc.
    try t.expectError(error.UnexpectedTensor, runCase("BF16", &.{ 2, 2, 3 }, kc_bytes, "BF16", &.{ 2, 4, 3 }, vc_bytes, .{ .lo = 0, .hi = 2 }));
    // Wrong rank 2D [H * nope, kv_lora] for w_kc.
    try t.expectError(error.UnexpectedTensor, runCase("BF16", &.{ 4, 3 }, kc_bytes, "BF16", &.{ 2, 3, 4 }, vc_bytes, .{ .lo = 0, .hi = 2 }));
    // Wrong rank 2D [H, kv_lora * v_dim] for w_vc.
    try t.expectError(error.UnexpectedTensor, runCase("BF16", &.{ 2, 2, 3 }, kc_bytes, "BF16", &.{ 2, 12 }, vc_bytes, .{ .lo = 0, .hi = 2 }));
}

test "loadAbsorbedWkcWvc admits exact BF16 3D shapes, slices heads, and transposes w_vc bit-exactly" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var kc_vals: [2 * 2 * 3]u16 = undefined;
    for (&kc_vals, 0..) |*v, idx| v.* = @intCast(0x3F80 + idx);
    var vc_vals: [2 * 3 * 4]u16 = undefined;
    for (&vc_vals, 0..) |*v, idx| v.* = @intCast(0x4000 + idx);

    const got = try runCase(
        "BF16",
        &.{ 2, 2, 3 },
        try makeBf16Bytes(a, &kc_vals),
        "BF16",
        &.{ 2, 3, 4 },
        try makeBf16Bytes(a, &vc_vals),
        .{ .lo = 1, .hi = 2 },
    );
    defer t.allocator.free(got.wk);
    defer t.allocator.free(got.wv);

    // Head 1 of w_kc: elements [6..12).
    try t.expectEqualSlices(u16, kc_vals[6..12], got.wk);

    // Head 1 of w_vc [3, 4] transposed to [4, 3].
    for (0..3) |rr| for (0..4) |dd| {
        try t.expectEqual(vc_vals[12 + rr * 4 + dd], got.wv[dd * 3 + rr]);
    };
}
