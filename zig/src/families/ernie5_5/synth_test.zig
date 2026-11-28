//! The synthetic weights: the bytes tools/zig/ernie5_5_synth.py makes, every tensor of the release's map, no NaN.
const std = @import("std");
const st = @import("safetensors");
const config = @import("config.zig");
const s = @import("synth.zig");

const t = std.testing;

/// Each tensor's first bytes, as tools/zig/ernie5_5_synth_test.py pins them.
const golden = [_]struct { name: []const u8, dtype: st.DType, dims: []const u64, hex: []const u8 }{
    .{ .name = "model.layers.0.mlp.gate_proj.weight", .dtype = .f8_e4m3, .dims = &.{ 14336, 4096 }, .hex = "cbbcb940b044c0c4" },
    .{ .name = "model.layers.0.mlp.gate_proj.weight_scale_inv", .dtype = .f32, .dims = &.{ 112, 32 }, .hex = "0000003b0000803b" },
    .{ .name = "model.layers.1.block_sparse_moe.experts.0.w1.weight", .dtype = .i8, .dims = &.{ 2048, 1024 }, .hex = "c00cdf8919e83574" },
    .{ .name = "model.layers.1.block_sparse_moe.experts.0.w1.weight_scale_inv", .dtype = .f8_e8m0, .dims = &.{ 2048, 64 }, .hex = "7778767878767576" },
    .{ .name = "model.layers.0.input_layernorm.weight", .dtype = .bf16, .dims = &.{4096}, .hex = "563f4c3f883f7e3f" },
    .{ .name = "model.embed_tokens.weight", .dtype = .bf16, .dims = &.{ 201216, 4096 }, .hex = "103dd43d00bb80bb" },
    .{ .name = "model.layers.0.self_attention_hyper_connection.mapping_proj.weight", .dtype = .f32, .dims = &.{ 16384, 24 }, .hex = "0000d8bc0000b0ba" },
    .{ .name = "model.layers.1.block_sparse_moe.e_score_correction_bias", .dtype = .f32, .dims = &.{512}, .hex = "0000923e0000323e" },
};

test "the synthetic weights' first bytes are the Python mirror's" {
    for (golden) |g| {
        var want: [8]u8 = undefined;
        _ = try std.fmt.hexToBytes(&want, g.hex);
        var got: [8]u8 = undefined;
        try s.fill(g.name, g.dtype, g.dims, 0, &got);
        try t.expectEqualSlices(u8, &want, &got);
    }
}

test "a fill from an offset is the whole tensor's slice there" {
    const g = golden[5];
    var whole: [64]u8 = undefined;
    try s.fill(g.name, g.dtype, g.dims, 0, &whole);
    var part: [16]u8 = undefined;
    try s.fill(g.name, g.dtype, g.dims, 20, &part);
    try t.expectEqualSlices(u8, whole[40..56], &part);
    try t.expectError(error.SynthShape, s.fill(g.name, g.dtype, g.dims, 0, whole[0..3]));
}

test "every tensor of the release's map has a fill at its dtype, with no any dims, NaN or inf" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var pr: config.Problem = .{};
    const c = try config.parse(t.allocator, @embedFile("fixtures/config.json"), &pr);
    const all = try s.specs(arena.allocator(), &c);
    try t.expectEqual(@as(usize, 140_457), all.len);
    var buf: [4096]u8 = undefined;
    for (all) |x| {
        var n: u64 = 1;
        for (x.dims) |d| n *= d;
        try t.expect(n > 0 and n <= std.math.maxInt(u32));
        const size = x.dtype.size();
        const out = buf[0 .. @min(n, buf.len / size) * size];
        try s.fill(x.name, x.dtype, x.dims, 0, out);
        for (0..out.len / size) |i| switch (x.dtype) {
            .f8_e4m3 => try t.expect(out[i] & 0x7F != 0x7F),
            .bf16 => try t.expect(std.math.isFinite(@as(f32, @bitCast(@as(u32, std.mem.readInt(u16, out[2 * i ..][0..2], .little)) << 16)))),
            .f32 => try t.expect(std.math.isFinite(@as(f32, @bitCast(std.mem.readInt(u32, out[4 * i ..][0..4], .little))))),
            else => {},
        };
    }
}

test "an FP8 row times its block scales, against a unit input, is near unit scale" {
    const name = "model.layers.0.mlp.gate_proj.weight";
    const k = 4096;
    var codes: [k]u8 = undefined;
    try s.fill(name, .f8_e4m3, &.{ 14336, k }, 0, &codes);
    var sb: [4 * (k / 128)]u8 = undefined;
    try s.fill(name ++ "_scale_inv", .f32, &.{ 112, k / 128 }, 0, &sb);
    var sq: f64 = 0;
    for (0..k) |i| {
        const scale: f64 = @as(f32, @bitCast(std.mem.readInt(u32, sb[4 * (i / 128) ..][0..4], .little)));
        const w = s.code8Value(codes[i]) * scale;
        sq += w * w; // a unit-variance input's product sum has this variance
    }
    try t.expect(sq > 0.25 and sq < 4);
}
