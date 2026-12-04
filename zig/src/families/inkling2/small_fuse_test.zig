//! Host-only ABI, shader inventory and bit-exact FP32/BF16 parity tests for Inkling 2 Mini post-conv fusions.
const std = @import("std");
const p = @import("small_fuse_plan.zig");
const post_shader = @import("inkling2_exl3_metal").small_fuse_post;
const t = std.testing;

const test_rows = [_]usize{ 1, 4, 8, 16, 32, 64 };

fn randBf16(rnd: std.Random) u16 {
    const v = (rnd.float(f32) * 2.0 - 1.0) * 3.5;
    return p.bf16Bits(v);
}

fn randF32(rnd: std.Random) f32 {
    return (rnd.float(f32) * 2.0 - 1.0) * 3.5;
}

test "small_fuse: Flags defaults off and enables post lib for mlp_post" {
    const off: p.Flags = .{};
    try t.expect(!off.any() and !off.wantsPostLib());
    try t.expect((p.Flags{ .mlp_post = true }).wantsPostLib());
}

test "small_fuse: ABI struct sizes, alignments and Metal shader exports match" {
    try t.expectEqual(@as(usize, 24), @sizeOf(p.PostConvSegsArgs));
    try t.expectEqual(@as(usize, 0), @offsetOf(p.PostConvSegsArgs, "raw_base"));
    try t.expectEqual(@as(usize, 8), @offsetOf(p.PostConvSegsArgs, "width"));
    try t.expectEqual(@as(usize, 12), @offsetOf(p.PostConvSegsArgs, "n_segs"));
    try t.expectEqual(@as(usize, 16), @offsetOf(p.PostConvSegsArgs, "boundary"));
    try t.expectEqual(@as(usize, 12), @sizeOf(p.PostConvStaticArgs));
    try t.expect(std.mem.indexOf(u8, post_shader, "#pragma METAL fp contract(off)") != null);
    for (p.post_symbols) |sym| try t.expectEqual(@as(usize, 1), std.mem.count(u8, post_shader, sym));
}

test "small_fuse: stage_conv + mlp_partial and attention_partial bit-exact across rows 1..64" {
    var prng = std.Random.DefaultPrng.init(0x51a7_0001);
    const rnd = prng.random();
    const width: usize = 64;
    var weight: [width * 4]u16 = undefined;
    for (&weight) |*w| w.* = randBf16(rnd);
    for (test_rows) |rows| {
        for ([_]bool{ false, true }) |commit| {
            var hist_u: [3 * width]u16 = undefined;
            for (&hist_u) |*x| x.* = randBf16(rnd);
            var hist_f = hist_u;
            const raw = try t.allocator.alloc(u16, rows * width);
            defer t.allocator.free(raw);
            const partial_in = try t.allocator.alloc(f32, rows * width);
            defer t.allocator.free(partial_in);
            for (raw) |*x| x.* = randBf16(rnd);
            for (partial_in) |*x| x.* = randF32(rnd);
            const staged_u = try t.allocator.alloc(u16, (3 + rows) * width);
            defer t.allocator.free(staged_u);
            const staged_f = try t.allocator.alloc(u16, (3 + rows) * width);
            defer t.allocator.free(staged_f);
            const conv_tmp = try t.allocator.alloc(u16, rows * width);
            defer t.allocator.free(conv_tmp);
            const p_u = try t.allocator.alloc(u16, rows * width);
            defer t.allocator.free(p_u);
            const p_f = try t.allocator.alloc(u16, rows * width);
            defer t.allocator.free(p_f);

            p.stageConvStaticStep(&hist_u, raw, &weight, staged_u, conv_tmp, rows, width, commit);
            for (0..rows * width) |i| p_u[i] = p.bf16Bits(partial_in[i] + p.bf16ToF32(conv_tmp[i]));
            p.fusedStageConvMlpPartial(&hist_f, raw, &weight, staged_f, partial_in, p_f, 0, rows, width, commit);

            try t.expectEqualSlices(u16, &hist_u, &hist_f);
            try t.expectEqualSlices(u16, staged_u, staged_f);
            try t.expectEqualSlices(u16, p_u, p_f);
        }
        for ([_]u32{ 0, 1, 2, 3, 4 }) |boundary| {
            var hist_u: [3 * width]u16 = undefined;
            for (&hist_u) |*x| x.* = randBf16(rnd);
            var hist_f = hist_u;
            const raw = try t.allocator.alloc(u16, rows * width);
            defer t.allocator.free(raw);
            const p_in = try t.allocator.alloc(u16, rows * width);
            defer t.allocator.free(p_in);
            for (raw) |*x| x.* = randBf16(rnd);
            for (p_in) |*x| x.* = randBf16(rnd);
            const staged_u = try t.allocator.alloc(u16, (3 + rows) * width);
            defer t.allocator.free(staged_u);
            const staged_f = try t.allocator.alloc(u16, (3 + rows) * width);
            defer t.allocator.free(staged_f);
            const conv_tmp = try t.allocator.alloc(u16, rows * width);
            defer t.allocator.free(conv_tmp);
            const blocks_u = try t.allocator.alloc(u16, rows * 4 * width);
            defer t.allocator.free(blocks_u);
            const blocks_f = try t.allocator.alloc(u16, rows * 4 * width);
            defer t.allocator.free(blocks_f);
            @memset(blocks_u, 0x1234);
            @memset(blocks_f, 0x1234);
            const part_u = try t.allocator.alloc(f32, rows * width);
            defer t.allocator.free(part_u);
            const part_f = try t.allocator.alloc(f32, rows * width);
            defer t.allocator.free(part_f);

            p.stageConvStaticStep(&hist_u, raw, &weight, staged_u, conv_tmp, rows, width, true);
            for (0..rows) |r| for (0..width) |c| {
                const idx = r * width + c;
                part_u[idx] = if (boundary != 0) p.bf16ToF32(conv_tmp[idx]) else p.bf16ToF32(p_in[idx]) + p.bf16ToF32(conv_tmp[idx]);
                if (boundary != 0) blocks_u[(r * 4 + (boundary - 1)) * width + c] = p_in[idx];
            };
            p.fusedStageConvAttnPartial(&hist_f, raw, &weight, staged_f, p_in, blocks_f, part_f, 0, rows, width, boundary, true);

            try t.expectEqualSlices(u16, &hist_u, &hist_f);
            try t.expectEqualSlices(u16, staged_u, staged_f);
            try t.expectEqualSlices(u16, blocks_u, blocks_f);
            for (part_u, part_f) |u, f| try t.expectEqual(@as(u32, @bitCast(u)), @as(u32, @bitCast(f)));
        }
    }
}
