//! Bit-exact host verification of GGUF dequantization and affine/dense row projections against FP64 reference.
const std = @import("std");
const g = @import("gguf.zig");
const dequant = g.dequant;
const ref = @import("gguf_repack_ref.zig");
const t = std.testing;

fn makeDeterministicBlock(kind: g.TensorKind, seed: u64, out: []u8) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    rng.bytes(out);
    const geo = ref.geometry(kind);
    const scales = [_]f16{ 0.25, -0.125, 0.0625, 0.5, -0.375, 0.0, 1.0 / 32.0, -0.015625 };
    for (geo.halves, 0..) |at, hi| {
        const val = scales[@intCast((seed + hi * 3) % scales.len)];
        std.mem.writeInt(u16, out[at..][0..2], @bitCast(val), .little);
    }
}

test "GGUF dequant: 100% bit-exact parity against independent FP64 reference across all ten plain quants" {
    var block_buf: [256]u8 = undefined;
    var decoded: [256]f32 = undefined;
    for (ref.kinds) |kind| {
        const geo = ref.geometry(kind);
        for (0..16) |trial| {
            const src = block_buf[0..geo.bytes];
            const dst = decoded[0..geo.values];
            makeDeterministicBlock(kind, 0x9e3779b97f4a7c15 ^ (@as(u64, @backingInt(kind)) << 32) ^ trial, src);
            try dequant.dequantizeBlock(kind, src, dst);
            for (0..geo.values) |i| {
                const want: f32 = @floatCast(try ref.value(kind, src, i));
                try t.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(dst[i])));
            }
        }
    }
}

test "GGUF dequant: F32, F16 and BF16 decode and project bit-identically against FP64 reference" {
    const gpa = t.allocator;
    const rows: usize = 5;
    const cols: usize = 32;
    var x: [cols]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 16)) * 0.125;

    for ([_]g.TensorKind{ .f32, .f16, .bf16 }) |kind| {
        const elem_bytes = kind.block().bytes;
        const raw = try gpa.alloc(u8, rows * cols * elem_bytes);
        defer gpa.free(raw);
        var want_mat: [rows * cols]f32 = undefined;
        for (0..rows * cols) |i| {
            const val: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i % 23)) - 11)) * 0.25;
            switch (kind) {
                .f32 => {
                    std.mem.writeInt(u32, raw[i * 4 ..][0..4], @bitCast(val), .little);
                    want_mat[i] = val;
                },
                .f16 => {
                    const h: f16 = @floatCast(val);
                    std.mem.writeInt(u16, raw[i * 2 ..][0..2], @bitCast(h), .little);
                    want_mat[i] = @floatCast(h);
                },
                .bf16 => {
                    const bf = dequant.f32ToBf16(val);
                    std.mem.writeInt(u16, raw[i * 2 ..][0..2], bf, .little);
                    want_mat[i] = dequant.bf16ToF32(bf);
                },
                else => unreachable,
            }
        }
        var decoded: [rows * cols]f32 = undefined;
        try dequant.dequantizeSlice(kind, raw, &decoded);
        for (want_mat, decoded) |w, got| try t.expectEqual(@as(u32, @bitCast(w)), @as(u32, @bitCast(got)));

        var got_out: [rows]f32 = undefined;
        try dequant.projectDense(kind, raw, rows, cols, &x, &got_out);
        for (0..rows) |r| {
            var acc: f64 = 0.0;
            for (0..cols) |c| acc += @as(f64, want_mat[r * cols + c]) * @as(f64, x[c]);
            const want: f32 = @floatCast(acc);
            try t.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got_out[r])));
        }
    }
}

test "GGUF dequant: repacked affine row projection matches FP64 source dequantization across all ten plain quants" {
    const gpa = t.allocator;
    const rows: usize = 4;
    const cols: usize = 256;
    var x: [cols]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 19) % 31)) - 15)) * 0.0625;

    for (ref.kinds) |kind| {
        const geo = ref.geometry(kind);
        const blocks_per_row = cols / geo.values;
        const total_blocks = rows * blocks_per_row;
        const raw = try gpa.alloc(u8, total_blocks * geo.bytes);
        defer gpa.free(raw);
        for (0..total_blocks) |bi| {
            makeDeterministicBlock(kind, 0x123456789abcdef0 +% @as(u64, @backingInt(kind)) * 97 +% bi, raw[bi * geo.bytes ..][0..geo.bytes]);
        }

        var aff = try g.affine.repack(gpa, kind, raw);
        defer aff.deinit();

        var got_out: [rows]f32 = undefined;
        try dequant.projectAffine(&aff, rows, cols, &x, &got_out);

        for (0..rows) |r| {
            var ref_acc: f64 = 0.0;
            for (0..cols) |c| {
                const bi = r * blocks_per_row + c / geo.values;
                const blk = raw[bi * geo.bytes ..][0..geo.bytes];
                const w = try ref.value(kind, blk, c % geo.values);
                ref_acc += w * @as(f64, x[c]);
            }
            const want: f32 = @floatCast(ref_acc);
            const diff = @abs(@as(f64, got_out[r]) - @as(f64, want));
            // Affine repack preserves exact FP32 scale*code+bias; dot sums agree to f32 precision.
            try t.expect(diff <= 1e-5 * @max(1.0, @abs(ref_acc)));
        }

        // Row dequantization from repacked affine matches independent FP64 source values (modulo signed zero).
        var row_buf: [cols]f32 = undefined;
        try dequant.dequantizeAffineRow(&aff, 2, cols, &row_buf);
        for (0..cols) |c| {
            const bi = 2 * blocks_per_row + c / geo.values;
            const blk = raw[bi * geo.bytes ..][0..geo.bytes];
            const want: f32 = @floatCast(try ref.value(kind, blk, c % geo.values));
            if (want == 0.0) {
                try t.expectEqual(@as(f32, 0.0), row_buf[c]);
            } else {
                try t.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(row_buf[c])));
            }
        }
    }
}

test "GGUF dequant: batched affine rows keep every single-row dot bit across all ten plain quants" {
    const gpa = t.allocator;
    var prng = std.Random.DefaultPrng.init(0x5eed);
    const rng = prng.random();
    // Each row's second half repeats its first against negated inputs, so only the f64 rounding residue is left.
    for ([_][2]usize{ .{ 37, 512 }, .{ 32, 1024 }, .{ 16, 48 }, .{ 5, 512 } }) |shape| {
        const rows, const cols = shape;
        const x = try gpa.alloc(f32, cols);
        defer gpa.free(x);
        for (x[0 .. cols / 2], x[cols / 2 ..]) |*v, *negated| {
            v.* = rng.floatNorm(f32) * std.math.ldexp(@as(f32, 1.0), rng.intRangeAtMost(i32, -8, 8));
            negated.* = -v.*;
        }
        const out = try gpa.alloc(f32, rows);
        defer gpa.free(out);
        for (ref.kinds) |kind| {
            const geo = ref.geometry(kind);
            const raw = try gpa.alloc(u8, rows * cols / geo.values * geo.bytes);
            defer gpa.free(raw);
            for (0..raw.len / geo.bytes) |bi| makeDeterministicBlock(kind, rng.int(u64), raw[bi * geo.bytes ..][0..geo.bytes]);
            if (cols % (2 * geo.values) == 0) {
                const half = raw.len / rows / 2;
                for (0..rows) |r| @memcpy(raw[(2 * r + 1) * half ..][0..half], raw[2 * r * half ..][0..half]);
            }
            var aff = try g.affine.repack(gpa, kind, raw);
            defer aff.deinit();
            if (cols % aff.shape.format.group != 0) continue;
            try dequant.projectAffine(&aff, rows, cols, x, out);
            for (out, 0..) |got, r| {
                const want = try dequant.dotAffineRow(&aff, r, cols, x);
                try t.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
            }
        }
    }
}

test "GGUF dequant: refuses non-finite half scales before writing any output" {
    var block_buf: [256]u8 = undefined;
    var dst: [256]f32 = @splat(42.0);
    for (ref.kinds) |kind| {
        const geo = ref.geometry(kind);
        const src = block_buf[0..geo.bytes];
        makeDeterministicBlock(kind, 77, src);
        for ([_]u16{ 0x7c00, 0xfc00, 0x7e00 }) |bad_half| {
            std.mem.writeInt(u16, src[geo.halves[0]..][0..2], bad_half, .little);
            @memset(dst[0..geo.values], 42.0);
            try t.expectError(error.NonFiniteQuantScale, dequant.dequantizeBlock(kind, src, dst[0..geo.values]));
            try t.expectEqual(@as(f32, 42.0), dst[0]);
        }
    }
}
