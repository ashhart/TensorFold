//! Production Metal weight-only projection on stored FP16 weights and every other format, checked against references.
const std = @import("std");
const M = @import("metal");
const core = @import("core");
const wo = core.weight_only;
const quant = core.quant;
const Projection = core.weight_only_metal_adapter(wo, M);
const F = @import("qwen4").family;
const Storage = F.metal_gpu.Gpu(M).Storage;

const guard: u16 = 0x7fc1;

/// Exact FP16 values whose raw 16-bit words decode to very different magnitudes if misread as BF16.
const f16_distinct = [_]f16{
    1.0, // 0x3c00 (BF16: 0.0078125)
    -1.5, // 0xbe00 (BF16: -0.125)
    0.375, // 0x3600 (BF16: 1.907e-6)
    6.25, // 0x4640 (BF16: 12288.0)
    -0.1875, // 0xb200 (BF16: -7.451e-9)
    2.75, // 0x4180 (BF16: 16.0)
    0.0625, // 0x2c00 (BF16: 1.819e-12)
    -3.5, // 0xc300 (BF16: -128.0)
    @bitCast(@as(u16, 0x3c01)), // 1 + 1/1024 (10-bit FP16 mantissa)
    @bitCast(@as(u16, 0xb806)), // -0.5 - 3/1024
    0.125, // 0x3000 (BF16: 4.657e-10)
    -2.25, // 0xc080 (BF16: -4.0)
    4.5, // 0x4480 (BF16: 1024.0)
    -0.75, // 0xba00 (BF16: -0.00048828125)
    0.03125, // 0x2800 (BF16: 7.105e-15)
    -0.875, // 0xbb00 (BF16: -0.001953125)
};

fn bfToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn bf(x: f32) u16 {
    return quant.convert.bf16(x);
}

fn readU16(bytes: []const u8, i: usize) u16 {
    return std.mem.readInt(u16, bytes[2 * i ..][0..2], .little);
}

fn decodeWeight(p: wo.Params, w: []const u8, s: []const u8, b: []const u8, col: usize, k: usize) f32 {
    const width: usize = @intCast(p.k);
    const at = col * width + k;
    return switch (p.format) {
        .bf16 => bfToF32(readU16(w, at)),
        .f16 => @floatCast(@as(f16, @bitCast(readU16(w, at)))),
        .fp8 => @as(f32, @floatCast(quant.fp8.e4m3(w[at]))) * p.global_scale,
        .nvfp4 => blk: {
            const code: u4 = @truncate(w[at / 2] >> @as(u3, @intCast((at & 1) * 4)));
            break :blk (@as(f32, @floatCast(quant.nvfp4.e2m1(code))) * @as(f32, @floatCast(quant.fp8.e4m3(s[col * (width / 16) + k / 16])))) * p.global_scale;
        },
        .mlx4, .mlx8 => blk: {
            const bits: usize = if (p.format == .mlx4) 4 else 8;
            const code = (w[at * bits / 8] >> @as(u3, @intCast((at * bits) & 7))) & (if (bits == 4) @as(u8, 15) else 255);
            const grp = col * (width / @as(usize, @intCast(p.group))) + k / @as(usize, @intCast(p.group));
            const scale = bfToF32(readU16(s, grp));
            const bias = bfToF32(readU16(b, grp));
            break :blk @mulAdd(f32, @floatFromInt(code), scale, bias);
        },
    };
}

/// Exact lane-strided group-reduced FP32 reference matching `weight_only.h` / `weight_only.metal`.
fn referenceDot(x: []const u16, w: []const u8, s: []const u8, b: []const u8, p: wo.Params, row: usize, col: usize) u16 {
    const width: usize = @intCast(p.k);
    const group: usize = @intCast(p.group);
    var total: f32 = 0;
    var first: usize = 0;
    while (first < width) : (first += group) {
        const end = @min(first + group, width);
        var lane_sums: [32]f32 = @splat(0);
        for (0..32) |lane| {
            var acc: f32 = 0;
            var k = first + lane;
            while (k < end) : (k += 32) {
                const a = bfToF32(x[row * width + k]);
                const wt = decodeWeight(p, w, s, b, col, k);
                acc = @mulAdd(f32, a, wt, acc);
            }
            lane_sums[lane] = acc;
        }
        var offset: usize = 16;
        while (offset > 0) : (offset >>= 1) {
            var next: [32]f32 = undefined;
            for (0..32) |lane| next[lane] = lane_sums[lane] + lane_sums[lane ^ offset];
            lane_sums = next;
        }
        total += lane_sums[0];
    }
    return bf(total);
}

fn fillFormat(p: wo.Params, w: []u8, s: []u8, b: []u8) void {
    switch (p.format) {
        .f16 => {
            const k: usize = @intCast(p.k);
            for (0..@intCast(p.n)) |col| {
                for (0..k) |i| {
                    // Use distinct known FP16 values whose FP16 and BF16 interpretations differ.
                    const idx = (col * 5 + i * 3) % f16_distinct.len;
                    const bits: u16 = @bitCast(f16_distinct[idx]);
                    std.mem.writeInt(u16, w[2 * (col * k + i) ..][0..2], bits, .little);
                }
            }
        },
        .bf16 => {
            for (0..w.len / 2) |i| {
                const v = @as(f32, @floatFromInt(@as(i32, @intCast(i % 13)) - 6)) / 16.0;
                std.mem.writeInt(u16, w[2 * i ..][0..2], bf(v), .little);
            }
        },
        .fp8 => {
            for (w, 0..) |*v, i| v.* = @as(u8, @intCast(i % 96)) ^ (if (i % 3 == 0) @as(u8, 128) else 0);
        },
        .nvfp4 => {
            for (w, 0..) |*v, i| v.* = @as(u8, @intCast(((i * 7) & 15) | ((((i * 5 + 3) & 15)) << 4)));
            for (s, 0..) |*v, i| v.* = @as(u8, @intCast(0x28 + (i % 16)));
        },
        .mlx4, .mlx8 => {
            for (w, 0..) |*v, i| v.* = @as(u8, @intCast((i * 29 + 11) & 0xff));
            for (0..s.len / 2) |i| {
                std.mem.writeInt(u16, s[2 * i ..][0..2], bf(1.0 / 32.0), .little);
                std.mem.writeInt(u16, b[2 * i ..][0..2], bf(-0.125), .little);
            }
        },
    }
}

fn checkCase(a: std.mem.Allocator, b: *Storage, kernels: *const Projection.Kernels, p: wo.Params, w_offset: usize) !void {
    const sizes = try wo.validate(p);
    const rows: usize = @intCast(p.rows);
    const n: usize = @intCast(p.n);
    const k: usize = @intCast(p.k);

    const x_host = try a.alloc(u16, rows * k);
    defer a.free(x_host);
    for (0..rows) |r| {
        for (0..k) |i| {
            const v = @as(f32, @floatFromInt(@as(i32, @intCast((r * 7 + i * 3) % 15)) - 6)) / 8.0 + 0.125;
            x_host[r * k + i] = bf(v);
        }
    }
    const w_host = try a.alloc(u8, sizes.weight);
    defer a.free(w_host);
    const s_host = try a.alloc(u8, sizes.scales);
    defer a.free(s_host);
    const b_host = try a.alloc(u8, sizes.biases);
    defer a.free(b_host);
    fillFormat(p, w_host, s_host, b_host);

    const x_buf = try b.allocate(sizes.x);
    defer x_buf.deinit();
    @memcpy(x_buf.contents()[0..sizes.x], std.mem.sliceAsBytes(x_host));

    const w_buf = try b.allocate(sizes.weight + w_offset);
    defer w_buf.deinit();
    @memset(w_buf.contents()[0 .. sizes.weight + w_offset], 0xa5);
    @memcpy(w_buf.contents()[w_offset..][0..sizes.weight], w_host);

    // Mirror Qwen4 EXL3 placement: unquantized formats pass a 4-byte dummy buffer for scales/biases.
    const s_alloc = @max(sizes.scales, 4);
    const b_alloc = @max(sizes.biases, 4);
    const s_buf = try b.allocate(s_alloc);
    defer s_buf.deinit();
    @memset(s_buf.contents()[0..s_alloc], 0);
    if (sizes.scales > 0) @memcpy(s_buf.contents()[0..sizes.scales], s_host);

    const b_buf = try b.allocate(b_alloc);
    defer b_buf.deinit();
    @memset(b_buf.contents()[0..b_alloc], 0);
    if (sizes.biases > 0) @memcpy(b_buf.contents()[0..sizes.biases], b_host);

    const out_cells = rows * n;
    const out_buf = try b.allocate((out_cells + 4) * @sizeOf(u16));
    defer out_buf.deinit();
    const out_words = out_buf.slice(u16, out_cells + 4);
    @memset(out_words, guard);

    const cb = b.queue.commandBuffer();
    const enc = cb.compute(.serial);
    try kernels.encode(
        enc,
        p,
        .{ .buffer = x_buf, .len = sizes.x },
        .{ .buffer = w_buf, .offset = w_offset, .len = sizes.weight },
        .{ .buffer = s_buf, .len = s_alloc },
        .{ .buffer = b_buf, .len = b_alloc },
        .{ .buffer = out_buf, .len = sizes.out },
    );
    enc.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.WeightOnlyDeviceCommandFailed;

    var mismatches: usize = 0;
    var nans: usize = 0;
    var distinct_from_bf16: usize = 0;
    for (0..rows) |r| {
        for (0..n) |c| {
            const idx = r * n + c;
            const got = out_words[idx];
            const got_f = bfToF32(got);
            if (std.math.isNan(got_f)) nans += 1;
            const expected = referenceDot(x_host, w_host, s_host, b_host, p, r, c);
            var ref_f64: f64 = 0;
            for (0..k) |i| ref_f64 += @as(f64, bfToF32(x_host[r * k + i])) * @as(f64, decodeWeight(p, w_host, s_host, b_host, c, i));
            const expected_f64 = bf(@floatCast(ref_f64));
            if (p.format == .f16) {
                var bf16_misread: f64 = 0;
                for (0..k) |i| bf16_misread += @as(f64, bfToF32(x_host[r * k + i])) * @as(f64, bfToF32(readU16(w_host, c * k + i)));
                if (bf(@floatCast(bf16_misread)) != expected) distinct_from_bf16 += 1;
            }
            if (got != expected or @abs(@as(f64, got_f) - ref_f64) > @max(0.0625, @abs(ref_f64) * 0.015625)) {
                if (mismatches == 0) {
                    std.debug.print(
                        "FAIL weight_only Metal production format={s} rows={d} n={d} k={d} w_off={d} at (row={d},col={d}): got=0x{x:0>4} ({d:.6}) expected=0x{x:0>4} ({d:.6}) f64_bf16=0x{x:0>4} ({d:.6})\n",
                        .{ @tagName(p.format), rows, n, k, w_offset, r, c, got, got_f, expected, bfToF32(expected), expected_f64, ref_f64 },
                    );
                }
                mismatches += 1;
            }
        }
    }
    if (p.format == .f16 and distinct_from_bf16 != out_cells) return error.WeightOnlyF16NotDistinctFromBf16;
    if (mismatches != 0) {
        std.debug.print(
            "FAIL weight_only Metal production summary: format={s} rows={d} w_off={d} mismatches={d}/{d} nans={d}\n",
            .{ @tagName(p.format), rows, w_offset, mismatches, out_cells, nans },
        );
        return error.WeightOnlyDeviceMismatch;
    }
    for (out_words[out_cells..]) |tail| {
        if (tail != guard) return error.WeightOnlyDeviceGuardCorrupted;
    }
}

pub fn run(a: std.mem.Allocator, b: *Storage) !void {
    const text = try Projection.source(
        a,
        @embedFile("../../kernels/metal/core/weight_only.h"),
        @embedFile("../../kernels/metal/core/weight_only.metal"),
        false,
    );
    defer a.free(text);
    var kernels = try Projection.Kernels.load(b.device, text, false);
    defer kernels.deinit();

    var failed = false;
    // Stored FP16 weights: decode and prefill rows (partial and full 4-row tiles), aligned and unaligned.
    for ([_]c_int{ 1, 5, 16 }) |rows| {
        for ([_]usize{ 0, 1 }) |w_offset| {
            checkCase(a, b, &kernels, .{
                .rows = rows,
                .n = 19,
                .k = 136,
                .format = .f16,
                .group = 64,
                .scale_kind = .bf16,
            }, w_offset) catch |err| {
                if (err != error.WeightOnlyDeviceMismatch) return err;
                failed = true;
            };
        }
    }

    // Preserve existing behavior across all other weight-only formats for single-row decode and multi-row prefill.
    for ([_]wo.Format{ .bf16, .mlx4, .mlx8, .fp8, .nvfp4 }) |format| {
        for ([_]c_int{ 1, 5 }) |rows| {
            checkCase(a, b, &kernels, .{
                .rows = rows,
                .n = 19,
                .k = 128,
                .format = format,
                .group = 64,
                .scale_kind = .bf16,
                .global_scale = 0.5,
            }, 0) catch |err| {
                if (err != error.WeightOnlyDeviceMismatch) return err;
                failed = true;
            };
        }
    }
    if (failed) return error.WeightOnlyDeviceMismatch;
    std.debug.print("PASS Metal production weight-only projection: f16 (decode + prefill, aligned/unaligned, FP16!=BF16) and bf16/mlx4/mlx8/fp8/nvfp4 match reference\n", .{});
}
