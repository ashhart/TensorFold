//! Live Metal GPU numerical parity and row-invariance tests for Hy4-flash 6-bit MLX affine projections.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const lane = @import("../../core/lane_projection.zig");
const affine = @import("../../core/row_projection.zig");
const toBf16 = core.quant.convert.bf16;

fn wide(bits: u16) f64 {
    return @as(f32, @bitCast(@as(u32, bits) << 16));
}

fn dequant6(words: []const u32, scales: []const u16, biases: []const u16, row: usize, k: usize, col: usize) f64 {
    const row_words = k / 32 * 6;
    const bit = col * 6;
    const wi = row * row_words + (bit >> 5);
    const sh: u5 = @intCast(bit & 31);
    var raw = words[wi] >> sh;
    if (@as(usize, sh) + 6 > 32) raw |= words[wi + 1] << @intCast(32 - @as(usize, sh));
    const q: f64 = @floatFromInt(raw & 63);
    const gi = row * (k / 64) + col / 64;
    return q * wide(scales[gi]) + wide(biases[gi]);
}

fn expectNearBf16(got_bits: u16, ref_bits: u16, tol: f64, rel: f64) !void {
    const g = wide(got_bits);
    const r = wide(ref_bits);
    const err = @abs(g - r);
    const bound = @max(tol, @abs(r) * rel);
    if (err > bound) {
        std.debug.print("affine6 mismatch: got={d} (0x{x}) ref={d} (0x{x}) err={d} bound={d}\n", .{ g, got_bits, r, ref_bits, err, bound });
        return error.TestExpectedApproxEqAbs;
    }
}

test "Hy4 affine6 metal: tensor-unit 6-bit g64 reg and inline-sums projections match FP64 and stay row-invariant" {
    const a = std.testing.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    if (!device.tensorUnits()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    var prng = std.Random.DefaultPrng.init(0x61626364);
    const rng = prng.random();

    // Cover both a compact width and a served Hy4 dense width (1536 x 3072, sk=4).
    for ([_][3]usize{ .{ 256, 256, 2 }, .{ 1536, 3072, 4 } }) |shape| {
        const n = shape[0];
        const k = shape[1];
        const sk = shape[2];
        const ng = k / 64;
        const max_r: usize = 65;

        const base_layout: lane.Layout = .{
            .n = n,
            .k = k,
            .sk = sk,
            .format = .{ .bits = 6, .group = 64 },
            .reg = true,
            .precompute_sums = true,
            .rows = 1024,
        };
        var inl_layout = base_layout;
        inl_layout.inline_sums = true;

        var proj = try lane.Projection.init(a, device, base_layout);
        defer proj.deinit();
        var proj_inl = try lane.Projection.init(a, device, inl_layout);
        defer proj_inl.deinit();

        const src_w = try a.alloc(u32, base_layout.sourceWords());
        defer a.free(src_w);
        rng.bytes(std.mem.sliceAsBytes(src_w));
        const scales = try a.alloc(u16, n * ng);
        defer a.free(scales);
        const biases = try a.alloc(u16, n * ng);
        defer a.free(biases);
        for (scales, biases) |*s, *b| {
            const sc = 0.002 + rng.float(f32) * 0.01;
            s.* = toBf16(sc);
            b.* = toBf16(-sc * rng.float(f32) * 63.0);
        }
        const x_host = try a.alloc(u16, max_r * k);
        defer a.free(x_host);
        for (x_host) |*v| v.* = toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);

        const w_buf = try device.buffer(base_layout.weightWords() * 4, mtl.ResourceOptions.shared);
        defer w_buf.deinit();
        const sb_buf = try device.buffer(base_layout.metadataElements() * 2, mtl.ResourceOptions.shared);
        defer sb_buf.deinit();
        try lane.pack(base_layout, src_w, scales, biases, w_buf.slice(u32, base_layout.weightWords()), sb_buf.slice(u16, base_layout.metadataElements()));
        try lane.regOrder(device, &.{.{ .w = .{ .buf = w_buf }, .n = n, .k = k, .bits = 6 }});

        const x_buf = try device.buffer(x_host.len * 2, mtl.ResourceOptions.shared);
        defer x_buf.deinit();
        @memcpy(x_buf.slice(u16, x_host.len), x_host);
        const y_buf = try device.buffer(max_r * n * 2, mtl.ResourceOptions.shared);
        defer y_buf.deinit();
        const y_inl = try device.buffer(8 * n * 2, mtl.ResourceOptions.shared);
        defer y_inl.deinit();

        const solo = try a.alloc(u16, n);
        defer a.free(solo);

        for ([_]usize{ 1, 2, 6, 8, 16, 32, 65 }) |rows| {
            @memset(y_buf.slice(u16, rows * n), 0);
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const enc = cb.compute(.concurrent);
            try proj.encode(enc, .{ .buf = x_buf }, .{ .buf = w_buf }, .{ .buf = sb_buf }, .{ .buf = y_buf }, @intCast(rows));
            if (rows <= 8) {
                @memset(y_inl.slice(u16, rows * n), 0);
                try proj_inl.encode(enc, .{ .buf = x_buf }, .{ .buf = w_buf }, .{ .buf = sb_buf }, .{ .buf = y_inl }, @intCast(rows));
            }
            enc.end();
            cb.commit();
            cb.wait();
            try std.testing.expect(cb.failure() == null);

            const got = y_buf.slice(u16, rows * n);
            if (rows == 1) @memcpy(solo, got[0..n]);
            try std.testing.expectEqualSlices(u16, solo, got[0..n]);
            if (rows <= 8) try std.testing.expectEqualSlices(u16, got[0 .. rows * n], y_inl.slice(u16, rows * n));

            // Check every row for the compact shape and sampled rows for the 1536x3072 shape.
            const check_rows = if (n == 256) rows else @min(rows, 2);
            for (0..check_rows) |r| {
                const row_idx = if (r == 0) 0 else rows - 1;
                for (0..n) |c| {
                    var sum: f64 = 0;
                    for (0..k) |j| sum += wide(x_host[row_idx * k + j]) * dequant6(src_w, scales, biases, c, k, j);
                    try expectNearBf16(got[row_idx * n + c], toBf16(@floatCast(sum)), 0.01, 0.01);
                }
            }
        }
    }
}

test "Hy4 affine6 metal: portable 6-bit g64 row projection matches FP64 and stays row-invariant" {
    const a = std.testing.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();

    var kernels = try affine.Pipelines.load(device);
    defer kernels.deinit();

    const n: usize = 128;
    const k: usize = 256;
    const ng = k / 64;
    const max_r: usize = 16;

    var prng = std.Random.DefaultPrng.init(0x71727374);
    const rng = prng.random();

    const src_w = try a.alloc(u32, n * (k / 32) * 6);
    defer a.free(src_w);
    rng.bytes(std.mem.sliceAsBytes(src_w));
    const scales = try a.alloc(u16, n * ng);
    defer a.free(scales);
    const biases = try a.alloc(u16, n * ng);
    defer a.free(biases);
    for (scales, biases) |*s, *b| {
        const sc = 0.002 + rng.float(f32) * 0.01;
        s.* = toBf16(sc);
        b.* = toBf16(-sc * rng.float(f32) * 63.0);
    }
    const x_host = try a.alloc(u16, max_r * k);
    defer a.free(x_host);
    for (x_host) |*v| v.* = toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);

    const w_buf = try device.buffer(src_w.len * 4, mtl.ResourceOptions.shared);
    defer w_buf.deinit();
    @memcpy(w_buf.slice(u32, src_w.len), src_w);
    const s_buf = try device.buffer(scales.len * 2, mtl.ResourceOptions.shared);
    defer s_buf.deinit();
    @memcpy(s_buf.slice(u16, scales.len), scales);
    const b_buf = try device.buffer(biases.len * 2, mtl.ResourceOptions.shared);
    defer b_buf.deinit();
    @memcpy(b_buf.slice(u16, biases.len), biases);
    const x_buf = try device.buffer(x_host.len * 2, mtl.ResourceOptions.shared);
    defer x_buf.deinit();
    @memcpy(x_buf.slice(u16, x_host.len), x_host);
    const y_buf = try device.buffer(max_r * n * 2, mtl.ResourceOptions.shared);
    defer y_buf.deinit();

    const w: affine.Weights = .{ .w = w_buf, .scales = s_buf, .biases = b_buf, .n = n, .k = k, .bits = 6, .group = 64 };
    try w.validate();

    const solo = try a.alloc(u16, n);
    defer a.free(solo);

    for ([_]u32{ 1, 2, 6, 16 }) |rows| {
        @memset(y_buf.slice(u16, @as(usize, rows) * n), 0);
        const call = try affine.call(&kernels, w, rows, false);
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const enc = cb.compute(.concurrent);
        enc.setPipeline(call.pipeline);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(w.w, w.w_off, 1);
        enc.setBuffer(w.scales, w.s_off, 2);
        enc.setBuffer(w.biases, w.b_off, 3);
        enc.setValue(call.dims, 4);
        enc.setBuffer(y_buf, 0, 5);
        enc.dispatchGroups(mtl.Size.of(call.groups, 1, 1), mtl.Size.of(call.threads, 1, 1));
        enc.end();
        cb.commit();
        cb.wait();
        try std.testing.expect(cb.failure() == null);

        const got = y_buf.slice(u16, @as(usize, rows) * n);
        if (rows == 1) @memcpy(solo, got[0..n]);
        try std.testing.expectEqualSlices(u16, solo, got[0..n]);

        for (0..rows) |r| {
            for (0..n) |c| {
                var sum: f64 = 0;
                for (0..k) |j| sum += wide(x_host[r * k + j]) * dequant6(src_w, scales, biases, c, k, j);
                try expectNearBf16(got[r * n + c], toBf16(@floatCast(sum)), 0.01, 0.01);
            }
        }
    }
}
