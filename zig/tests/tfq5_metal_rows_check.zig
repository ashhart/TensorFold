//! Metal TFQ5 rows-parity: under TF_TFQ5_SHAPE_SPLIT=1's split, row 0 is bit-identical at rows 1 through 8.
const std = @import("std");
const mtl = @import("metal");
const fmt = @import("tfq3_format");
const tf5 = fmt.tfq5;
const m5 = @import("exlr8_metal").tfq5;

fn uploadBytes(device: mtl.Device, raw: []const u8) !mtl.Buffer {
    const b = try device.buffer(@max(raw.len, 16), mtl.ResourceOptions.shared);
    if (raw.len > 0) @memcpy(b.contents()[0..raw.len], raw);
    return b;
}

fn allocZeros(device: mtl.Device, len: usize) !mtl.Buffer {
    const b = try device.buffer(@max(len, 16), mtl.ResourceOptions.shared);
    @memset(b.contents()[0..b.length()], 0);
    return b;
}

fn submit(cb: mtl.CommandBuffer) !f64 {
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.debug.print("GPU failure: {s}\n", .{msg});
        return error.GpuFailure;
    }
    return cb.gpuSeconds();
}

fn median(vals: []f64) f64 {
    std.mem.sort(f64, vals, {}, std.sort.asc(f64));
    return vals[vals.len / 2];
}

pub fn checkRowsParity(
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    pipes: *const m5.Pipelines,
    lut_buf: mtl.Buffer,
) !void {
    const n: u32 = 4096;
    const k: u32 = 512;
    const rate_x2: u32 = 8;
    const rows: u32 = 8;
    const ldo: u32 = n;
    var prng = std.Random.DefaultPrng.init(0x5257_5350);
    const rng = prng.random();
    const nw: usize = @intCast(try tf5.tensorU32Words(n, k, rate_x2));
    const ns: usize = @intCast(tf5.matScales(n, k));
    const words = try gpa.alloc(u32, nw);
    defer gpa.free(words);
    for (words) |*w| w.* = rng.int(u32);
    const scales = try gpa.alloc(u16, ns);
    defer gpa.free(scales);
    for (scales) |*s| s.* = @bitCast(@as(f16, @floatCast(0.04 + rng.float(f32) * 0.16)));
    const su = try gpa.alloc(u16, k);
    defer gpa.free(su);
    for (su) |*s| s.* = @bitCast(@as(f16, @floatCast(0.5 + rng.float(f32) * 1.0)));
    const sv = try gpa.alloc(u16, n);
    defer gpa.free(sv);
    for (sv) |*s| s.* = @bitCast(@as(f16, @floatCast(0.5 + rng.float(f32) * 1.0)));
    const x_f32 = try gpa.alloc(f32, @as(usize, rows) * @as(usize, k));
    defer gpa.free(x_f32);
    for (x_f32) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 1.25;

    const bw = try uploadBytes(device, std.mem.sliceAsBytes(words));
    defer bw.deinit();
    const bs = try uploadBytes(device, std.mem.sliceAsBytes(scales));
    defer bs.deinit();
    const bsu = try uploadBytes(device, std.mem.sliceAsBytes(su));
    defer bsu.deinit();
    const bsv = try uploadBytes(device, std.mem.sliceAsBytes(sv));
    defer bsv.deinit();
    const bx = try uploadBytes(device, std.mem.sliceAsBytes(x_f32));
    defer bx.deinit();
    const bpart = try allocZeros(device, 8 * @as(usize, rows) * @as(usize, n) * 4);
    defer bpart.deinit();
    const by = try allocZeros(device, @as(usize, rows) * @as(usize, ldo) * 4);
    defer by.deinit();
    const w: m5.Weight = .{
        .words = .{ .buf = bw },
        .scales = .{ .buf = bs },
        .lut_fp16 = .{ .buf = lut_buf },
        .su = .{ .buf = bsu },
        .sv = .{ .buf = bsv },
        .n = n,
        .k = k,
        .rate_x2 = rate_x2,
    };
    const shape_split = m5.pickSplitK(n, k); // what TF_TFQ5_SHAPE_SPLIT=1 picks at every row count
    std.debug.print("rows-parity split_k={d} for all rows\n", .{shape_split});
    const solo = try gpa.alloc(u32, n);
    defer gpa.free(solo);
    const got = try gpa.alloc(u32, n);
    defer gpa.free(got);
    {
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        try m5.encodeDecode(pipes, e, w, .{ .buf = bx }, .{ .buf = by }, .{ .buf = bpart }, 1, k, ldo, shape_split, true, true);
        e.end();
        _ = try submit(cb);
    }
    @memcpy(solo, @as([*]const u32, @ptrCast(@alignCast(by.contents())))[0..n]);
    var bad = false;
    for ([_]u32{ 2, 3, 4, 5, 6, 7, 8 }) |r| {
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        try m5.encodeDecode(pipes, e, w, .{ .buf = bx }, .{ .buf = by }, .{ .buf = bpart }, r, k, ldo, shape_split, true, true);
        e.end();
        _ = try submit(cb);
        @memcpy(got, @as([*]const u32, @ptrCast(@alignCast(by.contents())))[0..n]);
        var diffs: usize = 0;
        var first: usize = n;
        for (solo, got, 0..) |a, b, i| {
            if (a != b) {
                diffs += 1;
                if (first == n) first = i;
            }
        }
        std.debug.print("rows-parity: r={d} vs solo r=1: {d}/{d} words differ", .{ r, diffs, n });
        if (diffs > 0) {
            std.debug.print(" (first at {d}: {x:0>8} vs {x:0>8})", .{ first, solo[first], got[first] });
            bad = true;
        }
        std.debug.print("\n", .{});
    }
    if (bad) return error.RowsParityMismatch;
    var ts: [16]f64 = undefined;
    for ([_]u32{ 1, 4, 8 }) |r| {
        for (0..3) |_| {
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            try m5.encodeDecode(
                pipes,
                e,
                w,
                .{ .buf = bx },
                .{ .buf = by },
                .{ .buf = bpart },
                r,
                k,
                ldo,
                0,
                true,
                true,
            );
            e.end();
            _ = try submit(cb);
        }
        for (0..16) |it| {
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            try m5.encodeDecode(
                pipes,
                e,
                w,
                .{ .buf = bx },
                .{ .buf = by },
                .{ .buf = bpart },
                r,
                k,
                ldo,
                0,
                true,
                true,
            );
            e.end();
            ts[it] = try submit(cb);
        }
        std.debug.print(
            "rows-parity bench: rows={d} decode={d:.1}us median\n",
            .{ r, median(&ts) * 1e6 },
        );
    }
}
