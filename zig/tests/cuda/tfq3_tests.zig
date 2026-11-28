//! CUDA TFQ3: every served decode window and prefill width equals the same rows launched one at a time.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const data = @import("tfq3_test_data.zig");
const fmt = cuda.tfq3_format;
const tf = cuda.tfq3;
const Gpu = check.Gpu;

pub fn run(gpu: Gpu) !void {
    var stream = try cuda.Stream.init(gpu.d, false);
    defer stream.deinit();
    var kernels = try tf.Kernels.load(gpu.d);
    defer kernels.unload();
    try kernels.reserve(512 * 5120, 64 * 34816 * 8, 512 * 2 * 128);
    try @import("tfq3_rounding_tests.zig").run(gpu, &kernels, stream);
    try @import("tfq3_sign_tests.zig").run(gpu, &kernels, stream);
    const table_bytes = data.tables();
    try fmt.validateTables(&table_bytes);
    var tables = try cuda.DeviceBuffer.fromHost(gpu.d, &table_bytes);
    defer tables.free();
    for ([_]struct { n: u32, k: u32 }{
        .{ .n = 128, .k = 128 },  .{ .n = 128, .k = 1024 },
        .{ .n = 128, .k = 5120 }, .{ .n = 34944, .k = 128 },
    }) |shape| {
        for ([_]u8{ 3, 4, 5 }) |bits| {
            try dense(gpu, &kernels, stream, tables.ptr, shape.n, shape.k, bits);
        }
    }
    try @import("tfq3_moe_tests.zig").run(gpu, &kernels, stream, tables.ptr);
    try @import("tfq3_moe_mma_tests.zig").run(gpu, &kernels, stream, tables.ptr);
    try @import("tfq3_groups_tests.zig").run(gpu, &kernels, stream, tables.ptr);
    try @import("tfq4_tests.zig").run(gpu, &kernels, stream, tables.ptr);
    try rowTpCheck(gpu, &kernels, stream, tables.ptr);
    // Last: it grows the scratch, which would change the chunk widths the checks above name.
    try @import("tfq3_prompt_tests.zig").run(gpu, &kernels, stream);
    check.pass("CUDA TFQ3 contract: dense 3/4/5-bit, BF16/FP32, split-K/fused/BM64, Row-TP 2/4, mixed MoE, widths 1..512 and chunked 513/1024/1536/4218; five byte-identical repeats", .{});
}

fn rowTpCheck(gpu: Gpu, kernels: *tf.Kernels, stream: cuda.Stream, tables: u64) !void {
    const a = gpu.gpa;
    const tp = fmt.tfq_tp;
    const n: u32 = 256;
    const k: u32 = 512;
    const rows: usize = 17;
    const x = try data.inputs(a, k);
    defer a.free(x);
    var dx = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(x[0 .. rows * k]));
    defer dx.free();

    for ([_]u8{ 3, 4, 5 }) |bits| {
        const words = try data.words(a, @intCast(fmt.tensorWords(n, k, bits)));
        defer a.free(words);
        const scales = try data.scales(a, @intCast(fmt.tensorScales(n, k)));
        defer a.free(scales);
        var dw = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(words));
        defer dw.free();
        var ds = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(scales));
        defer ds.free();
        const w_full: tf.DenseWeight = .{ .words = dw.ptr, .scales = ds.ptr, .tables = tables, .n = n, .k = k, .bits = bits };
        var dy_full = try cuda.DeviceBuffer.alloc(gpu.d, rows * n * 4);
        defer dy_full.free();
        try kernels.dense(stream, w_full, dx.ptr, k, dy_full.ptr, n, rows, true);
        try stream.synchronize();
        const y_full = try a.alloc(f32, rows * n);
        defer a.free(y_full);
        try dy_full.download(0, std.mem.sliceAsBytes(y_full));

        for ([_]u32{ 2, 4 }) |world| {
            const y_sum = try a.alloc(f32, rows * n);
            defer a.free(y_sum);
            @memset(y_sum, 0);
            for (0..world) |rk| {
                const range = try tp.computeEvenRange(k, world, @intCast(rk));
                var sh = try tp.sliceTfq3Row(a, words, scales, n, k, bits, range);
                defer sh.deinit(a);
                var dwr = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(sh.words));
                defer dwr.free();
                var dsr = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(sh.scales));
                defer dsr.free();
                const wr: tf.DenseWeight = .{
                    .words = dwr.ptr,
                    .scales = dsr.ptr,
                    .tables = tables,
                    .n = n,
                    .k = range.count,
                    .bits = bits,
                    .k_sign_off = range.start,
                    .bc_lead = sh.bc_lead,
                };
                var dyr = try cuda.DeviceBuffer.alloc(gpu.d, rows * n * 4);
                defer dyr.free();
                try kernels.dense(stream, wr, dx.ptr + @as(u64, range.start) * 2, k, dyr.ptr, n, rows, true);
                try stream.synchronize();
                const yr = try a.alloc(f32, rows * n);
                defer a.free(yr);
                try dyr.download(0, std.mem.sliceAsBytes(yr));
                for (0..rows * n) |i| y_sum[i] += yr[i];
            }
            var dot: f64 = 0;
            var na: f64 = 0;
            var nb: f64 = 0;
            for (0..rows * n) |i| {
                const av: f64 = y_full[i];
                const bv: f64 = y_sum[i];
                dot += av * bv;
                na += av * av;
                nb += bv * bv;
            }
            const cos = dot / @sqrt(na * nb);
            try check.expect(cos >= 0.999999, "TFQ3 Row-TP {d}b world={d} cos={d:.7}", .{ bits, world, cos });
        }
    }

    const p_in = [_]i32{ 0, 1, 2, 3, 4, 5, 6, 7 };
    var dp_in = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(&p_in));
    defer dp_in.free();
    var dp_out = try cuda.DeviceBuffer.alloc(gpu.d, p_in.len * 4);
    defer dp_out.free();
    try cuda.tfq3_tp.remapOwnPicks(kernels, stream, dp_in.ptr, dp_out.ptr, p_in.len, 2, 2);
    try stream.synchronize();
    var p_out: [8]i32 = undefined;
    try dp_out.download(0, std.mem.sliceAsBytes(&p_out));
    try check.expect(std.mem.eql(i32, &p_out, &[_]i32{ -1, -1, 0, 1, -1, -1, -1, -1 }), "TFQ3 own_picks mismatch", .{});
    check.pass("TFQ3 Row-TP (3/4/5-bit, TP=2/4, rows=17) + own_picks GPU parity PASSED", .{});
}

fn dense(gpu: Gpu, kernels: *tf.Kernels, stream: cuda.Stream, tables: u64, n: u32, k: u32, bits: u8) !void {
    const a = gpu.gpa;
    const words = try data.words(a, @intCast(fmt.tensorWords(n, k, bits)));
    defer a.free(words);
    const scales = try data.scales(a, @intCast(fmt.tensorScales(n, k)));
    defer a.free(scales);
    const x = try data.inputs(a, k);
    defer a.free(x);
    var dw = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(words));
    defer dw.free();
    var ds = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(scales));
    defer ds.free();
    var dx = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(x));
    defer dx.free();
    const w: tf.DenseWeight = .{ .words = dw.ptr, .scales = ds.ptr, .tables = tables, .n = n, .k = k, .bits = bits, .row_off = 128, .sr_split = 256 };
    for ([_]bool{ false, true }) |f32_out| {
        const elem: usize = if (f32_out) 4 else 2;
        const stride = n + 128;
        var serial = try cuda.DeviceBuffer.alloc(gpu.d, data.max_rows * stride * elem);
        defer serial.free();
        var batch = try cuda.DeviceBuffer.alloc(gpu.d, serial.len);
        defer batch.free();
        try serial.fill8(0x5a, stream.handle);
        for (0..data.max_rows) |row| {
            try kernels.dense(stream, w, dx.ptr + row * k * 2, k, serial.ptr + row * stride * elem, stride, 1, f32_out);
        }
        try stream.synchronize();
        const want = try check.download(gpu, serial);
        defer a.free(want);
        var nonzero = false;
        for (0..n) |col| {
            if (f32_out) {
                const v: f32 = @bitCast(std.mem.readInt(u32, want[col * 4 ..][0..4], .little));
                try check.expect(std.math.isFinite(v), "TFQ3 serial nonfinite", .{});
                nonzero = nonzero or v != 0;
            } else {
                const b = std.mem.readInt(u16, want[col * 2 ..][0..2], .little);
                try check.expect(b & 0x7f80 != 0x7f80, "TFQ3 serial nonfinite", .{});
                nonzero = nonzero or b & 0x7fff != 0;
            }
        }
        try check.expect(nonzero, "TFQ3 nonzero control: fixture collapsed to zero", .{});
        for (data.widths) |rows| {
            const used = rows * stride * elem;
            for (0..5) |_| {
                try batch.fill8(0x5a, stream.handle);
                try kernels.dense(stream, w, dx.ptr, k, batch.ptr, stride, rows, f32_out);
                try stream.synchronize();
                const got = try a.alloc(u8, used);
                defer a.free(got);
                try batch.download(0, got);
                try check.sameBytes("TFQ3 dense serial/window/padding", got, want[0..used]);
            }
        }
        const changed = try a.dupe(u8, want[0 .. stride * elem]);
        defer a.free(changed);
        changed[0] ^= 1;
        try check.expect(!std.mem.eql(u8, changed, want[0..changed.len]), "TFQ3 byte-comparison planted control", .{});
    }
    check.pass("TFQ3 dense {d}-bit [{d},{d}]: 516 widths, BF16/FP32, padding and repeats equal serial", .{ bits, n, k });
}
