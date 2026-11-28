//! TFQ3 grouped experts: every pass's bytes equal the per-pair kernels', with 8- or 16-row items and split passes.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const data = @import("tfq3_test_data.zig");
const fmt = cuda.tfq3_format;
const tf = cuda.tfq3;
const groups = cuda.tfq3_groups;

const experts: u32 = 3;
const top_k: u32 = 2;
const stride: u32 = 3; // two routed picks and one skipped slot a row
const dims: u32 = 384; // three k slices a pass, so both slice buffers are reused
const inter: u32 = 384;
const row_values = stride * dims; // outputs a row, the skipped slot's included
const blocks = dims / 128 * (inter / 128); // scales a matrix
const act_rows = 600; // rows of activations, so the widest passes split

pub fn run(gpu: check.Gpu, kernels: *tf.Kernels, stream: cuda.Stream, tables: u64) !void {
    const a = gpu.gpa;
    var metas: [experts]fmt.TfpwExpertMeta = undefined;
    var wc: u64 = 0;
    for (&metas, 0..) |*m, i| {
        const bits: u32 = @intCast(i + 3);
        const up = fmt.tensorWords(inter, dims, bits);
        m.* = std.mem.zeroes(fmt.TfpwExpertMeta);
        m.b_bits = bits;
        m.gate_word_off = wc;
        m.up_word_off = wc + up;
        m.down_word_off = wc + 2 * up;
        m.gate_sc_off = @intCast(i * 3 * blocks);
        m.up_sc_off = @intCast((i * 3 + 1) * blocks);
        m.down_sc_off = @intCast((i * 3 + 2) * blocks);
        wc += 2 * up + fmt.tensorWords(dims, inter, bits);
    }
    const words = try data.words(a, @intCast(wc));
    defer a.free(words);
    const scales = try data.scales(a, 3 * experts * blocks);
    defer a.free(scales);
    const x = try data.inputs(a, dims);
    defer a.free(x);
    const picks = try a.alloc(i32, data.max_rows * stride);
    defer a.free(picks);
    // two picks a row, skewed toward expert 0, some of them -1, then a slot past the experts
    for (picks, 0..) |*p, i| {
        const row = i / stride;
        p.* = switch (i % stride) {
            0 => 0,
            1 => if (row % 7 == 3) -1 else @intCast(1 + row % 5 / 4),
            else => experts,
        };
    }
    var dw = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(words));
    defer dw.free();
    var ds = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(scales));
    defer ds.free();
    var dm = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.asBytes(&metas));
    defer dm.free();
    var dx = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(x));
    defer dx.free();
    var dp = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(picks));
    defer dp.free();

    var mod = try cuda.Module.load(gpu.d, cuda.kernels.experts);
    defer mod.unload();
    const router = try cuda.grouped.Router.resolve(mod);
    const pairs = data.max_rows * stride;
    const items = groups.planItems(pairs, experts);
    const sizes = [_]usize{ pairs * 4, items * 12, 8, pairs * 4, (pairs + 1023) / 1024 * experts * 4 };
    var scratch: [sizes.len]cuda.DeviceBuffer = undefined;
    var held: usize = 0;
    defer for (scratch[0..held]) |*b| b.free();
    for (&scratch, sizes) |*b, n| {
        b.* = try cuda.DeviceBuffer.alloc(gpu.d, n);
        held += 1;
    }
    const plan: cuda.grouped.Plan = .{ .members = scratch[0].ptr, .items = scratch[1].ptr, .counts = scratch[2].ptr, .rank = scratch[3].ptr, .hist = scratch[4].ptr };
    const act_elems = act_rows * top_k * inter;
    var act = try cuda.DeviceBuffer.alloc(gpu.d, act_elems * 2);
    defer act.free();
    const layer: tf.MoeLayer = .{ .weights = dw.ptr, .scales = ds.ptr, .metas = dm.ptr, .tables = tables, .experts = experts, .dims = dims, .inter = inter };
    const grouped = try groups.Experts.resolve(kernels);
    for ([_]u32{ 0, 1, 2 }) |mode| for ([_]bool{ false, true }) |f32_out| {
        const elem: usize = if (f32_out) 4 else 2;
        const row_bytes: usize = row_values * elem;
        var pair = try cuda.DeviceBuffer.alloc(gpu.d, data.max_rows * row_bytes);
        defer pair.free();
        var batch = try cuda.DeviceBuffer.alloc(gpu.d, pair.len);
        defer batch.free();
        try pair.fill8(0x5a, stream.handle);
        try kernels.moe(stream, layer, dx.ptr, dims, dp.ptr, stride, pair.ptr, stride, data.max_rows, top_k, 10, mode, f32_out);
        try stream.synchronize();
        const want = try check.download(gpu, pair);
        defer a.free(want);
        const pass: groups.Pass = .{ .x = dx.ptr, .x_stride = dims, .picks = dp.ptr, .pick_stride = stride, .act = act.ptr, .act_elems = act_elems, .ey = batch.ptr, .out_slot_stride = stride, .rows = 1, .top_k = top_k, .lim = 10, .act_mode = mode, .out_f32 = f32_out };
        for (data.widths) |rows| for (0..5) |_| {
            try batch.fill8(0x5a, stream.handle);
            var p = pass;
            p.rows = rows;
            try grouped.run(kernels, stream, router, plan, layer, p);
            try stream.synchronize();
            const got = try a.alloc(u8, rows * row_bytes);
            defer a.free(got);
            try batch.download(0, got);
            try check.sameBytes("TFQ3 grouped MoE against the per-pair kernels, skipped slot untouched", got, want[0..got.len]);
        };
    };
    check.pass("TFQ3 grouped MoE: 516 widths, three activation modes and both output types equal the per-pair kernels' bytes at five repeats", .{});
}
