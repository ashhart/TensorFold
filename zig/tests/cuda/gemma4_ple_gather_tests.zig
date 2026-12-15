//! The opt-in fused per-layer gather on CUDA: bit-equal to tf_gemma4_ple_rows over gathered rows and to the contract.
const std = @import("std");
const cuda = @import("cuda");
const g4 = @import("gemma4_cuda");
const contract = @import("core").gemma4_ple_gather;
const check = @import("check.zig");

const vocab = 64;

fn stored(d: contract.Dtype, v: f32) u16 {
    return switch (d) {
        .bf16 => @intCast(@as(u32, @bitCast(contract.round(v))) >> 16),
        .f16 => @bitCast(@as(f16, @floatCast(v))),
    };
}

fn upload(gpu: check.Gpu, bytes: []const u8) !cuda.DeviceBuffer {
    return cuda.DeviceBuffer.fromHost(gpu.d, bytes);
}

/// One launch of `rows` rows over layout `l`: the fused kernel against the contract and, for BF16, the rows kernel.
fn draw(gpu: check.Gpu, s: cuda.Stream, k: *const g4.ple_gather.PleGather, rows_k: *const g4.ple.PleRows, r: std.Random, l: contract.Layout, rows: usize, bad: ?usize) !void {
    const gpa = gpu.gpa;
    const n = rows * l.count * contract.width;
    const p = try gpa.alloc(u16, n);
    defer gpa.free(p);
    const table = try gpa.alloc(u16, @intCast(l.vocab * l.stride));
    defer gpa.free(table);
    const ids = try gpa.alloc(u32, rows);
    defer gpa.free(ids);
    const want = try gpa.alloc(u16, n);
    defer gpa.free(want);
    var w: [contract.width]u16 = undefined;
    for (p) |*v| v.* = stored(.bf16, r.floatNorm(f32) * 4);
    for (table) |*v| v.* = stored(l.dtype, r.floatNorm(f32) * 0.05);
    for (&w) |*v| v.* = stored(.bf16, 1 + 0.5 * r.floatNorm(f32));
    for (ids, 0..) |*id, i| id.* = if (i == 0) l.vocab - 1 else r.uintLessThan(u32, l.vocab);
    const c = contract.scalars(l.variant);
    try contract.unfused(gpa, l, ids, p, table, &w, want, c);
    if (bad) |row| ids[row] = l.vocab;
    var di = try upload(gpu, std.mem.sliceAsBytes(ids));
    defer di.free();
    var dp = try upload(gpu, std.mem.sliceAsBytes(p));
    defer dp.free();
    var dt = try upload(gpu, std.mem.sliceAsBytes(table));
    defer dt.free();
    var dw = try upload(gpu, std.mem.sliceAsBytes(&w));
    defer dw.free();
    const sentinel = try gpa.alloc(u16, n);
    defer gpa.free(sentinel);
    @memset(sentinel, 0xbeef);
    var out = try upload(gpu, std.mem.sliceAsBytes(sentinel));
    defer out.free();
    var fault = try upload(gpu, std.mem.asBytes(&@as(u32, 0)));
    defer fault.free();
    try k.run(s, .{ .ids = di.ptr, .p = dp.ptr, .table = dt.ptr, .w = dw.ptr, .out = out.ptr, .fault = fault.ptr, .table_bytes = table.len * 2 }, l, rows, c);
    try s.synchronize();
    const got = try gpa.alloc(u16, n);
    defer gpa.free(got);
    try out.download(0, std.mem.sliceAsBytes(got));
    var word: u32 = undefined;
    try fault.download(0, std.mem.asBytes(&word));
    const span = l.count * contract.width;
    if (bad) |row| {
        try check.expect(word == 1, "gemma4 ple gather: id past the table left fault {d}", .{word});
        for (got[row * span ..][0..span], 0..) |v, j| {
            try check.expect(v == 0xbeef, "gemma4 ple gather: bad row {d} elem {d} wrote 0x{x} instead of keeping sentinel", .{ row, j, v });
        }
        @memcpy(got[row * span ..][0..span], want[row * span ..][0..span]);
    } else try check.expect(word == 0, "gemma4 ple gather: fault {d} on good ids", .{word});
    try check.expect(std.mem.eql(u16, want, got), "gemma4 ple gather {s} {s} rows={d} first={d} count={d}: fused differs from the contract", .{ @tagName(l.variant), @tagName(l.dtype), rows, l.first, l.count });
    if (l.dtype != .bf16 or bad != null) return;
    const copies = try gpa.alloc(u16, n); // the unfused device path: rows copied out, then tf_gemma4_ple_rows
    defer gpa.free(copies);
    for (ids, 0..) |id, i| @memcpy(copies[i * span ..][0..span], table[@intCast(id * l.stride + l.first * contract.width)..][0..span]);
    var dc = try upload(gpu, std.mem.sliceAsBytes(copies));
    defer dc.free();
    try rows_k.run(s, dp.ptr, dc.ptr, dw.ptr, out.ptr, rows, l.count, .{ .scale = c.scale, .token = c.token, .mix = c.mix, .eps = c.eps });
    try s.synchronize();
    try out.download(0, std.mem.sliceAsBytes(want));
    try check.expect(std.mem.eql(u16, want, got), "gemma4 ple gather rows={d}: fused differs from tf_gemma4_ple_rows over copied rows", .{rows});
}

pub fn run(gpu: check.Gpu) !void {
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var k = try g4.ple_gather.PleGather.load(gpu.d);
    defer k.unload();
    var rows_k = try g4.ple.PleRows.load(gpu.d);
    defer rows_k.unload();
    var prng = std.Random.DefaultPrng.init(7623);
    var launches: usize = 0;
    for ([_]contract.Variant{ .e2b, .e4b }) |v| for ([_]contract.Dtype{ .bf16, .f16 }) |dt| {
        const layers = contract.geometry(v).layers;
        for ([_][2]u32{ .{ 0, layers }, .{ layers - 3, 3 }, .{ 5, 1 } }, [_]u64{ 0, 8, 64 }) |slice, pad| for (1..17) |rows| {
            const l: contract.Layout = .{ .variant = v, .dtype = dt, .vocab = vocab, .stride = layers * contract.width + pad, .first = slice[0], .count = slice[1] };
            try draw(gpu, s, &k, &rows_k, prng.random(), l, rows, null);
            launches += 1;
        };
        try draw(gpu, s, &k, &rows_k, prng.random(), .{ .variant = v, .dtype = dt, .vocab = vocab, .stride = layers * contract.width, .first = 0, .count = layers }, 5, 3);
    };
    check.pass("gemma4 ple gather: {d} launches, E2B/E4B BF16/FP16, 1-16 rows, three slices bit-equal; a bad id faults", .{launches});
}
