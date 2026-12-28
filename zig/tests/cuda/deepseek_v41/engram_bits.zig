//! Compare the packed projection with the serving kernel on both halves of a real F16 engram.wkv.
const std = @import("std");
const cuda = @import("cuda");
const dsv41 = @import("dsv41_kernels");
const check = @import("../check.zig");
const x8 = @import("engram_x8.zig");
const Buf = cuda.DeviceBuffer;
// W1 saved 0.848 ms/round downstream, but mixed traffic diverged. Compare the current serving accumulation order.
const K = 6144;
const N = 12800;

fn bf16(x: f32) u16 { // round to nearest, ties to even; a NaN gives the one torch writes (the sum below would overflow)
    if (std.math.isNan(x)) return 0x7fc0;
    const b: u32 = @bitCast(x);
    return @intCast((b + 0x7fff + ((b >> 16) & 1)) >> 16);
}

fn half(gpu: check.Gpu, shard: []const u8, offset: u64, h: []u16) !void {
    const f = try std.Io.Dir.cwd().openFile(gpu.io, shard, .{});
    defer f.close(gpu.io);
    if (try f.readPositionalAll(gpu.io, std.mem.sliceAsBytes(h), offset) != 2 * N * K) return error.ShortRead;
    const table = try gpu.gpa.alloc(u16, 1 << 16);
    defer gpu.gpa.free(table);
    const kept = try gpu.gpa.alloc(bool, 1 << 16);
    defer gpu.gpa.free(kept);
    for (table, kept, 0..) |*t, *ok, i| {
        const v: f32 = @as(f16, @bitCast(@as(u16, @intCast(i))));
        t.* = bf16(v);
        ok.* = !std.math.isNan(v) and @as(u32, t.*) << 16 == @as(u32, @bitCast(v));
    }
    var lost: usize = 0;
    for (h) |*v| {
        lost += @intFromBool(!kept[v.*]);
        v.* = table[v.*];
    }
    try check.expect(lost == 0, "{d} F16 values change when served as BF16", .{lost});
}

pub fn run(gpu: check.Gpu, kernels: *const dsv41.Kernels, shard: []const u8, offset: []const u8, path: []const u8, dtype: []const u8) !void {
    const f16_ref = std.mem.eql(u8, dtype, "f16");
    if (!f16_ref and !std.mem.eql(u8, dtype, "bf16")) return error.UnknownWeightType;
    const at = try std.fmt.parseInt(u64, offset, 10);
    const image = try std.Io.Dir.cwd().readFileAllocOptions(gpu.io, path, gpu.gpa, .limited(1 << 26), .@"8", null);
    defer gpu.gpa.free(image);
    var module = try cuda.Module.load(gpu.d, image);
    defer module.unload();
    const f = try x8.Functions.resolve(module);
    for (0..2) |rank| try one(gpu, kernels, f, shard, try std.math.add(u64, at, rank * 2 * N * K), rank, f16_ref);
}

fn one(gpu: check.Gpu, kernels: *const dsv41.Kernels, f: x8.Functions, shard: []const u8, offset: u64, rank: usize, f16_ref: bool) !void {
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    const h = try gpu.gpa.alloc(u16, N * K);
    defer gpu.gpa.free(h);
    try half(gpu, shard, offset, h);
    var w = try Buf.fromHost(gpu.d, std.mem.sliceAsBytes(h));
    defer w.free();
    var codes = try Buf.alloc(gpu.d, x8.Twin.bytes(N, K));
    defer codes.free();
    const twin = try x8.pack(gpu.d, f, s, w.ptr, N, K, codes.ptr);
    // Packing must reject a BF16 value with five significant bits even when every neighboring value fits.
    const spoiled: u16 = 0x3f88;
    try w.upload(0, std.mem.asBytes(&spoiled));
    if (x8.pack(gpu.d, f, s, w.ptr, N, K, codes.ptr)) |_| return error.AcceptedInexactWeight else |err| if (err != error.EngramX8NotExact) return err;
    try w.upload(0, std.mem.asBytes(&h[0]));
    _ = try x8.pack(gpu.d, f, s, w.ptr, N, K, codes.ptr);
    if (f16_ref) {
        for (h) |*v| {
            const value: f32 = @bitCast(@as(u32, v.*) << 16);
            v.* = @bitCast(@as(f16, @floatCast(value)));
        }
        try w.upload(0, std.mem.sliceAsBytes(h));
    }
    const hx = try gpu.gpa.alloc(u16, x8.rows_max * K);
    defer gpu.gpa.free(hx);
    var ref = try Buf.alloc(gpu.d, (x8.rows_max + 1) * N * 2);
    defer ref.free();
    var out = try Buf.alloc(gpu.d, ref.len);
    defer out.free();
    var state: u64 = 0x9e3779b97f4a7c15;
    for (0..2) |input| {
        for (hx) |*v| v.* = x8.probe(&state);
        var x = try Buf.fromHost(gpu.d, std.mem.sliceAsBytes(hx));
        defer x.free();
        for (x8.rows_min..x8.rows_max + 1) |m| {
            try ref.fill32(0x7fc17fc1, s.handle);
            try out.fill32(0x7fc17fc1, s.handle);
            try kernels.others(s).plainLinear(x.ptr, w.ptr, ref.ptr, m, N, K, K, N, f16_ref);
            try twin.run(s, x.ptr, out.ptr, m, K, N);
            try s.synchronize();
            const want = try check.download(gpu, ref);
            defer gpu.gpa.free(want);
            const got = try check.download(gpu, out);
            defer gpu.gpa.free(got);
            for (std.mem.bytesAsSlice(u16, want), 0..) |v, i| {
                if (i < m * N and v & 0x7f80 == 0x7f80) return error.NonfiniteReference;
                if (i >= m * N and v != 0x7fc1) return error.ReferenceOverrun;
            }
            var label: [96]u8 = undefined;
            try check.sameBytes(try std.fmt.bufPrint(&label, "engram half {d}, input {d}, {d} rows", .{ rank, input, m }), got, want);
        }
    }
}
