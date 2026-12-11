//! The served DFlash2 CUDA wrapper against the host oracle, with exact words, repeats and buffer guards.
const std = @import("std");
const C = @import("cuda");
const F = @import("qwen4").family;
const check = @import("check.zig");
const Rig = @import("contract_rig.zig").Rig;
const hk = F.metal_dflash2_kernels.host;
const B = F.cuda_storage.Backend(C);
const K = F.cuda_dflash2_kernels.Kernels(C);
const T = F.arena.Arena(B).Tensor;
const Host = struct {
    pub const Buffer = []u8;
    pub fn read(_: *@This(), b: Buffer, off: usize, out: []u8) !void {
        @memcpy(out, b[off..][0..out.len]);
    }
    pub fn write(_: *@This(), b: Buffer, off: usize, in: []const u8) !void {
        @memcpy(b[off..][0..in.len], in);
    }
};
const HT = F.arena.Arena(Host).Tensor;
fn host(words: []u16, rows: usize, width: usize) HT {
    return .{ .buffer = std.mem.sliceAsBytes(words), .offset = 0, .rows = rows, .width = width, .kind = .bf16 };
}
fn device(gpu: check.Gpu, ptr: u64, rows: usize, width: usize) T {
    return .{ .buffer = .{ .d = gpu.d, .ptr = ptr, .len = rows * width * 2, .borrowed = true }, .offset = 0, .rows = rows, .width = width, .kind = .bf16 };
}
pub fn run(gpu: check.Gpu) !void {
    if (!C.kernels.available) return error.BuiltWithoutKernels;
    return execute(gpu);
}
pub fn execute(gpu: check.Gpu) !void {
    const a = gpu.gpa;
    var stream = try C.Stream.init(gpu.d, true);
    defer stream.deinit();
    var b: B = .{ .driver = gpu.d, .context = gpu.ctx, .stream = stream };
    const k = try K.load(a, &b, .{ .draft = C.kernels.qwen4_dflash2, .topk = C.kernels.inkling2_dflash2, .rows = C.kernels.inkling2_rows });
    defer k.deinit();
    var cpu: Host = .{};
    var oracle: hk.Kernels(Host) = .{ .a = a, .b = &cpu };
    var positions: [128]u64 = undefined;
    for (&positions, 0..) |*p, i| p.* = ([_]u64{ 0, 1, 2047, 2048, 70000, 1048575, 1048576, 7 })[i % 8];
    var cases: usize = 0;
    for ([_]u32{ 8, 128 }) |rows| for ([_]u32{ 16, 2 }) |heads| for ([_]bool{ false, true }) |nf| {
        var rig: Rig = .{ .gpu = gpu, .s = stream };
        defer rig.deinit();
        const width = heads * 128;
        const words = try a.alloc(u16, rows * width);
        defer a.free(words);
        var rng: std.Random.DefaultPrng = .init(123);
        for (words) |*w| w.* = hk.bf((rng.random().float(f32) - 0.5) * 4);
        if (nf) {
            words[0] = 0x7fc1;
            words[width - 1] = 0x7f80;
            words[width] = 0xff80;
        }
        const want = try a.alloc(u16, words.len);
        defer a.free(want);
        try oracle.rope(host(words, rows, width), positions[0..rows], heads, 128, 1e7, host(want, rows, width));
        if (heads == 16) try check.expect(want[12505] == 0xb791, "RoPE cancellation reference", .{});
        const x = device(gpu, try rig.input(std.mem.sliceAsBytes(words)), rows, width);
        const y = device(gpu, try rig.output(words.len * 2), rows, width);
        for (0..5) |_| {
            try k.rope(x, positions[0..rows], heads, 128, 1e7, y);
            try check.sameBytes("DFlash2 CUDA RoPE output", try rig.outputBytes(), std.mem.sliceAsBytes(want));
            try check.sameBytes("DFlash2 CUDA RoPE input", try rig.inputBytes(), std.mem.sliceAsBytes(words));
            try check.expect(try rig.intact(), "DFlash2 CUDA RoPE guards", .{});
        }
        cases += 1;
        check.pass("Qwen4 DFlash2 RoPE rows={d} heads={d} nonfinite={} words={d} repeats=5", .{ rows, heads, nf, words.len });
    };
    check.pass("QWEN4_DFLASH2 cuda rope exact: cases={d} repeats=5; checkpoint tokens unchecked", .{cases});
}
