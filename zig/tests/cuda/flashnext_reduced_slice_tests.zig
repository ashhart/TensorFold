//! A native lane's one reduced slice read as x + 0.0f (tiles.reduced) against the old memset zero slice, bit for bit.
const std = @import("std");
const cuda = @import("cuda");
const flash = @import("flashnext");
const check = @import("check.zig");

const n = 4096;
const dims = 2560;
const streams = 4;

/// -0, +0, NaN payloads, both infinities, denormals and normals of either sign, cycled over the buffer.
fn pattern(i: usize) u32 {
    const specials = [_]u32{ 0x8000_0000, 0, 0x7fc0_1234, 0xffc0_0001, 0x7fa0_0001, 0x7f80_0000, 0xff80_0000, 0x0000_0001, 0x8000_0001, 0x007f_ffff, 0x807f_ffff, 0x7f7f_ffff, 0xff7f_ffff, 0x3f80_0000, 0xbf80_0000 };
    if (i % 4 != 3) return specials[(i / 4 + i) % specials.len];
    const h = std.hash.Wyhash.hash(7, std.mem.asBytes(&i));
    return @as(u32, @truncate(h & 0x807f_ffff)) | (@as(u32, 100 + @as(u32, @truncate(h >> 40)) % 50) << 23);
}

pub fn run(gpu: check.Gpu) !void {
    var stream = try cuda.Stream.init(gpu.d, true);
    defer stream.deinit();
    var batch = try cuda.Module.load(gpu.d, cuda.kernels.flashnext_batch);
    defer batch.unload();
    const sum = try batch.function("fn_sum_slices");
    var host: [n]u32 = undefined;
    for (&host, 0..) |*v, i| v.* = pattern(i);
    try sumSlices(gpu, &stream, sum, &host);
    try writeback(gpu, &stream, false);
    try writeback(gpu, &stream, true);
}

/// fn_sum_slices: sk = 2 over a memset zero slice (the old path) against sk = 0 over the one slice, fp32 and bf16 out.
fn sumSlices(gpu: check.Gpu, stream: *cuda.Stream, sum: cuda.Function, host: *const [n]u32) !void {
    var part = try cuda.DeviceBuffer.alloc(gpu.d, 2 * n * 4);
    defer part.free();
    for ([_]bool{ false, true }) |bf16| {
        const out_bytes: usize = n * if (bf16) @as(usize, 2) else 4;
        var old = try cuda.DeviceBuffer.alloc(gpu.d, out_bytes);
        defer old.free();
        var new = try cuda.DeviceBuffer.alloc(gpu.d, out_bytes);
        defer new.free();
        try part.upload(0, std.mem.sliceAsBytes(host));
        try gpu.d.check(gpu.d.api.cuMemsetD8Async(part.ptr + n * 4, 0, n * 4, stream.handle), "cuMemsetD8Async");
        try launch(sum, stream, part.ptr, old.ptr, bf16, 2);
        try launch(sum, stream, part.ptr, new.ptr, bf16, 0);
        try stream.synchronize();
        const a = try check.download(gpu, old);
        defer gpu.gpa.free(a);
        const b = try check.download(gpu, new);
        defer gpu.gpa.free(b);
        try check.sameBytes(if (bf16) "fn_sum_slices bf16: sk 0 vs memset zero slice + sk 2" else "fn_sum_slices fp32: sk 0 vs memset zero slice + sk 2", b, a);
        check.pass("fn_sum_slices {s}: {d} values, sk 0 is the memset zero slice's bits", .{ if (bf16) "bf16" else "fp32", n });
    }
}

fn launch(f: cuda.Function, stream: *cuda.Stream, part: u64, out: u64, bf16: bool, sk: usize) !void {
    var a: cuda.Args = .{};
    a.add(part);
    a.add(out);
    a.add(@as(c_int, @intFromBool(bf16)));
    a.add(@as(c_longlong, n));
    a.add(@as(c_int, @intCast(sk)));
    try cuda.launch.launch(f, .{ .grid = .{ .x = n / 256 }, .block = .{ .x = 256 } }, stream.*, &a);
}

/// fn_hc_writeback_(norm_)slices, mode 4: world 2 over a memset zero slice against world 0, same residual rows.
fn writeback(gpu: check.Gpu, stream: *cuda.Stream, comptime norm: bool) !void {
    const rows = 8;
    var glue = try flash.Glue.load(gpu.d);
    defer glue.deinit();
    const h_bytes = rows * streams * dims * 2;
    var h_host: [rows * streams * dims]u16 = undefined;
    for (&h_host, 0..) |*v, i| v.* = @truncate(pattern(i * 7 + 1) >> 16);
    var branch_host: [rows * dims]u32 = undefined;
    for (&branch_host, 0..) |*v, i| v.* = pattern(i);
    var inj_host: [rows * streams]u16 = undefined;
    for (&inj_host, 0..) |*v, i| v.* = @truncate(pattern(i * 3 + 2) >> 16);
    var branch = try cuda.DeviceBuffer.alloc(gpu.d, 2 * rows * dims * 4);
    defer branch.free();
    var inj = try cuda.DeviceBuffer.alloc(gpu.d, inj_host.len * 2);
    defer inj.free();
    try inj.upload(0, std.mem.sliceAsBytes(&inj_host));
    var scale_host: [streams * dims]f32 = undefined;
    for (&scale_host, 0..) |*v, i| v.* = 0.5 + @as(f32, @floatFromInt(i % 7)) * 0.25;
    var scale = try cuda.DeviceBuffer.alloc(gpu.d, scale_host.len * 4);
    defer scale.free();
    try scale.upload(0, std.mem.sliceAsBytes(&scale_host));
    var outs: [2][]u8 = undefined;
    var pss_outs: [2][]u8 = undefined;
    var norm_outs: [2][]u8 = undefined;
    for ([_]usize{ 2, 0 }, 0..) |world, k| {
        var h = try cuda.DeviceBuffer.alloc(gpu.d, h_bytes);
        defer h.free();
        var pss = try cuda.DeviceBuffer.alloc(gpu.d, rows * (dims / 256) * streams * 4);
        defer pss.free();
        var nrm = try cuda.DeviceBuffer.alloc(gpu.d, h_bytes);
        defer nrm.free();
        try h.upload(0, std.mem.sliceAsBytes(&h_host));
        try branch.upload(0, std.mem.sliceAsBytes(&branch_host));
        try gpu.d.check(gpu.d.api.cuMemsetD8Async(branch.ptr + rows * dims * 4, 0, rows * dims * 4, stream.handle), "cuMemsetD8Async");
        if (norm) {
            try glue.hcWritebackNorm(stream.*, h.ptr, h.ptr, pss.ptr, branch.ptr, inj.ptr, 0, 0, scale.ptr, nrm.ptr, 1e-6, rows * dims, rows, dims, streams, 4, 0, 1, world);
        } else {
            try glue.hcWriteback(stream.*, h.ptr, h.ptr, pss.ptr, branch.ptr, inj.ptr, 0, 0, rows * dims, rows, dims, streams, 4, 0, 1, world);
        }
        try stream.synchronize();
        outs[k] = try check.download(gpu, h);
        pss_outs[k] = try check.download(gpu, pss);
        if (norm) norm_outs[k] = try check.download(gpu, nrm);
    }
    defer for (outs) |o| gpu.gpa.free(o);
    defer for (pss_outs) |o| gpu.gpa.free(o);
    defer if (norm) for (norm_outs) |o| gpu.gpa.free(o);
    const kernel = if (norm) "fn_hc_writeback_norm_slices" else "fn_hc_writeback_slices";
    try check.sameBytes(kernel ++ " h out: world 0 vs memset zero slice + world 2", outs[1], outs[0]);
    try check.sameBytes(kernel ++ " pss: world 0 vs memset zero slice + world 2", pss_outs[1], pss_outs[0]);
    if (norm) try check.sameBytes(kernel ++ " norm: world 0 vs memset zero slice + world 2", norm_outs[1], norm_outs[0]);
    check.pass("{s}: {d} rows, world 0 is the memset zero slice's bits", .{ kernel, rows });
}
