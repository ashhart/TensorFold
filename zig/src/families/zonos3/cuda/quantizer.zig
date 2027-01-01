//! ZONOS3's codec quantizer on one GPU: a lane's acoustic rows and teacher rows in, ten codes a frame out.
const std = @import("std");
const cuda = @import("cuda");
const kern = @import("codec_kernels.zig");
const layers = @import("codec_layers.zig");
const wts = @import("codec_weights.zig");

const Buf = cuda.DeviceBuffer;
const W = wts.width;
const D = wts.latent_dim;

pub const lane_frames = 300; // the frames a teacher lane's rows pool onto
pub const codebooks = 1 + wts.residuals;

/// A capture under the reference's dump names: device fp32 rows [rows, width].
pub const Probe = struct {
    ctx: *anyopaque,
    f: *const fn (ctx: *anyopaque, name: []const u8, ptr: u64, rows: usize, width: usize) anyerror!void,

    fn at(p: Probe, comptime f: []const u8, index: usize, ptr: u64, rows: usize, width: usize) !void {
        var nb: [48]u8 = undefined;
        try p.f(p.ctx, try std.fmt.bufPrint(&nb, f, .{index}), ptr, rows, width);
    }
};

/// The teacher's rows averaged onto the lane's first `frames` frames: a window two frames wide each (caller frees).
pub fn pool(gpa: std.mem.Allocator, ssl: []const f32, frames: usize) ![]f32 {
    const rows = ssl.len / D;
    if (rows == 0 or ssl.len % D != 0 or frames == 0 or frames > lane_frames) return error.BadTeacherRows;
    const out = try gpa.alloc(f32, frames * D);
    errdefer gpa.free(out);
    const ratio: f32 = @as(f32, @floatFromInt(rows)) / lane_frames;
    const limit: f32 = @floatFromInt(rows);
    const sum = try gpa.alloc(f64, D);
    defer gpa.free(sum);
    for (0..frames) |f| {
        const centre = (@as(f32, @floatFromInt(f)) + 0.5) * ratio;
        const left = @min(@max(centre - ratio, 0), limit);
        const right = @min(@max(centre + ratio, 0), limit);
        @memset(sum, 0);
        var cell: usize = @intFromFloat(@floor(left));
        while (cell < rows and @as(f32, @floatFromInt(cell)) < right) : (cell += 1) {
            const lo = @max(left, @as(f32, @floatFromInt(cell)));
            const hi = @min(right, @as(f32, @floatFromInt(cell + 1)));
            const part: f64 = hi - lo;
            for (sum, ssl[cell * D ..][0..D]) |*s, v| s.* += part * v;
        }
        const span: f64 = right - left;
        for (out[f * D ..][0..D], sum) |*o, s| o.* = @floatCast(s / span);
    }
    return out;
}

const names = .{ "ze_sub", "ze_nearest", "ze_sub_code" };
const F = enum(u8) { sub, nearest, sub_code };

pub const Quantizer = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    waiter: cuda.host_wait.Waiter = .{},
    k: kern.Kernels,
    mod: cuda.Module,
    fns: [names.len]cuda.Function,
    dec: *const wts.Weights, // the decoder's code tables and semantic head
    w: *wts.Quantizer,
    bufs: std.ArrayList(Buf),
    hist: u64, // [8][W][6]: the semantic encoder's and head's ConvNeXt histories, zero at a lane's start
    x: u64, // [frames][D]
    y: u64,
    residual: u64,
    e: u64, // [frames][8]
    codes: u64, // i32 [frames][10]
    sc: layers.Scratch,

    /// `dec`: the decoder's weights of the same generator, which outlive this.
    pub fn create(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, stream: cuda.Stream, generator: []const u8, dec: *const wts.Weights) !*Quantizer {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        const q = try gpa.create(Quantizer);
        errdefer gpa.destroy(q);
        q.* = undefined;
        q.gpa = gpa;
        q.d = d;
        q.stream = stream;
        q.waiter = .{};
        errdefer q.waiter.deinit();
        q.dec = dec;
        q.bufs = .empty;
        q.k = try kern.Kernels.load(d);
        errdefer q.k.unload();
        q.mod = try cuda.Module.load(d, cuda.kernels.zonos3_encoder);
        errdefer q.mod.unload();
        inline for (names, 0..) |name, j| q.fns[j] = try q.mod.function(name);
        q.w = try wts.loadQuantizer(gpa, io, d, generator);
        errdefer {
            q.w.deinit();
            gpa.destroy(q.w);
        }
        errdefer q.freeState();
        const n = lane_frames;
        q.hist = try q.alloc(2 * wts.sem_blocks * W * 6 * 4);
        q.x = try q.alloc(n * D * 4);
        q.y = try q.alloc(n * D * 4);
        q.residual = try q.alloc(n * D * 4);
        q.e = try q.alloc(n * wts.codebook_dim * 4);
        q.codes = try q.alloc(n * 10 * 4);
        q.sc = .{ .n = try q.alloc(n * W * 4), .o = try q.alloc(n * W * 4), .att = 0, .big = try q.alloc(n * wts.hidden * 4) };
        return q;
    }

    pub fn destroy(q: *Quantizer) void {
        q.waiter.deinit();
        q.stream.synchronize() catch {};
        q.freeState();
        q.w.deinit();
        q.gpa.destroy(q.w);
        q.mod.unload();
        q.k.unload();
        q.gpa.destroy(q);
    }

    fn freeState(q: *Quantizer) void {
        for (q.bufs.items) |*b| b.free();
        q.bufs.deinit(q.gpa);
    }

    fn alloc(q: *Quantizer, bytes: usize) !u64 {
        var b = try Buf.alloc(q.d, @max(bytes, 256));
        errdefer b.free();
        try q.bufs.append(q.gpa, b);
        return b.ptr;
    }

    fn buf(q: *Quantizer, ptr: u64) Buf {
        return .{ .d = q.d, .ptr = ptr, .len = std.math.maxInt(usize) / 2, .borrowed = true };
    }

    pub fn download(q: *Quantizer, src: u64, out: []u8) !void {
        try q.waiter.synchronize(q.stream);
        try cuda.memory.download(q.d, src, out);
    }

    fn go(q: *Quantizer, which: F, gx: usize, gy: usize, a: *cuda.Args) !void {
        try cuda.launch.launch(q.fns[@backingInt(which)], .{ .grid = .{ .x = @intCast(gx), .y = @intCast(gy), .z = 1 }, .block = .{ .x = 256 } }, q.stream, a);
    }

    /// Codebook `col`'s codes of the rows in `from` [n][width], into the codes buffer's column.
    fn nearest(q: *Quantizer, from: u64, width: usize, col: usize, n: usize) !void {
        try q.k.linear(q.stream, q.w.in_w[col], q.w.in_b[col], from, width, width, wts.codebook_dim, q.e, wts.codebook_dim, n);
        var a: cuda.Args = .{};
        a.add(q.e);
        a.add(q.w.codes[col]);
        a.add(q.codes);
        a.add(@as(i32, @intCast(col)));
        try q.go(.nearest, n, 1, &a);
    }

    /// `acoustic`: device rows [n][D]; `pooled`: the teacher's rows on those frames (pool). The codes [n][10].
    pub fn run(q: *Quantizer, acoustic: u64, pooled: []const f32, out: [][codebooks]i32, probe: ?Probe) !void {
        const n = out.len;
        if (n == 0 or n > lane_frames or pooled.len != n * D) return error.BadLane;
        const k = &q.k;
        const s = q.stream;
        var hist = q.buf(q.hist);
        hist.len = 2 * wts.sem_blocks * W * 6 * 4;
        try hist.fill8(0, s.handle);
        // the semantic code: the pooled teacher rows through the semantic encoder
        try q.buf(q.x).uploadAsync(0, std.mem.sliceAsBytes(pooled), s.handle);
        if (probe) |p| try p.f(p.ctx, "lane.0.pooled", q.x, n, D);
        try k.linear(s, q.w.sem_in_w, q.w.sem_in_b, q.x, D, D, W, q.y, W, n);
        for (q.w.sem, 0..) |b, i| try layers.convnext(k, s, q.sc, b, q.hist + i * W * 6 * 4, q.y, n);
        if (probe) |p| try p.f(p.ctx, "lane.0.semantic", q.y, n, W);
        try q.nearest(q.y, W, 0, n);
        if (probe) |p| try p.f(p.ctx, "lane.0.rvq.0.projected", q.e, n, wts.codebook_dim);
        // its decoded prediction leaves the residual the nine other codebooks take
        try k.gather(s, q.codes, 0, q.dec.sem_table, q.y, W, n);
        if (probe) |p| try p.f(p.ctx, "lane.0.rvq.0.quantized", q.y, n, W);
        for (q.dec.sem, 0..) |b, i| try layers.convnext(k, s, q.sc, b, q.hist + (wts.sem_blocks + i) * W * 6 * 4, q.y, n);
        try k.linear(s, q.dec.sem_out_w, q.dec.sem_out_b, q.y, W, W, D, q.x, D, n);
        if (probe) |p| try p.f(p.ctx, "lane.0.semantic_prediction", q.x, n, D);
        try q.buf(q.residual).copyFrom(0, acoustic, n * D * 4, s.handle);
        {
            var a: cuda.Args = .{};
            a.add(q.residual);
            a.add(q.x);
            a.add(@as(i64, @intCast(n * D)));
            try q.go(.sub, (n * D + 255) / 256, 1, &a);
        }
        if (probe) |p| try p.f(p.ctx, "lane.0.residual", q.residual, n, D);
        for (1..codebooks) |col| {
            try q.nearest(q.residual, D, col, n);
            if (probe) |p| try p.at("lane.0.rvq.{d}.projected", col, q.e, n, wts.codebook_dim);
            var a: cuda.Args = .{};
            a.add(q.residual);
            a.add(q.dec.res_tables + (col - 1) * wts.codebook_size * D * 4);
            a.add(q.codes);
            a.add(@as(i32, @intCast(col)));
            a.add(@as(i32, D));
            try q.go(.sub_code, (D + 255) / 256, n, &a);
        }
        try q.download(q.codes, std.mem.sliceAsBytes(out));
    }
};

test "pool: each frame averages a window two frames wide, clipped at the lane's ends" {
    const t = std.testing;
    // 600 teacher rows on 300 frames: two rows a frame, each window four rows
    const ssl = try t.allocator.alloc(f32, 600 * D);
    defer t.allocator.free(ssl);
    for (0..600) |r| @memset(ssl[r * D ..][0..D], @floatFromInt(r));
    const got = try pool(t.allocator, ssl, 3);
    defer t.allocator.free(got);
    try t.expectApproxEqAbs(@as(f32, 1.0), got[0], 1e-6); // rows 0..2 (the window starts before the lane)
    try t.expectApproxEqAbs(@as(f32, 2.5), got[D], 1e-6); // rows 1..4
    try t.expectApproxEqAbs(@as(f32, 4.5), got[2 * D], 1e-6); // rows 3..6
}

test "zonos3 Quantizer download stages pageable readback via GB10 bounce and drains WFE waiter before destroy" {
    const t = std.testing;
    const abi = cuda.abi;
    const Fake = struct {
        var bounce: [64 << 10]u8 align(16) = undefined;
        var dev_mem: [8]u8 = .{ 1, 2, 3, 4, 5, 6, 7, 8 };
        var dtoh_dst: usize = 0;
        var syncs: usize = 0;
        var dtoh_before_sync: usize = 0;
        var destroyed: bool = false;
        var sync_after_destroy: usize = 0;
        var allocs: usize = 0;
        var frees: usize = 0;
        fn hostAlloc(out: *?*anyopaque, len: usize, _: c_uint) callconv(.c) abi.Result {
            if (len != bounce.len) return abi.error_not_ready;
            allocs += 1;
            out.* = &bounce[0];
            return abi.success;
        }
        fn hostFree(_: ?*anyopaque) callconv(.c) abi.Result {
            frees += 1;
            return abi.success;
        }
        fn ctxDev(out: *abi.Device) callconv(.c) abi.Result {
            out.* = 0;
            return abi.success;
        }
        fn devAttr(out: *c_int, attr: abi.DeviceAttribute, _: abi.Device) callconv(.c) abi.Result {
            out.* = if (attr == .integrated) 1 else 0;
            return abi.success;
        }
        fn dtoh(dst: ?*anyopaque, _: abi.DevicePtr, len: usize) callconv(.c) abi.Result {
            if (syncs == 0) dtoh_before_sync += 1;
            dtoh_dst = @intFromPtr(dst.?);
            @memcpy(@as([*]u8, @ptrCast(dst.?))[0..len], dev_mem[0..len]);
            return abi.success;
        }
        fn sync(_: abi.Stream) callconv(.c) abi.Result {
            if (destroyed) sync_after_destroy += 1;
            syncs += 1;
            return abi.success;
        }
        fn destroyStream(_: abi.Stream) callconv(.c) abi.Result {
            destroyed = true;
            return abi.success;
        }
    };
    Fake.dtoh_dst = 0;
    Fake.syncs = 0;
    Fake.dtoh_before_sync = 0;
    Fake.destroyed = false;
    Fake.sync_after_destroy = 0;
    Fake.allocs = 0;
    Fake.frees = 0;
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuMemHostAlloc = Fake.hostAlloc;
    d.api.cuMemFreeHost = Fake.hostFree;
    d.api.cuCtxGetDevice = Fake.ctxDev;
    d.api.cuDeviceGetAttribute = Fake.devAttr;
    d.api.cuMemcpyDtoH_v2 = Fake.dtoh;
    d.api.cuStreamSynchronize = Fake.sync;
    d.api.cuStreamDestroy_v2 = Fake.destroyStream;
    cuda.download_stage.closeDriver(&d);
    defer cuda.download_stage.closeDriver(&d);
    var stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(0x73) };
    var q: Quantizer = undefined;
    q.d = &d;
    q.stream = stream;
    q.waiter = .{ .seq = 1, .refused = true, .pending = stream };
    var out: [8]u8 = @splat(0);
    try q.download(0x4000, &out);
    try t.expectEqual(@as(usize, 1), Fake.syncs);
    try t.expectEqual(@as(usize, 0), Fake.dtoh_before_sync);
    try t.expectEqual(@intFromPtr(&Fake.bounce[0]), Fake.dtoh_dst);
    try t.expectEqualSlices(u8, &Fake.dev_mem, &out);
    q.waiter.pending = stream;
    q.waiter.deinit();
    try t.expect(!Fake.destroyed);
    try t.expectEqual(@as(usize, 2), Fake.syncs);
    try t.expect(q.waiter.pending == null);
    stream.deinit();
    try t.expect(Fake.destroyed);
    try t.expectEqual(@as(usize, 3), Fake.syncs);
    try t.expectEqual(@as(usize, 0), Fake.sync_after_destroy);
    cuda.download_stage.closeDriver(&d);
    try t.expectEqual(Fake.allocs, Fake.frees);
}
