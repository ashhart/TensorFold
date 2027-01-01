//! Gemma 4 12B's images on CUDA (#1048 step 12): the processor, and the embedder at torch's per-op bf16 rounding.
const std = @import("std");
const cuda = @import("cuda");
const wts = @import("cuda_weights.zig");
const kern = @import("cuda_kernels.zig");
const image = @import("image.zig");
const steps = image.For(@import("core").picture);
const tw = @import("cuda_tower.zig");

const vit = cuda.vit;
const toBf16 = @import("core").bf16_round.bits;

/// nn.LayerNorm's default and Gemma4RMSNorm's.
const ln_eps: f32 = 1e-5;
const rms_eps: f32 = 1e-6;

/// --vision's limits: tokens an image takes at most and images a request.
pub const Limits = struct { image_tokens: u32, max_images: u32 };

/// What the server's image path reads: the processor, the image token and the markers it wraps an image's rows in.
pub const Vision = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    marks: struct { open: u32, image: u32, close: u32 } = .{ .open = 255999, .image = 258880, .close = 258882 },
    mark_ids: [3]u32 = .{ 255999, 258880, 258882 },
    limits: Limits,
    /// The 12B's embedder on merged 48-px patches, or the 31B's tower on 16-px ones.
    e: union(enum) { embedder: Embedder, tower: tw.Tower },

    pub fn prepare(v: *const Vision, a: std.mem.Allocator, bytes: []const u8, max_tokens: u32) !image.Prepared {
        return steps.prepare(v.io, a, bytes, @min(max_tokens, v.limits.image_tokens), if (v.e == .tower) .patches else .merged);
    }

    /// An image's prepared rows to `out` [tokens, hidden] bf16, queued on `s`.
    pub fn encode(v: *Vision, d: *const cuda.Driver, s: cuda.Stream, pixels: []const f32, gh: u32, gw: u32, out: u64) !void {
        return switch (v.e) {
            inline else => |*e| e.encode(d, s, pixels, gh, gw, out),
        };
    }

    pub fn deinit(v: *Vision) void {
        switch (v.e) {
            inline else => |*e| e.deinit(),
        }
    }

    pub const explain = steps.decoderProblem;
    /// Gemma 4's templates write an image for parts of type "image" (as the Metal family offers them).
    pub const part_type = "image";
};

/// The embedder's kernels, cuBLASLt plans and scratch for an image of up to image.max_budget rows.
pub const Embedder = struct {
    w: *const wts.Vision,
    k: *const kern.Kernels,
    vit: vit.Kernels,
    gemms: vit.Gemms,
    buffers: std.ArrayList(cuda.DeviceBuffer) = .empty,
    stage: ?cuda.copy_source.Buffer = null,
    gpa: std.mem.Allocator,
    // x: [T, merged] patches and patch_ln1's; y: [T, width] rows of each step; acc: f32 rows for an unfused bias
    x: [2]u64 = undefined,
    y: [6]u64 = undefined,
    acc: u64 = 0,
    ids: u64 = 0,

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, w: *const wts.Vision, k: *const kern.Kernels) !Embedder {
        var e: Embedder = .{ .w = w, .k = k, .vit = try vit.Kernels.load(d), .gemms = undefined, .gpa = gpa };
        errdefer e.vit.unload();
        e.gemms = try vit.Gemms.init(gpa, d);
        errdefer e.gemms.deinit();
        errdefer e.buffers.deinit(gpa);
        errdefer for (e.buffers.items) |*b| b.free();
        const t = image.max_budget;
        for (&e.x) |*p| p.* = try e.alloc(d, t * wts.merged_width * 2);
        for (&e.y) |*p| p.* = try e.alloc(d, t * wts.vision_width * 2);
        e.acc = try e.alloc(d, t * wts.vision_width * 4);
        e.ids = try e.alloc(d, 2 * t * 4);
        return e;
    }

    /// The device bytes init allocates for its scratch.
    pub fn workspaceBytes() u64 {
        const t: u64 = image.max_budget;
        return 2 * t * wts.merged_width * 2 + 6 * t * wts.vision_width * 2 + t * wts.vision_width * 4 + 2 * t * 4;
    }

    fn alloc(e: *Embedder, d: *const cuda.Driver, bytes: usize) !u64 {
        const b = try cuda.DeviceBuffer.alloc(d, bytes);
        errdefer {
            var x = b;
            x.free();
        }
        try e.buffers.append(e.gpa, b);
        return b.ptr;
    }

    pub fn deinit(e: *Embedder) void {
        if (e.stage) |*st| st.free();
        for (e.buffers.items) |*b| b.free();
        e.buffers.deinit(e.gpa);
        e.gemms.deinit();
        e.vit.unload();
    }

    fn uploadInputs(e: *Embedder, d: *const cuda.Driver, s: cuda.Stream, pixels: []const f32, t: usize, cols: usize) !void {
        const mw = wts.merged_width;
        const pix_bytes = t * mw * 2;
        const ids_bytes = 2 * t * 4;
        const ids_off = std.mem.alignForward(usize, pix_bytes, 4);
        const stage_bytes = std.mem.alignForward(usize, image.max_budget * mw * 2, 4) + 2 * image.max_budget * 4;
        if (e.stage == null) e.stage = try cuda.copy_source.Buffer.alloc(d, stage_bytes);
        const st = &e.stage.?;
        try st.wait();
        const pix_dst = std.mem.bytesAsSlice(u16, st.bytes[0..pix_bytes]);
        for (pixels, pix_dst) |p, *h| h.* = toBf16(p);
        // each row's x and y position rows of the [1120, 2, width] table, as rows of a [2240, width] one
        const ids_raw: []align(4) u8 = @alignCast(st.bytes[ids_off..][0..ids_bytes]);
        const ids = std.mem.bytesAsSlice(i32, ids_raw);
        for (0..t) |r| {
            ids[r] = @intCast(2 * (r % cols));
            ids[t + r] = @intCast(2 * (r / cols) + 1);
        }
        try st.copyTo(.{ .d = d, .ptr = e.x[0], .len = pix_bytes, .borrowed = true }, 0, st.bytes[0..pix_bytes], s);
        try st.copyTo(.{ .d = d, .ptr = e.ids, .len = ids_bytes, .borrowed = true }, 0, st.bytes[ids_off..][0..ids_bytes], s);
    }

    /// Merged patches (image.prepare's) to `out` [gh gw / 9, hidden] bf16, queued on `s` (the pixels copied first).
    pub fn encode(e: *Embedder, d: *const cuda.Driver, s: cuda.Stream, pixels: []const f32, gh: u32, gw: u32, out: u64) !void {
        if (gh == 0 or gw == 0 or gh % image.pool != 0 or gw % image.pool != 0) return error.GemmaImageGrid;
        const t: usize = gh * gw / (image.pool * image.pool);
        const cols: usize = gw / image.pool;
        if (t > image.max_budget or pixels.len != t * wts.merged_width) return error.GemmaImageGrid;
        if (cols > wts.table_rows or gh / image.pool > wts.table_rows) return error.GemmaImageGrid;
        const mw = wts.merged_width;
        const vw = wts.vision_width;
        try e.uploadInputs(d, s, pixels, t, cols);
        const w = e.w;
        try e.vit.layerNormWide(s, e.x[0], w.ln1_w, w.ln1_b, e.x[1], t, mw, ln_eps);
        try vit.linear(&e.gemms, &e.vit, s, e.acc, e.x[1], w.dense_w, w.dense_b, e.y[0], t, vw, mw); // bf16(x w^T + b)
        try e.vit.layerNormWide(s, e.y[0], w.ln2_w, w.ln2_b, e.y[1], t, vw, ln_eps);
        // positions: bf16(x + bf16(table[px][0] + table[py][1])), then pos_norm
        try e.k.embed.bf16(s, e.ids, w.table, e.y[2], t, vw);
        try e.k.embed.bf16(s, e.ids + t * 4, w.table, e.y[3], t, vw);
        try e.vit.pointwise(s, e.y[2], e.y[3], e.y[3], t * vw, .none);
        try e.vit.pointwise(s, e.y[1], e.y[3], e.y[3], t * vw, .none);
        try e.vit.layerNormWide(s, e.y[3], w.pos_w, w.pos_b, e.y[4], t, vw, ln_eps);
        try e.k.norms.rms(s, e.y[4], .bf16, null, e.y[5], .bf16, t, vw, rms_eps);
        switch (w.proj) {
            .q => |p| switch (p) {
                .x8, .bf => return error.GemmaESeriesImagesNotServed,
                .a4 => |q| try e.k.affine.prompt(s, e.y[5], q, out, t),
                .an => |q| try e.k.wide.prompt(s, e.y[5], q, out, t),
            },
            .bf16 => |m| try e.gemms.run(s, e.y[5], m, out, t, vw, vw, .bf16),
        }
    }
};

test "the embedder's sizes: 3 x 3 merged 16-px patches, the 12B's width" {
    try std.testing.expectEqual(@as(usize, wts.merged_width), image.merged_width);
    try std.testing.expectEqual(@as(u32, 280), image.max_budget);
}

test "gemma4 embedder uploadInputs reuses one pinned stage asynchronously with zero heap allocs" {
    const abi = cuda.abi;
    const x_base: abi.DevicePtr = 0x1000_0000;
    const ids_base: abi.DevicePtr = 0x2000_0000;
    const Fake = struct {
        var host_buf: ?[]align(16) u8 = null;
        var host_allocs: usize = 0;
        var host_frees: usize = 0;
        var sync_copies: usize = 0;
        var async_copies: usize = 0;
        var stream_syncs: usize = 0;
        var event_syncs: usize = 0;
        var x_dst: []u8 = &.{};
        var ids_dst: []u8 = &.{};

        fn hostAlloc(out: *?*anyopaque, len: usize, _: c_uint) callconv(.c) abi.Result {
            const b = std.testing.allocator.alignedAlloc(u8, .@"16", len) catch return abi.error_not_ready;
            host_buf = b;
            host_allocs += 1;
            out.* = b.ptr;
            return abi.success;
        }
        fn hostFree(ptr: ?*anyopaque) callconv(.c) abi.Result {
            const b = host_buf orelse return abi.error_not_ready;
            if (@intFromPtr(b.ptr) != @intFromPtr(ptr)) return abi.error_not_ready;
            std.testing.allocator.free(b);
            host_buf = null;
            host_frees += 1;
            return abi.success;
        }
        fn h2dSync(_: abi.DevicePtr, _: ?*const anyopaque, _: usize) callconv(.c) abi.Result {
            sync_copies += 1;
            return abi.error_not_ready;
        }
        fn h2dAsync(dst: abi.DevicePtr, src: ?*const anyopaque, len: usize, _: abi.Stream) callconv(.c) abi.Result {
            const b = host_buf orelse return abi.error_not_ready;
            const p = @intFromPtr(src.?);
            const lo = @intFromPtr(b.ptr);
            if (p < lo or p - lo > b.len or len > b.len - (p - lo)) return abi.error_not_ready;
            const bytes = @as([*]const u8, @ptrCast(src.?))[0..len];
            if (dst == x_base) {
                @memcpy(x_dst[0..len], bytes);
            } else if (dst == ids_base) {
                @memcpy(ids_dst[0..len], bytes);
            } else return abi.error_not_ready;
            async_copies += 1;
            return abi.success;
        }
        fn streamSync(_: abi.Stream) callconv(.c) abi.Result {
            stream_syncs += 1;
            return abi.success;
        }
        fn eventCreate(out: *abi.Event, _: c_uint) callconv(.c) abi.Result {
            out.* = @ptrFromInt(0x3000);
            return abi.success;
        }
        fn eventRecord(_: abi.Event, _: abi.Stream) callconv(.c) abi.Result {
            return abi.success;
        }
        fn eventSync(_: abi.Event) callconv(.c) abi.Result {
            event_syncs += 1;
            return abi.success;
        }
        fn eventDone(_: abi.Event) callconv(.c) abi.Result {
            return abi.success;
        }
    };

    const before_retained = cuda.copy_source.retained();
    Fake.host_buf = null;
    Fake.host_allocs = 0;
    Fake.host_frees = 0;
    Fake.sync_copies = 0;
    Fake.async_copies = 0;
    Fake.stream_syncs = 0;
    Fake.event_syncs = 0;

    const rows: usize = 4;
    const cols: usize = 2;
    const pixels = try std.testing.allocator.alloc(f32, rows * wts.merged_width);
    defer std.testing.allocator.free(pixels);
    const x_mem = try std.testing.allocator.alloc(u16, rows * wts.merged_width);
    defer std.testing.allocator.free(x_mem);
    var ids_mem: [2 * rows * 4]u8 align(4) = undefined;
    Fake.x_dst = std.mem.sliceAsBytes(x_mem);
    Fake.ids_dst = &ids_mem;

    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuMemHostAlloc = Fake.hostAlloc;
    d.api.cuMemFreeHost = Fake.hostFree;
    d.api.cuMemcpyHtoD_v2 = Fake.h2dSync;
    d.api.cuMemcpyHtoDAsync_v2 = Fake.h2dAsync;
    d.api.cuStreamSynchronize = Fake.streamSync;
    d.api.cuEventCreate = Fake.eventCreate;
    d.api.cuEventRecord = Fake.eventRecord;
    d.api.cuEventQuery = Fake.eventDone;
    d.api.cuEventSynchronize = Fake.eventSync;
    d.api.cuEventDestroy_v2 = Fake.eventDone;

    var e: Embedder = .{
        .w = undefined,
        .k = undefined,
        .vit = undefined,
        .gemms = undefined,
        .gpa = std.testing.failing_allocator,
        .x = .{ x_base, 0 },
        .ids = ids_base,
    };
    const s = cuda.Stream.borrowed(&d, @ptrFromInt(0x1111));
    for (0..3) |iter| {
        const base_v: f32 = @floatFromInt(iter + 1);
        for (pixels, 0..) |*p, i| p.* = base_v + @as(f32, @floatFromInt(i % 7)) * 0.25;
        try e.uploadInputs(&d, s, pixels, rows, cols);
    }
    try std.testing.expectEqual(@as(usize, 1), Fake.host_allocs);
    try std.testing.expectEqual(@as(usize, 0), Fake.sync_copies);
    try std.testing.expectEqual(@as(usize, 0), Fake.stream_syncs);
    try std.testing.expectEqual(@as(usize, 6), Fake.async_copies);
    try std.testing.expectEqual(@as(usize, 2), Fake.event_syncs);
    try std.testing.expectEqual(toBf16(pixels[0]), x_mem[0]);
    try std.testing.expectEqual(toBf16(pixels[pixels.len - 1]), x_mem[pixels.len - 1]);
    const got_ids = std.mem.bytesAsSlice(i32, &ids_mem);
    try std.testing.expectEqualSlices(i32, &.{ 0, 2, 0, 2, 1, 1, 3, 3 }, got_ids);
    if (e.stage) |*st| st.free();
    try std.testing.expectEqual(@as(usize, 3), Fake.event_syncs);
    try std.testing.expectEqual(@as(usize, 1), Fake.host_frees);
    try std.testing.expectEqual(before_retained, cuda.copy_source.retained());
}
