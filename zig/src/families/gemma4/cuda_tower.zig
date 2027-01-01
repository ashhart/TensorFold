//! Gemma 4 31B's image tower on CUDA (#1048 step 12): 16-px patches through 27 encoder layers, pooling, projection.
const std = @import("std");
const cuda = @import("cuda");
const wts = @import("cuda_weights.zig");
const kern = @import("cuda_kernels.zig");
const image = @import("image.zig");

const vit = cuda.vit;
const toBf16 = @import("core").bf16_round.bits;
const W = wts.tower_width;
const H = wts.tower_heads;
const D = wts.tower_head_dim;
const eps: f32 = 1e-6;
const rope_theta: f32 = 100;
/// Patches an image has at most: the largest budget's tokens, each a 3 x 3 block.
pub const max_patches = image.max_budget * image.pool * image.pool;

pub const Tower = struct {
    gpa: std.mem.Allocator,
    w: *const wts.Tower,
    k: *const kern.Kernels,
    vit: vit.Kernels,
    attn: vit.Attention,
    gemms: vit.Gemms,
    buffers: std.ArrayList(cuda.DeviceBuffer) = .empty,
    stage: ?cuda.copy_source.Buffer = null,
    s: Scratch = undefined,

    const Scratch = struct { patches: u64, x: [2]u64, xn: u64, hs: u64, qkv: u64, att: u64, o: u64, gate: u64, up: u64, act: u64, e: [2]u64, ids: u64, cos: u64, sin: u64, pooled: u64, pn: u64, acc: u64 };

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, w: *const wts.Tower, k: *const kern.Kernels) !Tower {
        var t: Tower = .{ .gpa = gpa, .w = w, .k = k, .vit = try vit.Kernels.load(d), .attn = undefined, .gemms = undefined };
        errdefer t.vit.unload();
        t.attn = try vit.Attention.load(d);
        errdefer t.attn.unload();
        t.gemms = try vit.Gemms.init(gpa, d);
        errdefer t.gemms.deinit();
        errdefer t.buffers.deinit(gpa);
        errdefer for (t.buffers.items) |*b| b.free();
        const p = max_patches;
        const n = image.max_budget;
        t.s = .{
            .patches = try t.alloc(d, p * wts.patch_width * 2),
            .x = .{ try t.alloc(d, p * W * 2), try t.alloc(d, p * W * 2) },
            .xn = try t.alloc(d, p * W * 2),
            .hs = try t.alloc(d, p * W * 2),
            .qkv = try t.alloc(d, p * 3 * W * 2),
            .att = try t.alloc(d, p * W * 2),
            .o = try t.alloc(d, p * W * 2),
            .gate = try t.alloc(d, p * wts.tower_inter * 2),
            .up = try t.alloc(d, p * wts.tower_inter * 2),
            .act = try t.alloc(d, p * wts.tower_inter * 2),
            .e = .{ try t.alloc(d, p * W * 2), try t.alloc(d, p * W * 2) },
            .ids = try t.alloc(d, 2 * p * 4),
            .cos = try t.alloc(d, p * D * 2),
            .sin = try t.alloc(d, p * D * 2),
            .pooled = try t.alloc(d, n * W * 2),
            .pn = try t.alloc(d, n * W * 2),
            .acc = try t.alloc(d, p * W * 4),
        };
        return t;
    }

    /// The device bytes init allocates for its scratch.
    pub fn workspaceBytes() u64 {
        const p: u64 = max_patches;
        const n: u64 = image.max_budget;
        return p * wts.patch_width * 2 + 11 * p * W * 2 + 3 * p * wts.tower_inter * 2 + 2 * p * 4 + 2 * p * D * 2 + 2 * n * W * 2 + p * W * 4;
    }

    fn alloc(t: *Tower, d: *const cuda.Driver, bytes: usize) !u64 {
        const b = try cuda.DeviceBuffer.alloc(d, bytes);
        errdefer {
            var x = b;
            x.free();
        }
        try t.buffers.append(t.gpa, b);
        return b.ptr;
    }

    pub fn deinit(t: *Tower) void {
        if (t.stage) |*st| st.free();
        for (t.buffers.items) |*b| b.free();
        t.buffers.deinit(t.gpa);
        t.gemms.deinit();
        t.attn.unload();
        t.vit.unload();
    }

    fn uploadInputs(t: *Tower, d: *const cuda.Driver, s: cuda.Stream, pixels: []const f32, gw: usize, p: usize) !void {
        const pix_bytes = p * wts.patch_width * 2;
        const rope_bytes = p * D * 2;
        const ids_bytes = 2 * p * 4;
        const cos_off = pix_bytes;
        const sin_off = cos_off + rope_bytes;
        const ids_off = std.mem.alignForward(usize, sin_off + rope_bytes, 4);
        const max_u16 = max_patches * (wts.patch_width + 2 * D) * 2;
        const stage_bytes = std.mem.alignForward(usize, max_u16, 4) + 2 * max_patches * 4;
        if (t.stage == null) t.stage = try cuda.copy_source.Buffer.alloc(d, stage_bytes);
        const st = &t.stage.?;
        try st.wait();
        // host rows: bf16 2 (p - 0.5), the RoPE's cos and sin, each patch's two position rows
        const pix_dst = std.mem.bytesAsSlice(u16, st.bytes[0..pix_bytes]);
        for (pixels, pix_dst) |v, *h| h.* = toBf16(2 * (v - 0.5));
        const cos_raw: []align(2) u8 = @alignCast(st.bytes[cos_off..][0..rope_bytes]);
        const sin_raw: []align(2) u8 = @alignCast(st.bytes[sin_off..][0..rope_bytes]);
        rope(std.mem.bytesAsSlice(u16, cos_raw), std.mem.bytesAsSlice(u16, sin_raw), gw, p);
        const ids_raw: []align(4) u8 = @alignCast(st.bytes[ids_off..][0..ids_bytes]);
        const ids = std.mem.bytesAsSlice(i32, ids_raw);
        for (0..p) |i| {
            ids[i] = @intCast(i % gw);
            ids[p + i] = @intCast(wts.tower_table_rows + i / gw);
        }
        const x = t.s;
        try st.copyTo(.{ .d = d, .ptr = x.patches, .len = pix_bytes, .borrowed = true }, 0, st.bytes[0..pix_bytes], s);
        try st.copyTo(.{ .d = d, .ptr = x.cos, .len = rope_bytes, .borrowed = true }, 0, st.bytes[cos_off..][0..rope_bytes], s);
        try st.copyTo(.{ .d = d, .ptr = x.sin, .len = rope_bytes, .borrowed = true }, 0, st.bytes[sin_off..][0..rope_bytes], s);
        try st.copyTo(.{ .d = d, .ptr = x.ids, .len = ids_bytes, .borrowed = true }, 0, st.bytes[ids_off..][0..ids_bytes], s);
    }

    /// Patches (image.prepare's, 16 px) to `out` [gh gw / 9, hidden] bf16, queued on `s` (the host rows copied first).
    pub fn encode(t: *Tower, d: *const cuda.Driver, s: cuda.Stream, pixels: []const f32, gh: u32, gw: u32, out: u64) !void {
        const p: usize = @as(usize, gh) * gw;
        if (gh == 0 or gw == 0 or gh % image.pool != 0 or gw % image.pool != 0 or p > max_patches) return error.GemmaImageGrid;
        if (pixels.len != p * wts.patch_width or gw > wts.tower_table_rows or gh > wts.tower_table_rows) return error.GemmaImageGrid;
        const x = t.s;
        try t.uploadInputs(d, s, pixels, gw, p);
        const w = t.w;
        try t.gemms.run(s, x.patches, w.input_proj, x.x[0], p, W, wts.patch_width, .bf16);
        try t.k.embed.bf16(s, x.ids, w.table, x.e[0], p, W);
        try t.k.embed.bf16(s, x.ids + p * 4, w.table, x.e[1], p, W);
        try t.vit.pointwise(s, x.e[0], x.e[1], x.e[1], p * W, .none);
        try t.vit.pointwise(s, x.x[0], x.e[1], x.x[0], p * W, .none);
        try t.k.norms.addRmsH(s, x.x[0], null, w.layers[0].in_norm, .bf16, x.hs, x.xn, null, p, W, eps);
        var cur: usize = 0;
        for (&w.layers, 0..) |*l, i| {
            try t.gemms.run(s, x.xn, l.qkv, x.qkv, p, 3 * W, W, .bf16);
            try t.vit.g4Qkv(s, x.qkv, l.q_norm, l.k_norm, x.cos, x.sin, p, H, D, eps);
            try t.attn.full(s, x.qkv, x.att, p, H, D, 1.0);
            try t.gemms.run(s, x.att, l.o, x.o, p, W, W, .bf16);
            // x + bf16(rms(o) post_attn), then its rms by pre_ff
            try t.k.norms.addRmsTail(s, x.o, x.x[cur], l.pre_ff, x.x[1 - cur], x.xn, null, p, W, eps, .{ .branch = l.post_attn });
            cur = 1 - cur;
            try t.gemms.run(s, x.xn, l.gate, x.gate, p, wts.tower_inter, W, .bf16);
            try t.gemms.run(s, x.xn, l.up, x.up, p, wts.tower_inter, W, .bf16);
            try t.vit.g4GeluMul(s, x.gate, x.up, x.act, p * wts.tower_inter);
            try t.gemms.run(s, x.act, l.down, x.o, p, W, wts.tower_inter, .bf16);
            const next = if (i + 1 < w.layers.len) w.layers[i + 1].in_norm else l.in_norm; // the last one's is unread
            try t.k.norms.addRmsTail(s, x.o, x.x[cur], next, x.x[1 - cur], x.xn, null, p, W, eps, .{ .branch = l.post_ff });
            cur = 1 - cur;
        }
        const n = p / (image.pool * image.pool);
        try t.vit.g4Pool(s, x.x[cur], w.std_bias, w.std_scale, x.pooled, gh, gw, W);
        try t.k.norms.rms(s, x.pooled, .bf16, null, x.pn, .bf16, n, W, eps);
        switch (w.proj) {
            .x8, .bf => return error.GemmaESeriesImagesNotServed,
            .a4 => |q| try t.k.affine.prompt(s, x.pn, q, out, n),
            .an => |q| try t.k.wide.prompt(s, x.pn, q, out, n),
        }
    }
};

/// Gemma4VisionRotaryEmbedding gw wide (Metal's vision.rope): dims 0-35 by x, 36-71 by y, bf16 cos and sin.
fn rope(cs: []u16, sn: []u16, gw: usize, p: usize) void {
    const half = D / 2;
    var inv: [half / 2]f32 = undefined;
    @import("rope_freq").selected(rope_theta, half, inv.len, .pow_f32, @import("sys").environment.canonicalRope(), &inv);
    for (0..p) |q| for (0..D) |dd| {
        const axis: f32 = @floatFromInt(if (dd < half) q % gw else q / gw);
        const angle = axis * inv[(dd % half) % (half / 2)];
        cs[q * D + dd] = toBf16(@cos(angle));
        sn[q * D + dd] = toBf16(@sin(angle));
    };
}

test "the RoPE rows: position 0 is cos 1, sin 0; the x half follows the column, the y half the row" {
    var cs: [2 * 3 * D]u16 = undefined;
    var sn: [2 * 3 * D]u16 = undefined;
    rope(&cs, &sn, 3, 6);
    try std.testing.expectEqual(toBf16(1), cs[0]);
    try std.testing.expectEqual(toBf16(0), sn[D - 1]);
    try std.testing.expectEqual(cs[1 * D + 0], cs[4 * D + 0]); // patches 1 and 4 share the column
    try std.testing.expectEqual(cs[3 * D + D / 2], cs[4 * D + D / 2]); // patches 3 and 4 share the row
}

test "gemma4 tower uploadInputs reuses one pinned stage asynchronously with zero heap allocs" {
    const abi = cuda.abi;
    const p_base: abi.DevicePtr = 0x1000_0000;
    const c_base: abi.DevicePtr = 0x2000_0000;
    const s_base: abi.DevicePtr = 0x3000_0000;
    const i_base: abi.DevicePtr = 0x4000_0000;
    const Fake = struct {
        var host_buf: ?[]align(16) u8 = null;
        var host_allocs: usize = 0;
        var host_frees: usize = 0;
        var sync_copies: usize = 0;
        var async_copies: usize = 0;
        var stream_syncs: usize = 0;
        var event_syncs: usize = 0;
        var p_dst: []u8 = &.{};
        var c_dst: []u8 = &.{};
        var s_dst: []u8 = &.{};
        var i_dst: []u8 = &.{};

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
            const ptr = @intFromPtr(src.?);
            const lo = @intFromPtr(b.ptr);
            if (ptr < lo or ptr - lo > b.len or len > b.len - (ptr - lo)) return abi.error_not_ready;
            const bytes = @as([*]const u8, @ptrCast(src.?))[0..len];
            if (dst == p_base) {
                @memcpy(p_dst[0..len], bytes);
            } else if (dst == c_base) {
                @memcpy(c_dst[0..len], bytes);
            } else if (dst == s_base) {
                @memcpy(s_dst[0..len], bytes);
            } else if (dst == i_base) {
                @memcpy(i_dst[0..len], bytes);
            } else return abi.error_not_ready;
            async_copies += 1;
            return abi.success;
        }
        fn streamSync(_: abi.Stream) callconv(.c) abi.Result {
            stream_syncs += 1;
            return abi.success;
        }
        fn eventCreate(out: *abi.Event, _: c_uint) callconv(.c) abi.Result {
            out.* = @ptrFromInt(0x4000);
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

    const gw: usize = 3;
    const p: usize = 9;
    const pixels = try std.testing.allocator.alloc(f32, p * wts.patch_width);
    defer std.testing.allocator.free(pixels);
    const p_mem = try std.testing.allocator.alloc(u16, p * wts.patch_width);
    defer std.testing.allocator.free(p_mem);
    var c_mem: [p * D * 2]u8 align(2) = undefined;
    var s_mem: [p * D * 2]u8 align(2) = undefined;
    var i_mem: [2 * p * 4]u8 align(4) = undefined;
    Fake.p_dst = std.mem.sliceAsBytes(p_mem);
    Fake.c_dst = &c_mem;
    Fake.s_dst = &s_mem;
    Fake.i_dst = &i_mem;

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

    var tw: Tower = .{
        .gpa = std.testing.failing_allocator,
        .w = undefined,
        .k = undefined,
        .vit = undefined,
        .attn = undefined,
        .gemms = undefined,
        .s = .{
            .patches = p_base,
            .x = .{ 0, 0 },
            .xn = 0,
            .hs = 0,
            .qkv = 0,
            .att = 0,
            .o = 0,
            .gate = 0,
            .up = 0,
            .act = 0,
            .e = .{ 0, 0 },
            .ids = i_base,
            .cos = c_base,
            .sin = s_base,
            .pooled = 0,
            .pn = 0,
            .acc = 0,
        },
    };
    const st = cuda.Stream.borrowed(&d, @ptrFromInt(0x2222));
    for (0..3) |iter| {
        const base_v: f32 = @floatFromInt(iter);
        for (pixels, 0..) |*v, idx| v.* = base_v * 0.25 + @as(f32, @floatFromInt(idx % 5)) * 0.1;
        try tw.uploadInputs(&d, st, pixels, gw, p);
    }
    try std.testing.expectEqual(@as(usize, 1), Fake.host_allocs);
    try std.testing.expectEqual(@as(usize, 0), Fake.sync_copies);
    try std.testing.expectEqual(@as(usize, 0), Fake.stream_syncs);
    try std.testing.expectEqual(@as(usize, 12), Fake.async_copies);
    try std.testing.expectEqual(@as(usize, 2), Fake.event_syncs);
    var ref_c: [p * D]u16 = undefined;
    var ref_s: [p * D]u16 = undefined;
    rope(&ref_c, &ref_s, gw, p);
    try std.testing.expectEqual(toBf16(2 * (pixels[0] - 0.5)), p_mem[0]);
    try std.testing.expectEqual(toBf16(2 * (pixels[pixels.len - 1] - 0.5)), p_mem[pixels.len - 1]);
    try std.testing.expectEqualSlices(u16, &ref_c, std.mem.bytesAsSlice(u16, &c_mem));
    try std.testing.expectEqualSlices(u16, &ref_s, std.mem.bytesAsSlice(u16, &s_mem));
    const got_ids = std.mem.bytesAsSlice(i32, &i_mem);
    for (0..p) |i| {
        try std.testing.expectEqual(@as(i32, @intCast(i % gw)), got_ids[i]);
        try std.testing.expectEqual(@as(i32, @intCast(wts.tower_table_rows + i / gw)), got_ids[p + i]);
    }
    if (tw.stage) |*buf| buf.free();
    try std.testing.expectEqual(@as(usize, 3), Fake.event_syncs);
    try std.testing.expectEqual(@as(usize, 1), Fake.host_frees);
    try std.testing.expectEqual(before_retained, cuda.copy_source.retained());
}
