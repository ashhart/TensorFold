//! CUDA vision hooks for DeepSeek-V4.1 (0074): rank-0 image row injection, Engram keep mask, and MoE bias_vl split/merge.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const calls = @import("block_calls.zig");
const run = @import("run.zig");
const fwd = @import("forward.zig");
const hooks = @import("forward_hooks.zig");
const image_opts = @import("image_opts.zig");

/// Rank-0 device buffer holding concatenated BF16 [total_rows, D] image embeddings for one prompt.
pub const Rows = struct {
    buf: cuda.DeviceBuffer,
    n_rows: usize,
    dim: usize,

    pub fn fromImages(d: *const cuda.Driver, stream: cuda.Stream, images: []const lanes.stream.Image, dim: usize) !Rows {
        var total_rows: usize = 0;
        for (images) |im| total_rows += im.tokens;
        const row_bytes = dim * 2;
        const total_bytes = total_rows * row_bytes;
        var buf = try cuda.DeviceBuffer.alloc(d, @max(total_bytes, 256));
        errdefer buf.free();
        var off: usize = 0;
        for (images) |im| {
            const bytes = std.mem.sliceAsBytes(im.pixels);
            const need = @as(usize, im.tokens) * row_bytes;
            if (bytes.len < need) return error.BadImageRows;
            try buf.uploadAsync(off, bytes[0..need], stream.handle);
            off += need;
        }
        try stream.synchronize();
        return .{ .buf = buf, .n_rows = total_rows, .dim = dim };
    }

    pub fn deinit(r: *Rows) void {
        r.buf.free();
    }
};

/// Cached split/merge row-index map on device (reused across layers/segments, ~8 KiB for 2048 rows).
var g_map_buf: ?cuda.DeviceBuffer = null;
var g_map_cap: usize = 0;
var g_map_host: [8192]i32 = undefined;

fn ensureMap(d: *const cuda.Driver, stream: cuda.Stream, ids: []const u32) !u64 {
    const n = ids.len;
    if (n > g_map_host.len) return error.ImageSegmentTooLong;
    var img_i: i32 = 0;
    var txt_i: i32 = 0;
    for (ids, 0..) |id, i| {
        if (image_opts.isVid(id)) {
            g_map_host[i] = img_i;
            img_i += 1;
        } else {
            g_map_host[i] = -1 - txt_i;
            txt_i += 1;
        }
    }
    const need_bytes = @max(n * 4, 256);
    if (g_map_buf == null or g_map_cap < need_bytes) {
        if (g_map_buf) |*b| b.free();
        g_map_buf = null;
        g_map_buf = try cuda.DeviceBuffer.alloc(d, need_bytes);
        g_map_cap = need_bytes;
    }
    try g_map_buf.?.uploadAsync(0, std.mem.sliceAsBytes(g_map_host[0..n]), stream.handle);
    return g_map_buf.?.ptr;
}

fn fill(v: *anyopaque, s: cuda.Stream, ids: []const u32, rows: u64, D: usize) anyerror!void {
    _ = v;
    _ = s;
    _ = ids;
    _ = rows;
    _ = D;
}

/// Rank-0 vision row injection called directly from forward_glue.zig (has `f.dev_ids` and `r.kernels`).
pub fn fillForward(f: *fwd.Forward, r: *run.Runner, vr_ptr: *anyopaque, rows: u64, D: usize) anyerror!void {
    const vr: *const Rows = @ptrCast(@alignCast(vr_ptr));
    if (f.ids.len == 0 or vr.n_rows == 0 or !image_opts.hasImage(f.ids)) return;
    const dev_ids = f.dev_ids orelse return error.MissingDevIds;
    try r.kernels.others(r.stream).visionFill(dev_ids.ptr, f.ids.len, @intCast(image_opts.VBASE), vr.buf.ptr, vr.n_rows, D, rows);
}

fn checkWindow(ids: []const u32) anyerror!void {
    if (image_opts.hasImage(ids)) return error.ImageInWindow;
}

fn keep(f: *fwd.Forward, r: *run.Runner, c: *const calls.Call) anyerror!void {
    const dev_ids = f.dev_ids orelse return error.MissingDevIds;
    const out_ptr = try r.tensorAddr(c.args[0].arg.t);
    try r.kernels.others(r.stream).imageKeep(dev_ids.ptr, f.ids.len, @intCast(image_opts.VBASE), out_ptr);
}

fn split(f: *fwd.Forward, r: *run.Runner, c: *const calls.Call, merge: bool) anyerror!void {
    const n = f.ids.len;
    const D: usize = f.cfg.hidden;
    const map_ptr = try ensureMap(r.d, r.stream, f.ids);
    const ops = r.kernels.others(r.stream);
    if (!merge) {
        const x_ptr = try r.tensorAddr(c.args[0].arg.t);
        const xi_ptr = try r.tensorAddr(c.args[1].arg.t);
        const xt_t = c.args[2].arg.t;
        const xt_ptr: u64 = if (xt_t.shape.len > 0 and xt_t.shape[0] > 0) try r.tensorAddr(xt_t) else 0;
        try ops.imageSplit(x_ptr, map_ptr, n, D, xi_ptr, xt_ptr);
    } else {
        const pi_ptr = try r.tensorAddr(c.args[0].arg.t);
        const pt_t = c.args[1].arg.t;
        const pt_ptr: u64 = if (pt_t.shape.len > 0 and pt_t.shape[0] > 0) try r.tensorAddr(pt_t) else 0;
        const out_ptr = try r.tensorAddr(c.args[2].arg.t);
        try ops.imageMerge(pi_ptr, pt_ptr, map_ptr, n, D, out_ptr);
    }
}

pub const hooks_table: hooks.Vision = .{
    .fill = fill,
    .checkWindow = checkWindow,
    .keep = keep,
    .split = split,
};
