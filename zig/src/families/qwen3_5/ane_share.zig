//! The Neural Engine's share of a prompt pass's MLP: intermediate columns in fp16, run by a worker thread.
//! The ANE owns gate/up columns [0, columns) and returns them raw (gate in plane rows [0, C), up in
//! [C, 2C)); the GPU computes the remaining columns, every silu(gate)*up product in fp32, and the whole
//! down projection, so the share never holds a fp16 product or a long reduction. Programs, requests,
//! surfaces and the GPU<->worker event dance live in metal/ane_share.zig; this file owns the checkpoint
//! dequant and MIL choice.
const std = @import("std");
const mtl = @import("metal");
const ane = mtl.ane;
const cp = @import("core").checkpoint_metal;
const share_mod = @import("metal").ane_share;
const c = @import("config.zig");

/// One fp16 plane covers a whole prompt pass: batch_rows never exceeds the plane's 128 rows.
pub const width = share_mod.width;
pub const slices = 1;

pub const Share = share_mod.Share;

/// The fp16 weights a share holds: every layer's first `columns` gate and up rows.
pub fn bytes(columns: u32) u64 {
    return share_mod.Share.bytes(shape(columns));
}

/// Known persistent payload: program weights and both fp16 surfaces for the slice.
pub fn admissionBytes(columns: u32) !u64 {
    return share_mod.Share.admissionBytes(shape(columns), slices, 0);
}

/// An absent private build/runtime peak price refuses admission rather than silently pricing it at zero.
pub fn totalBytes(columns: u32, overhead: ?u64) !u64 {
    return share_mod.Share.totalBytes(shape(columns), slices, 0, overhead);
}

/// Reserve the full priced share less only the footprint growth observed across its successful construction.
pub fn cacheBytes(s: *const Share) !u64 {
    return s.cacheBytes(@import("ane_policy.zig").build_runtime_overhead);
}

fn shape(columns: u32) share_mod.Shape {
    return .{ .input = @intCast(c.hidden), .output = 2 * columns, .layers = @intCast(c.layers), .weights = 2 * @as(u64, columns) * c.hidden };
}

/// Every layer's program from the affine rows, then the worker that runs them.
pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, checkpoint: *const cp.Checkpoint, columns: u32) !*Share {
    if (columns == 0 or columns >= c.intermediate) return error.BadAneShare;
    var ctx: Ctx = .{ .a = a, .checkpoint = checkpoint, .columns = columns };
    return share_mod.Share.init(a, device, queue, &ctx, layer, shape(columns), columns, slices, false);
}

const Ctx = struct {
    a: std.mem.Allocator,
    checkpoint: *const cp.Checkpoint,
    columns: u32,
};

/// One layer's program: dequant the gate and up rows the share owns, then compile the projection slice.
fn layer(ctx_any: *anyopaque, thread: usize, layer_index: usize) !ane.Program {
    _ = thread;
    const ctx: *Ctx = @ptrCast(@alignCast(ctx_any));
    const h = c.hidden;
    const cols = ctx.columns;
    const weights = try ane.Blob.init(ctx.a, &.{ 2 * cols * h });
    defer weights.deinit(ctx.a);
    const mil = try ane.gateUpSlice(ctx.a, h, cols, width, weights.offsets[0]);
    defer ctx.a.free(mil);
    const w1 = weights.values(0, 2 * cols * h);
    var rows = Rows{ .a = ctx.a };
    defer rows.deinit();
    try dequant(&rows, ctx.checkpoint, layer_index, "gate_proj", cols, h, w1[0 .. cols * h]);
    try dequant(&rows, ctx.checkpoint, layer_index, "up_proj", cols, h, w1[cols * h ..]);
    return ane.Program.init(mil, weights.bytes);
}

/// A build thread's copies of the rows dequant reads: a projection's tensors stay in the checkpoint's files.
const Rows = struct {
    a: std.mem.Allocator,
    parts: [3][]align(16) u8 = .{ &.{}, &.{}, &.{} },

    /// The first `n` bytes of `name` (in the files, or held when the checkpoint kept it), in part `i`'s copy.
    fn read(r: *Rows, checkpoint: *const cp.Checkpoint, name: []const u8, i: usize, n: usize) ![]align(16) const u8 {
        if (r.parts[i].len < n) {
            if (r.parts[i].len > 0) r.a.free(r.parts[i]);
            r.parts[i] = &.{};
            r.parts[i] = try r.a.alignedAlloc(u8, .@"16", n);
        }
        const out = r.parts[i][0..n];
        if (checkpoint.tensors.get(name)) |t| {
            if (t.bytes < n) return error.BadAneShare;
            @memcpy(out, (t.buffer.contents() + t.offset)[0..n]);
        } else try checkpoint.read(name, 0, out);
        return out;
    }

    fn deinit(r: *Rows) void {
        for (r.parts) |p| if (p.len > 0) r.a.free(p);
    }
};

/// The first `cols` input columns of the first `rows` rows of an affine [n][k] weight, as fp16 [rows][cols].
fn dequant(r: *Rows, checkpoint: *const cp.Checkpoint, layer_index: usize, name: []const u8, rows: usize, cols: usize, out: []f16) !void {
    const space: []const u8 = if (checkpoint.has("language_model.model.embed_tokens.weight")) "language_model." else "";
    var names: [3][160]u8 = undefined;
    var full: [3][]const u8 = undefined;
    for ([_][]const u8{ "weight", "scales", "biases" }, &names, &full) |suffix, *buf, *f| f.* = try std.fmt.bufPrint(buf, "{s}model.layers.{d}.mlp.{s}.{s}", .{ space, layer_index, name, suffix });
    const shape0 = if (checkpoint.tensors.get(full[0])) |t| t.shape else (checkpoint.deferred.get(full[0]) orelse return error.BadAneShare).shape;
    const k = shape0[1] * 8;
    if (cols % 64 != 0 or cols > k or shape0[0] < rows or out.len != rows * cols) return error.BadAneShare;
    const words = std.mem.bytesAsSlice(u32, try r.read(checkpoint, full[0], 0, rows * k / 2));
    const scales = std.mem.bytesAsSlice(u16, try r.read(checkpoint, full[1], 1, rows * (k / 64) * 2));
    const biases = std.mem.bytesAsSlice(u16, try r.read(checkpoint, full[2], 2, rows * (k / 64) * 2));
    for (0..rows) |row| for (0..cols / 64) |g| {
        const scale: f64 = @as(f32, @bitCast(@as(u32, scales[row * (k / 64) + g]) << 16));
        const bias: f64 = @as(f32, @bitCast(@as(u32, biases[row * (k / 64) + g]) << 16));
        for (0..64) |j| {
            const code = (words[row * (k / 8) + g * 8 + j / 8] >> @intCast(4 * (j % 8))) & 15;
            out[row * cols + g * 64 + j] = @floatCast(@as(f64, @floatFromInt(code)) * scale + bias);
        }
    };
}
