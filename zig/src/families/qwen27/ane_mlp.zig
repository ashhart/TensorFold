//! The Neural Engine's share of each layer's MLP for prompt chunks: a column slice in fp16, run by a worker.
//! Programs, requests, surfaces and the GPU<->worker event dance live in metal/ane_share.zig; this file owns
//! the 27B's checkpoint dequant and its gate/up/down MIL.
const std = @import("std");
const mtl = @import("metal");
const ane = mtl.ane;
const cp = @import("core").checkpoint_metal;
const Lane = @import("core").segments.Lane;
const share_mod = @import("metal").ane_share;
const Config = @import("config.zig").Config;

/// Program rows: 128 rows of a prompt pass a call, zero past its last (rows never depend on each other).
pub const width = share_mod.width;
pub const max_slices = share_mod.max_slices;

/// The 27B's share keeps its own face on the generic share so its call sites do not move.
pub const Share = struct {
    inner: *share_mod.Share,
    /// Intermediate columns [0, columns) of every layer's MLP run on the Neural Engine; the GPU computes the rest.
    columns: u32,
    slices: u32,
    inputs: []ane.Surface,
    outputs: []ane.Surface,
    /// The down projection's fp32 partial sums over the GPU's columns, [slices * 128][hidden].
    partial: mtl.Buffer,
    /// With TF_Q27_PROFILE on: the Neural Engine worker's wall seconds the round waited on.
    gpu_seconds: f64 = 0,
    /// The process-footprint growth seen while the programs compiled; re-measured by the server after warm-up.
    footprint_growth: ?u64 = null,

    /// The fp16 weights a share of `columns` holds: every layer's gate, up and down over those columns.
    pub fn bytes(c: Config, columns: u32) u64 {
        return 3 * @as(u64, columns) * c.hidden * 2 * c.layers;
    }

    /// Known persistent payload: program weights, fp32 partials and both fp16 surfaces for every slice.
    pub fn admissionBytes(c: Config, columns: u32, slices: u32) !u64 {
        if (columns == 0 or slices == 0 or slices > max_slices) return error.BadAneShare;
        const mul = std.math.mul;
        const weights = try mul(u64, try mul(u64, try mul(u64, 6, columns), c.hidden), c.layers);
        const buffers = try mul(u64, try mul(u64, try mul(u64, slices, width), c.hidden), 8);
        return std.math.add(u64, weights, buffers);
    }

    /// An absent private build/runtime peak price refuses admission rather than silently pricing it at zero.
    pub fn totalBytes(c: Config, columns: u32, slices: u32, overhead: ?u64) !u64 {
        const known = try admissionBytes(c, columns, slices);
        return std.math.add(u64, known, overhead orelse return error.MissingAneOverhead);
    }

    /// Reserve the full priced share less only the footprint growth observed across its successful construction.
    pub fn cacheBytes(s: *const Share, c: Config) !u64 {
        const total = try totalBytes(c, s.columns, s.slices, @import("ane_policy.zig").build_runtime_overhead);
        return total -| (s.footprint_growth orelse s.inner.footprint_growth orelse 0);
    }

    /// Every layer's program from the affine rows (w = q * scale + bias, rounded once to fp16), columns [0, c).
    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, checkpoint: *const cp.Checkpoint, c: Config, columns: u32, slices: u32) !*Share {
        if (columns == 0 or columns % 64 != 0 or columns > c.intermediate or slices == 0 or slices > max_slices) return error.BadAneShare;
        var ctx: Ctx = .{ .a = a, .checkpoint = checkpoint, .columns = columns, .hidden = c.hidden };
        const inner = try share_mod.Share.init(a, device, queue, &ctx, layer, shape(c, columns), columns, slices, true);
        errdefer inner.deinit();
        const s = try a.create(Share);
        s.* = .{ .inner = inner, .columns = columns, .slices = slices, .inputs = inner.inputs, .outputs = inner.outputs, .partial = inner.partial.?, .footprint_growth = inner.footprint_growth };
        return s;
    }

    pub fn deinit(s: *Share) void {
        const a = s.inner.allocator;
        s.inner.deinit();
        a.destroy(s);
    }

    /// A prompt pass's rows the share takes at most: its slices of 128.
    pub fn capacity(s: *const Share) u32 {
        return s.inner.capacity();
    }

    /// Queue the layer on each used slice; GPU signals input readiness and waits for the ANE output.
    pub fn next(s: *Share, layer_index: usize, used: u32) [2]u64 {
        return s.inner.next(layer_index, used);
    }

    /// Signals `value` at the buffer's end and commits it, then opens the next behind the fence.
    pub fn signal(s: *Share, lane: *Lane, value: u64) !void {
        return s.inner.signal(lane, value);
    }

    /// The lane's later work waits for `value` (the program's output), between its encoders.
    pub fn wait(s: *Share, lane: *Lane, value: u64) void {
        s.inner.wait(lane, value);
    }

    /// After a prompt chunk: the handoff buffers finished without error and the programs ran.
    pub fn drain(s: *Share) !void {
        try s.inner.drain();
        s.gpu_seconds = s.inner.gpu_seconds;
    }
};

/// The share's programs, requests and worker, built for this checkpoint's gate/up/down columns [0, columns).
pub fn shape(c: Config, columns: u32) share_mod.Shape {
    return .{ .input = @intCast(c.hidden), .output = @intCast(c.hidden), .layers = @intCast(c.layers), .weights = 3 * @as(u64, columns) * c.hidden };
}

const Ctx = struct {
    a: std.mem.Allocator,
    checkpoint: *const cp.Checkpoint,
    columns: u32,
    hidden: usize,
};

/// One layer's program: dequant its three projections' first `columns`, then compile the MLP slice.
fn layer(ctx_any: *anyopaque, thread: usize, layer_index: usize) !ane.Program {
    _ = thread;
    const ctx: *Ctx = @ptrCast(@alignCast(ctx_any));
    const columns = ctx.columns;
    const h = ctx.hidden;
    const weights = try ane.Blob.init(ctx.a, &.{ 2 * columns * h, h * columns });
    defer weights.deinit(ctx.a);
    const mil = try ane.mlpSlice(ctx.a, h, columns, share_mod.width, weights.offsets[0], weights.offsets[1]);
    defer ctx.a.free(mil);
    const w1 = weights.values(0, 2 * columns * h);
    var rows = Rows{ .a = ctx.a };
    defer rows.deinit();
    try dequant(&rows, ctx.checkpoint, layer_index, "gate_proj", columns, h, w1[0 .. columns * h]);
    try dequant(&rows, ctx.checkpoint, layer_index, "up_proj", columns, h, w1[columns * h ..]);
    try dequant(&rows, ctx.checkpoint, layer_index, "down_proj", h, columns, weights.values(1, h * columns));
    return ane.Program.init(mil, weights.bytes);
}

/// A build thread's copies of the rows dequant reads: a projection's tensors stay in the checkpoint's files.
const Rows = struct {
    a: std.mem.Allocator,
    parts: [3][]align(16) u8 = .{ &.{}, &.{}, &.{} },

    /// The first `bytes` of `name` (in the files, or held when the checkpoint kept it), in part `i`'s copy.
    fn read(r: *Rows, checkpoint: *const cp.Checkpoint, name: []const u8, i: usize, bytes: usize) ![]align(16) const u8 {
        if (r.parts[i].len < bytes) {
            if (r.parts[i].len > 0) r.a.free(r.parts[i]);
            r.parts[i] = &.{};
            r.parts[i] = try r.a.alignedAlloc(u8, .@"16", bytes);
        }
        const out = r.parts[i][0..bytes];
        if (checkpoint.tensors.get(name)) |t| {
            if (t.bytes < bytes) return error.BadAneShare;
            @memcpy(out, (t.buffer.contents() + t.offset)[0..bytes]);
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
