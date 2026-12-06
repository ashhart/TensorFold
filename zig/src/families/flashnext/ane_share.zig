//! The shared expert's Neural Engine prompt share: admission, the per-layer program maker and the shape.
const std = @import("std");
const mtl = @import("metal");
const ane = mtl.ane;
const fz = @import("replay.zig");
const share_mod = mtl.ane_share;

/// One fp16 plane covers 128 rows of a prompt pass; a chunk runs ceil(rows/128) slices.
pub const width = share_mod.width;
/// Prompt chunks reach PMAX rows: enough 128-row slices to cover every chunk.
pub const slices: u32 = @intCast(@divExact(fz.PMAX, width));
/// The shared expert's activation width.
pub const intermediate = 640;

pub const Share = share_mod.Share;

pub fn bytes(columns: u32) u64 {
    return share_mod.Share.bytes(shape(columns));
}

pub fn admissionBytes(columns: u32) !u64 {
    return share_mod.Share.admissionBytes(shape(columns), slices, 0);
}

pub fn totalBytes(columns: u32, overhead: ?u64) !u64 {
    return share_mod.Share.totalBytes(shape(columns), slices, 0, overhead);
}

pub fn cacheBytes(s: *const Share) !u64 {
    return s.cacheBytes(@import("ane_policy.zig").build_runtime_overhead);
}

fn shapeFor(s: @import("flashnext_memory").shape.Shape, columns: u32) share_mod.Shape {
    return .{ .input = @intCast(s.hidden), .output = 2 * columns, .layers = @intCast(s.layers), .weights = 2 * @as(usize, columns) * s.hidden };
}

fn shape(columns: u32) share_mod.Shape {
    return shapeFor(@import("flashnext_memory").shape.flashnext_125b, columns);
}

pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, model: *fz.Model, columns: u32) !*Share {
    const s = model.r.shape;
    if (!@import("ane_policy.zig").requested(columns, s.shared_width)) return error.BadAneShare;
    var ctx = Ctx.init(model, columns);
    defer ctx.deinit();
    return share_mod.Share.init(a, device, queue, &ctx, layer, shapeFor(s, columns), columns, slices, false);
}

/// Makers run on build_threads threads at once: each allocates only from its own scratch, never the engine's arena.
pub const Ctx = struct {
    model: *fz.Model,
    columns: u32,
    scratch: [share_mod.build_threads]std.heap.ArenaAllocator,

    pub fn init(model: *fz.Model, columns: u32) Ctx {
        return .{ .model = model, .columns = columns, .scratch = @splat(std.heap.ArenaAllocator.init(std.heap.page_allocator)) };
    }

    pub fn deinit(ctx: *Ctx) void {
        for (&ctx.scratch) |*s| s.deinit();
    }

    /// Build thread `thread`'s own scratch, emptied of its previous layer.
    pub fn scratchFor(ctx: *Ctx, thread: usize) std.mem.Allocator {
        _ = ctx.scratch[thread].reset(.retain_capacity);
        return ctx.scratch[thread].allocator();
    }
};

/// One layer's program: dequant the shared expert's gate and up rows the share owns, then compile the projection slice.
fn layer(ctx_any: *anyopaque, thread: usize, layer_index: usize) !ane.Program {
    const ctx: *Ctx = @ptrCast(@alignCast(ctx_any));
    const a = ctx.scratchFor(thread);
    const h = ctx.model.r.shape.hidden;
    const cols = ctx.columns;
    const weights = try ane.Blob.init(a, &.{2 * cols * h});
    defer weights.deinit(a);
    const mil = try ane.gateUpSlice(a, h, cols, width, weights.offsets[0]);
    defer a.free(mil);
    const w1 = weights.values(0, 2 * cols * h);
    const L = &ctx.model.layers[layer_index];
    const sw = @import("tfq3_dispatch.zig").sharedWidths(L.xw);
    try dequant(L.ex[6..9], cols, h, sw[0], sw[1], w1[0 .. cols * h]);
    try dequant(L.ex[9..12], cols, h, sw[0], sw[1], w1[cols * h ..]);
    return ane.Program.init(mil, weights.bytes);
}

/// The first `cols` rows of a `bits`/`group` affine weight (w = s*q + b as qmmw_nax dequantw), fp16 [cols][k].
fn dequant(w: []const fz.Buf, cols: usize, k: usize, bits: u32, group: u32, out: []f16) !void {
    if (cols % 64 != 0 or out.len != cols * k or bits == 0 or group == 0 or k % group != 0) return error.BadAneShare;
    const WPR = k * bits / 8; // bytes a row
    const WQ = k * bits / 32; // u32 words a row
    const KG = k / group; // scale/bias elements a row
    if (k * bits % 8 != 0 or k * bits % 32 != 0) return error.BadAneShare;
    if (w[0].b.length() < w[0].off + cols * WPR or w[1].b.length() < w[1].off + cols * KG * 2 or w[2].b.length() < w[2].off + cols * KG * 2) return error.BadAneShare;
    const wq = std.mem.bytesAsSlice(u32, w[0].b.contents()[w[0].off .. w[0].off + cols * WPR]);
    const scales = std.mem.bytesAsSlice(u16, w[1].b.contents()[w[1].off .. w[1].off + cols * KG * 2]);
    const biases = std.mem.bytesAsSlice(u16, w[2].b.contents()[w[2].off .. w[2].off + cols * KG * 2]);
    const mask: u64 = (@as(u64, 1) << @intCast(bits)) - 1;
    for (0..cols) |row| for (0..KG) |g| {
        const scale: f32 = @bitCast(@as(u32, scales[row * KG + g]) << 16);
        const bias: f32 = @bitCast(@as(u32, biases[row * KG + g]) << 16);
        const wr = wq[row * WQ ..][0..WQ];
        for (0..group) |j| {
            const bit = (g * group + j) * bits;
            const wi = bit / 32;
            const v: u64 = @as(u64, wr[wi]) | @as(u64, if (bit % 32 + bits > 32) wr[wi + 1] else 0) << 32;
            out[row * k + g * group + j] = @floatCast(scale * @as(f32, @floatFromInt((v >> @intCast(bit % 32)) & mask)) + bias);
        }
    };
}
