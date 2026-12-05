//! Dynamically grown shared-memory Metal scratch buffers and concurrent layer helpers.
const std = @import("std");
const api = @import("engine_api");
const mtl = @import("metal");
const bf16 = @import("bf16_round").bits;
const cfg = @import("config.zig");
const wts = @import("weights.zig");
const kl = @import("kernels.zig");

pub const max_proj_rows: usize = 128;

pub const Scratch = struct {
    device: mtl.Device,
    row_cap: usize = 0,
    patch_cap: usize = 0,
    ids: mtl.Buffer = undefined,
    resid: mtl.Buffer = undefined,
    norm: mtl.Buffer = undefined,
    q: mtl.Buffer = undefined,
    k: mtl.Buffer = undefined,
    v: mtl.Buffer = undefined,
    attn: mtl.Buffer = undefined,
    gate: mtl.Buffer = undefined,
    up: mtl.Buffer = undefined,
    unfold: mtl.Buffer = undefined,
    pool: mtl.Buffer = undefined,
    proj: mtl.Buffer = undefined,
    patches: mtl.Buffer = undefined,

    pub fn init(device: mtl.Device, spec: *const cfg.Spec, rows: usize, patch_rows: usize) !Scratch {
        var s = Scratch{ .device = device };
        try s.ensure(spec, rows, patch_rows);
        return s;
    }

    pub fn bytesFor(spec: *const cfg.Spec, rows: usize, patch_rows: usize) usize {
        const w = @max(spec.text_dim, spec.vision_dim);
        const inter = @max(spec.text_intermediate, spec.vision_intermediate);
        const per_row = w * 6 * 2 + inter * 2 * 2 + spec.mergeCols() * 2 + 4;
        const p_bytes = patch_rows * spec.patchCols() * 2;
        return rows * per_row + p_bytes + spec.vision_dim * 2 + max_proj_rows * spec.projection_dim * 2;
    }

    pub fn ensure(s: *Scratch, spec: *const cfg.Spec, rows: usize, patch_rows: usize) !void {
        if (rows > s.row_cap) {
            const cap = @max(rows, 64);
            const w = @max(spec.text_dim, spec.vision_dim);
            const inter = @max(spec.text_intermediate, spec.vision_intermediate);
            const bufs = [_]struct { ptr: *mtl.Buffer, bytes: usize }{
                .{ .ptr = &s.ids, .bytes = cap * @sizeOf(u32) },
                .{ .ptr = &s.resid, .bytes = cap * w * 2 },
                .{ .ptr = &s.norm, .bytes = cap * w * 2 },
                .{ .ptr = &s.q, .bytes = cap * w * 2 },
                .{ .ptr = &s.k, .bytes = cap * w * 2 },
                .{ .ptr = &s.v, .bytes = cap * w * 2 },
                .{ .ptr = &s.attn, .bytes = cap * w * 2 },
                .{ .ptr = &s.gate, .bytes = cap * inter * 2 },
                .{ .ptr = &s.up, .bytes = cap * inter * 2 },
                .{ .ptr = &s.unfold, .bytes = cap * spec.mergeCols() * 2 },
                .{ .ptr = &s.pool, .bytes = spec.vision_dim * 2 },
                .{ .ptr = &s.proj, .bytes = max_proj_rows * spec.projection_dim * 2 },
            };
            const first = s.row_cap == 0;
            for (bufs) |b| {
                const nb = try s.device.buffer(b.bytes, mtl.ResourceOptions.shared);
                if (!first) b.ptr.deinit();
                b.ptr.* = nb;
            }
            s.row_cap = cap;
        }
        if (patch_rows > s.patch_cap) {
            const pcap = @max(patch_rows, 256);
            const nb = try s.device.buffer(pcap * spec.patchCols() * 2, mtl.ResourceOptions.shared);
            if (s.patch_cap > 0) s.patches.deinit();
            s.patches = nb;
            s.patch_cap = pcap;
        }
    }

    pub fn deinit(s: *Scratch) void {
        if (s.row_cap > 0) {
            inline for (.{ &s.ids, &s.resid, &s.norm, &s.q, &s.k, &s.v, &s.attn, &s.gate, &s.up, &s.unfold, &s.pool, &s.proj }) |b| b.deinit();
        }
        if (s.patch_cap > 0) s.patches.deinit();
    }
};

fn finishLayerMlp(k: *const kl.Kernels, e: mtl.ComputeEncoder, l: wts.Layer, s: *const Scratch, rows: usize, dim: usize, eps: f32) void {
    k.gemm(e, l.o, s.attn, s.norm, 0, rows);
    e.barrier();
    k.addResidual(e, s.resid, 0, s.norm, rows * dim);
    e.barrier();

    k.rmsNorm(e, s.resid, 0, l.post_norm, s.norm, rows, dim, eps);
    e.barrier();
    k.gemm(e, l.gate, s.norm, s.gate, 0, rows);
    k.gemm(e, l.up, s.norm, s.up, 0, rows);
    e.barrier();
    k.swiglu(e, s.gate, s.up, s.gate, rows * l.gate.n);
    e.barrier();
    k.gemm(e, l.down, s.gate, s.norm, 0, rows);
    e.barrier();
    k.addResidual(e, s.resid, 0, s.norm, rows * dim);
    e.barrier();
}

/// Concurrent bidirectional ViT layer across `batches` uniform frames of `frame_rows` patches each.
pub fn runVisionLayer(k: *const kl.Kernels, e: mtl.ComputeEncoder, l: wts.Layer, s: *const Scratch, frame_rows: usize, batches: usize, dim: usize, heads: u32, eps: f32, theta: f32, gw: u32) void {
    const rows = frame_rows * batches;
    k.rmsNorm(e, s.resid, 0, l.input_norm, s.norm, rows, dim, eps);
    e.barrier();
    k.gemm(e, l.q, s.norm, s.q, 0, rows);
    k.gemm(e, l.k, s.norm, s.k, 0, rows);
    k.gemm(e, l.v, s.norm, s.v, 0, rows);
    e.barrier();
    k.rope2d(e, s.q, rows, frame_rows, gw, heads, theta);
    k.rope2d(e, s.k, rows, frame_rows, gw, heads, theta);
    e.barrier();
    k.attnAt(e, false, s.q, s.k, s.v, s.attn, 0, frame_rows, heads, batches);
    e.barrier();
    finishLayerMlp(k, e, l, s, rows, dim, eps);
}

/// Concurrent causal text layer over packed sequences delimited by `ends` (total tokens = ends[ends.len - 1]).
pub fn runTextBatchLayer(k: *const kl.Kernels, e: mtl.ComputeEncoder, l: wts.Layer, s: *const Scratch, ends: []const u32, dim: usize, heads: u32, eps: f32, theta: f32) void {
    const rows: usize = ends[ends.len - 1];
    k.rmsNorm(e, s.resid, 0, l.input_norm, s.norm, rows, dim, eps);
    e.barrier();
    k.gemm(e, l.q, s.norm, s.q, 0, rows);
    k.gemm(e, l.k, s.norm, s.k, 0, rows);
    k.gemm(e, l.v, s.norm, s.v, 0, rows);
    e.barrier();
    var start: usize = 0;
    for (ends) |end_u32| {
        const end: usize = end_u32;
        const len = end - start;
        const off = start * dim * 2;
        k.rope1dAt(e, s.q, off, len, heads, theta);
        k.rope1dAt(e, s.k, off, len, heads, theta);
        start = end;
    }
    e.barrier();
    start = 0;
    for (ends) |end_u32| {
        const end: usize = end_u32;
        const len = end - start;
        const off = start * dim * 2;
        k.attnAt(e, true, s.q, s.k, s.v, s.attn, off, len, heads, 1);
        start = end;
    }
    e.barrier();
    finishLayerMlp(k, e, l, s, rows, dim, eps);
}

pub fn uploadPixelsBf16(buf: mtl.Buffer, pixels: []const f32) void {
    const dst = buf.slice(u16, pixels.len);
    const V = @Vector(8, u32);
    const F = @Vector(8, f32);
    const c_bias: V = @splat(0x7fff);
    const c_one: V = @splat(1);
    const c_shift: @Vector(8, u5) = @splat(16);
    var i: usize = 0;
    while (i + 8 <= pixels.len) : (i += 8) {
        const fv: F = pixels[i..][0..8].*;
        const uv: V = @bitCast(fv);
        const rounded = (uv +% c_bias +% ((uv >> c_shift) & c_one)) >> c_shift;
        inline for (0..8) |lane| dst[i + lane] = @truncate(rounded[lane]);
        // Preserve NaN quietening if any non-finite pixel slipped in.
        const is_nan = fv != fv;
        if (@reduce(.Or, is_nan)) {
            for (0..8) |lane| dst[i + lane] = bf16(pixels[i + lane]);
        }
    }
    while (i < pixels.len) : (i += 1) dst[i] = bf16(pixels[i]);
}

pub fn readNormalizedBatch(buf: mtl.Buffer, count: usize, dim: usize, out: []f32) !void {
    const raw = buf.slice(u16, count * dim);
    for (raw, out) |bits, *slot| slot.* = @bitCast(@as(u32, bits) << 16);
    for (0..count) |b| try api.embedding_vector.normalize(out[b * dim ..][0..dim]);
}

pub fn readNormalized(buf: mtl.Buffer, out: []f32) !void {
    return readNormalizedBatch(buf, 1, out.len, out);
}
