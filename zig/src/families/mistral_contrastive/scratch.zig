//! Dynamically grown shared-memory Metal scratch buffers and f32/bf16 boundary helpers.
const std = @import("std");
const api = @import("engine_api");
const mtl = @import("metal");
const bf16 = @import("bf16_round").bits;
const cfg = @import("config.zig");
const wts = @import("weights.zig");
const kl = @import("kernels.zig");

pub const Scratch = struct {
    device: mtl.Device,
    row_cap: usize = 0,
    patch_cap: usize = 0,
    clip_cap: usize = 0,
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
    clip: mtl.Buffer = undefined,

    pub fn init(device: mtl.Device, spec: *const cfg.Spec, rows: usize, clip_rows: usize) !Scratch {
        var s = Scratch{ .device = device };
        try s.ensure(spec, rows, rows, clip_rows);
        return s;
    }

    pub fn bytesFor(spec: *const cfg.Spec, rows: usize, patch_rows: usize, clip_rows: usize) usize {
        const w = @max(spec.text_dim, spec.vision_dim);
        const inter = @max(spec.text_intermediate, spec.vision_intermediate);
        const per_row = w * 6 * 2 + inter * 2 * 2 + 4;
        const p_bytes = patch_rows * spec.patchCols() * 2;
        const c_bytes = clip_rows * spec.vision_dim * 2 * 2;
        return rows * per_row + p_bytes + c_bytes + 4096 * 2 + spec.projection_dim * 2;
    }

    pub fn ensure(s: *Scratch, spec: *const cfg.Spec, rows: usize, patch_rows: usize, clip_rows: usize) !void {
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
                .{ .ptr = &s.proj, .bytes = spec.projection_dim * 2 },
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
        if (clip_rows > s.clip_cap) {
            const ccap = @max(clip_rows, 64);
            const nb = try s.device.buffer(ccap * spec.vision_dim * 2, mtl.ResourceOptions.shared);
            if (s.clip_cap > 0) s.clip.deinit();
            s.clip = nb;
            s.clip_cap = ccap;
        }
    }

    pub fn deinit(s: *Scratch) void {
        if (s.row_cap > 0) {
            inline for (.{ &s.ids, &s.resid, &s.norm, &s.q, &s.k, &s.v, &s.attn, &s.gate, &s.up, &s.unfold, &s.pool, &s.proj }) |b| b.deinit();
        }
        if (s.patch_cap > 0) s.patches.deinit();
        if (s.clip_cap > 0) s.clip.deinit();
    }
};

pub fn runTransformerLayer(
    k: *const kl.Kernels,
    e: mtl.ComputeEncoder,
    l: wts.Layer,
    s: *const Scratch,
    rows: usize,
    dim: usize,
    heads: u32,
    eps: f32,
    theta: f32,
    causal: bool,
    gw: u32,
) void {
    k.rmsNorm(e, s.resid, 0, l.input_norm, s.norm, rows, dim, eps);
    k.gemm(e, l.q, s.norm, s.q, 0, rows);
    k.gemm(e, l.k, s.norm, s.k, 0, rows);
    k.gemm(e, l.v, s.norm, s.v, 0, rows);
    if (causal) {
        k.rope1d(e, s.q, rows, heads, theta);
        k.rope1d(e, s.k, rows, heads, theta);
    } else {
        k.rope2d(e, s.q, rows, gw, heads, theta);
        k.rope2d(e, s.k, rows, gw, heads, theta);
    }
    k.attn(e, causal, s.q, s.k, s.v, s.attn, rows, heads);
    k.gemm(e, l.o, s.attn, s.norm, 0, rows);
    k.addResidual(e, s.resid, 0, s.norm, rows * dim);

    k.rmsNorm(e, s.resid, 0, l.post_norm, s.norm, rows, dim, eps);
    k.gemm(e, l.gate, s.norm, s.gate, 0, rows);
    k.gemm(e, l.up, s.norm, s.up, 0, rows);
    k.swiglu(e, s.gate, s.up, s.gate, rows * l.gate.n);
    k.gemm(e, l.down, s.gate, s.norm, 0, rows);
    k.addResidual(e, s.resid, 0, s.norm, rows * dim);
}

pub fn uploadPixelsBf16(buf: mtl.Buffer, pixels: []const f32) void {
    const dst = buf.slice(u16, pixels.len);
    for (pixels, dst) |v, *slot| slot.* = bf16(v);
}

pub fn readNormalized(buf: mtl.Buffer, out: []f32) !void {
    for (buf.slice(u16, out.len), out) |bits, *slot| slot.* = @bitCast(@as(u32, bits) << 16);
    try api.embedding_vector.normalize(out);
}
