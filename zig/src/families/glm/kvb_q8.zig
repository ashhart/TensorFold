//! Intact 8-bit/64 kv_b decode/verify absorb and unabsorb dispatchers.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const frags = @import("../../core/frags.zig");

pub const Sources = struct {
    absorb: []u8,
    absorb_tp: []u8,

    pub fn init(device: mtl.Device, gpa: std.mem.Allocator) !Sources {
        const absorb = try frags.source(device, gpa, "#define GLM_KV_BITS 8\n" ++ sources.glm_absorb_nax);
        errdefer gpa.free(absorb);
        const absorb_tp = try frags.source(device, gpa, "#define GLM_HEADS 32\n#define GLM_KV_BITS 8\n" ++ sources.glm_absorb_nax);
        return .{ .absorb = absorb, .absorb_tp = absorb_tp };
    }

    pub fn deinit(self: *const Sources, gpa: std.mem.Allocator) void {
        gpa.free(self.absorb);
        gpa.free(self.absorb_tp);
    }

    pub fn fill(self: *const Sources, device: mtl.Device, jobs: anytype, out: *mtl.Pipeline, out_tp: *mtl.Pipeline, pair: *[2]mtl.Pipeline) void {
        jobs[0] = .{ .device = device, .source = self.absorb, .names = &.{"glm_absorb_nax"}, .out = @as(*[1]mtl.Pipeline, out) };
        jobs[1] = .{ .device = device, .source = sources.glm_kvb_q8, .names = &.{ "glm_absorb_8b", "glm_unabsorb_8b" }, .out = pair };
        jobs[2] = .{ .device = device, .source = self.absorb_tp, .names = &.{"glm_absorb_nax"}, .out = @as(*[1]mtl.Pipeline, out_tp) };
    }
};

pub const Kv8Args = extern struct {
    stride: u32,
    heads: u32,
    rows: u32,
    k: u32,
    n: u32,
    per_head: u32,
    row_off: u32,
};

/// Dispatch intact 8-bit/64 kv_b absorb for decode/verify.
pub fn absorb8(k: anytype, e: mtl.ComputeEncoder, q: anytype, in: anytype, out: anytype, stride: u32, heads: u32, rows: u32, nope: u32, latent: u32, per_head: u32) void {
    std.debug.assert(latent % 32 == 0);
    e.setPipeline(k.absorb_8b);
    inline for (.{ q.w, q.s, q.b, in, out }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(Kv8Args{ .stride = stride, .heads = heads, .rows = rows, .k = nope, .n = latent, .per_head = per_head, .row_off = 0 }, 5);
    e.dispatchGroups(mtl.Size.of(1, (latent + 31) / 32, heads), mtl.Size.of(32 * rows, 1, 1));
}

/// Dispatch intact 8-bit/64 kv_b unabsorb for decode/verify.
pub fn unabsorb8(k: anytype, e: mtl.ComputeEncoder, q: anytype, in: anytype, out: anytype, heads: u32, rows: u32, latent: u32, v_dim: u32, per_head: u32, row_off: u32) void {
    e.setPipeline(k.unabsorb_8b);
    inline for (.{ q.w, q.s, q.b, in, out }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(Kv8Args{ .stride = heads * latent, .heads = heads, .rows = rows, .k = latent, .n = v_dim, .per_head = per_head, .row_off = row_off }, 5);
    e.dispatchGroups(mtl.Size.of(1, (v_dim + 3) / 4, heads), mtl.Size.of(32 * rows, 1, 1));
}

/// Dispatch intact 4-bit or 8-bit kv_b absorb for decode/verify.
pub fn absorbKv(k: anytype, e: mtl.ComputeEncoder, q: anytype, in: anytype, out: anytype, stride: u32, heads: u32, rows: u32, nope: u32, latent: u32, per_head: u32) void {
    if (q.bits == 8) return absorb8(k, e, q, in, out, stride, heads, rows, nope, latent, per_head);
    e.setPipeline(k.absorb);
    inline for (.{ q.w, q.s, q.b, in, out }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(stride, 5);
    e.setValue(heads, 6);
    e.dispatchGroups(mtl.Size.of(1, latent / 64, rows * heads), mtl.Size.of(64, 1, 1));
}

/// Dispatch intact 4-bit or 8-bit kv_b unabsorb for decode/verify.
pub fn unabsorbKv(k: anytype, e: mtl.ComputeEncoder, q: anytype, in: anytype, out: anytype, heads: u32, rows: u32, latent: u32, v_dim: u32, per_head: u32, row_off: u32) void {
    if (q.bits == 8) return unabsorb8(k, e, q, in, out, heads, rows, latent, v_dim, per_head, row_off);
    e.setPipeline(k.unabsorb);
    inline for (.{ q.w, q.s, q.b, in, out }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(heads, 5);
    e.dispatchGroups(mtl.Size.of(1, v_dim / 4, rows * heads), mtl.Size.of(32, 1, 1));
}
