//! Device ownership, upload and qmmf packing for a dense recipe's validated BF16 tensor views.
const std = @import("std");
const cuda = @import("cuda");
const Tensor = @import("core").checkpoint_host.Tensor;
const Allocator = std.mem.Allocator;
const Buffer = cuda.DeviceBuffer;

pub const Buffers = struct {
    list: std.ArrayList(Buffer) = .empty,

    pub fn deinit(b: *Buffers, a: Allocator) void {
        for (b.list.items) |*buf| buf.free();
        b.list.deinit(a);
    }

    fn alloc(b: *Buffers, a: Allocator, d: *const cuda.Driver, len: usize) !Buffer {
        try b.list.ensureUnusedCapacity(a, 1);
        const buf = try Buffer.alloc(d, len);
        b.list.appendAssumeCapacity(buf);
        return buf;
    }
};

pub const Loader = struct {
    a: Allocator,
    buffers: *Buffers,
    s: cuda.Stream,
    pack: *const cuda.modelopt.Packer,
    stage: Buffer,

    /// Contiguous BF16 tensors copied in order, for embeddings, norms and fused biases.
    pub fn raw(l: Loader, tensors: []const Tensor) !u64 {
        var len: usize = 0;
        for (tensors) |t| len += t.bytes.len;
        const b = try l.buffers.alloc(l.a, l.s.d, len);
        try upload(b, tensors);
        return b.ptr;
    }

    /// BF16 projections with common input width k stacked in given output-row order.
    pub fn lane(l: Loader, tensors: []const Tensor, k: usize) !cuda.qmmf.Weight {
        var n: usize = 0;
        for (tensors) |t| {
            std.debug.assert(t.rank == 2 and t.shape[1] == k and t.dtype == .bf16);
            n += t.shape[0];
        }
        try upload(l.stage, tensors);
        const b = try l.buffers.alloc(l.a, l.s.d, cuda.modelopt.padded(n) * k * 2);
        try l.pack.bf16Lane(l.s, l.stage.ptr, b.ptr, n, k);
        try l.s.synchronize(); // the next projection reuses the upload buffer
        return cuda.modelopt.bf16Weight(b.ptr, n, k);
    }

    pub fn settle(l: Loader) void {
        cuda.completion.drain(l.s.d, l.s, "dense BF16 packing did not drain before its buffers were freed");
        cuda.completion.drain(l.s.d, .{ .d = l.s.d, .handle = null }, "dense BF16 uploads did not drain before their buffers were freed");
    }

    fn upload(b: Buffer, tensors: []const Tensor) !void {
        var at: usize = 0;
        for (tensors) |t| {
            try b.upload(at, t.bytes);
            at += t.bytes.len;
        }
    }
};
