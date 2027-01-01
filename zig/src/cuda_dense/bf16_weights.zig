//! Device ownership, upload and qmmf packing for a dense recipe's validated BF16 tensor views.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const Tensor = core.checkpoint_host.Tensor;
const pq = core.quant.pack_quantized;
const Allocator = std.mem.Allocator;
const Buffer = cuda.DeviceBuffer;

pub const Buffers = struct {
    list: std.ArrayList(Buffer) = .empty,

    pub fn deinit(b: *Buffers, a: Allocator) void {
        for (b.list.items) |*buf| buf.free();
        b.list.deinit(a);
    }

    pub fn alloc(b: *Buffers, a: Allocator, d: *const cuda.Driver, len: usize) !Buffer {
        try b.list.ensureUnusedCapacity(a, 1);
        const buf = try Buffer.alloc(d, len);
        b.list.appendAssumeCapacity(buf);
        return buf;
    }
};

/// One projection of a lane: BF16 as stored, or packed integer weights expanded on the host to their exact BF16.
pub const Part = union(enum) {
    stored: Tensor,
    expanded: pq.Host,

    /// The BF16 bytes the part takes on the device.
    pub fn bytes(p: Part) usize {
        return switch (p) {
            .stored => |t| t.bytes.len,
            .expanded => |h| h.n * h.k * 2,
        };
    }
};

pub const Loader = struct {
    a: Allocator,
    buffers: *Buffers,
    s: cuda.Stream,
    pack: *const cuda.modelopt.Packer,
    stage: Buffer,
    round: ?*const @import("nvfp4_draft.zig").Rounder = null, // lane() packs NVFP4 instead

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
        if (l.round) |r| return r.lane(l, n, k);
        const b = try l.buffers.alloc(l.a, l.s.d, cuda.modelopt.padded(n) * k * 2);
        try l.pack.bf16Lane(l.s, l.stage.ptr, b.ptr, n, k);
        try l.s.synchronize(); // the next projection reuses the upload buffer
        return cuda.modelopt.bf16Weight(b.ptr, n, k);
    }

    /// `lane` over parts with common input width k; `host` holds one expanded part at a time.
    pub fn parts(l: Loader, ps: []const Part, k: usize, host: []u16) !cuda.qmmf.Weight {
        std.debug.assert(l.round == null); // only lane() rounds
        var n: usize = 0;
        var at: usize = 0;
        for (ps) |p| {
            const bytes = switch (p) {
                .stored => |t| blk: {
                    std.debug.assert(t.rank == 2 and t.shape[1] == k and t.dtype == .bf16);
                    n += t.shape[0];
                    break :blk t.bytes;
                },
                .expanded => |h| blk: {
                    std.debug.assert(h.k == k);
                    n += h.n;
                    const out = host[0 .. h.n * h.k];
                    try pq.expand(h, out);
                    break :blk std.mem.sliceAsBytes(out);
                },
            };
            try l.stage.upload(at, bytes); // a synchronous copy: `host` is free for the next part
            at += bytes.len;
        }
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
