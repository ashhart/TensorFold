const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! A contiguous sequence whose fixed buffers are views of one reused block.
        const std = @import("std");
        const cuda = @import("cuda");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const prompt = @import("cuda_prompt.zig").NS(S);
        const Engine = prompt.Engine;
        const Seq = prompt.Seq;
        const linear_n = wt.linear_n;
        const attn_n = wt.attn_n;
        const ple_tail_n = wt.ple_tail_n;
        const wide = wt.wide;
        const vocab = wt.vocab;
        const sizes = @import("cuda_seq_bytes.zig").NS(S);
        const Heads = @import("cuda_heads.zig").NS(S).Heads;
        const Parts = @import("cuda_lane_parts.zig").Parts;

        /// A sequence's fixed-size buffers in one block (newSeqIn) at heads `h`.
        pub fn seqPartsBytes(h: Heads) usize {
            const a = std.mem.alignForward;
            return linear_n * a(usize, sizes.convBytes(h), 256) + linear_n * a(usize, sizes.stateBytes(h), 256) + a(usize, ple_tail_n * wide * 2, 256);
        }

        /// Total bytes for a sequence's contiguous KV/index/pooled caches packed into one 256-byte-aligned block.
        pub fn kvPartsBytes(cap: usize, h: Heads) usize {
            const a = std.mem.alignForward;
            return attn_n * (2 * a(usize, sizes.kvBytes(cap, h), 256) + a(usize, sizes.indexBytes(cap), 256) + a(usize, sizes.pooledBytes(cap), 256));
        }

        /// `n` borrowed views of `len` bytes from `p` on, 256-byte aligned (the block stays its owner's).
        fn viewsAt(gpa: std.mem.Allocator, d: *const cuda.Driver, p: *u64, n: usize, len: usize) ![]cuda.DeviceBuffer {
            const bs = try gpa.alloc(cuda.DeviceBuffer, n);
            for (bs) |*b| b.* = viewAt(d, p, len);
            return bs;
        }

        fn viewAt(d: *const cuda.Driver, p: *u64, len: usize) cuda.DeviceBuffer {
            const b: cuda.DeviceBuffer = .{ .d = d, .ptr = p.*, .len = len, .borrowed = true };
            p.* += std.mem.alignForward(usize, len, 256);
            return b;
        }

        /// Drains the engine stream before destroying held decode/window graphs; skips drain when none are held.
        fn clearGraphs(e: *Engine) !void {
            const held_round = e.round_graph.exec != null;
            const held_win = e.graphs.hasHeld();
            if (!held_round and !held_win) return;
            const d = cuda.keyed_graph.drain(e.stream.*);
            if (d.drained) {
                if (held_round) e.round_graph.clear();
                if (held_win) e.graphs.clear(e.gpa);
            }
            if (d.err) |err| return err;
        }

        /// A contiguous sequence whose fixed buffers are views of `block` and KV caches are views of `kv_block`.
        pub fn newSeqInWithKv(e: *Engine, cap: usize, block: cuda.DeviceBuffer, kv_block: cuda.DeviceBuffer) !Seq {
            if (block.len < seqPartsBytes(e.heads) or kv_block.len < kvPartsBytes(cap, e.heads)) return error.UnexpectedTensor;
            try clearGraphs(e);
            if (cap == 0 or cap > prompt.max_tokens) return error.UnexpectedTensor;
            _ = try prompt.seqBytesPaged(cap, 0, e.heads);
            var seq: Seq = .{
                .gen = @import("cuda_window_graph.zig").NS(S).nextGen(),
                .stream = e.stream.*,
                .heads = e.heads,
                .conv = &.{},
                .state = &.{},
                .kc = &.{},
                .vc = &.{},
                .ikc = &.{},
                .pooled = &.{},
                .tail = .{ .d = e.driver, .ptr = 0, .len = 0 },
                .history = .{ e.eos, e.eos },
                .fed = 0,
                .logits = &.{},
                .cap = cap,
            };
            errdefer seq.deinit(e.gpa);
            seq.logits = try e.gpa.alloc(u8, vocab * 2);
            try e.stream.d.check(e.stream.d.api.cuMemsetD8Async(block.ptr, 0, seqPartsBytes(e.heads), e.stream.handle), "cuMemsetD8Async");
            var at = block.ptr;
            seq.conv = try viewsAt(e.gpa, e.driver, &at, linear_n, sizes.convBytes(e.heads));
            seq.state = try viewsAt(e.gpa, e.driver, &at, linear_n, sizes.stateBytes(e.heads));
            seq.tail = viewAt(e.driver, &at, ple_tail_n * wide * 2);
            var kat = kv_block.ptr;
            seq.kc = try viewsAt(e.gpa, e.driver, &kat, attn_n, sizes.kvBytes(cap, e.heads));
            seq.vc = try viewsAt(e.gpa, e.driver, &kat, attn_n, sizes.kvBytes(cap, e.heads));
            seq.ikc = try viewsAt(e.gpa, e.driver, &kat, attn_n, sizes.indexBytes(cap));
            seq.qsa_int8 = e.batch_k.qsa_int8 != null;
            seq.pooled = try viewsAt(e.gpa, e.driver, &kat, attn_n, sizes.pooledBytes(cap));
            return seq;
        }

        /// Open a contiguous sequence using pooled fixed and KV blocks when available (carveout uses newSeqIn).
        pub fn openPooled(e: *Engine, gpa: std.mem.Allocator, parts: *Parts, cap: usize, part_seq: *?cuda.DeviceBuffer, part_kv: *?cuda.DeviceBuffer) !Seq {
            if (cap == 0 or cap > prompt.max_tokens) return error.UnexpectedTensor;
            part_seq.* = if (parts.on) Parts.take(&parts.seqs, e.driver, seqPartsBytes(e.heads)) catch null else null;
            errdefer Parts.giveOpt(&parts.seqs, gpa, part_seq);
            part_kv.* = if (part_seq.* != null and e.carve == null) Parts.takeKv(&parts.kvs, e.driver, kvPartsBytes(cap, e.heads)) catch null else null;
            errdefer Parts.giveOpt(&parts.kvs, gpa, part_kv);
            return if (part_seq.*) |b| (if (part_kv.*) |kv| try newSeqInWithKv(e, cap, b, kv) else try newSeqIn(e, cap, b)) else try e.newSeq(cap);
        }

        /// A contiguous sequence whose fixed buffers are views of `block`.
        pub fn newSeqIn(e: *Engine, cap: usize, block: cuda.DeviceBuffer) !Seq {
            if (block.len < seqPartsBytes(e.heads)) return error.UnexpectedTensor;
            try clearGraphs(e);
            if (cap == 0 or cap > prompt.max_tokens) return error.UnexpectedTensor;
            _ = try prompt.seqBytesPaged(cap, 0, e.heads);
            var seq: Seq = .{
                .gen = @import("cuda_window_graph.zig").NS(S).nextGen(),
                .stream = e.stream.*,
                .heads = e.heads,
                .conv = &.{},
                .state = &.{},
                .kc = &.{},
                .vc = &.{},
                .ikc = &.{},
                .pooled = &.{},
                .tail = .{ .d = e.driver, .ptr = 0, .len = 0 },
                .history = .{ e.eos, e.eos },
                .fed = 0,
                .logits = &.{},
                .cap = cap,
            };
            errdefer seq.deinit(e.gpa);
            seq.logits = try e.gpa.alloc(u8, vocab * 2);
            try e.stream.d.check(e.stream.d.api.cuMemsetD8Async(block.ptr, 0, seqPartsBytes(e.heads), e.stream.handle), "cuMemsetD8Async");
            var at = block.ptr;
            seq.conv = try viewsAt(e.gpa, e.driver, &at, linear_n, sizes.convBytes(e.heads));
            seq.state = try viewsAt(e.gpa, e.driver, &at, linear_n, sizes.stateBytes(e.heads));
            seq.tail = viewAt(e.driver, &at, ple_tail_n * wide * 2);
            // TF_CUDA_CARVEOUT: the planes the load plan counts into the room are claimed here, as newSeqOn does.
            if (e.carve) |c| try c.take(&seq.carved, cap);
            seq.kc = try prompt.zeros(e.gpa, e.driver, e.stream.*, attn_n, sizes.kvBytes(cap, e.heads), seq.carved.of(.key));
            seq.vc = try prompt.zeros(e.gpa, e.driver, e.stream.*, attn_n, sizes.kvBytes(cap, e.heads), seq.carved.of(.value));
            seq.ikc = try prompt.zeros(e.gpa, e.driver, e.stream.*, attn_n, sizes.indexBytes(cap), seq.carved.of(.index));
            seq.qsa_int8 = e.batch_k.qsa_int8 != null;
            seq.pooled = try prompt.zeros(e.gpa, e.driver, e.stream.*, attn_n, sizes.pooledBytesFor(cap, seq.qsa_int8), seq.carved.of(.pooled));
            return seq;
        }
    };
}
