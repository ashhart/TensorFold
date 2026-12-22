// TP=2 collective reductions (RoCE small all-gathers + NCCL fallback) and Rank 0 -> Rank 1 step relay.
const std = @import("std");
const cuda = @import("cuda");
const kt = @import("kernel_types.zig");
const tp_k = @import("kernels_tp.zig");

const Stream = cuda.Stream;
const Ref = kt.Ref;

fn roceFits(g: *const cuda.tp_group.Group, bytes: usize) bool {
    if (g.fast) |f| return f.fits(bytes);
    if (g.multi) |m| return m.fits(m.ctx, bytes);
    return false;
}

pub const TpGroup = struct {
    rank: u32 = 0,
    world: u32 = 1,
    group: ?*cuda.tp_group.Group = null,

    pub fn active(tp: TpGroup) bool {
        return tp.world > 1 and tp.group != null;
    }

    /// Deterministic rank-order sum of BF16 `buf[elems]` across ranks in-place.
    pub fn allReduceBf16(tp: TpGroup, k: anytype, s: Stream, buf: Ref, recv: Ref, recv_bytes: usize, elems: u32) !void {
        if (!tp.active() or elems == 0) return;
        const g = tp.group.?;
        const bytes: usize = @as(usize, elems) * 2;
        if (tp.world == 2 and !roceFits(g, bytes)) {
            try g.lib.check(g.lib.api.ncclAllReduce(buf.ptr, buf.ptr, elems, .bf16, .sum, g.comm, s.handle), "ncclAllReduce");
            return;
        }
        const max_chunk_elems: u32 = @intCast((recv_bytes / tp.world) / 2);
        const aligned_chunk: u32 = @max(@as(u32, 4), max_chunk_elems & ~@as(u32, 3));
        var off: u32 = 0;
        while (off < elems) {
            const n = @min(aligned_chunk, elems - off);
            const ptr = buf.at(@as(usize, off) * 2);
            try g.allGather(s, ptr.ptr, recv.ptr, @as(usize, n) * 2);
            try tp_k.Ops.reduceAddBf16(&k.tp, s, ptr, recv, n, tp.world);
            off += n;
        }
    }

    /// Deterministic rank-order sum of FP32 `buf[elems]` across ranks in-place.
    pub fn allReduceF32(tp: TpGroup, k: anytype, s: Stream, buf: Ref, recv: Ref, recv_bytes: usize, elems: u32) !void {
        if (!tp.active() or elems == 0) return;
        const g = tp.group.?;
        const bytes: usize = @as(usize, elems) * 4;
        if (tp.world == 2 and !roceFits(g, bytes)) {
            try g.lib.check(g.lib.api.ncclAllReduce(buf.ptr, buf.ptr, elems, .f32, .sum, g.comm, s.handle), "ncclAllReduce");
            return;
        }
        const max_chunk_elems: u32 = @intCast((recv_bytes / tp.world) / 4);
        const aligned_chunk: u32 = @max(@as(u32, 1), max_chunk_elems);
        var off: u32 = 0;
        while (off < elems) {
            const n = @min(aligned_chunk, elems - off);
            const ptr = buf.at(@as(usize, off) * 4);
            try g.allGather(s, ptr.ptr, recv.ptr, @as(usize, n) * 4);
            try tp_k.Ops.reduceAddF32(&k.tp, s, ptr, recv, n, tp.world);
            off += n;
        }
    }

    /// Fused 1-op RoCE reduction: packs BF16 `a[na]` + FP32 `b[nb]` into one allGather, unpacks & sums both.
    pub fn allReducePairedBf16F32(
        tp: TpGroup,
        k: anytype,
        s: Stream,
        a: Ref,
        na: u32,
        b: Ref,
        nb: u32,
        send_buf: Ref,
        send_bytes: usize,
        recv_buf: Ref,
        recv_bytes: usize,
    ) !void {
        if (!tp.active()) return;
        const g = tp.group.?;
        const total_bytes: usize = @as(usize, na) * 2 + @as(usize, nb) * 4;
        if (total_bytes <= send_bytes and total_bytes * tp.world <= recv_bytes and (na & 1) == 0 and roceFits(g, total_bytes)) {
            try tp_k.Ops.packBf16F32(&k.tp, s, send_buf, a, na, b, nb);
            try g.allGather(s, send_buf.ptr, recv_buf.ptr, total_bytes);
            try tp_k.Ops.unpackReduceBf16F32(&k.tp, s, recv_buf, a, na, b, nb, tp.world);
            return;
        }
        if (tp.world == 2 and !roceFits(g, @as(usize, na) * 2) and !roceFits(g, @as(usize, nb) * 4)) {
            try g.lib.check(g.lib.api.ncclGroupStart(), "ncclGroupStart");
            const r1 = g.lib.api.ncclAllReduce(a.ptr, a.ptr, na, .bf16, .sum, g.comm, s.handle);
            const r2 = g.lib.api.ncclAllReduce(b.ptr, b.ptr, nb, .f32, .sum, g.comm, s.handle);
            try g.lib.check(g.lib.api.ncclGroupEnd(), "ncclGroupEnd");
            try g.lib.check(r1, "ncclAllReduce");
            try g.lib.check(r2, "ncclAllReduce");
            return;
        }
        try tp.allReduceBf16(k, s, a, recv_buf, recv_bytes, na);
        try tp.allReduceF32(k, s, b, recv_buf, recv_bytes, nb);
    }

    /// Gather per-rank best (val, idx) pairs [rows] -> global winning token ids out_tok[rows] (16B-padded RoCE).
    pub fn allGatherArgmaxPairs(tp: TpGroup, k: anytype, s: Stream, local_pairs: Ref, recv_buf: Ref, out_tok: Ref, rows: u32) !void {
        if (!tp.active()) return;
        const pair_stride: u32 = (rows + 1) & ~@as(u32, 1);
        const bytes: usize = @as(usize, pair_stride) * 8;
        try tp.group.?.allGather(s, local_pairs.ptr, recv_buf.ptr, bytes);
        try tp_k.Ops.argmaxPairsReduce(&k.tp, s, recv_buf, out_tok, rows, pair_stride, tp.world);
    }

    /// Gather vocab-sharded FP32 logits [rows, v_local] -> full FP32 logits [rows, world * v_local].
    pub fn allGatherLogits(tp: TpGroup, k: anytype, s: Stream, local_logits: Ref, recv_buf: Ref, dst_logits: Ref, rows: u32, v_local: u32) !void {
        if (!tp.active()) return;
        const bytes: usize = @as(usize, rows) * v_local * 4;
        if (rows == 1) {
            try tp.group.?.allGather(s, local_logits.ptr, dst_logits.ptr, bytes);
            return;
        }
        try tp.group.?.allGather(s, local_logits.ptr, recv_buf.ptr, bytes);
        try tp_k.Ops.deinterleaveLogits(&k.tp, s, recv_buf, dst_logits, rows, v_local, tp.world);
    }

    pub fn broadcast(tp: TpGroup, s: Stream, ptr: u64, bytes: usize) !void {
        if (!tp.active() or bytes == 0) return;
        const g = tp.group.?;
        try g.lib.check(g.lib.api.ncclBroadcast(ptr, ptr, bytes, .u8, 0, g.comm, s.handle), "ncclBroadcast");
    }

    pub fn check(tp: TpGroup) !void {
        if (tp.group) |g| try g.check();
    }
};

pub const StepKind = enum(u32) {
    reset = 1,
    prefill = 2,
    decode1 = 3,
    verify = 4,
    keep = 5,
    draft_chain = 6,
    mtp_bridge = 8,
    snap_save = 10,
    snap_restore = 11,
    snap_drop = 12,
    idle = 13,
    end = 14,
};

/// 64-byte control header broadcast from Rank 0 -> Rank 1 before every collective step.
pub const StepHeader = extern struct {
    kind: u32 = 0,
    n_words: u32 = 0,
    slot: u32 = 0,
    p0: u32 = 0,
    p1: u32 = 0,
    p2: u32 = 0,
    p3: u32 = 0,
    p4: u32 = 0,
    a64: u64 = 0,
    b64: u64 = 0,
    c64: u64 = 0,
    d64: u64 = 0,

    comptime {
        std.debug.assert(@sizeOf(StepHeader) == 64);
    }
};

pub const put_max_words: usize = 96 - 16;

pub const Link = struct {
    d: *const cuda.Driver,
    group: *cuda.tp_group.Group,
    stream: Stream,
    buf: cuda.DeviceBuffer,
    words: []u32,
    gpa: std.mem.Allocator,
    asleep: bool = false,

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, group: *cuda.tp_group.Group, stream: Stream, max_words: usize) !Link {
        var buf = try cuda.DeviceBuffer.alloc(d, 64 + max_words * 4);
        errdefer buf.free();
        const words = try gpa.alloc(u32, max_words);
        return .{ .d = d, .group = group, .stream = stream, .buf = buf, .words = words, .gpa = gpa };
    }

    pub fn deinit(l: *Link) void {
        l.gpa.free(l.words);
        l.buf.free();
    }

    fn post(l: *Link, bytes: usize) !void {
        const g = l.group;
        try g.lib.check(g.lib.api.ncclBroadcast(l.buf.ptr, l.buf.ptr, bytes, .u8, 0, g.comm, l.stream.handle), "ncclBroadcast");
    }

    pub fn send(l: *Link, put: cuda.Function, h: StepHeader, payload: []const u32) !void {
        if (payload.len > l.words.len) return error.TooManyStepWords;
        if (l.asleep) {
            cuda.tp_watch.wake();
            l.asleep = false;
        }
        var hh = h;
        hh.n_words = @intCast(payload.len);
        if (payload.len <= put_max_words) {
            var pw: kt.PutWords = undefined;
            @memcpy(pw.w[0..16], std.mem.bytesAsSlice(u32, std.mem.asBytes(&hh)));
            if (payload.len > 0) @memcpy(pw.w[16..][0..payload.len], payload);
            var a = cuda.Args{};
            a.add(l.buf.ptr);
            a.add(@as(u32, @intCast(16 + payload.len)));
            a.add(pw);
            try cuda.launch.launch(put, .{ .grid = .{ .x = 1 }, .block = .{ .x = 128 } }, l.stream, &a);
        } else {
            try l.buf.uploadAsync(0, std.mem.asBytes(&hh), l.stream.handle);
            try l.buf.uploadAsync(64, std.mem.sliceAsBytes(payload), l.stream.handle);
        }
        try l.post(64);
        if (payload.len > 0) try l.post(64 + payload.len * 4);
        if (payload.len > put_max_words) try l.stream.synchronize();
    }

    pub fn receive(l: *Link) !struct { h: StepHeader, words: []const u32 } {
        try l.post(64);
        try l.stream.synchronize();
        var h: StepHeader = undefined;
        try l.buf.download(0, std.mem.asBytes(&h));
        if (h.n_words > l.words.len) return error.TooManyStepWords;
        if (h.n_words > 0) {
            try l.post(64 + h.n_words * 4);
            try l.stream.synchronize();
            try l.buf.download(64, std.mem.sliceAsBytes(l.words[0..h.n_words]));
        }
        return .{ .h = h, .words = l.words[0..h.n_words] };
    }
};

test "TP control ABI struct sizes match nc_tp.cu" {
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(StepHeader));
    try std.testing.expectEqual(@as(usize, 384), @sizeOf(kt.PutWords));
}
