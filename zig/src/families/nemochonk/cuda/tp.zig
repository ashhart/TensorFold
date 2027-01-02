// TP=2 collective reductions (RoCE small all-gathers + NCCL fallback) and Rank 0 -> Rank 1 step relay.
const std = @import("std");
const cuda = @import("cuda");
const config = @import("../config.zig");
const kt = @import("kernel_types.zig");
const tp_k = @import("kernels_tp.zig");

const Stream = cuda.Stream;
const Ref = kt.Ref;

pub const VocabPartition = struct {
    half: u32,
    offset: u32,
    local: u32,
    sharded: bool,
};

/// Compute per-rank vocabulary slice, rejecting uneven partitions under TP > 1.
pub fn vocabPartition(vocab: u32, rank: u32, world: u32) !VocabPartition {
    if (vocab == 0 or (world != 1 and world != 2) or rank >= world) return error.UnsupportedTpGeometry;
    if (world == 1) {
        return .{ .half = vocab / 2, .offset = 0, .local = vocab, .sharded = false };
    }
    if (vocab % world != 0) return error.UnsupportedTpGeometry;
    const local = vocab / world;
    return .{ .half = local, .offset = rank * local, .local = local, .sharded = true };
}

/// Validate rank, world, vocabulary, and TP-sharded layer dimensions before collective setup or loading.
pub fn validateGeometry(c: config.Config, rank: u32, world: u32) !void {
    _ = try vocabPartition(c.vocab, rank, world);
    if (world == 1) return;
    if (c.hidden == 0 or c.hidden % 4 != 0) return error.UnsupportedTpGeometry;
    if (c.num_gdp > 0) {
        if (c.gdp_heads == 0 or c.gdp_heads % world != 0) return error.UnsupportedTpGeometry;
        const gdp_out_loc = std.math.mul(u32, c.gdp_heads / world, c.gdp_v_dim) catch return error.UnsupportedTpGeometry;
        if (gdp_out_loc == 0 or gdp_out_loc % 256 != 0) return error.UnsupportedTpGeometry;
    }
    if (c.num_dsa > 0 or c.mtp != null) {
        if (c.attn_heads == 0 or c.attn_heads % world != 0) return error.UnsupportedTpGeometry;
        const dsa_q_loc = std.math.mul(u32, c.attn_heads / world, c.head_dim) catch return error.UnsupportedTpGeometry;
        if (dsa_q_loc == 0 or dsa_q_loc % 256 != 0) return error.UnsupportedTpGeometry;
    }
    if (c.num_dense_ffn > 0) {
        if (c.dense_inter == 0 or c.dense_inter % world != 0) return error.UnsupportedTpGeometry;
        if ((c.dense_inter / world) % 256 != 0) return error.UnsupportedTpGeometry;
    }
    if (c.num_moe > 0 or c.mtp != null) {
        if (c.moe_inter == 0 or c.moe_inter % world != 0) return error.UnsupportedTpGeometry;
        if ((c.moe_inter / world) % 256 != 0) return error.UnsupportedTpGeometry;
    }
}

/// Validate 128-aligned EXL3 block-diagonal FWHT sharding and EP expert partitioning for TP > 1.
pub fn validateExl3Geometry(c: config.Config, rank: u32, world: u32) !void {
    try validateGeometry(c, rank, world);
    if (world == 1) return;
    if (c.hidden < 128 or c.hidden % 128 != 0) return error.UnsupportedTpExl3;
    if (c.num_gdp > 0) {
        const dims = [_]u32{ c.gdpQDim(), c.gdpKDim(), c.gdpVDim(), c.gdpOutDim() };
        for (dims) |dim| {
            if (dim == 0 or dim % world != 0) return error.UnsupportedTpExl3;
            const loc = dim / world;
            if (loc < 128 or loc % 128 != 0) return error.UnsupportedTpExl3;
        }
    }
    if (c.num_dsa > 0 or c.mtp != null) {
        const q_dim = std.math.mul(u32, c.attn_heads, c.head_dim) catch return error.UnsupportedTpExl3;
        const kv_dim = std.math.mul(u32, c.kv_heads, c.head_dim) catch return error.UnsupportedTpExl3;
        if (q_dim == 0 or q_dim % world != 0) return error.UnsupportedTpExl3;
        const q_loc = q_dim / world;
        if (q_loc < 128 or q_loc % 128 != 0 or kv_dim < 128 or kv_dim % 128 != 0) {
            return error.UnsupportedTpExl3;
        }
    }
    if (c.num_dense_ffn > 0) {
        const di_loc = c.dense_inter / world;
        if (di_loc < 128 or di_loc % 128 != 0) return error.UnsupportedTpExl3;
    }
    if (c.num_moe > 0 or c.mtp != null) {
        const mi_loc = c.moe_inter / world;
        if (mi_loc < 128 or mi_loc % 128 != 0 or c.latent < 128 or c.latent % 128 != 0 or c.experts < world) {
            return error.UnsupportedTpExl3;
        }
    }
}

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

    pub fn usesRoce(tp: TpGroup) bool {
        const g = tp.group orelse return false;
        return g.fast != null or g.multi != null;
    }

    /// Allow concurrent routed-MoE stream overlap inside graph-captured steps (`rows <= 16`).
    pub fn allowsGraphMoeOverlap(tp: TpGroup) bool {
        return !tp.active() or tp.usesRoce();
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

    /// Gather vocab-sharded FP32 logits [rows, v_local] -> full FP32 logits [rows, total_vocab].
    pub fn allGatherLogits(
        tp: TpGroup,
        k: anytype,
        s: Stream,
        local_logits: Ref,
        recv_buf: Ref,
        dst_logits: Ref,
        rows: u32,
        v_local: u32,
        total_vocab: u32,
    ) !void {
        if (!tp.active()) return;
        if (v_local == 0 or @as(u64, v_local) * tp.world != total_vocab) return error.UnsupportedTpGeometry;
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
pub const inline_bytes: usize = 64 + put_max_words * 4;

/// Control broadcast sizes for `n_words`: small steps ride inside one 384-byte envelope.
pub fn linkBroadcastBytes(n_words: usize) [2]usize {
    if (n_words <= put_max_words) return .{ inline_bytes, 0 };
    return .{ inline_bytes, 64 + n_words * 4 };
}

pub const Link = struct {
    d: *const cuda.Driver,
    group: *cuda.tp_group.Group,
    stream: Stream,
    buf: cuda.DeviceBuffer,
    h_ctrl: cuda.HostBuffer,
    words: []u32,
    gpa: std.mem.Allocator,
    asleep: bool = false,

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, group: *cuda.tp_group.Group, stream: Stream, max_words: usize) !Link {
        const cap_words = @max(max_words, put_max_words);
        var buf = try cuda.DeviceBuffer.alloc(d, 64 + cap_words * 4);
        errdefer buf.free();
        var h_ctrl = try cuda.HostBuffer.alloc(d, inline_bytes);
        errdefer h_ctrl.free();
        const words = try gpa.alloc(u32, cap_words);
        return .{ .d = d, .group = group, .stream = stream, .buf = buf, .h_ctrl = h_ctrl, .words = words, .gpa = gpa };
    }

    pub fn deinit(l: *Link) void {
        l.gpa.free(l.words);
        l.h_ctrl.free();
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
        const sizes = linkBroadcastBytes(payload.len);
        if (payload.len <= put_max_words) {
            var pw: kt.PutWords = std.mem.zeroes(kt.PutWords);
            @memcpy(pw.w[0..16], std.mem.bytesAsSlice(u32, std.mem.asBytes(&hh)));
            if (payload.len > 0) @memcpy(pw.w[16..][0..payload.len], payload);
            var a = cuda.Args{};
            a.add(l.buf.ptr);
            a.add(@as(u32, @intCast(16 + payload.len)));
            a.add(pw);
            try cuda.launch.launch(put, .{ .grid = .{ .x = 1 }, .block = .{ .x = 128 } }, l.stream, &a);
            try l.post(sizes[0]);
            return;
        }
        try l.buf.uploadAsync(0, std.mem.asBytes(&hh), l.stream.handle);
        try l.buf.uploadAsync(64, std.mem.sliceAsBytes(payload), l.stream.handle);
        try l.post(sizes[0]);
        try l.post(sizes[1]);
        try l.stream.synchronize();
    }

    pub fn receive(l: *Link) !struct { h: StepHeader, words: []const u32 } {
        try l.post(inline_bytes);
        try l.d.check(l.d.api.cuMemcpyDtoHAsync_v2(l.h_ctrl.bytes.ptr, l.buf.ptr, inline_bytes, l.stream.handle), "cuMemcpyDtoHAsync");
        try l.stream.synchronize();
        const h = std.mem.bytesToValue(StepHeader, l.h_ctrl.bytes[0..64]);
        if (h.n_words > l.words.len) return error.TooManyStepWords;
        const sizes = linkBroadcastBytes(h.n_words);
        if (sizes[1] == 0) {
            if (h.n_words > 0) {
                @memcpy(l.words[0..h.n_words], l.h_ctrl.slice(u32)[16 .. 16 + h.n_words]);
            }
            return .{ .h = h, .words = l.words[0..h.n_words] };
        }
        try l.post(sizes[1]);
        try l.stream.synchronize();
        try l.buf.download(64, std.mem.sliceAsBytes(l.words[0..h.n_words]));
        return .{ .h = h, .words = l.words[0..h.n_words] };
    }
};

test "TP control ABI struct sizes match nc_tp.cu" {
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(StepHeader));
    try std.testing.expectEqual(@as(usize, 384), @sizeOf(kt.PutWords));
    try std.testing.expectEqual(@as(usize, 384), inline_bytes);
    try std.testing.expectEqual([2]usize{ 384, 0 }, linkBroadcastBytes(0));
    try std.testing.expectEqual([2]usize{ 384, 0 }, linkBroadcastBytes(48));
    try std.testing.expectEqual([2]usize{ 384, 0 }, linkBroadcastBytes(put_max_words));
    try std.testing.expectEqual([2]usize{ 384, 64 + (put_max_words + 1) * 4 }, linkBroadcastBytes(put_max_words + 1));
}

test "tp: vocabPartition and validateGeometry reject uneven TP=2 partitions and allow TP=1" {
    const t = std.testing;
    const nano = config.Config{};
    try validateGeometry(nano, 0, 2);
    try validateGeometry(nano, 1, 2);

    const vp0 = try vocabPartition(262144, 0, 2);
    const vp1 = try vocabPartition(262144, 1, 2);
    try t.expectEqual(@as(u32, 131072), vp0.local);
    try t.expectEqual(@as(u32, 0), vp0.offset);
    try t.expectEqual(@as(u32, 131072), vp1.local);
    try t.expectEqual(@as(u32, 131072), vp1.offset);
    try t.expect(vp0.sharded and vp1.sharded);

    var flash = nano;
    flash.hidden = 5632;
    flash.gdp_heads = 40;
    flash.attn_heads = 32;
    flash.dense_inter = 22528;
    flash.moe_inter = 7168;
    try validateGeometry(flash, 0, 2);
    try validateGeometry(flash, 1, 2);

    // Odd vocabulary is refused on TP=2 (both ranks) and still permitted on TP=1.
    var odd_vocab = nano;
    odd_vocab.vocab = 262145;
    try t.expectError(error.UnsupportedTpGeometry, vocabPartition(262145, 0, 2));
    try t.expectError(error.UnsupportedTpGeometry, vocabPartition(262145, 1, 2));
    try t.expectError(error.UnsupportedTpGeometry, validateGeometry(odd_vocab, 0, 2));
    try t.expectError(error.UnsupportedTpGeometry, validateGeometry(odd_vocab, 1, 2));
    try validateGeometry(odd_vocab, 0, 1);
    const tp1_odd = try vocabPartition(262145, 0, 1);
    try t.expectEqual(@as(u32, 262145), tp1_odd.local);
    try t.expect(!tp1_odd.sharded);

    // Reject zero vocab, invalid rank/world, and non-divisible sharded dimensions on TP=2.
    try t.expectError(error.UnsupportedTpGeometry, vocabPartition(0, 0, 1));
    try t.expectError(error.UnsupportedTpGeometry, vocabPartition(262144, 2, 2));
    try t.expectError(error.UnsupportedTpGeometry, vocabPartition(262144, 0, 3));

    var bad_hidden = nano;
    bad_hidden.hidden = 3074;
    try t.expectError(error.UnsupportedTpGeometry, validateGeometry(bad_hidden, 0, 2));

    var bad_gdp = nano;
    bad_gdp.gdp_heads = 25;
    try t.expectError(error.UnsupportedTpGeometry, validateGeometry(bad_gdp, 0, 2));

    var bad_gdp_align = nano;
    bad_gdp_align.gdp_heads = 2;
    try t.expectError(error.UnsupportedTpGeometry, validateGeometry(bad_gdp_align, 0, 2));

    var bad_dsa = nano;
    bad_dsa.attn_heads = 15;
    try t.expectError(error.UnsupportedTpGeometry, validateGeometry(bad_dsa, 0, 2));

    var bad_dense = nano;
    bad_dense.dense_inter = 768;
    try t.expectError(error.UnsupportedTpGeometry, validateGeometry(bad_dense, 0, 2));

    var bad_moe = nano;
    bad_moe.moe_inter = 768;
    try t.expectError(error.UnsupportedTpGeometry, validateGeometry(bad_moe, 0, 2));
}

test "tp: allGatherLogits rejects uneven local vocab before collective dispatch" {
    const t = std.testing;
    var dummy_group: cuda.tp_group.Group = undefined;
    const dummy_stream: Stream = undefined;
    const dummy_k: struct { tp: tp_k.Funcs } = undefined;
    const tp_grp = TpGroup{ .rank = 0, .world = 2, .group = &dummy_group };
    try t.expectError(
        error.UnsupportedTpGeometry,
        tp_grp.allGatherLogits(&dummy_k, dummy_stream, .{}, .{}, .{}, 1, 131072, 262145),
    );
    try t.expectError(
        error.UnsupportedTpGeometry,
        tp_grp.allGatherLogits(&dummy_k, dummy_stream, .{}, .{}, .{}, 2, 0, 262144),
    );
}

test "tp: allowsGraphMoeOverlap enables single-GPU and RoCE TP while guarding NCCL TP fallback" {
    const t = std.testing;
    const single = TpGroup{};
    try t.expect(single.allowsGraphMoeOverlap());

    var g: cuda.tp_group.Group = undefined;
    g.fast = null;
    g.multi = null;
    const tp_nccl = TpGroup{ .rank = 0, .world = 2, .group = &g };
    try t.expect(!tp_nccl.usesRoce());
    try t.expect(!tp_nccl.allowsGraphMoeOverlap());

    g.fast = @ptrFromInt(0x1000);
    try t.expect(tp_nccl.usesRoce());
    try t.expect(tp_nccl.allowsGraphMoeOverlap());

    g.fast = null;
    g.multi = @as(cuda.tp_group.Multi, undefined);
    try t.expect(tp_nccl.usesRoce());
    try t.expect(tp_nccl.allowsGraphMoeOverlap());
}

test "tp: validateExl3Geometry accepts Nano/Flash TP=2 and rejects misaligned EXL3 shapes" {
    const t = std.testing;
    const nano = config.Config{};
    try validateExl3Geometry(nano, 0, 2);
    try validateExl3Geometry(nano, 1, 2);

    var flash = nano;
    flash.hidden = 5632;
    flash.gdp_heads = 40;
    flash.attn_heads = 32;
    flash.dense_inter = 16384;
    flash.moe_inter = 4096;
    flash.latent = 1536;
    flash.experts = 256;
    try validateExl3Geometry(flash, 0, 2);
    try validateExl3Geometry(flash, 1, 2);

    var bad_hidden = nano;
    bad_hidden.hidden = 3136;
    try t.expectError(error.UnsupportedTpExl3, validateExl3Geometry(bad_hidden, 0, 2));

    var bad_latent = nano;
    bad_latent.latent = 192;
    try t.expectError(error.UnsupportedTpExl3, validateExl3Geometry(bad_latent, 0, 2));

    var bad_experts = nano;
    bad_experts.experts = 1;
    try t.expectError(error.UnsupportedTpExl3, validateExl3Geometry(bad_experts, 0, 2));
}
