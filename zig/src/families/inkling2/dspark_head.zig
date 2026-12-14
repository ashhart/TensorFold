//! Inkling 2 Mini's shared DSpark pass: one projection and one batched kernel launch per layer across active streams.
const std = @import("std");
const cuda = @import("cuda");
const dspark = @import("dspark.zig");
const dsp = @import("dspark_ops.zig");
const ops = @import("ops.zig");

const DeviceBuffer = cuda.DeviceBuffer;
const H = dspark.hidden;
const Q = dspark.query;
const KV = dspark.kv;
const I = dspark.inter;
const R = dspark.rank;
const T = dspark.rows;
const max_streams = 16;

pub const Head = struct {
    gpa: std.mem.Allocator,
    w: *const dspark.Weights,
    k: *const dsp.Kernels,
    t: dspark.Target,
    glue: *const ops.Kernels,
    d: *const cuda.Driver,
    cap: usize,
    phase: @import("rope_freq").phase.device.CudaTable(cuda) = .{},
    buffers: std.ArrayList(DeviceBuffer) = .empty,
    fused: u64 = 0,
    ctx_kv: u64 = 0,
    resid: u64 = 0,
    x: u64 = 0,
    qkv: u64 = 0,
    q: u64 = 0,
    po: u64 = 0,
    pml: u64 = 0,
    po_buf: ?DeviceBuffer = null,
    pml_buf: ?DeviceBuffer = null,
    po_streams: usize = 0,
    att: u64 = 0,
    y: u64 = 0,
    gu: u64 = 0,
    act: u64 = 0,
    context: u64 = 0,
    state: u64 = 0,
    latent: u64 = 0,
    hidden: u64 = 0,
    logits: u64 = 0,
    picks: u64 = 0,
    walk: u64 = 0,
    table: u64 = 0,
    at: u64 = 0,
    part: u64 = 0,

    fn alloc(h: *Head, len: usize) !u64 {
        var b = try DeviceBuffer.alloc(h.d, @max(len, 256));
        errdefer b.free();
        try h.buffers.append(h.gpa, b);
        return b.ptr;
    }

    /// Attention partials (`po` and `pml`) one reserved stream needs at `context`.
    pub fn partialsPerStream(context: usize) usize {
        const cap = context + T;
        const maxc = cap / dsp.chunk + 2;
        return maxc * T * 24 * (dsp.head_dim + 2) * 4;
    }

    /// Size `po` and `pml` for `streams` active lanes (monotonic growth; failure leaves prior buffers intact).
    pub fn reservePartials(h: *Head, streams: usize) !void {
        if (streams > max_streams) return error.DSparkHoldGeometry;
        if (streams <= h.po_streams) return;
        const maxc = h.cap / dsp.chunk + 2;
        var po = try DeviceBuffer.alloc(h.d, streams * maxc * T * 24 * dsp.head_dim * 4);
        errdefer po.free();
        const pml = try DeviceBuffer.alloc(h.d, streams * maxc * T * 24 * 2 * 4);
        if (h.po_buf) |*old| old.free();
        if (h.pml_buf) |*old| old.free();
        h.po_buf = po;
        h.pml_buf = pml;
        h.po = po.ptr;
        h.pml = pml.ptr;
        h.po_streams = streams;
    }

    /// `context`: the target's configured context; `cap` reserves `T` transient draft rows past it.
    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, w: *const dspark.Weights, k: *const dsp.Kernels, glue: *const ops.Kernels, t: dspark.Target, context: usize) !Head {
        const cap = std.math.add(usize, context, T) catch return error.DSparkHoldGeometry;
        var h: Head = .{ .gpa = gpa, .w = w, .k = k, .glue = glue, .t = t, .d = d, .cap = cap };
        errdefer h.deinit(gpa);
        h.phase = try @import("rope_freq").phase.device.CudaTable(cuda).init(gpa, d, cap, 128, 1e6, try @import("sys").environment.read(bool, "TF_DRAFT_ROPE_EXACT", false));
        const batch = max_streams * T;
        var partial: usize = t.lane.partBytes(max_streams, t.unembed);
        for (w.proj) |p| for ([_]cuda.qmmf.Weight{ p.qkv, p.ctx_kv, p.o, p.gu, p.down }) |weight| {
            partial = @max(partial, t.lane.partBytes(batch, weight));
        };
        h.fused = try h.alloc(4 * dspark.absorb_rows * H * 2);
        h.ctx_kv = try h.alloc(dspark.absorb_rows * 2 * KV * 2);
        h.resid = try h.alloc(batch * H * 2);
        h.x = try h.alloc(batch * H * 2);
        h.qkv = try h.alloc(batch * (Q + 2 * KV) * 2);
        h.q = try h.alloc(batch * Q * 2);
        h.att = try h.alloc(batch * Q * 2);
        h.y = try h.alloc(batch * H * 4);
        h.gu = try h.alloc(batch * 2 * I * 2);
        h.act = try h.alloc(batch * I * 2);
        h.context = try h.alloc(max_streams * T * 3 * R * 4);
        h.state = try h.alloc(max_streams * R * 2);
        h.latent = try h.alloc(max_streams * R * 2);
        h.hidden = try h.alloc(max_streams * H * 2);
        h.logits = try h.alloc(max_streams * t.w.c.text.unpadded_vocab * 4);
        h.picks = try h.alloc(max_streams * 16);
        h.walk = try h.alloc(max_streams * T * 4);
        h.table = try h.alloc(max_streams * @sizeOf(dsp.Stream));
        h.at = try h.alloc(batch * @sizeOf([2]i32));
        h.part = try h.alloc(partial);
        try h.reservePartials(1);
        return h;
    }

    pub fn deinit(h: *Head, gpa: std.mem.Allocator) void {
        h.phase.deinit();
        if (h.po_buf) |*b| b.free();
        if (h.pml_buf) |*b| b.free();
        h.po_buf = null;
        h.pml_buf = null;
        h.po = 0;
        h.pml = 0;
        h.po_streams = 0;
        for (h.buffers.items) |*b| b.free();
        h.buffers.deinit(gpa);
    }

    fn gemm(h: *const Head, s: cuda.Stream, x: u64, rows: usize, weight: cuda.qmmf.Weight, out: u64, kind: cuda.qmmf.Out) !void {
        try h.t.lane.matmulOut(s, x, weight.k, rows, weight, out, kind, h.part);
    }

    /// Absorb committed rows only; a rejected span never changes the stream's published position.
    pub fn absorb(h: *const Head, s: cuda.Stream, c: *dspark.Context, taps: u64, start: u64, n: usize) !void {
        const span = try c.admit(start, n);
        var at: usize = 0;
        while (at < n) : (at += dspark.absorb_rows) {
            const count: usize = @min(dspark.absorb_rows, n - at);
            const input = taps + at * 4 * H * 2;
            for (0..4) |f| {
                try dsp.mix(h.k, s, input, h.w.alpha + f * 4 * 4, h.w.dflare + f * H * 2, h.fused + f * count * H * 2, count, 4, H, 1e-6);
            }
            try h.d.check(h.d.api.cuMemcpyDtoDAsync_v2(c.newest.ptr, h.fused + (3 * count + count - 1) * H * 2, H * 2, s.handle), "cuMemcpyDtoDAsync");
            for (h.w.proj, h.w.norms, 0..) |p, norms, layer| {
                try h.gemm(s, h.fused + layer * count * H * 2, count, p.ctx_kv, h.ctx_kv, .bf16);
                try dsp.qk(h.k, s, .{
                    .x = h.ctx_kv,
                    .qw = 0,
                    .kw = norms.k_ctx,
                    .q = 0,
                    .kc = c.k[layer].ptr,
                    .vc = c.v[layer].ptr,
                    .ld = 2 * KV,
                    .hq = 0,
                    .hk = 8,
                    .ring = @intCast(c.rings[layer]),
                    .pos0 = @intCast(start + at),
                    .eps = 1e-6,
                    .theta = 1e6,
                    .phase_words = h.phase.ptr(),
                }, count);
            }
        }
        c.from, c.end = .{ span.from, span.end };
    }

    /// A batched block pass shares weights; Q/K and attention use #4858's stream-table kernels.
    pub fn draftMany(h: *const Head, s: cuda.Stream, contexts: []const *dspark.Context, pending: []const u32, max_depth: usize, out: []u32) !void {
        const n = contexts.len;
        if (n == 0 or n > max_streams or n > h.po_streams or h.po == 0 or h.pml == 0 or pending.len != n or out.len != n * T or max_depth == 0 or max_depth > dspark.depth)
            return error.DSparkHoldGeometry;
        const vocab = h.t.w.c.text.unpadded_vocab;
        var table: [max_streams]dsp.Stream = undefined;
        var at: [max_streams * T][2]i32 = undefined;
        var walk: [max_streams * T]u32 = @splat(0);
        for (contexts, pending, 0..) |c, token, stream| {
            if (c.end <= c.from or c.end + T > h.cap or c.end + T - c.from > c.rings[1] or token >= h.t.w.c.text.vocab)
                return error.DSparkHoldGeometry;
            for (c.rings, contexts[0].rings) |ring, first_ring| if (ring != first_ring) return error.DSparkHoldGeometry;
            walk[stream * T] = token;
            const p: i32 = @intCast(c.end);
            table[stream] = .{ .frnn = c.newest.ptr, .p = p };
            for (c.rings, 0..) |ring, layer| {
                table[stream].kc[layer] = c.k[layer].ptr;
                table[stream].vc[layer] = c.v[layer].ptr;
                const window: u64 = if (layer == 1) ring else 1024;
                table[stream].lo[layer] = @intCast(@max(c.from, c.end + T -| window));
            }
            for (0..T) |row| at[stream * T + row] = .{ @intCast(stream), p + @as(i32, @intCast(row)) };
        }
        try cuda.copy_source.enqueue(h.d, h.table, std.mem.sliceAsBytes(table[0..n]), s);
        try cuda.copy_source.enqueue(h.d, h.at, std.mem.sliceAsBytes(at[0 .. n * T]), s);
        try cuda.copy_source.enqueue(h.d, h.walk, std.mem.sliceAsBytes(walk[0 .. n * T]), s);
        // Embed the first token exactly as the target does; masks are the remaining uncommitted rows.
        for (0..n) |stream| {
            try ops.embed(h.glue, s, h.walk + stream * T * 4, 1, h.t.w.embed, h.t.w.embed_norm, h.resid + stream * T * H * 2, H, h.t.w.c.text.eps);
            for (1..T) |row| try h.d.check(h.d.api.cuMemcpyDtoDAsync_v2(h.resid + (stream * T + row) * H * 2, h.w.mask, H * 2, s.handle), "cuMemcpyDtoDAsync");
        }
        try dsp.addNorm(h.k, s, h.resid, 0, 0, n * T * H, h.w.norms[0].input, h.x, n * T, H, 1e-6);
        const tab: dsp.Table = .{ .dev = h.table, .host = table[0..n] };
        const row_ids: dsp.Rows = .{ .dev = h.at, .host = at[0 .. n * T] };
        for (h.w.proj, h.w.norms, 0..) |p, norms, layer| {
            try h.gemm(s, h.x, n * T, p.qkv, h.qkv, .bf16);
            try dsp.qkMany(h.k, s, .{
                .x = h.qkv,
                .qw = norms.q,
                .kw = norms.k,
                .q = h.q,
                .kc = 0,
                .vc = 0,
                .ld = Q + 2 * KV,
                .hq = 24,
                .hk = 8,
                .ring = @intCast(contexts[0].rings[layer]),
                .pos0 = 0,
                .eps = 1e-6,
                .theta = 1e6,
                .phase_words = h.phase.ptr(),
            }, tab, row_ids, layer);
            var maxc: usize = 1;
            for (table[0..n]) |item| maxc = @max(maxc, dsp.chunks(@intCast(item.lo[layer]), @intCast(item.p + T - 1)));
            try dsp.attendMany(h.k, s, .{
                .q = h.q,
                .kc = 0,
                .vc = 0,
                .po = h.po,
                .pml = h.pml,
                .T = T,
                .hq = 24,
                .hk = 8,
                .ring = @intCast(contexts[0].rings[layer]),
                .lo = 0,
                .hi = 0,
                .c0 = 0,
                .scale = 1.0 / @sqrt(@as(f32, dsp.head_dim)),
            }, tab, layer, maxc, h.po_streams * (h.cap / dsp.chunk + 2), h.att);
            try h.gemm(s, h.att, n * T, p.o, h.y, .f32);
            try dsp.addNorm(h.k, s, h.resid, h.y, 1, n * T * H, norms.post, h.x, n * T, H, 1e-6);
            try h.gemm(s, h.x, n * T, p.gu, h.gu, .bf16);
            try dsp.silu(h.k, s, h.gu, h.act, n * T, I);
            try h.gemm(s, h.act, n * T, p.down, h.y, .f32);
            try dsp.addNorm(h.k, s, h.resid, h.y, 1, n * T * H, if (layer < 2) h.w.norms[layer + 1].input else h.w.norm, h.x, n * T, H, 1e-6);
        }
        try dsp.ctxMany(h.k, s, h.x + H * 2, T * H, h.table, h.w.rnn, h.w.rnn_b, h.context, n, T - 1, H, R);
        try h.d.check(h.d.api.cuMemsetD8Async(h.state, 0, n * R * 2, s.handle), "cuMemsetD8Async");
        for (0..max_depth) |step| {
            try dsp.rnnMany(h.k, s, h.context + step * 3 * R * 4, (T - 1) * 3 * R, h.w.rnn, h.w.markov, h.walk, T, step, h.state, h.latent, n, R, H);
            try dsp.miniHidden(h.k, s, h.x + (step + 1) * H * 2, T * H, h.latent, h.w.hidden_w, h.w.hidden_b, h.hidden, n, H, R);
            try h.gemm(s, h.hidden, n, h.t.unembed, h.logits, .f32);
            try ops.softcap(h.glue, s, h.logits, n * vocab, h.t.w.c.text.logit_cap);
            try dsp.pickMany(h.k, s, h.logits, vocab, vocab, 0, h.table, step, h.picks, n);
            try dsp.pickRows(h.k, s, h.picks, 1, n, h.walk, T, step);
        }
        try s.synchronize();
        try (DeviceBuffer{ .d = h.d, .ptr = h.walk, .len = n * T * 4, .borrowed = true }).download(0, std.mem.sliceAsBytes(out));
    }
};

test "dspark head reserves transient draft rows past configured context without aliasing or chunk overflow" {
    for ([_]u32{ 64, 512, 1024, 2042, 4096, 8192 }) |context| {
        const cap: usize = @as(usize, context) + T;
        const ring = dspark.globalRing(context);
        const maxc = cap / dsp.chunk + 2;
        for ([_]u64{ context - 4, context - 1, context }) |end| {
            try std.testing.expect(end + T <= cap);
            try std.testing.expect(end + T <= ring);
            try std.testing.expect(dsp.chunks(0, @intCast(end + T - 1)) <= maxc);
        }
        // Even a non-zero starting offset spans at most maxc chunks.
        try std.testing.expect(dsp.chunks(dsp.chunk - 1, @intCast(dsp.chunk - 1 + context + T - 1)) <= maxc);
    }
}

test "dspark head init sizes attention partials for one stream instead of max_streams" {
    const Hook = struct {
        bytes: usize = 0,
        next: u64 = 1 << 32,
        fn alloc(ctx: *anyopaque, len: usize) ?u64 {
            const h: *@This() = @ptrCast(@alignCast(ctx));
            h.bytes += len;
            const p = h.next;
            h.next += std.mem.alignForward(u64, len, 512);
            return p;
        }
        fn free(_: *anyopaque, _: u64) bool {
            return true;
        }
    };
    const w_proj: dspark.Proj = .{
        .qkv = cuda.modelopt.bf16Weight(0, Q + 2 * KV, H),
        .ctx_kv = cuda.modelopt.bf16Weight(0, 2 * KV, H),
        .o = cuda.modelopt.bf16Weight(0, H, Q),
        .gu = cuda.modelopt.bf16Weight(0, 2 * I, H),
        .down = cuda.modelopt.bf16Weight(0, H, I),
    };
    const w: dspark.Weights = .{
        .proj = .{ w_proj, w_proj, w_proj },
        .norms = undefined,
        .alpha = 0,
        .dflare = 0,
        .mask = 0,
        .norm = 0,
        .hidden_w = 0,
        .hidden_b = 0,
        .markov = 0,
        .rnn = 0,
        .rnn_b = 0,
        .unembed = cuda.modelopt.bf16Weight(0, 200_058, H),
    };
    var tw: @import("loop_weights.zig").Weights = undefined;
    tw.c.text.unpadded_vocab = 200_058;
    var lane: cuda.qmmf.Lane = undefined;
    lane.clusters = false;
    const target: dspark.Target = .{ .w = &tw, .lane = &lane, .unembed = w.unembed };
    const drv: *const cuda.Driver = @ptrFromInt(0x1000);
    const dk: *const dsp.Kernels = @ptrFromInt(0x2000);
    const glue: *const ops.Kernels = @ptrFromInt(0x3000);
    var small: Hook = .{};
    const prev = cuda.memory.currentHook();
    cuda.memory.setHook(.{ .ctx = &small, .alloc = Hook.alloc, .free = Hook.free });
    defer cuda.memory.setHook(prev);
    var h_small = try Head.init(std.testing.allocator, drv, &w, dk, glue, target, 4096);
    defer h_small.deinit(std.testing.allocator);
    var big: Hook = .{};
    cuda.memory.setHook(.{ .ctx = &big, .alloc = Hook.alloc, .free = Hook.free });
    var h_big = try Head.init(std.testing.allocator, drv, &w, dk, glue, target, 131_072);
    defer h_big.deinit(std.testing.allocator);
    const delta_chunks = (131_072 + T) / dsp.chunk - (4096 + T) / dsp.chunk;
    try std.testing.expectEqual(delta_chunks * T * 24 * (dsp.head_dim + 2) * 4, big.bytes - small.bytes);
    try std.testing.expectEqual(@as(usize, 1), h_small.po_streams);
    try std.testing.expectEqual(@as(usize, 1), h_big.po_streams);
}

test "dspark head reservePartials grows monotonically, rolls back on failure, and gates draftMany" {
    const Hook = struct {
        allocs: usize = 0,
        frees: usize = 0,
        bytes: usize = 0,
        next: u64 = 1 << 32,
        fn alloc(ctx: *anyopaque, len: usize) ?u64 {
            const h: *@This() = @ptrCast(@alignCast(ctx));
            h.allocs += 1;
            h.bytes += len;
            const p = h.next;
            h.next += std.mem.alignForward(u64, len, 512);
            return p;
        }
        fn free(ctx: *anyopaque, _: u64) bool {
            const h: *@This() = @ptrCast(@alignCast(ctx));
            h.frees += 1;
            return true;
        }
    };
    const w_proj: dspark.Proj = .{
        .qkv = cuda.modelopt.bf16Weight(0, Q + 2 * KV, H),
        .ctx_kv = cuda.modelopt.bf16Weight(0, 2 * KV, H),
        .o = cuda.modelopt.bf16Weight(0, H, Q),
        .gu = cuda.modelopt.bf16Weight(0, 2 * I, H),
        .down = cuda.modelopt.bf16Weight(0, H, I),
    };
    const w: dspark.Weights = .{
        .proj = .{ w_proj, w_proj, w_proj },
        .norms = undefined,
        .alpha = 0,
        .dflare = 0,
        .mask = 0,
        .norm = 0,
        .hidden_w = 0,
        .hidden_b = 0,
        .markov = 0,
        .rnn = 0,
        .rnn_b = 0,
        .unembed = cuda.modelopt.bf16Weight(0, 200_058, H),
    };
    var tw: @import("loop_weights.zig").Weights = undefined;
    tw.c.text.unpadded_vocab = 200_058;
    var lane: cuda.qmmf.Lane = undefined;
    lane.clusters = false;
    const target: dspark.Target = .{ .w = &tw, .lane = &lane, .unembed = w.unembed };
    const drv: *const cuda.Driver = @ptrFromInt(0x1000);
    const dk: *const dsp.Kernels = @ptrFromInt(0x2000);
    const glue: *const ops.Kernels = @ptrFromInt(0x3000);
    var rec: Hook = .{};
    const prev = cuda.memory.currentHook();
    cuda.memory.setHook(.{ .ctx = &rec, .alloc = Hook.alloc, .free = Hook.free });
    defer cuda.memory.setHook(prev);
    {
        var head = try Head.init(std.testing.allocator, drv, &w, dk, glue, target, 8192);
        defer head.deinit(std.testing.allocator);
        try std.testing.expectEqual(@as(usize, 1), head.po_streams);
        const orig_po = head.po;
        const orig_pml = head.pml;
        // Requests above po_streams are refused before any device copy or launch.
        var c0: dspark.Context = undefined;
        var c1: dspark.Context = undefined;
        var out: [2 * T]u32 = undefined;
        try std.testing.expectError(error.DSparkHoldGeometry, head.draftMany(undefined, &.{ &c0, &c1 }, &.{ 1, 2 }, 1, &out));
        try std.testing.expectError(error.DSparkHoldGeometry, head.reservePartials(max_streams + 1));
        // Failing pml allocation rolls back po and preserves the prior single-stream partials.
        const maxc = head.cap / dsp.chunk + 2;
        const po4_bytes: u64 = 4 * maxc * T * 24 * dsp.head_dim * 4;
        const live_before = rec.allocs - rec.frees;
        const used_before = cuda.memory.usage(false).device;
        const prev_lim = try cuda.memory.setAllocationLimit(used_before + po4_bytes);
        defer _ = cuda.memory.setAllocationLimit(prev_lim) catch {};
        try std.testing.expectError(error.OutOfDeviceMemory, head.reservePartials(4));
        try std.testing.expectEqual(@as(usize, 1), head.po_streams);
        try std.testing.expectEqual(orig_po, head.po);
        try std.testing.expectEqual(orig_pml, head.pml);
        try std.testing.expectEqual(live_before, rec.allocs - rec.frees);
        try std.testing.expectEqual(used_before, cuda.memory.usage(false).device);
        _ = try cuda.memory.setAllocationLimit(prev_lim);
        // Growing to 4 streams replaces the old buffers and allocates 4 * partialsPerStream bytes.
        const bytes_before = rec.bytes;
        const frees_before = rec.frees;
        try head.reservePartials(4);
        try std.testing.expectEqual(@as(usize, 4), head.po_streams);
        try std.testing.expectEqual(4 * Head.partialsPerStream(8192), rec.bytes - bytes_before);
        try std.testing.expectEqual(frees_before + 2, rec.frees);
        // Re-reserving at or below po_streams is a zero-allocation no-op.
        const allocs_after = rec.allocs;
        try head.reservePartials(0);
        try head.reservePartials(2);
        try head.reservePartials(4);
        try std.testing.expectEqual(allocs_after, rec.allocs);
    }
    try std.testing.expectEqual(rec.allocs, rec.frees);
}
