//! Keyed single-token CUDA graph capture and zero-copy ping-pong replay for Qwen4 decode.
const std = @import("std");
const cfg = @import("config.zig");
const graph_fwd = @import("graph.zig");

/// Graph cache key: each slot captures one (state buffer, parity, QSA bucket, output mode) topology.
pub const Key = struct {
    slot_buf: u64,
    parity: u8,
    sparse: u8,
    chunks: u32,
    greedy: u8,
    score_stride: u32,
    scratch_buf: u64 = 0,
    last_buf: u64,
    out_buf: u64,
    out_off: u32,
    moving: u64 = 0,
};

/// Bucket `base_pos` for M=1 QSA scratch sizing so one graph replays 512 (dense) or 1024 (sparse) tokens.
pub fn bucketStart(base_pos: usize, capacity: usize, top: usize, ratio: usize) usize {
    if (capacity == 0 or ratio == 0 or base_pos >= capacity) return base_pos;
    const live = base_pos + 1;
    const limit = top * ratio + ratio - 1;
    if (live <= limit) return base_pos;
    const aligned = std.mem.alignForward(usize, live, 1024);
    return @min(capacity, aligned) - 1;
}

/// Build the M=1 graph key from exact slot/QSA geometry; pure host function for unit testing.
pub fn keyFor(
    slot_buf: u64,
    parity: u1,
    base_pos: usize,
    capacity: usize,
    top: usize,
    ratio: usize,
    scratch_buf: u64,
    last_buf: u64,
    out_buf: u64,
    out_off: usize,
) Key {
    const plan_start = bucketStart(base_pos, capacity, top, ratio);
    const live = plan_start + 1;
    const limit = top * ratio + ratio - 1;
    const sparse = live > limit;
    const chunks = (@min(live, limit) + 511) / 512;
    const stride = if (sparse) @max(@as(usize, 1), live / ratio) else 0;
    return .{
        .slot_buf = slot_buf,
        .parity = parity,
        .sparse = @intFromBool(sparse),
        .chunks = @intCast(chunks),
        .greedy = @intFromBool(out_buf != 0),
        .score_stride = @intCast(stride),
        .scratch_buf = scratch_buf,
        .last_buf = last_buf,
        .out_buf = out_buf,
        .out_off = @intCast(out_off),
    };
}

pub fn DecodeGraph(comptime C: type) type {
    return struct {
        const Self = @This();
        a: std.mem.Allocator,
        cache: C.keyed_graph.Cache(Key, 32) = .{},
        d_embed: C.DeviceBuffer,
        d_ple: C.DeviceBuffer,
        d_pos: C.DeviceBuffer,
        h_embed: C.HostBuffer,
        h_ple: C.HostBuffer,
        copy_done: C.Event,
        has_pending: bool = false,
        active: bool = false,

        pub fn init(a: std.mem.Allocator, d: *const C.Driver, hidden: usize, ple_dim: usize) !Self {
            const emb_bytes = try std.math.mul(usize, hidden, 2);
            const ple_bytes = @max(@as(usize, 16), try std.math.mul(usize, ple_dim, 2));
            var d_embed = try C.DeviceBuffer.alloc(d, emb_bytes);
            errdefer d_embed.free();
            var d_ple = try C.DeviceBuffer.alloc(d, ple_bytes);
            errdefer d_ple.free();
            var d_pos = try C.DeviceBuffer.alloc(d, 4);
            errdefer d_pos.free();
            var h_embed = try C.HostBuffer.alloc(d, emb_bytes);
            errdefer h_embed.free();
            var h_ple = try C.HostBuffer.alloc(d, ple_bytes);
            errdefer h_ple.free();
            const copy_done = try C.Event.init(d, false);
            return .{ .a = a, .d_embed = d_embed, .d_ple = d_ple, .d_pos = d_pos, .h_embed = h_embed, .h_ple = h_ple, .copy_done = copy_done };
        }

        pub fn deinit(self: *Self) void {
            self.cache.clear(self.a);
            self.copy_done.deinit();
            self.h_ple.free();
            self.h_embed.free();
            self.d_pos.free();
            self.d_ple.free();
            self.d_embed.free();
            self.* = undefined;
        }

        pub fn prepare(self: *Self, stream: C.Stream, g: anytype, model: anytype, base_pos: usize, token: u32, problem: *cfg.Problem) !void {
            if (self.has_pending) {
                try self.copy_done.synchronize();
                self.has_pending = false;
            }
            const emb_bytes = try std.math.mul(usize, model.c.hidden, 2);
            if (model.weights.input.buffer) |table| {
                const src = try table.at(try std.math.mul(usize, token, emb_bytes));
                try stream.d.check(stream.d.api.cuMemcpyDtoDAsync_v2(self.d_embed.ptr, src, emb_bytes, stream.handle), "decode graph embed DtoD");
            } else {
                const emb_dst = self.h_embed.slice(u16)[0..model.c.hidden];
                try model.weights.lookup(model.embedding, token, emb_dst, problem);
                try stream.d.check(stream.d.api.cuMemcpyHtoDAsync_v2(self.d_embed.ptr, self.h_embed.bytes.ptr, emb_bytes, stream.handle), "decode graph embed HtoD");
            }
            if (model.c.ple_count > 0) {
                const ple_w = for (model.layers) |layer| {
                    if (layer.ple) |pw| break pw;
                } else return error.Qwen4PleMissing;
                const heads = (model.c.ngram - 1) * model.c.ngram_heads;
                const width = model.c.ple_dim / heads;
                var ids: [256]usize = undefined;
                if (heads > ids.len) return error.Qwen4PleHistory;
                const tok_slice = [_]u32{token};
                try g.ple_history.ids(ple_w.policy, 0, &tok_slice, ids[0..heads]);
                const ple_dst = self.h_ple.slice(u16)[0..model.c.ple_dim];
                try @import("cuda_ple_rows.zig").fill(self.a, model.weights, ple_w.table, ids[0..heads], 1, heads, width, ple_dst, problem, g.ple_bound, null);
                try stream.d.check(stream.d.api.cuMemcpyHtoDAsync_v2(self.d_ple.ptr, self.h_ple.bytes.ptr, ple_dst.len * 2, stream.handle), "decode graph ple HtoD");
            }
            const pos_i32: i32 = @intCast(base_pos);
            try stream.d.check(stream.d.api.cuMemsetD32Async(self.d_pos.ptr, @bitCast(pos_i32), 1, stream.handle), "decode graph pos");
            try self.copy_done.record(stream);
            self.has_pending = true;
        }
    };
}

/// Pre-allocate fixed scratch and graph resources outside CUDA stream capture.
pub fn prepareGpu(comptime Norms: type, comptime DG: type, g: anytype, a: std.mem.Allocator) !void {
    if (DG == void) return;
    if (Norms != void and g.norms == null) g.norms = try Norms.load(g.backend.driver);
    _ = try g.hc_opt.ensureScratch(g.backend.driver);
    if (g.decode_graph == null) g.decode_graph = try DG.init(a, g.backend.driver, g.c.hidden, g.c.ple_dim);
}

/// Convenience entrypoint for Engine.forwardRowsFull to stay lean.
pub fn tryForwardM1(e: anytype, items: anytype, selection: @import("arena.zig").HeadRows, is_prefill: bool, after: anytype, p: *cfg.Problem) !bool {
    if (is_prefill or selection != .all or items.len != 1 or items[0].tokens.len != 1) return false;
    const slot = try e.slotOf(items[0].state);
    return runDecodeM1(e, slot, items[0].tokens[0], @as(?@TypeOf(e.*).Storage.Buffer, null), 0, after, p);
}

/// Stage raw `slot.last` into scratch so mutating draw callbacks cannot corrupt retained logits.
pub fn encodeNonGreedyDraw(e: anytype, slot: anytype, items: anytype, after: anytype) !void {
    try e.scratch.rewind(0);
    const draw_logits = try e.scratch.take(1, e.c.vocab, .bf16);
    try e.backend.copy(draw_logits.buffer, draw_logits.offset, slot.last, 0, e.plan.last_logits);
    try after.encode(&e.gpu, draw_logits, items);
}

/// Run one M=1 decode token via CUDA graph cache (in-graph argmax when `out_buf != null`).
pub fn runDecodeM1(
    e: anytype,
    slot: anytype,
    token: u32,
    out_buf: anytype,
    out_off: usize,
    after: anytype,
    p: *cfg.Problem,
) !bool {
    const G = @TypeOf(e.gpu);
    if (comptime G.kind != .cuda or !@hasDecl(G, "has_decode_graph") or !G.has_decode_graph) return false;
    if (!e.healthy()) return error.Qwen4EngineFailed;
    if (e.gpu.hc_opt.embed_bcast == null) return false;
    if (e.trace != null or e.gpu.profile != null or e.loop4hc != null or e.hc_cascade != null or e.features) return false;
    if (slot.state.hasFrameRotation() or slot.state.visionValue() != null or e.c.hidden != 2048 or e.c.streams != 4 or e.c.ple_count > 1) return false;
    if (token >= e.c.vocab) return error.TokenOutOfRange;
    try slot.state.canBeginMode(1, false);
    const greedy = out_buf != null;
    if (greedy and (e.gpu.hc_opt.argmax_part == null or e.gpu.hc_opt.argmax_final == null)) return false;

    const tokens_arr = [_]u32{token};
    const items = [_]@TypeOf(e.*).Segment{.{ .state = &slot.state, .tokens = &tokens_arr }};
    const verifier = &e.gpu.verifier_plan;
    const tokens = try @import("ple_prefill.zig").gather(&e.gpu, verifier, e.a, &items, 1);
    defer @import("ple_prefill.zig").release(&e.gpu, verifier, e.a, tokens);
    const geometry = try verifier.geometry(&e.c);

    e.gpu.begin() catch |err| {
        e.fail();
        return err;
    };
    errdefer {
        e.fail();
        slot.state.poison();
        slot.state.clearBase();
        e.gpu.discard();
    }
    try e.gpu.prepareDecodeGraph(e.a);
    const dg = &e.gpu.decode_graph.?;
    try dg.prepare(e.backend.stream, &e.gpu, &e.model, slot.state.pos, token, p);
    try slot.state.beginInPlace();

    const Batch = @import("batch_state.zig").Batch(@TypeOf(slot.state));
    var batch: Batch = .{ .items = &items };
    const top = if (e.c.index_ratio > 0) e.c.index_budget / e.c.index_ratio else 0;
    const key = keyFor(
        slot.state.buffer.ptr,
        slot.state.parityBit(),
        slot.state.base_pos,
        slot.state.layout.capacity,
        top,
        @max(@as(usize, 1), e.c.index_ratio),
        e.scratch.buffer.ptr,
        if (greedy) 0 else slot.last.ptr,
        if (out_buf) |ob| ob.ptr else 0,
        out_off,
    );

    const Ops = @import("gpu_ops.zig").Ops(G);
    const Pass = struct {
        e: @TypeOf(e),
        slot: @TypeOf(slot),
        geometry: @TypeOf(geometry),
        batch: *Batch,
        tokens: []const u32,
        out_buf: @TypeOf(out_buf),
        out_off: usize,
        p: *cfg.Problem,
        logits_out: ?Ops.Tensor = null,
        pub fn run(ctx: *@This()) !void {
            ctx.slot.state.phase = .working;
            ctx.slot.state.recorded = @splat(false);
            try ctx.e.scratch.rewind(0);
            var ops: Ops = .{ .gpu = &ctx.e.gpu, .model = &ctx.e.model, .scratch = &ctx.e.scratch, .host = ctx.e.a, .problem = ctx.p, .share_min_rows = ctx.e.o.streams, .trace = null, .profile = null, .head_rows = .all };
            const logits = try graph_fwd.forward(&ops, ctx.geometry, ctx.batch, ctx.tokens);
            ctx.logits_out = logits;
            if (ctx.out_buf) |ob| {
                if (!try ctx.e.gpu.fastArgmax(logits, ob, ctx.out_off)) return error.Qwen4FusedArgmaxUnavailable;
            } else {
                try ctx.e.backend.copy(ctx.slot.last, 0, logits.buffer, logits.offset, ctx.e.plan.last_logits);
            }
        }
    };
    var pass: Pass = .{ .e = e, .slot = slot, .geometry = geometry, .batch = &batch, .tokens = tokens, .out_buf = out_buf, .out_off = out_off, .p = p };
    dg.active = true;
    defer dg.active = false;
    try dg.cache.run(dg.a, e.backend.stream, key, &pass);
    if (slot.state.phase == .working) {
        for (0..slot.state.layout.count) |li| {
            if (!slot.state.recorded[li]) try slot.state.captured(li);
        }
        try slot.state.advanced(tokens);
    }
    if (!greedy) try encodeNonGreedyDraw(e, slot, &items, after);
    try e.gpu.submit();
    slot.has_logits = !greedy;
    return true;
}

test "Qwen4 CUDA: M=1 decode graph bucket keys and zero-copy state ping-pong parity" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 0), bucketStart(0, 65536, 512, 4));
    try t.expectEqual(@as(usize, 2050), bucketStart(2050, 65536, 512, 4));
    try t.expectEqual(@as(usize, 3071), bucketStart(2051, 65536, 512, 4));
    try t.expectEqual(@as(usize, 3071), bucketStart(3071, 65536, 512, 4));
    try t.expectEqual(@as(usize, 4095), bucketStart(3072, 65536, 512, 4));
    try t.expectEqual(@as(usize, 65535), bucketStart(65535, 65536, 512, 4));

    const k0 = keyFor(0x1000, 0, 10, 65536, 512, 4, 0x3000, 0, 0x2000, 16);
    const k1 = keyFor(0x1000, 0, 500, 65536, 512, 4, 0x3000, 0, 0x2000, 16);
    try t.expectEqual(k0, k1);
    const k_p1 = keyFor(0x1000, 1, 500, 65536, 512, 4, 0x3000, 0, 0x2000, 16);
    try t.expect(!std.meta.eql(k0, k_p1));
    const k_scr = keyFor(0x1000, 0, 10, 65536, 512, 4, 0x4000, 0, 0x2000, 16);
    try t.expect(!std.meta.eql(k0, k_scr));
    const ks0 = keyFor(0x1000, 0, 2051, 65536, 512, 4, 0x3000, 0, 0x2000, 16);
    const ks1 = keyFor(0x1000, 0, 3071, 65536, 512, 4, 0x3000, 0, 0x2000, 16);
    try t.expectEqual(ks0, ks1);
    try t.expectEqual(@as(u8, 1), ks0.sparse);
    try t.expectEqual(@as(u32, 768), ks0.score_stride);

    // 256K QSA geometry with >= 256 chunks must not overflow GraphKey.chunks.
    const k256 = keyFor(0x1000, 0, 130560, 262144, 32768, 4, 0x3000, 0, 0x2000, 0);
    try t.expectEqual(@as(u32, 256), k256.chunks);
    const k512 = keyFor(0x1000, 0, 262143, 262144, 65536, 4, 0x3000, 0, 0x2000, 0);
    try t.expectEqual(@as(u32, 512), k512.chunks);
    try t.expect(!std.meta.eql(k256, k512));

    const DummyB = struct {
        pub const Buffer = usize;
        copies: usize = 0,
        pub fn allocationBytes(n: usize) !u64 {
            return n;
        }
        pub fn allocate(_: *@This(), _: usize) !Buffer {
            return 1;
        }
        pub fn zero(_: *@This(), _: Buffer, _: usize, _: usize) !void {}
        pub fn copy(self: *@This(), _: Buffer, _: usize, _: Buffer, _: usize, _: usize) !void {
            self.copies += 1;
        }
        pub fn drain(_: *@This()) !void {}
        pub fn release(_: *@This(), _: Buffer) void {}
    };
    var prob: cfg.Problem = .{};
    var c = try cfg.parse(t.allocator, @embedFile("fixtures/tiny-dense.json"), &prob);
    defer c.deinit();
    var b: DummyB = .{};
    var st = try @import("state.zig").State(DummyB).open(t.allocator, &b, &c, 64, 16, std.math.maxInt(u64));
    defer st.close() catch unreachable;
    try st.reset();
    const base_off = st.currentOffset();
    try st.beginInPlace();
    try t.expectEqual(@as(usize, 0), b.copies);
    for (0..st.layers()) |li| try st.captured(li);
    try st.advanced(&.{1});
    try st.keep(1);
    try t.expectEqual(@as(usize, 0), b.copies);
    try t.expectEqual(@as(u1, 1), st.parityBit());
    try t.expectEqual(base_off + 2 * st.layout.state_bytes, st.currentOffset());
    try st.beginInPlace();
    try st.abort();
    try t.expectEqual(@as(u1, 1), st.parityBit());
    try t.expectEqual(@as(usize, 0), b.copies);
    try st.begin(2);
    try t.expectEqual(@as(u1, 0), st.parityBit());
    try t.expectEqual(@as(usize, 2), b.copies);
}

test "Qwen4 CUDA: non-greedy decode graph draw preserves raw slot.last across mutating callback" {
    const t = std.testing;
    const MemB = struct {
        pub const Buffer = []u8;
        a: std.mem.Allocator,
        pub fn allocationBytes(n: usize) !u64 {
            return n;
        }
        pub fn allocate(self: *@This(), n: usize) !Buffer {
            const buf = try self.a.alloc(u8, n);
            @memset(buf, 0);
            return buf;
        }
        pub fn copy(_: *@This(), dst: Buffer, dst_off: usize, src: Buffer, src_off: usize, n: usize) !void {
            @memcpy(dst[dst_off..][0..n], src[src_off..][0..n]);
        }
        pub fn release(self: *@This(), buf: Buffer) void {
            self.a.free(buf);
        }
    };
    const Arena = @import("arena.zig").Arena(MemB);
    var b: MemB = .{ .a = t.allocator };
    var scratch = try Arena.open(&b, 64, 64);
    defer scratch.releaseDrained();
    const last = try b.allocate(16);
    defer b.release(last);
    std.mem.writeInt(u16, last[0..2], 0x4000, .little);
    std.mem.writeInt(u16, last[2..4], 0x3f80, .little);

    const FakeGpu = struct {};
    const FakeEngine = struct {
        c: struct { vocab: usize = 8 } = .{},
        plan: struct { last_logits: usize = 16 } = .{},
        backend: *MemB,
        scratch: *Arena,
        gpu: FakeGpu = .{},
    };
    var eng: FakeEngine = .{ .backend = &b, .scratch = &scratch };
    var slot = .{ .last = last };
    const MutDraw = struct {
        saw: u16 = 0,
        pub fn encode(self: *@This(), _: *FakeGpu, logits: Arena.Tensor, _: []const u8) !void {
            self.saw = std.mem.readInt(u16, logits.buffer[logits.offset..][0..2], .little);
            std.mem.writeInt(u16, logits.buffer[logits.offset..][0..2], 0xff80, .little);
        }
    };
    var draw: MutDraw = .{};
    const items = [_]u8{0};
    try encodeNonGreedyDraw(&eng, &slot, &items, &draw);
    try t.expectEqual(@as(u16, 0x4000), draw.saw);
    try t.expectEqual(@as(u16, 0x4000), std.mem.readInt(u16, slot.last[0..2], .little));
    try t.expectEqual(@as(u16, 0x3f80), std.mem.readInt(u16, slot.last[2..4], .little));
}

test "Qwen4 CUDA: idle reclaim clears cached decode graphs before freeing scratch" {
    const t = std.testing;
    const FakeBackend = struct {
        pub const Buffer = u64;
        next_ptr: u64 = 0x1000,
        released: usize = 0,
        pub fn drain(_: *@This()) !void {}
        pub fn allocate(self: *@This(), _: usize) !Buffer {
            const p = self.next_ptr;
            self.next_ptr += 0x1000;
            return p;
        }
        pub fn release(self: *@This(), _: Buffer) void {
            self.released += 1;
        }
    };
    const FakeState = struct {
        released: bool = false,
        pub fn isReleased(self: *const @This()) bool {
            return self.released;
        }
        pub fn releaseIdleDrained(self: *@This()) void {
            self.released = true;
        }
        pub fn restoreIdle(self: *@This()) !void {
            self.released = false;
        }
    };
    const FakeSlot = struct {
        leased: bool = false,
        has_logits: bool = false,
        rows: ?u64 = null,
        rows_end: usize = 0,
        last: u64 = 0x500,
        state: FakeState = .{},
    };
    const FakeGpu = struct {
        cleared: usize = 0,
        pub fn clearDecodeGraphDrained(self: *@This()) void {
            self.cleared += 1;
        }
    };
    const FakeEngine = struct {
        backend: *FakeBackend,
        gpu: FakeGpu = .{},
        scratch: @import("arena.zig").Arena(FakeBackend),
        slots: []FakeSlot,
        created: usize,
        features: bool = false,
        plan: struct { last_logits: usize = 16 } = .{},
        pub fn healthy(_: *const @This()) bool {
            return true;
        }
        pub fn featureRows(_: *const @This()) usize {
            return 0;
        }
        pub fn featureRowBytes(_: *const @This()) usize {
            return 0;
        }
    };
    var b: FakeBackend = .{};
    var slots = [_]FakeSlot{.{}};
    var e: FakeEngine = .{
        .backend = &b,
        .scratch = .{ .backend = &b, .buffer = try b.allocate(64), .capacity = 64 },
        .slots = &slots,
        .created = 1,
    };
    const p0 = e.scratch.buffer;
    try @import("idle_buffers.zig").reclaim(&e, false);
    try t.expectEqual(@as(usize, 1), e.gpu.cleared);
    try @import("idle_buffers.zig").restore(&e, &slots[0]);
    const p1 = e.scratch.buffer;
    try t.expect(p1 != p0);
    const k0 = keyFor(0x1000, 0, 10, 65536, 512, 4, p0, 0, 0x2000, 0);
    const k1 = keyFor(0x1000, 0, 10, 65536, 512, 4, p1, 0, 0x2000, 0);
    try t.expect(!std.meta.eql(k0, k1));
    e.scratch.releaseDrained();
}
