//! End-to-end 2-node Prefill->TCP-Handover->Decode bit-exactness and MKVH protocol-2 hybrid state round-trips.
const std = @import("std");
const platform = @import("sys");
const fabric = @import("fabric");
const lanes = @import("lanes");
const auth = platform.rank_auth;
const toy = @import("toy.zig");
const round = @import("round.zig");
const exchange = @import("exchange.zig");
const dw = @import("disagg_wire.zig");
const handover = @import("disagg_handover.zig");

const io = std.testing.io;
const roundtrip_secret = "tensorfold-bitexact-disagg-tcp-roundtrip-secret-99";
const page_dims = [_]fabric.manifest.Dim{ .kv, .head, .block, .token, .head_dim };

const toyFingerprint = @import("disagg_toy_decode.zig").toyFingerprint;
const ToyDecodeNode = @import("disagg_toy_decode.zig").ToyDecodeNode;

/// Draws the next token with lanes.sampling.choose so prefill and decode match single-node sampling exactly.
fn drawToken(a: std.mem.Allocator, logits: []const f32, position: u64, spec: ?dw.SamplingSpec) !u32 {
    const vals = try a.alloc(f64, logits.len);
    defer a.free(vals);
    const ids = try a.alloc(u64, logits.len);
    defer a.free(ids);
    for (logits, vals, ids, 0..) |l, *v, *id, i| {
        v.* = @floatCast(l);
        id.* = @intCast(i);
    }
    const s: lanes.sampling.Sampling = if (spec) |sp| .{
        .seed = sp.seed,
        .temperature = @floatCast(sp.temperature()),
        .top_k = sp.top_k,
        .top_p = @floatCast(sp.topP()),
        .min_p = @floatCast(sp.minP()),
    } else .{ .seed = 0, .temperature = 0, .top_k = 0, .top_p = 1.0, .min_p = 0.0 };
    return @intCast(try lanes.sampling.choose(a, vals, ids, position, s));
}

/// Node 0 (Prefill): runs prompt prefill + first token draw on toy.Rank and exports MKVH protocol-1 KV pages.
const ToyPrefillNode = struct {
    gpa: std.mem.Allocator,
    weights: *const toy.Weights,
    rank: toy.Rank,
    mem: *exchange.Mem,
    next_slot: std.atomic.Value(u32) = .init(1),
    live_slots: std.atomic.Value(u32) = .init(0),
    lock: std.atomic.Mutex = .unlocked,

    const Lease = struct {
        node: *ToyPrefillNode,
        slot: u32,
    };

    fn init(gpa: std.mem.Allocator, w: *const toy.Weights) !ToyPrefillNode {
        const mem = try exchange.Mem.init(gpa, 1);
        errdefer mem.deinit();
        const rank = try toy.Rank.init(gpa, w, 0, 1);
        return .{ .gpa = gpa, .weights = w, .rank = rank, .mem = mem };
    }

    fn deinit(n: *ToyPrefillNode) void {
        n.rank.deinit();
        n.mem.deinit();
    }

    fn executor(n: *ToyPrefillNode) handover.PrefillExecutor {
        return .{ .ptr = n, .fingerprint_fn = fpFn, .prefill_fn = prefillFn };
    }

    fn fpFn(ptr: *anyopaque) dw.Fingerprint {
        const n: *ToyPrefillNode = @ptrCast(@alignCast(ptr));
        return toyFingerprint(n.weights.dims);
    }

    fn releaseLease(ptr: *anyopaque) void {
        const lease: *Lease = @ptrCast(@alignCast(ptr));
        const n = lease.node;
        while (!n.lock.tryLock()) std.atomic.spinLoopHint();
        n.rank.release(lease.slot);
        n.lock.unlock();
        _ = n.live_slots.fetchSub(1, .acq_rel);
        n.gpa.destroy(lease);
    }

    fn prefillFn(ptr: *anyopaque, a: std.mem.Allocator, handoff_id: [16]u8, prompt: []const u32, sampling: ?dw.SamplingSpec, compute_first_token: bool) anyerror!handover.PrefillOutput {
        const n: *ToyPrefillNode = @ptrCast(@alignCast(ptr));
        const dims = n.weights.dims;
        const slot = n.next_slot.fetchAdd(1, .acq_rel);
        const lease = try n.gpa.create(Lease);
        lease.* = .{ .node = n, .slot = slot };
        errdefer n.gpa.destroy(lease);
        _ = n.live_slots.fetchAdd(1, .acq_rel);
        errdefer _ = n.live_slots.fetchSub(1, .acq_rel);

        while (!n.lock.tryLock()) std.atomic.spinLoopHint();
        defer n.lock.unlock();
        errdefer n.rank.release(slot);

        const rows = try a.alloc(round.Row, prompt.len);
        for (prompt, rows, 0..) |tok, *r, i| r.* = .{ .slot = slot, .token = tok, .index = @intCast(i), .sample = compute_first_token and (i + 1 == prompt.len) };
        const logits = if (compute_first_token) try a.alloc(f32, dims.vocab) else null;
        try n.rank.forward(a, n.mem.endpoint(0), rows, logits);
        const first_tok: ?u32 = if (logits) |l| try drawToken(a, l, prompt.len, sampling) else null;

        const n_tok: usize = prompt.len;
        const layers = try a.alloc(fabric.manifest.Layer, dims.layers);
        const sources = try a.alloc(fabric.frames.Source, dims.layers);
        const shape = try a.dupe(u64, &[_]u64{ 2, dims.heads, n_tok, 1, dims.hd });
        const row_ids = try a.alloc(u64, n_tok);
        for (row_ids, 0..) |*r, i| r.* = @intCast(i);

        for (0..dims.layers) |li| {
            const layer_floats = try a.alloc(f32, 2 * dims.heads * n_tok * dims.hd);
            for (0..dims.heads) |h| {
                const kv = n.rank.slotHeadKv(slot, @intCast(li), @intCast(h)) orelse return error.MissingKvCache;
                for (0..n_tok) |t| {
                    const src_k = kv[t * 2 * dims.hd ..][0..dims.hd];
                    const src_v = kv[t * 2 * dims.hd + dims.hd ..][0..dims.hd];
                    const dst_k = ((0 * dims.heads + h) * n_tok + t) * dims.hd;
                    const dst_v = ((1 * dims.heads + h) * n_tok + t) * dims.hd;
                    @memcpy(layer_floats[dst_k..][0..dims.hd], src_k);
                    @memcpy(layer_floats[dst_v..][0..dims.hd], src_v);
                }
            }
            layers[li] = .{ .index = @intCast(li), .kind = .attention, .shape = shape, .dims = &page_dims, .dtype = .float32, .heads = dims.heads, .total_heads = dims.heads, .head_size = dims.hd };
            sources[li] = .{ .bytes = std.mem.sliceAsBytes(layer_floats), .shape = shape, .block_dim = 2, .elem = 4, .rows = row_ids };
        }

        return .{
            .first_token = first_tok,
            .state_tokens = @intCast(n_tok),
            .manifest = .{ .handoff = handoff_id, .model = toyFingerprint(dims).model_id, .prompt_tokens = @intCast(n_tok), .first_token = 0, .token_sha256 = fabric.wire.tokenSha256(prompt), .block_size = 1, .tp_rank = 0, .tp_size = 1, .layers = layers, .frames = 0 },
            .sources = sources,
            .release_ctx = lease,
            .release_fn = releaseLease,
        };
    }
};

fn runBitExactCompare(a: std.mem.Allocator, sampling: ?dw.SamplingSpec) !void {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const al = arena.allocator();
    const dims: toy.Dims = .{};
    const weights = try toy.Weights.init(al, dims, 0x2026_1220);
    const prompt = [_]u32{ 3, 17, 42, 8, 61, 19, 5, 73 };
    const decode_steps: usize = 12;

    const base_mem = try exchange.Mem.init(a, 1);
    defer base_mem.deinit();
    var base_rank = try toy.Rank.init(a, &weights, 0, 1);
    defer base_rank.deinit();

    const p_rows = try al.alloc(round.Row, prompt.len);
    for (prompt, p_rows, 0..) |tok, *r, i| r.* = .{ .slot = 1, .token = tok, .index = @intCast(i), .sample = (i + 1 == prompt.len) };
    const base_first_logits = try al.alloc(f32, dims.vocab);
    try base_rank.forward(al, base_mem.endpoint(0), p_rows, base_first_logits);

    var base_tokens: [decode_steps]u32 = undefined;
    var base_logits = try al.alloc([]f32, decode_steps - 1);
    base_tokens[0] = try drawToken(a, base_first_logits, prompt.len, sampling);
    for (1..decode_steps) |step| {
        const pos: u32 = @intCast(prompt.len + step - 1);
        base_logits[step - 1] = try al.alloc(f32, dims.vocab);
        try base_rank.forward(al, base_mem.endpoint(0), &.{.{ .slot = 1, .token = base_tokens[step - 1], .index = pos, .sample = true }}, base_logits[step - 1]);
        base_tokens[step] = try drawToken(a, base_logits[step - 1], pos + 1, sampling);
    }

    const secret = try auth.Secret.fromBytes(roundtrip_secret);
    var prefill_node = try ToyPrefillNode.init(a, &weights);
    defer prefill_node.deinit();
    const srv = try handover.PrefillServer.start(a, io, "127.0.0.1", 0, secret, prefill_node.executor(), .{
        .io_timeout_ms = 5_000,
        .max_chunk_bytes = 256,
    });
    defer srv.stop();

    var decode_node = try ToyDecodeNode.init(a, &weights, 7);
    defer decode_node.deinit();
    const pulled = try handover.pullPrefill(a, io, "127.0.0.1", srv.port(), &secret, @splat(0xab), &prompt, .{
        .connect_timeout_ms = 5_000,
        .io_timeout_ms = 5_000,
        .max_chunk_bytes = 256,
        .compute_first_token = true,
        .sampling = sampling,
    }, decode_node.sink());

    try std.testing.expectEqual(@as(u32, prompt.len), pulled.state_tokens);
    try std.testing.expect(pulled.chunks >= dims.layers * 2);
    try std.testing.expectEqual(base_tokens[0], pulled.first_token.?);
    try std.testing.expectEqual(@as(u32, 0), decode_node.active_staging);
    try std.testing.expectEqual(@as(u32, 1), decode_node.commits);
    try std.testing.expectEqual(@as(u32, 0), decode_node.aborts);

    var disagg_tokens: [decode_steps]u32 = undefined;
    disagg_tokens[0] = pulled.first_token.?;
    const step_logits = try al.alloc(f32, dims.vocab);
    for (1..decode_steps) |step| {
        const pos: u32 = @intCast(prompt.len + step - 1);
        try decode_node.rank.forward(al, decode_node.mem.endpoint(0), &.{.{ .slot = 7, .token = disagg_tokens[step - 1], .index = pos, .sample = true }}, step_logits);
        for (base_logits[step - 1], step_logits) |want, got| {
            try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
        }
        disagg_tokens[step] = try drawToken(a, step_logits, pos + 1, sampling);
        try std.testing.expectEqual(base_tokens[step], disagg_tokens[step]);
    }

    for (0..dims.layers) |li| for (0..dims.heads) |h| {
        const want_kv = base_rank.slotHeadKv(1, @intCast(li), @intCast(h)).?;
        const got_kv = decode_node.rank.slotHeadKv(7, @intCast(li), @intCast(h)).?;
        try std.testing.expectEqual(want_kv.len, got_kv.len);
        for (want_kv, got_kv) |w, g| try std.testing.expectEqual(@as(u32, @bitCast(w)), @as(u32, @bitCast(g)));
    };

    var waited: usize = 0;
    while (srv.activeSlots() > 0 and waited < 500) : (waited += 1) fabric.words.pause(std.time.ns_per_ms);
    try std.testing.expectEqual(@as(u32, 0), srv.activeSlots());
    try std.testing.expectEqual(@as(u32, 0), prefill_node.live_slots.load(.acquire));
    try std.testing.expectEqual(@as(u64, 1), srv.completedCount());
}

test "end-to-end 2-node Prefill->TCP-Handover->Decode matches single-node execution bit-for-bit (greedy and seeded)" {
    const a = std.testing.allocator;
    try runBitExactCompare(a, null);
    try runBitExactCompare(a, dw.SamplingSpec.fromFloats(0x51a7_c0de_1234_5678, 0.8, 16, 0.92, 0.01));
}

test "end-to-end 2-node MKVH protocol-2 hybrid attention+recurrent state handover over authenticated TCP is byte-exact" {
    const a = std.testing.allocator;
    const secret = try auth.Secret.fromBytes(roundtrip_secret);
    const plan: fabric.hybrid_export.Plan = .{
        .g = .{ .linear = 6, .attention = 2, .rec_bytes = 2 * 2 * 2 * 4, .conv_bytes = 3 * 4 * 2, .kv_heads = 2, .row_bytes = 4 * 2 },
        .s = .{ .rec = .{ 2, 2, 2 }, .conv = .{ 3, 4 }, .head_dim = 4, .interval = 4 },
        .at = 8,
        .block = 2,
    };
    const fp: dw.Fingerprint = .{
        .model_id = "hybrid-qwen-mini",
        .revision_sha256 = @splat(0x91),
        .quant_tag = "bf16",
        .backend = .cuda,
        .kv_layout_tag = 0x4d4b_5648_0002,
        .num_layers = plan.layers(),
        .num_kv_heads = plan.g.kv_heads,
        .head_dim = @intCast(plan.s.head_dim),
        .kv_dtype = .bfloat16,
        .recurrent_layers = plan.g.linear,
        .recurrent_state_bytes = plan.g.fixed(),
        .block_size = plan.block,
        .vocab_size = 32000,
    };

    const src_img = try a.alloc(u8, @intCast(plan.g.bytes(plan.at)));
    defer a.free(src_img);
    for (src_img, 0..) |*b, i| b.* = @truncate(i *% 37 +% 13);

    const HybridExec = struct {
        plan: fabric.hybrid_export.Plan,
        fp: dw.Fingerprint,
        img: []const u8,
        fn fpFn(ptr: *anyopaque) dw.Fingerprint {
            return @as(*@This(), @ptrCast(@alignCast(ptr))).fp;
        }
        fn prefillFn(ptr: *anyopaque, al: std.mem.Allocator, handoff_id: [16]u8, prompt: []const u32, _: ?dw.SamplingSpec, _: bool) anyerror!handover.PrefillOutput {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            const built = try fabric.hybrid_export.build(al, self.plan, self.img);
            return .{
                .first_token = 123,
                .state_tokens = self.plan.at,
                .manifest = .{ .protocol = fabric.wire.recurrent_version, .handoff = handoff_id, .model = self.fp.model_id, .prompt_tokens = self.plan.at, .first_token = 0, .token_sha256 = fabric.wire.tokenSha256(prompt[0..self.plan.at]), .block_size = self.plan.block, .tp_rank = 0, .tp_size = 1, .layers = built.layers, .frames = 0 },
                .sources = built.sources,
            };
        }
    };

    const HybridSink = struct {
        gpa: std.mem.Allocator,
        plan: fabric.hybrid_export.Plan,
        fp: dw.Fingerprint,
        landed_img: []u8,
        committed: bool = false,
        fn fpFn(ptr: *anyopaque) dw.Fingerprint {
            return @as(*@This(), @ptrCast(@alignCast(ptr))).fp;
        }
        fn beginFn(ptr: *anyopaque, _: [16]u8, _: dw.HandoverMeta, _: fabric.manifest.Manifest) anyerror!*anyopaque {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            const l = try self.gpa.create(fabric.hybrid_export.Landing);
            l.* = .{ .plan = self.plan, .image = self.landed_img };
            return l;
        }
        fn putFn(_: *anyopaque, slot_ptr: *anyopaque, layer: *const fabric.manifest.Layer, row_start: u64, rows: u64, bytes: []const u8) anyerror!void {
            const l: *fabric.hybrid_export.Landing = @ptrCast(@alignCast(slot_ptr));
            try l.put(layer, row_start, rows, bytes);
        }
        fn commitFn(ptr: *anyopaque, slot_ptr: *anyopaque, _: []const u32, _: ?u32) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            const l: *fabric.hybrid_export.Landing = @ptrCast(@alignCast(slot_ptr));
            if (!l.whole()) return error.TruncatedState;
            self.gpa.destroy(l);
            self.committed = true;
        }
        fn abortFn(ptr: *anyopaque, slot_ptr: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            const l: *fabric.hybrid_export.Landing = @ptrCast(@alignCast(slot_ptr));
            self.gpa.destroy(l);
        }
    };

    var hexec: HybridExec = .{ .plan = plan, .fp = fp, .img = src_img };
    const srv = try handover.PrefillServer.start(a, io, "127.0.0.1", 0, secret, .{ .ptr = &hexec, .fingerprint_fn = HybridExec.fpFn, .prefill_fn = HybridExec.prefillFn }, .{ .io_timeout_ms = 5_000, .max_chunk_bytes = 96 });
    defer srv.stop();

    const dst_img = try a.alloc(u8, src_img.len);
    defer a.free(dst_img);
    @memset(dst_img, 0);
    var hsink: HybridSink = .{ .gpa = a, .plan = plan, .fp = fp, .landed_img = dst_img };
    const prompt = [_]u32{ 10, 20, 30, 40, 50, 60, 70, 80 };
    const res = try handover.pullPrefill(a, io, "127.0.0.1", srv.port(), &secret, @splat(0xcd), &prompt, .{ .connect_timeout_ms = 5_000, .io_timeout_ms = 5_000, .max_chunk_bytes = 96 }, .{ .ptr = &hsink, .fingerprint_fn = HybridSink.fpFn, .begin_fn = HybridSink.beginFn, .put_chunk_fn = HybridSink.putFn, .commit_fn = HybridSink.commitFn, .abort_fn = HybridSink.abortFn });
    try std.testing.expect(hsink.committed);
    try std.testing.expectEqual(@as(?u32, 123), res.first_token);
    try std.testing.expectEqual(@as(u64, src_img.len), res.bytes);
    try std.testing.expectEqualSlices(u8, src_img, dst_img);
}

test "end-to-end tampered StateChunk over authenticated TCP fails closed without corrupting decode caches" {
    const a = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const al = arena.allocator();
    const dims: toy.Dims = .{};
    const weights = try toy.Weights.init(al, dims, 0x2026_1220);
    const prompt = [_]u32{ 3, 17, 42, 8 };
    const secret = try auth.Secret.fromBytes(roundtrip_secret);
    const tcp_frame = @import("tcp_frame.zig");

    var lis = try tcp_frame.Listener.open(io, "127.0.0.1", 0, &secret);
    defer lis.close();

    const BadChunkPeer = struct {
        lis: *const tcp_frame.Listener,
        secret: *const auth.Secret,
        fp: dw.Fingerprint,
        fn run(p: *@This()) void {
            var local: std.heap.ArenaAllocator = .init(std.heap.c_allocator);
            defer local.deinit();
            const aa = local.allocator();
            var acc = p.lis.accept(p.secret, &.{.disagg_kv}, 3_000) catch return;
            defer acc.stream.close();
            const f = acc.stream.recvFrameAlloc(aa, 64 << 10, 3_000) catch return;
            const req = dw.decodePrefillRequest(aa, f.payload) catch return;
            const shape = [_]u64{ 2, p.fp.num_kv_heads, req.prompt.len, 1, p.fp.head_dim };
            const layers = [_]fabric.manifest.Layer{
                .{ .index = 0, .kind = .attention, .shape = &shape, .dims = &page_dims, .dtype = .float32, .heads = p.fp.num_kv_heads, .total_heads = p.fp.num_kv_heads, .head_size = p.fp.head_dim },
            };
            var mw: std.Io.Writer.Allocating = .init(aa);
            fabric.manifest.write(.{
                .handoff = req.handoff_id,
                .model = p.fp.model_id,
                .prompt_tokens = @intCast(req.prompt.len),
                .first_token = 0,
                .token_sha256 = fabric.wire.tokenSha256(req.prompt),
                .block_size = 1,
                .tp_rank = 0,
                .tp_size = 1,
                .layers = &layers,
                .frames = 1,
            }, &mw.writer) catch return;
            const chunk_len: usize = 2 * p.fp.num_kv_heads * req.prompt.len * p.fp.head_dim * 4;
            const raw = aa.alloc(u8, chunk_len) catch return;
            @memset(raw, 0x22);
            var sha: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(raw, &sha, .{});
            const meta = dw.encodeHandoverMeta(aa, .{
                .handoff_id = req.handoff_id,
                .fingerprint = p.fp,
                .prompt_len = @intCast(req.prompt.len),
                .prompt_sha256 = req.prompt_sha256,
                .state_tokens = @intCast(req.prompt.len),
                .first_token = 5,
                .total_chunks = 1,
                .total_state_bytes = chunk_len,
                .state_sha256 = sha,
                .manifest_json = mw.written(),
            }) catch return;
            acc.stream.sendFrame(@backingInt(dw.Kind.handover_meta), meta, 64 << 10, 3_000) catch return;
            const wire = dw.encodeStateChunk(aa, .{
                .handoff_id = req.handoff_id,
                .chunk_index = 0,
                .layer_index = 0,
                .kind = .attention,
                .row_start = 0,
                .rows = req.prompt.len,
                .payload_sha256 = dw.chunkDigest(req.handoff_id, 0, 0, .attention, 0, req.prompt.len, raw),
                .payload = raw,
            }) catch return;
            wire[wire.len - 1] ^= 0x55;
            acc.stream.sendFrame(@backingInt(dw.Kind.state_chunk), wire, 64 << 10, 3_000) catch return;
        }
    };

    var peer: BadChunkPeer = .{ .lis = &lis, .secret = &secret, .fp = toyFingerprint(dims) };
    const t = try std.Thread.spawn(.{}, BadChunkPeer.run, .{&peer});
    var decode_node = try ToyDecodeNode.init(a, &weights, 9);
    defer decode_node.deinit();
    const res = handover.pullPrefill(a, io, "127.0.0.1", lis.port, &secret, @splat(0xef), &prompt, .{
        .connect_timeout_ms = 3_000,
        .io_timeout_ms = 3_000,
    }, decode_node.sink());
    t.join();
    try std.testing.expectError(error.ChecksumMismatch, res);
    try std.testing.expectEqual(@as(u32, 0), decode_node.active_staging);
    try std.testing.expectEqual(@as(u32, 0), decode_node.commits);
    try std.testing.expectEqual(@as(u32, 1), decode_node.aborts);
    try std.testing.expectEqual(@as(?[]const f32, null), decode_node.rank.slotHeadKv(9, 0, 0));
}
