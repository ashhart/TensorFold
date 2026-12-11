//! Keyed CUDA graph capture and replay for Qwen4 forward steps using pre-uploaded staging inputs.
const std = @import("std");
const cfg = @import("config.zig");
const cuda_attention = @import("cuda_attention.zig");
const graph = @import("graph.zig");

pub const max_graphs: usize = 64;

fn alignUp(n: usize, a: usize) usize {
    return (n + a - 1) & ~(a - 1);
}

/// Device staging layout for per-step positions and PLE embeddings uploaded before graph launch.
pub const StagingLayout = struct {
    pos_bytes: usize,
    ple_offsets: [cfg.max_layers]usize,
    ple_layer_bytes: usize,
    total_bytes: usize,

    pub fn of(c: *const cfg.Config, streams: usize, rows: usize) !StagingLayout {
        const pos_bytes = alignUp(try std.math.mul(usize, streams, 4), 16);
        const ple_layer_bytes = if (c.ple_count > 0)
            alignUp(try std.math.mul(usize, try std.math.mul(usize, rows, c.ple_dim), 2), 16)
        else
            0;
        var offsets: [cfg.max_layers]usize = @splat(0);
        var cursor = pos_bytes;
        for (0..c.layers) |i| {
            if (!c.ple[i]) continue;
            offsets[i] = cursor;
            cursor = try std.math.add(usize, cursor, ple_layer_bytes);
        }
        return .{
            .pos_bytes = pos_bytes,
            .ple_offsets = offsets,
            .ple_layer_bytes = ple_layer_bytes,
            .total_bytes = cursor,
        };
    }

    pub fn bytes(c: *const cfg.Config, streams: usize, rows: usize) !usize {
        return (try of(c, streams, rows)).total_bytes;
    }
};

/// Indexed-attention launch parameters baked into captured Qwen4 CUDA graphs.
pub const AttentionShape = struct {
    chunks: u32 = 0,
    sparse: bool = false,
    score_stride: u32 = 0,

    pub fn of(c: *const cfg.Config, start: usize, rows: usize, capacity: usize) !AttentionShape {
        const has_indexed = for (c.kinds[0..c.layers]) |kind| {
            if (kind == .indexed_attention) break true;
        } else false;
        if (!has_indexed) return .{};
        var problem: cfg.Problem = .{};
        const geom = try cuda_attention.Geometry.of(c, &problem);
        const z = try cuda_attention.sizes(geom, .{
            .rows = rows,
            .start = start,
            .capacity = capacity,
            .eps = c.eps,
            .gate = false,
        });
        return .{
            .chunks = @intCast(z.chunks),
            .sparse = z.sparse,
            .score_stride = if (z.sparse) @intCast(z.score_stride) else 0,
        };
    }
};

/// Per-segment invariant metadata hashed into the graph cache key.
pub const SegmentKey = struct {
    slot_index: u32,
    rows: u16,
    capacity: u32,
    state_bytes: u64,
    state_ptr: u64,
    last_ptr: u64,
    taps_ptr: u64,
    attn_chunks: u32 = 0,
    attn_sparse: bool = false,
    attn_score_stride: u32 = 0,
};

/// Graph cache key compatible with `cuda.keyed_graph.Cache` (dynamic inputs live in fixed staging buffers).
pub const Key = struct {
    streams: u16,
    total_rows: u16,
    tap_count: u8,
    shape_hash: u64,
    ptr_hash: u64,
    moving: u64 = 0,

    pub fn slot(self: Key) Key {
        var out = self;
        out.moving = 0;
        return out;
    }

    pub fn build(
        scratch_ptr: u64,
        inputs_ptr: u64,
        tap_scratch_ptr: u64,
        tap_count: usize,
        total_rows: usize,
        segs: []const SegmentKey,
    ) Key {
        var sh = std.hash.Wyhash.init(0x517cc1b727220a95);
        var ph = std.hash.Wyhash.init(0x9e3779b97f4a7c15);
        var mh = std.hash.Wyhash.init(0x2545f4914f6cdd1d);
        var has_moving = false;
        const n: u16 = @intCast(segs.len);
        const rows: u16 = @intCast(total_rows);
        const taps: u8 = @intCast(tap_count);
        sh.update(std.mem.asBytes(&n));
        sh.update(std.mem.asBytes(&rows));
        sh.update(std.mem.asBytes(&taps));
        ph.update(std.mem.asBytes(&scratch_ptr));
        ph.update(std.mem.asBytes(&inputs_ptr));
        ph.update(std.mem.asBytes(&tap_scratch_ptr));
        for (segs, 0..) |s, i| {
            const sparse_flag: u8 = @intFromBool(s.attn_sparse);
            const score_stride: u32 = if (s.attn_sparse) s.attn_score_stride else 0;
            sh.update(std.mem.asBytes(&s.slot_index));
            sh.update(std.mem.asBytes(&s.rows));
            sh.update(std.mem.asBytes(&s.capacity));
            sh.update(std.mem.asBytes(&s.state_bytes));
            sh.update(std.mem.asBytes(&s.attn_chunks));
            sh.update(&.{sparse_flag});
            ph.update(std.mem.asBytes(&s.state_ptr));
            ph.update(std.mem.asBytes(&s.last_ptr));
            ph.update(std.mem.asBytes(&s.taps_ptr));
            if (score_stride != 0) has_moving = true;
            const seg_idx: u32 = @intCast(i);
            mh.update(std.mem.asBytes(&seg_idx));
            mh.update(std.mem.asBytes(&score_stride));
        }
        return .{
            .streams = n,
            .total_rows = rows,
            .tap_count = taps,
            .shape_hash = sh.final(),
            .ptr_hash = ph.final(),
            .moving = if (has_moving) @max(@as(u64, 1), mh.final()) else 0,
        };
    }
};

/// Owns the keyed CUDA graph cache, cached logits offsets, and fixed pre-capture input staging buffer.
pub fn Runner(comptime B: type, comptime CacheType: type) type {
    return struct {
        const Self = @This();
        cache: CacheType = .{},
        logits_offsets: std.AutoHashMapUnmanaged(Key, usize) = .empty,
        staging: StagingLayout,
        inputs: B.Buffer,

        pub fn init(b: *B, c: *const cfg.Config, streams: usize, rows: usize) !Self {
            const staging = try StagingLayout.of(c, streams, rows);
            const inputs = try b.allocate(@max(staging.total_bytes, 16));
            return .{ .staging = staging, .inputs = inputs };
        }

        pub fn deinit(self: *Self, a: std.mem.Allocator, b: *B) void {
            self.cache.clear(a);
            self.logits_offsets.deinit(a);
            b.release(self.inputs);
            self.* = undefined;
        }

        /// Runs `pass` through the keyed graph cache and returns whether replay executed plus logits offset.
        pub fn run(self: *Self, a: std.mem.Allocator, stream: anytype, key: Key, pass: anytype) !struct { replayed: bool, logits_offset: usize } {
            const prev_cap = self.cache.captures;
            const prev_upd = self.cache.updates;
            const prev_rep = self.cache.replays;
            const before_count = self.cache.map.count();
            pass.ran = false;
            try self.cache.run(a, stream, key, pass);
            if (self.cache.map.count() < before_count) self.logits_offsets.clearRetainingCapacity();
            const slot_key = key.slot();
            if (pass.ran) {
                if (self.cache.captures > prev_cap or self.cache.updates > prev_upd) {
                    try self.logits_offsets.put(a, slot_key, pass.logits_offset);
                }
                return .{ .replayed = false, .logits_offset = pass.logits_offset };
            }
            if (self.cache.replays <= prev_rep) return error.Qwen4GraphState;
            const off = self.logits_offsets.get(slot_key) orelse return error.Qwen4GraphLogitsMissing;
            return .{ .replayed = true, .logits_offset = off };
        }
    };
}

/// Releases CUDA graph runner and tap scratch owned by an engine during cold teardown.
pub fn deinitEngine(comptime has_cuda_graph: bool, e: anytype) void {
    if (comptime has_cuda_graph) {
        if (e.graph_runner) |*gr| {
            gr.deinit(e.a, e.backend);
            e.graph_runner = null;
        }
        if (e.graph_taps) |b| {
            e.backend.release(b);
            e.graph_taps = null;
        }
    }
}

/// Copies the final requested logits row of each active segment into its slot buffer.
pub fn copyOutputs(e: anytype, logits: anytype, items: anytype, head_rows: anytype) !void {
    var off: usize = 0;
    for (items) |item| {
        const slot = try e.slotOf(item.state);
        const row = off + item.tokens.len - 1;
        if (row >= head_rows.start and row - head_rows.start < head_rows.count)
            try e.backend.copy(slot.last, 0, logits.buffer, logits.offset + (row - head_rows.start) * e.c.vocab * 2, e.plan.last_logits);
        off += item.tokens.len;
    }
}

/// Runs `gpu.indexed` with an optional pre-staged device position override for `seg_idx`.
pub fn indexedWithPos(comptime G: type, gpu: *G, scratch: anytype, w: anytype, state: anytype, state_slot: usize, input: anytype, out: anytype, pos_buf: anytype, seg_idx: usize) !void {
    if (comptime @hasDecl(G, "setPosOverride")) gpu.setPosOverride(pos_buf, seg_idx * 4);
    defer if (comptime @hasDecl(G, "setPosOverride")) gpu.setPosOverride(null, 0);
    try gpu.indexed(scratch, w, state, state_slot, input, out);
}

/// Returns pre-staged PLE rows for `phys_layer` during graph capture, or stages them eagerly.
pub fn loadPle(o: anytype, phys_layer: usize, w: anytype, state: anytype, tokens: []const u32) !@TypeOf(o.*).Tensor {
    if (o.preloaded_ple) |map| return map[phys_layer] orelse return error.Qwen4PleMissing;
    const emb = try o.scratch.take(tokens.len, o.model.c.ple_dim, .bf16);
    if (@hasDecl(@TypeOf(state.*), "segments")) {
        var off: usize = 0;
        for (state.segments()) |seg| {
            try o.lexicalRows(w, seg.state.history(), seg.tokens, emb, off);
            off += seg.tokens.len;
        }
    } else try o.lexicalRows(w, state.history(), tokens, emb, 0);
    return emb;
}

/// Collects vision embedding patch spans overlapping the active items in a batch.
pub fn collectEmbedPatches(comptime Patch: type, items: anytype, out: *[64]Patch) ![]const Patch {
    var count: usize = 0;
    var off: usize = 0;
    for (items) |item| {
        if (item.state.vision) |vis| {
            const p0 = item.state.pos;
            for (vis.spans) |sp| {
                const lo = @max(p0, sp.at);
                const hi = @min(p0 + item.tokens.len, @as(usize, sp.at) + sp.n);
                if (lo < hi) {
                    if (count >= out.len) return error.Qwen4BatchRows;
                    out[count] = .{ .dst_row = off + (lo - p0), .src = vis.rows, .src_row = sp.row + (lo - sp.at), .count = hi - lo };
                    count += 1;
                }
            }
        }
        off += item.tokens.len;
    }
    return out[0..count];
}

/// Stages embeddings, PLE rows, and segment positions into device buffers before CUDA graph launch.
pub fn stageInputs(
    ops: anytype,
    items: anytype,
    tokens: []const u32,
    staging: StagingLayout,
    inputs_buf: anytype,
    ple_out: anytype,
) !@TypeOf(ops.*).Tensor {
    const Tensor = @TypeOf(ops.*).Tensor;
    const c = ops.model.c;
    const h = try ops.scratch.take(tokens.len, c.hidden * c.streams, .bf16);
    if (ops.model.weights.input.buffer) |table| {
        const bytes = try std.math.mul(usize, c.hidden, 2);
        for (tokens, 0..) |token, r| {
            if (token >= c.vocab) return error.TokenOutOfRange;
            for (0..c.streams) |s| try ops.scratch.backend.copy(h.buffer, h.offset + (r * c.streams + s) * bytes, table, token * bytes, bytes);
        }
    } else {
        const emb_words = try std.math.mul(usize, try std.math.mul(usize, tokens.len, c.streams), c.hidden);
        const emb_host = try ops.host.alloc(u16, emb_words);
        defer ops.host.free(emb_host);
        for (tokens, 0..) |token, r| {
            const base = r * c.streams * c.hidden;
            try ops.model.weights.lookup(ops.model.embedding, token, emb_host[base..][0..c.hidden], ops.problem);
            for (1..c.streams) |s| @memcpy(emb_host[base + s * c.hidden ..][0..c.hidden], emb_host[base..][0..c.hidden]);
        }
        try ops.scratch.backend.write(h.buffer, h.offset, std.mem.sliceAsBytes(emb_host));
    }

    var pos_vals: [128]i32 = undefined;
    for (items, 0..) |item, idx| {
        if (item.state.pos > std.math.maxInt(i32)) return error.Qwen4AttentionShape;
        pos_vals[idx] = @intCast(item.state.pos);
    }
    try ops.scratch.backend.write(inputs_buf, 0, std.mem.sliceAsBytes(pos_vals[0..items.len]));

    ple_out.* = @splat(null);
    for (0..c.layers) |layer| {
        if (!c.ple[layer]) continue;
        const w = ops.model.layers[layer].ple orelse return error.Qwen4PleMissing;
        const t: Tensor = .{ .buffer = inputs_buf, .offset = staging.ple_offsets[layer], .rows = tokens.len, .width = c.ple_dim, .kind = .bf16 };
        var off: usize = 0;
        for (items) |item| {
            try ops.lexicalRows(w, item.state.history(), item.tokens, t, off);
            off += item.tokens.len;
        }
        ple_out[layer] = t;
    }
    return h;
}

/// Runs one Qwen4 forward step through the keyed CUDA graph cache, staging dynamic inputs outside capture.
pub fn forwardGraphed(
    e: anytype,
    gr: anytype,
    ops: anytype,
    geometry: anytype,
    batch: anytype,
    items: anytype,
    tokens: []const u32,
    count: usize,
) !@TypeOf(e.*).Tensor {
    const Eng = @TypeOf(e.*);
    const Tensor = Eng.Tensor;
    const Slot = Eng.Slot;
    const Segment = Eng.Segment;
    const Batch = @TypeOf(batch.*);
    const Ops = @TypeOf(ops.*);
    const GraphKeeper = struct {
        eng: *Eng,
        n: usize,
        fn keep(ptr: *anyopaque, k: usize, h: Tensor) !void {
            const kp: *@This() = @ptrCast(@alignCast(ptr));
            const eng = kp.eng;
            if (h.width != eng.c.hidden) return error.Qwen4FeatureTaps;
            const plane = kp.n * eng.c.hidden * 2;
            try eng.backend.copy(eng.graph_taps.?, k * plane, h.buffer, h.offset, plane);
        }
    };
    try e.scratch.rewind(0);
    var ple_map: [cfg.max_layers]?Tensor = @splat(null);
    const h = try stageInputs(ops, items, tokens, gr.staging, gr.inputs, &ple_map);
    const embed_mark = e.scratch.used;
    ops.preloaded_embed = h;
    ops.preloaded_ple = &ple_map;
    ops.graph_pos_buf = gr.inputs;
    var gkeeper: GraphKeeper = .{ .eng = e, .n = count };
    if (e.features and e.tap_count > 0) ops.taps = .{ .ptr = &gkeeper, .layers = e.tapLayers(), .keep = GraphKeeper.keep };
    var seg_keys: [128]SegmentKey = undefined;
    var saved_pos: [128]usize = undefined;
    for (items, 0..) |item, i| {
        const slot = try e.slotOf(item.state);
        const slot_idx: u32 = @intCast((@intFromPtr(slot) - @intFromPtr(e.slots.ptr)) / @sizeOf(Slot));
        const attn = try AttentionShape.of(&e.c, item.state.pos, item.tokens.len, item.state.layout.capacity);
        saved_pos[i] = item.state.pos;
        seg_keys[i] = .{
            .slot_index = slot_idx,
            .rows = @intCast(item.tokens.len),
            .capacity = @intCast(item.state.layout.capacity),
            .state_bytes = item.state.layout.state_bytes,
            .state_ptr = @intCast(item.state.buffer.ptr),
            .last_ptr = @intCast(slot.last.ptr),
            .taps_ptr = if (e.features) if (e.graph_taps) |tb| @intCast(tb.ptr) else 0 else 0,
            .attn_chunks = attn.chunks,
            .attn_sparse = attn.sparse,
            .attn_score_stride = attn.score_stride,
        };
    }
    const key = Key.build(
        @intCast(e.scratch.buffer.ptr),
        @intCast(gr.inputs.ptr),
        if (e.features) if (e.graph_taps) |ts| @intCast(ts.ptr) else 0 else 0,
        if (e.features) (if (e.tap_count == 0) 1 else e.tap_count) else 0,
        count,
        seg_keys[0..items.len],
    );
    const Pass = struct {
        eng: *Eng,
        ops_ptr: *Ops,
        geom: @TypeOf(geometry),
        batch_ptr: *Batch,
        segs: []const Segment,
        toks: []const u32,
        saved: []const usize,
        mark: usize,
        ran: bool = false,
        logits_offset: usize = 0,
        pub fn run(self: *@This()) !void {
            self.ran = true;
            try self.eng.scratch.rewind(self.mark);
            for (self.segs, self.saved) |seg, pos| seg.state.resetForRetry(pos);
            try self.batch_ptr.begin();
            const out = try graph.forward(self.ops_ptr, self.geom, self.batch_ptr, self.toks);
            if (self.eng.features and self.eng.tap_count == 0) {
                const hid = self.ops_ptr.hidden orelse return error.Qwen4ResidualMissing;
                try self.eng.backend.copy(self.eng.graph_taps.?, 0, hid.buffer, hid.offset, self.toks.len * self.eng.c.wide() * 2);
            }
            try copyOutputs(self.eng, out, self.segs, .{ .start = @as(usize, 0), .count = self.toks.len });
            self.logits_offset = out.offset;
        }
    };
    var pass: Pass = .{
        .eng = e,
        .ops_ptr = ops,
        .geom = geometry,
        .batch_ptr = batch,
        .segs = items,
        .toks = tokens,
        .saved = saved_pos[0..items.len],
        .mark = embed_mark,
    };
    const res = try gr.run(e.a, e.backend.stream, key, &pass);
    if (res.replayed) {
        for (items) |item| try item.state.commitReplay(item.tokens);
    }
    if (e.features) {
        const tb = e.graph_taps.?;
        if (e.tap_count > 0) {
            const row_b = e.c.hidden * 2;
            for (0..e.tap_count) |k|
                try e.keepPlane(items, .{ .buffer = tb, .offset = k * count * row_b, .rows = count, .width = e.c.hidden, .kind = .bf16 }, k * e.featureRows() * row_b, row_b);
        } else {
            try e.keepPlane(items, .{ .buffer = tb, .offset = 0, .rows = count, .width = e.c.wide(), .kind = .bf16 }, 0, e.c.wide() * 2);
        }
        for (items) |item| (try e.slotOf(item.state)).rows_end = item.state.base_pos + item.tokens.len;
    }
    return .{ .buffer = e.scratch.buffer, .offset = res.logits_offset, .rows = count, .width = e.c.vocab, .kind = .bf16 };
}
