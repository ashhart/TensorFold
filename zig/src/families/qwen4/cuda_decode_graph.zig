//! Keyed single-token and multi-row verify CUDA graph capture and replay for Qwen4 decode.
const std = @import("std");
const cfg = @import("config.zig");
const graph_fwd = @import("graph.zig");

pub const max_rows: usize = 8;
pub const max_taps: usize = 16;

/// Graph cache key: one (state, parity, rows, QSA bucket, taps, proj mode, output mode) topology.
pub const Key = struct {
    slot_buf: u64,
    parity: u8,
    rows: u8 = 1,
    taps: u8 = 0,
    tap_readout: u8 = 0,
    proj_mode: u8 = 0,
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

/// Pack projection dispatch mode (`verify_projection` | `utq.in_verify`) into `Key.proj_mode`.
pub fn projMode(verify_projection: bool, utq_verify: bool) u8 {
    return @as(u8, @intFromBool(verify_projection)) | (@as(u8, @intFromBool(utq_verify)) << 1);
}

fn gpuProjMode(g: anytype) u8 {
    const G = @TypeOf(g.*);
    const verify_proj = if (@hasField(G, "verify_projection")) g.verify_projection else false;
    const utq_verify = if (@hasField(G, "utq") and @hasDecl(G, "UtqWeights") and G.UtqWeights != void)
        (if (g.utq) |u| u.in_verify else false)
    else
        false;
    return projMode(verify_proj, utq_verify);
}

/// Bucket `base_pos` for M=1 QSA scratch sizing so one graph replays 512 (dense) or 1024 (sparse) tokens.
pub fn bucketStart(base_pos: usize, capacity: usize, top: usize, ratio: usize) usize {
    return bucketStartRows(base_pos, 1, capacity, top, ratio);
}

/// Bucket `base_pos` for `rows` QSA scratch sizing across 512-token (dense) or 1024-token (sparse) replay windows.
pub fn bucketStartRows(base_pos: usize, rows: usize, capacity: usize, top: usize, ratio: usize) usize {
    if (capacity == 0 or ratio == 0 or rows == 0 or base_pos + rows > capacity) return base_pos;
    const live = base_pos + rows;
    const limit = top * ratio + ratio - 1;
    if (live <= limit) return base_pos;
    const aligned = std.mem.alignForward(usize, live, 1024);
    return @min(capacity, aligned) - rows;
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
    return keyForRows(slot_buf, parity, 1, base_pos, capacity, top, ratio, scratch_buf, last_buf, out_buf, out_off, 0, false, 0);
}

pub fn keyForRows(
    slot_buf: u64,
    parity: u1,
    rows: usize,
    base_pos: usize,
    capacity: usize,
    top: usize,
    ratio: usize,
    scratch_buf: u64,
    last_buf: u64,
    out_buf: u64,
    out_off: usize,
    taps: u8,
    tap_readout: bool,
    proj_mode: u8,
) Key {
    const plan_start = bucketStartRows(base_pos, rows, capacity, top, ratio);
    const live = plan_start + rows;
    const limit = top * ratio + ratio - 1;
    const sparse = live > limit;
    const chunks = (@min(live, limit) + 511) / 512;
    const stride = if (sparse) @max(@as(usize, 1), live / ratio) else 0;
    return .{
        .slot_buf = slot_buf,
        .parity = parity,
        .rows = @intCast(rows),
        .taps = taps,
        .tap_readout = @intFromBool(tap_readout),
        .proj_mode = proj_mode,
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

/// Prune `offsets` entries whose executable was evicted or replaced in `held_map`.
pub fn pruneLogitsOffsets(offsets: *std.AutoHashMapUnmanaged(Key, usize), held_map: anytype) void {
    if (offsets.count() == 0) return;
    if (held_map.count() == 0) {
        offsets.clearRetainingCapacity();
        return;
    }
    var remove_buf: [64]Key = undefined;
    while (true) {
        var n: usize = 0;
        var it = offsets.keyIterator();
        while (it.next()) |kp| {
            var s = kp.*;
            s.moving = 0;
            const held = held_map.getPtr(s);
            if (held == null or !std.meta.eql(held.?.key, kp.*)) {
                remove_buf[n] = kp.*;
                n += 1;
                if (n == remove_buf.len) break;
            }
        }
        for (remove_buf[0..n]) |rk| _ = offsets.remove(rk);
        if (n < remove_buf.len) break;
    }
}

/// Record `key -> off` only while `held_map` holds `key`, keeping `offsets` bounded to cached graphs.
pub fn syncLogitsOffset(
    a: std.mem.Allocator,
    offsets: *std.AutoHashMapUnmanaged(Key, usize),
    held_map: anytype,
    key: Key,
    off: usize,
) !void {
    pruneLogitsOffsets(offsets, held_map);
    var slot = key;
    slot.moving = 0;
    if (held_map.getPtr(slot)) |h| {
        if (std.meta.eql(h.key, key)) try offsets.put(a, key, off);
    }
}

/// Maximum PLE rows that fit one slot of `TF_QWEN4_PLE_STAGING_BYTES`.
pub const pleStagingRows = @import("cuda_ple_rows.zig").maxRowsForLimit;

/// True when `g.ple_staging` can stage `rows` contiguous BF16 PLE rows in one slot.
pub fn pleStagingFits(g: anytype, rows: usize) bool {
    if (comptime !@hasField(@TypeOf(g.*), "ple_staging") or @TypeOf(g.ple_staging) == void) return false;
    return pleStagingRows(g.ple_staging.limit, g.c.ple_dim) >= rows;
}

fn stateBlocksGraph(state: anytype) bool {
    const S = @typeInfo(@TypeOf(state)).pointer.child;
    if (comptime @hasDecl(S, "hasFrameRotation")) {
        if (state.hasFrameRotation()) return true;
    }
    if (comptime @hasDecl(S, "visionValue")) {
        return state.visionValue() != null;
    } else {
        return state.vision != null;
    }
}

/// Shared CUDA decode/verify graph admission gate including `TF_QWEN4_PLE_STAGING_BYTES`.
pub fn canRunGraph(e: anytype, slot: anytype, rows: usize, allow_features: bool) !bool {
    const G = @TypeOf(e.gpu);
    if (comptime G.kind != .cuda or !@hasDecl(G, "has_decode_graph") or !G.has_decode_graph) return false;
    if (!e.healthy()) return error.Qwen4EngineFailed;
    if (e.gpu.hc_opt.embed_bcast == null) return false;
    if (e.trace != null or e.gpu.profile != null or e.gpu.prompt_active or e.loop4hc != null or e.hc_cascade != null) return false;
    if (!allow_features and e.features) return false;
    if (stateBlocksGraph(&slot.state) or e.c.hidden != 2048 or e.c.streams != 4 or e.c.ple_count > 1) return false;
    if (rows == 0 or rows > max_rows or rows > e.plan.rows) return false;
    if (e.c.ple_count > 0 and !pleStagingFits(&e.gpu, rows)) return false;
    return true;
}

/// Per-width capture/update/replay counters across `w=1..8`.
pub const WidthStats = struct {
    captures: [max_rows]u64 = @splat(0),
    updates: [max_rows]u64 = @splat(0),
    replays: [max_rows]u64 = @splat(0),

    pub fn add(s: *WidthStats, rows: usize, d_cap: u64, d_upd: u64, d_rep: u64) void {
        if (rows == 0 or rows > max_rows) return;
        s.captures[rows - 1] += d_cap;
        s.updates[rows - 1] += d_upd;
        s.replays[rows - 1] += d_rep;
    }

    pub fn format(s: *const WidthStats, buf: []u8) []const u8 {
        var n: usize = 0;
        for (0..max_rows) |i| {
            if (s.captures[i] == 0 and s.updates[i] == 0 and s.replays[i] == 0) continue;
            const part = std.fmt.bufPrint(buf[n..], " w{d}={d}/{d}/{d}", .{ i + 1, s.captures[i], s.updates[i], s.replays[i] }) catch break;
            n += part.len;
        }
        return buf[0..n];
    }
};

pub fn DecodeGraph(comptime C: type) type {
    return struct {
        const Self = @This();
        a: std.mem.Allocator,
        cache: C.keyed_graph.Cache(Key, 64) = .{},
        logits_offsets: std.AutoHashMapUnmanaged(Key, usize) = .{},
        d_embed: C.DeviceBuffer,
        d_ple: C.DeviceBuffer,
        d_pos: C.DeviceBuffer,
        d_taps: ?C.DeviceBuffer = null,
        h_embed: C.HostBuffer,
        copy_done: C.Event,
        has_pending: bool = false,
        active: bool = false,
        stats: WidthStats = .{},

        pub fn init(a: std.mem.Allocator, d: *const C.Driver, hidden: usize, ple_dim: usize) !Self {
            const emb_bytes = try std.math.mul(usize, max_rows, try std.math.mul(usize, hidden, 2));
            const ple_bytes = @max(@as(usize, 16), try std.math.mul(usize, max_rows, try std.math.mul(usize, ple_dim, 2)));
            var d_embed = try C.DeviceBuffer.alloc(d, emb_bytes);
            errdefer d_embed.free();
            var d_ple = try C.DeviceBuffer.alloc(d, ple_bytes);
            errdefer d_ple.free();
            var d_pos = try C.DeviceBuffer.alloc(d, 4);
            errdefer d_pos.free();
            var h_embed = try C.HostBuffer.alloc(d, emb_bytes);
            errdefer h_embed.free();
            const copy_done = try C.Event.init(d, false);
            return .{ .a = a, .d_embed = d_embed, .d_ple = d_ple, .d_pos = d_pos, .h_embed = h_embed, .copy_done = copy_done };
        }

        pub fn ensureTaps(self: *Self, d: *const C.Driver, bytes: usize) !C.DeviceBuffer {
            if (self.d_taps) |b| if (b.len >= bytes) return b;
            if (self.d_taps) |*b| b.free();
            self.d_taps = null;
            const buf = try C.DeviceBuffer.alloc(d, @max(@as(usize, 16), bytes));
            self.d_taps = buf;
            return buf;
        }

        pub fn clear(self: *Self) void {
            self.cache.clear(self.a);
            self.logits_offsets.clearAndFree(self.a);
        }

        pub fn runCached(self: *Self, stream: C.Stream, key: Key, rows: usize, pass: anytype) !void {
            const prev_cap = self.cache.captures;
            const prev_upd = self.cache.updates;
            const prev_rep = self.cache.replays;
            try self.cache.run(self.a, stream, key, pass);
            self.stats.add(rows, self.cache.captures - prev_cap, self.cache.updates - prev_upd, self.cache.replays - prev_rep);
        }

        pub fn deinit(self: *Self) void {
            if (self.cache.captures > 0 or self.cache.replays > 0) {
                var buf: [256]u8 = undefined;
                std.log.info("qwen4 decode graphs: cap={d} upd={d} rep={d}{s}", .{ self.cache.captures, self.cache.updates, self.cache.replays, self.stats.format(&buf) });
            }
            self.clear();
            self.copy_done.deinit();
            if (self.d_taps) |*b| b.free();
            self.h_embed.free();
            self.d_pos.free();
            self.d_ple.free();
            self.d_embed.free();
            self.* = undefined;
        }

        pub fn prepare(self: *Self, stream: C.Stream, g: anytype, model: anytype, base_pos: usize, token: u32, problem: *cfg.Problem) !void {
            const toks = [_]u32{token};
            return self.prepareRows(stream, g, model, base_pos, &toks, problem);
        }

        pub fn prepareRows(self: *Self, stream: C.Stream, g: anytype, model: anytype, base_pos: usize, tokens: []const u32, problem: *cfg.Problem) !void {
            if (tokens.len == 0 or tokens.len > max_rows) return error.Qwen4BatchWindow;
            // Issue parallel PLE MADV_WILLNEED readahead first so NVMe page faults overlap with embed staging.
            const ple_w_opt = if (model.c.ple_count > 0) blk: {
                for (model.layers) |layer| {
                    if (layer.ple) |pw| break :blk pw;
                }
                return error.Qwen4PleMissing;
            } else null;
            var ple_ids: [max_rows * 256]usize = undefined;
            var ple_n: usize = 0;
            var ple_heads: usize = 0;
            var ple_width: usize = 0;
            const use_advise = g.ple_readahead and (g.ple_bound != null or tokens.len < 32 or g.fitq == null);
            if (ple_w_opt) |ple_w| {
                ple_heads = (model.c.ngram - 1) * model.c.ngram_heads;
                ple_width = model.c.ple_dim / ple_heads;
                ple_n = tokens.len * ple_heads;
                if (ple_n > ple_ids.len) return error.Qwen4PleHistory;
                try g.ple_history.ids(ple_w.policy, 0, tokens, ple_ids[0..ple_n]);
                if (use_advise and g.ple_bound == null) {
                    @import("ple_rows.zig").adviseIds(self.a, model.weights, ple_w.table, ple_ids[0..ple_n], ple_width, problem, .{}) catch {};
                }
            }
            const row_emb_bytes = try std.math.mul(usize, model.c.hidden, 2);
            if (model.weights.input.buffer) |table| {
                for (tokens, 0..) |token, r| {
                    const src = try table.at(try std.math.mul(usize, token, row_emb_bytes));
                    const dst = try self.d_embed.at(r * row_emb_bytes);
                    try stream.d.check(stream.d.api.cuMemcpyDtoDAsync_v2(dst, src, row_emb_bytes, stream.handle), "decode graph embed DtoD");
                }
            } else {
                if (self.has_pending) {
                    try self.copy_done.synchronize();
                    self.has_pending = false;
                }
                const emb_dst = self.h_embed.slice(u16)[0 .. tokens.len * model.c.hidden];
                for (tokens, 0..) |token, r| {
                    try model.weights.lookup(model.embedding, token, emb_dst[r * model.c.hidden ..][0..model.c.hidden], problem);
                }
                try stream.d.check(stream.d.api.cuMemcpyHtoDAsync_v2(self.d_embed.ptr, self.h_embed.bytes.ptr, tokens.len * row_emb_bytes, stream.handle), "decode graph embed HtoD");
                try self.copy_done.record(stream);
                self.has_pending = true;
            }
            if (ple_w_opt) |ple_w| {
                const fill_advise: ?@import("core").safetensors.mapped_rows.Advise = if (use_advise and g.ple_bound != null) .{} else null;
                try @import("cuda_ple_rows.zig").stageRowsTo(C, g, self.a, model.weights, ple_w.table, ple_ids[0..ple_n], tokens.len, ple_heads, ple_width, self.d_ple, stream, problem, fill_advise);
            }
            const pos_i32: i32 = @intCast(base_pos);
            try stream.d.check(stream.d.api.cuMemsetD32Async(self.d_pos.ptr, @bitCast(pos_i32), 1, stream.handle), "decode graph pos");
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

/// Convenience entrypoint for Engine.forwardRowsFull (M=1 plain and w=1..8 DFlash2 verify).
pub fn tryForwardM1(e: anytype, items: anytype, selection: @import("arena.zig").HeadRows, is_prefill: bool, after: anytype, p: *cfg.Problem) !bool {
    return tryForwardVerify(e, items, selection, is_prefill, false, after, p);
}

pub fn tryForwardVerify(e: anytype, items: anytype, selection: @import("arena.zig").HeadRows, is_prefill: bool, skip_taps: bool, after: anytype, p: *cfg.Problem) !bool {
    if (is_prefill or selection != .all or items.len != 1) return false;
    const rows = items[0].tokens.len;
    if (rows == 0 or rows > max_rows) return false;
    const slot = try e.slotOf(items[0].state);
    if (rows == 1 and !e.features) {
        return runDecodeM1(e, slot, items[0].tokens[0], @as(?@TypeOf(e.*).Storage.Buffer, null), 0, after, p);
    }
    return runVerifyGraph(e, slot, items[0].tokens, skip_taps, after, p);
}

/// Stage raw `slot.last` into scratch so mutating draw callbacks cannot corrupt retained logits.
pub fn encodeNonGreedyDraw(e: anytype, slot: anytype, items: anytype, after: anytype) !void {
    try e.scratch.rewind(0);
    const draw_logits = try e.scratch.take(1, e.c.vocab, .bf16);
    try e.backend.copy(draw_logits.buffer, draw_logits.offset, slot.last, 0, e.plan.last_logits);
    try after.encode(&e.gpu, draw_logits, items);
}

/// Run w=1..8 decode/verify pass via keyed CUDA graph (including DFlash2 feature tap staging).
pub fn runVerifyGraph(
    e: anytype,
    slot: anytype,
    in_tokens: []const u32,
    skip_taps: bool,
    after: anytype,
    p: *cfg.Problem,
) !bool {
    const G = @TypeOf(e.gpu);
    const rows = in_tokens.len;
    if (!try canRunGraph(e, slot, rows, true)) return false;
    const use_taps = e.features and !skip_taps;
    if (use_taps and (e.tap_count == 0 or e.tap_count > max_taps or e.tap_readout)) return false;
    for (in_tokens) |token| if (token >= e.c.vocab) return error.TokenOutOfRange;
    try slot.state.canBeginMode(rows, false);

    const items = [_]@TypeOf(e.*).Segment{.{ .state = &slot.state, .tokens = in_tokens }};
    const verifier = &e.gpu.verifier_plan;
    const tokens = try @import("ple_prefill.zig").gather(&e.gpu, verifier, e.a, &items, rows);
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
    const tap_row_bytes = e.c.hidden * 2;
    const tap_plane_bytes = max_rows * tap_row_bytes;
    const taps_buf = if (use_taps) try dg.ensureTaps(e.backend.driver, e.tap_count * tap_plane_bytes) else null;

    try dg.prepareRows(e.backend.stream, &e.gpu, &e.model, slot.state.pos, in_tokens, p);
    if (rows == 1) {
        try slot.state.beginInPlace();
    } else {
        try slot.state.begin(rows);
    }

    const Batch = @import("batch_state.zig").Batch(@TypeOf(slot.state));
    var batch: Batch = .{ .items = &items, .in_place = rows == 1 };
    const top = if (e.c.index_ratio > 0) e.c.index_budget / e.c.index_ratio else 0;
    const key = keyForRows(slot.state.buffer.ptr, slot.state.parityBit(), rows, slot.state.base_pos, slot.state.layout.capacity, top, @max(@as(usize, 1), e.c.index_ratio), e.scratch.buffer.ptr, slot.last.ptr, 0, 0, if (use_taps) @intCast(e.tap_count) else 0, false, gpuProjMode(&e.gpu));

    const Ops = @import("gpu_ops.zig").Ops(G);
    const GraphKeeper = struct {
        e: @TypeOf(e),
        taps_buf: @TypeOf(taps_buf.?),
        rows: usize,
        tap_plane_bytes: usize,
        tap_row_bytes: usize,
        fn keep(ptr: *anyopaque, k: usize, h: Ops.Tensor) !void {
            const gk: *@This() = @ptrCast(@alignCast(ptr));
            if (h.kind != .bf16 or k >= gk.e.tap_count or h.width != gk.e.c.hidden) return error.Qwen4FeatureTaps;
            try gk.e.backend.copy(gk.taps_buf, k * gk.tap_plane_bytes, h.buffer, h.offset, gk.rows * gk.tap_row_bytes);
        }
    };
    const Pass = struct {
        e: @TypeOf(e),
        slot: @TypeOf(slot),
        geometry: @TypeOf(geometry),
        batch: *Batch,
        tokens: []const u32,
        rows: usize,
        use_taps: bool,
        taps_buf: @TypeOf(taps_buf),
        tap_plane_bytes: usize,
        tap_row_bytes: usize,
        p: *cfg.Problem,
        logits_off: ?usize = null,
        pub fn run(ctx: *@This()) !void {
            ctx.slot.state.phase = .working;
            ctx.slot.state.recorded = @splat(false);
            try ctx.e.scratch.rewind(0);
            var ops: Ops = .{ .gpu = &ctx.e.gpu, .model = &ctx.e.model, .scratch = &ctx.e.scratch, .host = ctx.e.a, .problem = ctx.p, .share_min_rows = ctx.e.o.streams, .trace = null, .profile = null, .head_rows = .all };
            var gk: GraphKeeper = undefined;
            if (ctx.use_taps) {
                gk = .{ .e = ctx.e, .taps_buf = ctx.taps_buf.?, .rows = ctx.rows, .tap_plane_bytes = ctx.tap_plane_bytes, .tap_row_bytes = ctx.tap_row_bytes };
                ops.taps = .{ .ptr = &gk, .layers = ctx.e.tapLayers(), .keep = GraphKeeper.keep, .readout = false };
            }
            const logits = try graph_fwd.forward(&ops, ctx.geometry, ctx.batch, ctx.tokens);
            ctx.logits_off = logits.offset;
            const last_off = logits.offset + (ctx.rows - 1) * ctx.e.c.vocab * 2;
            try ctx.e.backend.copy(ctx.slot.last, 0, logits.buffer, last_off, ctx.e.plan.last_logits);
        }
    };
    var pass: Pass = .{ .e = e, .slot = slot, .geometry = geometry, .batch = &batch, .tokens = tokens, .rows = rows, .use_taps = use_taps, .taps_buf = taps_buf, .tap_plane_bytes = tap_plane_bytes, .tap_row_bytes = tap_row_bytes, .p = p };
    if (dg.logits_offsets.capacity() < 64) try dg.logits_offsets.ensureTotalCapacity(dg.a, 64);
    dg.active = true;
    defer dg.active = false;
    try dg.runCached(e.backend.stream, key, rows, &pass);
    const logits_off = if (pass.logits_off) |off| blk: {
        try syncLogitsOffset(dg.a, &dg.logits_offsets, &dg.cache.map, key, off);
        break :blk off;
    } else dg.logits_offsets.get(key) orelse return error.Qwen4DecodeGraphMissingLogits;

    if (slot.state.phase == .working) {
        for (0..slot.state.layout.count) |li| {
            if (!slot.state.recorded[li]) try slot.state.captured(li);
        }
        try slot.state.advanced(tokens);
    }
    if (use_taps) {
        const ring = e.featureRows();
        const dst_rows = slot.rows orelse return error.Qwen4FeatureRows;
        const base = slot.state.base_pos;
        const first = @min(rows, ring - base % ring);
        for (0..e.tap_count) |k| {
            const plane = k * ring * tap_row_bytes;
            const src_off = k * tap_plane_bytes;
            try e.backend.copy(dst_rows, plane + (base % ring) * tap_row_bytes, taps_buf.?, src_off, first * tap_row_bytes);
            if (rows > first) try e.backend.copy(dst_rows, plane, taps_buf.?, src_off + first * tap_row_bytes, (rows - first) * tap_row_bytes);
        }
        slot.rows_end = base + rows;
    }
    const logits: Ops.Tensor = .{ .buffer = e.scratch.buffer, .offset = logits_off, .rows = rows, .width = e.c.vocab, .kind = .bf16 };
    try after.encode(&e.gpu, logits, &items);
    try e.gpu.submit();
    slot.has_logits = true;
    return true;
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
    if (!try canRunGraph(e, slot, 1, false)) return false;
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
    if (e.gpu.attention) |*att| if (try att.reserveQsaInt8(e.backend.stream, slot.state.layout.capacity / @max(@as(usize, 1), e.c.index_ratio))) dg.cache.clear(dg.a);
    try dg.prepare(e.backend.stream, &e.gpu, &e.model, slot.state.pos, token, p);
    try slot.state.beginInPlace();

    const Batch = @import("batch_state.zig").Batch(@TypeOf(slot.state));
    var batch: Batch = .{ .items = &items };
    const top = if (e.c.index_ratio > 0) e.c.index_budget / e.c.index_ratio else 0;
    const key = keyForRows(slot.state.buffer.ptr, slot.state.parityBit(), 1, slot.state.base_pos, slot.state.layout.capacity, top, @max(@as(usize, 1), e.c.index_ratio), e.scratch.buffer.ptr, if (greedy) 0 else slot.last.ptr, if (out_buf) |ob| ob.ptr else 0, out_off, 0, false, gpuProjMode(&e.gpu));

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
    if (!greedy and dg.logits_offsets.capacity() < 64) try dg.logits_offsets.ensureTotalCapacity(dg.a, 64);
    dg.active = true;
    defer dg.active = false;
    try dg.runCached(e.backend.stream, key, 1, &pass);
    if (!greedy) {
        if (pass.logits_out) |lo| try syncLogitsOffset(dg.a, &dg.logits_offsets, &dg.cache.map, key, lo.offset);
    } else {
        pruneLogitsOffsets(&dg.logits_offsets, &dg.cache.map);
    }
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
