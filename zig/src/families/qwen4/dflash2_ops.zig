//! DFlash2's draft ops on Qwen4's backend: the target's projection, SwiGLU, embedding and head; K's kernels.
const std = @import("std");
const op = @import("qwen27_dflash").operators;
const dw = @import("qwen27_dflash").weights;
const dcfg = @import("qwen27_dflash").config;
const ck = @import("qwen27_dflash").checkpoint;
const cfg = @import("config.zig");

/// Rows one absorb pass takes; the drafter appends longer spans in pieces of this size.
pub const absorb_rows = 128;

/// Device bytes a pass needs past the weights: a 128-row absorb pass, or a block with its gathered context.
pub fn scratchBytes(c: dcfg.Config) usize {
    const rows: usize = absorb_rows;
    const row = 10 * @as(usize, c.hidden) + 4 * c.dynamicWidth() + 6 * c.qWidth() + 8 * c.kvWidth() + 3 * @as(usize, c.intermediate);
    const context = 4 * (@as(usize, c.span()) + rows) * c.kvWidth();
    const logits = @as(usize, c.block) * (@as(usize, c.vocab) + c.rank);
    return 2 * (rows * row * c.layers + context * c.layers + logits + rows * c.tapWidth()) + (1 << 20);
}
/// Device bytes the drafter takes beside the engine: its tensors as uploaded (norms as f32), caches, scratch and taps.
pub fn deviceBytes(g: *const dw.Graph, streams: usize) usize {
    const c = g.config;
    var total: usize = scratchBytes(c) + absorb_rows * @as(usize, c.tapWidth()) * 2 + (1 << 20);
    for ([_]dw.Tensor{ g.fusion, g.hidden_projection, g.hidden_norm, g.hidden_norm, g.norm, g.norm }) |t| total += t.bytes.len;
    for (g.layers) |l| for ([_]dw.Tensor{ l.attention.q, l.attention.k, l.attention.v, l.attention.o, l.mlp.gate, l.mlp.up, l.mlp.down, l.attention_conv.projection, l.mlp_conv.projection, l.attention_conv.base, l.mlp_conv.base, l.input_norm, l.input_norm, l.post_norm, l.post_norm, l.attention.q_norm, l.attention.q_norm, l.attention.k_norm, l.attention.k_norm }) |t| {
        total += t.bytes.len;
    };
    const cap = @as(usize, c.span()) - 1 + absorb_rows;
    return total + streams * c.layers * 2 * cap * c.kvWidth() * 2;
}

/// `E` a Qwen4 engine; `K` its draft kernels (norm, RoPE, conv, attention, top-k) on the same storage.
pub fn Ops(comptime E: type, comptime K: type) type {
    const B = E.Storage;
    const Scratch = @import("arena.zig").Arena(B);
    const GOps = @import("gpu_ops.zig").Ops(E.Gpu);
    const Matrix = @import("model.zig").Model(B).Matrix;
    const wo = @import("core").weight_only;
    const FastOps = @import("dflash2_ops_fast.zig").Mega(E, K);
    return struct {
        const Self = @This();
        const has_quant = @hasDecl(K, "quantActive");
        const fused_head_handle: u64 = std.math.maxInt(u64);
        const PendingTaps = struct { slot: *const E.Slot, start: usize, count: usize, use_rows: bool = false, row_idx: [16]u32 = @splat(0) };
        pub const PendingMtp = @import("dflash2_ops_fast.zig").PendingMtp(B.Buffer);
        pub const T = Scratch.Tensor;
        pub const Slot = E.Slot;
        /// A stream's draft caches: each layer's keys and values, a ring of `cap` rows; rows [begin, end) are kept.
        pub const Cache = struct {
            keys: []B.Buffer,
            values: []B.Buffer,
            begin: u64 = 0,
            end: u64 = 0,
            open: bool = false,
            pending: bool = false, // a transaction is open: its rows past `end` are not kept until it commits
            staged: ?[2]u64 = null, // the kept range before a stage, until its frame completes
            staged_frame: u64 = 0,
        };
        const Weight = union(enum) { matrix: Matrix, quant: usize, vector: T, base: T };
        a: std.mem.Allocator,
        e: *E,
        k: *K,
        c: dcfg.Config,
        scratch: Scratch,
        taps: T,
        pending_taps: ?PendingTaps = null,
        pending_mtp: ?PendingMtp = null,
        draft_head: ?Matrix = null,
        mega: ?FastOps.Weights = null,
        weights: std.AutoHashMapUnmanaged(usize, Weight) = .empty,
        owned: std.ArrayList(B.Buffer) = .empty,
        caches: []Cache,
        cap: usize,
        views: std.ArrayList(T) = .empty,
        frame: u64 = 0,
        submitted: bool = true,
        done: u64 = 0, // the last frame submitted without error
        failed: bool = false, // a submit failed: device work was dropped, so no later draft reads its caches
        head_quant: bool = false,
        problem: cfg.Problem = .{},
        digest: u64 = 0, // every lattice read back, hashed in order: equal inputs must give an equal digest
        /// Uploads the draft's tensors (matrices bf16 or OTF-Q8, norms f32); codebooks stay with the host selector.
        pub fn init(a: std.mem.Allocator, e: *E, k: *K, g: *const dw.Graph, streams: usize) !*Self {
            const c = g.config;
            if (c.variant != .dflash2 or c.hidden != e.c.hidden or streams == 0) return error.DFlash2Target;
            const o = try a.create(Self);
            errdefer a.destroy(o);
            const cap = @as(usize, c.span()) - 1 + absorb_rows;
            o.* = .{ .a = a, .e = e, .k = k, .c = c, .scratch = undefined, .taps = undefined, .caches = &.{}, .cap = cap };
            errdefer o.freeWeights();
            const dummy = try o.own(try e.backend.allocate(64));
            const use_quant = (comptime has_quant) and k.quantActive();
            var staging: std.ArrayList(B.Buffer) = .empty;
            defer {
                for (staging.items) |sb| e.backend.release(sb);
                staging.deinit(a);
            }
            var quant_open = false;
            if (comptime has_quant) if (use_quant) {
                try k.beginQuant();
                quant_open = true;
            };
            errdefer if (comptime has_quant) if (use_quant) {
                if (quant_open) k.abortQuant();
                k.clearQuant();
            };
            try o.matrixMaybeQuant(g.fusion, dummy, use_quant, &staging);
            try o.matrix(g.hidden_projection, dummy);
            for ([_]dw.Tensor{ g.hidden_norm, g.norm }) |t| try o.vector(t);
            for (g.layers) |l| {
                for ([_]dw.Tensor{ l.attention.q, l.attention.k, l.attention.v, l.attention.o, l.mlp.gate, l.mlp.up, l.mlp.down, l.attention_conv.projection, l.mlp_conv.projection }) |t| try o.matrixMaybeQuant(t, dummy, use_quant, &staging);
                for ([_]dw.Tensor{ l.input_norm, l.post_norm, l.attention.q_norm, l.attention.k_norm }) |t| try o.vector(t);
                for ([_]dw.Tensor{ l.attention_conv.base, l.mlp_conv.base }) |t| try o.put(t, .{ .base = try o.upload(t.bytes, .bf16, t.bytes.len / 2) });
            }
            if (comptime has_quant) if (use_quant) {
                if (e.model.head.params.format == .bf16 and e.model.head.params.n == c.vocab and e.model.head.params.k == c.hidden) {
                    o.head_quant = try k.quantizeHead(e.model.head.weight, c.vocab, c.hidden, c.depth(), c.topk);
                }
                try k.finishQuant();
                quant_open = false;
            };
            if (!o.head_quant) if (comptime @hasDecl(K, "prepareQ4FromMlx8Head")) {
                if (try k.prepareQ4FromMlx8Head(e.model.head)) |hb| {
                    o.draft_head = .{ .weight = hb, .scales = dummy, .biases = dummy, .params = e.model.head.params };
                }
            };
            if (comptime @hasDecl(K, "finishQ4Prepare")) k.finishQ4Prepare();
            o.mega = FastOps.init(o, g);
            const tap = try o.own(try e.backend.allocate(absorb_rows * @as(usize, c.tapWidth()) * 2));
            o.taps = .{ .buffer = tap, .offset = 0, .rows = absorb_rows, .width = c.tapWidth(), .kind = .bf16 };
            o.caches = try a.alloc(Cache, streams);
            errdefer a.free(o.caches);
            for (o.caches) |*x| x.* = .{ .keys = &.{}, .values = &.{} };
            o.scratch = try Scratch.open(e.backend, scratchBytes(c), std.math.maxInt(u64));
            return o;
        }
        pub fn deinit(o: *Self) void {
            o.e.backend.drain() catch {};
            o.scratch.close() catch {};
            for (o.caches) |*x| o.dropCache(x);
            o.a.free(o.caches);
            if (comptime has_quant) o.k.clearQuant();
            o.freeWeights();
            o.views.deinit(o.a);
            o.a.destroy(o);
        }
        fn freeWeights(o: *Self) void {
            if (o.mega) |mw| {
                mw.deinit();
                o.mega = null;
            }
            for (o.owned.items) |b| o.e.backend.release(b);
            o.owned.deinit(o.a);
            o.weights.deinit(o.a);
        }
        fn own(o: *Self, b: B.Buffer) !B.Buffer {
            errdefer o.e.backend.release(b);
            try o.owned.append(o.a, b);
            return b;
        }
        fn upload(o: *Self, bytes: []const u8, kind: @import("arena.zig").Kind, count: usize) !T {
            const b = try o.own(try o.e.backend.upload(bytes));
            return .{ .buffer = b, .offset = 0, .rows = 1, .width = count, .kind = kind };
        }
        fn put(o: *Self, t: dw.Tensor, w: Weight) !void {
            try o.weights.put(o.a, @intFromPtr(t.bytes.ptr), w);
        }
        fn matrix(o: *Self, t: dw.Tensor, dummy: B.Buffer) !void {
            if (t.rank != 2 or t.dtype != .bf16) return error.DraftOperatorShape;
            const p: wo.Params = .{ .rows = 1, .n = @intCast(t.shape[0]), .k = @intCast(t.shape[1]), .format = .bf16, .group = 64, .scale_kind = .bf16 };
            _ = try wo.validate(p);
            try o.put(t, .{ .matrix = .{ .weight = (try o.upload(t.bytes, .bf16, t.bytes.len / 2)).buffer, .scales = dummy, .biases = dummy, .params = p } });
        }
        fn matrixMaybeQuant(o: *Self, t: dw.Tensor, dummy: B.Buffer, use_quant: bool, staging: *std.ArrayList(B.Buffer)) !void {
            if (comptime has_quant) if (use_quant) {
                if (t.rank != 2 or t.dtype != .bf16) return error.DraftOperatorShape;
                const p: wo.Params = .{ .rows = 1, .n = @intCast(t.shape[0]), .k = @intCast(t.shape[1]), .format = .bf16, .group = 64, .scale_kind = .bf16 };
                _ = try wo.validate(p);
                const buf = try o.e.backend.upload(t.bytes);
                var staged = false;
                errdefer if (!staged) o.e.backend.release(buf);
                try staging.append(o.a, buf);
                staged = true;
                const key = @intFromPtr(t.bytes.ptr);
                if (try o.k.quantizeMatrix(key, buf, @intCast(t.shape[0]), @intCast(t.shape[1]))) {
                    return o.put(t, .{ .quant = key });
                }
                _ = staging.pop();
                staged = false;
                const kept = try o.own(buf);
                staged = true;
                return o.put(t, .{ .matrix = .{ .weight = kept, .scales = dummy, .biases = dummy, .params = p } });
            };
            return o.matrix(t, dummy);
        }
        fn vector(o: *Self, t: dw.Tensor) !void {
            if (t.rank != 1 or t.dtype != .bf16) return error.DraftOperatorShape;
            const wide = try o.a.alloc(f32, t.shape[0]);
            defer o.a.free(wide);
            for (wide, 0..) |*w, i| w.* = @bitCast(@as(u32, std.mem.readInt(u16, t.bytes[i * 2 ..][0..2], .little)) << 16);
            try o.put(t, .{ .vector = try o.upload(std.mem.sliceAsBytes(wide), .f32, wide.len) });
        }
        fn weight(o: *Self, t: dw.Tensor) !Weight {
            return o.weights.get(@intFromPtr(t.bytes.ptr)) orelse error.DFlash2UnboundWeight;
        }
        fn dropCache(o: *Self, x: *Cache) void {
            for (x.keys) |b| o.e.backend.release(b);
            for (x.values) |b| o.e.backend.release(b);
            o.a.free(x.keys);
            o.a.free(x.values);
            x.* = .{ .keys = &.{}, .values = &.{} };
        }
        /// Stream `index`'s caches (its handle is index + 1), emptied: a new stream starts from no kept rows.
        pub fn reset(o: *Self, index: usize) !u64 {
            if (index >= o.caches.len) return error.DFlash2Streams;
            const x = &o.caches[index];
            if (x.keys.len == 0) {
                const bytes = o.cap * @as(usize, o.c.kvWidth()) * 2;
                const keys = try o.a.alloc(B.Buffer, o.c.layers);
                errdefer o.a.free(keys);
                const values = try o.a.alloc(B.Buffer, o.c.layers);
                errdefer o.a.free(values);
                var made: usize = 0;
                errdefer for (0..made) |i| {
                    o.e.backend.release(keys[i]);
                    o.e.backend.release(values[i]);
                };
                while (made < o.c.layers) : (made += 1) {
                    keys[made] = try o.e.backend.allocate(bytes);
                    values[made] = o.e.backend.allocate(bytes) catch |err| {
                        o.e.backend.release(keys[made]);
                        return err;
                    };
                }
                x.* = .{ .keys = keys, .values = values };
            }
            x.begin = 0;
            x.end = 0;
            x.open = true;
            x.pending = false;
            x.staged = null;
            return index + 1;
        }
        fn cacheOf(o: *Self, handle: u64) !*Cache {
            if (handle == 0 or handle > o.caches.len or !o.caches[handle - 1].open) return error.BadDraftContext;
            return &o.caches[handle - 1];
        }
        /// `count` tapped rows from `start` out of the engine's ring, as the absorb pass's input view.
        pub fn tapView(o: *Self, slot: *const E.Slot, start: u64, count: u32) !op.View {
            return o.tapViewRows(slot, start, count, null);
        }
        /// Scattered tree-kept tap rows `start + rows[i]` (or contiguous `[start, start+count)` when `rows == null`).
        pub fn tapViewRows(o: *Self, slot: *const E.Slot, start: u64, count: u32, rows: ?[]const u32) !op.View {
            if (count == 0 or count > absorb_rows) return error.DFlash2AbsorbRows;
            if (o.e.featureRowBytes() != @as(usize, o.c.tapWidth()) * 2) return error.DFlash2TapWidth;
            if (rows) |rs| {
                if (rs.len != count or rs.len > 16) return error.DFlash2AbsorbRows;
                if (comptime @hasDecl(K, "hasGatherTaps") and @hasDecl(K, "gatherTapsRows")) {
                    if (o.k.hasGatherTaps() and slot.rows != null and (o.e.c.hidden & 7) == 0) {
                        for (rs) |r| _ = try o.e.featureRow(slot, @intCast(start + r));
                        var pt: PendingTaps = .{ .slot = slot, .start = @intCast(start), .count = count, .use_rows = true };
                        @memcpy(pt.row_idx[0..rs.len], rs);
                        o.pending_taps = pt;
                        return .{ .handle = 1, .rows = count, .width = o.c.tapWidth(), .stride = o.c.tapWidth(), .dtype = .bf16 };
                    }
                }
                const row_bytes = o.e.featureRowBytes();
                for (rs, 0..) |r, i| try o.e.copyTaps(slot, start + r, 1, o.taps.buffer, i * row_bytes);
                return .{ .handle = 1, .rows = count, .width = o.c.tapWidth(), .stride = o.c.tapWidth(), .dtype = .bf16 };
            }
            if (comptime @hasDecl(K, "hasGatherTaps") and @hasDecl(K, "gatherTapsRows")) {
                if (o.k.hasGatherTaps() and slot.rows != null and (o.e.c.hidden & 7) == 0) {
                    _ = try o.e.featureRow(slot, @intCast(start));
                    _ = try o.e.featureRow(slot, @intCast(start + count - 1));
                    o.pending_taps = .{ .slot = slot, .start = @intCast(start), .count = count };
                    return .{ .handle = 1, .rows = count, .width = o.c.tapWidth(), .stride = o.c.tapWidth(), .dtype = .bf16 };
                }
            }
            try o.e.copyTaps(slot, start, count, o.taps.buffer, 0);
            return .{ .handle = 1, .rows = count, .width = o.c.tapWidth(), .stride = o.c.tapWidth(), .dtype = .bf16 };
        }
        fn get(o: *Self, v: op.View) !T {
            if (v.handle == 1) {
                if (v.rows == 0 or v.rows > absorb_rows or v.width != o.c.tapWidth()) return error.DraftOperatorShape;
                var t = o.taps;
                t.rows = v.rows;
                return t;
            }
            if (v.handle < 2 or v.handle - 2 >= o.views.items.len) return error.DraftOperatorShape;
            const t = o.views.items[v.handle - 2];
            if (t.rows != v.rows or t.width != v.width) return error.DraftOperatorShape;
            return t;
        }
        fn view(o: *Self, t: T) !op.View {
            try o.views.append(o.a, t);
            return .{ .handle = o.views.items.len + 1, .rows = @intCast(t.rows), .width = @intCast(t.width), .stride = @intCast(t.width), .dtype = if (t.kind == .bf16) .bf16 else .f32 };
        }
        fn take(o: *Self, rows: usize, width: usize) !T {
            return o.scratch.take(rows, width, .bf16);
        }
        fn gops(o: *Self) GOps {
            return .{ .gpu = &o.e.gpu, .model = &o.e.model, .scratch = &o.scratch, .host = o.a, .problem = &o.problem };
        }
        pub fn openFrame(o: *Self) !u64 {
            return begin(o);
        }
        pub fn submitFrame(o: *Self) !void {
            return o.submit();
        }
        pub fn closeFrame(o: *Self, frame: u64) void {
            release(o, frame);
        }
        pub fn openContext(o: *Self, context: op.Context) !u64 {
            return contextBegin(o, context);
        }
        pub fn stageContext(o: *Self, t: u64, frame: u64, next: op.Context) !void {
            return contextStage(o, t, frame, next);
        }
        pub fn abortContext(o: *Self, t: u64) void {
            contextAbort(o, t);
        }
        pub fn cacheRef(o: *Self, handle: u64) !*Cache {
            return o.cacheOf(handle);
        }
        pub fn viewTensor(o: *Self, v: op.View) !T {
            return o.get(v);
        }
        pub fn makeView(o: *Self, t: T) !op.View {
            return o.view(t);
        }
        pub fn takeBuf(o: *Self, rows: usize, width: usize) !T {
            return o.take(rows, width);
        }
        pub fn gpuOps(o: *Self) GOps {
            return o.gops();
        }
        pub fn vecWeight(o: *Self, t: dw.Tensor) !T {
            return switch (try o.weight(t)) {
                .vector => |v| v,
                else => error.DraftOperatorShape,
            };
        }
        pub fn baseWeight(o: *Self, t: dw.Tensor) !T {
            return switch (try o.weight(t)) {
                .base => |b| b,
                else => error.DraftOperatorShape,
            };
        }
        pub fn readLattice(o: *Self, frame: u64, h: op.Head, projected: op.View, c: dcfg.Config) !op.Lattice {
            return lattice(o, frame, h, projected, c);
        }
        pub fn appendBlockFast(o: *Self, g: *const dw.Graph, context: op.Context, taps: op.View, positions: []const u64, next: op.Context, anchor: u32, block: u32) !?op.Lattice {
            return FastOps.appendBlockFast(o, g, context, taps, positions, next, anchor, block);
        }
        pub fn ops(o: *Self) op.Ops {
            return .{ .ptr = o, .vtable = &vtable };
        }
        fn of(p: *anyopaque) *Self {
            return @ptrCast(@alignCast(p));
        }
        const vtable: op.Ops.VTable = .{ .begin = begin, .release = release, .project = project, .norm = norm, .embed = embed, .conv = conv, .rope = rope, .attention = attention, .swiglu = swiglu, .mask_rows = maskRows, .head = head, .lattice = lattice, .lattices = lattices, .context_begin = contextBegin, .context_append = contextAppend, .context_commit = contextCommit, .context_stage = contextStage, .context_abort = contextAbort, .stream_append = streamAppend };
        fn begin(p: *anyopaque) !u64 {
            const o = of(p);
            if (o.failed) return error.DFlash2DeviceFailed;
            if (!o.submitted) return error.DFlash2FrameOpen;
            try o.e.gpu.begin();
            o.submitted = false;
            if (comptime @hasDecl(K, "gatherTapsRows")) if (o.pending_taps) |pt| {
                o.pending_taps = null;
                const rs: ?[]const u32 = if (pt.use_rows) pt.row_idx[0..pt.count] else null;
                try o.k.gatherTapsRows(pt.slot.rows.?, o.taps.buffer, pt.start, pt.count, rs, o.e.tap_count, o.e.featureRows(), o.e.c.hidden);
            };
            o.views.clearRetainingCapacity();
            try o.scratch.rewind(0);
            o.frame += 1;
            return o.frame;
        }
        fn submit(o: *Self) !void {
            if (o.submitted) return;
            o.submitted = true;
            o.e.gpu.submit() catch |err| {
                o.e.gpu.discard();
                o.failed = true;
                return err;
            };
            o.done = o.frame;
        }
        fn release(p: *anyopaque, frame: u64) void {
            const o = of(p);
            if (frame != o.frame) return;
            o.submit() catch o.e.gpu.discard();
        }
        pub fn projectMatrix(o: *Self, m: Matrix, in: T) !T {
            if (@hasDecl(K, "project")) if (try o.k.project(m, in, &o.scratch)) |y| return y;
            var g = o.gops();
            return g.project(m, in);
        }
        pub fn encodeDraftHeadTopk(o: *Self, x: T, kk: u32) !void {
            try o.scratch.rewind(0);
            const logits = try o.projectMatrix(o.draft_head orelse o.e.model.head, x);
            if (comptime @hasDecl(K, "encodeTopkInFrame")) try o.k.encodeTopkInFrame(logits, kk) else return error.DraftOperatorShape;
        }
        pub fn readDraftHeadTopk(o: *Self, n_rows: usize, kk: u32, ids: []u32, vals: []f32) !void {
            if (comptime @hasDecl(K, "readTopkResult")) try o.k.readTopkResult(n_rows, o.c.vocab, kk, ids, vals) else return error.DraftOperatorShape;
        }
        fn project(p: *anyopaque, _: u64, x: op.View, w: ck.Tensor, mode: op.Mode) !op.View {
            const o = of(p);
            if (mode != .bf16_reference) return error.DraftPreparationUnqualified;
            const in = try o.get(x);
            switch (try o.weight(w)) {
                .matrix => |m| return o.view(try o.projectMatrix(m, in)),
                .quant => |key| {
                    if (comptime has_quant) if (try o.k.projectQuant(key, in, &o.scratch)) |y| return o.view(y);
                    return error.DraftOperatorShape;
                },
                else => return error.DraftOperatorShape,
            }
        }
        fn norm(p: *anyopaque, _: u64, x: op.View, n: op.Norm) !op.View {
            const o = of(p);
            const w = switch (try o.weight(n.weight)) {
                .vector => |v| v,
                else => return error.DraftOperatorShape,
            };
            const in = try o.get(x);
            const y = try o.take(in.rows, in.width);
            try o.k.rms(in, w, n.heads, n.head_dim, n.eps, y);
            return o.view(y);
        }
        fn embed(p: *anyopaque, _: u64, _: ck.Linear, ids: []const u32) !op.View {
            const o = of(p);
            var g = o.gops();
            return o.view(try g.embed(ids, o.c.hidden, 1));
        }
        fn conv(p: *anyopaque, _: u64, x: op.View, s: op.Conv) !op.View {
            const o = of(p);
            const base = switch (try o.weight(s.base)) {
                .base => |b| b,
                else => return error.DraftOperatorShape,
            };
            const in = try o.get(x);
            const y = try o.take(in.rows, in.width);
            try o.k.conv(in, try o.get(s.dynamic), base, if (s.residual) |r| try o.get(r) else null, s.branch, s.group, s.block, y);
            return o.view(y);
        }
        fn rope(p: *anyopaque, _: u64, x: op.View, r: op.Rotary) !op.View {
            const o = of(p);
            const in = try o.get(x);
            if (r.positions.len != in.rows) return error.DraftOperatorShape;
            const y = try o.take(in.rows, in.width);
            try o.k.rope(in, r.positions, r.heads, r.dim, r.theta, y);
            return o.view(y);
        }
        /// Each row sees its window's kept rows (Metal's mask), then block rows (causal: its own and earlier).
        fn attention(p: *anyopaque, _: u64, s: op.Attention) !op.View {
            const o = of(p);
            const c = o.c;
            if (s.streams.len != 0 or s.layer >= c.layers or s.mask != .all_slots) return error.BadDraftContext;
            const x = try o.cacheOf(s.context.cache);
            const window = c.layerWindow(s.layer);
            const begin_ = @max(s.context.begin, s.context.end -| (@as(u64, window) - 1));
            if (x.end != s.context.end or begin_ < x.begin) return error.BadDraftContext;
            const q = try o.get(s.query);
            const y = try o.take(q.rows, c.qWidth());
            try o.k.attend(.{ .q = q, .k = try o.get(s.keys), .v = try o.get(s.values), .keys = x.keys[s.layer], .values = x.values[s.layer], .cap = o.cap, .begin = begin_, .end = s.context.end, .heads = c.heads, .kv_heads = c.kv_heads, .dim = c.head_dim, .window = window - 1, .causal = c.causal, .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim))) }, &o.scratch, y);
            return o.view(y);
        }
        fn swiglu(p: *anyopaque, _: u64, gate: op.View, up: op.View) !op.View {
            const o = of(p);
            const g = try o.get(gate);
            const y = try o.take(g.rows, g.width);
            try o.e.gpu.swiglu(g, try o.get(up), y);
            return o.view(y);
        }
        fn maskRows(p: *anyopaque, _: u64, x: op.View, first: u32, count: u32) !op.View {
            const o = of(p);
            return o.view(try (try o.get(x)).subRows(first, count));
        }
        fn head(p: *anyopaque, _: u64, x: op.View) !op.Head {
            const o = of(p);
            if (o.e.model.head.params.n != o.c.vocab) return error.DraftCandidateId;
            const in = try o.get(x);
            if (comptime has_quant) if (o.head_quant and try o.k.headTopk(in, o.c.topk)) {
                return .{ .logits = .{ .handle = fused_head_handle, .rows = @intCast(in.rows), .width = o.c.vocab, .stride = o.c.vocab, .dtype = .bf16 } };
            };
            return .{ .logits = try o.view(try o.projectMatrix(o.draft_head orelse o.e.model.head, in)) };
        }
        /// The frame's work is submitted, then each row's top-k and its selector projection are read back.
        fn lattice(p: *anyopaque, _: u64, h: op.Head, projected: op.View, c: dcfg.Config) !op.Lattice {
            const o = of(p);
            const fused = (comptime has_quant) and h.logits.handle == fused_head_handle;
            const logits: ?T = if (fused) null else try o.get(h.logits);
            const hidden = try o.get(projected);
            const rows: usize = if (logits) |l| l.rows else h.logits.rows;
            if (h.token_ids != null or hidden.width != c.rank or hidden.rows != rows) return error.DraftOperatorShape;
            if (fused and (rows == 0 or h.logits.width != c.vocab)) return error.DraftOperatorShape;
            var out: op.Lattice = .{ .gpa = o.a, .depth = @intCast(rows), .topk = c.topk, .rank = c.rank, .candidates = try o.a.alloc(u32, rows * c.topk), .unary = undefined, .projected = undefined };
            errdefer o.a.free(out.candidates);
            out.unary = try o.a.alloc(f32, out.candidates.len);
            errdefer o.a.free(out.unary);
            out.projected = try o.a.alloc(f32, rows * c.rank);
            errdefer o.a.free(out.projected);
            if (fused) {
                try o.submit();
                try o.k.readHeadTopk(rows, c.topk, out.candidates, out.unary);
            } else if (comptime @hasDecl(K, "encodeTopkInFrame") and @hasDecl(K, "readTopkResult")) {
                try o.k.encodeTopkInFrame(logits.?, c.topk);
                try o.submit();
                try o.e.backend.drain();
                try o.k.readTopkResult(rows, logits.?.width, c.topk, out.candidates, out.unary);
            } else {
                try o.submit();
                try o.k.topk(logits.?, c.topk, out.candidates, out.unary);
            }
            const raw = try o.a.alloc(u16, out.projected.len);
            defer o.a.free(raw);
            try o.e.backend.read(hidden.buffer, hidden.offset, std.mem.sliceAsBytes(raw));
            for (out.projected, raw) |*f, r| f.* = @bitCast(@as(u32, r) << 16);
            var hash: std.hash.Wyhash = .init(o.digest);
            for ([_][]const u8{ std.mem.sliceAsBytes(out.candidates), std.mem.sliceAsBytes(out.unary), std.mem.sliceAsBytes(raw) }) |bytes| hash.update(bytes);
            o.digest = hash.final();
            return out;
        }
        fn lattices(_: *anyopaque, _: u64, _: op.Head, _: op.View, _: dcfg.Config, _: u32, _: []op.Lattice) !void {
            return error.DFlash2NotBatched;
        }
        fn streamAppend(_: *anyopaque, _: u64, _: u32, _: u32, _: op.View, _: op.View, _: []const u64) !void {
            return error.DFlash2NotBatched;
        }
        fn contextBegin(p: *anyopaque, context: op.Context) !u64 {
            const o = of(p);
            if (o.failed) return error.DFlash2DeviceFailed;
            const x = try o.cacheOf(context.cache);
            if (x.pending or x.staged != null) return error.BadDraftContext;
            // nothing kept: the cache re-bases on the drafter's context
            if (x.begin == x.end and context.begin == context.end) x.* = .{ .keys = x.keys, .values = x.values, .begin = context.end, .end = context.end, .open = true };
            if (x.end != context.end or x.begin > context.begin) return error.BadDraftContext;
            x.pending = true;
            return context.cache;
        }
        /// Rows at `positions` into the layer's ring; a committed context names which of them are kept.
        fn contextAppend(p: *anyopaque, t: u64, _: u64, layer: u32, keys: op.View, values: op.View, positions: []const u64) !void {
            const o = of(p);
            const x = try o.cacheOf(t);
            if (!x.pending) return error.BadDraftContext;
            if (layer >= o.c.layers or positions.len == 0 or positions.len > absorb_rows) return error.BadCommittedTaps;
            for (positions, 0..) |pos, i| if (pos != positions[0] + i) return error.BadCommittedTaps;
            const row = @as(usize, o.c.kvWidth()) * 2;
            const at: usize = @intCast(positions[0] % o.cap);
            const first = @min(positions.len, o.cap - at); // rows before the ring wraps; the rest start at slot 0
            for ([_]op.View{ keys, values }, [_][]B.Buffer{ x.keys, x.values }) |v, ring| {
                const src = try o.get(v);
                if (src.rows != positions.len or src.width != o.c.kvWidth()) return error.DraftOperatorShape;
                try o.e.backend.copy(ring[layer], at * row, src.buffer, src.offset, first * row);
                if (first < positions.len) try o.e.backend.copy(ring[layer], 0, src.buffer, src.offset + first * row, (positions.len - first) * row);
            }
        }
        fn ready(o: *Self, t: u64, frame: u64, next: op.Context) !*Cache {
            const x = try o.cacheOf(t);
            if (!x.pending or frame != o.frame or next.cache != t or next.end < x.end or next.end - next.begin >= o.cap) return error.BadDraftContext;
            return x;
        }
        /// The appended rows are kept only once their frame is submitted; a failed submit keeps the old range.
        fn contextCommit(p: *anyopaque, t: u64, frame: u64, next: op.Context) !void {
            const o = of(p);
            const x = try o.ready(t, frame, next);
            try o.submit();
            x.begin = next.begin;
            x.end = next.end;
            x.pending = false;
        }
        /// The range advances with the frame still open; abort before the frame completes takes it back.
        fn contextStage(p: *anyopaque, t: u64, frame: u64, next: op.Context) !void {
            const o = of(p);
            const x = try o.ready(t, frame, next);
            x.staged = .{ x.begin, x.end };
            x.staged_frame = frame;
            x.begin = next.begin;
            x.end = next.end;
            x.pending = false;
        }
        /// An open transaction's rows are past `end`, so dropping it keeps the old range; so does an unfinished stage.
        fn contextAbort(p: *anyopaque, t: u64) void {
            const o = of(p);
            const x = o.cacheOf(t) catch return;
            x.pending = false;
            if (x.staged) |old| if (o.done != x.staged_frame) {
                x.begin = old[0];
                x.end = old[1];
            };
            x.staged = null;
        }
    };
}

/// The drafter's Source on an adapter's lanes: a stream's slot names its draft caches and the tap rows it reads.
pub const Bound = @import("dflash2_ops_fast.zig").Bound;
