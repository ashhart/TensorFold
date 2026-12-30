//! DFlash2's draft ops on Qwen4's backend: the target's projection, SwiGLU, embedding and head; K's kernels.
const std = @import("std");
const op = @import("qwen27_dflash").operators;
const dw = @import("qwen27_dflash").weights;
const dcfg = @import("qwen27_dflash").config;
const ck = @import("qwen27_dflash").checkpoint;
const cfg = @import("config.zig");
const gather = @import("dflash2_tap_gather.zig");
const batch_ops = @import("dflash2_ops_batch.zig");
const pruned_head = @import("dflash2_pruned_head.zig");
pub const max_streams = @import("dflash2_drafter.zig").max_streams;
/// Rows one absorb pass takes; the drafter appends longer spans in pieces of this size.
pub const absorb_rows = 128;
/// Device bytes a pass needs past the weights: a 128-row absorb pass, or up to 4 batched blocks with their context.
pub fn scratchBytes(c: dcfg.Config) usize {
    const rows: usize = absorb_rows;
    const row = 10 * @as(usize, c.hidden) + 4 * c.dynamicWidth() + 6 * c.qWidth() + 8 * c.kvWidth() + 3 * @as(usize, c.intermediate);
    const context = 4 * (@as(usize, c.span()) + rows) * c.kvWidth();
    const logits = 4 * @as(usize, c.block) * (@as(usize, c.vocab) + c.rank);
    return 2 * (rows * row * c.layers + context * c.layers + logits + rows * c.tapWidth()) + (1 << 20);
}
/// The draft-head row plan requested by `TF_QWEN4_DFLASH_VOCAB`; malformed values are an error.
pub fn prunedPlanFromEnv(vocab: u32) !?pruned_head.Plan {
    const vcap = try @import("sys").environment.read(u32, "TF_QWEN4_DFLASH_VOCAB", 0);
    return pruned_head.selectPlan(vocab, vcap);
}
/// The optional pruned-head copy admitted for `TF_QWEN4_DFLASH_VOCAB` when the target head can supply BF16 rows.
pub fn prunedHeadBytes(vocab: u32, hidden: u32, head_bf16: bool) usize {
    if (!head_bf16) return 0;
    const plan = (prunedPlanFromEnv(vocab) catch null) orelse return 0;
    return @as(usize, plan.width) * hidden * 2;
}
/// Device bytes the drafter takes beside the engine: its tensors as uploaded (norms as f32), caches, scratch and taps.
pub fn deviceBytes(g: *const dw.Graph, streams: usize) usize {
    return deviceBytesHead(g, streams, true);
}
/// Device bytes with the pruned-head charge only when the target head can supply BF16 rows.
pub fn deviceBytesHead(g: *const dw.Graph, streams: usize, head_bf16: bool) usize {
    const c = g.config;
    var total: usize = scratchBytes(c) + absorb_rows * @as(usize, c.tapWidth()) * 2 + (1 << 20) + prunedHeadBytes(c.vocab, c.hidden, head_bf16);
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
    return struct {
        const Self = @This();
        const has_quant = @hasDecl(K, "quantActive");
        const fused_head_handle: u64 = std.math.maxInt(u64);
        const pruned_head_ids_handle: u64 = fused_head_handle - 1;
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
        pending_taps: ?struct { source: B.Buffer, params: gather.Params } = null,
        weights: std.AutoHashMapUnmanaged(usize, Weight) = .empty,
        owned: std.ArrayList(B.Buffer) = .empty,
        caches: []Cache,
        cap: usize,
        views: std.ArrayList(T) = .empty,
        batch_caches: [max_streams]u64 = @splat(0),
        batch_count: usize = 0,
        frame: u64 = 0,
        submitted: bool = true,
        done: u64 = 0, // the last frame submitted without error
        failed: bool = false, // a submit failed: device work was dropped, so no later draft reads its caches
        head_quant: bool = false,
        pruned_head: ?Matrix = null,
        pruned_plan: ?pruned_head.Plan = null,
        problem: cfg.Problem = .{},
        digest: u64 = 0, // every lattice read back, hashed in order: equal inputs must give an equal digest
        /// A dense BF16 device copy is the only head the pruned-copy builder or quantized-head uploader can read.
        fn denseBf16Head(m: Matrix, c: dcfg.Config) bool {
            return m.params.format == .bf16 and m.params.n == c.vocab and m.params.k == c.hidden and
                (!@hasDecl(Matrix, "isFitq") or !m.isFitq()) and (!@hasDecl(Matrix, "isUtq") or !m.isUtq()) and
                (!@hasField(Matrix, "exl3_halves") or m.exl3_halves == 0);
        }
        /// Uploads the draft's tensors (matrices bf16 or OTF-Q8, norms f32); codebooks stay with the host selector.
        pub fn init(a: std.mem.Allocator, e: *E, k: *K, g: *const dw.Graph, streams: usize) !*Self {
            const c = g.config;
            if (c.variant != .dflash2 or c.hidden != e.c.hidden or streams == 0 or streams > max_streams) return error.DFlash2Target;
            const o = try a.create(Self);
            errdefer a.destroy(o);
            const cap = @as(usize, c.span()) - 1 + absorb_rows;
            o.* = .{ .a = a, .e = e, .k = k, .c = c, .scratch = undefined, .taps = undefined, .caches = &.{}, .cap = cap };
            errdefer o.freeWeights();
            const use_quant = (comptime has_quant) and k.quantActive();
            const head_plan = try prunedPlanFromEnv(c.vocab);
            if (head_plan != null and !denseBf16Head(e.model.head, c)) return error.DFlash2TargetHead;
            const dummy = try o.own(try e.backend.allocate(64));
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
                if (head_plan == null and denseBf16Head(e.model.head, c)) {
                    o.head_quant = try k.quantizeHead(e.model.head.weight, c.vocab, c.hidden, c.depth(), c.topk);
                }
                try k.finishQuant();
                quant_open = false;
            };
            const tap = try o.own(try e.backend.allocate(absorb_rows * @as(usize, c.tapWidth()) * 2));
            o.taps = .{ .buffer = tap, .offset = 0, .rows = absorb_rows, .width = c.tapWidth(), .kind = .bf16 };
            o.caches = try a.alloc(Cache, streams);
            errdefer a.free(o.caches);
            for (o.caches) |*x| x.* = .{ .keys = &.{}, .values = &.{} };
            if (head_plan) |plan| {
                const buf = try pruned_head.buildWeight(e.backend, e.model.head.weight, plan, c.hidden, &o.owned, o.a);
                const pp: wo.Params = .{ .rows = 1, .n = @intCast(plan.width), .k = @intCast(c.hidden), .format = .bf16, .group = 64, .scale_kind = .bf16 };
                o.pruned_head = .{ .weight = buf, .scales = dummy, .biases = dummy, .params = pp };
                o.pruned_plan = plan;
                std.log.info("Qwen4 DFlash2 pruned draft head: {d}/{d} rows BF16", .{ plan.width, c.vocab });
            }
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
        pub fn cacheOf(o: *Self, handle: u64) !*Cache {
            if (handle == 0 or handle > o.caches.len or !o.caches[handle - 1].open) return error.BadDraftContext;
            return &o.caches[handle - 1];
        }
        /// `count` tapped rows from `start` out of the engine's ring, as the absorb pass's input view.
        pub fn tapView(o: *Self, slot: *const E.Slot, start: u64, count: u32) !op.View {
            return o.tapViewRows(slot, start, count, null);
        }
        /// Optional row selection is copied into owned arguments; no caller slice outlives this call.
        pub fn tapViewRows(o: *Self, slot: *const E.Slot, start: u64, count: u32, rows: ?[]const u32) !op.View {
            if (!o.submitted) return error.DFlash2FrameOpen;
            o.pending_taps = null;
            if (count == 0 or count > absorb_rows) return error.DFlash2AbsorbRows;
            if (o.e.featureRowBytes() != @as(usize, o.c.tapWidth()) * 2) return error.DFlash2TapWidth;
            const first = std.math.cast(usize, start) orelse return error.Qwen4FeatureRows;
            if (rows) |rs| {
                if (rs.len != count or rs.len > 16) return error.DFlash2AbsorbRows;
                for (rs) |r| _ = try o.e.featureRow(slot, std.math.add(usize, first, r) catch return error.Qwen4FeatureRows);
            } else {
                _ = try o.e.featureRow(slot, first);
                _ = try o.e.featureRow(slot, std.math.add(usize, first, count - 1) catch return error.Qwen4FeatureRows);
            }
            if (comptime @hasDecl(K, "hasGatherTaps") and @hasDecl(K, "gatherTapsRows")) {
                if (o.k.hasGatherTaps() and slot.rows != null and o.e.c.hidden % 8 == 0) {
                    o.pending_taps = .{ .source = slot.rows.?, .params = try gather.plan(first, count, rows, o.e.tap_count, o.e.featureRows(), o.e.c.hidden) };
                }
            }
            if (o.pending_taps == null) {
                if (rows) |rs| {
                    for (rs, 0..) |r, i| try o.e.copyTaps(slot, first + r, 1, o.taps.buffer, i * o.e.featureRowBytes());
                } else try o.e.copyTaps(slot, first, count, o.taps.buffer, 0);
            }
            return .{ .handle = 1, .rows = count, .width = o.c.tapWidth(), .stride = o.c.tapWidth(), .dtype = .bf16 };
        }
        /// Multiple streams' tapped spans packed contiguously into `o.taps` for a single batched absorb pass.
        pub fn tapViewStacked(o: *Self, slots: []const *const E.Slot, starts: []const u64, counts: []const u32) !op.View {
            return batch_ops.tapViewStacked(o, absorb_rows, slots, starts, counts);
        }
        pub fn get(o: *Self, v: op.View) !T {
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
        pub fn view(o: *Self, t: T) !op.View {
            try o.views.append(o.a, t);
            return .{ .handle = o.views.items.len + 1, .rows = @intCast(t.rows), .width = @intCast(t.width), .stride = @intCast(t.width), .dtype = if (t.kind == .bf16) .bf16 else .f32 };
        }
        pub fn take(o: *Self, rows: usize, width: usize) !T {
            return o.scratch.take(rows, width, .bf16);
        }
        fn gops(o: *Self) GOps {
            return .{ .gpu = &o.e.gpu, .model = &o.e.model, .scratch = &o.scratch, .host = o.a, .problem = &o.problem };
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
            errdefer {
                o.e.gpu.discard();
                o.submitted = true;
            }
            if (comptime @hasDecl(K, "gatherTapsRows")) if (o.pending_taps) |pending| {
                o.pending_taps = null;
                try o.k.gatherTapsRows(pending.source, o.taps.buffer, pending.params);
            };
            o.views.clearRetainingCapacity();
            o.batch_count = 0;
            try o.scratch.rewind(0);
            o.frame += 1;
            return o.frame;
        }
        pub fn submit(o: *Self) !void {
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
        fn projectMatrix(o: *Self, m: Matrix, in: T) !T {
            if (@hasDecl(K, "project")) if (try o.k.project(m, in, &o.scratch)) |y| return y;
            var g = o.gops();
            return g.project(m, in);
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
        /// Each row sees its window's kept rows, then the full draft block bidirectionally (matching Flash Next).
        fn attention(p: *anyopaque, _: u64, s: op.Attention) !op.View {
            const o = of(p);
            const c = o.c;
            if (s.layer >= c.layers or s.mask != .all_slots) return error.BadDraftContext;
            if (s.streams.len > 0) return batch_ops.attentionStreams(o, s);
            const x = try o.cacheOf(s.context.cache);
            const window = c.layerWindow(s.layer);
            const begin_ = @max(s.context.begin, s.context.end -| (@as(u64, window) - 1));
            if (x.end != s.context.end or begin_ < x.begin) return error.BadDraftContext;
            const q = try o.get(s.query);
            const y = try o.take(q.rows, c.qWidth());
            try o.k.attend(.{ .q = q, .k = try o.get(s.keys), .v = try o.get(s.values), .keys = x.keys[s.layer], .values = x.values[s.layer], .cap = o.cap, .begin = begin_, .end = s.context.end, .heads = c.heads, .kv_heads = c.kv_heads, .dim = c.head_dim, .window = window - 1, .causal = false, .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim))) }, &o.scratch, y);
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
            if (o.pruned_head) |ph| {
                const lv = try o.view(try o.projectMatrix(ph, in));
                return .{ .logits = lv, .token_ids = .{ .handle = pruned_head_ids_handle, .rows = 1, .width = lv.width, .stride = lv.width, .dtype = .u32 } };
            }
            if (comptime has_quant) if (o.head_quant and try o.k.headTopk(in, o.c.topk)) {
                return .{ .logits = .{ .handle = fused_head_handle, .rows = @intCast(in.rows), .width = o.c.vocab, .stride = o.c.vocab, .dtype = .bf16 } };
            };
            return .{ .logits = try o.view(try o.projectMatrix(o.e.model.head, in)) };
        }
        /// The frame's work is submitted, then each row's top-k and its selector projection are read back.
        fn lattice(p: *anyopaque, _: u64, h: op.Head, projected: op.View, c: dcfg.Config) !op.Lattice {
            const o = of(p);
            const fused = (comptime has_quant) and h.logits.handle == fused_head_handle;
            const logits: ?T = if (fused) null else try o.get(h.logits);
            const hidden = try o.get(projected);
            const rows: usize = if (logits) |l| l.rows else h.logits.rows;
            if ((h.token_ids != null and o.pruned_plan == null) or hidden.width != c.rank or hidden.rows != rows) return error.DraftOperatorShape;
            if (fused and (rows == 0 or h.logits.width != c.vocab)) return error.DraftOperatorShape;
            try o.submit();
            var out: op.Lattice = .{ .gpa = o.a, .depth = @intCast(rows), .topk = c.topk, .rank = c.rank, .candidates = try o.a.alloc(u32, rows * c.topk), .unary = undefined, .projected = undefined };
            errdefer o.a.free(out.candidates);
            out.unary = try o.a.alloc(f32, out.candidates.len);
            errdefer o.a.free(out.unary);
            out.projected = try o.a.alloc(f32, rows * c.rank);
            errdefer o.a.free(out.projected);
            if (fused) {
                try o.k.readHeadTopk(rows, c.topk, out.candidates, out.unary);
            } else {
                try o.k.topk(logits.?, c.topk, out.candidates, out.unary);
                if (o.pruned_plan) |plan| try pruned_head.remap(plan, out.candidates);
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
        fn lattices(p: *anyopaque, _: u64, h: op.Head, projected: op.View, c: dcfg.Config, block: u32, out: []op.Lattice) !void {
            return batch_ops.lattices(of(p), has_quant, fused_head_handle, h, projected, c, block, out);
        }
        fn streamAppend(p: *anyopaque, frame: u64, stream: u32, layer: u32, keys: op.View, values: op.View, positions: []const u64) !void {
            const o = of(p);
            if (stream >= o.batch_count) return error.BadDraftContext;
            return contextAppend(p, o.batch_caches[stream], frame, layer, keys, values, positions);
        }
        fn contextBegin(p: *anyopaque, context: op.Context) !u64 {
            const o = of(p);
            if (o.failed) return error.DFlash2DeviceFailed;
            if (o.batch_count >= o.batch_caches.len) return error.BadDraftContext;
            const x = try o.cacheOf(context.cache);
            if (x.pending or x.staged != null) return error.BadDraftContext;
            // nothing kept: the cache re-bases on the drafter's context
            if (x.begin == x.end and context.begin == context.end) x.* = .{ .keys = x.keys, .values = x.values, .begin = context.end, .end = context.end, .open = true };
            if (x.end != context.end or x.begin > context.begin) return error.BadDraftContext;
            x.pending = true;
            o.batch_caches[o.batch_count] = context.cache;
            o.batch_count += 1;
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
pub fn Bound(comptime O: type, comptime A: type, comptime L: type) type {
    return struct {
        const Self = @This();
        ops: *O,
        adapter: *A,
        fn of(p: *anyopaque) *Self {
            return @ptrCast(@alignCast(p));
        }
        fn slot(b: *Self, s: *L.Stream) !*const O.Slot {
            return (try b.adapter.find(s)).slot orelse error.DFlash2NoSlot;
        }
        fn taps(p: *anyopaque, s: *L.Stream, start: u64, count: u32) !op.View {
            const b = of(p);
            return b.ops.tapView(try b.slot(s), start, count);
        }
        fn tapsStacked(p: *anyopaque, streams: []const *L.Stream, starts: []const u64, counts: []const u32) !op.View {
            const b = of(p);
            if (streams.len == 0 or streams.len > max_streams) return error.DFlash2AbsorbRows;
            var slots: [max_streams]*const O.Slot = undefined;
            for (streams, 0..) |s, i| slots[i] = try b.slot(s);
            return b.ops.tapViewStacked(slots[0..streams.len], starts, counts);
        }
        fn cache(p: *anyopaque, s: *L.Stream) !u64 {
            const b = of(p);
            const at = try b.slot(s);
            const slots = b.ops.e.slots;
            return b.ops.reset((@intFromPtr(at) - @intFromPtr(slots.ptr)) / @sizeOf(O.Slot));
        }
        pub fn source(b: *Self) @import("dflash2_drafter.zig").Source(L) {
            return .{ .ptr = b, .taps = taps, .cache = cache, .taps_stacked = tapsStacked };
        }
    };
}
