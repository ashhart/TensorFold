//! The native forward owner borrows one backend; the shared lane core decides scheduling and accepted prefixes.
const std = @import("std");
const cfg = @import("config.zig");
const admission = @import("native_admission.zig");
const graph = @import("graph.zig");
pub fn Engine(comptime G: type) type {
    const B = G.Storage;
    const Placed = @import("device_weights.zig").Placed(B);
    const Model = @import("model.zig").Model(B);
    const Scratch = @import("arena.zig").Arena(B);
    const State = @import("state.zig").State(B);
    const Batch = @import("batch_state.zig").Batch(State);
    return struct {
        const Self = @This();
        pub const Storage = B;
        pub const Gpu = G;
        pub const Segment = Batch.Segment;
        pub const Tensor = Scratch.Tensor;
        pub const Slot = struct { state: State, last: B.Buffer, leased: bool = false, has_logits: bool = false, rows: ?B.Buffer = null, rows_end: usize = 0 };
        const Stage = enum { empty, text, config, reader, weights, model, gpu, scratch, slots };
        a: std.mem.Allocator,
        backend: *B,
        o: admission.Options,
        stage: Stage = .empty,
        config_text: []u8 = undefined,
        c: cfg.Config = undefined,
        reader: @import("reader.zig").Reader = undefined,
        weights: Placed = undefined,
        model: Model = undefined,
        gpu: G = undefined,
        trace: ?@import("node_trace.zig").Sink(B) = null,
        scratch: Scratch = undefined,
        plan: admission.Plan = undefined,
        mapped_selection: ?@import("mapped_admission.zig").Selection = null,
        slots: []Slot = undefined,
        created: usize = 0,
        features: bool = false,
        taps: [8]u32 = undefined, // a drafter's tapped layers, ascending; none: the ring keeps the final streams
        tap_count: usize = 0,
        absorb_rows: usize = 0, // a drafter's longest pass over kept rows (0: a window); the ring holds it and a window
        expert_identity: ?[32]u8 = null,
        failed: std.atomic.Value(bool) = .init(false),
        pub fn open(a: std.mem.Allocator, io: std.Io, dir: []const u8, b: *B, o: admission.Options, p: *cfg.Problem, loader: anytype) !*Self {
            // A supplied backend may not transfer pending work into a new engine's cold teardown path.
            try b.drain();
            const e = try a.create(Self);
            e.* = .{ .a = a, .backend = b, .o = o };
            errdefer {
                e.drop();
                a.destroy(e);
            }
            const path = try std.fs.path.join(a, &.{ dir, "config.json" });
            defer a.free(path);
            e.config_text = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 24));
            e.stage = .text;
            if (o.config_digest) |expected| {
                var actual: [32]u8 = undefined;
                std.crypto.hash.sha2.Sha256.hash(e.config_text, &actual, .{});
                if (!std.mem.eql(u8, &expected, &actual)) return p.reject("config.json changed during admission");
            }
            e.c = try cfg.parse(a, e.config_text, p);
            e.stage = .config;
            _ = try admission.check(&e.c, G.kind, p);
            const use_tfp6 = if (@hasDecl(G, "usesTfp6")) e.c.experts > 0 and G.usesTfp6(a, io, dir) else false;
            // A named packed shard must fail before opening the dense checkpoint.
            const packed_expert_bytes: ?usize = if (use_tfp6) blk: {
                if (!@hasDecl(G, "tfp6Bytes")) return error.Qwen4RoutedLayer;
                break :blk try G.tfp6Bytes(b, a, io, dir, &e.c, try admission.maxBatchRows(o), p);
            } else null;
            e.reader = try @import("reader.zig").Reader.openLayout(a, io, dir, &e.c, if (use_tfp6) .tfp6 else .safetensors, p);
            e.stage = .reader;
            if (o.embedding_residency != .auto and G.kind != .cuda) return p.reject("--embedding-residency: explicit Qwen4 placement requires CUDA");
            const placement = try Placed.measureFor(a, &e.reader, &e.c, o.embedding_residency, p);
            const bytes = placement.device;
            // EXLR8 routed experts come only through the core interface, after every other tensor is admitted.
            const exlr8 = packed_expert_bytes == null and e.c.experts > 0 and @import("exlr8_release.zig").is(io, dir);
            var units: ?@import("exlr8_experts.zig").Source = if (exlr8) try @import("exlr8_experts.zig").open(a, io, dir, o.variant, &e.c, p) else null;
            defer if (units) |*s| s.deinit();
            if (units) |s| e.expert_identity = s.identity;
            if (o.variant != null and !exlr8) return p.reject("--variant requires a Qwen4 EXLR8 release folder");
            const expert_bytes = packed_expert_bytes orelse if (units) |s| s.bytes else try @import("moe_quant.zig").bytes(a, io, dir, &e.c, p);
            const total = try std.math.add(usize, bytes, expert_bytes);
            var placed_options = o;
            placed_options.embedding = placement.embedding;
            const mapped = if (G.kind == .metal and o.mapped != null)
                try @import("core").safetensors.mapped_tables.bytes(e.reader.header)
            else
                0;
            if (G.kind == .metal and o.mapped != null and @import("mapped_admission.zig").room(o.mapped.?, mapped) < o.mapped.?.room) {
                const row_scratch = if (use_tfp6) @import("metal_tfq6.zig").scratchBytes(try admission.maxBatchRows(o)) else 0;
                const selection = try @import("mapped_admission.zig").select(&e.c, G.kind, .{ .fixed = total - row_scratch, .tfp6 = use_tfp6 }, placed_options, o.mapped.?, mapped, p);
                e.o = selection.options;
                e.plan = selection.plan;
                e.mapped_selection = selection;
            } else e.plan = if (@hasDecl(G, "planFor"))
                try G.planFor(b, &e.c, total, placed_options, p)
            else
                try admission.Plan.make(&e.c, G.kind, total, placed_options, p);
            e.weights = Placed.openFor(a, b, &e.reader, &e.c, e.plan.weights, o.embedding_residency, p) catch |err| {
                if (o.embedding_residency != .auto) @import("input_embedding.zig").refusal(p, placement.embedding, e.plan.device, o.budget, o.pinned_budget);
                return err;
            };
            e.stage = .weights;
            e.model = try Model.init(a, &e.weights, p);
            e.stage = .model;
            if (G.kind == .cuda) @import("load_cache.zig").release(&e.reader.checkpoint, &e.model);
            e.gpu = try loader.load(a, b, &e.c, p);
            e.stage = .gpu;
            if (e.c.experts > 0) {
                if (use_tfp6) {
                    if (!@hasDecl(G, "loadTfp6")) return error.Qwen4RoutedLayer;
                    try e.gpu.loadTfp6(a, io, dir, e.plan.rows, @intCast(e.plan.weights - bytes), p);
                } else if (units) |*s| {
                    if (!@hasDecl(G, "loadExlr8")) return error.Qwen4RoutedLayer;
                    try e.gpu.loadExlr8(a, s);
                } else if (@hasDecl(G, "loadExperts")) {
                    try e.gpu.loadExperts(a, io, dir, e.plan.rows, p);
                } else return error.Qwen4RoutedLayer;
            }
            // A backend may round an allocation up to its word (Vulkan: 4 bytes); the budget allows that, nothing more.
            e.scratch = try Scratch.open(b, e.plan.scratch, std.mem.alignForward(u64, e.plan.scratch, 16));
            e.stage = .scratch;
            e.slots = try a.alloc(Slot, e.o.streams);
            e.stage = .slots;
            for (e.slots) |*slot| {
                var state = try State.open(a, b, &e.c, e.o.capacity, e.o.window, e.plan.state);
                const last = b.allocate(e.plan.last_logits) catch |err| {
                    state.deinitDrained();
                    return err;
                };
                slot.* = .{ .state = state, .last = last };
                e.created += 1;
            }
            return e;
        }
        fn atLeast(e: *const Self, stage: Stage) bool {
            return @backingInt(e.stage) >= @backingInt(stage);
        }
        /// Cold construction queues no inference; normal teardown proves completion before entering here.
        fn drop(e: *Self) void {
            if (e.stage == .slots) {
                for (e.slots[0..e.created]) |*slot| {
                    if (slot.rows) |r| e.backend.release(r);
                    e.backend.release(slot.last);
                    slot.state.deinitDrained();
                }
                e.a.free(e.slots);
            }
            if (e.atLeast(.scratch)) e.backend.release(e.scratch.buffer);
            if (e.atLeast(.gpu)) e.gpu.deinitDrained();
            if (e.atLeast(.model)) e.model.deinit();
            if (e.atLeast(.weights)) e.weights.deinitDrained();
            if (e.atLeast(.reader)) e.reader.close();
            if (e.atLeast(.config)) e.c.deinit();
            if (e.atLeast(.text)) e.a.free(e.config_text);
        }
        pub fn healthy(e: *const Self) bool {
            return !e.failed.load(.acquire);
        }
        pub fn fail(e: *Self) void {
            e.failed.store(true, .release);
        }
        pub fn close(e: *Self) !void {
            try e.backend.drain();
            const a = e.a;
            e.drop();
            a.destroy(e);
        }
        pub fn lease(e: *Self) !*Slot {
            if (!e.healthy()) return error.Qwen4EngineFailed;
            for (e.slots) |*slot| if (!slot.leased) {
                slot.leased = true;
                slot.has_logits = false;
                slot.rows_end = 0;
                slot.state.reset() catch |err| {
                    e.fail();
                    return err;
                };
                return slot;
            };
            return error.Qwen4NoStreamSlot;
        }
        pub const slotOf = own;
        fn own(e: *Self, state: *State) !*Slot {
            for (e.slots) |*slot| if (&slot.state == state and slot.leased) return slot;
            return error.Qwen4ForeignStream;
        }
        /// The callback queues draws of all verification rows before scratch can serve another shared round.
        pub fn forward(e: *Self, items: []const Segment, after: anytype, p: *cfg.Problem) !void {
            return e.forwardRows(items, .all, after, p);
        }
        /// A selected head window changes no layer rows; callbacks receive only the explicitly requested logits.
        pub fn forwardRows(e: *Self, items: []const Segment, selection: @import("arena.zig").HeadRows, after: anytype, p: *cfg.Problem) !void {
            if (!e.healthy()) return error.Qwen4EngineFailed;
            var batch: Batch = .{ .items = items };
            const count = try batch.count();
            if (count > e.plan.rows) return error.Qwen4BatchRows;
            const head_rows = try selection.range(count);
            if (e.trace != null and (head_rows.start != 0 or head_rows.count != count)) return error.Qwen4HeadTraceRequiresAll;
            for (items) |item| {
                _ = try e.own(item.state);
                try item.state.canBegin(item.tokens.len);
                for (item.tokens) |token| if (token >= e.c.vocab) return error.TokenOutOfRange;
            }
            const tokens = try e.a.alloc(u32, count);
            defer e.a.free(tokens);
            var off: usize = 0;
            for (items) |item| {
                @memcpy(tokens[off..][0..item.tokens.len], item.tokens);
                off += item.tokens.len;
            }
            var ls: [cfg.max_layers]graph.Layer = undefined;
            const geometry = try graph.geometry(&e.c, try graph.layers(&e.c, &ls));
            const profile = e.profiled(count);
            e.gpu.begin() catch |err| {
                e.fail();
                return err;
            };
            errdefer {
                if (profile) |q| q.drop();
                e.fail();
                batch.poison();
                for (items) |item| item.state.base_valid = false;
                e.gpu.discard();
            }
            try e.scratch.rewind(0);
            try batch.begin();
            var ops: @import("gpu_ops.zig").Ops(G) = .{ .gpu = &e.gpu, .model = &e.model, .scratch = &e.scratch, .host = e.a, .problem = p, .trace = e.trace, .profile = profile, .head_rows = selection };
            var keeper: Keeper = .{ .e = e, .items = items };
            if (e.features and e.tap_count > 0) ops.taps = .{ .ptr = &keeper, .layers = e.tapLayers(), .keep = Keeper.keep };
            const logits = try graph.forward(&ops, geometry, &batch, tokens);
            if (e.features) {
                if (e.tap_count == 0) try e.keepPlane(items, ops.hidden orelse return error.Qwen4ResidualMissing, 0, e.c.wide() * 2);
                for (items) |item| (try e.own(item.state)).rows_end = item.state.base_pos + item.tokens.len;
            }
            try ops.at(.draw);
            off = 0;
            for (items) |item| {
                const slot = try e.own(item.state);
                const row = off + item.tokens.len - 1;
                if (row >= head_rows.start and row - head_rows.start < head_rows.count)
                    try e.backend.copy(slot.last, 0, logits.buffer, logits.offset + (row - head_rows.start) * e.c.vocab * 2, e.plan.last_logits);
                off += item.tokens.len;
            }
            try after.encode(&e.gpu, logits, items);
            if (comptime @hasDecl(G, "profileCut")) if (profile) |q| try q.token(&e.gpu);
            try e.gpu.submit();
            off = 0;
            for (items) |item| {
                const row = off + item.tokens.len - 1;
                (try e.own(item.state)).has_logits = row >= head_rows.start and row - head_rows.start < head_rows.count;
                off += item.tokens.len;
            }
        }
        /// TF_QWEN4_PROFILE times decode tokens only: one-row forwards on a backend that can split its command buffer.
        fn profiled(e: *Self, rows: usize) ?*@import("profile.zig").Profile {
            if (comptime !@hasDecl(G, "profileCut")) return null;
            if (rows != 1) return null;
            return if (e.gpu.profile) |*q| q else null;
        }
        /// Kept positions a stream: the final streams (the residual before the readout) or each tapped layer's output.
        pub fn featureRows(e: *const Self) usize {
            return ringRows(e.o.window, e.absorb_rows);
        }
        /// A slot's ring rows at `window` with a drafter's longest pass `absorb_rows` (0: a window).
        pub fn ringRows(window: usize, absorb_rows: usize) usize {
            return @max(2 * window, absorb_rows + window);
        }
        /// A ring row of `taps` tapped layers, each `hidden` bf16 values.
        pub fn tapRowBytes(taps: usize, hidden: usize) usize {
            return taps * hidden * 2;
        }
        pub fn tapLayers(e: *const Self) []const u32 {
            return e.taps[0..e.tap_count];
        }
        /// One position's kept bytes: the final streams, or every tap's hidden row.
        pub fn featureRowBytes(e: *const Self) usize {
            return if (e.tap_count == 0) e.c.wide() * 2 else tapRowBytes(e.tap_count, e.c.hidden);
        }
        /// A drafter reads kept rows from here on (taps: ascending layers, a plane of `featureRows()` rows each).
        pub fn keepFeatures(e: *Self, taps: []const u32) !void {
            if (taps.len > e.taps.len) return error.Qwen4FeatureTaps;
            for (taps, 0..) |layer, i| if (layer >= e.c.layers or (i > 0 and layer <= taps[i - 1])) return error.Qwen4FeatureTaps;
            if (e.features) return if (std.mem.eql(u32, e.tapLayers(), taps)) {} else error.Qwen4FeatureTaps;
            @memcpy(e.taps[0..taps.len], taps);
            e.tap_count = taps.len;
            const bytes = try std.math.mul(usize, e.featureRows(), e.featureRowBytes());
            for (e.slots) |*slot| if (slot.rows == null) {
                slot.rows = try e.backend.allocate(bytes);
            };
            e.features = true;
        }
        /// Copies each item's rows of `h` (`width` bytes a row) to its ring positions in the plane at `plane`.
        fn keepPlane(e: *Self, items: []const Segment, h: Tensor, plane: usize, width: usize) !void {
            const ring = e.featureRows();
            var off: usize = 0;
            for (items) |item| {
                const slot = try e.own(item.state);
                const base = item.state.base_pos;
                const n = item.tokens.len;
                // At most two contiguous pieces: up to the ring's end, then from its start.
                const first = @min(n, ring - base % ring);
                try e.backend.copy(slot.rows.?, plane + (base % ring) * width, h.buffer, h.offset + off * width, first * width);
                if (n > first) try e.backend.copy(slot.rows.?, plane, h.buffer, h.offset + (off + first) * width, (n - first) * width);
                off += item.tokens.len;
            }
        }
        /// Tap `k`'s rows go to its plane while the forward still holds them (scratch is reused after each layer).
        const Keeper = struct {
            e: *Self,
            items: []const Segment,
            fn keep(ptr: *anyopaque, k: usize, h: Tensor) !void {
                const kp: *Keeper = @ptrCast(@alignCast(ptr));
                const e = kp.e;
                if (h.width != e.c.hidden) return error.Qwen4FeatureTaps;
                try e.keepPlane(kp.items, h, k * e.featureRows() * e.c.hidden * 2, e.c.hidden * 2);
            }
        };
        /// Positions [start, start + count) as rows of every tap in order, `featureRowBytes()` each, into `to`.
        pub fn copyTaps(e: *Self, slot: *const Slot, start: usize, count: usize, to: B.Buffer, to_off: usize) !void {
            if (e.tap_count == 0 or count == 0) return error.Qwen4FeatureTaps;
            _ = try e.featureRow(slot, start);
            _ = try e.featureRow(slot, start + count - 1);
            const ring = e.featureRows();
            const row = e.c.hidden * 2;
            for (0..count) |i| for (0..e.tap_count) |k| {
                const from = k * ring * row + ((start + i) % ring) * row;
                try e.backend.copy(to, to_off + (i * e.tap_count + k) * row, slot.rows.?, from, row);
            };
        }
        /// Ring row of position `pos`, if the last forwards still hold it (the drafter copies rows out in order).
        pub fn featureRow(e: *const Self, slot: *const Slot, pos: usize) !usize {
            if (!e.features or pos >= slot.rows_end or slot.rows_end - pos > e.featureRows()) return error.Qwen4FeatureRows;
            return pos % e.featureRows();
        }
        pub fn canFusedArgmax(e: *const Self) bool {
            if (e.trace != null) return false;
            if (comptime !@hasDecl(G, "supportsFusedArgmax") or !@hasDecl(G, "projectArgmax")) return false;
            return e.gpu.supportsFusedArgmax(e.model.head);
        }
        /// Greedy-only forward writes exact head picks to the existing drawer output.
        pub fn forwardGreedy(e: *Self, items: []const Segment, out_buffer: B.Buffer, out_offset: usize, p: *cfg.Problem) !void {
            if (!e.healthy()) return error.Qwen4EngineFailed;
            if (!e.canFusedArgmax()) return error.Qwen4FusedArgmaxUnavailable;
            var batch: Batch = .{ .items = items };
            const count = try batch.count();
            if (count > e.plan.rows) return error.Qwen4BatchRows;
            for (items) |item| {
                _ = try e.own(item.state);
                try item.state.canBegin(item.tokens.len);
                for (item.tokens) |token| if (token >= e.c.vocab) return error.TokenOutOfRange;
            }
            const tokens = try e.a.alloc(u32, count);
            defer e.a.free(tokens);
            var off: usize = 0;
            for (items) |item| {
                @memcpy(tokens[off..][0..item.tokens.len], item.tokens);
                off += item.tokens.len;
            }
            var ls: [cfg.max_layers]graph.Layer = undefined;
            const geometry = try graph.geometry(&e.c, try graph.layers(&e.c, &ls));
            e.gpu.begin() catch |err| {
                e.fail();
                return err;
            };
            errdefer {
                e.fail();
                batch.poison();
                for (items) |item| item.state.base_valid = false;
                e.gpu.discard();
            }
            try e.scratch.rewind(0);
            try batch.begin();
            var ops: @import("gpu_ops.zig").Ops(G) = .{
                .gpu = &e.gpu,
                .model = &e.model,
                .scratch = &e.scratch,
                .host = e.a,
                .problem = p,
                .trace = null,
                .fused_argmax = .{ .out_buffer = out_buffer, .out_offset = out_offset },
            };
            _ = try graph.forward(&ops, geometry, &batch, tokens);
            if (e.features) {
                if (e.tap_count == 0) try e.keepPlane(items, ops.hidden orelse return error.Qwen4ResidualMissing, 0, e.c.wide() * 2);
                for (items) |item| (try e.own(item.state)).rows_end = item.state.base_pos + item.tokens.len;
            }
            try e.gpu.submit();
            for (items) |item| (try e.own(item.state)).has_logits = false;
        }
        pub fn keep(e: *Self, slot: *Slot, count: usize) !void {
            if (!e.healthy()) return error.Qwen4EngineFailed;
            _ = try e.own(&slot.state);
            const all = count == slot.state.rows;
            slot.state.keep(count) catch |err| {
                e.fail();
                return err;
            };
            if (!all) slot.has_logits = false;
        }
        /// Releasing a stream retains its stable allocation for another request; teardown alone frees device storage.
        pub fn release(e: *Self, slot: *Slot) !void {
            _ = try e.own(&slot.state);
            if (slot.state.rows != 0) try e.keep(slot, 0);
            slot.leased = false;
            slot.has_logits = false;
        }
        pub const NoDraw = struct {
            pub fn encode(_: @This(), _: *G, _: Tensor, _: []const Segment) !void {}
        };
    };
}
