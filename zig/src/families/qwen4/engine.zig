//! The native forward owner borrows one backend; the shared lane core decides scheduling and accepted prefixes.
const std = @import("std");
const cfg = @import("config.zig");
const admission = @import("native_admission.zig");
const cuda_prefill = @import("cuda_prefill.zig");
const graph = @import("graph.zig");
const loop_w = @import("loop4hc_weights.zig");
const metal_loop = @import("metal_loop4hc.zig");
const cascade_cfg = @import("hc_cascade_config.zig");
const cascade_fwd = @import("hc_cascade_forward.zig");
const frame_rotation = @import("frame_rotation.zig");
pub fn Engine(comptime G: type) type {
    const B = G.Storage;
    const Placed = @import("device_weights.zig").Placed(B);
    const Model = @import("model.zig").Model(B);
    const Scratch = @import("arena.zig").Arena(B);
    const State_ = @import("state.zig").State(B);
    const Batch = @import("batch_state.zig").Batch(State_);
    const LoopWeights = loop_w.DeviceWeights(B);
    return struct {
        const Self = @This();
        pub const Storage = B;
        pub const Gpu = G;
        pub const State = State_;
        pub const Segment = Batch.Segment;
        pub const Tensor = Scratch.Tensor;
        pub const LoopRuntime = struct {
            adapter: @import("loop4hc_config.zig").Adapter,
            schedule: @import("loop4hc_config.zig").Schedule,
            weights: LoopWeights,
        };
        pub const Slot = struct { state: State, last: B.Buffer, leased: bool = false, has_logits: bool = false, rows: ?B.Buffer = null, rows_end: usize = 0, phase: cascade_cfg.PhaseTracker = .{} };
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
        loop4hc: ?LoopRuntime = null,
        hc_cascade: ?cascade_fwd.Runtime(B) = null,
        trace: ?@import("node_trace.zig").Sink(B) = null,
        scratch: Scratch = undefined,
        plan: admission.Plan = undefined,
        mapped_selection: ?@import("mapped_admission.zig").Selection = null,
        slots: []Slot = undefined,
        created: usize = 0,
        features: bool = false,
        taps: [8]u32 = undefined, // a drafter's tapped layers, ascending; none: the ring keeps the final streams
        tap_count: usize = 0,
        tap_readout: bool = false,
        absorb_rows: usize = 0, // Longest kept-row draft pass (0: a window); the ring adds a window.
        expert_identity: ?[32]u8 = null,
        failed: std.atomic.Value(bool) = .init(false),
        pub fn open(a: std.mem.Allocator, io: std.Io, dir: []const u8, b: *B, o: admission.Options, p: *cfg.Problem, loader: anytype) !*Self {
            // A supplied backend may not transfer pending work into a new engine's cold teardown path.
            try b.drain();
            const fitq_marked = G.kind == .cuda and try @import("cuda_fitq_reader.zig").marked(io, dir);
            const e = try a.create(Self);
            e.* = .{ .a = a, .backend = b, .o = o };
            errdefer {
                e.drop();
                a.destroy(e);
            }
            const path = try std.fs.path.join(a, &.{ dir, "config.json" });
            defer a.free(path);
            e.config_text = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20));
            e.stage = .text;
            if (o.config_digest) |expected| {
                var actual: [32]u8 = undefined;
                std.crypto.hash.sha2.Sha256.hash(e.config_text, &actual, .{});
                if (!std.mem.eql(u8, &expected, &actual)) return p.reject("config.json changed during admission");
            }
            e.c = try cfg.parse(a, e.config_text, p);
            e.stage = .config;
            const split_gdn = try frame_rotation.resolveEngine(G, o.frame_rotation, p);
            e.o.frame_rotation_metrics = try frame_rotation.resolveMetrics(G, o.frame_rotation, o.frame_rotation_metrics, p);
            _ = try admission.check(&e.c, G.kind, p);
            try admission.checkBackendExl3(G.kind, b, &e.c, p);
            if (o.loops) |req| if (req < 1 or req > @import("loop4hc_config.zig").max_trained_passes_limit) return p.reject("--loops must be 1 through 4");
            var discovered = try loop_w.discover(a, io, dir, e.c.root);
            defer if (discovered) |*d| d.deinit(a);
            const bundle_passes: ?usize = if (discovered == null) blk: {
                if (e.c.root.get("loop4hc")) |val| if (val != .null) {
                    const b_adp = try @import("loop4hc_config.zig").parseBundleBlock(val);
                    break :blk b_adp.default_passes;
                };
                break :blk null;
            } else null;
            const want_passes: usize = if (discovered) |d|
                (if (o.loops) |req| @as(usize, req) else d.adapter.default_passes)
            else
                (if (o.loops) |req| @as(usize, req) else (bundle_passes orelse 1));
            if (want_passes > 1 and discovered == null) return p.reject("loop4hc sidecar missing");
            const LoopPlan = struct {
                adapter: @import("loop4hc_config.zig").Adapter,
                schedule: @import("loop4hc_config.zig").Schedule,
                layout: @import("state_layout.zig").Layout,
                num_passes: usize,
                weight_bytes: usize,
                scratch_bytes: usize,
            };
            const loop_plan: ?LoopPlan = if (want_passes > 1) blk: {
                if (comptime !@hasDecl(G, "loadLoop4Hc")) return p.reject("loop4hc requires Metal in this slice");
                const adp = discovered.?.adapter;
                const num_passes = @import("loop4hc_config.zig").passes(adp, want_passes) catch return p.reject("--loops");
                if (adp.num_hidden_layers != e.c.layers or adp.hidden_size != e.c.hidden or adp.hc_count != e.c.streams) return p.reject("loop4hc geometry mismatch");
                if (adp.query_dim == 0 or adp.query_dim > metal_loop.max_query_dim or
                    adp.entry_rank == 0 or adp.entry_rank > metal_loop.max_rank or
                    adp.mixer_rank == 0 or adp.mixer_rank > metal_loop.max_rank)
                {
                    return p.reject("loop4hc kernel rank/query_dim limit");
                }
                if (o.capacity == 0 or o.capacity > e.c.context or o.capacity > std.math.maxInt(i32)) return p.reject("--context");
                const schedule = try @import("loop4hc_config.zig").buildSchedule(adp, num_passes);
                const layout = try @import("state_layout.zig").Layout.ofSchedule(&e.c, &schedule, o.capacity);
                const w_bytes = try loop_w.deviceBytes(adp, num_passes);
                const s_bytes = try @import("loop4hc_forward.zig").scratchBytes(&e.c, adp, num_passes, try admission.maxBatchRows(o));
                break :blk .{ .adapter = adp, .schedule = schedule, .layout = layout, .num_passes = num_passes, .weight_bytes = w_bytes, .scratch_bytes = s_bytes };
            } else null;
            try @import("frame_rotation.zig").rejectLoopSchedule(split_gdn, want_passes, p);
            var hc_plan = try cascade_fwd.planOpen(G, a, io, dir, &e.c, o, want_passes, p);
            defer if (hc_plan) |*hp| hp.deinit(a);
            try @import("frame_rotation.zig").rejectHcCascade(split_gdn, hc_plan != null, p);
            const use_utq = e.c.quant.mode == .utq;
            const use_exl3 = e.c.quant.mode == .exl3;
            const use_tfp6 = if (@hasDecl(G, "usesTfp6")) !fitq_marked and !use_exl3 and !use_utq and e.c.experts > 0 and G.usesTfp6(a, io, dir) else false;
            // A named packed shard must fail before opening the dense checkpoint.
            const packed_expert_bytes: ?usize = if (use_utq) try @import("utq_serve.zig").openBytes(G, a, io, dir, &e.c, try admission.maxBatchRows(o), fitq_marked, p) else if (use_tfp6) blk: {
                if (!@hasDecl(G, "tfp6Bytes")) return error.Qwen4RoutedLayer;
                break :blk try G.tfp6Bytes(b, a, io, dir, &e.c, try admission.maxBatchRows(o), p);
            } else null;
            e.reader = if (@hasDecl(G, "openReader") and (fitq_marked or !o.unmapped)) try G.openReader(a, io, dir, &e.c, if (use_tfp6) .tfp6 else .safetensors, p) else try @import("reader.zig").Reader.openMaps(a, io, dir, &e.c, if (use_tfp6) .tfp6 else .safetensors, o.unmapped or try @import("reader.zig").Reader.lazyMaps(), p);
            e.stage = .reader;
            const use_fitq = e.reader.checkpoint.fitq != null;
            if (o.embedding_residency != .auto and G.kind != .cuda) return p.reject("--embedding-residency: explicit Qwen4 placement requires CUDA");
            if (comptime (G.kind == .metal and @hasDecl(G, "has_ane") and G.has_ane)) {
                e.o.ane_columns = try @import("ane_policy.zig").modelColumns((@import("sys").environment.Process{}).get("TF_ANE_COLUMNS"), e.c.intermediate, e.c.experts);
            }
            const placement = try Placed.measureFor(a, &e.reader, &e.c, o.embedding_residency, p);
            const bytes = placement.device;
            // EXLR8 routed experts come only through the core interface, after every other tensor is admitted.
            const exlr8 = !use_fitq and !use_exl3 and packed_expert_bytes == null and e.c.experts > 0 and @import("exlr8_release.zig").is(io, dir);
            var units: ?@import("exlr8_experts.zig").Source = if (exlr8) try @import("exlr8_experts.zig").open(a, io, dir, o.variant, &e.c, p) else null;
            defer if (units) |*s| s.deinit();
            if (units) |s| e.expert_identity = s.identity;
            if (o.variant != null and !exlr8) return p.reject("--variant requires a Qwen4 EXLR8 release folder");
            const use_safetensors_moe = !use_exl3 and packed_expert_bytes == null and units == null and (if (@hasDecl(G, "usesSafetensorsMoe")) G.usesSafetensorsMoe(&e.reader, &e.c) else false);
            const use_bf16_moe = !use_exl3 and packed_expert_bytes == null and units == null and !use_safetensors_moe and (if (@hasDecl(G, "usesBf16Moe")) G.usesBf16Moe(&e.reader, &e.c) else false);
            const effective_cache_bytes: u64 = if (use_exl3) (if (!use_fitq) try @import("metal_exl3_lru.zig").resolveCacheBytes(&e.c, G.kind, bytes, o, placement.embedding, p) else 0) else if (@hasDecl(G, "expertPoolLimit")) try G.expertPoolLimit(&e.reader, &e.c, io, dir, use_fitq or packed_expert_bytes != null or units != null, hc_plan != null, bytes, b.longestBuffer(), o, placement.embedding, p) else 0;
            if (!use_exl3 and effective_cache_bytes > 0 and @hasDecl(@TypeOf(loader), "checkExpertPool")) try loader.checkExpertPool(b, p);
            const expert_bytes = if (use_fitq and @hasDecl(G, "fitqBytes")) try G.fitqBytes(b, a, &e.reader, &e.c, try admission.maxBatchRows(o), p) else if (use_exl3) blk: {
                const max_rows = try admission.maxBatchRows(o);
                if (effective_cache_bytes > 0 and @hasDecl(G, "exl3BytesBudgeted")) break :blk try G.exl3BytesBudgeted(&e.reader, &e.c, max_rows, effective_cache_bytes);
                break :blk if (@hasDecl(G, "exl3Bytes")) try G.exl3Bytes(&e.reader, &e.c, max_rows) else return error.Qwen4RoutedLayer;
            } else packed_expert_bytes orelse if (units) |s| s.bytes else if (effective_cache_bytes > 0) (if (comptime @hasDecl(G, "expertPoolBytes")) try G.expertPoolBytes(&e.c, try admission.maxBatchRows(o), effective_cache_bytes, p) else unreachable) else if (use_safetensors_moe) blk: {
                if (!@hasDecl(G, "safetensorsMoeBytes")) return error.Qwen4RoutedLayer;
                break :blk try G.safetensorsMoeBytes(&e.reader, &e.c, try admission.maxBatchRows(o), p);
            } else if (use_bf16_moe) blk: {
                if (!@hasDecl(G, "bf16MoeBytes")) return error.Qwen4RoutedLayer;
                break :blk try G.bf16MoeBytes(&e.reader, &e.c, p);
            } else try @import("moe_quant.zig").residentBytes(G, a, io, dir, &e.c, o, p);
            const total = try std.math.add(usize, bytes, expert_bytes);
            var placed_options = e.o;
            placed_options.embedding = placement.embedding;
            var standard_layout = try frame_rotation.layoutFor(&e.c, e.o.capacity, split_gdn, e.o.window, if (loop_plan) |lp| lp.layout else null);
            const mapped = if (G.kind == .metal and o.mapped != null) try @import("core").safetensors.mapped_tables.bytes(e.reader.header) else 0;
            if (loop_plan == null and hc_plan == null and G.kind == .metal and o.mapped != null and @import("mapped_admission.zig").room(o.mapped.?, mapped) < o.mapped.?.room) {
                const row_scratch = if (use_tfp6) @import("metal_tfq6.zig").scratchBytes(try admission.maxBatchRows(o)) else 0;
                const selection = try @import("mapped_admission.zig").select(&e.c, G.kind, .{ .fixed = total - row_scratch, .tfp6 = use_tfp6 }, placed_options, o.mapped.?, mapped, p);
                e.o = selection.options;
                e.plan = selection.plan;
                e.mapped_selection = selection;
                standard_layout = try frame_rotation.layoutFor(&e.c, e.o.capacity, split_gdn, e.o.window, if (loop_plan) |lp| lp.layout else null);
            } else e.plan = if (loop_plan) |lp|
                try admission.Plan.makeWithLayout(&e.c, G.kind, try std.math.add(u64, total, lp.weight_bytes), lp.layout, lp.scratch_bytes, placed_options, p)
            else if (hc_plan) |hp|
                try cascade_fwd.makePlan(&e.c, G.kind, total, hp, standard_layout, placed_options, p)
            else if (split_gdn and @hasDecl(G, "planForRotation"))
                try G.planForRotation(b, &e.c, total, standard_layout, placed_options, p)
            else if (split_gdn)
                try admission.Plan.makeWithRotation(&e.c, G.kind, total, standard_layout, e.o.window, 0, placed_options, p)
            else if (@hasDecl(G, "planFor"))
                try G.planFor(b, &e.c, total, placed_options, p)
            else blk: {
                break :blk admission.Plan.makeWithLayout(&e.c, G.kind, total, standard_layout, 0, placed_options, p) catch |err| inner: {
                    if (err == error.Qwen4PathDoesNotFit and placed_options.ane_columns != 0) {
                        std.log.warn("qwen4: the ANE share does not fit the device budget; prompts run on the GPU alone", .{});
                        e.o.ane_columns = 0;
                        placed_options.ane_columns = 0;
                        break :inner try admission.Plan.makeWithLayout(&e.c, G.kind, total, standard_layout, 0, placed_options, p);
                    }
                    return err;
                };
            };
            e.weights = Placed.openFor(a, b, &e.reader, &e.c, e.plan.weights, o.embedding_residency, p) catch |err| {
                if (o.embedding_residency != .auto) @import("input_embedding.zig").refusal(p, placement.embedding, e.plan.device, o.budget, o.pinned_budget);
                return err;
            };
            e.stage = .weights;
            e.model = try Model.init(a, &e.weights, p);
            e.stage = .model;
            if (G.kind == .cuda and !use_fitq and !use_exl3 and !use_utq and !use_safetensors_moe) @import("load_cache.zig").release(&e.reader.checkpoint, &e.model);
            // Lazy maps: the placed model holds copies alone, so nothing mapped so far is still read.
            if (e.reader.lazy) e.reader.checkpoint.unmapLazy(0);
            e.gpu = try loader.load(a, b, &e.c, p);
            e.stage = .gpu;
            if (use_fitq and @hasDecl(G, "loadFitq")) try e.gpu.loadFitq(a, &e.reader, e.plan.rows, p) else if (use_utq) try @import("utq_serve.zig").loadGpu(&e.gpu, &e.reader.checkpoint, &e.model, a, io, dir, b, &e.c, e.plan.rows, p) else if (use_exl3) {
                if (effective_cache_bytes > 0 and @hasDecl(G, "loadExl3Budgeted")) try e.gpu.loadExl3Budgeted(a, &e.reader, &e.weights.matrices, e.plan.rows, effective_cache_bytes, p) else if (@hasDecl(G, "loadExl3")) try e.gpu.loadExl3(a, &e.reader, &e.weights.matrices, e.plan.rows, p) else return error.Qwen4RoutedLayer;
                @import("load_cache.zig").release(&e.reader.checkpoint, &e.model);
            } else if (e.c.experts > 0) {
                if (effective_cache_bytes > 0) (if (comptime @hasDecl(G, "loadExpertPool")) try e.gpu.loadExpertPool(a, &e.reader, e.plan.rows, effective_cache_bytes, p) else unreachable) else if (use_tfp6) {
                    if (!@hasDecl(G, "loadTfp6")) return error.Qwen4RoutedLayer;
                    try e.gpu.loadTfp6(a, io, dir, e.plan.rows, @intCast(e.plan.weights - bytes), p);
                } else if (units) |*s| {
                    if (!@hasDecl(G, "loadExlr8")) return error.Qwen4RoutedLayer;
                    try e.gpu.loadExlr8(a, s);
                } else if (use_safetensors_moe) {
                    if (!@hasDecl(G, "loadSafetensorsMoe")) return error.Qwen4RoutedLayer;
                    try e.gpu.loadSafetensorsMoe(a, &e.reader, e.plan.rows, o.decision_only, p);
                    if (G.kind == .cuda) @import("load_cache.zig").release(&e.reader.checkpoint, &e.model);
                } else if (use_bf16_moe) {
                    if (!@hasDecl(G, "loadBf16Moe")) return error.Qwen4RoutedLayer;
                    try e.gpu.loadBf16Moe(a, &e.reader, p);
                } else if (@hasDecl(G, "loadExperts")) {
                    try e.gpu.loadExperts(a, io, dir, e.plan.rows, p);
                } else return error.Qwen4RoutedLayer;
            }
            if (G.kind == .cuda and e.c.quant.mode == .fp8_block and o.prefill_window != 0) {
                if (comptime @hasDecl(G, "loadPrompt")) try e.gpu.loadPrompt();
                try cuda_prefill.require(&e.gpu, use_safetensors_moe, p);
            }
            if (loop_plan) |lp| {
                if (comptime !@hasDecl(G, "loadLoop4Hc")) unreachable;
                try e.gpu.loadLoop4Hc(a);
                const lw = try LoopWeights.load(a, io, b, discovered.?.safetensors_path, lp.adapter, lp.num_passes);
                e.loop4hc = .{ .adapter = lp.adapter, .schedule = lp.schedule, .weights = lw };
            }
            if (hc_plan) |hp| e.hc_cascade = try cascade_fwd.loadRuntime(G, a, io, &e.gpu, b, hp);
            if (comptime (G.kind == .metal and @hasDecl(G, "has_ane") and G.has_ane)) {
                if (e.o.ane_columns != 0) {
                    e.gpu.loadShare(e.a, &e.reader, e.o.ane_columns) catch |err|
                        std.log.warn("qwen4: the Neural Engine prompt share did not load ({s}); prompts run on the GPU alone", .{@errorName(err)});
                    if (e.gpu.share != null)
                        std.log.info("qwen4: the Neural Engine runs each prompt layer's first {d} gate/up rows", .{e.o.ane_columns});
                }
            }
            // The budget allows allocation rounding to the backend's word (Vulkan: 4 bytes).
            e.scratch = try Scratch.open(b, e.plan.scratch, std.mem.alignForward(u64, e.plan.scratch, 16));
            e.stage = .scratch;
            try frame_rotation.openSlots(e, standard_layout, split_gdn);
            return e;
        }
        fn atLeast(e: *const Self, stage: Stage) bool {
            return @backingInt(e.stage) >= @backingInt(stage);
        }
        /// Cold construction queues no inference; normal teardown proves completion before entering here.
        fn drop(e: *Self) void {
            if (e.stage == .slots) {
                for (e.slots[0..e.created]) |*slot| {
                    @import("idle_buffers.zig").dropSlot(e, slot);
                }
                e.a.free(e.slots);
            }
            if (e.atLeast(.scratch)) e.scratch.releaseDrained();
            if (e.hc_cascade) |*rt| rt.deinitDrained(e.backend);
            if (e.loop4hc) |*rt| rt.weights.deinitDrained(e.backend);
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
            frame_rotation.reportMetrics(State_.RotationMetrics, e.slots[0..e.created], e.o.frame_rotation_metrics);
            const a = e.a;
            e.drop();
            a.destroy(e);
        }
        pub fn pendingDeviceReservation(e: *const Self) !u64 {
            const state = try frame_rotation.pendingDeviceReservation(e.slots[0..e.created]);
            const projection = if (comptime @hasDecl(G, "pendingProjectionReservation")) e.gpu.pendingProjectionReservation() else 0;
            return std.math.add(u64, state, projection);
        }
        pub fn lease(e: *Self) !*Slot {
            if (!e.healthy()) return error.Qwen4EngineFailed;
            for (e.slots) |*slot| if (!slot.leased) {
                try @import("idle_buffers.zig").restore(e, slot);
                slot.leased = true;
                slot.has_logits = false;
                slot.rows_end = 0;
                slot.phase.reset();
                slot.state.reset() catch |err| {
                    e.fail();
                    return err;
                };
                return slot;
            };
            return error.Qwen4NoStreamSlot;
        }
        pub fn reclaimIdle(e: *Self, slots: bool) !void {
            try @import("idle_buffers.zig").reclaim(e, slots);
        }
        pub const slotOf = own;
        fn own(e: *Self, state: *State) !*Slot {
            if (e.slots.len == 0) return error.Qwen4ForeignStream;
            const state_addr = @intFromPtr(state);
            const base = @intFromPtr(e.slots.ptr) + @offsetOf(Slot, "state");
            if (state_addr < base) return error.Qwen4ForeignStream;
            const diff = state_addr - base;
            if (diff % @sizeOf(Slot) != 0) return error.Qwen4ForeignStream;
            const idx = diff / @sizeOf(Slot);
            if (idx >= e.slots.len or !e.slots[idx].leased) return error.Qwen4ForeignStream;
            return &e.slots[idx];
        }
        pub fn loopPromptSplit(e: *const Self) bool {
            return if (e.loop4hc) |rt| rt.adapter.prompt_split else false;
        }
        pub fn loopModeKey(e: *const Self, h: *std.crypto.hash.sha2.Sha256) void {
            const rt = e.loop4hc orelse return;
            h.update("loop4hc-v3.0\x00");
            const passes_u32: u32 = @intCast(rt.schedule.num_passes);
            h.update(std.mem.asBytes(&passes_u32));
            const ps: u8 = @intFromBool(rt.adapter.prompt_split);
            h.update(&.{ps});
            const omega_bits: u32 = @bitCast(rt.adapter.loop_cd_omega);
            h.update(std.mem.asBytes(&omega_bits));
            h.update(&rt.weights.digest);
        }
        /// The callback queues draws of all verification rows before scratch can serve another shared round.
        pub fn forward(e: *Self, items: []const Segment, after: anytype, p: *cfg.Problem) !void {
            return e.forwardRows(items, .all, after, p);
        }
        pub fn forwardMode(e: *Self, items: []const Segment, apply_bridges: bool, after: anytype, p: *cfg.Problem) !void {
            return e.forwardRowsMode(items, .all, apply_bridges, after, p);
        }
        /// A selected head window changes no layer rows; callbacks receive only the explicitly requested logits.
        pub fn forwardRows(e: *Self, items: []const Segment, selection: @import("arena.zig").HeadRows, after: anytype, p: *cfg.Problem) !void {
            return e.forwardRowsMode(items, selection, true, after, p);
        }
        pub fn forwardRowsMode(e: *Self, items: []const Segment, selection: @import("arena.zig").HeadRows, apply_bridges: bool, after: anytype, p: *cfg.Problem) !void {
            return e.forwardRowsFull(items, selection, apply_bridges, false, false, after, p);
        }
        pub fn forwardRowsPrefill(e: *Self, items: []const Segment, selection: @import("arena.zig").HeadRows, apply_bridges: bool, skip_taps: bool, after: anytype, p: *cfg.Problem) !void {
            return e.forwardRowsFull(items, selection, apply_bridges, true, skip_taps, after, p);
        }
        fn forwardRowsFull(e: *Self, items: []const Segment, selection: @import("arena.zig").HeadRows, apply_bridges: bool, is_prefill: bool, skip_taps: bool, after: anytype, p: *cfg.Problem) !void {
            if (!e.healthy()) return error.Qwen4EngineFailed;
            try frame_rotation.rejectTrace(G, e, items);
            if (comptime G.kind == .cuda and @hasDecl(G, "has_decode_graph") and G.has_decode_graph) {
                if (try @import("cuda_decode_graph.zig").tryForwardVerify(e, items, selection, is_prefill, skip_taps, after, p)) return;
            }
            const cuda_prompt = G.kind == .cuda and try cuda_prefill.lastOnly(e, items, selection, is_prefill, p);
            const last_only = cuda_prompt or (selection == .none or selection == .last) and items.len == 1 and @import("prompt_rows.zig").lastOnly(e, is_prefill);
            var batch: Batch = .{ .items = items, .last_only = last_only, .in_place = G.kind == .cuda };
            const count = try batch.count();
            if (count > e.plan.rows) return error.Qwen4BatchRows;
            const head_rows = try selection.range(count);
            if (e.trace != null and (head_rows.start != 0 or head_rows.count != count)) return error.Qwen4HeadTraceRequiresAll;
            for (items) |item| {
                _ = try e.own(item.state);
                try item.state.canBeginCommitMode(item.tokens.len, last_only, item.commit_mode);
                for (item.tokens) |token| if (token >= e.c.vocab) return error.TokenOutOfRange;
            }
            var local: @import("verifier_plan.zig").Plan = .{};
            const verifier = if (@hasField(G, "verifier_plan")) &e.gpu.verifier_plan else &local;
            const tokens = try @import("ple_prefill.zig").gather(&e.gpu, verifier, e.a, items, count);
            defer @import("ple_prefill.zig").release(&e.gpu, verifier, e.a, tokens);
            const geometry = try verifier.geometry(&e.c);
            const profile = e.profiled(count);
            e.gpu.begin() catch |err| {
                e.fail();
                return err;
            };
            errdefer {
                if (profile) |q| q.drop();
                e.fail();
                batch.poison();
                for (items) |item| item.state.clearBase();
                e.gpu.discard();
            }
            try e.scratch.rewind(0);
            const early = @import("cuda_prompt_rows.zig").begin(e, items, tokens, cuda_prompt, p);
            defer @import("cuda_prompt_rows.zig").end(early);
            try batch.begin();
            var patches: [64]@import("gpu_ops.zig").Ops(G).EmbedPatch = undefined;
            var patch_count: usize = 0;
            var patch_off: usize = 0;
            for (items) |item| {
                if (item.state.visionValue()) |vis| {
                    const p0 = item.state.base_pos;
                    const n = item.tokens.len;
                    for (vis.spans) |sp| {
                        const lo = @max(p0, sp.at);
                        const hi = @min(p0 + n, @as(usize, sp.at) + sp.n);
                        if (lo < hi) {
                            if (patch_count >= patches.len) return error.Qwen4BatchRows;
                            patches[patch_count] = .{ .dst_row = patch_off + (lo - p0), .src = vis.rows, .src_row = sp.row + (lo - sp.at), .count = hi - lo };
                            patch_count += 1;
                        }
                    }
                }
                patch_off += item.tokens.len;
            }
            var ops: @import("gpu_ops.zig").Ops(G) = .{ .gpu = &e.gpu, .model = &e.model, .scratch = &e.scratch, .host = e.a, .problem = p, .share_min_rows = e.o.streams, .trace = e.trace, .profile = profile, .head_rows = selection, .need_final_hidden = if (@TypeOf(after) == NoDraw) after.decision_rows != null else true, .embed_patches = patches[0..patch_count] };
            cuda_prefill.activate(&e.gpu, last_only, cuda_prompt);
            defer cuda_prefill.activate(&e.gpu, false, false);
            var keeper: Keeper = .{ .e = e, .items = items };
            if (!skip_taps) keeper.attach(&ops);
            const logits = if (e.loop4hc) |*rt| blk: {
                if (comptime !@hasDecl(G, "loop4hcWorkspaceEntry")) unreachable;
                break :blk try @import("loop4hc_forward.zig").forward(&ops, rt, &batch, tokens, apply_bridges);
            } else if (e.hc_cascade) |*rt|
                try cascade_fwd.dispatch(&ops, e, rt, geometry, &batch, tokens, items, is_prefill)
            else
                try graph.forward(&ops, geometry, &batch, tokens);
            if (e.features and !skip_taps) {
                if (e.tap_count == 0) try keeper.keepPlane(ops.hidden orelse return error.Qwen4ResidualMissing, 0, e.c.wide() * 2);
                for (items) |item| (try e.own(item.state)).rows_end = item.state.base_pos + item.tokens.len;
            }
            try ops.at(.draw);
            var off: usize = 0;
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
            if (comptime (G.kind == .metal and @hasDecl(G, "has_ane") and G.has_ane)) try e.gpu.shareDrain();
            off = 0;
            for (items) |item| {
                const row = off + item.tokens.len - 1;
                (try e.own(item.state)).has_logits = row >= head_rows.start and row - head_rows.start < head_rows.count;
                off += item.tokens.len;
            }
        }
        /// TF_QWEN4_PROFILE times one-row decode forwards on backends that can split command buffers.
        fn profiled(e: *Self, rows: usize) ?*@import("profile.zig").Profile {
            if (comptime !@hasDecl(G, "profileCut")) return null;
            if (rows != 1) return null;
            return if (e.gpu.profile) |*q| q else null;
        }
        /// Kept positions per stream: the final residual before readout, or each tapped layer's output.
        pub fn featureRows(e: *const Self) usize {
            return ringRows(@max(e.o.window, admission.prefillWindow(e.o)), e.absorb_rows);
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
        /// Bytes per position across the planes, including the optional normalized readout.
        pub fn featureRowBytes(e: *const Self) usize {
            const wide = if (e.tap_count == 0 or e.tap_readout) e.c.wide() * 2 else 0;
            return tapRowBytes(e.tap_count, e.c.hidden) + wide;
        }
        /// A drafter reads kept rows from here on (taps: ascending layers, a plane of `featureRows()` rows each).
        pub fn keepFeatures(e: *Self, taps: []const u32) !void {
            return e.keepFeatureSet(taps, false);
        }
        /// A readout plane follows the layer planes and contains all normalized streams before the final mix.
        pub fn keepFeatureSet(e: *Self, taps: []const u32, readout: bool) !void {
            if (taps.len > e.taps.len or (readout and taps.len == 0)) return error.Qwen4FeatureTaps;
            for (taps, 0..) |layer, i| if (layer >= e.c.layers or (i > 0 and layer <= taps[i - 1])) return error.Qwen4FeatureTaps;
            if (comptime G.kind == .metal) if (readout) return error.Qwen4MetalReadoutUnsupported;
            // A partially allocated set can resume only with its original plane strides.
            if (e.features or (e.slots.len > 0 and e.slots[0].rows != null)) {
                if (readout != e.tap_readout or !std.mem.eql(u32, e.tapLayers(), taps)) return error.Qwen4FeatureTaps;
                if (e.features) return;
            }
            e.tap_readout = readout;
            @memcpy(e.taps[0..taps.len], taps);
            e.tap_count = taps.len;
            const bytes = try std.math.mul(usize, e.featureRows(), e.featureRowBytes());
            for (e.slots) |*slot| if (slot.rows == null) {
                slot.rows = try e.backend.allocate(bytes);
            };
            e.features = true;
        }
        const Keeper = @import("draft_ring.zig").Keeper(Self);
        /// Gather a contiguous interval of normalized readout rows, including across the ring boundary.
        pub fn copyReadout(e: *Self, slot: *const Slot, start: usize, count: usize, to: B.Buffer, to_off: usize) !void {
            if (!e.tap_readout or count == 0) return error.Qwen4FeatureTaps;
            const at = try e.featureRow(slot, start);
            if (count > slot.rows_end - start) return error.Qwen4FeatureRows;
            const width = e.c.wide() * 2;
            const first = @min(count, e.featureRows() - at);
            const plane = Keeper.readoutOffset(e);
            try e.backend.copy(to, to_off, slot.rows.?, plane + at * width, first * width);
            if (count > first) try e.backend.copy(to, to_off + first * width, slot.rows.?, plane, (count - first) * width);
        }
        /// Gather mixed layer rows in position order. The optional readout is a separate copy.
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
            if (!e.features or slot.rows == null or pos >= slot.rows_end or slot.rows_end - pos > e.featureRows()) return error.Qwen4FeatureRows;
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
            try frame_rotation.rejectTrace(G, e, items);
            if (!e.canFusedArgmax()) return error.Qwen4FusedArgmaxUnavailable;
            var batch: Batch = .{ .items = items, .in_place = G.kind == .cuda };
            const count = try batch.count();
            if (count > e.plan.rows) return error.Qwen4BatchRows;
            for (items) |item| {
                _ = try e.own(item.state);
                try item.state.canBegin(item.tokens.len);
                for (item.tokens) |token| if (token >= e.c.vocab) return error.TokenOutOfRange;
            }
            var local: @import("verifier_plan.zig").Plan = .{};
            const verifier = if (@hasField(G, "verifier_plan")) &e.gpu.verifier_plan else &local;
            const tokens = try @import("ple_prefill.zig").gather(&e.gpu, verifier, e.a, items, count);
            defer @import("ple_prefill.zig").release(&e.gpu, verifier, e.a, tokens);
            if (e.hc_cascade) |*rt| try cascade_fwd.admitGreedy(e, rt, items, count);
            const geometry = try verifier.geometry(&e.c);
            e.gpu.begin() catch |err| {
                e.fail();
                return err;
            };
            errdefer {
                e.fail();
                batch.poison();
                for (items) |item| item.state.clearBase();
                e.gpu.discard();
            }
            try e.scratch.rewind(0);
            try batch.begin();
            var ops: @import("gpu_ops.zig").Ops(G) = .{ .gpu = &e.gpu, .model = &e.model, .scratch = &e.scratch, .host = e.a, .problem = p, .trace = null, .fused_argmax = .{ .out_buffer = out_buffer, .out_offset = out_offset } };
            var keeper: Keeper = .{ .e = e, .items = items };
            keeper.attach(&ops);
            _ = try graph.forward(&ops, geometry, &batch, tokens);
            if (e.features) {
                if (e.tap_count == 0) try keeper.keepPlane(ops.hidden orelse return error.Qwen4ResidualMissing, 0, e.c.wide() * 2);
                for (items) |item| (try e.own(item.state)).rows_end = item.state.base_pos + item.tokens.len;
            }
            try e.gpu.submit();
            for (items) |item| (try e.own(item.state)).has_logits = false;
        }
        pub fn keep(e: *Self, slot: *Slot, count: usize) !void {
            return frame_rotation.keep(G, e, slot, count);
        }
        /// Release keeps storage warm until the drained idle owner or teardown reclaims it.
        pub fn release(e: *Self, slot: *Slot) !void {
            _ = try e.own(&slot.state);
            if (slot.state.rows != 0) try e.keep(slot, 0);
            slot.state.setVision(null);
            slot.leased = false;
            slot.has_logits = false;
            slot.phase.reset();
        }
        pub const NoDraw = struct {
            decision_rows: ?*?Tensor = null,
            pub fn encode(draw: @This(), _: *G, rows: Tensor, _: []const Segment) !void {
                if (draw.decision_rows) |out| out.* = rows;
            }
        };
    };
}
