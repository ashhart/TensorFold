//! Dense graph operations on one Metal inference session; all layer arithmetic stays on the device.
const std = @import("std");
const cfg = @import("config.zig");
pub const clef_sources = @import("metal_clef_sources.zig");
pub const ClefVision = @import("metal_clef_vision.zig").Kernels;
const core = @import("core");
pub fn Gpu(comptime M: type) type {
    const B = @import("metal_storage.zig").Backend(M);
    const Model = @import("model.zig").Model(B);
    const Scratch = @import("arena.zig").Arena(B);
    const Tensor = Scratch.Tensor;
    const Routed = if (@hasDecl(core, "tfq5_store")) @import("metal_experts.zig").Experts(M, core.tfq5_metal, core.tfq5_store) else void;
    const packed_moe = @import("metal_tfq6.zig");
    const Tfp6 = if (@hasDecl(core, "tfq5_store") and @hasDecl(core, "tfq6_format")) packed_moe.Experts(M) else void;
    const Exlr8 = if (@hasDecl(M, "Pipeline")) @import("metal_exlr8.zig").Experts(M) else void;
    const Exl3 = if (@hasDecl(core, "exl3_projection")) @import("metal_exl3.zig").Weights(M, core.exl3_projection) else void;
    const Fitq2 = if (@hasDecl(M, "fitq2_plan")) @import("metal_fitq2.zig").Weights(M) else void;
    const Utq = if (@hasDecl(M, "Pipeline") and @hasDecl(core, "utq_metal")) @import("metal_utq_weights.zig").Weights(M, core.utq_metal, core.utq) else void;
    const utq_ops = @import("metal_utq_ops.zig");
    const utq_fused = @import("metal_utq_fused.zig");
    const bf16_moe = @import("metal_bf16_moe.zig");
    const Bf16Moe = if (@hasDecl(M, "Pipeline")) bf16_moe.Experts(M) else void;
    const Bf16 = if (@hasDecl(M, "Pipeline")) @import("metal_bf16.zig").Kernels(M) else void;
    const Q8 = if (@hasDecl(M, "Pipeline")) @import("metal_q8.zig").Cache(M) else void;
    const fast_ops = @import("metal_gpu_fast.zig");
    const Projection = core.weight_only_wide.Adapter(core.weight_only, M);
    const Activation = core.hc_activation_metal_adapter(core.hc_activation, M);
    const Pointwise = core.hc_pointwise_metal_adapter(core.hc_pointwise, M);
    const Hc = @import("metal_hc.zig").Kernels(M);
    const Gdn = @import("metal_gdn.zig").Kernels(M);
    const Attention = @import("metal_attention.zig").Kernels(M);
    const Ple = @import("metal_ple.zig").Kernels(M);
    const Loop4Hc = @import("metal_loop4hc.zig").Kernels(M);
    const LoopWeights = @import("loop4hc_weights.zig").DeviceWeights(B);
    const HcCascade = @import("metal_hc_cascade.zig").Kernels(M);
    return struct {
        const Self = @This();
        pub const has_clef = @hasDecl(M, "Pipeline") and @hasDecl(M, "CompileOptions") and @hasDecl(M, "built");
        const decision = @import("metal_clef.zig");
        const Clef = if (has_clef) decision.Kernels(M) else void;
        pub const decision_window = if (has_clef and decision.tiled) decision.tile_rows else 0;
        pub const decision_workspace = if (decision_window != 0) decision.tile_scratch + @import("metal_clef_record.zig").bytes(8192) else 0;
        fn loadBf16(g: *Self) !void {
            const b = g.backend;
            g.bf16 = try Bf16.load(b.device, true);
            const pn_rows = @min(@as(usize, 8192), g.c.context);
            if (b.device.buffer(pn_rows * g.c.wide() * 2, M.ResourceOptions.private)) |pn| {
                g.pre_normed = pn;
                g.pre_normed_rows = pn_rows;
            } else |_| {}
        }
        pub fn enableClef(g: *Self) !void {
            if (!has_clef or g.bf16_moe == null or g.q8 != null or g.loop4hc != null or g.hc_cascade != null)
                return error.Clef2MetalRequiresBf16;
            try @import("metal_clef.zig").check(g.c);
            // Match GB10 router and HC reductions independently of the queue.
            if (comptime Bf16 != void) {
                if (g.bf16 == null and g.backend.device.tensorUnits()) try g.loadBf16();
            }
            if (g.clef == null) g.clef = try Clef.load(g.backend.device);
            if (comptime has_clef and @hasDecl(Attention, "enableClef")) {
                if (g.attention) |*attention| try attention.enableClef();
            }
        }
        pub const Metal = M;
        pub const Storage = B;
        pub const ProjectionKernels = Projection;
        pub const hc_cascade_ops = @import("metal_gpu_hc_cascade.zig");
        pub const batch_ops = @import("metal_gpu_batch.zig");
        pub const kind: @import("native_admission.zig").Backend = .metal;
        /// Void when the core lacks the UTQ launchers; UTQ packs then refuse at open.
        pub const UtqWeights = Utq;
        pub const has_exl3 = Exl3 != void; // false if core lacks exl3_projection; EXL3 packs then refuse at open
        pub const projection_rows = 8192; // Bf16 handles arbitrary rows; weight_only slices at core.weight_only.max_rows
        /// Only the real Metal module answers `ane.available`; recording stubs keep the GPU-only path.
        pub const has_ane = @hasDecl(M, "ane_share") and @hasDecl(M.ane, "available");
        const SharePtr = if (has_ane) ?*M.ane_share.Share else ?*const struct {};
        const AnePipes = if (has_ane) ?struct { lib: M.Library, pack: M.Pipeline, merge: M.Pipeline } else ?struct {};
        clef: ?Clef = null,
        verifier_plan: @import("verifier_plan.zig").Plan = .{},
        experts: ?Routed = null,
        tfp6: ?Tfp6 = null,
        exlr8: ?Exlr8 = null,
        exl3: ?Exl3 = null,
        fitq2: ?Fitq2 = null,
        utq: ?Utq = null,
        bf16_moe: ?Bf16Moe = null,
        backend: *B,
        c: *const cfg.Config,
        rounding: core.hc_pointwise.Rounding,
        share: SharePtr = null,
        ane_pipes: AnePipes = null,
        projection: ?Projection.Kernels = null,
        /// TF_QWEN4_METAL_PROJECTION=scalar forces main's body; wide loads require small aligned batches.
        projection_body: core.weight_only_wide.Body = .wide,
        packed_wide: bool = false,
        packed_wide_logged: bool = false,
        bf16: ?Bf16 = null,
        q8: ?Q8 = null,
        int8_prefill: fast_ops.Int8Prefill(M) = .{},
        pre_normed: ?M.Buffer = null,
        pre_normed_rows: usize = 0,
        last_state_only: bool = false,
        activation: ?Activation.Kernels = null,
        pointwise: ?Pointwise.Kernels = null,
        hc: ?Hc = null,
        gdn: ?Gdn = null,
        attention: ?Attention = null,
        lexical: ?Ple = null,
        loop4hc: ?Loop4Hc = null,
        hc_cascade: ?HcCascade = null,
        /// TF_PLE_READAHEAD: advise the pages of a window's PLE rows before reading them (0 turns it off; default on).
        ple_readahead: bool = true,
        rope: ?M.Buffer = null,
        trace: ?@import("node_trace.zig").Sink(B) = null,
        profile: ?@import("profile.zig").Profile = null,
        fn isMetal4(b: *const B) bool {
            const has_m4 = comptime @hasDecl(M, "Queue") and @hasDecl(M.Queue, "isMetal4") and @hasDecl(M, "Device") and @hasDecl(M.Device, "tensorUnits");
            return if (has_m4) b.metal4_kernels and b.device.tensorUnits() else false;
        }
        pub fn supportsLastStateOnly(g: *const Self) bool {
            if (g.gdn) |*k| return k.supportsLastOnly();
            return true;
        }
        pub fn load(a: std.mem.Allocator, b: *B, c: *const cfg.Config, p: *cfg.Problem, rounding: core.hc_pointwise.Rounding) !Self {
            _ = b.commands orelse return error.Qwen4CommandSessionMissing;
            const g = try @import("native_admission.zig").check(c, .metal, p);
            var out: Self = .{ .backend = b, .c = c, .rounding = rounding };
            errdefer out.drop();
            const metal4 = isMetal4(b);
            const body = @embedFile("../../../kernels/metal/core/weight_only.h");
            const hc_body = @embedFile("../../../kernels/metal/core/hc_activation.h");
            const wo_policy = try Projection.readPolicy();
            const projection_main = (@embedFile("../../../kernels/metal/core/weight_only.metal") ++ @embedFile("../../../kernels/metal/core/weight_only_fast_math.metal") ++ @embedFile("../../../kernels/metal/core/weight_only_fast.metal") ++ @embedFile("../../../kernels/metal/core/weight_only_argmax.metal"));
            const projection_wo = @embedFile("../../../kernels/metal/core/weight_only_gemv.metal") ++ @embedFile("../../../kernels/metal/core/weight_only_sg.metal") ++ @embedFile("../../../kernels/metal/core/weight_only_gemv4.metal") ++ @embedFile("../../../kernels/metal/core/weight_only_sg4.metal");
            const projection_text = try Projection.scalarSource(a, body, if (wo_policy.any()) projection_main ++ projection_wo else projection_main, false);
            defer a.free(projection_text);
            const wide_text = try Projection.source(a, body, @embedFile("../../../kernels/metal/core/weight_only_wide.h"), @embedFile("../../../kernels/metal/core/weight_only_wide.metal"), false);
            defer a.free(wide_text);
            out.projection = try Projection.Kernels.loadPolicy(b.device, projection_text, wide_text, false, wo_policy);
            if (comptime @hasDecl(M.Device, "tensorUnits")) {
                out.packed_wide = try @import("sys").environment.read(bool, "TF_QWEN4_METAL_PACKED_WIDE", false) and !b.device.tensorUnits();
            }
            if (comptime Bf16 != void) if (metal4) try out.loadBf16();
            const activation_text = try Activation.source(a, body, hc_body, @embedFile("../../../kernels/metal/core/hc_activation.metal"), false);
            defer a.free(activation_text);
            out.activation = try Activation.Kernels.load(b.device, activation_text, false);
            const pointwise_text = try Pointwise.source(a, body, hc_body, @embedFile("../../../kernels/metal/core/hc_pointwise.metal"), false);
            defer a.free(pointwise_text);
            out.pointwise = try Pointwise.Kernels.load(b.device, pointwise_text, false);
            out.hc = try Hc.load(a, b.device, .{ .hidden = c.hidden, .streams = c.streams });
            var linear = false;
            var has_indexed = false;
            for (c.kinds[0..c.layers]) |layer_kind| {
                linear = linear or layer_kind == .linear_attention;
                has_indexed = has_indexed or layer_kind == .indexed_attention;
            }
            if (linear) {
                const text = try @import("../flashnext/hybrid_sources.zig").Gdn.metal(a, @embedFile("../../../kernels/metal/decode/fn_gdn.metal"), @embedFile("../../../kernels/metal/flashnext/q4_gdn_step_af87f500308a9afb.metal"), c.key_heads, c.value_heads, c.gate == .sigmoid);
                defer a.free(text);
                out.gdn = try Gdn.loadMetal4(b.device, text, c.key_heads, c.value_heads, if (c.gate == .silu) .silu else .sigmoid, metal4);
            }
            if (has_indexed) {
                out.attention = try Attention.loadMetal4(a, b.device, g, metal4);
                const table = try a.alloc(f32, 3 + c.rotary / 2);
                defer a.free(table);
                try @import("rotary_table.zig").fill(c.theta, c.rotary, table);
                out.rope = try b.upload(std.mem.sliceAsBytes(table));
            }
            if (c.ple_count > 0) out.lexical = try Ple.load(a, b.device, c);
            try @import("prefill_invariant.zig").apply(&out);
            return out;
        }
        pub fn loadExperts(g: *Self, a: std.mem.Allocator, io: std.Io, dir: []const u8, rows: usize, p: *cfg.Problem) !void {
            if (Routed == void) return error.Qwen4RoutedLayer;
            g.experts = try Routed.load(a, io, dir, g, rows, p);
        }
        pub fn loadExlr8(g: *Self, a: std.mem.Allocator, source: *const @import("exlr8_experts.zig").Source) !void {
            if (Exlr8 == void) return error.Qwen4RoutedLayer;
            g.exlr8 = try Exlr8.load(a, g, source);
        }
        pub fn openReader(a: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const cfg.Config, shared: @import("weights.zig").SharedExpert, p: *cfg.Problem) !@import("reader.zig").Reader {
            if (try core.checkpoint.fitq_model.format.v2.isDir(io, dir)) {
                if (Fitq2 == void) return error.MissingFitq;
                return @import("metal_fitq2.zig").openReader(a, io, dir, c, p);
            }
            return @import("reader.zig").Reader.openLayout(a, io, dir, c, shared, p);
        }
        pub fn fitqBytes(_: *B, a: std.mem.Allocator, reader: *@import("reader.zig").Reader, c: *const cfg.Config, rows: usize, _: *cfg.Problem) !usize {
            if (Fitq2 == void) return error.MissingFitq;
            return Fitq2.bytes(a, reader, c, rows);
        }
        pub fn loadFitq(g: *Self, a: std.mem.Allocator, reader: *@import("reader.zig").Reader, rows: usize, p: *cfg.Problem) !void {
            if (Fitq2 == void) return error.MissingFitq;
            g.fitq2 = try Fitq2.load(a, reader, g, rows, p);
        }
        pub fn exl3Bytes(reader: *@import("reader.zig").Reader, c: *const cfg.Config, rows: usize) !usize {
            return exl3BytesBudgeted(reader, c, rows, 0);
        }
        pub fn exl3BytesBudgeted(reader: *@import("reader.zig").Reader, c: *const cfg.Config, rows: usize, cache_bytes: u64) !usize {
            return if (Exl3 == void) error.Qwen4RoutedLayer else Exl3.bytesBudgeted(reader, c, rows, cache_bytes);
        }
        pub fn loadExl3(g: *Self, a: std.mem.Allocator, reader: *@import("reader.zig").Reader, m: anytype, rows: usize, p: *cfg.Problem) !void {
            return g.loadExl3Budgeted(a, reader, m, rows, 0, p);
        }
        pub fn loadExl3Budgeted(g: *Self, a: std.mem.Allocator, reader: *@import("reader.zig").Reader, _: anytype, rows: usize, cache_bytes: u64, p: *cfg.Problem) !void {
            g.exl3 = if (Exl3 == void) return error.Qwen4RoutedLayer else try Exl3.loadBudgeted(a, reader, g, rows, cache_bytes, p);
        }
        pub fn exl3Stats(g: *const Self) @import("metal_exl3_lru.zig").LruStats {
            return if (Exl3 != void) (if (g.exl3) |*v| v.stats() else .{}) else .{};
        }
        pub fn isStreamingExl3(g: *const Self) bool {
            return if (Exl3 != void) (if (g.exl3) |*v| v.isStreaming() else false) else false;
        }
        pub fn suspendExl3Lru(g: *Self) !void {
            if (Exl3 == void) return;
            const v = if (g.exl3) |*x| x else return;
            if (!v.isStreaming()) return;
            try g.backend.drain();
            try v.suspendCache(g.backend);
        }
        pub fn resumeExl3Lru(g: *Self) !void {
            if (Exl3 == void) return;
            const v = if (g.exl3) |*x| x else return;
            if (!v.isStreaming()) return;
            try g.backend.drain();
            try v.resumeCache(g.backend.device, g.backend);
        }
        pub fn usesBf16Moe(reader: *const @import("reader.zig").Reader, c: *const cfg.Config) bool {
            return Bf16Moe != void and bf16_moe.matches(reader, c);
        }
        pub fn bf16MoeBytes(reader: *@import("reader.zig").Reader, c: *const cfg.Config, p: *cfg.Problem) !usize {
            if (Bf16Moe == void) return error.Qwen4RoutedLayer;
            return bf16_moe.bytes(reader, c, p);
        }
        pub fn loadBf16Moe(g: *Self, a: std.mem.Allocator, reader: *@import("reader.zig").Reader, p: *cfg.Problem) !void {
            if (Bf16Moe == void) return error.Qwen4RoutedLayer;
            g.bf16_moe = try Bf16Moe.load(a, reader, g, p);
        }
        pub fn usesTfp6(a: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
            return Tfp6 != void and packed_moe.hasFirst(a, io, dir);
        }
        pub fn tfp6Bytes(b: *B, a: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const cfg.Config, rows: usize, p: *cfg.Problem) !usize {
            if (Tfp6 == void) return error.Qwen4RoutedLayer;
            const layers = try @import("metal_tfq6_layout.zig").bytes(a, io, dir, c, p);
            const m4 = if (comptime @hasDecl(@TypeOf(b.*), "isMetal4Queue")) b.isMetal4Queue() else false;
            return std.math.add(usize, layers, packed_moe.scratchBytes(rows) + try packed_moe.blockScratch(c.hidden, c.intermediate, rows, b.device.tensorUnits(), m4));
        }
        pub fn loadTfp6(g: *Self, a: std.mem.Allocator, io: std.Io, dir: []const u8, rows: usize, budget: usize, p: *cfg.Problem) !void {
            if (Tfp6 == void) return error.Qwen4RoutedLayer;
            g.tfp6 = try Tfp6.load(a, io, dir, g, rows, budget, p);
        }
        pub fn loadLoop4Hc(g: *Self, _: std.mem.Allocator) !void {
            if (g.loop4hc != null) return;
            g.loop4hc = try Loop4Hc.load(g.backend.device);
        }
        pub fn loadHcCascade(g: *Self, _: std.mem.Allocator) !void {
            if (g.hc_cascade != null) return;
            g.hc_cascade = try HcCascade.load(g.backend.device);
        }
        pub fn sharedExpertForward(g: *Self, layer: usize, x: Tensor, acts: Tensor, out: Tensor) !void {
            if (Tfp6 == void) return error.Qwen4RoutedLayer;
            const packed_experts = if (g.tfp6) |*v| v else return error.Qwen4RoutedLayer;
            try packed_experts.shared(g, layer, x, acts, out);
        }
        pub fn expertsForward(g: *Self, layer: usize, x: Tensor, logits: Tensor, shared_gate: Tensor, shared: Tensor, picks: Tensor, weights: Tensor, acts: Tensor, expert_out: Tensor, y: Tensor) !void {
            if (Utq != void and g.utq != null) return utq_ops.forward(g, layer, x, logits, shared_gate, shared, picks, weights, acts, expert_out, y);
            if (Fitq2 != void) if (g.fitq2) |*v| return v.forward(g, layer, x, logits, shared_gate, shared, picks, weights, acts, y);
            if (Exl3 != void) if (g.exl3) |*v| return v.forward(g, layer, x, logits, shared_gate, shared, picks, weights, acts, y);
            if (Bf16Moe != void) if (g.bf16_moe) |*v| return v.forward(g, layer, x, logits, shared_gate, shared, picks, weights, acts, expert_out, y);
            if (Exlr8 != void) if (g.exlr8) |*v| return v.forward(g, layer, x, logits, shared_gate, shared, picks, weights, acts, expert_out, y);
            if (Tfp6 != void) if (g.tfp6) |*v| return v.forward(g, layer, x, logits, shared_gate, shared, picks, weights, acts, expert_out, y);
            if (Routed == void) return error.Qwen4RoutedLayer;
            try g.experts.?.forward(g, layer, x, logits, shared_gate, shared, picks, weights, acts, expert_out, y);
        }
        pub fn expertsRoutedOnly(g: *Self, layer: usize, x: Tensor, picks: Tensor, weights: Tensor, acts: Tensor, expert_out: Tensor, y: Tensor) !void {
            return hc_cascade_ops.expertsRoutedOnly(g, layer, x, picks, weights, acts, expert_out, y);
        }
        fn drop(g: *Self) void {
            if (has_clef) if (g.clef) |*k| k.deinit();
            if (Exlr8 != void) if (g.exlr8) |*e| e.deinit();
            if (Routed != void) if (g.experts) |*e| e.deinit();
            if (Tfp6 != void) if (g.tfp6) |*e| e.deinit();
            if (Fitq2 != void) if (g.fitq2) |*e| e.deinit();
            if (Exl3 != void) if (g.exl3) |*e| e.deinit(g.backend);
            if (Utq != void) if (g.utq) |*u| u.deinit();
            if (Bf16Moe != void) if (g.bf16_moe) |*e| e.deinit(g.backend);
            if (Q8 != void) if (g.q8) |*k| k.deinit();
            g.int8_prefill.deinit();
            if (Bf16 != void) if (g.bf16) |*k| k.deinit();
            inline for (.{ "hc_cascade", "loop4hc", "lexical", "attention", "gdn", "hc", "pointwise", "activation", "projection" }) |field| if (@field(g, field)) |*k| k.deinit();
            if (comptime has_ane) {
                if (g.share) |s| s.deinit();
                if (g.ane_pipes) |*p| {
                    p.pack.deinit();
                    p.merge.deinit();
                    p.lib.deinit();
                }
            }
            if (g.pre_normed) |b| g.backend.release(b);
            if (g.rope) |b| g.backend.release(b);
            g.* = undefined;
        }
        pub fn close(g: *Self) !void {
            try g.backend.drain();
            g.drop();
        }
        pub fn deinitDrained(g: *Self) void {
            g.drop();
        }
        pub fn enableQ8(g: *Self, a: std.mem.Allocator) void {
            fast_ops.enableQ8(Bf16, Q8, g, a);
        }
        pub fn enableInt8Prefill(g: *Self, a: std.mem.Allocator, hc: bool, hc_cache: bool, dense: bool, moe: bool) void {
            fast_ops.enableInt8Prefill(g, a, hc, hc_cache, dense, moe);
        }
        pub fn begin(g: *Self) !void {
            try g.backend.commands.?.begin();
        }
        pub fn submit(g: *Self) !void {
            try g.backend.commands.?.submit();
        }
        /// Whole-pass: one committed buffer per forward; encode_cap commits and reopens if a pass reaches it.
        pub const flush_every = std.math.maxInt(usize);
        pub fn flush(g: *Self) !void {
            const s = g.backend.commands orelse return error.Qwen4CommandSessionMissing;
            try s.submit();
            try s.begin();
        }
        pub fn discard(g: *Self) void {
            g.backend.commands.?.discard();
        }
        pub fn profileNow(_: *Self) f64 {
            return if (comptime @import("builtin").os.tag.isDarwin()) M.clock.seconds() else 0;
        }
        /// TF_QWEN4_PROFILE only: the open command buffer's GPU seconds, after committing it and waiting.
        pub fn profileCut(g: *Self) !f64 {
            return (g.backend.commands orelse return error.Qwen4CommandSessionMissing).cut();
        }
        pub fn encoder(g: *Self) !M.ComputeEncoder {
            return (g.backend.commands orelse return error.Qwen4CommandSessionMissing).encoder();
        }
        pub fn view(comptime V: type, t: Tensor) !V {
            return .{ .buffer = t.buffer, .offset = t.offset, .len = try t.bytes() };
        }
        fn raw(comptime V: type, b: M.Buffer) V {
            return .{ .buffer = b, .len = b.length() };
        }
        pub fn project(g: *Self, w: Model.Matrix, x: Tensor, y: Tensor) !void {
            var p = w.params;
            p.rows = @intCast(x.rows);
            if (y.rows != x.rows or y.width != w.params.n) return error.Qwen4ProjectionShape;
            if (Fitq2 != void and w.isFitq()) {
                const f2 = if (g.fitq2) |*v| v else return error.MissingFitq;
                return f2.project(g, w, x, y);
            }
            if (Utq != void) if (utq_ops.takes(g, w)) return utq_ops.project(g, w, x, y);
            if (w.isUtq()) return error.Qwen4UtqMissing;
            if (Exl3 != void and w.exl3_halves != 0) return fast_ops.projectExl3(g, w, x, y);
            if (comptime Bf16 != void) if (g.bf16) |*fast| if (Bf16.canHandle(p, x.offset)) {
                fast.encode(try g.encoder(), p, x.buffer, x.offset, w.weight, y.buffer, y.offset, y.width, 0, true);
                return;
            };
            if (comptime Q8 != void) if (g.q8) |*q8| if (p.format == .bf16) {
                if (q8.tryEncodeAct(try g.encoder(), p, x.buffer, x.offset, w.weight, y.buffer, y.offset, y.width, 0, 0, 1, true)) return;
            };
            var from: usize = 0;
            while (from < x.rows) : (from += core.weight_only.max_rows) {
                const n = @min(core.weight_only.max_rows, x.rows - from);
                var sp = p;
                sp.rows = @intCast(n);
                try g.projection.?.encode(try g.encoder(), core.weight_only_wide.forRows(g.projection_body, x.rows), sp, try view(Projection.View, try x.subRows(from, n)), raw(Projection.View, w.weight), raw(Projection.View, w.scales), raw(Projection.View, w.biases), try view(Projection.View, try y.subRows(from, n)));
            }
        }
        pub fn projectPair(g: *Self, w0: Model.Matrix, w1: Model.Matrix, x: Tensor, y0: Tensor, y1: Tensor) !bool {
            return if (comptime Bf16 != void) (!w0.isUtq() and !w1.isUtq() and (Utq == void or g.utq == null) and try fast_ops.projectPair(g, w0, w1, x, y0, y1)) else false;
        }
        pub fn projectPacked(g: *Self, matrices: []const Model.Matrix, x: Tensor, out: Tensor) !bool {
            if (comptime has_clef) if (try decision.projectPacked(g, matrices, x, out)) return true;
            if (comptime Bf16 == void) return false;
            if (Utq != void) if (g.utq != null) return utq_ops.projectPacked(g, matrices, x, out);
            if (try fast_ops.projectPacked(g, matrices, x, out)) return true;
            if (!g.packed_wide or g.trace != null or g.bf16 != null or g.q8 != null or x.rows != 1 or out.rows != 1) return false;
            if (x.kind != .bf16 or out.kind != .bf16 or matrices.len < 2 or matrices.len > 4) return false;
            var products: [4]Projection.Product = undefined;
            for (matrices, products[0..matrices.len]) |m, *product| {
                if (m.exl3_halves != 0 or m.params.k <= 0 or x.width != m.params.k) return false;
                var p = m.params;
                p.rows = 1;
                product.* = .{ .p = p, .w = raw(Projection.View, m.weight), .s = raw(Projection.View, m.scales), .b = raw(Projection.View, m.biases) };
            }
            const proj = g.projection orelse return false;
            if (!try proj.encodePackedWide(try g.encoder(), g.projection_body, try view(Projection.View, x), try view(Projection.View, out), products[0..matrices.len])) return false;
            if (!g.packed_wide_logged) {
                g.packed_wide_logged = true;
                std.log.info("qwen4 metal: packed wide projections (one row, {d} products)", .{matrices.len});
            }
            return true;
        }
        pub fn hcFused(g: *Self, hc: Model.Hc, h: Tensor, normed: Tensor, low: Tensor, mixed: Tensor, inject_out: ?Tensor, eps: f32) !bool {
            if (Utq != void) if (g.utq != null) return utq_fused.hcFused(g, hc, h, normed, low, mixed, inject_out, eps);
            return if (comptime Bf16 != void) fast_ops.hcFused(g, hc, h, normed, low, mixed, inject_out, eps) else false;
        }
        pub fn embedBroadcast(g: *Self, src: Tensor, dst: Tensor, hidden: usize, streams: usize) !bool {
            return if (comptime Bf16 != void) fast_ops.embedBroadcast(g, src, dst, hidden, streams) else false;
        }
        pub fn hcWritebackNorm(g: *Self, h: Tensor, branch: Tensor, injection: Tensor, next_norm: Model.Norm, eps: f32) !bool {
            if (Utq != void) if (g.utq != null) return utq_fused.hcWritebackNorm(g, h, branch, injection, next_norm, eps);
            return if (comptime Bf16 != void) fast_ops.hcWritebackNorm(g, h, branch, injection, next_norm, eps) else false;
        }
        pub fn hcFusedPreNormed(g: *Self, hc: Model.Hc, rows: usize, low: Tensor, mixed: Tensor, inject_out: ?Tensor) !bool {
            if (Utq != void) if (g.utq != null) return utq_fused.hcFusedPreNormed(g, hc, rows, low, mixed, inject_out);
            return if (comptime Bf16 != void) fast_ops.hcFusedPreNormed(g, hc, rows, low, mixed, inject_out) else false;
        }
        pub fn routedFused(g: *Self, layer: usize, router_w: Model.Matrix, shared_router_w: Model.Matrix, dense: Model.Dense, x: Tensor, logits: Tensor, shared_gate: Tensor, shared_g: ?Tensor, shared_u: ?Tensor, shared_act: Tensor, shared: Tensor, picks: Tensor, weights: Tensor, y: Tensor) !bool {
            if (Utq != void) if (g.utq != null) return utq_fused.routed(g, layer, router_w, shared_router_w, dense, x, logits, shared_gate, shared_act, shared, picks, weights, y);
            return if (comptime Bf16 != void) fast_ops.routedFused(g, layer, router_w, shared_router_w, dense, x, logits, shared_gate, shared_g, shared_u, shared_act, shared, picks, weights, y) else false;
        }
        pub fn supportsFusedArgmax(g: *const Self, w: Model.Matrix) bool {
            if (w.isFitq() or w.isUtq() or (Utq != void and g.utq != null)) return false;
            return if (g.projection) |p| p.supportsFusedArgmax(w.params) else false;
        }
        pub fn projectArgmax(g: *Self, scratch: *Scratch, w: Model.Matrix, x: Tensor, out_buffer: M.Buffer, out_offset: usize) !void {
            var p = w.params;
            p.rows = @intCast(x.rows);
            if (x.width != w.params.k or x.kind != .bf16) return error.Qwen4ProjectionShape;
            const xv = try view(Projection.View, x);
            const wv = raw(Projection.View, w.weight);
            const rx: core.weight_only.Range = .{ .address = try std.math.add(usize, @intCast(xv.buffer.gpuAddress()), xv.offset), .len = xv.len };
            const rw: core.weight_only.Range = .{ .address = try std.math.add(usize, @intCast(wv.buffer.gpuAddress()), wv.offset), .len = wv.len };
            const plan = try core.weight_only.argmaxPlan(p, rx, rw);
            const mark = scratch.used;
            defer scratch.rewind(mark) catch unreachable;
            const parts = try scratch.take(1, plan.parts_u32_metal, .i32);
            const out_bytes = try std.math.mul(usize, x.rows, 4);
            const ov: Projection.View = .{ .buffer = out_buffer, .offset = out_offset, .len = out_bytes };
            try g.projection.?.encodeArgmax(try g.encoder(), p, xv, wv, try view(Projection.View, parts), ov);
        }
        pub fn hcNorm(g: *Self, n: Model.Norm, x: Tensor, sums: Tensor, y: Tensor, eps: f32) !void {
            if (!n.prepared) return error.Qwen4NormNotPrepared;
            if (comptime Bf16 != void) if (g.trace == null) if (g.bf16) |*fast| if ((x.offset & 7) == 0 and (y.offset & 7) == 0 and (g.c.hidden & 3) == 0) {
                fast.hcNormFused(try g.encoder(), x.rows, g.c.hidden, g.c.streams, eps, x.buffer, x.offset, n.buffer, y.buffer, y.offset);
                return;
            };
            var from: usize = 0;
            while (from < x.rows) : (from += 128) {
                const chunk = @min(@as(usize, 128), x.rows - from);
                const p: @import("hc_layout.zig").Call = .{ .rows = chunk, .eps = eps };
                try g.hc.?.encode(try g.encoder(), .sum, p, &.{ try view(Hc.View, try x.subRows(from, chunk)), try view(Hc.View, try sums.subRows(from, chunk)) });
                try g.hc.?.encode(try g.encoder(), .norm, p, &.{ try view(Hc.View, try x.subRows(from, chunk)), try view(Hc.View, try sums.subRows(from, chunk)), raw(Hc.View, n.buffer), try view(Hc.View, try y.subRows(from, chunk)) });
            }
        }
        pub fn hcActivation(g: *Self, x: Tensor, y: Tensor, streams: usize, injection: bool) !void {
            if (comptime has_clef) if (g.clef) |*k| return k.activate(try g.encoder(), x, x, y, @intFromBool(injection));
            var from: usize = 0;
            while (from < x.rows) : (from += 128) {
                const n = @min(@as(usize, 128), x.rows - from);
                try g.activation.?.encode(try g.encoder(), .{ .rows = @intCast(n), .cols = @intCast(x.width), .streams = @intCast(streams), .injection = @intFromBool(injection) }, try view(Activation.View, try x.subRows(from, n)), try view(Activation.View, try y.subRows(from, n)));
            }
        }
        pub fn hcMix(g: *Self, up: Tensor, x: Tensor, y: Tensor, _: Tensor) !void {
            var from: usize = 0;
            while (from < x.rows) : (from += 128) {
                const chunk = @min(@as(usize, 128), x.rows - from);
                try g.hc.?.encode(try g.encoder(), .mix, .{ .rows = chunk }, &.{
                    try view(Hc.View, try up.subRows(from, chunk)),
                    try view(Hc.View, try x.subRows(from, chunk)),
                    try view(Hc.View, try y.subRows(from, chunk)),
                });
            }
        }
        pub fn writeback(g: *Self, x: Tensor, branch: Tensor, injection: Tensor, y: Tensor) !void {
            var from: usize = 0;
            while (from < x.rows) : (from += 128) {
                const n = @min(@as(usize, 128), x.rows - from);
                const p: core.hc_pointwise.Params = .{ .rows = @intCast(n), .hidden = @intCast(g.c.hidden), .streams = @intCast(g.c.streams), .op = .branch, .round_mid = g.rounding };
                try g.pointwise.?.encode(try g.encoder(), p, .{ try view(Pointwise.View, try x.subRows(from, n)), try view(Pointwise.View, try branch.subRows(from, n)), try view(Pointwise.View, try injection.subRows(from, n)), try view(Pointwise.View, try y.subRows(from, n)) });
            }
        }
        pub fn swiglu(g: *Self, gate: Tensor, up: Tensor, y: Tensor) !void {
            if (comptime has_clef) if (g.clef) |*k| return k.activate(try g.encoder(), gate, up, y, 2);
            var from: usize = 0;
            while (from < gate.rows) : (from += 128) {
                const n = @min(@as(usize, 128), gate.rows - from);
                try g.hc.?.encode(try g.encoder(), .act, .{ .rows = n, .width = gate.width }, &.{ try view(Hc.View, try gate.subRows(from, n)), try view(Hc.View, try up.subRows(from, n)), try view(Hc.View, try y.subRows(from, n)) });
            }
        }
        const share_ops = @import("metal_gpu_share.zig");
        pub const loadShare = share_ops.loadShare;
        pub const projectTail = share_ops.projectTail;
        pub const shareStart = share_ops.shareStart;
        pub const shareMerge = share_ops.shareMerge;
        pub const shareDrain = share_ops.shareDrain;
        fn stateView(comptime V: type, v: anytype) V {
            return .{ .buffer = v.buffer, .offset = v.offset, .len = v.len };
        }
        fn note(g: *Self, layer: usize, scope: []const u8, node: []const u8, v: anytype, rows: usize, width: usize, element: @import("node_trace.zig").Kind, first: usize) !void {
            const sink = g.trace orelse return;
            var key: [192]u8 = undefined;
            try sink.view(try @import("node_trace.zig").label(&key, layer, scope, node), v, rows, width, element, first);
        }
        pub fn delta(g: *Self, w: Model.Linear, state: anytype, layer: usize, x: Tensor, y: Tensor, _: Tensor) !void {
            if (comptime has_clef and @import("metal_clef_gdn.zig").enabled) {
                if (g.clef) |*c| {
                    if (c.delta) |*d| return d.encode(try g.encoder(), w, state, layer, x, y, c.record_rows);
                    return error.Clef2MissingDelta;
                }
            }
            const l = state.layout.layers[layer];
            const last_only = g.last_state_only and x.rows > 1;
            const p: @import("cuda_gdn.zig").Params = .{ .rows = x.rows, .keys = g.c.key_heads, .values = g.c.value_heads, .eps = g.c.eps, .gate = if (g.c.gate == .silu) .silu else .sigmoid, .row_stride = if (last_only) 0 else state.layout.state_bytes, .weight_flags = @import("cuda_gdn.zig").weightFlags(w.conv_bf16, w.norm.mid_bf16) };
            try g.gdn.?.encodeLastOnly(try g.encoder(), p, .{
                try view(Gdn.View, x),                               stateView(Gdn.View, try state.current(l.conv)), stateView(Gdn.View, try state.current(l.recurrent)),
                raw(Gdn.View, w.conv),                               raw(Gdn.View, w.alog),                          raw(Gdn.View, w.dt),
                raw(Gdn.View, w.norm.buffer),                        try view(Gdn.View, y),                          stateView(Gdn.View, try state.rowSpan(l.conv)),
                stateView(Gdn.View, try state.rowSpan(l.recurrent)),
            }, last_only);
            if (g.trace != null) for (0..x.rows) |r| {
                const conv = try state.row(r, l.conv);
                const recurrent = try state.row(r, l.recurrent);
                try g.note(layer, "linear_attn", "conv_tail", conv, 1, conv.len / 2, .bf16, r);
                try g.note(layer, "linear_attn", "recurrent", recurrent, 1, recurrent.len / 4, .f32, r);
            };
        }
        pub fn indexed(g: *Self, scratch: *Scratch, w: Model.Indexed, state: anytype, layer: usize, x: Tensor, y: Tensor) !void {
            const k = &g.attention.?;
            const p: @import("cuda_attention.zig").Call = .{ .rows = x.rows, .start = state.base_pos, .capacity = state.layout.capacity, .eps = g.c.eps };
            const z = try @import("metal_attention.zig").sizes(k.geometry, p);
            const l = state.layout.layers[layer];
            var v: [18]Attention.View = undefined;
            v[0] = try view(Attention.View, x);
            v[1] = raw(Attention.View, w.qn.buffer);
            v[2] = raw(Attention.View, w.kn.buffer);
            v[3] = raw(Attention.View, w.iqn.buffer);
            v[4] = raw(Attention.View, w.ikn.buffer);
            v[5] = raw(Attention.View, g.rope.?);
            v[8] = stateView(Attention.View, try state.kv(l.key));
            v[9] = stateView(Attention.View, try state.kv(l.value));
            v[11] = stateView(Attention.View, try state.kv(l.index));
            v[12] = stateView(Attention.View, try state.kv(l.pooled));
            const mark = scratch.used;
            defer scratch.rewind(mark) catch unreachable;
            for ([_]usize{ 6, 7, 10, 13, 14, 15, 16, 17 }) |i| {
                const buffer = try scratch.take(1, (z.bytes[i] + 3) / 4, .f32);
                v[i] = try view(Attention.View, buffer);
            }
            const cache_pipe = if (comptime Bf16 != void) (if (g.bf16) |*f| f.qsaCachePipe() else null) else null;
            const fuse_gate = (comptime Bf16 != void) and g.trace == null and g.bf16 != null;
            const merge_pipe = if (fuse_gate) g.bf16.?.qsaMergePipe() else null;
            const gated_view: ?Attention.View = if (fuse_gate) try view(Attention.View, y) else null;
            if (comptime @hasField(@TypeOf(state.*), "vision")) {
                if (state.vision) |*vis| {
                    const plan = try @import("attention_plan.zig").Plan.init(k.geometry, p);
                    var pos3_buf: [256 * 3]i32 = undefined;
                    var bpos3_buf: [128 * 3]i32 = undefined;
                    if (p.rows > 256 or plan.pool_count > 128) return error.Qwen4AttentionBuffer;
                    for (0..p.rows) |r| pos3_buf[r * 3 ..][0..3].* = vis.atPos(p.start + r);
                    for (0..plan.pool_count) |j| bpos3_buf[j * 3 ..][0..3].* = vis.atPos((plan.first_pool + j) * g.c.index_ratio);
                    try k.encodeFastMrope(g.backend.commands.?, p, v, cache_pipe, merge_pipe, gated_view, @intFromBool(g.rounding == .hf), g.trace != null, .{ .pos3 = pos3_buf[0 .. p.rows * 3], .block_pos3 = bpos3_buf[0 .. plan.pool_count * 3] });
                } else try k.encodeFast(g.backend.commands.?, p, v, cache_pipe, merge_pipe, gated_view, @intFromBool(g.rounding == .hf), g.trace != null);
            } else try k.encodeFast(g.backend.commands.?, p, v, cache_pipe, merge_pipe, gated_view, @intFromBool(g.rounding == .hf), g.trace != null);
            if (g.trace != null) {
                try g.note(layer, "self_attn", "query", v[6], x.rows, g.c.heads * 256, .bf16, 0);
                try g.note(layer, "self_attn", "key", v[7], x.rows, g.c.kv_heads * 256, .bf16, 0);
                try g.note(layer, "self_attn", "index_query", v[10], x.rows, g.c.index_heads * g.c.index_dim, .bf16, 0);
                const plan = try @import("attention_plan.zig").Plan.init(k.geometry, p);
                for (0..plan.pool_count) |i| {
                    var pooled = v[12];
                    pooled.offset += (plan.first_pool + i) * g.c.index_dim * 2;
                    try g.note(layer, "self_attn", "pooled", pooled, 1, g.c.index_dim, .bf16, (plan.first_pool + i + 1) * g.c.index_ratio - 1);
                }
                for (0..x.rows) |r| if (plan.complete[r] > 0) {
                    var scores = v[13];
                    scores.offset += r * z.score_stride * 4;
                    try g.note(layer, "self_attn", "scores", scores, 1, @intCast(plan.complete[r]), .f32, r);
                };
                try g.note(layer, "self_attn", "parts_output", v[15], x.rows, g.c.heads * @import("metal_attention_source.zig").parts * 256, .f32, 0);
                try g.note(layer, "self_attn", "parts_stats", v[16], x.rows, g.c.heads * @import("metal_attention_source.zig").parts * 2, .f32, 0);
                try g.note(layer, "self_attn", "attention", v[17], x.rows, y.width, .bf16, 0);
                // No selection writes or IDS reads occur in this two-row dense range.
                var sparse: usize = 0;
                for (plan.sparse[0..p.rows]) |flag| sparse += @intFromBool(flag != 0);
                std.debug.print("QWEN4_SELECTION start={d} dense_rows={d} sparse_rows={d}\n", .{ p.start, p.rows - sparse, sparse });
            }
            if (!fuse_gate) try g.outputGate(w.qn.buffer, .{ .buffer = v[17].buffer, .offset = v[17].offset, .rows = x.rows, .width = y.width, .kind = .bf16 }, x, y);
        }
        /// Attention output gate in hc_pointwise's 128-row launches, as in cuda_gpu.zig; elements read their row.
        pub fn outputGate(g: *Self, qn: M.Buffer, attn: Tensor, x: Tensor, y: Tensor) !void {
            var from: usize = 0;
            while (from < x.rows) : (from += 128) {
                const n = @min(@as(usize, 128), x.rows - from);
                const pt: core.hc_pointwise.Params = .{ .rows = @intCast(n), .hidden = @intCast(y.width), .streams = 1, .op = .output_gate, .round_mid = g.rounding, .gate_stride = @intCast(x.width), .gate_dim = 256 };
                try g.pointwise.?.encode(try g.encoder(), pt, .{ try view(Pointwise.View, try attn.subRows(from, n)), try view(Pointwise.View, try x.subRows(from, n)), raw(Pointwise.View, qn), try view(Pointwise.View, try y.subRows(from, n)) });
            }
        }
        pub fn ple(g: *Self, _: *Scratch, w: Model.Ple, state: anytype, layer: usize, projections: Tensor, h: Tensor, gated: Tensor, normed: Tensor, cin: Tensor) !void {
            const l = state.layout.layers[layer];
            try g.lexical.?.encodeLastOnly(g.backend.commands.?, h.rows, .{
                try view(Ple.View, projections),               try view(Ple.View, h),      raw(Ple.View, w.key_norm.buffer), raw(Ple.View, w.query_norm.buffer), raw(Ple.View, w.conv_norm.buffer),
                try view(Ple.View, gated),                     try view(Ple.View, normed), try view(Ple.View, cin),          raw(Ple.View, w.conv),              stateView(Ple.View, try state.current(l.ple)),
                stateView(Ple.View, try state.rowSpan(l.ple)),
            }, state.layout.state_bytes, g.last_state_only);
        }
        pub fn loop4hcWorkspaceEntry(g: *Self, w: *const LoopWeights, p_idx: usize, base: Tensor, prevs: []const Tensor, tilde: Tensor, cat: Tensor, base_rms: Tensor, mid: Tensor, out: Tensor) !void {
            const k = if (g.loop4hc) |*v| v else return error.Qwen4Loop4HcMissing;
            if (prevs.len == 0 or prevs.len > 3) return error.Qwen4Loop4HcShape;
            var pv: [3]Loop4Hc.View = undefined;
            for (prevs, 0..) |t, i| pv[i] = try view(Loop4Hc.View, t);
            try k.encodeWorkspaceEntry(try g.encoder(), w.adapter, base.rows, w.buffer, w.layout, p_idx, try view(Loop4Hc.View, base), pv[0..prevs.len], .{ .tilde = try view(Loop4Hc.View, tilde), .cat = try view(Loop4Hc.View, cat), .base_rms = try view(Loop4Hc.View, base_rms), .mid = try view(Loop4Hc.View, mid) }, try view(Loop4Hc.View, out));
        }
        pub fn loop4hcCrossPassMixer(g: *Self, w: *const LoopWeights, mixer_idx: usize, p_idx: usize, base: Tensor, prevs: []const Tensor, tilde: Tensor, cat: Tensor, base_rms: Tensor, mid: Tensor, out: Tensor) !void {
            const k = if (g.loop4hc) |*v| v else return error.Qwen4Loop4HcMissing;
            if (prevs.len == 0 or prevs.len > 3) return error.Qwen4Loop4HcShape;
            var pv: [3]Loop4Hc.View = undefined;
            for (prevs, 0..) |t, i| pv[i] = try view(Loop4Hc.View, t);
            try k.encodeCrossPassMixer(try g.encoder(), w.adapter, base.rows, w.buffer, w.layout, mixer_idx, p_idx, try view(Loop4Hc.View, base), pv[0..prevs.len], .{ .tilde = try view(Loop4Hc.View, tilde), .cat = try view(Loop4Hc.View, cat), .base_rms = try view(Loop4Hc.View, base_rms), .mid = try view(Loop4Hc.View, mid) }, try view(Loop4Hc.View, out));
        }
        pub fn loop4hcCdHidden(g: *Self, final_s: Tensor, ref_s: Tensor, omega: f32, eps: f32, out: Tensor) !void {
            const k = if (g.loop4hc) |*v| v else return error.Qwen4Loop4HcMissing;
            try k.encodeCdHidden(try g.encoder(), final_s.rows, g.c.streams, g.c.hidden, omega, eps, try view(Loop4Hc.View, final_s), try view(Loop4Hc.View, ref_s), try view(Loop4Hc.View, out));
        }
    };
}
