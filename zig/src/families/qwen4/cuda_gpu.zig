//! CUDA implements the same dense graph and raw weight products on the engine's own driver and inference stream.
const std = @import("std");
const cfg = @import("config.zig");
const core = @import("core");
pub fn Gpu(comptime C: type) type {
    return WithMtpProbe(C, void);
}

/// Only the contract runner inspects a routed row before scratch reuse.
pub fn WithMtpProbe(comptime C: type, comptime Probe: type) type {
    const B = @import("cuda_storage.zig").Backend(C);
    const Model = @import("model.zig").Model(B);
    const Scratch = @import("arena.zig").Arena(B);
    const Tensor = Scratch.Tensor;
    const Routed = if (@hasDecl(C, "tfq5")) @import("cuda_experts.zig").Experts(C) else void;
    const Tfp6 = if (@hasDecl(C, "tfq6")) @import("cuda_tfq6_experts.zig").Experts(C) else void;
    const Exlr8 = if (@hasDecl(C, "exlr8")) @import("cuda_exlr8.zig").Experts(C) else void;
    const Exl3 = if (@hasDecl(C, "exl3_experts")) @import("cuda_exl3.zig").Weights(C) else void;
    const Fitq = if (@hasDecl(C, "fitq")) @import("cuda_fitq_weights.zig").Weights(C) else void;
    const SafetensorsMoe = if (@hasDecl(C, "experts") and @hasDecl(C, "grouped") and @hasDecl(C, "modelopt")) @import("cuda_safetensors_experts.zig").Experts(C) else void;
    const Norms = if (@hasDecl(C, "norms")) C.norms.Norms else void;
    const Projection = core.weight_only_cuda_adapter(core.weight_only, C);
    const Activation = core.hc_activation_cuda_adapter(core.hc_activation, C);
    const Pointwise = core.hc_pointwise_cuda_adapter(core.hc_pointwise, C);
    const Hc = @import("cuda_hc.zig").Kernels(C);
    const HcOptMod = @import("cuda_hc_opt.zig");
    const HcOpt = HcOptMod.HcOpt(C);
    const DecodeGraph = if (@hasDecl(C, "keyed_graph") and @hasDecl(C, "HostBuffer") and @hasDecl(C, "copy_source")) @import("cuda_decode_graph.zig").DecodeGraph(C) else void;
    const WideHc = @import("cuda_prefill_hc.zig").Adapter(C);
    const Prompt = @import("cuda_prompt.zig").Kernels(C);
    const Gdn = @import("cuda_gdn.zig").Kernels(C);
    const Attention = @import("cuda_attention.zig").Kernels(C);
    const Ple = @import("cuda_ple.zig").Kernels(C);
    const PleStaging = if (@hasDecl(C, "copy_source")) @import("cuda_ple_rows.zig").Staging(C) else void;
    return struct {
        const Self = @This();
        const StateOps = @import("cuda_state_ops.zig").Operations(C, Self);
        pub const Storage = B;
        pub const UtqWeights = if (@hasDecl(C, "utq")) @import("cuda_utq_weights.zig").Weights(C) else void;
        pub const MtpLayer = if (SafetensorsMoe != void) SafetensorsMoe.LayerBuffers else void;
        pub const kind: @import("native_admission.zig").Backend = .cuda;
        pub const supportsGdnFrameRotation = true;
        pub const projection_rows = core.weight_only.max_rows; // Ops.project slices longer calls
        /// The ANE prompt share exists only on the Metal backend.
        pub const has_ane = false;
        pub const has_decode_graph = DecodeGraph != void;
        pub const Images = struct { projection: []const u8, hc_scalar: []const u8, hc: []const u8, gdn: []const u8, attention: []const u8, batch: []const u8, ple: []const u8 };
        verifier_plan: @import("verifier_plan.zig").Plan = .{},
        ple_history: @import("ple_prefill.zig").History = .{},
        experts: ?Routed = null,
        tfp6: ?Tfp6 = null,
        exlr8: ?Exlr8 = null,
        exl3: ?Exl3 = null,
        fitq: ?Fitq = null,
        utq: ?UtqWeights = null,
        hc_opt: HcOpt = .{},
        decode_graph: if (DecodeGraph == void) void else ?DecodeGraph = if (DecodeGraph == void) {} else null,
        safetensors_moe: ?SafetensorsMoe = null,
        mtp_probe: if (Probe == void) void else ?*Probe = if (Probe == void) {} else null,
        backend: *B,
        c: *const cfg.Config,
        rounding: core.hc_pointwise.Rounding,
        projection: ?Projection.Kernels = null,
        activation: ?Activation.Kernels = null,
        pointwise: ?Pointwise.Kernels = null,
        hc: ?Hc = null,
        norms: ?Norms = null,
        hcn_k256: ?C.Function = null,
        hcn_downact: ?C.Function = null,
        hcn_down_inject: ?C.Function = null,
        copy_cols: ?C.Function = null,
        last_state_only: bool = false,
        gdn_save: ?C.Function = null,
        gdn: ?Gdn = null,
        prompt: ?Prompt = null,
        prompt_active: bool = false,
        verify_projection: bool = false,
        attention: ?Attention = null,
        lexical: ?Ple = null,
        /// TF_PLE_READAHEAD: advise PLE row pages before reading them (0 turns it off; default on).
        ple_readahead: bool = true,
        /// TF_QWEN4_PLE_HOST_MIB: the cap on mapped PLE table pages row reads keep resident (null: unbounded).
        ple_bound: ?*@import("ple_bound.zig").Bound = null,
        ple_staging: PleStaging = if (PleStaging == void) {} else .{},
        /// The wide prompt's early PLE rows (cuda_prompt_rows.zig); null until the first eligible prompt.
        prompt_rows: ?*@import("cuda_prompt_rows.zig").Work = null,
        rope: ?C.DeviceBuffer = null,
        pack_columns: ?C.Function = null,
        wide_x: ?C.DeviceBuffer = null, // Reusable input scratch.
        split_sums: ?C.DeviceBuffer = null, // Split tile group sums, one row slice at a time.
        /// Cache regrouped weights by device address.
        regrouped: std.AutoHashMapUnmanaged(usize, C.DeviceBuffer) = .empty,
        regrouped_a: ?std.mem.Allocator = null,
        regrouped_full: bool = false,
        regrouped_bytes: usize = 0,
        projection_memory: @import("cuda_projection_memory.zig").Plan = .{},
        trace: ?@import("node_trace.zig").Sink(B) = null,
        profile: ?@import("profile.zig").Profile = null,
        marks: ?[2]C.Event = null, // TF_QWEN4_PROFILE's part start and end on the inference stream
        /// Fused rows by weight type, log2 height and projection direction.
        hcn_rows: ?HcnRows.Functions(C) = null,
        pub fn supportsLastStateOnly(g: *const Self) bool {
            return (UtqWeights != void and g.utq != null) or (SafetensorsMoe != void and g.safetensors_moe != null);
        }
        pub fn load(a: std.mem.Allocator, b: *B, c: *const cfg.Config, p: *cfg.Problem, images: Images, rounding: core.hc_pointwise.Rounding) !Self {
            try b.enter();
            if (b.stream.d != b.driver) return error.Qwen4DeviceContext;
            _ = try @import("native_admission.zig").check(c, .cuda, p);
            var out: Self = .{ .backend = b, .c = c, .rounding = rounding, .regrouped_a = a };
            errdefer out.drop();
            if (PleStaging != void and c.ple_count > 0) out.ple_staging.limit = try @import("cuda_ple_rows.zig").stagingLimit(c.ple_dim, p);
            try @import("cuda_fast_projection.zig").loadKernels(C, Projection, b, &out, images.projection);
            out.activation = try Activation.Kernels.load(b.driver, images.hc_scalar, false);
            if (out.activation.?.module.function("tf_qwen4_gdn_save_conv") catch null) |f| out.gdn_save = if ((f.attribute(.max_threads_per_block) catch 0) >= 1024) f else null;
            HcnRows.initOpt(C, HcOpt, c, &out);
            out.pointwise = try Pointwise.Kernels.load(b.driver, images.hc_scalar, false);
            out.hc = try Hc.load(b.driver, images.hc, .{ .hidden = c.hidden, .streams = c.streams });
            try out.hc.?.bindDense(try out.activation.?.module.function("qwen4_dense_act"));
            var linear = false;
            var sparse = false;
            for (c.kinds[0..c.layers]) |layer_kind| {
                linear = linear or layer_kind == .linear_attention;
                sparse = sparse or layer_kind == .indexed_attention;
            }
            if (linear) out.gdn = try Gdn.load(b.driver, images.gdn);
            if (sparse) {
                out.attention = try Attention.load(b.driver, images.attention, images.batch);
                out.copy_cols = out.attention.?.batch.function("fn_copy_cols") catch null;
                const table = try a.alloc(f32, 3 + c.rotary / 2);
                defer a.free(table);
                try @import("rotary_table.zig").fill(c.theta, c.rotary, table);
                // CUDA reads INV[i] directly; the three-word Metal prefix is not part of this buffer.
                out.rope = try b.upload(std.mem.sliceAsBytes(table[if (c.rotary == 0) 2 else 3..]));
            }
            if (c.ple_count > 0) out.lexical = try Ple.load(b.driver, images.ple, c);
            return out;
        }
        pub fn tfq5ScratchBytes(c: *const cfg.Config, rows: usize) !usize {
            return Routed.scratchBytes(c, rows);
        }
        pub fn openReader(a: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const cfg.Config, shared: @import("weights.zig").SharedExpert, p: *cfg.Problem) !@import("reader.zig").Reader {
            return @import("cuda_fitq_reader.zig").openOrLayout(Fitq != void, a, io, dir, c, shared, p);
        }
        pub fn fitqBytes(b: *B, a: std.mem.Allocator, r: *@import("reader.zig").Reader, c: *const cfg.Config, rows: usize, p: *cfg.Problem) !usize {
            return if (Fitq == void) error.MissingFitq else Fitq.bytes(b, a, r, c, rows, p);
        }
        pub fn loadFitq(g: *Self, a: std.mem.Allocator, r: *@import("reader.zig").Reader, rows: usize, p: *cfg.Problem) !void {
            g.fitq = if (Fitq == void) return error.MissingFitq else try Fitq.load(a, r, g, rows, p);
        }
        pub fn loadExperts(g: *Self, a: std.mem.Allocator, io: std.Io, dir: []const u8, rows: usize, p: *cfg.Problem) !void {
            g.experts = if (Routed == void) return error.Qwen4RoutedLayer else try Routed.load(a, io, dir, g, rows, p);
        }
        pub fn loadExlr8(g: *Self, a: std.mem.Allocator, source: *const @import("exlr8_experts.zig").Source) !void {
            g.exlr8 = if (Exlr8 == void) return error.Qwen4RoutedLayer else try Exlr8.load(a, g, source);
        }
        pub fn exl3Bytes(reader: *@import("reader.zig").Reader, c: *const cfg.Config, rows: usize) !usize {
            return if (Exl3 == void) error.Qwen4RoutedLayer else Exl3.bytes(reader, c, rows);
        }
        pub fn loadExl3(g: *Self, a: std.mem.Allocator, reader: *@import("reader.zig").Reader, matrices: anytype, rows: usize, p: *cfg.Problem) !void {
            g.exl3 = if (Exl3 == void) return error.Qwen4RoutedLayer else try Exl3.load(a, reader, g, matrices, rows, p);
        }
        pub fn usesSafetensorsMoe(reader: *const @import("reader.zig").Reader, c: *const cfg.Config) bool {
            return reader.checkpoint.fitq == null and SafetensorsMoe != void and SafetensorsMoe.matches(reader, c);
        }
        pub fn safetensorsMoeBytes(reader: *const @import("reader.zig").Reader, c: *const cfg.Config, rows: usize, p: *cfg.Problem) !usize {
            return if (SafetensorsMoe == void) error.Qwen4RoutedLayer else SafetensorsMoe.bytes(reader, c, rows, p);
        }
        pub fn loadPrompt(g: *Self) !void {
            if (SafetensorsMoe == void or g.prompt != null) return error.Qwen4PromptFormat;
            g.prompt = try Prompt.load(g);
        }
        pub fn loadSafetensorsMoe(g: *Self, a: std.mem.Allocator, reader: *@import("reader.zig").Reader, rows: usize, decision_only: bool, p: *cfg.Problem) !void {
            g.safetensors_moe = if (SafetensorsMoe == void) return error.Qwen4RoutedLayer else try SafetensorsMoe.load(a, reader, g, rows, decision_only, p);
            try @import("cuda_fast_projection.zig").prepareAuto(g, reader);
        }
        pub fn setVerifyProjection(g: *@This(), enabled: bool) void {
            g.verify_projection = enabled;
        }
        pub fn setUtqVerify(g: *Self, enabled: bool) void {
            if (UtqWeights != void) if (g.utq) |*u| u.setVerify(enabled);
        }
        pub fn usesTfp6(_: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
            return Tfp6 != void and @import("cuda_tfq6_pack.zig").marked(io, dir);
        }
        pub fn tfp6Bytes(_: anytype, a: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const cfg.Config, rows: usize, p: *cfg.Problem) !usize {
            return if (Tfp6 == void) error.Qwen4RoutedLayer else Tfp6.bytes(a, io, dir, c, rows, p);
        }
        pub fn loadTfp6(g: *Self, a: std.mem.Allocator, io: std.Io, dir: []const u8, rows: usize, budget: usize, p: *cfg.Problem) !void {
            g.tfp6 = if (Tfp6 == void) return error.Qwen4RoutedLayer else try Tfp6.load(a, io, dir, g, rows, budget, p);
        }
        pub fn prepareDecodeGraph(g: *Self, a: std.mem.Allocator) !void {
            return @import("cuda_decode_graph.zig").prepareGpu(Norms, DecodeGraph, g, a);
        }
        pub fn clearDecodeGraphDrained(g: *Self) void {
            if (DecodeGraph != void) if (g.decode_graph) |*dg| dg.clear();
        }
        pub fn stageEmbed(g: *Self, hidden: usize, streams: usize, tokens_len: usize, h: Tensor) !bool {
            return HcOptMod.stageEmbed(g, hidden, streams, tokens_len, h);
        }
        pub fn hcWritebackNorm(g: *Self, h: Tensor, branch: Tensor, injection: Tensor, next_norm: Model.Norm, eps: f32) !bool {
            return g.hc_opt.launchHcWritebackNorm(g.backend.driver, g.backend.stream, h, branch, injection, next_norm, @intCast(@backingInt(g.rounding)), eps);
        }
        pub fn takePreNormed(g: *const Self, rows: usize) !Tensor {
            return g.hc_opt.takePreNormed(Tensor, rows);
        }
        pub fn fastArgmax(g: *Self, logits: Tensor, out_buf: C.DeviceBuffer, out_off: usize) !bool {
            return g.hc_opt.launchArgmaxTensor(g.backend.driver, g.backend.stream, logits, out_buf, out_off);
        }
        pub fn loadMtpLayer(g: *Self, a: std.mem.Allocator, r: *@import("reader.zig").Reader, p: *cfg.Problem) !MtpLayer {
            const moe = if (g.safetensors_moe) |*v| v else return error.Qwen4RoutedLayer;
            try g.backend.enter();
            return moe.loadMtpFp8(a, g.backend.driver, r, g.c, p);
        }
        pub fn mtpForward(g: *Self, head: *const MtpLayer, x: Tensor, logits: Tensor, shared_gate: Tensor, shared: Tensor, picks: Tensor, weights: Tensor, acts: Tensor, expert_out: Tensor, y: Tensor) !void {
            const moe = if (g.safetensors_moe) |*v| v else return error.Qwen4RoutedLayer;
            try moe.forwardMtp(g, head, x, logits, shared_gate, shared, picks, weights, acts, expert_out, y);
            if (Probe != void) if (g.mtp_probe) |probe| try probe.inspect(g.backend, x, logits, shared_gate, shared, picks, weights, y);
        }
        pub fn sharedExpertForward(g: *Self, layer: usize, x: Tensor, acts: Tensor, out: Tensor) !void {
            if (Tfp6 == void) return error.Qwen4RoutedLayer;
            const packed_experts = if (g.tfp6) |*v| v else return error.Qwen4RoutedLayer;
            try packed_experts.shared(g, layer, x, acts, out);
        }
        pub fn expertsForward(g: *Self, layer: usize, x: Tensor, logits: Tensor, shared_gate: Tensor, shared: Tensor, picks: Tensor, weights: Tensor, acts: Tensor, expert_out: Tensor, y: Tensor) !void {
            if (UtqWeights != void) if (g.utq) |*u| return u.routedExperts(g.backend.stream, layer, x, logits, shared_gate, shared, picks, weights, y);
            if (Fitq != void) if (g.fitq) |*v| return v.forward(g, layer, x, logits, shared_gate, shared, picks, weights, expert_out, y);
            if (Exl3 != void) if (g.exl3) |*v| return v.forward(g.backend.stream, layer, x, logits, shared_gate, shared, picks, weights, y);
            if (SafetensorsMoe != void) if (g.safetensors_moe) |*v| return v.forward(g, layer, x, logits, shared_gate, shared, picks, weights, acts, expert_out, y);
            if (Exlr8 != void) if (g.exlr8) |*v| return v.forward(g, layer, x, logits, shared_gate, shared, picks, weights, acts, expert_out, y);
            if (Tfp6 != void) if (g.tfp6) |*v| return v.forward(g, layer, x, logits, shared_gate, shared, picks, weights, acts, expert_out, y);
            if (Routed == void) return error.Qwen4RoutedLayer;
            try g.experts.?.forward(g, layer, x, logits, shared_gate, shared, picks, weights, acts, expert_out, y);
        }
        fn drop(g: *Self) void {
            g.backend.checkHealthy() catch @panic("CUDA completion unproved; owner retained");
            if (g.prompt) |*k| k.unload();
            inline for (.{ .{ Exlr8, "exlr8" }, .{ Routed, "experts" }, .{ Tfp6, "tfp6" }, .{ SafetensorsMoe, "safetensors_moe" }, .{ Exl3, "exl3" }, .{ UtqWeights, "utq" }, .{ Fitq, "fitq" } }) |pair| {
                if (pair[0] != void) if (@field(g, pair[1])) |*e| e.deinit();
            }
            if (DecodeGraph != void) if (g.decode_graph) |*dg| dg.deinit();
            g.hc_opt.deinit();
            if (Norms != void) if (g.norms) |*n| n.unload();
            inline for (.{ "lexical", "gdn", "hc", "pointwise", "activation", "projection" }) |field| if (@field(g, field)) |*k| k.module.unload();
            if (g.attention) |*k| {
                k.batch.unload();
                k.attention.unload();
            }
            inline for (.{ g.rope, g.wide_x, g.split_sums }) |opt| if (opt) |b| g.backend.release(b);
            var copies = g.regrouped.valueIterator();
            while (copies.next()) |b| g.backend.release(b.*);
            if (g.regrouped_a) |a| g.regrouped.deinit(a);
            if (g.marks) |*m| for (m) |*e| e.deinit();
            if (g.ple_bound) |bound| bound.destroy();
            if (PleStaging != void) g.ple_staging.deinit();
            if (g.prompt_rows) |work| work.destroy();
            g.* = undefined;
        }
        pub fn close(g: *Self) !void {
            try g.backend.drain();
            g.drop();
        }
        pub fn deinitDrained(g: *Self) void {
            g.drop();
        }
        pub fn begin(g: *Self) !void {
            try g.backend.enter();
        }
        pub fn submit(_: *Self) !void {}
        pub fn profileNow(_: *Self) f64 {
            const c = @import("sys").c;
            var ts: c.timespec = undefined;
            if (c.clock_gettime(c.CLOCK.MONOTONIC, &ts) != 0) return 0;
            return @as(f64, @floatFromInt(ts.sec)) + @as(f64, @floatFromInt(ts.nsec)) * 1e-9;
        }
        /// TF_QWEN4_PROFILE only: a timing event where a part's launches begin.
        pub fn profileStart(g: *Self) !void {
            if (g.marks == null) {
                var start = try C.Event.init(g.backend.driver, true);
                errdefer start.deinit();
                g.marks = .{ start, try C.Event.init(g.backend.driver, true) };
            }
            try g.marks.?[0].record(g.backend.stream);
        }
        /// TF_QWEN4_PROFILE only: the part's stream seconds, after waiting for its last launch.
        pub fn profileCut(g: *Self) !f64 {
            const m = g.marks orelse return error.Qwen4ProfileStart;
            try m[1].record(g.backend.stream);
            try m[1].synchronize();
            return @as(f64, try C.Event.elapsedMs(m[0], m[1])) * 1e-3;
        }
        pub fn discard(_: *Self) void {}
        fn view(comptime V: type, t: *const Tensor) !V {
            return .{ .buffer = &t.buffer, .offset = t.offset, .len = try t.bytes() };
        }
        fn raw(comptime V: type, b: *const C.DeviceBuffer) V {
            return .{ .buffer = b, .len = b.len };
        }
        /// Place a contiguous projection in a strided column range with one device copy.
        pub fn copyPacked(g: *Self, out: Tensor, col: usize, y: Tensor) !void {
            const b = g.backend;
            try b.enter();
            if (out.buffer.d != b.driver or y.buffer.d != b.driver) return error.Qwen4DeviceContext;
            const copy = try @import("cuda_packed_copy.zig").packedCopy(C.abi.Memcpy2D, out, col, y);
            if (g.copy_cols != null) return g.copyCols(out, col, y);
            try b.driver.check(b.driver.api.cuMemcpy2DAsync_v2(&copy, b.stream.handle), "qwen4 projection pack");
        }
        /// Group two compatible EXL3 projections. A refusal queues no work.
        pub fn pairedExperts(g: *Self, arena: *Scratch, layer: usize, l: *const Model.Layer, x: Tensor, logits: Tensor) !?Tensor {
            try g.backend.checkHealthy();
            if (Exl3 == void or g.trace != null or g.profile != null or x.rows == 0 or x.rows > 16) return null;
            const e = if (g.exl3) |*v| v else return null;
            if (e.lane == null) return null;
            return e.parallel(g, arena, layer, l.dense orelse return null, l.shared_router orelse return null, x, logits);
        }
        pub fn utqSharedSwiglu(g: *Self, gate: Model.Matrix, up: Model.Matrix, x: Tensor, out: Tensor) !bool {
            return if (UtqWeights != void) (if (g.utq) |*u| u.sharedGateUpSwigluM1(g.backend.stream, gate, up, x, out) else false) else false;
        }
        pub fn projectPair(g: *Self, a: Model.Matrix, b: Model.Matrix, x: Tensor, ya: Tensor, yb: Tensor) !bool {
            if (UtqWeights != void) if (g.utq) |*u| if (try u.projectPair(g.backend.stream, a, b, x, ya, yb)) return true;
            if (Exl3 == void or a.exl3_halves == 0 or b.exl3_halves == 0 or x.rows > 16 or ya.rows != x.rows or yb.rows != x.rows or ya.width != a.params.n or yb.width != b.params.n) return false;
            return if (g.exl3) |*v| v.projectPair(g.backend.stream, a, b, x, ya, yb) else false;
        }
        pub fn planFor(b: *B, c: *const cfg.Config, weights: u64, o: @import("native_admission.zig").Options, p: *cfg.Problem) !@import("native_admission.zig").Plan {
            return addProjectionPlan(b, c, o, try @import("native_admission.zig").Plan.make(c, .cuda, weights, o, p));
        }
        pub fn planForRotation(b: *B, c: *const cfg.Config, weights: u64, layout: @import("state_layout.zig").Layout, o: @import("native_admission.zig").Options, p: *cfg.Problem) !@import("native_admission.zig").Plan {
            return addProjectionPlan(b, c, o, try @import("native_admission.zig").Plan.makeWithRotation(c, .cuda, weights, layout, o.window, 0, o, p));
        }
        fn addProjectionPlan(b: *B, c: *const cfg.Config, o: @import("native_admission.zig").Options, admitted: @import("native_admission.zig").Plan) !@import("native_admission.zig").Plan {
            var plan = admitted;
            const fast = @import("cuda_fast_projection.zig").selected(c, try Projection.Kernels.fastOverride(@import("sys").environment.rawText("TF_QWEN4_FAST_PROJ")));
            const projection = try @import("cuda_projection_memory.zig").Plan.fit(c, fast, o.budget - plan.device - (if (o.shared_pool) o.embedding.pinned else 0));
            plan.auxiliary = try std.math.add(usize, plan.auxiliary, projection.bytes());
            plan.device = try std.math.add(u64, plan.device, projection.bytes());
            b.projection = projection;
            return plan;
        }
        /// Actual optional device bytes, distinct from the admission reservation for later first-use copies.
        pub fn projectionBytes(g: *const Self) usize {
            return (if (g.wide_x) |v| v.len else @as(usize, 0)) +
                (if (g.split_sums) |v| v.len else @as(usize, 0)) + g.regrouped_bytes;
        }
        pub fn pendingProjectionReservation(g: *const Self) usize {
            return g.projection_memory.cache -| g.regrouped_bytes;
        }
        /// Regroup each matrix on its first wide pass.
        fn regroupedFor(g: *Self, w: *const Model.Matrix, p: core.weight_only.Params) !?*const C.DeviceBuffer {
            return @import("cuda_projection_memory.zig").regroupedFor(C, Projection.View, g, &w.weight, p);
        }
        pub fn projectPacked(g: *Self, matrices: []const Model.Matrix, x: Tensor, out: Tensor) !bool {
            if (g.prompt_active) {
                const prompt = if (g.prompt) |*k| k else return error.Qwen4PromptFormat;
                var col: usize = 0;
                for (matrices) |w| {
                    try prompt.encode(g.backend, w, x, out, col);
                    col += @intCast(w.params.n);
                }
                if (col != out.width) return error.Qwen4ProjectionShape;
                return true;
            }
            for (matrices) |m| if (m.mtp_bf16) return false;
            return if (UtqWeights != void and g.trace == null) (if (g.utq) |*u| u.projectPacked(g, matrices, x, out) else false) else false;
        }
        pub fn project(g: *Self, w: Model.Matrix, x: Tensor, y: Tensor) !void {
            var p = w.params;
            p.rows = @intCast(x.rows);
            if (y.rows != x.rows or y.width != w.params.n) return error.Qwen4ProjectionShape;
            if (g.prompt_active) return g.prompt.?.encode(g.backend, w, x, y, 0);
            if (UtqWeights != void and w.isUtq()) return (if (g.utq) |*v| v else return error.MissingUtqWeights).project(g.backend.stream, w, x, y);
            if (UtqWeights != void and !w.mtp_bf16 and w.params.format == .bf16) if (g.utq) |*u| if (!u.in_verify and try u.projectBf16Wide(g.backend.stream, w, x, y)) return;
            if (Fitq != void and w.isFitq()) return (if (g.fitq) |*v| v else return error.MissingFitq).project(g.backend.stream, w, x, y);
            if (Exl3 != void and w.exl3_halves != 0) return (if (g.exl3) |*v| v else return error.Qwen4RoutedLayer).project(g.backend.stream, w, x, y);
            if (x.rows > projection_rows) return error.Qwen4ProjectionShape;
            const input, const out = .{ try view(Projection.View, &x), try view(Projection.View, &y) };
            const weight, const scales, const biases = .{ raw(Projection.View, &w.weight), raw(Projection.View, &w.scales), raw(Projection.View, &w.biases) };
            const proj = &g.projection.?;
            if (g.wide_x) |*scratch| {
                if (g.split_sums) |*sums| if (try proj.encodeSplit(g.backend.stream, p, input, weight, scales, biases, out, raw(Projection.View, scratch), raw(Projection.View, sums))) return;
                const copy = try g.regroupedFor(&w, p);
                if (try proj.encodeWide(g.backend.stream, p, input, weight, scales, biases, out, raw(Projection.View, scratch), if (copy) |v| raw(Projection.View, v) else null)) return;
            }
            if (g.verify_projection) return proj.encodeVerify(g.backend.stream, p, input, weight, scales, biases, out);
            return proj.encode(g.backend.stream, p, input, weight, scales, biases, out);
        }
        /// Copy all projected columns in one launch or fall back to row copies.
        pub fn packColumns(g: *Self, y: Tensor, out: Tensor, col: usize) !bool {
            return HcOptMod.packColumns(C, g, y, out, col);
        }
        const HcnRows = @import("cuda_hcn_rows.zig");
        const HcnPair = HcnRows.Pair(C);
        pub fn hasHcnRows(g: *const Self) bool {
            return g.hcn_rows != null;
        }
        fn utqPrefill(g: *const Self) bool {
            return UtqWeights != void and g.utq != null and !g.utq.?.in_verify;
        }
        /// Select both stages before normalization so a rejected pair uses the original graph from the start.
        pub fn hcnPair(g: *const Self, w: *const Model.Hc, h: Tensor, scratch: *const Scratch, inject: bool) ?HcnPair {
            if (g.utqPrefill()) return null;
            const utq_verify = UtqWeights != void and g.utq != null and g.utq.?.in_verify;
            return HcnRows.select(C, g.hcn_rows.?, w, h, scratch, inject, utq_verify);
        }
        pub fn hcnRows(g: *Self, pair: HcnPair, w: *const Model.Hc, normed: Tensor, low: Tensor, gates: ?Tensor, mixed: Tensor) !void {
            return HcnRows.launchPair(C, g.backend.stream, pair, w, normed, low, gates, mixed);
        }
        pub fn canHcnDownAct(g: *const Self, w: Model.Matrix, normed: Tensor, streams: usize) bool {
            return !g.prompt_active and !g.utqPrefill() and HcnRows.canDownAct(g.hcn_downact != null, projection_rows, w, normed, streams);
        }
        pub fn hcnDownAct(g: *Self, w: Model.Matrix, normed: Tensor, low: Tensor) !void {
            return HcnRows.launchDownAct(C, g.hcn_downact.?, g.backend.stream, w, normed, low);
        }
        pub fn canHcnDownInject(g: *const Self, w_down: Model.Matrix, w_inj: Model.Matrix, normed: Tensor, streams: usize) bool {
            return !g.prompt_active and !g.utqPrefill() and HcnRows.canDownInject(g.hcn_down_inject != null, projection_rows, w_down, w_inj, normed, streams);
        }
        pub fn hcnDownInject(g: *Self, w_down: Model.Matrix, w_inj: Model.Matrix, normed: Tensor, low: Tensor, inj: Tensor) !void {
            return HcnRows.launchDownInject(C, g.hcn_down_inject.?, g.backend.stream, w_down, w_inj, normed, low, inj);
        }
        pub fn canHcnUpMix(g: *const Self, w: Model.Matrix, low: Tensor, normed: Tensor, streams: usize) bool {
            return !g.prompt_active and !g.utqPrefill() and HcnRows.canUpMix(g.hcn_k256 != null, projection_rows, w, low, normed, streams);
        }
        pub fn hcnUpMix(g: *Self, w: Model.Matrix, low: Tensor, normed: Tensor, mixed: Tensor) !void {
            return HcnRows.launchUpMix(C, g.hcn_k256.?, g.backend.stream, w, low, normed, mixed);
        }
        pub fn supportsFusedArgmax(g: *const Self, w: Model.Matrix) bool {
            if (w.isFitq() or w.isUtq()) return false;
            const proj = g.projection orelse return false;
            return proj.supportsFusedArgmax(w.params);
        }
        pub fn projectArgmax(g: *Self, scratch: *Scratch, w: Model.Matrix, x: Tensor, out_buffer: C.DeviceBuffer, out_offset: usize) !void {
            var p = w.params;
            p.rows = @intCast(x.rows);
            if (x.width != w.params.k or x.kind != .bf16) return error.Qwen4ProjectionShape;
            const xv = try view(Projection.View, &x);
            const wv = raw(Projection.View, &w.weight);
            const rx: core.weight_only.Range = .{ .address = try std.math.add(usize, @intCast(x.buffer.ptr), x.offset), .len = xv.len };
            const rw: core.weight_only.Range = .{ .address = @intCast(w.weight.ptr), .len = wv.len };
            const plan = try core.weight_only.argmaxPlan(p, rx, rw);
            const mark = scratch.used;
            defer scratch.rewind(mark) catch unreachable;
            const parts = try scratch.take(1, plan.parts_u32_cuda, .i32);
            const out_bytes = try std.math.mul(usize, x.rows, 4);
            const ob = out_buffer;
            const ov: Projection.View = .{ .buffer = &ob, .offset = out_offset, .len = out_bytes };
            try g.projection.?.encodeArgmax(g.backend.stream, p, xv, wv, try view(Projection.View, &parts), ov);
        }
        pub fn copyCols(g: *Self, out: Tensor, col: usize, y: Tensor) !void {
            if (y.rows > 1 and y.kind == .bf16 and out.kind == .bf16) if (g.copy_cols) |f| {
                var args: C.Args = .{};
                args.add(try y.buffer.at(y.offset));
                args.add(@as(c_longlong, @intCast(y.width)));
                args.add(try out.buffer.at(out.offset + col * 2));
                args.add(@as(c_longlong, @intCast(out.width)));
                args.add(@as(c_int, @intCast(y.width)));
                return C.launch.launch(f, .{ .grid = .{ .x = @intCast((y.width + 255) / 256), .y = @intCast(y.rows) }, .block = .{ .x = 256 } }, g.backend.stream, &args);
            };
            for (0..y.rows) |r| try g.backend.copy(out.buffer, out.offset + (r * out.width + col) * 2, y.buffer, y.offset + r * y.width * 2, y.width * 2);
        }
        /// One launch for the prompt residual writeback and next MLP norm, gated like WideHc on prompt_active.
        pub fn canPromptBranchNorm(g: *const Self) bool {
            return g.prompt_active and g.c.hidden == 2048 and g.c.streams == 4 and
                g.prompt != null and g.prompt.?.hc_norm != null;
        }
        pub fn promptBranchNorm(g: *Self, h: Tensor, branch: Tensor, injection: Tensor, n: Model.Norm, out: Tensor, eps: f32) !void {
            try WideHc.branchNorm(g, g.prompt.?.hc_norm.?, h, branch, injection, n, out, eps);
        }
        pub fn hcNorm(g: *Self, n: Model.Norm, x: Tensor, sums: Tensor, y: Tensor, eps: f32) !void {
            if (g.prompt_active) return WideHc.hcNorm(g, n, x, sums, y, eps);
            if (!n.prepared) return error.Qwen4NormNotPrepared;
            if (g.trace == null and try g.hc_opt.launchHcNorm(g.backend.stream, x, n.buffer, y, eps)) return;
            var from: usize = 0;
            while (from < x.rows) : (from += 128) {
                const chunk = @min(@as(usize, 128), x.rows - from);
                const xs, const ss, const ys = .{ try x.subRows(from, chunk), try sums.subRows(from, chunk), try y.subRows(from, chunk) };
                const p: @import("hc_layout.zig").Call = .{ .rows = chunk, .eps = eps };
                try g.hc.?.encode(g.backend.stream, .sum, p, &.{ try view(Hc.View, &xs), try view(Hc.View, &ss) });
                try g.hc.?.encode(g.backend.stream, .norm, p, &.{ try view(Hc.View, &xs), try view(Hc.View, &ss), raw(Hc.View, &n.buffer), try view(Hc.View, &ys) });
            }
        }
        pub fn rmsNorm(g: *Self, n: Model.Norm, x: Tensor, y: Tensor, eps: f32) !void {
            if (Norms == void) return error.Qwen4NormNotPrepared;
            if (!n.prepared) return error.Qwen4NormNotPrepared;
            if (x.kind != .bf16 or y.kind != .bf16 or x.rows != y.rows or x.width != y.width) return error.Qwen4HcGeometry;
            if (g.norms == null) g.norms = try Norms.load(g.backend.driver);
            try g.norms.?.rms(g.backend.stream, try x.buffer.at(x.offset), .bf16, n.buffer.ptr, try y.buffer.at(y.offset), .bf16, x.rows, x.width, eps);
        }
        pub fn hcActivation(g: *Self, x: Tensor, y: Tensor, streams: usize, injection: bool) !void {
            if (g.prompt_active) return WideHc.hcActivation(g, x, y, streams, injection);
            if (try HcOpt.launchWideAct(g, x, y, streams, injection)) return;
            var from: usize = 0;
            while (from < x.rows) : (from += 128) {
                const n = @min(@as(usize, 128), x.rows - from);
                try g.activation.?.encode(g.backend.stream, .{ .rows = @intCast(n), .cols = @intCast(x.width), .streams = @intCast(streams), .injection = @intFromBool(injection) }, try view(Activation.View, &try x.subRows(from, n)), try view(Activation.View, &try y.subRows(from, n)));
            }
        }
        pub fn hcMix(g: *Self, up: Tensor, x: Tensor, y: Tensor, sums: Tensor) !void {
            if (g.prompt_active) return WideHc.hcMix(g, up, x, y, sums);
            if (try HcOpt.launchWideMix(g, up, x, y, sums)) return;
            var from: usize = 0;
            while (from < x.rows) : (from += 128) {
                const n = @min(@as(usize, 128), x.rows - from);
                try g.hc.?.encode(g.backend.stream, .mix, .{ .rows = n }, &.{ try view(Hc.View, &try up.subRows(from, n)), try view(Hc.View, &try x.subRows(from, n)), try view(Hc.View, &try y.subRows(from, n)), try view(Hc.View, &try sums.subRows(from, n)) });
            }
        }
        pub fn writeback(g: *Self, x: Tensor, branch: Tensor, injection: Tensor, y: Tensor) !void {
            if (g.prompt_active) return WideHc.writeback(g, x, branch, injection, y);
            if (try HcOpt.launchWidePointwise(g, x, branch, try injection.buffer.at(injection.offset), y, g.c.hidden, g.c.streams, 0, 0, 0)) return;
            var from: usize = 0;
            while (from < x.rows) : (from += 128) {
                const n = @min(@as(usize, 128), x.rows - from);
                try g.pointwise.?.encode(g.backend.stream, .{ .rows = @intCast(n), .hidden = @intCast(g.c.hidden), .streams = @intCast(g.c.streams), .op = .branch, .round_mid = g.rounding }, .{ try view(Pointwise.View, &try x.subRows(from, n)), try view(Pointwise.View, &try branch.subRows(from, n)), try view(Pointwise.View, &try injection.subRows(from, n)), try view(Pointwise.View, &try y.subRows(from, n)) });
            }
        }
        pub fn swiglu(g: *Self, gate: Tensor, up: Tensor, y: Tensor) !void {
            if (g.prompt_active) return WideHc.swiglu(g, gate, up, y);
            if (try HcOpt.launchWideSwiglu(g, gate, up, y)) return;
            var from: usize = 0;
            while (from < gate.rows) : (from += 128) {
                const n = @min(@as(usize, 128), gate.rows - from);
                try g.hc.?.encode(g.backend.stream, .act, .{ .rows = n, .width = gate.width }, &.{ try view(Hc.View, &try gate.subRows(from, n)), try view(Hc.View, &try up.subRows(from, n)), try view(Hc.View, &try y.subRows(from, n)) });
            }
        }
        pub fn range(g: *Self, b: C.DeviceBuffer, offset: usize, len: usize) !core.weight_only.Range {
            if (b.d != g.backend.driver) return error.Qwen4DeviceContext;
            if (offset > b.len or len > b.len - offset) return error.Qwen4StateRange;
            return .{ .address = try std.math.add(usize, @intCast(b.ptr), offset), .len = len };
        }
        pub fn note(g: *Self, layer: usize, scope: []const u8, node: []const u8, v: anytype, rows: usize, width: usize, element: @import("node_trace.zig").Kind, first: usize) !void {
            const sink = g.trace orelse return;
            var key: [192]u8 = undefined;
            const buffer = if (@TypeOf(v.buffer) == C.DeviceBuffer) v.buffer else v.buffer.*;
            try sink.view(try @import("node_trace.zig").label(&key, layer, scope, node), .{ .buffer = buffer, .offset = v.offset }, rows, width, element, first);
        }
        /// Fall back to saveConvCols/queued copies for older images, unaligned spans or overlapping state.
        pub fn saveConv(g: *Self, p: @import("cuda_gdn.zig").Params, dest: anytype, projection: anytype, prior: anytype) !void {
            const gdn = @import("cuda_gdn.zig");
            const f = g.gdn_save orelse return gdn.saveConvCols(C, g.copy_cols, g.backend, p, dest, projection, prior);
            const z = try gdn.sizes(p);
            const bytes = try gdn.convExtent(p, z.conv_state);
            if (dest.len < bytes or projection.len < z.projection or prior.len < z.conv_state) return error.Qwen4GdnBuffer;
            const d = try g.range(dest.buffer, dest.offset, bytes);
            const x = try g.range(projection.buffer, projection.offset, z.projection);
            const c = try g.range(prior.buffer, prior.offset, z.conv_state);
            const plan = gdn.savePlan(p, z, d, x, c) orelse return gdn.saveConvCols(C, g.copy_cols, g.backend, p, dest, projection, prior);
            var args: C.Args = .{};
            inline for (.{ @as(u64, @intCast(d.address)), @as(u64, @intCast(x.address)), @as(u64, @intCast(c.address)), plan.stride, plan.input_stride, plan.width }) |v| args.add(v);
            try C.launch.launch(f, .{ .grid = .{ .x = @intCast(p.rows) }, .block = .{ .x = 1024 } }, g.backend.stream, &args);
        }
        pub fn delta(g: *Self, w: Model.Linear, state: anytype, layer: usize, x: Tensor, y: Tensor, sums: Tensor) !void {
            return StateOps.deltaStrip(g, w, state, layer, x, y, sums, null);
        }
        pub fn deltaStrip(g: *Self, w: Model.Linear, state: anytype, layer: usize, x: Tensor, y: Tensor, sums: Tensor, strip: ?Tensor) !void {
            return StateOps.deltaStrip(g, w, state, layer, x, y, sums, strip);
        }
        const GdnFrames = @import("cuda_gdn_frames.zig").Frames(Self, Model, Tensor, Scratch);
        pub const prepareRecurrent = GdnFrames.prepareRecurrent;
        pub fn indexed(g: *Self, scratch: *Scratch, w: Model.Indexed, state: anytype, layer: usize, x: Tensor, y: Tensor) !void {
            return g.indexedImpl(scratch, w, state, layer, x, y);
        }
        pub fn cacheIndexed(g: *Self, scratch: *Scratch, w: Model.Indexed, state: anytype, x: Tensor) !void {
            return g.indexedImpl(scratch, w, state, 0, x, null);
        }
        fn indexedImpl(g: *Self, scratch: *Scratch, w: Model.Indexed, state: anytype, layer: usize, x: Tensor, output: ?Tensor) !void {
            return StateOps.indexedImpl(g, scratch, w, state, layer, x, output);
        }
        pub fn stagePle(g: *Self, a: std.mem.Allocator, weights: anytype, w: Model.Ple, tokens: []const u32, embedding: Tensor, offset: usize, problem: *cfg.Problem) !void {
            return @import("cuda_ple_rows.zig").stage(C, g, a, weights, w, tokens, embedding, offset, problem);
        }
        pub fn ple(g: *Self, scratch: *Scratch, w: Model.Ple, state: anytype, layer: usize, projections: Tensor, h: Tensor, gated: Tensor, normed: Tensor, cin: Tensor) !void {
            return StateOps.ple(g, scratch, w, state, layer, projections, h, gated, normed, cin);
        }
    };
}
