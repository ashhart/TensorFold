//! CUDA implements the same dense graph and raw weight products on the engine's own driver and inference stream.
const std = @import("std");
const cfg = @import("config.zig");
const core = @import("core");
pub fn Gpu(comptime C: type) type {
    const B = @import("cuda_storage.zig").Backend(C);
    const Model = @import("model.zig").Model(B);
    const Scratch = @import("arena.zig").Arena(B);
    const Tensor = Scratch.Tensor;
    const Routed = if (@hasDecl(C, "tfq5")) @import("cuda_experts.zig").Experts(C) else void;
    const Tfp6 = if (@hasDecl(C, "tfq6")) @import("cuda_tfq6_experts.zig").Experts(C) else void;
    const Exlr8 = if (@hasDecl(C, "exlr8")) @import("cuda_exlr8.zig").Experts(C) else void;
    const Exl3 = if (@hasDecl(C, "exl3_experts")) @import("cuda_exl3.zig").Weights(C) else void;
    const SafetensorsMoe = if (@hasDecl(C, "experts") and @hasDecl(C, "grouped") and @hasDecl(C, "modelopt")) @import("cuda_safetensors_experts.zig").Experts(C) else void;
    const Norms = if (@hasDecl(C, "norms")) C.norms.Norms else void;
    const Projection = core.weight_only_cuda_adapter(core.weight_only, C);
    const Activation = core.hc_activation_cuda_adapter(core.hc_activation, C);
    const Pointwise = core.hc_pointwise_cuda_adapter(core.hc_pointwise, C);
    const Hc = @import("cuda_hc.zig").Kernels(C);
    const Gdn = @import("cuda_gdn.zig").Kernels(C);
    const Attention = @import("cuda_attention.zig").Kernels(C);
    const Ple = @import("cuda_ple.zig").Kernels(C);
    return struct {
        const Self = @This();
        pub const Storage = B;
        pub const kind: @import("native_admission.zig").Backend = .cuda;
        pub const projection_rows = core.weight_only.max_rows; // Ops.project slices longer calls
        /// The ANE prompt share exists only on the Metal backend.
        pub const has_ane = false;
        pub const Images = struct { projection: []const u8, hc_scalar: []const u8, hc: []const u8, gdn: []const u8, attention: []const u8, batch: []const u8, ple: []const u8 };
        verifier_plan: @import("verifier_plan.zig").Plan = .{},
        ple_history: @import("ple_prefill.zig").History = .{},
        experts: ?Routed = null,
        tfp6: ?Tfp6 = null,
        exlr8: ?Exlr8 = null,
        exl3: ?Exl3 = null,
        safetensors_moe: ?SafetensorsMoe = null,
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
        copy_cols: ?C.Function = null,
        last_state_only: bool = false,
        gdn_save: ?C.Function = null,
        /// Fast projections by format, log2 rows and direction (down with injection, up with mix).
        hcn_rows: ?[2][5][2]C.Function = null,
        gdn: ?Gdn = null,
        attention: ?Attention = null,
        lexical: ?Ple = null,
        /// TF_PLE_READAHEAD: advise PLE row pages before reading them (0 turns it off; default on).
        ple_readahead: bool = true,
        /// TF_QWEN4_PLE_HOST_MIB: the cap on mapped PLE table pages row reads keep resident (null: unbounded).
        ple_bound: ?*@import("ple_bound.zig").Bound = null,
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
        pub fn supportsLastStateOnly(g: *const Self) bool {
            return SafetensorsMoe != void and g.safetensors_moe != null;
        }
        pub fn load(a: std.mem.Allocator, b: *B, c: *const cfg.Config, p: *cfg.Problem, images: Images, rounding: core.hc_pointwise.Rounding) !Self {
            try b.enter();
            if (b.stream.d != b.driver) return error.Qwen4DeviceContext;
            _ = try @import("native_admission.zig").check(c, .cuda, p);
            var out: Self = .{ .backend = b, .c = c, .rounding = rounding, .regrouped_a = a };
            errdefer out.drop();
            out.projection_memory = b.projection orelse .{ .fast = try core.weight_only.fastProjEnabled() };
            out.projection = try Projection.Kernels.loadWithOptions(b.driver, images.projection, false, .{
                .fast = out.projection_memory.fast,
                .fused_argmax = try core.weight_only.fusedArgmaxEnabled(),
            });
            if (out.projection.?.hasWide() and out.projection_memory.wide_x > 0)
                out.wide_x = try C.DeviceBuffer.alloc(b.driver, out.projection_memory.wide_x);
            if (out.projection.?.hasSplit() and out.projection_memory.split_sums > 0)
                out.split_sums = try C.DeviceBuffer.alloc(b.driver, out.projection_memory.split_sums);
            if (out.projection.?.fast_enabled) {
                out.pack_columns = try out.projection.?.optionalFunction("tf_qwen4_pack_columns");
                if (out.pack_columns) |f| if (try f.attribute(.max_threads_per_block) < 256) {
                    out.pack_columns = null;
                };
            }
            out.activation = try Activation.Kernels.load(b.driver, images.hc_scalar, false);
            if (out.activation.?.module.function("tf_qwen4_gdn_save_conv") catch null) |f| {
                if ((f.attribute(.max_threads_per_block) catch 0) >= 1024) out.gdn_save = f;
            }
            if (c.hidden == 2048 and c.streams == 4 and c.lowrank == 256) {
                out.hcn_k256 = out.projection.?.module.function("tf_qwen4_hcn_upmix_k256") catch null;
                out.hcn_downact = out.activation.?.module.function("tf_qwen4_hcn_downact_k256") catch null;
                if (out.projection.?.fast_enabled) out.hcn_rows = hcnRowKernels(&out.projection.?.module);
            }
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
        pub fn loadExperts(g: *Self, a: std.mem.Allocator, io: std.Io, dir: []const u8, rows: usize, p: *cfg.Problem) !void {
            if (Routed == void) return error.Qwen4RoutedLayer;
            g.experts = try Routed.load(a, io, dir, g, rows, p);
        }
        pub fn loadExlr8(g: *Self, a: std.mem.Allocator, source: *const @import("exlr8_experts.zig").Source) !void {
            if (Exlr8 == void) return error.Qwen4RoutedLayer;
            g.exlr8 = try Exlr8.load(a, g, source);
        }
        pub fn exl3Bytes(reader: *@import("reader.zig").Reader, c: *const cfg.Config, rows: usize) !usize {
            if (Exl3 == void) return error.Qwen4RoutedLayer;
            return Exl3.bytes(reader, c, rows);
        }
        pub fn loadExl3(g: *Self, a: std.mem.Allocator, reader: *@import("reader.zig").Reader, matrices: anytype, rows: usize, p: *cfg.Problem) !void {
            if (Exl3 == void) return error.Qwen4RoutedLayer;
            g.exl3 = try Exl3.load(a, reader, g, matrices, rows, p);
        }
        pub fn usesSafetensorsMoe(reader: *const @import("reader.zig").Reader, c: *const cfg.Config) bool {
            return SafetensorsMoe != void and SafetensorsMoe.matches(reader, c);
        }
        pub fn safetensorsMoeBytes(reader: *const @import("reader.zig").Reader, c: *const cfg.Config, rows: usize, p: *cfg.Problem) !usize {
            if (SafetensorsMoe == void) return error.Qwen4RoutedLayer;
            return SafetensorsMoe.bytes(reader, c, rows, p);
        }
        pub fn loadSafetensorsMoe(g: *Self, a: std.mem.Allocator, reader: *@import("reader.zig").Reader, rows: usize, p: *cfg.Problem) !void {
            if (SafetensorsMoe == void) return error.Qwen4RoutedLayer;
            g.safetensors_moe = try SafetensorsMoe.load(a, reader, g, rows, p);
        }
        pub fn usesTfp6(_: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
            return Tfp6 != void and @import("cuda_tfq6_pack.zig").marked(io, dir);
        }
        pub fn tfp6Bytes(_: anytype, a: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const cfg.Config, rows: usize, p: *cfg.Problem) !usize {
            if (Tfp6 == void) return error.Qwen4RoutedLayer;
            return Tfp6.bytes(a, io, dir, c, rows, p);
        }
        pub fn loadTfp6(g: *Self, a: std.mem.Allocator, io: std.Io, dir: []const u8, rows: usize, budget: usize, p: *cfg.Problem) !void {
            if (Tfp6 == void) return error.Qwen4RoutedLayer;
            g.tfp6 = try Tfp6.load(a, io, dir, g, rows, budget, p);
        }
        pub fn sharedExpertForward(g: *Self, layer: usize, x: Tensor, acts: Tensor, out: Tensor) !void {
            if (Tfp6 == void) return error.Qwen4RoutedLayer;
            const packed_experts = if (g.tfp6) |*v| v else return error.Qwen4RoutedLayer;
            try packed_experts.shared(g, layer, x, acts, out);
        }
        pub fn expertsForward(g: *Self, layer: usize, x: Tensor, logits: Tensor, shared_gate: Tensor, shared: Tensor, picks: Tensor, weights: Tensor, acts: Tensor, expert_out: Tensor, y: Tensor) !void {
            if (Exl3 != void) if (g.exl3) |*v|
                return v.forward(g.backend.stream, layer, x, logits, shared_gate, shared, picks, weights, y);
            if (SafetensorsMoe != void) if (g.safetensors_moe) |*v|
                return v.forward(g, layer, x, logits, shared_gate, shared, picks, weights, acts, expert_out, y);
            if (Exlr8 != void) if (g.exlr8) |*v|
                return v.forward(g, layer, x, logits, shared_gate, shared, picks, weights, acts, expert_out, y);
            if (Tfp6 != void) if (g.tfp6) |*v|
                return v.forward(g, layer, x, logits, shared_gate, shared, picks, weights, acts, expert_out, y);
            if (Routed == void) return error.Qwen4RoutedLayer;
            try g.experts.?.forward(g, layer, x, logits, shared_gate, shared, picks, weights, acts, expert_out, y);
        }
        fn drop(g: *Self) void {
            g.backend.checkHealthy() catch @panic("CUDA completion unproved; owner retained");
            if (Exlr8 != void) if (g.exlr8) |*e| e.deinit();
            if (Routed != void) if (g.experts) |*e| e.deinit();
            if (Tfp6 != void) if (g.tfp6) |*e| e.deinit();
            if (SafetensorsMoe != void) if (g.safetensors_moe) |*e| e.deinit();
            if (Exl3 != void) if (g.exl3) |*e| e.deinit();
            if (Norms != void) if (g.norms) |*n| n.unload();
            inline for (.{ "lexical", "gdn", "hc", "pointwise", "activation", "projection" }) |field| if (@field(g, field)) |*k| k.module.unload();
            if (g.attention) |*k| {
                k.batch.unload();
                k.attention.unload();
            }
            if (g.rope) |b| g.backend.release(b);
            if (g.wide_x) |b| g.backend.release(b);
            if (g.split_sums) |b| g.backend.release(b);
            var copies = g.regrouped.valueIterator();
            while (copies.next()) |b| g.backend.release(b.*);
            if (g.regrouped_a) |a| g.regrouped.deinit(a);
            if (g.marks) |*m| for (m) |*e| e.deinit();
            if (g.ple_bound) |bound| bound.destroy();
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
        /// Group two compatible EXL3 projections. A refusal queues no work.
        pub fn pairedExperts(g: *Self, arena: *Scratch, layer: usize, l: *const Model.Layer, x: Tensor, logits: Tensor) !?Tensor {
            try g.backend.checkHealthy();
            if (Exl3 == void or g.trace != null or g.profile != null) return null;
            const e = if (g.exl3) |*v| v else return null;
            if (e.lane == null or x.rows == 0 or x.rows > 16) return null;
            const dense = l.dense orelse return null;
            const router = l.shared_router orelse return null;
            return e.parallel(g, arena, layer, dense, router, x, logits);
        }
        pub fn projectPair(g: *Self, a: Model.Matrix, b: Model.Matrix, x: Tensor, ya: Tensor, yb: Tensor) !bool {
            if (Exl3 == void) return false;
            if (a.exl3_halves == 0 or b.exl3_halves == 0 or x.rows > 16) return false;
            if (ya.rows != x.rows or yb.rows != x.rows or ya.width != a.params.n or yb.width != b.params.n) return false;
            const exl3 = if (g.exl3) |*v| v else return false;
            return exl3.projectPair(g.backend.stream, a, b, x, ya, yb);
        }
        pub fn planFor(b: *B, c: *const cfg.Config, weights: u64, o: @import("native_admission.zig").Options, p: *cfg.Problem) !@import("native_admission.zig").Plan {
            var plan = try @import("native_admission.zig").Plan.make(c, .cuda, weights, o, p);
            const projection = try @import("cuda_projection_memory.zig").Plan.fit(c, try core.weight_only.fastProjEnabled(), o.budget - plan.device - (if (o.shared_pool) o.embedding.pinned else 0));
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
        /// Regroup each matrix on its first wide pass.
        fn regroupedFor(g: *Self, w: *const Model.Matrix, p: core.weight_only.Params) !?*const C.DeviceBuffer {
            return @import("cuda_projection_memory.zig").regroupedFor(C, Projection.View, g, &w.weight, p);
        }
        pub fn project(g: *Self, w: Model.Matrix, x: Tensor, y: Tensor) !void {
            var p = w.params;
            p.rows = @intCast(x.rows);
            if (y.rows != x.rows or y.width != w.params.n) return error.Qwen4ProjectionShape;
            if (Exl3 != void and w.exl3_halves != 0) {
                const exl3 = if (g.exl3) |*v| v else return error.Qwen4RoutedLayer;
                return exl3.project(g.backend.stream, w, x, y);
            }
            if (x.rows > projection_rows) return error.Qwen4ProjectionShape;
            if (g.wide_x) |*scratch| {
                if (g.split_sums) |*sums| {
                    if (try g.projection.?.encodeSplit(g.backend.stream, p, try view(Projection.View, &x), raw(Projection.View, &w.weight), raw(Projection.View, &w.scales), raw(Projection.View, &w.biases), try view(Projection.View, &y), raw(Projection.View, scratch), raw(Projection.View, sums))) return;
                }
                const copy = try g.regroupedFor(&w, p);
                if (try g.projection.?.encodeWide(g.backend.stream, p, try view(Projection.View, &x), raw(Projection.View, &w.weight), raw(Projection.View, &w.scales), raw(Projection.View, &w.biases), try view(Projection.View, &y), raw(Projection.View, scratch), if (copy) |v| raw(Projection.View, v) else null)) return;
            }
            try g.projection.?.encode(g.backend.stream, p, try view(Projection.View, &x), raw(Projection.View, &w.weight), raw(Projection.View, &w.scales), raw(Projection.View, &w.biases), try view(Projection.View, &y));
        }
        /// Copy all projected columns in one launch or fall back to row copies.
        pub fn packColumns(g: *Self, y: Tensor, out: Tensor, col: usize) !bool {
            if (!g.projection.?.fast_enabled) return false;
            const f = g.pack_columns orelse return false;
            if (y.kind != .bf16 or out.kind != .bf16 or y.rows == 0 or y.rows != out.rows or y.width == 0 or col > out.width or y.width > out.width - col) return error.Qwen4ProjectionShape;
            const from = try g.range(y.buffer, y.offset, try y.bytes());
            const to = try g.range(out.buffer, out.offset, try out.bytes());
            var args: C.Args = .{};
            args.add(@as(u64, @intCast(from.address)));
            args.add(@as(u64, @intCast(to.address)));
            args.add(@as(c_int, @intCast(y.width)));
            args.add(@as(c_int, @intCast(out.width)));
            args.add(@as(c_int, @intCast(col)));
            try C.launch.launch(f, .{ .grid = .{ .x = @intCast((y.width + 255) / 256), .y = @intCast(y.rows) }, .block = .{ .x = 256 } }, g.backend.stream, &args);
            return true;
        }
        fn hcnRowKernels(m: *const C.Module) ?[2][5][2]C.Function {
            var fns: [2][5][2]C.Function = undefined;
            inline for (.{ "bf16", "f16" }, 0..) |format, f| inline for (.{ "1", "2", "4", "8", "16" }, 0..) |rm, i| {
                fns[f][i][0] = m.function("tf_qwen4_hcn_downinj_" ++ format ++ "_m" ++ rm) catch return null;
                fns[f][i][1] = m.function("tf_qwen4_hcn_upmix_" ++ format ++ "_m" ++ rm) catch return null;
            };
            return fns;
        }
        /// The row kernels' weight format index: whole BF16 or F16 matrices at a 16-byte aligned address.
        fn hcnRowFormat(w: Model.Matrix) ?usize {
            if (w.exl3_halves != 0 or w.params.group != 64 or @as(usize, @intCast(w.weight.ptr)) & 15 != 0) return null;
            return switch (w.params.format) {
                .bf16 => 0,
                .f16 => 1,
                else => null,
            };
        }
        /// The row kernel of `rows` rows a block: 1, 2, 4, 8 or 16.
        fn hcnRowIndex(rows: usize) usize {
            return if (rows == 1) 0 else if (rows == 2) 1 else if (rows <= 4) 2 else if (rows <= 8) 3 else 4;
        }
        fn hcnRowsFit(g: *const Self, x: Tensor, width: usize) bool {
            return g.hcn_rows != null and x.rows > 0 and x.rows <= @import("native_admission.zig").serving_window and x.kind == .bf16 and
                x.width == width and (@as(usize, @intCast(x.buffer.ptr)) + x.offset) & 15 == 0;
        }
        /// Whether one launch can make a boundary's low rows and, with `inject`, its injection gates.
        pub fn canHcnDownInject(g: *const Self, down: Model.Matrix, inject: ?Model.Matrix, normed: Tensor, streams: usize) bool {
            const format = hcnRowFormat(down) orelse return false;
            if (inject) |w| if ((hcnRowFormat(w) orelse return false) != format or w.params.n != 4 or w.params.k != 8192) return false;
            return streams == 4 and g.hcnRowsFit(normed, 8192) and down.params.n == 256 and down.params.k == 8192;
        }
        /// The low rows of `normed` after their activation and, with `inject`, each row's four injection gates.
        pub fn hcnDownInject(g: *Self, down: Model.Matrix, inject: ?Model.Matrix, normed: Tensor, low: Tensor, gates: ?Tensor) !void {
            if ((inject == null) != (gates == null) or low.rows != normed.rows or low.width != 256) return error.Qwen4HcGeometry;
            if (gates) |t| if (t.rows != normed.rows or t.width != 4 or t.kind != .bf16) return error.Qwen4HcGeometry;
            const f = g.hcn_rows.?[hcnRowFormat(down).?][hcnRowIndex(normed.rows)][0];
            var args: C.Args = .{};
            args.add(normed.buffer.ptr + normed.offset);
            args.add(down.weight.ptr);
            args.add(low.buffer.ptr + low.offset);
            args.add(if (inject) |w| w.weight.ptr else down.weight.ptr);
            args.add(if (gates) |t| t.buffer.ptr + t.offset else low.buffer.ptr + low.offset);
            args.add(@as(c_int, @intCast(normed.rows)));
            try C.launch.launch(f, .{ .grid = .{ .x = if (inject != null) 260 else 256 }, .block = .{ .x = 32 } }, g.backend.stream, &args);
        }
        fn hcnWeight(w: Model.Matrix) bool {
            const p = w.params;
            return w.exl3_halves == 0 and p.group == 64 and (p.format == .bf16 or (p.format == .mlx8 and p.scale_kind == .bf16));
        }
        pub fn canHcnDownAct(g: *const Self, w: Model.Matrix, normed: Tensor, streams: usize) bool {
            return g.hcn_downact != null and streams == 4 and normed.rows > 0 and normed.rows <= projection_rows and
                normed.kind == .bf16 and normed.width == 8192 and w.params.n == 256 and w.params.k == 8192 and hcnWeight(w);
        }
        pub fn hcnDownAct(g: *Self, w: Model.Matrix, normed: Tensor, low: Tensor) !void {
            var args: C.Args = .{};
            args.add(normed.buffer.ptr + normed.offset);
            for ([_]C.DeviceBuffer{ w.weight, w.scales, w.biases }) |buf| args.add(buf.ptr);
            args.add(low.buffer.ptr + low.offset);
            args.add(@as(c_int, @intFromBool(w.params.format == .mlx8)));
            try C.launch.launch(g.hcn_downact.?, .{ .grid = .{ .x = 256, .y = @intCast(low.rows) }, .block = .{ .x = 256 } }, g.backend.stream, &args);
        }
        fn hcnUpMixRows(g: *const Self, w: Model.Matrix, low: Tensor, normed: Tensor, streams: usize) ?C.Function {
            const format = hcnRowFormat(w) orelse return null;
            if (streams != 4 or !g.hcnRowsFit(low, 256) or normed.kind != .bf16 or normed.rows != low.rows or normed.width != 8192 or
                w.params.k != 256 or w.params.n != 8192) return null;
            return g.hcn_rows.?[format][hcnRowIndex(low.rows)][1];
        }
        pub fn canHcnUpMix(g: *const Self, w: Model.Matrix, low: Tensor, normed: Tensor, streams: usize) bool {
            if (g.hcnUpMixRows(w, low, normed, streams) != null) return true;
            return g.hcn_k256 != null and streams == 4 and low.rows > 0 and low.rows <= projection_rows and
                low.kind == .bf16 and low.width == 256 and normed.kind == .bf16 and normed.rows == low.rows and normed.width == 8192 and
                w.params.k == 256 and w.params.n == 8192 and hcnWeight(w);
        }
        pub fn hcnUpMix(g: *Self, w: Model.Matrix, low: Tensor, normed: Tensor, mixed: Tensor) !void {
            if (g.hcnUpMixRows(w, low, normed, 4)) |f| {
                var row_args: C.Args = .{};
                row_args.add(low.buffer.ptr + low.offset);
                row_args.add(w.weight.ptr);
                row_args.add(normed.buffer.ptr + normed.offset);
                row_args.add(mixed.buffer.ptr + mixed.offset);
                row_args.add(@as(c_int, @intCast(low.rows)));
                return C.launch.launch(f, .{ .grid = .{ .x = 1024 }, .block = .{ .x = 128 } }, g.backend.stream, &row_args);
            }
            var args: C.Args = .{};
            args.add(low.buffer.ptr + low.offset);
            for ([_]C.DeviceBuffer{ w.weight, w.scales, w.biases }) |buf| args.add(buf.ptr);
            args.add(normed.buffer.ptr + normed.offset);
            args.add(mixed.buffer.ptr + mixed.offset);
            args.add(@as(c_int, @intFromBool(w.params.format == .mlx8)));
            try C.launch.launch(g.hcn_k256.?, .{ .grid = .{ .x = 1024, .y = @intCast(low.rows) }, .block = .{ .x = 256 } }, g.backend.stream, &args);
        }
        pub fn supportsFusedArgmax(g: *const Self, w: Model.Matrix) bool {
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
        pub fn hcNorm(g: *Self, n: Model.Norm, x: Tensor, sums: Tensor, y: Tensor, eps: f32) !void {
            if (!n.prepared) return error.Qwen4NormNotPrepared;
            var from: usize = 0;
            while (from < x.rows) : (from += 128) {
                const chunk = @min(@as(usize, 128), x.rows - from);
                const xs = try x.subRows(from, chunk);
                const ss = try sums.subRows(from, chunk);
                const ys = try y.subRows(from, chunk);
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
            var from: usize = 0;
            while (from < x.rows) : (from += 128) {
                const chunk = @min(@as(usize, 128), x.rows - from);
                const xs = try x.subRows(from, chunk);
                const ys = try y.subRows(from, chunk);
                try g.activation.?.encode(g.backend.stream, .{ .rows = @intCast(chunk), .cols = @intCast(x.width), .streams = @intCast(streams), .injection = @intFromBool(injection) }, try view(Activation.View, &xs), try view(Activation.View, &ys));
            }
        }
        pub fn hcMix(g: *Self, up: Tensor, x: Tensor, y: Tensor, sums: Tensor) !void {
            var from: usize = 0;
            while (from < x.rows) : (from += 128) {
                const chunk = @min(@as(usize, 128), x.rows - from);
                const us = try up.subRows(from, chunk);
                const xs = try x.subRows(from, chunk);
                const ys = try y.subRows(from, chunk);
                const ss = try sums.subRows(from, chunk);
                try g.hc.?.encode(g.backend.stream, .mix, .{ .rows = chunk }, &.{ try view(Hc.View, &us), try view(Hc.View, &xs), try view(Hc.View, &ys), try view(Hc.View, &ss) });
            }
        }
        pub fn writeback(g: *Self, x: Tensor, branch: Tensor, injection: Tensor, y: Tensor) !void {
            var from: usize = 0;
            while (from < x.rows) : (from += 128) {
                const chunk = @min(@as(usize, 128), x.rows - from);
                const xs = try x.subRows(from, chunk);
                const bs = try branch.subRows(from, chunk);
                const is = try injection.subRows(from, chunk);
                const ys = try y.subRows(from, chunk);
                try g.pointwise.?.encode(g.backend.stream, .{ .rows = @intCast(chunk), .hidden = @intCast(g.c.hidden), .streams = @intCast(g.c.streams), .op = .branch, .round_mid = g.rounding }, .{ try view(Pointwise.View, &xs), try view(Pointwise.View, &bs), try view(Pointwise.View, &is), try view(Pointwise.View, &ys) });
            }
        }
        pub fn swiglu(g: *Self, gate: Tensor, up: Tensor, y: Tensor) !void {
            var from: usize = 0;
            while (from < gate.rows) : (from += 128) {
                const chunk = @min(@as(usize, 128), gate.rows - from);
                const gs = try gate.subRows(from, chunk);
                const us = try up.subRows(from, chunk);
                const ys = try y.subRows(from, chunk);
                try g.hc.?.encode(g.backend.stream, .act, .{ .rows = chunk, .width = gate.width }, &.{ try view(Hc.View, &gs), try view(Hc.View, &us), try view(Hc.View, &ys) });
            }
        }
        fn range(g: *Self, b: C.DeviceBuffer, offset: usize, len: usize) !core.weight_only.Range {
            if (b.d != g.backend.driver) return error.Qwen4DeviceContext;
            if (offset > b.len or len > b.len - offset) return error.Qwen4StateRange;
            return .{ .address = try std.math.add(usize, @intCast(b.ptr), offset), .len = len };
        }
        fn note(g: *Self, layer: usize, scope: []const u8, node: []const u8, v: anytype, rows: usize, width: usize, element: @import("node_trace.zig").Kind, first: usize) !void {
            const sink = g.trace orelse return;
            var key: [192]u8 = undefined;
            const buffer = if (@TypeOf(v.buffer) == C.DeviceBuffer) v.buffer else v.buffer.*;
            try sink.view(try @import("node_trace.zig").label(&key, layer, scope, node), .{ .buffer = buffer, .offset = v.offset }, rows, width, element, first);
        }
        /// Fall back to saveConvCols/queued copies for older images, unaligned spans or overlapping state.
        fn saveConv(g: *Self, p: @import("cuda_gdn.zig").Params, dest: anytype, projection: anytype, prior: anytype) !void {
            const gdn = @import("cuda_gdn.zig");
            const f = g.gdn_save orelse return gdn.saveConvCols(C, g.copy_cols, g.backend, p, dest, projection, prior);
            const z = try gdn.sizes(p);
            const bytes = try gdn.extent(p, z.conv_state);
            if (dest.len < bytes or projection.len < z.projection or prior.len < z.conv_state) return error.Qwen4GdnBuffer;
            const d = try g.range(dest.buffer, dest.offset, bytes);
            const x = try g.range(projection.buffer, projection.offset, z.projection);
            const c = try g.range(prior.buffer, prior.offset, z.conv_state);
            const plan = gdn.savePlan(p, z, d, x, c) orelse return gdn.saveConvCols(C, g.copy_cols, g.backend, p, dest, projection, prior);
            var args: C.Args = .{};
            args.add(@as(u64, @intCast(d.address)));
            args.add(@as(u64, @intCast(x.address)));
            args.add(@as(u64, @intCast(c.address)));
            args.add(plan.stride);
            args.add(plan.input_stride);
            args.add(plan.width);
            try C.launch.launch(f, .{ .grid = .{ .x = @intCast(p.rows) }, .block = .{ .x = 1024 } }, g.backend.stream, &args);
        }
        pub fn delta(g: *Self, w: Model.Linear, state: anytype, layer: usize, x: Tensor, y: Tensor, sums: Tensor) !void {
            const l = state.layout.layers[layer];
            const cs = try state.current(l.conv);
            const input = try state.current(l.recurrent);
            const out = try state.rowSpan(l.recurrent);
            const last_only = g.last_state_only and x.rows > 1;
            const p: @import("cuda_gdn.zig").Params = .{ .rows = x.rows, .keys = g.c.key_heads, .values = g.c.value_heads, .eps = g.c.eps, .gate = if (g.c.gate == .silu) .silu else .sigmoid, .row_stride = if (last_only) 0 else state.layout.state_bytes, .weight_flags = @import("cuda_gdn.zig").weightFlags(w.conv_bf16, w.norm.mid_bf16) };
            try g.gdn.?.encodeLastOnly(g.backend.stream, p, .{
                try g.range(x.buffer, x.offset, try x.bytes()),          try g.range(cs.buffer, cs.offset, cs.len),    try g.range(w.conv, 0, w.conv.len),               try g.range(input.buffer, input.offset, input.len),
                try g.range(w.alog, 0, w.alog.len),                      try g.range(w.dt, 0, w.dt.len),               try g.range(w.norm.buffer, 0, w.norm.buffer.len), try g.range(y.buffer, y.offset, try y.bytes()),
                try g.range(sums.buffer, sums.offset, try sums.bytes()), try g.range(out.buffer, out.offset, out.len),
            }, last_only);
            if (last_only) {
                try @import("cuda_gdn.zig").saveConvMode(g.backend, p, try state.rowSpan(l.conv), .{ .buffer = x.buffer, .offset = x.offset, .len = try x.bytes() }, cs, last_only);
            } else {
                try g.saveConv(p, try state.rowSpan(l.conv), .{ .buffer = x.buffer, .offset = x.offset, .len = try x.bytes() }, cs);
            }
            if (g.trace != null) for (0..x.rows) |r| {
                const conv = try state.row(r, l.conv);
                const recurrent = try state.row(r, l.recurrent);
                try g.note(layer, "linear_attn", "conv_tail", conv, 1, conv.len / 2, .bf16, r);
                try g.note(layer, "linear_attn", "recurrent", recurrent, 1, recurrent.len / 4, .f32, r);
            };
        }
        fn stateView(v: anytype) Tensor {
            return .{ .buffer = v.buffer, .offset = v.offset, .rows = 1, .width = (v.len + 3) / 4, .kind = .f32 };
        }
        pub fn indexed(g: *Self, scratch: *Scratch, w: Model.Indexed, state: anytype, layer: usize, x: Tensor, y: Tensor) !void {
            var problem: cfg.Problem = .{};
            const geometry = try @import("cuda_attention.zig").Geometry.of(g.c, &problem);
            const p: @import("cuda_attention.zig").Call = .{ .rows = x.rows, .start = state.base_pos, .capacity = state.layout.capacity, .eps = g.c.eps, .gate = false, .phase_scratch = true, .retain_scratch = g.trace != null };
            const z = try @import("cuda_attention.zig").sizes(geometry, p);
            const l = state.layout.layers[layer];
            const mark = scratch.used;
            defer scratch.rewind(mark) catch unreachable;
            var buffers: [23]C.DeviceBuffer = undefined;
            var views: [23]Attention.View = undefined;
            const layout = try @import("cuda_scratch.zig").layout(z, p);
            const workspace = try scratch.take(1, (try std.math.add(usize, layout.stats.peak, 3)) / 4, .f32);
            for (@import("cuda_scratch.zig").transient, layout.offsets, layout.requests) |i, offset, request| {
                buffers[i] = workspace.buffer;
                views[i] = .{ .buffer = &buffers[i], .offset = workspace.offset + offset, .len = request.bytes };
            }
            buffers[0] = x.buffer;
            views[0] = try view(Attention.View, &x);
            buffers[2] = w.qn.buffer;
            buffers[3] = w.kn.buffer;
            buffers[4] = w.iqn.buffer;
            buffers[5] = w.ikn.buffer;
            buffers[6] = g.rope.?;
            for (2..7) |i| views[i] = raw(Attention.View, &buffers[i]);
            const kv = [_]@import("state.zig").State(B).View{ try state.kv(l.key), try state.kv(l.value), try state.kv(l.index), try state.kv(l.pooled) };
            for (kv, [_]usize{ 8, 9, 11, 12 }) |span, i| {
                buffers[i] = span.buffer;
                views[i] = .{ .buffer = &buffers[i], .offset = span.offset, .len = span.len };
            }
            const start: i32 = @intCast(state.base_pos);
            try g.backend.write(buffers[1], views[1].offset, std.mem.asBytes(&start));
            try g.attention.?.encode(g.backend.stream, geometry, p, views);
            if (g.trace != null) {
                try g.note(layer, "self_attn", "rotary_frequencies", views[6], 1, @max(@as(usize, 1), g.c.rotary / 2), .f32, 0);
                try g.note(layer, "self_attn", "position_base", views[1], 1, 1, .i32, 0);
                try g.note(layer, "self_attn", "query", views[7], x.rows, g.c.heads * 256, .bf16, 0);
                var key = views[8];
                key.offset += state.base_pos * g.c.kv_heads * 256 * 2;
                try g.note(layer, "self_attn", "key", key, x.rows, g.c.kv_heads * 256, .bf16, 0);
                var value = views[9];
                value.offset += state.base_pos * g.c.kv_heads * 256 * 2;
                try g.note(layer, "self_attn", "value", value, x.rows, g.c.kv_heads * 256, .bf16, 0);
                try g.note(layer, "self_attn", "index_query", views[10], x.rows, g.c.index_heads * g.c.index_dim, .bf16, 0);
                const plan = try @import("attention_plan.zig").Plan.init(geometry, p);
                for (0..plan.pool_count) |i| {
                    var pooled = views[12];
                    pooled.offset += (plan.first_pool + i) * g.c.index_dim * 2;
                    try g.note(layer, "self_attn", "pooled", pooled, 1, g.c.index_dim, .bf16, (plan.first_pool + i + 1) * g.c.index_ratio - 1);
                }
                for (0..x.rows) |r| if (plan.needs_scores and plan.sparse[r] != 0) {
                    var scores = views[13];
                    scores.offset += r * z.score_stride * 4;
                    try g.note(layer, "self_attn", "scores", scores, 1, @intCast(plan.complete[r]), .f32, r);
                };
                try g.note(layer, "self_attn", "parts_output", views[17], x.rows, g.c.heads * z.chunks * 256, .f32, 0);
                try g.note(layer, "self_attn", "parts_max", views[18], x.rows, g.c.heads * z.chunks, .f32, 0);
                try g.note(layer, "self_attn", "parts_denominator", views[19], x.rows, g.c.heads * z.chunks, .f32, 0);
                try g.note(layer, "self_attn", "attention", views[20], x.rows, y.width, .bf16, 0);
            }
            const attn_out: Tensor = .{ .buffer = views[20].buffer.*, .offset = views[20].offset, .rows = x.rows, .width = y.width, .kind = .bf16 };
            var from: usize = 0;
            while (from < x.rows) : (from += 128) {
                const chunk = @min(@as(usize, 128), x.rows - from);
                const ao = try attn_out.subRows(from, chunk);
                const xs = try x.subRows(from, chunk);
                const ys = try y.subRows(from, chunk);
                try g.pointwise.?.encode(g.backend.stream, .{ .rows = @intCast(chunk), .hidden = @intCast(y.width), .streams = 1, .op = .output_gate, .round_mid = g.rounding, .gate_stride = @intCast(x.width), .gate_dim = 256 }, .{ try view(Pointwise.View, &ao), try view(Pointwise.View, &xs), raw(Pointwise.View, &w.qn.buffer), try view(Pointwise.View, &ys) });
            }
        }
        pub fn stagePle(g: *Self, a: std.mem.Allocator, weights: anytype, w: Model.Ple, tokens: []const u32, embedding: Tensor, offset: usize, problem: *cfg.Problem) !void {
            return @import("cuda_ple_rows.zig").stage(C, g, a, weights, w, tokens, embedding, offset, problem);
        }
        pub fn ple(g: *Self, scratch: *Scratch, w: Model.Ple, state: anytype, layer: usize, projections: Tensor, h: Tensor, gated: Tensor, normed: Tensor, cin: Tensor) !void {
            const l = state.layout.layers[layer];
            const tail = try state.current(l.ple);
            const kept = try state.rowSpan(l.ple);
            const last_only = g.last_state_only and h.rows > 1;
            const sums = try scratch.take(h.rows, g.c.streams, .f32);
            const buffers = [_]C.DeviceBuffer{ projections.buffer, h.buffer, w.key_norm.buffer, w.query_norm.buffer, w.conv_norm.buffer, gated.buffer, normed.buffer, sums.buffer, w.conv, tail.buffer, cin.buffer, kept.buffer };
            var views: [12]Ple.View = undefined;
            for (&views, &buffers) |*v, *b| v.* = raw(Ple.View, b);
            views[0] = try view(Ple.View, &projections);
            views[1] = try view(Ple.View, &h);
            views[5] = try view(Ple.View, &gated);
            views[6] = try view(Ple.View, &normed);
            views[7] = try view(Ple.View, &sums);
            views[10] = try view(Ple.View, &cin);
            views[9] = .{ .buffer = &buffers[9], .offset = tail.offset, .len = tail.len };
            views[11] = .{ .buffer = &buffers[11], .offset = kept.offset, .len = kept.len };
            try g.lexical.?.encodeLastOnly(g.backend, h.rows, views, if (last_only) 0 else state.layout.state_bytes, last_only);
        }
    };
}
