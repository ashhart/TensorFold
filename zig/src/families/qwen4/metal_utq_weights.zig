//! Qwen4 `utq.v1` weights on Metal: mapped trellis shards, specialized kernels, and shared scratch.

const std = @import("std");
const cfg = @import("config.zig");
const metal_experts = @import("metal_experts.zig");

/// Validates that Metal plans use per-expert rates only on routed MoE tensors before GPU allocation.
pub fn validatePlan(comptime utq: type, cp: *const utq.plan.CheckpointPlan, p: *cfg.Problem) !void {
    for (cp.trellis.values()) |e| {
        if (utq.plan.isExcludedNonText(e.prefix)) continue;
        if (e.rate == .per_expert and e.kind != .moe) return p.reject("UTQ per-expert rates require routed MoE tensors");
    }
}

/// Rows a fused routed layer takes; its activations and expert outputs live in `few`.
pub const few_rows = 16;

/// Shader-free Metal UTQ buffer sizing shared by `Weights.load` and `metal_plan` admission.
pub fn Sizing(comptime L: type, comptime utq: type) type {
    return struct {
        pub const ScratchSizes = struct { need: usize, normed: usize, few: usize };

        /// Exact Metal `ExpertDesc` table bytes matching `load` (`2*experts` for ragged gate/up, `experts` for down).
        pub fn expertMetaBytes(cp: *const utq.plan.CheckpointPlan, c: *const cfg.Config) !usize {
            var total_descs: usize = 0;
            var name_buf: [96]u8 = undefined;
            for (0..c.layers) |i| {
                const gw = cp.getTrellis(try std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.experts.gate_proj", .{i}));
                const uw = cp.getTrellis(try std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.experts.up_proj", .{i}));
                const dw = cp.getTrellis(try std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.experts.down_proj", .{i}));
                if ((if (gw) |e| e.rate == .per_expert else false) or (if (uw) |e| e.rate == .per_expert else false))
                    total_descs = try std.math.add(usize, total_descs, try std.math.mul(usize, 2, c.experts));
                if (if (dw) |e| e.rate == .per_expert else false)
                    total_descs = try std.math.add(usize, total_descs, c.experts);
            }
            return std.math.mul(usize, total_descs, @sizeOf(L.ExpertDesc));
        }

        pub fn maxDenseK(cp: *const utq.plan.CheckpointPlan) !usize {
            var k_max: usize = 0;
            for (cp.trellis.values()) |e| {
                if (e.kind == .embedding or e.experts > 1 or utq.plan.isExcludedNonText(e.prefix)) continue;
                k_max = @max(k_max, try std.math.mul(usize, e.n_cb, utq.format.tile_cols));
            }
            return k_max;
        }

        pub fn scratchSizes(c: *const cfg.Config, k_max: usize, rows: usize) !ScratchSizes {
            const shape: L.Shape = .{ .experts = c.experts, .top_k = c.top_k, .hidden = c.hidden, .inter = c.intermediate };
            const need = @max(try L.rotBytes(k_max, rows), (try L.Scratch.init(shape, rows)).total);
            const normed = try std.math.mul(usize, try std.math.mul(usize, @import("metal_utq_fused.zig").boundary_rows, c.wide()), 2);
            const few = try std.math.mul(usize, try std.math.mul(usize, few_rows, c.top_k), try std.math.mul(usize, try std.math.add(usize, c.intermediate, c.hidden), 2));
            return .{ .need = need, .normed = normed, .few = few };
        }

        /// Metal UTQ scratch bytes (`scratch + normed + few`) for `rows >= 1` (`0` for static `rows == 0` inventory).
        pub fn scratchBytesForK(c: *const cfg.Config, k_max: usize, rows: usize) !usize {
            if (rows == 0) return 0;
            const s = try scratchSizes(c, k_max, rows);
            return std.math.add(usize, try std.math.add(usize, s.need, s.normed), s.few);
        }

        /// Checked Metal UTQ GPU buffer upper bound (`store + expert_meta + scratch`) matching `load`.
        pub fn planBytes(a: std.mem.Allocator, io: std.Io, dir: []const u8, cp: *const utq.plan.CheckpointPlan, c: *const cfg.Config, rows: usize) !usize {
            const store_bytes = try L.planBytes(utq, a, io, dir, cp);
            const meta_bytes = try expertMetaBytes(cp, c);
            const scratch_bytes = try scratchBytesForK(c, try maxDenseK(cp), rows);
            return std.math.add(usize, try std.math.add(usize, store_bytes, meta_bytes), scratch_bytes);
        }
    };
}

/// Loaded UTQ weights of one Qwen4 session over the clean-room launchers in `U` (`core.utq_metal`).
pub fn Weights(comptime M: type, comptime U: type, comptime utq: type) type {
    return struct {
        const Self = @This();
        const S = Sizing(U.layout, utq);
        const Store = U.store.StoreFor(M);
        pub const Dense = U.dense.DenseFor(M);
        pub const Moe = U.moe.MoeFor(M);
        pub const Fused = U.fused.FusedFor(M);
        pub const Ref = Dense.Ref;
        pub const launch = U;
        pub const few_rows = @import("metal_utq_weights.zig").few_rows;
        pub const planBytes = S.planBytes;

        a: std.mem.Allocator,
        store: Store,
        dense: Dense,
        moe: Moe,
        fused: Fused,
        route: M.Pipeline,
        mix: M.Pipeline,
        layers: []Moe.Layer,
        /// Shared experts as one-expert layers, where one rotation serves gate and up.
        shared: []?Moe.Layer,
        shape: U.moe.Shape,
        /// Per-expert `(word_off, bpw_x2, shift, lut)` tables for mixed-rate routed layers (null when uniform).
        expert_meta: ?M.Buffer = null,
        /// Rotated inputs and routed pair groups; every use ends at its own barrier.
        scratch: M.Buffer,
        /// A fused boundary's normed streams, and a fused routed layer's activations and outputs.
        normed: M.Buffer,
        few: M.Buffer,
        max_rows: usize,
        in_verify: bool = false,
        sharing: bool = false,
        rotation: ?U.dense.Rotation = null,

        /// The graph delimits sibling reads. A later span may reuse the same address for different data.
        pub fn shareInput(s: *Self, on: bool) void {
            s.sharing = on;
            s.rotation = null;
        }

        pub fn overwriteScratch(s: *Self) Ref {
            s.rotation = null;
            return .{ .buf = s.scratch };
        }

        pub fn load(a: std.mem.Allocator, io: std.Io, dir: []const u8, device: M.Device, c: *const cfg.Config, rows: usize, p: *cfg.Problem) !Self {
            try @import("moe_quant.zig").geometry(c);
            var cp = utq.plan.buildCheckpointPlan(a, io, dir, .{ .strict_utq = false }) catch return p.reject("UTQ checkpoint plan failed");
            defer cp.deinit();
            try validatePlan(utq, &cp, p);
            var store = try Store.init(a, device);
            errdefer store.deinit();
            try store.loadPlan(io, device, dir, &cp);

            var codes: std.ArrayList(U.dense.Code) = .empty;
            defer codes.deinit(a);
            var k_max: usize = 0;
            var it = store.weights.valueIterator();
            while (it.next()) |w| {
                if (w.experts > 1) continue;
                k_max = @max(k_max, w.n_cb * utq.format.tile_cols);
                try codes.append(a, codeOf(w.*) catch return p.reject("UTQ per-expert rates require routed MoE tensors"));
            }
            var dense = try Dense.load(a, device, codes.items);
            errdefer dense.deinit();
            var moe = try Moe.load(a, device);
            errdefer moe.deinit();
            var fused = try Fused.load(a, device, codes.items);
            errdefer fused.deinit();
            const lib = try M.Library.fromSource(device, @import("limits_sources.zig").moe_source, M.CompileOptions.mlx());
            defer lib.deinit();
            const route = try M.Pipeline.init(device, lib, "q4_route", false);
            errdefer route.deinit();
            const mix = try M.Pipeline.init(device, lib, "q4_mix", false);
            errdefer mix.deinit();
            const d = metal_experts.dispatch;
            if (route.maxThreads() < d.routeThreads().width or mix.maxThreads() < d.mixThreads().width) return error.Qwen4RouteThreadLimit;

            var total_descs: usize = 0;
            for (0..c.layers) |i| {
                const gw = try routedWeight(&store, i, "gate_proj", c.experts, c.intermediate, c.hidden, p);
                const uw = try routedWeight(&store, i, "up_proj", c.experts, c.intermediate, c.hidden, p);
                const dw = try routedWeight(&store, i, "down_proj", c.experts, c.hidden, c.intermediate, p);
                if (gw.rate == .per_expert or uw.rate == .per_expert) total_descs += 2 * c.experts;
                if (dw.rate == .per_expert) total_descs += c.experts;
            }
            const expert_meta: ?M.Buffer = if (total_descs > 0) try device.buffer(total_descs * @sizeOf(U.moe.ExpertDesc), M.ResourceOptions.shared) else null;
            errdefer if (expert_meta) |b| b.deinit();
            var meta_idx: usize = 0;

            const layers = try a.alloc(Moe.Layer, c.layers);
            errdefer a.free(layers);
            for (layers, 0..) |*l, i| {
                const gw = try routedWeight(&store, i, "gate_proj", c.experts, c.intermediate, c.hidden, p);
                const uw = try routedWeight(&store, i, "up_proj", c.experts, c.intermediate, c.hidden, p);
                const dw = try routedWeight(&store, i, "down_proj", c.experts, c.hidden, c.intermediate, p);
                const gu_pe = gw.rate == .per_expert or uw.rate == .per_expert;
                l.* = .{
                    .gate = try makeExperts(gw, if (gu_pe) writeMeta(expert_meta.?, &meta_idx, gw) else null),
                    .up = try makeExperts(uw, if (gu_pe) writeMeta(expert_meta.?, &meta_idx, uw) else null),
                    .down = try makeExperts(dw, if (dw.rate == .per_expert) writeMeta(expert_meta.?, &meta_idx, dw) else null),
                };
                // One rotation of a row serves its gate and up products.
                if (!sameSigns(l.gate.signs, l.up.signs, c.hidden)) return p.reject("UTQ gate_proj and up_proj signs differ");
                try moe.prepare(device, l.*);
            }
            const shared = try a.alloc(?Moe.Layer, c.layers);
            errdefer a.free(shared);
            for (shared, 0..) |*l, i| {
                l.* = try sharedLayer(&store, i, c);
                if (l.*) |own| try moe.prepare(device, own);
            }
            const shape: U.moe.Shape = .{ .experts = c.experts, .top_k = c.top_k, .hidden = c.hidden, .inter = c.intermediate };
            const s = try S.scratchSizes(c, k_max, rows);
            const scratch = try device.buffer(s.need, M.ResourceOptions.private);
            errdefer scratch.deinit();
            const normed = try device.buffer(s.normed, M.ResourceOptions.private);
            errdefer normed.deinit();
            const few = try device.buffer(s.few, M.ResourceOptions.private);
            std.log.info("qwen4 metal: UTQ trellis {d} tensors, {d} dense codes, {d} zero-copy shards, {d} MiB scratch", .{ store.weights.count(), dense.entries.items.len, store.zero_copy_shards, s.need >> 20 });
            return .{ .a = a, .store = store, .dense = dense, .moe = moe, .fused = fused, .route = route, .mix = mix, .layers = layers, .shared = shared, .expert_meta = expert_meta, .normed = normed, .few = few, .shape = shape, .scratch = scratch, .max_rows = rows };
        }

        pub fn deinit(s: *Self) void {
            s.few.deinit();
            s.normed.deinit();
            s.scratch.deinit();
            if (s.expert_meta) |b| b.deinit();
            s.a.free(s.shared);
            s.a.free(s.layers);
            s.mix.deinit();
            s.route.deinit();
            s.fused.deinit();
            s.moe.deinit();
            s.dense.deinit();
            s.store.deinit();
            s.* = undefined;
        }

        fn codeOf(w: Store.Weight) !U.dense.Code {
            return switch (w.rate) {
                .uniform => |u| .{ .bpw_x2 = u.bpw_x2, .cb = u.codebook },
                .per_expert => error.UnsupportedPerExpertRate,
            };
        }

        fn firstCode(w: Store.Weight) !U.dense.Code {
            const pair = try w.expertPair(0);
            return .{ .bpw_x2 = pair.bpw_x2, .cb = pair.codebook };
        }

        fn writeMeta(buf: M.Buffer, idx: *usize, w: Store.Weight) Ref {
            const start = idx.*;
            const dst: [*]U.moe.ExpertDesc = @ptrCast(@alignCast(buf.contents()));
            for (0..w.experts) |e| {
                const desc: U.moe.ExpertDesc = switch (w.rate) {
                    .uniform => |u| U.moe.ExpertDesc.of(@as(u64, e) * w.n_rt * w.n_cb * utq.format.tileWords(u.bpw_x2), .{ .bpw_x2 = u.bpw_x2, .cb = u.codebook }),
                    .per_expert => |pe| U.moe.ExpertDesc.of(pe.word_offsets[e], .{ .bpw_x2 = pe.bpw_x2[e], .cb = pe.codebook[e] }),
                };
                dst[start + e] = desc;
            }
            idx.* = start + w.experts;
            return .{ .buf = buf, .off = start * @sizeOf(U.moe.ExpertDesc) };
        }

        fn makeExperts(w: Store.Weight, meta: ?Ref) !Moe.Experts {
            return .{ .words = ref(w.words), .scales = ref(w.scales), .signs = ref(w.signs), .code = try firstCode(w), .meta = meta };
        }

        fn ref(r: Store.Ref) Ref {
            return .{ .buf = r.buf, .off = r.off };
        }

        pub fn lut(s: *const Self) Ref {
            return ref(s.store.lutRef());
        }

        /// Layer `i`'s shared expert as routed kernels read one, or null when they cannot.
        fn sharedLayer(store: *const Store, i: usize, c: *const cfg.Config) !?Moe.Layer {
            var out: [3]Moe.Experts = undefined;
            const n = [_]usize{ c.intermediate, c.intermediate, c.hidden };
            const k = [_]usize{ c.hidden, c.hidden, c.intermediate };
            for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }, &out, n, k) |part, *e, rows, cols| {
                var buf: [128]u8 = undefined;
                const w = for (prefixes) |prefix| {
                    if (store.get(try std.fmt.bufPrint(&buf, "{s}layers.{d}.mlp.shared_expert.{s}", .{ prefix, i, part }))) |w| break w;
                } else return null;
                if (w.experts > 1 or w.eff_n != rows or w.eff_k != cols or w.signs_per_expert) return null;
                const code = codeOf(w) catch return null;
                e.* = .{ .words = ref(w.words), .scales = ref(w.scales), .signs = ref(w.signs), .code = code };
            }
            return if (sameSigns(out[0].signs, out[1].signs, c.hidden)) .{ .gate = out[0], .up = out[1], .down = out[2] } else null;
        }

        const prefixes = [_][]const u8{ "model.language_model.", "language_model.", "model.", "" };

        fn routedWeight(store: *const Store, layer: usize, part: []const u8, experts: usize, n: usize, k: usize, p: *cfg.Problem) !Store.Weight {
            var buf: [128]u8 = undefined;
            const w = for (prefixes) |prefix| {
                const name = try std.fmt.bufPrint(&buf, "{s}layers.{d}.mlp.experts.{s}", .{ prefix, layer, part });
                if (store.get(name)) |w| break w;
            } else return p.reject(try std.fmt.bufPrint(&buf, "layers.{d}.mlp.experts.{s}", .{ layer, part }));
            if (w.experts != experts or w.eff_n != n or w.eff_k != k) return p.reject("UTQ routed expert shape");
            if (w.signs_per_expert) return p.reject("UTQ routed experts need one shared sign vector");
            return w;
        }

        fn sameSigns(x: Ref, y: Ref, k: usize) bool {
            const n = (k + 127) / 128 * 16;
            return std.mem.eql(u8, x.buf.contents()[x.off..][0..n], y.buf.contents()[y.off..][0..n]);
        }

        /// The dense trellis matrix placed under `name`, checked against the graph's `[n, k]`.
        pub fn matrix(s: *const Self, name: []const u8, n: usize, k: usize) !Dense.Matrix {
            const w = s.store.get(name) orelse return error.MissingUtqTensor;
            if (w.experts > 1 or w.eff_n != n or w.eff_k != k) return error.Qwen4ProjectionShape;
            return .{ .words = ref(w.words), .scales = ref(w.scales), .signs = ref(w.signs), .code = try codeOf(w), .n_rt = w.n_rt, .n_cb = w.n_cb, .eff_n = w.eff_n, .eff_k = w.eff_k };
        }
    };
}
