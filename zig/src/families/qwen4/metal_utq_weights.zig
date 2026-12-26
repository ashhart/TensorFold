//! Qwen4 `utq.v1` weights on Metal: mapped trellis shards, specialized kernels, and shared scratch.

const std = @import("std");
const cfg = @import("config.zig");
const metal_experts = @import("metal_experts.zig");

/// Loaded UTQ weights of one Qwen4 session over the clean-room launchers in `U` (`core.utq_metal`).
pub fn Weights(comptime M: type, comptime U: type, comptime utq: type) type {
    return struct {
        const Self = @This();
        const Store = U.store.StoreFor(M);
        pub const Dense = U.dense.DenseFor(M);
        pub const Moe = U.moe.MoeFor(M);
        pub const Fused = U.fused.FusedFor(M);
        pub const Ref = Dense.Ref;
        pub const launch = U;
        /// Rows a fused routed layer takes; its activations and expert outputs live in `few`.
        pub const few_rows = 16;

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
        /// Rotated inputs and routed pair groups; every use ends at its own barrier.
        scratch: M.Buffer,
        /// A fused boundary's normed streams, and a fused routed layer's activations and outputs.
        normed: M.Buffer,
        few: M.Buffer,
        max_rows: usize,
        in_verify: bool = false,

        pub fn load(a: std.mem.Allocator, io: std.Io, dir: []const u8, device: M.Device, c: *const cfg.Config, rows: usize, p: *cfg.Problem) !Self {
            try @import("moe_quant.zig").geometry(c);
            var cp = utq.plan.buildCheckpointPlan(a, io, dir, .{ .strict_utq = false }) catch return p.reject("UTQ checkpoint plan failed");
            defer cp.deinit();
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
                try codes.append(a, codeOf(w.*));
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

            const layers = try a.alloc(Moe.Layer, c.layers);
            errdefer a.free(layers);
            for (layers, 0..) |*l, i| {
                l.* = .{
                    .gate = try routed(&store, i, "gate_proj", c.experts, c.intermediate, c.hidden, p),
                    .up = try routed(&store, i, "up_proj", c.experts, c.intermediate, c.hidden, p),
                    .down = try routed(&store, i, "down_proj", c.experts, c.hidden, c.intermediate, p),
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
            const need = @max(try U.dense.rotBytes(k_max, rows), (try U.moe.Scratch.init(shape, rows)).total);
            const scratch = try device.buffer(need, M.ResourceOptions.private);
            errdefer scratch.deinit();
            const normed = try device.buffer(@import("metal_utq_fused.zig").boundary_rows * c.wide() * 2, M.ResourceOptions.private);
            errdefer normed.deinit();
            const few = try device.buffer(few_rows * c.top_k * (c.intermediate + c.hidden) * 2, M.ResourceOptions.private);
            std.log.info("qwen4 metal: UTQ trellis {d} tensors, {d} dense codes, {d} zero-copy shards, {d} MiB scratch", .{ store.weights.count(), dense.entries.items.len, store.zero_copy_shards, need >> 20 });
            return .{ .a = a, .store = store, .dense = dense, .moe = moe, .fused = fused, .route = route, .mix = mix, .layers = layers, .shared = shared, .normed = normed, .few = few, .shape = shape, .scratch = scratch, .max_rows = rows };
        }

        pub fn deinit(s: *Self) void {
            s.few.deinit();
            s.normed.deinit();
            s.scratch.deinit();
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

        fn codeOf(w: Store.Weight) U.dense.Code {
            return switch (w.rate) {
                .uniform => |u| .{ .bpw_x2 = u.bpw_x2, .cb = u.codebook },
            };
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
                e.* = .{ .words = ref(w.words), .scales = ref(w.scales), .signs = ref(w.signs), .code = codeOf(w) };
            }
            return if (sameSigns(out[0].signs, out[1].signs, c.hidden)) .{ .gate = out[0], .up = out[1], .down = out[2] } else null;
        }

        const prefixes = [_][]const u8{ "model.language_model.", "language_model.", "model.", "" };

        fn routed(store: *const Store, layer: usize, part: []const u8, experts: usize, n: usize, k: usize, p: *cfg.Problem) !Moe.Experts {
            var buf: [128]u8 = undefined;
            const w = for (prefixes) |prefix| {
                const name = try std.fmt.bufPrint(&buf, "{s}layers.{d}.mlp.experts.{s}", .{ prefix, layer, part });
                if (store.get(name)) |w| break w;
            } else return p.reject(try std.fmt.bufPrint(&buf, "layers.{d}.mlp.experts.{s}", .{ layer, part }));
            if (w.experts != experts or w.eff_n != n or w.eff_k != k) return p.reject("UTQ routed expert shape");
            if (w.signs_per_expert) return p.reject("UTQ routed experts need one shared sign vector");
            return .{ .words = ref(w.words), .scales = ref(w.scales), .signs = ref(w.signs), .code = codeOf(w) };
        }

        fn sameSigns(x: Ref, y: Ref, k: usize) bool {
            const n = (k + 127) / 128 * 16;
            return std.mem.eql(u8, x.buf.contents()[x.off..][0..n], y.buf.contents()[y.off..][0..n]);
        }

        /// The dense trellis matrix placed under `name`, checked against the graph's `[n, k]`.
        pub fn matrix(s: *const Self, name: []const u8, n: usize, k: usize) !Dense.Matrix {
            const w = s.store.get(name) orelse return error.MissingUtqTensor;
            if (w.experts > 1 or w.eff_n != n or w.eff_k != k) return error.Qwen4ProjectionShape;
            return .{ .words = ref(w.words), .scales = ref(w.scales), .signs = ref(w.signs), .code = codeOf(w), .n_rt = w.n_rt, .n_cb = w.n_cb, .eff_n = w.eff_n, .eff_k = w.eff_k };
        }
    };
}
