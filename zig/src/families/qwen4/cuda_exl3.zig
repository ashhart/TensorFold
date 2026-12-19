//! Native EXL3 projections and routed experts for the text model.
const std = @import("std");
const cfg = @import("config.zig");
const Reader = @import("reader.zig").Reader;
const shape = @import("exl3_checkpoint.zig");
const routing = @import("cuda_experts.zig");
const serving_rows = @import("native_admission.zig").serving_window;

pub fn Weights(comptime C: type) type {
    const E = C.exl3_experts;
    const U = C.exl3_upload;
    return struct {
        const Self = @This();
        const slab = 16 << 20;
        a: std.mem.Allocator,
        upload: U.Uploader,
        dense: C.exl3.Dense,
        pair: C.exl3.proj_group.Group,
        lane: ?@import("cuda_exl3_lane.zig").Lane(C) = null,
        experts: E.Experts,
        layers: []E.Layer,
        storage: C.DeviceBuffer,
        scratch: E.Scratch,
        route: C.Function,
        mix: C.Function,
        /// TF_QWEN4_CUDA_EXL3_ITEMS: prompt passes over a serving window take the shared item plan.
        items: ?Items = null,

        /// Workspace for grouping already-selected token/expert pairs.
        const Items = struct {
            module: C.Module,
            router: C.grouped.Router,
            buffer: C.DeviceBuffer,
            plan: C.grouped.Plan,
            tile: usize,
            fn layout(l: E.Layer, rows: usize, slots: usize, tile: usize) struct { offsets: [5]u64, bytes: usize } {
                const pairs = rows * slots;
                const count = l.experts + 1; // runWith also routes the id past the last expert
                const items = C.grouped.maxItems(pairs, count, tile);
                const sizes = [_]usize{ pairs * 4 + 16, items * 12 + 16, 16, pairs * 4 + 16, (count + 1) * 4 * ((pairs + 1023) / 1024 + 1) };
                var at: [sizes.len]u64 = undefined;
                var total: usize = 0;
                for (sizes, 0..) |n, i| {
                    at[i] = total;
                    total += (n + 255) / 256 * 256;
                }
                return .{ .offsets = at, .bytes = total };
            }
            fn load(d: anytype, l: E.Layer, rows: usize, slots: usize, tile: usize) !Items {
                const workspace = layout(l, rows, slots, tile);
                const at = workspace.offsets;
                var module = try C.Module.load(d, C.kernels.experts);
                errdefer module.unload();
                const router = try C.grouped.Router.resolve(module);
                const buffer = try C.DeviceBuffer.alloc(d, workspace.bytes);
                const base: u64 = buffer.ptr;
                return .{ .module = module, .router = router, .buffer = buffer, .plan = .{ .members = base + at[0], .items = base + at[1], .counts = base + at[2], .rank = base + at[3], .hist = base + at[4] }, .tile = tile };
            }
            fn unload(it: *Items) void {
                it.buffer.free();
                it.module.unload();
            }
        };

        const SlabSim = struct {
            total: usize = 0,
            used: usize = 0,
            open: bool = false,
            fn add(s: *@This(), len: usize) !void {
                if (len <= slab / 2) {
                    const at = std.mem.alignForward(usize, s.used, 256);
                    if (s.open and at + len <= slab) {
                        s.used = at + len;
                        return;
                    }
                    s.total = try std.math.add(usize, s.total, slab);
                    s.open = true;
                    s.used = len;
                    return;
                }
                s.total = try std.math.add(usize, s.total, len);
            }
        };

        fn itemTile(rows: usize, experts: usize) !usize {
            const tile = try @import("sys").environment.read(u64, "TF_QWEN4_CUDA_EXL3_ITEMS", 0);

            if (rows < serving_rows or tile == 0) return 0;
            if (experts >= C.grouped.max_experts) return error.BadExperts;
            return @intCast(tile);
        }

        pub fn bytes(r: *Reader, c: *const cfg.Config, rows: usize) !usize {
            const prefix = r.namespace.prefix();
            var sim: SlabSim = .{};
            for (0..c.layers) |i| {
                inline for (shape.expert_projections) |part| {
                    for (0..c.experts) |id| {
                        var buf: [320]u8 = undefined;
                        const name = try std.fmt.bufPrint(&buf, "{s}layers.{d}.mlp.experts.{d}.{s}.trellis", .{ prefix, i, id, part });
                        const entry = r.header.get(name) orelse return error.Qwen4RoutedLayer;
                        try sim.add(entry.end - entry.begin);
                    }
                }
                // Match U.layer upload order: pointer tables, k2 tables, and stacked fp16 suh/svh scales.
                for (0..3) |_| try sim.add(try std.math.mul(usize, c.experts, @sizeOf(u64)));
                for (0..3) |_| try sim.add(try std.math.mul(usize, c.experts, @sizeOf(i32)));
                const dim_bytes = try std.math.mul(usize, try std.math.mul(usize, c.experts, c.hidden), 2);
                const width_bytes = try std.math.mul(usize, try std.math.mul(usize, c.experts, c.intermediate), 2);
                try sim.add(dim_bytes);
                try sim.add(dim_bytes);
                try sim.add(width_bytes);
                try sim.add(width_bytes);
                try sim.add(width_bytes);
                try sim.add(dim_bytes);
            }
            const extra = try std.math.add(usize, try E.scratchBytes(geometry(c), rows, c.top_k), denseRoom(c));
            const tile = try itemTile(rows, c.experts);
            const workspace = if (tile == 0) 0 else Items.layout(geometry(c), rows, c.top_k, tile).bytes;
            return std.math.add(usize, try std.math.add(usize, sim.total, extra), workspace);
        }

        fn cudaCodebook(cb: shape.Codebook) C.exl3.Codebook {
            return switch (cb) {
                .inst3 => .inst3,
                .mcg => .mcg,
                .mul1 => .mul1,
            };
        }

        fn geometry(c: *const cfg.Config) E.Layer {
            return .{ .dims = c.hidden, .width = c.intermediate, .experts = c.experts, .codebook = cudaCodebook(c.quant.exl3_codebook), .gate = 0, .up = 0, .down = 0, .gate_k2 = 0, .up_k2 = 0, .down_k2 = 0, .suh_g = 0, .suh_u = 0, .suh_d = 0, .svh_g = 0, .svh_u = 0, .svh_d = 0 };
        }

        fn denseRoom(c: *const cfg.Config) usize {
            // Reserve the head's split-K accumulation bytes plus rotated inputs and counters.
            const w: C.exl3.Weight = .{ .trellis = 0, .suh = 0, .svh = 0, .k = @intCast(c.hidden), .n = @intCast(c.vocab), .halves = 16, .codebook = cudaCodebook(c.quant.exl3_codebook), .stride_k = 0, .stride_nb = 0 };
            const shared: C.exl3.Weight = blk: {
                var gate = w;
                gate.n = @intCast(c.intermediate);
                break :blk gate;
            };
            const rows = C.exl3.proj_group.max_rows;
            const pair = 2 * (rows * c.hidden * 2 + C.exl3.Linear.zBytes(shared, rows) + C.exl3.Linear.counterBytes(shared));
            return pair + C.exl3.Linear.zBytes(w, 128) + C.exl3.Linear.counterBytes(w) + 128 * c.wide() * 2 + (16 << 20);
        }

        pub fn load(a: std.mem.Allocator, r: *Reader, g: anytype, matrices: anytype, rows: usize, p: *cfg.Problem) !Self {
            const c = g.c;
            const driver = g.backend.driver;
            var dense = try C.exl3.Dense.load(driver);
            errdefer dense.unload();
            var experts = try E.Experts.load(driver);
            errdefer experts.unload();
            const layers = try a.alloc(E.Layer, c.layers);
            errdefer a.free(layers);
            const m = geometry(c);
            var storage = try C.DeviceBuffer.alloc(driver, try E.scratchBytes(m, rows, c.top_k));
            errdefer storage.free();
            var u: U.Uploader = .{ .d = driver, .gpa = a, .slab = slab, .max_buffers = c.layers * c.experts * 3 + c.layers * 9 };
            errdefer u.deinit();
            var temp = std.heap.ArenaAllocator.init(a);
            defer temp.deinit();
            var projects: [3][]U.Proj = undefined;
            for (&projects) |*list| list.* = try temp.allocator().alloc(U.Proj, c.experts);
            for (layers, 0..) |*layer, i| {
                for (0..c.experts) |id| {
                    inline for (shape.expert_projections, 0..) |part, j| {
                        var buf: [320]u8 = undefined;
                        const stem = try std.fmt.bufPrint(&buf, "{s}layers.{d}.mlp.experts.{d}.{s}", .{ r.namespace.prefix(), i, id, part });
                        const group = try r.exl3Parts(stem, if (j == 2) c.hidden else c.intermediate, if (j == 2) c.intermediate else c.hidden, c.quant.exl3_codebook, p);
                        projects[j][id] = .{ .trellis = group.parts.trellis.bytes, .suh = group.parts.suh.bytes, .svh = group.parts.svh.bytes, .k2 = group.halves };
                    }
                }
                layer.* = try U.layer(&u, a, c.hidden, c.intermediate, cudaCodebook(c.quant.exl3_codebook), 0, 0, projects[0], projects[1], projects[2]);
            }
            var pair = try C.exl3.proj_group.Group.init(driver, &dense.lin);
            errdefer pair.deinit();
            var matrices_iter = matrices.valueIterator();
            while (matrices_iter.next()) |matrix| {
                if (matrix.exl3_halves == 0) continue;
                const w = weight(matrix.*);
                try dense.reserve(g.backend.stream, w);
                // Both shared projections have this shape. Reserve before any graph capture.
                if (w.k == c.hidden and w.n == c.intermediate)
                    try pair.reserve(g.backend.stream, &.{ w, w });
            }
            try g.backend.drain();
            const tile = try itemTile(rows, c.experts);
            if (tile != 0) try experts.loadItemKernels();
            const items: ?Items = if (tile != 0) try Items.load(driver, m, rows, c.top_k, tile) else null;
            errdefer if (items) |it| {
                var copy = it;
                copy.unload();
            };
            const trial = try @import("sys").environment.read(bool, "TF_QWEN4_CUDA_EXL3_OVERLAP", false);
            var lane = if (trial) try @import("cuda_exl3_lane.zig").Lane(C).init(driver) else null;
            errdefer if (lane) |*v| v.deinit();
            return .{ .lane = lane, .items = items, .a = a, .upload = u, .dense = dense, .pair = pair, .experts = experts, .layers = layers, .storage = storage, .scratch = try E.scratch(storage.ptr, m, rows, c.top_k), .route = try g.activation.?.module.function("q4_route_ranked"), .mix = try g.activation.?.module.function("q4_mix_exl3") };
        }

        pub fn deinit(s: *Self) void {
            if (s.lane) |*v| v.deinit();
            if (s.items) |*it| it.unload();
            s.storage.free();
            s.a.free(s.layers);
            s.experts.unload();
            s.pair.deinit();
            s.dense.unload();
            s.upload.deinit();
        }

        fn weight(matrix: anytype) C.exl3.Weight {
            const n: usize = @intCast(matrix.params.n);
            const k: usize = @intCast(matrix.params.k);
            const strides = C.exl3.strides(k, n, matrix.exl3_halves, false);
            return .{ .trellis = matrix.weight.ptr, .suh = matrix.scales.ptr, .svh = matrix.biases.ptr, .k = @intCast(k), .n = @intCast(n), .halves = matrix.exl3_halves, .codebook = cudaCodebook(matrix.exl3_codebook), .stride_k = strides.k, .stride_nb = strides.nb };
        }

        pub fn projectPair(s: *Self, stream: C.Stream, a: anytype, b: anytype, x: anytype, ya: anytype, yb: anytype) !bool {
            const input = try x.buffer.at(x.offset);
            const ms = [_]C.exl3.proj_group.Member{
                .{ .w = weight(a), .x = input, .y = try ya.buffer.at(ya.offset), .dt = .bf16 },
                .{ .w = weight(b), .x = input, .y = try yb.buffer.at(yb.offset), .dt = .bf16 },
            };
            if (s.dense.implementation != .reference or !C.exl3.proj_group.Group.fits(&ms, x.rows)) return false;
            try s.pair.run(stream, &ms, x.rows);
            return true;
        }

        pub fn project(s: *Self, stream: C.Stream, matrix: anytype, x: anytype, y: anytype) !void {
            try s.dense.decode(stream, weight(matrix), try x.buffer.at(x.offset), .bf16, x.rows, try y.buffer.at(y.offset), .bf16);
        }

        pub fn forward(s: *Self, stream: C.Stream, layer: usize, x: anytype, logits: anytype, shared_gate: anytype, shared: anytype, picks: anytype, weights: anytype, y: anytype) !void {
            const w = try s.routeSlots(stream, layer, x, logits, picks, weights);
            try s.combine(stream, layer, w, shared_gate, shared, y);
        }

        fn routeSlots(s: *Self, stream: C.Stream, layer: usize, x: anytype, logits: anytype, picks: anytype, weights: anytype) !routing.Binding {
            const l = s.layers[layer];
            const rows = x.rows;
            const in = try routing.bind(x, rows, l.dims, .bf16);
            const ids = try routing.bind(picks, rows, s.scratch.slots, .i32);
            const w = try routing.bind(weights, rows, s.scratch.slots, .bf16);
            try routing.dispatchRoute(C, s.route, stream, try routing.bind(logits, rows, l.experts, .bf16), ids, w, rows);
            const plan: ?E.Items = if (s.items) |*it| (if (rows >= serving_rows) .{ .router = &it.router, .plan = it.plan, .tile = it.tile } else null) else null;
            try s.experts.runWith(stream, l, in.addr, l.dims, .bf16, ids.addr, 0, rows, 0, s.scratch, 0, plan);
            return w;
        }

        fn combine(s: *Self, stream: C.Stream, layer: usize, w: routing.Binding, shared_gate: anytype, shared: anytype, y: anytype) !void {
            const l = s.layers[layer];
            const rows = y.rows;
            try routing.dispatchMix(C, s.mix, stream, .{ .addr = s.scratch.y, .elements = 0 }, w, try routing.bind(shared, rows, l.dims, .bf16), try routing.bind(shared_gate, rows, 1, .bf16), try routing.bind(y, rows, l.dims, .bf16), rows, l.dims);
        }

        /// Only the routed slots move. The caller's stream owns every projection, the activation and the final mix.
        pub fn parallel(s: *Self, g: anytype, arena: anytype, layer: usize, d: anytype, sr: anytype, x: anytype, logits: anytype) !?@TypeOf(x) {
            try g.backend.checkHealthy();
            const rows = x.rows;
            if (s.items != null and rows >= serving_rows) return null;
            const width = g.c.intermediate;
            if (s.dense.implementation != .reference or x.width != 2048 or width != 512) return null;
            if (d.gate.exl3_halves == 0 or d.up.exl3_halves == 0 or d.down.exl3_halves == 0) return null;
            if (d.gate.params.k != x.width or d.up.params.k != x.width or d.down.params.k != width) return null;
            if (d.gate.params.n != width or d.up.params.n != width or d.down.params.n != x.width) return null;
            if (sr.params.k != x.width or sr.params.n != 1) return null;
            const moe = @import("moe_quant.zig");
            try moe.geometry(g.c);
            try moe.shape(x, rows, g.c.hidden, .bf16);
            try moe.shape(logits, rows, moe.experts, .bf16);
            const mark = arena.used;
            const gate = try arena.take(rows, width, .bf16);
            const up = try arena.take(rows, width, .bf16);
            const input = try x.buffer.at(x.offset);
            const ms = [_]C.exl3.proj_group.Member{
                .{ .w = weight(d.gate), .x = input, .y = try gate.buffer.at(gate.offset), .dt = .bf16 },
                .{ .w = weight(d.up), .x = input, .y = try up.buffer.at(up.offset), .dt = .bf16 },
            };
            if (!C.exl3.proj_group.Group.fits(&ms, rows)) {
                try arena.rewind(mark);
                return null;
            }
            const gate_score = try arena.take(rows, 1, .bf16);
            const act = try arena.take(rows, width, .bf16);
            const shared = try arena.take(rows, x.width, .bf16);
            const y = try arena.take(rows, x.width, .bf16);
            const picks = try arena.take(rows, g.c.top_k, .i32);
            const weights = try arena.take(rows, g.c.top_k, .bf16);
            const stream = g.backend.stream;
            const side = &s.lane.?;
            errdefer side.drain(g.backend) catch {
                g.backend.poison();
            };
            try side.fork(stream);
            const w = try s.routeSlots(side.stream, layer, x, logits, picks, weights);
            try side.signal();
            try g.project(sr, x, gate_score);
            try s.pair.run(stream, &ms, rows);
            try g.swiglu(gate, up, act);
            try g.project(d.down, act, shared);
            try side.join(stream);
            try s.combine(stream, layer, w, gate_score, shared, y);
            return y;
        }
    };
}
