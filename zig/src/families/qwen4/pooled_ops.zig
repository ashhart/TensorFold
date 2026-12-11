//! NVFP4 routed experts the placement holds itself (device_weights.zig).
const std = @import("std");
const sys = @import("sys");
const stages = @import("gpu_stages.zig");
const ExpertGate = @import("expert_cache.zig").Gate;
pub fn Pooled(comptime G: type) type {
    const B = G.Storage;
    const Ops = @import("gpu_ops.zig").Ops(G);
    const Model = @import("model.zig").Model(B);
    const Tensor = Ops.Tensor;
    return struct {
        const fusing = @hasDecl(G, "gateUpAct");
        fn fuses(o: *const Ops) bool {
            if (comptime !fusing) return false;
            return o.gpu.fused != null and o.trace == null;
        }
        /// TF_QWEN4_EXPERT_REF=1 (diagnostic): pooled experts too go through the host-routed reference.
        fn reference() bool {
            return (sys.environment.read(bool, "TF_QWEN4_EXPERT_REF", false) catch false);
        }
        /// The routed feed-forward: host routing from device logits; experts, SwiGLU and combine on the device.
        pub fn routed(o: *Ops, layer: usize, x: Tensor) !Tensor {
            if (comptime !@hasDecl(G, "moeCombine")) return error.Qwen4RoutedLayer;
            const r = o.model.layers[layer].routed orelse return error.Qwen4RoutedLayer;
            const c = o.model.c;
            const rows = x.rows;
            const topk = c.top_k;
            const slots = topk + 1;
            const hidden = c.hidden;
            if (x.width != hidden) return error.Qwen4RoutedShape;
            if (comptime @hasDecl(G, "moeExperts")) if (r.pools) |pools| if (!reference()) return routedPooled(o, layer, r, pools, x);
            const out = try Ops.take(o, rows, hidden);
            const ys = try Ops.take(o, rows * slots, hidden);
            const weights = try o.scratch.take(rows, slots, .f32);
            const mark = o.scratch.used;
            // The live CUDA path routes on fp32 logits with the shared gate's logit as column NE.
            const ld = c.experts + 1;
            const lf = try o.host.alloc(f32, rows * ld);
            defer o.host.free(lf);
            if (comptime @hasDecl(G, "routerLogits")) {
                const logits = try o.scratch.take(rows, ld, .f32);
                try o.gpu.routerLogits(r.router, r.shared_gate, x, logits);
                try o.gpu.read(logits, std.mem.sliceAsBytes(lf));
            } else {
                const logits = try o.project(r.router, x);
                const gates = try o.project(r.shared_gate, x);
                const lh = try o.host.alloc(u16, rows * c.experts);
                defer o.host.free(lh);
                const gh = try o.host.alloc(u16, rows);
                defer o.host.free(gh);
                try o.gpu.read(logits, std.mem.sliceAsBytes(lh));
                try o.gpu.read(gates, std.mem.sliceAsBytes(gh));
                for (0..rows) |row| {
                    for (0..c.experts) |i| lf[row * ld + i] = bf16(lh[row * c.experts + i]);
                    lf[row * ld + c.experts] = bf16(gh[row]);
                }
            }
            try o.scratch.rewind(mark);
            if (r.experts.len != c.experts) return error.Qwen4RoutedLayer;
            const picks = try o.host.alloc(u32, rows * topk);
            defer o.host.free(picks);
            const w = try o.host.alloc(f32, rows * slots);
            defer o.host.free(w);
            for (0..rows) |row| {
                route(lf[row * ld ..][0..c.experts], picks[row * topk ..][0..topk], w[row * slots ..][0..topk]);
                w[row * slots + topk] = bf16Round(sigmoid(bf16Round(lf[row * ld + c.experts])));
            }
            try o.scratch.backend.write(weights.buffer, weights.offset, std.mem.sliceAsBytes(w));
            for (0..rows) |row| {
                const xr = try x.row(row);
                for (0..slots) |s| {
                    const m = if (s < topk) r.experts[picks[row * topk + s]] else r.shared;
                    const gate = try o.project(m.gate, xr);
                    const up = try o.project(m.up, xr);
                    const act = try Ops.take(o, 1, gate.width);
                    try o.gpu.swiglu(gate, up, act);
                    const y = try o.project(m.down, act);
                    try o.scratch.backend.copy(ys.buffer, ys.offset + (row * slots + s) * hidden * 2, y.buffer, y.offset, hidden * 2);
                    try o.scratch.rewind(mark);
                }
            }
            try o.gpu.moeCombine(ys, weights, out, slots);
            try o.note(layer, "mlp", "routed", out);
            return out;
        }
        /// Everything on the device: fp32 router, route, pooled gate/up experts, SwiGLU, pooled down.
        fn routedPooled(o: *Ops, layer: usize, r: Model.Routed, pools: Model.Pools, x: Tensor) !Tensor {
            const c = o.model.c;
            const rows = x.rows;
            const topk = c.top_k;
            const slots = topk + 1;
            const n = rows * slots;
            const out = try Ops.take(o, rows, c.hidden);
            const mark = o.scratch.used;
            stages.at(.router);
            const cached = comptime @TypeOf(pools.cache) != ?*anyopaque;
            // With the cache, the next layer's router also runs on this input: its picks are read ahead meanwhile.
            const next: ?Model.Routed = if (comptime cached) blk: {
                const ec = pools.cache orelse break :blk null;
                if (!ec.forecasting() or layer + 1 >= o.model.layers.len) break :blk null;
                if (rows > o.ahead_rows and !@import("expert_forecast.zig").prefillFromEnv()) break :blk null;
                const nr = o.model.layers[layer + 1].routed orelse break :blk null;
                break :blk if (nr.pools != null and nr.pools.?.cache == pools.cache) nr else null;
            } else null;
            // TF_QWEN4_EXPERT_FORECAST_SRC=1 (a decode token through the pipe).
            const told = if (comptime cached and @hasDecl(G, "aheadCut")) next != null and rows <= o.ahead_rows and o.hidden != null and @import("expert_forecast.zig").source() == .mixer and pools.cache.?.pipelined(rows, topk) else false;
            const both = next != null and !told;
            const logits = try o.scratch.take(if (both) 2 * rows else rows, c.experts + 1, .f32);
            const picks = try o.scratch.take(if (both) 2 * rows else rows, slots, .f32);
            const pick = rowsOf(picks, 0, rows);
            const weights = try o.scratch.take(if (both) 2 * rows else rows, slots, .f32);
            const weight = rowsOf(weights, 0, rows);
            const paired = comptime fusing and @hasDecl(G, "routerPair");
            if (paired and both and fuses(o)) {
                // Both routers in one dispatch and both routes in another (the same per-row kernels).
                try o.gpu.routerPair(r.router, r.shared_gate, next.?.router, next.?.shared_gate, x, logits);
                try o.gpu.moeRoute(logits, picks, weights, c.experts, topk);
            } else {
                try o.gpu.routerLogits(r.router, r.shared_gate, x, rowsOf(logits, 0, rows));
                try o.gpu.moeRoute(rowsOf(logits, 0, rows), pick, weight, c.experts, topk);
            }
            if (next) |nr| if (both and !(paired and fuses(o))) {
                try o.gpu.routerLogits(nr.router, nr.shared_gate, x, rowsOf(logits, rows, rows));
                try o.gpu.moeRoute(rowsOf(logits, rows, rows), rowsOf(picks, rows, rows), rowsOf(weights, rows, rows), c.experts, topk);
            };
            if (!cached or pools.cache == null) {
                try routedExperts(o, pools, r.shared, x, pick, weight, out, rows, n);
            } else if (comptime cached and @hasDecl(G, "gateSignal")) pipe: {
                // Pipelined: the GPU sets the gate after the route and waits before the experts.
                const ec = pools.cache.?;
                if (!ec.pipelined(rows, topk)) break :pipe try routedDrained(o, layer, r, pools, x, picks, pick, weight, out, next != null);
                const v = ec.nextTicket();
                @import("expert_lat.zig").attach(o.gpu.backend.commands);
                o.gpu.pipe = .{ .ctx = ec, .quiesce = struct {
                    fn wait(p: *anyopaque) anyerror!void {
                        return @as(@TypeOf(ec), @ptrCast(@alignCast(p))).quiesce();
                    }
                }.wait };
                const ev = try o.gpu.gateSignal(v);
                const base: [*]const u8 = picks.buffer.contents();
                const fc = @import("expert_forecast.zig");
                const hostk = told and rows == 1 and fc.hostTopK();
                const ap: ?Tensor = if (comptime @hasDecl(G, "aheadCut")) (if (told) try o.gpu.aheadPicks(layer, if (hostk) c.experts + 1 else slots, rows) else null) else null;
                try ec.post(.{ .layer = layer, .picks = @ptrCast(@alignCast(base + picks.offset)), .rows = rows, .stride = slots, .topk = topk, .predicted = next != null, .reached = v, .gate = ExpertGate.of(@TypeOf(ev), ev), .told = if (ap) |to| .{ .gate = ExpertGate.of(@TypeOf(ev), o.gpu.ahead.?.told), .at = @ptrCast(@alignCast(to.buffer.contents() + to.offset)), .experts = if (hostk) c.experts else 0 } else null });
                // TF_QWEN4_EXPERT_AHEAD_JOIN: the prediction first, in the early pass's buffer.
                const split = ec.splitOffset(rows);
                const join = ap != null and split != null and fc.joined();
                if (join) try aheadPass(o, layer, next.?, ap.?, v, false);
                // The shared expert beside the pass that follows it, where nothing lies between the two.
                const beside: ?Beside = if (split != null and (ap == null or join) and sharedBeside(o, r.shared, n)) .{ .shared = r.shared, .out = out } else null;
                if (beside == null) try sharedExpert(o, r.shared, x, out);
                if (ap != null and !join) try aheadPass(o, layer, next.?, ap.?, v, true);
                if (split) |late| {
                    // TF_QWEN4_EXPERT_SPLIT: the resident experts too, before the wait.
                    const t = try slotRows(o, n);
                    stages.at(.early);
                    try slotPass(o, pools, null, x, pick, t, n, beside);
                    try o.gpu.earlyCut(v);
                    try o.gpu.gateWait(v + 1);
                    stages.at(.late);
                    try slotPass(o, pools, late, x, pick, t, n, null);
                    try o.gpu.moeCombineShared(t.ys, weight, out, topk);
                } else {
                    try o.gpu.gateWait(v + 1);
                    try pooledOnly(o, pools, x, pick, weight, out, n, null);
                }
            } else if (comptime cached) {
                try routedDrained(o, layer, r, pools, x, picks, pick, weight, out, next != null);
            }
            try o.scratch.rewind(mark);
            try o.note(layer, "mlp", "routed", out);
            return out;
        }
        /// The read-ahead's prediction of layer + 1 (expert_ahead.zig) into `to`, then its event at `v`.
        fn aheadPass(o: *Ops, layer: usize, next: Model.Routed, to: Tensor, v: u64, own: bool) !void {
            if (comptime !@hasDecl(G, "aheadCut")) return;
            stages.at(.ahead);
            try @import("expert_ahead.zig").encode(o, layer + 1, next, o.hidden.?, to);
            try o.gpu.aheadCut(v, own);
        }
        /// The expert ids reach the host (one drain per layer).
        pub fn routedDrained(o: *Ops, layer: usize, r: Model.Routed, pools: Model.Pools, x: Tensor, picks: Tensor, pick: Tensor, weight: Tensor, out: Tensor, predicted: bool) !void {
            const c = o.model.c;
            const rows = x.rows;
            const topk = c.top_k;
            const slots = topk + 1;
            {
                const ec = pools.cache.?;
                try ec.quiesce();
                const ids = try o.host.alloc(u32, picks.rows * slots);
                defer o.host.free(ids);
                const t0 = @TypeOf(ec.*).now();
                try o.gpu.read(picks, std.mem.sliceAsBytes(ids));
                const t1 = @TypeOf(ec.*).now();
                ec.ns_drain += t1 - t0;
                defer ec.ns_forecast += @TypeOf(ec.*).now() - t1;
                const block = @max(1, ec.capacity() / topk);
                var first: usize = 0;
                while (first < rows) : (first += block) {
                    const len = @min(block, rows - first);
                    // A later block reuses slots an earlier block's queued kernels still read.
                    if (first > 0) try o.gpu.sync();
                    const td = @TypeOf(ec.*).now();
                    try ec.demand(layer, ids[first * slots ..][0 .. len * slots], len, slots, topk);
                    ec.ns_demand += @TypeOf(ec.*).now() - td;
                    const block_mark = o.scratch.used;
                    try routedExperts(o, pools, r.shared, rowsOf(x, first, len), rowsOf(pick, first, len), rowsOf(weight, first, len), rowsOf(out, first, len), len, len * slots);
                    try o.scratch.rewind(block_mark);
                }
                if (predicted) {
                    // This layer's experts start on the GPU now.
                    try o.gpu.submit();
                    try o.gpu.begin();
                    try ec.forecast(layer + 1, ids[rows * slots ..], rows, slots, topk);
                }
            }
        }
        /// Pooled gate/up, SwiGLU, pooled down, the shared expert into `out`, then the combine (shared last).
        fn routedExperts(o: *Ops, pools: Model.Pools, shared: Model.Dense, x: Tensor, pick: Tensor, weight: Tensor, out: Tensor, rows: usize, n: usize) !void {
            _ = rows;
            try pooledOnly(o, pools, x, pick, weight, out, n, shared);
        }
        /// Whether one row's shared expert runs beside its routed pass (TF_QWEN4_SIDE bit 4; the fused gate/up/SwiGLU).
        fn sharedBeside(o: *const Ops, shared: Model.Dense, n: usize) bool {
            if (comptime !(fusing and @hasDecl(G, "side"))) return false;
            return n == o.model.c.top_k + 1 and @import("metal_fused.zig").side(4) and fuses(o) and o.gpu.fusesGateUp(shared.gate, shared.up);
        }
        /// The shared expert into `out` (the combine adds the routed slots to it).
        fn sharedExpert(o: *Ops, shared: Model.Dense, x: Tensor, out: Tensor) !void {
            stages.at(.shared);
            if (comptime fusing) if (fuses(o) and o.gpu.fusesGateUp(shared.gate, shared.up)) {
                // gate, up and SwiGLU: one dispatch.
                const sa = try Ops.take(o, x.rows, @intCast(shared.gate.params.n));
                try o.gpu.gateUpAct(shared.gate, shared.up, x, sa);
                try o.gpu.project(shared.down, sa, out);
                return;
            };
            const sg = try o.project(shared.gate, x);
            const su = try o.project(shared.up, x);
            const sa = try Ops.take(o, x.rows, sg.width);
            try o.gpu.swiglu(sg, su, sa);
            try o.gpu.project(shared.down, sa, out);
        }
        /// Pooled gate/up, SwiGLU, pooled down, then (after the shared expert, when given) the combine.
        fn pooledOnly(o: *Ops, pools: Model.Pools, x: Tensor, pick: Tensor, weight: Tensor, out: Tensor, n: usize, shared: ?Model.Dense) !void {
            const t = try slotRows(o, n);
            stages.at(.late);
            const beside: ?Beside = if (shared) |sh| (if (sharedBeside(o, sh, n)) .{ .shared = sh, .out = out } else null) else null;
            try slotPass(o, pools, null, x, pick, t, n, beside);
            if (shared) |sh| if (beside == null) try sharedExpert(o, sh, x, out);
            stages.at(.late);
            try o.gpu.moeCombineShared(t.ys, weight, out, o.model.c.top_k);
        }
        /// The routed slots' rows: each slot's gate and up projections, their activation and its down projection.
        const SlotRows = struct { gate: Tensor, up: Tensor, act: Tensor, ys: Tensor };
        fn slotRows(o: *Ops, n: usize) !SlotRows {
            const c = o.model.c;
            return .{ .gate = try Ops.take(o, n, c.moe_intermediate), .up = try Ops.take(o, n, c.moe_intermediate), .act = try Ops.take(o, n, c.moe_intermediate), .ys = try Ops.take(o, n, c.hidden) };
        }
        /// Pooled gate/up, SwiGLU and pooled down into `t`.
        const Beside = struct { shared: Model.Dense, out: Tensor };
        fn slotPass(o: *Ops, pools: Model.Pools, late: ?usize, x: Tensor, pick: Tensor, t: SlotRows, n: usize, beside: ?Beside) !void {
            const slots = o.model.c.top_k + 1;
            // One row's gate and up are a dispatch each (no slot grouping), reading x and writing their own rows.
            const side = (comptime @hasDecl(G, "side")) and n == slots and (beside != null or @import("metal_fused.zig").side(1));
            const sa: ?Tensor = if (beside) |b| try Ops.take(o, x.rows, @intCast(b.shared.gate.params.n)) else null;
            if (side) o.gpu.side(true);
            // TF_QWEN4_Q2_WIDE=3: gate and up of 2-bit slots in one dispatch (the same values).
            const gate_up = if (comptime @hasDecl(G, "moeExpertsPair")) try o.gpu.moeExpertsPair(pools.gate, pools.up, pools.slot_map, late orelse pools.map_offset, x, pick, t.gate, t.up, slots, late != null) else false;
            if (gate_up) {} else if (late) |offset| {
                if (comptime !@hasDecl(G, "moeExpertsKeep")) return error.Qwen4RoutedLayer;
                try o.gpu.moeExpertsKeep(pools.gate, pools.slot_map, offset, x, pick, t.gate, slots, true);
                try o.gpu.moeExpertsKeep(pools.up, pools.slot_map, offset, x, pick, t.up, slots, true);
            } else {
                try o.gpu.moeExperts(pools.gate, pools.slot_map, pools.map_offset, x, pick, t.gate, slots);
                try o.gpu.moeExperts(pools.up, pools.slot_map, pools.map_offset, x, pick, t.up, slots);
            }
            if (comptime fusing) if (beside) |b| try o.gpu.gateUpAct(b.shared.gate, b.shared.up, x, sa.?);
            if (side) o.gpu.side(false);
            // The activation kernel takes at most 128 rows; the slots run in row blocks.
            var first: usize = 0;
            while (first < n) : (first += 128) {
                const len = @min(128, n - first);
                try o.gpu.swiglu(rowsOf(t.gate, first, len), rowsOf(t.up, first, len), rowsOf(t.act, first, len));
            }
            const pair = (comptime @hasDecl(G, "side")) and beside != null;
            if (pair) o.gpu.side(true);
            defer if (pair) o.gpu.side(false);
            if (beside) |b| try o.gpu.project(b.shared.down, sa.?, b.out);
            if (late) |offset| {
                if (comptime @hasDecl(G, "moeExpertsKeep")) try o.gpu.moeExpertsKeep(pools.down, pools.slot_map, offset, t.act, pick, t.ys, 1, true);
            } else try o.gpu.moeExperts(pools.down, pools.slot_map, pools.map_offset, t.act, pick, t.ys, 1);
        }
        pub fn rowsOf(t: Tensor, first: usize, len: usize) Tensor {
            var v = t;
            v.offset += first * t.width * t.kind.bytes();
            v.rows = len;
            return v;
        }
        fn bf16(h: u16) f32 {
            return @bitCast(@as(u32, h) << 16);
        }
        pub fn bf16Round(v: f32) f32 {
            const u: u32 = @bitCast(v);
            if (std.math.isNan(v)) return v;
            const rounded = (u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000;
            return @bitCast(rounded);
        }
        pub fn sigmoid(v: f32) f32 {
            return 1.0 / (1.0 + @exp(-v));
        }
        /// Top-k by repeated max (lower id on ties), then exp(v - top) over the picks, normalized.
        pub fn route(logits: []const f32, picks: []u32, w: []f32) void {
            var taken: [1024]bool = @splat(false);
            var ex: [16]f32 = undefined;
            var top: f32 = 0;
            var total: f32 = 0;
            for (picks, 0..) |*pick, k| {
                var bv: f32 = -std.math.inf(f32);
                var bi: usize = std.math.maxInt(usize);
                for (logits, 0..) |v, i| {
                    if (taken[i]) continue;
                    if (v > bv or (v == bv and i < bi)) {
                        bv = v;
                        bi = i;
                    }
                }
                taken[bi] = true;
                pick.* = @intCast(bi);
                if (k == 0) top = bv;
                ex[k] = @exp(bv - top);
                total += ex[k];
            }
            for (w, 0..) |*v, k| v.* = bf16Round(ex[k] / total);
        }
    };
}
