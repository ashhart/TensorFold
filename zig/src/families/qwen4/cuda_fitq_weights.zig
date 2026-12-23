//! Qwen4 adapters for the shipped FITQ dense and mixed-rate routed expert kits.
const std = @import("std");
const contract = @import("cuda_fitq_contract.zig");
const storage = @import("cuda_fitq_storage.zig");
const native = @import("cuda_experts.zig");
const Reader = @import("reader.zig").Reader;
const cfg = @import("config.zig");

pub fn Weights(comptime C: type) type {
    const fq = C.fitq;
    const fdense = fq.dense;
    const fmoe = fq.moe;
    return struct {
        const Self = @This();
        const Group = struct { table_id: usize, len: u8, ids: [3]usize };
        a: std.mem.Allocator,
        kernels: fq.Kernels,
        dense: fdense.Kit,
        buf: C.DeviceBuffer,
        names: std.StringHashMapUnmanaged(usize),
        groups: std.AutoHashMapUnmanaged(usize, Group) = .empty,
        layers: []fmoe.Owned,
        lane: ?@import("cuda_exl3_lane.zig").Lane(C) = null,
        moe: ?fmoe.Experts = null,
        work: ?fmoe.Work = null,
        expert_out: ?C.DeviceBuffer = null,
        activation: ?@import("cuda_fitq_activation.zig").Activation(C) = null,
        router_module: ?C.Module = null,
        router: ?C.grouped.Router = null,
        router_buf: ?C.DeviceBuffer = null,
        plan: C.grouped.Plan = .{ .members = 0, .items = 0, .counts = 0, .rank = 0, .hist = 0 },
        route: ?C.Function = null,
        mix: ?C.Function = null,
        cap: u32,
        is_v2: bool = false,

        pub fn bytes(b: anytype, a: std.mem.Allocator, r: *Reader, c: *const cfg.Config, rows: usize, p: *cfg.Problem) !usize {
            const inv = try contract.inventory(a, r.checkpoint.fitq orelse return error.MissingFitq, c, r.namespace, r.header, p);
            defer contract.freeInventory(a, inv);
            const sms: u32 = @intCast(@max(try b.context.?.attribute(.multiprocessor_count), 1));
            return (try storage.Plan.of(C, inv, r.checkpoint.fitq.?, c, rows, sms)).required();
        }

        pub fn load(a: std.mem.Allocator, r: *Reader, g: anytype, rows: usize, p: *cfg.Problem) !Self {
            const index = r.checkpoint.fitq orelse return error.MissingFitq;
            const inv = try contract.inventory(a, index, g.c, r.namespace, r.header, p);
            defer contract.freeInventory(a, inv);
            const d = g.backend.driver;
            const s = g.backend.stream;
            var kernels = try fq.Kernels.load(d);
            errdefer kernels.unload();
            const pl = try storage.Plan.of(C, inv, index, g.c, rows, kernels.sms);
            var buf = try C.DeviceBuffer.alloc(d, pl.buf);
            errdefer buf.free();
            var staging = try C.DeviceBuffer.alloc(d, pl.staging);
            defer staging.free();
            var ones = try C.DeviceBuffer.alloc(d, pl.ones);
            defer ones.free();
            try ones.fill8(1, s.handle);
            var bad_scales = try C.DeviceBuffer.alloc(d, 16);
            defer bad_scales.free();
            try bad_scales.fill8(0, s.handle);
            var is_v2 = false;
            for (inv.dense) |m| is_v2 = is_v2 or m.first.isFitq2();
            for (inv.layers) |list| for (list) |w| {
                is_v2 = is_v2 or w.gu.first.isFitq2() or w.down.first.isFitq2();
            };
            var signs: std.StringHashMapUnmanaged(u64) = .empty;
            defer signs.deinit(a);
            var at: usize = 0;
            for (index.records) |record| if (record.kind == .signs) {
                at = try storage.alignUp(at, 16);
                try buf.upload(at, record.parts.bits);
                try signs.put(a, record.name, try buf.at(at));
                at = try storage.add(at, record.parts.bits.len);
            };
            var ngroups: usize = 0;
            for (inv.dense, 0..) |_, i| if (storage.denseGroupLen(inv.dense, i) >= 2) {
                ngroups += 1;
            };
            const calls = try a.alloc(fdense.Call, inv.dense.len + ngroups);
            defer a.free(calls);
            var names: std.StringHashMapUnmanaged(usize) = .empty;
            errdefer names.deinit(a);
            var groups: std.AutoHashMapUnmanaged(usize, Group) = .empty;
            errdefer groups.deinit(a);
            for (inv.dense, calls[0..inv.dense.len], 0..) |m, *call, i| {
                const matrix = try pack(&kernels, s, m, &buf, &at, &staging, ones.ptr, bad_scales.ptr, true);
                call.* = try fdense.Call.of(.{ .m = matrix, .isign = try sign(signs, m.first) }, 16, matrix.n);
                if (matrix.n >= 65536) call.max_rows = 128;
                try names.put(a, m.first.name, i);
            }
            var gi_out: usize = inv.dense.len;
            for (inv.dense, 0..) |_, i| {
                const gn = storage.denseGroupLen(inv.dense, i);
                if (gn < 2) continue;
                var gc: fdense.Call = .{};
                var gids: [3]usize = .{ 0, 0, 0 };
                for (0..gn) |j| {
                    const mat = calls[i + j].ms[0];
                    try gc.add(mat, 16, mat.m.n);
                    gids[j] = i + j;
                }
                calls[gi_out] = gc;
                try groups.put(a, i, .{ .table_id = gi_out, .len = @intCast(gn), .ids = gids });
                gi_out += 1;
            }
            const layers = try a.alloc(fmoe.Owned, inv.layers.len);
            errdefer a.free(layers);
            var loaded: usize = 0;
            errdefer for (layers[0..loaded]) |*l| l.free();
            const ms = try a.alloc(fq.Matrix, 2 * g.c.experts);
            defer a.free(ms);
            const ss = try a.alloc(u64, ms.len);
            defer a.free(ss);
            for (inv.layers, layers) |list, *layer| {
                const e = list.len;
                for (list, 0..) |w, id| {
                    ms[id] = try pack(&kernels, s, w.gu, &buf, &at, &staging, ones.ptr, bad_scales.ptr, false);
                    ms[e + id] = try pack(&kernels, s, w.down, &buf, &at, &staging, ones.ptr, bad_scales.ptr, false);
                    ss[id] = try sign(signs, w.gu.first);
                    ss[e + id] = try sign(signs, w.down.first);
                }
                layer.* = try fmoe.Owned.init(d, s, a, ms[0..e], ss[0..e], ms[e .. 2 * e], ss[e .. 2 * e]);
                loaded += 1;
                if (layer.buf.len != try storage.layerBytes(C, list)) return error.FitqStoragePlanShort;
            }
            if (is_v2) {
                var bad: u32 = 0;
                try bad_scales.download(0, std.mem.asBytes(&bad));
                if (bad != 0) return error.BadRowScale;
            }
            if (at > pl.buf) return error.FitqStoragePlanShort;
            var dense = try fdense.Kit.init(a, d, &kernels, storage.cap(rows), calls);
            errdefer dense.deinit();
            if ((if (dense.work) |w| w.len else @as(usize, 0)) > pl.dense_work) return error.FitqStoragePlanShort;
            if ((if (dense.once) |o| o.len else @as(usize, 0)) > pl.dense_once) return error.FitqStoragePlanShort;
            var out: Self = .{ .a = a, .kernels = kernels, .dense = dense, .buf = buf, .names = names, .groups = groups, .layers = layers, .cap = storage.cap(rows), .is_v2 = is_v2 };
            errdefer out.dropMoe();
            if (layers.len > 0) {
                out.lane = try @import("cuda_exl3_lane.zig").Lane(C).init(d);
                out.expert_out = try C.DeviceBuffer.alloc(d, pl.expert_out);
                out.activation = .{ .function = try g.activation.?.module.function("qwen4_dense_act") };
                out.moe = try fmoe.Experts.load(d);
                out.work = try fmoe.Work.init(d, out.cap, @intCast(g.c.top_k), @intCast(g.c.experts), @intCast(g.c.intermediate), @intCast(g.c.hidden));
                if (out.work.?.buf.len != pl.moe_work) return error.FitqStoragePlanShort;
                out.router_module = try C.Module.load(d, C.kernels.experts);
                out.router = try C.grouped.Router.resolve(out.router_module.?);
                const rp = try @import("cuda_safetensors_experts.zig").planLayout(out.cap, g.c.experts + 1, C.grouped.small);
                out.router_buf = try C.DeviceBuffer.alloc(d, rp.total);
                const base = out.router_buf.?.ptr;
                out.plan = .{ .members = base + rp.members, .items = base + rp.items, .counts = base + rp.counts, .rank = if (rp.wide) base + rp.rank else 0, .hist = if (rp.wide) base + rp.hist else 0 };
                out.route = try g.activation.?.module.function("q4_route_ranked");
                out.mix = try g.activation.?.module.function("q4_mix_exl3");
            }
            try s.synchronize();
            return out;
        }

        fn sign(signs: std.StringHashMapUnmanaged(u64), r: *const contract.Record) !u64 {
            return if (r.sign_in) |name| signs.get(name) orelse error.FitqMissingPart else 0;
        }

        fn pack(kernels: *const fq.Kernels, s: C.Stream, p: contract.Projection, dst: *C.DeviceBuffer, at: *usize, staging: *C.DeviceBuffer, ones: u64, bad_scales: u64, dense: bool) !fq.Matrix {
            const r = p.first;
            const cd = try storage.code(C, r);
            const n: u32 = @intCast(p.n());
            const k: u32 = @intCast(r.shape[1]);
            const offsets = try storage.MatrixLayout.of(C, p, dense, at.*);
            at.* = offsets.end;
            var osign: u64 = 0;
            if (offsets.output_signs) |o_at| {
                try dst.upload(o_at, r.parts.out_signs);
                if (p.second) |up| try dst.upload(o_at + r.parts.out_signs.len, up.parts.out_signs);
                osign = try dst.at(o_at);
            }
            const r0_raw = contract.rawBytes(r);
            try staging.upload(0, r0_raw);
            var st_at: usize = r0_raw.len;
            var up_raw_off: usize = 0;
            if (p.second) |up| {
                if (r.isFitq2()) st_at = try storage.alignUp(st_at, 16);
                up_raw_off = st_at;
                try staging.upload(up_raw_off, contract.rawBytes(up));
                st_at = try storage.add(up_raw_off, contract.rawBytes(up).len);
            }
            var m: fq.Matrix = .{ .code = cd, .w = try dst.at(offsets.weight), .n = n, .k = k, .srow = try dst.at(offsets.scales), .osign = osign, .rot_in = @intCast(r.rot_in), .rot_out = @intCast(r.rot_out), .unit = if (r.kind == .plain8) 1 else r.unit };
            if (r.s_row_f32) {
                const s0_off = try storage.alignUp(st_at, 16);
                try staging.upload(s0_off, r.parts.s_row);
                try kernels.srowF32ToF16(s, try staging.at(s0_off), m.srow, @intCast(r.shape[0]), bad_scales);
                if (p.second) |up| {
                    const s1_off = try storage.alignUp(try storage.add(s0_off, r.parts.s_row.len), 16);
                    try staging.upload(s1_off, up.parts.s_row);
                    try kernels.srowF32ToF16(s, try staging.at(s1_off), m.srow + r.shape[0] * 2, @intCast(up.shape[0]), bad_scales);
                }
            } else {
                try dst.upload(offsets.scales, r.parts.s_row);
                if (p.second) |up| try dst.upload(offsets.scales + r.parts.s_row.len, up.parts.s_row);
            }
            if (r.isFitq2()) {
                if (p.second) |up| {
                    const n0: u32 = @intCast(r.shape[0]);
                    const n1: u32 = @intCast(up.shape[0]);
                    const half_bytes = try fq.layout(cd, n0, k);
                    try kernels.repackV2(s, cd, staging.ptr, n0, k, m.w);
                    try kernels.repackV2(s, cd, try staging.at(up_raw_off), n1, k, m.w + half_bytes);
                } else {
                    try kernels.repackV2(s, cd, staging.ptr, n, k, m.w);
                }
            } else {
                try kernels.repack(s, cd, staging.ptr, n, k, m.w);
            }
            if (offsets.sums) |v_at| {
                m.vsum = try dst.at(v_at);
                try fdense.rowSumsInto(s, kernels, ones, m, m.vsum);
            }
            try s.synchronize();
            return m;
        }

        fn dropMoe(self: *Self) void {
            if (self.lane) |*v| v.deinit();
            if (self.expert_out) |*v| v.free();
            if (self.router_buf) |*v| v.free();
            if (self.router_module) |*v| v.unload();
            if (self.work) |*v| v.free();
            if (self.moe) |*v| v.unload();
        }
        pub fn deinit(self: *Self) void {
            self.dropMoe();
            for (self.layers) |*l| l.free();
            self.a.free(self.layers);
            self.groups.deinit(self.a);
            self.names.deinit(self.a);
            self.dense.deinit();
            self.buf.free();
            self.kernels.unload();
        }

        pub fn gdnWyScratch(self: *const Self) ?@import("cuda_gdn.zig").WyScratch {
            const eo = self.expert_out orelse return null;
            const wk = self.work orelse return null;
            const hgu_len = @as(usize, wk.cap) * wk.slots * 2 * wk.width * 2;
            return .{ .main = eo.ptr, .main_len = eo.len, .aux = wk.at(.hgu), .aux_len = hgu_len };
        }

        fn checkView(t: anytype, rows: usize, width: usize) !u64 {
            if (t.kind != .bf16 or t.rows != rows or t.width != width) return error.Qwen4ProjectionShape;
            const nbytes = try t.bytes();
            if (t.offset > t.buffer.len or nbytes > t.buffer.len - t.offset) return error.Qwen4ProjectionShape;
            return t.buffer.at(t.offset);
        }

        pub fn project(self: *Self, stream: C.Stream, w: anytype, x: anytype, y: anytype) !void {
            const id = self.names.get(w.fitq_name orelse return error.MissingFitq) orelse return error.MissingTensor;
            const table = self.dense.at(id);
            const m = table.call.ms[0].m;
            const in_addr = try checkView(x, x.rows, m.k);
            const out_addr = try checkView(y, x.rows, m.n);
            var done: usize = 0;
            while (done < x.rows) {
                const n: u32 = @intCast(@min(x.rows - done, self.cap));
                try self.dense.runInto(stream, &self.kernels, table, in_addr + done * m.k * 2, &.{out_addr + done * m.n * 2}, &.{m.n}, n);
                done += n;
            }
        }

        pub fn projectPair(self: *Self, stream: C.Stream, a_mat: anytype, b_mat: anytype, x: anytype, ya: anytype, yb: anytype) !bool {
            const id_a = self.names.get(a_mat.fitq_name orelse return false) orelse return false;
            const id_b = self.names.get(b_mat.fitq_name orelse return false) orelse return false;
            const grp = self.groups.get(id_a) orelse return false;
            if (grp.len != 2 or grp.ids[1] != id_b) return false;
            const table = self.dense.at(grp.table_id);
            const m0 = table.call.ms[0].m;
            const m1 = table.call.ms[1].m;
            const in_addr = try checkView(x, x.rows, m0.k);
            const ya_addr = try checkView(ya, x.rows, m0.n);
            const yb_addr = try checkView(yb, x.rows, m1.n);
            if (ya_addr % 8 != 0 or yb_addr % 8 != 0) return false;
            var done: usize = 0;
            while (done < x.rows) {
                const n: u32 = @intCast(@min(x.rows - done, self.cap));
                const outs = [2]u64{ ya_addr + done * m0.n * 2, yb_addr + done * m1.n * 2 };
                try self.dense.runInto(stream, &self.kernels, table, in_addr + done * m0.k * 2, &outs, &.{ m0.n, m1.n }, n);
                done += n;
            }
            return true;
        }

        pub fn projectPackedPrefix(self: *Self, stream: C.Stream, matrices: anytype, x: anytype, out: anytype) !usize {
            return self.projectPackedRun(stream, matrices, x, out, 0);
        }

        pub fn projectPackedRun(self: *Self, stream: C.Stream, matrices: anytype, x: anytype, out: anytype, col_start: usize) !usize {
            if (matrices.len < 2 or !matrices[0].isFitq() or out.width % 4 != 0 or col_start % 4 != 0) return 0;
            const id0 = self.names.get(matrices[0].fitq_name orelse return 0) orelse return 0;
            const grp = self.groups.get(id0) orelse return 0;
            if (matrices.len < grp.len) return 0;
            for (0..grp.len) |j| {
                const mid = self.names.get(matrices[j].fitq_name orelse return 0) orelse return 0;
                if (mid != grp.ids[j]) return 0;
            }
            const table = self.dense.at(grp.table_id);
            const k = table.call.ms[0].m.k;
            const in_addr = try checkView(x, x.rows, k);
            const out_addr = try checkView(out, x.rows, out.width);
            if (out_addr % 8 != 0) return 0;
            var cols: [3]usize = .{ 0, 0, 0 };
            var ldos: [3]u32 = .{ 0, 0, 0 };
            var col: usize = col_start;
            for (0..grp.len) |j| {
                const nj: usize = table.call.ms[j].m.n;
                if (col % 4 != 0 or col + nj > out.width) return 0;
                cols[j] = col;
                ldos[j] = @intCast(out.width);
                col += nj;
            }
            var done: usize = 0;
            while (done < x.rows) {
                const n: u32 = @intCast(@min(x.rows - done, self.cap));
                var outs: [3]u64 = .{ 0, 0, 0 };
                for (0..grp.len) |j| outs[j] = out_addr + (done * out.width + cols[j]) * 2;
                try self.dense.runInto(stream, &self.kernels, table, in_addr + done * k * 2, outs[0..grp.len], ldos[0..grp.len], n);
                done += n;
            }
            return grp.len;
        }

        fn routeSlots(self: *Self, stream: C.Stream, g: anytype, layer: usize, x: anytype, logits: anytype, picks: anytype, weights: anytype) !struct { w: native.Binding, experts: native.Binding } {
            const rows = x.rows;
            const scores = try native.bind(logits, rows, g.c.experts, .bf16);
            const ids = try native.bind(picks, rows, g.c.top_k, .i32);
            const w = try native.bind(weights, rows, g.c.top_k, .bf16);
            const needed = try storage.expertOutputBytes(rows, g.c.top_k, g.c.hidden);
            if (needed > self.expert_out.?.len) return error.FitqStoragePlanShort;
            const experts: native.Binding = .{ .addr = self.expert_out.?.ptr, .elements = @intCast(needed / @sizeOf(f32)) };
            const in = try native.bind(x, rows, g.c.hidden, .bf16);
            try native.dispatchRoute(C, self.route.?, stream, scores, ids, w, rows);
            const l = self.layers[layer].layer;
            const tile = fmoe.capTileForSmem(fmoe.tileFor(l, rows, g.c.top_k), self.kernels.smem_optin);
            const self_plan = self.is_v2 and fmoe.plansItself(l, rows, g.c.top_k);
            if (!self_plan) try self.router.?.route(stream, ids.addr, rows * g.c.top_k, g.c.experts + 1, tile, self.plan);
            const base_call: fmoe.Call = .{ .x = in.addr, .ldx = @intCast(g.c.hidden), .rows = @intCast(rows), .topk = @intCast(g.c.top_k), .picks = ids.addr, .plan = self.plan, .y = experts.addr, .ldy = @intCast(g.c.hidden), .tile = @intCast(tile) };
            try self.moe.?.run(&self.kernels, stream, l, &self.work.?, if (self.is_v2) base_call else self.activation.?.call(base_call));
            return .{ .w = w, .experts = experts };
        }

        fn combine(self: *Self, stream: C.Stream, g: anytype, experts: native.Binding, w: native.Binding, shared_gate: anytype, shared: anytype, y: anytype) !void {
            const rows = y.rows;
            const gate = try native.bind(shared_gate, rows, 1, .bf16);
            const residual = try native.bind(shared, rows, g.c.hidden, .bf16);
            const out = try native.bind(y, rows, g.c.hidden, .bf16);
            try native.dispatchMix(C, self.mix.?, stream, experts, w, residual, gate, out, rows, g.c.hidden);
        }

        /// Overlap routed FITQ experts on the side stream with the shared expert on the main stream.
        pub fn parallel(self: *Self, g: anytype, arena: anytype, layer: usize, d: anytype, sr: anytype, x: anytype, logits: anytype) !?@TypeOf(x) {
            try g.backend.checkHealthy();
            const rows = x.rows;
            if (self.lane == null or layer >= self.layers.len or rows == 0 or rows > self.cap) return null;
            const width = g.c.intermediate;
            if (d.gate.params.k != x.width or d.up.params.k != x.width or d.down.params.k != width) return null;
            if (d.gate.params.n != width or d.up.params.n != width or d.down.params.n != x.width) return null;
            if (sr.params.k != x.width or sr.params.n != 1) return null;
            const moe_q = @import("moe_quant.zig");
            try moe_q.geometry(g.c);
            try moe_q.shape(x, rows, g.c.hidden, .bf16);
            try moe_q.shape(logits, rows, moe_q.experts, .bf16);
            const gate = try arena.take(rows, width, .bf16);
            const up = try arena.take(rows, width, .bf16);
            const gate_score = try arena.take(rows, 1, .bf16);
            const act = try arena.take(rows, width, .bf16);
            const shared = try arena.take(rows, x.width, .bf16);
            const y = try arena.take(rows, x.width, .bf16);
            const picks = try arena.take(rows, g.c.top_k, .i32);
            const weights = try arena.take(rows, g.c.top_k, .bf16);
            const stream = g.backend.stream;
            const side = &self.lane.?;
            errdefer side.drain(g.backend) catch {
                g.backend.poison();
            };
            try side.fork(stream);
            const routed = try self.routeSlots(side.stream, g, layer, x, logits, picks, weights);
            try side.signal();
            try g.project(sr, x, gate_score);
            const paired = try g.projectPair(d.gate, d.up, x, gate, up);
            if (!paired) {
                try g.project(d.gate, x, gate);
                try g.project(d.up, x, up);
            }
            try g.swiglu(gate, up, act);
            try g.project(d.down, act, shared);
            try side.join(stream);
            try self.combine(stream, g, routed.experts, routed.w, gate_score, shared, y);
            return y;
        }

        pub fn forward(self: *Self, g: anytype, layer: usize, x: anytype, logits: anytype, shared_gate: anytype, shared: anytype, picks: anytype, weights: anytype, expert_out: anytype, y: anytype) !void {
            _ = expert_out;
            if (layer >= self.layers.len) return error.FitqShape;
            const stream = g.backend.stream;
            var done: usize = 0;
            while (done < x.rows) {
                const rows = @min(x.rows - done, self.cap);
                const routed = try self.routeSlots(stream, g, layer, try x.subRows(done, rows), try logits.subRows(done, rows), try picks.subRows(done, rows), try weights.subRows(done, rows));
                try self.combine(stream, g, routed.experts, routed.w, try shared_gate.subRows(done, rows), try shared.subRows(done, rows), try y.subRows(done, rows));
                done += rows;
            }
        }
    };
}
