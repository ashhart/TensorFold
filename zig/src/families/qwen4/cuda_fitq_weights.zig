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
        a: std.mem.Allocator,
        kernels: fq.Kernels,
        dense: fdense.Kit,
        buf: C.DeviceBuffer,
        names: std.StringHashMapUnmanaged(usize),
        layers: []fmoe.Owned,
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
            var signs: std.StringHashMapUnmanaged(u64) = .empty;
            defer signs.deinit(a);
            var at: usize = 0;
            for (index.records) |record| if (record.kind == .signs) {
                at = try storage.alignUp(at, 16);
                try buf.upload(at, record.parts.bits);
                try signs.put(a, record.name, try buf.at(at));
                at = try storage.add(at, record.parts.bits.len);
            };
            const calls = try a.alloc(fdense.Call, inv.dense.len);
            defer a.free(calls);
            var names: std.StringHashMapUnmanaged(usize) = .empty;
            errdefer names.deinit(a);
            for (inv.dense, calls, 0..) |m, *call, i| {
                const matrix = try pack(&kernels, s, m, &buf, &at, &staging, ones.ptr, true);
                call.* = try fdense.Call.of(.{ .m = matrix, .isign = try sign(signs, m.first) }, 16, matrix.n);
                try names.put(a, m.first.name, i);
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
                    ms[id] = try pack(&kernels, s, w.gu, &buf, &at, &staging, ones.ptr, false);
                    ms[e + id] = try pack(&kernels, s, w.down, &buf, &at, &staging, ones.ptr, false);
                    ss[id] = try sign(signs, w.gu.first);
                    ss[e + id] = try sign(signs, w.down.first);
                }
                layer.* = try fmoe.Owned.init(d, s, a, ms[0..e], ss[0..e], ms[e .. 2 * e], ss[e .. 2 * e]);
                loaded += 1;
                if (layer.buf.len != try storage.layerBytes(C, list)) return error.FitqStoragePlanShort;
            }
            if (at > pl.buf) return error.FitqStoragePlanShort;
            var dense = try fdense.Kit.init(a, d, &kernels, storage.cap(rows), calls);
            errdefer dense.deinit();
            if ((if (dense.work) |w| w.len else @as(usize, 0)) > pl.dense_work) return error.FitqStoragePlanShort;
            var out: Self = .{ .a = a, .kernels = kernels, .dense = dense, .buf = buf, .names = names, .layers = layers, .cap = storage.cap(rows) };
            errdefer out.dropMoe();
            if (layers.len > 0) {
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
                out.route = try g.activation.?.module.function("q4_route");
                out.mix = try g.activation.?.module.function("q4_mix_exl3");
            }
            try s.synchronize();
            return out;
        }

        fn sign(signs: std.StringHashMapUnmanaged(u64), r: *const contract.Record) !u64 {
            return if (r.sign_in) |name| signs.get(name) orelse error.FitqMissingPart else 0;
        }

        fn pack(kernels: *const fq.Kernels, s: C.Stream, p: contract.Projection, dst: *C.DeviceBuffer, at: *usize, staging: *C.DeviceBuffer, ones: u64, dense: bool) !fq.Matrix {
            const r = p.first;
            const cd = try storage.code(C, r);
            const n: u32 = @intCast(p.n());
            const k: u32 = @intCast(r.shape[1]);
            const offsets = try storage.MatrixLayout.of(C, p, dense, at.*);
            at.* = offsets.end;
            try dst.upload(offsets.scales, r.parts.s_row);
            if (p.second) |up| try dst.upload(offsets.scales + r.parts.s_row.len, up.parts.s_row);
            var osign: u64 = 0;
            if (offsets.output_signs) |o_at| {
                try dst.upload(o_at, r.parts.out_signs);
                if (p.second) |up| try dst.upload(o_at + r.parts.out_signs.len, up.parts.out_signs);
                osign = try dst.at(o_at);
            }
            try staging.upload(0, contract.rawBytes(r));
            if (p.second) |up| try staging.upload(contract.rawBytes(r).len, contract.rawBytes(up));
            var m: fq.Matrix = .{ .code = cd, .w = try dst.at(offsets.weight), .n = n, .k = k, .srow = try dst.at(offsets.scales), .osign = osign, .rot_in = @intCast(r.rot_in), .rot_out = @intCast(r.rot_out), .unit = if (r.kind == .plain8) 1 else r.unit };
            try kernels.repack(s, cd, staging.ptr, n, k, m.w);
            if (offsets.sums) |v_at| {
                m.vsum = try dst.at(v_at);
                try fdense.rowSumsInto(s, kernels, ones, m, m.vsum);
            }
            try s.synchronize();
            return m;
        }

        fn dropMoe(self: *Self) void {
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
            self.names.deinit(self.a);
            self.dense.deinit();
            self.buf.free();
            self.kernels.unload();
        }

        pub fn project(self: *Self, stream: C.Stream, w: anytype, x: anytype, y: anytype) !void {
            const id = self.names.get(w.fitq_name orelse return error.MissingFitq) orelse return error.MissingTensor;
            const table = self.dense.at(id);
            const m = table.call.ms[0].m;
            const in = try native.bind(x, x.rows, m.k, .bf16);
            const out = try native.bind(y, x.rows, m.n, .bf16);
            var done: usize = 0;
            while (done < x.rows) {
                const n: u32 = @intCast(@min(x.rows - done, self.cap));
                try self.dense.runInto(stream, &self.kernels, table, in.addr + done * m.k * 2, &.{out.addr + done * m.n * 2}, &.{m.n}, n);
                done += n;
            }
        }

        pub fn forward(self: *Self, g: anytype, layer: usize, x: anytype, logits: anytype, shared_gate: anytype, shared: anytype, picks: anytype, weights: anytype, expert_out: anytype, y: anytype) !void {
            _ = expert_out;
            if (layer >= self.layers.len) return error.FitqShape;
            var done: usize = 0;
            while (done < x.rows) {
                const rows = @min(x.rows - done, self.cap);
                const xx = try x.subRows(done, rows);
                const scores = try native.bind(try logits.subRows(done, rows), rows, g.c.experts, .bf16);
                const ids = try native.bind(try picks.subRows(done, rows), rows, g.c.top_k, .i32);
                const w = try native.bind(try weights.subRows(done, rows), rows, g.c.top_k, .bf16);
                const gate = try native.bind(try shared_gate.subRows(done, rows), rows, 1, .bf16);
                const residual = try native.bind(try shared.subRows(done, rows), rows, g.c.hidden, .bf16);
                const needed = try storage.expertOutputBytes(rows, g.c.top_k, g.c.hidden);
                if (needed > self.expert_out.?.len) return error.FitqStoragePlanShort;
                const experts: native.Binding = .{ .addr = self.expert_out.?.ptr, .elements = @intCast(needed / @sizeOf(f32)) };
                const out = try native.bind(try y.subRows(done, rows), rows, g.c.hidden, .bf16);
                const in = try native.bind(xx, rows, g.c.hidden, .bf16);
                const stream = g.backend.stream;
                try native.dispatchRoute(C, self.route.?, stream, scores, ids, w, rows);
                const l = self.layers[layer].layer;
                const tile = fmoe.capTileForSmem(fmoe.tileFor(l, rows, g.c.top_k), self.kernels.smem_optin);
                try self.router.?.route(stream, ids.addr, rows * g.c.top_k, g.c.experts + 1, tile, self.plan);
                try self.moe.?.run(&self.kernels, stream, l, &self.work.?, self.activation.?.call(.{ .x = in.addr, .ldx = @intCast(g.c.hidden), .rows = @intCast(rows), .topk = @intCast(g.c.top_k), .picks = ids.addr, .plan = self.plan, .y = experts.addr, .ldy = @intCast(g.c.hidden), .tile = @intCast(tile) }));
                try native.dispatchMix(C, self.mix.?, stream, experts, w, residual, gate, out, rows, g.c.hidden);
                done += rows;
            }
        }
    };
}
