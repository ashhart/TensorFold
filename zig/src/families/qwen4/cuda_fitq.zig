//! Single-device CUDA FITQ dense projection and mixed-code routed MoE execution for Qwen4.
const std = @import("std");
const cfg = @import("config.zig");
const moe = @import("moe_quant.zig");
const native = @import("cuda_experts.zig");
const Reader = @import("reader.zig").Reader;
const load_mod = @import("cuda_fitq_load.zig");

const alignUp = load_mod.alignUp;

pub fn Engine(comptime C: type) type {
    const fq = C.fitq;
    const fmoe = fq.moe;
    const fdense = fq.dense;
    const L = load_mod.Loader(C);

    return struct {
        const Self = @This();
        const Layer = L.Layer;

        a: std.mem.Allocator,
        kernels: fq.Kernels,
        moe_kernels: fmoe.Experts,
        experts_mod: C.Module,
        router: C.grouped.Router,
        route_fn: C.Function,
        mix_fn: C.Function,
        rot_u1_plain8_2k_fn: ?C.Function = null,
        narrow_wn_t5_2_fn: ?C.Function = null,
        narrow_wn_t6_2_fn: ?C.Function = null,
        dense_buf: C.DeviceBuffer,
        sk_nacc: ?C.DeviceBuffer = null,
        sk_cnt: ?C.DeviceBuffer = null,
        kit: fdense.Kit,
        pair_map: std.AutoHashMapUnmanaged(u64, u32) = .empty,
        layers: []Layer,
        work: ?fmoe.Work = null,
        plan_buf: ?C.DeviceBuffer = null,
        plan: C.grouped.Plan = undefined,
        y_f32: ?C.DeviceBuffer = null,
        rows: usize,
        experts: usize,
        hidden: usize,
        intermediate: usize,

        pub fn bytes(a: std.mem.Allocator, c: *const cfg.Config, r: *const Reader, rows: usize, p: *cfg.Problem) !usize {
            return L.bytes(a, c, r, rows, p);
        }

        fn qwen4MoeTile(lay: fmoe.Layer, rows: usize, top: usize, smem_optin: u32) usize {
            const base = fmoe.capTileForSmem(fmoe.tileFor(lay, rows, top), smem_optin);
            if (base == fmoe.tile and rows >= 65) {
                return fmoe.capTileForSmem(fmoe.quarter_tile, smem_optin);
            }
            return base;
        }

        pub fn load(
            a: std.mem.Allocator,
            g: anytype,
            r: *const Reader,
            dense_names: []const []const u8,
            rows: usize,
            p: *cfg.Problem,
        ) !Self {
            const c = g.c;
            const file = if (r.fitq) |*f| f else return p.reject("model.fitq");
            if (rows == 0 or rows > 2048) return p.reject("FITQ launch rows");
            try g.backend.enter();
            const d = g.backend.driver;
            const stream = g.backend.stream;

            var fq_k = try fq.Kernels.load(d);
            errdefer fq_k.unload();
            var moe_k = try fmoe.Experts.load(d);
            errdefer moe_k.unload();
            var experts_mod = try C.Module.load(d, C.kernels.experts);
            errdefer experts_mod.unload();
            const router = try C.grouped.Router.resolve(experts_mod);
            const route_fn = try g.activation.?.module.function("q4_route");
            const mix_fn = try g.activation.?.module.function("q4_mix");

            var max_raw: usize = 64 << 20;
            for (dense_names) |name| {
                const rec = file.record(name) orelse return p.reject(name);
                max_raw = @max(max_raw, alignUp((try L.recordRawBytes(rec)).len, 16));
            }
            var staging = try C.DeviceBuffer.alloc(d, alignUp(max_raw, 256));
            defer staging.free();
            var stg_off: usize = 0;

            var dense = try L.loadDense(a, d, stream, &fq_k, file, dense_names, rows, &staging, &stg_off, p);
            errdefer {
                dense.pair_map.deinit(a);
                if (dense.sk_cnt) |*b| b.free();
                if (dense.sk_nacc) |*b| b.free();
                dense.kit.deinit();
                dense.dense_buf.free();
            }

            const rot_u1_plain8_2k_fn = fq_k.dec_mod.function("tf_fitq_dec_rot_u1_plain8_2k") catch null;
            const narrow_wn_t5_2_fn = fq_k.dec_mod.function("tf_fitq_dec_narrow_wn_t5_2") catch null;
            const narrow_wn_t6_2_fn = fq_k.dec_mod.function("tf_fitq_dec_narrow_wn_t6_2") catch null;

            var layers: []Layer = &.{};
            errdefer {
                for (layers) |*l| l.deinit();
                if (layers.len > 0) a.free(layers);
            }
            var work: ?fmoe.Work = null;
            errdefer if (work) |*w| w.free();
            var plan_buf: ?C.DeviceBuffer = null;
            errdefer if (plan_buf) |*b| b.free();
            var y_f32: ?C.DeviceBuffer = null;
            errdefer if (y_f32) |*b| b.free();
            var plan: C.grouped.Plan = undefined;

            if (c.experts > 0) {
                layers = try L.loadMoeLayers(a, d, stream, &fq_k, c, r, file, &staging, &stg_off, p);
                work = try fmoe.Work.init(d, @intCast(rows), @intCast(c.top_k), @intCast(c.experts), @intCast(c.intermediate), @intCast(c.hidden));
                const pairs = rows * c.top_k;
                const max_items = C.grouped.maxItems(pairs, c.experts + 1, fmoe.tile);
                const nblk = (pairs + 1023) / 1024;
                const members_bytes = alignUp(pairs * 4, 16);
                const items_bytes = alignUp(max_items * 3 * 4, 16);
                const counts_bytes = 64;
                const rank_bytes = alignUp(pairs * 4, 16);
                const hist_bytes = alignUp(nblk * (c.experts + 1) * 4, 16);
                var pb = try C.DeviceBuffer.alloc(d, members_bytes + items_bytes + counts_bytes + rank_bytes + hist_bytes);
                errdefer pb.free();
                try pb.fill8(0, null);
                plan = .{
                    .members = pb.ptr,
                    .items = pb.ptr + members_bytes,
                    .counts = pb.ptr + members_bytes + items_bytes,
                    .rank = pb.ptr + members_bytes + items_bytes + counts_bytes,
                    .hist = pb.ptr + members_bytes + items_bytes + counts_bytes + rank_bytes,
                };
                plan_buf = pb;
                y_f32 = try C.DeviceBuffer.alloc(d, pairs * c.hidden * 4);
            }

            return .{
                .a = a,
                .kernels = fq_k,
                .moe_kernels = moe_k,
                .experts_mod = experts_mod,
                .router = router,
                .route_fn = route_fn,
                .mix_fn = mix_fn,
                .rot_u1_plain8_2k_fn = rot_u1_plain8_2k_fn,
                .narrow_wn_t5_2_fn = narrow_wn_t5_2_fn,
                .narrow_wn_t6_2_fn = narrow_wn_t6_2_fn,
                .dense_buf = dense.dense_buf,
                .sk_nacc = dense.sk_nacc,
                .sk_cnt = dense.sk_cnt,
                .kit = dense.kit,
                .pair_map = dense.pair_map,
                .layers = layers,
                .work = work,
                .plan_buf = plan_buf,
                .plan = plan,
                .y_f32 = y_f32,
                .rows = rows,
                .experts = c.experts,
                .hidden = c.hidden,
                .intermediate = c.intermediate,
            };
        }

        pub fn deinit(self: *Self) void {
            if (self.y_f32) |*b| b.free();
            if (self.plan_buf) |*b| b.free();
            if (self.work) |*w| w.free();
            for (self.layers) |*l| l.deinit();
            if (self.layers.len > 0) self.a.free(self.layers);
            self.pair_map.deinit(self.a);
            if (self.sk_cnt) |*b| b.free();
            if (self.sk_nacc) |*b| b.free();
            self.kit.deinit();
            self.dense_buf.free();
            self.experts_mod.unload();
            self.moe_kernels.unload();
            self.kernels.unload();
        }

        fn buildSplitSegs(self: *const Self, l: *const fdense.Launch, outs: []const u64, ldo: []const u32, nks: i32, segs: *[fq.host.seg_tab]fq.Seg) i32 {
            const base = self.kit.tabs.items[l.tab][0..l.nseg];
            var acc_ptr: u64 = if (self.sk_nacc) |b| b.ptr else 0;
            var cnt_ptr: u64 = if (self.sk_cnt) |b| b.ptr else 0;
            var unit_off: i32 = 0;
            for (base, 0..) |sg0, i| {
                var sg = sg0;
                const mi = l.member_idx[i];
                sg.out = outs[mi];
                sg.ldo = @intCast(ldo[mi]);
                const nb: i32 = @divExact(sg.n128, 128);
                sg.nks = nks;
                sg.kts = @divTrunc(sg.kt + nks - 1, nks);
                sg.unit0 = unit_off;
                sg.units = nb * nks;
                unit_off += sg.units;
                if (nks > 1) {
                    sg.acc = acc_ptr;
                    sg.cnt = cnt_ptr;
                    acc_ptr += alignUp(@as(usize, @intCast(nks)) * 16 * @as(usize, @intCast(sg.n128)) * 4, 256);
                    cnt_ptr += alignUp(@as(usize, @intCast(nb)) * 4, 256);
                }
                segs[i] = sg;
            }
            return unit_off;
        }

        fn runDense(self: *const Self, stream: C.Stream, tbl_idx: u32, in_addr: u64, outs: []const u64, ldo: []const u32, rows: u32) !void {
            const t = self.kit.at(tbl_idx);
            if (t.count == 1 and fdense.optOn()) {
                const l = &t.l[0];
                const sms = self.kernels.sms;
                if (rows == 1 and l.produce and l.code == .plain8 and l.k == 2048 and l.rot_in == 2048 and
                    l.isign != 0 and l.blocks >= 48 and l.blocks <= 2 * sms and in_addr % 16 == 0 and l.nseg > 0)
                {
                    if (self.rot_u1_plain8_2k_fn) |fn_| {
                        const base = self.kit.tabs.items[l.tab][0..l.nseg];
                        if (base[0].tok_in == 0 and (l.blocks >= sms or (self.sk_nacc != null and self.sk_cnt != null))) {
                            const nks: i32 = if (l.blocks >= sms) 1 else 2;
                            var segs: [fq.host.seg_tab]fq.Seg = undefined;
                            const unit_off = self.buildSplitSegs(l, outs, ldo, nks, &segs);
                            const grid: u32 = @min(4 * sms, @as(u32, @intCast(unit_off)));
                            var args: C.Args = .{};
                            inline for (.{ try fq.SegTab.of(segs[0..l.nseg]), @as(i32, @intCast(l.nseg)), in_addr, l.isign }) |v| args.add(v);
                            try C.launch.launch(fn_, .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = 128 }, .shared = 10240 }, stream, &args);
                            return;
                        }
                    }
                } else if (rows >= 9 and rows <= 16 and l.produce and (l.code == .t5 or l.code == .t6) and
                    l.k == 2048 and l.rot_in == 2048 and l.blocks > 64 and l.blocks <= 2 * sms and l.nseg > 0)
                {
                    const maybe_fn = if (l.code == .t5) self.narrow_wn_t5_2_fn else self.narrow_wn_t6_2_fn;
                    if (maybe_fn) |fn_| if (self.sk_nacc != null and self.sk_cnt != null) {
                        const base = self.kit.tabs.items[l.tab][0..l.nseg];
                        if (base[0].kt >= 3) {
                            try self.kernels.produce(stream, in_addr, l.k, l.k, l.rot_in, l.isign, 0, 0, self.kit.x, rows, self.kit.rot_spread);
                            var segs: [fq.host.seg_tab]fq.Seg = undefined;
                            const unit_off = self.buildSplitSegs(l, outs, ldo, 3, &segs);
                            const grid: u32 = @min(4 * sms, @as(u32, @intCast(unit_off)));
                            var args: C.Args = .{};
                            inline for (.{ try fq.SegTab.of(segs[0..l.nseg]), @as(i32, @intCast(l.nseg)), @as(i32, @intCast(rows)) }) |v| args.add(v);
                            try C.launch.launch(fn_, .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = 128 }, .shared = 8208 }, stream, &args);
                            return;
                        }
                    };
                }
            }
            try self.kit.runInto(stream, &self.kernels, t, in_addr, outs, ldo, rows);
        }

        pub fn project(self: *const Self, stream: C.Stream, index: u32, x: anytype, y: anytype) !void {
            if (x.rows == 0 or x.rows > self.rows) return error.Qwen4ProjectionShape;
            const in_addr = try x.buffer.at(x.offset);
            const out_addr = try y.buffer.at(y.offset);
            try self.runDense(stream, index, in_addr, &.{out_addr}, &.{@intCast(y.width)}, @intCast(x.rows));
        }

        pub fn projectRaw(self: *const Self, stream: C.Stream, index: u32, in_addr: u64, out_addr: u64, ldo: u32, rows: u32) !void {
            if (rows == 0 or rows > self.rows) return error.Qwen4ProjectionShape;
            try self.runDense(stream, index, in_addr, &.{out_addr}, &.{ldo}, rows);
        }

        pub fn expertsForward(
            self: *Self,
            stream: C.Stream,
            layer: usize,
            x: anytype,
            logits: anytype,
            shared_gate: anytype,
            shared_out: anytype,
            picks: anytype,
            weights: anytype,
            acts: anytype,
            expert_out: anytype,
            y: anytype,
        ) !void {
            _ = acts;
            const rows = x.rows;
            const width = self.hidden;
            const top = moe.top;
            if (rows == 0 or rows > self.rows or layer >= self.layers.len) return error.Qwen4RouterShape;
            const in = try native.bind(x, rows, width, .bf16);
            const scores = try native.bind(logits, rows, moe.experts, .bf16);
            const ids = try native.bind(picks, rows, top, .i32);
            const w = try native.bind(weights, rows, top, .bf16);
            const gate = try native.bind(shared_gate, rows, 1, .bf16);
            const residual = try native.bind(shared_out, rows, width, .bf16);
            const experts = try native.bind(expert_out, rows, top * width, .bf16);
            const out = try native.bind(y, rows, width, .bf16);

            try native.dispatchRoute(C, self.route_fn, stream, scores, ids, w, rows);
            const lay = self.layers[layer].owned.layer;
            const t = qwen4MoeTile(lay, rows, top, self.kernels.smem_optin);
            if (!fmoe.plansItself(lay, rows, top)) {
                try self.router.route(stream, ids.addr, rows * top, lay.experts + 1, t, self.plan);
            }
            const y_f32_ptr = self.y_f32.?.ptr;
            try self.moe_kernels.run(&self.kernels, stream, lay, &self.work.?, .{
                .x = in.addr,
                .ldx = @intCast(width),
                .rows = @intCast(rows),
                .topk = top,
                .picks = ids.addr,
                .plan = self.plan,
                .y = y_f32_ptr,
                .ldy = @intCast(width),
                .tile = @intCast(t),
            });
            try self.kernels.f32ToBf16(stream, y_f32_ptr, experts.addr, @intCast(rows * top * width));
            try native.dispatchMix(C, self.mix_fn, stream, experts, w, residual, gate, out, rows, width);
        }
    };
}
