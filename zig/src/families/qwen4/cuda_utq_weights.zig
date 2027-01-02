//! Qwen4 CUDA UTQ session, including the scratch charged by the shared admission plan.
const std = @import("std");
const utq = @import("core").utq;
const ckpt = @import("utq_serve.zig");
const moe = @import("moe_quant.zig");

pub fn Weights(comptime C: type) type {
    const uc = C.utq.Backend(utq);
    const Lane = @import("cuda_exl3_lane.zig").Lane(C);
    const ops = @import("cuda_utq_ops.zig");
    const Store = C.utq_store.Store(utq);
    return struct {
        const Self = @This();
        const route = @import("cuda_experts.zig");
        ranked: ?C.Function = null,
        mix: ?C.Function = null,
        store: Store,
        kernels: uc.Kernels,
        x_rot: C.DeviceBuffer,
        partial: C.DeviceBuffer,
        lane: ?Lane = null,
        shared_rot: C.DeviceBuffer,
        shared_partial: C.DeviceBuffer,
        gate_buf: C.DeviceBuffer,
        up_buf: C.DeviceBuffer,
        inter_buf: C.DeviceBuffer,
        slot_out: C.DeviceBuffer,
        max_rows: usize,
        hidden: usize,
        intermediate: usize,
        /// What x_rot holds while a caller projects one unchanged input through several matrices; null otherwise.
        sharing: bool = false,
        held: ?Rotated = null,
        /// True during target verify passes (1..128 rows) so every width stays on the single M=1 reduction order.
        in_verify: bool = false,
        const Rotated = struct { x: u64, signs: u64, rows: u32, k: u32 };

        /// Bracket projections reading the same input; each bracket rotates again for graph capture.
        pub fn shareInput(self: *Self, on: bool) void {
            self.sharing = on;
            self.held = null;
        }

        pub fn setVerify(self: *Self, on: bool) void {
            self.in_verify = on;
        }

        /// Checked CUDA GPU-resident trellis + scratch bytes matching `Store.loadPlan` and `load`.
        pub fn planBytes(_: std.mem.Allocator, _: std.Io, _: []const u8, cp: *const utq.plan.CheckpointPlan, c: anytype, max_rows: usize) !usize {
            return std.math.add(usize, try Store.deviceBytes(cp), try ckpt.scratchBytes(c, max_rows));
        }

        pub fn load(a: std.mem.Allocator, io: std.Io, dir: []const u8, d: *const C.Driver, c: anytype, max_rows: usize, p: anytype) !Self {
            try ckpt.verifyOpen(a, io, dir, c, p);
            try moe.geometry(c);
            const layout = try ckpt.servingLayout(max_rows, c.top_k, c.hidden, c.intermediate, c.vocab);
            var kernels = try uc.Kernels.load(d);
            errdefer kernels.unload();
            try kernels.loadDecodeAccelerators();
            var cp = try ckpt.openPlan(a, io, dir, c);
            defer cp.deinit();
            var store = try Store.loadPlan(a, io, dir, d, &cp);
            errdefer store.deinit();
            var x_rot = try C.DeviceBuffer.alloc(d, layout.x_rot_bytes);
            errdefer x_rot.free();
            var partial = try C.DeviceBuffer.alloc(d, layout.part_bytes);
            errdefer partial.free();
            var shared_rot = try C.DeviceBuffer.alloc(d, layout.shared_rot_bytes);
            errdefer shared_rot.free();
            var shared_partial = try C.DeviceBuffer.alloc(d, layout.shared_part_bytes);
            errdefer shared_partial.free();
            var lane = try Lane.init(d);
            errdefer lane.deinit();
            var gate_buf = try C.DeviceBuffer.alloc(d, @max(layout.gate_up_bytes, 64));
            errdefer gate_buf.free();
            var up_buf = try C.DeviceBuffer.alloc(d, @max(layout.gate_up_bytes, 64));
            errdefer up_buf.free();
            var inter_buf = try C.DeviceBuffer.alloc(d, @max(layout.inter_bytes, 64));
            errdefer inter_buf.free();
            var slot_out = try C.DeviceBuffer.alloc(d, @max(layout.slot_out_bytes, 64));
            errdefer slot_out.free();

            return .{
                .store = store,
                .kernels = kernels,
                .x_rot = x_rot,
                .partial = partial,
                .lane = lane,
                .shared_rot = shared_rot,
                .shared_partial = shared_partial,
                .gate_buf = gate_buf,
                .up_buf = up_buf,
                .inter_buf = inter_buf,
                .slot_out = slot_out,
                .max_rows = max_rows,
                .hidden = c.hidden,
                .intermediate = c.intermediate,
            };
        }

        pub fn deinit(self: *Self) void {
            if (self.lane) |*side| side.deinit();
            self.shared_partial.free();
            self.shared_rot.free();
            self.slot_out.free();
            self.inter_buf.free();
            self.up_buf.free();
            self.gate_buf.free();
            self.partial.free();
            self.x_rot.free();
            self.kernels.unload();
            self.store.deinit();
            self.* = undefined;
        }

        pub fn bindRouting(self: *Self, g: anytype) !void {
            for (0..g.c.layers) |layer| _ = try self.expertWeights(layer);
            self.ranked = self.kernels.fast.route_ranked;
            self.mix = try self.kernels.mod.function("utq_qwen4_mix");
        }

        pub fn expertWeights(self: *const Self, layer: usize) ![3]uc.MoeWeight {
            var ws: [3]uc.MoeWeight = undefined;
            var buf: [96]u8 = undefined;
            for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }, 0..) |part, i| {
                const name = try std.fmt.bufPrint(&buf, "layers.{d}.mlp.experts.{s}", .{ layer, part });
                const w = self.store.getMoe(name) orelse return error.MissingUtqWeights;
                if (w.num_experts != moe.experts or w.n != w.eff_n or w.k != w.eff_k or
                    w.n != (if (i == 2) self.hidden else self.intermediate) or
                    w.k != (if (i == 2) self.intermediate else self.hidden)) return error.IncompatibleMoeShapes;
                ws[i] = w;
            }
            return ws;
        }

        pub fn project(self: *Self, stream: C.Stream, w: anytype, x: anytype, y: anytype) !void {
            return if (w.utq_int8_gs64) self.projectInt8Gs64(stream, w, x, y) else self.projectTrellis(stream, w, x, y);
        }

        pub fn projectInt8Gs64(self: *Self, stream: C.Stream, w: anytype, x: anytype, y: anytype) !void {
            const n: u32 = @intCast(w.params.n);
            const k: u32 = @intCast(w.params.k);
            const size = try C.utq.gs64Bytes(n, k);
            if (w.params.group != 64 or w.params.scale_kind != .f16 or w.weight.len < size.weight or
                w.scales.len < size.scales or w.scales.ptr & 1 != 0) return error.InvalidAuxShape;
            const src = try route.bind(x, x.rows, k, .bf16);
            const dst = try route.bind(y, x.rows, n, .bf16);
            if (!self.in_verify) {
                return self.kernels.launchInt8Gs64Tile(stream, w.weight.ptr, w.scales.ptr, src.addr, dst.addr, @intCast(x.rows), n, k);
            }
            var from: usize = 0;
            while (from < x.rows) : (from += 16) {
                const slab: u32 = @intCast(@min(@as(usize, 16), x.rows - from));
                try self.kernels.launchInt8Gs64Bf16(stream, w.weight.ptr, w.scales.ptr, src.addr + from * k * 2, dst.addr + from * n * 2, self.partial.ptr, self.partial.len, slab, n, k);
            }
        }

        fn projectTrellisSlice(self: *Self, stream: C.Stream, w: uc.DenseWeight, src_addr: u64, dst_addr: u64, rows: u32) !void {
            if (!self.in_verify) {
                try self.rotateOnce(stream, src_addr, w.signs, rows, w.k);
                return self.kernels.launchDensePrefill(stream, w, self.x_rot.ptr, self.slot_out.ptr, self.slot_out.len, dst_addr, rows, w.n, 0);
            }
            const cap_rows: usize = @min(self.max_rows, @as(usize, 16));
            if (rows <= 16 and w.k <= 4096 and (w.k & 127) == 0 and (src_addr & 7) == 0) {
                const split = @TypeOf(self.kernels.fast).pickDenseM1SplitK(w.n / 32, w.k);
                if (split == 1 or cap_rows * @as(usize, w.n) * split * 4 <= self.partial.len) {
                    return self.kernels.fast.launchFusedDenseRotM1(self.kernels.dense_splitk_reduce, stream, &.{w}, &.{0}, w.n, src_addr, self.partial.ptr, dst_addr, rows);
                }
            }
            const split = uc.pickSplitK(w.n, w.k);
            if (rows <= 16 and split > 1 and cap_rows > self.partial.len / 4 / w.n / split)
                return error.ScratchCapacityExceeded;
            try self.rotateOnce(stream, src_addr, w.signs, rows, w.k);
            try self.kernels.launchDenseWide(stream, w, self.x_rot.ptr, self.slot_out.ptr, self.slot_out.len, self.partial.ptr, dst_addr, rows);
        }

        pub fn projectTrellis(self: *Self, stream: C.Stream, matrix: anytype, x: anytype, y: anytype) !void {
            const name = matrix.utq_name orelse return error.MissingUtqWeights;
            const w = self.store.getDense(name) orelse return error.MissingUtqWeights;
            if (w.n != w.eff_n or w.k != w.eff_k) return error.PaddedUtqShapeUnsupported;
            const src = try route.bind(x, x.rows, w.k, .bf16);
            const dst = try route.bind(y, x.rows, w.n, .bf16);
            if (x.rows > self.max_rows or x.rows > self.x_rot.len / 2 / w.k) return error.ScratchCapacityExceeded;
            if (self.in_verify and x.rows > 16) {
                var from: usize = 0;
                while (from < x.rows) : (from += 16) {
                    const slab: u32 = @intCast(@min(@as(usize, 16), x.rows - from));
                    try self.projectTrellisSlice(stream, w, src.addr + from * w.k * 2, dst.addr + from * w.n * 2, slab);
                }
                return;
            }
            return self.projectTrellisSlice(stream, w, src.addr, dst.addr, @intCast(x.rows));
        }

        fn lookupDense(self: *const Self, matrix: anytype) ?uc.DenseWeight {
            if (!matrix.isUtq() or matrix.utq_int8_gs64) return null;
            const name = matrix.utq_name orelse return null;
            const w = self.store.getDense(name) orelse return null;
            if (w.n != w.eff_n or w.k != w.eff_k) return null;
            return w;
        }

        fn rotateOnce(self: *Self, stream: C.Stream, src_addr: u64, signs: u64, rows: u32, k: u32) !void {
            if (rows > self.max_rows or rows > self.x_rot.len / 2 / k) return error.ScratchCapacityExceeded;
            const key: Rotated = .{ .x = src_addr, .signs = signs, .rows = rows, .k = k };
            if (!self.sharing or !std.meta.eql(self.held, key)) {
                self.held = null;
                try self.kernels.launchPrepDenseBf16(stream, src_addr, signs, self.x_rot.ptr, k, k, rows);
                if (self.sharing) self.held = key;
            }
        }

        fn isPlainBf16(m: anytype) bool {
            return !m.isUtq() and !m.isFitq() and m.exl3_halves == 0 and m.params.format == .bf16;
        }

        pub fn sharedGateUpSwigluM1(self: *Self, stream: C.Stream, gate_m: anytype, up_m: anytype, x: anytype, out: anytype) !bool {
            if (x.rows == 0 or !self.in_verify) return false;
            const wg = self.lookupDense(gate_m) orelse return false;
            const wu = self.lookupDense(up_m) orelse return false;
            if (wg.n != wu.n or wg.k != wu.k or wg.k > 4096 or (wg.k & 127) != 0) return false;
            if (wg.signs != wu.signs or wg.codebook != wu.codebook or wg.bpw_x2 != wu.bpw_x2) return false;
            const split = @max(@as(u32, 2), @TypeOf(self.kernels.fast).pickDenseM1SplitK((wg.n / 32) * 2, wg.k));
            const cap_rows: usize = @min(self.max_rows, @as(usize, 16));
            if (cap_rows * @as(usize, wg.n) * 2 * split * 4 > self.partial.len) return false;
            const src = try route.bind(x, x.rows, wg.k, .bf16);
            if ((src.addr & 7) != 0) return false;
            const dst = try route.bind(out, x.rows, wg.n, .bf16);
            var from: usize = 0;
            while (from < x.rows) : (from += 16) {
                const slab: u32 = @intCast(@min(@as(usize, 16), x.rows - from));
                try self.kernels.fast.launchSharedGateUpSwigluM1(stream, wg, wu, src.addr + from * wg.k * 2, self.partial.ptr, dst.addr + from * wg.n * 2, slab);
            }
            return true;
        }

        pub fn projectPair(self: *Self, stream: C.Stream, a: anytype, b: anytype, x: anytype, ya: anytype, yb: anytype) !bool {
            if (x.rows == 0 or !self.in_verify) return false;
            if (!isPlainBf16(a) or !isPlainBf16(b)) return false;
            const k: u32 = @intCast(a.params.k);
            if (b.params.k != k or k == 0 or (k & 7) != 0 or (a.weight.ptr & 15) != 0 or (b.weight.ptr & 15) != 0) return false;
            const na: u32 = @intCast(a.params.n);
            const nb: u32 = @intCast(b.params.n);
            const src = try route.bind(x, x.rows, k, .bf16);
            if ((src.addr & 15) != 0) return false;
            const dst_a = try route.bind(ya, x.rows, na, .bf16);
            const dst_b = try route.bind(yb, x.rows, nb, .bf16);
            var from: usize = 0;
            while (from < x.rows) : (from += 16) {
                const slab: u32 = @intCast(@min(@as(usize, 16), x.rows - from));
                try self.kernels.fast.launchBf16PairM1(stream, src.addr + from * k * 2, a.weight.ptr, b.weight.ptr, dst_a.addr + from * na * 2, dst_b.addr + from * nb * 2, na, nb, k, slab, na, nb);
            }
            return true;
        }

        pub fn projectBf16Wide(self: *const Self, stream: C.Stream, w: anytype, x: anytype, y: anytype) !bool {
            if (self.in_verify or x.rows == 0 or x.kind != .bf16 or y.kind != .bf16) return false;
            if (w.isUtq() or w.isFitq() or w.exl3_halves != 0 or w.params.format != .bf16) return false;
            const n: u32 = @intCast(w.params.n);
            const k: u32 = @intCast(w.params.k);
            if (k == 0 or (k & 31) != 0 or (w.weight.ptr & 15) != 0) return false;
            const src = try route.bind(x, x.rows, k, .bf16);
            if ((src.addr & 15) != 0) return false;
            const dst = try route.bind(y, x.rows, n, .bf16);
            try self.kernels.launchBf16Gemm(stream, src.addr, w.weight.ptr, 0, dst.addr, @intCast(x.rows), n, k, n, 0);
            return true;
        }

        pub fn projectPackedWide(self: *Self, stream: C.Stream, matrices: anytype, x: anytype, out: anytype) !bool {
            if (matrices.len < 2 or x.rows < 64 or x.rows > self.max_rows or x.kind != .bf16 or out.kind != .bf16 or out.width > std.math.maxInt(u32)) return false;
            const rows: u32 = @intCast(x.rows);
            const k: u32 = @intCast(x.width);
            if (k == 0 or (k & 31) != 0) return false;
            const src = try route.bind(x, x.rows, k, .bf16);
            if ((src.addr & 15) != 0) return false;
            for (matrices) |m| {
                if (self.lookupDense(m)) |dw| {
                    if (dw.k != k or uc.denseStripRows(dw.n, dw.k, self.slot_out.len) == 0) return false;
                } else if (!m.isUtq() and !m.isFitq() and m.exl3_halves == 0 and m.params.format == .bf16 and m.params.k == k and (m.weight.ptr & 15) == 0) {} else return false;
            }
            const dst = try route.bind(out, x.rows, out.width, .bf16);
            const ldc: u32 = @intCast(out.width);
            self.shareInput(true);
            defer self.shareInput(false);
            var col: u32 = 0;
            for (matrices) |m| {
                if (self.lookupDense(m)) |dw| {
                    try self.rotateOnce(stream, src.addr, dw.signs, rows, dw.k);
                    try self.kernels.launchDenseWideStrided(stream, dw, self.x_rot.ptr, self.slot_out.ptr, self.slot_out.len, self.partial.ptr, dst.addr, rows, ldc, col);
                    col += dw.n;
                } else {
                    const n: u32 = @intCast(m.params.n);
                    try self.kernels.launchBf16Gemm(stream, src.addr, m.weight.ptr, 0, dst.addr, rows, n, k, ldc, col);
                    col += n;
                }
            }
            return true;
        }

        fn projectPackedSlice(self: *Self, g: anytype, matrices: anytype, x: anytype, out: anytype) !bool {
            if (matrices.len < 2 or x.rows == 0 or x.rows > 16 or out.kind != .bf16 or out.width > std.math.maxInt(u32)) return false;
            const rows: u32 = @intCast(x.rows);
            const cap_rows: usize = @min(self.max_rows, @as(usize, 16));
            var has_pair = false;
            var all_utq = true;
            var can_pack_small = true;
            var i: usize = 0;
            while (i < matrices.len) : (i += 1) {
                const wi = self.lookupDense(matrices[i]) orelse {
                    all_utq = false;
                    if (can_pack_small and cap_rows * @as(usize, @intCast(matrices[i].params.n)) * 2 > self.slot_out.len) can_pack_small = false;
                    continue;
                };
                if (i + 1 < matrices.len) {
                    if (self.lookupDense(matrices[i + 1])) |wn| {
                        if (wi.k == wn.k and wi.signs == wn.signs and wi.codebook == wn.codebook and wi.bpw_x2 == wn.bpw_x2) has_pair = true;
                    }
                }
            }
            if (!has_pair or (!all_utq and !can_pack_small)) return false;
            const dst = try route.bind(out, x.rows, out.width, .bf16);
            const out_stride: u32 = @intCast(out.width);
            const stream = g.backend.stream;
            self.shareInput(true);
            defer self.shareInput(false);
            var col: u32 = 0;
            var idx: usize = 0;
            while (idx < matrices.len) {
                if (self.lookupDense(matrices[idx])) |w0| {
                    var ws: [4]uc.DenseWeight = undefined;
                    var cols: [4]u32 = undefined;
                    ws[0] = w0;
                    cols[0] = col;
                    var count: usize = 1;
                    var total_n: u32 = w0.n;
                    while (count < 4 and idx + count < matrices.len) {
                        const wn = self.lookupDense(matrices[idx + count]) orelse break;
                        if (wn.k != w0.k or wn.signs != w0.signs or wn.codebook != w0.codebook or wn.bpw_x2 != w0.bpw_x2) break;
                        ws[count] = wn;
                        cols[count] = col + total_n;
                        total_n += wn.n;
                        count += 1;
                    }
                    const use_rot = w0.k <= 4096 and (w0.k & 127) == 0;
                    const split = if (use_rot) @TypeOf(self.kernels.fast).pickDenseM1SplitK(total_n / 32, w0.k) else uc.pickSplitK(total_n, w0.k);
                    const fits = split == 1 or cap_rows * @as(usize, total_n) * split * 4 <= self.partial.len;
                    if (fits) {
                        const src = try route.bind(x, x.rows, w0.k, .bf16);
                        if (use_rot and (src.addr & 7) == 0) {
                            try self.kernels.fast.launchFusedDenseRotM1(self.kernels.dense_splitk_reduce, stream, ws[0..count], cols[0..count], out_stride, src.addr, self.partial.ptr, dst.addr, rows);
                        } else {
                            try self.rotateOnce(stream, src.addr, w0.signs, rows, w0.k);
                            try self.kernels.launchFusedDense(stream, ws[0..count], cols[0..count], out_stride, self.x_rot.ptr, self.partial.ptr, dst.addr, rows);
                        }
                        col += total_n;
                        idx += count;
                        continue;
                    }
                }
                const m = matrices[idx];
                const n: u32 = @intCast(m.params.n);
                if (idx + 1 < matrices.len and isPlainBf16(m) and isPlainBf16(matrices[idx + 1])) {
                    const m2 = matrices[idx + 1];
                    const n2: u32 = @intCast(m2.params.n);
                    const k_bf: u32 = @intCast(m.params.k);
                    if (m2.params.k == k_bf and k_bf > 0 and (k_bf & 7) == 0 and (m.weight.ptr & 15) == 0 and (m2.weight.ptr & 15) == 0) {
                        const src = try route.bind(x, x.rows, k_bf, .bf16);
                        if ((src.addr & 15) == 0) {
                            try self.kernels.fast.launchBf16PairM1(stream, src.addr, m.weight.ptr, m2.weight.ptr, dst.addr + @as(u64, col) * 2, dst.addr + @as(u64, col + n) * 2, n, n2, k_bf, rows, out_stride, out_stride);
                            col += n + n2;
                            idx += 2;
                            continue;
                        }
                    }
                }
                if (cap_rows * @as(usize, n) * 2 > self.slot_out.len) return false;
                const tmp: @TypeOf(out) = .{ .buffer = self.slot_out, .offset = 0, .rows = rows, .width = n, .kind = .bf16, .allocation_bytes = @as(usize, rows) * @as(usize, n) * 2 };
                try g.project(m, x, tmp);
                try g.copyCols(out, col, tmp);
                col += n;
                idx += 1;
            }
            return true;
        }

        pub fn projectPacked(self: *Self, g: anytype, matrices: anytype, x: anytype, out: anytype) !bool {
            if (!self.in_verify) {
                return if (x.rows >= 64) self.projectPackedWide(g.backend.stream, matrices, x, out) else false;
            }
            if (x.rows > 16) {
                var from: usize = 0;
                while (from < x.rows) : (from += 16) {
                    const slab = @min(@as(usize, 16), x.rows - from);
                    if (!try self.projectPackedSlice(g, matrices, try x.subRows(from, slab), try out.subRows(from, slab))) return false;
                }
                return true;
            }
            return self.projectPackedSlice(g, matrices, x, out);
        }

        // Routed launches have captured their addresses. Only dense paths with 64+ rows borrow slot_out.
        fn swapShared(self: *Self) void {
            self.held = null;
            std.mem.swap(C.DeviceBuffer, &self.x_rot, &self.shared_rot);
            std.mem.swap(C.DeviceBuffer, &self.partial, &self.shared_partial);
        }

        pub fn parallel(self: *Self, g: anytype, arena: anytype, layer: usize, d: anytype, sr: anytype, x: anytype, logits: anytype, pre_gate: ?@TypeOf(x)) !?@TypeOf(x) {
            const side = if (self.lane) |*v| v else return null;
            const rows = x.rows;
            if (rows == 0 or rows > 16) return null;
            try moe.geometry(g.c);
            try moe.shape(x, rows, g.c.hidden, .bf16);
            const width: usize = @intCast(d.gate.params.n);
            const gate_score = pre_gate orelse try arena.take(rows, 1, .bf16);
            const act = try arena.take(rows, width, .bf16);
            const shared = try arena.take(rows, x.width, .bf16);
            const y = try arena.take(rows, x.width, .bf16);
            const picks = try arena.take(rows, g.c.top_k, .i32);
            const weights = try arena.take(rows, g.c.top_k, .bf16);
            const stream = g.backend.stream;
            self.held = null;
            errdefer side.drain(g.backend) catch {
                g.backend.poison();
            };
            try side.fork(stream);
            const map = try ops.routeSlots(C, self, side.stream, layer, x, logits, picks, weights);
            try side.signal();
            {
                self.swapShared();
                defer self.swapShared();
                if (pre_gate == null) try g.project(sr, x, gate_score);
                if (!try self.sharedGateUpSwigluM1(stream, d.gate, d.up, x, act)) {
                    const gate = try arena.take(rows, width, .bf16);
                    const up = try arena.take(rows, width, .bf16);
                    self.shareInput(true);
                    defer self.shareInput(false);
                    try g.project(d.gate, x, gate);
                    try g.project(d.up, x, up);
                    try g.swiglu(gate, up, act);
                }
                try g.project(d.down, act, shared);
            }
            try side.join(stream);
            try ops.mix(C, self, stream, map, gate_score, shared, weights, y);
            return y;
        }

        pub fn routedExperts(self: *Self, stream: C.Stream, layer: usize, x: anytype, logits: anytype, gate: anytype, shared: anytype, picks: anytype, weights: anytype, y: anytype) !void {
            self.held = null; // The experts rotate into the same scratch.
            try ops.forward(C, self, stream, layer, x, logits, gate, shared, picks, weights, y);
        }
    };
}
