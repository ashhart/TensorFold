//! In-place BF16 qmmf Tensor Core lane, HC/narrow/embed/argmax fast ops, and full-row prefill helpers.
const std = @import("std");

/// Eligible non-FITQ BF16 matrices repack in-place (`npad == n`) with zero permanent extra VRAM.
pub fn eligibleShape(n: i32, k: i32, ptr: u64, len: usize) bool {
    if (n < 128 or n >= 65536 or @rem(n, 128) != 0) return false;
    if (k < 64 or @rem(k, 64) != 0) return false;
    if (ptr == 0 or ptr % 16 != 0) return false;
    const bytes = std.math.mul(usize, std.math.mul(usize, @intCast(n), @intCast(k)) catch return false, 2) catch return false;
    return len >= bytes;
}

/// Narrow row-major BF16 matrices (`1 <= N <= 64`, `K % 64 == 0`) take the full-row Tensor Core GEMM on prefill.
pub fn narrowShape(n: i32, k: i32, ptr: u64, len: usize) bool {
    if (n < 1 or n > 64 or k < 64 or @rem(k, 64) != 0) return false;
    if (ptr == 0 or ptr % 16 != 0) return false;
    const bytes = std.math.mul(usize, std.math.mul(usize, @intCast(n), @intCast(k)) catch return false, 2) catch return false;
    return len >= bytes;
}

fn checkView(t: anytype, rows: usize, width: usize, align_bytes: usize) !u64 {
    if (t.kind != .bf16 or t.rows != rows or t.width != width) return error.Qwen4ProjectionShape;
    const nbytes = try t.bytes();
    if (t.offset > t.buffer.len or nbytes > t.buffer.len - t.offset) return error.Qwen4ProjectionShape;
    const addr = try t.buffer.at(t.offset);
    if (addr % align_bytes != 0) return error.Qwen4ProjectionShape;
    return addr;
}

/// Fast HC/embed/GDN/argmax helpers from qwen4_hc.cu shared across both BF16-dense and FITQ-dense checkpoints.
pub fn HcOpt(comptime C: type) type {
    return struct {
        const Self = @This();
        wide_enabled: bool = false,
        hc_norm: ?C.Function = null,
        hc_wb_norm: ?C.Function = null,
        embed_bcast: ?C.Function = null,
        gdn_ba: ?C.Function = null,
        argmax_part: ?C.Function = null,
        argmax_final: ?C.Function = null,

        pub fn init(hc_mod: *const C.Module) Self {
            return .{
                .wide_enabled = true,
                .hc_norm = hc_mod.function("tf_qwen4_hc_norm_2048_4") catch null,
                .hc_wb_norm = hc_mod.function("tf_qwen4_hc_writeback_norm_2048_4") catch null,
                .embed_bcast = hc_mod.function("tf_qwen4_embed_broadcast") catch null,
                .gdn_ba = hc_mod.function("tf_qwen4_gdn_ba_m1") catch null,
                .argmax_part = hc_mod.function("tf_qwen4_argmax_bf16_part") catch null,
                .argmax_final = hc_mod.function("tf_qwen4_argmax_bf16_final") catch null,
            };
        }

        pub fn launchHcNorm(self: *const Self, stream: C.Stream, n: anytype, x: anytype, y: anytype, eps: f32) !bool {
            const f = self.hc_norm orelse return false;
            if (x.rows == 0 or x.rows > 8192 or x.width != 8192 or y.rows != x.rows or y.width != 8192 or n.buffer.len < 8192 * 4) return false;
            var a: C.Args = .{};
            a.add(try checkView(x, x.rows, 8192, 2));
            a.add(n.buffer.ptr);
            a.add(try checkView(y, x.rows, 8192, 2));
            a.add(eps);
            try C.launch.launch(f, .{ .grid = .{ .x = @intCast(x.rows) }, .block = .{ .x = 256 } }, stream, &a);
            return true;
        }

        pub fn launchHcWritebackNorm(self: *const Self, stream: C.Stream, h: anytype, branch: anytype, injection: anytype, next_norm: anytype, out_norm: C.DeviceBuffer, round_mid: c_int, eps: f32) !bool {
            const f = self.hc_wb_norm orelse return false;
            if (!next_norm.prepared or h.rows == 0 or h.rows > 8192 or h.width != 8192) return false;
            if (branch.rows != h.rows or branch.width != 2048 or injection.rows != h.rows or injection.width != 4) return false;
            if (next_norm.buffer.len < 8192 * 4) return false;
            const norm_bytes = try std.math.mul(usize, h.rows, 8192 * 2);
            if (norm_bytes > out_norm.len or out_norm.ptr == 0 or out_norm.ptr % 16 != 0) return false;
            var a: C.Args = .{};
            a.add(try checkView(h, h.rows, 8192, 2));
            a.add(try checkView(branch, h.rows, 2048, 2));
            a.add(try checkView(injection, h.rows, 4, 2));
            a.add(next_norm.buffer.ptr);
            a.add(out_norm.ptr);
            a.add(round_mid);
            a.add(eps);
            try C.launch.launch(f, .{ .grid = .{ .x = @intCast(h.rows) }, .block = .{ .x = 256 } }, stream, &a);
            return true;
        }

        pub fn launchEmbedBroadcast(self: *const Self, stream: C.Stream, src_addr: u64, dst_addr: u64, rows: usize) !bool {
            const f = self.embed_bcast orelse return false;
            if (rows == 0 or rows > 8192 or src_addr == 0 or dst_addr == 0 or (src_addr | dst_addr) & 15 != 0) return false;
            var a: C.Args = .{};
            a.add(src_addr);
            a.add(dst_addr);
            try C.launch.launch(f, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, stream, &a);
            return true;
        }

        pub fn launchGdnBa(self: *const Self, stream: C.Stream, wb: anytype, wa: anytype, x: anytype, out: anytype, col_start: usize) !bool {
            const f = self.gdn_ba orelse return false;
            if (x.rows != 1 or x.width != 2048 or col_start + 64 > out.width) return false;
            if (wb.isFitq() or wa.isFitq() or wb.exl3_halves != 0 or wa.exl3_halves != 0) return false;
            if (wb.params.format != .bf16 or wa.params.format != .bf16) return false;
            if (wb.params.n != 32 or wb.params.k != 2048 or wa.params.n != 32 or wa.params.k != 2048) return false;
            if (wb.weight.ptr == 0 or wa.weight.ptr == 0 or (wb.weight.ptr | wa.weight.ptr) & 15 != 0) return false;
            if (wb.weight.len < 32 * 2048 * 2 or wa.weight.len < 32 * 2048 * 2) return false;
            const x_addr = checkView(x, 1, 2048, 16) catch return false;
            const out_base = checkView(out, 1, out.width, 2) catch return false;
            var a: C.Args = .{};
            a.add(x_addr);
            a.add(wb.weight.ptr);
            a.add(wa.weight.ptr);
            a.add(out_base + col_start * 2);
            try C.launch.launch(f, .{ .grid = .{ .x = 64 }, .block = .{ .x = 256 } }, stream, &a);
            return true;
        }

        pub fn launchArgmax(self: *const Self, stream: C.Stream, logits_addr: u64, vocab: usize, part_buf: C.DeviceBuffer, out_addr: u64) !bool {
            const f_part = self.argmax_part orelse return false;
            const f_fin = self.argmax_final orelse return false;
            if (vocab < 256 or vocab > std.math.maxInt(i32) or logits_addr == 0 or logits_addr % 16 != 0 or out_addr == 0 or out_addr % 4 != 0) return false;
            const blocks: u32 = 128;
            if (part_buf.ptr == 0 or part_buf.ptr % 16 != 0 or part_buf.len < blocks * 16) return false;
            var pa: C.Args = .{};
            pa.add(logits_addr);
            pa.add(part_buf.ptr);
            pa.add(@as(c_int, @intCast(vocab)));
            try C.launch.launch(f_part, .{ .grid = .{ .x = blocks }, .block = .{ .x = 256 } }, stream, &pa);
            var fa: C.Args = .{};
            fa.add(part_buf.ptr);
            fa.add(@as(c_int, @intCast(blocks)));
            fa.add(out_addr);
            try C.launch.launch(f_fin, .{ .grid = .{ .x = 1 }, .block = .{ .x = 128 } }, stream, &fa);
            return true;
        }
    };
}

pub fn Bf16Qmmf(comptime C: type) type {
    return struct {
        const Self = @This();
        a: std.mem.Allocator,
        lane: C.qmmf.Lane,
        group: ?C.qmmf_group.Group = null,
        part: ?C.DeviceBuffer = null,
        packed_w: std.AutoHashMapUnmanaged(u64, C.qmmf.Weight) = .empty,
        hcn_down_fn: ?C.Function = null,
        hcn_up_fn: ?C.Function = null,
        narrow_fn: ?C.Function = null,

        pub fn eligible(m: anytype) bool {
            if (m.isFitq() or m.exl3_halves != 0 or m.params.format != .bf16) return false;
            return eligibleShape(m.params.n, m.params.k, m.weight.ptr, m.weight.len);
        }

        pub fn narrowEligible(m: anytype) bool {
            if (m.isFitq() or m.exl3_halves != 0 or m.params.format != .bf16) return false;
            return narrowShape(m.params.n, m.params.k, m.weight.ptr, m.weight.len);
        }

        /// Repack all eligible BF16 matrices in-place on `stream`; returns null if none qualify or SM < 80.
        pub fn init(a: std.mem.Allocator, driver: *const C.Driver, stream: C.Stream, hc_mod: *const C.Module, matrices: anytype, cap_rows: usize) !?Self {
            if (!C.kernels.available) return null;
            const cap = try driver.currentCapability();
            if (cap < 80) return null;
            var max_bytes: usize = 0;
            var count: usize = 0;
            var scan = matrices.valueIterator();
            while (scan.next()) |m| {
                if (!eligible(m.*)) continue;
                const bytes = @as(usize, @intCast(m.params.n)) * @as(usize, @intCast(m.params.k)) * 2;
                max_bytes = @max(max_bytes, bytes);
                count += 1;
            }
            if (count == 0) return null;
            var lane = try C.qmmf.Lane.load(driver, cap / 10);
            errdefer lane.unload();
            try lane.loadPrompt(driver);
            lane.pdl = cap / 10 >= 9;
            const group: ?C.qmmf_group.Group = if (lane.clusters) try C.qmmf_group.Group.load(&lane) else null;
            var packer = try C.modelopt.Packer.load(driver);
            defer packer.unload();
            var tmp = try C.DeviceBuffer.alloc(driver, max_bytes);
            defer tmp.free();
            var packed_w: std.AutoHashMapUnmanaged(u64, C.qmmf.Weight) = .empty;
            errdefer packed_w.deinit(a);
            try packed_w.ensureTotalCapacity(a, @intCast(count));
            const max_reduce_m = @min(@max(cap_rows, 1), C.qmmf.fused_rows - 1);
            var part_bytes: usize = 8192; // >= 8 KiB for coalesced split-8 M=1 HC down partials
            var it = matrices.valueIterator();
            while (it.next()) |m| {
                if (!eligible(m.*) or packed_w.contains(m.weight.ptr)) continue;
                const n: usize = @intCast(m.params.n);
                const k: usize = @intCast(m.params.k);
                const bytes = n * k * 2;
                try tmp.copyFrom(0, m.weight.ptr, bytes, stream.handle);
                try packer.bf16Lane(stream, tmp.ptr, m.weight.ptr, n, k);
                const qw = C.modelopt.bf16Weight(m.weight.ptr, n, k);
                part_bytes = @max(part_bytes, lane.partBytes(max_reduce_m, qw));
                packed_w.putAssumeCapacity(m.weight.ptr, qw);
            }
            try stream.synchronize();
            const part: ?C.DeviceBuffer = if (part_bytes > 0) try C.DeviceBuffer.alloc(driver, part_bytes) else null;
            return .{
                .a = a,
                .lane = lane,
                .group = group,
                .part = part,
                .packed_w = packed_w,
                .hcn_down_fn = hc_mod.function("tf_qwen4_hcn_downinj_qmmf_m1") catch null,
                .hcn_up_fn = hc_mod.function("tf_qwen4_hcn_upmix_qmmf_m1") catch null,
                .narrow_fn = hc_mod.function("tf_qwen4_bf16_narrow_gemm") catch null,
            };
        }

        pub fn deinit(self: *Self) void {
            if (self.part) |*p| p.free();
            self.packed_w.deinit(self.a);
            self.lane.unload();
            self.* = undefined;
        }

        pub fn has(self: *const Self, w: anytype) bool {
            return self.packed_w.contains(w.weight.ptr);
        }

        pub fn takesFullRows(self: *const Self, w: anytype) bool {
            return self.packed_w.contains(w.weight.ptr) or (self.narrow_fn != null and narrowEligible(w));
        }

        pub fn project(self: *const Self, stream: C.Stream, w: anytype, x: anytype, y: anytype) !bool {
            if (self.packed_w.get(w.weight.ptr)) |qw| {
                if (x.rows == 0) return error.Qwen4ProjectionShape;
                const x_addr = try checkView(x, x.rows, qw.k, 16);
                const y_addr = try checkView(y, x.rows, qw.n, 4);
                var lane_eff = self.lane;
                // Narrow-N prefill (e.g. hc.down 256x8192, router 256x2048): unfuse to cluster-K across all SMs.
                if (x.rows >= 64 and qw.n <= 256 and lane_eff.clusters and ((x.rows + 63) / 64) * ((qw.n + 63) / 64) <= 128) {
                    lane_eff.bf16_prompt_k64 = null;
                }
                // Decode 2048x4096 (gdn.out/qsa.out): 32-col half tiles fill 3 full waves vs 1.5 waves at 64-col.
                if (x.rows == 1 and qw.n == 2048 and qw.k == 4096 and lane_eff.clusters and lane_eff.half_below >= 200) {
                    lane_eff.half_below = 260;
                }
                const need = lane_eff.partBytes(x.rows, qw);
                const part_ptr: u64 = if (need > 0) blk: {
                    const buf = self.part orelse return error.Qwen4ProjectionShape;
                    if (need > buf.len) return error.Qwen4ProjectionShape;
                    break :blk buf.ptr;
                } else 0;
                try lane_eff.matmul(stream, x_addr, qw.k, x.rows, qw, y_addr, part_ptr);
                return true;
            }
            if (x.rows > 16 and narrowEligible(w)) if (self.narrow_fn) |f| {
                const n: usize = @intCast(w.params.n);
                const k: usize = @intCast(w.params.k);
                const x_addr = try checkView(x, x.rows, k, 16);
                const y_addr = try checkView(y, x.rows, n, 2);
                var args: C.Args = .{};
                inline for (.{ x_addr, w.weight.ptr, y_addr }) |addr| args.add(addr);
                inline for (.{ x.rows, n, k }) |v| args.add(@as(c_int, @intCast(v)));
                try C.launch.launch(f, .{ .grid = .{ .x = @intCast((x.rows + 63) / 64), .y = @intCast((n + 31) / 32) }, .block = .{ .x = 128 } }, stream, &args);
                return true;
            };
            return false;
        }

        pub fn projectPair(self: *const Self, stream: C.Stream, a: anytype, b: anytype, x: anytype, ya: anytype, yb: anytype) !bool {
            const grp = self.group orelse return false;
            if (x.rows == 0 or x.rows > C.qmmf_group.max_rows) return false;
            const qa = self.packed_w.get(a.weight.ptr) orelse return false;
            const qb = self.packed_w.get(b.weight.ptr) orelse return false;
            if (qa.k != qb.k) return false;
            const x_addr = checkView(x, x.rows, qa.k, 16) catch return false;
            const ya_addr = checkView(ya, x.rows, qa.n, 4) catch return false;
            const yb_addr = checkView(yb, x.rows, qb.n, 4) catch return false;
            const sh = C.qmmf_group.plan(self.lane, &.{ qa, qb }, &.{ ya_addr, yb_addr }, x.rows) orelse return false;
            try grp.launch(stream, x_addr, x.rows, qa.k, sh, self.lane.pdl);
            return true;
        }

        /// Group the longest compatible 1-row run of BF16 `matrices` directly into `out` starting at `col_start`.
        pub fn projectPackedRun(self: *const Self, stream: C.Stream, matrices: anytype, x: anytype, out: anytype, col_start: usize) !usize {
            const grp = self.group orelse return 0;
            if (x.rows != 1 or matrices.len < 2) return 0;
            const first = self.packed_w.get(matrices[0].weight.ptr) orelse return 0;
            const x_addr = checkView(x, 1, first.k, 16) catch return 0;
            const out_addr = checkView(out, 1, out.width, 4) catch return 0;
            var ws: [C.qmmf_group.most]C.qmmf.Weight = undefined;
            var outs: [C.qmmf_group.most]u64 = undefined;
            var col: usize = col_start;
            var best_len: usize = 0;
            var best_sh: C.qmmf_group.Shape = undefined;
            const limit = @min(matrices.len, C.qmmf_group.most);
            for (0..limit) |i| {
                const qw = self.packed_w.get(matrices[i].weight.ptr) orelse break;
                if (qw.k != first.k or col + qw.n > out.width or (col * 2) % 4 != 0) break;
                ws[i] = qw;
                outs[i] = out_addr + col * 2;
                col += qw.n;
                if (i >= 1) {
                    const sh = C.qmmf_group.plan(self.lane, ws[0 .. i + 1], outs[0 .. i + 1], 1) orelse break;
                    best_len = i + 1;
                    best_sh = sh;
                }
            }
            if (best_len < 2) return 0;
            try grp.launch(stream, x_addr, 1, first.k, best_sh, self.lane.pdl);
            return best_len;
        }

        pub fn selectHcn(self: *const Self, w: anytype, h: anytype, scratch: anytype, inject: bool) ?@import("cuda_hcn_rows.zig").Pair(C) {
            const down_fn = self.hcn_down_fn orelse return null;
            const up_fn = self.hcn_up_fn orelse return null;
            const part = self.part orelse return null;
            if (part.len < 8192 or part.ptr == 0 or part.ptr % 16 != 0) return null;
            if (h.rows != 1 or h.kind != .bf16 or h.width != 8192) return null;
            if (scratch.alignment < 16 or scratch.buffer.ptr & 15 != 0) return null;
            if (!self.has(w.down) or !self.has(w.up)) return null;
            if (w.down.params.n != 256 or w.down.params.k != 8192 or w.up.params.n != 8192 or w.up.params.k != 256) return null;
            if (inject) {
                const inj = w.inject orelse return null;
                if (self.has(inj) or !narrowEligible(inj) or inj.params.n != 4 or inj.params.k != 8192) return null;
            }
            return .{ .down = down_fn, .up = up_fn, .qmmf = true };
        }

        pub fn launchHcn(self: *const Self, stream: C.Stream, pair: @import("cuda_hcn_rows.zig").Pair(C), w: anytype, normed: anytype, low: anytype, gates: anytype, mixed: anytype) !void {
            const part = self.part orelse return error.Qwen4ProjectionShape;
            if (part.len < 8192) return error.Qwen4ProjectionShape;
            var d: C.Args = .{};
            d.add(try checkView(normed, 1, 8192, 16));
            d.add(w.down.weight.ptr);
            d.add(part.ptr);
            d.add(if (gates != null) w.inject.?.weight.ptr else w.down.weight.ptr);
            d.add(if (gates) |t| try checkView(t, 1, 4, 2) else try checkView(low, 1, 256, 4));
            try C.launch.launch(pair.down, .{ .grid = .{ .x = if (gates != null) 260 else 256 }, .block = .{ .x = 128 } }, stream, &d);
            var u: C.Args = .{};
            u.add(part.ptr);
            u.add(w.up.weight.ptr);
            u.add(try checkView(normed, 1, 8192, 16));
            u.add(try checkView(mixed, 1, 2048, 2));
            try C.launch.launch(pair.up, .{ .grid = .{ .x = 256 }, .block = .{ .x = 128 } }, stream, &u);
        }

        /// Single-launch prefill helpers for rows > 128 on kernels already using 64-bit indexing.
        pub fn launchActWide(stream: C.Stream, f: C.Function, x: anytype, y: anytype, streams: usize, injection: bool) !void {
            if (x.rows == 0 or x.rows > 8192 or y.rows != x.rows or y.width != x.width) return error.Qwen4HcGeometry;
            const count = try std.math.mul(usize, x.rows, x.width);
            var a: C.Args = .{};
            a.add(try checkView(x, x.rows, x.width, 2));
            a.add(try checkView(y, x.rows, y.width, 2));
            inline for (.{ x.rows, x.width, streams, @as(usize, @intFromBool(injection)), @as(usize, 0) }) |v| a.add(@as(c_int, @intCast(v)));
            try C.launch.launch(f, .{ .grid = .{ .x = @intCast((count + 255) / 256) }, .block = .{ .x = 256 } }, stream, &a);
        }

        pub fn launchMixWide(stream: C.Stream, f: C.Function, up: anytype, x: anytype, y: anytype, sums: anytype, hidden: usize, streams: usize) !void {
            if (x.rows == 0 or x.rows > 8192 or up.rows != x.rows or up.width != x.width or y.rows != x.rows or y.width != hidden) return error.Qwen4HcGeometry;
            if (sums.kind != .f32 or sums.rows != x.rows or sums.width != hidden / 32) return error.Qwen4HcGeometry;
            var a: C.Args = .{};
            a.add(try checkView(up, x.rows, up.width, 2));
            a.add(try checkView(x, x.rows, x.width, 2));
            a.add(try checkView(y, x.rows, hidden, 2));
            a.add(try sums.buffer.at(sums.offset));
            a.add(@as(c_int, @intCast(hidden)));
            a.add(@as(c_int, @intCast(streams)));
            try C.launch.launch(f, .{ .grid = .{ .x = @intCast(x.rows), .y = @intCast((hidden / 32 + 7) / 8) }, .block = .{ .x = 256 } }, stream, &a);
        }

        pub fn launchPointwiseWide(stream: C.Stream, f: C.Function, x: anytype, branch: anytype, gate: anytype, y: anytype, hidden: usize, streams: usize, op: c_int, round_mid: c_int, gate_stride: c_int, gate_dim: c_int) !void {
            if (x.rows == 0 or x.rows > 8192 or y.rows != x.rows or y.width != x.width) return error.Qwen4HcGeometry;
            const count = try std.math.mul(usize, try std.math.mul(usize, x.rows, hidden), if (op == 0) streams else 1);
            var a: C.Args = .{};
            a.add(try checkView(x, x.rows, x.width, 2));
            a.add(try checkView(branch, x.rows, branch.width, 2));
            a.add(try gate.buffer.at(gate.offset));
            a.add(try checkView(y, x.rows, y.width, 2));
            inline for (.{ @as(c_int, @intCast(x.rows)), @as(c_int, @intCast(hidden)), @as(c_int, @intCast(streams)), op, round_mid, gate_stride, gate_dim, @as(c_int, 0) }) |v| a.add(v);
            try C.launch.launch(f, .{ .grid = .{ .x = @intCast((count + 255) / 256) }, .block = .{ .x = 256 } }, stream, &a);
        }

        pub fn launchSwigluWide(stream: C.Stream, f: C.Function, gate: anytype, up: anytype, y: anytype) !void {
            if (gate.rows == 0 or gate.rows > 8192 or up.rows != gate.rows or up.width != gate.width or y.rows != gate.rows or y.width != gate.width) return error.Qwen4DenseShape;
            var a: C.Args = .{};
            a.add(try checkView(gate, gate.rows, gate.width, 2));
            a.add(try checkView(up, up.rows, up.width, 2));
            a.add(try checkView(y, y.rows, y.width, 2));
            a.add(@as(c_int, @intCast(gate.width)));
            a.add(@as(c_int, 0));
            try C.launch.launch(f, .{ .grid = .{ .x = @intCast(gate.rows), .y = @intCast((gate.width + 255) / 256) }, .block = .{ .x = 256 } }, stream, &a);
        }
    };
}

/// Group any contiguous M=1 FITQ, BF16 qmmf, or GDN b+a runs directly into `out`.
pub fn projectPacked(g: anytype, matrices: anytype, x: anytype, out: anytype) !bool {
    if (x.rows != 1 or g.trace != null or (g.qmmf == null and g.fitq == null) or matrices.len < 2) return false;
    var i: usize = 0;
    var col: usize = 0;
    while (i < matrices.len) {
        if (matrices[i].isFitq()) {
            if (g.fitq) |*v| {
                const n = try v.projectPackedRun(g.backend.stream, matrices[i..], x, out, col);
                if (n >= 2) {
                    for (matrices[i .. i + n]) |m| col += @intCast(m.params.n);
                    i += n;
                    continue;
                }
            }
        } else {
            if (g.qmmf) |*q| {
                const n = try q.projectPackedRun(g.backend.stream, matrices[i..], x, out, col);
                if (n >= 2) {
                    for (matrices[i .. i + n]) |m| col += @intCast(m.params.n);
                    i += n;
                    continue;
                }
            }
            if (i + 1 < matrices.len and try g.hc_opt.launchGdnBa(g.backend.stream, matrices[i], matrices[i + 1], x, out, col)) {
                col += 64;
                i += 2;
                continue;
            }
        }
        const m = matrices[i];
        if (x.width != m.params.k or x.kind != .bf16) return error.Qwen4ProjectionShape;
        const w_n: usize = @intCast(m.params.n);
        try g.project(m, x, .{ .buffer = out.buffer, .offset = out.offset + col * 2, .rows = 1, .width = w_n, .kind = .bf16 });
        col += w_n;
        i += 1;
    }
    return true;
}

/// Fast single-stream pinned upload + GPU broadcast into `[rows, 4, 2048]` (or direct device broadcast in graph).
pub fn stageEmbed(comptime C: type, g: anytype, weights: anytype, name: []const u8, tokens: []const u32, hidden: usize, streams: usize, h: anytype, problem: anytype) !bool {
    if (hidden != 2048 or streams != 4 or g.hc_opt.embed_bcast == null or tokens.len == 0 or tokens.len > 8192) return false;
    const dst_addr = try h.buffer.at(h.offset);
    if (dst_addr % 16 != 0) return false;
    if (comptime @hasField(@TypeOf(g.*), "decode_graph")) {
        if (g.decode_graph) |*dg| if (dg.active and tokens.len == 1) {
            return g.hc_opt.launchEmbedBroadcast(g.backend.stream, dg.d_embed.ptr, dst_addr, 1);
        };
    }
    const fq = if (g.fitq) |*f| f else return false;
    const eo = fq.expert_out orelse return false;
    const bytes = try std.math.mul(usize, tokens.len, hidden * 2);
    if (bytes > eo.len or eo.ptr % 16 != 0) return false;
    try g.backend.enter();
    var upload = try C.copy_source.Stage.temporary(g.backend.driver, bytes);
    defer upload.deinit();
    const dst = std.mem.bytesAsSlice(u16, upload.buf.?.bytes[0..bytes]);
    try weights.lookupEmbedBatch(name, tokens, hidden, 1, dst, problem);
    try upload.copyTo(eo, 0, g.backend.stream);
    upload.abandon();
    return g.hc_opt.launchEmbedBroadcast(g.backend.stream, eo.ptr, dst_addr, tokens.len);
}

pub fn fastArgmax(g: anytype, logits: anytype, out_buf: anytype, out_off: usize) !bool {
    if (logits.rows != 1 or logits.kind != .bf16) return false;
    return g.hc_opt.launchArgmaxTensor(g.backend.driver, g.backend.stream, logits, out_buf, out_off);
}

pub fn hcWritebackNorm(g: anytype, h: anytype, branch: anytype, injection: anytype, next_norm: anytype, eps: f32) !bool {
    return g.hc_opt.launchHcWritebackNorm(g.backend.driver, g.backend.stream, h, branch, injection, next_norm, @intCast(@backingInt(g.rounding)), eps);
}

pub fn takePreNormed(comptime Tensor: type, g: anytype, rows: usize) !Tensor {
    return g.hc_opt.takePreNormed(Tensor, rows);
}
