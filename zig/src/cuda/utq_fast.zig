//! Fast M=1 inline-rotated dense, fused MoE, and BF16 auxiliary CUDA launch helpers for `utq.v1`.

const std = @import("std");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");

const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;

pub fn Fast(comptime utq: type, comptime Backend: type) type {
    return struct {
        const Self = @This();
        const valid_pairs = Backend.valid_pairs;

        batch2: ?Function = null,
        batch4: ?Function = null,
        batch4_w8: ?Function = null,
        batch8: ?Function = null,

        dense_reduce_swiglu: Function,
        bf16_pair_m1: Function,
        bf16_pair_m8: ?Function = null,
        route_ranked: Function,
        dense_rot1: [valid_pairs.len]Function,
        dense_rot2: [valid_pairs.len]Function,
        moe_gu1: [valid_pairs.len]Function,
        moe_down1: [valid_pairs.len]Function,

        pub fn loadDenseReuse(self: *Self, mod: Module) !void {
            self.batch2 = try mod.optionalFunction("utq_batch_b2_w4");
            self.batch4 = try mod.optionalFunction("utq_batch_b4_w4");
            self.batch4_w8 = try mod.optionalFunction("utq_batch_b4_w8");
            self.batch8 = try mod.optionalFunction("utq_batch_b8_w8");
        }

        fn tryBatch(
            self: *const Self,
            stream: Stream,
            ws: []const Backend.DenseWeight,
            tiles: u32,
            rows: u32,
            split: u32,
            args: *const launch_.Args,
        ) !bool {
            const plan = @import("utq_reuse.zig").denseBatch(ws, rows, split) orelse return false;
            const f = (switch (plan) {
                .b2_w4 => self.batch2,
                .b4_w4 => self.batch4,
                .b4_w8 => self.batch4_w8,
                .b8_w8 => self.batch8,
            }) orelse return false;
            var batch_args = args.*;
            batch_args.add(@as(i32, @intCast(rows)));
            batch_args.add(@as(i32, ws[0].bpw_x2));
            const width = plan.width();
            try launch_.launch(f, .{
                .grid = .{ .x = tiles, .y = (rows + width - 1) / width, .z = split },
                .block = .{ .x = plan.warps() * 32 },
            }, stream, &batch_args);
            return true;
        }

        fn fmtZ(buf: []u8, comptime fmt_str: []const u8, args: anytype) ![:0]const u8 {
            const s = try std.fmt.bufPrint(buf[0 .. buf.len - 1], fmt_str, args);
            buf[s.len] = 0;
            return buf[0..s.len :0];
        }

        pub fn fromModule(mod: Module) !Self {
            var out: Self = .{
                .dense_reduce_swiglu = try mod.function("utq_dense_splitk_reduce_swiglu_bf16"),
                .bf16_pair_m1 = try mod.function("utq_bf16_pair_m1"),
                .bf16_pair_m8 = try mod.optionalFunction("utq_bf16_pair_m8"),
                .route_ranked = try mod.function("utq_route_ranked"),
                .dense_rot1 = undefined,
                .dense_rot2 = undefined,
                .moe_gu1 = undefined,
                .moe_down1 = undefined,
            };
            var buf: [64]u8 = undefined;
            for (valid_pairs, 0..) |p, i| {
                const cb = @backingInt(p.cb);
                out.dense_rot1[i] = try mod.function(try fmtZ(&buf, "utq_dense_rot1_cb{d}_r{d}_b1", .{ cb, p.bpw_x2 }));
                out.dense_rot2[i] = try mod.function(try fmtZ(&buf, "utq_dense_rot2_cb{d}_r{d}_b1", .{ cb, p.bpw_x2 }));
                out.moe_gu1[i] = try mod.function(try fmtZ(&buf, "utq_moe_gu_cb{d}_r{d}_b1", .{ cb, p.bpw_x2 }));
                out.moe_down1[i] = try mod.function(try fmtZ(&buf, "utq_moe_down_cb{d}_r{d}_b1", .{ cb, p.bpw_x2 }));
            }
            return out;
        }

        /// Inline-rotated shared-memory slice capacities matching `utq_decode_fast.cuh` and `utq_moe_fast.cuh`.
        pub const dense_rot_smem_elems: u32 = 2048;
        pub const moe_gu_smem_elems: u32 = 1024;
        pub const moe_down_smem_elems: u32 = 512;

        pub fn kSlicesFitSmem(k: u32, split_k: u32, smem_elems: u32) bool {
            if (k == 0 or (k % 128) != 0 or split_k == 0) return false;
            const n_b128: u32 = k >> 7;
            const b_per: u32 = (n_b128 + split_k - 1) / split_k;
            return @as(u64, b_per) * 128 <= smem_elems;
        }

        pub fn useDenseRot2(total_n_rt: u32) bool {
            return total_n_rt >= 256;
        }

        pub fn pickDenseM1SplitK(total_n_rt: u32, k: u32) u32 {
            if (total_n_rt == 0 or k < 128) return 1;
            const min_sk: u32 = if (k > 2048) (k + 2047) / 2048 else 1;
            if ((total_n_rt >= 512 or k <= 512) and min_sk == 1) return 1;
            const use2 = useDenseRot2(total_n_rt);
            const gx: u32 = if (use2) (total_n_rt + 1) / 2 else total_n_rt;
            const target: u32 = if (k >= 4096 or total_n_rt >= 256) 512 else 256;
            const want: u32 = (target + gx - 1) / gx;
            var sk: u32 = @max(min_sk, @min(@as(u32, 8), @min(want, k >> 7)));
            while (sk > min_sk and (k % (sk * 128) != 0)) sk -= 1;
            return sk;
        }

        pub fn pickMoeGuSplitK(k: u32) u32 {
            if (k >= 2048 and (k % 512) == 0) return 4;
            if (k > 1024 and (k % 256) == 0) return 2;
            return 1;
        }

        pub fn launchFusedDenseRotM1(
            self: *const Self,
            reduce_fn: Function,
            stream: Stream,
            ws: []const Backend.DenseWeight,
            out_cols: []const u32,
            out_stride: u32,
            x_bf16: u64,
            partial: u64,
            dst: u64,
            rows: u32,
        ) !void {
            if (rows == 0 or rows > 16) return error.InvalidUtqShape;
            const plan = try Backend.buildFusedDensePlan(ws, out_cols, out_stride, true);
            const w0 = ws[0];
            const split = pickDenseM1SplitK(plan.desc.total_n_rt, w0.k);
            if (!kSlicesFitSmem(w0.k, split, dense_rot_smem_elems)) return error.InvalidUtqShape;
            const use2 = useDenseRot2(plan.desc.total_n_rt);
            const f = if (use2) self.dense_rot2[plan.pair_idx] else self.dense_rot1[plan.pair_idx];
            const grid_x = if (use2) (plan.desc.total_n_rt + 1) / 2 else plan.desc.total_n_rt;
            var args: launch_.Args = .{};
            inline for (.{ plan.desc, x_bf16, w0.signs, partial, dst, w0.lut_i8, @as(i32, @intCast(split)) }) |v| args.add(v);
            if (!try self.tryBatch(stream, ws, plan.desc.total_n_rt, rows, split, &args)) {
                try launch_.launch(f, .{
                    .grid = .{ .x = grid_x, .y = rows, .z = split },
                    .block = .{ .x = if (use2) 256 else 128 },
                }, stream, &args);
            }
            if (split == 1) return;
            var red: launch_.Args = .{};
            inline for (.{ plan.desc, partial, dst, @as(i32, @intCast(rows)), @as(i32, @intCast(split)), utq.format.inv_128_f32 }) |v| red.add(v);
            try launch_.launch(reduce_fn, .{ .grid = .{ .x = 1 + (plan.total_n - 1) / 256, .y = rows }, .block = .{ .x = 256 } }, stream, &red);
        }

        pub fn launchSharedGateUpSwigluM1(
            self: *const Self,
            stream: Stream,
            wg: Backend.DenseWeight,
            wu: Backend.DenseWeight,
            x_bf16: u64,
            partial: u64,
            out_bf16: u64,
            rows: u32,
        ) !void {
            if (rows == 0 or rows > 16 or wg.n != wu.n) return error.InvalidUtqShape;
            const out_stride = std.math.mul(u32, wg.n, 2) catch return error.InvalidUtqShape;
            const plan = try Backend.buildFusedDensePlan(&.{ wg, wu }, &.{ 0, wg.n }, out_stride, true);
            const split = @max(@as(u32, 2), pickDenseM1SplitK(plan.desc.total_n_rt, wg.k));
            if (!kSlicesFitSmem(wg.k, split, dense_rot_smem_elems)) return error.InvalidUtqShape;
            var args: launch_.Args = .{};
            inline for (.{ plan.desc, x_bf16, wg.signs, partial, out_bf16, wg.lut_i8, @as(i32, @intCast(split)) }) |v| args.add(v);
            // Shared gate/up always uses four warps in the original launch.
            if (wg.n != 512 or wu.n != 512 or
                !try self.tryBatch(stream, &.{ wg, wu }, plan.desc.total_n_rt, rows, split, &args))
            {
                try launch_.launch(self.dense_rot1[plan.pair_idx], .{
                    .grid = .{ .x = plan.desc.total_n_rt, .y = rows, .z = split },
                    .block = .{ .x = 128 },
                }, stream, &args);
            }
            var red: launch_.Args = .{};
            inline for (.{ partial, wg.scales, wu.scales, out_bf16, wg.n, @as(i32, @intCast(split)) }) |v| red.add(v);
            try launch_.launch(self.dense_reduce_swiglu, .{ .grid = .{ .x = 1 + (wg.n - 1) / 256, .y = rows }, .block = .{ .x = 256 } }, stream, &red);
        }

        pub fn launchBf16PairM1(
            self: *const Self,
            stream: Stream,
            x: u64,
            wa: u64,
            wb: u64,
            ya: u64,
            yb: u64,
            na: u32,
            nb: u32,
            k: u32,
            rows: u32,
            stride_a: u32,
            stride_b: u32,
        ) !void {
            if (self.bf16_pair_m8) |f8| {
                var a8: launch_.Args = .{};
                inline for (.{ x, wa, wb, ya, yb, na, nb, k, rows, stride_a, stride_b }) |v| a8.add(v);
                return launch_.launch(f8, .{ .grid = .{ .x = na + nb, .y = (rows + 7) / 8 }, .block = .{ .x = 64 } }, stream, &a8);
            }
            var a: launch_.Args = .{};
            inline for (.{ x, wa, wb, ya, yb, na, nb, k, stride_a, stride_b }) |v| a.add(v);
            try launch_.launch(self.bf16_pair_m1, .{ .grid = .{ .x = na + nb, .y = rows }, .block = .{ .x = 64 } }, stream, &a);
        }

        pub fn launchMoeGuSwigluM1(
            self: *const Self,
            reduce_swiglu: Function,
            stream: Stream,
            wg: Backend.MoeWeight,
            wu: Backend.MoeWeight,
            x_bf16: u64,
            eids: u64,
            gate_part: u64,
            up_part: u64,
            inter_out: u64,
            slots: u32,
            topk: u32,
            split_k: u32,
        ) !void {
            if (slots == 0 or topk == 0 or split_k == 0) return error.InvalidUtqShape;
            if (wg.n == 0 or (wg.n % 32) != 0 or wg.k == 0 or (wg.k % 128) != 0) return error.InvalidUtqShape;
            if (wg.n != wu.n or wg.k != wu.k or wg.lut_i8 != wu.lut_i8) return error.InvalidUtqShape;
            if (wg.signs != wu.signs or wg.signs_shared != wu.signs_shared) return error.InvalidUtqShape;
            if (wg.codebook != wu.codebook or wg.bpw_x2 != wu.bpw_x2) return error.InvalidRateCodebook;
            if (!kSlicesFitSmem(wg.k, split_k, moe_gu_smem_elems)) return error.InvalidUtqShape;
            const idx = Backend.pairIndex(wg.codebook, wg.bpw_x2) orelse return error.InvalidRateCodebook;
            const shared: i32 = @intFromBool(wg.signs_shared);
            const sk_i32: i32 = @intCast(split_k);
            const grid: launch_.Config = .{ .grid = .{ .x = wg.n >> 5, .y = slots, .z = split_k }, .block = .{ .x = 128 } };
            var a: launch_.Args = .{};
            inline for (.{ wg.words, wg.scales, wu.words, wu.scales, x_bf16, wg.signs, eids, gate_part, up_part, inter_out, wg.lut_i8, wg.n, wg.k, topk, sk_i32, shared }) |v| a.add(v);
            try launch_.launch(self.moe_gu1[idx], grid, stream, &a);
            if (split_k <= 1) return;
            var act: launch_.Args = .{};
            inline for (.{ gate_part, up_part, wg.scales, wu.scales, eids, inter_out, wg.n, slots, split_k }) |v| act.add(v);
            try launch_.launch(reduce_swiglu, .{ .grid = .{ .x = 1 + (wg.n - 1) / 256, .z = slots }, .block = .{ .x = 256 } }, stream, &act);
        }

        pub fn launchMoeDownRotM1(
            self: *const Self,
            stream: Stream,
            w: Backend.MoeWeight,
            inter_bf16: u64,
            eids: u64,
            slot_out: u64,
            slots: u32,
        ) !void {
            if (slots == 0 or w.n == 0 or (w.n % 32) != 0) return error.InvalidUtqShape;
            if (w.k == 0 or (w.k % 128) != 0 or w.k > moe_down_smem_elems) return error.InvalidUtqShape;
            const idx = Backend.pairIndex(w.codebook, w.bpw_x2) orelse return error.InvalidRateCodebook;
            const shared: i32 = @intFromBool(w.signs_shared);
            const grid: launch_.Config = .{ .grid = .{ .x = w.n >> 5, .y = slots }, .block = .{ .x = 128 } };
            var a: launch_.Args = .{};
            inline for (.{ w.words, w.scales, inter_bf16, w.signs, eids, slot_out, w.lut_i8, w.n, w.k, slots, shared }) |v| a.add(v);
            return launch_.launch(self.moe_down1[idx], grid, stream, &a);
        }
    };
}
