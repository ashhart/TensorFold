const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! The MoE pass's native experts: NVFP4, block-FP8 or BF16 pairs, shared on rank 0.
        const std = @import("std");
        const cuda = @import("cuda");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const mixed = @import("cuda_mixed_experts.zig").NS(S);
        const nvfp4_tile = @import("cuda_nvfp4_tile.zig");
        const shared = @import("cuda_batch_side.zig").NS(S);
        const exchange = @import("cuda_moe_exchange.zig").NS(S);
        const Kernels = @import("cuda_batch_kernels.zig").NS(S).Kernels;

        const dims = wt.dims;
        const experts_n = wt.experts_n;

        /// Returns the fused TFQ5 shared descriptor when the main stream runs it instead of side.
        fn tfq5FusedShared(self: anytype, native: *const mixed.Owned, tk: *const cuda.tfq5.Kernels, layer: cuda.tfq5.MoeLayer, n: usize) ?cuda.tfq5_shared.Shared {
            const mma = cuda.tfq5_prompt.mmaTile(self.k.forms.tfq5_mma, n);
            const grouped = self.k.tfq5_grouped != null and (mma != null or cuda.tfq5_prompt.takes(n));
            return if (grouped) null else @import("cuda_shared_moe.zig").NS(S).take(self, native, tk, layer, n);
        }

        /// True when pre-router side-stream launch is guaranteed a matching join in `run`.
        pub fn canPreSide(self: anytype, native: *const mixed.Owned, n: usize) bool {
            if (n == 0 or clearsY(native.world, native.rank)) return false;
            if (native.exl3 != null) return self.k.exl3 != null and self.s.exl3_scratch != 0;
            if (native.tfq5) |*tl| {
                const tk = if (self.k.tfq5) |*t| t else return false;
                return tfq5FusedShared(self, native, tk, tl.layer, n) == null;
            }
            if (native.tfq3 != null) return self.k.tfq3 != null;
            if (native.int4 != null) return false;
            return switch (native.experts.format) {
                .nvfp4, .fp8g => true,
                .bf16 => self.k.bf16 != null,
                else => false,
            };
        }

        /// Record the side-stream fork event before routing when `run` is guaranteed to join it.
        pub fn markShared(self: anytype, native: *const mixed.Owned, n: usize) !?shared.Side {
            if (!canPreSide(self, native, n)) return null;
            return shared.mark(self, native);
        }

        /// Launch the shared expert on a previously marked side stream and return ownership for join/error cleanup.
        pub fn launchShared(self: anytype, side: shared.Side, native: *const mixed.Owned, n: usize) !shared.Side {
            try shared.launch(self, side, native, n);
            return side;
        }

        /// Join or drain a launched shared side stream on an error exit before reaching `run`.
        pub fn abortShared(self: anytype, side: shared.Side) void {
            shared.ensureJoined(self, side, true);
        }

        /// Transfer ownership of an active side stream handle, clearing the caller's slot.
        pub fn takeSide(slot: *?shared.Side) ?shared.Side {
            const x = slot.*;
            slot.* = null;
            return x;
        }

        /// moeBlockKeep's native layer: each routed pair's fp32 row into y [pairs, dims], the shared slot's on rank 0.
        pub fn run(self: anytype, native: *const mixed.Owned, n: usize, pairs: usize, plan: cuda.grouped.Plan, pre_side: ?shared.Side) !void {
            const s = self.s;
            var live_side: ?shared.Side = pre_side;
            errdefer if (live_side) |x| shared.ensureJoined(self, x, true);
            if (native.exl3) |*el| {
                const ek = if (self.k.exl3) |*t| t else return error.UnsupportedQuantization;
                if (s.exl3_scratch == 0) return error.UnsupportedQuantization;
                const owned = &native.experts;
                const picks = if (native.world == 1) s.picks else try ownPicks(self, s.picks, s.picks_ep, pairs, owned.first, owned.count);
                const y_bytes = exchange.clearedRows(native.world, n) * s.slots * dims * 4;
                if (clearsY(native.world, native.rank)) try self.stream.d.check(self.stream.d.api.cuMemsetD8Async(s.y, 0, y_bytes, self.stream.handle), "cuMemsetD8Async");
                if (live_side == null) live_side = try shared.fork(self, native, n);
                if (n >= 64 and cuda.exl3_experts.prompt.eligible(el.layer)) {
                    const psc = try cuda.exl3_experts.prompt.scratch(s.exl3_scratch, el.layer, n, s.slots);
                    try ek.prompt.run(ek, self.k.router, self.stream, el.layer, s.mixed, dims, picks, n, psc, plan, s.y, el.layer.experts);
                } else {
                    const tile: usize = if (n >= 32 and el.layer.codebook == .mul1) 32 else 16;
                    const sc = try cuda.exl3_experts.fusedScratch(s.exl3_scratch, el.layer, n, s.slots);
                    try ek.runWith(self.stream, el.layer, s.mixed, dims, .bf16, picks, 0, n, 0, sc, s.y, .{ .router = &self.k.router, .plan = plan, .tile = tile });
                }
                if (takeSide(&live_side)) |x| try shared.join(self, x, native, n) else try @import("cuda_shared_split.zig").NS(S).run(self, native, n);
                if (native.world != 1) {
                    const collective = self.m.collective orelse return error.TensorParallelUnavailable;
                    if (exchange.rowSplit(native.world, n)) return exchange.run(self, collective, n);
                    try collective.sum(self.stream, s.y, pairs * dims);
                }
                return;
            }
            if (native.tfq5) |*tl| {
                const tk = if (self.k.tfq5) |*t| t else return error.UnsupportedQuantization;
                const owned = &native.experts;
                const picks = if (native.world == 1) s.picks else try ownPicks(self, s.picks, s.picks_ep, pairs, owned.first, owned.count);
                const y_bytes = exchange.clearedRows(native.world, n) * s.slots * dims * 4;
                if (clearsY(native.world, native.rank)) try self.stream.d.check(self.stream.d.api.cuMemsetD8Async(s.y, 0, y_bytes, self.stream.handle), "cuMemsetD8Async");
                const mma = cuda.tfq5_prompt.mmaTile(self.k.forms.tfq5_mma, n);
                const grouped = self.k.tfq5_grouped != null and (mma != null or cuda.tfq5_prompt.takes(n));
                // a grouped or MMA pass keeps the shared expert on its side stream
                const sx = tfq5FusedShared(self, native, tk, tl.layer, n);
                if (sx != null) std.debug.assert(live_side == null);
                if (sx == null and live_side == null) live_side = try shared.fork(self, native, n);
                const sl: u32 = @intCast(s.slots);
                if (grouped) {
                    // TF_FLASHNEXT_TFQ5_MMA: every width on FP16 MMA, decode included, so no row depends on its pass
                    const p: cuda.tfq5_prompt.Pass = .{ .x = s.mixed, .x_stride = dims, .picks = picks, .pick_stride = sl, .ey = s.y, .out_slot_stride = sl, .rows = n, .top_k = sl - 1, .mode = .swiglu_plain, .in_f32 = false, .out_f32 = true, .mma = mma };
                    // Single-format invariant: tfq5 layers never set allExl3Prompt, so moe_act holds full cap.
                    try cuda.tfq5_prompt.launch(self.k.tfq5_grouped.?, self.k.router, plan, self.stream, tl.layer, p, s.moe_act, @import("cuda_scratch_sizes.zig").NS(S).moeActBytes(s.cap, s.slots));
                } else if (sx) |sh| {
                    try cuda.tfq5_shared.launch(tk, tk.shared.?, self.stream, tl.layer, s.mixed, dims, picks, sl, s.y, sl, n, sl - 1, .swiglu_plain, sh);
                } else try tk.moe(self.stream, tl.layer, s.mixed, dims, picks, sl, s.y, sl, n, sl - 1, 0.0, .swiglu_plain, false, true);
                if (sx == null) {
                    if (takeSide(&live_side)) |x| try shared.join(self, x, native, n) else try @import("cuda_shared_split.zig").NS(S).run(self, native, n);
                }
                if (native.world != 1) {
                    const collective = self.m.collective orelse return error.TensorParallelUnavailable;
                    if (exchange.rowSplit(native.world, n)) return exchange.run(self, collective, n);
                    try collective.sum(self.stream, s.y, pairs * dims);
                }
                return;
            }
            if (native.tfq3) |*tl| {
                const tk = if (self.k.tfq3) |*t| t else return error.UnsupportedQuantization;
                const owned = &native.experts;
                const picks = if (native.world == 1) s.picks else try ownPicks(self, s.picks, s.picks_ep, pairs, owned.first, owned.count);
                const y_bytes = exchange.clearedRows(native.world, n) * s.slots * dims * 4;
                if (clearsY(native.world, native.rank)) try self.stream.d.check(self.stream.d.api.cuMemsetD8Async(s.y, 0, y_bytes, self.stream.handle), "cuMemsetD8Async");
                if (live_side == null) live_side = try shared.fork(self, native, n);
                const sl: u32 = @intCast(s.slots);
                if (n >= 64 and native.world == 1 and tk.opt != null and self.k.forms.tfq3Mma(tl.layer.has_tfq4)) {
                    try tk.moeGrouped(self.stream, tl.layer, s.mixed, dims, picks, sl, s.y, sl, n, sl - 1, 0.0, 1, true, .{
                        .router = &self.k.router,
                        .plan = plan,
                        .act_rot = s.moe_act,
                        .act_rot_elems = pairs * tl.layer.inter,
                        .route_experts = tl.layer.experts + 1,
                    });
                } else if (self.k.forms.tfq3Mma(tl.layer.has_tfq4)) {
                    const mma = self.k.tfq3_mma orelse return error.UnsupportedQuantization;
                    const e = owned.count + 1;
                    const skip: i32 = @intCast(owned.count);
                    try mma.run(tk, self.k.router, self.stream, tl.layer, s.mixed, dims, picks, sl, plan, s.moe_act, s.y, sl, n, e, skip, cuda.tfq3.moe_mma.tileFor(n), 0.0, 1, true);
                } else if (!tl.layer.has_tfq4 and n > cuda.tfq3_groups.max_per_pair_rows and self.k.tfq3_experts != null) {
                    const groups = self.k.tfq3_experts.?;
                    const act_elems = s.cap * s.slots * wt.moe_w;
                    try groups.run(tk, self.stream, self.k.router, plan, tl.layer, .{ .x = s.mixed, .x_stride = dims, .picks = picks, .pick_stride = sl, .act = s.moe_act, .act_elems = act_elems, .ey = s.y, .out_slot_stride = sl, .rows = n, .top_k = sl - 1, .lim = 0.0, .act_mode = 1, .out_f32 = true });
                } else {
                    try tk.moe(self.stream, tl.layer, s.mixed, dims, picks, sl, s.y, sl, n, sl - 1, 0.0, 1, true);
                }
                if (takeSide(&live_side)) |x| try shared.join(self, x, native, n) else try @import("cuda_shared_split.zig").NS(S).run(self, native, n);
                if (native.world != 1) {
                    const collective = self.m.collective orelse return error.TensorParallelUnavailable;
                    if (exchange.rowSplit(native.world, n)) return exchange.run(self, collective, n);
                    try collective.sum(self.stream, s.y, pairs * dims);
                }
                return;
            }
            if (native.int4) |*layer| return @import("cuda_int4_moe.zig").NS(S).run(self, native, layer, n, pairs, plan);
            const owned = &native.experts;
            // Last id is skipped by routed kernels; at one rank the opt-in leaves it out of the routed plan.
            const routed_only = self.k.forms.routed_plan and native.world == 1;
            const e = owned.count + @as(usize, @intFromBool(!routed_only));
            const item_pairs = pairs - @as(usize, @intFromBool(routed_only)) * n;
            const skip: i32 = @intCast(owned.count);
            const picks = if (native.world == 1) s.picks else try ownPicks(self, s.picks, s.picks_ep, pairs, owned.first, owned.count);
            const y_bytes = exchange.clearedRows(native.world, n) * s.slots * dims * 4;
            if (clearsY(native.world, native.rank)) try self.stream.d.check(self.stream.d.api.cuMemsetD8Async(s.y, 0, y_bytes, self.stream.handle), "cuMemsetD8Async");
            if (live_side == null) live_side = try shared.fork(self, native, n);
            switch (owned.format) {
                .nvfp4 => {
                    const pt = nvfp4_tile.size(self.k, n);
                    // Keep the interleaved 11-slot scan: only E and the routed launch bound change.
                    try self.k.router.route(self.stream, picks, pairs, e, pt, plan);
                    const items = cuda.grouped.maxItems(item_pairs, e, pt);
                    try nvfp4_tile.run(self.k, pt, self.stream, .up, .{ .x = s.mixed, .stride = dims, .slots = s.slots }, owned.view(), plan, s.moe_act, items, skip);
                    try nvfp4_tile.run(self.k, pt, self.stream, .down_f32, .{ .x = s.moe_act, .stride = owned.width }, owned.view(), plan, s.y, items, skip);
                },
                .fp8g => try fp8(self.k, self.stream, s.picks, s.mixed, owned.view(), plan, pairs, n, s.y, s.moe_act, s.slots, native.world),
                .bf16 => {
                    const k = if (self.k.bf16) |*b| b else return error.UnsupportedQuantization;
                    const prompt = nvfp4_tile.size(self.k, n) != 16;
                    const tile = if (prompt) cuda.experts.promptTile(.bf16) else 16;
                    try self.k.router.route(self.stream, picks, pairs, e, tile, plan);
                    const items = cuda.grouped.maxItems(pairs, e, tile);
                    try k.run(self.stream, prompt, .up, .{ .x = s.mixed, .stride = dims, .slots = s.slots }, owned.view(), plan, s.moe_act, items, skip);
                    try k.run(self.stream, prompt, .down_f32, .{ .x = s.moe_act, .stride = owned.width }, owned.view(), plan, s.y, items, skip);
                },
                else => return error.UnsupportedQuantization,
            }
            if (takeSide(&live_side)) |x| try shared.join(self, x, native, n) else try @import("cuda_shared_split.zig").NS(S).run(self, native, n);
            if (native.world != 1) {
                const collective = self.m.collective orelse return error.TensorParallelUnavailable;
                if (exchange.rowSplit(native.world, n)) return exchange.run(self, collective, n);
                try collective.sum(self.stream, s.y, pairs * dims);
            }
        }

        /// Rank 0 down/sharedScatter write every MoE slot; other ranks need y cleared for the rank sum.
        pub fn clearsY(world: usize, rank: usize) bool {
            return world != 1 or rank != 0;
        }

        /// `picks` as this rank's expert ids into `out`: its own experts from 0.
        fn ownPicks(self: anytype, picks: u64, out: u64, pairs: usize, first: usize, count: usize) !u64 {
            var a: cuda.Args = .{};
            a.add(picks);
            a.add(out);
            for ([_]usize{ pairs, first, count }) |v| a.add(@as(i32, @intCast(v)));
            try cuda.launch.launch(self.k.ep_picks, .{ .pdl = self.k.pdl, .grid = .{ .x = @intCast((pairs + 255) / 256) }, .block = .{ .x = 256 } }, self.stream, &a);
            return out;
        }

        /// Block-FP8 pairs (W8A16) at NVFP4's decode/prompt tile: `act` bf16, `out` fp32; the shared slot is skipped.
        pub fn fp8(k: *const Kernels, stream: cuda.Stream, picks: u64, x: u64, layer: cuda.experts.Layer, plan: cuda.grouped.Plan, pairs: usize, n: usize, out: u64, act: u64, slot_n: usize, world: usize) !void {
            if (layer.format != .fp8g or k.fp8.fns[0][0].handle == null) return error.UnsupportedQuantization;
            const routed_only = k.forms.routed_plan and world == 1;
            const e = experts_n + @as(usize, @intFromBool(!routed_only));
            const item_pairs = pairs - @as(usize, @intFromBool(routed_only)) * n;
            const prompt = nvfp4_tile.size(k, n) != 16;
            const tile: usize = if (prompt) cuda.experts.promptTile(.fp8g) else 16;
            try k.router.route(stream, picks, pairs, e, tile, plan);
            const items = cuda.grouped.maxItems(item_pairs, e, tile);
            try k.fp8.run(stream, .up, .{ .x = x, .stride = layer.dims, .slots = slot_n }, layer, plan, prompt, act, items, experts_n);
            try k.fp8.run(stream, .down_f32, .{ .x = act, .stride = layer.width }, layer, plan, prompt, out, items, experts_n);
        }
    };
}

test {
    _ = @import("cuda_fp8_switch_test.zig");
    _ = @import("cuda_batch_side_error_test.zig");
}

test "Flash Next FP8 switch: pre-router side stream refuses TFQ5 fused shared and int4" {
    const std = @import("std");
    const cuda = @import("cuda");
    const S = flashnext_geom.qwen4_moe;
    const mod = NS(S);
    const mixed = @import("cuda_mixed_experts.zig").NS(S);
    const wt = @import("cuda_prompt_wt.zig").NS(S);
    const Kernels = @import("cuda_batch_kernels.zig").NS(S).Kernels;
    const w_gu: cuda.qmmf.Weight = .{ .codes = 0x1000, .scales = 0, .k = wt.dims, .n = wt.moe_w, .npad = wt.moe_w, .mode = .bf16 };
    const w_dn: cuda.qmmf.Weight = .{ .codes = 0x2000, .scales = 0, .k = wt.moe_w, .n = wt.dims, .npad = wt.dims, .mode = .bf16 };
    var tk: cuda.tfq5.Kernels = undefined;
    tk.shared = @as(cuda.tfq5_shared.Fns, undefined);
    tk.moe_act = .{ .d = undefined, .ptr = 0x4000, .len = 64 * 1024 * 1024 };
    tk.moe_act_floats = 16 * 1024 * 1024;
    var k: Kernels = undefined;
    k.forms = .{};
    k.exl3 = null;
    k.tfq3 = null;
    k.tfq5 = tk;
    k.tfq5_grouped = null;
    k.bf16 = null;
    const FakeScratch = struct { shared_act: u64 = 0x8000, y: u64 = 0x10000, slots: usize = wt.slots, exl3_scratch: u64 = 0x20000 };
    const FakePass = struct { k: *const Kernels, s: FakeScratch = .{} };
    const pass: FakePass = .{ .k = &k };
    var native: mixed.Owned = undefined;
    native.exl3 = null;
    native.tfq5 = null;
    native.tfq3 = null;
    native.int4 = null;
    native.world = 1;
    native.rank = 0;
    native.split_shared = false;
    native.experts.format = .fp8g;
    native.shared[0].native = w_gu;
    native.shared[1].native = w_gu;
    native.shared[2].native = w_dn;
    try std.testing.expect(mod.canPreSide(pass, &native, 16));
    try std.testing.expect(!mod.canPreSide(pass, &native, 0));
    native.world = 2;
    try std.testing.expect(!mod.canPreSide(pass, &native, 16));
    native.world = 1;
    var tfq5_owned: cuda.tfq5.OwnedMoeLayer = undefined;
    tfq5_owned.layer = std.mem.zeroes(cuda.tfq5.MoeLayer);
    tfq5_owned.layer.inter = wt.moe_w;
    native.tfq5 = tfq5_owned;
    // Fused TFQ5 shared takes n=16 on Qwen4 MoE, so pre_side must refuse to avoid racing with main stream.
    try std.testing.expect(!mod.canPreSide(pass, &native, 16));
    // Past fused TFQ5 shared's 64-row limit, side stream is joined by run so pre_side is allowed.
    try std.testing.expect(mod.canPreSide(pass, &native, 128));
    // Grouped MMA also keeps shared on side stream.
    k.tfq5_grouped = @as(cuda.tfq5_prompt.Grouped, undefined);
    k.forms.tfq5_mma = true;
    try std.testing.expect(mod.canPreSide(pass, &native, 16));
    native.tfq5 = null;
    native.int4 = @as(@import("cuda_int4_experts.zig").NS(S).Layer, undefined);
    try std.testing.expect(!mod.canPreSide(pass, &native, 16));
}
