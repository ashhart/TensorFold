//! The MoE pass's native experts: NVFP4 or block-FP8 pairs (whole experts a rank at --tp), shared on rank 0, rank sum.
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const mixed = @import("cuda_mixed_experts.zig");
const nvfp4_tile = @import("cuda_nvfp4_tile.zig");
const zs = @import("cuda_zero_slice.zig");
const shared = @import("cuda_batch_side.zig");
const exchange = @import("cuda_moe_exchange.zig");
const Kernels = @import("cuda_batch_kernels.zig").Kernels;

const dims = wt.dims;
const experts_n = wt.experts_n;

/// moeBlockKeep's native layer: each routed pair's fp32 row into y [pairs, dims], the shared slot's on rank 0.
pub fn run(self: anytype, native: *const mixed.Owned, n: usize, pairs: usize, plan: cuda.grouped.Plan, prequantized: bool, planned: bool) !void {
    const s = self.s;
    if (native.exl3) |*el| {
        const owned = &native.experts;
        const picks = if (native.world == 1) s.picks else try ownPicks(self, s.picks, s.picks_ep, pairs, owned.first, owned.count);
        const y_bytes = exchange.clearedRows(native.world, n) * s.slots * dims * 4;
        if (zs.clearsY(native.world, native.rank)) try self.stream.d.check(self.stream.d.api.cuMemsetD8Async(s.y, 0, y_bytes, self.stream.handle), "cuMemsetD8Async");
        const side = try shared.fork(self, native, n);
        var handled = false;
        if (comptime @hasDecl(cuda, "thor_exl3_prefill")) {
            if (n >= cuda.thor_exl3_prefill.Prefill.minMoeRows() and s.exl3_moe_pf != 0) {
                if (self.k.thor_exl3_prefill) |*pf| {
                    if (cuda.thor_exl3_prefill.Prefill.supportsMoe(el.layer, n)) {
                        const y16 = @import("cuda_thor_pass.zig").wantsY16Exl3(self, native.world, n);
                        try pf.runMoe(self.stream, self.k.router, plan, el.layer, s.mixed, dims, picks, n, s.slots, el.layer.experts, s.y, s.exl3_moe_pf, y16);
                        if (y16) self.y16 = true;
                        handled = true;
                    }
                }
            }
        }
        if (!handled) {
            const ek = if (self.k.exl3_experts) |*ex| ex else return error.UnsupportedQuantization;
            if (s.exl3_moe == 0 or s.exl3_moe_rows == 0) return error.Exl3Scratch;
            var r0: usize = 0;
            while (r0 < n) {
                const take = @min(s.exl3_moe_rows, n - r0);
                const fused_sc = try cuda.exl3_experts.fusedScratch(s.exl3_moe, el.layer, take, s.slots);
                const x_chunk = s.mixed + r0 * dims * 2;
                const p_chunk = picks + r0 * s.slots * 4;
                const y_chunk = s.y + r0 * s.slots * dims * 4;
                const tile_sz: usize = if (take >= 64 and el.layer.codebook == .mul1) 32 else 16;
                try ek.runWith(self.stream, el.layer, x_chunk, dims, .bf16, p_chunk, 0, take, 0, fused_sc, y_chunk, .{
                    .router = &self.k.router,
                    .plan = plan,
                    .tile = tile_sz,
                });
                r0 += take;
            }
        }
        if (side != null) try shared.join(self, side, native, n) else try @import("cuda_shared_split.zig").run(self, native, n);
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
        if (zs.clearsY(native.world, native.rank)) try self.stream.d.check(self.stream.d.api.cuMemsetD8Async(s.y, 0, y_bytes, self.stream.handle), "cuMemsetD8Async");
        const side = try shared.fork(self, native, n);
        const sl: u32 = @intCast(s.slots);
        try tk.moe(self.stream, tl.layer, s.mixed, dims, picks, sl, s.y, sl, n, sl - 1, 0.0, .swiglu_plain, false, true);
        if (side != null) try shared.join(self, side, native, n) else try @import("cuda_shared_split.zig").run(self, native, n);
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
        if (zs.clearsY(native.world, native.rank)) try self.stream.d.check(self.stream.d.api.cuMemsetD8Async(s.y, 0, y_bytes, self.stream.handle), "cuMemsetD8Async");
        const side = try shared.fork(self, native, n);
        const sl: u32 = @intCast(s.slots);
        try tk.moe(self.stream, tl.layer, s.mixed, dims, picks, sl, s.y, sl, n, sl - 1, 0.0, 1, true);
        if (side != null) try shared.join(self, side, native, n) else try @import("cuda_shared_split.zig").run(self, native, n);
        if (native.world != 1) {
            const collective = self.m.collective orelse return error.TensorParallelUnavailable;
            if (exchange.rowSplit(native.world, n)) return exchange.run(self, collective, n);
            try collective.sum(self.stream, s.y, pairs * dims);
        }
        return;
    }
    const owned = &native.experts;
    // the rank's experts and one skip id past them (the shared slot at world 1; every other rank's pick at --tp)
    const e = owned.count + 1;
    const skip: i32 = @intCast(owned.count);
    const picks = if (native.world == 1) s.picks else try ownPicks(self, s.picks, s.picks_ep, pairs, owned.first, owned.count);
    const y_bytes = exchange.clearedRows(native.world, n) * s.slots * dims * 4;
    if (zs.clearsY(native.world, native.rank)) try self.stream.d.check(self.stream.d.api.cuMemsetD8Async(s.y, 0, y_bytes, self.stream.handle), "cuMemsetD8Async");
    const side = try shared.fork(self, native, n);
    // Dual-resident 3.25-bpw Had-64 QTIP LUT4 decode MoE (`n <= TF_THOR_QTIP_MAX_N`, default 64).
    // Keeps prefill (`n > max_n`) 100% on TensorFold's `1,032 TF` tcgen05 NVFP4 W4A4 path!
    if (comptime @hasDecl(cuda, "thor_qtip")) {
        if (native.qtip) |*ql| {
            const max_n = cuda.thor_qtip.maxNFromEnv();
            if (native.world == 1 and n <= max_n and s.slots >= 2) {
                try cuda.thor_qtip.runLayer(self.stream, self.k.router, plan, ql, s.mixed, picks, s.y, n, s.slots);
                if (side != null) try shared.join(self, side, native, n) else try @import("cuda_shared_split.zig").run(self, native, n);
                return;
            }
        }
    }
    switch (owned.format) {
        .nvfp4 => {
            const view = owned.view();
            const use_w4 = if (self.k.thor) |*th| th.takesW4A4(view, n, s.slots) else false;
            const use_exp = !use_w4 and (if (self.k.thor) |*th| th.takesExp(view, n) else false);
            const use_b36 = !use_w4 and !use_exp and (if (self.k.thor) |*th| th.takesB36_32(view, n) else false);
            if (use_w4 or use_exp) {
                const pt = if (use_w4) self.k.thor.?.w4_tile else self.k.thor.?.exp_tile;
                if (!planned) try self.k.router.route(self.stream, picks, pairs, e, pt, plan);
                const items = cuda.grouped.maxItems(pairs, e, pt);
                const use_v13 = use_w4 and self.k.thor.?.hasW4A4V13();
                const use_v12 = use_w4 and self.k.thor.?.hasW4A4V12();
                const fused_sum = use_w4 and self.k.thor.?.hasW4A4Sum() and
                    @import("cuda_thor_pass.zig").wantsMoeFusedSum(self, native.world, n, pt, view);
                if (fused_sum) {
                    try self.stream.d.check(self.stream.d.api.cuMemsetD8Async(s.moe_f32, 0, n * dims * 4, self.stream.handle), "cuMemsetD8Async");
                    if (use_v12) {
                        try self.k.thor.?.runW4A4SumV12(self.stream, s.mixed, view, plan, s.moe_act, s.wts, s.moe_f32, n, s.slots, items, skip, prequantized);
                    } else {
                        try self.k.thor.?.runW4A4Sum(self.stream, s.mixed, view, plan, s.moe_act, s.wts, s.moe_f32, n, s.slots, items, skip);
                    }
                    self.pending_f32 = true;
                    self.y16 = false;
                    self.y8 = false;
                } else if (use_v13 and @import("cuda_thor_pass.zig").wantsY8(self, self.cur_layer, native.world, n, pt, view)) {
                    const y8_lay = cuda.thor_experts.Thor.y8Layout(s.y, pairs, dims);
                    try self.k.thor.?.runW4A4Y8V13(self.stream, s.mixed, view, plan, s.moe_act, y8_lay.codes, y8_lay.scales, n, s.slots, items, skip, prequantized);
                    self.y8 = true;
                    self.y16 = false;
                } else {
                    const y16 = @import("cuda_thor_pass.zig").wantsY16(self, native.world, n, pt, view);
                    if (use_w4) {
                        if (use_v13 and y16) {
                            try self.k.thor.?.runW4A4Y16V13(self.stream, s.mixed, view, plan, s.moe_act, s.y, n, s.slots, items, skip, prequantized);
                        } else if (use_v12 and y16 and self.k.thor.?.hasW4A4Y16V12()) {
                            try self.k.thor.?.runW4A4Y16V12(self.stream, s.mixed, view, plan, s.moe_act, s.y, n, s.slots, items, skip, prequantized);
                        } else {
                            try self.k.thor.?.runW4A4(self.stream, s.mixed, view, plan, s.moe_act, s.y, n, s.slots, items, skip, y16);
                        }
                    } else {
                        try self.k.thor.?.runExp(self.stream, .up, .{ .x = s.mixed, .stride = dims, .slots = s.slots }, view, plan, s.moe_act, items, skip, false);
                        try self.k.thor.?.runExp(self.stream, .down_f32, .{ .x = s.moe_act, .stride = owned.width }, view, plan, s.y, items, skip, y16);
                    }
                    if (y16) self.y16 = true;
                }
            } else {
                const pt: usize = if (use_b36) 32 else nvfp4_tile.size(self.k, n);
                try self.k.router.route(self.stream, picks, pairs, e, pt, plan);
                const items = cuda.grouped.maxItems(pairs, e, pt);
                try nvfp4_tile.run(self.k, pt, self.stream, .up, .{ .x = s.mixed, .stride = dims, .slots = s.slots }, view, plan, s.moe_act, items, skip);
                if (@import("cuda_thor_pass.zig").wantsY16(self, native.world, n, pt, view)) {
                    try self.k.thor.?.runY16(self.stream, .{ .x = s.moe_act, .stride = owned.width }, view, plan, s.y, items, skip, pt);
                    self.y16 = true;
                } else try nvfp4_tile.run(self.k, pt, self.stream, .down_f32, .{ .x = s.moe_act, .stride = owned.width }, view, plan, s.y, items, skip);
            }
        },
        .fp8g => try fp8(self.k, self.stream, s.picks, s.mixed, owned.view(), plan, pairs, n, s.y, s.moe_act, s.slots),
        else => return error.UnsupportedQuantization,
    }
    if (side != null) try shared.join(self, side, native, n) else try @import("cuda_shared_split.zig").run(self, native, n);
    if (native.world != 1) {
        const collective = self.m.collective orelse return error.TensorParallelUnavailable;
        if (exchange.rowSplit(native.world, n)) return exchange.run(self, collective, n);
        try collective.sum(self.stream, s.y, pairs * dims);
    }
}

/// `picks` as this rank's expert ids into `out`: its own experts from 0, every other id (and the shared slot) `count`.
fn ownPicks(self: anytype, picks: u64, out: u64, pairs: usize, first: usize, count: usize) !u64 {
    var a: cuda.Args = .{};
    a.add(picks);
    a.add(out);
    for ([_]usize{ pairs, first, count }) |v| a.add(@as(i32, @intCast(v)));
    try cuda.launch.launch(self.k.ep_picks, .{ .grid = .{ .x = @intCast((pairs + 255) / 256) }, .block = .{ .x = 256 } }, self.stream, &a);
    return out;
}

/// Block-FP8 pairs (W8A16) at NVFP4's decode/prompt tile: `act` bf16, `out` fp32; the shared slot is skipped.
pub fn fp8(k: *const Kernels, stream: cuda.Stream, picks: u64, x: u64, layer: cuda.experts.Layer, plan: cuda.grouped.Plan, pairs: usize, n: usize, out: u64, act: u64, slot_n: usize) !void {
    if (layer.format != .fp8g) return error.UnsupportedQuantization;
    const e = experts_n + 1;
    const prompt = nvfp4_tile.size(k, n) != 16;
    const tile: usize = if (prompt) cuda.experts.promptTile(.fp8g) else 16;
    try k.router.route(stream, picks, pairs, e, tile, plan);
    const items = cuda.grouped.maxItems(pairs, e, tile);
    try k.fp8.run(stream, .up, .{ .x = x, .stride = layer.dims, .slots = slot_n }, layer, plan, prompt, act, items, experts_n);
    try k.fp8.run(stream, .down_f32, .{ .x = act, .stride = layer.width }, layer, plan, prompt, out, items, experts_n);
}
