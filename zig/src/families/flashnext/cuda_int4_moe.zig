const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! The MoE pass's GPTQ int4 routed experts: the gate/up and the down on the 16-pair decode forms.
        const cuda = @import("cuda");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const mixed = @import("cuda_mixed_experts.zig").NS(S);
        const experts = @import("cuda_int4_experts.zig").NS(S);
        const moe_native = @import("cuda_moe_native.zig").NS(S);
        const shared = @import("cuda_batch_side.zig").NS(S);
        const exchange = @import("cuda_moe_exchange.zig").NS(S);
        const int4 = cuda.int4;

        const dims = wt.dims;

        /// moeBlockKeep's native layer for an int4 layer: each routed pair's fp32 row into y [pairs, dims].
        pub fn run(self: anytype, native: *const mixed.Owned, layer: *const experts.Layer, n: usize, pairs: usize, plan: cuda.grouped.Plan) !void {
            const s = self.s;
            const k = if (self.k.int4) |*kernels| kernels else return error.UnsupportedQuantization;
            // the loader refuses --tp, so a layer here is whole and this rank owns every expert
            if (native.world != 1) return error.UnsupportedQuantization;
            if (n == 0 or pairs == 0) return;
            const ex = layer.view();
            const e = layer.count + 1;
            // one id past the layer's experts: the shared slot, which runs its own path
            const skip: i32 = @intCast(layer.count);
            const slots = s.slots;
            const y_bytes = exchange.clearedRows(native.world, n) * slots * dims * 4;
            if (moe_native.clearsY(native.world, native.rank)) try self.stream.d.check(self.stream.d.api.cuMemsetD8Async(s.y, 0, y_bytes, self.stream.handle), "cuMemsetD8Async");
            const side = try shared.fork(self, native, n);
            try self.k.router.route(self.stream, s.picks, pairs, e, int4.plan_tile, plan);
            try int4.gateUp(k, self.stream, s.mixed, dims, ex, plan, slots, e, s.moe_act, n, skip, int4.plan_tile);
            try int4.down(k, self.stream, s.moe_act, ex.width, ex, plan, slots, e, s.y, true, n, skip, int4.plan_tile);
            if (side != null) try shared.join(self, side, native, n) else try @import("cuda_shared_split.zig").NS(S).run(self, native, n);
        }
    };
}
