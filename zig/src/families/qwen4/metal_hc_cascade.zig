//! Metal compute pipelines and typed encoders for HC-Cascade v4.0 router refinement and Hop-2 cascade.
const std = @import("std");
const cascade_cfg = @import("hc_cascade_config.zig");
const cascade_w = @import("hc_cascade_weights.zig");

pub const max_experts: usize = 512;
pub const max_top_k: usize = 16;
pub const max_router_rank: usize = 64;

pub const Params = extern struct {
    rows: u32,
    hidden_size: u32,
    hc_count: u32,
    num_experts: u32,
    top_k: u32,
    rank: u32,
    num_target_lanes: u32,
    target_lanes: [8]u32,
    max_logit_delta: f32,
    eps: f32,
};

pub fn source() []const u8 {
    return @embedFile("../../../kernels/metal/qwen4/hc_cascade.metal");
}

fn makeParams(adp: cascade_cfg.Adapter, rows: usize, rank: usize) Params {
    var lanes: [8]u32 = @splat(0);
    for (adp.targetLanes(), 0..) |l, i| lanes[i] = l;
    return .{
        .rows = @intCast(rows),
        .hidden_size = @intCast(adp.hidden_size),
        .hc_count = @intCast(adp.hc_count),
        .num_experts = @intCast(adp.num_experts),
        .top_k = @intCast(adp.top_k),
        .rank = @intCast(rank),
        .num_target_lanes = @intCast(adp.hop2_target_lanes_len),
        .target_lanes = lanes,
        .max_logit_delta = adp.router_max_logit_delta,
        .eps = adp.rms_eps,
    };
}

pub fn Kernels(comptime M: type) type {
    return struct {
        const Self = @This();
        pub const View = struct { buffer: M.Buffer, offset: usize = 0, len: usize };

        lib: M.Library,
        rr_down: M.Pipeline,
        rr_up: M.Pipeline,
        hop2_norm: M.Pipeline,
        hop2_u_qdown: M.Pipeline,
        hop2_qup: M.Pipeline,
        hop2_rdown: M.Pipeline,
        hop2_route: M.Pipeline,
        routed_mix_bf16: M.Pipeline,
        routed_mix_f32: M.Pipeline,
        hop2_exp_norm: M.Pipeline,
        hop2_odown: M.Pipeline,
        hop2_inject: M.Pipeline,

        fn initPipe(device: M.Device, lib: M.Library, name: [:0]const u8, min_threads: usize) !M.Pipeline {
            const pipe = try M.Pipeline.init(device, lib, name, false);
            errdefer pipe.deinit();
            if (pipe.simdWidth() != 32 or pipe.maxThreads() < min_threads) return error.Qwen4HcCascadeThreads;
            return pipe;
        }

        pub fn load(device: M.Device) !Self {
            const lib = try M.Library.fromSource(device, source(), M.CompileOptions.mlx());
            errdefer lib.deinit();
            const rr_down = try initPipe(device, lib, "qwen4_hc_cascade_rr_down", 256);
            errdefer rr_down.deinit();
            const rr_up = try initPipe(device, lib, "qwen4_hc_cascade_rr_up", 128);
            errdefer rr_up.deinit();
            const hop2_norm = try initPipe(device, lib, "qwen4_hc_cascade_hop2_norm", 256);
            errdefer hop2_norm.deinit();
            const hop2_u_qdown = try initPipe(device, lib, "qwen4_hc_cascade_hop2_u_qdown", 256);
            errdefer hop2_u_qdown.deinit();
            const hop2_qup = try initPipe(device, lib, "qwen4_hc_cascade_hop2_qup", 128);
            errdefer hop2_qup.deinit();
            const hop2_rdown = try initPipe(device, lib, "qwen4_hc_cascade_hop2_rdown", 256);
            errdefer hop2_rdown.deinit();
            const hop2_route = try initPipe(device, lib, "qwen4_hc_cascade_hop2_route", 32);
            errdefer hop2_route.deinit();
            const routed_mix_bf16 = try initPipe(device, lib, "qwen4_hc_cascade_routed_mix_bf16", 128);
            errdefer routed_mix_bf16.deinit();
            const routed_mix_f32 = try initPipe(device, lib, "qwen4_hc_cascade_routed_mix_f32", 128);
            errdefer routed_mix_f32.deinit();
            const hop2_exp_norm = try initPipe(device, lib, "qwen4_hc_cascade_hop2_exp_norm", 256);
            errdefer hop2_exp_norm.deinit();
            const hop2_odown = try initPipe(device, lib, "qwen4_hc_cascade_hop2_odown", 256);
            errdefer hop2_odown.deinit();
            const hop2_inject = try initPipe(device, lib, "qwen4_hc_cascade_hop2_inject", 128);
            errdefer hop2_inject.deinit();
            return .{
                .lib = lib,
                .rr_down = rr_down,
                .rr_up = rr_up,
                .hop2_norm = hop2_norm,
                .hop2_u_qdown = hop2_u_qdown,
                .hop2_qup = hop2_qup,
                .hop2_rdown = hop2_rdown,
                .hop2_route = hop2_route,
                .routed_mix_bf16 = routed_mix_bf16,
                .routed_mix_f32 = routed_mix_f32,
                .hop2_exp_norm = hop2_exp_norm,
                .hop2_odown = hop2_odown,
                .hop2_inject = hop2_inject,
            };
        }

        pub fn deinit(self: *Self) void {
            self.hop2_inject.deinit();
            self.hop2_odown.deinit();
            self.hop2_exp_norm.deinit();
            self.routed_mix_f32.deinit();
            self.routed_mix_bf16.deinit();
            self.hop2_route.deinit();
            self.hop2_rdown.deinit();
            self.hop2_qup.deinit();
            self.hop2_u_qdown.deinit();
            self.hop2_norm.deinit();
            self.rr_up.deinit();
            self.rr_down.deinit();
            self.lib.deinit();
            self.* = undefined;
        }

        fn checkView(v: View, need: usize) !void {
            if (v.len < need or v.offset > v.buffer.length() or need > v.buffer.length() - v.offset) {
                return error.Qwen4HcCascadeBuffer;
            }
        }

        fn checkRange(slab: M.Buffer, r: cascade_w.Range) !void {
            if (r.bytes == 0 or r.offset > slab.length() or r.bytes > slab.length() - r.offset) {
                return error.Qwen4HcCascadeBuffer;
            }
        }

        pub fn encodeRouterRefine(
            self: *const Self,
            enc: M.ComputeEncoder,
            adp: cascade_cfg.Adapter,
            rows: usize,
            slab: M.Buffer,
            layout: cascade_w.SlabLayout,
            refine_idx: usize,
            hc_norm: View,
            base_logits: View,
            phase_mask: View,
            mid: View,
            out_logits: View,
        ) !void {
            if (rows == 0 or refine_idx >= layout.refine_count) return error.Qwen4HcCascadeShape;
            const rr = layout.refiners[refine_idx];
            try checkRange(slab, rr.down_proj);
            try checkRange(slab, rr.up_proj);
            try checkView(hc_norm, rows * adp.streamDim() * 2);
            try checkView(base_logits, rows * adp.num_experts * 2);
            try checkView(phase_mask, rows * 4);
            try checkView(mid, rows * adp.router_refine_rank * 4);
            try checkView(out_logits, rows * adp.num_experts * 2);
            const params = makeParams(adp, rows, adp.router_refine_rank);

            enc.setPipeline(self.rr_down);
            enc.setBuffer(hc_norm.buffer, hc_norm.offset, 0);
            enc.setBuffer(slab, rr.down_proj.offset, 1);
            enc.setBuffer(phase_mask.buffer, phase_mask.offset, 2);
            enc.setBuffer(mid.buffer, mid.offset, 3);
            enc.setBytes(std.mem.asBytes(&params), 4);
            enc.dispatchGroups(M.Size.of(adp.router_refine_rank, rows, 1), M.Size.of(256, 1, 1));
            enc.barrier();

            enc.setPipeline(self.rr_up);
            enc.setBuffer(mid.buffer, mid.offset, 0);
            enc.setBuffer(slab, rr.up_proj.offset, 1);
            enc.setBuffer(base_logits.buffer, base_logits.offset, 2);
            enc.setBuffer(phase_mask.buffer, phase_mask.offset, 3);
            enc.setBuffer(out_logits.buffer, out_logits.offset, 4);
            enc.setBytes(std.mem.asBytes(&params), 5);
            enc.dispatchGroups(M.Size.of((adp.num_experts + 127) / 128, rows, 1), M.Size.of(128, 1, 1));
            enc.barrier();
        }

        pub fn encodeHop2Query(
            self: *const Self,
            enc: M.ComputeEncoder,
            adp: cascade_cfg.Adapter,
            rows: usize,
            slab: M.Buffer,
            layout: cascade_w.SlabLayout,
            hop2_idx: usize,
            h_post1: View,
            phase_mask: View,
            h_unit: View,
            u_t: View,
            q_mid: View,
            q_hop2: View,
        ) !void {
            if (rows == 0 or hop2_idx >= layout.hop2_count) return error.Qwen4HcCascadeShape;
            const h2 = layout.hop2s[hop2_idx];
            try checkRange(slab, h2.u_gate_w);
            try checkRange(slab, h2.u_gate_b);
            try checkRange(slab, h2.query_down);
            try checkRange(slab, h2.query_up);
            try checkView(h_post1, rows * adp.streamDim() * 2);
            try checkView(phase_mask, rows * 4);
            try checkView(h_unit, rows * adp.streamDim() * 4);
            try checkView(u_t, rows * 4);
            try checkView(q_mid, rows * adp.hop2_query_rank * 4);
            try checkView(q_hop2, rows * adp.hidden_size * 2);
            const params = makeParams(adp, rows, adp.hop2_query_rank);

            enc.setPipeline(self.hop2_norm);
            enc.setBuffer(h_post1.buffer, h_post1.offset, 0);
            enc.setBuffer(h_unit.buffer, h_unit.offset, 1);
            enc.setBytes(std.mem.asBytes(&params), 2);
            enc.dispatchGroups(M.Size.of(adp.hc_count, rows, 1), M.Size.of(256, 1, 1));
            enc.barrier();

            enc.setPipeline(self.hop2_u_qdown);
            enc.setBuffer(h_unit.buffer, h_unit.offset, 0);
            enc.setBuffer(slab, h2.u_gate_w.offset, 1);
            enc.setBuffer(slab, h2.u_gate_b.offset, 2);
            enc.setBuffer(slab, h2.query_down.offset, 3);
            enc.setBuffer(phase_mask.buffer, phase_mask.offset, 4);
            enc.setBuffer(u_t.buffer, u_t.offset, 5);
            enc.setBuffer(q_mid.buffer, q_mid.offset, 6);
            enc.setBytes(std.mem.asBytes(&params), 7);
            enc.dispatchGroups(M.Size.of(adp.hop2_query_rank + 1, rows, 1), M.Size.of(256, 1, 1));
            enc.barrier();

            enc.setPipeline(self.hop2_qup);
            enc.setBuffer(h_unit.buffer, h_unit.offset, 0);
            enc.setBuffer(q_mid.buffer, q_mid.offset, 1);
            enc.setBuffer(slab, h2.query_up.offset, 2);
            enc.setBuffer(q_hop2.buffer, q_hop2.offset, 3);
            enc.setBytes(std.mem.asBytes(&params), 4);
            enc.dispatchGroups(M.Size.of((adp.hidden_size + 127) / 128, rows, 1), M.Size.of(128, 1, 1));
            enc.barrier();
        }

        pub fn encodeHop2Route(
            self: *const Self,
            enc: M.ComputeEncoder,
            adp: cascade_cfg.Adapter,
            rows: usize,
            slab: M.Buffer,
            layout: cascade_w.SlabLayout,
            hop2_idx: usize,
            q_hop2: View,
            base_logits: View,
            r_mid: View,
            picks: View,
            weights: View,
        ) !void {
            if (rows == 0 or hop2_idx >= layout.hop2_count or adp.num_experts > max_experts or adp.top_k > max_top_k or adp.hop2_router_rank > max_router_rank) {
                return error.Qwen4HcCascadeShape;
            }
            const h2 = layout.hop2s[hop2_idx];
            try checkRange(slab, h2.router_delta_down);
            try checkRange(slab, h2.router_delta_up);
            try checkView(q_hop2, rows * adp.hidden_size * 2);
            try checkView(base_logits, rows * adp.num_experts * 2);
            try checkView(r_mid, rows * adp.hop2_router_rank * 4);
            try checkView(picks, rows * adp.top_k * 4);
            try checkView(weights, rows * adp.top_k * 2);
            const params = makeParams(adp, rows, adp.hop2_router_rank);

            enc.setPipeline(self.hop2_rdown);
            enc.setBuffer(q_hop2.buffer, q_hop2.offset, 0);
            enc.setBuffer(slab, h2.router_delta_down.offset, 1);
            enc.setBuffer(r_mid.buffer, r_mid.offset, 2);
            enc.setBytes(std.mem.asBytes(&params), 3);
            enc.dispatchGroups(M.Size.of(adp.hop2_router_rank, rows, 1), M.Size.of(256, 1, 1));
            enc.barrier();

            enc.setPipeline(self.hop2_route);
            enc.setBuffer(base_logits.buffer, base_logits.offset, 0);
            enc.setBuffer(r_mid.buffer, r_mid.offset, 1);
            enc.setBuffer(slab, h2.router_delta_up.offset, 2);
            enc.setBuffer(picks.buffer, picks.offset, 3);
            enc.setBuffer(weights.buffer, weights.offset, 4);
            enc.setBytes(std.mem.asBytes(&params), 5);
            enc.dispatchGroups(M.Size.of(rows, 1, 1), M.Size.of(32, 1, 1));
            enc.barrier();
        }

        pub fn encodeRoutedMix(
            self: *const Self,
            enc: M.ComputeEncoder,
            rows: usize,
            hidden_size: usize,
            top_k: usize,
            experts: View,
            weights: View,
            out: View,
            f32_experts: bool,
        ) !void {
            if (rows == 0 or hidden_size == 0 or top_k == 0) return error.Qwen4HcCascadeShape;
            const elem_bytes: usize = if (f32_experts) 4 else 2;
            try checkView(experts, rows * top_k * hidden_size * elem_bytes);
            try checkView(weights, rows * top_k * 2);
            try checkView(out, rows * hidden_size * 2);
            const params: Params = .{
                .rows = @intCast(rows),
                .hidden_size = @intCast(hidden_size),
                .hc_count = 0,
                .num_experts = 0,
                .top_k = @intCast(top_k),
                .rank = 0,
                .num_target_lanes = 0,
                .target_lanes = @splat(0),
                .max_logit_delta = 0,
                .eps = 0,
            };
            enc.setPipeline(if (f32_experts) self.routed_mix_f32 else self.routed_mix_bf16);
            enc.setBuffer(experts.buffer, experts.offset, 0);
            enc.setBuffer(weights.buffer, weights.offset, 1);
            enc.setBuffer(out.buffer, out.offset, 2);
            enc.setBytes(std.mem.asBytes(&params), 3);
            enc.dispatchGroups(M.Size.of((hidden_size + 127) / 128, rows, 1), M.Size.of(128, 1, 1));
            enc.barrier();
        }

        pub fn encodeHop2Inject(
            self: *const Self,
            enc: M.ComputeEncoder,
            adp: cascade_cfg.Adapter,
            rows: usize,
            slab: M.Buffer,
            layout: cascade_w.SlabLayout,
            hop2_idx: usize,
            exp_out: View,
            u_t: View,
            phase_mask: View,
            exp_unit: View,
            out_mid: View,
            h_inout: View,
        ) !void {
            if (rows == 0 or hop2_idx >= layout.hop2_count) return error.Qwen4HcCascadeShape;
            const h2 = layout.hop2s[hop2_idx];
            try checkRange(slab, h2.g_hop2_tanh);
            try checkRange(slab, h2.out_down);
            try checkRange(slab, h2.out_up);
            try checkView(exp_out, rows * adp.hidden_size * 2);
            try checkView(u_t, rows * 4);
            try checkView(phase_mask, rows * 4);
            try checkView(exp_unit, rows * adp.hidden_size * 4);
            try checkView(out_mid, rows * adp.hop2_out_rank * 4);
            try checkView(h_inout, rows * adp.streamDim() * 2);
            const params = makeParams(adp, rows, adp.hop2_out_rank);

            enc.setPipeline(self.hop2_exp_norm);
            enc.setBuffer(exp_out.buffer, exp_out.offset, 0);
            enc.setBuffer(phase_mask.buffer, phase_mask.offset, 1);
            enc.setBuffer(exp_unit.buffer, exp_unit.offset, 2);
            enc.setBytes(std.mem.asBytes(&params), 3);
            enc.dispatchGroups(M.Size.of(rows, 1, 1), M.Size.of(256, 1, 1));
            enc.barrier();

            enc.setPipeline(self.hop2_odown);
            enc.setBuffer(exp_unit.buffer, exp_unit.offset, 0);
            enc.setBuffer(slab, h2.out_down.offset, 1);
            enc.setBuffer(phase_mask.buffer, phase_mask.offset, 2);
            enc.setBuffer(out_mid.buffer, out_mid.offset, 3);
            enc.setBytes(std.mem.asBytes(&params), 4);
            enc.dispatchGroups(M.Size.of(adp.hop2_out_rank, rows, 1), M.Size.of(256, 1, 1));
            enc.barrier();

            enc.setPipeline(self.hop2_inject);
            enc.setBuffer(out_mid.buffer, out_mid.offset, 0);
            enc.setBuffer(slab, h2.out_up.offset, 1);
            enc.setBuffer(slab, h2.g_hop2_tanh.offset, 2);
            enc.setBuffer(u_t.buffer, u_t.offset, 3);
            enc.setBuffer(phase_mask.buffer, phase_mask.offset, 4);
            enc.setBuffer(h_inout.buffer, h_inout.offset, 5);
            enc.setBytes(std.mem.asBytes(&params), 6);
            enc.dispatchGroups(M.Size.of((adp.hidden_size + 127) / 128, adp.hop2_target_lanes_len, rows), M.Size.of(128, 1, 1));
            enc.barrier();
        }
    };
}
