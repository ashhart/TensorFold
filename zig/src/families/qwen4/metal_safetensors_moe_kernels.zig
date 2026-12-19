//! Qwen4 zero-copy safetensors MoE Metal kernel ABI, pipeline loader, and command encoder.
const std = @import("std");
const plan_mod = @import("metal_safetensors_moe_plan.zig");

pub const source: []const u8 = @embedFile("../../../kernels/metal/qwen4/safetensors_moe.metal") ++
    "\n" ++ @embedFile("../../../kernels/metal/qwen4/safetensors_moe_fp8.metal");

pub const plan_name = "q4_sf_plan";
pub const nvfp4_gu_decode_name = "q4_sf_nvfp4_gu_decode";
pub const nvfp4_down_decode_name = "q4_sf_nvfp4_down_decode";
pub const nvfp4_gu_prefill_name = "q4_sf_nvfp4_gu_prefill";
pub const nvfp4_down_prefill_name = "q4_sf_nvfp4_down_prefill";
pub const fp8_gu_decode_name = "q4_sf_fp8_gu_decode";
pub const fp8_down_decode_name = "q4_sf_fp8_down_decode";
pub const fp8_gu_prefill_name = "q4_sf_fp8_gu_prefill";
pub const fp8_down_prefill_name = "q4_sf_fp8_down_prefill";
pub const combine_name = "q4_sf_combine";

pub const pipe_names = [_][]const u8{
    plan_name,
    nvfp4_gu_decode_name,
    nvfp4_down_decode_name,
    nvfp4_gu_prefill_name,
    nvfp4_down_prefill_name,
    fp8_gu_decode_name,
    fp8_down_decode_name,
    fp8_gu_prefill_name,
    fp8_down_prefill_name,
    combine_name,
};

pub const plan_threads: u32 = 32;
pub const expert_threads: u32 = 128;
pub const combine_threads: u32 = 256;
pub const tg_memory_bytes: u32 = 0;
pub const max_top_k: u32 = 32;

pub const fault_expert_oob: u32 = 1 << 0;
pub const fault_dup_expert: u32 = 1 << 1;
pub const fault_nonfinite: u32 = 1 << 2;
pub const fault_bad_shape: u32 = 1 << 3;
pub const fault_plan_overflow: u32 = 1 << 4;

pub const scale_flag_gate_bf16: u32 = 1 << 0;
pub const scale_flag_up_bf16: u32 = 1 << 1;
pub const scale_flag_down_bf16: u32 = 1 << 2;

pub const DeviceTile = extern struct {
    expert_id: u32,
    bucket_begin: u32,
    pair_count: u32,
    tile_index_in_expert: u32,

    pub fn fromDispatchTile(t: plan_mod.DispatchTile) DeviceTile {
        return .{
            .expert_id = t.expert_id,
            .bucket_begin = t.bucket_begin,
            .pair_count = t.pair_count,
            .tile_index_in_expert = t.tile_index_in_expert,
        };
    }
};

pub const ExpertDesc = extern struct {
    gate_w: u64,
    gate_s: u64,
    up_w: u64,
    up_s: u64,
    down_w: u64,
    down_s: u64,
    gate_s2: f32,
    up_s2: f32,
    down_s2: f32,
    scale_flags: u32,
};

pub const PlanArgs = extern struct {
    num_tokens: u32,
    top_k: u32,
    num_experts: u32,
    tile_pairs: u32,
    max_tiles: u32,
    pad0: u32 = 0,
};

pub const ExpertArgs = extern struct {
    num_tokens: u32,
    top_k: u32,
    num_experts: u32,
    hidden: u32,
    moe_inter: u32,
    max_tiles: u32,
};

pub const CombineArgs = extern struct {
    num_tokens: u32,
    top_k: u32,
    num_experts: u32,
    hidden: u32,
    has_shared: u32,
    pad0: u32 = 0,
};

/// 16-byte aligned device scratch offsets extending PlanBufferLayout with plan_counts and fault status.
pub const ScratchLayout = struct {
    plan: plan_mod.PlanBufferLayout,
    plan_counts_off: usize,
    status_off: usize,
    total_bytes: usize,

    pub fn init(num_tokens: usize, top_k: usize, num_experts: usize) !ScratchLayout {
        const base = try plan_mod.planBufferLayout(num_tokens, top_k, num_experts);
        const counts_off = base.total_bytes;
        const status_off = try align16(try std.math.add(usize, counts_off, 2 * @sizeOf(u32)));
        const total = try align16(try std.math.add(usize, status_off, @sizeOf(u32)));
        return .{
            .plan = base,
            .plan_counts_off = counts_off,
            .status_off = status_off,
            .total_bytes = total,
        };
    }
};

fn align16(n: usize) !usize {
    const padded = try std.math.add(usize, n, 15);
    return padded & ~@as(usize, 15);
}

comptime {
    if (@sizeOf(DeviceTile) != 16) @compileError("DeviceTile ABI size mismatch");
    if (@sizeOf(DeviceTile) != @sizeOf(plan_mod.DispatchTile)) @compileError("DeviceTile/DispatchTile size mismatch");
    if (@sizeOf(ExpertDesc) != 64) @compileError("ExpertDesc ABI size mismatch");
    if (@offsetOf(ExpertDesc, "gate_s2") != 48) @compileError("ExpertDesc.gate_s2 offset mismatch");
    if (@offsetOf(ExpertDesc, "scale_flags") != 60) @compileError("ExpertDesc.scale_flags offset mismatch");
    if (@sizeOf(PlanArgs) != 24) @compileError("PlanArgs ABI size mismatch");
    if (@sizeOf(ExpertArgs) != 24) @compileError("ExpertArgs ABI size mismatch");
    if (@sizeOf(CombineArgs) != 24) @compileError("CombineArgs ABI size mismatch");
}

pub fn compileOptions(comptime M: type) M.CompileOptions {
    var opts = M.CompileOptions.mlx();
    if (comptime @hasField(M.CompileOptions, "math_functions")) {
        opts.math_functions = .precise;
    }
    return opts;
}

pub fn Kernels(comptime M: type) type {
    return struct {
        const Self = @This();
        pub const View = struct { buffer: M.Buffer, offset: usize = 0, len: usize };
        pub const LayerInputs = struct {
            x: View,
            picks: View,
            weights: View,
            act: View,
            pair_out: View,
            shared_out: View,
            shared_scales: View,
            out: View,
            has_shared: bool = false,
        };

        plan_pipe: M.Pipeline,
        nvfp4_gu_decode: M.Pipeline,
        nvfp4_down_decode: M.Pipeline,
        nvfp4_gu_prefill: M.Pipeline,
        nvfp4_down_prefill: M.Pipeline,
        fp8_gu_decode: M.Pipeline,
        fp8_down_decode: M.Pipeline,
        fp8_gu_prefill: M.Pipeline,
        fp8_down_prefill: M.Pipeline,
        combine: M.Pipeline,

        pub fn load(device: M.Device) !Self {
            if (comptime @hasDecl(M, "objc") and @hasDecl(M.objc, "Pool")) {
                const pool = M.objc.Pool.push();
                defer pool.pop();
                return loadInPool(device);
            }
            return loadInPool(device);
        }

        fn loadInPool(device: M.Device) !Self {
            const lib = try M.Library.fromSource(device, source, compileOptions(M));
            defer lib.deinit();
            const plan_pipe = try M.Pipeline.init(device, lib, plan_name, false);
            errdefer plan_pipe.deinit();
            const nvfp4_gu_decode = try M.Pipeline.init(device, lib, nvfp4_gu_decode_name, false);
            errdefer nvfp4_gu_decode.deinit();
            const nvfp4_down_decode = try M.Pipeline.init(device, lib, nvfp4_down_decode_name, false);
            errdefer nvfp4_down_decode.deinit();
            const nvfp4_gu_prefill = try M.Pipeline.init(device, lib, nvfp4_gu_prefill_name, false);
            errdefer nvfp4_gu_prefill.deinit();
            const nvfp4_down_prefill = try M.Pipeline.init(device, lib, nvfp4_down_prefill_name, false);
            errdefer nvfp4_down_prefill.deinit();
            const fp8_gu_decode = try M.Pipeline.init(device, lib, fp8_gu_decode_name, false);
            errdefer fp8_gu_decode.deinit();
            const fp8_down_decode = try M.Pipeline.init(device, lib, fp8_down_decode_name, false);
            errdefer fp8_down_decode.deinit();
            const fp8_gu_prefill = try M.Pipeline.init(device, lib, fp8_gu_prefill_name, false);
            errdefer fp8_gu_prefill.deinit();
            const fp8_down_prefill = try M.Pipeline.init(device, lib, fp8_down_prefill_name, false);
            errdefer fp8_down_prefill.deinit();
            const combine = try M.Pipeline.init(device, lib, combine_name, false);
            errdefer combine.deinit();
            if (plan_pipe.simdWidth() != 32 or plan_pipe.maxThreads() < plan_threads) return error.Qwen4MoeThreads;
            for ([_]M.Pipeline{
                nvfp4_gu_decode, nvfp4_down_decode, nvfp4_gu_prefill, nvfp4_down_prefill,
                fp8_gu_decode,   fp8_down_decode,   fp8_gu_prefill,   fp8_down_prefill,
            }) |p| {
                if (p.simdWidth() != 32 or p.maxThreads() < expert_threads) return error.Qwen4MoeThreads;
            }
            if (combine.simdWidth() != 32 or combine.maxThreads() < combine_threads) return error.Qwen4MoeThreads;
            return .{
                .plan_pipe = plan_pipe,
                .nvfp4_gu_decode = nvfp4_gu_decode,
                .nvfp4_down_decode = nvfp4_down_decode,
                .nvfp4_gu_prefill = nvfp4_gu_prefill,
                .nvfp4_down_prefill = nvfp4_down_prefill,
                .fp8_gu_decode = fp8_gu_decode,
                .fp8_down_decode = fp8_down_decode,
                .fp8_gu_prefill = fp8_gu_prefill,
                .fp8_down_prefill = fp8_down_prefill,
                .combine = combine,
            };
        }

        pub fn deinit(k: *Self) void {
            k.combine.deinit();
            k.fp8_down_prefill.deinit();
            k.fp8_gu_prefill.deinit();
            k.fp8_down_decode.deinit();
            k.fp8_gu_decode.deinit();
            k.nvfp4_down_prefill.deinit();
            k.nvfp4_gu_prefill.deinit();
            k.nvfp4_down_decode.deinit();
            k.nvfp4_gu_decode.deinit();
            k.plan_pipe.deinit();
            k.* = undefined;
        }

        fn size3(w: usize, h: usize, d: usize) M.Size {
            if (comptime @hasDecl(M.Size, "of")) return M.Size.of(w, h, d);
            return .{ .width = w, .height = h, .depth = d };
        }

        pub fn encodePlan(
            k: *const Self,
            enc: M.ComputeEncoder,
            layout: ScratchLayout,
            plan_buf: M.Buffer,
            picks: View,
            weights: View,
            num_tokens: u32,
            top_k: u32,
            num_experts: u32,
        ) void {
            const args: PlanArgs = .{
                .num_tokens = num_tokens,
                .top_k = top_k,
                .num_experts = num_experts,
                .tile_pairs = @intCast(layout.plan.tile_pairs),
                .max_tiles = @intCast(layout.plan.max_tiles),
            };
            enc.setPipeline(k.plan_pipe);
            enc.setBuffer(picks.buffer, picks.offset, 0);
            enc.setBuffer(weights.buffer, weights.offset, 1);
            enc.setBuffer(plan_buf, layout.plan.expert_offsets_off, 2);
            enc.setBuffer(plan_buf, layout.plan.bucket_tokens_off, 3);
            enc.setBuffer(plan_buf, layout.plan.bucket_pairs_off, 4);
            enc.setBuffer(plan_buf, layout.plan.bucket_weights_off, 5);
            enc.setBuffer(plan_buf, layout.plan.tiles_off, 6);
            enc.setBuffer(plan_buf, layout.plan.active_experts_off, 7);
            enc.setBuffer(plan_buf, layout.plan_counts_off, 8);
            enc.setBuffer(plan_buf, layout.status_off, 9);
            enc.setBytes(std.mem.asBytes(&args), 10);
            enc.dispatchGroups(size3(1, 1, 1), size3(plan_threads, 1, 1));
            enc.barrier();
        }

        pub fn encodeGateUp(
            k: *const Self,
            enc: M.ComputeEncoder,
            format: plan_mod.oracle.QuantFormat,
            layout: ScratchLayout,
            plan_buf: M.Buffer,
            desc_buf: M.Buffer,
            x: View,
            act: View,
            args: ExpertArgs,
        ) void {
            const pipe = switch (format) {
                .nvfp4_g16 => if (layout.plan.mode == .decode_1tok) k.nvfp4_gu_decode else k.nvfp4_gu_prefill,
                .fp8_block128 => if (layout.plan.mode == .decode_1tok) k.fp8_gu_decode else k.fp8_gu_prefill,
            };
            enc.setPipeline(pipe);
            enc.setBuffer(x.buffer, x.offset, 0);
            enc.setBuffer(desc_buf, 0, 1);
            enc.setBuffer(plan_buf, layout.plan.tiles_off, 2);
            enc.setBuffer(plan_buf, layout.plan.bucket_tokens_off, 3);
            enc.setBuffer(plan_buf, layout.plan.bucket_pairs_off, 4);
            enc.setBuffer(plan_buf, layout.plan_counts_off, 5);
            enc.setBuffer(act.buffer, act.offset, 6);
            enc.setBuffer(plan_buf, layout.status_off, 7);
            enc.setBytes(std.mem.asBytes(&args), 8);
            const gx = (@as(usize, args.moe_inter) + 3) / 4;
            enc.dispatchGroups(size3(gx, layout.plan.max_tiles, 1), size3(expert_threads, 1, 1));
            enc.barrier();
        }

        pub fn encodeDown(
            k: *const Self,
            enc: M.ComputeEncoder,
            format: plan_mod.oracle.QuantFormat,
            layout: ScratchLayout,
            plan_buf: M.Buffer,
            desc_buf: M.Buffer,
            act: View,
            pair_out: View,
            args: ExpertArgs,
        ) void {
            const pipe = switch (format) {
                .nvfp4_g16 => if (layout.plan.mode == .decode_1tok) k.nvfp4_down_decode else k.nvfp4_down_prefill,
                .fp8_block128 => if (layout.plan.mode == .decode_1tok) k.fp8_down_decode else k.fp8_down_prefill,
            };
            enc.setPipeline(pipe);
            enc.setBuffer(act.buffer, act.offset, 0);
            enc.setBuffer(desc_buf, 0, 1);
            enc.setBuffer(plan_buf, layout.plan.tiles_off, 2);
            enc.setBuffer(plan_buf, layout.plan.bucket_pairs_off, 3);
            enc.setBuffer(plan_buf, layout.plan_counts_off, 4);
            enc.setBuffer(pair_out.buffer, pair_out.offset, 5);
            enc.setBuffer(plan_buf, layout.status_off, 6);
            enc.setBytes(std.mem.asBytes(&args), 7);
            const gx = (@as(usize, args.hidden) + 3) / 4;
            enc.dispatchGroups(size3(gx, layout.plan.max_tiles, 1), size3(expert_threads, 1, 1));
            enc.barrier();
        }

        pub fn encodeCombine(
            k: *const Self,
            enc: M.ComputeEncoder,
            layout: ScratchLayout,
            plan_buf: M.Buffer,
            in: LayerInputs,
            args: CombineArgs,
        ) void {
            enc.setPipeline(k.combine);
            enc.setBuffer(in.pair_out.buffer, in.pair_out.offset, 0);
            enc.setBuffer(in.picks.buffer, in.picks.offset, 1);
            enc.setBuffer(in.weights.buffer, in.weights.offset, 2);
            enc.setBuffer(in.shared_out.buffer, in.shared_out.offset, 3);
            enc.setBuffer(in.shared_scales.buffer, in.shared_scales.offset, 4);
            enc.setBuffer(in.out.buffer, in.out.offset, 5);
            enc.setBuffer(plan_buf, layout.status_off, 6);
            enc.setBytes(std.mem.asBytes(&args), 7);
            const gx = (@as(usize, args.hidden) + combine_threads - 1) / combine_threads;
            enc.dispatchGroups(size3(gx, args.num_tokens, 1), size3(combine_threads, 1, 1));
            enc.barrier();
        }

        pub fn encodeLayer(
            k: *const Self,
            enc: M.ComputeEncoder,
            format: plan_mod.oracle.QuantFormat,
            layout: ScratchLayout,
            plan_buf: M.Buffer,
            desc_buf: M.Buffer,
            resident_buffers: []const M.Buffer,
            in: LayerInputs,
            num_tokens: u32,
            top_k: u32,
            num_experts: u32,
            hidden: u32,
            moe_inter: u32,
        ) void {
            if (comptime @hasDecl(M.ComputeEncoder, "useResource")) {
                for (resident_buffers) |buf| enc.useResource(buf, M.ResourceUsage.read);
            }
            k.encodePlan(enc, layout, plan_buf, in.picks, in.weights, num_tokens, top_k, num_experts);
            const exp_args: ExpertArgs = .{
                .num_tokens = num_tokens,
                .top_k = top_k,
                .num_experts = num_experts,
                .hidden = hidden,
                .moe_inter = moe_inter,
                .max_tiles = @intCast(layout.plan.max_tiles),
            };
            k.encodeGateUp(enc, format, layout, plan_buf, desc_buf, in.x, in.act, exp_args);
            k.encodeDown(enc, format, layout, plan_buf, desc_buf, in.act, in.pair_out, exp_args);
            k.encodeCombine(enc, layout, plan_buf, in, .{
                .num_tokens = num_tokens,
                .top_k = top_k,
                .num_experts = num_experts,
                .hidden = hidden,
                .has_shared = @intFromBool(in.has_shared),
            });
        }
    };
}
