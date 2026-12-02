// Bare-metal Vulkan single-command-buffer transformer forward pass and generation engine.
const std = @import("std");
const gpu = @import("gpu.zig");
const vk = @import("vk.zig");
const os = @import("os.zig");
const spv = @import("spv.zig");
const cfg_mod = @import("config.zig");
const w_mod = @import("weights.zig");
const gguf = @import("gguf.zig");
const kmath = @import("kernels_math.zig");
const kops = @import("kernels_ops.zig");
const kmoe = @import("kernels_moe.zig");
const kpack = @import("kernels_pack.zig");
const kprefill = @import("kernels_inkling2_prefill.zig");
const tfq5 = @import("tfq5.zig");
const ktfq5 = @import("kernels_tfq5.zig");
const kergo = @import("kernels_ergo.zig");
const ergo = @import("ergo.zig");
const samp_mod = @import("sampler.zig");

const ModelConfig = cfg_mod.ModelConfig;
const ModelWeights = w_mod.ModelWeights;
const LinearWeight = w_mod.LinearWeight;
const NormWeight = w_mod.NormWeight;
const StackedExpertWeight = w_mod.StackedExpertWeight;
const MoeWeights = w_mod.MoeWeights;
const Buffer = gpu.Buffer;
const BufferRef = gpu.BufferRef;
const Pipeline = gpu.Pipeline;
const ceilDiv = kops.ceilDiv;

pub const max_tap_layers: usize = 8;

pub const Options = struct {
    max_context: u32 = 8192,
    max_prefill_chunk: u32 = 256,
    force_simd: bool = false,
    force_zero_copy: bool = false,
    no_pack: bool = false,
    tap_layers: []const u32 = &.{},
};

pub const GenOptions = struct {
    max_tokens: u32 = 256,
    sampling: samp_mod.SamplingParams = .{},
    stop_on_eos: bool = true,
};

pub const GenStats = struct {
    prompt_tokens: u32 = 0,
    completion_tokens: u32 = 0,
    rounds: u32 = 0,
    drafts_accepted: u32 = 0,
    drafts_proposed: u32 = 0,
    cached_tokens: u32 = 0,
    prefill_ms: f64 = 0.0,
    decode_ms: f64 = 0.0,
    total_ms: f64 = 0.0,
    tok_per_sec: f64 = 0.0,
};

pub const TokenCallback = ?*const fn (user_data: ?*anyopaque, token_id: u32) bool;
pub const TapChunkCallback = ?*const fn (user_data: ?*anyopaque, tap_refs: []const BufferRef, rows: u32) anyerror!void;

fn gsIndex(gs: u16) ?usize {
    return switch (gs) {
        32 => 0,
        64 => 1,
        128 => 2,
        else => null,
    };
}

fn gsFromIndex(idx: usize) u32 {
    return switch (idx) {
        0 => 32,
        1 => 64,
        else => 128,
    };
}

fn tfq3BitIndex(bits: u8) ?usize {
    return switch (bits) {
        3 => 0,
        4 => 1,
        5 => 2,
        else => null,
    };
}

pub fn useM16V4(env_raw: ?[]const u8, has_pipe: bool) bool {
    if (!has_pipe) return false;
    if (env_raw) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (std.mem.eql(u8, trimmed, "0")) return false;
    }
    return true;
}

pub fn useDense128V4(env_raw: ?[]const u8, has_pipe: bool) bool {
    if (!has_pipe) return false;
    if (env_raw) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (std.mem.eql(u8, trimmed, "0")) return false;
    }
    return true;
}

pub const Qk4DispatchTier = enum {
    gemv,
    wmma_m16_v4,
    wmma_m16,
    wmma_m64,
    wmma_128x64_v4,
    gemm_m8,
    gemv_loop,
};

pub const Qk4DispatchCaps = struct {
    has_x_f16: bool = false,
    has_m16: bool = false,
    has_m16_v4: bool = false,
    has_m64: bool = false,
    has_128x64_v4: bool = false,
    has_m8: bool = false,
    use_m16_v4: bool = false,
    use_dense128_v4: bool = false,
};

pub fn selectQk4DispatchTier(rows: u32, caps: Qk4DispatchCaps) Qk4DispatchTier {
    if (rows <= 1) return .gemv;
    if (caps.has_x_f16) {
        if (rows >= 128 and caps.use_dense128_v4 and caps.has_128x64_v4) {
            return .wmma_128x64_v4;
        }
        if (rows < 48) {
            if (caps.use_m16_v4 and caps.has_m16_v4) return .wmma_m16_v4;
            if (caps.has_m16) return .wmma_m16;
        }
        if (rows > 16 and caps.has_m64) return .wmma_m64;
        if (caps.use_m16_v4 and caps.has_m16_v4) return .wmma_m16_v4;
        if (caps.has_m16) return .wmma_m16;
    }
    if (caps.has_m8) return .gemm_m8;
    return .gemv_loop;
}

// Splice F32 vision embeddings into h_buf rows where splice_idx[r] >= 0.
pub fn buildSpliceEmbeddingsF32(a: std.mem.Allocator) ![]u32 {
    var b = spv.Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const h_addr = b.loadSlot(0);
    const vis_addr = b.loadSlot(1);
    const idx_addr = b.loadSlot(2);
    const hidden = b.loadSlotU32Lo(3);
    const rows = b.loadSlotU32Hi(3);

    const d = b.globalIdX();
    const r = b.workgroupIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(d, hidden), b.uGe(r, rows)));
    b.ret();
    b.ifEnd(oob);

    const vidx = b.loadU32(b.addrU32(idx_addr, r));
    const is_vis = b.ifBegin(b.uLt(vidx, b.constU32(0x80000000)));
    const val = b.loadF32(b.addr2D(vis_addr, vidx, hidden, d, 2));
    b.storeF32(b.addr2D(h_addr, r, hidden, d, 2), val);
    b.ifEnd(is_vis);

    return try b.finish();
}

const Pipelines = struct {
    ctx: *gpu.Context,
    embed: Pipeline,
    gemv_f16: ?Pipeline = null,
    gemv_bf16: ?Pipeline = null,
    gemv_q4: [3][2]?Pipeline = .{ .{ null, null }, .{ null, null }, .{ null, null } },
    gemv_q8: [3][2]?Pipeline = .{ .{ null, null }, .{ null, null }, .{ null, null } },
    gemm_q4: [3][2]?Pipeline = .{ .{ null, null }, .{ null, null }, .{ null, null } },
    gemm_wmma_q4: [3][2]?Pipeline = .{ .{ null, null }, .{ null, null }, .{ null, null } },
    gemm_wmma_q8: [3][2]?Pipeline = .{ .{ null, null }, .{ null, null }, .{ null, null } },
    gemv_qk4: ?Pipeline = null,
    gemm_qk4_m8: ?Pipeline = null,
    gemm_wmma_qk4_m16: ?Pipeline = null,
    gemm_wmma_qk4_m16_v4: ?Pipeline = null,
    splitk_reduce: ?Pipeline = null,
    gemm_wmma_qk4: ?Pipeline = null,
    gemm_wmma_128x64_qk4_256_k64_v4: ?Pipeline = null,
    fwht128: ?Pipeline = null,
    gemv_tfq3: [3]?Pipeline = .{ null, null, null },
    tfq5_gemv: ?Pipeline = null,
    ergo_pipes: ?ergo.ErgoPipelines = null,
    gemm_wmma_f16_nt: ?Pipeline = null,
    gemm_wmma_bf16: ?Pipeline = null,
    gemm_simd_f16: ?Pipeline = null,
    rms_norm: [3]?Pipeline = .{ null, null, null },
    add_rms_norm: [3]?Pipeline = .{ null, null, null },
    rope_kv_write: ?Pipeline = null,
    gqa_decode_attn: ?Pipeline = null,
    gqa_prefill_attn: ?Pipeline = null,
    mlp_act: Pipeline,
    residual_add: ?Pipeline = null,
    bias_add: ?Pipeline = null,
    gdn_conv1d_silu: ?Pipeline = null,
    gdn_recurrence: ?Pipeline = null,
    gdn_norm_gate: ?Pipeline = null,
    moe_router_topk: ?Pipeline = null,
    moe_gemv_qk4: ?Pipeline = null,
    moe_gemv_q4: [3][2]?Pipeline = .{ .{ null, null }, .{ null, null }, .{ null, null } },
    moe_gemv_bf16: ?Pipeline = null,
    moe_act_mul: ?Pipeline = null,
    moe_weighted_combine: ?Pipeline = null,
    mamba2_conv_silu: ?Pipeline = null,
    mamba2_scan_norm: ?Pipeline = null,
    short_conv_step: ?Pipeline = null,
    mla_q_rope: ?Pipeline = null,
    mla_kv_prep: ?Pipeline = null,
    mla_kv_scatter: ?Pipeline = null,
    mla_decode_attn: ?Pipeline = null,
    copy_f32: ?Pipeline = null,
    splice_embs_f32: ?Pipeline = null,
    argmax_f32: Pipeline,
    f32_to_f16: ?Pipeline = null,
    logit_softcap: ?Pipeline = null,

    fn compile(a: std.mem.Allocator, ctx: *gpu.Context, c: ModelConfig, w: *const ModelWeights, force_simd: bool, want_taps: bool) !Pipelines {
        var need_f16 = false;
        var need_bf16 = false;
        var need_qk4 = false;
        var need_tfq3: [3]bool = .{ false, false, false };
        var need_tfq5 = false;
        var need_q4: [3][2]bool = .{ .{ false, false }, .{ false, false }, .{ false, false } };
        var need_q8: [3][2]bool = .{ .{ false, false }, .{ false, false }, .{ false, false } };
        var need_norm: [3]bool = .{ false, false, false };
        var need_bias = false;
        var need_moe = false;
        var need_moe_qk4 = false;
        var need_moe_bf16 = false;
        var need_moe_q4: [3][2]bool = .{ .{ false, false }, .{ false, false }, .{ false, false } };
        var has_full = false;
        var has_linear = false;
        var has_mamba = false;
        var has_short_conv = false;
        var has_mla = false;

        const markLinear = struct {
            fn mark(lw: LinearWeight, nf16: *bool, nbf16: *bool, nqk4: *bool, ntfq3: *[3]bool, ntfq5: *bool, nq4: *[3][2]bool, nq8: *[3][2]bool) void {
                switch (lw.kind) {
                    .f16 => nf16.* = true,
                    .bf16 => nbf16.* = true,
                    .qk4 => nqk4.* = true,
                    .tfq3 => {
                        if (tfq3BitIndex(lw.bits)) |ti| ntfq3[ti] = true;
                    },
                    .tfq5 => ntfq5.* = true,
                    .q4 => {
                        if (gsIndex(lw.group_size)) |gi| nq4[gi][if (lw.scale_is_bf16) 1 else 0] = true;
                    },
                    .q8 => {
                        if (gsIndex(lw.group_size)) |gi| nq8[gi][if (lw.scale_is_bf16) 1 else 0] = true;
                    },
                }
            }
        }.mark;

        const markExpert = struct {
            fn mark(ew: StackedExpertWeight, nqk4: *bool, nbf16: *bool, nq4: *[3][2]bool, ntfq5: *bool) void {
                switch (ew.storage) {
                    .qk4 => nqk4.* = true,
                    .bf16 => nbf16.* = true,
                    .tfq5 => ntfq5.* = true,
                    .q4 => {
                        if (gsIndex(ew.group_size)) |gi| nq4[gi][if (ew.scale_is_bf16) 1 else 0] = true;
                    },
                }
            }
        }.mark;

        markLinear(w.lm_head, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
        need_norm[@backingInt(w.final_norm.dtype)] = true;

        for (w.layers, 0..) |lw, li| {
            need_norm[@backingInt(lw.input_norm.dtype)] = true;
            need_norm[@backingInt(lw.post_attn_norm.dtype)] = true;
            if (lw.pre_ff_norm) |n| need_norm[@backingInt(n.dtype)] = true;
            if (lw.post_ff_norm) |n| need_norm[@backingInt(n.dtype)] = true;

            switch (lw.kind) {
                .full => {
                    if (c.arch == .ergo) {
                        has_full = true;
                        const elw = w.ergo_layers[li];
                        markLinear(elw.wqkv, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                        markLinear(elw.wo, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                    } else if (c.use_mla) {
                        has_mla = true;
                        const ml = lw.mla;
                        if (ml.has_q_lora) {
                            markLinear(ml.q_a_proj, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                            markLinear(ml.q_b_proj, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                            need_norm[@backingInt(ml.q_a_norm.dtype)] = true;
                            if (ml.q_a_bias != null) need_bias = true;
                        } else {
                            markLinear(ml.q_proj, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                        }
                        markLinear(ml.kv_a_proj, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                        markLinear(ml.kv_b_proj, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                        markLinear(ml.o_proj, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                    } else {
                        has_full = true;
                        markLinear(lw.full.q_proj, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                        markLinear(lw.full.k_proj, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                        if (lw.full.v_proj) |vp| markLinear(vp, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                        markLinear(lw.full.o_proj, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                        if (lw.full.q_bias != null or lw.full.k_bias != null or lw.full.v_bias != null) need_bias = true;
                    }
                },
                .linear => {
                    has_linear = true;
                    markLinear(lw.linear.in_proj_qkv, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                    markLinear(lw.linear.in_proj_z, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                    markLinear(lw.linear.in_proj_a, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                    markLinear(lw.linear.in_proj_b, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                    markLinear(lw.linear.out_proj, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                },
                .mamba => {
                    has_mamba = true;
                    markLinear(lw.mamba.in_proj, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                    markLinear(lw.mamba.out_proj, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                },
                .short_conv => {
                    has_short_conv = true;
                    markLinear(lw.short_conv.in_proj, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                    markLinear(lw.short_conv.out_proj, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                    if (lw.short_conv.out_bias != null) need_bias = true;
                },
                .moe => {},
            }

            if (lw.is_moe or lw.kind == .moe) {
                need_moe = true;
                const mw = lw.moe;
                markLinear(mw.gate_proj, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                markExpert(mw.fc1_or_gate, &need_moe_qk4, &need_moe_bf16, &need_moe_q4, &need_tfq5);
                if (mw.up) |up_e| markExpert(up_e, &need_moe_qk4, &need_moe_bf16, &need_moe_q4, &need_tfq5);
                markExpert(mw.down, &need_moe_qk4, &need_moe_bf16, &need_moe_q4, &need_tfq5);
                if (mw.shared_gate) |sg| markLinear(sg, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                if (mw.shared_up) |su| markLinear(su, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                if (mw.shared_down) |sd| markLinear(sd, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                if (mw.shared_gate_vec) |sgv| markLinear(sgv, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
            } else if (c.arch != .nemotron_h) {
                if (lw.gate_up_proj) |gup| markLinear(gup, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                if (lw.gate_proj) |gp| markLinear(gp, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                if (lw.up_proj) |up| markLinear(up, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                markLinear(lw.down_proj, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
            }
        }

        const embed_spv = try kops.buildEmbedLookup(a, w.embed.mode);
        defer a.free(embed_spv);
        const embed_pipe = try ctx.createPipeline(embed_spv, "embed_lookup", false);
        errdefer ctx.destroyPipeline(embed_pipe);

        const mlp_spv = if (c.use_geglu) try kops.buildGeGlu(a) else try kops.buildSwiGlu(a);
        defer a.free(mlp_spv);
        const mlp_pipe = try ctx.createPipeline(mlp_spv, if (c.use_geglu) "geglu" else "swiglu", false);
        errdefer ctx.destroyPipeline(mlp_pipe);

        const argmax_spv = try kops.buildArgmaxF32(a);
        defer a.free(argmax_spv);
        const argmax_pipe = try ctx.createPipeline(argmax_spv, "argmax_f32", false);
        errdefer ctx.destroyPipeline(argmax_pipe);

        var p = Pipelines{
            .ctx = ctx,
            .embed = embed_pipe,
            .mlp_act = mlp_pipe,
            .argmax_f32 = argmax_pipe,
        };
        errdefer p.deinit();

        const use_wmma = ctx.caps.has_wmma_fp16_f32 and !force_simd;
        var any_wmma_q4 = false;
        for (0..3) |gi| {
            for (0..2) |bi| {
                if (need_q4[gi][bi]) {
                    const gs = gsFromIndex(gi);
                    const is_bf = (bi == 1);

                    const gv_spv = try kmath.buildGemvQ4(a, gs, is_bf);
                    defer a.free(gv_spv);
                    p.gemv_q4[gi][bi] = try ctx.createPipeline(gv_spv, "gemv_q4", true);

                    const gm_spv = try kmath.buildGemmQ4(a, gs, is_bf);
                    defer a.free(gm_spv);
                    p.gemm_q4[gi][bi] = try ctx.createPipeline(gm_spv, "gemm_q4", true);

                    if (use_wmma) {
                        const wq_spv = try kmath.buildGemmWmmaQ4(a, gs, is_bf);
                        defer a.free(wq_spv);
                        p.gemm_wmma_q4[gi][bi] = ctx.createPipeline(wq_spv, "gemm_wmma_q4", true) catch null;
                        if (p.gemm_wmma_q4[gi][bi] != null) any_wmma_q4 = true;
                    }
                }
                if (need_q8[gi][bi]) {
                    const gs = gsFromIndex(gi);
                    const is_bf = (bi == 1);
                    const gv8_spv = try kmath.buildGemvQ8(a, gs, is_bf);
                    defer a.free(gv8_spv);
                    p.gemv_q8[gi][bi] = try ctx.createPipeline(gv8_spv, "gemv_q8", true);

                    if (use_wmma) {
                        const wq8_spv = try kmath.buildGemmWmmaQ8(a, gs, is_bf);
                        defer a.free(wq8_spv);
                        p.gemm_wmma_q8[gi][bi] = ctx.createPipeline(wq8_spv, "gemm_wmma_q8", true) catch null;
                        if (p.gemm_wmma_q8[gi][bi] != null) any_wmma_q4 = true;
                    }
                }
            }
        }

        if (need_qk4) {
            const qk4_spv = try kpack.buildGemvQk4(a);
            defer a.free(qk4_spv);
            p.gemv_qk4 = try ctx.createPipeline(qk4_spv, "gemv_qk4", true);

            const qk4_m8_spv = try kpack.buildGemmQk4M8(a);
            defer a.free(qk4_m8_spv);
            p.gemm_qk4_m8 = try ctx.createPipeline(qk4_m8_spv, "gemm_qk4_m8", true);

            if (use_wmma) {
                const wqk4_m16_spv = try kpack.buildGemmWmmaQk4M16(a);
                defer a.free(wqk4_m16_spv);
                p.gemm_wmma_qk4_m16 = ctx.createPipeline(wqk4_m16_spv, "gemm_wmma_qk4_m16", true) catch null;

                const wqk4_m16_v4_spv = try kpack.buildGemmWmmaQk4M16V4(a);
                defer a.free(wqk4_m16_v4_spv);
                p.gemm_wmma_qk4_m16_v4 = ctx.createPipeline(wqk4_m16_v4_spv, "gemm_wmma_qk4_m16_v4", true) catch null;

                if (p.gemm_wmma_qk4_m16 != null or p.gemm_wmma_qk4_m16_v4 != null) {
                    const skr_spv = try kpack.buildSplitKReduce(a);
                    defer a.free(skr_spv);
                    p.splitk_reduce = try ctx.createPipeline(skr_spv, "splitk_reduce", false);
                }

                const wqk4_spv = try kpack.buildGemmWmmaQk4(a);
                defer a.free(wqk4_spv);
                p.gemm_wmma_qk4 = ctx.createPipeline(wqk4_spv, "gemm_wmma_qk4", true) catch null;

                const wqk4_128_v4_spv = try kprefill.buildInk2GemmWmma128x64Qk4_256K64V4(a);
                defer a.free(wqk4_128_v4_spv);
                p.gemm_wmma_128x64_qk4_256_k64_v4 = ctx.createPipeline(wqk4_128_v4_spv, "gemm_wmma_128x64_k64_v4", true) catch null;
            }
        }

        if (need_tfq3[0] or need_tfq3[1] or need_tfq3[2]) {
            const fw_spv = try kmath.buildFwht128(a);
            defer a.free(fw_spv);
            p.fwht128 = try ctx.createPipeline(fw_spv, "fwht128", false);
            if (need_tfq3[0]) {
                const t3 = try kmath.buildGemvTfq3(a);
                defer a.free(t3);
                p.gemv_tfq3[0] = try ctx.createPipeline(t3, "gemv_tfq3_3b", true);
            }
            if (need_tfq3[1]) {
                const t4 = try kpack.buildGemvTfq3Bits(a, 4);
                defer a.free(t4);
                p.gemv_tfq3[1] = try ctx.createPipeline(t4, "gemv_tfq3_4b", true);
            }
            if (need_tfq3[2]) {
                const t5 = try kpack.buildGemvTfq3Bits(a, 5);
                defer a.free(t5);
                p.gemv_tfq3[2] = try ctx.createPipeline(t5, "gemv_tfq3_5b", true);
            }
        }

        if (c.arch == .ergo) {
            p.ergo_pipes = try ergo.ErgoPipelines.compile(a, ctx, need_tfq5);
        } else if (need_tfq5) {
            const t5_spv = try ktfq5.spvTfq5Gemv(a);
            defer a.free(t5_spv);
            p.tfq5_gemv = try ctx.createPipeline(t5_spv, "tfq5_gemv", false);
        }

        if (need_f16) {
            const spv16 = try kmath.buildGemvF16(a);
            defer a.free(spv16);
            p.gemv_f16 = try ctx.createPipeline(spv16, "gemv_f16", true);

            const simd_spv = try kmath.buildGemmSimdF16(a);
            defer a.free(simd_spv);
            p.gemm_simd_f16 = try ctx.createPipeline(simd_spv, "gemm_simd_f16", false);

            if (use_wmma) {
                const db_spv = try kpack.buildGemmWmmaF16DoubleBuf(a);
                defer a.free(db_spv);
                p.gemm_wmma_f16_nt = ctx.createPipeline(db_spv, "gemm_wmma_f16_db", true) catch blk: {
                    const nt_spv = try kmath.buildGemmWmmaF16NT(a);
                    defer a.free(nt_spv);
                    break :blk ctx.createPipeline(nt_spv, "gemm_wmma_f16_nt", true) catch null;
                };
            }
        }
        if (need_bf16) {
            const spvbf = try kmath.buildGemvBf16(a);
            defer a.free(spvbf);
            p.gemv_bf16 = try ctx.createPipeline(spvbf, "gemv_bf16", true);

            if (use_wmma) {
                const wbf_spv = try kmath.buildGemmWmmaBf16(a);
                defer a.free(wbf_spv);
                p.gemm_wmma_bf16 = ctx.createPipeline(wbf_spv, "gemm_wmma_bf16", true) catch null;
            }
        }
        if (need_f16 or any_wmma_q4 or p.gemm_wmma_qk4 != null or p.gemm_wmma_qk4_m16 != null or p.gemm_wmma_qk4_m16_v4 != null or p.gemm_wmma_128x64_qk4_256_k64_v4 != null or p.gemm_wmma_bf16 != null) {
            const f2h_spv = try kops.buildF32ToF16(a);
            defer a.free(f2h_spv);
            p.f32_to_f16 = try ctx.createPipeline(f2h_spv, "f32_to_f16", false);
        }

        inline for (0..3) |di| {
            if (need_norm[di]) {
                const dt: kops.WeightDType = @fromBackingInt(@intCast(di));
                const r_spv = try kops.buildRmsNorm(a, dt);
                defer a.free(r_spv);
                p.rms_norm[di] = try ctx.createPipeline(r_spv, "rms_norm", false);

                const ar_spv = try kops.buildAddRmsNorm(a, dt);
                defer a.free(ar_spv);
                p.add_rms_norm[di] = try ctx.createPipeline(ar_spv, "add_rms_norm", false);
            }
        }

        if (has_full) {
            const rk_spv = try kops.buildRopeKvWrite(a);
            defer a.free(rk_spv);
            p.rope_kv_write = try ctx.createPipeline(rk_spv, "rope_kv_write", false);

            const gd_spv = try kops.buildGqaDecodeAttn(a);
            defer a.free(gd_spv);
            p.gqa_decode_attn = try ctx.createPipeline(gd_spv, "gqa_decode_attn", true);

            const gp_spv = try kops.buildGqaPrefillAttn(a);
            defer a.free(gp_spv);
            p.gqa_prefill_attn = try ctx.createPipeline(gp_spv, "gqa_prefill_attn", true);
        }

        if (has_linear) {
            const c_spv = try kops.buildGdnConv1dSilu(a);
            defer a.free(c_spv);
            p.gdn_conv1d_silu = try ctx.createPipeline(c_spv, "gdn_conv1d_silu", false);

            const r_spv = try kops.buildGdnRecurrence(a);
            defer a.free(r_spv);
            p.gdn_recurrence = try ctx.createPipeline(r_spv, "gdn_recurrence", true);

            const n_spv = try kops.buildGdnNormGate(a);
            defer a.free(n_spv);
            p.gdn_norm_gate = try ctx.createPipeline(n_spv, "gdn_norm_gate", true);
        }

        if (has_mamba) {
            const mc_spv = try kmoe.buildMamba2ConvSilu(a);
            defer a.free(mc_spv);
            p.mamba2_conv_silu = try ctx.createPipeline(mc_spv, "mamba2_conv_silu", false);

            const ms_spv = try kmoe.buildMamba2ScanNorm(a);
            defer a.free(ms_spv);
            p.mamba2_scan_norm = try ctx.createPipeline(ms_spv, "mamba2_scan_norm", true);
        }

        if (has_short_conv) {
            const sc_spv = try kmoe.buildShortConvStep(a);
            defer a.free(sc_spv);
            p.short_conv_step = try ctx.createPipeline(sc_spv, "short_conv_step", false);
        }

        if (has_mla) {
            const qr_spv = try kmoe.buildMlaQRope(a);
            defer a.free(qr_spv);
            p.mla_q_rope = try ctx.createPipeline(qr_spv, "mla_q_rope", false);

            const kp_spv = try kmoe.buildMlaKvPrep(a);
            defer a.free(kp_spv);
            p.mla_kv_prep = try ctx.createPipeline(kp_spv, "mla_kv_prep", false);

            const ks_spv = try kmoe.buildMlaKvScatter(a);
            defer a.free(ks_spv);
            p.mla_kv_scatter = try ctx.createPipeline(ks_spv, "mla_kv_scatter", false);

            const ma_spv = try kmoe.buildMlaDecodeAttn(a);
            defer a.free(ma_spv);
            p.mla_decode_attn = try ctx.createPipeline(ma_spv, "mla_decode_attn", true);
        }

        if (need_moe) {
            const rt_spv = try kmoe.buildMoeRouterTopK(a);
            defer a.free(rt_spv);
            p.moe_router_topk = try ctx.createPipeline(rt_spv, "moe_router_topk", false);

            const am_spv = try kmoe.buildMoeActMul(a);
            defer a.free(am_spv);
            p.moe_act_mul = try ctx.createPipeline(am_spv, "moe_act_mul", false);

            const wc_spv = try kmoe.buildMoeWeightedCombine(a);
            defer a.free(wc_spv);
            p.moe_weighted_combine = try ctx.createPipeline(wc_spv, "moe_weighted_combine", false);

            if (need_moe_qk4) {
                const mqk = try kmoe.buildMoeGemvQk4(a);
                defer a.free(mqk);
                p.moe_gemv_qk4 = try ctx.createPipeline(mqk, "moe_gemv_qk4", true);
            }
            if (need_moe_bf16) {
                const mbf = try kmoe.buildMoeGemvBf16(a);
                defer a.free(mbf);
                p.moe_gemv_bf16 = try ctx.createPipeline(mbf, "moe_gemv_bf16", true);
            }
            for (0..3) |gi| {
                for (0..2) |bi| {
                    if (need_moe_q4[gi][bi]) {
                        const mq4 = try kmoe.buildMoeGemvQ4(a, gsFromIndex(gi), bi == 1);
                        defer a.free(mq4);
                        p.moe_gemv_q4[gi][bi] = try ctx.createPipeline(mq4, "moe_gemv_q4", true);
                    }
                }
            }
        }

        if (want_taps) {
            const cp_spv = try kpack.buildCastToF32(a, 2);
            defer a.free(cp_spv);
            p.copy_f32 = try ctx.createPipeline(cp_spv, "copy_f32", false);
        }

        if (need_bias) {
            const b_spv = try kops.buildBiasAdd(a);
            defer a.free(b_spv);
            p.bias_add = try ctx.createPipeline(b_spv, "bias_add", false);
        }

        if (c.final_logit_softcap > 0.0) {
            const sc_spv = try kops.buildLogitSoftcap(a);
            defer a.free(sc_spv);
            p.logit_softcap = try ctx.createPipeline(sc_spv, "logit_softcap", false);
        }

        return p;
    }

    fn deinit(self: *Pipelines) void {
        self.ctx.destroyPipeline(self.embed);
        self.ctx.destroyPipeline(self.mlp_act);
        self.ctx.destroyPipeline(self.argmax_f32);
        if (self.gemv_f16) |x| self.ctx.destroyPipeline(x);
        if (self.gemv_bf16) |x| self.ctx.destroyPipeline(x);
        for (0..3) |gi| {
            for (0..2) |bi| {
                if (self.gemv_q4[gi][bi]) |x| self.ctx.destroyPipeline(x);
                if (self.gemv_q8[gi][bi]) |x| self.ctx.destroyPipeline(x);
                if (self.gemm_q4[gi][bi]) |x| self.ctx.destroyPipeline(x);
                if (self.gemm_wmma_q4[gi][bi]) |x| self.ctx.destroyPipeline(x);
                if (self.gemm_wmma_q8[gi][bi]) |x| self.ctx.destroyPipeline(x);
                if (self.moe_gemv_q4[gi][bi]) |x| self.ctx.destroyPipeline(x);
            }
        }
        if (self.gemv_qk4) |x| self.ctx.destroyPipeline(x);
        if (self.gemm_qk4_m8) |x| self.ctx.destroyPipeline(x);
        if (self.gemm_wmma_qk4_m16) |x| self.ctx.destroyPipeline(x);
        if (self.gemm_wmma_qk4_m16_v4) |x| self.ctx.destroyPipeline(x);
        if (self.splitk_reduce) |x| self.ctx.destroyPipeline(x);
        if (self.gemm_wmma_qk4) |x| self.ctx.destroyPipeline(x);
        if (self.gemm_wmma_128x64_qk4_256_k64_v4) |x| self.ctx.destroyPipeline(x);
        if (self.fwht128) |x| self.ctx.destroyPipeline(x);
        for (self.gemv_tfq3) |opt| if (opt) |x| self.ctx.destroyPipeline(x);
        if (self.tfq5_gemv) |x| self.ctx.destroyPipeline(x);
        if (self.ergo_pipes) |*ep| ep.deinit();
        if (self.gemm_wmma_f16_nt) |x| self.ctx.destroyPipeline(x);
        if (self.gemm_wmma_bf16) |x| self.ctx.destroyPipeline(x);
        if (self.gemm_simd_f16) |x| self.ctx.destroyPipeline(x);
        for (self.rms_norm) |opt| if (opt) |x| self.ctx.destroyPipeline(x);
        for (self.add_rms_norm) |opt| if (opt) |x| self.ctx.destroyPipeline(x);
        if (self.rope_kv_write) |x| self.ctx.destroyPipeline(x);
        if (self.gqa_decode_attn) |x| self.ctx.destroyPipeline(x);
        if (self.gqa_prefill_attn) |x| self.ctx.destroyPipeline(x);
        if (self.residual_add) |x| self.ctx.destroyPipeline(x);
        if (self.bias_add) |x| self.ctx.destroyPipeline(x);
        if (self.gdn_conv1d_silu) |x| self.ctx.destroyPipeline(x);
        if (self.gdn_recurrence) |x| self.ctx.destroyPipeline(x);
        if (self.gdn_norm_gate) |x| self.ctx.destroyPipeline(x);
        if (self.moe_router_topk) |x| self.ctx.destroyPipeline(x);
        if (self.moe_gemv_qk4) |x| self.ctx.destroyPipeline(x);
        if (self.moe_gemv_bf16) |x| self.ctx.destroyPipeline(x);
        if (self.moe_act_mul) |x| self.ctx.destroyPipeline(x);
        if (self.moe_weighted_combine) |x| self.ctx.destroyPipeline(x);
        if (self.mamba2_conv_silu) |x| self.ctx.destroyPipeline(x);
        if (self.mamba2_scan_norm) |x| self.ctx.destroyPipeline(x);
        if (self.short_conv_step) |x| self.ctx.destroyPipeline(x);
        if (self.mla_q_rope) |x| self.ctx.destroyPipeline(x);
        if (self.mla_kv_prep) |x| self.ctx.destroyPipeline(x);
        if (self.mla_kv_scatter) |x| self.ctx.destroyPipeline(x);
        if (self.mla_decode_attn) |x| self.ctx.destroyPipeline(x);
        if (self.copy_f32) |x| self.ctx.destroyPipeline(x);
        if (self.splice_embs_f32) |x| self.ctx.destroyPipeline(x);
        if (self.f32_to_f16) |x| self.ctx.destroyPipeline(x);
        if (self.logit_softcap) |x| self.ctx.destroyPipeline(x);
    }
};

pub const Model = struct {
    a: std.mem.Allocator,
    ctx: *gpu.Context,
    c: ModelConfig,
    w: ModelWeights,
    p: Pipelines,
    max_context: u32,
    max_rows: u32,
    use_wmma: bool,
    use_m16_v4: bool = false,
    use_dense128_v4: bool = false,
    pos: u32 = 0,

    scratch_bufs: std.ArrayList(Buffer) = .empty,
    tokens_buf: Buffer = .{},
    h_buf: Buffer = .{},
    normed_buf: Buffer = .{},
    delta_buf: Buffer = .{},
    act_buf: Buffer = .{},
    q_buf: Buffer = .{},
    k_buf: Buffer = .{},
    v_buf: Buffer = .{},
    mlp_gate_buf: Buffer = .{},
    mlp_up_buf: Buffer = .{},
    gdn_qkv_buf: Buffer = .{},
    gdn_qkv_conv_buf: Buffer = .{},
    gdn_z_buf: Buffer = .{},
    gdn_a_buf: Buffer = .{},
    gdn_b_buf: Buffer = .{},
    gdn_scan_out_buf: Buffer = .{},
    x_f16_buf: ?Buffer = null,
    splitk_buf: ?Buffer = null,
    tfq3_xrot_buf: ?Buffer = null,
    logits_buf: Buffer = .{},
    verify_logits_buf: ?Buffer = null,
    out_tok_buf: Buffer = .{},
    host_logits: []f32 = &.{},

    k_cache_buf: Buffer = .{},
    v_cache_buf: Buffer = .{},
    kv_layer_stride: usize = 0,
    gdn_conv_buf: Buffer = .{},
    gdn_state_buf: Buffer = .{},
    gdn_conv_stride: usize = 0,
    gdn_state_stride: usize = 0,

    // Pillar #1 persistent and scratch buffers for Mamba-2, ShortConv, MLA, and Sparse MoE.
    mamba_in_buf: Buffer = .{},
    mamba_conv_out_buf: Buffer = .{},
    mamba_conv_state_buf: Buffer = .{},
    mamba_ssm_state_buf: Buffer = .{},
    mamba_conv_stride: usize = 0,
    mamba_ssm_stride: usize = 0,
    short_conv_in_buf: Buffer = .{},
    short_conv_state_buf: Buffer = .{},
    short_conv_stride: usize = 0,
    mla_q_raw_buf: Buffer = .{},
    mla_q_norm_buf: Buffer = .{},
    mla_kv_a_buf: Buffer = .{},
    mla_kv_lat_buf: Buffer = .{},
    mla_kpe_buf: Buffer = .{},
    mla_kv_b_buf: Buffer = .{},
    moe_logits_buf: Buffer = .{},
    moe_ids_buf: Buffer = .{},
    moe_weights_buf: Buffer = .{},
    moe_gate_buf: Buffer = .{},
    moe_up_buf: Buffer = .{},
    moe_act_buf: Buffer = .{},
    moe_out_buf: Buffer = .{},
    moe_shared_out_buf: Buffer = .{},
    moe_shared_gate_buf: Buffer = .{},
    ergo_qkv_buf: Buffer = .{},

    // Pillar #3 DFlash2 tap capture and VLM splice state.
    tap_layers: [max_tap_layers]u32 = @splat(0),
    num_tap_layers: usize = 0,
    taps_buf: ?Buffer = null,
    taps_layer_stride: usize = 0,
    splice_idx_buf: ?Buffer = null,
    splice_embs_ref: ?BufferRef = null,
    verify_snap_gdn_conv: ?Buffer = null,
    verify_snap_gdn_state: ?Buffer = null,
    verify_snap_mamba_conv: ?Buffer = null,
    verify_snap_mamba_ssm: ?Buffer = null,
    verify_snap_sc: ?Buffer = null,
    verify_gdn_qkv_buf: ?Buffer = null,
    verify_gdn_a_buf: ?Buffer = null,
    verify_gdn_b_buf: ?Buffer = null,
    verify_gdn_qkv_stride: usize = 0,
    verify_gdn_ab_stride: usize = 0,
    verify_gdn_max_rows: u32 = 0,

    pub fn init(a: std.mem.Allocator, ctx: *gpu.Context, model_dir: []const u8, opts: Options) !Model {
        const loaded: struct { c: ModelConfig, w: ModelWeights } = if (gguf.isGgufPath(model_dir)) blk: {
            var gf = try gguf.GgufFile.open(a, model_dir);
            defer gf.close();
            const gc = try ModelConfig.loadFromGguf(a, &gf);
            const gw = try ModelWeights.loadFromGguf(a, ctx, gc, &gf, model_dir, .{
                .force_zero_copy = opts.force_zero_copy,
                .no_pack = opts.no_pack,
            });
            break :blk .{ .c = gc, .w = gw };
        } else blk: {
            const sc = try ModelConfig.load(a, model_dir);
            const sw = try ModelWeights.loadEx(a, ctx, sc, model_dir, .{
                .force_zero_copy = opts.force_zero_copy,
                .no_pack = opts.no_pack,
            });
            break :blk .{ .c = sc, .w = sw };
        };
        const c = loaded.c;
        var w = loaded.w;
        errdefer w.deinit();

        var cache_path_opt: ?[]u8 = null;
        defer if (cache_path_opt) |cp| a.free(cp);
        if (os.getCacheDir(a)) |cdir| {
            defer a.free(cdir);
            var fname_buf: [96]u8 = undefined;
            if (std.fmt.bufPrint(&fname_buf, "pipelines_{x:0>4}_{x:0>4}_{x}.vkcache", .{
                ctx.caps.vendor_id,
                ctx.caps.device_id,
                ctx.caps.driver_version,
            })) |fname| {
                if (std.fs.path.join(a, &.{ cdir, fname })) |cp| {
                    cache_path_opt = cp;
                    ctx.loadPipelineCacheFile(cp);
                } else |_| {}
            } else |_| {}
        } else |_| {}

        var p = try Pipelines.compile(a, ctx, c, &w, opts.force_simd, opts.tap_layers.len > 0);
        errdefer p.deinit();
        if (cache_path_opt) |cp| ctx.savePipelineCacheFile(cp);

        const max_context: u32 = if (opts.max_context == 0) 8192 else opts.max_context;
        const max_rows: u32 = @max(@as(u32, 1), if (opts.max_prefill_chunk == 0) 256 else opts.max_prefill_chunk);

        var has_any_wmma = (p.gemm_wmma_f16_nt != null or p.gemm_wmma_bf16 != null or p.gemm_wmma_qk4 != null or p.gemm_wmma_qk4_m16 != null or p.gemm_wmma_qk4_m16_v4 != null or p.gemm_wmma_128x64_qk4_256_k64_v4 != null);
        for (0..3) |gi| {
            for (0..2) |bi| {
                if (p.gemm_wmma_q4[gi][bi] != null or p.gemm_wmma_q8[gi][bi] != null) has_any_wmma = true;
            }
        }

        const use_m16_v4 = useM16V4(os.getEnv("VULKAN_TF_M16_V4"), p.gemm_wmma_qk4_m16_v4 != null);
        const use_dense128_v4 = useDense128V4(os.getEnv("VULKAN_TF_DENSE128_V4"), p.gemm_wmma_128x64_qk4_256_k64_v4 != null);

        var m = Model{
            .a = a,
            .ctx = ctx,
            .c = c,
            .w = w,
            .p = p,
            .max_context = max_context,
            .max_rows = max_rows,
            .use_wmma = has_any_wmma,
            .use_m16_v4 = use_m16_v4,
            .use_dense128_v4 = use_dense128_v4,
        };
        errdefer m.freeScratch();

        const mr: usize = max_rows;
        const h: usize = c.hidden_size;
        const inter: usize = @max(c.intermediate_size, @max(c.moe_shared_intermediate_size, 1));
        const max_q_out: usize = blk: {
            var mx = if (c.use_mla) c.num_heads * c.mlaQHeadDim() else c.qProjOut();
            for (0..c.num_layers) |li| {
                if (!c.use_mla and c.layer_kinds[li] == .full) mx = @max(mx, c.layerQProjOut(li));
            }
            break :blk @max(mx, 1);
        };
        const max_kv_out: usize = @max(c.maxKvWidth(), 1);
        const max_attn_out: usize = @max(c.maxAttnOutDim(), 1);
        const gdn_qkv: usize = c.gdnQkvDim();
        const gdn_val: usize = c.gdnValDim();
        const mamba_inter: usize = c.mambaInterDim();
        const max_act_dim: usize = @max(@max(inter, @max(gdn_val, mamba_inter)), max_attn_out);

        m.tokens_buf = try m.allocHostScratch(mr * 4);
        m.out_tok_buf = try m.allocHostScratch(@max(mr * 4, 64));
        m.h_buf = try m.allocDevScratch(mr * h * 4);
        m.normed_buf = try m.allocDevScratch(mr * h * 4);
        m.delta_buf = try m.allocDevScratch(mr * h * 4);
        m.act_buf = try m.allocDevScratch(mr * max_act_dim * 4);

        const n_full = c.numFullLayers();
        if (n_full > 0) {
            m.q_buf = try m.allocDevScratch(mr * max_q_out * 4);
            m.k_buf = try m.allocDevScratch(mr * max_kv_out * 4);
            m.v_buf = try m.allocDevScratch(mr * max_kv_out * 4);
            m.kv_layer_stride = align256(@as(usize, max_context) * max_kv_out * 2);
            m.k_cache_buf = try m.allocDevScratch(n_full * m.kv_layer_stride);
            m.v_cache_buf = try m.allocDevScratch(n_full * m.kv_layer_stride);
            if (c.arch == .ergo) {
                const qkv_w = (c.num_heads + 2 * c.num_kv_heads) * c.head_dim;
                m.ergo_qkv_buf = try m.allocDevScratch(mr * qkv_w * 4);
            }
        }

        if (c.use_mla and n_full > 0) {
            if (c.q_lora_rank > 0) {
                m.mla_q_raw_buf = try m.allocDevScratch(mr * c.q_lora_rank * 4);
                m.mla_q_norm_buf = try m.allocDevScratch(mr * c.q_lora_rank * 4);
            }
            m.mla_kv_a_buf = try m.allocDevScratch(mr * c.mlaKvAOut() * 4);
            m.mla_kv_lat_buf = try m.allocDevScratch(mr * c.kv_lora_rank * 4);
            m.mla_kpe_buf = try m.allocDevScratch(mr * c.qk_rope_head_dim * 4);
            m.mla_kv_b_buf = try m.allocDevScratch(mr * c.mlaKvBOut() * 4);
        }

        const n_lin = c.numLinearLayers();
        if (n_lin > 0) {
            m.gdn_qkv_buf = try m.allocDevScratch(mr * gdn_qkv * 4);
            m.gdn_qkv_conv_buf = try m.allocDevScratch(mr * gdn_qkv * 4);
            m.gdn_z_buf = try m.allocDevScratch(mr * gdn_val * 4);
            m.gdn_a_buf = try m.allocDevScratch(mr * c.gdn_v_heads * 4);
            m.gdn_b_buf = try m.allocDevScratch(mr * c.gdn_v_heads * 4);
            m.gdn_scan_out_buf = try m.allocDevScratch(mr * gdn_val * 4);
            m.gdn_conv_stride = align256(3 * gdn_qkv * 4);
            m.gdn_state_stride = align256(c.gdn_v_heads * c.gdn_v_dim * c.gdn_k_dim * 4);
            m.gdn_conv_buf = try m.allocDevScratch(n_lin * m.gdn_conv_stride);
            m.gdn_state_buf = try m.allocDevScratch(n_lin * m.gdn_state_stride);
        }

        const n_mamba = c.numMambaLayers();
        if (n_mamba > 0) {
            const conv_dim = c.mambaConvDim();
            m.mamba_in_buf = try m.allocDevScratch(mr * c.mambaInProjOut() * 4);
            m.mamba_conv_out_buf = try m.allocDevScratch(mr * conv_dim * 4);
            m.mamba_conv_stride = align256(3 * conv_dim * 4);
            m.mamba_ssm_stride = align256(c.mamba_num_heads * c.mamba_head_dim * c.ssm_state_size * 4);
            m.mamba_conv_state_buf = try m.allocDevScratch(n_mamba * m.mamba_conv_stride);
            m.mamba_ssm_state_buf = try m.allocDevScratch(n_mamba * m.mamba_ssm_stride);
        }

        const n_sc = c.numShortConvLayers();
        if (n_sc > 0) {
            m.short_conv_in_buf = try m.allocDevScratch(mr * 3 * h * 4);
            m.short_conv_stride = align256(@max(@as(usize, 1), c.conv_l_cache -| 1) * h * 4);
            m.short_conv_state_buf = try m.allocDevScratch(n_sc * m.short_conv_stride);
        }

        var has_fused_gu = false;
        var has_moe_any = false;
        var has_swiglu_moe = false;
        var has_shared_moe = false;
        for (m.w.layers) |lw| {
            if (lw.gate_up_proj != null) has_fused_gu = true;
            if (lw.is_moe or lw.kind == .moe) {
                has_moe_any = true;
                if (lw.moe.up != null) has_swiglu_moe = true;
                if (lw.moe.has_shared) has_shared_moe = true;
            }
        }
        const mlp_up_dim = @max(inter, c.moe_shared_intermediate_size);
        m.mlp_gate_buf = try m.allocDevScratch(mr * inter * (if (has_fused_gu) @as(usize, 2) else 1) * 4);
        m.mlp_up_buf = try m.allocDevScratch(mr * mlp_up_dim * 4);

        if (has_moe_any) {
            const n_exp = @max(c.n_routed_experts, 1);
            const top_k = @max(c.num_experts_per_tok, 1);
            const moe_i = @max(c.moe_intermediate_size, 1);
            m.moe_logits_buf = try m.allocDevScratch(mr * n_exp * 4);
            m.moe_ids_buf = try m.allocDevScratch(mr * top_k * 4);
            m.moe_weights_buf = try m.allocDevScratch(mr * top_k * 4);
            m.moe_gate_buf = try m.allocDevScratch(mr * top_k * moe_i * 4);
            if (has_swiglu_moe) m.moe_up_buf = try m.allocDevScratch(mr * top_k * moe_i * 4);
            m.moe_act_buf = try m.allocDevScratch(mr * top_k * moe_i * 4);
            m.moe_out_buf = try m.allocDevScratch(mr * top_k * h * 4);
            if (has_shared_moe) {
                m.moe_shared_out_buf = try m.allocDevScratch(mr * h * 4);
                m.moe_shared_gate_buf = try m.allocDevScratch(mr * 4);
            }
        }

        const max_k_dim = @max(@max(h, max_act_dim), @max(c.q_lora_rank, c.kv_lora_rank));
        if (m.p.f32_to_f16 != null) {
            m.x_f16_buf = try m.allocDevScratch(mr * max_k_dim * 2);
        }
        if (m.p.splitk_reduce != null) {
            m.splitk_buf = try m.allocDevScratch(16 * 1024 * 1024);
        }
        if (m.p.fwht128 != null) {
            m.tfq3_xrot_buf = try m.allocDevScratch(mr * max_k_dim * 4);
        }

        m.logits_buf = try m.allocScratch(c.vocab_size * 4);
        m.host_logits = try a.alloc(f32, c.vocab_size);

        if (opts.tap_layers.len > 0) {
            try m.enableTaps(opts.tap_layers);
        }

        try m.reset();
        return m;
    }

    pub fn deinit(self: *Model) void {
        self.ctx.waitIdle() catch {};
        self.freeScratch();
        self.p.deinit();
        self.w.deinit();
    }

    fn allocScratch(self: *Model, len: usize) !Buffer {
        const b = try self.ctx.allocBuffer(@max(len, 64));
        errdefer self.ctx.freeBuffer(b);
        try self.scratch_bufs.append(self.a, b);
        return b;
    }

    fn allocDevScratch(self: *Model, len: usize) !Buffer {
        const b = try self.ctx.allocDeviceBuffer(@max(len, 64));
        errdefer self.ctx.freeBuffer(b);
        try self.scratch_bufs.append(self.a, b);
        return b;
    }

    fn allocHostScratch(self: *Model, len: usize) !Buffer {
        const b = try self.ctx.allocHostBuffer(@max(len, 64));
        errdefer self.ctx.freeBuffer(b);
        try self.scratch_bufs.append(self.a, b);
        return b;
    }

    fn freeScratch(self: *Model) void {
        if (self.host_logits.len > 0) {
            self.a.free(self.host_logits);
            self.host_logits = &.{};
        }
        for (self.scratch_bufs.items) |b| self.ctx.freeBuffer(b);
        self.scratch_bufs.deinit(self.a);
    }

    pub fn reset(self: *Model) !void {
        if (self.gdn_conv_buf.len > 0) try zeroBuffer(self.a, self.ctx, self.gdn_conv_buf);
        if (self.gdn_state_buf.len > 0) try zeroBuffer(self.a, self.ctx, self.gdn_state_buf);
        if (self.mamba_conv_state_buf.len > 0) try zeroBuffer(self.a, self.ctx, self.mamba_conv_state_buf);
        if (self.mamba_ssm_state_buf.len > 0) try zeroBuffer(self.a, self.ctx, self.mamba_ssm_state_buf);
        if (self.short_conv_state_buf.len > 0) try zeroBuffer(self.a, self.ctx, self.short_conv_state_buf);
        self.pos = 0;
    }

    pub fn enableTaps(self: *Model, tap_layers: []const u32) !void {
        const n = @min(tap_layers.len, max_tap_layers);
        self.num_tap_layers = n;
        for (0..n) |i| self.tap_layers[i] = tap_layers[i];
        if (n == 0) return;

        if (self.p.copy_f32 == null) {
            const cp_spv = try kpack.buildCastToF32(self.a, 2);
            defer self.a.free(cp_spv);
            self.p.copy_f32 = try self.ctx.createPipeline(cp_spv, "copy_f32", false);
        }
        const stride = align256(@as(usize, self.max_rows) * self.c.hidden_size * 4);
        if (self.taps_buf == null or self.taps_buf.?.len < n * stride) {
            self.taps_layer_stride = stride;
            self.taps_buf = try self.allocDevScratch(n * stride);
        }
    }

    pub fn tapRefs(self: *const Model, out: []BufferRef) usize {
        const tb = self.taps_buf orelse return 0;
        const n = @min(self.num_tap_layers, out.len);
        for (0..n) |i| out[i] = tb.view(i * self.taps_layer_stride);
        return n;
    }

    pub fn prefill(self: *Model, prompt: []const u32) !u32 {
        return self.prefillWithTaps(prompt, null, null);
    }

    pub fn prefillWithTaps(self: *Model, prompt: []const u32, on_chunk: TapChunkCallback, ud: ?*anyopaque) !u32 {
        if (prompt.len == 0) return error.EmptyPrompt;
        if (@as(usize, self.pos) + prompt.len > self.max_context) return error.ContextLengthExceeded;
        var off: usize = 0;
        var next_tok: u32 = 0;
        var taps_arr: [max_tap_layers]BufferRef = undefined;
        while (off < prompt.len) {
            const n: u32 = @intCast(@min(prompt.len - off, self.max_rows));
            const is_last = (off + n == prompt.len);
            next_tok = try self.forwardInternal(prompt[off..][0..n], is_last, false, true);
            if (on_chunk) |cb| {
                const nt = self.tapRefs(&taps_arr);
                if (nt > 0) try cb(ud, taps_arr[0..nt], n);
            }
            off += n;
        }
        return next_tok;
    }

    // Multimodal VLM prefill: replaces image_token_id rows in h_buf with F32 vision embeddings.
    pub fn prefillWithEmbeddings(self: *Model, prompt: []const u32, vis_embs_f32: []const f32, image_token_id: u32) !u32 {
        if (prompt.len == 0) return error.EmptyPrompt;
        if (@as(usize, self.pos) + prompt.len > self.max_context) return error.ContextLengthExceeded;
        if (vis_embs_f32.len == 0) return self.prefill(prompt);

        if (self.p.splice_embs_f32 == null) {
            const sp_spv = try buildSpliceEmbeddingsF32(self.a);
            defer self.a.free(sp_spv);
            self.p.splice_embs_f32 = try self.ctx.createPipeline(sp_spv, "splice_embs_f32", false);
        }
        if (self.splice_idx_buf == null) {
            self.splice_idx_buf = try self.allocHostScratch(@as(usize, self.max_rows) * 4);
        }

        const total_vis: usize = vis_embs_f32.len / self.c.hidden_size;
        const vis_buf = try self.ctx.allocDeviceBuffer(vis_embs_f32.len * 4);
        defer self.ctx.freeBuffer(vis_buf);
        try self.ctx.upload(vis_buf, 0, std.mem.sliceAsBytes(vis_embs_f32));

        const safe_toks = try self.a.alloc(u32, self.max_rows);
        defer self.a.free(safe_toks);
        const sidx = try self.a.alloc(i32, self.max_rows);
        defer self.a.free(sidx);

        defer self.splice_embs_ref = null;

        var off: usize = 0;
        var vis_cursor: usize = 0;
        var next_tok: u32 = 0;
        while (off < prompt.len) {
            const n: u32 = @intCast(@min(prompt.len - off, self.max_rows));
            const is_last = (off + n == prompt.len);
            var has_any_vis = false;
            for (0..n) |r| {
                const tid = prompt[off + r];
                if (tid == image_token_id and vis_cursor < total_vis) {
                    sidx[r] = @intCast(vis_cursor);
                    safe_toks[r] = 0;
                    vis_cursor += 1;
                    has_any_vis = true;
                } else {
                    sidx[r] = -1;
                    safe_toks[r] = tid;
                }
            }
            if (has_any_vis) {
                try self.ctx.upload(self.splice_idx_buf.?, 0, std.mem.sliceAsBytes(sidx[0..n]));
                self.splice_embs_ref = vis_buf.view(0);
            } else {
                self.splice_embs_ref = null;
            }
            next_tok = try self.forwardInternal(safe_toks[0..n], is_last, false, true);
            off += n;
        }
        return next_tok;
    }

    pub fn step(self: *Model, token: u32) !u32 {
        const one = [1]u32{token};
        return self.forwardInternal(&one, true, false, true);
    }

    // Speculative verification forward pass computing argmax for every row without advancing pos.
    pub fn forwardVerify(self: *Model, tokens: []const u32, out_argmax: []u32) !void {
        if (tokens.len == 0) return error.EmptyPrompt;
        if (tokens.len > self.max_rows or out_argmax.len < tokens.len) return error.BatchTooLarge;
        if (@as(usize, self.pos) + tokens.len > self.max_context) return error.ContextLengthExceeded;

        const need_vbuf = @as(usize, tokens.len) * self.c.vocab_size * 4;
        if (self.verify_logits_buf == null or self.verify_logits_buf.?.len < need_vbuf) {
            self.verify_logits_buf = try self.allocDevScratch(need_vbuf);
        }

        try self.ensureVerifyRecurrentBufs(@intCast(tokens.len));
        _ = try self.forwardInternal(tokens, true, true, false);
        try self.ctx.download(self.out_tok_buf, 0, std.mem.sliceAsBytes(out_argmax[0..tokens.len]));
    }

    // Commit accepted rows after forwardVerify, replaying only lightweight GDN state on partial accept.
    pub fn commitVerified(self: *Model, kept_rows: []const u32, last_tokens: []const u32, out_taps: []BufferRef) !usize {
        const keep_len: u32 = @intCast(kept_rows.len);
        const has_gdn = self.gdn_state_buf.len > 0;
        const has_other_rec = self.mamba_ssm_state_buf.len > 0 or self.short_conv_state_buf.len > 0;
        const has_rec = has_gdn or has_other_rec;

        if (has_rec and kept_rows.len < last_tokens.len) {
            if (has_gdn and !has_other_rec and self.verify_gdn_qkv_buf != null and self.verify_snap_gdn_conv != null and self.verify_snap_gdn_state != null) {
                try self.replayGdnStateSingleCb(kept_rows);
                self.pos += keep_len;
            } else {
                try self.restoreRecurrentState();
                if (kept_rows.len > 0) {
                    var accepted_toks: [128]u32 = undefined;
                    const n_acc = @min(kept_rows.len, accepted_toks.len);
                    for (0..n_acc) |i| accepted_toks[i] = last_tokens[kept_rows[i]];
                    _ = try self.forwardInternal(accepted_toks[0..n_acc], false, false, true);
                }
            }
        } else {
            self.pos += keep_len;
        }
        return self.tapRefs(out_taps);
    }

    fn ensureSnapBuf(self: *Model, slot: *?Buffer, src: Buffer) !void {
        if (src.len == 0) return;
        if (slot.* == null or slot.*.?.len < src.len) {
            slot.* = try self.allocDevScratch(src.len);
        }
    }

    fn ensureVerifyRecurrentBufs(self: *Model, rows: u32) !void {
        try self.ensureSnapBuf(&self.verify_snap_gdn_conv, self.gdn_conv_buf);
        try self.ensureSnapBuf(&self.verify_snap_gdn_state, self.gdn_state_buf);
        try self.ensureSnapBuf(&self.verify_snap_mamba_conv, self.mamba_conv_state_buf);
        try self.ensureSnapBuf(&self.verify_snap_mamba_ssm, self.mamba_ssm_state_buf);
        try self.ensureSnapBuf(&self.verify_snap_sc, self.short_conv_state_buf);

        const n_lin = self.c.numLinearLayers();
        if (n_lin > 0 and (self.verify_gdn_qkv_buf == null or self.verify_gdn_max_rows < rows)) {
            const cap_r: u32 = @max(rows, 16);
            self.verify_gdn_qkv_stride = align256(@as(usize, cap_r) * self.c.gdnQkvDim() * 4);
            self.verify_gdn_ab_stride = align256(@as(usize, cap_r) * self.c.gdn_v_heads * 4);
            self.verify_gdn_qkv_buf = try self.allocDevScratch(n_lin * self.verify_gdn_qkv_stride);
            self.verify_gdn_a_buf = try self.allocDevScratch(n_lin * self.verify_gdn_ab_stride);
            self.verify_gdn_b_buf = try self.allocDevScratch(n_lin * self.verify_gdn_ab_stride);
            self.verify_gdn_max_rows = cap_r;
        }
    }

    // Single-CB restore + parallel GDN conv1d/recurrence replay on cached verify projections (zero matmuls).
    fn replayGdnStateSingleCb(self: *Model, kept_rows: []const u32) !void {
        const c = self.c;
        const keep_len: u32 = @intCast(kept_rows.len);
        const qkv_dim: u32 = @intCast(c.gdnQkvDim());
        const nk: u32 = @intCast(c.gdn_k_heads);
        const nv: u32 = @intCast(c.gdn_v_heads);
        const dk: u32 = @intCast(c.gdn_k_dim);
        const dv: u32 = @intCast(c.gdn_v_dim);
        const gdn_val_bytes: usize = c.gdnValDim() * 4;

        var is_contig = true;
        for (kept_rows, 0..) |kr, idx| {
            if (kr != idx) {
                is_contig = false;
                break;
            }
        }

        const cb = self.ctx.beginCommandBuffer();
        cb.copyBuffer(self.gdn_conv_buf, 0, self.verify_snap_gdn_conv.?, 0, self.gdn_conv_buf.len);
        cb.copyBuffer(self.gdn_state_buf, 0, self.verify_snap_gdn_state.?, 0, self.gdn_state_buf.len);

        if (keep_len > 0) {
            transferToComputeBarrier(self.ctx, cb.handle);
            var enc = cb.beginCompute();
            const qkv_all = self.verify_gdn_qkv_buf.?;
            const a_all = self.verify_gdn_a_buf.?;
            const b_all = self.verify_gdn_b_buf.?;

            if (is_contig) {
                // Pass 1: run conv1d_silu in-place across all linear layers in parallel (zero intra-pass barriers).
                var li_lin: usize = 0;
                for (self.w.layers) |lw| {
                    if (lw.kind != .linear) continue;
                    const qkv_ref = qkv_all.view(li_lin * self.verify_gdn_qkv_stride);
                    const conv_ref = self.gdn_conv_buf.view(li_lin * self.gdn_conv_stride);
                    enc.setPipeline(self.p.gdn_conv1d_silu.?);
                    enc.setRef(qkv_ref, 0);
                    enc.setRef(conv_ref, 1);
                    enc.setRef(lw.linear.conv_weight.ref, 2);
                    enc.setRef(qkv_ref, 3);
                    enc.setU32Pair(qkv_dim, keep_len, 4);
                    enc.setU32Pair(0, @backingInt(lw.linear.conv_weight.dtype), 5);
                    enc.dispatchGroups(ceilDiv(qkv_dim, kops.vec_wg_size), 1, 1);
                    li_lin += 1;
                }
                enc.barrier();

                // Pass 2: run gdn_recurrence in parallel waves using disjoint slices of gdn_scan_out_buf.
                const wave_cap: usize = @max(@as(usize, 1), @as(usize, self.max_rows) / @as(usize, keep_len));
                const slot_bytes: usize = @as(usize, keep_len) * gdn_val_bytes;
                li_lin = 0;
                var in_wave: usize = 0;
                for (self.w.layers) |lw| {
                    if (lw.kind != .linear) continue;
                    if (in_wave >= wave_cap) {
                        enc.barrier();
                        in_wave = 0;
                    }
                    const qkv_ref = qkv_all.view(li_lin * self.verify_gdn_qkv_stride);
                    const a_ref = a_all.view(li_lin * self.verify_gdn_ab_stride);
                    const b_ref = b_all.view(li_lin * self.verify_gdn_ab_stride);
                    const state_ref = self.gdn_state_buf.view(li_lin * self.gdn_state_stride);
                    const grp = kops.GdnRecurrenceParams{
                        .nk = nk,
                        .nv = nv,
                        .dk = dk,
                        .dv = dv,
                        .seq_len = keep_len,
                        .qkv_stride = 0,
                        .a_stride = 0,
                        .b_stride = 0,
                        .dt_bias_dtype = @backingInt(lw.linear.dt_bias.dtype),
                        .flags = 0,
                    };
                    enc.setPipeline(self.p.gdn_recurrence.?);
                    enc.setRef(qkv_ref, 0);
                    enc.setRef(a_ref, 1);
                    enc.setRef(b_ref, 2);
                    enc.setRef(lw.linear.a_log, 3);
                    enc.setRef(lw.linear.dt_bias.ref, 4);
                    enc.setRef(state_ref, 5);
                    enc.setBuffer(self.gdn_scan_out_buf, in_wave * slot_bytes, 6);
                    enc.setValue(grp, 7);
                    enc.dispatchGroups(ceilDiv(dv, 4), nv, 1);
                    li_lin += 1;
                    in_wave += 1;
                }
            } else {
                var li_lin: usize = 0;
                for (self.w.layers) |lw| {
                    if (lw.kind != .linear) continue;
                    const qkv_base = qkv_all.view(li_lin * self.verify_gdn_qkv_stride);
                    const a_base = a_all.view(li_lin * self.verify_gdn_ab_stride);
                    const b_base = b_all.view(li_lin * self.verify_gdn_ab_stride);
                    const conv_ref = self.gdn_conv_buf.view(li_lin * self.gdn_conv_stride);
                    const state_ref = self.gdn_state_buf.view(li_lin * self.gdn_state_stride);
                    for (kept_rows) |kr| {
                        const qkv_row = qkv_base.at(@as(usize, kr) * @as(usize, qkv_dim) * 4);
                        const a_row = a_base.at(@as(usize, kr) * @as(usize, nv) * 4);
                        const b_row = b_base.at(@as(usize, kr) * @as(usize, nv) * 4);
                        enc.setPipeline(self.p.gdn_conv1d_silu.?);
                        enc.setRef(qkv_row, 0);
                        enc.setRef(conv_ref, 1);
                        enc.setRef(lw.linear.conv_weight.ref, 2);
                        enc.setBuffer(self.gdn_qkv_conv_buf, 0, 3);
                        enc.setU32Pair(qkv_dim, 1, 4);
                        enc.setU32Pair(0, @backingInt(lw.linear.conv_weight.dtype), 5);
                        enc.dispatchGroups(ceilDiv(qkv_dim, kops.vec_wg_size), 1, 1);
                        enc.barrier();

                        const grp = kops.GdnRecurrenceParams{
                            .nk = nk,
                            .nv = nv,
                            .dk = dk,
                            .dv = dv,
                            .seq_len = 1,
                            .qkv_stride = 0,
                            .a_stride = 0,
                            .b_stride = 0,
                            .dt_bias_dtype = @backingInt(lw.linear.dt_bias.dtype),
                            .flags = 0,
                        };
                        enc.setPipeline(self.p.gdn_recurrence.?);
                        enc.setBuffer(self.gdn_qkv_conv_buf, 0, 0);
                        enc.setRef(a_row, 1);
                        enc.setRef(b_row, 2);
                        enc.setRef(lw.linear.a_log, 3);
                        enc.setRef(lw.linear.dt_bias.ref, 4);
                        enc.setRef(state_ref, 5);
                        enc.setBuffer(self.gdn_scan_out_buf, 0, 6);
                        enc.setValue(grp, 7);
                        enc.dispatchGroups(ceilDiv(dv, 4), nv, 1);
                        enc.barrier();
                    }
                    li_lin += 1;
                }
            }
            enc.end();
        }
        try cb.commit();
        try self.ctx.waitIdle();
    }

    fn restoreRecurrentState(self: *Model) !void {
        const cb = self.ctx.beginCommandBuffer();
        if (self.gdn_conv_buf.len > 0 and self.verify_snap_gdn_conv != null) cb.copyBuffer(self.gdn_conv_buf, 0, self.verify_snap_gdn_conv.?, 0, self.gdn_conv_buf.len);
        if (self.gdn_state_buf.len > 0 and self.verify_snap_gdn_state != null) cb.copyBuffer(self.gdn_state_buf, 0, self.verify_snap_gdn_state.?, 0, self.gdn_state_buf.len);
        if (self.mamba_conv_state_buf.len > 0 and self.verify_snap_mamba_conv != null) cb.copyBuffer(self.mamba_conv_state_buf, 0, self.verify_snap_mamba_conv.?, 0, self.mamba_conv_state_buf.len);
        if (self.mamba_ssm_state_buf.len > 0 and self.verify_snap_mamba_ssm != null) cb.copyBuffer(self.mamba_ssm_state_buf, 0, self.verify_snap_mamba_ssm.?, 0, self.mamba_ssm_state_buf.len);
        if (self.short_conv_state_buf.len > 0 and self.verify_snap_sc != null) cb.copyBuffer(self.short_conv_state_buf, 0, self.verify_snap_sc.?, 0, self.short_conv_state_buf.len);
        try cb.commit();
        try self.ctx.waitIdle();
    }

    pub fn downloadLogits(self: *Model) ![]const f32 {
        try self.ctx.download(self.logits_buf, 0, std.mem.sliceAsBytes(self.host_logits));
        return self.host_logits;
    }

    pub fn sampleLogits(
        self: *Model,
        params: samp_mod.SamplingParams,
        rng: *samp_mod.Rng,
        seen_counts: ?*const std.AutoHashMap(u32, u32),
    ) !u32 {
        const logits = try self.downloadLogits();
        return samp_mod.sampleF32(self.a, logits, params, rng, seen_counts);
    }

    pub fn generateFromFirstToken(
        self: *Model,
        prompt_ids: []const u32,
        initial_tok: u32,
        cached_tokens: u32,
        prefill_ms: f64,
        opts: GenOptions,
        cb: TokenCallback,
        user_data: ?*anyopaque,
        out_gen_tokens: ?*std.ArrayList(u32),
    ) !GenStats {
        const t_dec_all = os.nowMs();
        const max_toks: u32 = @intCast(@min(@as(usize, opts.max_tokens), @as(usize, self.max_context) -| prompt_ids.len));
        const sp = opts.sampling;
        const has_penalties = (sp.repetition_penalty != 1.0 and sp.repetition_penalty > 0.0) or
            sp.frequency_penalty != 0.0 or sp.presence_penalty != 0.0;
        const need_sample = (sp.temperature > 1e-6) or has_penalties;

        var rng = samp_mod.Rng.init(sp.seed);
        var counts = std.AutoHashMap(u32, u32).init(self.a);
        defer counts.deinit();
        if (has_penalties) {
            for (prompt_ids) |pid| {
                const gop = try counts.getOrPut(pid);
                gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
            }
        }

        var next_tok = initial_tok;
        if (need_sample) {
            next_tok = try self.sampleLogits(sp, &rng, if (has_penalties) &counts else null);
        }

        var generated: u32 = 0;
        const td0 = os.nowMs();
        while (generated < max_toks) {
            if (opts.stop_on_eos and self.c.isEos(next_tok)) break;
            if (has_penalties) {
                const gop = try counts.getOrPut(next_tok);
                gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
            }
            if (out_gen_tokens) |list| try list.append(self.a, next_tok);
            if (cb) |f| {
                if (!f(user_data, next_tok)) break;
            }
            generated += 1;
            if (generated >= max_toks) break;
            next_tok = try self.step(next_tok);
            if (need_sample) {
                next_tok = try self.sampleLogits(sp, &rng, if (has_penalties) &counts else null);
            }
        }
        const decode_ms = os.nowMs() - td0;
        const total_ms = prefill_ms + (os.nowMs() - t_dec_all);
        const decode_steps: u32 = if (generated > 1) generated - 1 else 0;
        const tps: f64 = if (decode_steps > 0 and decode_ms > 0.0)
            @as(f64, @floatFromInt(decode_steps)) / (decode_ms / 1000.0)
        else
            0.0;

        return .{
            .prompt_tokens = @intCast(prompt_ids.len),
            .completion_tokens = generated,
            .rounds = generated,
            .cached_tokens = cached_tokens,
            .prefill_ms = prefill_ms,
            .decode_ms = decode_ms,
            .total_ms = total_ms,
            .tok_per_sec = tps,
        };
    }

    pub fn generate(
        self: *Model,
        prompt_ids: []const u32,
        opts: GenOptions,
        cb: TokenCallback,
        user_data: ?*anyopaque,
    ) !GenStats {
        if (prompt_ids.len == 0) return error.EmptyPrompt;
        if (prompt_ids.len >= self.max_context) return error.ContextLengthExceeded;

        try self.reset();
        const tp0 = os.nowMs();
        const next_tok = try self.prefill(prompt_ids);
        const prefill_ms = os.nowMs() - tp0;
        return self.generateFromFirstToken(prompt_ids, next_tok, 0, prefill_ms, opts, cb, user_data, null);
    }

    const LinearProj = struct {
        lw: LinearWeight,
        y_ref: BufferRef,
    };

    const PendingSplitK = struct {
        sk_off: usize,
        y_ref: BufferRef,
        total_elems: u32,
        split_k: u32,
    };

    fn pickSplitK(self: *const Model, lw: LinearWeight, rows: u32) u32 {
        if (self.p.splitk_reduce == null) return 1;
        const sk_buf = self.splitk_buf orelse return 1;
        return chooseSplitK(lw.k, lw.n, rows, sk_buf.len);
    }

    pub fn qk4DispatchCaps(self: *const Model) Qk4DispatchCaps {
        return .{
            .has_x_f16 = self.x_f16_buf != null,
            .has_m16 = self.p.gemm_wmma_qk4_m16 != null,
            .has_m16_v4 = self.p.gemm_wmma_qk4_m16_v4 != null,
            .has_m64 = self.p.gemm_wmma_qk4 != null,
            .has_128x64_v4 = self.p.gemm_wmma_128x64_qk4_256_k64_v4 != null,
            .has_m8 = self.p.gemm_qk4_m8 != null,
            .use_m16_v4 = self.use_m16_v4,
            .use_dense128_v4 = self.use_dense128_v4,
        };
    }

    pub fn selectQk4Tier(self: *const Model, rows: u32) Qk4DispatchTier {
        return selectQk4DispatchTier(rows, self.qk4DispatchCaps());
    }

    pub fn selectQk4M16Pipe(self: *const Model) ?Pipeline {
        if (self.use_m16_v4) {
            if (self.p.gemm_wmma_qk4_m16_v4) |pipe| return pipe;
        }
        return self.p.gemm_wmma_qk4_m16;
    }

    fn dispatchLinearGroup(self: *const Model, enc: *gpu.Encoder, x_ref: BufferRef, projs: []const LinearProj, rows: u32) void {
        if (projs.len == 0) return;
        const m16_pipe = self.selectQk4M16Pipe();
        if (rows >= 2 and rows < 48 and m16_pipe != null and self.p.splitk_reduce != null and self.splitk_buf != null and self.x_f16_buf != null) {
            var all_qk4 = true;
            const k0 = projs[0].lw.k;
            for (projs) |pr| {
                if (pr.lw.kind != .qk4 or pr.lw.k != k0) {
                    all_qk4 = false;
                    break;
                }
            }
            if (all_qk4) {
                const xf16 = self.x_f16_buf.?;
                const sk_buf = self.splitk_buf.?;
                const x_elems = rows * k0;
                enc.setPipeline(self.p.f32_to_f16.?);
                enc.setRef(x_ref, 0);
                enc.setBuffer(xf16, 0, 1);
                enc.setU32Pair(x_elems, 0, 2);
                enc.dispatchGroups(ceilDiv(x_elems, kops.conv_elems_per_wg), 1, 1);
                enc.barrier();

                var pending: [4]PendingSplitK = undefined;
                var n_pend: usize = 0;
                var sk_off: usize = 0;
                for (projs) |pr| {
                    const sk = self.pickSplitK(pr.lw, rows);
                    if (sk > 1) {
                        const need = align256(@as(usize, rows) * @as(usize, pr.lw.n) * @as(usize, sk) * 4);
                        if (n_pend > 0 and (n_pend == pending.len or sk_off + need > sk_buf.len)) {
                            enc.barrier();
                            for (pending[0..n_pend]) |pd| {
                                enc.setPipeline(self.p.splitk_reduce.?);
                                enc.setBuffer(sk_buf, pd.sk_off, 0);
                                enc.setRef(pd.y_ref, 1);
                                enc.setU32Pair(pd.total_elems, pd.split_k, 2);
                                enc.dispatchGroups(ceilDiv(pd.total_elems, kpack.SPLITK_REDUCE_WG_SIZE), 1, 1);
                            }
                            enc.barrier();
                            n_pend = 0;
                            sk_off = 0;
                        }
                        enc.setPipeline(m16_pipe.?);
                        enc.setBuffer(xf16, 0, 0);
                        enc.setRef(pr.lw.w, 1);
                        enc.setBuffer(sk_buf, sk_off, 2);
                        enc.setU32Pair(rows, pr.lw.n, 3);
                        enc.setU32Pair(pr.lw.k, sk, 4);
                        enc.dispatchGroups(ceilDiv(pr.lw.n, kpack.WMMA_TILE_N), ceilDiv(rows, kpack.WMMA_M16_TILE_M), sk);
                        pending[n_pend] = .{
                            .sk_off = sk_off,
                            .y_ref = pr.y_ref,
                            .total_elems = rows * pr.lw.n,
                            .split_k = sk,
                        };
                        n_pend += 1;
                        sk_off += need;
                    } else {
                        enc.setPipeline(m16_pipe.?);
                        enc.setBuffer(xf16, 0, 0);
                        enc.setRef(pr.lw.w, 1);
                        enc.setRef(pr.y_ref, 2);
                        enc.setU32Pair(rows, pr.lw.n, 3);
                        enc.setU32Pair(pr.lw.k, 1, 4);
                        enc.dispatchGroups(ceilDiv(pr.lw.n, kpack.WMMA_TILE_N), ceilDiv(rows, kpack.WMMA_M16_TILE_M), 1);
                    }
                }
                if (n_pend > 0) {
                    enc.barrier();
                    for (pending[0..n_pend]) |pd| {
                        enc.setPipeline(self.p.splitk_reduce.?);
                        enc.setBuffer(sk_buf, pd.sk_off, 0);
                        enc.setRef(pd.y_ref, 1);
                        enc.setU32Pair(pd.total_elems, pd.split_k, 2);
                        enc.dispatchGroups(ceilDiv(pd.total_elems, kpack.SPLITK_REDUCE_WG_SIZE), 1, 1);
                    }
                }
                return;
            }
        }
        var x_f16 = false;
        for (projs) |pr| {
            const used = self.dispatchLinear(enc, x_ref, pr.lw, pr.y_ref, rows, x_f16);
            x_f16 = x_f16 or used;
        }
    }

    fn dispatchTfq5Gemv(self: *const Model, enc: *gpu.Encoder, x_ref: BufferRef, lw: LinearWeight, y_ref: BufferRef, rows: u32) void {
        const mat = lw.tfq5_mat.?;
        const store = &self.w.tfq5_store.?;
        const pipe = self.p.tfq5_gemv orelse self.p.ergo_pipes.?.tfq5_gemv.?;
        var flags: u32 = mat.flags;
        if (self.c.arch == .ergo) flags |= ktfq5.TFQ5_GEMV_FLAG_ROUND_BF16;
        const gp = ktfq5.Tfq5GemvParams{
            .R = mat.R,
            .C = mat.C,
            .orig_R = mat.orig_R,
            .orig_C = mat.orig_C,
            .rate_x2 = mat.rate_x2,
            .flags = flags,
            .rows = rows,
            .ldx = mat.orig_C,
            .ldo = mat.orig_R,
        };
        enc.setPipeline(pipe);
        enc.setRef(mat.w_u32, 0);
        enc.setRef(mat.scales_f16, 1);
        enc.setBuffer(store.tables.lut_fp16_buf, 0, 2);
        enc.setAddr(if (mat.hasSu()) mat.su_f16.gpu_addr else 0, 3);
        enc.setAddr(if (mat.hasSv()) mat.sv_f16.gpu_addr else 0, 4);
        enc.setRef(x_ref, 5);
        enc.setRef(y_ref, 6);
        enc.setAddr(if (mat.isPerRowblkRate()) mat.rowblk_rates_u8.gpu_addr else 0, 7);
        enc.setAddr(if (mat.isPerRowblkRate()) mat.rowblk_word_offs_u64.gpu_addr else 0, 8);
        enc.setValue(gp, 9);
        enc.dispatchGroups(mat.R / 128, rows, 1);
    }

    pub fn dispatchLinear(self: *const Model, enc: *gpu.Encoder, x_ref: BufferRef, lw: LinearWeight, y_ref: BufferRef, rows: u32, x_is_f16_ready: bool) bool {
        if (rows == 1) {
            switch (lw.kind) {
                .f16 => {
                    enc.setPipeline(self.p.gemv_f16.?);
                    enc.setRef(x_ref, 0);
                    enc.setRef(lw.w, 1);
                    enc.setRef(y_ref, 2);
                    enc.setU32Pair(lw.k, lw.n, 3);
                    enc.dispatchGroups(ceilDiv(lw.n, kmath.GEMV_ROWS_PER_WG), 1, 1);
                },
                .bf16 => {
                    enc.setPipeline(self.p.gemv_bf16.?);
                    enc.setRef(x_ref, 0);
                    enc.setRef(lw.w, 1);
                    enc.setRef(y_ref, 2);
                    enc.setU32Pair(lw.k, lw.n, 3);
                    enc.dispatchGroups(ceilDiv(lw.n, kmath.GEMV_ROWS_PER_WG), 1, 1);
                },
                .qk4 => {
                    enc.setPipeline(self.p.gemv_qk4.?);
                    enc.setRef(x_ref, 0);
                    enc.setRef(lw.w, 1);
                    enc.setRef(y_ref, 2);
                    enc.setU32Pair(lw.k, lw.n, 3);
                    enc.dispatchGroups(ceilDiv(lw.n, kpack.QK4_ROWS_PER_WG), 1, 1);
                },
                .tfq3 => {
                    var in_ref = x_ref;
                    if (lw.fwht_rotated) {
                        const xrot = self.tfq3_xrot_buf.?;
                        const n_blks = lw.k / kmath.FWHT_BLOCK_SIZE;
                        enc.setPipeline(self.p.fwht128.?);
                        enc.setRef(x_ref, 0);
                        enc.setBuffer(xrot, 0, 1);
                        enc.setU32Pair(n_blks, 0, 2);
                        enc.dispatchGroups(n_blks, 1, 1);
                        enc.barrier();
                        in_ref = xrot.view(0);
                    }
                    enc.setPipeline(self.p.gemv_tfq3[tfq3BitIndex(lw.bits).?].?);
                    enc.setRef(in_ref, 0);
                    enc.setRef(lw.w, 1);
                    enc.setRef(lw.scales, 2);
                    enc.setRef(lw.biases, 3);
                    enc.setRef(y_ref, 4);
                    enc.setU32Pair(lw.k, lw.n, 5);
                    enc.dispatchGroups(ceilDiv(lw.n, kmath.GEMV_ROWS_PER_WG), 1, 1);
                },
                .tfq5 => {
                    self.dispatchTfq5Gemv(enc, x_ref, lw, y_ref, 1);
                },
                .q4 => {
                    const gi = gsIndex(lw.group_size).?;
                    const bi: usize = if (lw.scale_is_bf16) 1 else 0;
                    enc.setPipeline(self.p.gemv_q4[gi][bi].?);
                    enc.setRef(x_ref, 0);
                    enc.setRef(lw.w, 1);
                    enc.setRef(lw.scales, 2);
                    enc.setRef(lw.biases, 3);
                    enc.setRef(y_ref, 4);
                    enc.setU32Pair(lw.k, lw.n, 5);
                    enc.dispatchGroups(ceilDiv(lw.n, kmath.GEMV_ROWS_PER_WG), 1, 1);
                },
                .q8 => {
                    const gi = gsIndex(lw.group_size).?;
                    const bi: usize = if (lw.scale_is_bf16) 1 else 0;
                    enc.setPipeline(self.p.gemv_q8[gi][bi].?);
                    enc.setRef(x_ref, 0);
                    enc.setRef(lw.w, 1);
                    enc.setRef(lw.scales, 2);
                    enc.setRef(lw.biases, 3);
                    enc.setRef(y_ref, 4);
                    enc.setU32Pair(lw.k, lw.n, 5);
                    enc.dispatchGroups(ceilDiv(lw.n, kmath.GEMV_ROWS_PER_WG), 1, 1);
                },
            }
            return false;
        }

        // Batched M > 1 prefill path using fused WMMA kernels (zero temp weight buffer).
        switch (lw.kind) {
            .qk4 => {
                const tier = self.selectQk4Tier(rows);
                switch (tier) {
                    .wmma_128x64_v4 => {
                        const xf16 = self.x_f16_buf.?;
                        if (!x_is_f16_ready) {
                            const x_elems = rows * lw.k;
                            enc.setPipeline(self.p.f32_to_f16.?);
                            enc.setRef(x_ref, 0);
                            enc.setBuffer(xf16, 0, 1);
                            enc.setU32Pair(x_elems, 0, 2);
                            enc.dispatchGroups(ceilDiv(x_elems, kops.conv_elems_per_wg), 1, 1);
                            enc.barrier();
                        }
                        enc.setPipeline(self.p.gemm_wmma_128x64_qk4_256_k64_v4.?);
                        enc.setBuffer(xf16, 0, 0);
                        enc.setRef(lw.w, 1);
                        enc.setRef(y_ref, 2);
                        enc.setU32Pair(rows, lw.n, 3);
                        enc.setU32Pair(lw.k, 0, 4);
                        enc.dispatchGroups(ceilDiv(lw.n, kprefill.WMMA_TILE_N), ceilDiv(rows, kprefill.WMMA_TILE_M128), 1);
                        return true;
                    },
                    .wmma_m16_v4, .wmma_m16 => {
                        const m16_pipe = if (tier == .wmma_m16_v4) self.p.gemm_wmma_qk4_m16_v4.? else self.p.gemm_wmma_qk4_m16.?;
                        const xf16 = self.x_f16_buf.?;
                        if (!x_is_f16_ready) {
                            const x_elems = rows * lw.k;
                            enc.setPipeline(self.p.f32_to_f16.?);
                            enc.setRef(x_ref, 0);
                            enc.setBuffer(xf16, 0, 1);
                            enc.setU32Pair(x_elems, 0, 2);
                            enc.dispatchGroups(ceilDiv(x_elems, kops.conv_elems_per_wg), 1, 1);
                            enc.barrier();
                        }
                        const split_k = self.pickSplitK(lw, rows);
                        if (split_k > 1) {
                            const sk_buf = self.splitk_buf.?;
                            enc.setPipeline(m16_pipe);
                            enc.setBuffer(xf16, 0, 0);
                            enc.setRef(lw.w, 1);
                            enc.setBuffer(sk_buf, 0, 2);
                            enc.setU32Pair(rows, lw.n, 3);
                            enc.setU32Pair(lw.k, split_k, 4);
                            enc.dispatchGroups(ceilDiv(lw.n, kpack.WMMA_TILE_N), ceilDiv(rows, kpack.WMMA_M16_TILE_M), split_k);
                            enc.barrier();
                            const total_elems = rows * lw.n;
                            enc.setPipeline(self.p.splitk_reduce.?);
                            enc.setBuffer(sk_buf, 0, 0);
                            enc.setRef(y_ref, 1);
                            enc.setU32Pair(total_elems, split_k, 2);
                            enc.dispatchGroups(ceilDiv(total_elems, kpack.SPLITK_REDUCE_WG_SIZE), 1, 1);
                            enc.barrier();
                        } else {
                            enc.setPipeline(m16_pipe);
                            enc.setBuffer(xf16, 0, 0);
                            enc.setRef(lw.w, 1);
                            enc.setRef(y_ref, 2);
                            enc.setU32Pair(rows, lw.n, 3);
                            enc.setU32Pair(lw.k, 1, 4);
                            enc.dispatchGroups(ceilDiv(lw.n, kpack.WMMA_TILE_N), ceilDiv(rows, kpack.WMMA_M16_TILE_M), 1);
                        }
                        return true;
                    },
                    .wmma_m64 => {
                        const xf16 = self.x_f16_buf.?;
                        if (!x_is_f16_ready) {
                            const x_elems = rows * lw.k;
                            enc.setPipeline(self.p.f32_to_f16.?);
                            enc.setRef(x_ref, 0);
                            enc.setBuffer(xf16, 0, 1);
                            enc.setU32Pair(x_elems, 0, 2);
                            enc.dispatchGroups(ceilDiv(x_elems, kops.conv_elems_per_wg), 1, 1);
                            enc.barrier();
                        }
                        enc.setPipeline(self.p.gemm_wmma_qk4.?);
                        enc.setBuffer(xf16, 0, 0);
                        enc.setRef(lw.w, 1);
                        enc.setRef(y_ref, 2);
                        enc.setU32Pair(rows, lw.n, 3);
                        enc.setU32Pair(lw.k, 0, 4);
                        enc.dispatchGroups(ceilDiv(lw.n, kpack.WMMA_TILE_N), ceilDiv(rows, kpack.WMMA_TILE_M), 1);
                        return true;
                    },
                    .gemm_m8 => {
                        enc.setPipeline(self.p.gemm_qk4_m8.?);
                        enc.setRef(x_ref, 0);
                        enc.setRef(lw.w, 1);
                        enc.setRef(y_ref, 2);
                        enc.setU32Pair(lw.k, lw.n, 3);
                        enc.setU32Pair(rows, 0, 4);
                        enc.dispatchGroups(ceilDiv(lw.n, kpack.QK4_ROWS_PER_WG), ceilDiv(rows, kpack.QK4_GEMM_M_TILE), 1);
                        return false;
                    },
                    .gemv, .gemv_loop => {
                        enc.setPipeline(self.p.gemv_qk4.?);
                        const x_stride: usize = @as(usize, lw.k) * 4;
                        const y_stride: usize = @as(usize, lw.n) * 4;
                        const gx = ceilDiv(lw.n, kpack.QK4_ROWS_PER_WG);
                        for (0..rows) |r| {
                            enc.setRef(x_ref.at(r * x_stride), 0);
                            enc.setRef(lw.w, 1);
                            enc.setRef(y_ref.at(r * y_stride), 2);
                            enc.setU32Pair(lw.k, lw.n, 3);
                            enc.dispatchGroups(gx, 1, 1);
                        }
                        return false;
                    },
                }
            },
            .tfq3 => {
                var in_ref = x_ref;
                if (lw.fwht_rotated) {
                    const xrot = self.tfq3_xrot_buf.?;
                    const n_blks = rows * (lw.k / kmath.FWHT_BLOCK_SIZE);
                    enc.setPipeline(self.p.fwht128.?);
                    enc.setRef(x_ref, 0);
                    enc.setBuffer(xrot, 0, 1);
                    enc.setU32Pair(n_blks, 0, 2);
                    enc.dispatchGroups(n_blks, 1, 1);
                    enc.barrier();
                    in_ref = xrot.view(0);
                }
                enc.setPipeline(self.p.gemv_tfq3[tfq3BitIndex(lw.bits).?].?);
                const x_stride: usize = @as(usize, lw.k) * 4;
                const y_stride: usize = @as(usize, lw.n) * 4;
                const gx = ceilDiv(lw.n, kmath.GEMV_ROWS_PER_WG);
                for (0..rows) |r| {
                    enc.setRef(in_ref.at(r * x_stride), 0);
                    enc.setRef(lw.w, 1);
                    enc.setRef(lw.scales, 2);
                    enc.setRef(lw.biases, 3);
                    enc.setRef(y_ref.at(r * y_stride), 4);
                    enc.setU32Pair(lw.k, lw.n, 5);
                    enc.dispatchGroups(gx, 1, 1);
                }
                return false;
            },
            .tfq5 => {
                self.dispatchTfq5Gemv(enc, x_ref, lw, y_ref, rows);
                return false;
            },
            .q4 => {
                const gi = gsIndex(lw.group_size).?;
                const bi: usize = if (lw.scale_is_bf16) 1 else 0;
                if (rows >= 4 and self.p.gemm_wmma_q4[gi][bi] != null and self.x_f16_buf != null and (lw.k % 8) == 0) {
                    const xf16 = self.x_f16_buf.?;
                    if (!x_is_f16_ready) {
                        const x_elems = rows * lw.k;
                        enc.setPipeline(self.p.f32_to_f16.?);
                        enc.setRef(x_ref, 0);
                        enc.setBuffer(xf16, 0, 1);
                        enc.setU32Pair(x_elems, 0, 2);
                        enc.dispatchGroups(ceilDiv(x_elems, kops.conv_elems_per_wg), 1, 1);
                        enc.barrier();
                    }
                    enc.setPipeline(self.p.gemm_wmma_q4[gi][bi].?);
                    enc.setBuffer(xf16, 0, 0);
                    enc.setRef(lw.w, 1);
                    enc.setRef(lw.scales, 2);
                    enc.setRef(lw.biases, 3);
                    enc.setRef(y_ref, 4);
                    enc.setU32Pair(rows, lw.n, 5);
                    enc.setU32Pair(lw.k, 0, 6);
                    enc.dispatchGroups(ceilDiv(lw.n, kmath.GEMM_F16_TILE_N), ceilDiv(rows, kmath.GEMM_F16_TILE_M), 1);
                    return true;
                }
                enc.setPipeline(self.p.gemm_q4[gi][bi].?);
                enc.setRef(x_ref, 0);
                enc.setRef(lw.w, 1);
                enc.setRef(lw.scales, 2);
                enc.setRef(lw.biases, 3);
                enc.setRef(y_ref, 4);
                enc.setU32Pair(lw.k, lw.n, 5);
                enc.setU32Pair(rows, 0, 6);
                enc.dispatchGroups(ceilDiv(lw.n, kmath.GEMM_Q4_TILE_N), ceilDiv(rows, kmath.GEMM_Q4_TILE_M), 1);
                return false;
            },
            .f16 => {
                const xf16 = self.x_f16_buf.?;
                if (!x_is_f16_ready) {
                    const x_elems = rows * lw.k;
                    enc.setPipeline(self.p.f32_to_f16.?);
                    enc.setRef(x_ref, 0);
                    enc.setBuffer(xf16, 0, 1);
                    enc.setU32Pair(x_elems, 0, 2);
                    enc.dispatchGroups(ceilDiv(x_elems, kops.conv_elems_per_wg), 1, 1);
                    enc.barrier();
                }
                if (rows >= 4 and self.p.gemm_wmma_f16_nt != null) {
                    enc.setPipeline(self.p.gemm_wmma_f16_nt.?);
                    enc.setBuffer(xf16, 0, 0);
                    enc.setRef(lw.w, 1);
                    enc.setRef(y_ref, 2);
                    enc.setU32Pair(rows, lw.n, 3);
                    enc.setU32Pair(lw.k, 0, 4);
                    enc.dispatchGroups(ceilDiv(lw.n, kmath.GEMM_F16_TILE_N), ceilDiv(rows, kmath.GEMM_F16_TILE_M), 1);
                } else {
                    enc.setPipeline(self.p.gemm_simd_f16.?);
                    enc.setBuffer(xf16, 0, 0);
                    enc.setRef(lw.w, 1);
                    enc.setRef(y_ref, 2);
                    enc.setU32Pair(rows, lw.n, 3);
                    enc.setU32Pair(lw.k, 1, 4);
                    enc.dispatchGroups(ceilDiv(lw.n, kmath.GEMM_F16_TILE_N), ceilDiv(rows, kmath.GEMM_F16_TILE_M), 1);
                }
                return true;
            },
            .bf16 => {
                if (rows >= 4 and self.p.gemm_wmma_bf16 != null and self.x_f16_buf != null) {
                    const xf16 = self.x_f16_buf.?;
                    if (!x_is_f16_ready) {
                        const x_elems = rows * lw.k;
                        enc.setPipeline(self.p.f32_to_f16.?);
                        enc.setRef(x_ref, 0);
                        enc.setBuffer(xf16, 0, 1);
                        enc.setU32Pair(x_elems, 0, 2);
                        enc.dispatchGroups(ceilDiv(x_elems, kops.conv_elems_per_wg), 1, 1);
                        enc.barrier();
                    }
                    enc.setPipeline(self.p.gemm_wmma_bf16.?);
                    enc.setBuffer(xf16, 0, 0);
                    enc.setRef(lw.w, 1);
                    enc.setRef(y_ref, 2);
                    enc.setU32Pair(rows, lw.n, 3);
                    enc.setU32Pair(lw.k, 0, 4);
                    enc.dispatchGroups(ceilDiv(lw.n, kmath.GEMM_F16_TILE_N), ceilDiv(rows, kmath.GEMM_F16_TILE_M), 1);
                    return true;
                }
                enc.setPipeline(self.p.gemv_bf16.?);
                const x_stride: usize = @as(usize, lw.k) * 4;
                const y_stride: usize = @as(usize, lw.n) * 4;
                const gx = ceilDiv(lw.n, kmath.GEMV_ROWS_PER_WG);
                for (0..rows) |r| {
                    enc.setRef(x_ref.at(r * x_stride), 0);
                    enc.setRef(lw.w, 1);
                    enc.setRef(y_ref.at(r * y_stride), 2);
                    enc.setU32Pair(lw.k, lw.n, 3);
                    enc.dispatchGroups(gx, 1, 1);
                }
                return false;
            },
            .q8 => {
                const gi = gsIndex(lw.group_size).?;
                const bi: usize = if (lw.scale_is_bf16) 1 else 0;
                if (rows >= 4 and self.p.gemm_wmma_q8[gi][bi] != null and self.x_f16_buf != null and (lw.k % 8) == 0) {
                    const xf16 = self.x_f16_buf.?;
                    if (!x_is_f16_ready) {
                        const x_elems = rows * lw.k;
                        enc.setPipeline(self.p.f32_to_f16.?);
                        enc.setRef(x_ref, 0);
                        enc.setBuffer(xf16, 0, 1);
                        enc.setU32Pair(x_elems, 0, 2);
                        enc.dispatchGroups(ceilDiv(x_elems, kops.conv_elems_per_wg), 1, 1);
                        enc.barrier();
                    }
                    enc.setPipeline(self.p.gemm_wmma_q8[gi][bi].?);
                    enc.setBuffer(xf16, 0, 0);
                    enc.setRef(lw.w, 1);
                    enc.setRef(lw.scales, 2);
                    enc.setRef(lw.biases, 3);
                    enc.setRef(y_ref, 4);
                    enc.setU32Pair(rows, lw.n, 5);
                    enc.setU32Pair(lw.k, 0, 6);
                    enc.dispatchGroups(ceilDiv(lw.n, kmath.GEMM_F16_TILE_N), ceilDiv(rows, kmath.GEMM_F16_TILE_M), 1);
                    return true;
                }
                enc.setPipeline(self.p.gemv_q8[gi][bi].?);
                const x_stride: usize = @as(usize, lw.k) * 4;
                const y_stride: usize = @as(usize, lw.n) * 4;
                const gx = ceilDiv(lw.n, kmath.GEMV_ROWS_PER_WG);
                for (0..rows) |r| {
                    enc.setRef(x_ref.at(r * x_stride), 0);
                    enc.setRef(lw.w, 1);
                    enc.setRef(lw.scales, 2);
                    enc.setRef(lw.biases, 3);
                    enc.setRef(y_ref.at(r * y_stride), 4);
                    enc.setU32Pair(lw.k, lw.n, 5);
                    enc.dispatchGroups(gx, 1, 1);
                }
                return false;
            },
        }
    }

    fn dispatchMoeExpert(
        self: *const Model,
        enc: *gpu.Encoder,
        x_ref: BufferRef,
        ew: StackedExpertWeight,
        ids_ref: BufferRef,
        y_ref: BufferRef,
        rows: u32,
        top_k: u32,
        flags: u32,
    ) void {
        const gx = ceilDiv(ew.n, kmoe.MOE_GEMV_ROWS_PER_WG);
        switch (ew.storage) {
            .qk4 => {
                enc.setPipeline(self.p.moe_gemv_qk4.?);
                enc.setRef(x_ref, 0);
                enc.setRef(ew.w, 1);
                enc.setRef(ids_ref, 2);
                enc.setRef(y_ref, 3);
                enc.setU32Pair(ew.k, ew.n, 4);
                enc.setU32Pair(top_k, flags, 5);
                enc.dispatchGroups(gx, top_k, rows);
            },
            .q4 => {
                const gi = gsIndex(ew.group_size).?;
                const bi: usize = if (ew.scale_is_bf16) 1 else 0;
                enc.setPipeline(self.p.moe_gemv_q4[gi][bi].?);
                enc.setRef(x_ref, 0);
                enc.setRef(ew.w, 1);
                enc.setRef(ew.scales, 2);
                enc.setRef(ew.biases, 3);
                enc.setRef(ids_ref, 4);
                enc.setRef(y_ref, 5);
                enc.setU32Pair(ew.k, ew.n, 6);
                enc.setU32Pair(top_k, flags, 7);
                enc.dispatchGroups(gx, top_k, rows);
            },
            .bf16 => {
                enc.setPipeline(self.p.moe_gemv_bf16.?);
                enc.setRef(x_ref, 0);
                enc.setRef(ew.w, 1);
                enc.setRef(ids_ref, 2);
                enc.setRef(y_ref, 3);
                enc.setU32Pair(ew.k, ew.n, 4);
                enc.setU32Pair(top_k, flags, 5);
                enc.dispatchGroups(gx, top_k, rows);
            },
            .tfq5 => unreachable,
        }
    }

    fn dispatchMoeBlock(self: *const Model, enc: *gpu.Encoder, mw: MoeWeights, rows: u32) void {
        const c = self.c;
        const h: u32 = @intCast(c.hidden_size);
        const top_k: u32 = @intCast(c.num_experts_per_tok);
        const moe_inter: u32 = @intCast(c.moe_intermediate_size);

        _ = self.dispatchLinear(enc, self.normed_buf.view(0), mw.gate_proj, self.moe_logits_buf.view(0), rows, false);
        enc.barrier();

        var r_flags: u32 = 0;
        if (c.moe_use_sigmoid or mw.is_relu2) r_flags |= kmoe.MOE_ROUTE_FLAG_SIGMOID;
        if (c.norm_topk_prob) r_flags |= kmoe.MOE_ROUTE_FLAG_NORM_TOPK;
        const rp = kmoe.MoeRouteParams{
            .m = rows,
            .n_experts = @intCast(c.n_routed_experts),
            .top_k = top_k,
            .flags = r_flags,
            .n_group = @intCast(c.n_group),
            .topk_group = @intCast(c.topk_group),
            .routed_scaling_factor = c.routed_scaling_factor,
            .bias_dtype = if (mw.gate_bias) |gb| @backingInt(gb.dtype) else 0,
        };
        enc.setPipeline(self.p.moe_router_topk.?);
        enc.setBuffer(self.moe_logits_buf, 0, 0);
        enc.setAddr(if (mw.gate_bias) |gb| gb.ref.gpu_addr else 0, 1);
        enc.setBuffer(self.moe_ids_buf, 0, 2);
        enc.setBuffer(self.moe_weights_buf, 0, 3);
        enc.setValue(rp, 4);
        enc.dispatchGroups(rows, 1, 1);
        enc.barrier();

        self.dispatchMoeExpert(enc, self.normed_buf.view(0), mw.fc1_or_gate, self.moe_ids_buf.view(0), self.moe_gate_buf.view(0), rows, top_k, 0);
        if (mw.up) |up_e| {
            self.dispatchMoeExpert(enc, self.normed_buf.view(0), up_e, self.moe_ids_buf.view(0), self.moe_up_buf.view(0), rows, top_k, 0);
        }
        enc.barrier();

        const act_elems = rows * top_k * moe_inter;
        const act_mode: u32 = if (mw.is_relu2) kmoe.MOE_ACT_RELU2 else if (c.use_geglu) kmoe.MOE_ACT_GEGLU else kmoe.MOE_ACT_SWIGLU;
        enc.setPipeline(self.p.moe_act_mul.?);
        enc.setBuffer(self.moe_gate_buf, 0, 0);
        enc.setAddr(if (mw.up != null) self.moe_up_buf.gpu_addr else 0, 1);
        enc.setBuffer(self.moe_act_buf, 0, 2);
        enc.setU32Pair(act_elems, act_mode, 3);
        enc.dispatchGroups(ceilDiv(act_elems, kmoe.VEC_WG_SIZE), 1, 1);
        enc.barrier();

        self.dispatchMoeExpert(enc, self.moe_act_buf.view(0), mw.down, self.moe_ids_buf.view(0), self.moe_out_buf.view(0), rows, top_k, kmoe.MOE_GEMV_FLAG_PER_SLOT_X);
        enc.barrier();

        if (mw.has_shared) {
            var sd_used_f16 = false;
            if (mw.shared_gate) |sg| {
                const su = mw.shared_up.?;
                const sd = mw.shared_down.?;
                const sh_i = sg.n;
                self.dispatchLinearGroup(enc, self.normed_buf.view(0), &.{
                    .{ .lw = sg, .y_ref = self.mlp_gate_buf.view(0) },
                    .{ .lw = su, .y_ref = self.mlp_up_buf.view(0) },
                }, rows);
                enc.barrier();
                const sh_elems = rows * sh_i;
                enc.setPipeline(self.p.mlp_act);
                enc.setBuffer(self.mlp_gate_buf, 0, 0);
                enc.setBuffer(self.mlp_up_buf, 0, 1);
                enc.setBuffer(self.act_buf, 0, 2);
                enc.setU32Pair(sh_elems, 0, 3);
                enc.dispatchGroups(ceilDiv(sh_elems, kops.vec_wg_size), 1, 1);
                enc.barrier();
                sd_used_f16 = self.dispatchLinear(enc, self.act_buf.view(0), sd, self.moe_shared_out_buf.view(0), rows, false);
            } else if (mw.shared_up) |su| {
                const sd = mw.shared_down.?;
                _ = self.dispatchLinear(enc, self.normed_buf.view(0), su, self.mlp_gate_buf.view(0), rows, false);
                enc.barrier();
                const sh_elems = rows * su.n;
                enc.setPipeline(self.p.moe_act_mul.?);
                enc.setBuffer(self.mlp_gate_buf, 0, 0);
                enc.setAddr(0, 1);
                enc.setBuffer(self.act_buf, 0, 2);
                enc.setU32Pair(sh_elems, kmoe.MOE_ACT_RELU2, 3);
                enc.dispatchGroups(ceilDiv(sh_elems, kmoe.VEC_WG_SIZE), 1, 1);
                enc.barrier();
                sd_used_f16 = self.dispatchLinear(enc, self.act_buf.view(0), sd, self.moe_shared_out_buf.view(0), rows, false);
            }
            if (mw.shared_gate_vec) |sgv| {
                if (sd_used_f16) enc.barrier();
                _ = self.dispatchLinear(enc, self.normed_buf.view(0), sgv, self.moe_shared_gate_buf.view(0), rows, false);
            }
            enc.barrier();
        }

        enc.setPipeline(self.p.moe_weighted_combine.?);
        enc.setBuffer(self.moe_out_buf, 0, 0);
        enc.setBuffer(self.moe_weights_buf, 0, 1);
        enc.setAddr(if (mw.has_shared) self.moe_shared_out_buf.gpu_addr else 0, 2);
        enc.setAddr(if (mw.shared_gate_vec != null) self.moe_shared_gate_buf.gpu_addr else 0, 3);
        enc.setBuffer(self.delta_buf, 0, 4);
        enc.setU32Pair(h, top_k, 5);
        enc.setU32Pair(rows, 0, 6);
        enc.dispatchGroups(ceilDiv(h, kmoe.VEC_WG_SIZE), rows, 1);
        enc.barrier();
    }

    fn dispatchRmsNorm(self: *const Model, enc: *gpu.Encoder, x_ref: BufferRef, w: NormWeight, out_ref: BufferRef, dim: u32, rows: u32, plus_one: bool) void {
        enc.setPipeline(self.p.rms_norm[@backingInt(w.dtype)].?);
        enc.setRef(x_ref, 0);
        enc.setRef(w.ref, 1);
        enc.setRef(out_ref, 2);
        enc.setU32Pair(dim, rows, 3);
        enc.setF32U32(self.c.rms_eps, if (plus_one) kops.RMS_FLAG_PLUS_ONE else 0, 4);
        enc.dispatchGroups(rows, 1, 1);
    }

    fn dispatchAddRmsNorm(self: *const Model, enc: *gpu.Encoder, a_ref: BufferRef, b_ref: BufferRef, w: NormWeight, out_norm: BufferRef, out_sum_addr: u64, dim: u32, rows: u32, plus_one: bool) void {
        enc.setPipeline(self.p.add_rms_norm[@backingInt(w.dtype)].?);
        enc.setRef(a_ref, 0);
        enc.setRef(b_ref, 1);
        enc.setRef(w.ref, 2);
        enc.setRef(out_norm, 3);
        enc.setAddr(out_sum_addr, 4);
        enc.setU32Pair(dim, rows, 5);
        enc.setF32U32(self.c.rms_eps, if (plus_one) kops.RMS_FLAG_PLUS_ONE else 0, 6);
        enc.dispatchGroups(rows, 1, 1);
    }

    fn dispatchBiasAdd(self: *const Model, enc: *gpu.Encoder, x_ref: BufferRef, bias: NormWeight, cols: u32, rows: u32) void {
        enc.setPipeline(self.p.bias_add.?);
        enc.setRef(x_ref, 0);
        enc.setRef(bias.ref, 1);
        enc.setU32Pair(cols, rows, 2);
        enc.setU32Pair(@backingInt(bias.dtype), 0, 3);
        enc.dispatchGroups(ceilDiv(cols, kops.vec_wg_size), rows, 1);
    }

    fn captureTapIfNeeded(self: *const Model, enc: *gpu.Encoder, li: usize, rows: u32) void {
        const tb = self.taps_buf orelse return;
        const cp = self.p.copy_f32 orelse return;
        for (0..self.num_tap_layers) |ti| {
            if (self.tap_layers[ti] == li) {
                const count = rows * @as(u32, @intCast(self.c.hidden_size));
                enc.setPipeline(cp);
                enc.setBuffer(self.h_buf, 0, 0);
                enc.setBuffer(tb, ti * self.taps_layer_stride, 1);
                enc.setU32Pair(count, 0, 2);
                enc.dispatchGroups(ceilDiv(count, kpack.CAST_WG_SIZE), 1, 1);
                enc.barrier();
            }
        }
    }

    fn forwardErgoLayers(self: *const Model, enc: *gpu.Encoder, rows: u32, want_logits: bool, all_row_logits: bool) void {
        const c = self.c;
        const ep = &self.p.ergo_pipes.?;
        const h: u32 = @intCast(c.hidden_size);
        const inter: u32 = @intCast(c.intermediate_size);
        const l_hd: u32 = @intCast(c.head_dim);
        const l_kv: u32 = @intCast(c.num_kv_heads);
        const top_k: u32 = @intCast(c.num_experts_per_tok);
        const moe_inter: u32 = @intCast(c.moe_intermediate_size);

        // Entry RMSNorm (eps=1e-12, BF16-rounded) leaving h_buf in lossless FP32.
        enc.setPipeline(ep.rms_norm_bf16);
        enc.setBuffer(self.h_buf, 0, 0);
        enc.setRef(self.w.layers[0].input_norm.ref, 1);
        enc.setBuffer(self.normed_buf, 0, 2);
        enc.setU32Pair(h, rows, 3);
        enc.setF32U32(c.rms_eps, @backingInt(self.w.layers[0].input_norm.dtype), 4);
        enc.dispatchGroups(rows, 1, 1);
        enc.barrier();

        for (0..c.num_layers) |li| {
            const lw = self.w.layers[li];
            const elw = self.w.ergo_layers[li];
            const k_cache_ref = self.k_cache_buf.view(li * self.kv_layer_stride);
            const v_cache_ref = self.v_cache_buf.view(li * self.kv_layer_stride);
            const is_local = c.layer_is_sliding[li];
            const l_sw: u32 = if (is_local) @intCast(c.sliding_window) else 0;

            // 1. Attention: wqkv -> QK-norm + interleaved RoPE (local) / NoPE (global) -> GQA -> wo
            _ = self.dispatchLinear(enc, self.normed_buf.view(0), elw.wqkv, self.ergo_qkv_buf.view(0), rows, false);
            enc.barrier();

            const qk_flags: u32 = (if (is_local) kergo.ERGO_QK_FLAG_IS_LOCAL else 0) | kergo.ERGO_QK_FLAG_ROUND_BF16;
            const qkp = kergo.ErgoQkRopeParams{
                .n_heads = @intCast(c.num_heads),
                .n_kv_heads = l_kv,
                .head_dim = l_hd,
                .pos = self.pos,
                .rows = rows,
                .ring_size = 0,
                .flags = qk_flags,
                .norm_dtype = @backingInt(elw.q_norm.dtype),
                .rope_theta = @floatCast(c.rope_theta),
                .eps = c.rms_eps,
            };
            enc.setPipeline(ep.qk_norm_rope);
            enc.setBuffer(self.ergo_qkv_buf, 0, 0);
            enc.setBuffer(self.q_buf, 0, 1);
            enc.setRef(k_cache_ref, 2);
            enc.setRef(v_cache_ref, 3);
            enc.setRef(elw.q_norm.ref, 4);
            enc.setRef(elw.k_norm.ref, 5);
            enc.setRef(self.w.inv_freq, 6);
            enc.setValue(qkp, 7);
            enc.dispatchGroups(@as(u32, @intCast(c.num_heads)) + l_kv, rows, 1);
            enc.barrier();

            const scale = ergo.attentionScale(c.head_dim, is_local, c.global_attention_scale);
            const ap = kops.AttnParams{
                .n_heads = @intCast(c.num_heads),
                .n_kv_heads = l_kv,
                .head_dim = l_hd,
                .kv_len = self.pos + rows,
                .max_seq = self.max_context,
                .sliding_window = l_sw,
                .scale = scale,
                .softcap = 0.0,
            };
            if (rows == 1) {
                enc.setPipeline(self.p.gqa_decode_attn.?);
                enc.setBuffer(self.q_buf, 0, 0);
                enc.setRef(k_cache_ref, 1);
                enc.setRef(v_cache_ref, 2);
                enc.setBuffer(self.act_buf, 0, 3);
                enc.setAddr(0, 4);
                enc.setValue(ap, 5);
                enc.setU32Pair(0, 0, 7);
                enc.dispatchGroups(@intCast(c.num_heads), 1, 1);
            } else {
                enc.setPipeline(self.p.gqa_prefill_attn.?);
                enc.setBuffer(self.q_buf, 0, 0);
                enc.setRef(k_cache_ref, 1);
                enc.setRef(v_cache_ref, 2);
                enc.setBuffer(self.act_buf, 0, 3);
                enc.setAddr(0, 4);
                enc.setValue(ap, 5);
                enc.setU32Pair(self.pos, rows, 6);
                enc.setU32Pair(0, 0, 7);
                enc.dispatchGroups(@intCast(c.num_heads), rows, 1);
            }
            enc.barrier();

            _ = self.dispatchLinear(enc, self.act_buf.view(0), elw.wo, self.delta_buf.view(0), rows, false);
            enc.barrier();

            // 2. Post-attention gated spherical ErgoResidual + pre-FFN RMSNorm (FP32 residual preserved!)
            const attn_rp = kergo.ErgoResidualNormParams{
                .hidden = h,
                .rows = rows,
                .eps = c.rms_eps,
                .flags = kergo.ERGO_RES_FLAG_ROUND_NEXT_BF16,
                .post_w_dtype = @backingInt(lw.post_attn_norm.dtype),
                .next_w_dtype = @backingInt(lw.pre_ff_norm.?.dtype),
                .shared_scale_dtype = 2,
            };
            enc.setPipeline(ep.residual_norm);
            enc.setBuffer(self.delta_buf, 0, 0);
            enc.setBuffer(self.h_buf, 0, 1);
            enc.setRef(lw.post_attn_norm.ref, 2);
            enc.setRef(elw.post_attn_res.alpha, 3);
            enc.setRef(elw.post_attn_res.beta, 4);
            enc.setRef(lw.pre_ff_norm.?.ref, 5);
            enc.setBuffer(self.normed_buf, 0, 6);
            enc.setAddr(0, 7);
            enc.setAddr(0, 8);
            enc.setValue(attn_rp, 9);
            enc.dispatchGroups(rows, 1, 1);
            enc.barrier();

            // 3. FFN: Layer 0 dense non-gated ReLU^2, Layers 1..63 Ergo MoE + BF16 shared expert
            if (!lw.is_moe) {
                _ = self.dispatchLinear(enc, self.normed_buf.view(0), lw.up_proj.?, self.mlp_up_buf.view(0), rows, false);
                enc.barrier();

                const n_elems = rows * inter;
                enc.setPipeline(ep.relu2);
                enc.setBuffer(self.mlp_up_buf, 0, 0);
                enc.setBuffer(self.mlp_up_buf, 0, 1);
                enc.setU32Pair(n_elems, kergo.ERGO_RELU2_FLAG_ROUND_BF16, 2);
                enc.dispatchGroups(ceilDiv(n_elems, kergo.WG_SIZE), 1, 1);
                enc.barrier();

                _ = self.dispatchLinear(enc, self.mlp_up_buf.view(0), lw.down_proj, self.delta_buf.view(0), rows, false);
                enc.barrier();
            } else {
                const mw = lw.moe;

                // 3a. Router logits + sigmoid + router_bias top-k selection
                _ = self.dispatchLinear(enc, self.normed_buf.view(0), mw.gate_proj, self.moe_logits_buf.view(0), rows, false);
                enc.barrier();

                const rtp = kergo.ErgoRouterParams{
                    .num_experts = @intCast(c.n_routed_experts),
                    .top_k = top_k,
                    .rows = rows,
                    .bias_dtype = if (mw.gate_bias) |gb| @backingInt(gb.dtype) else 0,
                    .routed_scaling_factor = c.routed_scaling_factor,
                };
                enc.setPipeline(ep.sigmoid_topk_router);
                enc.setBuffer(self.moe_logits_buf, 0, 0);
                enc.setAddr(if (mw.gate_bias) |gb| gb.ref.gpu_addr else 0, 1);
                enc.setBuffer(self.moe_ids_buf, 0, 2);
                enc.setBuffer(self.moe_weights_buf, 0, 3);
                enc.setValue(rtp, 4);
                enc.dispatchGroups(rows, 1, 1);
                enc.barrier();

                // 3b. Routed experts (native TFQ5 2-proj MoE or BF16 fallback)
                if (elw.tfq5_moe) |ml| {
                    const store = &self.w.tfq5_store.?;
                    const mp = ktfq5.Tfq5MoeParams{
                        .hidden = ml.hidden_size,
                        .inter = ml.moe_inter,
                        .orig_hidden = ml.orig_hidden,
                        .orig_inter = ml.orig_inter,
                        .num_experts = ml.num_experts,
                        .top_k = top_k,
                        .rows = rows,
                        .flags = ktfq5.TFQ5_MOE_FLAG_ROUND_BF16,
                        .eps = c.rms_eps,
                        .scale_dtype = @backingInt(elw.expert_output_norm.?.dtype),
                    };
                    const su_sv_addr: u64 = if (ml.su_sv_buf) |b| b.gpu_addr else 0;

                    enc.setPipeline(ep.tfq5_moe_up_relu2.?);
                    enc.setBuffer(ml.weights_buf, 0, 0);
                    enc.setBuffer(ml.scales_buf, 0, 1);
                    enc.setAddr(su_sv_addr, 2);
                    enc.setBuffer(ml.metas_buf, 0, 3);
                    enc.setBuffer(store.tables.lut_fp16_buf, 0, 4);
                    enc.setBuffer(self.normed_buf, 0, 5);
                    enc.setBuffer(self.moe_ids_buf, 0, 6);
                    enc.setBuffer(self.moe_act_buf, 0, 7);
                    enc.setValue(mp, 8);
                    enc.dispatchGroups(ml.moe_inter / 128, top_k, rows);
                    enc.barrier();

                    enc.setPipeline(ep.tfq5_moe_down.?);
                    enc.setBuffer(ml.weights_buf, 0, 0);
                    enc.setBuffer(ml.scales_buf, 0, 1);
                    enc.setAddr(su_sv_addr, 2);
                    enc.setBuffer(ml.metas_buf, 0, 3);
                    enc.setBuffer(store.tables.lut_fp16_buf, 0, 4);
                    enc.setBuffer(self.moe_act_buf, 0, 5);
                    enc.setBuffer(self.moe_ids_buf, 0, 6);
                    enc.setBuffer(self.moe_out_buf, 0, 7);
                    enc.setValue(mp, 8);
                    enc.dispatchGroups(ml.hidden_size / 128, top_k, rows);
                    enc.barrier();
                } else {
                    self.dispatchMoeExpert(enc, self.normed_buf.view(0), mw.fc1_or_gate, self.moe_ids_buf.view(0), self.moe_gate_buf.view(0), rows, top_k, 0);
                    enc.barrier();

                    const act_elems = rows * top_k * moe_inter;
                    enc.setPipeline(ep.relu2);
                    enc.setBuffer(self.moe_gate_buf, 0, 0);
                    enc.setBuffer(self.moe_act_buf, 0, 1);
                    enc.setU32Pair(act_elems, kergo.ERGO_RELU2_FLAG_ROUND_BF16, 2);
                    enc.dispatchGroups(ceilDiv(act_elems, kergo.WG_SIZE), 1, 1);
                    enc.barrier();

                    self.dispatchMoeExpert(enc, self.moe_act_buf.view(0), mw.down, self.moe_ids_buf.view(0), self.moe_out_buf.view(0), rows, top_k, kmoe.MOE_GEMV_FLAG_PER_SLOT_X);
                    enc.barrier();
                }

                // 3c. Per-expert output RMSNorm (eps=1e-12, BF16) BEFORE weighted top-8 FP32 sum
                const exp_norm = elw.expert_output_norm.?;
                const esp = kergo.ErgoExpertSumParams{
                    .hidden = h,
                    .num_experts = @intCast(c.n_routed_experts),
                    .top_k = top_k,
                    .rows = rows,
                    .eps = c.rms_eps,
                    .scale_dtype = @backingInt(exp_norm.dtype),
                    .round_bf16 = 1,
                };
                enc.setPipeline(ep.expert_rmsnorm_sum);
                enc.setBuffer(self.moe_out_buf, 0, 0);
                enc.setRef(exp_norm.ref, 1);
                enc.setBuffer(self.moe_ids_buf, 0, 2);
                enc.setBuffer(self.moe_weights_buf, 0, 3);
                enc.setBuffer(self.delta_buf, 0, 4);
                enc.setValue(esp, 5);
                enc.dispatchGroups(rows, 1, 1);
                enc.barrier();

                // 3d. BF16 Shared Expert (non-gated ReLU^2; output RMSNorm fused into post-FFN residual_norm)
                const su = mw.shared_up.?;
                const sd = mw.shared_down.?;
                _ = self.dispatchLinear(enc, self.normed_buf.view(0), su, self.mlp_up_buf.view(0), rows, false);
                enc.barrier();

                const sh_elems = rows * su.n;
                enc.setPipeline(ep.relu2);
                enc.setBuffer(self.mlp_up_buf, 0, 0);
                enc.setBuffer(self.mlp_up_buf, 0, 1);
                enc.setU32Pair(sh_elems, kergo.ERGO_RELU2_FLAG_ROUND_BF16, 2);
                enc.dispatchGroups(ceilDiv(sh_elems, kergo.WG_SIZE), 1, 1);
                enc.barrier();

                _ = self.dispatchLinear(enc, self.mlp_up_buf.view(0), sd, self.moe_shared_out_buf.view(0), rows, false);
                enc.barrier();
            }

            // 4. Post-FFN Residual + Shared Output RMSNorm + next layer input_norm (or final_norm)
            const has_sh = lw.is_moe;
            const sh_flag: u32 = if (has_sh) kergo.ERGO_RES_FLAG_HAS_SHARED else 0;
            const sh_scale_addr: u64 = if (has_sh) elw.shared_output_norm.?.ref.gpu_addr else 0;
            const sh_scale_dt: u32 = if (has_sh) @backingInt(elw.shared_output_norm.?.dtype) else 2;

            if (li + 1 < c.num_layers) {
                const next_w = self.w.layers[li + 1].input_norm;
                const ffn_rp = kergo.ErgoResidualNormParams{
                    .hidden = h,
                    .rows = rows,
                    .eps = c.rms_eps,
                    .flags = sh_flag | kergo.ERGO_RES_FLAG_ROUND_NEXT_BF16,
                    .post_w_dtype = @backingInt(lw.post_ff_norm.?.dtype),
                    .next_w_dtype = @backingInt(next_w.dtype),
                    .shared_scale_dtype = sh_scale_dt,
                };
                enc.setPipeline(ep.residual_norm);
                enc.setBuffer(self.delta_buf, 0, 0);
                enc.setBuffer(self.h_buf, 0, 1);
                enc.setRef(lw.post_ff_norm.?.ref, 2);
                enc.setRef(elw.post_ffn_res.alpha, 3);
                enc.setRef(elw.post_ffn_res.beta, 4);
                enc.setRef(next_w.ref, 5);
                enc.setBuffer(self.normed_buf, 0, 6);
                enc.setAddr(if (has_sh) self.moe_shared_out_buf.gpu_addr else 0, 7);
                enc.setAddr(sh_scale_addr, 8);
                enc.setValue(ffn_rp, 9);
                enc.dispatchGroups(rows, 1, 1);
                enc.barrier();
                self.captureTapIfNeeded(enc, li, rows);
            } else if (want_logits) {
                const norm_rows: u32 = if (all_row_logits) rows else 1;
                const row_off: usize = if (all_row_logits) 0 else @as(usize, rows - 1) * @as(usize, h) * 4;
                const ffn_rp = kergo.ErgoResidualNormParams{
                    .hidden = h,
                    .rows = norm_rows,
                    .eps = c.rms_eps,
                    .flags = sh_flag | kergo.ERGO_RES_FLAG_ROUND_NEXT_BF16,
                    .post_w_dtype = @backingInt(lw.post_ff_norm.?.dtype),
                    .next_w_dtype = @backingInt(self.w.final_norm.dtype),
                    .shared_scale_dtype = sh_scale_dt,
                };
                enc.setPipeline(ep.residual_norm);
                enc.setRef(self.delta_buf.view(row_off), 0);
                enc.setRef(self.h_buf.view(row_off), 1);
                enc.setRef(lw.post_ff_norm.?.ref, 2);
                enc.setRef(elw.post_ffn_res.alpha, 3);
                enc.setRef(elw.post_ffn_res.beta, 4);
                enc.setRef(self.w.final_norm.ref, 5);
                enc.setBuffer(self.normed_buf, 0, 6);
                enc.setAddr(if (has_sh) self.moe_shared_out_buf.view(row_off).gpu_addr else 0, 7);
                enc.setAddr(sh_scale_addr, 8);
                enc.setValue(ffn_rp, 9);
                enc.dispatchGroups(norm_rows, 1, 1);
                enc.barrier();
                if (self.taps_buf != null and all_row_logits) self.captureTapIfNeeded(enc, li, rows);
            }
        }
    }

    fn forwardInternal(self: *Model, tokens: []const u32, want_logits: bool, all_row_logits: bool, advance_pos: bool) !u32 {
        if (tokens.len == 0) return error.EmptyPrompt;
        if (tokens.len > self.max_rows) return error.BatchTooLarge;
        const rows: u32 = @intCast(tokens.len);
        if (@as(usize, self.pos) + rows > self.max_context) return error.ContextLengthExceeded;

        try self.ctx.upload(self.tokens_buf, 0, std.mem.sliceAsBytes(tokens));

        const c = self.c;
        const h: u32 = @intCast(c.hidden_size);
        const inter: u32 = @intCast(c.intermediate_size);
        const plus_one = self.w.norm_plus_one;

        // Record entire forward pass (optional verify snapshot + all layers + LM head + argmax) into ONE CommandBuffer.
        const cb = self.ctx.beginCommandBuffer();
        if (!advance_pos) {
            var did_snap = false;
            if (self.gdn_conv_buf.len > 0 and self.verify_snap_gdn_conv != null) {
                cb.copyBuffer(self.verify_snap_gdn_conv.?, 0, self.gdn_conv_buf, 0, self.gdn_conv_buf.len);
                did_snap = true;
            }
            if (self.gdn_state_buf.len > 0 and self.verify_snap_gdn_state != null) {
                cb.copyBuffer(self.verify_snap_gdn_state.?, 0, self.gdn_state_buf, 0, self.gdn_state_buf.len);
                did_snap = true;
            }
            if (self.mamba_conv_state_buf.len > 0 and self.verify_snap_mamba_conv != null) {
                cb.copyBuffer(self.verify_snap_mamba_conv.?, 0, self.mamba_conv_state_buf, 0, self.mamba_conv_state_buf.len);
                did_snap = true;
            }
            if (self.mamba_ssm_state_buf.len > 0 and self.verify_snap_mamba_ssm != null) {
                cb.copyBuffer(self.verify_snap_mamba_ssm.?, 0, self.mamba_ssm_state_buf, 0, self.mamba_ssm_state_buf.len);
                did_snap = true;
            }
            if (self.short_conv_state_buf.len > 0 and self.verify_snap_sc != null) {
                cb.copyBuffer(self.verify_snap_sc.?, 0, self.short_conv_state_buf, 0, self.short_conv_state_buf.len);
                did_snap = true;
            }
            if (did_snap) transferToComputeBarrier(self.ctx, cb.handle);
        }
        var enc = cb.beginCompute();

        // 1. Embedding lookup -> h_buf (+ optional VLM vision embedding splice).
        enc.setPipeline(self.p.embed);
        enc.setBuffer(self.tokens_buf, 0, 0);
        enc.setRef(self.w.embed.codes, 1);
        enc.setRef(self.w.embed.scales, 2);
        enc.setRef(self.w.embed.biases, 3);
        enc.setBuffer(self.h_buf, 0, 4);
        enc.setU32Pair(h, rows, 5);
        enc.setF32U32(c.embed_scale, 0, 6);
        enc.dispatchGroups(ceilDiv(h, kops.vec_wg_size), rows, 1);
        enc.barrier();

        if (self.splice_embs_ref) |vref| {
            enc.setPipeline(self.p.splice_embs_f32.?);
            enc.setBuffer(self.h_buf, 0, 0);
            enc.setRef(vref, 1);
            enc.setBuffer(self.splice_idx_buf.?, 0, 2);
            enc.setU32Pair(h, rows, 3);
            enc.dispatchGroups(ceilDiv(h, kops.vec_wg_size), rows, 1);
            enc.barrier();
        }

        // 2. Layer 0..L-1 transformer stack (dedicated Ergo path or standard transformer stack).
        if (c.arch == .ergo) {
            self.forwardErgoLayers(&enc, rows, want_logits, all_row_logits);
        } else {
            self.dispatchRmsNorm(&enc, self.h_buf.view(0), self.w.layers[0].input_norm, self.normed_buf.view(0), h, rows, plus_one);
            enc.barrier();

            var full_idx: usize = 0;
            var lin_idx: usize = 0;
            var mamba_idx: usize = 0;
            var sc_idx: usize = 0;

            for (0..c.num_layers) |li| {
                const lw = self.w.layers[li];

                if (lw.kind == .full and c.use_mla) {
                    const k_cache_ref = self.k_cache_buf.view(full_idx * self.kv_layer_stride);
                    const v_cache_ref = self.v_cache_buf.view(full_idx * self.kv_layer_stride);
                    full_idx += 1;

                    const ml = lw.mla;
                    const q_rank: u32 = @intCast(c.q_lora_rank);
                    if (ml.has_q_lora) {
                        self.dispatchLinearGroup(&enc, self.normed_buf.view(0), &.{
                            .{ .lw = ml.q_a_proj, .y_ref = self.mla_q_raw_buf.view(0) },
                            .{ .lw = ml.kv_a_proj, .y_ref = self.mla_kv_a_buf.view(0) },
                        }, rows);
                        enc.barrier();
                        if (ml.q_a_bias) |qb| {
                            self.dispatchBiasAdd(&enc, self.mla_q_raw_buf.view(0), qb, q_rank, rows);
                            enc.barrier();
                        }
                        self.dispatchRmsNorm(&enc, self.mla_q_raw_buf.view(0), ml.q_a_norm, self.mla_q_norm_buf.view(0), q_rank, rows, false);
                        enc.barrier();
                        _ = self.dispatchLinear(&enc, self.mla_q_norm_buf.view(0), ml.q_b_proj, self.q_buf.view(0), rows, false);
                        enc.barrier();
                    } else {
                        self.dispatchLinearGroup(&enc, self.normed_buf.view(0), &.{
                            .{ .lw = ml.q_proj, .y_ref = self.q_buf.view(0) },
                            .{ .lw = ml.kv_a_proj, .y_ref = self.mla_kv_a_buf.view(0) },
                        }, rows);
                        enc.barrier();
                    }

                    const mp = kmoe.MlaParams{
                        .n_heads = @intCast(c.num_heads),
                        .qk_nope_dim = @intCast(c.qk_nope_head_dim),
                        .qk_rope_dim = @intCast(c.qk_rope_head_dim),
                        .v_head_dim = @intCast(c.v_head_dim),
                        .kv_lora_rank = @intCast(c.kv_lora_rank),
                        .kv_len = self.pos + rows,
                        .kv_row_stride = @intCast(c.maxKvWidth()),
                        .seq_len = rows,
                        .start_pos = self.pos,
                        .flags = if (c.rope_interleaved) kmoe.MLA_FLAG_ROPE_INTERLEAVED else 0,
                        .scale = c.mla_attn_scale,
                        .rope_mscale = c.rope_mscale,
                    };

                    enc.setPipeline(self.p.mla_q_rope.?);
                    enc.setBuffer(self.q_buf, 0, 0);
                    enc.setRef(self.w.inv_freq, 1);
                    enc.setValue(mp, 2);
                    enc.dispatchGroups(@intCast(c.num_heads), rows, 1);

                    enc.setPipeline(self.p.mla_kv_prep.?);
                    enc.setBuffer(self.mla_kv_a_buf, 0, 0);
                    enc.setAddr(if (ml.kv_a_bias) |kb| kb.ref.gpu_addr else 0, 1);
                    enc.setRef(ml.kv_a_norm.ref, 2);
                    enc.setRef(self.w.inv_freq, 3);
                    enc.setBuffer(self.mla_kv_lat_buf, 0, 4);
                    enc.setBuffer(self.mla_kpe_buf, 0, 5);
                    enc.setAddr(0, 6);
                    enc.setF32U32(c.rms_eps, @backingInt(ml.kv_a_norm.dtype), 7);
                    enc.setValue(mp, 8);
                    enc.dispatchGroups(rows, 1, 1);
                    enc.barrier();

                    _ = self.dispatchLinear(&enc, self.mla_kv_lat_buf.view(0), ml.kv_b_proj, self.mla_kv_b_buf.view(0), rows, false);
                    enc.barrier();

                    enc.setPipeline(self.p.mla_kv_scatter.?);
                    enc.setBuffer(self.mla_kv_b_buf, 0, 0);
                    enc.setBuffer(self.mla_kpe_buf, 0, 1);
                    enc.setRef(k_cache_ref, 2);
                    enc.setRef(v_cache_ref, 3);
                    enc.setValue(mp, 4);
                    enc.dispatchGroups(@intCast(c.num_heads), rows, 1);
                    enc.barrier();

                    enc.setPipeline(self.p.mla_decode_attn.?);
                    enc.setBuffer(self.q_buf, 0, 0);
                    enc.setRef(k_cache_ref, 1);
                    enc.setRef(v_cache_ref, 2);
                    enc.setBuffer(self.act_buf, 0, 3);
                    enc.setValue(mp, 4);
                    enc.dispatchGroups(@intCast(c.num_heads), rows, 1);
                    enc.barrier();

                    _ = self.dispatchLinear(&enc, self.act_buf.view(0), ml.o_proj, self.delta_buf.view(0), rows, false);
                    enc.barrier();
                } else if (lw.kind == .full) {
                    const fi = full_idx;
                    const k_cache_ref = self.k_cache_buf.view(fi * self.kv_layer_stride);
                    const v_cache_ref = self.v_cache_buf.view(fi * self.kv_layer_stride);
                    full_idx += 1;

                    const l_hd: u32 = @intCast(c.layerHeadDim(li));
                    const l_kv: u32 = @intCast(c.layerKvHeads(li));
                    const l_q_out: u32 = @intCast(c.layerQProjOut(li));
                    const l_kv_out: u32 = @intCast(c.layerKvProjOut(li));
                    const l_k_eq_v = c.layer_k_eq_v[li];
                    const l_sw: u32 = if (c.layer_is_sliding[li]) @intCast(c.sliding_window) else 0;
                    const l_rope_dims: u32 = if (c.is_gemma4) l_hd else @intCast(c.rope_dims);
                    const l_inv_freq = if (c.has_dual_rope and c.layer_is_sliding[li]) self.w.inv_freq_local else self.w.inv_freq;

                    if (lw.full.v_proj) |vp| {
                        self.dispatchLinearGroup(&enc, self.normed_buf.view(0), &.{
                            .{ .lw = lw.full.q_proj, .y_ref = self.q_buf.view(0) },
                            .{ .lw = lw.full.k_proj, .y_ref = self.k_buf.view(0) },
                            .{ .lw = vp, .y_ref = self.v_buf.view(0) },
                        }, rows);
                    } else {
                        self.dispatchLinearGroup(&enc, self.normed_buf.view(0), &.{
                            .{ .lw = lw.full.q_proj, .y_ref = self.q_buf.view(0) },
                            .{ .lw = lw.full.k_proj, .y_ref = self.k_buf.view(0) },
                        }, rows);
                    }
                    enc.barrier();

                    if (lw.full.q_bias != null or lw.full.k_bias != null or lw.full.v_bias != null) {
                        if (lw.full.q_bias) |qb| self.dispatchBiasAdd(&enc, self.q_buf.view(0), qb, l_q_out, rows);
                        if (lw.full.k_bias) |kb| self.dispatchBiasAdd(&enc, self.k_buf.view(0), kb, l_kv_out, rows);
                        if (!l_k_eq_v) {
                            if (lw.full.v_bias) |vb| self.dispatchBiasAdd(&enc, self.v_buf.view(0), vb, l_kv_out, rows);
                        }
                        enc.barrier();
                    }

                    var rope_flags: u32 = 0;
                    if (c.rope_interleaved) rope_flags |= kops.ROPE_FLAG_INTERLEAVED;
                    if (plus_one) rope_flags |= kops.ROPE_FLAG_NORM_PLUS_ONE;
                    if (c.attn_output_gate) rope_flags |= kops.ROPE_FLAG_Q_STRIDED_GATE;
                    if (c.has_v_norm) rope_flags |= kops.ROPE_FLAG_V_NORM;
                    if (!c.use_rope) rope_flags |= kops.ROPE_FLAG_NO_ROPE;

                    const norm_dt: u32 = if (lw.full.q_norm) |qn| @backingInt(qn.dtype) else 0;
                    const rp = kops.RopeParams{
                        .n_heads = @intCast(c.num_heads),
                        .n_kv_heads = l_kv,
                        .head_dim = l_hd,
                        .rope_dims = l_rope_dims,
                        .pos = self.pos,
                        .seq_len = rows,
                        .max_seq = self.max_context,
                        .flags = rope_flags,
                        .rope_theta = @floatCast(c.rope_theta),
                        .eps = c.rms_eps,
                        .norm_dtype = norm_dt,
                        .rope_mscale = c.rope_mscale,
                    };

                    enc.setPipeline(self.p.rope_kv_write.?);
                    enc.setBuffer(self.q_buf, 0, 0);
                    enc.setBuffer(self.k_buf, 0, 1);
                    enc.setBuffer(if (l_k_eq_v) self.k_buf else self.v_buf, 0, 2);
                    enc.setRef(k_cache_ref, 3);
                    enc.setRef(v_cache_ref, 4);
                    enc.setAddr(if (lw.full.q_norm) |qn| qn.ref.gpu_addr else 0, 5);
                    enc.setAddr(if (lw.full.k_norm) |kn| kn.ref.gpu_addr else 0, 6);
                    enc.setValue(rp, 7);
                    enc.setRef(l_inv_freq, 8);
                    enc.dispatchGroups(@as(u32, @intCast(c.num_heads)) + l_kv, rows, 1);
                    enc.barrier();

                    const scale: f32 = if (c.is_gemma4)
                        1.0
                    else if (c.query_pre_attn_scalar > 0.0)
                        1.0 / @sqrt(c.query_pre_attn_scalar)
                    else
                        1.0 / @sqrt(@as(f32, @floatFromInt(l_hd)));
                    const gate_addr: u64 = if (c.attn_output_gate) self.q_buf.gpu_addr + @as(u64, l_hd) * 4 else 0;
                    const attn_flags: u32 = if (c.attn_output_gate) kops.ATTN_FLAG_Q_STRIDED_GATE else 0;

                    if (rows == 1) {
                        const ap = kops.AttnParams{
                            .n_heads = @intCast(c.num_heads),
                            .n_kv_heads = l_kv,
                            .head_dim = l_hd,
                            .kv_len = self.pos + rows,
                            .max_seq = self.max_context,
                            .sliding_window = l_sw,
                            .scale = scale,
                            .softcap = c.attn_softcap,
                        };
                        enc.setPipeline(self.p.gqa_decode_attn.?);
                        enc.setBuffer(self.q_buf, 0, 0);
                        enc.setRef(k_cache_ref, 1);
                        enc.setRef(v_cache_ref, 2);
                        enc.setBuffer(self.act_buf, 0, 3);
                        enc.setAddr(gate_addr, 4);
                        enc.setValue(ap, 5);
                        enc.setU32Pair(attn_flags, 0, 7);
                        enc.dispatchGroups(@intCast(c.num_heads), 1, 1);
                    } else {
                        const ap = kops.AttnParams{
                            .n_heads = @intCast(c.num_heads),
                            .n_kv_heads = l_kv,
                            .head_dim = l_hd,
                            .kv_len = self.pos + rows,
                            .max_seq = self.max_context,
                            .sliding_window = l_sw,
                            .scale = scale,
                            .softcap = c.attn_softcap,
                        };
                        enc.setPipeline(self.p.gqa_prefill_attn.?);
                        enc.setBuffer(self.q_buf, 0, 0);
                        enc.setRef(k_cache_ref, 1);
                        enc.setRef(v_cache_ref, 2);
                        enc.setBuffer(self.act_buf, 0, 3);
                        enc.setAddr(gate_addr, 4);
                        enc.setValue(ap, 5);
                        enc.setU32Pair(self.pos, rows, 6);
                        enc.setU32Pair(attn_flags, 0, 7);
                        enc.dispatchGroups(@intCast(c.num_heads), rows, 1);
                    }
                    enc.barrier();

                    _ = self.dispatchLinear(&enc, self.act_buf.view(0), lw.full.o_proj, self.delta_buf.view(0), rows, false);
                    enc.barrier();
                } else if (lw.kind == .linear) {
                    const li_lin = lin_idx;
                    const conv_state_ref = self.gdn_conv_buf.view(li_lin * self.gdn_conv_stride);
                    const rec_state_ref = self.gdn_state_buf.view(li_lin * self.gdn_state_stride);
                    lin_idx += 1;

                    const qkv_dim: u32 = @intCast(c.gdnQkvDim());
                    const nk: u32 = @intCast(c.gdn_k_heads);
                    const nv: u32 = @intCast(c.gdn_v_heads);
                    const dk: u32 = @intCast(c.gdn_k_dim);
                    const dv: u32 = @intCast(c.gdn_v_dim);

                    const save_gdn = !advance_pos and self.verify_gdn_qkv_buf != null and rows <= self.verify_gdn_max_rows;
                    const qkv_ref = if (save_gdn) self.verify_gdn_qkv_buf.?.view(li_lin * self.verify_gdn_qkv_stride) else self.gdn_qkv_buf.view(0);
                    const a_ref = if (save_gdn) self.verify_gdn_a_buf.?.view(li_lin * self.verify_gdn_ab_stride) else self.gdn_a_buf.view(0);
                    const b_ref = if (save_gdn) self.verify_gdn_b_buf.?.view(li_lin * self.verify_gdn_ab_stride) else self.gdn_b_buf.view(0);

                    self.dispatchLinearGroup(&enc, self.normed_buf.view(0), &.{
                        .{ .lw = lw.linear.in_proj_qkv, .y_ref = qkv_ref },
                        .{ .lw = lw.linear.in_proj_z, .y_ref = self.gdn_z_buf.view(0) },
                        .{ .lw = lw.linear.in_proj_a, .y_ref = a_ref },
                        .{ .lw = lw.linear.in_proj_b, .y_ref = b_ref },
                    }, rows);
                    enc.barrier();

                    enc.setPipeline(self.p.gdn_conv1d_silu.?);
                    enc.setRef(qkv_ref, 0);
                    enc.setRef(conv_state_ref, 1);
                    enc.setRef(lw.linear.conv_weight.ref, 2);
                    enc.setBuffer(self.gdn_qkv_conv_buf, 0, 3);
                    enc.setU32Pair(qkv_dim, rows, 4);
                    enc.setU32Pair(0, @backingInt(lw.linear.conv_weight.dtype), 5);
                    enc.dispatchGroups(ceilDiv(qkv_dim, kops.vec_wg_size), 1, 1);
                    enc.barrier();

                    const grp = kops.GdnRecurrenceParams{
                        .nk = nk,
                        .nv = nv,
                        .dk = dk,
                        .dv = dv,
                        .seq_len = rows,
                        .qkv_stride = 0,
                        .a_stride = 0,
                        .b_stride = 0,
                        .dt_bias_dtype = @backingInt(lw.linear.dt_bias.dtype),
                        .flags = 0,
                    };
                    enc.setPipeline(self.p.gdn_recurrence.?);
                    enc.setBuffer(self.gdn_qkv_conv_buf, 0, 0);
                    enc.setRef(a_ref, 1);
                    enc.setRef(b_ref, 2);
                    enc.setRef(lw.linear.a_log, 3);
                    enc.setRef(lw.linear.dt_bias.ref, 4);
                    enc.setRef(rec_state_ref, 5);
                    enc.setBuffer(self.gdn_scan_out_buf, 0, 6);
                    enc.setValue(grp, 7);
                    enc.dispatchGroups(ceilDiv(dv, 4), nv, 1);
                    enc.barrier();

                    const gnp = kops.GdnNormGateParams{
                        .nv = nv,
                        .dv = dv,
                        .seq_len = rows,
                        .z_stride = 0,
                        .w_dtype = @backingInt(lw.linear.gdn_norm.dtype),
                        .flags = 0,
                        .eps = c.rms_eps,
                    };
                    enc.setPipeline(self.p.gdn_norm_gate.?);
                    enc.setBuffer(self.gdn_scan_out_buf, 0, 0);
                    enc.setBuffer(self.gdn_z_buf, 0, 1);
                    enc.setRef(lw.linear.gdn_norm.ref, 2);
                    enc.setBuffer(self.act_buf, 0, 3);
                    enc.setValue(gnp, 4);
                    enc.dispatchGroups(nv, rows, 1);
                    enc.barrier();

                    _ = self.dispatchLinear(&enc, self.act_buf.view(0), lw.linear.out_proj, self.delta_buf.view(0), rows, false);
                    enc.barrier();
                } else if (lw.kind == .mamba) {
                    const m_conv_ref = self.mamba_conv_state_buf.view(mamba_idx * self.mamba_conv_stride);
                    const m_ssm_ref = self.mamba_ssm_state_buf.view(mamba_idx * self.mamba_ssm_stride);
                    mamba_idx += 1;

                    const ml = lw.mamba;
                    const conv_dim: u32 = @intCast(c.mambaConvDim());
                    _ = self.dispatchLinear(&enc, self.normed_buf.view(0), ml.in_proj, self.mamba_in_buf.view(0), rows, false);
                    enc.barrier();

                    const m2p = kmoe.Mamba2Params{
                        .seq_len = rows,
                        .num_heads = @intCast(c.mamba_num_heads),
                        .head_dim = @intCast(c.mamba_head_dim),
                        .n_groups = @intCast(c.mamba_n_groups),
                        .ssm_state_size = @intCast(c.ssm_state_size),
                        .in_proj_stride = @intCast(c.mambaInProjOut()),
                        .conv_dim = conv_dim,
                        .flags = 0,
                        .dt_min = c.dt_min,
                        .dt_max = c.dt_max,
                        .eps = c.rms_eps,
                        .conv_w_dtype = @backingInt(ml.conv_weight.dtype),
                        .dt_bias_dtype = if (ml.dt_bias) |d| @backingInt(d.dtype) else 2,
                        .d_skip_dtype = if (ml.d_skip) |d| @backingInt(d.dtype) else 2,
                        .norm_w_dtype = if (ml.mamba_norm) |d| @backingInt(d.dtype) else 2,
                        .a_log_dtype = 0,
                    };

                    enc.setPipeline(self.p.mamba2_conv_silu.?);
                    enc.setBuffer(self.mamba_in_buf, 0, 0);
                    enc.setRef(ml.conv_weight.ref, 1);
                    enc.setAddr(if (ml.conv_bias) |cb_w| cb_w.ref.gpu_addr else 0, 2);
                    enc.setRef(m_conv_ref, 3);
                    enc.setBuffer(self.mamba_conv_out_buf, 0, 4);
                    enc.setValue(m2p, 5);
                    enc.dispatchGroups(ceilDiv(conv_dim, kmoe.VEC_WG_SIZE), 1, 1);
                    enc.barrier();

                    enc.setPipeline(self.p.mamba2_scan_norm.?);
                    enc.setBuffer(self.mamba_conv_out_buf, 0, 0);
                    enc.setBuffer(self.mamba_in_buf, 0, 1);
                    enc.setRef(ml.a_log, 2);
                    enc.setAddr(if (ml.dt_bias) |d| d.ref.gpu_addr else 0, 3);
                    enc.setAddr(if (ml.d_skip) |d| d.ref.gpu_addr else 0, 4);
                    enc.setAddr(if (ml.mamba_norm) |d| d.ref.gpu_addr else 0, 5);
                    enc.setRef(m_ssm_ref, 6);
                    enc.setBuffer(self.act_buf, 0, 7);
                    enc.setValue(m2p, 8);
                    enc.dispatchGroups(@intCast(c.mamba_n_groups), 1, 1);
                    enc.barrier();

                    _ = self.dispatchLinear(&enc, self.act_buf.view(0), ml.out_proj, self.delta_buf.view(0), rows, false);
                    enc.barrier();
                } else if (lw.kind == .short_conv) {
                    const sc_state_ref = self.short_conv_state_buf.view(sc_idx * self.short_conv_stride);
                    sc_idx += 1;

                    const sc = lw.short_conv;
                    _ = self.dispatchLinear(&enc, self.normed_buf.view(0), sc.in_proj, self.short_conv_in_buf.view(0), rows, false);
                    enc.barrier();

                    const scp = kmoe.ShortConvParams{
                        .seq_len = rows,
                        .hidden = h,
                        .l_cache = @intCast(c.conv_l_cache),
                        .flags = 0,
                        .in_bias_dtype = if (sc.in_bias) |ib| @backingInt(ib.dtype) else 2,
                        .conv_w_dtype = @backingInt(sc.conv_weight.dtype),
                        .conv_bias_dtype = if (sc.conv_bias) |cb_w| @backingInt(cb_w.dtype) else 2,
                    };
                    enc.setPipeline(self.p.short_conv_step.?);
                    enc.setBuffer(self.short_conv_in_buf, 0, 0);
                    enc.setAddr(if (sc.in_bias) |ib| ib.ref.gpu_addr else 0, 1);
                    enc.setRef(sc.conv_weight.ref, 2);
                    enc.setAddr(if (sc.conv_bias) |cb_w| cb_w.ref.gpu_addr else 0, 3);
                    enc.setRef(sc_state_ref, 4);
                    enc.setBuffer(self.act_buf, 0, 5);
                    enc.setValue(scp, 6);
                    enc.dispatchGroups(ceilDiv(h, kmoe.VEC_WG_SIZE), 1, 1);
                    enc.barrier();

                    _ = self.dispatchLinear(&enc, self.act_buf.view(0), sc.out_proj, self.delta_buf.view(0), rows, false);
                    enc.barrier();
                    if (sc.out_bias) |ob| {
                        self.dispatchBiasAdd(&enc, self.delta_buf.view(0), ob, h, rows);
                        enc.barrier();
                    }
                } else if (lw.kind == .moe) {
                    self.dispatchMoeBlock(&enc, lw.moe, rows);
                }

                // Nemotron-H layers each contain one mixer (Mamba-2, MoE, or NoPE GQA) with a single residual add.
                if (c.arch != .nemotron_h) {
                    if (c.has_post_norms) {
                        self.dispatchRmsNorm(&enc, self.delta_buf.view(0), lw.post_attn_norm, self.delta_buf.view(0), h, rows, plus_one);
                        enc.barrier();
                        self.dispatchAddRmsNorm(&enc, self.h_buf.view(0), self.delta_buf.view(0), lw.pre_ff_norm.?, self.normed_buf.view(0), self.h_buf.gpu_addr, h, rows, plus_one);
                    } else {
                        self.dispatchAddRmsNorm(&enc, self.h_buf.view(0), self.delta_buf.view(0), lw.post_attn_norm, self.normed_buf.view(0), self.h_buf.gpu_addr, h, rows, plus_one);
                    }
                    enc.barrier();

                    if (lw.is_moe) {
                        self.dispatchMoeBlock(&enc, lw.moe, rows);
                    } else {
                        if (lw.gate_up_proj) |gup| {
                            _ = self.dispatchLinear(&enc, self.normed_buf.view(0), gup, self.mlp_gate_buf.view(0), rows, false);
                            enc.barrier();
                            const n_elems = rows * inter;
                            enc.setPipeline(self.p.mlp_act);
                            enc.setBuffer(self.mlp_gate_buf, 0, 0);
                            enc.setBuffer(self.mlp_gate_buf, @as(usize, inter) * 4, 1);
                            enc.setBuffer(self.act_buf, 0, 2);
                            enc.setU32Pair(n_elems, inter, 3);
                            enc.dispatchGroups(ceilDiv(n_elems, kops.vec_wg_size), 1, 1);
                            enc.barrier();
                        } else {
                            self.dispatchLinearGroup(&enc, self.normed_buf.view(0), &.{
                                .{ .lw = lw.gate_proj.?, .y_ref = self.mlp_gate_buf.view(0) },
                                .{ .lw = lw.up_proj.?, .y_ref = self.mlp_up_buf.view(0) },
                            }, rows);
                            enc.barrier();
                            const n_elems = rows * inter;
                            enc.setPipeline(self.p.mlp_act);
                            enc.setBuffer(self.mlp_gate_buf, 0, 0);
                            enc.setBuffer(self.mlp_up_buf, 0, 1);
                            enc.setBuffer(self.act_buf, 0, 2);
                            enc.setU32Pair(n_elems, 0, 3);
                            enc.dispatchGroups(ceilDiv(n_elems, kops.vec_wg_size), 1, 1);
                            enc.barrier();
                        }

                        _ = self.dispatchLinear(&enc, self.act_buf.view(0), lw.down_proj, self.delta_buf.view(0), rows, false);
                        enc.barrier();
                    }
                }

                // Post-layer residual add + next layer input_norm or final_norm (+ DFlash2 tap capture).
                if (li + 1 < c.num_layers) {
                    if (c.has_post_norms and c.arch != .nemotron_h) {
                        self.dispatchRmsNorm(&enc, self.delta_buf.view(0), lw.post_ff_norm.?, self.delta_buf.view(0), h, rows, plus_one);
                        enc.barrier();
                    }
                    self.dispatchAddRmsNorm(&enc, self.h_buf.view(0), self.delta_buf.view(0), self.w.layers[li + 1].input_norm, self.normed_buf.view(0), self.h_buf.gpu_addr, h, rows, plus_one);
                    enc.barrier();
                    self.captureTapIfNeeded(&enc, li, rows);
                } else if (want_logits) {
                    const norm_rows: u32 = if (all_row_logits) rows else 1;
                    const h_off: usize = if (all_row_logits) 0 else @as(usize, rows - 1) * @as(usize, h) * 4;
                    const h_src = self.h_buf.view(h_off);
                    const d_src = self.delta_buf.view(h_off);
                    if (c.has_post_norms and c.arch != .nemotron_h) {
                        self.dispatchRmsNorm(&enc, d_src, lw.post_ff_norm.?, d_src, h, norm_rows, plus_one);
                        enc.barrier();
                    }
                    const write_sum: u64 = if (self.taps_buf != null and all_row_logits) self.h_buf.gpu_addr else 0;
                    self.dispatchAddRmsNorm(&enc, h_src, d_src, self.w.final_norm, self.normed_buf.view(0), write_sum, h, norm_rows, plus_one);
                    enc.barrier();
                    if (write_sum != 0) self.captureTapIfNeeded(&enc, li, rows);
                }
            }
        }

        // 3. LM head + optional softcap + GPU argmax on final token (or all rows for verify).
        if (want_logits) {
            const logit_rows: u32 = if (all_row_logits) rows else 1;
            const out_logits = if (all_row_logits) self.verify_logits_buf.? else self.logits_buf;
            _ = self.dispatchLinear(&enc, self.normed_buf.view(0), self.w.lm_head, out_logits.view(0), logit_rows, false);
            enc.barrier();

            const vocab: u32 = @intCast(c.vocab_size);
            if (c.final_logit_softcap > 0.0) {
                const total_l = logit_rows * vocab;
                enc.setPipeline(self.p.logit_softcap.?);
                enc.setBuffer(out_logits, 0, 0);
                enc.setU32Pair(total_l, 0, 1);
                enc.setF32U32(c.final_logit_softcap, 0, 2);
                enc.dispatchGroups(ceilDiv(total_l, kops.vec_wg_size), 1, 1);
                enc.barrier();
            }

            enc.setPipeline(self.p.argmax_f32);
            enc.setBuffer(out_logits, 0, 0);
            enc.setBuffer(self.out_tok_buf, 0, 1);
            enc.setU32Pair(vocab, logit_rows, 2);
            enc.dispatchGroups(1, logit_rows, 1);
        }

        enc.end();
        try cb.commit();
        try self.ctx.waitIdle();

        if (advance_pos) self.pos += rows;
        if (!want_logits or all_row_logits) return 0;

        var out_tok: u32 = 0;
        try self.ctx.download(self.out_tok_buf, 0, std.mem.asBytes(&out_tok));
        return out_tok;
    }
};

fn chooseSplitK(k: u32, n: u32, rows: u32, buf_len: usize) u32 {
    const out_bytes: usize = @as(usize, rows) * @as(usize, n) * 4;
    if (k >= 2048 and n <= 18432 and out_bytes * 4 <= buf_len) return 4;
    if (k >= 2048 and n <= 36864 and out_bytes * 2 <= buf_len) return 2;
    return 1;
}

fn align256(n: usize) usize {
    return (n + 255) & ~@as(usize, 255);
}

fn transferToComputeBarrier(ctx: *gpu.Context, cmd: vk.VkCommandBuffer) void {
    if (ctx.has_sync2) {
        const mb = vk.VkMemoryBarrier2{
            .srcStageMask = vk.VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            .srcAccessMask = vk.VK_ACCESS_2_TRANSFER_READ_BIT | vk.VK_ACCESS_2_TRANSFER_WRITE_BIT,
            .dstStageMask = vk.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .dstAccessMask = vk.VK_ACCESS_2_SHADER_READ_BIT | vk.VK_ACCESS_2_SHADER_WRITE_BIT,
        };
        const dep = vk.VkDependencyInfo{
            .memoryBarrierCount = 1,
            .pMemoryBarriers = @ptrCast(&mb),
        };
        ctx.dev.cmdPipelineBarrier2.?(cmd, &dep);
    } else {
        const mb = vk.VkMemoryBarrier{
            .srcAccessMask = vk.VK_ACCESS_TRANSFER_READ_BIT | vk.VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT,
        };
        ctx.dev.cmdPipelineBarrier(
            cmd,
            vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
            vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0,
            1,
            @ptrCast(&mb),
            0,
            null,
            0,
            null,
        );
    }
}

fn zeroBuffer(a: std.mem.Allocator, ctx: *gpu.Context, buf: Buffer) !void {
    if (buf.len == 0) return;
    if (buf.ptr) |p| {
        if (buf.coherent) {
            @memset(p[0..buf.len], 0);
            return;
        }
    }
    const chunk_len = @min(buf.len, 1024 * 1024);
    const zeros = try a.alloc(u8, chunk_len);
    defer a.free(zeros);
    @memset(zeros, 0);
    var off: usize = 0;
    while (off < buf.len) {
        const n = @min(buf.len - off, chunk_len);
        try ctx.upload(buf, off, zeros[0..n]);
        off += n;
    }
}

test "model helper spirv modules validate" {
    const a = std.testing.allocator;
    const k1 = try buildSpliceEmbeddingsF32(a);
    defer a.free(k1);
    try spv.validateModule(k1);

    const k3 = try kpack.buildGemmWmmaQk4M16V4(a);
    defer a.free(k3);
    try spv.validateModule(k3);

    const k4 = try kprefill.buildInk2GemmWmma128x64Qk4_256K64V4(a);
    defer a.free(k4);
    try spv.validateModule(k4);
}

test "qk4 super-kernel env toggles useM16V4 and useDense128V4" {
    try std.testing.expect(useM16V4(null, true));
    try std.testing.expect(useM16V4("1", true));
    try std.testing.expect(useM16V4("true", true));
    try std.testing.expect(!useM16V4("0", true));
    try std.testing.expect(!useM16V4(" 0 \n", true));
    try std.testing.expect(!useM16V4(null, false));
    try std.testing.expect(!useM16V4("1", false));

    try std.testing.expect(useDense128V4(null, true));
    try std.testing.expect(useDense128V4("1", true));
    try std.testing.expect(useDense128V4("yes", true));
    try std.testing.expect(!useDense128V4("0", true));
    try std.testing.expect(!useDense128V4("\t0\r\n", true));
    try std.testing.expect(!useDense128V4(null, false));
    try std.testing.expect(!useDense128V4("1", false));
}

test "qk4 dispatch selection tiers across row regimes and toggles" {
    const full = Qk4DispatchCaps{
        .has_x_f16 = true,
        .has_m16 = true,
        .has_m16_v4 = true,
        .has_m64 = true,
        .has_128x64_v4 = true,
        .has_m8 = true,
        .use_m16_v4 = true,
        .use_dense128_v4 = true,
    };
    try std.testing.expectEqual(Qk4DispatchTier.gemv, selectQk4DispatchTier(1, full));
    try std.testing.expectEqual(Qk4DispatchTier.wmma_m16_v4, selectQk4DispatchTier(2, full));
    try std.testing.expectEqual(Qk4DispatchTier.wmma_m16_v4, selectQk4DispatchTier(8, full));
    try std.testing.expectEqual(Qk4DispatchTier.wmma_m16_v4, selectQk4DispatchTier(16, full));
    try std.testing.expectEqual(Qk4DispatchTier.wmma_m16_v4, selectQk4DispatchTier(47, full));
    try std.testing.expectEqual(Qk4DispatchTier.wmma_m64, selectQk4DispatchTier(48, full));
    try std.testing.expectEqual(Qk4DispatchTier.wmma_m64, selectQk4DispatchTier(127, full));
    try std.testing.expectEqual(Qk4DispatchTier.wmma_128x64_v4, selectQk4DispatchTier(128, full));
    try std.testing.expectEqual(Qk4DispatchTier.wmma_128x64_v4, selectQk4DispatchTier(512, full));

    var no_m16_v4 = full;
    no_m16_v4.use_m16_v4 = false;
    try std.testing.expectEqual(Qk4DispatchTier.gemv, selectQk4DispatchTier(1, no_m16_v4));
    try std.testing.expectEqual(Qk4DispatchTier.wmma_m16, selectQk4DispatchTier(2, no_m16_v4));
    try std.testing.expectEqual(Qk4DispatchTier.wmma_m16, selectQk4DispatchTier(8, no_m16_v4));
    try std.testing.expectEqual(Qk4DispatchTier.wmma_m16, selectQk4DispatchTier(16, no_m16_v4));
    try std.testing.expectEqual(Qk4DispatchTier.wmma_m64, selectQk4DispatchTier(48, no_m16_v4));
    try std.testing.expectEqual(Qk4DispatchTier.wmma_128x64_v4, selectQk4DispatchTier(128, no_m16_v4));
    try std.testing.expectEqual(Qk4DispatchTier.wmma_128x64_v4, selectQk4DispatchTier(512, no_m16_v4));

    var no_128_v4 = full;
    no_128_v4.use_dense128_v4 = false;
    try std.testing.expectEqual(Qk4DispatchTier.wmma_m16_v4, selectQk4DispatchTier(2, no_128_v4));
    try std.testing.expectEqual(Qk4DispatchTier.wmma_m16_v4, selectQk4DispatchTier(16, no_128_v4));
    try std.testing.expectEqual(Qk4DispatchTier.wmma_m64, selectQk4DispatchTier(48, no_128_v4));
    try std.testing.expectEqual(Qk4DispatchTier.wmma_m64, selectQk4DispatchTier(128, no_128_v4));
    try std.testing.expectEqual(Qk4DispatchTier.wmma_m64, selectQk4DispatchTier(512, no_128_v4));

    const simd_only = Qk4DispatchCaps{
        .has_m8 = true,
    };
    try std.testing.expectEqual(Qk4DispatchTier.gemv, selectQk4DispatchTier(1, simd_only));
    try std.testing.expectEqual(Qk4DispatchTier.gemm_m8, selectQk4DispatchTier(2, simd_only));
    try std.testing.expectEqual(Qk4DispatchTier.gemm_m8, selectQk4DispatchTier(16, simd_only));
    try std.testing.expectEqual(Qk4DispatchTier.gemm_m8, selectQk4DispatchTier(48, simd_only));
    try std.testing.expectEqual(Qk4DispatchTier.gemm_m8, selectQk4DispatchTier(128, simd_only));
    try std.testing.expectEqual(Qk4DispatchTier.gemm_m8, selectQk4DispatchTier(512, simd_only));
    try std.testing.expectEqual(Qk4DispatchTier.gemv_loop, selectQk4DispatchTier(8, .{}));

    var m: Model = undefined;
    m.p = .{
        .ctx = undefined,
        .embed = .{},
        .mlp_act = .{},
        .argmax_f32 = .{},
    };
    m.x_f16_buf = Buffer{};
    var p_m16 = Pipeline{ .wave32 = true };
    p_m16.name[0] = 'b';
    var p_m16_v4 = Pipeline{ .wave32 = true };
    p_m16_v4.name[0] = 'v';
    m.p.gemm_wmma_qk4_m16 = p_m16;
    m.p.gemm_wmma_qk4_m16_v4 = p_m16_v4;
    m.p.gemm_wmma_qk4 = Pipeline{ .wave32 = true };
    m.p.gemm_wmma_128x64_qk4_256_k64_v4 = Pipeline{ .wave32 = true };
    m.p.gemm_qk4_m8 = Pipeline{ .wave32 = true };
    m.use_m16_v4 = true;
    m.use_dense128_v4 = true;

    try std.testing.expectEqual(@as(u8, 'v'), m.selectQk4M16Pipe().?.name[0]);
    try std.testing.expectEqual(Qk4DispatchTier.wmma_m16_v4, m.selectQk4Tier(8));
    try std.testing.expectEqual(Qk4DispatchTier.wmma_m64, m.selectQk4Tier(48));
    try std.testing.expectEqual(Qk4DispatchTier.wmma_128x64_v4, m.selectQk4Tier(128));
    try std.testing.expectEqual(Qk4DispatchTier.wmma_128x64_v4, m.selectQk4Tier(512));

    m.use_m16_v4 = false;
    try std.testing.expectEqual(@as(u8, 'b'), m.selectQk4M16Pipe().?.name[0]);
    try std.testing.expectEqual(Qk4DispatchTier.wmma_m16, m.selectQk4Tier(16));

    try std.testing.expectEqual(@as(u32, 64), kprefill.WMMA_TILE_N);
    try std.testing.expectEqual(@as(u32, 128), kprefill.WMMA_TILE_M128);
    try std.testing.expectEqual(@as(u32, 4), ceilDiv(512, kprefill.WMMA_TILE_M128));
}

test "chooseSplitK heuristics" {
    const buf_len: usize = 16 * 1024 * 1024;
    try std.testing.expectEqual(@as(u32, 4), chooseSplitK(5120, 5120, 8, buf_len));
    try std.testing.expectEqual(@as(u32, 4), chooseSplitK(5120, 17408, 8, buf_len));
    try std.testing.expectEqual(@as(u32, 4), chooseSplitK(5120, 17408, 16, buf_len));
    try std.testing.expectEqual(@as(u32, 2), chooseSplitK(4096, 24576, 8, buf_len));
    try std.testing.expectEqual(@as(u32, 1), chooseSplitK(5120, 248320, 8, buf_len));
    try std.testing.expectEqual(@as(u32, 1), chooseSplitK(1024, 5120, 8, buf_len));
    try std.testing.expectEqual(@as(u32, 1), chooseSplitK(5120, 5120, 8, 0));
}

test "model ref all decls" {
    std.testing.refAllDecls(Model);
    std.testing.refAllDecls(Pipelines);
    std.testing.refAllDecls(tfq5);
    std.testing.refAllDecls(ktfq5);
    std.testing.refAllDecls(kergo);
    std.testing.refAllDecls(ergo);
}
