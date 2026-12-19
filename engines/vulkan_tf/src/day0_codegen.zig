//! Day-0 Vulkan codegen dispatcher: genome validation, pure-Zig SPIR-V synthesis, and Wave32/64 pipeline creation.
const std = @import("std");
const admit = @import("day0_admit.zig");
const dsb = @import("day0_spv_builder.zig");
const spv_k = @import("day0_spv_kernels.zig");
const dsq = @import("day0_spv_quant.zig");
const dsa = @import("day0_spv_attn.zig");
const dsd = @import("day0_spv_deltanet.zig");
const gpu = @import("gpu.zig");
const vk = @import("vk.zig");

pub const KernelKind = dsb.KernelKind;
pub const FloatDType = dsb.FloatDType;
pub const Day0Genome = dsb.Day0Genome;

/// Hardware subgroup capabilities extracted from Vulkan DeviceCaps (usable without a live GPU).
pub const SubgroupCaps = struct {
    vendor_id: u32 = gpu.amd_vendor_id,
    device_id: u32 = 0x1586,
    min_sg: u32 = 32,
    max_sg: u32 = 64,
    default_sg: u32 = 32,
    has_sg_ctrl: bool = true,
    has_full_subgroups: bool = true,

    pub fn fromDeviceCaps(c: gpu.DeviceCaps, has_full: bool) SubgroupCaps {
        const min_sg = if (c.min_subgroup_size > 0) c.min_subgroup_size else 32;
        const max_sg = if (c.max_subgroup_size >= min_sg) c.max_subgroup_size else @max(min_sg, 32);
        const def_sg = if (c.subgroup_size >= min_sg and c.subgroup_size <= max_sg) c.subgroup_size else min_sg;
        return .{
            .vendor_id = c.vendor_id,
            .device_id = c.device_id,
            .min_sg = min_sg,
            .max_sg = max_sg,
            .default_sg = def_sg,
            .has_sg_ctrl = c.has_subgroup_size_ctrl,
            .has_full_subgroups = has_full,
        };
    }

    pub fn supportsWave(self: SubgroupCaps, sg: u8) bool {
        if (sg != 32 and sg != 64) return false;
        if (!self.has_sg_ctrl) return sg == self.default_sg;
        return sg >= self.min_sg and sg <= self.max_sg;
    }

    pub fn preferredWave(self: SubgroupCaps) u8 {
        if (self.supportsWave(32)) return 32;
        if (self.supportsWave(64)) return 64;
        return if (self.default_sg >= 64) 64 else 32;
    }
};

/// Canonical shape + specialization key identifying one Day-0 Vulkan compute kernel.
pub const KernelKey = struct {
    kind: KernelKind,
    k: u32 = 0,
    n: u32 = 0,
    dtype: FloatDType = .bf16,
    quant_fmt: admit.QuantFormat = .none,
    bits: u8 = 0,
    group: u16 = 0,
    norm_add_one: bool = false,
    is_layernorm: bool = false,
    embed_rms_norm: bool = false,
    weightless_qk_norm: bool = false,
    act: admit.Act = .silu,
    deltanet_stage: u8 = 1,

    pub fn canonical(self: KernelKey) KernelKey {
        var out = self;
        switch (self.kind) {
            .day0_qmv, .day0_qmm => {
                if (out.quant_fmt == .none) out.quant_fmt = .mlx_affine;
                switch (out.quant_fmt) {
                    .mlx_affine => {
                        if (out.bits == 0) out.bits = 4;
                        if (out.group == 0) out.group = 64;
                    },
                    .gguf_q4_k => {
                        out.bits = 4;
                        out.group = 256;
                    },
                    .gguf_q8_0 => {
                        out.bits = 8;
                        out.group = 32;
                    },
                    .none => {},
                }
            },
            else => {
                out.quant_fmt = .none;
                out.bits = 0;
                out.group = 0;
            },
        }
        return out;
    }

    pub fn eql(a: KernelKey, b: KernelKey) bool {
        return std.meta.eql(a.canonical(), b.canonical());
    }
};

/// Returns the deterministic 0-ULP baseline genome for `key` on `caps`.
pub fn baselineGenome(raw_key: KernelKey, caps: SubgroupCaps) Day0Genome {
    const key = raw_key.canonical();
    const sg = caps.preferredWave();
    return switch (key.kind) {
        .day0_gemv => .{
            .subgroup_size = sg,
            .local_size_x = @as(u16, sg) * 4,
            .rows_per_wg = 4,
            .k_unroll = 1,
            .vec4_loads = (key.k % 4) == 0,
            .lds_tile = 0,
            .tile_m = 1,
            .tile_n = 4,
        },
        .day0_gemm => .{
            .subgroup_size = sg,
            .local_size_x = 128,
            .rows_per_wg = 4,
            .k_unroll = 1,
            .vec4_loads = (key.k % 4) == 0,
            .lds_tile = 0,
            .tile_m = 8,
            .tile_n = 32,
        },
        .day0_qmv => .{
            .subgroup_size = sg,
            .local_size_x = @as(u16, sg) * 4,
            .rows_per_wg = 4,
            .k_unroll = 1,
            .vec4_loads = false,
            .lds_tile = 0,
            .tile_m = 1,
            .tile_n = 4,
        },
        .day0_qmm => .{
            .subgroup_size = sg,
            .local_size_x = @as(u16, sg) * 4,
            .rows_per_wg = 4,
            .k_unroll = 1,
            .vec4_loads = false,
            .lds_tile = 0,
            .tile_m = if (key.quant_fmt == .mlx_affine) 4 else 1,
            .tile_n = 4,
        },
        .day0_add_norm => .{
            .subgroup_size = sg,
            .local_size_x = 256,
            .rows_per_wg = 1,
            .k_unroll = 1,
            .vec4_loads = false,
            .lds_tile = 0,
            .tile_m = 1,
            .tile_n = 1,
        },
        .day0_attn => .{
            .subgroup_size = sg,
            .local_size_x = @as(u16, sg) * 4,
            .rows_per_wg = 1,
            .k_unroll = 1,
            .vec4_loads = false,
            .lds_tile = 0,
            .tile_m = 1,
            .tile_n = 1,
        },
        .day0_prefill => .{
            .subgroup_size = sg,
            .local_size_x = sg,
            .rows_per_wg = 1,
            .k_unroll = 1,
            .vec4_loads = false,
            .lds_tile = 0,
            .tile_m = 1,
            .tile_n = 1,
        },
        .day0_deltanet => .{
            .subgroup_size = sg,
            .local_size_x = if (key.deltanet_stage == 0) 128 else sg,
            .rows_per_wg = 1,
            .k_unroll = 1,
            .vec4_loads = false,
            .lds_tile = 0,
            .tile_m = 1,
            .tile_n = 1,
        },
        .day0_rope_kv => .{ .subgroup_size = sg, .local_size_x = 64, .rows_per_wg = 1 },
        else => .{ .subgroup_size = sg, .local_size_x = 256, .rows_per_wg = 1 },
    };
}

/// Checks whether `g` is structurally valid and safe to execute for `raw_key` on `caps`.
pub fn isValidGenome(g: Day0Genome, raw_key: KernelKey, caps: SubgroupCaps) bool {
    const key = raw_key.canonical();
    if (!caps.supportsWave(g.subgroup_size)) return false;
    if (g.local_size_x < g.subgroup_size or g.local_size_x > 512) return false;
    if ((g.local_size_x % g.subgroup_size) != 0) return false;
    if (g.k_unroll != 1 and g.k_unroll != 2 and g.k_unroll != 4) return false;
    if (g.ldsBytes() > 32768) return false;

    const sgs = g.subgroupsPerWg();
    switch (key.kind) {
        .day0_gemv => {
            if (key.k < 8 or key.n == 0) return false;
            if (g.vec4_loads and (key.k % 4) != 0) return false;
            if (sgs != 1 and sgs != 2 and sgs != 4 and sgs != 8) return false;
            if (g.rows_per_wg < sgs or (g.rows_per_wg % sgs) != 0) return false;
            const rps = g.rows_per_wg / sgs;
            if (rps != 1 and rps != 2 and rps != 4) return false;
            if (g.lds_tile > 0 and (g.lds_tile > 4096 or (g.lds_tile % 64) != 0)) return false;
            return true;
        },
        .day0_gemm => {
            if (key.k < 8 or key.n == 0) return false;
            if (g.vec4_loads and (key.k % 4) != 0) return false;
            if (g.local_size_x != 64 and g.local_size_x != 128 and g.local_size_x != 256) return false;
            if (g.tile_m != 4 and g.tile_m != 8 and g.tile_m != 16 and g.tile_m != 32) return false;
            if (g.tile_n != 16 and g.tile_n != 32 and g.tile_n != 64) return false;
            return true;
        },
        .day0_qmv => {
            if (!validQuantDims(key)) return false;
            if (sgs != 1 and sgs != 2 and sgs != 4 and sgs != 8) return false;
            if (key.quant_fmt == .mlx_affine) {
                if (g.rows_per_wg < sgs or (g.rows_per_wg % sgs) != 0) return false;
                const rps = g.rows_per_wg / sgs;
                if (rps != 1 and rps != 2 and rps != 4) return false;
                if (g.lds_tile > 0 and (g.lds_tile > 4096 or (g.lds_tile % 64) != 0)) return false;
            } else {
                if (g.rows_per_wg != sgs) return false;
                if (g.lds_tile != 0) return false;
            }
            return true;
        },
        .day0_qmm => {
            if (!validQuantDims(key)) return false;
            if (sgs != 1 and sgs != 2 and sgs != 4 and sgs != 8) return false;
            if (key.quant_fmt == .mlx_affine) {
                if (g.tile_m != 1 and g.tile_m != 4 and g.tile_m != 8) return false;
            } else {
                if (g.tile_m != 1) return false;
            }
            return true;
        },
        .day0_add_norm => {
            if (key.k < 32) return false;
            return g.local_size_x == 64 or g.local_size_x == 128 or g.local_size_x == 256 or g.local_size_x == 512;
        },
        .day0_attn => {
            if (key.k == 0 or key.k > admit.max_head_dim) return false;
            return g.local_size_x >= g.subgroup_size and g.local_size_x <= 256;
        },
        .day0_prefill => {
            if (key.k == 0 or key.k > admit.max_head_dim) return false;
            return g.local_size_x == g.subgroup_size;
        },
        .day0_deltanet => {
            if (key.deltanet_stage == 0) return g.local_size_x == 128;
            return g.local_size_x == g.subgroup_size;
        },
        else => return true,
    }
}

fn validQuantDims(key: KernelKey) bool {
    if (key.k == 0 or key.n == 0) return false;
    return switch (key.quant_fmt) {
        .mlx_affine => blk: {
            const vb = key.bits == 2 or key.bits == 3 or key.bits == 4 or key.bits == 6 or key.bits == 8;
            const vg = key.group == 32 or key.group == 64 or key.group == 128;
            break :blk vb and vg and (key.k % key.group == 0) and ((@as(usize, key.k) * key.bits) % 32 == 0);
        },
        .gguf_q4_k => (key.k % 256) == 0,
        .gguf_q8_0 => (key.k % 32) == 0,
        .none => false,
    };
}

/// Synthesizes verified pure-Zig SPIR-V 1.5 bytecode for any Day-0 kernel family (zero external compiler).
pub fn synthesize(a: std.mem.Allocator, raw_key: KernelKey, g: Day0Genome, caps: SubgroupCaps) ![]u32 {
    const key = raw_key.canonical();
    if (!isValidGenome(g, key, caps)) return error.InvalidDay0Genome;

    const words = switch (key.kind) {
        .day0_gemv => try spv_k.buildGemv(a, key.dtype, g),
        .day0_gemm => try spv_k.buildGemm(a, key.dtype, g),
        .day0_qmv => switch (key.quant_fmt) {
            .mlx_affine => try dsq.buildQmvMlx(a, key.bits, key.group, key.dtype, g),
            .gguf_q4_k => try dsq.buildQmvGgufQ4K(a, key.dtype, g),
            .gguf_q8_0 => try dsq.buildQmvGgufQ8_0(a, key.dtype, g),
            .none => return error.InvalidDay0Genome,
        },
        .day0_qmm => switch (key.quant_fmt) {
            .mlx_affine => try dsq.buildQmmMlx(a, key.bits, key.group, key.dtype, g),
            .gguf_q4_k, .gguf_q8_0 => try dsq.buildQmmGguf(a, key.quant_fmt, key.dtype, g),
            .none => return error.InvalidDay0Genome,
        },
        .day0_add_norm => try spv_k.buildAddNorm(a, key.dtype, key.norm_add_one, key.is_layernorm, g),
        .day0_attn => try dsa.buildAttnDecode(a, key.dtype, g),
        .day0_prefill => try dsa.buildAttnPrefill(a, key.dtype, g),
        .day0_deltanet => switch (key.deltanet_stage) {
            0 => try dsd.buildDeltaNetConvSilu(a, key.dtype),
            1 => try dsd.buildDeltaNetStep(a, key.dtype, g),
            2 => try dsd.buildDeltaNetNormGate(a, key.dtype, g),
            else => return error.InvalidDay0Genome,
        },
        .day0_rope_kv => try dsa.buildRopeKvWrite(a, key.dtype, key.weightless_qk_norm),
        .day0_embed => try spv_k.buildEmbed(a, key.dtype, key.embed_rms_norm),
        .day0_act_mul => try spv_k.buildActMul(a, key.dtype, key.act),
        .day0_logit_post => try spv_k.buildLogitPost(a, key.dtype),
        .day0_argmax => try spv_k.buildArgmax(a, key.dtype),
    };
    errdefer a.free(words);
    try dsb.validateModule(words);
    return words;
}

/// Computes exact Vulkan dispatch `(gx, gy, gz)` workgroup counts matching the synthesized kernel.
pub fn dispatchGeometry(raw_key: KernelKey, g: Day0Genome, m_rows: u32) [3]u32 {
    const key = raw_key.canonical();
    const sgs = g.subgroupsPerWg();
    return switch (key.kind) {
        .day0_gemv => .{ ceilDiv(key.n, @max(@as(u32, 1), g.rows_per_wg)), 1, 1 },
        .day0_gemm => .{ ceilDiv(key.n, @max(@as(u32, 1), g.tile_n)), ceilDiv(@max(m_rows, 1), @max(@as(u32, 1), g.tile_m)), 1 },
        .day0_qmv => .{
            ceilDiv(key.n, if (key.quant_fmt == .mlx_affine) @max(@as(u32, 1), g.rows_per_wg) else sgs),
            1,
            1,
        },
        .day0_qmm => .{
            ceilDiv(key.n, sgs),
            ceilDiv(@max(m_rows, 1), if (key.quant_fmt == .mlx_affine) @max(@as(u32, 1), g.tile_m) else 1),
            1,
        },
        .day0_add_norm => .{ 1, @max(m_rows, 1), 1 },
        .day0_attn => .{ @max(key.n, 1), 1, 1 },
        .day0_prefill => .{ @max(key.n, 1), @max(m_rows, 1), 1 },
        .day0_deltanet => .{ @max(key.n, 1), @max(m_rows, 1), 1 },
        .day0_rope_kv => .{ if (key.weightless_qk_norm) 1 else ceilDiv(@max(key.k / 2, 1), 64), @max(key.n, 1), 1 },
        .day0_embed => .{ if (key.embed_rms_norm) 1 else ceilDiv(@max(key.k, 1), 256), 1, 1 },
        .day0_act_mul, .day0_logit_post => .{ ceilDiv(@max(key.k, 1), 256), 1, 1 },
        .day0_argmax => .{ 1, 1, 1 },
    };
}

fn ceilDiv(num: u32, den: u32) u32 {
    return (num + den - 1) / den;
}

/// Creates a Vulkan compute pipeline enforcing Wave32 or Wave64 when VK_EXT_subgroup_size_control is available.
pub fn createPipelineForGenome(ctx: *gpu.Context, spv_words: []const u32, name: []const u8, g: Day0Genome) gpu.Error!gpu.Pipeline {
    if (spv_words.len == 0) return error.ShaderFailed;
    const mod_ci = vk.VkShaderModuleCreateInfo{
        .codeSize = spv_words.len * @sizeOf(u32),
        .pCode = spv_words.ptr,
    };
    var shader_mod: vk.VkShaderModule = vk.VK_NULL_HANDLE;
    if (ctx.dev.createShaderModule(ctx.device, &mod_ci, null, &shader_mod) != vk.VK_SUCCESS) {
        return error.ShaderFailed;
    }
    defer ctx.dev.destroyShaderModule(ctx.device, shader_mod, null);

    const want_sg: u32 = g.subgroup_size;
    var req_sg = vk.VkPipelineShaderStageRequiredSubgroupSizeCreateInfo{
        .requiredSubgroupSize = want_sg,
    };
    var stage = vk.VkPipelineShaderStageCreateInfo{
        .stage = vk.VK_SHADER_STAGE_COMPUTE_BIT,
        .module = shader_mod,
        .pName = "main",
    };
    const can_pin = ctx.caps.has_subgroup_size_ctrl and want_sg >= ctx.caps.min_subgroup_size and want_sg <= ctx.caps.max_subgroup_size;
    if (can_pin) {
        if (ctx.has_full_subgroups) stage.flags = vk.VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
        stage.pNext = &req_sg;
    }

    const pipe_ci = vk.VkComputePipelineCreateInfo{
        .stage = stage,
        .layout = ctx.pipeline_layout,
    };
    var handle: vk.VkPipeline = vk.VK_NULL_HANDLE;
    if (ctx.dev.createComputePipelines(ctx.device, ctx.pipeline_cache, 1, @ptrCast(&pipe_ci), null, @ptrCast(&handle)) != vk.VK_SUCCESS) {
        return error.PipelineFailed;
    }
    var out = gpu.Pipeline{
        .handle = handle,
        .wave32 = (want_sg == 32),
    };
    const n = @min(name.len, out.name.len);
    @memcpy(out.name[0..n], name[0..n]);
    return out;
}
