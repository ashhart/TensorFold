//! Metal shader sources and pipeline descriptors for mistral_contrastive (shared by engine and kernel contract).
const std = @import("std");
const mtl = @import("metal");
const ks = @import("kernel_sources");
const frags = @import("../../core/frags.zig");

pub const head_dim: u32 = 128;
pub const text_heads: u32 = 14;
pub const vision_heads: u32 = 8;
pub const gemm_name = "mc_gemm_bf16";
pub const attn_causal_name = "mc_attn_causal";
pub const attn_bidir_name = "mc_attn_bidir";

pub const ops_names = [_][]const u8{
    "mc_embed_rows",
    "mc_rms_norm",
    "mc_layer_norm",
    "mc_rope_1d_interleaved",
    "mc_rope_2d_interleaved",
    "mc_rope_3d_rotate_half",
    "mc_swiglu",
    "mc_gelu_exact",
    "mc_add_residual",
    "mc_add_bias",
    "mc_unfold_2x2",
    "mc_amax_pool",
    "mc_matvec_1",
    "mc_matvec_2",
    "mc_matvec_4",
    "mc_matvec_8",
    "mc_matvec_16",
    "mc_matvec_32",
};

pub fn available(device: mtl.Device) bool {
    return device.tensorUnits();
}

pub fn opsSource() []const u8 {
    return ks.mistral_contrastive_ops;
}

pub fn gemmSource(device: mtl.Device, a: std.mem.Allocator) ![]u8 {
    return frags.source(device, a, ks.mistral_contrastive_gemm);
}

pub fn attnSourceFor(device: mtl.Device, a: std.mem.Allocator, causal: bool, heads: u32) ![]u8 {
    const body = try frags.source(device, a, ks.mistral_contrastive_attn);
    defer a.free(body);
    const scale: f32 = 1.0 / @sqrt(@as(f32, head_dim));
    return std.fmt.allocPrint(
        a,
        "#define MC_ATTN_NAME {s}\n#define MC_NQ {d}\n#define MC_CAUSAL {d}\n#define MC_DH {d}\n#define MC_SCALE {e}f\n{s}",
        .{
            if (causal) attn_causal_name else attn_bidir_name,
            heads,
            @intFromBool(causal),
            head_dim,
            scale,
            body,
        },
    );
}

pub fn attnSource(device: mtl.Device, a: std.mem.Allocator, causal: bool) ![]u8 {
    return attnSourceFor(device, a, causal, if (causal) text_heads else vision_heads);
}
