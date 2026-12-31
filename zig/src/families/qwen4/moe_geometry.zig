//! Packed Qwen4 geometry admitted by the production loaders and the host reference.
pub const experts = 256;
pub const top = 8;
pub const intermediate = 512;
pub const metal4_moe_refusal = "num_experts: routed MoE outside the fixed 256/8 path requires Metal 4 EXL3 kernels with tensor units";

/// True when routed MoE is outside the fixed 256-expert/top-8 path and requires Metal 4 EXL3 kernels.
pub fn requiresMetal4Exl3(c: anytype) bool {
    return c.experts != 0 and (c.experts != experts or c.top_k != top);
}

/// Refuse routed MoE outside the fixed 256/8 path before load unless Metal 4 EXL3 kernels are active.
pub fn checkMetal4Exl3(c: anytype, metal4_kernels: bool, p: anytype) error{UnsupportedQwen4}!void {
    if (requiresMetal4Exl3(c) and (!metal4_kernels or c.quant.mode != .exl3)) return p.reject(metal4_moe_refusal);
}

/// Single source of truth for routed MoE expert/top-k geometry (35B: 256/8; 180B: 512/10).
pub fn routerGeometry(c: *const @import("config.zig").Config) !void {
    const ok_35b = c.experts == experts and c.top_k == top;
    const ok_180b = c.experts == 512 and c.top_k == 10;
    if (!ok_35b and !ok_180b) return error.Qwen4RouterGeometry;
}
