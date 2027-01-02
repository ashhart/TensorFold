//! Served shapes, dispatch specs, and entry table for NemoChonk EXL3 CUDA kernel contracts.
const core = @import("core");

const c = core.contract.spec;

pub const moe_e: usize = 6;
pub const moe_topk: usize = 2;
pub const moe_act = [moe_e]u32{ 0, 1, 127, 128, 129, 385 };
pub const moe_pad = [moe_e]u32{ 128, 128, 128, 128, 256, 512 };
pub const moe_max_pad: u32 = 512;

pub const Kind = enum {
    rot_in,
    rot_out,
    relu2_rot,
    p64,
    small,
    dense_pre,
    dense_dispatch,
    moe_dec,
    moe_pre,
    rms_norm,
};

pub const ControlKind = enum {
    none,
    flip_suh,
    drop_splits,
    drop_prefill_tail,
    moe_no_mask,
};

pub const Entry = struct {
    name: []const u8,
    kind: Kind,
    bits: u8 = 4,
    ctl: ControlKind = .none,
};

pub const entries = [_]Entry{
    .{ .name = "cuda nemochonk nc_exl3_rot_in", .kind = .rot_in },
    .{ .name = "cuda nemochonk nc_exl3_rot_out", .kind = .rot_out },
    .{ .name = "cuda nemochonk nc_exl3_rot_out_relu2_rot_in", .kind = .relu2_rot },
    .{ .name = "cuda nemochonk nc_exl3_k6_p64 (64-row exact split-K 1/2/4)", .kind = .p64, .bits = 6 },
    .{ .name = "cuda nemochonk nc_exl3_k4_p64 (64-row exact split-K 1/2/4)", .kind = .p64, .bits = 4 },
    .{ .name = "cuda nemochonk nc_exl3_k3_p64 (64-row exact split-K 1/2/4)", .kind = .p64, .bits = 3 },
    .{ .name = "cuda nemochonk nc_exl3_k6_small (m4/m8/m16, split-K 1/2/4)", .kind = .small, .bits = 6 },
    .{ .name = "cuda nemochonk nc_exl3_k4_small (m4/m8/m16, split-K 1/2/4)", .kind = .small, .bits = 4 },
    .{ .name = "cuda nemochonk nc_exl3_k3_small (m4/m8/m16, split-K 1/2/4)", .kind = .small, .bits = 3 },
    .{ .name = "cuda nemochonk nc_exl3_k6_prefill_p64 (>48 rows bit-exact)", .kind = .dense_pre, .bits = 6 },
    .{ .name = "cuda nemochonk nc_exl3_k4_prefill_p64 (>48 rows bit-exact)", .kind = .dense_pre, .bits = 4 },
    .{ .name = "cuda nemochonk nc_exl3_k3_prefill_p64 (>48 rows bit-exact)", .kind = .dense_pre, .bits = 3 },
    .{ .name = "cuda nemochonk nc_exl3_k6_dense_dispatch (<=16/17..48/>48 seam)", .kind = .dense_dispatch, .bits = 6 },
    .{ .name = "cuda nemochonk nc_exl3_k4_dense_dispatch (<=16/17..48/>48 seam)", .kind = .dense_dispatch, .bits = 4 },
    .{ .name = "cuda nemochonk nc_exl3_k3_dense_dispatch (<=16/17..48/>48 seam)", .kind = .dense_dispatch, .bits = 3 },
    .{ .name = "cuda nemochonk nc_xp_exl3 pruned MoE decode (4bpw)", .kind = .moe_dec, .bits = 4 },
    .{ .name = "cuda nemochonk nc_xp_exl3 pruned MoE decode (3.5bpw mul1)", .kind = .moe_dec, .bits = 35 },
    .{ .name = "cuda nemochonk nc_xp_exl3 pruned MoE decode (3bpw)", .kind = .moe_dec, .bits = 3 },
    .{ .name = "cuda nemochonk nc_xp_exl3 pruned MoE decode (2.5bpw mul1)", .kind = .moe_dec, .bits = 25 },
    .{ .name = "cuda nemochonk nc_xp_exl3 pruned MoE prefill (4bpw)", .kind = .moe_pre, .bits = 4 },
    .{ .name = "cuda nemochonk nc_xp_exl3 pruned MoE prefill (3.5bpw mul1)", .kind = .moe_pre, .bits = 35 },
    .{ .name = "cuda nemochonk nc_xp_exl3 pruned MoE prefill (3bpw)", .kind = .moe_pre, .bits = 3 },
    .{ .name = "cuda nemochonk nc_xp_exl3 pruned MoE prefill (2.5bpw mul1)", .kind = .moe_pre, .bits = 25 },
    .{ .name = "cuda nemochonk nc_rms_norm_f32_to_bf16", .kind = .rms_norm },
    .{ .name = "control: nemochonk nc_exl3_rot_in with flipped suh", .kind = .rot_in, .ctl = .flip_suh },
    .{ .name = "control: nemochonk nc_exl3_k4_small launching 1 split when splits > 1", .kind = .small, .bits = 4, .ctl = .drop_splits },
    .{ .name = "control: nemochonk nc_exl3_k4_prefill_p64 dropping unaligned >48 tail rows", .kind = .dense_pre, .bits = 4, .ctl = .drop_prefill_tail },
    .{ .name = "control: nemochonk nc_xp_exl3 pruned MoE decode ignoring active_i mask", .kind = .moe_dec, .bits = 4, .ctl = .moe_no_mask },
    .{ .name = "control: nemochonk nc_xp_exl3 pruned MoE prefill ignoring active_i mask", .kind = .moe_pre, .bits = 4, .ctl = .moe_no_mask },
};

pub fn chooseSplits(n: usize, k: usize) u32 {
    const k_tiles = k >> 4;
    if (n >= 4096) return 1;
    if (n >= 2048 and k_tiles >= 8) return 2;
    if (k_tiles >= 16) return 4;
    return 1;
}

pub fn rmsOutOff(k: usize, n: usize) u32 {
    return if (n < k) @intCast(k - n) else 0;
}

fn depthRot(_: c.Shape) usize {
    return 15;
}
fn depthSmall(s: c.Shape) usize {
    return s.k / chooseSplits(s.n, s.k) + 16;
}
fn depthDense(s: c.Shape) usize {
    return s.k + 64;
}
fn depthMoe(s: c.Shape) usize {
    return s.k + moe_max_pad;
}

const s_rot_in = [_]c.Shape{
    .{ .rows = 4, .n = 768, .k = 768 },
    .{ .rows = 1, .n = 128, .k = 128 },
    .{ .rows = 17, .n = 384, .k = 384 },
    .{ .rows = 49, .n = 3072, .k = 3072 },
    .{ .rows = 1, .n = 12288, .k = 12288 },
};
const s_rot_out = [_]c.Shape{
    .{ .rows = 4, .n = 768, .k = 768 },
    .{ .rows = 1, .n = 128, .k = 128 },
    .{ .rows = 17, .n = 3072, .k = 12288 },
    .{ .rows = 49, .n = 12288, .k = 3072 },
};
const s_relu2_rot = [_]c.Shape{
    .{ .rows = 4, .n = 768, .k = 768 },
    .{ .rows = 1, .n = 128, .k = 128 },
    .{ .rows = 17, .n = 3072, .k = 12288 },
    .{ .rows = 49, .n = 4096, .k = 3072 },
    .{ .rows = 4, .n = 12288, .k = 3072 },
};
const s_p64 = [_]c.Shape{
    .{ .rows = 49, .n = 768, .k = 768 },
    .{ .rows = 1, .n = 128, .k = 12288 },
    .{ .rows = 17, .n = 768, .k = 3072 },
    .{ .rows = 49, .n = 3072, .k = 768 },
    .{ .rows = 64, .n = 3072, .k = 3072 },
    .{ .rows = 65, .n = 768, .k = 768 },
    .{ .rows = 49, .n = 12288, .k = 3072 },
    .{ .rows = 49, .n = 3072, .k = 12288 },
};
const s_small = [_]c.Shape{
    .{ .rows = 4, .n = 128, .k = 256 },
    .{ .rows = 1, .n = 128, .k = 128 },
    .{ .rows = 1, .n = 128, .k = 12288 },
    .{ .rows = 4, .n = 768, .k = 3072 },
    .{ .rows = 5, .n = 3072, .k = 768 },
    .{ .rows = 8, .n = 768, .k = 768 },
    .{ .rows = 9, .n = 3072, .k = 768 },
    .{ .rows = 16, .n = 768, .k = 768 },
    .{ .rows = 4, .n = 3072, .k = 3072 },
    .{ .rows = 1, .n = 12288, .k = 3072 },
    .{ .rows = 1, .n = 3072, .k = 12288 },
    .{ .rows = 16, .n = 3072, .k = 3072 },
};
const s_dense_pre = [_]c.Shape{
    .{ .rows = 49, .n = 768, .k = 768 },
    .{ .rows = 1, .n = 128, .k = 12288 },
    .{ .rows = 56, .n = 3072, .k = 768 },
    .{ .rows = 49, .n = 768, .k = 3072 },
    .{ .rows = 64, .n = 3072, .k = 3072 },
    .{ .rows = 49, .n = 12288, .k = 3072 },
    .{ .rows = 49, .n = 3072, .k = 12288 },
    .{ .rows = 1025, .n = 128, .k = 256 },
};
const s_dense_dispatch = [_]c.Shape{
    .{ .rows = 48, .n = 768, .k = 768 },
    .{ .rows = 1, .n = 128, .k = 3072 },
    .{ .rows = 1, .n = 768, .k = 768 },
    .{ .rows = 16, .n = 768, .k = 768 },
    .{ .rows = 17, .n = 768, .k = 768 },
    .{ .rows = 49, .n = 768, .k = 768 },
    .{ .rows = 48, .n = 3072, .k = 768 },
    .{ .rows = 49, .n = 3072, .k = 768 },
};
const s_moe_dec = [_]c.Shape{
    .{ .rows = 4, .n = 768, .k = 768 },
    .{ .rows = 1, .n = 128, .k = 128 },
    .{ .rows = 5, .n = 768, .k = 768 },
    .{ .rows = 8, .n = 768, .k = 768 },
    .{ .rows = 9, .n = 768, .k = 768 },
    .{ .rows = 16, .n = 768, .k = 768 },
    .{ .rows = 4, .n = 1536, .k = 1536 },
};
const s_moe_pre = [_]c.Shape{
    .{ .rows = 17, .n = 768, .k = 768 },
    .{ .rows = 33, .n = 768, .k = 768 },
    .{ .rows = 49, .n = 768, .k = 768 },
    .{ .rows = 64, .n = 768, .k = 768 },
    .{ .rows = 65, .n = 768, .k = 768 },
    .{ .rows = 17, .n = 1536, .k = 1536 },
};
const s_rms = [_]c.Shape{
    .{ .rows = 4, .n = 768, .k = 768 },
    .{ .rows = 1, .n = 128, .k = 256 },
    .{ .rows = 16, .n = 1536, .k = 1536 },
    .{ .rows = 49, .n = 768, .k = 768 },
    .{ .rows = 64, .n = 384, .k = 768 },
};

pub fn specOf(e: Entry) c.Spec {
    const no: c.Tile = .{};
    const t256: c.Tile = .{ .size = 256, .step = 128, .min = 128 };
    const t512: c.Tile = .{ .size = 512, .step = 128, .min = 128 };
    const f16_only: c.Sums = .{ .f16 = 4, .bf16 = 0, .exact = false, .why = "FP32 accumulation proven against FP16 overflow/drift on stress inputs" };
    const f16_bf16: c.Sums = .{ .f16 = 4, .bf16 = 4, .exact = false, .why = "FP32 accumulation proven against FP16 and BF16 drift on stress inputs" };
    return switch (e.kind) {
        .rot_in => .{ .name = e.name, .accum = .f32, .depth = depthRot, .ops = 4, .out = .f16, .tiles = .{ .{ .size = 16, .min = 1 }, no, t512 }, .served = &s_rot_in, .sums = f16_only },
        .rot_out => .{ .name = e.name, .accum = .f32, .depth = depthRot, .ops = 4, .out = .bf16, .tiles = .{ .{ .size = 16, .min = 1 }, t512, no }, .served = &s_rot_out, .sums = f16_bf16 },
        .relu2_rot => .{ .name = e.name, .accum = .f32, .depth = depthRot, .ops = 24, .mids = 2, .out = .f16, .store = .bf16, .nan = .{ .stated = "nc_clamped_relu2 maps x <= 0 and NaN to 0; post-activation suh_w2 propagates NaN" }, .tiles = .{ .{ .size = 16, .min = 1 }, t512, no }, .served = &s_relu2_rot, .sums = f16_bf16 },
        .p64 => .{ .name = e.name, .accum = .f32, .depth = depthSmall, .ops = 4, .out = .f32, .tiles = .{ .{ .size = 64, .min = 1 }, t256, t256 }, .served = &s_p64, .sums = f16_bf16 },
        .small => .{ .name = e.name, .accum = .f32, .depth = depthSmall, .ops = 4, .out = .f32, .tiles = .{ .{ .size = 16, .min = 1 }, t256, t256 }, .served = &s_small, .sums = f16_bf16 },
        .dense_pre => .{ .name = e.name, .accum = .f32, .depth = depthDense, .ops = 12, .mids = 1, .out = .bf16, .tiles = .{ .{ .size = 64, .min = 1 }, t256, t256 }, .served = &s_dense_pre, .sums = f16_only },
        .dense_dispatch => .{ .name = e.name, .accum = .f32, .depth = depthDense, .ops = 12, .mids = 1, .out = .bf16, .tiles = .{ .{ .size = 48, .min = 1 }, no, no }, .served = &s_dense_dispatch, .sums = f16_only },
        .moe_dec => .{ .name = e.name, .accum = .f32, .depth = depthMoe, .ops = 48, .mids = 2, .out = .f32, .store = .bf16, .nan = .{ .stated = "nc_clamped_relu2 maps x <= 0 and NaN to 0; router weights propagate NaN and infinities" }, .tiles = .{ .{ .size = 16, .min = 1 }, no, t256 }, .served = &s_moe_dec, .sums = f16_only },
        .moe_pre => .{ .name = e.name, .accum = .f32, .depth = depthMoe, .ops = 48, .mids = 2, .out = .f32, .store = .bf16, .nan = .{ .stated = "nc_clamped_relu2 maps x <= 0 and NaN to 0; router weights propagate NaN and infinities" }, .tiles = .{ .{ .size = 64, .min = 17 }, no, t256 }, .served = &s_moe_pre, .sums = f16_only },
        .rms_norm => .{ .name = e.name, .accum = .f32, .depth = depthDense, .ops = 8, .out = .bf16, .tiles = .{ .{ .size = 16, .min = 1 }, t256, t256 }, .served = &s_rms, .sums = f16_only },
    };
}
