//! Mamba-2 recurrence dispatch for Nemotron-H (1-dispatch fused decode + 3-dispatch prefill).
const std = @import("std");
const mtl = @import("metal4.zig");
const owner_mod = @import("model.zig");
const weights = @import("weights.zig");
const Model = owner_mod.Model;
const MambaConvParams = owner_mod.MambaConvParams;
const MambaDec1FusedParams = owner_mod.MambaDec1FusedParams;
const MambaNormParams = owner_mod.MambaNormParams;
const MambaSsmParams = owner_mod.MambaSsmParams;

fn envTruthy(val: ?[]const u8) bool {
    const sl = val orelse return false;
    return sl.len > 0 and !std.mem.eql(u8, sl, "0") and !std.mem.eql(u8, sl, "false");
}

/// Opt-in gate for 1-dispatch fused Mamba-2 decode (`MLX_TF_FUSED_MAMBA=1`); default is exact 3-dispatch.
pub fn fusedMambaEnabled(fused_env: ?[]const u8, unfused_env: ?[]const u8) bool {
    if (envTruthy(unfused_env)) return false;
    return envTruthy(fused_env);
}

/// Returns true only when fused Mamba-2 decode is explicitly opted in and shape/pipeline qualify.
pub fn shouldUseFusedMamba(
    rows: u32,
    commit_immediately: bool,
    ssm_state_size: usize,
    group_size: usize,
    has_kernel: bool,
    fused_env: ?[]const u8,
    unfused_env: ?[]const u8,
) bool {
    return rows == 1 and commit_immediately and ssm_state_size == 128 and
        group_size == 512 and has_kernel and fusedMambaEnabled(fused_env, unfused_env);
}

fn readFusedMambaEnv() bool {
    const fused_env: ?[]const u8 = if (std.c.getenv("MLX_TF_FUSED_MAMBA")) |v| std.mem.span(v) else null;
    const unfused_env: ?[]const u8 = if (std.c.getenv("MLX_TF_UNFUSED_MAMBA")) |v| std.mem.span(v) else null;
    return fusedMambaEnabled(fused_env, unfused_env);
}

pub fn dispatchRecurrence(
    self: *Model,
    enc: *mtl.Encoder,
    mw: weights.MambaLayerWeights,
    h_in_ref: mtl.BufferRef,
    h_out_ref: mtl.BufferRef,
    st_ref: mtl.BufferRef,
    rows: u32,
    mamba_inter: u32,
    mamba_conv: u32,
    mamba_in_stride: u32,
    norm_sums_stride: u32,
    commit_immediately: bool,
) void {
    const c = self.c;
    const use_mamba_fused_1 = shouldUseFusedMamba(
        rows,
        commit_immediately,
        c.ssm_state_size,
        c.mambaInterDim() / c.mamba_n_groups,
        self.p.mamba2_dec1_fused != null,
        if (readFusedMambaEnv()) "1" else null,
        null,
    );
    if (use_mamba_fused_1) {
        enc.setPipeline(self.p.mamba2_dec1_fused.?);
        enc.setBuffer(self.proj_big_buf, 0, 0);
        enc.setRef(mw.conv_weight, 1);
        enc.setRef(mw.conv_bias, 2);
        enc.setRef(h_in_ref, 3);
        enc.setRef(h_out_ref, 4);
        enc.setRef(st_ref, 5);
        enc.setRef(mw.a_log, 6);
        enc.setRef(mw.d_skip, 7);
        enc.setRef(mw.dt_bias, 8);
        enc.setRef(mw.mamba_norm, 9);
        enc.setBuffer(self.act_buf, 0, 10);
        enc.setBuffer(self.sums_buf, 0, 11);
        enc.setValue(MambaDec1FusedParams{
            .num_heads = @intCast(c.mamba_num_heads),
            .head_dim = @intCast(c.mamba_head_dim),
            .n_groups = @intCast(c.mamba_n_groups),
            .d_state = @intCast(c.ssm_state_size),
            .inter_dim = mamba_inter,
            .conv_dim = mamba_conv,
            .in_proj_stride = mamba_in_stride,
            .group_size = @intCast(c.mambaInterDim() / c.mamba_n_groups),
            .sums_stride = norm_sums_stride,
            .dt_min = c.dt_min,
            .dt_max = c.dt_max,
            .eps = c.rms_eps,
        }, 12);
        enc.dispatchGroups(.{ .width = c.mamba_n_groups, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();
        return;
    }

    enc.setPipeline(self.p.mamba2_conv_silu.?);
    enc.setBuffer(self.proj_big_buf, 0, 0);
    enc.setRef(mw.conv_weight, 1);
    enc.setRef(mw.conv_bias, 2);
    enc.setRef(h_in_ref, 3);
    enc.setBuffer(self.mamba_conv_out_buf, 0, 4);
    enc.setRef(h_out_ref, 5);
    enc.setValue(MambaConvParams{
        .rows = rows,
        .inter_dim = mamba_inter,
        .conv_dim = mamba_conv,
        .in_proj_stride = mamba_in_stride,
        .commit_hist = if (commit_immediately) 1 else 0,
    }, 6);
    enc.dispatchThreads(.{ .width = mamba_conv, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();

    enc.setPipeline(self.p.mamba2_ssm_scan.?);
    enc.setBuffer(self.mamba_conv_out_buf, 0, 0);
    enc.setBuffer(self.proj_big_buf, 0, 1);
    enc.setRef(mw.a_log, 2);
    enc.setRef(mw.dt_bias, 3);
    enc.setRef(mw.d_skip, 4);
    enc.setRef(st_ref, 5);
    enc.setBuffer(self.mamba_ssm_out_buf, 0, 6);
    enc.setValue(MambaSsmParams{
        .rows = rows,
        .num_heads = @intCast(c.mamba_num_heads),
        .head_dim = @intCast(c.mamba_head_dim),
        .n_groups = @intCast(c.mamba_n_groups),
        .d_state = @intCast(c.ssm_state_size),
        .conv_dim = mamba_conv,
        .in_proj_stride = mamba_in_stride,
        .dt_offset = mamba_inter + mamba_conv,
        .commit_state = if (commit_immediately) 1 else 0,
        .dt_min = c.dt_min,
        .dt_max = c.dt_max,
    }, 7);
    enc.dispatchGroups(.{ .width = c.mamba_num_heads, .height = c.mamba_head_dim / 4, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.barrier();

    enc.setPipeline(self.p.mamba2_norm_gate_sums.?);
    enc.setBuffer(self.mamba_ssm_out_buf, 0, 0);
    enc.setBuffer(self.proj_big_buf, 0, 1);
    enc.setRef(mw.mamba_norm, 2);
    enc.setBuffer(self.act_buf, 0, 3);
    enc.setBuffer(self.sums_buf, 0, 4);
    enc.setValue(MambaNormParams{
        .rows = rows,
        .inter_dim = mamba_inter,
        .n_groups = @intCast(c.mamba_n_groups),
        .group_size = @intCast(c.mambaInterDim() / c.mamba_n_groups),
        .in_proj_stride = mamba_in_stride,
        .sums_stride = norm_sums_stride,
        .eps = c.rms_eps,
    }, 5);
    enc.dispatchGroups(.{ .width = c.mamba_n_groups, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();
}
