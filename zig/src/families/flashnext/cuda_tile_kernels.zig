//! The prompt tiles' modules (flashnext_fact, _hcf, _hcn and _fexp): their instances' names, shared bytes and loading.
const cuda = @import("cuda");

/// Prompt rows on qmm.cu's arithmetic (flashnext_fact.cu): 64 x 128 tiles, two groups a stage, the lane tile's bits.
pub const cubin_fact: [:0]const u8 = "_ZN4fact11fact_kernelILi64ELi128ELi2ELi4ELi3ELi2ELb0ELi2ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKfPKjS3_S3_PvPfiiiiiii";
/// The hyper-connection read-out's prompt tiles (flashnext_hcf.cu), fn_hc_down's and fn_hc_upmix's bits.
pub const cubin_hcf_down: [:0]const u8 = "_ZN3hcf10hcf_kernelILi32ELi192ELi2ELi4ELi4ELi2ELb1ELb1ELb0ELi2EEEvPK13__nv_bfloat16PKfPK5uint4S3_S3_PviiiiiiS5_S5_fiii";
pub const cubin_hcf_up: [:0]const u8 = "_ZN3hcf10hcf_kernelILi64ELi128ELi2ELi4ELi3ELi2ELb0ELb0ELb1ELi2EEEvPK13__nv_bfloat16PKfPK5uint4S3_S3_PviiiiiiS5_S5_fiii";
pub const hcf_down_smem: u32 = 4 * (2 * 32 * 64 + 2 * 192 * 16 + 2 * 2 * 192 * 2 + 2 * 32 * 4 + 2 * 32 * 4) + 32 * 16;
pub const hcf_up_smem: u32 = 3 * (2 * 64 * 64 + 2 * 128 * 16 + 2 * 2 * 128 * 2 + 2 * 64 * 4 + 2 * 32 * 4) + 64 * 16;
/// Prompt rows' experts on factored 64-pair tiles (flashnext_fexp.cu), expert_rows' bits: up with SwiGLU, down to fp32.
pub const cubin_fexp_up: [:0]const u8 = "_ZN15tf_fact_experts11fact_kernelILi2ELi2ELi1ELi4ELi2ELi3EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_Pvif";
pub const cubin_fexp_down: [:0]const u8 = "_ZN15tf_fact_experts11fact_kernelILi1ELi0ELi2ELi2ELi4ELi3EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_Pvif";
pub const cubin_fexp_idx_up: [:0]const u8 = "tf_fexp_idx_up";
pub const cubin_fexp_idx_down: [:0]const u8 = "tf_fexp_idx_down";
pub const fexp_smem: u32 = 41472;
pub const fexp_idx_smem: u32 = 39936;
pub const fexp_tile: usize = 64;
pub const cubin_fact_fold: [:0]const u8 = "_ZN4fact11fact_kernelILi64ELi128ELi2ELi4ELi3ELi2ELb0ELi2ELb1ELb1ELb1EEEvPK13__nv_bfloat16PKfPKjS3_S3_PvPfiiiiiii";
pub const fact_smem: u32 = 3 * (2 * 64 * 64 + 2 * 128 * 16 + 2 * 2 * 128 * 2 + 2 * 64 * 4);
/// The BF16 read-out's fused prompt tiles (flashnext_hcn.cu): the down in CTAs of 16 * mt rows, the up+mix at mt 3.
pub const hcn_down_names = [_][:0]const u8{ "fn_hcn_down2", "fn_hcn_down3", "fn_hcn_down4" };
pub const hcn_down_mt = [_]usize{ 2, 3, 4 };
pub const hcn_up_name: [:0]const u8 = "fn_hcn_up3";
pub const hcn_up_mt: usize = 3;
/// Small-M (M <= 16) MXFP8 HC decode kernels (flashnext_hcn_dec_small.cuh) and max N/16 counter slots.
pub const hcn_down_act_2w_sk8_name: [:0]const u8 = "fn_hcn_mxfp8_down_act_2w_sk8";
pub const hcn_up_mix_dec16_k4_name: [:0]const u8 = "fn_hcn_mxfp8_up_mix_dec16_k4";
pub const hcn_up_mix_dec16_k4_n16_name: [:0]const u8 = "fn_hcn_mxfp8_up_mix_dec16_k4_n16";
pub const hcn_down_act_max_tiles: usize = 256;

/// hcn::DnShape's shared bytes: three stages of 16 * mt rows of 64 columns, and the rows' scales.
pub fn hcnDownSmem(mt: usize) u32 {
    return @intCast(3 * 16 * mt * 128 + 16 * mt * 8 * 4);
}

/// hcn::UpShape's shared bytes at K = 320: the act rows (later the terms), the streams' columns and the rows' scales.
pub fn hcnUpSmem(mt: usize) u32 {
    return @intCast(16 * mt * (640 + 256 + 16));
}

pub const TileKernels = struct {
    fact_mod: cuda.Module,
    fact: cuda.Function,
    fact_fold: cuda.Function,
    hcf_mod: cuda.Module,
    hcf_down: cuda.Function,
    hcf_up: cuda.Function,
    hcn_mod: cuda.Module,
    hcn_down: [hcn_down_names.len]cuda.Function,
    hcn_up: cuda.Function,
    hcn_down_act_2w_sk8: cuda.Function,
    hcn_up_mix_dec16_k4: cuda.Function,
    hcn_up_mix_dec16_k4_n16: cuda.Function,
    hc_cnt: cuda.DeviceBuffer,
    /// The device's SMs, over which the fused read-out picks its down tile.
    sms: usize,
    fexp_mod: cuda.Module,
    fexp_up: cuda.Function,
    fexp_down: cuda.Function,
    fexp_idx_up: cuda.Function,
    fexp_idx_down: cuda.Function,

    /// `qwen4`: the 256-wide low-rank build of the read-out tiles (Qwen4-35B-A3B), else Flash Next's 320.
    pub fn selectHcnImage(qwen4: bool, use_vtc: bool, base_125b: []const u8, vtc_125b: []const u8, base_qwen4: []const u8, vtc_qwen4: []const u8) []const u8 {
        const base = if (qwen4) base_qwen4 else base_125b;
        const vtc = if (qwen4) vtc_qwen4 else vtc_125b;
        return cuda.volta_fp16.pick(base, vtc, use_vtc);
    }

    pub fn load(d: *const cuda.Driver, qwen4: bool) !TileKernels {
        var k: TileKernels = undefined;
        const none_mod: cuda.Module = .{ .d = d, .handle = null };
        const none_fn: cuda.Function = .{ .d = d, .handle = null };
        const cap = try d.currentCapability();
        k.fact_mod = if (cap >= 80 and cuda.kernels.flashnext_fact.len > 0) try cuda.Module.load(d, cuda.kernels.flashnext_fact) else none_mod;
        errdefer if (k.fact_mod.handle != null) k.fact_mod.unload();
        if (k.fact_mod.handle != null) {
            k.fact = try k.fact_mod.function(cubin_fact);
            try k.fact.allowDynamicShared(fact_smem);
            k.fact_fold = try k.fact_mod.function(cubin_fact_fold);
            try k.fact_fold.allowDynamicShared(fact_smem);
        } else {
            k.fact = none_fn;
            k.fact_fold = none_fn;
        }
        k.fexp_mod = if (cap >= 80 and cuda.kernels.flashnext_fexp.len > 0) try cuda.Module.load(d, cuda.kernels.flashnext_fexp) else none_mod;
        errdefer if (k.fexp_mod.handle != null) k.fexp_mod.unload();
        if (k.fexp_mod.handle != null) {
            k.fexp_up = try k.fexp_mod.function(cubin_fexp_up);
            try k.fexp_up.allowDynamicShared(fexp_smem);
            k.fexp_down = try k.fexp_mod.function(cubin_fexp_down);
            try k.fexp_down.allowDynamicShared(fexp_smem);
            k.fexp_idx_up = try k.fexp_mod.function(cubin_fexp_idx_up);
            try k.fexp_idx_up.allowDynamicShared(fexp_idx_smem);
            k.fexp_idx_down = try k.fexp_mod.function(cubin_fexp_idx_down);
            try k.fexp_idx_down.allowDynamicShared(fexp_idx_smem);
        } else {
            k.fexp_up = none_fn;
            k.fexp_down = none_fn;
            k.fexp_idx_up = none_fn;
            k.fexp_idx_down = none_fn;
        }
        k.hcf_mod = if (cap >= 80 and cuda.kernels.flashnext_hcf.len > 0) try cuda.Module.load(d, cuda.kernels.flashnext_hcf) else none_mod;
        errdefer if (k.hcf_mod.handle != null) k.hcf_mod.unload();
        if (k.hcf_mod.handle != null) {
            k.hcf_down = try k.hcf_mod.function(cubin_hcf_down);
            try k.hcf_down.allowDynamicShared(hcf_down_smem);
            k.hcf_up = try k.hcf_mod.function(cubin_hcf_up);
            try k.hcf_up.allowDynamicShared(hcf_up_smem);
        } else {
            k.hcf_down = none_fn;
            k.hcf_up = none_fn;
        }
        const use_vtc = try cuda.volta_fp16.active(d);
        const hcn_img = selectHcnImage(qwen4, use_vtc, cuda.kernels.flashnext_hcn, cuda.kernels.flashnext_hcn_vtc, cuda.kernels.flashnext_hcn_qwen4, cuda.kernels.flashnext_hcn_qwen4_vtc);
        k.hcn_mod = try cuda.Module.load(d, hcn_img);
        errdefer k.hcn_mod.unload();
        for (&k.hcn_down, hcn_down_names, hcn_down_mt) |*f, sym, mt| {
            f.* = try k.hcn_mod.function(sym);
            try f.allowDynamicShared(hcnDownSmem(mt));
        }
        k.hcn_up = try k.hcn_mod.function(hcn_up_name);
        try k.hcn_up.allowDynamicShared(hcnUpSmem(hcn_up_mt));
        k.hcn_down_act_2w_sk8 = try k.hcn_mod.function(hcn_down_act_2w_sk8_name);
        k.hcn_up_mix_dec16_k4 = try k.hcn_mod.function(hcn_up_mix_dec16_k4_name);
        k.hcn_up_mix_dec16_k4_n16 = try k.hcn_mod.function(hcn_up_mix_dec16_k4_n16_name);
        k.hc_cnt = try cuda.DeviceBuffer.alloc(d, hcn_down_act_max_tiles * 4);
        errdefer k.hc_cnt.free();
        try k.hc_cnt.fill8(0, null);
        var dev: c_int = 0;
        var sms: c_int = 0;
        try d.check(d.api.cuCtxGetDevice(&dev), "cuCtxGetDevice");
        try d.check(d.api.cuDeviceGetAttribute(&sms, .multiprocessor_count, dev), "cuDeviceGetAttribute");
        k.sms = @intCast(@max(sms, 1));
        return k;
    }

    pub fn unload(k: *TileKernels) void {
        k.hc_cnt.free();
        k.hcn_mod.unload();
        if (k.hcf_mod.handle != null) k.hcf_mod.unload();
        if (k.fexp_mod.handle != null) k.fexp_mod.unload();
        if (k.fact_mod.handle != null) k.fact_mod.unload();
    }
};

test "tile kernels selection owner picks 125B and Qwen4 HCN VTC only on active sm_70" {
    const std = @import("std");
    const vf = cuda.volta_fp16;
    const b125 = "flashnext_hcn";
    const v125 = "flashnext_hcn_vtc";
    const bq4 = "flashnext_hcn_qwen4";
    const vq4 = "flashnext_hcn_qwen4_vtc";
    try std.testing.expectEqualStrings(b125, TileKernels.selectHcnImage(false, vf.enabledFor(7, 0, false), b125, v125, bq4, vq4));
    try std.testing.expectEqualStrings(v125, TileKernels.selectHcnImage(false, vf.enabledFor(7, 0, true), b125, v125, bq4, vq4));
    try std.testing.expectEqualStrings(b125, TileKernels.selectHcnImage(false, vf.enabledFor(7, 0, true), b125, &.{}, bq4, vq4));
    try std.testing.expectEqualStrings(bq4, TileKernels.selectHcnImage(true, vf.enabledFor(7, 0, false), b125, v125, bq4, vq4));
    try std.testing.expectEqualStrings(vq4, TileKernels.selectHcnImage(true, vf.enabledFor(7, 0, true), b125, v125, bq4, vq4));
    try std.testing.expectEqualStrings(bq4, TileKernels.selectHcnImage(true, vf.enabledFor(7, 0, true), b125, v125, bq4, &.{}));
    for ([_][2]u32{ .{ 7, 5 }, .{ 8, 0 }, .{ 8, 6 }, .{ 8, 9 }, .{ 12, 0 }, .{ 12, 1 } }) |cc| {
        try std.testing.expectEqualStrings(b125, TileKernels.selectHcnImage(false, vf.enabledFor(cc[0], cc[1], true), b125, v125, bq4, vq4));
        try std.testing.expectEqualStrings(bq4, TileKernels.selectHcnImage(true, vf.enabledFor(cc[0], cc[1], true), b125, v125, bq4, vq4));
        try std.testing.expect(!try vf.activeFor(cc[0], cc[1]));
    }
}
