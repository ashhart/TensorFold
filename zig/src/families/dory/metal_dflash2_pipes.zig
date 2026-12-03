//! Metal kernel pipelines, arg structs, and eligibility helpers for Dory 2DSD-DFlash.
const std = @import("std");
const mtl = @import("metal");
const ks = @import("kernel_sources");
const dc = @import("metal_dflash2_config.zig");
const model = @import("metal_model.zig");
const st = @import("metal_state.zig");

const Model = model.Model;

pub const Config = dc.Config;
pub const max_block = dc.max_block;
pub const key_block: u32 = 512;

/// RAM-scaled absorb chunk width: 256 on <= 6 GiB (8 GB Mac), 512 on <= 14 GiB (16 GB Mac), 2048 on 32+ GB.
pub fn absorbRowsFor(dev: mtl.Device) usize {
    const ws_gib = dev.maxWorkingSet() >> 30;
    if (ws_gib <= 6) return 256;
    if (ws_gib <= 14) return 512;
    return 2048;
}

pub fn keyBlocksFor(ring: u32) usize {
    return (@as(usize, ring) + key_block - 1) / key_block + 2;
}

pub fn canBatchedFp8Head(target: *const Model) bool {
    if (target.weights.head != .fp8) return false;
    const fh = target.weights.head.fp8;
    return target.fp8_head != null and target.fp8_head.? == .m3 and fh.k % 128 == 0 and fh.n >= 64 and fh.w.offset % 4 == 0;
}

pub fn canBatchedK5Head(target: *const Model) bool {
    if (target.weights.head != .exl3 or target.exl3_m3 == null or target.exl3_nax != null) return false;
    const hm = target.weights.head.exl3.matrix;
    return hm.width.halves == 10 and hm.codebook == .mcg and hm.suh_format == .f16 and hm.svh_format == .f16 and hm.n % 128 == 0 and hm.k % 128 == 0;
}

pub fn isNaxHeadEligible(target: *const Model) bool {
    if (target.weights.head != .exl3 or target.exl3_nax == null) return false;
    const hm = target.weights.head.exl3.matrix;
    return hm.codebook == .mcg and (hm.width.halves == 6 or hm.width.halves == 8 or hm.width.halves == 10) and
        hm.suh_format == .f16 and hm.svh_format == .f16 and hm.k % 128 == 0 and hm.n % 128 == 0;
}

pub fn drafterExl3HeadBytes(target: *const Model, c: *const Config, hold_batch: usize) usize {
    if (target.weights.head != .exl3) return 0;
    if (isNaxHeadEligible(target)) return 0;
    if (canBatchedK5Head(target)) {
        return hold_batch * (c.block - 1) * target.weights.head.exl3.matrix.k * 2;
    }
    return target.exl3HeadScratchBytes(@max(@as(usize, c.block - 1), st.window_rows));
}

pub const df_names = [_][:0]const u8{
    "tf_dory_df_rmsnorm",
    "tf_dory_df_mask_rows",
    "tf_dory_df_init_blocks",
    "tf_dory_df_gather_taps",
    "tf_dory_df_pack_draft_rows",
    "tf_dory_df_copy_taps",
    "tf_dory_df_qk_norm_rope",
    "tf_dory_df_qk_norm_rope_absorb_batch",
    "tf_dory_df_qk_norm_rope_batch",
    "tf_dory_df_attn_vec",
    "tf_dory_df_attn_vec_batch",
    "tf_dory_df_attn_vec_gqa_r2",
    "tf_dory_df_attn_vec_gqa_r4",
    "tf_dory_df_attn_vec_batch_gqa_r2",
    "tf_dory_df_attn_vec_batch_gqa_r4",
    "tf_dory_df_merge_vec",
    "tf_dory_df_merge_vec_batch",
    "tf_dory_df_swiglu",
};
pub const DfKernel = enum {
    rmsnorm,
    mask_rows,
    init_blocks,
    gather_taps,
    pack_draft_rows,
    copy_taps,
    qk_norm_rope,
    qk_norm_rope_absorb_batch,
    qk_norm_rope_batch,
    attn_vec,
    attn_vec_batch,
    attn_vec_gqa_r2,
    attn_vec_gqa_r4,
    attn_vec_batch_gqa_r2,
    attn_vec_batch_gqa_r4,
    merge_vec,
    merge_vec_batch,
    swiglu,
};

pub const fp4_names = [_][:0]const u8{
    "rc_fp4_matvec_1",
    "rc_fp4_matvec_2",
    "rc_fp4_matvec_4",
    "rc_fp4_matvec_8",
    "rc_fp4_matvec_16",
    "rc_fp4_matvec_32",
};

pub const Nvfp4NaxPipes = struct {
    single: [6]mtl.Pipeline,
    pair: [6]mtl.Pipeline,
    qkv_m16: mtl.Pipeline,
    qkv_pf: mtl.Pipeline,
    sk4_m16: mtl.Pipeline,
    sk4_pf: mtl.Pipeline,
    attn_nax_split: mtl.Pipeline,

    pub fn band(rows: usize) usize {
        return if (rows <= 1) 0 else if (rows <= 2) 1 else if (rows <= 4) 2 else if (rows <= 8) 3 else if (rows <= 16) 4 else 5;
    }

    pub fn load(gpa: std.mem.Allocator, device: mtl.Device) !Nvfp4NaxPipes {
        const src = try model.nvfp4NaxSource(gpa);
        defer gpa.free(src);
        const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const names = [_][:0]const u8{
            "tf_dory_nvfp4_m1",
            "tf_dory_nvfp4_m2",
            "tf_dory_nvfp4_m4",
            "tf_dory_nvfp4_m8",
            "tf_dory_nvfp4_m16",
            "tf_dory_nvfp4_pf",
            "tf_dory_nvfp4_pair_m1",
            "tf_dory_nvfp4_pair_m2",
            "tf_dory_nvfp4_pair_m4",
            "tf_dory_nvfp4_pair_m8",
            "tf_dory_nvfp4_pair_m16",
            "tf_dory_nvfp4_pair_pf",
            "tf_dory_nvfp4_qkv_m16",
            "tf_dory_nvfp4_qkv_pf",
            "tf_dory_nvfp4_sk4_m16",
            "tf_dory_nvfp4_sk4_pf",
            "tf_dory_df_attn_nax_split",
        };
        var ps: [names.len]mtl.Pipeline = undefined;
        var made: usize = 0;
        errdefer for (ps[0..made]) |p| p.deinit();
        for (names, 0..) |nm, i| {
            ps[i] = try mtl.Pipeline.init(device, lib, nm, false);
            made += 1;
        }
        return .{
            .single = ps[0..6].*,
            .pair = ps[6..12].*,
            .qkv_m16 = ps[12],
            .qkv_pf = ps[13],
            .sk4_m16 = ps[14],
            .sk4_pf = ps[15],
            .attn_nax_split = ps[16],
        };
    }

    pub fn deinit(p: *Nvfp4NaxPipes) void {
        for (p.single) |x| x.deinit();
        for (p.pair) |x| x.deinit();
        p.qkv_m16.deinit();
        p.qkv_pf.deinit();
        p.sk4_m16.deinit();
        p.sk4_pf.deinit();
        p.attn_nax_split.deinit();
    }
};

pub const Nvfp4M3Pipes = struct {
    single: [5]mtl.Pipeline, // m4, m8, m16, pf, pf64
    pair: [5]mtl.Pipeline, // pair_m4, pair_m8, pair_m16, pair_pf, pair_pf64
    qkv: [5]mtl.Pipeline, // qkv_m4, qkv_m8, qkv_m16, qkv_pf, qkv_pf64
    sk4: [2]mtl.Pipeline, // sk4_m8, sk4_m16
    sk_m4: mtl.Pipeline,
    sk_pf32: mtl.Pipeline,
    sk_pf64: mtl.Pipeline,

    pub fn band(rows: usize) usize {
        return if (rows <= 4) 0 else if (rows <= 8) 1 else if (rows <= 16) 2 else if (rows <= 32) 3 else 4;
    }

    pub fn load(device: mtl.Device) !Nvfp4M3Pipes {
        const lib = try mtl.Library.fromSource(device, ks.dory_nvfp4_pre_m5, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const names = [_][:0]const u8{
            "tf_dory_nvfp4_m3_m4",
            "tf_dory_nvfp4_m3_m8",
            "tf_dory_nvfp4_m3_m16",
            "tf_dory_nvfp4_m3_pf",
            "tf_dory_nvfp4_m3_pf64",
            "tf_dory_nvfp4_m3_pair_m4",
            "tf_dory_nvfp4_m3_pair_m8",
            "tf_dory_nvfp4_m3_pair_m16",
            "tf_dory_nvfp4_m3_pair_pf",
            "tf_dory_nvfp4_m3_pair_pf64",
            "tf_dory_nvfp4_m3_qkv_m4",
            "tf_dory_nvfp4_m3_qkv_m8",
            "tf_dory_nvfp4_m3_qkv_m16",
            "tf_dory_nvfp4_m3_qkv_pf",
            "tf_dory_nvfp4_m3_qkv_pf64",
            "tf_dory_nvfp4_m3_sk4_m8",
            "tf_dory_nvfp4_m3_sk4_m16",
            "tf_dory_nvfp4_m3_sk_m4",
            "tf_dory_nvfp4_m3_sk_pf32",
            "tf_dory_nvfp4_m3_sk_pf64",
        };
        var ps: [names.len]mtl.Pipeline = undefined;
        var made: usize = 0;
        errdefer for (ps[0..made]) |p| p.deinit();
        for (names, 0..) |nm, i| {
            ps[i] = try mtl.Pipeline.init(device, lib, nm, false);
            made += 1;
        }
        return .{
            .single = ps[0..5].*,
            .pair = ps[5..10].*,
            .qkv = ps[10..15].*,
            .sk4 = ps[15..17].*,
            .sk_m4 = ps[17],
            .sk_pf32 = ps[18],
            .sk_pf64 = ps[19],
        };
    }

    pub fn deinit(p: *Nvfp4M3Pipes) void {
        for (p.single) |x| x.deinit();
        for (p.pair) |x| x.deinit();
        for (p.qkv) |x| x.deinit();
        for (p.sk4) |x| x.deinit();
        p.sk_m4.deinit();
        p.sk_pf32.deinit();
        p.sk_pf64.deinit();
    }
};

pub const NormArgs = extern struct {
    rows: u32,
    width: u32,
    add: u32,
    eps: f32,
    global: f32 = 0,
    sk: u32 = 0,
    compact_blk: u32 = 0,
    pad: u32 = 0,
};
pub const QkArgs = extern struct {
    rows: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    pos: u32,
    ring: u32,
    q_stride: u32,
    kv_stride: u32,
    eps: f32,
    pad: u32 = 0,
};
pub const VecArgs = extern struct {
    rows: u32,
    pos: u32,
    heads: u32,
    groups: u32,
    ring: u32,
    window: u32,
    blocks: u32,
    chunk: u32,
    first: u32,
    scale: f32,
    hi: u32,
    floor: u32,
};
pub const MergeArgs = extern struct {
    rows: u32,
    pos: u32,
    heads: u32,
    groups: u32,
    ring: u32,
    window: u32,
    blocks: u32,
    chunk: u32,
    first: u32,
    scale: f32,
};
pub const Fp4Args = extern struct { rows: u32, n: u32, k: u32, ldy: u32, global: f32 };
pub const NaxFp4Args = extern struct { rows: u32, n: u32, k: u32, ldy: u32, global: f32, sk: u32 = 0 };
pub const NaxFp4PairArgs = extern struct { rows: u32, k: u32, n0: u32, n1: u32, ldy0: u32, ldy1: u32, g0: f32, g1: f32 };
pub const NaxFp4QkvArgs = extern struct {
    rows: u32,
    k: u32,
    nq: u32,
    nk: u32,
    nv: u32,
    ldyq: u32,
    ldyk: u32,
    ldyv: u32,
    gq: f32,
    gk: f32,
    gv: f32,
    pad: u32 = 0,
};

pub const TapSegDesc = extern struct {
    src_ptr: u64,
    rows: u32,
    row_off: u32,
};

pub const GatherArgs = extern struct {
    width4: u32,
    n_segs: u32,
    pad0: u32 = 0,
    pad1: u32 = 0,
};

pub const KvSegDesc = extern struct {
    k_ptr: u64,
    v_ptr: u64,
    p0: u32,
    rows: u32,
    row_off: u32,
    pad: u32 = 0,
};

pub const BlkDesc = extern struct {
    k_ptr: u64,
    v_ptr: u64,
    anchor: u32,
    hi: u32,
    floor_k: u32,
    first: u32,
    blocks: u32,
    row_base: u32,
};

pub const QkBatchArgs = extern struct {
    rows: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    ring: u32,
    q_stride: u32,
    kv_stride: u32,
    n_blocks: u32,
    eps: f32,
    pad: u32 = 0,
};

pub const VecBatchArgs = extern struct {
    rows: u32,
    heads: u32,
    groups: u32,
    ring: u32,
    chunk: u32,
    max_blocks: u32,
    n_blocks: u32,
    row_stride: u32,
    scale: f32,
    pad: u32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(NormArgs) == 32);
    std.debug.assert(@sizeOf(TapSegDesc) == 16);
    std.debug.assert(@sizeOf(KvSegDesc) == 32);
    std.debug.assert(@sizeOf(BlkDesc) == 40);
    std.debug.assert(@sizeOf(QkBatchArgs) == 40);
    std.debug.assert(@sizeOf(VecBatchArgs) == 40);
}

pub fn msNow() f64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(f64, @floatFromInt(ts.sec)) * 1e3 + @as(f64, @floatFromInt(ts.nsec)) * 1e-6;
}

pub fn canNaxFp4(w: dc.Fp4Linear) bool {
    return w.k >= 128 and w.k % 128 == 0 and w.n % 32 == 0 and w.w.offset % 2 == 0;
}

pub fn canM3Fp4(w: dc.Fp4Linear) bool {
    return w.k >= 32 and w.k % 32 == 0 and w.n % 16 == 0 and w.w.offset % 4 == 0;
}

pub fn isHighCoreDevice(dev: mtl.Device) bool {
    const nm = std.mem.span(dev.name());
    if (std.mem.indexOf(u8, nm, "Ultra") != null or std.mem.indexOf(u8, nm, "Max") != null) return true;
    return dev.maxWorkingSet() >= (32 << 30);
}

pub inline fn sync(e: mtl.ComputeEncoder, concurrent: bool) void {
    if (concurrent) e.barrier();
}

pub fn failed(msg: [*:0]const u8) anyerror {
    std.log.err("dory 2DSD-DFlash drafter: command buffer failed: {s}", .{msg});
    return error.GpuFailed;
}
