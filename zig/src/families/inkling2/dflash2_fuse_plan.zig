//! Host-only launch plans, ABI structs and helpers for fused DFlash2 Q4 linears and ops.
const std = @import("std");
pub const max_batch_rows: u32 = 64;
pub const max_absorb_segs: usize = 16;
pub const max_layers: usize = 8;
pub const max_hidden: u32 = 2304;
pub const max_kg: u32 = 144;
pub const tile_cols: u32 = 32;
pub const head_nsg: u32 = 4;
pub const group_size: u32 = 64;

pub const Q4WideArgs = extern struct {
    rows: u32,
    stride: u32,
    n: u32,
    k: u32,
    kg: u32,
};

pub const Q4XsumArgs = extern struct {
    rows: u32,
    stride: u32,
    k: u32,
    kg: u32,
};

pub const EmbedNormArgs = extern struct {
    rows: u32,
    width: u32,
    eps_emb: f32,
    eps_norm: f32,
};

pub const EmbedFp8NormArgs = extern struct {
    rows: u32,
    width: u32,
    eps_emb: f32,
    eps_norm: f32,
    scale_stride: u32,
    scale_dtype: u32,
    scale_row_div: u32,
    pad: u32 = 0,
};

pub const Conv0XsumArgs = extern struct {
    rows: u32,
    width: u32,
    block: u32,
    groups: u32,
    xs_stride: u32,
    pad: u32 = 0,
};

pub const Conv1NormArgs = extern struct {
    rows: u32,
    width: u32,
    block: u32,
    groups: u32,
    eps: f32,
    xs_stride: u32 = 0,
};

pub const SiluXsumArgs = extern struct {
    rows: u32,
    width: u32,
    xs_stride: u32,
    pad: u32 = 0,
};

pub const MvecXsumArgs = extern struct {
    rows: u32,
    heads: u32,
    topk: u32,
    xs_stride: u32,
    xs_row0: u32 = 0,
    pad: u32 = 0,
};

pub const MvecBatchXsumArgs = extern struct {
    rows: u32,
    heads: u32,
    max_blocks: u32,
    n_blocks: u32,
    xs_stride: u32,
    pad: u32 = 0,
};

pub const WalkSlot = extern struct {
    row_base: u32,
    slots: u32,
    seq_off: u32,
    pad: u32 = 0,
};

pub const WalkBatchArgs = extern struct {
    n_blocks: u32,
    rank: u32,
    top: u32,
    vocab: u32,
    ustride: u32,
    pad: u32 = 0,
};

pub const WalkSampleSlot = extern struct {
    row_base: u32,
    slots: u32,
    seq_off: u32,
    pos0: u32,
    seed_lo: u32,
    seed_hi: u32,
    top_k: u32,
    flags: u32,
    inv_t: f32,
    top_p: f32,
    min_log: f32,
    alpha: f32,
};

pub const WalkBatchSampleArgs = extern struct {
    n_blocks: u32,
    rank: u32,
    top: u32,
    vocab: u32,
    ustride: u32,
    softcap: f32,
};

pub const AbsorbSeg = extern struct {
    src_ptr: u64,
    row0: u32,
    rows: u32,
    pos0: u32,
    seg_idx: u32,
};

pub const GatherXsumArgs = extern struct {
    rows: u32,
    width: u32,
    xs_stride: u32,
    n_segs: u32,
};

pub const Norm16XsumArgs = extern struct {
    rows: u32,
    width: u32,
    eps: f32,
    xs_stride: u32,
};

pub const CtxRow = extern struct {
    seg_idx: u32,
    pos: u32,
};

pub const PrepCtxBatchArgs = extern struct {
    rows: u32,
    layers: u32,
    kv_heads: u32,
    stride: u32,
    ring: u32,
    pad: u32 = 0,
    eps: f32,
    theta: f32,
};

pub const Q4LinearKind = enum { sk4_r16, sk4_r32, sk4_r64, sk8_r16, sk8_r32, sk8_8kb_r16, sk8_8kb_r32, sk8_8kb_r64 };
pub const Q4HeadKind = enum { r16, r32, r64 };

pub const Q4Launch = struct {
    kind: Q4LinearKind,
    grid_x: u32,
    grid_y: u32,
    threads: u32,
};

pub const HeadLaunch = struct {
    kind: Q4HeadKind,
    grid_x: u32,
    grid_y: u32,
    threads: u32,
};

/// Chooses the multi-row Q4 linear variant balancing weight reuse with 80-core grid saturation.
pub fn planLinear(n: u32, sk: u32, rows: u32) ?Q4Launch {
    return planLinearWith(n, sk, rows, false);
}

/// Chooses the multi-row Q4 linear variant; `q4_8kb` keeps SK=8 strictly <= 8KB TG and adds single-read r64.
pub fn planLinearWith(n: u32, sk: u32, rows: u32, q4_8kb: bool) ?Q4Launch {
    if (rows == 0 or n == 0 or n % tile_cols != 0) return null;
    const tiles = n / tile_cols;
    if (sk == 4) {
        if (rows <= 16) return .{ .kind = .sk4_r16, .grid_x = tiles, .grid_y = 1, .threads = 128 };
        if (rows <= 32 or n < 4096) return .{ .kind = .sk4_r32, .grid_x = tiles, .grid_y = (rows + 31) / 32, .threads = 128 };
        return .{ .kind = .sk4_r64, .grid_x = tiles, .grid_y = (rows + 63) / 64, .threads = 128 };
    }
    if (sk == 8) {
        if (q4_8kb) {
            if (rows <= 16) return .{ .kind = .sk8_8kb_r16, .grid_x = tiles, .grid_y = 1, .threads = 256 };
            if (rows <= 32) return .{ .kind = .sk8_8kb_r32, .grid_x = tiles, .grid_y = 1, .threads = 256 };
            return .{ .kind = .sk8_8kb_r64, .grid_x = tiles, .grid_y = (rows + 63) / 64, .threads = 256 };
        }
        if (rows <= 16) return .{ .kind = .sk8_r16, .grid_x = tiles, .grid_y = 1, .threads = 256 };
        return .{ .kind = .sk8_r32, .grid_x = tiles, .grid_y = (rows + 31) / 32, .threads = 256 };
    }
    return null;
}

/// Chooses the 4-SG zero-TG Q4 draft head variant for `rows` (1..64).
pub fn planHead(n_pad: u32, rows: u32) ?HeadLaunch {
    if (rows == 0 or n_pad == 0 or n_pad % tile_cols != 0) return null;
    const groups = (n_pad / tile_cols + head_nsg - 1) / head_nsg;
    if (rows <= 16) return .{ .kind = .r16, .grid_x = groups, .grid_y = 1, .threads = 128 };
    if (rows <= 32) return .{ .kind = .r32, .grid_x = groups, .grid_y = 1, .threads = 128 };
    return .{ .kind = .r64, .grid_x = groups, .grid_y = (rows + 63) / 64, .threads = 128 };
}

pub fn xsStride(rows: u32) u32 {
    std.debug.assert(rows > 0 and rows <= max_batch_rows);
    return std.mem.alignForward(u32, rows, 16);
}

pub fn xsBufferBytes() usize {
    return @as(usize, max_kg) * max_batch_rows * @sizeOf(f32);
}

pub fn supportedHidden(hidden: u32) bool {
    return hidden > 0 and hidden <= max_hidden and hidden % group_size == 0;
}

comptime {
    if (@sizeOf(Q4WideArgs) != 20 or @sizeOf(Q4XsumArgs) != 16) @compileError("DFlash2 Q4 wide ABI drift");
    if (@sizeOf(EmbedNormArgs) != 16 or @sizeOf(EmbedFp8NormArgs) != 32) @compileError("DFlash2 embed_norm ABI drift");
    if (@sizeOf(Conv0XsumArgs) != 24 or @sizeOf(Conv1NormArgs) != 24) @compileError("DFlash2 conv fuse ABI drift");
    if (@sizeOf(SiluXsumArgs) != 16 or @sizeOf(MvecXsumArgs) != 24 or @sizeOf(MvecBatchXsumArgs) != 24)
        @compileError("DFlash2 silu/mvec fuse ABI drift");
    if (@sizeOf(WalkSlot) != 16 or @sizeOf(WalkBatchArgs) != 24) @compileError("DFlash2 walk_batch ABI drift");
    if (@sizeOf(WalkSampleSlot) != 48 or @sizeOf(WalkBatchSampleArgs) != 24) @compileError("DFlash2 walk_batch_sample ABI drift");
    if (@sizeOf(AbsorbSeg) != 24 or @sizeOf(GatherXsumArgs) != 16 or @sizeOf(Norm16XsumArgs) != 16)
        @compileError("DFlash2 absorb fuse ABI drift");
    if (@sizeOf(CtxRow) != 8 or @sizeOf(PrepCtxBatchArgs) != 32) @compileError("DFlash2 prep_ctx ABI drift");
}
