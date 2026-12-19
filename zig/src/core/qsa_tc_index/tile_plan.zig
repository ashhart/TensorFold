//! QSA BF16 MMA (`m16n8k16`) indexer dispatch planner, SMEM budget validator, and paged-key addressing.
const std = @import("std");

pub const head_dim: usize = 128;
pub const default_heads: usize = 4;
pub const max_heads: usize = 8;
pub const mma_m: usize = 16;
pub const mma_n: usize = 8;
pub const mma_k: usize = 16;
pub const k_tiles: usize = head_dim / mma_k;
pub const default_bm: usize = 32;
pub const default_bn: usize = 32;
pub const default_stages: usize = 2;
pub const default_min_rows_for_tc: usize = 32;
pub const smem_driver_reserve_bytes: usize = 1024;
pub const smem_3cta_budget_bytes: usize = 20_821;
pub const smem_2cta_budget_bytes: usize = 31_744;

pub const Error = error{
    InvalidShape,
    InvalidRatio,
    InvalidTileConfig,
    DimensionOverflow,
    SmemBudgetExceeded,
    PageTableInvalid,
    BufferSizeMismatch,
    NonFiniteInput,
    NonFiniteOutput,
    ScoreMismatch,
    OutOfMemory,
};

pub const DispatchKind = enum {
    scalar_default,
    tc_mma,
};

/// Configuration for planning QSA indexer scoring (`TF_FLASHNEXT_QSA_TC_INDEX` defaults off).
pub const Config = struct {
    rows: usize,
    pos0: usize,
    nb: usize,
    ratio: usize = 4,
    top: usize = 512,
    hi: usize = default_heads,
    tc_opt_in: bool = false,
    min_rows_for_tc: usize = default_min_rows_for_tc,
    bm: usize = default_bm,
    bn: usize = default_bn,
    stages: usize = default_stages,
    smem_limit_bytes: usize = smem_3cta_budget_bytes,
    cta_reserve_bytes: usize = smem_driver_reserve_bytes,
};

/// Verified QSA indexer launch plan (zero default drift when `tc_opt_in == false`).
pub const TilePlan = struct {
    dispatch: DispatchKind,
    rows: usize,
    pos0: usize,
    cmax: usize,
    first_active_row: usize,
    active_rows: usize,
    skip: bool,
    bm: usize,
    bn: usize,
    stages: usize,
    grid_m: usize,
    grid_n: usize,
    warps_per_cta: usize,
    key_smem_bytes: usize,
    total_smem_bytes: usize,
};

/// Paged pooled-key layout matching `flashnext_pages.cuh` (`Pg { pt, ps, ptok }`).
pub const PageTable = struct {
    pt: []const i32,
    page_stride_elems: usize,
    page_tokens: usize,

    pub fn blocksPerPage(self: PageTable, ratio: usize) Error!usize {
        if (ratio == 0) return error.InvalidRatio;
        if (self.page_tokens == 0 or self.page_tokens % ratio != 0) return error.PageTableInvalid;
        if (self.page_stride_elems == 0) return error.PageTableInvalid;
        const per = self.page_tokens / ratio;
        if (per == 0) return error.PageTableInvalid;
        const needed = std.math.mul(usize, per, head_dim) catch return error.DimensionOverflow;
        if (needed > self.page_stride_elems) return error.PageTableInvalid;
        return per;
    }
};

/// Number of complete pooled key blocks visible to query row `r` (`(pos0 + r + 1) / ratio`).
pub fn completeBlocks(pos0: usize, r: usize, ratio: usize) Error!usize {
    if (ratio == 0) return error.InvalidRatio;
    const pos = std.math.add(usize, pos0, r) catch return error.DimensionOverflow;
    const count = std.math.add(usize, pos, 1) catch return error.DimensionOverflow;
    return count / ratio;
}

/// Element offset of pooled key block `b` in `pooled` (contiguous when `pages == null`, else paged).
pub fn pooledRowOffset(
    b: usize,
    ratio: usize,
    pooled_len: usize,
    pages: ?PageTable,
) Error!usize {
    if (ratio == 0) return error.InvalidRatio;
    const off: usize = if (pages) |pg| blk: {
        const per = try pg.blocksPerPage(ratio);
        const page_idx = b / per;
        const in_page = b % per;
        if (page_idx >= pg.pt.len) return error.PageTableInvalid;
        const phys_raw = pg.pt[page_idx];
        if (phys_raw < 0) return error.PageTableInvalid;
        const phys: usize = @intCast(phys_raw);
        const page_base = std.math.mul(usize, phys, pg.page_stride_elems) catch return error.DimensionOverflow;
        const row_in_page = std.math.mul(usize, in_page, head_dim) catch return error.DimensionOverflow;
        break :blk std.math.add(usize, page_base, row_in_page) catch return error.DimensionOverflow;
    } else std.math.mul(usize, b, head_dim) catch return error.DimensionOverflow;

    const end = std.math.add(usize, off, head_dim) catch return error.DimensionOverflow;
    if (end > pooled_len) return error.BufferSizeMismatch;
    return off;
}

/// Validates QSA scoring geometry, tile dimensions, and SMEM carveout, selecting scalar or opt-in TC MMA.
pub fn planDispatch(cfg: Config) Error!TilePlan {
    if (cfg.rows == 0 or cfg.nb == 0) return error.InvalidShape;
    if (cfg.hi == 0 or cfg.hi > max_heads) return error.InvalidShape;
    if (cfg.ratio == 0) return error.InvalidRatio;
    if (cfg.bm == 0 or cfg.bm % mma_m != 0) return error.InvalidTileConfig;
    if (cfg.bn == 0 or cfg.bn % mma_n != 0) return error.InvalidTileConfig;
    if (cfg.stages == 0 or cfg.stages > 2) return error.InvalidTileConfig;

    const last_row = cfg.rows - 1;
    const cmax = try completeBlocks(cfg.pos0, last_row, cfg.ratio);
    const skip = cmax <= cfg.top;
    if (!skip and cmax > cfg.nb) return error.BufferSizeMismatch;

    var first_active: usize = cfg.rows;
    if (!skip) {
        const needed_tokens = std.math.mul(usize, cfg.top + 1, cfg.ratio) catch return error.DimensionOverflow;
        const first_pos = needed_tokens - 1;
        first_active = if (first_pos <= cfg.pos0) 0 else @min(first_pos - cfg.pos0, cfg.rows);
    }
    const active_rows = cfg.rows - first_active;

    if (!cfg.tc_opt_in or skip or cfg.rows < cfg.min_rows_for_tc) {
        const scalar_grid_m = 1 + (cfg.rows - 1) / 8;
        const scalar_grid_n = if (skip) 0 else 1 + (cmax - 1) / 256;
        return .{
            .dispatch = .scalar_default,
            .rows = cfg.rows,
            .pos0 = cfg.pos0,
            .cmax = cmax,
            .first_active_row = first_active,
            .active_rows = active_rows,
            .skip = skip,
            .bm = 8,
            .bn = 256,
            .stages = 1,
            .grid_m = scalar_grid_m,
            .grid_n = scalar_grid_n,
            .warps_per_cta = 8,
            .key_smem_bytes = 0,
            .total_smem_bytes = 0,
        };
    }

    // Opt-in TC MMA path targets HI=4 (m16n8k16 BF16->FP32 with register-held Q and double-buffered K).
    if (cfg.hi != default_heads) return error.InvalidTileConfig;

    const stage_elems = std.math.mul(usize, cfg.bn, head_dim) catch return error.DimensionOverflow;
    const stage_bytes = std.math.mul(usize, stage_elems, @sizeOf(u16)) catch return error.DimensionOverflow;
    const key_smem_bytes = std.math.mul(usize, cfg.stages, stage_bytes) catch return error.DimensionOverflow;
    const total_smem_bytes = std.math.add(usize, key_smem_bytes, cfg.cta_reserve_bytes) catch return error.DimensionOverflow;
    if (total_smem_bytes > cfg.smem_limit_bytes) return error.SmemBudgetExceeded;

    const grid_m = 1 + (cfg.rows - 1) / cfg.bm;
    const grid_n = 1 + (cmax - 1) / cfg.bn;
    const warp_tiles = std.math.mul(usize, cfg.bm / mma_m, cfg.bn / mma_n) catch return error.DimensionOverflow;
    const warps_per_cta = @max(@as(usize, 4), warp_tiles);

    return .{
        .dispatch = .tc_mma,
        .rows = cfg.rows,
        .pos0 = cfg.pos0,
        .cmax = cmax,
        .first_active_row = first_active,
        .active_rows = active_rows,
        .skip = false,
        .bm = cfg.bm,
        .bn = cfg.bn,
        .stages = cfg.stages,
        .grid_m = grid_m,
        .grid_n = grid_n,
        .warps_per_cta = warps_per_cta,
        .key_smem_bytes = key_smem_bytes,
        .total_smem_bytes = total_smem_bytes,
    };
}
