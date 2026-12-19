const std = @import("std");

pub const Error = error{
    InvalidShape,
    InvalidChunkSize,
    InvalidOptInValue,
    SmemBudgetExceeded,
    ScratchBudgetExceeded,
    NonFiniteValue,
    DecayPositive,
    BetaOutOfRange,
    LengthMismatch,
};

pub const DispatchMode = enum(u8) {
    sequential_default = 0,
    chunkwise_wy = 1,
};

pub const GemmPrecision = enum(u8) {
    fp32 = 0,
    tf32 = 1,
};

pub const WyConfig = struct {
    enable_fast_wy: bool = false,
    chunk_size: u32 = 32,
    precision: GemmPrecision = .fp32,
    max_smem_bytes: usize = 96 * 1024,
    max_scratch_bytes: usize = 64 * 1024 * 1024,
    min_seq_len_for_wy: u32 = 16,
};

pub const GdnShape = struct {
    seq_len: u32,
    head_dim_k: u32,
    head_dim_v: u32,
    num_heads: u32 = 1,

    pub fn validate(self: GdnShape) Error!void {
        if (self.seq_len == 0 or self.head_dim_k == 0 or self.head_dim_v == 0 or self.num_heads == 0) {
            return error.InvalidShape;
        }
        if (self.head_dim_k > 512 or self.head_dim_v > 512) return error.InvalidShape;
    }
};

pub const DispatchPlan = struct {
    mode: DispatchMode,
    chunk_size: u32,
    num_chunks: u32,
    tail_len: u32,
    precision: GemmPrecision,
    smem_bytes: usize,
    scratch_bytes: usize,
    policy_bit_set: bool,
};

pub fn isValidChunkSize(chunk_size: u32) bool {
    return chunk_size == 16 or chunk_size == 32 or chunk_size == 64;
}

// Strict parser for opt-in flag strings: only null/"0"/"1" succeed; blank or invalid text fails closed.
pub fn parseOptInFlag(raw: ?[]const u8) Error!bool {
    const text = raw orelse return false;
    if (std.mem.eql(u8, text, "0")) return false;
    if (std.mem.eql(u8, text, "1")) return true;
    return error.InvalidOptInValue;
}

pub fn estimateSmemBytes(chunk_size: u32, head_dim_k: u32, head_dim_v: u32) Error!usize {
    if (!isValidChunkSize(chunk_size)) return error.InvalidChunkSize;
    const c: u64 = chunk_size;
    const dk: u64 = head_dim_k;
    const dv: u64 = head_dim_v;
    const tri_elems: u64 = 3 * c * c;
    const tile_elems: u64 = c * (dk + dv);
    const total_u64 = std.math.mul(u64, tri_elems + tile_elems, @sizeOf(f32)) catch {
        return error.SmemBudgetExceeded;
    };
    if (total_u64 > std.math.maxInt(usize)) return error.SmemBudgetExceeded;
    return @intCast(total_u64);
}

pub fn estimateScratchBytes(chunk_size: u32, shape: GdnShape) Error!usize {
    if (!isValidChunkSize(chunk_size)) return error.InvalidChunkSize;
    try shape.validate();
    const c: u64 = chunk_size;
    const dk: u64 = shape.head_dim_k;
    const dv: u64 = shape.head_dim_v;
    const per_head_elems: u64 = 3 * c * c + 3 * c * dk + 2 * c * dv + 2 * c;
    const per_head_bytes = std.math.mul(u64, per_head_elems, @sizeOf(f32)) catch {
        return error.ScratchBudgetExceeded;
    };
    const total_u64 = std.math.mul(u64, per_head_bytes, shape.num_heads) catch {
        return error.ScratchBudgetExceeded;
    };
    if (total_u64 > std.math.maxInt(usize)) return error.ScratchBudgetExceeded;
    return @intCast(total_u64);
}

// Default-off planner: returns sequential_default unless opt-in is active and budgets fit cleanly.
pub fn planGdnWyDispatch(shape: GdnShape, cfg: WyConfig) Error!DispatchPlan {
    try shape.validate();
    if (!cfg.enable_fast_wy) {
        return .{
            .mode = .sequential_default,
            .chunk_size = 1,
            .num_chunks = shape.seq_len,
            .tail_len = 0,
            .precision = .fp32,
            .smem_bytes = 0,
            .scratch_bytes = 0,
            .policy_bit_set = false,
        };
    }
    if (!isValidChunkSize(cfg.chunk_size)) return error.InvalidChunkSize;
    if (shape.seq_len < cfg.min_seq_len_for_wy) {
        return .{
            .mode = .sequential_default,
            .chunk_size = 1,
            .num_chunks = shape.seq_len,
            .tail_len = 0,
            .precision = .fp32,
            .smem_bytes = 0,
            .scratch_bytes = 0,
            .policy_bit_set = false,
        };
    }
    const smem = try estimateSmemBytes(cfg.chunk_size, shape.head_dim_k, shape.head_dim_v);
    if (smem > cfg.max_smem_bytes) return error.SmemBudgetExceeded;
    const scratch = try estimateScratchBytes(cfg.chunk_size, shape);
    if (scratch > cfg.max_scratch_bytes) return error.ScratchBudgetExceeded;
    const full = shape.seq_len / cfg.chunk_size;
    const tail = shape.seq_len % cfg.chunk_size;
    return .{
        .mode = .chunkwise_wy,
        .chunk_size = cfg.chunk_size,
        .num_chunks = full + @as(u32, if (tail > 0) 1 else 0),
        .tail_len = tail,
        .precision = cfg.precision,
        .smem_bytes = smem,
        .scratch_bytes = scratch,
        .policy_bit_set = cfg.precision == .tf32,
    };
}
