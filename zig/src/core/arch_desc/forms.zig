//! What a kernel's bits depend on: the constants one shared text would take to reproduce each family's kernel.
const std = @import("std");

/// The order a row's products are added in.
pub const Sum = struct {
    /// What a lane adds at a time: one fused product, a 4-wide dot, or the sum of two 4-wide dots.
    step: enum { fused, dot4, dot8 },
    /// Neighbouring elements a lane takes before the next lane's.
    run: u32 = 1,
    /// How 32 lanes join: exchanges at 16, 8, 4, 2, 1, or at 1, 2, 4, 8, 16, or the device's own sum.
    lanes: enum { down, up, builtin },
    /// How 8 groups of lanes join: one group only, in order, or each half in order and then the halves.
    groups: enum { one, serial, halves } = .one,
};

/// y = x * r * w, with r = 1 / sqrt(sum / n + eps).
pub const Norm = struct {
    sum: Sum,
    /// How r is taken: rsqrt, precise rsqrt, precise division and rsqrt, or a rounded root and a rounded division.
    root: enum { rsqrt, precise, precise_divide, sqrt_divide },
    /// Whether the checkpoint stores w, or w - 1.
    weight: enum { plain, plus_one } = .plain,
    /// Rounded to BF16 after x * r * w, or after x * r and again after w.
    rounds: enum { once, twice } = .once,
};

/// Which index score ranks first; equal scores go to the lower position.
pub const Rank = struct {
    nan: enum { last, minus_infinity, first, by_sign },
    zeros: enum { equal, signed },
    /// Positions in order, or blocks in order and then the newest positions.
    lists: enum { positions, blocks_and_tail } = .positions,
};

/// The largest logit's token; equal logits go to the lower id.
pub const Pick = struct {
    nan: enum { skipped, refused, wins },
    infinity: enum { ranked, refused } = .ranked,
    softcap: bool = false,
};

/// bf16(silu(gate) * up), with the backend's FP32 exponential.
pub const Act = struct {
    /// x * (1 / (1 + e^-x)), x / (1 + e^-x), or x times the sigmoid taken from e^-|x|.
    silu: enum { reciprocal, quotient, stable },
    /// Rounded to BF16 after both products, or after each.
    rounds: enum { once, twice } = .once,
};

pub const Form = union(enum) {
    /// Unlike every other kernel listed, or not compared yet: never counted as shared.
    own,
    norm: Norm,
    dot: Sum,
    rank: Rank,
    pick: Pick,
    act: Act,
    /// EXL3's rotation of 128 values of x * s: butterflies 1, 2, 4, up to 64 apart, then fp16(v / sqrt(128)).
    rotate,
    /// bf16(a + b).
    add,
    /// Forbidden logits set to minus infinity in this type.
    mask: enum { f32, bf16 },

    /// Whether two kernels are candidates for one text; byte equality on the device decides.
    pub fn shared(a: Form, b: Form) bool {
        return a != .own and std.meta.eql(a, b);
    }
};

const fused_serial: Sum = .{ .step = .fused, .lanes = .down, .groups = .serial };
const fused_halves: Sum = .{ .step = .fused, .lanes = .down, .groups = .halves };
const fused_builtin: Sum = .{ .step = .fused, .lanes = .builtin, .groups = .serial };
const dot4_serial: Sum = .{ .step = .dot4, .run = 4, .lanes = .builtin, .groups = .serial };
const dot4_halves: Sum = .{ .step = .dot4, .run = 4, .lanes = .builtin, .groups = .halves };
const dot4_down: Sum = .{ .step = .dot4, .run = 4, .lanes = .down, .groups = .serial };
const dot8_halves: Sum = .{ .step = .dot8, .run = 8, .lanes = .builtin, .groups = .halves };

pub const norm_deepseek: Form = .{ .norm = .{ .sum = fused_serial, .root = .precise_divide } };
pub const norm_glm: Form = .{ .norm = .{ .sum = fused_halves, .root = .precise } };
pub const norm_qwen: Form = .{ .norm = .{ .sum = dot4_serial, .root = .rsqrt } };
pub const norm_muse: Form = .{ .norm = .{ .sum = dot4_halves, .root = .rsqrt, .weight = .plus_one } };
pub const norm_muse_plain: Form = .{ .norm = .{ .sum = dot4_halves, .root = .rsqrt } };
pub const norm_nemo: Form = .{ .norm = .{ .sum = dot8_halves, .root = .rsqrt } };
pub const norm_muse_cuda: Form = .{ .norm = .{ .sum = fused_serial, .root = .sqrt_divide, .weight = .plus_one } };
pub const norm_nemo_cuda: Form = .{ .norm = .{ .sum = dot4_down, .root = .rsqrt } };
pub const norm_draft: Form = .{ .norm = .{ .sum = fused_serial, .root = .rsqrt, .rounds = .twice } };
pub const norm_draft_metal: Form = .{ .norm = .{ .sum = fused_builtin, .root = .precise, .rounds = .twice } };

pub const dot_strided: Form = .{ .dot = .{ .step = .fused, .lanes = .up } };
pub const dot_runs: Form = .{ .dot = .{ .step = .fused, .run = 16, .lanes = .down } };
pub const dot_pairs: Form = .{ .dot = .{ .step = .dot8, .run = 8, .lanes = .builtin } };

pub const rank_nan_last: Form = .{ .rank = .{ .nan = .last, .zeros = .signed } };
pub const rank_nan_low: Form = .{ .rank = .{ .nan = .minus_infinity, .zeros = .equal } };
pub const rank_nan_first: Form = .{ .rank = .{ .nan = .first, .zeros = .equal } };
pub const rank_by_bits: Form = .{ .rank = .{ .nan = .by_sign, .zeros = .signed } };
pub const rank_blocks: Form = .{ .rank = .{ .nan = .by_sign, .zeros = .signed, .lists = .blocks_and_tail } };

pub const pick_skips_nan: Form = .{ .pick = .{ .nan = .skipped } };
pub const pick_softcapped: Form = .{ .pick = .{ .nan = .skipped, .softcap = true } };
pub const pick_refuses_nan: Form = .{ .pick = .{ .nan = .refused } };
pub const pick_refuses_infinity: Form = .{ .pick = .{ .nan = .refused, .infinity = .refused } };
pub const pick_nan_wins: Form = .{ .pick = .{ .nan = .wins } };

pub const silu_reciprocal: Form = .{ .act = .{ .silu = .reciprocal } };
pub const silu_quotient: Form = .{ .act = .{ .silu = .quotient } };
pub const silu_stable: Form = .{ .act = .{ .silu = .stable, .rounds = .twice } };

pub const rotate_exl3: Form = .rotate;
pub const add_bf16: Form = .add;
pub const mask_f32: Form = .{ .mask = .f32 };
pub const mask_bf16: Form = .{ .mask = .bf16 };
