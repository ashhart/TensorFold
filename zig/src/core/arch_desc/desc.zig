//! What an architecture asks of the kernels: its sizes, a token's steps, and whose arithmetic each step follows.
const std = @import("std");

pub const Backend = enum { metal, cuda };

/// The families whose released checkpoints pin the bits of the kernels in the table.
pub const Family = enum { deepseek_v41, glm_loop, qwen4_moe, muse_glimmer, nemochonk };

/// One step of a token's pass, whichever kernel runs it.
pub const Op = enum {
    /// Token rows into the residual, or into every stream of it.
    embed,
    /// RMS norm of a row.
    norm,
    /// A block's result added to the residual, and the next block's norm of the sum.
    add_norm,
    /// One BF16 row added to another in place.
    add,
    /// The residual streams mixed into one block input.
    stream_read,
    /// The weights that mix the streams.
    stream_mix,
    /// A block's result written back into the streams.
    stream_write,
    /// The damp gate that opens a looped region.
    region_gate,
    /// BF16 weights times rows.
    dense,
    /// The family's packed weights times rows.
    packed_dense,
    /// EXL3's signs and 128-point rotation of a projection's input.
    rotate_in,
    /// EXL3's rotation and signs of a projection's output.
    rotate_out,
    /// Queries and keys normed and rotated by position, keys and values stored.
    positions,
    /// The sparse index's keys, and the queries that score them.
    index_key,
    /// The sparse index's score of every key.
    index_scores,
    /// The best keys of the sparse index.
    index_select,
    /// The best blocks of keys, before any key is scored.
    index_blocks,
    /// Queries taken into the latent key space.
    latent_query,
    /// Latent results taken back to the value space.
    latent_value,
    /// Softmax attention over one share of the keys.
    attend,
    /// The shares of a softmax joined.
    attend_merge,
    /// A linear-attention state moved by one row and read.
    delta_step,
    /// The norm and gate of a linear-attention read.
    delta_norm,
    /// The feed-forward's activation, gated or not.
    act,
    /// A row's experts and their weights.
    route,
    /// Rows grouped by expert.
    expert_plan,
    /// The experts' input projection and activation.
    expert_in,
    /// The experts' output projection.
    expert_out,
    /// A row's expert outputs weighted and added.
    expert_mix,
    /// The gate of an n-gram memory row.
    memory_gate,
    /// The n-gram memory row added to the residual.
    memory_add,
    /// Tokens a grammar forbids set to minus infinity.
    grammar_mask,
    /// The most likely token.
    greedy,
    /// The drafter's norm.
    draft_norm,
    /// The drafter's convolution over a block.
    draft_conv,
    /// The drafter's silu(gate) times up.
    draft_act,
    /// The drafter's attention.
    draft_attend,
    /// The drafter's best tokens of a row.
    draft_top,
    /// The walk that picks one draft token after another.
    draft_walk,
    /// The vision tower's attention.
    vision_attend,
};

/// Learned sparse attention: which keys a query may read.
pub const Index = struct {
    heads: u32,
    dim: u32,
    /// Keys a query keeps.
    top: u32,
    /// The most positions one key stands for.
    pool: u32 = 1,
    /// Keys in a block, and the blocks kept before any key is scored; zero when every key is scored.
    block: u32 = 0,
    block_top: u32 = 0,
};

pub const Experts = struct {
    count: u32,
    picks: u32,
    width: u32,
    shared: u32 = 1,
    /// Width of the space the experts work in; zero when it is the hidden size.
    latent: u32 = 0,
    scale: f32 = 1,
    score: enum { sigmoid, sqrt_softplus, softmax },
};

/// Linear attention with a delta-rule state.
pub const Delta = struct {
    key_heads: u32,
    value_heads: u32,
    key_dim: u32,
    value_dim: u32,
    taps: u32 = 4,
    /// Updates a row makes to the state.
    updates: u32 = 1,
};

/// The sizes kernels are specialised on, as the released configuration states them.
pub const Shape = struct {
    vocab: u32,
    hidden: u32,
    layers: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    eps: f32,
    /// Positions a sliding layer sees; zero when the family has none.
    window: u32 = 0,
    /// Residual streams.
    streams: u32 = 1,
    index: ?Index = null,
    experts: ?Experts = null,
    delta: ?Delta = null,
};

/// A step, and the family whose kernel bits it must reproduce.
pub const Need = struct { op: Op, like: Family };

/// A step a backend runs without a kernel of its own, and where it runs instead.
pub const Gap = struct { on: Backend, op: Op, why: []const u8 };

/// Plain data, so a released configuration can be turned into one at run time as well as at compile time.
pub const ArchDesc = struct {
    title: []const u8,
    model_types: []const []const u8,
    backends: []const Backend,
    shape: Shape,
    /// The steps at least one backend runs as a kernel of its own.
    needs: []const Need,
    gaps: []const Gap = &.{},

    pub fn runs(self: ArchDesc, backend: Backend) bool {
        return std.mem.indexOfScalar(Backend, self.backends, backend) != null;
    }

    pub fn gap(self: ArchDesc, on: Backend, op: Op) ?Gap {
        for (self.gaps) |g| if (g.on == on and g.op == op) return g;
        return null;
    }
};
