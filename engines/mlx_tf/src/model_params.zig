//! Model parameter and pipeline declarations moved without arithmetic changes.
const owner_mod = @import("model.zig");

pub const QkParams = extern struct {
    M: i32,
    K: i32,
    N: i32,
    G: i32,
    first_row: i32,
    sums_stride: i32,
    tile_first: u32,
};

pub const EmbedParams = extern struct {
    rows: u32,
    hidden: u32,
};

pub const NormParams = extern struct {
    rows: u32,
    hidden: u32,
    sums_stride: u32,
    eps: f32,
};

pub const ScaleParams = extern struct {
    count: u32,
    scale: f32,
};

pub const PostNormResParams = extern struct {
    rows: u32,
    hidden: u32,
    sums_stride: u32,
    has_scalar: u32,
    eps: f32,
};

pub const SoftcapParams = extern struct {
    count: u32,
    cap: f32,
};

pub const GdnNormParams = extern struct {
    rows: u32,
    nv: u32,
    dv: u32,
    in_proj_stride: u32,
    z_offset: u32,
    sums_stride: u32,
    eps: f32,
};

pub const GdnConvParams = extern struct {
    rows: u32,
    nk: u32,
    nv: u32,
    qkv_dim: u32,
    in_proj_stride: u32,
    b_offset: u32,
    a_offset: u32,
    commit_single: u32,
    save_qkv: u32,
};

pub const GdnFusedStepParams = extern struct {
    nk: u32,
    nv: u32,
    qkv_dim: u32,
    in_proj_stride: u32,
    z_offset: u32,
    b_offset: u32,
    a_offset: u32,
    sums_stride: u32,
    write_sums: u32,
    eps: f32,
};

pub const GdnHistCommitParams = extern struct {
    qkv_dim: u32,
    in_proj_stride: u32,
    src0: u32,
    src1: u32,
    src2: u32,
};

pub const GdnScanParams = extern struct {
    rows: u32,
    nk: u32,
    nv: u32,
    commit_state: u32,
};

pub const AttnPrepParams = extern struct {
    rows: u32,
    num_heads: u32,
    num_kv_heads: u32,
    qkv_stride: u32,
    eps: f32,
};

pub const Std128PrepParams = extern struct {
    rows: u32,
    num_heads: u32,
    num_kv_heads: u32,
    qkv_stride: u32,
    has_bias: u32,
    use_rope: u32,
    has_qk_norm: u32 = 0,
    eps: f32 = 1e-6,
};

pub const Std128Decode1Params = extern struct {
    num_heads: u32,
    num_kv_heads: u32,
    qkv_stride: u32,
    has_bias: u32,
    use_rope: u32,
    pos: u32,
    scale: f32,
    has_qk_norm: u32 = 0,
    sliding_window: u32 = 0,
    eps: f32 = 1e-6,
};

pub const GenPrepParams = extern struct {
    rows: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    rope_dims: u32,
    qkv_stride: u32,
    has_bias: u32,
    has_qk_norm: u32,
    use_rope: u32,
    has_v_norm: u32,
    k_eq_v: u32,
    rope_interleaved: u32,
    eps: f32,
};

pub const GenFlashParams = extern struct {
    rows: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    sums_stride: u32,
    base_pos: u32,
    is_tree: u32,
    sliding_window: u32,
    scale: f32,
    softcap: f32,
};

pub const MlaNormParams = extern struct {
    rows: u32,
    dim: u32,
    sums_stride: u32,
    has_bias: u32,
    eps: f32,
};

pub const MlaQPrepParams = extern struct {
    rows: u32,
    num_heads: u32,
    qk_nope_dim: u32,
    qk_rope_dim: u32,
    rope_interleaved: u32,
    rope_mscale: f32,
};

pub const MlaKvAParams = extern struct {
    rows: u32,
    kv_lora_rank: u32,
    qk_rope_dim: u32,
    sums_stride: u32,
    has_bias: u32,
    rope_interleaved: u32,
    eps: f32,
    rope_mscale: f32,
};

pub const MlaScatterParams = extern struct {
    rows: u32,
    num_heads: u32,
    qk_nope_dim: u32,
    qk_rope_dim: u32,
    v_dim: u32,
    kv_row_stride: u32,
};

pub const MlaFlashParams = extern struct {
    rows: u32,
    num_heads: u32,
    qk_dim: u32,
    v_dim: u32,
    kv_row_stride: u32,
    sums_stride: u32,
    base_pos: u32,
    is_tree: u32,
    scale: f32,
};

pub const LfmConvParams = extern struct {
    rows: u32,
    hidden: u32,
    l_cache: u32,
    sums_stride: u32,
    has_in_bias: u32,
    has_conv_bias: u32,
    commit_hist: u32,
};

pub const AddBiasParams = extern struct {
    rows: u32,
    cols: u32,
};

pub const SpliceParams = extern struct {
    rows: u32,
    hidden: u32,
};

pub const Qwen35Decode1Params = extern struct {
    num_heads: u32,
    num_kv_heads: u32,
    qkv_stride: u32,
    pos: u32,
    eps: f32,
    scale: f32,
};

pub const MambaConvParams = extern struct {
    rows: u32,
    inter_dim: u32,
    conv_dim: u32,
    in_proj_stride: u32,
    commit_hist: u32,
};

pub const MambaSsmParams = extern struct {
    rows: u32,
    num_heads: u32,
    head_dim: u32,
    n_groups: u32,
    d_state: u32,
    conv_dim: u32,
    in_proj_stride: u32,
    dt_offset: u32,
    commit_state: u32,
    dt_min: f32,
    dt_max: f32,
};

pub const MambaNormParams = extern struct {
    rows: u32,
    inter_dim: u32,
    n_groups: u32,
    group_size: u32,
    in_proj_stride: u32,
    sums_stride: u32,
    eps: f32,
};

pub const GateParams = extern struct {
    rows: u32,
    hidden: u32,
    n_experts: u32,
};

pub const TopkParams = extern struct {
    rows: u32,
    n_experts: u32,
    top_k: u32,
    norm_topk_prob: u32,
    routed_scaling_factor: f32,
    use_softmax: u32 = 0,
    has_e_bias: u32 = 1,
    n_group: u32 = 0,
    topk_group: u32 = 0,
};

pub const MoeSwigluParams = extern struct {
    rows: u32,
    top_k: u32,
    K: u32,
    N: u32,
    bits: u32,
    gs: u32,
    sb_dtype: u32,
    x_per_expert: u32,
    code_stride: u64,
    sb_stride: u64,
};

pub const MoeSwigluCombineParams = extern struct {
    rows: u32,
    hidden: u32,
    top_k: u32,
    has_shared: u32,
    shared_gated: u32,
    add_res: u32,
};

pub const Relu2Params = extern struct {
    rows: u32,
    width: u32,
    sums_stride: u32,
};

pub const SharedRelu2Params = extern struct {
    K: u32,
    N: u32,
    G: u32,
};

pub const MoeExpertParams = extern struct {
    rows: u32,
    top_k: u32,
    K: u32,
    N: u32,
    G: u32,
    apply_relu2: u32,
    x_per_expert: u32,
    expert_stride: u64,
};

pub const MoeCombineParams = extern struct {
    rows: u32,
    hidden: u32,
    top_k: u32,
};

pub const MoeBucketParams = extern struct {
    rows: u32,
    top_k: u32,
    n_experts: u32,
};

pub const MoeBatchedParams = extern struct {
    top_k: u32,
    n_experts: u32,
    K: u32,
    N: u32,
    G: u32,
    apply_relu2: u32,
    x_per_expert: u32,
    expert_stride: u64,
};

pub const MoeGatherSumsParams = extern struct {
    total_slots: u32,
    top_k: u32,
    K: u32,
    sums_stride: u32,
    identity: u32,
};

pub const MoeQkParams = extern struct {
    total_slots: u32,
    n_experts: u32,
    K: i32,
    N: i32,
    G: i32,
    sums_stride: i32,
    apply_relu2: u32,
    scatter_out: u32,
    expert_stride: u64,
};

pub const AttnFlashParams = extern struct {
    rows: u32,
    num_heads: u32,
    num_kv_heads: u32,
    qkv_stride: u32,
    sums_stride: u32,
    scale: f32,
    splits: u32,
    base_pos: u32,
    is_tree: u32,
    sliding_window: u32 = 0,
    softcap: f32 = 0.0,
};

pub const KvCompactParams = extern struct {
    base_pos: u32,
    keep_len: u32,
    row_u4: u32,
};

pub const MlpActParams = extern struct {
    rows: u32,
    inter: u32,
    sums_stride: u32,
};

pub const ArgmaxParams = extern struct {
    vocab: u32,
    chunks: u32,
    rows: u32,
};

pub const CopyParams = extern struct {
    count: u32,
};

pub const AffineParams = extern struct {
    rows: u32,
    N: u32,
    K: u32,
    ldx: u32,
    ldo: u32,
    bits: u32,
    gs: u32,
    sb_dtype: u32,
    add_res: u32,
};

pub const Tfq3Dims = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    ldx: u32,
    ldo: u32,
    sr_split: u32,
    ksplit: u32,
    add_res: u32,
};

pub const Tfq5Params = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    orig_n: u32,
    orig_k: u32,
    ldx: u32,
    ldo: u32,
    rate_x2: u32,
    has_su: u32,
    has_sv: u32,
    is_mixed: u32,
    add_res: u32,
    ksplit: u32,
    row_off: u32,
    k_off: u32,
    pad0: u32 = 0,
};

pub const Tfq5MoeParams = extern struct {
    rows: u32,
    top_k: u32,
    n: u32,
    k: u32,
    orig_n: u32,
    orig_k: u32,
    add_res: u32,
    eps: f32,
};

pub const ErgoEmbedParams = extern struct {
    rows: u32,
    hidden: u32,
    embed_dtype: u32,
    eps: f32,
};

pub const ErgoResidualNormParams = extern struct {
    rows: u32,
    hidden: u32,
    has_shared: u32,
    has_next_norm: u32,
    eps: f32,
    pad0: u32 = 0,
};

pub const ErgoQkRopeParams = extern struct {
    rows: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    qkv_stride: u32,
    use_rope: u32,
    ring_size: u32,
    eps: f32,
    qk_scale: f32, // global layers: bf16(sqrt(global_attention_scale)); 0: none
};

pub const ErgoAttnParams = extern struct {
    rows: u32,
    num_heads: u32,
    num_kv_heads: u32,
    ring_size: u32,
    sliding_window: u32,
    scale: f32,
};

pub const ErgoRouterParams = extern struct {
    rows: u32,
    hidden: u32,
    n_experts: u32,
    top_k: u32,
    has_bias: u32,
    routed_scaling_factor: f32,
};

pub const ErgoExpertCombineParams = extern struct {
    rows: u32,
    hidden: u32,
    top_k: u32,
    eps: f32,
};

pub const MoeSwigluQkParams = extern struct {
    total_slots: u32,
    n_experts: u32,
    K: i32,
    N: i32,
    G: i32,
    sums_stride: i32,
    expert_stride: u64,
};

pub const MoeDownCombineParams = extern struct {
    top_k: u32,
    K: u32,
    N: u32,
    G: u32,
    has_shared: u32,
    shared_gated: u32,
    add_res: u32,
    _pad: u32 = 0,
    expert_stride: u64,
};
pub const GdnChunkNaxParams = extern struct {
    nk: u32,
    nv: u32,
    rows: u32,
    nc: u32,
    off_qd: u64,
    off_w: u64,
    off_u: u64,
    off_kdt: u64,
    off_m: u64,
    off_gend: u64,
};

pub const MambaDec1FusedParams = extern struct {
    num_heads: u32,
    head_dim: u32,
    n_groups: u32,
    d_state: u32,
    inter_dim: u32,
    conv_dim: u32,
    in_proj_stride: u32,
    group_size: u32,
    sums_stride: u32,
    dt_min: f32,
    dt_max: f32,
    eps: f32,
};
