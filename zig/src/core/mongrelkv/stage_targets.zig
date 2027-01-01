//! Direct-into-host-buffer staging targets for Gemma 4, Qwen 4, and Nemotron-H MongrelKV hydration.
pub const Gemma4LayerTarget = struct {
    layer_id: u32,
    row_start: u32 = 0,
    row_count: u32,
    k_bf16: []u16,
    v_bf16: []u16,
};

pub const Gemma4Validated = struct {
    pos_offset: u32,
    n_tokens: u32,
    delta_pos: i64,
};

pub const Qwen4GdnTarget = struct {
    layer_id: u32,
    recurrent_f32: []f32,
    conv_bf16: []u16,
};

pub const Qwen4QsaTarget = struct {
    layer_id: u32,
    key_bf16: []u16,
    value_bf16: []u16,
    index_bf16: []u16,
    pooled_bf16: []u16,
};

pub const Qwen4StageTargets = struct {
    gdn: []const Qwen4GdnTarget,
    qsa: []const Qwen4QsaTarget,
    ple_bf16: []u16 = &.{},
};

pub const NemotronStageTargets = struct {
    ssm_f32: []f32,
    conv_bf16: []u16,
    k_bf16: []u16,
    v_bf16: []u16,
};
