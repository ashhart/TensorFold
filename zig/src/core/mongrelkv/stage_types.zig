//! Architecture-specific MongrelKV staging specs and hydration containers for Gemma 4, Qwen 4, and Nemotron-H.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Gemma4Spec = struct {
    n_layers: u32,
    global_kv_heads: u32,
    sliding_kv_heads: u32 = 0,
    global_head_dim: u32 = 512,
    sliding_head_dim: u32 = 0,
    global_rope_dim: u32 = 128,
    global_rope_theta: f64 = 1_000_000.0,
    context: u32,
    v_only: bool = false,
    k_eq_v: bool = false,
    is_global_fn: *const fn (layer_id: u32) bool,
    is_global_slice: ?[]const bool = null,

    pub fn isGlobal(self: Gemma4Spec, layer_id: u32) bool {
        if (self.is_global_slice) |sl| return layer_id < sl.len and sl[layer_id];
        return self.is_global_fn(layer_id);
    }
};

pub const Gemma4LayerBf16 = struct {
    layer_id: u32,
    k_bf16: []u16,
    v_bf16: []u16,
};

pub const Gemma4StagedHydration = struct {
    pos_offset: u32,
    n_tokens: u32,
    layers: []Gemma4LayerBf16,

    pub fn deinit(self: *Gemma4StagedHydration, gpa: Allocator) void {
        for (self.layers) |l| {
            gpa.free(l.k_bf16);
            gpa.free(l.v_bf16);
        }
        gpa.free(self.layers);
        self.* = undefined;
    }
};

pub const Qwen4Spec = struct {
    hidden: u32,
    layers: u32,
    n_qsa: u32,
    n_gdn: u32,
    kv_heads: u32,
    head_dim: u32,
    index_dim: u32,
    index_ratio: u32,
    streams: u32,
    key_heads: u32,
    value_heads: u32,
    key_dim: u32,
    value_dim: u32,
    conv: u32,
    ple_conv: u32,
    ngram: u32,
    ple_index: u32,
    vocab: u32,
    context: u32,
    is_qsa_fn: *const fn (layer_id: u32) bool,
    is_qsa_slice: ?[]const bool = null,

    pub fn isQsa(self: Qwen4Spec, layer_id: u32) bool {
        if (self.is_qsa_slice) |sl| return layer_id < sl.len and sl[layer_id];
        return self.is_qsa_fn(layer_id);
    }
};

pub const Qwen4GdnPack = struct {
    layer_id: u32,
    recurrent_f32: []f32,
    conv_bf16: []u16,
};

pub const Qwen4QsaPack = struct {
    layer_id: u32,
    key_bf16: []u16,
    value_bf16: []u16,
    index_bf16: []u16,
    pooled_bf16: []u16,
};

pub const Qwen4StagedHydration = struct {
    n_pos: u32,
    gdn: []Qwen4GdnPack,
    qsa: []Qwen4QsaPack,
    ple_bf16: []u16,
    history: []u32,

    pub fn deinit(self: *Qwen4StagedHydration, gpa: Allocator) void {
        for (self.gdn) |g| {
            gpa.free(g.recurrent_f32);
            gpa.free(g.conv_bf16);
        }
        gpa.free(self.gdn);
        for (self.qsa) |q| {
            gpa.free(q.key_bf16);
            gpa.free(q.value_bf16);
            gpa.free(q.index_bf16);
            gpa.free(q.pooled_bf16);
        }
        gpa.free(self.qsa);
        if (self.ple_bf16.len > 0) gpa.free(self.ple_bf16);
        if (self.history.len > 0) gpa.free(self.history);
        self.* = undefined;
    }
};

pub const NemotronLayerKind = enum { mamba, moe, attention };

pub const NemotronSpec = struct {
    hidden: u32,
    layers: u32,
    n_mamba: u32,
    n_attn: u32,
    mamba_heads: u32,
    mamba_head_dim: u32,
    groups: u32,
    state: u32,
    conv_kernel: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    vocab: u32,
    context: u32,
    layer_kinds: []const NemotronLayerKind,

    pub fn convDim(self: NemotronSpec) usize {
        return @as(usize, self.mamba_heads) * self.mamba_head_dim + 2 * @as(usize, self.groups) * self.state;
    }
};

pub const NemotronStagedHydration = struct {
    n_pos: u32,
    ssm_f32: []f32,
    conv_bf16: []u16,
    k_bf16: []u16,
    v_bf16: []u16,

    pub fn deinit(self: *NemotronStagedHydration, gpa: Allocator) void {
        if (self.ssm_f32.len > 0) gpa.free(self.ssm_f32);
        if (self.conv_bf16.len > 0) gpa.free(self.conv_bf16);
        if (self.k_bf16.len > 0) gpa.free(self.k_bf16);
        if (self.v_bf16.len > 0) gpa.free(self.v_bf16);
        self.* = undefined;
    }
};
