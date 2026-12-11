//! The official Nanbeige4.3-3B text checkpoint's contract, shared by the GB10 recipe and the Metal path.
const std = @import("std");

pub const hidden = 3072;
pub const intermediate = 10752;
pub const physical_layers = 22;
pub const passes = 2;
pub const heads = 48;
pub const kv_heads = 8;
pub const head_dim = 128;
pub const q_width = heads * head_dim;
pub const kv_width = kv_heads * head_dim;
pub const vocab = 166144;
pub const context_limit = 8192;
pub const theta = 120000000;
pub const eps: f32 = 1e-5;
/// The author's eager CPU rotary frequencies at the pinned revision, stored as IEEE FP32 words.
pub const inv_freq = @import("rope_words.zig").referenceWords(head_dim / 2, @embedFile("nanbeige43_rope_inv_freq.txt"));

const Contract = struct {
    architectures: []const []const u8,
    model_type: []const u8,
    torch_dtype: []const u8,
    hidden_act: []const u8,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    num_loops: usize,
    loop_loss_weights: []const f32,
    pretraining_tp: usize,
    head_dim: usize,
    kv_channels: usize,
    vocab_size: usize,
    max_position_embeddings: usize,
    rope_theta: f64,
    rope_scaling: ?std.json.Value,
    rms_norm_eps: f32,
    tie_word_embeddings: bool,
    skip_loop_final_norm: bool,
    attention_bias: bool,
    quantization_config: ?std.json.Value = null,
};

pub fn admit(a: std.mem.Allocator, json: []const u8) !void {
    const parsed = std.json.parseFromSlice(Contract, a, json, .{ .ignore_unknown_fields = true }) catch |err|
        return if (err == error.OutOfMemory) err else error.BadNanbeigeConfig;
    defer parsed.deinit();
    const c = parsed.value;
    const eq = std.mem.eql;
    if (c.quantization_config != null or !eq(u8, c.torch_dtype, "bfloat16"))
        return error.NanbeigeRequiresBf16;
    if (!eq(u8, c.model_type, "nanbeige") or c.architectures.len != 1 or
        !eq(u8, c.architectures[0], "NanbeigeForCausalLM") or !eq(u8, c.hidden_act, "silu") or
        c.hidden_size != hidden or c.intermediate_size != intermediate or c.num_hidden_layers != physical_layers or
        c.num_attention_heads != heads or c.num_key_value_heads != kv_heads or c.num_loops != passes or
        c.loop_loss_weights.len != 0 or c.pretraining_tp != 1 or c.kv_channels != head_dim or
        c.head_dim != head_dim or c.vocab_size != vocab or c.max_position_embeddings != 524288 or
        c.rope_theta != theta or c.rope_scaling != null or c.rms_norm_eps != eps or
        c.tie_word_embeddings or c.skip_loop_final_norm or c.attention_bias)
        return error.UnsupportedNanbeigeConfig;
}

pub fn read(a: std.mem.Allocator, io: std.Io, dir: []const u8) !void {
    const path = try std.fs.path.join(a, &.{ dir, "config.json" });
    defer a.free(path);
    const json = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 20));
    defer a.free(json);
    try admit(a, json);
}
