//! Standalone host safety tests for config.json geometry, GQA, MLA, and float finiteness bounds.
const std = @import("std");
const config = @import("config.zig");
const ModelConfig = config.ModelConfig;

fn parse(bytes: []const u8) !ModelConfig {
    return ModelConfig.parseJsonBytes(std.testing.allocator, bytes);
}

test "config json safety: refuses zero head_dim, bad MLA dims, and invalid GQA head ratios" {
    // Explicit zero head_dim and implicit hidden_size < num_attention_heads both yield zero head_dim.
    try std.testing.expectError(error.InvalidConfig, parse(
        \\{"model_type":"llama","hidden_size":1024,"num_hidden_layers":2,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":4,"head_dim":0}
    ));
    try std.testing.expectError(error.InvalidConfig, parse(
        \\{"model_type":"llama","hidden_size":4,"num_hidden_layers":2,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":4}
    ));

    // Zero, larger-than-Q, or non-dividing num_key_value_heads breaks GQA head ratios.
    try std.testing.expectError(error.InvalidConfig, parse(
        \\{"model_type":"llama","hidden_size":1024,"num_hidden_layers":2,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":0}
    ));
    try std.testing.expectError(error.InvalidConfig, parse(
        \\{"model_type":"llama","hidden_size":1024,"num_hidden_layers":2,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":16}
    ));
    try std.testing.expectError(error.InvalidConfig, parse(
        \\{"model_type":"llama","hidden_size":1024,"num_hidden_layers":2,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":3}
    ));

    // Gemma 4 global_head_dim and num_global_key_value_heads must also be valid.
    try std.testing.expectError(error.InvalidConfig, parse(
        \\{"model_type":"gemma4","hidden_size":1024,"num_hidden_layers":2,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":4,"global_head_dim":0}
    ));
    try std.testing.expectError(error.InvalidConfig, parse(
        \\{"model_type":"gemma4","hidden_size":1024,"num_hidden_layers":2,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":4,"num_global_key_value_heads":0}
    ));
    try std.testing.expectError(error.InvalidConfig, parse(
        \\{"model_type":"gemma4","hidden_size":1024,"num_hidden_layers":2,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":4,"num_global_key_value_heads":3}
    ));

    // Zero MLA qk dims yield +Inf mla_attn_scale; zero v_head_dim or kv_lora_rank are degenerate.
    try std.testing.expectError(error.InvalidConfig, parse(
        \\{"model_type":"deepseek_v3","hidden_size":1024,"num_hidden_layers":2,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":8,"qk_nope_head_dim":0,"qk_rope_head_dim":0}
    ));
    try std.testing.expectError(error.InvalidConfig, parse(
        \\{"model_type":"deepseek_v3","hidden_size":1024,"num_hidden_layers":2,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":8,"v_head_dim":0}
    ));
    try std.testing.expectError(error.InvalidConfig, parse(
        \\{"model_type":"deepseek_v3","hidden_size":1024,"num_hidden_layers":2,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":8,"kv_lora_rank":0}
    ));
}

test "config json safety: refuses non-finite, non-positive, and out-of-range float parameters" {
    // Non-positive, wrong-typed, or f32-overflowing rms_norm_eps must refuse.
    try std.testing.expectError(error.InvalidConfig, parse(
        \\{"model_type":"llama","hidden_size":1024,"num_hidden_layers":2,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":4,"rms_norm_eps":0}
    ));
    try std.testing.expectError(error.InvalidConfig, parse(
        \\{"model_type":"llama","hidden_size":1024,"num_hidden_layers":2,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":4,"rms_norm_eps":-1e-5}
    ));
    try std.testing.expectError(error.InvalidConfig, parse(
        \\{"model_type":"llama","hidden_size":1024,"num_hidden_layers":2,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":4,"rms_norm_eps":"bad"}
    ));
    try std.testing.expectError(error.InvalidConfig, parse(
        \\{"model_type":"llama","hidden_size":1024,"num_hidden_layers":2,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":4,"rms_norm_eps":1e300}
    ));

    // Invalid rope_theta, rope_scaling.factor, and out-of-range partial_rotary_factor must refuse.
    try std.testing.expectError(error.InvalidConfig, parse(
        \\{"model_type":"llama","hidden_size":1024,"num_hidden_layers":2,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":4,"rope_theta":0}
    ));
    try std.testing.expectError(error.InvalidConfig, parse(
        \\{"model_type":"llama","hidden_size":1024,"num_hidden_layers":2,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":4,"rope_theta":-10000}
    ));
    try std.testing.expectError(error.InvalidConfig, parse(
        \\{"model_type":"llama","hidden_size":1024,"num_hidden_layers":2,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":4,"rope_scaling":{"rope_type":"linear","factor":0}}
    ));
    // Oversized partial_rotary_factor clamps rope_dims to head_dim; negative refuses.
    const clamped = try parse(
        \\{"model_type":"llama","hidden_size":1024,"num_hidden_layers":2,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":4,"partial_rotary_factor":1.5}
    );
    try std.testing.expectEqual(@as(usize, 128), clamped.rope_dims);
    try std.testing.expectError(error.InvalidConfig, parse(
        \\{"model_type":"llama","hidden_size":1024,"num_hidden_layers":2,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":4,"partial_rotary_factor":-0.25}
    ));

    // Negative or overflowing attention/logit scalars must refuse.
    try std.testing.expectError(error.InvalidConfig, parse(
        \\{"model_type":"gemma2","hidden_size":1024,"num_hidden_layers":2,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":4,"query_pre_attn_scalar":-16.0}
    ));
    try std.testing.expectError(error.InvalidConfig, parse(
        \\{"model_type":"gemma2","hidden_size":1024,"num_hidden_layers":2,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":4,"attn_logit_softcapping":-5.0}
    ));
    try std.testing.expectError(error.InvalidConfig, parse(
        \\{"model_type":"gemma2","hidden_size":1024,"num_hidden_layers":2,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":4,"final_logit_softcapping":1e300}
    ));
}

test "config json safety: refuses degenerate quantization, max_position, grouped MoE, GDN, and Mamba geometry" {
    // Zero bits/group_size or zero max_position_embeddings must refuse.
    try std.testing.expectError(error.InvalidConfig, parse(
        \\{"model_type":"llama","hidden_size":1024,"num_hidden_layers":2,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":4,"quantization":{"bits":0,"group_size":64}}
    ));
    try std.testing.expectError(error.InvalidConfig, parse(
        \\{"model_type":"llama","hidden_size":1024,"num_hidden_layers":2,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":4,"quantization":{"bits":4,"group_size":0}}
    ));
    try std.testing.expectError(error.InvalidConfig, parse(
        \\{"model_type":"llama","hidden_size":1024,"num_hidden_layers":2,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":4,"max_position_embeddings":0}
    ));

    // Grouped MoE must have valid topk_group and divisible expert count.
    try std.testing.expectError(error.InvalidConfig, parse(
        \\{"model_type":"deepseek_v3","hidden_size":1024,"num_hidden_layers":2,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":8,"n_routed_experts":8,"num_experts_per_tok":2,"n_group":4,"topk_group":0}
    ));
    try std.testing.expectError(error.InvalidConfig, parse(
        \\{"model_type":"deepseek_v3","hidden_size":1024,"num_hidden_layers":2,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":8,"n_routed_experts":10,"num_experts_per_tok":2,"n_group":4,"topk_group":2}
    ));

    // Hybrid GDN and Nemotron Mamba zero/misaligned geometry and inverted time_step_limit must refuse.
    try std.testing.expectError(error.InvalidConfig, parse(
        \\{"model_type":"qwen3_5","hidden_size":1024,"num_hidden_layers":2,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":4,"linear_num_key_heads":0}
    ));
    try std.testing.expectError(error.InvalidConfig, parse(
        \\{"model_type":"qwen3_5","hidden_size":1024,"num_hidden_layers":2,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":4,"linear_conv_kernel_dim":0}
    ));
    try std.testing.expectError(error.InvalidConfig, parse(
        \\{"model_type":"nemotron_h","hidden_size":1024,"num_hidden_layers":2,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":4,"mamba_num_heads":10,"n_groups":4}
    ));
    try std.testing.expectError(error.InvalidConfig, parse(
        \\{"model_type":"nemotron_h","hidden_size":1024,"num_hidden_layers":2,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":4,"time_step_limit":[2.0,1.0]}
    ));

    // Valid baseline configs continue to parse with identical values.
    const ok = try parse(
        \\{"model_type":"llama","hidden_size":1024,"intermediate_size":2816,"num_hidden_layers":4,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":4,"rms_norm_eps":1e-5}
    );
    try std.testing.expectEqual(@as(usize, 128), ok.head_dim);
    try std.testing.expectEqual(@as(usize, 4), ok.num_kv_heads);
    try std.testing.expectEqual(@as(f32, 1e-5), ok.rms_eps);
}
