//! The release config.json, edits to it and a small shape, std only: tests in any module can import it by path.
const std = @import("std");

pub const release_json = @embedFile("fixtures/config.json");
/// A key set to JSON text, or removed when the text is null.
pub const Edit = struct { []const u8, ?[]const u8 };

/// The release config with `edits` applied.
pub fn edited(a: std.mem.Allocator, edits: []const Edit) ![]const u8 {
    var doc = try std.json.parseFromSliceLeaky(std.json.Value, a, release_json, .{});
    for (edits) |e| {
        if (e[1]) |v| {
            try doc.object.put(a, e[0], try std.json.parseFromSliceLeaky(std.json.Value, a, v, .{}));
        } else _ = doc.object.orderedRemove(e[0]);
    }
    return std.json.Stringify.valueAlloc(a, doc, .{});
}

/// Four layers (HCA with the dense FFN, DSA, two HCA) at small widths, with two draft taps: every kind the map holds.
pub const small = [_]Edit{
    .{ "hidden_size", "64" },                   .{ "num_hidden_layers", "4" },
    .{ "compress_ratios", "[4, -2, 4, 4]" },    .{ "vocab_size", "300" },
    .{ "num_attention_heads", "4" },            .{ "head_dim", "32" },
    .{ "qk_nope_head_dim", "24" },              .{ "qk_rope_head_dim", "8" },
    .{ "v_head_dim", "32" },                    .{ "q_lora_rank", "16" },
    .{ "o_groups", "2" },                       .{ "o_lora_rank", "16" },
    .{ "sliding_window", "4" },                 .{ "hybrid_mla_num_attention_heads", "4" },
    .{ "hybrid_mla_num_key_value_heads", "4" }, .{ "hybrid_mla_q_lora_rank", "16" },
    .{ "hybrid_mla_kv_lora_rank", "16" },       .{ "hybrid_mla_qk_nope_head_dim", "8" },
    .{ "hybrid_mla_qk_rope_head_dim", "8" },    .{ "hybrid_mla_v_head_dim", "8" },
    .{ "index_n_heads", "2" },                  .{ "index_head_dim", "8" },
    .{ "index_topk", "8" },                     .{ "n_routed_experts", "8" },
    .{ "num_experts_per_tok", "2" },            .{ "moe_intermediate_size", "32" },
    .{ "moe_latent_size", "32" },               .{ "intermediate_size", "96" },
    .{ "dspark_target_layer_ids", "[2, 3]" },   .{ "dspark_noise_token_id", "10" },
    .{ "dspark_markov_rank", "8" },
};
