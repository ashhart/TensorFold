//! Multimodal prompts: image placeholder tokens spliced into the tokenized text.

const std = @import("std");
const tok_mod = @import("tokenizer.zig");
const VisionConfig = @import("vision_config.zig").VisionConfig;

/// Build exact multimodal prompt token IDs with vision start/pad/end markers for Qwen3.5-VL & Gemma 3-VL.
pub fn buildMultimodalPrompt(
    a: std.mem.Allocator,
    tok: *const tok_mod.Tokenizer,
    vc: VisionConfig,
    user_text: []const u8,
    img_token_counts: []const u32,
    use_chat: bool,
    enable_thinking: bool,
) ![]u32 {
    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(a);

    if (use_chat) {
        const prefix = switch (vc.kind) {
            .gemma3_siglip => "<bos><start_of_turn>user\n",
            else => "<|im_start|>user\n",
        };
        const p_ids = try tok.encode(a, prefix);
        defer a.free(p_ids);
        try ids.appendSlice(a, p_ids);
    }

    for (img_token_counts) |cnt| {
        try ids.append(a, vc.vision_start_token_id);
        for (0..cnt) |_| try ids.append(a, vc.image_token_id);
        try ids.append(a, vc.vision_end_token_id);
    }

    if (user_text.len > 0) {
        const t_ids = try tok.encode(a, user_text);
        defer a.free(t_ids);
        try ids.appendSlice(a, t_ids);
    }

    if (use_chat) {
        const suffix = switch (vc.kind) {
            .gemma3_siglip => "<end_of_turn>\n<start_of_turn>model\n",
            else => if (!tok.has_think_token)
                "<|im_end|>\n<|im_start|>assistant\n"
            else if (enable_thinking)
                "<|im_end|>\n<|im_start|>assistant\n<think>\n"
            else
                "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        };
        const s_ids = try tok.encode(a, suffix);
        defer a.free(s_ids);
        try ids.appendSlice(a, s_ids);
    }

    return ids.toOwnedSlice(a);
}
