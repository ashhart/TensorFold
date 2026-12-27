//! Gemma 4 E4B Metal programs. Split out so metal_targets.zig stays within 600 lines.
const image_programs = @import("metal_image_programs.zig");

/// Rows placed after tf-gemma4-run and before tf-gemma4-lanes.
pub const rows = [_]image_programs.Program{
    .{ .name = "tf-gemma4-e4b-ple", .path = "zig/tests/gemma4/e4b_ple.zig", .about = "Gemma 4 E4B's per-layer inputs and blocks on the GPU, dumped with the checkpoint's weights for tf-gemma4-e4b-ple-host (layer_input.zig)" },
    .{ .name = "tf-gemma4-e4b-logits", .path = "zig/tests/gemma4/e4b_logits.zig", .about = "Gemma 4 E4B teacher-forced logits against a reference's prompts, written as .npy for a comparison script" },
    .{ .name = "tf-gemma4-e4b-seams", .path = "zig/tests/gemma4/e4b_seams.zig", .about = "Gemma 4 E4B prompt seams: passes resumed at 40 to 1025 tokens against the fresh pass, final logits and greedy tokens bit for bit" },
    .{ .name = "tf-gemma4-e4b-prompt-logits", .path = "zig/tests/gemma4/e4b_prompt_logits.zig", .about = "Gemma 4 E4B last prompt row of each reference prompt (and prefixes of the longest) as the server prefills it, .npy" },
    .{ .name = "tf-gemma4-e4b-projections", .path = "zig/tests/gemma4/e4b_projections.zig", .about = "Gemma 4 E4B projection classes on real rows and weights, decode path and tiles, for tools/zig/gemma4_e4b_fp64.py" },
};
