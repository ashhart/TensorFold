//! Explicit opt-ins for CUDA prompt replacements pending current-head device qualification.
pub fn rules(comptime Rule: type) [3]Rule {
    return .{
        .{ .name = "TF_CUDA_PROMPT_BF16", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; opt-in after device qualification)" },
        .{ .name = "TF_CUDA_GDN_CHAIN_NORM", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; opt-in after device qualification)" },
        .{ .name = "TF_CUDA_MOE_EXPERT_FIRST", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; opt-in after device qualification)" },
    };
}
